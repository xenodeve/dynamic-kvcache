/* SPDX-License-Identifier: Apache-2.0 */
/* dkv_kernels.cu - SFA16 CUDA core: the four kernels + host ABI. * * Fixed Phase-0 geometry (validated in dkv_init): G=128 tokens/tile, * D=256 head_dim, U=16 tokens/unit. Base = 3-bit KVarN + fp16 meta in VRAM; * refine = 4-bit nest4 in pinned Host RAM (mapped, zero-copy); ring in VRAM. * * GPU vs CPU parity: dkv_cpu.c is the bit-exact oracle. The GPU path uses an * FWHT rotation and fixed block-tree reductions, so it is expected to match * codes/meta except at rounding boundaries; the GPU gate is dequant relative * <= 1e-6 plus identical unit selection. Run dkv_bench.exe --gpu once the * device is free (Worker 3 owns the GPU during Phase 0 bring-up). */
#include "dkv_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
/* ------------------------------------------------------------------------- */
/* device helpers                                                             */
/* ------------------------------------------------------------------------- */
static __host__ __device__ __forceinline__ float dkv_bf2f(uint16_t b){
    uint32_t f = (uint32_t)b << 16;
 float o;
 memcpy(&o, &f, 4);
 return o;
}
static __device__ __forceinline__ float load_dt(const void *p, int dt, long long i){
    if (dt == DKV_F32) return ((const float *)p)[i];
    return dkv_bf2f(((const uint16_t *)p)[i]);
}
static __device__ void fwht_block(float *s, int tid){
    for (int h = 1;
 h < KD;
 h <<= 1) {
        __syncthreads();
        if ((tid & h) == 0) {
            float a = s[tid], b = s[tid + h];
            s[tid] = a + b;
            s[tid + h] = a - b;
        }
    }
    __syncthreads();
}
static __device__ __forceinline__ float warp_max_f(float v){
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 1));
    return v;
}
static __device__ __forceinline__ float warp_min_f(float v){
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 1));
    return v;
}
static __device__ float block_max_f(float v, float *sh, int tid, int n){
    const int lane = tid & 31, wid = tid >> 5, nw = (n + 31) >> 5;
    float m = warp_max_f(v);
    if (lane == 0) sh[wid] = m;
    __syncthreads();
    if (wid == 0) {
        float x = (tid < nw) ? sh[tid] : -1e30f;
        x = warp_max_f(x);
        if (tid == 0) sh[0] = x;
    }
    __syncthreads();
    float r = sh[0];
    __syncthreads();
    return r;
}
static __device__ float block_min_f(float v, float *sh, int tid, int n){
    const int lane = tid & 31, wid = tid >> 5, nw = (n + 31) >> 5;
    float m = warp_min_f(v);
    if (lane == 0) sh[wid] = m;
    __syncthreads();
    if (wid == 0) {
        float x = (tid < nw) ? sh[tid] : 1e30f;
        x = warp_min_f(x);
        if (tid == 0) sh[0] = x;
    }
    __syncthreads();
    float r = sh[0];
    __syncthreads();
    return r;
}
static __device__ __forceinline__ float warp_sum(float v){
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    return v;
}
/* Coalesced scratch for the per-token FWHT coefficients. The former
 * per-thread `float val[KG]` spilled ~2.5 KB/thread to uncoalesced local
 * memory and dominated K1. Layout [tt][tid] makes a per-token read across
 * the block coalesced. Each (kind, pair) block now owns one KD*KG slice of
 * the core's k1_scratch (the old module-global g_k1_val[2][...] allowed only
 * one worker and one tile at a time). */
/* ------------------------------------------------------------------------- */
/* K1: encode one tile. grid=2 (block 0 K, block 1 V), block=KD.              */
/* ------------------------------------------------------------------------- */
__global__ void dkv_k_encode_tile(const void *kx, const void *vx, int dt,
                                  const uint8_t *base_lyr,
                                  const uint8_t *refine_lyr,
                                  int64_t max_tiles, int tile_start,
                                  int kv_base, int hk_batch,
                                  float *scratch){
    /* grid = (2, n_pairs): x is the K/V kind, y is a (tile, kv-head) pair.
     * Pair p covers tile (tile_start + p/hk_batch), head (kv_base + p%hk_batch). */
    uint8_t *kbase, *vbase, *refine;
    {
        const int pair = blockIdx.y;
        const int tile = tile_start + pair / hk_batch;
        const int kv   = kv_base + (pair % hk_batch);
        const int64_t bidx = (int64_t)kv * max_tiles + tile;
        uint8_t *bt = (uint8_t *)(base_lyr + (size_t)bidx * BASE_TILE_BYTES);
        kbase  = bt;
        vbase  = bt + K_CODES_BYTES + K_META_BYTES;
        refine = (uint8_t *)(refine_lyr + (size_t)bidx * REFINE_TILE_BYTES);
    }
    extern __shared__ uint8_t smem[];
    float *sw  = (float *)smem;
                 /* KD: FWHT + reduction scratch   */
           /* 2*nw doubles (nw = KD/32)      */    float *tok0 = (float *)(sw + KD);
           /* K: ec | V: er (per token)      */    float *tok1 = tok0 + KG;
                    /* best tok0 snapshot             */    float *rtk  = tok1 + KG;
                    /* 1/tok0                         */    float *rr1  = rtk + KG;
                     /* 1/tok1                         */    uint8_t *rc = (uint8_t *)(rr1 + KG);
        /* KD*KG refine nibbles           */    uint8_t *srow = rc + (size_t)KD * KG;
       /* KD: V code staging             */    float *fbuf = (float *)(srow + KD);
         /* (KD/32)*KD: batched f0         */    float *fres = fbuf + (size_t)(KD / 32) * KD;
/* KD/32: per-token reduce result */
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int B = KD / 32;
                       /* warps per block == batch size  */    const int kind = blockIdx.x;
    const float inv = 1.0f / sqrtf((float)KD);
    const float invKD = 1.0f / (float)KD;
    const float invKD1f = 1.0f / (float)(KD - 1);
    const float invKG1f = 1.0f / (float)(KG - 1);
    const double invKGd = 1.0 / (double)KG;
    const float invKGf = 1.0f / (float)KG;
    const float qmax = 7.0f, nsub = 16.0f;
    const void *x = kind == 0 ? kx : vx;
    /* Token-major prefill layout [tokens][hk_batch][KD]; a 1-tile call uses
     * hk_batch == 1 and hk_base-relative buffers, so the stride is KD. */
    const int pair = blockIdx.y;
    const int t_local = pair / hk_batch;
    const int kv_local = pair % hk_batch;
    const size_t esz = (dt == DKV_F32) ? sizeof(float) : sizeof(uint16_t);
    const void *xp = (const char *)x
        + ((size_t)t_local * KG * (size_t)hk_batch + (size_t)kv_local) * KD * esz;
    const long long tstride = (long long)hk_batch * KD;
    float *V = scratch + (size_t)(kind * gridDim.y + pair) * (KD * KG);
   /* [tt][tid], coalesced per token */    for (int tt = 0;
 tt < KG;
 ++tt) {
        sw[tid] = load_dt(xp, dt, (long long)(tt) * tstride + tid);
        fwht_block(sw, tid);
        V[(size_t)tt * KD + tid] = sw[tid] * inv;
        __syncthreads();
    }
    float best = 0.0f, local = 1.0f, save_local = 1.0f;
    for (int it = 0;
 it <= 16;
 ++it) {
        if (it == 0) {
            for (int tt = 0;
 tt < KG;
 ++tt) {
 tok0[tt] = 1.0f;
 tok1[tt] = 1.0f;
 rtk[tt] = 1.0f;
 rr1[tt] = 1.0f;
 }
            double s = 0.0, ss = 0.0;
            for (int tt = 0;
 tt < KG;
 ++tt) {
 double d = (double)V[(size_t)tt * KD + tid];
 s += d;
 ss += d * d;
 }
            double mu = s * invKGd;
            double var = ss - s * mu;
 if (var < 0.0) var = 0.0;
            float axis_local = sqrtf((float)var * invKG1f);
            float emax = -1e30f, emin = 1e30f;
            for (int base = 0;
 base < KG;
 base += B) {
                
#pragma unroll                
for (int b = 0;
 b < B;
 ++b) fbuf[b * KD + tid] = V[(size_t)(base + b) * KD + tid];
                __syncthreads();
                if (wid < B) {
                    float rs = 0.0f, rq = 0.0f;
                    for (int c = lane;
 c < KD;
 c += 32) {
 float f = fbuf[wid * KD + c];
 rs += f;
 rq += f * f;
 }
                    
#pragma unroll                    
for (int off = 16;
 off > 0;
 off >>= 1) {
 rs += __shfl_down_sync(0xffffffffu, rs, off);
 rq += __shfl_down_sync(0xffffffffu, rq, off);
 }
                    if (lane == 0) {
 float mean = rs * invKD;
 float q2 = rq - rs * mean;
 if (q2 < 0.0f) q2 = 0.0f;
 fres[wid] = sqrtf(q2 * invKD1f);
 }
                }
                __syncthreads();
                
#pragma unroll                
for (int b = 0;
 b < B;
 ++b) {
 float v = fres[b];
 if (v > emax) emax = v;
 if (v < emin) emin = v;
 }
                __syncthreads();
            }
            float lmax = block_max_f(axis_local, sw, tid, KD);
            float lmin = block_min_f(axis_local, sw, tid, KD);
            best = emax / (emin < 1e-8f ? 1e-8f : emin) +                   lmax / (lmin < 1e-8f ? 1e-8f : lmin);
            __syncthreads();
            continue;
        }
        float rlocal0 = 1.0f / local;
        float emax = -1e30f, emin = 1e30f, lmax = -1e30f, lmin = 1e30f;
        if (kind == 0) {
            float sloc = 0.0f, ssloc = 0.0f;
            for (int base = 0;
 base < KG;
 base += B) {
   /* update ec + local sum */                float vv[B];
                
#pragma unroll                
for (int b = 0;
 b < B;
 ++b) {
                    int tt = base + b;
                    float vx = V[(size_t)tt * KD + tid];
                    vv[b] = vx;
                    fbuf[b * KD + tid] = vx * rtk[tt] * rlocal0;
                }
                __syncthreads();
                if (wid < B) {
                    int tt = base + wid;
                    float rs = 0.0f, rq = 0.0f;
                    for (int c = lane;
 c < KD;
 c += 32) {
 float f = fbuf[wid * KD + c];
 rs += f;
 rq += f * f;
 }
                    
#pragma unroll                    
for (int off = 16;
 off > 0;
 off >>= 1) {
 rs += __shfl_down_sync(0xffffffffu, rs, off);
 rq += __shfl_down_sync(0xffffffffu, rq, off);
 }
                    if (lane == 0) {
                        float mean = rs * invKD;
                        float q2 = rq - rs * mean;
 if (q2 < 0.0f) q2 = 0.0f;
                        float scv = sqrtf(q2 * invKD1f);
                        float sk = scv < 1e-3f ? 1e-3f : (scv > 1e3f ? 1e3f : scv);
                        float lc = logf(sk) + logf(tok0[tt]);
                        lc = lc < -0.3f ? -0.3f : (lc > 10.0f ? 10.0f : lc);
                        float tn = expf(lc);
                        tok0[tt] = tn;
 rtk[tt] = 1.0f / tn;
                    }
                }
                __syncthreads();
                
#pragma unroll                
for (int b = 0;
 b < B;
 ++b) {
 float d = vv[b] * rtk[base + b];
 sloc += d;
 ssloc += d * d;
 }
            }
            float mu = sloc * invKGf;
            float var = ssloc - sloc * mu;
 if (var < 0.0f) var = 0.0f;
            float srv = sqrtf((float)var * invKG1f);
            {
 float cur_std = srv / local;
              float s2 = cur_std < 1e-3f ? 1e-3f : (cur_std > 1e3f ? 1e3f : cur_std);
              float lr = logf(s2) + logf(local);
              lr = lr < -0.3f ? -0.3f : (lr > 10.0f ? 10.0f : lr);
              local = expf(lr);
 }
            float rlocal = 1.0f / local;
            float s2v = 0.0f, ss2v = 0.0f;
            for (int base = 0;
 base < KG;
 base += B) {
   /* imbalance + sr2 */                float vv[B];
                
#pragma unroll                
for (int b = 0;
 b < B;
 ++b) {
                    int tt = base + b;
                    float dn = V[(size_t)tt * KD + tid] * rtk[tt];
                    vv[b] = dn;
                    fbuf[b * KD + tid] = dn * rlocal;
                }
                __syncthreads();
                if (wid < B) {
                    float rs = 0.0f, rq = 0.0f;
                    for (int c = lane;
 c < KD;
 c += 32) {
 float f = fbuf[wid * KD + c];
 rs += f;
 rq += f * f;
 }
                    
#pragma unroll                    
for (int off = 16;
 off > 0;
 off >>= 1) {
 rs += __shfl_down_sync(0xffffffffu, rs, off);
 rq += __shfl_down_sync(0xffffffffu, rq, off);
 }
                    if (lane == 0) {
 float mean = rs * invKD;
 float q2 = rq - rs * mean;
 if (q2 < 0.0f) q2 = 0.0f;
 fres[wid] = sqrtf(q2 * invKD1f);
 }
                }
                __syncthreads();
                
#pragma unroll                
for (int b = 0;
 b < B;
 ++b) {
 float v = fres[b];
 if (v > emax) emax = v;
 if (v < emin) emin = v;
 float dd = vv[b];
 s2v += dd;
 ss2v += dd * dd;
 }
                __syncthreads();
            }
            float m2 = s2v * invKGf;
            float var2 = ss2v - s2v * m2;
 if (var2 < 0.0f) var2 = 0.0f;
            float sr2 = sqrtf((float)var2 * invKG1f) / local;
            lmax = block_max_f(sr2, sw, tid, KD);
            lmin = block_min_f(sr2, sw, tid, KD);
        }
 else {
            float sloc = 0.0f, ssloc = 0.0f;
            for (int base = 0;
 base < KG;
 base += B) {
   /* update er + local sum */                float vv[B];
                
#pragma unroll                
for (int b = 0;
 b < B;
 ++b) {
                    int tt = base + b;
                    float vx = V[(size_t)tt * KD + tid];
                    vv[b] = vx;
                    fbuf[b * KD + tid] = vx * rlocal0 * rtk[tt];
                }
                __syncthreads();
                if (wid < B) {
                    int tt = base + wid;
                    float rs = 0.0f, rq = 0.0f;
                    for (int c = lane;
 c < KD;
 c += 32) {
 float f = fbuf[wid * KD + c];
 rs += f;
 rq += f * f;
 }
                    
#pragma unroll                    
for (int off = 16;
 off > 0;
 off >>= 1) {
 rs += __shfl_down_sync(0xffffffffu, rs, off);
 rq += __shfl_down_sync(0xffffffffu, rq, off);
 }
                    if (lane == 0) {
                        float mean = rs * invKD;
                        float q2 = rq - rs * mean;
 if (q2 < 0.0f) q2 = 0.0f;
                        float srv = sqrtf(q2 * invKD1f);
                        float sk = srv < 1e-3f ? 1e-3f : (srv > 1e3f ? 1e3f : srv);
                        float lr = logf(sk) + logf(tok0[tt]);
                        lr = lr < -0.3f ? -0.3f : (lr > 10.0f ? 10.0f : lr);
                        float tn = expf(lr);
                        tok0[tt] = tn;
 rtk[tt] = 1.0f / tn;
                    }
                }
                __syncthreads();
                
#pragma unroll                
for (int b = 0;
 b < B;
 ++b) {
 float d = vv[b] * rtk[base + b];
 sloc += d;
 ssloc += d * d;
 }
            }
            float mu = sloc * invKGf;
            float var = ssloc - sloc * mu;
 if (var < 0.0f) var = 0.0f;
            float scv = sqrtf((float)var * invKG1f);
            {
 float cur_std = scv / local;
              float s2 = cur_std < 1e-3f ? 1e-3f : (cur_std > 1e3f ? 1e3f : cur_std);
              float lc = logf(s2) + logf(local);
              lc = lc < -0.3f ? -0.3f : (lc > 10.0f ? 10.0f : lc);
              local = expf(lc);
 }
            float rlocal = 1.0f / local;
            float s2v = 0.0f, ss2v = 0.0f;
            for (int base = 0;
 base < KG;
 base += B) {
   /* imbalance + sc2 */                float vv[B];
                
#pragma unroll                
for (int b = 0;
 b < B;
 ++b) {
                    int tt = base + b;
                    float dn = V[(size_t)tt * KD + tid] * rtk[tt];
                    vv[b] = dn;
                    fbuf[b * KD + tid] = dn * rlocal;
                }
                __syncthreads();
                if (wid < B) {
                    float rs = 0.0f, rq = 0.0f;
                    for (int c = lane;
 c < KD;
 c += 32) {
 float f = fbuf[wid * KD + c];
 rs += f;
 rq += f * f;
 }
                    
#pragma unroll                    
for (int off = 16;
 off > 0;
 off >>= 1) {
 rs += __shfl_down_sync(0xffffffffu, rs, off);
 rq += __shfl_down_sync(0xffffffffu, rq, off);
 }
                    if (lane == 0) {
 float mean = rs * invKD;
 float q2 = rq - rs * mean;
 if (q2 < 0.0f) q2 = 0.0f;
 fres[wid] = sqrtf(q2 * invKD1f);
 }
                }
                __syncthreads();
                
#pragma unroll                
for (int b = 0;
 b < B;
 ++b) {
 float v = fres[b];
 if (v > lmax) lmax = v;
 if (v < lmin) lmin = v;
 float dd = vv[b];
 s2v += dd;
 ss2v += dd * dd;
 }
                __syncthreads();
            }
            float m2 = s2v * invKGf;
            float var2 = ss2v - s2v * m2;
 if (var2 < 0.0f) var2 = 0.0f;
            float sc2 = sqrtf((float)var2 * invKG1f) / local;
            emax = block_max_f(sc2, sw, tid, KD);
            emin = block_min_f(sc2, sw, tid, KD);
        }
        float imb = emax / (emin < 1e-8f ? 1e-8f : emin) +                    lmax / (lmin < 1e-8f ? 1e-8f : lmin);
        if (imb <= best) {
            best = imb;
            save_local = local;
            if (tid == 0) for (int tt = 0;
 tt < KG;
 ++tt) {
 tok1[tt] = tok0[tt];
 rr1[tt] = rtk[tt];
 }
        }
        __syncthreads();
    }
    /* layout: [K codes][K meta][V codes][V meta] (see dkv_k_score_select). */    uint16_t *kmeta = (uint16_t *)(kbase + K_CODES_BYTES);
    uint16_t *vmeta = (uint16_t *)(vbase + V_CODES_BYTES);
    if (kind == 0) {
        float rsave = 1.0f / save_local;
        float lo = 1e30f, hi = -1e30f;
        for (int tt = 0;
 tt < KG;
 ++tt) {
            float b = V[(size_t)tt * KD + tid] * rr1[tt] * rsave;
            if (b < lo) lo = b;
 if (b > hi) hi = b;
        }
        float scale = (hi - lo) / qmax;
        if (!(scale >= 1e-10f)) scale = 1e-10f;
        float sub = scale / nsub;
        float inv_scale = 1.0f / scale;
        float inv_sub = 1.0f / sub;
        uint8_t *out = kbase + (size_t)tid * K_ROW_BYTES;
        uint32_t acc = 0;
 int bits = 0, o = 0;
        for (int tt = 0;
 tt < KG;
 ++tt) {
            float b = V[(size_t)tt * KD + tid] * rr1[tt] * rsave;
            float qf = rintf((b - lo) * inv_scale);
            qf = qf < 0.f ? 0.f : (qf > qmax ? qmax : qf);
            uint8_t qi = (uint8_t)qf;
            float rf = floorf((b - (lo + (qf - 0.5f) * scale)) * inv_sub);
            rf = rf < 0.f ? 0.f : (rf > nsub - 1.f ? nsub - 1.f : rf);
            rc[(size_t)tid * KG + tt] = (uint8_t)rf;
            acc |= (uint32_t)(qi & 7u) << bits;
            bits += 3;
            while (bits >= 8) {
 out[o++] = (uint8_t)(acc & 0xffu);
 acc >>= 8;
 bits -= 8;
 }
        }
        if (bits > 0) out[o++] = (uint8_t)(acc & 0xffu);
        kmeta[tid] = dkv_f2h(save_local * scale);
        kmeta[KD + tid] = dkv_f2h(save_local * lo);
        if (tid == 0) for (int tt = 0;
 tt < KG;
 ++tt) kmeta[2 * KD + tt] = dkv_f2h(tok1[tt]);
    }
 else {
        float rlocal = 1.0f / local;
        for (int tt = 0;
 tt < KG;
 ++tt) {
            float b = V[(size_t)tt * KD + tid] * rlocal * rr1[tt];
            float lo = block_min_f(b, sw, tid, KD);
            float hi = block_max_f(b, sw, tid, KD);
            float scale = (hi - lo) / qmax;
            if (!(scale >= 1e-10f)) scale = 1e-10f;
            float sub = scale / nsub;
            float inv_scale = 1.0f / scale;
            float inv_sub = 1.0f / sub;
            float qf = rintf((b - lo) * inv_scale);
            qf = qf < 0.f ? 0.f : (qf > qmax ? qmax : qf);
            float rf = floorf((b - (lo + (qf - 0.5f) * scale)) * inv_sub);
            rf = rf < 0.f ? 0.f : (rf > nsub - 1.f ? nsub - 1.f : rf);
            rc[(size_t)tt * KD + tid] = (uint8_t)rf;
            srow[tid] = (uint8_t)qf;
            if (tid == 0) {
                vmeta[tt] = dkv_f2h(tok1[tt] * scale);
                vmeta[KG + tt] = dkv_f2h(tok1[tt] * lo);
            }
            __syncthreads();
   /* srow complete */            if (tid < V_ROW_BYTES) {
                int base = tid * 8;
                int i0 = base / 3;
                int sh = base - i0 * 3;
                uint32_t w = 0;
                for (int j = 0;
 j < 4;
 ++j) {
                    int idx = i0 + j;
                    if (idx < KD) w |= (uint32_t)(srow[idx] & 7u) << (3 * j);
                }
                vbase[(size_t)tt * V_ROW_BYTES + tid] = (uint8_t)((w >> sh) & 0xffu);
            }
            __syncthreads();
   /* srow reusable */        }
        vmeta[2 * KG + tid] = dkv_f2h(local);
    }
    __syncthreads();
    for (int idx = tid;
 idx < REFINE_TILE_BYTES;
 idx += KD) {
        int u = idx / REFINE_UNIT_BYTES, off = idx % REFINE_UNIT_BYTES;
        if (off < REFINE_UNIT_BYTES / 2) {
            if (kind != 0) continue;
            int ch = off / 8, k = off % 8;
            int t0 = u * KU + 2 * k;
            refine[idx] = (uint8_t)((rc[(size_t)ch * KG + t0] & 0x0f) |                                    ((rc[(size_t)ch * KG + t0 + 1] & 0x0f) << 4));
        }
 else {
            if (kind != 1) continue;
            int o = off - REFINE_UNIT_BYTES / 2;
            int ti = o / 128, cb = o % 128, t = u * KU + ti;
            refine[idx] = (uint8_t)((rc[(size_t)t * KD + 2 * cb] & 0x0f) |                                    ((rc[(size_t)t * KD + 2 * cb + 1] & 0x0f) << 4));
        }
    }
}
/* ------------------------------------------------------------------------- */
/* K2a: split-K shadow scorer. grid=(S, HK), block=256 (8 warps). Each split */
/* owns a contiguous tile range; its 8 warps score the 8 units of the same  */
/* tile, meta loaded once per tile, one expf per token per head. Per-warp   */
/* online-softmax partials (m, l, num) are reduced in shared memory and     */
/* written to the split workspace as (m, l, num[KD]). umass is written per  */
/* unit in the unit-max normalization with that max in umax; K2b rescales   */
/* both into the final max spaces.                                          */
/* ------------------------------------------------------------------------- */
__global__ void __launch_bounds__(256, 2) dkv_k_score_split(
    const uint8_t *base_lyr, int64_t n_tiles, int64_t tile_stride,
    const void *q, int q_dt, float scaling,
    int64_t n_units, int64_t ustride, int sink_len,
    float *qrot, float *umass, float *umax, float *ws){
    __shared__ float sq[4 * KD];
    __shared__ float srot[4][8][32];   /* [head][k][lane]: conflict-free logit reads */
    __shared__ float sN[8][KD];          /* one head staged at a time */
    __shared__ float sm[8][4], sl[8][4], smfin[4];
    /* per-warp staging of the warp's current unit: the 16 V rows (1536
     * contiguous bytes, loaded with 12 coalesced 128-B transactions) and
     * the 3 per-token meta values. Without this, every token's V row and
     * meta are first-touch reads whose L2 latency sits inside the
     * dependent chain (load -> dequant -> Nw update). Warp-local slices,
     * so a __syncwarp is enough after staging. */
    __shared__ uint8_t svt[8][KU * V_ROW_BYTES];
    __shared__ uint16_t svm[8][3][KU];
    const int S = gridDim.x;
    const int kv = blockIdx.y;
    const int sp = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    const float inv = 1.0f / sqrtf((float)KD);
    /* this block scores KV head kv, whose query heads are q[kv*4 .. kv*4+3] */
    for (int i = tid; i < 4 * KD; i += blockDim.x)
        sq[i] = load_dt(q, q_dt, (long long)kv * 4 * KD + i);
    __syncthreads();
    /* FWHT rotation via an in-register warp butterfly: O(D log D) shuffle
     * stages instead of the old O(D^2) hsign dot product. Warp w owns query
     * head w; each lane holds its 8 channels, stages h<8 stay in registers,
     * stages h>=8 exchange through __shfl_xor_sync. Rounding order differs
     * from the old loop (the gates are tolerance-based). Only split 0
     * publishes qrot: every other split block computes the identical
     * rotation and writing it S times races for nothing. */
    if (w < 4) {
        float v[8];
        for (int k = 0; k < 8; ++k) v[k] = sq[w * KD + lane * 8 + k];
        for (int st = 0; st < 3; ++st) {
            const int h = 1 << st;
            for (int k = 0; k < 8; ++k) {
                if (k & h) continue;
                float a = v[k], b = v[k + h];
                v[k] = a + b;
                v[k + h] = a - b;
            }
        }
        for (int st = 3; st < 8; ++st) {
            const unsigned hm = 1u << (st - 3);
            for (int k = 0; k < 8; ++k) {
                float b = __shfl_xor_sync(0xffffffffu, v[k], hm);
                v[k] = (lane & hm) ? b - v[k] : v[k] + b;
            }
        }
        for (int k = 0; k < 8; ++k) {
            float r = v[k] * inv;
            srot[w][k][lane] = r;
            if (sp == 0) qrot[(size_t)(kv * 4 + w) * KD + lane * 8 + k] = r;
        }
    }
    __syncthreads();
    /* contiguous tile partition across the S splits; units follow tiles 1:8 */
    const int64_t tps = (n_tiles + S - 1) / S;
    const int64_t t0 = (int64_t)sp * tps;
    const int64_t t1 = (t0 + tps < n_tiles) ? t0 + tps : n_tiles;
    const int64_t u1 = (t1 * (KG / KU) < n_units) ? t1 * (KG / KU) : n_units;
    float mw[4], lw[4];
    float Nw[4][8];
    for (int h = 0; h < 4; ++h) {
        mw[h] = -1e30f;
        lw[h] = 0.0f;
        for (int k = 0; k < 8; ++k) Nw[h][k] = 0.0f;
    }
    for (int64_t u = t0 * (KG / KU) + w; u < u1; u += 8) {
        /* Fix #159-a: umass/umax must be PER-UNIT, not warp-cumulative.
         * The previous code snapshotted the warp's running (acc, mw) at each
         * unit boundary, so for tps >= 2 tiles/split (T > 16384) K2b's top-sel
         * ranked cumulative-mass (monotone) values instead of per-unit shadow
         * masses: probe at L=65536 showed selected ids collapsed to one
         * unit per split (29+32k strides) and 440/512 ring misses per step
         * at a FIXED q. Keep the cumulative online softmax for the split
         * partial (lw/Nw/final mw, unchanged) and add a per-unit online
         * softmax (mloc/aloc, reset each unit) for the snapshot. */
        float mloc[4], aloc[4];
        for (int h = 0; h < 4; ++h) { mloc[h] = -1e30f; aloc[h] = 0.0f; }
        const int64_t tile = u / (KG / KU);
        const int lt0 = (int)((u % (KG / KU)) * KU);
        const uint8_t *bt = base_lyr + ((size_t)kv * (size_t)tile_stride + (size_t)tile) * BASE_TILE_BYTES;
        const uint8_t *kt = bt;
        const uint16_t *kmt = (const uint16_t *)(bt + K_CODES_BYTES);
        const uint8_t *vt = bt + K_CODES_BYTES + K_META_BYTES;
        const uint16_t *vmt = (const uint16_t *)(vt + V_CODES_BYTES);
        /* per-channel meta is constant across the unit's tokens */
        float ka[8], kb[8], vs3[8];
        for (int k = 0; k < 8; ++k) {
            int c = lane * 8 + k;
            ka[k] = dkv_h2f(kmt[c]);
            kb[k] = dkv_h2f(kmt[KD + c]);
            vs3[k] = dkv_h2f(vmt[2 * KG + c]);
        }
        /* Hoist: this unit's 16 K codes per channel are 48 contiguous bits
         * (6 bytes) at byte offset (u % 8) * 6 of each K row; load them once
         * with two aligned 32-bit words so the tt loop below does zero
         * global K loads. */
        const unsigned u_off = (unsigned)((u % (KG / KU)) * 6);
        const unsigned ab = u_off & ~3u;
        uint64_t kbits[8];
        for (int k = 0; k < 8; ++k) {
            const uint8_t *row = kt + (size_t)(lane * 8 + k) * K_ROW_BYTES;
            uint32_t w0 = *(const uint32_t *)(row + ab);
            uint32_t w1 = *(const uint32_t *)(row + ab + 4);
            kbits[k] = ((uint64_t)w0 | ((uint64_t)w1 << 32)) >> ((u_off & 3u) * 8u);
        }
        /* tokens [0, sink_len) live exactly in K4: skip them here so the
         * token loop below is branch-free and unrollable. */
        const int tt0 = (sink_len > u * KU) ? (int)(sink_len - u * KU) : 0;
        /* stage this unit's 16 V rows (contiguous) + per-token meta once */
        {
            uint32_t *dst = (uint32_t *)svt[w];
            const uint32_t *src = (const uint32_t *)(vt + (size_t)lt0 * V_ROW_BYTES);
            for (int i = lane; i < KU * V_ROW_BYTES / 4; i += 32) dst[i] = src[i];
            if (lane < KU) {
                svm[w][0][lane] = kmt[2 * KD + lt0 + lane];
                svm[w][1][lane] = vmt[lt0 + lane];
                svm[w][2][lane] = vmt[KG + lt0 + lane];
            }
            __syncwarp();
        }
        const unsigned vab = ((unsigned)lane * 24u) >> 3 & ~3u;
        const unsigned vsh = (unsigned)lane * 24u - (vab << 3);
        const uint8_t *svp = svt[w];
        for (int tt = tt0; tt < KU; ++tt) {
            const float ksc = dkv_h2f(svm[w][0][tt]);
            const float v1 = dkv_h2f(svm[w][1][tt]), v2 = dkv_h2f(svm[w][2][tt]);
            /* the lane's 8 V codes are 24 consecutive bits: two aligned words */
            const uint8_t *vp = svp + (size_t)tt * V_ROW_BYTES;
            const uint64_t vv = (uint64_t)*(const uint32_t *)(vp + vab)
                              | ((uint64_t)*(const uint32_t *)(vp + vab + 4) << 32);
            /* Fuse the K dequant into the four per-head dot partials; keep
             * only the shared V dequant in registers. Dropping the old
             * ksv[8] live array frees ~8 registers/thread, so at the
             * __launch_bounds__(256, 2) budget ptxas fits everything in
             * exactly 128 regs with 0 spills (measured on sm_89, and
             * 13% faster at T=131072 than the 80-reg 3-blocks/SM
             * variant, whose state arrays spilled 208 B/thread).
             * (ka/kb/vs3 stay per-unit constants; vsv is reused by all
             * four Nw updates so it is not recomputed per head.) */
            float part[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int k = 0; k < 8; ++k) {
                const float kvv = ((float)((kbits[k] >> (3 * tt)) & 7u) * ka[k] + kb[k]) * ksc;
                part[0] += srot[0][k][lane] * kvv;
                part[1] += srot[1][k][lane] * kvv;
                part[2] += srot[2][k][lane] * kvv;
                part[3] += srot[3][k][lane] * kvv;
            }
            float vsv[8];
            for (int k = 0; k < 8; ++k)
                vsv[k] = ((float)((vv >> (vsh + 3 * k)) & 7u) * v1 + v2) * vs3[k];
            for (int h = 0; h < 4; ++h) {
                float s = warp_sum(part[h]) * scaling;
                /* branch-free online softmax, one expf per token per head
                 * on the no-update path: with m2 = max(mw, s), the rescale
                 * factor expf(mw - m2) is exactly 1 when s <= mw and the
                 * old update's expf(s - mw) is exactly 1 when s > mw, so
                 * both paths reduce to the same arithmetic the branchy
                 * version performed; umass shares the weight and umax
                 * keeps the freeze-time max for K2b. Branchless so the
                 * token loop pipelines (no warp-divergent control flow). */
                const float m2 = fmaxf(mw[h], s);
                const float fr = expf(mw[h] - m2);
                const float e = expf(s - m2);
                mw[h] = m2;
                lw[h] = lw[h] * fr + e;
                for (int k = 0; k < 8; ++k) Nw[h][k] = Nw[h][k] * fr + e * vsv[k];
                /* per-unit online softmax -> umass/umax snapshot */
                const float m2l = fmaxf(mloc[h], s);
                const float frl = expf(mloc[h] - m2l);
                mloc[h] = m2l;
                aloc[h] = aloc[h] * frl + expf(s - m2l);
            }
        }
        float *ub = umass + (size_t)(kv * 4) * ustride + u;
        float *mb = umax + (size_t)(kv * 4) * ustride + u;
        for (int h = 0; h < 4; ++h) {
            ub[(size_t)h * ustride] = aloc[h];
            mb[(size_t)h * ustride] = mloc[h];
        }
    }
    /* reduce the 8 warps' partial (m, l, num) and write split sp's partial */
    if (lane == 0)
        for (int h = 0; h < 4; ++h) {
            sm[w][h] = mw[h];
            sl[w][h] = lw[h];
        }
    __syncthreads();
    if (tid == 0)
        for (int h = 0; h < 4; ++h) {
            float m = -1e30f;
            for (int i = 0; i < 8; ++i) if (sm[i][h] > m) m = sm[i][h];
            smfin[h] = m;
        }
    __syncthreads();
    /* sN holds one head at a time (8 KB instead of 32 KB): stage head h,
     * reduce it, then sync before the next head overwrites it. */
    for (int h = 0; h < 4; ++h) {
        for (int k = 0; k < 8; ++k) sN[w][lane * 8 + k] = Nw[h][k];
        __syncthreads();
        float *p = ws + ((size_t)(kv * 4 + h) * S + sp) * DKV_WS_STRIDE;
        float mf = smfin[h];
        float l = 0.0f;
        for (int i = 0; i < 8; ++i) l += sl[i][h] * expf(sm[i][h] - mf);
        if (tid == 0) {
            p[0] = mf;
            p[1] = l;
        }
        float n = 0.0f;
        for (int i = 0; i < 8; ++i) n += sN[i][tid] * expf(sm[i][h] - mf);
        p[2 + tid] = n;
        __syncthreads();
    }
}

/* ------------------------------------------------------------------------- */
/* K2b: merge the S split partials into the final (m, l, num), normalize     */
/* umass into the final max space, aggregate the 4 query heads and run the   */
/* stable top-`sel` selection (largest aggregate, ties -> lower unit id) by  */
/* iterative argmax extraction over the shared sagg[] array.                */
/* grid=HK, block=256.                                                       */
/* ------------------------------------------------------------------------- */
__global__ void dkv_k_score_merge_select(    float *mstat, float *num, float *umass, const float *umax, const float *ws,    int32_t *selected, int sel, int64_t n_units, int64_t ustride, int S,    int sink_len){
    extern __shared__ float sagg[];
   /* n_units aggregated masses (host-sized) */    __shared__ float sval[256];
    __shared__ int64_t sid[256];
    const int kv = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    const int64_t sink_units = ((int64_t)sink_len + KU - 1) / KU;
    /* merge the S split partials per query head (warps 0-3). S can exceed the
     * warp width (up to DKV_SPLIT_MAX), so stride sp by 32 per lane. */    if (w < 4) {
        const float *wb = ws + (size_t)(kv * 4 + w) * S * DKV_WS_STRIDE;
        float M = -1e30f;
        for (int sp = lane; sp < S; sp += 32)
            M = fmaxf(M, wb[(size_t)sp * DKV_WS_STRIDE]);
        M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 16));
        M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
        M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 4));
        M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 2));
        M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 1));
        float lf = 0.0f;
        for (int sp = lane; sp < S; sp += 32)
            lf += wb[(size_t)sp * DKV_WS_STRIDE + 1]
                * expf(wb[(size_t)sp * DKV_WS_STRIDE] - M);
        lf = warp_sum(lf);
        float Nf[8];
        for (int k = 0; k < 8; ++k) Nf[k] = 0.0f;
        /* one pass over the splits: lanes read consecutive floats of each
         * slot (coalesced), the rescale expf is computed once per split
         * instead of once per (split, channel), and the 8 per-lane sums
         * form independent FADD chains. Per-channel accumulation order
         * over splits is unchanged. */
        for (int s2 = 0; s2 < S; ++s2) {
            const float *wb2 = wb + (size_t)s2 * DKV_WS_STRIDE;
            const float e2 = expf(wb2[0] - M);
            for (int k = 0; k < 8; ++k) Nf[k] += wb2[2 + lane * 8 + k] * e2;
        }
        if (lane == 0) {
            mstat[(size_t)(kv * 4 + w) * 2 + 0] = M;
            mstat[(size_t)(kv * 4 + w) * 2 + 1] = lf;
        }
        for (int k = 0;
 k < 8;
 ++k)            num[(size_t)(kv * 4 + w) * KD + lane * 8 + k] = Nf[k];
    }
    __syncthreads();
    /* normalize umass into the per-head final max space (K4's invariant) and     * aggregate over the 4 heads; materialised once in shared memory. */    float Mh[4], Zh[4];
    for (int h = 0;
 h < 4;
 ++h) {
        Mh[h] = mstat[(size_t)(kv * 4 + h) * 2 + 0];
        Zh[h] = mstat[(size_t)(kv * 4 + h) * 2 + 1];
    }
    for (int64_t u = tid;
 u < n_units;
 u += blockDim.x) {
        float agg = 0.0f;
        for (int h = 0;
 h < 4;
 ++h) {
            size_t idx = (size_t)(kv * 4 + h) * ustride + u;
            float uw = umass[idx] * expf(umax[idx] - Mh[h]);
            umass[idx] = uw;
            agg += uw / (Zh[h] > 0.0f ? Zh[h] : 1.0f);
        }
        sagg[u] = agg;
    }
    __syncthreads();
    /* units overlapping the exact sink [0, sink_len) are excluded from the     * top-`sel`: their tokens are scored exactly by K4, so selecting them     * would double-count (shadow correction on top of the exact sink). */        /* top-`sel` selection (largest aggregate, ties -> lower unit id) by
     * iterative argmax extraction. The old block-wide tree needed 10
     * __syncthreads per rank (measured ~4.7 ms at 131K context); this
     * version reduces within warps by shuffles and syncs the block twice
     * per rank. */
    for (int r = 0; r < sel; ++r) {
        float bv = -1e30f;
        int64_t bid = -1;
        for (int64_t u = sink_units + tid; u < n_units; u += blockDim.x) {
            float v = sagg[u];
            if (v > bv || (v == bv && bid >= 0 && u < bid)) {
                bv = v;
                bid = u;
            }
        }
        /* warp-level argmax over the lanes' candidates */
        for (int off = 16; off > 0; off >>= 1) {
            float v2 = __shfl_down_sync(0xffffffffu, bv, off);
            int64_t id2 = __shfl_down_sync(0xffffffffu, bid, off);
            if (v2 > bv || (v2 == bv && bid >= 0 && id2 < bid)) {
                bv = v2;
                bid = id2;
            }
        }
        if (lane == 0) {
            sval[w] = bv;
            sid[w] = bid;
        }
        __syncthreads();
        /* warp 0 folds the 8 warp-bests; ties -> lower unit id */
        if (w == 0) {
            float v = (lane < 8) ? sval[lane] : -1e30f;
            int64_t id = (lane < 8) ? sid[lane] : -1;
            for (int off = 4; off > 0; off >>= 1) {
                float v2 = __shfl_down_sync(0xffffffffu, v, off);
                int64_t id2 = __shfl_down_sync(0xffffffffu, id, off);
                if (v2 > v || (v2 == v && id >= 0 && id2 < id)) {
                    v = v2;
                    id = id2;
                }
            }
            if (lane == 0) {
                sval[8] = v;
                sid[8] = id;
                if (v <= -1e29f) {
                    /* fewer than sel candidates remain: park a loser so
                    * every thread breaks after the barrier */
                } else {
                    selected[(size_t)kv * sel + r] = (int32_t)id;
                    sagg[id] = -1e30f;
                }
            }
        }
        __syncthreads();
        if (sval[8] <= -1e29f) break;
    }
}
/* K3: ring gather. grid=(HK*SEL), block=128, 4096 B per unit, zero-copy.    */
/* ------------------------------------------------------------------------- */
__global__ void dkv_k_ring_gather(    const int32_t *selected,    const uint8_t *refine_lyr, int64_t n_tiles, int64_t tile_stride,    uint8_t *ring_lyr, uint32_t *tag, uint32_t *epoch, int32_t *clockp,    uint8_t **stage_ptr, uint8_t *stage_shadow,    int sel, int ring_units, uint32_t cur_epoch, int64_t valid_len, unsigned flags){
    const int kv = blockIdx.x / sel, si = blockIdx.x % sel;
    const int tid = threadIdx.x;
    const int64_t u = selected[(size_t)kv * sel + si];
    /* an unfilled rank (n_units < sel, e.g. after rollback) is -1 */    if (u < 0) {
 stage_ptr[(size_t)blockIdx.x] = NULL;
 stage_shadow[(size_t)blockIdx.x] = 1;
 return;
 }
    const int64_t token0 = u * KU;
    if (token0 + KU > valid_len) {
        stage_ptr[(size_t)blockIdx.x] = NULL;
 stage_shadow[(size_t)blockIdx.x] = 1;
 return;
    }
    const int64_t tile = token0 / KG;
    const int lu = (int)(token0 % KG) / KU;
    const size_t off = ((size_t)kv * (size_t)tile_stride + (size_t)tile) * REFINE_TILE_BYTES                       + (size_t)lu * REFINE_UNIT_BYTES;
    /* one ring table per KV head: slot = kv * ring_units + (unit_id % ring_units).     * Cross-head collisions are impossible by construction; within a head only     * the ring wrap can alias, and the tag/epoch stamp below rejects it. */    const uint32_t uk = (uint32_t)(token0 / KU);
    uint32_t h = (uint32_t)kv * (uint32_t)ring_units + uk % (uint32_t)ring_units;
    uint8_t *slot = ring_lyr + (size_t)h * REFINE_UNIT_BYTES;
    if (!(tag[h] == uk && epoch[h] == cur_epoch)) {
        for (int i = tid * 16;
 i < REFINE_UNIT_BYTES;
 i += blockDim.x * 16) {
            *(uint4 *)(slot + i) = *(const uint4 *)(refine_lyr + off + i);
        }
        __syncthreads();
        if (tid == 0) {
 tag[h] = uk;
 epoch[h] = cur_epoch;
 atomicAdd((unsigned int *)clockp, 1u);
 }
    }
    (void)flags;
   /* DKV_LATE: shadow fallback is always graceful via stage_ptr */    stage_ptr[(size_t)blockIdx.x] = slot;
    stage_shadow[(size_t)blockIdx.x] = 0;
}
/* ------------------------------------------------------------------------- */
/* K4: refined attend (StrataFlux Eq. 8), split-K two-stage.                  */
/*                                                                           */
/* 4a dkv_k_refined_split: grid=(16, HK), block=256 (8 warps). Split s        */
/*    scores selected unit ranks [s*8, (s+1)*8) as Eq. 8 deltas              */
/*    (l_delta = sum(er - es), num_delta = sum(er*v_ref - es*v_sh)); warps   */
/*    4-7 score the exact tokens: split 0 the exact sink [0,sink_t), and     */
/*    every split s a contiguous 1/16th slice of the exact tail              */
/*    [tail_start,t_end) (K4 exact-tail split-K: the old serial scan of      */
/*    the whole tail on warps 4-7 of split 0 alone measured 4.2-7.5 ms at    */
/*    a 1024-token tail; a 1/16th slice per split cuts it to ~1.5 ms).       */
/*    Every (kv, q-head, split) owns one workspace slot [m, l, num[KD]]      */
/*    (K2 split-K layout): slot s = split s delta partial, slots 16..31 =    */
/*    the exact partials of splits 0..15 (DKV_SPLIT_MAX=128, so slots       */
/*    16..31 already exist in split_ws; a split with no exact tokens        */
/*    leaves its slot zeroed, which contributes exp(0-M)*0 = 0 in the       */
/*    merge). Local-max online softmax: each partial carries its own m;     */
/*    the merge rescales every slot by exp(m - M).                          */
/* 4b dkv_k_refined_merge: grid=HK, block=256 (warps 0-3 = query heads).     */
/*    Merge base (mstat, num) + all 32 partials, divide by total l, final    */
/*    O * H^T FWHT into out[(kv*4+w)*KD + j].                                */
/* ------------------------------------------------------------------------- */
__global__ void dkv_k_refined_split(
    const uint8_t *base_lyr, int64_t tile_stride, int n_kv,
    uint8_t **stage_ptr, const int32_t *selected, int sel,
    const float *qrot, const void *q, int q_dt,
    const void *sink_kv, const void *tail_kv, int kv_dt,
    int64_t sink_t, int64_t tail_start, int64_t t_end,
    float scaling, float *ws){
    const int kv = blockIdx.y;
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    const int c0 = lane * 8;
    if (w < 4) {
        /* Eq. 8 delta partial over this split's selected unit ranks: 8
         * ranks per split, 16 splits cover the full top-sel of 128. */
        float *slot = ws + ((size_t)(kv * 4 + w) * DKV_SPLIT_MAX + s) * DKV_WS_STRIDE;
        float qr[8];
        for (int k = 0; k < 8; ++k) qr[k] = qrot[(size_t)(kv * 4 + w) * KD + c0 + k];
        float m_run = -1e30f, l_run = 0.0f, nd[8];
        for (int k = 0; k < 8; ++k) nd[k] = 0.0f;
        int si_end = (s + 1) * 8;
        if (si_end > sel) si_end = sel;
        for (int si = s * 8; si < si_end; ++si) {
            int64_t u = selected[(size_t)kv * sel + si];
            if (u < 0) continue;
            int64_t token0 = u * KU;
            if (token0 + KU > t_end) continue;
            const uint8_t *unit = stage_ptr[(size_t)(kv * sel + si)];
            if (!unit) continue;
            /* shadowed rank: keep the K2 shadow weight */
            int64_t tile = token0 / KG;
            const uint8_t *kt = base_lyr + ((size_t)kv * (size_t)tile_stride + (size_t)tile) * BASE_TILE_BYTES;
            const uint16_t *kmt = (const uint16_t *)(kt + K_CODES_BYTES);
            const uint8_t *vt = kt + K_CODES_BYTES + K_META_BYTES;
            const uint16_t *vmt = (const uint16_t *)(vt + V_CODES_BYTES);
            float ksc[8], kzp[8], vch[8];
            for (int k = 0; k < 8; ++k) {
                int c = c0 + k;
                ksc[k] = dkv_h2f(kmt[c]);
                kzp[k] = dkv_h2f(kmt[KD + c]);
                vch[k] = dkv_h2f(vmt[2 * KG + c]);
            }
            /* Hoist the unit's 16 K base codes per channel (48 contiguous
             * bits at byte offset (token0 % KG)/KU * 6) out of the tt loop:
             * two aligned 32-bit words per channel, zero K loads inside. */
            const unsigned u_off = (unsigned)((token0 % KG) / KU) * 6u;
            const unsigned ab = u_off & ~3u;
            uint64_t kbits[8];
            for (int k = 0; k < 8; ++k) {
                const uint8_t *row = kt + (size_t)(c0 + k) * K_ROW_BYTES;
                uint32_t w0 = *(const uint32_t *)(row + ab);
                uint32_t w1 = *(const uint32_t *)(row + ab + 4);
                kbits[k] = ((uint64_t)w0 | ((uint64_t)w1 << 32)) >> ((u_off & 3u) * 8u);
            }
            /* Hoist the rank's K refine nibbles: 8 bytes per channel, 8-byte
             * aligned -> one 64-bit load per channel, zero refine byte
             * loads inside the tt loop. */
            uint64_t kref[8];
            for (int k = 0; k < 8; ++k)
                kref[k] = *(const uint64_t *)(unit + (size_t)(c0 + k) * 8);
            int lt = (int)(token0 % KG);
            for (int tt = 0; tt < KU; ++tt, ++lt) {
                float kst = dkv_h2f(kmt[2 * KD + lt]);
                float vsc = dkv_h2f(vmt[lt]);
                float vzp = dkv_h2f(vmt[KG + lt]);
                /* the lane's 8 V base codes: 24 consecutive bits, two words */
                const uint8_t *vp = vt + (size_t)lt * V_ROW_BYTES;
                const unsigned vab = ((unsigned)lane * 24u) >> 3 & ~3u;
                const unsigned vsh = (unsigned)lane * 24u - (vab << 3);
                const uint64_t vv = (uint64_t)*(const uint32_t *)(vp + vab)
                                  | ((uint64_t)*(const uint32_t *)(vp + vab + 4) << 32);
                /* the lane's 8 V refine nibbles for this token: one word */
                const uint32_t wv = *(const uint32_t *)(unit + REFINE_UNIT_BYTES / 2
                                                       + (size_t)tt * 128 + (size_t)(c0 >> 1));
                float ps = 0.0f, pr = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    float q3 = (float)((kbits[k] >> (3 * tt)) & 7u);
                    unsigned kr = (unsigned)(kref[k] >> ((tt >> 1) * 8 + ((tt & 1) << 2))) & 0xfu;
                    float qf = (q3 - 0.5f + ((float)kr + 0.5f) / 16.0f);
                    ps += qr[k] * ((q3 * ksc[k] + kzp[k]) * kst);
                    pr += qr[k] * ((qf * ksc[k] + kzp[k]) * kst);
                }
                float ls = warp_sum(ps) * scaling;
                float lr = warp_sum(pr) * scaling;
                float mc = ls > lr ? ls : lr;
                if (mc > m_run) {
                    float f = expf(m_run - mc);
                    l_run *= f;
                    for (int k = 0; k < 8; ++k) nd[k] *= f;
                    m_run = mc;
                }
                float es = expf(ls - m_run), er = expf(lr - m_run);
                for (int k = 0; k < 8; ++k) {
                    float q3v = (float)((vv >> (vsh + 3 * k)) & 7u);
                    unsigned rv = (wv >> ((k >> 1) * 8 + ((k & 1) << 2))) & 0xfu;
                    float vs = (q3v * vsc + vzp) * vch[k];
                    float qfv = (q3v - 0.5f + ((float)rv + 0.5f) / 16.0f);
                    float vr = (qfv * vsc + vzp) * vch[k];
                    nd[k] += er * vr - es * vs;
                }
                l_run += er - es;
            }
        }
        if (lane == 0) {
            slot[0] = m_run;
            slot[1] = l_run;
        }
        for (int k = 0; k < 8; ++k) slot[2 + c0 + k] = nd[k];
    }
    else {
        /* exact partials: warp 4+h of split s owns q head h's share. Split 0
         * scores the whole exact sink [0,sink_t) into slot 16 (a few tokens,
         * done once); every split s scores a contiguous 1/16th slice of the
         * exact tail [tail_start,t_end) of q head h into slot 16+s (K4
         * exact-tail split-K). A split with no exact tokens leaves its slot
         * zeroed (m=0, l=0, num=0), which contributes exp(0-M)*0 = 0 in the
         * merge. */
        const int h = w - 4;
        float *slot = ws + ((size_t)(kv * 4 + h) * DKV_SPLIT_MAX + 16 + s) * DKV_WS_STRIDE;
        /* exact tokens are scored in the RAW space: raw q . raw K (the
         * FWHT-rotated qrot would dot a rotated q against unrotated K, which
         * is not <q,K>/sqrt(D)), and their V accumulates RAW (the exact
         * slots stay out of the merge's final FWHT, which only un-rotates
         * the base/refine parts' rotated-V space). */
        float qr[8];
        for (int k = 0; k < 8; ++k)
            qr[k] = load_dt(q, q_dt, (int64_t)(kv * 4 + h) * KD + c0 + k);
        float m_run = -1e30f, l_run = 0.0f, N[8];
        for (int k = 0; k < 8; ++k) N[k] = 0.0f;
        for (int pass = 0; pass < 2; ++pass) {
            int64_t a, b;
            const void *kvp;
            if (pass == 0) {
                /* the exact sink: scored once, by split 0 only */
                if (s != 0) continue;
                a = 0; b = sink_t; kvp = sink_kv;
            } else {
                /* this split's contiguous 1/16th slice of the exact tail */
                if (!tail_kv) continue;
                const int64_t tl = t_end - tail_start;
                const int64_t chunk = (tl + 15) / 16;
                a = tail_start + (int64_t)s * chunk;
                b = (a + chunk < t_end) ? a + chunk : t_end;
                if (a >= b) continue;
                kvp = tail_kv;
            }
            for (int64_t t = a; t < b; ++t) {
                int64_t lt = pass == 0 ? t : (t - tail_start);
                float part = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    int c = c0 + k;
                    float kvv = load_dt(kvp, kv_dt, (lt * 2 + 0) * (int64_t)n_kv * KD + (int64_t)kv * KD + c);
                    part += qr[k] * kvv;
                }
                float le = warp_sum(part) * scaling;
                if (le > m_run) {
                    float f = expf(m_run - le);
                    l_run *= f;
                    for (int k = 0; k < 8; ++k) N[k] *= f;
                    m_run = le;
                }
                float we = expf(le - m_run);
                for (int k = 0; k < 8; ++k) {
                    int c = c0 + k;
                    float vvv = load_dt(kvp, kv_dt, (lt * 2 + 1) * (int64_t)n_kv * KD + (int64_t)kv * KD + c);
                    N[k] += we * vvv;
                }
                l_run += we;
            }
        }
        if (lane == 0) {
            slot[0] = m_run;
            slot[1] = l_run;
        }
        for (int k = 0; k < 8; ++k) slot[2 + c0 + k] = N[k];
    }
}
__global__ void dkv_k_refined_merge(
    const float *mstat, const float *num, const float *ws,
    float scaling, float *out){
    const int kv = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    const int c0 = lane * 8;
    if (w >= 4) return;
    const int qi = kv * 4 + w;
    const float ms = mstat[(size_t)qi * 2 + 0];
    const float Zs = mstat[(size_t)qi * 2 + 1];
    const float *row = ws + (size_t)qi * DKV_SPLIT_MAX * DKV_WS_STRIDE;
    float M = ms;
    for (int s = 0; s < 32; ++s) {
        /* 0-15: unit-delta splits, 16-31: exact sink+tail split-K slices */
        float m = row[(size_t)s * DKV_WS_STRIDE];
        if (m > M) M = m;
    }
    float fac = expf(ms - M);
    float den = fac * Zs;
    /* slots 0-15 live in the base's rotated-V space (the final FWHT below
     * un-rotates them); the exact slots 16-31 (split 0's sink + each
     * split's 1/16th tail slice) are RAW V and are added after the
     * transform. */
    float N[8], E[8];
    for (int k = 0; k < 8; ++k) { N[k] = fac * num[(size_t)qi * KD + c0 + k]; E[k] = 0.0f; }
    for (int s = 0; s < 32; ++s) {
        const float *sl = row + (size_t)s * DKV_WS_STRIDE;
        float f = expf(sl[0] - M);
        den += f * sl[1];
        float *acc = s < 16 ? N : E;
        for (int k = 0; k < 8; ++k) acc[k] += f * sl[2 + c0 + k];
    }
    float rd = den != 0.0f ? 1.0f / den : 0.0f;
    for (int k = 0; k < 8; ++k) N[k] *= rd;
    /* O(D log D) in-register warp butterfly replaces the old O(D^2) hsign
     * dot product: out = scaling * H * N, written straight to global.
     * Stages h<8 pair k with k^h inside the lane's 8 registers (pairs are
     * enumerated by !(k & h), NOT by strides of 2h); stages h>=8 exchange
     * through __shfl_xor_sync with lane mask h/8. */
    for (int st = 0; st < 3; ++st) {
        const int h = 1 << st;
        for (int k = 0; k < 8; ++k) {
            if (k & h) continue;
            float a = N[k], b = N[k + h];
            N[k] = a + b;
            N[k + h] = a - b;
        }
    }
    for (int st = 3; st < 8; ++st) {
        const unsigned hm = 1u << (st - 3);
        for (int k = 0; k < 8; ++k) {
            float b = __shfl_xor_sync(0xffffffffu, N[k], hm);
            N[k] = (lane & hm) ? b - N[k] : N[k] + b;
        }
    }
    /* the base part needs the FWHT + scaling to come back to raw V; the
     * exact part is already raw V and only carries the softmax's 1/den. */
    for (int k = 0; k < 8; ++k) out[(size_t)qi * KD + lane * 8 + k] = N[k] * scaling + E[k] * rd;
}
/* ------------------------------------------------------------------------- */
/* Batched prefill.                                                          */
/*                                                                           */
/* 1 dkv_k_dequant_history_f16: grid=(t_count/KG, HK), block=256 (8 warps).  */
/*    One tile per block, one KV head per block row: warp w dequantizes unit  */
/*    w (16 tokens). Per token, each lane dequantizes its 8 channels of K and */
/*    V from the 3-bit codes (same values the K2 scorer reads), then the      */
/*    in-register warp butterfly (the scorer's own q rotation, H^T = H)       */
/*    un-rotates the tile's FWHT coefficients back to post-RoPE space and the */
/*    lanes write FP16 straight into the engine's gather layout              */
/*    (K and V both [HK][nkv][D], D contiguous per cell).                     */
/* 2 dkv_k_exact_f16: grid=(nkv, HK), block=KD. The exact rows: cells        */
/*    [0, sink_len) from the sink, [tail_start, t_end) from the tail (f32    */
/*    [tok][2][HK][D], K then V), [t_end, nkv) zeroed (the GEMMs' padding);  */
/*    cells [sink_len, tail_start) stay with the base dequant.               */
/* ------------------------------------------------------------------------- */
__global__ void dkv_k_dequant_history_f16(
    const uint8_t *base_lyr, int64_t tile_stride, int64_t t_begin, int64_t t_count,
    uint16_t *k_out, uint16_t *v_out, int64_t nkv){
    const int kv = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t tile = t_begin / KG + blockIdx.x;
    const uint8_t *bt = base_lyr + ((size_t)kv * (size_t)tile_stride + (size_t)tile) * BASE_TILE_BYTES;
    const uint16_t *kmt = (const uint16_t *)(bt + K_CODES_BYTES);
    const uint8_t *vrows = bt + K_CODES_BYTES + K_META_BYTES;
    const uint16_t *vmt = (const uint16_t *)(vrows + V_CODES_BYTES);
    __shared__ uint8_t svt[8][KU * V_ROW_BYTES];   /* the warp's unit: 16 V rows */
    __shared__ uint16_t svm[8][2][KU];             /* per-token V scale / zp */
    /* per-channel meta is constant across the tile's tokens */
    float ka[8], kb[8], vs3[8];
    for (int k = 0; k < 8; ++k) {
        const int c = lane * 8 + k;
        ka[k] = dkv_h2f(kmt[c]);
        kb[k] = dkv_h2f(kmt[KD + c]);
        vs3[k] = dkv_h2f(vmt[2 * KG + c]);
    }
    const int lt0 = w * KU;
    {
        uint32_t *dst = (uint32_t *)svt[w];
        const uint32_t *src = (const uint32_t *)(vrows + (size_t)lt0 * V_ROW_BYTES);
        for (int i = lane; i < KU * V_ROW_BYTES / 4; i += 32) dst[i] = src[i];
        if (lane < KU) {
            svm[w][0][lane] = vmt[lt0 + lane];
            svm[w][1][lane] = vmt[KG + lt0 + lane];
        }
        __syncwarp();
    }
    /* the unit's 16 K codes per channel: 48 contiguous bits, two aligned words */
    const unsigned u_off = (unsigned)w * 6u;
    const unsigned ab = u_off & ~3u;
    uint64_t kbits[8];
    for (int k = 0; k < 8; ++k) {
        const uint8_t *row = bt + (size_t)(lane * 8 + k) * K_ROW_BYTES;
        uint32_t w0 = *(const uint32_t *)(row + ab);
        uint32_t w1 = *(const uint32_t *)(row + ab + 4);
        kbits[k] = ((uint64_t)w0 | ((uint64_t)w1 << 32)) >> ((u_off & 3u) * 8u);
    }
    const float inv = 1.0f / sqrtf((float)KD);
    const int64_t cell0 = tile * KG + lt0;
    for (int tt = 0; tt < KU; ++tt) {
        const float ksc = dkv_h2f(kmt[2 * KD + lt0 + tt]);
        const float v1 = dkv_h2f(svm[w][0][tt]);
        const float v2 = dkv_h2f(svm[w][1][tt]);
        /* the lane's 8 V codes: 24 consecutive bits, two words */
        const uint8_t *vp = svt[w] + (size_t)tt * V_ROW_BYTES;
        const unsigned vab = ((unsigned)lane * 24u) >> 3 & ~3u;
        const unsigned vsh = (unsigned)lane * 24u - (vab << 3);
        const uint64_t vcode = (uint64_t)*(const uint32_t *)(vp + vab)
                             | ((uint64_t)*(const uint32_t *)(vp + vab + 4) << 32);
        float kvv[8], vvv[8];
        for (int k = 0; k < 8; ++k) {
            kvv[k] = ((float)((kbits[k] >> (3 * tt)) & 7u) * ka[k] + kb[k]) * ksc;
            vvv[k] = ((float)((vcode >> (vsh + 3 * k)) & 7u) * v1 + v2) * vs3[k];
        }
        /* inverse FWHT (H^T = H): stages 0..2 pair inside the lane's 8
         * registers, 3..7 across lanes; the layout comes back lanes-first. */
        for (int st = 0; st < 3; ++st) {
            const int h = 1 << st;
            for (int k = 0; k < 8; ++k) {
                if (k & h) continue;
                float a = kvv[k], b = kvv[k + h];
                kvv[k] = a + b; kvv[k + h] = a - b;
                a = vvv[k]; b = vvv[k + h];
                vvv[k] = a + b; vvv[k + h] = a - b;
            }
        }
        for (int st = 3; st < 8; ++st) {
            const unsigned hm = 1u << (st - 3);
            for (int k = 0; k < 8; ++k) {
                const float b = __shfl_xor_sync(0xffffffffu, kvv[k], hm);
                kvv[k] = (lane & hm) ? b - kvv[k] : kvv[k] + b;
                const float b2 = __shfl_xor_sync(0xffffffffu, vvv[k], hm);
                vvv[k] = (lane & hm) ? b2 - vvv[k] : vvv[k] + b2;
            }
        }
        uint16_t *kdst = k_out + ((size_t)kv * (size_t)nkv + (size_t)(cell0 + tt)) * KD;
        uint16_t *vdst = v_out + ((size_t)kv * (size_t)nkv + (size_t)(cell0 + tt)) * KD;
        for (int k = 0; k < 8; ++k) {
            kdst[lane * 8 + k] = dkv_f2h(kvv[k] * inv);
            vdst[lane * 8 + k] = dkv_f2h(vvv[k] * inv);
        }
    }
}

__global__ void dkv_k_exact_f16(
    const float *sink_kv, const float *tail_kv, int64_t sink_len, int64_t tail_start,
    int64_t t_end, int64_t nkv, int hk, uint16_t *k_out, uint16_t *v_out){
    const int64_t cell = blockIdx.x;
    const int kv = blockIdx.y;
    const int d = threadIdx.x;
    bool write = false;
    int64_t off = 0;
    const float *src = nullptr;
    if (cell < sink_len) {
        src = sink_kv; off = cell; write = true;
    } else if (cell >= tail_start && cell < t_end) {
        src = tail_kv; off = cell - tail_start; write = true;
    }
    if (!write) return;   /* [sink_len, tail_start): the dequant kernel owns it */
    const int64_t row = 2 * (int64_t)hk * KD;
    k_out[((size_t)kv * (size_t)nkv + (size_t)cell) * KD + d] = dkv_f2h(src[off * row + (int64_t)kv * KD + d]);
    v_out[((size_t)kv * (size_t)nkv + (size_t)cell) * KD + d] = dkv_f2h(src[off * row + (int64_t)(hk + kv) * KD + d]);
}

/* ------------------------------------------------------------------------- */
/* host ABI                                                                   */
/* ------------------------------------------------------------------------- */
static int64_t ceil_div(int64_t a, int64_t b) {
 return (a + b - 1) / b;
 }
const char *dkv_status_str(dkv_status st){
    switch (st) {
    case DKV_OK: return "ok";
    case DKV_EINVAL: return "invalid argument";
    case DKV_ENOMEM: return "out of memory";
    case DKV_ECUDA: return "cuda error";
    case DKV_ESTATE: return "bad state";
    }
    return "unknown";
}
dkv_status dkv_init(const dkv_config *cfg, dkv_core **out){
    if (!cfg || !out) return DKV_EINVAL;
    if (cfg->head_dim != KD || cfg->group != KG || cfg->unit != KU) return DKV_EINVAL;
    if (cfg->n_layers <= 0 || cfg->n_kv != 4 || cfg->n_q != 16) return DKV_EINVAL;
    if (cfg->max_ctx <= 0 || cfg->ring_units <= 0 || cfg->pages_per_sel <= 0) return DKV_EINVAL;
    dkv_core *c = (dkv_core *)calloc(1, sizeof *c);
    if (!c) return DKV_ENOMEM;
    c->cfg = *cfg;
    c->L = cfg->n_layers;
 c->HK = cfg->n_kv;
 c->HQ = cfg->n_q;
    c->QG = cfg->n_q / cfg->n_kv;
 c->SEL = cfg->pages_per_sel;
    c->RING = cfg->ring_units;
 c->dev = cfg->device;
    c->max_tiles = ceil_div(cfg->max_ctx, KG);
    c->n_units_max = c->max_tiles * (KG / KU);
    c->epoch = 1;
 c->valid_len = 0;
    size_t base = (size_t)c->L * c->HK * (size_t)c->max_tiles * BASE_TILE_BYTES;
    size_t refine = (size_t)c->L * c->HK * (size_t)c->max_tiles * REFINE_TILE_BYTES;
    if (cudaSetDevice(cfg->device) != cudaSuccess) {
 free(c);
 return DKV_ECUDA;
 }
    if (cudaStreamCreate(&c->stream) != cudaSuccess) {
 free(c);
 return DKV_ECUDA;
 }
    c->owns_stream = 1;
    dkv_status st = DKV_OK;
    if (cudaMalloc((void **)&c->base, base) != cudaSuccess) st = DKV_ENOMEM;
    /* one ring table per KV head: HK * RING slots per layer. */    if (st == DKV_OK && cudaMalloc((void **)&c->ring, (size_t)c->L * c->HK * c->RING * REFINE_UNIT_BYTES) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->ring_tag, (size_t)c->L * c->HK * c->RING * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->ring_epoch, (size_t)c->L * c->HK * c->RING * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->ring_clock, (size_t)c->L * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->stage_ptr, (size_t)c->L * c->HK * c->SEL * sizeof(void *)) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->stage_shadow, (size_t)c->L * c->HK * c->SEL) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->mstat, (size_t)c->L * c->HK * c->HQ * 2 * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->num, (size_t)c->L * c->HK * c->HQ * KD * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->qrot, (size_t)c->L * c->HK * c->HQ * KD * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->umass, (size_t)c->L * c->HK * 4 * c->n_units_max * 4) != cudaSuccess) st = DKV_ENOMEM;
    /* K2 split-K scratch: per (KV head, query head, split) (m, l, num) plus a     * umass-shaped per-unit max buffer for the merge pass. */    if (st == DKV_OK && cudaMalloc((void **)&c->split_ws, (size_t)c->HK * 4 * DKV_SPLIT_MAX * DKV_WS_STRIDE * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->umax, (size_t)c->L * c->HK * 4 * c->n_units_max * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->selected, (size_t)c->L * c->HK * c->SEL * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->tile_epoch, (size_t)c->L * c->HK * c->max_tiles * 4) != cudaSuccess) st = DKV_ENOMEM;
    /* K1 batched-prefill scratch: 2 kinds * DKV_K1_PAIRS slices of KD*KG float. */
    if (st == DKV_OK && cudaMalloc((void **)&c->k1_scratch,
            (size_t)2 * DKV_K1_PAIRS * KD * KG * sizeof(float)) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK) {
        size_t bytes = cfg->pinned_refine_bytes ? cfg->pinned_refine_bytes : refine;
        if (cudaHostAlloc((void **)&c->refine_host, bytes, cudaHostAllocMapped) != cudaSuccess) st = DKV_ENOMEM;
        else if (cudaHostGetDevicePointer((void **)&c->refine_dev, c->refine_host, 0) != cudaSuccess) st = DKV_ENOMEM;
    }
    if (st != DKV_OK) {
 dkv_free(c);
 return st;
 }
    /* Opt in to every dynamic shared-memory size the decode/prefill path can
     * ever ask for, ONCE, here. Doing it per call (the old code) makes the
     * very first dkv_decode_step / dkv_prefill_encode_tile fail inside a
     * CUDA Graph capture, because cudaFuncSetAttribute is a host call.
     * dkv_decode_step now issues only async memsets + kernel launches so a
     * caller can capture it directly. */
    {
        size_t k1_shared = (size_t)KD * sizeof(float) +
                           4 * (size_t)KG * sizeof(float) +
                           (size_t)KD * KG + (size_t)KD +
                           (size_t)(KD / 32) * KD * sizeof(float) +
                           (size_t)(KD / 32) * sizeof(float);
        if (cudaFuncSetAttribute((const void *)&dkv_k_encode_tile,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)k1_shared) != cudaSuccess) {
  dkv_free(c);
  return DKV_ECUDA;
  }
        size_t sel_dyn = (size_t)c->n_units_max * sizeof(float);
        if (cudaFuncSetAttribute((const void *)&dkv_k_score_merge_select,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)sel_dyn) != cudaSuccess) {
  dkv_free(c);
  return DKV_ECUDA;
  }
    }
    cudaMemsetAsync(c->ring_tag, 0xff, (size_t)c->L * c->HK * c->RING * 4, c->stream);
    cudaMemsetAsync(c->ring_epoch, 0, (size_t)c->L * c->HK * c->RING * 4, c->stream);
    cudaMemsetAsync(c->ring_clock, 0, (size_t)c->L * 4, c->stream);
    cudaMemsetAsync(c->selected, 0xff, (size_t)c->L * c->HK * c->SEL * 4, c->stream);
    cudaMemsetAsync(c->tile_epoch, 0, (size_t)c->L * c->HK * c->max_tiles * 4, c->stream);
    cudaMemsetAsync(c->umass, 0, (size_t)c->L * c->HK * 4 * c->n_units_max * 4, c->stream);
    cudaMemsetAsync(c->stage_shadow, 0, (size_t)c->L * c->HK * c->SEL, c->stream);
    if (cudaStreamSynchronize(c->stream) != cudaSuccess) {
 dkv_free(c);
 return DKV_ECUDA;
 }
    *out = c;
    return DKV_OK;
}
void dkv_free(dkv_core *c){
    if (!c) return;
    if (c->owns_stream && c->stream) cudaStreamDestroy(c->stream);
    cudaFree(c->base);
 cudaFree(c->ring);
 cudaFree(c->ring_tag);
    cudaFree(c->ring_epoch);
 cudaFree(c->ring_clock);
    cudaFree(c->stage_ptr);
 cudaFree(c->stage_shadow);
    cudaFree(c->mstat);
 cudaFree(c->num);
 cudaFree(c->qrot);
 cudaFree(c->umass);
    cudaFree(c->umax);
 cudaFree(c->split_ws);
    cudaFree(c->selected);
 cudaFree(c->tile_epoch);
    cudaFree(c->k1_scratch);
    if (c->refine_host) cudaFreeHost(c->refine_host);
    free(c);
}
dkv_status dkv_sync(dkv_core *c){
    if (!c) return DKV_EINVAL;
    if (cudaStreamSynchronize(c->stream) != cudaSuccess) return DKV_ECUDA;
    return DKV_OK;
}
void dkv_set_stream(dkv_core *c, void *cuda_stream){
    if (!c) return;
    if (c->owns_stream && c->stream) cudaStreamDestroy(c->stream);
    c->stream = (cudaStream_t)cuda_stream;
   /* NULL = legacy default stream */    c->owns_stream = 0;
}
static size_t k1_shared_bytes(void)
{
    /* sw[KD] f32, tok0/tok1/rtk/rr1[KG] f32, rc[KD*KG] u8, srow[KD] u8,
     * fbuf[(KD/32)*KD] f32, fres[KD/32] f32 = 44320 B (< 48 KB). */
    return (size_t)KD * sizeof(float) +
           4 * (size_t)KG * sizeof(float) +
           (size_t)KD * KG + (size_t)KD +
           (size_t)(KD / 32) * KD * sizeof(float) +
           (size_t)(KD / 32) * sizeof(float);
}

dkv_status dkv_prefill_encode_tile(dkv_core *c, int layer, int kv, int64_t tile,
                                   const void *k, const void *v, dkv_dt dt){
    if (!c || !k || !v) return DKV_EINVAL;
    if (layer < 0 || layer >= c->L || kv < 0 || kv >= c->HK) return DKV_EINVAL;
    if (tile < 0 || tile >= c->max_tiles) return DKV_EINVAL;
    /* One (tile, kv) pair: hk_batch == 1 keeps the caller's per-head
     * [KG][KD] buffers meaningful; scratch slice = kind*1 + 0. */
    size_t shared = k1_shared_bytes();
    dkv_k_encode_tile<<<dim3(2, 1), KD, shared, c->stream>>>(
        k, v, (int)dt,
        c->base + (size_t)layer * c->HK * c->max_tiles * BASE_TILE_BYTES,
        c->refine_dev + (size_t)layer * c->HK * c->max_tiles * REFINE_TILE_BYTES,
        c->max_tiles, (int)tile, kv, 1, c->k1_scratch);
    if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
    int64_t end = (tile + 1) * KG;
    if (end > c->valid_len) c->valid_len = end;
    return DKV_OK;
}

dkv_status dkv_prefill_encode_batch(dkv_core *c, int layer, int64_t tile_start,
                                    int n_tiles, const void *k_batch,
                                    const void *v_batch, dkv_dt dt){
    if (!c || !k_batch || !v_batch) return DKV_EINVAL;
    if (layer < 0 || layer >= c->L) return DKV_EINVAL;
    if (n_tiles <= 0 || tile_start < 0) return DKV_EINVAL;
    if (tile_start + n_tiles > c->max_tiles) return DKV_EINVAL;
    const int hk = c->HK;
    int chunk_tiles = DKV_K1_PAIRS / hk;      /* pairs = tiles * HK */
    if (chunk_tiles < 1) chunk_tiles = 1;
    const size_t esz = (dt == DKV_F32) ? sizeof(float) : sizeof(uint16_t);
    const size_t per_tile = (size_t)KG * hk * KD * esz;   /* tokens*HK*D */
    uint8_t *base_lyr = c->base
        + (size_t)layer * c->HK * c->max_tiles * BASE_TILE_BYTES;
    uint8_t *ref_lyr = c->refine_dev
        + (size_t)layer * c->HK * c->max_tiles * REFINE_TILE_BYTES;
    const size_t shared = k1_shared_bytes();
    for (int done = 0; done < n_tiles; done += chunk_tiles) {
        int nt = n_tiles - done;
        if (nt > chunk_tiles) nt = chunk_tiles;
        const void *kb = (const char *)k_batch + (size_t)done * per_tile;
        const void *vb = (const char *)v_batch + (size_t)done * per_tile;
        dkv_k_encode_tile<<<dim3(2, nt * hk), KD, shared, c->stream>>>(
            kb, vb, (int)dt, base_lyr, ref_lyr, c->max_tiles,
            (int)(tile_start + done), 0, hk, c->k1_scratch);
        if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
    }
    int64_t end = (tile_start + n_tiles) * KG;
    if (end > c->valid_len) c->valid_len = end;
    return DKV_OK;
}
dkv_status dkv_decode_step_impl(dkv_core *c, const dkv_step *s, cudaEvent_t ev[4]){
    if (!c || !s || !s->q || !s->out) return DKV_EINVAL;
    const int layer = s->layer;
    if (layer < 0 || layer >= c->L) return DKV_EINVAL;
    if (s->sink_len > 0 && !s->sink_kv) return DKV_EINVAL;
    int64_t t_end = s->t_end > 0 ? s->t_end : c->valid_len;
    /* tail_start == 0 is a real position (a short context covered entirely
     * by the exact tail), not "no tail given": only a NULL tail_kv means no
     * exact tail region. */
    int64_t tail_start = s->tail_kv ? s->tail_start : t_end;
    if (tail_start > t_end) tail_start = t_end;
    /* exact sink covers [0, sink_len) when requested; clamp so the regions     * partition [0, t_end): sink [0,sink_t), shadow [sink_t,tail_start),     * tail [tail_start,t_end). */    int64_t sink_t = s->sink_len > 0 ? s->sink_len : 0;
    if (sink_t > tail_start) sink_t = tail_start;
    int64_t n_units = tail_start / KU;
    if (n_units > c->n_units_max) n_units = c->n_units_max;
    int64_t n_tokens = tail_start;
    int64_t n_tiles = ceil_div(n_tokens, KG);
    if (n_tiles > c->max_tiles) n_tiles = c->max_tiles;
    const uint8_t *base_lyr = c->base + (size_t)layer * c->HK * (size_t)c->max_tiles * BASE_TILE_BYTES;
    float scaling = 1.0f / sqrtf((float)KD);
    size_t dyn = (size_t)n_units * sizeof(float);
    /* merge_select's dynamic-smem opt-in was raised to n_units_max in
     * dkv_init, so this path is a pure async launch sequence: no host sync,
     * no cudaFuncSetAttribute, and safe to capture in a CUDA Graph. */
    /* unfilled ranks must be a sentinel, not stale ids from an earlier (longer)     * decode: after rollback n_units can be < sel. */    cudaMemsetAsync(c->selected + (size_t)layer * c->HK * c->SEL, 0xff,                    (size_t)c->HK * c->SEL * 4, c->stream);
    if (ev) cudaEventRecord(ev[0], c->stream);
    cudaMemsetAsync(c->umass + (size_t)layer * c->HK * 4 * c->n_units_max, 0,                    (size_t)c->HK * 4 * c->n_units_max * 4, c->stream);
    /* umax must be per-step clean too: a merge reading beyond what this     * step's scorer wrote must never see stale (rolled-back) or garbage     * (fresh core) values. */    cudaMemsetAsync(c->umax + (size_t)layer * c->HK * 4 * c->n_units_max, 0,                    (size_t)c->HK * 4 * c->n_units_max * 4, c->stream);
    /* zero the split-K workspace every step: an empty slot is (m=0, l=0,     * num=0), which contributes exp(0-M)*0 = 0 in any merge, so a merge     * reading beyond the live split count can never pick up stale or     * garbage partials from an earlier step (nondeterminism seen at     * small T where S < DKV_SPLIT_MAX). */    cudaMemsetAsync(c->split_ws, 0, (size_t)c->HK * 4 * DKV_SPLIT_MAX * DKV_WS_STRIDE * 4, c->stream);
    /* K2 split-K: stage 2a scores tiles across S*HK blocks, stage 2b merges     * the split partials and runs the top-sel selection. */    int S = n_tiles < 1 ? 1 : (n_tiles < DKV_SPLIT_MAX ? (int)n_tiles : DKV_SPLIT_MAX);
    dkv_k_score_split<<<dim3(S, c->HK), 256, 0, c->stream>>>(        base_lyr, n_tiles, c->max_tiles, s->q, (int)s->q_dt, scaling, n_units, c->n_units_max,        (int)sink_t,        c->qrot + (size_t)layer * c->HK * c->HQ * KD,        c->umass + (size_t)layer * c->HK * 4 * c->n_units_max,        c->umax + (size_t)layer * c->HK * 4 * c->n_units_max,        c->split_ws);
    if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
    dkv_k_score_merge_select<<<c->HK, 256, dyn, c->stream>>>(        c->mstat + (size_t)layer * c->HK * c->HQ * 2,        c->num + (size_t)layer * c->HK * c->HQ * KD,        c->umass + (size_t)layer * c->HK * 4 * c->n_units_max,        c->umax + (size_t)layer * c->HK * 4 * c->n_units_max,        c->split_ws,        c->selected + (size_t)layer * c->HK * c->SEL, c->SEL,        n_units, c->n_units_max, S, (int)sink_t);
    if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
    if (ev) cudaEventRecord(ev[1], c->stream);
    dkv_k_ring_gather<<<c->HK * c->SEL, 128, 0, c->stream>>>(        c->selected + (size_t)layer * c->HK * c->SEL,        c->refine_dev + (size_t)layer * c->HK * c->max_tiles * REFINE_TILE_BYTES,        n_tiles, c->max_tiles,        c->ring + (size_t)layer * c->HK * c->RING * REFINE_UNIT_BYTES,        c->ring_tag + (size_t)layer * c->HK * c->RING,        c->ring_epoch + (size_t)layer * c->HK * c->RING,        c->ring_clock + (size_t)layer,        c->stage_ptr + (size_t)layer * c->HK * c->SEL,        c->stage_shadow + (size_t)layer * c->HK * c->SEL,        c->SEL, c->RING, c->epoch, c->valid_len, s->flags);
    if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
    if (ev) cudaEventRecord(ev[2], c->stream);
    /* K4 split-K: stage 4a writes per-split partials into the K2 split-K     * workspace (stream-ordered after K2), stage 4b merges and emits. */    dkv_k_refined_split<<<dim3(16, c->HK), 256, 0, c->stream>>>(        base_lyr, c->max_tiles, c->HK,        c->stage_ptr + (size_t)layer * c->HK * c->SEL,        c->selected + (size_t)layer * c->HK * c->SEL, c->SEL,        c->qrot + (size_t)layer * c->HK * c->HQ * KD, s->q, (int)s->q_dt,        s->sink_kv, s->tail_kv, (int)s->kv_dt,        sink_t, tail_start, t_end, scaling, c->split_ws);
    if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
    dkv_k_refined_merge<<<c->HK, 256, 0, c->stream>>>(        c->mstat + (size_t)layer * c->HK * c->HQ * 2,        c->num + (size_t)layer * c->HK * c->HQ * KD,        c->split_ws, scaling, (float *)s->out);
    if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
    if (ev) cudaEventRecord(ev[3], c->stream);
    return DKV_OK;
}
dkv_status dkv_decode_step(dkv_core *c, const dkv_step *s){
    return dkv_decode_step_impl(c, s, NULL);
}
dkv_status dkv_dequant_history_f16(dkv_core *c, int layer, int64_t t_begin,
                                   int64_t n_base_tokens, const float *sink_kv,
                                   const float *tail_kv, int64_t sink_len,
                                   int64_t tail_start, int64_t t_end,
                                   void *k_out, void *v_out, int64_t nkv){
    if (!c || !k_out || !v_out) return DKV_EINVAL;
    if (layer < 0 || layer >= c->L) return DKV_EINVAL;
    if (t_begin < 0 || n_base_tokens < 0) return DKV_EINVAL;
    if (t_begin % KG || n_base_tokens % KG) return DKV_EINVAL;
    if (t_begin + n_base_tokens > c->max_tiles * KG) return DKV_EINVAL;
    if (t_end < 0 || t_end > nkv) return DKV_EINVAL;
    if (sink_len < 0 || sink_len > tail_start || tail_start > t_end) return DKV_EINVAL;
    if (nkv > 0) {
        if (n_base_tokens > 0) {
            const uint8_t *base_lyr = c->base
                + (size_t)layer * c->HK * (size_t)c->max_tiles * BASE_TILE_BYTES;
            /* block=256 (8 warps, warp w dequantizes unit w of the tile); a
             * launch with block=c->HK left all but unit 0 stale in k_out. */
            dkv_k_dequant_history_f16<<<dim3((unsigned)(n_base_tokens / KG), c->HK), 256, 0, c->stream>>>(
                base_lyr, c->max_tiles, t_begin, n_base_tokens,
                (uint16_t *)k_out, (uint16_t *)v_out, nkv);
            if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
        }
        /* the exact rows and the GEMMs' zero padding only make sense over the
         * whole history (t_begin == 0); a tiled caller handles them itself.
         * grid=(nkv, HK): blockIdx.x = cell, blockIdx.y = KV head (the kernel
         * reads both); a 1-D launch left heads 1..3's exact cells stale. */
        if (t_begin == 0) {
            dkv_k_exact_f16<<<dim3((unsigned)nkv, c->HK), KD, 0, c->stream>>>(
                sink_kv, tail_kv, sink_len, tail_start, t_end, nkv, c->HK,
                (uint16_t *)k_out, (uint16_t *)v_out);
            if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
        }
    }
    return DKV_OK;
}
dkv_status dkv_dequant_base_f16(dkv_core *c, int layer, int64_t t_begin,
                                int64_t n_base_tokens, void *k_out, void *v_out,
                                int64_t nkv){
    if (!c || !k_out || !v_out) return DKV_EINVAL;
    if (layer < 0 || layer >= c->L) return DKV_EINVAL;
    if (t_begin < 0 || n_base_tokens < 0) return DKV_EINVAL;
    if (t_begin % KG || n_base_tokens % KG) return DKV_EINVAL;
    if (t_begin + n_base_tokens > c->max_tiles * KG) return DKV_EINVAL;
    if (nkv <= 0 || n_base_tokens == 0) return DKV_OK;
    const uint8_t *base_lyr = c->base
        + (size_t)layer * c->HK * (size_t)c->max_tiles * BASE_TILE_BYTES;
    dkv_k_dequant_history_f16<<<dim3((unsigned)(n_base_tokens / KG), c->HK), 256, 0, c->stream>>>(
        base_lyr, c->max_tiles, t_begin, n_base_tokens,
        (uint16_t *)k_out, (uint16_t *)v_out, nkv);
    if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
    return DKV_OK;
}
dkv_status dkv_rollback(dkv_core *c, int64_t new_len){
    if (!c || new_len < 0 || new_len > c->valid_len) return DKV_EINVAL;
    c->valid_len = new_len;
    c->epoch += 1;
    if (c->epoch == 0) c->epoch = 1;
    return DKV_OK;
}
int64_t dkv_valid_len(const dkv_core *c) {
 return c ? c->valid_len : 0;
 }
