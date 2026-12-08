/* SPDX-License-Identifier: Apache-2.0 */
/* dkv_kernels.cu - SFA16 CUDA core: the four kernels + host ABI. * * Fixed Phase-0 geometry (validated in dkv_init): G=128 tokens/tile, * D=256 head_dim, U=16 tokens/unit. Base = 3-bit KVarN + fp16 meta in VRAM; * refine = 4-bit nest4 in pinned Host RAM (mapped, zero-copy); ring in VRAM. * * GPU vs CPU parity: dkv_cpu.c is the bit-exact oracle. The GPU path uses an * FWHT rotation and fixed block-tree reductions, so it is expected to match * codes/meta except at rounding boundaries; the GPU gate is dequant relative * <= 1e-6 plus identical unit selection. Run dkv_bench.exe --gpu once the * device is free (Worker 3 owns the GPU during Phase 0 bring-up). */
#include "dkv_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* Phase 4 A1: the geometry kernels are templated on the head dimension. To
 * keep the Phase-3 D=256 path source-compatible (and byte-identical), the KD
 * token is made a C++ name that a `template<int KD>` parameter shadows: the
 * object-like K/V layout macros (K_CODES_BYTES, V_ROW_BYTES, ...) expand at
 * the use site and pick up the template parameter inside a kernel, while the
 * host ABI below still sees the D=256 Geometry used by the non-templated
 * helpers. REFINE_UNIT_BYTES becomes 16*D (K refine D*8 B + V refine 8*D B). */
#undef KD
#undef REFINE_UNIT_BYTES
static constexpr int KD = 256;             /* host-side Phase-3 default */
#define REFINE_UNIT_BYTES (16 * KD)

static __host__ __device__ constexpr int dkv_ct_log2(int v) { return v <= 1 ? 0 : 1 + dkv_ct_log2(v >> 1); }

/* log2-space raw-score softcap (A3): cap * tanh(raw/cap), raw = s2/log2(e).
 * When cap <= 0 the value is returned unchanged, which keeps the Phase-3
 * zero-softcap path bit-identical with no extra arithmetic on the result. */
static __device__ __forceinline__ float dkv_cap_log2(float s2, float cap)
{
    if (!(cap > 0.0f)) return s2;
    const float LOG2E = 1.4426950408889634f;
    return cap * tanhf((s2 / LOG2E) / cap) * LOG2E;
}
static __device__ __forceinline__ float dkv_cap_raw(float s, float cap)
{
    if (!(cap > 0.0f)) return s;
    return cap * tanhf(s / cap);
}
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
    if (dt == DKV_F16) return dkv_h2f(((const uint16_t *)p)[i]);
    return dkv_bf2f(((const uint16_t *)p)[i]);
}
/* decode-step derived quantities, computed from the device meta so a captured
 * graph replays correctly */
static __device__ __forceinline__ int64_t meta_n_units(const dkv_dev_meta *m, int64_t ustride){
    int64_t u = m->tail_start / KU;
    return u < ustride ? u : ustride;
}
static __device__ __forceinline__ int64_t meta_n_tiles(const dkv_dev_meta *m){
    return (m->tail_start + KG - 1) / KG;
}
template<int KD>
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
template<int KD>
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
        fwht_block<KD>(sw, tid);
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
            int ti = o / (KD / 2), cb = o % (KD / 2), t = u * KU + ti;
            refine[idx] = (uint8_t)((rc[(size_t)t * KD + 2 * cb] & 0x0f) |                                    ((rc[(size_t)t * KD + 2 * cb + 1] & 0x0f) << 4));
        }
    }
}
/* Two 3-bit codes -> one fp16x2 register in a single HADD2, with no LUT.
 * 0x6400 is 1024.0h and, at that exponent, one mantissa LSB is exactly 1.0,
 * so 0x6400|c is 1024+c for every c in 0..7; subtracting 1024.0h in half2
 * yields (c0, c1) bit-exactly. A divergent __constant__[code] lookup used to
 * replay the constant cache up to 8x per warp on these lanes. */
static __device__ __forceinline__ uint32_t dkv_c3_h2(uint32_t c0, uint32_t c1)
{
    uint32_t raw = 0x64006400u | (c0 & 7u) | ((c1 & 7u) * 65536u);
    __half2 h2 = __hsub2(*(const __half2 *)(&raw),
                         __floats2half2_rn(1024.0f, 1024.0f));
    return *(const uint32_t *)(&h2);
}
/* one m16n8k16 tensor-core step: D(16x8 f32) += A(16x16 f16) * B(16x8 f16) */
static __device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
/* ------------------------------------------------------------------------- */
/* K2a: split-K shadow scorer. grid=(S, HK), block=256 (8 warps). Each split */
/* owns a contiguous tile range; its 8 warps score the 8 units of the SAME   */
/* tile, so the tile's 24 KB (12 KB of 3-bit K codes + 12 KB of V codes) is   */
/* fetched ONCE per tile with fully coalesced word copies into shared memory  */
/* instead of the old per-lane 384-byte-strided gathers, which touched every  */
/* row twice and amplified L2 traffic ~6x (0% coalesced). The K copy lands in */
/* 52-byte padded rows so channel c = lane + 32*k maps to a distinct shared   */
/* bank per lane; the V copy needs no padding (each lane's 24 code bits are   */
/* one contiguous 64-bit slice).                                             */
/*                                                                           */
/* The K dot is algebraically factored per tile: q_ka[h][k] = qrot[h][c] *    */
/* kscale[c] (rebuilt per unit into registers) and q_kb[h] = warp_sum_k       */
/* qrot[h][c] * kzero[c] folded once per tile. The inner loop is then a plain */
/* FMA per (head, channel); the per-token dequant/scale disappears entirely.  */
/* V is factored the same way: the unit accumulates the raw weighted codes    */
/* (acc, plus the scalar v2_acc) and vs3[c] is folded in once per unit, so    */
/* the V inner loop is one FMA per (head, channel) too.                      */
/*                                                                           */
/* Both passes run in log2 space: one exp2f per (token, head) instead of      */
/* up to 4 expf, one online-softmax rescale per unit (mloc vs mw) instead of  */
/* one per token (99% of units do not rescale), and a unit whose weight is    */
/* below 2^-24 in all 4 heads skips its V accumulation entirely (that is     */
/* bit-neutral on diffuse data, where mloc ~ mw, so nothing is skipped).      */
/* mloc/mw are converted back to natural-log space on the way out (umax and   */
/* the split workspace), so K2b/K4 are unchanged and stay 100% compatible.    */
/* Per-warp online-softmax partials (m, l, num) are reduced in shared memory  */
/* and written to the split workspace as (m, l, num[KD]). umass is written    */
/* per unit in the unit-max normalization with that max in umax; K2b rescales */
/* both into the final max spaces.                                          */
/* ------------------------------------------------------------------------- */
template<int KD, bool CAP>
__global__ void __launch_bounds__(256, 2) dkv_k_score_split(
    const uint8_t *base_lyr, const dkv_dev_meta * meta, int64_t tile_stride,
    const void *q, int q_dt, float scaling,
    int64_t ustride,
    float *qrot, float *umass, float *umax, float *ws,
    int G, int head_base, float logit_softcap){
    const int64_t n_tiles  = meta_n_tiles(meta);
    const int64_t n_units  = meta_n_units(meta, ustride);
    const int     sink_len = meta->sink_len;
    __shared__ float sq[4 * KD];
    __shared__ float srot[4][KD];      /* [head][channel]: h<8 staged, h>=8 shfl */
    __shared__ float sm[8][4], sl[8][4], smfin[4];
    /* Both tile halves are prefetched together so one DRAM latency covers
     * 24 KB instead of paying a second latency per unit in Pass 2. The
     * post-loop cross-warp reduction reuses the K tile slot for sN. */
    __shared__ union {
        /* [unit][channel]: each of the tile's 8 units keeps its 16 3-bit
         * codes (48 bits) in one naturally aligned 64-bit slot, so a lane
         * reads two tokens of a channel with a single LDS.64 and no word
         * straddle. Unit-major keeps the four channel addresses of one mma
         * step in four distinct banks. The sN reduction reuses the space. */
        unsigned long long kpk[KG / KU][KD];
        float sN[8][KD];               /* one head staged at a time */
    } su;
    __shared__ __align__(16) uint8_t svt[KG * V_ROW_BYTES + 8];  /* +8 code peeks */
    __shared__ uint16_t svm[8][3][KU];   /* [warp][ksc|v1|v2][token] */
    __shared__ __align__(16) float se[8][KU][4];  /* [warp][token][head] weight */
    __shared__ uint16_t sqka[4][KD];     /* [head][channel]: fp16 qrot*ka/qka_scale */
    __shared__ uint16_t sqkaR[4][KD];    /* fp16 rounding residual of sqka (mma
                                          * B cols 4..7 fold it back in, so the
                                          * effective B precision is ~fp22) */
    /* Tile meta is staged with the tile copy: the per-tile channel constants
     * used to fetch it straight from DRAM on every tile, so a cold load
     * latency sat on the critical path before the tile's first unit. */
    __shared__ __align__(16) uint16_t skm[2 * KD + KG];   /* k scale/zero/tok */
    __shared__ __align__(16) uint16_t svm2[2 * KG + KD];  /* v1 / v2 / v scale */
    /* The per-tile constants are identical for all 8 warps (they cover every
     * channel), so warp 0 computes and publishes them once per tile instead
     * of each warp recomputing the same 8x work behind two barriers. */
    __shared__ float svs3[KD];
    const int S = gridDim.x;
    const int kv = blockIdx.y;
    const int sp = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    const float inv = 1.0f / sqrtf((float)KD);
    const float scales2 = scaling * 1.4426950408889634f;  /* * log2(e) */
    constexpr int RG = KD / 32;               /* channels held by one lane */
    constexpr int LS = dkv_ct_log2(RG);       /* FWHT stages inside a lane */
    constexpr int LT = dkv_ct_log2(KD);       /* FWHT stages total */
    const int HP = (G - head_base < 4) ? (G - head_base) : 4;  /* local heads */
    /* this block scores KV head kv, local query heads [head_base, head_base+4);
     * query heads outside the model's G are staged as zero so the unused MMA
     * columns cannot move any selected unit (A2 G in {1..8}). */
    for (int i = tid; i < 4 * KD; i += blockDim.x) {
        const int hh = i / KD, c = i - hh * KD;
        sq[i] = (hh < HP)
            ? load_dt(q, q_dt, (long long)(kv * G + head_base + hh) * KD + c)
            : 0.0f;
    }
    __syncthreads();
    /* FWHT rotation via an in-register warp butterfly: O(D log D) shuffle
     * stages instead of the old O(D^2) hsign dot product. Warp w owns local
     * query head w; each lane holds RG contiguous channels, stages below RG
     * stay in registers, stages from RG up exchange through __shfl_xor_sync.
     * Only split 0 publishes qrot: every other split block computes the
     * identical rotation and writing it S times races for nothing. */
    if (w < 4) {
        float v[RG];
        for (int k = 0; k < RG; ++k) v[k] = sq[w * KD + lane * RG + k];
        for (int st = 0; st < LS; ++st) {
            const int h = 1 << st;
            for (int k = 0; k < RG; ++k) {
                if (k & h) continue;
                float a = v[k], b = v[k + h];
                v[k] = a + b;
                v[k + h] = a - b;
            }
        }
        for (int st = LS; st < LT; ++st) {
            const unsigned hm = 1u << (st - LS);
            for (int k = 0; k < RG; ++k) {
                float b = __shfl_xor_sync(0xffffffffu, v[k], hm);
                v[k] = (lane & hm) ? b - v[k] : v[k] + b;
            }
        }
        for (int k = 0; k < RG; ++k) {
            float r = v[k] * inv;
            srot[w][lane * RG + k] = r;      /* channel-major, one store stream */
            if (sp == 0 && head_base + w < G)
                qrot[(size_t)(kv * G + head_base + w) * KD + lane * RG + k] = r;
        }
    }
    __syncthreads();
    /* contiguous tile partition across the S splits; units follow tiles 1:8 */
    const int64_t tps = (n_tiles + S - 1) / S;
    const int64_t t0 = (int64_t)sp * tps;
    const int64_t t1 = (t0 + tps < n_tiles) ? t0 + tps : n_tiles;
    const int64_t u1 = (t1 * (KG / KU) < n_units) ? t1 * (KG / KU) : n_units;
    float mw[4], lw[4];
    /* The V accumulation stays in the MMA D-fragment layout: lane (gid,t4)
     * holds channels m*16+gid and m*16+gid+8 for the head pair 2*(t4&1). The
     * pair-mate lane (t4+2) holds the same heads after the residual fold, so
     * the two split the 16 channel groups by m parity and [2 heads][2 rows]
     * [8 groups] is the same 32 floats the old gather filled -- but with no
     * per-group shuffle at all. */
    float acc[2][2][KD / 32];
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            for (int k = 0; k < KD / 32; ++k) acc[a][b][k] = 0.0f;
    for (int h = 0; h < 4; ++h) {
        mw[h] = -1e30f;                     /* log2 space */
        lw[h] = 0.0f;
    }
    if (t0 < t1) {
    const uint8_t *base_kv = base_lyr
        + (size_t)kv * (size_t)tile_stride * BASE_TILE_BYTES;
    for (int64_t tile = t0; tile < t1; ++tile) {
        const uint8_t *bt = base_kv + (size_t)tile * BASE_TILE_BYTES;
        const uint16_t *kmt = (const uint16_t *)(bt + K_CODES_BYTES);
        const uint8_t *vt = bt + K_CODES_BYTES + K_META_BYTES;
        const uint16_t *vmt = (const uint16_t *)(vt + V_CODES_BYTES);
        /* barrier: the previous tile's Pass 2 reads must be done before the
         * copies overwrite the shared tile slots */
        __syncthreads();
        /* Coalesced tile fetch. K codes land raw (48 B per channel row) in the
         * V staging buffer, then get repacked on-chip into aligned 8-byte unit
         * groups so Pass 1 needs one LDS.64 per channel instead of two
         * straddle-checked word loads; reading the raw rows straight from
         * DRAM at a 48-byte per-thread stride costs ~4x the sectors. V codes
         * overwrite the raw K bytes afterwards. Tile meta comes along now. */
        {
            uint4 *raw = (uint4 *)svt;
            const uint4 *ksrc = (const uint4 *)bt;
            for (int i = tid; i < K_CODES_BYTES / 16; i += 256)
                raw[i] = ksrc[i];
            const uint4 *km4 = (const uint4 *)(bt + K_CODES_BYTES);
            for (int i = tid; i < (2 * KD + KG) / 8; i += 256)
                ((uint4 *)skm)[i] = km4[i];
            const uint4 *vm4 = (const uint4 *)(bt + K_CODES_BYTES + K_META_BYTES
                                              + V_CODES_BYTES);
            for (int i = tid; i < (2 * KG + KD) / 8; i += 256)
                ((uint4 *)svm2)[i] = vm4[i];
        }
        __syncthreads();
        {
            /* 48 bytes = six 8-byte words; unit k starts at byte 6k, so every
             * funnel shift below has a compile-time offset (no local array,
             * which ptxas had been spilling to the local frame). Guard the
             * channel index: the block is 256 threads but D may be 128. */
            if (tid < KD) {
                const unsigned long long *rp =
                    (const unsigned long long *)(svt + (size_t)tid * K_ROW_BYTES);
                const unsigned long long q0 = rp[0], q1 = rp[1], q2 = rp[2];
                const unsigned long long q3 = rp[3], q4 = rp[4], q5 = rp[5];
                const unsigned long long M48 = 0xFFFFFFFFFFFFull;
                su.kpk[0][tid] = q0 & M48;
                su.kpk[1][tid] = ((q0 >> 48) | (q1 << 16)) & M48;
                su.kpk[2][tid] = ((q1 >> 32) | (q2 << 32)) & M48;
                su.kpk[3][tid] = ((q2 >> 16) | (q3 << 48)) & M48;
                su.kpk[4][tid] = q3 & M48;
                su.kpk[5][tid] = ((q3 >> 48) | (q4 << 16)) & M48;
                su.kpk[6][tid] = ((q4 >> 32) | (q5 << 32)) & M48;
                su.kpk[7][tid] = (q5 >> 16) & M48;
            }
        }
        __syncthreads();
        /* Per-tile channel constants, computed once by warp 0 and published
         * in shared. They are identical for all 8 warps (warp 0's 32 lanes
         * cover all KD channels: lane owns channel lane + 32*k), so the old
         * version had every warp redo the same 8x work behind two extra
         * block barriers -- measured as 60% of K2's cycles. K channels are
         * strided (lane + 32*k) so the shared reads hit 32 distinct banks; V
         * channels stay contiguous (lane*8+k) so each lane's 24 code bits are
         * one contiguous 64-bit slice. */
        {
            uint4 *dst = (uint4 *)svt;
            const uint4 *vsrc = (const uint4 *)vt;
            for (int i = tid; i < KG * V_ROW_BYTES / 16; i += 256)
                dst[i] = vsrc[i];
        }
        /* Per-tile channel constants. qkb and the qka normalizer need every
         * channel, and every warp covers all KD of them by itself (lane holds
         * channels lane + 32*k), so each warp recomputes those two reductions
         * instead of paying a block barrier for a cross-warp sum -- the block
         * is latency bound here, not issue bound. The sqka/sqkaR staging is
         * the part worth splitting: warp w stages the 32 channels lane+32*w,
         * so the 8 warps cover the row once with 1/8 the stores each. */
        float qkb[4];
        float qka_scale;
        {
            float kb[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float tmax = 0.0f;
            for (int k = 0; k < RG; ++k) {
                const int c = lane + 32 * k;
                const float kbf = dkv_h2f(skm[KD + c]);
                const float kav = dkv_h2f(skm[c]);
                kb[0] += srot[0][c] * kbf;
                kb[1] += srot[1][c] * kbf;
                kb[2] += srot[2][c] * kbf;
                kb[3] += srot[3][c] * kbf;
                tmax = fmaxf(tmax, fabsf(srot[0][c] * kav));
                tmax = fmaxf(tmax, fabsf(srot[1][c] * kav));
                tmax = fmaxf(tmax, fabsf(srot[2][c] * kav));
                tmax = fmaxf(tmax, fabsf(srot[3][c] * kav));
            }
            for (int h = 0; h < 4; ++h) qkb[h] = warp_sum(kb[h]);
            const float gmax = __shfl_sync(0xffffffffu, warp_max_f(tmax), 0);
            /* Pass 1 tensor-core staging: normalize this tile's qrot*ka row
             * into fp16 sqka[head][channel], scaled so its largest magnitude
             * lands at ~1024 (small whole-row values stay clear of the fp16
             * underflow floor); the fp32 qka_scale restores the true
             * magnitude after the MMA, and qkb stays fp32. */
            const float sc = (gmax > 0.0f) ? gmax * (1.0f / 1024.0f) : 1.0f;
            const float qk = (gmax > 0.0f) ? (1.0f / sc) : 1.0f;
            qka_scale = sc;
            if (w < RG) {
                const int ck = lane + 32 * w;      /* this warp's 32 channels */
                svs3[ck] = dkv_h2f(svm2[2 * KG + ck]);
                const float qks = dkv_h2f(skm[ck]) * qk;
                const uint16_t b0 = dkv_f2h(srot[0][ck] * qks);
                const uint16_t b1 = dkv_f2h(srot[1][ck] * qks);
                const uint16_t b2 = dkv_f2h(srot[2][ck] * qks);
                const uint16_t b3 = dkv_f2h(srot[3][ck] * qks);
                sqka[0][ck] = b0; sqka[1][ck] = b1;
                sqka[2][ck] = b2; sqka[3][ck] = b3;
                sqkaR[0][ck] = dkv_f2h(srot[0][ck] * qks - dkv_h2f(b0));
                sqkaR[1][ck] = dkv_f2h(srot[1][ck] * qks - dkv_h2f(b1));
                sqkaR[2][ck] = dkv_f2h(srot[2][ck] * qks - dkv_h2f(b2));
                sqkaR[3][ck] = dkv_f2h(srot[3][ck] * qks - dkv_h2f(b3));
            }
        }
        __syncthreads();
        const int64_t u = tile * (KG / KU) + w;
        const int lu = (int)(u & (KG / KU - 1));
        const int lt0 = lu * KU;
        int skipV = 1;
        if (u < u1) {
            /* per-token V meta for this unit (v1/v2, 16 tokens) */
            if (lane < KU) {
                svm[w][0][lane] = kmt[2 * KD + lt0 + lane];
                svm[w][1][lane] = vmt[lt0 + lane];
                svm[w][2][lane] = vmt[KG + lt0 + lane];
            }
            __syncwarp();
            /* tokens [0, sink_len) are scored exactly in K4: contribute 0 */
            int tsk = (sink_len > u * KU) ? (int)(sink_len - u * KU) : 0;
            if (tsk > KU) tsk = KU;
            for (int tt = 0; tt < tsk; ++tt)
                *(float4 *)&se[w][tt][0] = make_float4(0.f, 0.f, 0.f, 0.f);
            /* Pass 1 (K): all of the unit's logits in log2 space, via
             * tensor cores: D[16 tok][8 head] = A(K codes, fp16) *
             * sqka(qrot*ka, fp16), accumulated over KD/16 = 16 MMAs into
             * one fp32 fragment; dequantized on write-out. */
            {
                const int gid = lane >> 2;
                const int t4 = lane & 3;
                /* this lane's two token rows (gid, gid+8) sit at bit offsets
                 * 3*gid and 3*gid+24 of the channel's aligned 48-bit group,
                 * so neither ever straddles a word: 4 LDS.64 per mma step
                 * cover channels c0, c0+1, c0+8, c0+9. */
                const int shA = 3 * gid, shA8 = shA + 24;
                const unsigned long long *kp = &su.kpk[lu][2 * t4];
                float d[4] = { 0.f, 0.f, 0.f, 0.f };
                for (int ck = 0; ck < KD; ck += 16, kp += 16) {
                    const unsigned long long x0 = kp[0];
                    const unsigned long long x1 = kp[1];
                    const unsigned long long x2 = kp[8];
                    const unsigned long long x3 = kp[9];
                    uint32_t a[4], b[2];
                    a[0] = dkv_c3_h2((uint32_t)(x0 >> shA) & 7u,
                                     (uint32_t)(x1 >> shA) & 7u);
                    a[1] = dkv_c3_h2((uint32_t)(x0 >> shA8) & 7u,
                                     (uint32_t)(x1 >> shA8) & 7u);
                    a[2] = dkv_c3_h2((uint32_t)(x2 >> shA) & 7u,
                                     (uint32_t)(x3 >> shA) & 7u);
                    a[3] = dkv_c3_h2((uint32_t)(x2 >> shA8) & 7u,
                                     (uint32_t)(x3 >> shA8) & 7u);
                    if (gid < 4) {
                        b[0] = *(const uint32_t *)(sqka[gid] + ck + 2 * t4);
                        b[1] = *(const uint32_t *)(sqka[gid] + ck + 2 * t4 + 8);
                    } else {
                        b[0] = *(const uint32_t *)(sqkaR[gid - 4] + ck + 2 * t4);
                        b[1] = *(const uint32_t *)(sqkaR[gid - 4] + ck + 2 * t4 + 8);
                    }
                    mma_m16n8k16_f32_f16(d, a, b, d);
                }
                /* B cols 0..3 carried the fp16 qrot*ka dot; cols 4..7 carried
                 * its fp16 rounding residual for the same (token, head)
                 * pairs, held two lanes over (t4 -> t4+2). Fold them in so
                 * the effective B precision is ~fp22, then dequantize. */
                {
                    const float r0 = __shfl_sync(0xffffffffu, d[0], (lane + 2) & 31);
                    const float r1 = __shfl_sync(0xffffffffu, d[1], (lane + 2) & 31);
                    const float r2 = __shfl_sync(0xffffffffu, d[2], (lane + 2) & 31);
                    const float r3 = __shfl_sync(0xffffffffu, d[3], (lane + 2) & 31);
                    d[0] += r0; d[1] += r1; d[2] += r2; d[3] += r3;
                }
                /* dequantize: *qka_scale, +qkb[h], *per-token kscale*log2e */
                if (t4 < 2) {
                    const int h0 = 2 * t4;
                    if (gid >= tsk) {
                        const float kk0 = dkv_h2f(svm[w][0][gid]) * scales2;
                        float v0 = (d[0] * qka_scale + qkb[h0]) * kk0;
                        float v1 = (d[1] * qka_scale + qkb[h0 + 1]) * kk0;
                        if constexpr (CAP) { v0 = dkv_cap_log2(v0, logit_softcap); v1 = dkv_cap_log2(v1, logit_softcap); }
                        se[w][gid][h0] = v0;
                        se[w][gid][h0 + 1] = v1;
                    }
                    if (gid + 8 >= tsk) {
                        const float kk8 = dkv_h2f(svm[w][0][gid + 8]) * scales2;
                        float v2 = (d[2] * qka_scale + qkb[h0]) * kk8;
                        float v3 = (d[3] * qka_scale + qkb[h0 + 1]) * kk8;
                        if constexpr (CAP) { v2 = dkv_cap_log2(v2, logit_softcap); v3 = dkv_cap_log2(v3, logit_softcap); }
                        se[w][gid + 8][h0] = v2;
                        se[w][gid + 8][h0 + 1] = v3;
                    }
                }
            }
            __syncwarp();
            /* unit max over the scored tokens (log2 space) */
            float mloc[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
            for (int tt = tsk; tt < KU; ++tt) {
                const float4 sv = *(const float4 *)&se[w][tt][0];
                mloc[0] = fmaxf(mloc[0], sv.x);
                mloc[1] = fmaxf(mloc[1], sv.y);
                mloc[2] = fmaxf(mloc[2], sv.z);
                mloc[3] = fmaxf(mloc[3], sv.w);
            }
            /* exact zero-loss V skip: a unit whose weight is below 2^-24 in
             * every head cannot move a FP32 accumulator (diffuse attention,
             * where mloc ~ mw, never skips). Decided before mw moves. */
            for (int h = 0; h < 4; ++h)
                if (mloc[h] - mw[h] >= -24.0f) skipV = 0;
            /* one online-softmax rescale per unit (was one per token). The
             * loop is unrolled so acc[h&1] stays a compile-time index -- a
             * runtime one demotes the whole accumulator array to local
             * memory, which the accumulate loop then pays on every step. */
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float m2 = fmaxf(mw[h], mloc[h]);
                if (m2 > mw[h]) {
                    const float fr = exp2f(mw[h] - m2);
                    lw[h] *= fr;
                    /* only the entries that carry head h live on the
                     * lanes whose t4 selects that head pair */
                    if ((lane & 1) == (h >> 1)) {
                        const int hp = h & 1;
                        for (int b = 0; b < 2; ++b)
                            for (int k = 0; k < KD / 32; ++k) acc[hp][b][k] *= fr;
                    }
                    mw[h] = m2;
                }
            }
            /* weights normalized to the running max; one exp2f per (tok,head) */
            float aloc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            if (tsk < KU) {
                for (int tt = tsk; tt < KU; ++tt) {
                    const float4 sv = *(const float4 *)&se[w][tt][0];
                    const float4 ev = make_float4(
                        exp2f(sv.x - mw[0]), exp2f(sv.y - mw[1]),
                        exp2f(sv.z - mw[2]), exp2f(sv.w - mw[3]));
                    *(float4 *)&se[w][tt][0] = ev;
                    aloc[0] += ev.x; aloc[1] += ev.y;
                    aloc[2] += ev.z; aloc[3] += ev.w;
                }
                if (!skipV)
                    for (int h = 0; h < 4; ++h) lw[h] += aloc[h];
            }
            float *ub = umass + (size_t)(kv * G + head_base) * ustride + u;
            float *mb = umax + (size_t)(kv * G + head_base) * ustride + u;
            for (int h = 0; h < 4; ++h) {
                if (head_base + h >= G) continue;
                ub[(size_t)h * ustride] = aloc[h];
                mb[(size_t)h * ustride] = mloc[h] * 0.6931471805599453f;
            }
        }
        /* Pass 2 (V): 16 tensor-core MMAs, one per 16-channel group.
         * A = [16 ch x 16 tok] fp16 V codes (magic-bias unpack, no LUT) and
         * B = [16 tok x 8 col] fp16 where cols 0..3 hold (e[h][tok]*v1[tok])
         * divided by a per-unit v_scale = max_abs/1024, and cols 4..7 hold
         * its fp16 rounding residual; __shfl_xor_sync(...,2) folds the
         * residual in (~fp22 effective weight precision). The rank-16
         * channels of each call are then shuffled to the lane that owns them
         * (channel = lane + 32*k), scaled back by v_scale, offset by the
         * per-token V-zero term v2a[h], scaled by vs3 and added to Nw. The
         * exact zero-loss V skip above is unchanged. */
        if (u < u1 && !skipV) {
            const int gid = lane >> 2, t4 = lane & 3;
            const int tk0 = 2 * t4, tk1 = tk0 + 1;
            const int tk2 = tk0 + 8, tk3 = tk0 + 9;
            const int utk[4] = { tk0, tk1, tk2, tk3 };
            float v1r[4], v2r[4], v2a[4];
            uint32_t bu[2];
            float v_scale;
            {
                for (int j = 0; j < 4; ++j) {
                    v1r[j] = dkv_h2f(svm[w][1][utk[j]]);
                    v2r[j] = dkv_h2f(svm[w][2][utk[j]]);
                }
                /* unit-wide magnitude of e*v1: normalize the fp16 B so its
                 * largest entry sits at ~1024 and small entries stay in range */
                float lm = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const float *ev = &se[w][utk[j]][0];
                    lm = fmaxf(lm, fabsf(ev[0] * v1r[j]));
                    lm = fmaxf(lm, fabsf(ev[1] * v1r[j]));
                    lm = fmaxf(lm, fabsf(ev[2] * v1r[j]));
                    lm = fmaxf(lm, fabsf(ev[3] * v1r[j]));
                }
                lm = warp_max_f(lm);
                lm = __shfl_sync(0xffffffffu, lm, 0);   /* lane 0 holds the max */
                v_scale = lm * (1.0f / 1024.0f);
                if (!(v_scale > 0.0f)) v_scale = 1.0f;
                /* this lane supplies B column gid: head gid (0..3) or its
                 * fp16 rounding residual (4..7) */
                const int col = gid, hcol = col & 3;
                uint16_t bv[4];
                for (int j = 0; j < 4; ++j) {
                    const float s = (se[w][utk[j]][hcol] * v1r[j]) / v_scale;
                    const uint16_t hi = dkv_f2h(s);
                    bv[j] = (col < 4) ? hi : dkv_f2h(s - dkv_h2f(hi));
                }
                bu[0] = (uint32_t)bv[0] | ((uint32_t)bv[1] << 16u);
                bu[1] = (uint32_t)bv[2] | ((uint32_t)bv[3] << 16u);
                /* v2a[h] = sum_tok e[h][tok]*v2[tok]; four partials x 16 tok
                 * split the 16 tokens once per t4 then reduce across the warp */
                for (int hh = 0; hh < 4; ++hh) {
                    float a = 0.0f;
                    for (int j = 0; j < 4; ++j) a += se[w][utk[j]][hh] * v2r[j];
                    /* the four token groups are held by 8 lanes each (one per
                     * gid), so the 32-lane sum counts every token 8 times */
                    v2a[hh] = warp_sum(a) * 0.125f;
                }
            }
            for (int m = 0; m < KD / 16; ++m) {
                const unsigned cn = (unsigned)m * 16u;
                const unsigned chA = cn + (unsigned)gid;
                const unsigned bitA = 3u * chA;
                const unsigned wA = bitA >> 5, shA = bitA & 31u;
                uint32_t eA[4], eB[4];
                for (int j = 0; j < 4; ++j) {
                    const uint32_t *rp = (const uint32_t *)(svt
                        + (size_t)(lt0 + utk[j]) * V_ROW_BYTES);
                    const uint64_t x = (uint64_t)rp[wA]
                                     | ((uint64_t)rp[wA + 1] << 32);
                    eA[j] = (uint32_t)(x >> shA) & 7u;
                    eB[j] = (uint32_t)(x >> (shA + 24u)) & 7u;
                }
                uint32_t a[4];
                a[0] = dkv_c3_h2(eA[0], eA[1]);
                a[1] = dkv_c3_h2(eB[0], eB[1]);
                a[2] = dkv_c3_h2(eA[2], eA[3]);
                a[3] = dkv_c3_h2(eB[2], eB[3]);
                float dd[4] = { 0.f, 0.f, 0.f, 0.f };
                mma_m16n8k16_f32_f16(dd, a, bu, dd);
                dd[0] += __shfl_xor_sync(0xffffffffu, dd[0], 2);
                dd[1] += __shfl_xor_sync(0xffffffffu, dd[1], 2);
                dd[2] += __shfl_xor_sync(0xffffffffu, dd[2], 2);
                dd[3] += __shfl_xor_sync(0xffffffffu, dd[3], 2);
                if ((m & 1) == (t4 >> 1)) {
                    const int j = m >> 1;
                    const int h0 = 2 * (t4 & 1);
                    const float s0 = svs3[m * 16 + gid];
                    const float s1 = svs3[m * 16 + gid + 8];
                    /* dd[0],dd[1] are row gid; dd[2],dd[3] are row gid+8 */
                    acc[0][0][j] += s0 * (dd[0] * v_scale + v2a[h0]);
                    acc[1][0][j] += s0 * (dd[1] * v_scale + v2a[h0 + 1]);
                    acc[0][1][j] += s1 * (dd[2] * v_scale + v2a[h0]);
                    acc[1][1][j] += s1 * (dd[3] * v_scale + v2a[h0 + 1]);
                }
            }
        }
    }
    }
    /* reduce the 8 warps' partial (m, l, num) and write split sp's partial */
    if (lane == 0)
        for (int h = 0; h < 4; ++h) {
            sm[w][h] = mw[h];               /* log2 space until the write-out */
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
    const int gidW = lane >> 2, t4W = lane & 3;
    /* unrolled for the same reason as the rescale: acc[h&1] must fold to a
     * compile-time index so the accumulators stay in registers. */
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        /* only the lanes that own head h (t4 & 1 == h >> 1) publish it; the
         * pair mate covers the other m parity, so together they cover every
         * channel exactly once. */
        if ((t4W & 1) == (h >> 1)) {
            const int hp = h & 1;
            for (int j = 0; j < KD / 32; ++j) {
                const int m = 2 * j + (t4W >> 1);
                su.sN[w][m * 16 + gidW] = acc[hp][0][j];
                su.sN[w][m * 16 + gidW + 8] = acc[hp][1][j];
            }
        }
        __syncthreads();
        const bool hv = (head_base + h) < G;
        float mf = smfin[h];
        float l = 0.0f;
        for (int i = 0; i < 8; ++i) l += sl[i][h] * exp2f(sm[i][h] - mf);
        if (hv) {
            float *p = ws + ((size_t)(kv * G + head_base + h) * S + sp) * DKV_WS_STRIDE;
            if (tid == 0) {
                p[0] = mf * 0.6931471805599453f;   /* back to natural-log space */
                p[1] = l;
            }
            if (tid < KD) {
                float n = 0.0f;
                for (int i = 0; i < 8; ++i) n += su.sN[i][tid] * exp2f(sm[i][h] - mf);
                p[2 + tid] = n;
            }
        }
        __syncthreads();
    }
}
/* ------------------------------------------------------------------------- */
/* A8 KV-ECC K2b helpers.                                                    */
/* ------------------------------------------------------------------------- */
#define K2B_MAX_RING   512                     /* ring_units ceiling (shared) */
#define K2B_HSET_BITS  11
#define K2B_HSET       (1 << K2B_HSET_BITS)    /* 2048-slot unit-id set, 8 KB */

/* Stable top-1 extraction over sagg[] (largest value, ties -> lower unit id).
 * All threads return the same id; only thread 0 mutates sagg/selected. */
static __device__ __forceinline__ int32_t
k2b_pick(float *sagg, float *sval, int64_t *sid, int64_t n_units, int64_t sink_units)
{
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    float bv = -1e30f;
    int64_t bid = -1;
    for (int64_t u = sink_units + tid; u < n_units; u += blockDim.x) {
        float v = sagg[u];
        if (v > bv || (v == bv && bid >= 0 && u < bid)) { bv = v; bid = u; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float v2 = __shfl_down_sync(0xffffffffu, bv, off);
        int64_t id2 = __shfl_down_sync(0xffffffffu, bid, off);
        if (v2 > bv || (v2 == bv && bid >= 0 && id2 < bid)) { bv = v2; bid = id2; }
    }
    if (lane == 0) { sval[w] = bv; sid[w] = bid; }
    __syncthreads();
    if (w == 0) {
        float v = (lane < 8) ? sval[lane] : -1e30f;
        int64_t id = (lane < 8) ? sid[lane] : -1;
        for (int off = 4; off > 0; off >>= 1) {
            float v2 = __shfl_down_sync(0xffffffffu, v, off);
            int64_t id2 = __shfl_down_sync(0xffffffffu, id, off);
            if (v2 > v || (v2 == v && id >= 0 && id2 < id)) { v = v2; id = id2; }
        }
        if (lane == 0) { sval[8] = v; sid[8] = id; }
    }
    __syncthreads();
    float fv = sval[8];
    int64_t fid = sid[8];
    __syncthreads();
    if (fv <= -1e29f || fid < 0) return -1;
    return (int32_t)fid;
}

/* Block-wide sum (all threads receive the result). */
static __device__ __forceinline__ float k2b_block_sum(float v, float *smem)
{
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[w] = v;
    __syncthreads();
    if (w == 0) {
        float x = (lane < nw) ? smem[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    float r = smem[0];
    __syncthreads();
    return r;
}

/* Open-addressed int32 unit-id set (thread-0 only; K2b inserts <= 2*RING). */
static __device__ __forceinline__ int k2b_hslot(int32_t uid)
{
    return (int)(((uint32_t)uid * 2654435761u) >> (32 - K2B_HSET_BITS));
}
static __device__ __forceinline__ int k2b_hmember(const int32_t *hset, int32_t uid)
{
    int h = k2b_hslot(uid);
    while (hset[h] != -1) {
        if (hset[h] == uid) return 1;
        h = (h + 1) & (K2B_HSET - 1);
    }
    return 0;
}
static __device__ __forceinline__ void k2b_hins(int32_t *hset, int32_t uid)
{
    int h = k2b_hslot(uid);
    while (hset[h] != -1 && hset[h] != uid) h = (h + 1) & (K2B_HSET - 1);
    hset[h] = uid;
}

/* ------------------------------------------------------------------------- */
/* K2b: merge the S split partials into the final (m, l, num), normalize     */
/* umass into the final max space, aggregate the 4 query heads and run the   */
/* stable top-`sel` selection (largest aggregate, ties -> lower unit id) by  */
/* iterative argmax extraction over the shared sagg[] array.                */
/* grid=HK, block=256.                                                       */
/* ------------------------------------------------------------------------- */
template<int KD>
__global__ void dkv_k_score_merge_select(
    float *mstat, float *num, float *umass, const float *umax, const float *ws,
    int32_t *selected, int32_t *ring_slots, int max_sel,
    dkv_dev_meta * meta, int64_t ustride, int G,
    float *sagg_dev, int force_global)
{
    const int64_t n_units  = meta_n_units(meta, ustride);
    const int     S        = DKV_SPLIT_MAX;
    const int     sink_len = meta->sink_len;
    /* A6: sagg[] is n_units floats. Up to 16,384 units (262K tokens) it fits
     * the 64 KB dynamic-smem window; above that the host pre-allocated the
     * per-(layer,KV head) global sagg_dev workspace and this kernel switches
     * to it. force_global is a test-only override (bit-identical check at
     * 262K). The smem path is used for every small core exactly as Phase 3. */
    extern __shared__ float sagg_s[];
    __shared__ float sval[256];
    __shared__ int64_t sid[256];
    __shared__ float sred[32];
    __shared__ int32_t sown[K2B_MAX_RING];
    __shared__ int32_t hset[K2B_HSET];
    __shared__ int s_sel_eff;
    const int kv = blockIdx.x;
    const bool use_global = (n_units > 16384) || force_global;
    float *sagg = use_global ? (sagg_dev + (size_t)kv * ustride) : sagg_s;
    const int tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    constexpr int RG = KD / 32;
    const int64_t sink_units = ((int64_t)sink_len + KU - 1) / KU;
    /* A8: selection capacity. max_sel is the selected_ids/ring_slots stride;
     * ring_units caps how many distinct refine units can live in VRAM. */
    int ring_units = meta->ring_units;
    if (ring_units <= 0) ring_units = max_sel;
    if (ring_units > K2B_MAX_RING) ring_units = K2B_MAX_RING;
    if (max_sel <= 0 || max_sel > ring_units) max_sel = ring_units;
    int base_sel = meta->base_sel;
    if (base_sel <= 0 || base_sel > ring_units) base_sel = max_sel;
    const int64_t n_elig64 = n_units > sink_units ? n_units - sink_units : 0;
    /* merge the S split partials per query head (one warp per head; G<=8). S
     * can exceed the warp width (up to DKV_SPLIT_MAX), so stride sp by 32. */
    if (w < G) {
        const float *wb = ws + (size_t)(kv * G + w) * S * DKV_WS_STRIDE;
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
        float Nf[RG];
        for (int k = 0; k < RG; ++k) Nf[k] = 0.0f;
        /* one pass over the splits: lanes read consecutive floats of each
         * slot (coalesced), the rescale expf is computed once per split
         * instead of once per (split, channel), and the per-lane sums form
         * independent FADD chains. Per-channel accumulation order over splits
         * is unchanged. */
        for (int s2 = 0; s2 < S; ++s2) {
            const float *wb2 = wb + (size_t)s2 * DKV_WS_STRIDE;
            const float e2 = expf(wb2[0] - M);
            for (int k = 0; k < RG; ++k) Nf[k] += wb2[2 + lane * RG + k] * e2;
        }
        if (lane == 0) {
            mstat[(size_t)(kv * G + w) * 2 + 0] = M;
            mstat[(size_t)(kv * G + w) * 2 + 1] = lf;
        }
        for (int k = 0; k < RG; ++k)
            num[(size_t)(kv * G + w) * KD + lane * RG + k] = Nf[k];
    }
    __syncthreads();
    /* normalize umass into the per-head final max space (K4's invariant) and
     * aggregate over the G query heads; materialised once in shared memory.  The 8-way
     * unrolled loop keeps Mh/Zh compile-time indexed (registers) while G stays
     * a runtime geometry value. */
    float Mh[8], Zh[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        if (h < G) {
            Mh[h] = mstat[(size_t)(kv * G + h) * 2 + 0];
            Zh[h] = mstat[(size_t)(kv * G + h) * 2 + 1];
        } else {
            Mh[h] = 0.0f;
            Zh[h] = 1.0f;
        }
    }
    for (int64_t u = tid; u < n_units; u += blockDim.x) {
        float agg = 0.0f;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (h >= G) continue;
            size_t idx = (size_t)(kv * G + h) * ustride + u;
            float uw = umass[idx] * expf(umax[idx] - Mh[h]);
            umass[idx] = uw;
            agg += uw / (Zh[h] > 0.0f ? Zh[h] : 1.0f);
        }
        sagg[u] = agg;
    }
    __syncthreads();
    /* total eligible shadow mass, for the per-head shadow-mass leak wsh. */
    float lsum = 0.0f;
    for (int64_t u = sink_units + tid; u < n_units; u += blockDim.x) lsum += sagg[u];
    const float total_mass = k2b_block_sum(lsum, sred);

    /* Stage 1: the Phase-3 base top-`base_sel`, which also fixes wsh. Units
     * overlapping the exact sink [0,sink_len) were excluded (K4 scores them
     * exactly). */
    int base_n = base_sel;
    if (base_n > (int)n_elig64) base_n = (int)n_elig64;
    if (base_n > ring_units) base_n = ring_units;
    const size_t gidx = (size_t)kv * (size_t)max_sel;
    float top_mass = 0.0f;
    for (int r = 0; r < base_n; ++r) {
        int32_t id = k2b_pick(sagg, sval, sid, n_units, sink_units);
        if (tid == 0 && id >= 0) {
            top_mass += sagg[id];
            sagg[id] = -1e30f;
            selected[gidx + r] = id;
        }
        __syncthreads();
    }
    /* Stage 2: decide sel_active from wsh / the S2 next-step trigger, then
     * select any extra burst ranks (device-side; 0 D2H). */
    if (tid == 0) {
        float wsh = 0.0f;
        if (total_mass > 0.0f) {
            wsh = 1.0f - top_mass / total_mass;
            if (wsh < 0.0f) wsh = 0.0f;
            if (wsh > 1.0f) wsh = 1.0f;
        }
        meta->last_wsh[kv] = wsh;
        int se = base_sel;
        if (meta->s2_burst_next > se) se = meta->s2_burst_next;
        if (meta->s1_wsh_tau > 0.0f && wsh > meta->s1_wsh_tau && meta->burst_max > base_sel)
            se = meta->burst_max;
        if (se > ring_units) se = ring_units;
        if (se > (int)n_elig64) se = (int)n_elig64;
        if (se < base_n) se = base_n;
        s_sel_eff = se;
    }
    __syncthreads();
    int count = s_sel_eff;
    for (int r = base_n; r < count; ++r) {
        int32_t id = k2b_pick(sagg, sval, sid, n_units, sink_units);
        if (tid == 0 && id >= 0) {
            sagg[id] = -1e30f;
            selected[gidx + r] = id;
        }
        __syncthreads();
    }
    /* Stage 3: proactive Boundary Halo - append the u +/- 1 neighbours of the
     * top halo_peaks selected units, deduplicated, strictly inside the shadow
     * window [sink_units, n_units). */
    if (meta->halo_enable) {
        for (int i = tid; i < K2B_HSET; i += blockDim.x) hset[i] = -1;
        __syncthreads();
        if (tid == 0) {
            int hp = meta->halo_peaks > 0 ? meta->halo_peaks : 16;
            int sel_cap = meta->burst_max > base_sel + 2 * hp ? meta->burst_max
                                                              : base_sel + 2 * hp;
            if (sel_cap > ring_units) sel_cap = ring_units;
            for (int r = 0; r < count; ++r) k2b_hins(hset, selected[gidx + r]);
            int peaks = hp < count ? hp : count;
            for (int p = 0; p < peaks && count < sel_cap; ++p) {
                int32_t pu = selected[gidx + p];
                for (int d = -1; d <= 1; d += 2) {
                    int64_t nb = (int64_t)pu + d;
                    if (nb < sink_units || nb >= n_units) continue;
                    int32_t nu = (int32_t)nb;
                    if (k2b_hmember(hset, nu)) continue;
                    k2b_hins(hset, nu);
                    selected[gidx + count] = nu;
                    if (++count >= sel_cap) break;
                }
            }
        }
        __syncthreads();
    }
    /* Stage 4: alias-free ring-slot assignment. 512 distinct selected units
     * must always occupy 512 distinct slots, so probe on collision instead of
     * the wrap-prone unit_id % ring_units. */
    for (int i = tid; i < ring_units; i += blockDim.x) sown[i] = -1;
    __syncthreads();
    if (tid == 0) {
        const uint32_t R = (uint32_t)ring_units;
        for (int r = 0; r < count; ++r) {
            int32_t u = selected[gidx + r];
            uint32_t s = (uint32_t)u % R;
            int guard = 0;
            while (sown[s] != -1 && sown[s] != u && guard < ring_units) {
                if (++s >= R) s = 0;
                ++guard;
            }
            sown[s] = u;
            ring_slots[gidx + r] = (int32_t)s;
        }
        meta->sel_active[kv] = count;
    }
    __syncthreads();
}
/* K3: ring gather. grid=(HK*ring_units), block=128. Fixed grid dim so the
 * launch is CUDA-Graph-safe; ranks >= sel_active early-exit. The ring slot is
 * the alias-free one K2b assigned for this (head, rank). */
/* ------------------------------------------------------------------------- */
template<int KD>
__global__ void dkv_k_ring_gather(
    const int32_t *selected, const int32_t *ring_slots, const uint8_t *refine_lyr,
    int64_t tile_stride, uint8_t *ring_lyr, uint32_t *tag, uint32_t *epoch,
    int32_t *clockp, uint8_t **stage_ptr, uint8_t *stage_shadow, int max_sel,
    int ring_units, uint32_t cur_epoch, const dkv_dev_meta * meta, unsigned flags)
{
    const int64_t valid_len = meta->valid_len;
    const int kv = blockIdx.x / max_sel, si = blockIdx.x % max_sel;
    const int tid = threadIdx.x;
    if (si >= meta->sel_active[kv]) {
        stage_ptr[(size_t)blockIdx.x] = NULL;
        stage_shadow[(size_t)blockIdx.x] = 1;
        return;
    }
    const int64_t u = selected[(size_t)kv * max_sel + si];
    /* an unfilled rank (n_units < sel, e.g. after rollback) is -1 */
    if (u < 0) {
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
    const size_t off = ((size_t)kv * (size_t)tile_stride + (size_t)tile) * REFINE_TILE_BYTES
                     + (size_t)lu * REFINE_UNIT_BYTES;
    /* K2b guarantees one distinct slot per selected rank, so two of this
     * head's selected units can never alias a slot in the same step. */
    const uint32_t uk = (uint32_t)(token0 / KU);
    int32_t hs = ring_slots[(size_t)kv * max_sel + si];
    if (hs < 0 || hs >= ring_units) hs = (int32_t)(uk % (uint32_t)ring_units);
    uint32_t h = (uint32_t)kv * (uint32_t)ring_units + (uint32_t)hs;
    uint8_t *slot = ring_lyr + (size_t)h * REFINE_UNIT_BYTES;
    if (!(tag[h] == uk && epoch[h] == cur_epoch)) {
        for (int i = tid * 16; i < REFINE_UNIT_BYTES; i += blockDim.x * 16) {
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
    /* DKV_LATE: shadow fallback is always graceful via stage_ptr */
    stage_ptr[(size_t)blockIdx.x] = slot;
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
#define K4_SPLITS 32
#define K4_RANKS_PER_SPLIT  (128 / K4_SPLITS)
template<int KD, bool CAP>
__global__ void dkv_k_refined_split(
    const uint8_t *base_lyr, int64_t tile_stride, int n_kv,
    uint8_t **stage_ptr, const int32_t *selected, int max_sel,
    const float *qrot, const void *q, int q_dt,
    const void *sink_kv, const void *tail_kv, int kv_dt,
    const dkv_dev_meta * meta,
    float scaling, float *ws, int G, float logit_softcap){
    const int64_t sink_t     = meta->sink_len;
    const int64_t tail_start = meta->tail_start;
    const int64_t t_end      = meta->t_end;
    const int kv = blockIdx.y;
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    constexpr int RG = KD / 32;
    constexpr int VSH3 = RG * 3;              /* V code bits per lane */
    const int c0 = lane * RG;
    if (w < 4) {
        /* Eq. 8 delta partials: warps 0..3 own query heads w, w+4, ...; the
         * 16 splits cover the full top-sel of 128 ranks. */
        for (int hh = w; hh < G; hh += 4) {
            float *slot = ws + ((size_t)(kv * G + hh) * DKV_SPLIT_MAX + s) * DKV_WS_STRIDE;
            float qr[RG];
            for (int k = 0; k < RG; ++k) qr[k] = qrot[(size_t)(kv * G + hh) * KD + c0 + k];
            float m_run = -1e30f, l_run = 0.0f, nd[RG];
            for (int k = 0; k < RG; ++k) nd[k] = 0.0f;
            /* A8: contiguous per-split slice of [0, sel_active). At the
             * Phase-3 sel_active == 128 this is exactly [s*4, (s+1)*4), so the
             * floating-point summation order (and the golden hash) is kept. */
            const int sa = meta->sel_active[kv];
            const int rps = (sa + K4_SPLITS - 1) / K4_SPLITS;
            int si_begin = s * rps;
            int si_end = si_begin + rps;
            if (si_begin > sa) si_begin = sa;
            if (si_end > sa) si_end = sa;
            for (int si = si_begin; si < si_end; ++si) {
                int64_t u = selected[(size_t)kv * max_sel + si];
                if (u < 0) continue;
                int64_t token0 = u * KU;
                if (token0 + KU > t_end) continue;
                const uint8_t *unit = stage_ptr[(size_t)(kv * max_sel + si)];
                if (!unit) continue;
                /* shadowed rank: keep the K2 shadow weight */
                int64_t tile = token0 / KG;
                const uint8_t *kt = base_lyr + ((size_t)kv * (size_t)tile_stride + (size_t)tile) * BASE_TILE_BYTES;
                const uint16_t *kmt = (const uint16_t *)(kt + K_CODES_BYTES);
                const uint8_t *vt = kt + K_CODES_BYTES + K_META_BYTES;
                const uint16_t *vmt = (const uint16_t *)(vt + V_CODES_BYTES);
                float ksc[RG], kzp[RG], vch[RG];
                for (int k = 0; k < RG; ++k) {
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
                uint64_t kbits[RG];
                for (int k = 0; k < RG; ++k) {
                    const uint8_t *row = kt + (size_t)(c0 + k) * K_ROW_BYTES;
                    uint32_t w0 = *(const uint32_t *)(row + ab);
                    uint32_t w1 = *(const uint32_t *)(row + ab + 4);
                    kbits[k] = ((uint64_t)w0 | ((uint64_t)w1 << 32)) >> ((u_off & 3u) * 8u);
                }
                /* Hoist the rank's K refine nibbles: 8 bytes per channel. */
                uint64_t kref[RG];
                for (int k = 0; k < RG; ++k)
                    kref[k] = *(const uint64_t *)(unit + (size_t)(c0 + k) * 8);
                int lt = (int)(token0 % KG);
                for (int tt = 0; tt < KU; ++tt, ++lt) {
                    float kst = dkv_h2f(kmt[2 * KD + lt]);
                    float vsc = dkv_h2f(vmt[lt]);
                    float vzp = dkv_h2f(vmt[KG + lt]);
                    /* the lane's RG V base codes: RG*3 consecutive bits */
                    const uint8_t *vp = vt + (size_t)lt * V_ROW_BYTES;
                    const unsigned vab = ((unsigned)lane * (unsigned)VSH3) >> 3 & ~3u;
                    const unsigned vsh = (unsigned)lane * (unsigned)VSH3 - (vab << 3);
                    const uint64_t vv = (uint64_t)*(const uint32_t *)(vp + vab)
                                      | ((uint64_t)*(const uint32_t *)(vp + vab + 4) << 32);
                    /* the lane's V refine nibbles for this token: RG nibbles */
                    const uint8_t *vrb = unit + REFINE_UNIT_BYTES / 2
                                       + (size_t)tt * (KD / 2) + (size_t)(c0 >> 1);
                    uint32_t wv;
                    if (RG >= 8) wv = *(const uint32_t *)vrb;
                    else wv = *(const uint16_t *)vrb;
                    float ps = 0.0f, pr = 0.0f;
                    for (int k = 0; k < RG; ++k) {
                        float q3 = (float)((kbits[k] >> (3 * tt)) & 7u);
                        unsigned kr = (unsigned)(kref[k] >> ((tt >> 1) * 8 + ((tt & 1) << 2))) & 0xfu;
                        float qf = (q3 - 0.5f + ((float)kr + 0.5f) / 16.0f);
                        ps += qr[k] * ((q3 * ksc[k] + kzp[k]) * kst);
                        pr += qr[k] * ((qf * ksc[k] + kzp[k]) * kst);
                    }
                    float ls = warp_sum(ps) * scaling;
                    float lr = warp_sum(pr) * scaling;
                    if constexpr (CAP) { ls = dkv_cap_raw(ls, logit_softcap); lr = dkv_cap_raw(lr, logit_softcap); }
                    float mc = ls > lr ? ls : lr;
                    if (mc > m_run) {
                        float f = expf(m_run - mc);
                        l_run *= f;
                        for (int k = 0; k < RG; ++k) nd[k] *= f;
                        m_run = mc;
                    }
                    float es = expf(ls - m_run), er = expf(lr - m_run);
                    for (int k = 0; k < RG; ++k) {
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
            for (int k = 0; k < RG; ++k) slot[2 + c0 + k] = nd[k];
        }
    }
    else {
        /* exact partials: warp 4+h of split s owns q head h's share (heads
         * h, h+4, ...). Split 0 scores the whole exact sink [0,sink_t) into
         * slot 32; every split s scores a contiguous 1/16th slice of the
         * exact tail [tail_start,t_end) into slot 32+s. A split with no exact
         * tokens leaves its slot zeroed (contributes exp(0-M)*0 = 0). */
        for (int hh = w - 4; hh < G; hh += 4) {
            float *slot = ws + ((size_t)(kv * G + hh) * DKV_SPLIT_MAX + K4_SPLITS + s) * DKV_WS_STRIDE;
            /* exact tokens are scored in the RAW space: raw q . raw K, and
             * their V accumulates RAW (the merge adds them after the FWHT). */
            float qr[RG];
            for (int k = 0; k < RG; ++k)
                qr[k] = load_dt(q, q_dt, (int64_t)(kv * G + hh) * KD + c0 + k);
            float m_run = -1e30f, l_run = 0.0f, N[RG];
            for (int k = 0; k < RG; ++k) N[k] = 0.0f;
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
                    const int64_t chunk = (tl + K4_SPLITS - 1) / K4_SPLITS;
                    a = tail_start + (int64_t)s * chunk;
                    b = (a + chunk < t_end) ? a + chunk : t_end;
                    if (a >= b) continue;
                    kvp = tail_kv;
                }
                for (int64_t t = a; t < b; ++t) {
                    int64_t lt = pass == 0 ? t : (t - tail_start);
                    float part = 0.0f;
                    for (int k = 0; k < RG; ++k) {
                        int c = c0 + k;
                        float kvv = load_dt(kvp, kv_dt, (lt * 2 + 0) * (int64_t)n_kv * KD + (int64_t)kv * KD + c);
                        part += qr[k] * kvv;
                    }
                    float le = warp_sum(part) * scaling;
                    if constexpr (CAP) le = dkv_cap_raw(le, logit_softcap);
                    if (le > m_run) {
                        float f = expf(m_run - le);
                        l_run *= f;
                        for (int k = 0; k < RG; ++k) N[k] *= f;
                        m_run = le;
                    }
                    float we = expf(le - m_run);
                    for (int k = 0; k < RG; ++k) {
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
            for (int k = 0; k < RG; ++k) slot[2 + c0 + k] = N[k];
        }
    }
}
template<int KD>
__global__ void dkv_k_refined_merge(
    const float *mstat, const float *num, const float *ws,
    float scaling, float *out, int G){
    const int kv = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    constexpr int RG = KD / 32;
    constexpr int LS = dkv_ct_log2(RG);
    constexpr int LT = dkv_ct_log2(KD);
    const int c0 = lane * RG;
    if (w >= G) return;                       /* one warp per query head */
    const int qi = kv * G + w;
    const float ms = mstat[(size_t)qi * 2 + 0];
    const float Zs = mstat[(size_t)qi * 2 + 1];
    const float *row = ws + (size_t)qi * DKV_SPLIT_MAX * DKV_WS_STRIDE;
    float M = ms;
    for (int s = 0; s < 2 * K4_SPLITS; ++s) {
        /* 0-31: unit-delta splits, 32-63: exact sink+tail split-K slices */
        float m = row[(size_t)s * DKV_WS_STRIDE];
        if (m > M) M = m;
    }
    float fac = expf(ms - M);
    float den = fac * Zs;
    /* slot bands 0-31 live in the base's rotated-V space (the final FWHT
     * below un-rotates them); the exact slots 32-63 are RAW V. */
    float N[RG], E[RG];
    for (int k = 0; k < RG; ++k) { N[k] = fac * num[(size_t)qi * KD + c0 + k]; E[k] = 0.0f; }
    for (int s = 0; s < 2 * K4_SPLITS; ++s) {
        const float *sl = row + (size_t)s * DKV_WS_STRIDE;
        float f = expf(sl[0] - M);
        den += f * sl[1];
        float *acc = s < K4_SPLITS ? N : E;
        for (int k = 0; k < RG; ++k) acc[k] += f * sl[2 + c0 + k];
    }
    float rd = den != 0.0f ? 1.0f / den : 0.0f;
    for (int k = 0; k < RG; ++k) N[k] *= rd;
    /* O(D log D) in-register warp butterfly: out = scaling * H * N. */
    for (int st = 0; st < LS; ++st) {
        const int h = 1 << st;
        for (int k = 0; k < RG; ++k) {
            if (k & h) continue;
            float a = N[k], b = N[k + h];
            N[k] = a + b;
            N[k + h] = a - b;
        }
    }
    for (int st = LS; st < LT; ++st) {
        const unsigned hm = 1u << (st - LS);
        for (int k = 0; k < RG; ++k) {
            float b = __shfl_xor_sync(0xffffffffu, N[k], hm);
            N[k] = (lane & hm) ? b - N[k] : N[k] + b;
        }
    }
    /* the base part needs the FWHT + scaling to come back to raw V; the
     * exact part is already raw V and only carries the softmax's 1/den. */
    for (int k = 0; k < RG; ++k)
        out[(size_t)qi * KD + lane * RG + k] = N[k] * scaling + E[k] * rd;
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
template<int KD>
__global__ void dkv_k_dequant_history_f16(
    const uint8_t *base_lyr, int64_t tile_stride, int64_t t_begin, int64_t t_count,
    uint16_t *k_out, uint16_t *v_out, int64_t nkv, int64_t cell_base){
    const int kv = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int RG = KD / 32;
    constexpr int LS = dkv_ct_log2(RG);
    constexpr int LT = dkv_ct_log2(KD);
    constexpr int VSH3 = RG * 3;
    const int64_t tile = t_begin / KG + blockIdx.x;
    const uint8_t *bt = base_lyr + ((size_t)kv * (size_t)tile_stride + (size_t)tile) * BASE_TILE_BYTES;
    const uint16_t *kmt = (const uint16_t *)(bt + K_CODES_BYTES);
    const uint8_t *vrows = bt + K_CODES_BYTES + K_META_BYTES;
    const uint16_t *vmt = (const uint16_t *)(vrows + V_CODES_BYTES);
    __shared__ uint8_t svt[8][KU * V_ROW_BYTES];   /* the warp's unit: 16 V rows */
    __shared__ uint16_t svm[8][2][KU];             /* per-token V scale / zp */
    /* per-channel meta is constant across the tile's tokens */
    float ka[RG], kb[RG], vs3[RG];
    for (int k = 0; k < RG; ++k) {
        const int c = lane * RG + k;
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
    uint64_t kbits[RG];
    for (int k = 0; k < RG; ++k) {
        const uint8_t *row = bt + (size_t)(lane * RG + k) * K_ROW_BYTES;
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
        /* the lane's RG V codes: RG*3 consecutive bits, two words */
        const uint8_t *vp = svt[w] + (size_t)tt * V_ROW_BYTES;
        const unsigned vab = ((unsigned)lane * (unsigned)VSH3) >> 3 & ~3u;
        const unsigned vsh = (unsigned)lane * (unsigned)VSH3 - (vab << 3);
        const uint64_t vcode = (uint64_t)*(const uint32_t *)(vp + vab)
                             | ((uint64_t)*(const uint32_t *)(vp + vab + 4) << 32);
        float kvv[RG], vvv[RG];
        for (int k = 0; k < RG; ++k) {
            kvv[k] = ((float)((kbits[k] >> (3 * tt)) & 7u) * ka[k] + kb[k]) * ksc;
            vvv[k] = ((float)((vcode >> (vsh + 3 * k)) & 7u) * v1 + v2) * vs3[k];
        }
        /* inverse FWHT (H^T = H): stages below RG pair inside a lane's
         * registers, the rest exchange across lanes; lanes-first layout. */
        for (int st = 0; st < LS; ++st) {
            const int h = 1 << st;
            for (int k = 0; k < RG; ++k) {
                if (k & h) continue;
                float a = kvv[k], b = kvv[k + h];
                kvv[k] = a + b; kvv[k + h] = a - b;
                a = vvv[k]; b = vvv[k + h];
                vvv[k] = a + b; vvv[k + h] = a - b;
            }
        }
        for (int st = LS; st < LT; ++st) {
            const unsigned hm = 1u << (st - LS);
            for (int k = 0; k < RG; ++k) {
                const float b = __shfl_xor_sync(0xffffffffu, kvv[k], hm);
                kvv[k] = (lane & hm) ? b - kvv[k] : kvv[k] + b;
                const float b2 = __shfl_xor_sync(0xffffffffu, vvv[k], hm);
                vvv[k] = (lane & hm) ? b2 - vvv[k] : vvv[k] + b2;
            }
        }
        const int64_t dcell = cell0 - cell_base + tt;
        uint16_t *kdst = k_out + ((size_t)kv * (size_t)nkv + (size_t)dcell) * KD;
        uint16_t *vdst = v_out + ((size_t)kv * (size_t)nkv + (size_t)dcell) * KD;
        for (int k = 0; k < RG; ++k) {
            kdst[lane * RG + k] = dkv_f2h(kvv[k] * inv);
            vdst[lane * RG + k] = dkv_f2h(vvv[k] * inv);
        }
    }
}
/* Exact-row copy for an arbitrary [cell_base, cell_base + cell_count) window
 * into a chunk-relative f16 buffer. Cells [0, sink_len) come from the sink,
 * [tail_start, t_end) from the exact tail; every other cell is left to the
 * base dequant. The destination cell is local (blockIdx.x), so the caller can
 * materialize a slice of the history into a capped buffer. */
template<int KD>
__global__ void dkv_k_exact_chunk_f16(
    const void *sink_kv, const void *tail_kv, dkv_dt kv_dt, int64_t sink_len,
    int64_t tail_start, int64_t t_end, int64_t nkv, int hk, int64_t cell_base,
    uint16_t *k_out, uint16_t *v_out){
    const int64_t local = blockIdx.x;
    const int64_t cell  = cell_base + local;
    const int kv = blockIdx.y;
    const int d = threadIdx.x;
    bool write = false;
    int64_t off = 0;
    const void *src = nullptr;
    if (cell < sink_len) {
        src = sink_kv; off = cell; write = true;
    } else if (cell >= tail_start && cell < t_end) {
        src = tail_kv; off = cell - tail_start; write = true;
    }
    if (!write) return;
    const int64_t row = 2 * (int64_t) hk * KD;
    const float vk = load_dt(src, (int) kv_dt, off * row + (int64_t) kv * KD + d);
    const float vv = load_dt(src, (int) kv_dt, off * row + (int64_t) (hk + kv) * KD + d);
    k_out[((size_t) kv * (size_t) nkv + (size_t) local) * KD + d] = dkv_f2h(vk);
    v_out[((size_t) kv * (size_t) nkv + (size_t) local) * KD + d] = dkv_f2h(vv);
}

template<int KD>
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

/* ---- Q8_0 history materialization ---------------------------------------- */
/* Layout: one 32-element block is (fp16 d, 32 int8 qs). A cell of KD values is
 * KD/32 blocks; head planes are nkv*(KD/32) blocks apart. The Q8 writer in the
 * dequant kernel groups 4 lanes (8 values each) into one block; the exact
 * kernel uses a full warp (one value per lane) per block. */
template<int KD>
__global__ void dkv_k_dequant_history_q8(
    const uint8_t *base_lyr, int64_t tile_stride, int64_t t_begin, int64_t t_count,
    uint8_t *k_out, uint8_t *v_out, int64_t nkv){
    const int kv = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int RG = KD / 32;
    constexpr int LS = dkv_ct_log2(RG);
    constexpr int LT = dkv_ct_log2(KD);
    constexpr int VSH3 = RG * 3;
    constexpr int LPB = 32 / RG;             /* lanes per 32-value q8 block */
    const int64_t tile = t_begin / KG + blockIdx.x;
    const uint8_t *bt = base_lyr + ((size_t)kv * (size_t)tile_stride + (size_t)tile) * BASE_TILE_BYTES;
    const uint16_t *kmt = (const uint16_t *)(bt + K_CODES_BYTES);
    const uint8_t *vrows = bt + K_CODES_BYTES + K_META_BYTES;
    const uint16_t *vmt = (const uint16_t *)(vrows + V_CODES_BYTES);
    __shared__ uint8_t svt[8][KU * V_ROW_BYTES];
    __shared__ uint16_t svm[8][2][KU];
    float ka[RG], kb[RG], vs3[RG];
    for (int k = 0; k < RG; ++k) {
        const int c = lane * RG + k;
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
    const unsigned u_off = (unsigned)w * 6u;
    const unsigned ab = u_off & ~3u;
    uint64_t kbits[RG];
    for (int k = 0; k < RG; ++k) {
        const uint8_t *row = bt + (size_t)(lane * RG + k) * K_ROW_BYTES;
        uint32_t w0 = *(const uint32_t *)(row + ab);
        uint32_t w1 = *(const uint32_t *)(row + ab + 4);
        kbits[k] = ((uint64_t)w0 | ((uint64_t)w1 << 32)) >> ((u_off & 3u) * 8u);
    }
    const float inv = 1.0f / sqrtf((float)KD);
    const int64_t cell0 = tile * KG + lt0;
    const int bx = lane / LPB;   /* block within the cell (KD/32 blocks) */
    const int br = lane % LPB;   /* lane within the block */
    for (int tt = 0; tt < KU; ++tt) {
        const float ksc = dkv_h2f(kmt[2 * KD + lt0 + tt]);
        const float v1 = dkv_h2f(svm[w][0][tt]);
        const float v2 = dkv_h2f(svm[w][1][tt]);
        const uint8_t *vp = svt[w] + (size_t)tt * V_ROW_BYTES;
        const unsigned vab = ((unsigned)lane * (unsigned)VSH3) >> 3 & ~3u;
        const unsigned vsh = (unsigned)lane * (unsigned)VSH3 - (vab << 3);
        const uint64_t vcode = (uint64_t)*(const uint32_t *)(vp + vab)
                             | ((uint64_t)*(const uint32_t *)(vp + vab + 4) << 32);
        float kvv[RG], vvv[RG];
        for (int k = 0; k < RG; ++k) {
            kvv[k] = ((float)((kbits[k] >> (3 * tt)) & 7u) * ka[k] + kb[k]) * ksc;
            vvv[k] = ((float)((vcode >> (vsh + 3 * k)) & 7u) * v1 + v2) * vs3[k];
        }
        for (int st = 0; st < LS; ++st) {
            const int h = 1 << st;
            for (int k = 0; k < RG; ++k) {
                if (k & h) continue;
                float a = kvv[k], b = kvv[k + h];
                kvv[k] = a + b; kvv[k + h] = a - b;
                a = vvv[k]; b = vvv[k + h];
                vvv[k] = a + b; vvv[k + h] = a - b;
            }
        }
        for (int st = LS; st < LT; ++st) {
            const unsigned hm = 1u << (st - LS);
            for (int k = 0; k < RG; ++k) {
                const float b = __shfl_xor_sync(0xffffffffu, kvv[k], hm);
                kvv[k] = (lane & hm) ? b - kvv[k] : kvv[k] + b;
                const float b2 = __shfl_xor_sync(0xffffffffu, vvv[k], hm);
                vvv[k] = (lane & hm) ? b2 - vvv[k] : vvv[k] + b2;
            }
        }
        const size_t blk = ((size_t)kv * (size_t)nkv + (size_t)(cell0 + tt)) * (KD / 32) + bx;
        uint8_t *kb = k_out + blk * 34;
        uint8_t *vb = v_out + blk * 34;
        float ka_amax = 0.0f, va_amax = 0.0f;
        for (int k = 0; k < RG; ++k) {
            ka_amax = fmaxf(ka_amax, fabsf(kvv[k] * inv));
            va_amax = fmaxf(va_amax, fabsf(vvv[k] * inv));
        }
        for (int m = 1; m < LPB; m <<= 1) {
            ka_amax = fmaxf(ka_amax, __shfl_xor_sync(0xffffffffu, ka_amax, m));
            va_amax = fmaxf(va_amax, __shfl_xor_sync(0xffffffffu, va_amax, m));
        }
        const float kd = ka_amax / 127.0f, kid = ka_amax > 0.0f ? 127.0f / ka_amax : 0.0f;
        const float vd = va_amax / 127.0f, vid = va_amax > 0.0f ? 127.0f / va_amax : 0.0f;
        if (br == 0) {
            *(uint16_t *)kb = dkv_f2h(kd);
            *(uint16_t *)vb = dkv_f2h(vd);
        }
        for (int k = 0; k < RG; ++k) {
            int qk = (int)lrintf(kvv[k] * inv * kid);
            int qv = (int)lrintf(vvv[k] * inv * vid);
            qk = qk < -127 ? -127 : (qk > 127 ? 127 : qk);
            qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
            kb[2 + br * RG + k] = (uint8_t)(int8_t)qk;
            vb[2 + br * RG + k] = (uint8_t)(int8_t)qv;
        }
    }
}

static __device__ __forceinline__ void q8_warp_block(uint8_t *block, float x, int lane){
    float amax = fabsf(x);
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d  = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    if (lane == 0) *(uint16_t *)block = dkv_f2h(d);
    int q = (int)lrintf(x * id);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    block[2 + lane] = (uint8_t)(int8_t)q;
}

template<int KD>
__global__ void dkv_k_exact_q8(
    const void *sink_kv, const void *tail_kv, dkv_dt kv_dt, int64_t sink_len,
    int64_t tail_start, int64_t t_end, int64_t nkv, int hk,
    uint8_t *k_out, uint8_t *v_out){
    const int64_t cell = blockIdx.x;
    const int kv = blockIdx.y;
    const int d = threadIdx.x;
    bool write = false;
    int64_t off = 0;
    const void *src = nullptr;
    if (cell < sink_len) {
        src = sink_kv; off = cell; write = true;
    } else if (cell >= tail_start && cell < t_end) {
        src = tail_kv; off = cell - tail_start; write = true;
    }
    if (!write) return;
    const int64_t row = 2 * (int64_t)hk * KD;
    const float vk = load_dt(src, (int) kv_dt, off * row + (int64_t)kv * KD + d);
    const float vv = load_dt(src, (int) kv_dt, off * row + (int64_t)(hk + kv) * KD + d);
    const int64_t blk = ((size_t)kv * (size_t)nkv + (size_t)cell) * (KD / 32) + (d >> 5);
    q8_warp_block(k_out + blk * 34, vk, d & 31);
    q8_warp_block(v_out + blk * 34, vv, d & 31);
}

/* ------------------------------------------------------------------------- */
/* host ABI                                                                   */
/* ------------------------------------------------------------------------- */
static int64_t ceil_div(int64_t a, int64_t b) {
 return (a + b - 1) / b;
 }
/* cudaFuncSetAttribute on the merge kernel is process/device global, so a
 * later smaller core must not lower the opt-in set by a bigger one. Track the
 * high-water mark per device and only ever raise it. */
static size_t g_merge_dyn_hw[2][16];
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
    if (cfg->head_dim != 128 && cfg->head_dim != 256) return DKV_EINVAL;
    if (cfg->group != KG || cfg->unit != KU) return DKV_EINVAL;
    if (cfg->n_layers <= 0 || cfg->n_kv <= 0 || cfg->n_kv > 8) return DKV_EINVAL;
    if (cfg->n_q <= 0 || (cfg->n_q % cfg->n_kv) != 0) return DKV_EINVAL;
    const int G = cfg->n_q / cfg->n_kv;
    if (G < 1 || G > 8) return DKV_EINVAL;
    if (cfg->max_ctx <= 0 || cfg->ring_units <= 0 || cfg->pages_per_sel <= 0) return DKV_EINVAL;
    if (cfg->pages_per_sel > K4_SPLITS * K4_RANKS_PER_SPLIT) return DKV_EINVAL;
    /* A8: the KV-ECC burst ceiling is the ring capacity, tracked on-device
     * with K2B_MAX_RING shared slots. */
    if (cfg->ring_units > K2B_MAX_RING) return DKV_EINVAL;
    if (cfg->pages_per_sel > cfg->ring_units) return DKV_EINVAL;
    dkv_core *c = (dkv_core *)calloc(1, sizeof *c);
    if (!c) return DKV_ENOMEM;
    c->cfg = *cfg;
    c->L = cfg->n_layers;
    c->HK = cfg->n_kv;
    c->HQ = cfg->n_q;
    c->QG = G;
    c->G = G;
    c->D = cfg->head_dim;
    c->Gpass = (G + 3) / 4;
    c->ws_stride = 2 + c->D;
    c->btb = dkv_base_tile_bytes(c->D);
    c->rtb = dkv_refine_tile_bytes(c->D);
    c->rub = dkv_refine_unit_bytes(c->D);
    c->logit_softcap = cfg->logit_softcap;
    c->SEL = cfg->pages_per_sel;
    c->RING = cfg->ring_units;
    c->dev = cfg->device;
    c->max_tiles = ceil_div(cfg->max_ctx, KG);
    c->n_units_max = c->max_tiles * (KG / KU);
    c->epoch = 1;
    c->valid_len = 0;
    size_t base = (size_t)c->L * c->HK * (size_t)c->max_tiles * (size_t)c->btb;
    size_t refine = (size_t)c->L * c->HK * (size_t)c->max_tiles * (size_t)c->rtb;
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
    /* one ring table per KV head: HK * RING slots per layer. */
    if (st == DKV_OK && cudaMalloc((void **)&c->ring, (size_t)c->L * c->HK * c->RING * c->rub) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->ring_tag, (size_t)c->L * c->HK * c->RING * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->ring_epoch, (size_t)c->L * c->HK * c->RING * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->ring_clock, (size_t)c->L * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->stage_ptr, (size_t)c->L * c->HK * c->RING * sizeof(void *)) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->stage_shadow, (size_t)c->L * c->HK * c->RING) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->mstat, (size_t)c->L * c->HQ * 2 * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->num, (size_t)c->L * c->HQ * c->D * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->qrot, (size_t)c->L * c->HQ * c->D * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->umass, (size_t)c->L * c->HQ * c->n_units_max * 4) != cudaSuccess) st = DKV_ENOMEM;
    /* K2 split-K scratch: per (query head, split) (m, l, num). Stream-ordered
     * decode reuses this workspace across layers, so it is sized per head
     * only (not per layer), exactly like the Phase-3 HK*4 heads. */
    if (st == DKV_OK && cudaMalloc((void **)&c->split_ws, (size_t)c->HQ * DKV_SPLIT_MAX * c->ws_stride * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->umax, (size_t)c->L * c->HQ * c->n_units_max * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->sagg_dev, (size_t)c->L * c->HK * c->n_units_max * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->selected, (size_t)c->L * c->HK * c->RING * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->ring_slots, (size_t)c->L * c->HK * c->RING * 4) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->tile_epoch, (size_t)c->L * c->HK * c->max_tiles * 4) != cudaSuccess) st = DKV_ENOMEM;
    /* K1 batched-prefill scratch: 2 kinds * DKV_K1_PAIRS slices of D*KG float. */
    if (st == DKV_OK && cudaMalloc((void **)&c->k1_scratch,
            (size_t)2 * DKV_K1_PAIRS * c->D * KG * sizeof(float)) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMalloc((void **)&c->dev_meta, sizeof(dkv_dev_meta)) != cudaSuccess) st = DKV_ENOMEM;
    if (st == DKV_OK && cudaMemset(c->dev_meta, 0, sizeof(dkv_dev_meta)) != cudaSuccess) st = DKV_ECUDA;
    if (st == DKV_OK) {
        /* A8: default ECC = all zeros (Phase 3 path). The static geometry
         * fields live in the same device meta as the per-step scalars. */
        memset(&c->meta_host, 0, sizeof c->meta_host);
        memset(&c->ecc, 0, sizeof c->ecc);
        c->meta_host.base_sel = c->SEL;
        c->meta_host.ring_units = c->RING;
        c->meta_host.max_sel = c->RING;
        if (cudaMemcpy(c->dev_meta, &c->meta_host, sizeof c->meta_host,
                       cudaMemcpyHostToDevice) != cudaSuccess) st = DKV_ECUDA;
    }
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
     * ever ask for, ONCE, here, so dkv_decode_step stays a pure async launch
     * sequence and is safe to capture in a CUDA Graph. */
    {
        size_t k1_shared = (size_t)c->D * sizeof(float) +
                           4 * (size_t)KG * sizeof(float) +
                           (size_t)c->D * KG + (size_t)c->D +
                           (size_t)(c->D / 32) * c->D * sizeof(float) +
                           (size_t)(c->D / 32) * sizeof(float);
        cudaError_t e1 = (c->D == 128)
            ? cudaFuncSetAttribute((const void *)&dkv_k_encode_tile<128>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)k1_shared)
            : cudaFuncSetAttribute((const void *)&dkv_k_encode_tile<256>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)k1_shared);
        if (e1 != cudaSuccess) { dkv_free(c); return DKV_ECUDA; }
        /* A6: the smem sagg[] path only ever needs 64 KB (16,384 units). A
         * larger core still allocates that fixed window (so it can use the
         * fast path up to 262K) and falls back to sagg_dev above it. */
        size_t units_cap = c->n_units_max;
        if (units_cap > 16384) units_cap = 16384;
        size_t sel_dyn = units_cap * sizeof(float);
        const int hwdev = (c->dev >= 0 && c->dev < 16) ? c->dev : 0;
        const int didx = (c->D == 128) ? 0 : 1;
        if (sel_dyn > g_merge_dyn_hw[didx][hwdev]) {
            cudaError_t e2 = (c->D == 128)
                ? cudaFuncSetAttribute((const void *)&dkv_k_score_merge_select<128>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sel_dyn)
                : cudaFuncSetAttribute((const void *)&dkv_k_score_merge_select<256>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sel_dyn);
            if (e2 != cudaSuccess) { dkv_free(c); return DKV_ECUDA; }
            g_merge_dyn_hw[didx][hwdev] = sel_dyn;
        }
    }
    cudaMemsetAsync(c->ring_tag, 0xff, (size_t)c->L * c->HK * c->RING * 4, c->stream);
    cudaMemsetAsync(c->ring_epoch, 0, (size_t)c->L * c->HK * c->RING * 4, c->stream);
    cudaMemsetAsync(c->ring_clock, 0, (size_t)c->L * 4, c->stream);
    cudaMemsetAsync(c->selected, 0xff, (size_t)c->L * c->HK * c->RING * 4, c->stream);
    cudaMemsetAsync(c->tile_epoch, 0, (size_t)c->L * c->HK * c->max_tiles * 4, c->stream);
    cudaMemsetAsync(c->umass, 0, (size_t)c->L * c->HQ * c->n_units_max * 4, c->stream);
    cudaMemsetAsync(c->stage_shadow, 0, (size_t)c->L * c->HK * c->RING, c->stream);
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
    cudaFree(c->sagg_dev);
    cudaFree(c->selected);
    cudaFree(c->ring_slots);
    cudaFree(c->tile_epoch);
    cudaFree(c->k1_scratch);
    cudaFree(c->dev_meta);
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
/* Republish the whole device meta from the host shadow. The A8 ECC config and
 * geometry stay put; only the per-step scalars change. sel_active/last_wsh are
 * device outputs and are overwritten by K2b before K3/K4 read them. */
static void dkv_publish_meta(dkv_core *c, int64_t t_end, int64_t tail_start,
                             int32_t sink_len, int64_t valid_len)
{
    c->meta_host.t_end = t_end;
    c->meta_host.tail_start = tail_start;
    c->meta_host.valid_len = valid_len;
    c->meta_host.sink_len = sink_len;
    c->meta_host.s2_burst_next = c->ecc.s2_burst_next;
    cudaMemcpyAsync(c->dev_meta, &c->meta_host, sizeof(c->meta_host),
                    cudaMemcpyHostToDevice, c->stream);
}
void dkv_set_dev_meta(dkv_core *c, int64_t t_end, int64_t tail_start,
                      int32_t sink_len, int64_t valid_len){
    if (!c || !c->dev_meta) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(c->stream, &cap);
    if (cap != cudaStreamCaptureStatusNone) {
        return; /* the values were published before capture began */
    }
    dkv_publish_meta(c, t_end, tail_start, sink_len, valid_len);
}

dkv_status dkv_set_ecc_config(dkv_core *ctx, const dkv_ecc_config *ecc)
{
    if (!ctx || !ctx->dev_meta) return DKV_EINVAL;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(ctx->stream, &cap);
    if (cap != cudaStreamCaptureStatusNone) return DKV_ESTATE;
    dkv_ecc_config e;
    if (ecc) e = *ecc; else memset(&e, 0, sizeof e);
    if (e.s1_wsh_tau < 0.0f) return DKV_EINVAL;
    if (e.burst_max < 0 || e.burst_max > ctx->RING) return DKV_EINVAL;
    if (e.halo_enable < 0 || e.halo_peaks < 0) return DKV_EINVAL;
    if (e.s2_burst_next < 0 || e.s2_burst_next > ctx->RING) return DKV_EINVAL;
    ctx->ecc = e;
    ctx->meta_host.s1_wsh_tau = e.s1_wsh_tau;
    ctx->meta_host.burst_max = e.burst_max;
    ctx->meta_host.halo_enable = e.halo_enable ? 1 : 0;
    ctx->meta_host.halo_peaks = e.halo_peaks;
    ctx->meta_host.s2_burst_next = e.s2_burst_next;
    ctx->meta_host.base_sel = ctx->SEL;
    ctx->meta_host.ring_units = ctx->RING;
    ctx->meta_host.max_sel = ctx->RING;
    /* The ECC config is static across steps, so staging it once here is enough;
     * the per-step publish below only refreshes the scalars. */
    if (cudaMemcpyAsync(ctx->dev_meta, &ctx->meta_host, sizeof(ctx->meta_host),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
        return DKV_ECUDA;
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return DKV_ECUDA;
    return DKV_OK;
}

dkv_status dkv_get_last_wsh(dkv_core *ctx, int layer,
                            float *out_wsh_per_kv, int *out_sel_active_per_kv)
{
    if (!ctx || !ctx->dev_meta) return DKV_EINVAL;
    if (layer < 0 || layer >= ctx->L) return DKV_EINVAL;
    dkv_dev_meta m;
    if (cudaMemcpy(&m, ctx->dev_meta, sizeof m, cudaMemcpyDeviceToHost) != cudaSuccess)
        return DKV_ECUDA;
    for (int kv = 0; kv < ctx->HK && kv < DKV_MAX_KV_HEADS; ++kv) {
        if (out_wsh_per_kv) out_wsh_per_kv[kv] = m.last_wsh[kv];
        if (out_sel_active_per_kv) out_sel_active_per_kv[kv] = m.sel_active[kv];
    }
    return DKV_OK;
}
static size_t k1_shared_bytes(int D)
{
    /* sw[D] f32, tok0/tok1/rtk/rr1[KG] f32, rc[D*KG] u8, srow[D] u8,
     * fbuf[(D/32)*D] f32, fres[D/32] f32. */
    return (size_t)D * sizeof(float) +
           4 * (size_t)KG * sizeof(float) +
           (size_t)D * KG + (size_t)D +
           (size_t)(D / 32) * D * sizeof(float) +
           (size_t)(D / 32) * sizeof(float);
}

dkv_status dkv_prefill_encode_tile(dkv_core *c, int layer, int kv, int64_t tile,
                                   const void *k, const void *v, dkv_dt dt){
    if (!c || !k || !v) return DKV_EINVAL;
    if (layer < 0 || layer >= c->L || kv < 0 || kv >= c->HK) return DKV_EINVAL;
    if (tile < 0 || tile >= c->max_tiles) return DKV_EINVAL;
    /* One (tile, kv) pair: hk_batch == 1 keeps the caller's per-head
     * [KG][D] buffers meaningful; scratch slice = kind*1 + 0. */
    size_t shared = k1_shared_bytes(c->D);
    uint8_t *bl = c->base + (size_t)layer * c->HK * (size_t)c->max_tiles * (size_t)c->btb;
    uint8_t *rl = c->refine_dev + (size_t)layer * c->HK * (size_t)c->max_tiles * (size_t)c->rtb;
    if (c->D == 128)
        dkv_k_encode_tile<128><<<dim3(2, 1), 128, shared, c->stream>>>(
            k, v, (int)dt, bl, rl, c->max_tiles, (int)tile, kv, 1, c->k1_scratch);
    else
        dkv_k_encode_tile<256><<<dim3(2, 1), 256, shared, c->stream>>>(
            k, v, (int)dt, bl, rl, c->max_tiles, (int)tile, kv, 1, c->k1_scratch);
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
    const size_t per_tile = (size_t)KG * hk * c->D * esz;   /* tokens*HK*D */
    uint8_t *base_lyr = c->base
        + (size_t)layer * c->HK * (size_t)c->max_tiles * (size_t)c->btb;
    uint8_t *ref_lyr = c->refine_dev
        + (size_t)layer * c->HK * (size_t)c->max_tiles * (size_t)c->rtb;
    const size_t shared = k1_shared_bytes(c->D);
    for (int done = 0; done < n_tiles; done += chunk_tiles) {
        int nt = n_tiles - done;
        if (nt > chunk_tiles) nt = chunk_tiles;
        const void *kb = (const char *)k_batch + (size_t)done * per_tile;
        const void *vb = (const char *)v_batch + (size_t)done * per_tile;
        if (c->D == 128)
            dkv_k_encode_tile<128><<<dim3(2, nt * hk), 128, shared, c->stream>>>(
                kb, vb, (int)dt, base_lyr, ref_lyr, c->max_tiles,
                (int)(tile_start + done), 0, hk, c->k1_scratch);
        else
            dkv_k_encode_tile<256><<<dim3(2, nt * hk), 256, shared, c->stream>>>(
                kb, vb, (int)dt, base_lyr, ref_lyr, c->max_tiles,
                (int)(tile_start + done), 0, hk, c->k1_scratch);
        if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
    }
    int64_t end = (tile_start + n_tiles) * KG;
    if (end > c->valid_len) c->valid_len = end;
    return DKV_OK;
}
/* Softcap is a compile-time template bool so the default cap=0 path carries
 * no tanh and no per-score predicate: Phase-3 throughput is unchanged. */
template<int KD, bool CAP>
static void dkv_launch_k2a(dkv_core *c, const dkv_step *s, int layer,
                           int head_base, const uint8_t *base_lyr, float scaling)
{
    dkv_k_score_split<KD, CAP><<<dim3(DKV_SPLIT_MAX, c->HK), 256, 0, c->stream>>>(
        base_lyr, c->dev_meta, c->max_tiles, s->q, (int)s->q_dt, scaling,
        c->n_units_max,
        c->qrot + (size_t)layer * c->HQ * c->D,
        c->umass + (size_t)layer * c->HQ * c->n_units_max,
        c->umax + (size_t)layer * c->HQ * c->n_units_max,
        c->split_ws, c->G, head_base, c->logit_softcap);
}
template<int KD, bool CAP>
static void dkv_launch_k4a(dkv_core *c, const dkv_step *s, int layer,
                           const uint8_t *base_lyr, float scaling)
{
    dkv_k_refined_split<KD, CAP><<<dim3(K4_SPLITS, c->HK), 256, 0, c->stream>>>(
        base_lyr, c->max_tiles, c->HK,
        c->stage_ptr + (size_t)layer * c->HK * c->RING,
        c->selected + (size_t)layer * c->HK * c->RING, c->RING,
        c->qrot + (size_t)layer * c->HQ * c->D, s->q, (int)s->q_dt,
        s->sink_kv, s->tail_kv, (int)s->kv_dt,
        c->dev_meta, scaling, c->split_ws, c->G, c->logit_softcap);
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
    /* exact sink covers [0, sink_len) when requested; clamp so the regions
     * partition [0, t_end): sink [0,sink_t), shadow [sink_t,tail_start),
     * tail [tail_start,t_end). */
    int64_t sink_t = s->sink_len > 0 ? s->sink_len : 0;
    if (sink_t > tail_start) sink_t = tail_start;
    const uint8_t *base_lyr = c->base + (size_t)layer * c->HK * (size_t)c->max_tiles * (size_t)c->btb;
    float scaling = 1.0f / sqrtf((float)c->D);
    const float cap = c->logit_softcap;
    /* A6: the smem sagg[] window is fixed at min(n_units_max,16384) floats;
     * above 262K the kernel switches to sagg_dev inside the same launch. */
    size_t units_cap = c->n_units_max;
    if (units_cap > 16384) units_cap = 16384;
    size_t dyn = units_cap * sizeof(float);
    const int force_global = (s->flags & DKV_FORCE_GLOBAL_SAGG) ? 1 : 0;
/* publish the per-step scalars on the stream (not captured). The decode
     * kernels read them from c->dev_meta, so a captured graph replays with the
     * fresh t_end/tail_start. While capturing, the caller (adapter set_input)
     * already enqueued the H2D before the capture started. */
    {
        cudaStreamCaptureStatus capst = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(c->stream, &capst);
        if (capst == cudaStreamCaptureStatusNone) {
            dkv_publish_meta(c, t_end, tail_start, (int32_t)sink_t, c->valid_len);
        }
    }
    /* unfilled ranks must be a sentinel, not stale ids from an earlier
     * (longer) decode: after rollback n_units can be < sel. */
    cudaMemsetAsync(c->selected + (size_t)layer * c->HK * c->RING, 0xff,
                    (size_t)c->HK * c->RING * 4, c->stream);
    if (ev) cudaEventRecord(ev[0], c->stream);
    cudaMemsetAsync(c->umass + (size_t)layer * c->HQ * c->n_units_max, 0,
                    (size_t)c->HQ * c->n_units_max * 4, c->stream);
    /* umax must be per-step clean too: a merge reading beyond what this
     * step's scorer wrote must never see stale (rolled-back) or garbage
     * (fresh core) values. */
    cudaMemsetAsync(c->umax + (size_t)layer * c->HQ * c->n_units_max, 0,
                    (size_t)c->HQ * c->n_units_max * 4, c->stream);
    /* zero the split-K workspace every step: an empty slot is (m=0, l=0,
     * num=0), which contributes exp(0-M)*0 = 0 in any merge. The workspace is
     * stream-ordered and reused per layer, so one zeroing per step suffices. */
    cudaMemsetAsync(c->split_ws, 0,
                    (size_t)c->HQ * DKV_SPLIT_MAX * c->ws_stride * 4, c->stream);
    /* K2a: one launch per 4-head MMA sub-pass (A2: G>4 needs 2 passes, each
     * keeping its own ~fp22 rounding residual in B columns 4..7). */
    for (int p = 0; p < c->Gpass; ++p) {
        const int head_base = p * 4;
        if (cap > 0.0f) {
            if (c->D == 128) dkv_launch_k2a<128, true>(c, s, layer, head_base, base_lyr, scaling);
            else             dkv_launch_k2a<256, true>(c, s, layer, head_base, base_lyr, scaling);
        } else {
            if (c->D == 128) dkv_launch_k2a<128, false>(c, s, layer, head_base, base_lyr, scaling);
            else             dkv_launch_k2a<256, false>(c, s, layer, head_base, base_lyr, scaling);
        }
        if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
    }
    /* K2b: merge the split partials, normalize, aggregate and select. */
    if (c->D == 128)
        dkv_k_score_merge_select<128><<<c->HK, 256, dyn, c->stream>>>(
            c->mstat + (size_t)layer * c->HQ * 2,
            c->num + (size_t)layer * c->HQ * c->D,
            c->umass + (size_t)layer * c->HQ * c->n_units_max,
            c->umax + (size_t)layer * c->HQ * c->n_units_max,
            c->split_ws,
            c->selected + (size_t)layer * c->HK * c->RING,
            c->ring_slots + (size_t)layer * c->HK * c->RING, c->RING,
            c->dev_meta, c->n_units_max, c->G,
            c->sagg_dev + (size_t)layer * c->HK * c->n_units_max, force_global);
    else
        dkv_k_score_merge_select<256><<<c->HK, 256, dyn, c->stream>>>(
            c->mstat + (size_t)layer * c->HQ * 2,
            c->num + (size_t)layer * c->HQ * c->D,
            c->umass + (size_t)layer * c->HQ * c->n_units_max,
            c->umax + (size_t)layer * c->HQ * c->n_units_max,
            c->split_ws,
            c->selected + (size_t)layer * c->HK * c->RING,
            c->ring_slots + (size_t)layer * c->HK * c->RING, c->RING,
            c->dev_meta, c->n_units_max, c->G,
            c->sagg_dev + (size_t)layer * c->HK * c->n_units_max, force_global);
    if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
    if (ev) cudaEventRecord(ev[1], c->stream);
    /* K3: ring gather. Fixed grid HK*RING; ranks >= sel_active early-exit. */
    if (c->D == 128)
        dkv_k_ring_gather<128><<<c->HK * c->RING, 128, 0, c->stream>>>(
            c->selected + (size_t)layer * c->HK * c->RING,
            c->ring_slots + (size_t)layer * c->HK * c->RING,
            c->refine_dev + (size_t)layer * c->HK * (size_t)c->max_tiles * (size_t)c->rtb,
            c->max_tiles,
            c->ring + (size_t)layer * c->HK * c->RING * c->rub,
            c->ring_tag + (size_t)layer * c->HK * c->RING,
            c->ring_epoch + (size_t)layer * c->HK * c->RING,
            c->ring_clock + (size_t)layer,
            c->stage_ptr + (size_t)layer * c->HK * c->RING,
            c->stage_shadow + (size_t)layer * c->HK * c->RING,
            c->RING, c->RING, c->epoch, c->dev_meta, s->flags);
    else
        dkv_k_ring_gather<256><<<c->HK * c->RING, 128, 0, c->stream>>>(
            c->selected + (size_t)layer * c->HK * c->RING,
            c->ring_slots + (size_t)layer * c->HK * c->RING,
            c->refine_dev + (size_t)layer * c->HK * (size_t)c->max_tiles * (size_t)c->rtb,
            c->max_tiles,
            c->ring + (size_t)layer * c->HK * c->RING * c->rub,
            c->ring_tag + (size_t)layer * c->HK * c->RING,
            c->ring_epoch + (size_t)layer * c->HK * c->RING,
            c->ring_clock + (size_t)layer,
            c->stage_ptr + (size_t)layer * c->HK * c->RING,
            c->stage_shadow + (size_t)layer * c->HK * c->RING,
            c->RING, c->RING, c->epoch, c->dev_meta, s->flags);
    if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
    if (ev) cudaEventRecord(ev[2], c->stream);
    /* K4 split-K: stage 4a writes per-split partials into the K2 workspace
     * (stream-ordered after K2), stage 4b merges and emits. */
    if (c->D == 128) {
        if (cap > 0.0f) dkv_launch_k4a<128, true>(c, s, layer, base_lyr, scaling);
        else            dkv_launch_k4a<128, false>(c, s, layer, base_lyr, scaling);
        if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
        dkv_k_refined_merge<128><<<c->HK, 256, 0, c->stream>>>(
            c->mstat + (size_t)layer * c->HQ * 2,
            c->num + (size_t)layer * c->HQ * c->D,
            c->split_ws, scaling, (float *)s->out, c->G);
    } else {
        if (cap > 0.0f) dkv_launch_k4a<256, true>(c, s, layer, base_lyr, scaling);
        else            dkv_launch_k4a<256, false>(c, s, layer, base_lyr, scaling);
        if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
        dkv_k_refined_merge<256><<<c->HK, 256, 0, c->stream>>>(
            c->mstat + (size_t)layer * c->HQ * 2,
            c->num + (size_t)layer * c->HQ * c->D,
            c->split_ws, scaling, (float *)s->out, c->G);
    }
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
                + (size_t)layer * c->HK * (size_t)c->max_tiles * (size_t)c->btb;
            /* block=256 (8 warps, warp w dequantizes unit w of the tile). */
            if (c->D == 128)
                dkv_k_dequant_history_f16<128><<<dim3((unsigned)(n_base_tokens / KG), c->HK), 256, 0, c->stream>>>(
                    base_lyr, c->max_tiles, t_begin, n_base_tokens,
                    (uint16_t *)k_out, (uint16_t *)v_out, nkv, 0);
            else
                dkv_k_dequant_history_f16<256><<<dim3((unsigned)(n_base_tokens / KG), c->HK), 256, 0, c->stream>>>(
                    base_lyr, c->max_tiles, t_begin, n_base_tokens,
                    (uint16_t *)k_out, (uint16_t *)v_out, nkv, 0);
            if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
        }
        /* the exact rows and the GEMMs' zero padding only make sense over the
         * whole history (t_begin == 0); a tiled caller handles them itself.
         * grid=(nkv, HK): blockIdx.x = cell, blockIdx.y = KV head. */
        if (t_begin == 0) {
            if (c->D == 128)
                dkv_k_exact_f16<128><<<dim3((unsigned)nkv, c->HK), 128, 0, c->stream>>>(
                    sink_kv, tail_kv, sink_len, tail_start, t_end, nkv, c->HK,
                    (uint16_t *)k_out, (uint16_t *)v_out);
            else
                dkv_k_exact_f16<256><<<dim3((unsigned)nkv, c->HK), 256, 0, c->stream>>>(
                    sink_kv, tail_kv, sink_len, tail_start, t_end, nkv, c->HK,
                    (uint16_t *)k_out, (uint16_t *)v_out);
            if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
        }
    }
    return DKV_OK;
}
dkv_status dkv_dequant_history_q8(dkv_core *c, int layer, int64_t t_begin,
                                  int64_t n_base_tokens, const void *sink_kv,
                                  const void *tail_kv, dkv_dt kv_dt,
                                  int64_t sink_len, int64_t tail_start,
                                  int64_t t_end, void *k_out, void *v_out,
                                  int64_t nkv){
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
                + (size_t)layer * c->HK * (size_t)c->max_tiles * (size_t)c->btb;
            if (c->D == 128)
                dkv_k_dequant_history_q8<128><<<dim3((unsigned)(n_base_tokens / KG), c->HK), 256, 0, c->stream>>>(
                    base_lyr, c->max_tiles, t_begin, n_base_tokens,
                    (uint8_t *)k_out, (uint8_t *)v_out, nkv);
            else
                dkv_k_dequant_history_q8<256><<<dim3((unsigned)(n_base_tokens / KG), c->HK), 256, 0, c->stream>>>(
                    base_lyr, c->max_tiles, t_begin, n_base_tokens,
                    (uint8_t *)k_out, (uint8_t *)v_out, nkv);
            if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
        }
        if (t_begin == 0) {
            if (c->D == 128)
                dkv_k_exact_q8<128><<<dim3((unsigned)nkv, c->HK), 128, 0, c->stream>>>(
                    sink_kv, tail_kv, kv_dt, sink_len, tail_start, t_end, nkv, c->HK,
                    (uint8_t *)k_out, (uint8_t *)v_out);
            else
                dkv_k_exact_q8<256><<<dim3((unsigned)nkv, c->HK), 256, 0, c->stream>>>(
                    sink_kv, tail_kv, kv_dt, sink_len, tail_start, t_end, nkv, c->HK,
                    (uint8_t *)k_out, (uint8_t *)v_out);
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
        + (size_t)layer * c->HK * (size_t)c->max_tiles * (size_t)c->btb;
    if (c->D == 128)
        dkv_k_dequant_history_f16<128><<<dim3((unsigned)(n_base_tokens / KG), c->HK), 256, 0, c->stream>>>(
            base_lyr, c->max_tiles, t_begin, n_base_tokens,
            (uint16_t *)k_out, (uint16_t *)v_out, nkv, 0);
    else
        dkv_k_dequant_history_f16<256><<<dim3((unsigned)(n_base_tokens / KG), c->HK), 256, 0, c->stream>>>(
            base_lyr, c->max_tiles, t_begin, n_base_tokens,
            (uint16_t *)k_out, (uint16_t *)v_out, nkv, 0);
    if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
    return DKV_OK;
}
dkv_status dkv_dequant_chunk_f16(dkv_core *c, int layer, int64_t t_begin,
                                 int64_t n_base_tokens, void *k_out, void *v_out,
                                 int64_t nkv_stride){
    if (!c || !k_out || !v_out) return DKV_EINVAL;
    if (layer < 0 || layer >= c->L) return DKV_EINVAL;
    if (t_begin < 0 || n_base_tokens < 0) return DKV_EINVAL;
    if (t_begin % KG || n_base_tokens % KG) return DKV_EINVAL;
    if (t_begin + n_base_tokens > c->max_tiles * KG) return DKV_EINVAL;
    if (nkv_stride <= 0 || n_base_tokens == 0) return DKV_OK;
    const uint8_t *base_lyr = c->base
        + (size_t)layer * c->HK * (size_t)c->max_tiles * (size_t)c->btb;
    if (c->D == 128)
        dkv_k_dequant_history_f16<128><<<dim3((unsigned)(n_base_tokens / KG), c->HK), 256, 0, c->stream>>>(
            base_lyr, c->max_tiles, t_begin, n_base_tokens,
            (uint16_t *)k_out, (uint16_t *)v_out, nkv_stride, t_begin);
    else
        dkv_k_dequant_history_f16<256><<<dim3((unsigned)(n_base_tokens / KG), c->HK), 256, 0, c->stream>>>(
            base_lyr, c->max_tiles, t_begin, n_base_tokens,
            (uint16_t *)k_out, (uint16_t *)v_out, nkv_stride, t_begin);
    if (cudaGetLastError() != cudaSuccess) return DKV_ECUDA;
    return DKV_OK;
}
dkv_status dkv_exact_chunk_f16(dkv_core *c, const void *sink_kv,
                               const void *tail_kv, dkv_dt kv_dt,
                               int64_t sink_len, int64_t tail_start,
                               int64_t t_end, int64_t cell_base,
                               int64_t cell_count, void *k_out, void *v_out,
                               int64_t nkv_stride){
    if (!c || !k_out || !v_out) return DKV_EINVAL;
    if (cell_base < 0 || cell_count <= 0) return DKV_EINVAL;
    if (sink_len < 0 || sink_len > tail_start || tail_start > t_end) return DKV_EINVAL;
    if (nkv_stride <= 0) return DKV_EINVAL;
    if (c->D == 128)
        dkv_k_exact_chunk_f16<128><<<dim3((unsigned)cell_count, c->HK), 128, 0, c->stream>>>(
            sink_kv, tail_kv, kv_dt, sink_len, tail_start, t_end, nkv_stride, c->HK,
            cell_base, (uint16_t *)k_out, (uint16_t *)v_out);
    else
        dkv_k_exact_chunk_f16<256><<<dim3((unsigned)cell_count, c->HK), 256, 0, c->stream>>>(
            sink_kv, tail_kv, kv_dt, sink_len, tail_start, t_end, nkv_stride, c->HK,
            cell_base, (uint16_t *)k_out, (uint16_t *)v_out);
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



/* ------------------------------------------------------------------------- */
/* A6 dedicated gate: K2b must select cleanly at 512K/1M and the global sagg */
/* path must be bit-identical to the smem path at 262K (16,384 units).      */
/* ------------------------------------------------------------------------- */
int dkv_gpu_a6_test(void)
{
    const int HK = 4, G = 4, D = 256, SEL = 128, S = DKV_SPLIT_MAX;
    const int stride = 2 + D;
    const int HQ = HK * G;
    const int64_t Ls[3] = { 262144, 524288, 1048576 };
    int bad = 0;

    if (cudaFuncSetAttribute((const void *)&dkv_k_score_merge_select<256>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)(16384 * sizeof(float))) != cudaSuccess) {
        printf("  A6: merge smem opt-in failed\n");
        return 1;
    }

    float *hws = (float *)malloc((size_t)HQ * S * stride * sizeof(float));
    float *humass0 = (float *)malloc((size_t)HQ * 65536 * sizeof(float));
    float *humax0 = (float *)malloc((size_t)HQ * 65536 * sizeof(float));
    float *humassA = (float *)malloc((size_t)HQ * 65536 * sizeof(float));
    float *humassB = (float *)malloc((size_t)HQ * 65536 * sizeof(float));
    int32_t *hselA = (int32_t *)malloc((size_t)HK * SEL * sizeof(int32_t));
    int32_t *hselB = (int32_t *)malloc((size_t)HK * SEL * sizeof(int32_t));
    if (!hws || !humass0 || !humax0 || !humassA || !humassB || !hselA || !hselB) {
        printf("  A6: host alloc failed\n");
        return 1;
    }
    /* deterministic split partials: 32 live splits, 96 empty (m=0,l=0,num=0). */
    for (int hh = 0; hh < HQ; ++hh) {
        for (int sp = 0; sp < S; ++sp) {
            float *sl = hws + ((size_t)hh * S + sp) * stride;
            if (sp < 32) {
                sl[0] = -0.01f * (float)sp - 0.001f * (float)hh;
                sl[1] = 0.5f + 0.01f * (float)sp;
                for (int c = 0; c < D; ++c)
                    sl[2 + c] = sinf((float)(sp * 257 + c + hh * 13) * 1e-3f) * 0.01f;
            } else {
                for (int c = 0; c < stride; ++c) sl[c] = 0.0f;
            }
        }
    }
    for (int64_t i = 0; i < (int64_t)HQ * 65536; ++i)
        humass0[i] = 0.5f + fmodf((float)(i % 1000) * 0.37f + (float)(i / 65536) * 0.11f, 1.0f);
    for (int64_t i = 0; i < (int64_t)HQ * 65536; ++i)
        humax0[i] = -1.0f - 0.01f * (float)(i % 7);

    for (int li = 0; li < 3; ++li) {
        const int64_t L = Ls[li];
        const int64_t n_units = L / KU;
        /* only the first n_units entries of each head are live */
        float *dws = NULL, *dumass = NULL, *dumax = NULL, *dsagg = NULL;
        float *dmstat = NULL, *dnum = NULL;
        int32_t *dsel = NULL, *dslots = NULL;
        dkv_dev_meta *dmeta = NULL;
        size_t nbytes = (size_t)n_units * sizeof(float);
        if (cudaMalloc((void **)&dws, (size_t)HQ * S * stride * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **)&dumass, nbytes * HQ) != cudaSuccess ||
            cudaMalloc((void **)&dumax, nbytes * HQ) != cudaSuccess ||
            cudaMalloc((void **)&dsagg, nbytes * HK) != cudaSuccess ||
            cudaMalloc((void **)&dmstat, (size_t)HQ * 2 * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **)&dnum, (size_t)HQ * D * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **)&dsel, (size_t)HK * SEL * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void **)&dslots, (size_t)HK * SEL * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void **)&dmeta, sizeof(dkv_dev_meta)) != cudaSuccess) {
            printf("  A6 L=%lld: device alloc failed\n", (long long)L);
            bad = 1; goto a6_next;
        }
        cudaMemcpy(dws, hws, (size_t)HQ * S * stride * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dumass, humass0, nbytes * HQ, cudaMemcpyHostToDevice);
        cudaMemcpy(dumax, humax0, nbytes * HQ, cudaMemcpyHostToDevice);
        cudaMemset(dsagg, 0, nbytes * HK);
        dkv_dev_meta m = { L, L, L, 0, 0 };
        m.base_sel = SEL;
        m.ring_units = SEL;
        m.max_sel = SEL;
        cudaMemcpy(dmeta, &m, sizeof m, cudaMemcpyHostToDevice);

        const int npass = (li == 0) ? 2 : 1;
        for (int pass = 0; pass < npass; ++pass) {
            const int force_global = (li == 0 && pass == 1) ? 1 : 0;
            float *umass = (pass == 0) ? dumass : dumass;
            if (pass == 1) {
                cudaMemcpy(dumass, humass0, nbytes * HQ, cudaMemcpyHostToDevice);
                cudaMemset(dsagg, 0, nbytes * HK);
            }
            size_t dyn = (size_t)((n_units < 16384) ? n_units : 16384) * sizeof(float);
            cudaMemset(dsel, 0xff, (size_t)HK * SEL * sizeof(int32_t));
            dkv_k_score_merge_select<256><<<HK, 256, dyn>>>(
                dmstat, dnum, umass, dumax, dws, dsel, dslots, SEL, dmeta,
                n_units, G, dsagg, force_global);
            cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) {
                printf("  A6 L=%lld pass %d: launch failed: %s\n",
                       (long long)L, pass, cudaGetErrorString(e));
                bad = 1; goto a6_next;
            }
            cudaMemcpy((pass == 0) ? humassA : humassB, umass, nbytes * HQ, cudaMemcpyDeviceToHost);
            cudaMemcpy((pass == 0) ? hselA : hselB, dsel,
                       (size_t)HK * SEL * sizeof(int32_t), cudaMemcpyDeviceToHost);
        }
        if (li == 0) {
            int diff = memcmp(hselA, hselB, (size_t)HK * SEL * sizeof(int32_t)) != 0;
            int udiff = memcmp(humassA, humassB, nbytes * HQ) != 0;
            int validated = 1;
            for (int i = 0; i < HK * SEL; ++i)
                if (hselA[i] < 0 || hselA[i] >= n_units) validated = 0;
            printf("  A6 K2b L=%lld (n_units=%lld): smem vs global selected %s,"
                   " umass %s, selection range %s\n",
                   (long long)L, (long long)n_units,
                   diff ? "DIFF" : "bit-identical", udiff ? "DIFF" : "bit-identical",
                   validated ? "ok" : "OUT OF RANGE");
            if (diff || udiff || !validated) bad = 1;
        } else {
            int validated = 1, dup = 0;
            for (int i = 0; i < HK * SEL; ++i) {
                if (hselB[i] < 0 || hselB[i] >= n_units) validated = 0;
                for (int j = i + 1; j < HK * SEL; ++j)
                    if (hselB[i] == hselB[j] && (i / SEL) == (j / SEL)) ++dup;
            }
            printf("  A6 K2b L=%lld (n_units=%lld): global sagg path %s,"
                   " selection range %s, duplicate ids %d\n",
                   (long long)L, (long long)n_units,
                   (validated ? "clean" : "OUT OF RANGE"),
                   validated ? "ok" : "bad", dup);
            if (!validated || dup) bad = 1;
        }
a6_next:
        cudaFree(dws); cudaFree(dumass); cudaFree(dumax); cudaFree(dsagg);
        cudaFree(dmstat); cudaFree(dnum); cudaFree(dsel); cudaFree(dslots); cudaFree(dmeta);
    }
    free(hws); free(humass0); free(humax0); free(humassA); free(humassB);
    free(hselA); free(hselB);
    return bad;
}
