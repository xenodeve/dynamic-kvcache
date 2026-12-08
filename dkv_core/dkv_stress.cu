/* SPDX-License-Identifier: Apache-2.0 */
/* dkv_stress.cu - Worker 11: SFA16 scientific characterization & stress suite.
 *
 * GPU RULE: run ONLY on GPU 0 (RTX 4070 SUPER, sm_89):
 *   set CUDA_DEVICE_ORDER=PCI_BUS_ID && set CUDA_VISIBLE_DEVICES=0
 * GPU 1 (RTX 5060 Ti) is reserved for MIP and is never touched. No ncu/nsys.
 *
 * Build (standalone, against dkv_kernels.cu):
 *   nvcc -O3 -std=c++17 -Xcompiler "/MD" -I.
 *        -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120
 *        -o build\dkv_stress.exe dkv_stress.cu dkv_kernels.cu
 *
 * Questions measured:
 *  Q1 context-length latency/memory scaling (8 layers, steady-state shifted
 *     query with ~12% unit turnover), L = 4096 .. 262144, VRAM guard 11 GB.
 *  Q2 endurance (drifting steps @ L=32768) + multi-depth O(1) rollback
 *     (2048/1024/512/128) vs fresh cores: max abs diff + stale selected ids.
 *  Q3 breakdown boundary: SFA16 vs exact FP32 attention across L (sel=128)
 *     and across sel at L=65536.
 *  Q4 scattered/diffuse stress @ L=65536: Arm A SFA16 (shadow 100% + refine
 *     top-128) vs Arm B pure sparse top-128 drop (refined units + sink+tail
 *     exact, everything else weight 0) vs Arm C 3-bit shadow only, against
 *     exact FP32, on 4 attention distributions.
 *
 * Conventions (match dkv_selftest.cu): sink = 64 exact tokens, tail = 1024
 * exact tokens (tail_start = T-1024, or 64 for T <= 1088), GQA 4 q-heads per
 * KV head, DKV_LATE, fp32 q/kv_dt. Accuracy sections use 1 layer; the exact
 * reference is raw-space fp32 attention over the full context. Set
 * DKV_STRESS_QUICK=1 for a reduced smoke sweep.
 */
#include "dkv_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SINK 64
#define TAIL 1024
#define MAXN 300
#define WS_STRIDE (2 + KD)

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("  CUDA error %s @%d\n", cudaGetErrorString(e_), __LINE__); fflush(stdout); return -1; } } while (0)

/* local device helpers (static per TU; same bodies as dkv_kernels.cu) */
static __device__ __forceinline__ float load_dt(const void *p, int dt, long long i)
{
    if (dt == DKV_F32) return ((const float *)p)[i];
    uint32_t f = (uint32_t)((const uint16_t *)p)[i] << 16;
    float o; memcpy(&o, &f, 4); return o;
}
static __device__ __forceinline__ float wsum(float v)
{
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    return v;
}

/* ------------------------- hashing / noise ------------------------------ */
__host__ __device__ __forceinline__ uint32_t pcg32(uint32_t x)
{
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
__host__ __device__ __forceinline__ float u01(uint32_t s)
{
    return (float)(s >> 8) * (1.0f / 16777216.0f);
}
__host__ __device__ __forceinline__ float n01(uint32_t s)
{
    return (u01(pcg32(s)) + u01(pcg32(s ^ 0x9e3779b9u)) + u01(pcg32(s * 3u + 7u)) - 1.5f) * 2.0f;
}

/* ------------------------- device kernels ------------------------------- */

/* fp32 exact-attention reference, split-K online softmax. K,V [HK][T][KD],
 * q [HQ][KD]. Block = (split, q-head); warps walk tokens, lanes own 8
 * channels. ws slot per (q-head, split): (m, l, num[KD]). */
__global__ void k_exact_split(const float *K, const float *V, const float *q,
                              int64_t T, int S, float *ws)
{
    const int qi = blockIdx.y;            /* kv*4 + w */
    const int kv = qi >> 2;
    const int sp = blockIdx.x;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int64_t tps = (T + S - 1) / S;
    const int64_t t0 = (int64_t)sp * tps;
    const int64_t t1 = (t0 + tps < T) ? t0 + tps : T;
    __shared__ float sm[8], sl[8], smf[1], sN[8][KD];
    const float inv = 1.0f / sqrtf((float)KD);
    float qr[8];
    for (int k = 0; k < 8; ++k) qr[k] = q[(size_t)qi * KD + lane * 8 + k];
    float mw = -1e30f, lw = 0.0f, nd[8];
    for (int k = 0; k < 8; ++k) nd[k] = 0.0f;
    for (int64_t t = t0 + w; t < t1; t += 8) {
        const float *kr = K + ((size_t)kv * T + t) * KD;
        const float *vr = V + ((size_t)kv * T + t) * KD;
        float part = 0.0f;
        for (int k = 0; k < 8; ++k) part += qr[k] * kr[lane * 8 + k];
        float s = wsum(part) * inv;
        const float m2 = fmaxf(mw, s);
        const float fr = expf(mw - m2), e = expf(s - m2);
        mw = m2; lw = lw * fr + e;
        for (int k = 0; k < 8; ++k) nd[k] = nd[k] * fr + e * vr[lane * 8 + k];
    }
    if (lane == 0) { sm[w] = mw; sl[w] = lw; }
    __syncthreads();
    if (tid == 0) { float m = -1e30f; for (int i = 0; i < 8; ++i) if (sm[i] > m) m = sm[i]; smf[0] = m; }
    __syncthreads();
    for (int k = 0; k < 8; ++k) sN[w][lane * 8 + k] = nd[k];
    __syncthreads();
    float *p = ws + ((size_t)qi * S + sp) * WS_STRIDE;
    float l = 0.0f, n = 0.0f;
    for (int i = 0; i < 8; ++i) l += sl[i] * expf(sm[i] - smf[0]);
    for (int i = 0; i < 8; ++i) n += sN[i][tid] * expf(sm[i] - smf[0]);
    if (tid == 0) { p[0] = smf[0]; p[1] = l; }
    p[2 + tid] = n;
}

__global__ void k_exact_merge(const float *ws, int S, float *out)
{
    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    float M = -1e30f, den = 0.0f, n = 0.0f;
    for (int sp = 0; sp < S; ++sp)
        M = fmaxf(M, ws[((size_t)qi * S + sp) * WS_STRIDE]);
    for (int sp = 0; sp < S; ++sp) {
        const float *p = ws + ((size_t)qi * S + sp) * WS_STRIDE;
        const float e = expf(p[0] - M);
        den += p[1] * e;
        n += p[2 + tid] * e;
    }
    out[(size_t)qi * KD + tid] = n / den;
}

/* Arm B (pure sparse top-sel drop): refined (7-bit) logits/num on the same
 * top-sel units + exact sink/tail; all other tokens weight 0. Grid
 * (17, HK): s in [0,16) -> 8 selected ranks each (warps 0-3 = q-heads),
 * s==16 -> exact sink+tail scan (warps 4-7). Mirrors dkv_k_refined_split
 * with the shadow baseline removed. */
__global__ void k_armb_split(const uint8_t *base_lyr, int64_t tile_stride,
                             uint8_t **stage_ptr, const int32_t *selected, int sel,
                             const float *qrot, const void *q, int q_dt,
                             const void *sink_kv, const void *tail_kv, int kv_dt,
                             int64_t sink_t, int64_t tail_start, int64_t t_end,
                             float scaling, float *ws)
{
    const int kv = blockIdx.y;
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    const int c0 = lane * 8;
    if (s < 16 && w < 4) {
        float *slot = ws + ((size_t)(kv * 4 + w) * 17 + s) * WS_STRIDE;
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
            const unsigned u_off = (unsigned)((token0 % KG) / KU) * 6u;
            const unsigned ab = u_off & ~3u;
            uint64_t kbits[8];
            for (int k = 0; k < 8; ++k) {
                const uint8_t *row = kt + (size_t)(c0 + k) * K_ROW_BYTES;
                uint32_t w0 = *(const uint32_t *)(row + ab);
                uint32_t w1 = *(const uint32_t *)(row + ab + 4);
                kbits[k] = ((uint64_t)w0 | ((uint64_t)w1 << 32)) >> ((u_off & 3u) * 8u);
            }
            uint64_t kref[8];
            for (int k = 0; k < 8; ++k)
                kref[k] = *(const uint64_t *)(unit + (size_t)(c0 + k) * 8);
            int lt = (int)(token0 % KG);
            for (int tt = 0; tt < KU; ++tt, ++lt) {
                float kst = dkv_h2f(kmt[2 * KD + lt]);
                float vsc = dkv_h2f(vmt[lt]);
                float vzp = dkv_h2f(vmt[KG + lt]);
                const uint8_t *vp = vt + (size_t)lt * V_ROW_BYTES;
                const unsigned vab = ((unsigned)lane * 24u) >> 3 & ~3u;
                const unsigned vsh = (unsigned)lane * 24u - (vab << 3);
                const uint64_t vv = (uint64_t)*(const uint32_t *)(vp + vab)
                                  | ((uint64_t)*(const uint32_t *)(vp + vab + 4) << 32);
                const uint32_t wv = *(const uint32_t *)(unit + REFINE_UNIT_BYTES / 2
                                                       + (size_t)tt * 128 + (size_t)(c0 >> 1));
                float pr = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    float q3 = (float)((kbits[k] >> (3 * tt)) & 7u);
                    unsigned kr = (unsigned)(kref[k] >> ((tt >> 1) * 8 + ((tt & 1) << 2))) & 0xfu;
                    float qf = (q3 - 0.5f + ((float)kr + 0.5f) / 16.0f);
                    pr += qr[k] * ((qf * ksc[k] + kzp[k]) * kst);
                }
                float lr = wsum(pr) * scaling;
                if (lr > m_run) {
                    float f = expf(m_run - lr);
                    l_run *= f;
                    for (int k = 0; k < 8; ++k) nd[k] *= f;
                    m_run = lr;
                }
                float er = expf(lr - m_run);
                for (int k = 0; k < 8; ++k) {
                    float q3v = (float)((vv >> (vsh + 3 * k)) & 7u);
                    unsigned rv = (wv >> ((k >> 1) * 8 + ((k & 1) << 2))) & 0xfu;
                    float qfv = (q3v - 0.5f + ((float)rv + 0.5f) / 16.0f);
                    nd[k] += er * ((qfv * vsc + vzp) * vch[k]);
                }
                l_run += er;
            }
        }
        if (lane == 0) { slot[0] = m_run; slot[1] = l_run; }
        for (int k = 0; k < 8; ++k) slot[2 + c0 + k] = nd[k];
    } else if (s == 16 && w >= 4) {
        /* exact sink + tail, raw space (copy of K4's slot-16 scan) */
        const int h = w - 4;
        float *slot = ws + ((size_t)(kv * 4 + h) * 17 + 16) * WS_STRIDE;
        float qr[8];
        for (int k = 0; k < 8; ++k)
            qr[k] = load_dt(q, q_dt, (int64_t)(kv * 4 + h) * KD + c0 + k);
        float m_run = -1e30f, l_run = 0.0f, N[8];
        for (int k = 0; k < 8; ++k) N[k] = 0.0f;
        for (int pass = 0; pass < 2; ++pass) {
            int64_t a = pass == 0 ? 0 : tail_start;
            int64_t b = pass == 0 ? sink_t : t_end;
            const void *kvp = pass == 0 ? sink_kv : tail_kv;
            for (int64_t t = a; t < b; ++t) {
                int64_t lt = pass == 0 ? t : (t - tail_start);
                float part = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    int c = c0 + k;
                    part += qr[k] * load_dt(kvp, kv_dt, (lt * 2 + 0) * (int64_t)4 * KD + (int64_t)kv * KD + c);
                }
                float le = wsum(part) * scaling;
                if (le > m_run) {
                    float f = expf(m_run - le);
                    l_run *= f;
                    for (int k = 0; k < 8; ++k) N[k] *= f;
                    m_run = le;
                }
                float we = expf(le - m_run);
                for (int k = 0; k < 8; ++k) {
                    int c = c0 + k;
                    N[k] += we * load_dt(kvp, kv_dt, (lt * 2 + 1) * (int64_t)4 * KD + (int64_t)kv * KD + c);
                }
                l_run += we;
            }
        }
        if (lane == 0) { slot[0] = m_run; slot[1] = l_run; }
        for (int k = 0; k < 8; ++k) slot[2 + c0 + k] = N[k];
    }
}

__global__ void k_armb_merge(const float *ws, float scaling, float *out)
{
    const int kv = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    const int c0 = lane * 8;
    if (w >= 4) return;
    const int qi = kv * 4 + w;
    const float *row = ws + (size_t)qi * 17 * WS_STRIDE;
    float M = -1e30f;
    for (int s = 0; s < 17; ++s) M = fmaxf(M, row[(size_t)s * WS_STRIDE]);
    float den = 0.0f, N[8];
    for (int k = 0; k < 8; ++k) N[k] = 0.0f;
    for (int s = 0; s < 17; ++s) {
        const float *sl = row + (size_t)s * WS_STRIDE;
        float f = expf(sl[0] - M);
        den += f * sl[1];
        for (int k = 0; k < 8; ++k) N[k] += f * sl[2 + c0 + k];
    }
    float rd = den != 0.0f ? 1.0f / den : 0.0f;
    for (int k = 0; k < 8; ++k) N[k] *= rd;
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
    for (int k = 0; k < 8; ++k) out[(size_t)qi * KD + lane * 8 + k] = N[k] * scaling;
}

/* Arm C (3-bit shadow only, no refine): merge the K2 shadow state
 * (mstat, num) with the exact sink/tail, no unit deltas. Grid HK. */
__global__ void k_armc(const float *mstat, const float *num, const void *q, int q_dt,
                       const void *sink_kv, const void *tail_kv, int kv_dt,
                       int64_t sink_t, int64_t tail_start, int64_t t_end,
                       float scaling, float *out)
{
    const int kv = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    const int c0 = lane * 8;
    if (w >= 4) return;
    const int qi = kv * 4 + w;
    const float M = mstat[(size_t)qi * 2 + 0];
    const float Zs = mstat[(size_t)qi * 2 + 1];
    float qr[8];
    for (int k = 0; k < 8; ++k)
        qr[k] = load_dt(q, q_dt, (int64_t)qi * KD + c0 + k);
    float m_e = -1e30f, l_e = 0.0f, E[8];
    for (int k = 0; k < 8; ++k) E[k] = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        int64_t a = pass == 0 ? 0 : tail_start;
        int64_t b = pass == 0 ? sink_t : t_end;
        const void *kvp = pass == 0 ? sink_kv : tail_kv;
        for (int64_t t = a; t < b; ++t) {
            int64_t lt = pass == 0 ? t : (t - tail_start);
            float part = 0.0f;
            for (int k = 0; k < 8; ++k) {
                int c = c0 + k;
                part += qr[k] * load_dt(kvp, kv_dt, (lt * 2 + 0) * (int64_t)4 * KD + (int64_t)kv * KD + c);
            }
            float le = wsum(part) * scaling;
            if (le > m_e) {
                float f = expf(m_e - le);
                l_e *= f;
                for (int k = 0; k < 8; ++k) E[k] *= f;
                m_e = le;
            }
            float we = expf(le - m_e);
            for (int k = 0; k < 8; ++k) {
                int c = c0 + k;
                E[k] += we * load_dt(kvp, kv_dt, (lt * 2 + 1) * (int64_t)4 * KD + (int64_t)kv * KD + c);
            }
            l_e += we;
        }
    }
    const float Mf = fmaxf(M, m_e);
    const float fac = expf(M - Mf), fe = expf(m_e - Mf);
    const float den = fac * Zs + fe * l_e;
    const float rd = den != 0.0f ? 1.0f / den : 0.0f;
    float N[8];
    for (int k = 0; k < 8; ++k) N[k] = fac * num[(size_t)qi * KD + c0 + k] * rd;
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
    for (int k = 0; k < 8; ++k)
        out[(size_t)qi * KD + lane * 8 + k] = N[k] * scaling + E[k] * fe * rd;
}

/* --------------------- data / drift helpers ----------------------------- */

__global__ void k_noise_fill(float *K, float *V, size_t total, uint32_t seed, float sig_k)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t step = (size_t)gridDim.x * blockDim.x;
    for (; i < total; i += step) {
        K[i] = n01(pcg32((uint32_t)(i & 0xffffffffu) ^ seed)) * sig_k;
        V[i] = n01(pcg32((uint32_t)(i & 0xffffffffu) ^ (seed * 3u + 11u)));
    }
}

__global__ void k_needle_write(float *K, const float *ndir, const int64_t *npos,
                               int n_needles, float amp, int64_t T)
{
    const int j = blockIdx.x, g = blockIdx.y;
    if (j >= n_needles) return;
    const int c = threadIdx.x;
    const int64_t p = npos[(size_t)g * MAXN + j];
    K[((size_t)g * T + p) * KD + c] = amp * ndir[(size_t)g * KD + c];
}

/* pack sink/tail exact rows from K,V [HK][T][KD] into [tokens][2][HK][KD] */
__global__ void k_pack_st(const float *K, const float *V, int64_t src0, int n_tok,
                          int64_t T, float *dst)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_tok * 2 * 4 * KD;
    const size_t step = (size_t)gridDim.x * blockDim.x;
    for (; i < total; i += step) {
        const int c = (int)(i % KD);
        const int kv = (int)((i / KD) % 4);
        const int j = (int)((i / (KD * 4)) % 2);
        const int t = (int)(i / (KD * 4 * 2));
        const float *src = j ? V : K;
        dst[i] = src[((size_t)kv * T + src0 + t) * KD + c];
    }
}

__global__ void k_wgen(float *w, uint32_t seed)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)16 * KD) w[i] = n01(pcg32(seed + (uint32_t)i * 2654435761u));
}

/* q <- 16 * normalize(q + delta*w): keeps ||q|| ~ sqrt(D) = 16 */
__global__ void k_drift(float *q, const float *w, float delta)
{
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float ss[256];
    float v = q[(size_t)h * KD + tid] + delta * w[(size_t)h * KD + tid];
    ss[tid] = v * v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) ss[tid] += ss[tid + s];
        __syncthreads();
    }
    const float inv = 16.0f * rsqrtf(ss[0] + 1e-12f);
    q[(size_t)h * KD + tid] = v * inv;
}

/* --------------------------- host helpers ------------------------------- */

static dkv_core *make_core(int layers, int64_t max_ctx, int sel, size_t *vram_delta)
{
    dkv_config cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.n_layers = layers; cfg.n_kv = 4; cfg.n_q = 16;
    cfg.head_dim = KD; cfg.group = KG; cfg.unit = KU;
    cfg.pages_per_sel = sel; cfg.units_per_head = (int)(max_ctx / KU);
    cfg.ring_units = 512; cfg.sink = SINK; cfg.max_ctx = max_ctx;
    cfg.device = 0; cfg.pinned_refine_bytes = 0;
    size_t f0 = 0, t0 = 0;
    cudaMemGetInfo(&f0, &t0);
    dkv_core *c = NULL;
    if (dkv_init(&cfg, &c) != DKV_OK) return NULL;
    if (vram_delta) {
        size_t f1 = 0, t1 = 0;
        cudaMemGetInfo(&f1, &t1);
        *vram_delta = f0 - f1;
    }
    return c;
}

static int encode_simple(dkv_core *c, const float *dkt, const float *dvt, int64_t tiles)
{
    for (int l = 0; l < c->L; ++l)
        for (int kv = 0; kv < c->HK; ++kv)
            for (int64_t t = 0; t < tiles; ++t)
                if (dkv_prefill_encode_tile(c, l, kv, t, dkt, dvt, DKV_F32) != DKV_OK) return -1;
    return dkv_sync(c) == DKV_OK ? 0 : -1;
}

/* tile-KV convention (dkv_selftest run_microbench): every token carries the
 * same 128x256 K,V tile. Builds sink/tail exact rows on the host. */
static void build_st_tile(const float *hk, const float *hv, int64_t tail_start,
                          int64_t n_tail, float *sink, float *tail)
{
    for (int t = 0; t < SINK; ++t)
        for (int j = 0; j < 2; ++j)
            for (int kv = 0; kv < 4; ++kv)
                for (int c = 0; c < KD; ++c) {
                    const float *src = j ? hv : hk;
                    sink[((size_t)t * 2 + j) * 4 * KD + (size_t)kv * KD + c] = src[(size_t)t * KD + c];
                }
    for (int64_t m = 0; m < n_tail; ++m) {
        const int64_t tg = tail_start + m;
        for (int j = 0; j < 2; ++j)
            for (int kv = 0; kv < 4; ++kv)
                for (int c = 0; c < KD; ++c) {
                    const float *src = j ? hv : hk;
                    tail[((size_t)m * 2 + j) * 4 * KD + (size_t)kv * KD + c] = src[(size_t)(tg % KG) * KD + c];
                }
    }
}

/* predicted VRAM of a dkv_init core (mirrors dkv_selftest accounting) */
static double pred_vram_mib(int layers, int64_t max_ctx, int sel)
{
    const int64_t mt = (max_ctx + KG - 1) / KG;
    const int64_t nu = mt * (KG / KU);
    const double base = (double)layers * 4 * mt * BASE_TILE_BYTES;
    const double ring = (double)layers * 4 * 512 * REFINE_UNIT_BYTES;
    const double small = (double)layers * 4 * 512 * 8 + (double)layers * 4
                       + (double)layers * 4 * sel * 9 + (double)layers * 4 * 16 * 2 * 4
                       + (double)layers * 4 * 16 * KD * 8
                       + 2.0 * (double)layers * 4 * 4 * nu * 4
                       + (double)layers * 4 * sel * 4 + (double)layers * 4 * mt * 4
                       + 4.0 * 4 * 128 * WS_STRIDE * 4;
    return (base + ring + small) / 1048576.0;
}

static void metrics(const float *a, const float *b, double *rel2, double *rel2max, double *cosmin)
{
    double num = 0, den = 0, rmax = 0, cmin = 1e30;
    for (int h = 0; h < 16; ++h) {
        double nh = 0, dh = 0, dot = 0, na = 0, nb = 0;
        for (int c = 0; c < KD; ++c) {
            const double x = a[(size_t)h * KD + c], y = b[(size_t)h * KD + c];
            const double d = x - y;
            nh += d * d; dh += y * y; dot += x * y; na += x * x; nb += y * y;
        }
        num += nh; den += dh;
        const double rl = sqrt(nh) / sqrt(dh + 1e-30);
        if (rl > rmax) rmax = rl;
        const double cs = dot / (sqrt(na) * sqrt(nb) + 1e-30);
        if (cs < cmin) cmin = cs;
    }
    *rel2 = sqrt(num) / sqrt(den + 1e-30);
    *rel2max = rmax;
    *cosmin = cmin;
}

/* needle-aligned query group: q_h = 16*(0.9 u_g + 0.436 v_h), ||q_h|| ~ 16 */
static void gen_q(float *q, uint32_t seed)
{
    float u[4][KD], v[16][KD];
    for (int g = 0; g < 4; ++g) {
        double n = 0;
        for (int c = 0; c < KD; ++c) { u[g][c] = n01(pcg32(seed + 1000u * (uint32_t)g + (uint32_t)c)); n += (double)u[g][c] * u[g][c]; }
        n = sqrt(n);
        for (int c = 0; c < KD; ++c) u[g][c] = (float)(u[g][c] / n);
    }
    for (int h = 0; h < 16; ++h) {
        const int g = h / 4;
        double n = 0, d = 0;
        for (int c = 0; c < KD; ++c) v[h][c] = n01(pcg32(seed * 3u + 7u + 1000u * (uint32_t)h + (uint32_t)c));
        for (int c = 0; c < KD; ++c) d += (double)v[h][c] * u[g][c];
        for (int c = 0; c < KD; ++c) { v[h][c] = (float)(v[h][c] - d * u[g][c]); n += (double)v[h][c] * v[h][c]; }
        n = sqrt(n);
        for (int c = 0; c < KD; ++c) v[h][c] = (float)(v[h][c] / n);
        for (int c = 0; c < KD; ++c) q[(size_t)h * KD + c] = 16.0f * (0.9f * u[g][c] + 0.436f * v[h][c]);
    }
}

static int cmp_dbl(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

static int nan_inf_count(const float *v, size_t n)
{
    int bad = 0;
    for (size_t i = 0; i < n; ++i) if (!isfinite(v[i])) ++bad;
    return bad;
}

static float *dalloc_f(size_t n)
{
    float *p = NULL;
    if (cudaMalloc((void **)&p, n * 4) != cudaSuccess) return NULL;
    return p;
}

/* ------------------------- accuracy harness ----------------------------- */

typedef struct {
    double a_rel2, a_rel2max, a_cosmin;
    double b_rel2, b_rel2max, b_cosmin;
    double c_rel2, c_rel2max, c_cosmin;
} acc_res;

/* dist: (n_needles, amp, sig_k). One layer, sel units, sink+tail exact. */
static int run_accuracy(int64_t T, int sel, int n_needles, float amp, float sig_k,
                        uint32_t seed, acc_res *res)
{
    const int64_t tail_start = T > SINK + TAIL ? T - TAIL : SINK;
    const int S = (int)(T / 1024 < 8 ? 8 : (T / 1024 > 64 ? 64 : T / 1024));
    const size_t NKV = (size_t)4 * (size_t)T * KD;
    int ret = -1;
    dkv_core *c = NULL;
    float *hq = NULL, *hnd = NULL, *hA = NULL, *hB = NULL, *hC = NULL, *hE = NULL;
    int64_t *hnpos = NULL;
    unsigned char *used = NULL;
    float *dq = NULL, *dnd = NULL, *dK = NULL, *dV = NULL, *dsink = NULL, *dtail = NULL;
    float *doutA = NULL, *doutB = NULL, *doutC = NULL, *doutE = NULL, *dwsE = NULL, *dwsB = NULL;
    int64_t *dnpos = NULL;

    memset(res, 0, sizeof *res);
    c = make_core(1, T, sel, NULL);
    if (!c) { printf("  init failed (T=%lld sel=%d)\n", (long long)T, sel); goto done; }

    hq = (float *)malloc((size_t)16 * KD * 4);
    hnd = (float *)malloc((size_t)4 * KD * 4);
    hnpos = (int64_t *)malloc((size_t)4 * MAXN * 8);
    used = (unsigned char *)calloc((size_t)T, 1);
    hA = (float *)malloc((size_t)16 * KD * 4); hB = (float *)malloc((size_t)16 * KD * 4);
    hC = (float *)malloc((size_t)16 * KD * 4); hE = (float *)malloc((size_t)16 * KD * 4);
    if (!hq || !hnd || !hnpos || !used || !hA || !hB || !hC || !hE) { printf("  host alloc failed\n"); goto done; }
    gen_q(hq, seed);
    for (int g = 0; g < 4; ++g)
        for (int cc = 0; cc < KD; ++cc) hnd[(size_t)g * KD + cc] = hq[(size_t)(g * 4) * KD + cc] / 16.0f;
    for (int g = 0; g < 4; ++g)
        for (int j = 0; j < MAXN; ++j) {
            if (j < n_needles) {
                const int64_t span = T - TAIL - SINK;
                int64_t p = SINK + (int64_t)(pcg32(seed * 17u + 1000u * (uint32_t)g + (uint32_t)j) % (uint32_t)span);
                while (used[p]) p = (p + 1 - SINK) % span + SINK;
                used[p] = 1;
                hnpos[(size_t)g * MAXN + j] = p;
            } else hnpos[(size_t)g * MAXN + j] = -1;
        }
    dq = dalloc_f((size_t)16 * KD); dnd = dalloc_f((size_t)4 * KD);
    dK = dalloc_f(NKV); dV = dalloc_f(NKV);
    doutA = dalloc_f((size_t)16 * KD); doutB = dalloc_f((size_t)16 * KD);
    doutC = dalloc_f((size_t)16 * KD); doutE = dalloc_f((size_t)16 * KD);
    dwsE = dalloc_f((size_t)16 * S * WS_STRIDE);
    dwsB = dalloc_f((size_t)16 * 17 * WS_STRIDE);
    dsink = dalloc_f((size_t)SINK * 2 * 4 * KD);
    dtail = dalloc_f((size_t)(T - tail_start) * 2 * 4 * KD);
    if (!dq || !dnd || !dK || !dV || !doutA || !doutB || !doutC || !doutE || !dwsE || !dwsB || !dsink || !dtail) {
        printf("  device alloc failed (T=%lld)\n", (long long)T); goto done;
    }
    if (cudaMalloc((void **)&dnpos, (size_t)4 * MAXN * 8) != cudaSuccess) { printf("  npos alloc failed\n"); goto done; }
    CK(cudaMemcpy(dq, hq, (size_t)16 * KD * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dnd, hnd, (size_t)4 * KD * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dnpos, hnpos, (size_t)4 * MAXN * 8, cudaMemcpyHostToDevice));

    /* generate KV: noise, then needles */
    {
        const size_t nb = (NKV + 255) / 256;
        const int blocks = (int)(nb > 2048 ? 2048 : nb);
        k_noise_fill<<<blocks, 256>>>(dK, dV, NKV, seed, sig_k);
        if (n_needles > 0)
            k_needle_write<<<dim3(n_needles, 4), KD>>>(dK, dnd, dnpos, n_needles, amp, T);
        CK(cudaGetLastError());
    }
    /* pack exact sink/tail rows */
    k_pack_st<<<64, 256>>>(dK, dV, 0, SINK, T, dsink);
    k_pack_st<<<64, 256>>>(dK, dV, tail_start, (int)(T - tail_start), T, dtail);
    CK(cudaGetLastError());

    /* prefill from the device arrays */
    for (int kv = 0; kv < 4; ++kv)
        for (int64_t t = 0; t < T / KG; ++t)
            if (dkv_prefill_encode_tile(c, 0, kv, t,
                                        dK + ((size_t)kv * T + t * KG) * KD,
                                        dV + ((size_t)kv * T + t * KG) * KD,
                                        DKV_F32) != DKV_OK) {
                printf("  prefill failed\n"); goto done;
            }
    if (dkv_sync(c) != DKV_OK) { printf("  prefill sync failed\n"); goto done; }

    /* Arm A: SFA16 official decode path */
    {
        dkv_step s;
        memset(&s, 0, sizeof s);
        s.layer = 0; s.q = dq; s.q_dt = DKV_F32; s.t_end = T;
        s.sink_kv = dsink; s.sink_len = SINK;
        s.tail_kv = dtail; s.tail_start = tail_start; s.kv_dt = DKV_F32;
        s.out = doutA; s.flags = DKV_LATE;
        if (dkv_decode_step(c, &s) != DKV_OK) { printf("  decode failed\n"); goto done; }
        if (dkv_sync(c) != DKV_OK) { printf("  decode sync failed\n"); goto done; }
    }
    /* Arm B: refined top-sel drop, same selected units (needs stage_ptr) */
    k_armb_split<<<dim3(17, 4), 256>>>(c->base, c->max_tiles, c->stage_ptr,
                                       c->selected, c->SEL, c->qrot, dq, DKV_F32,
                                       dsink, dtail, DKV_F32,
                                       SINK, tail_start, T, 1.0f / sqrtf((float)KD), dwsB);
    k_armb_merge<<<4, 256>>>(dwsB, 1.0f / sqrtf((float)KD), doutB);
    /* Arm C: shadow only */
    k_armc<<<4, 256>>>(c->mstat, c->num, dq, DKV_F32, dsink, dtail, DKV_F32,
                       SINK, tail_start, T, 1.0f / sqrtf((float)KD), doutC);
    /* exact FP32 reference */
    k_exact_split<<<dim3(S, 16), 256>>>(dK, dV, dq, T, S, dwsE);
    k_exact_merge<<<16, 256>>>(dwsE, S, doutE);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    CK(cudaMemcpy(hA, doutA, (size_t)16 * KD * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hB, doutB, (size_t)16 * KD * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hC, doutC, (size_t)16 * KD * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hE, doutE, (size_t)16 * KD * 4, cudaMemcpyDeviceToHost));
    metrics(hA, hE, &res->a_rel2, &res->a_rel2max, &res->a_cosmin);
    metrics(hB, hE, &res->b_rel2, &res->b_rel2max, &res->b_cosmin);
    metrics(hC, hE, &res->c_rel2, &res->c_rel2max, &res->c_cosmin);
    ret = 0;
done:
    if (c) dkv_free(c);
    cudaFree(dq); cudaFree(dnd); cudaFree(dnpos); cudaFree(dK); cudaFree(dV);
    cudaFree(dsink); cudaFree(dtail);
    cudaFree(doutA); cudaFree(doutB); cudaFree(doutC); cudaFree(doutE);
    cudaFree(dwsE); cudaFree(dwsB);
    free(hq); free(hnd); free(hnpos); free(used);
    free(hA); free(hB); free(hC); free(hE);
    cudaDeviceSynchronize();
    return ret;
}

/* --------------------- Q1: scale + shifted query ------------------------ */

/* calibrate the per-step query drift so steady-state unit turnover ~12%.
 * Uses per-token noise KV (tile-KV would make all unit masses tie). */
static float calibrate_drift(int64_t T)
{
    const int L = 8;
    float delta = 0.01f;
    dkv_core *c = make_core(L, T, 128, NULL);
    float *dK = NULL, *dV = NULL, *dq = NULL, *dw = NULL, *dout = NULL;
    float *dsink = NULL, *dtail = NULL, *hq = NULL;
    int ok = 0;
    if (c) {
        dK = dalloc_f((size_t)4 * T * KD); dV = dalloc_f((size_t)4 * T * KD);
        dq = dalloc_f((size_t)16 * KD); dw = dalloc_f((size_t)16 * KD);
        dout = dalloc_f((size_t)16 * KD);
        dsink = dalloc_f((size_t)SINK * 2 * 4 * KD);
        dtail = dalloc_f((size_t)TAIL * 2 * 4 * KD);
        hq = (float *)malloc((size_t)16 * KD * 4);
    }
    if (c && dK && dV && dq && dw && dout && dsink && dtail && hq) {
        gen_q(hq, 0xA1u);
        k_noise_fill<<<2048, 256>>>(dK, dV, (size_t)4 * T * KD, 0x77u, 1.0f);
        k_pack_st<<<64, 256>>>(dK, dV, 0, SINK, T, dsink);
        k_pack_st<<<64, 256>>>(dK, dV, T - TAIL, TAIL, T, dtail);
        if (cudaMemcpy(dq, hq, (size_t)16 * KD * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaGetLastError() == cudaSuccess) {
            int bad = 0;
            for (int l = 0; l < L && !bad; ++l)
                for (int kv = 0; kv < 4 && !bad; ++kv)
                    for (int64_t t = 0; t < T / KG && !bad; ++t)
                        if (dkv_prefill_encode_tile(c, l, kv, t,
                                                    dK + ((size_t)kv * T + t * KG) * KD,
                                                    dV + ((size_t)kv * T + t * KG) * KD,
                                                    DKV_F32) != DKV_OK) bad = 1;
            if (!bad && dkv_sync(c) == DKV_OK) ok = 1;
        }
    }
    if (ok) {
        dkv_step s;
        memset(&s, 0, sizeof s);
        s.q = dq; s.q_dt = DKV_F32; s.sink_kv = dsink; s.sink_len = SINK;
        s.tail_kv = dtail; s.tail_start = T - TAIL; s.kv_dt = DKV_F32;
        s.out = dout; s.flags = DKV_LATE; s.t_end = T;
        for (int attempt = 0; attempt < 5; ++attempt) {
            for (int r = 0; r < 8; ++r) {          /* warm ring */
                k_wgen<<<16, 256>>>(dw, 0x2222u + (uint32_t)r * 7919u);
                k_drift<<<16, 256>>>(dq, dw, delta);
                for (int l = 0; l < L; ++l) { s.layer = l; dkv_decode_step(c, &s); }
            }
            if (dkv_sync(c) != DKV_OK) break;
            int32_t c0[8], c1[8];
            cudaMemcpy(c0, c->ring_clock, sizeof c0, cudaMemcpyDeviceToHost);
            const int steps = 12;
            for (int r = 0; r < steps; ++r) {
                k_wgen<<<16, 256>>>(dw, 0x3333u + (uint32_t)r * 7919u);
                k_drift<<<16, 256>>>(dq, dw, delta);
                for (int l = 0; l < L; ++l) { s.layer = l; dkv_decode_step(c, &s); }
            }
                dkv_sync(c);
                cudaMemcpy(c1, c->ring_clock, sizeof c1, cudaMemcpyDeviceToHost);
            long miss = 0;
            for (int l = 0; l < L; ++l) miss += c1[l] - c0[l];
            const double turnover = (double)miss / ((double)steps * L * 4 * 128);
            printf("  drift calib: delta %.5f -> turnover %.3f\n", delta, turnover);
            fflush(stdout);
            if (turnover >= 0.10 && turnover <= 0.15) break;
            delta *= (float)(0.12 / (turnover > 1e-4 ? turnover : 1e-4));
            if (delta > 0.4f) delta = 0.4f;
            if (delta < 1e-4f) delta = 1e-4f;
        }
    } else {
        printf("  drift calib failed; delta = %.5f\n", delta);
    }
    dkv_free(c);
    cudaFree(dK); cudaFree(dV); cudaFree(dq); cudaFree(dw); cudaFree(dout);
    cudaFree(dsink); cudaFree(dtail);
    free(hq);
    cudaDeviceSynchronize();
    return delta;
}

/* ---- Q0: batched prefill encode vs serial (16 tiles x 4 KV = 64 pairs) ----
 * Parity: one noise fill laid out per-head-contiguous [4][T][KD] (the
 * dkv_prefill_encode_tile contract), host-transposed to token-major
 * [T][4][KD] (the dkv_prefill_encode_batch contract), encoded once per pair
 * on core A (serial) and once with a single batch call on core B; base tiles
 * and refine bytes must be identical. Timing: 50 reps of the 64-pair
 * workload each way. */
static int q0_batch_k1(void)
{
    const int NT = 16;
    const int64_t T = (int64_t)NT * KG;
    printf("\n== Q0: K1 batched prefill encode vs serial (%d tiles x 4 KV = 64 pairs) ==\n", NT);
    dkv_core *ca = make_core(1, T, 128, NULL);
    dkv_core *cb = make_core(1, T, 128, NULL);
    const size_t nk = (size_t)4 * T * KD;
    float *dKc = dalloc_f(nk), *dVc = dalloc_f(nk);
    float *dKb = dalloc_f(nk), *dVb = dalloc_f(nk);
    float *hK = (float *)malloc(nk * 4), *hV = (float *)malloc(nk * 4);
    float *hKb = (float *)malloc(nk * 4), *hVb = (float *)malloc(nk * 4);
    if (!ca || !cb || !dKc || !dVc || !dKb || !dVb || !hK || !hV || !hKb || !hVb) {
        printf("  init/alloc failed\n");
        if (ca) dkv_free(ca); if (cb) dkv_free(cb);
        if (dKc) cudaFree(dKc); if (dVc) cudaFree(dVc);
        if (dKb) cudaFree(dKb); if (dVb) cudaFree(dVb);
        if (hK) free(hK); if (hV) free(hV);
        if (hKb) free(hKb); if (hVb) free(hVb);
        return -1;
    }
    k_noise_fill<<<2048, 256>>>(dKc, dVc, nk, 0x51u, 1.0f);
    cudaMemcpy(hK, dKc, nk * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hV, dVc, nk * 4, cudaMemcpyDeviceToHost);
    for (int64_t tok = 0; tok < T; ++tok)          /* [4][T][KD] -> [T][4][KD] */
        for (int kv = 0; kv < 4; ++kv)
            for (int d = 0; d < KD; ++d) {
                hKb[(tok * 4 + kv) * KD + d] = hK[(kv * T + tok) * KD + d];
                hVb[(tok * 4 + kv) * KD + d] = hV[(kv * T + tok) * KD + d];
            }
    cudaMemcpy(dKb, hKb, nk * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dVb, hVb, nk * 4, cudaMemcpyHostToDevice);
    free(hK); free(hV); free(hKb); free(hVb);

    int bad = 0;
    for (int t = 0; t < NT && !bad; ++t)
        for (int kv = 0; kv < 4 && !bad; ++kv)
            if (dkv_prefill_encode_tile(ca, 0, kv, t,
                                        dKc + ((size_t)kv * T + t * KG) * KD,
                                        dVc + ((size_t)kv * T + t * KG) * KD,
                                        DKV_F32) != DKV_OK) bad = 1;
    if (!bad && dkv_prefill_encode_batch(cb, 0, 0, NT, dKb, dVb, DKV_F32) != DKV_OK) bad = 1;
    if (!bad) bad = (dkv_sync(ca) != DKV_OK) || (dkv_sync(cb) != DKV_OK);

    if (!bad) {
        const size_t tile_b = (size_t)BASE_TILE_BYTES, tile_r = (size_t)REFINE_TILE_BYTES;
        uint8_t *ab = (uint8_t *)malloc(tile_b), *bb = (uint8_t *)malloc(tile_b);
        if (!ab || !bb) bad = 1;
        for (int t = 0; t < NT && !bad; ++t)
            for (int kv = 0; kv < 4 && !bad; ++kv) {
                const size_t off = ((size_t)kv * NT + t) * tile_b;
                if (cudaMemcpy(ab, ca->base + off, tile_b, cudaMemcpyDeviceToHost) != cudaSuccess
                    || cudaMemcpy(bb, cb->base + off, tile_b, cudaMemcpyDeviceToHost) != cudaSuccess
                    || memcmp(ab, bb, tile_b) != 0
                    || memcmp(ca->refine_host + (size_t)((size_t)kv * NT + t) * tile_r,
                              cb->refine_host + (size_t)((size_t)kv * NT + t) * tile_r,
                              tile_r) != 0) {
                    printf("  batch vs serial mismatch: tile %d head %d\n", t, kv);
                    bad = 1;
                }
            }
        free(ab); free(bb);
    }
    printf("  batch-vs-serial encode parity: %s\n", bad ? "FAIL" : "OK (64/64 pairs byte-identical)");

    if (!bad) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int reps = 50;
        for (int r = 0; r < 5; ++r)
            for (int t = 0; t < NT; ++t)
                for (int kv = 0; kv < 4; ++kv)
                    dkv_prefill_encode_tile(ca, 0, kv, t,
                                            dKc + ((size_t)kv * T + t * KG) * KD,
                                            dVc + ((size_t)kv * T + t * KG) * KD,
                                            DKV_F32);
        dkv_sync(ca);
        cudaEventRecord(e0);
        for (int r = 0; r < reps; ++r)
            for (int t = 0; t < NT; ++t)
                for (int kv = 0; kv < 4; ++kv)
                    dkv_prefill_encode_tile(ca, 0, kv, t,
                                            dKc + ((size_t)kv * T + t * KG) * KD,
                                            dVc + ((size_t)kv * T + t * KG) * KD,
                                            DKV_F32);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms_serial = 0;
        cudaEventElapsedTime(&ms_serial, e0, e1);
        dkv_prefill_encode_batch(cb, 0, 0, NT, dKb, dVb, DKV_F32);
        dkv_sync(cb);
        cudaEventRecord(e0);
        for (int r = 0; r < reps; ++r)
            dkv_prefill_encode_batch(cb, 0, 0, NT, dKb, dVb, DKV_F32);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms_batch = 0;
        cudaEventElapsedTime(&ms_batch, e0, e1);
        ms_serial /= reps; ms_batch /= reps;
        printf("  serial  64 pairs: %8.3f ms/pass (%.1f pairs/ms)\n",
               ms_serial, 64.0 / ms_serial);
        printf("  batched 64 pairs: %8.3f ms/pass (%.1f pairs/ms)  -> %.2fx\n",
               ms_batch, 64.0 / ms_batch, ms_serial / ms_batch);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    dkv_free(ca); dkv_free(cb);
    cudaFree(dKc); cudaFree(dVc);
    cudaFree(dKb); cudaFree(dVb);
    return bad ? -1 : 0;
}

static int q1_scale(float drift)
{
    int64_t Ls[7] = { 4096, 16384, 24576, 65536, 131072, 196608, 262144 };
    int nL = 7;
    if (getenv("DKV_STRESS_QUICK")) { Ls[0] = 4096; Ls[1] = 65536; nL = 2; }
    const int L = 8;
    printf("\n== Q1: context-length scaling (8 layers, sel=128, shifted query, drift=%.4f) ==\n", drift);
    printf("  %-8s %9s %9s %9s %11s %9s %8s %10s %10s\n",
           "L", "K2 ms", "K3 ms", "K4 ms", "total ms/t", "miss/t", "hit %", "VRAM MiB", "Pinned MiB");
    int64_t max_fit = 0;
    for (int li = 0; li < nL; ++li) {
        const int64_t T = Ls[li];
        const double pred = pred_vram_mib(L, T, 128) + (double)(2 * T * 4 * KD) / 1048576.0;
        size_t f0 = 0, t0 = 0;
        cudaMemGetInfo(&f0, &t0);
        if (pred > 11264.0 || (double)f0 / 1048576.0 < pred + 700.0) {
            printf("  VRAM guard: L=%lld needs ~%.0f MiB (core + fp32 KV), free %.0f MiB -> stopping sweep\n",
                   (long long)T, pred, (double)f0 / 1048576.0);
            break;
        }
        size_t vram = 0;
        dkv_core *c = make_core(L, T, 128, &vram);
        if (!c) {
            printf("  dkv_init failed at L=%lld (%.0f MiB free) -> stopping sweep\n",
                   (long long)T, (double)f0 / 1048576.0);
            break;
        }
        max_fit = T;
        cudaGetLastError();   /* clear any stale WDDM error entering the row */
        float *dK = dalloc_f((size_t)4 * T * KD), *dV = dalloc_f((size_t)4 * T * KD);
        float *dq = dalloc_f((size_t)16 * KD), *dw = dalloc_f((size_t)16 * KD);
        float *hq = (float *)malloc((size_t)16 * KD * 4);
        float *dsink = dalloc_f((size_t)SINK * 2 * 4 * KD);
        float *dtail = dalloc_f((size_t)TAIL * 2 * 4 * KD);
        float *dout8 = dalloc_f((size_t)L * 16 * KD);
        if (dK && dV && dq && dw && hq && dsink && dtail && dout8) {
            gen_q(hq, 0xA1u);
            k_noise_fill<<<2048, 256>>>(dK, dV, (size_t)4 * T * KD, 0x77u + (uint32_t)li, 1.0f);
            k_pack_st<<<64, 256>>>(dK, dV, 0, SINK, T, dsink);
            k_pack_st<<<64, 256>>>(dK, dV, T - TAIL, TAIL, T, dtail);
            int ebad = (cudaMemcpy(dq, hq, (size_t)16 * KD * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                     || (cudaGetLastError() != cudaSuccess);
            for (int l = 0; l < L && !ebad; ++l)
                for (int kv = 0; kv < 4 && !ebad; ++kv)
                    for (int64_t t = 0; t < T / KG && !ebad; ++t)
                        if (dkv_prefill_encode_tile(c, l, kv, t,
                                                    dK + ((size_t)kv * T + t * KG) * KD,
                                                    dV + ((size_t)kv * T + t * KG) * KD,
                                                    DKV_F32) != DKV_OK) ebad = 1;
            if (ebad) printf("  L=%lld encode err: %s\n", (long long)T, cudaGetErrorString(cudaGetLastError()));
            if (!ebad && dkv_sync(c) == DKV_OK) {
                dkv_step s;
                memset(&s, 0, sizeof s);
                s.q = dq; s.q_dt = DKV_F32; s.sink_kv = dsink; s.sink_len = SINK;
                s.tail_kv = dtail; s.tail_start = T - TAIL; s.kv_dt = DKV_F32;
                s.out = dout8; s.flags = DKV_LATE; s.t_end = T;
                cudaEvent_t ev[8][4];
                for (int l = 0; l < L; ++l) for (int k = 0; k < 4; ++k) cudaEventCreate(&ev[l][k]);
                int row_failed = 0;
                for (int r = 0; r < 20 && !row_failed; ++r) {       /* warmup */
                    k_wgen<<<16, 256>>>(dw, 0x2222u + (uint32_t)r * 7919u);
                    k_drift<<<16, 256>>>(dq, dw, drift);
                    for (int l = 0; l < L; ++l) {
                        s.layer = l;
                        const dkv_status st = dkv_decode_step(c, &s);
                        if (st != DKV_OK) {
                            printf("  L=%lld decode err: %s (%s)\n", (long long)T,
                                   dkv_status_str(st), cudaGetErrorString(cudaGetLastError()));
                            row_failed = 1; break;
                        }
                    }
                }
                dkv_sync(c);
                int32_t c0[8], c1[8];
                cudaMemcpy(c0, c->ring_clock, sizeof c0, cudaMemcpyDeviceToHost);
                double acc2 = 0, acc3 = 0, acc4 = 0;
                const int reps = 50;
                for (int r = 0; r < reps && !row_failed; ++r) {
                    k_wgen<<<16, 256>>>(dw, 0x4444u + (uint32_t)r * 7919u);
                    k_drift<<<16, 256>>>(dq, dw, drift);
                    cudaDeviceSynchronize();
                    for (int l = 0; l < L; ++l) {
                        s.layer = l;
                        if (dkv_decode_step_impl(c, &s, ev[l]) != DKV_OK) {
                            printf("  L=%lld decode impl err: %s\n", (long long)T,
                                   cudaGetErrorString(cudaGetLastError()));
                            row_failed = 1; break;
                        }
                    }
                    cudaEventSynchronize(ev[L - 1][3]);
                    for (int l = 0; l < L; ++l) {
                        float a = 0, b = 0, cc = 0;
                        cudaEventElapsedTime(&a, ev[l][0], ev[l][1]);
                        cudaEventElapsedTime(&b, ev[l][1], ev[l][2]);
                        cudaEventElapsedTime(&cc, ev[l][2], ev[l][3]);
                        acc2 += a; acc3 += b; acc4 += cc;
                    }
                }
                dkv_sync(c);
                cudaMemcpy(c1, c->ring_clock, sizeof c1, cudaMemcpyDeviceToHost);
                long miss = 0;
                for (int l = 0; l < L; ++l) miss += c1[l] - c0[l];
                const double hit = 1.0 - (double)miss / ((double)reps * L * 4 * 128);
                const double k2 = acc2 / reps, k3 = acc3 / reps, k4 = acc4 / reps;
                const double pinned = (double)((size_t)L * 4 * (size_t)c->max_tiles * REFINE_TILE_BYTES) / 1048576.0;
                if (row_failed) {
                    printf("  %-8lld row failed (see decode err above) -> stopping sweep\n", (long long)T);
                    max_fit = max_fit == T ? 0 : max_fit;
                    for (int l = 0; l < L; ++l) for (int k = 0; k < 4; ++k) cudaEventDestroy(ev[l][k]);
                } else {
                    printf("  %-8lld %9.3f %9.3f %9.3f %11.3f %9.1f %8.1f %10.1f %10.1f\n",
                           (long long)T, k2, k3, k4, k2 + k3 + k4,
                           (double)miss / reps, 100.0 * hit, (double)vram / 1048576.0, pinned);
                    fflush(stdout);
                    for (int l = 0; l < L; ++l) for (int k = 0; k < 4; ++k) cudaEventDestroy(ev[l][k]);
                }
                for (int l = 0; l < L; ++l) for (int k = 0; k < 4; ++k) cudaEventDestroy(ev[l][k]);
            } else {
                printf("  L=%lld: alloc/encode failed -> stopping sweep\n", (long long)T);
                max_fit = max_fit == T ? 0 : max_fit;
            }
        } else {
            printf("  L=%lld: alloc failed -> stopping sweep\n", (long long)T);
        }
        cudaFree(dK); cudaFree(dV); cudaFree(dq); cudaFree(dw);
        cudaFree(dsink); cudaFree(dtail); cudaFree(dout8);
        free(hq);
        dkv_free(c);
        cudaDeviceSynchronize();
        cudaGetLastError();   /* benign WDDM 'invalid device context' can surface here */
    }
    printf("  max L that fit on this 12 GB card: %lld tokens (11 GB guard)\n", (long long)max_fit);
    return 0;
}

/* --------------------- Q2: endurance + rollback ------------------------- */

static int q2_endurance(float drift)
{
    printf("\n== Q2: endurance, drifting steps @ L=32768 (8 layers) ==\n");
    cudaGetLastError();   /* clear any stale WDDM error */
    const int64_t T = 32768;
    const int L = 8;
    const int STEPS = getenv("DKV_STRESS_QUICK") ? 40 : 200;
    int nan_total = 0;
    dkv_core *c = make_core(L, T, 128, NULL);
    float *dK = NULL, *dV = NULL, *dq = NULL, *dw = NULL, *dout8 = NULL;
    float *dsink = NULL, *dtail = NULL;
    float *hq = NULL, *hout = NULL;
    double *step_ms = NULL;
    cudaEvent_t ev[8][4];
    for (int l = 0; l < L; ++l) for (int k = 0; k < 4; ++k) ev[l][k] = NULL;
    if (c) {
        dK = dalloc_f((size_t)4 * T * KD); dV = dalloc_f((size_t)4 * T * KD);
        dq = dalloc_f((size_t)16 * KD); dw = dalloc_f((size_t)16 * KD);
        dout8 = dalloc_f((size_t)L * 16 * KD);
        dsink = dalloc_f((size_t)SINK * 2 * 4 * KD);
        dtail = dalloc_f((size_t)TAIL * 2 * 4 * KD);
        hq = (float *)malloc((size_t)16 * KD * 4);
        hout = (float *)malloc((size_t)L * 16 * KD * 4);
        step_ms = (double *)malloc((size_t)STEPS * 8);
        for (int l = 0; l < L; ++l) for (int k = 0; k < 4; ++k) cudaEventCreate(&ev[l][k]);
    }
    if (c && dK && dV && dq && dw && dout8 && dsink && dtail && hq && hout && step_ms) {
        gen_q(hq, 0xA1u);
        k_noise_fill<<<2048, 256>>>(dK, dV, (size_t)4 * T * KD, 0x77u, 1.0f);
        k_pack_st<<<64, 256>>>(dK, dV, 0, SINK, T, dsink);
        k_pack_st<<<64, 256>>>(dK, dV, T - TAIL, TAIL, T, dtail);
        int ebad = (cudaMemcpy(dq, hq, (size_t)16 * KD * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                 || (cudaGetLastError() != cudaSuccess);
        for (int l = 0; l < L && !ebad; ++l)
            for (int kv = 0; kv < 4 && !ebad; ++kv)
                for (int64_t t = 0; t < T / KG && !ebad; ++t)
                    if (dkv_prefill_encode_tile(c, l, kv, t,
                                                dK + ((size_t)kv * T + t * KG) * KD,
                                                dV + ((size_t)kv * T + t * KG) * KD,
                                                DKV_F32) != DKV_OK) ebad = 1;
        if (!ebad && dkv_sync(c) == DKV_OK) {
            dkv_step s;
            memset(&s, 0, sizeof s);
            s.q = dq; s.q_dt = DKV_F32; s.sink_kv = dsink; s.sink_len = SINK;
            s.tail_kv = dtail; s.tail_start = T - TAIL; s.kv_dt = DKV_F32;
            s.out = dout8; s.flags = DKV_LATE; s.t_end = T;
            for (int r = 0; r < 20; ++r) {       /* warmup */
                k_wgen<<<16, 256>>>(dw, 0x2222u + (uint32_t)r * 7919u);
                k_drift<<<16, 256>>>(dq, dw, drift);
                for (int l = 0; l < L; ++l) { s.layer = l; dkv_decode_step(c, &s); }
            }
            dkv_sync(c);
            long total_miss = 0;
            int32_t c0[8], c1[8];
            double tmin = 1e30, tmax = 0;
            for (int r = 0; r < STEPS; ++r) {
                k_wgen<<<16, 256>>>(dw, 0x5555u + (uint32_t)r * 7919u);
                k_drift<<<16, 256>>>(dq, dw, drift);
                cudaDeviceSynchronize();
                cudaMemcpy(c0, c->ring_clock, sizeof c0, cudaMemcpyDeviceToHost);
                for (int l = 0; l < L; ++l) {
                    s.layer = l;
                    s.out = dout8 + (size_t)l * 16 * KD;
                    dkv_decode_step_impl(c, &s, ev[l]);
                }
                cudaEventSynchronize(ev[L - 1][3]);
                double tstep = 0;
                for (int l = 0; l < L; ++l) {
                    float a = 0, b = 0, cc = 0;
                    cudaEventElapsedTime(&a, ev[l][0], ev[l][1]);
                    cudaEventElapsedTime(&b, ev[l][1], ev[l][2]);
                    cudaEventElapsedTime(&cc, ev[l][2], ev[l][3]);
                    tstep += a + b + cc;
                }
                dkv_sync(c);
                cudaMemcpy(c1, c->ring_clock, sizeof c1, cudaMemcpyDeviceToHost);
                for (int l = 0; l < L; ++l) total_miss += c1[l] - c0[l];
                cudaMemcpy(hout, dout8, (size_t)L * 16 * KD * 4, cudaMemcpyDeviceToHost);
                nan_total += nan_inf_count(hout, (size_t)L * 16 * KD);
                step_ms[r] = tstep;
                if (tstep < tmin) tmin = tstep;
                if (tstep > tmax) tmax = tstep;
            }
            qsort(step_ms, (size_t)STEPS, 8, cmp_dbl);
            const double p50 = step_ms[STEPS / 2], p99 = step_ms[(STEPS * 99) / 100];
            const double hit = 1.0 - (double)total_miss / ((double)STEPS * L * 4 * 128);
            printf("  steps=%d drift=%.4f: p50 %.3f ms  p99 %.3f ms  min %.3f  max %.3f (per token, 8 layers)\n",
                   STEPS, drift, p50, p99, tmin, tmax);
            printf("  steady ring hit rate %.1f%%  NaN/Inf outputs: %d (0 required)\n",
                   100.0 * hit, nan_total);
        } else {
            printf("  setup failed\n"); nan_total = 1;
        }
    } else {
        printf("  alloc failed\n"); nan_total = 1;
    }
    for (int l = 0; l < L; ++l) for (int k = 0; k < 4; ++k) if (ev[l][k]) cudaEventDestroy(ev[l][k]);
    free(step_ms);
    dkv_free(c);
    cudaFree(dK); cudaFree(dV); cudaFree(dq); cudaFree(dw); cudaFree(dout8);
    cudaFree(dsink); cudaFree(dtail);
    free(hq); free(hout);
    cudaDeviceSynchronize();
    return nan_total == 0 ? 0 : 1;
}

static int q2_rollback(void)
{
    printf("\n== Q2b: multi-depth O(1) rollback vs fresh (encode 4096, 8 layers) ==\n");
    cudaGetLastError();   /* clear any stale WDDM error */
    const int64_t T0 = 4096;
    const int L = 8, SEL = 128;
    int64_t depths[4] = { 2048, 1024, 512, 128 };
    int nd = 4;
    if (getenv("DKV_STRESS_QUICK")) { depths[0] = 2048; depths[1] = 128; nd = 2; }
    int bad = 0;
    dkv_core *c = make_core(L, T0, SEL, NULL);
    float *dkt = NULL, *dvt = NULL, *dq = NULL, *dsink = NULL, *dtail = NULL;
    float *dout8 = NULL, *doutf8 = NULL;
    float *hk = NULL, *hv = NULL, *hsink = NULL, *htail = NULL, *hq = NULL;
    float *hout = NULL, *houtf = NULL;
    if (c) {
        dkt = dalloc_f((size_t)KG * KD); dvt = dalloc_f((size_t)KG * KD);
        dq = dalloc_f((size_t)16 * KD);
        dsink = dalloc_f((size_t)SINK * 2 * 4 * KD);
        dtail = dalloc_f((size_t)TAIL * 2 * 4 * KD);
        dout8 = dalloc_f((size_t)L * 16 * KD);
        doutf8 = dalloc_f((size_t)L * 16 * KD);
        hk = (float *)malloc((size_t)KG * KD * 4); hv = (float *)malloc((size_t)KG * KD * 4);
        hsink = (float *)malloc((size_t)SINK * 2 * 4 * KD * 4);
        htail = (float *)malloc((size_t)TAIL * 2 * 4 * KD * 4);
        hq = (float *)malloc((size_t)16 * KD * 4);
        hout = (float *)malloc((size_t)L * 16 * KD * 4);
        houtf = (float *)malloc((size_t)L * 16 * KD * 4);
    }
    if (c && dkt && dvt && dq && dsink && dtail && dout8 && doutf8 && hk && hv && hsink && htail && hq && hout && houtf) {
        for (size_t i = 0; i < (size_t)KG * KD; ++i) { hk[i] = sinf((float)i * 1.3e-3f); hv[i] = cosf((float)i * 9e-4f); }
        build_st_tile(hk, hv, T0 - TAIL, TAIL, hsink, htail);
        gen_q(hq, 0xB2u);
        if (cudaMemcpy(dkt, hk, (size_t)KG * KD * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(dvt, hv, (size_t)KG * KD * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(dq, hq, (size_t)16 * KD * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(dsink, hsink, (size_t)SINK * 2 * 4 * KD * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
            encode_simple(c, dkt, dvt, T0 / KG) == 0) {
            /* dirty the ring at T=4096 (tail region empty: tail_start = T0) */
            for (int l = 0; l < L; ++l) {
                dkv_step s; memset(&s, 0, sizeof s);
                s.layer = l; s.q = dq; s.q_dt = DKV_F32; s.t_end = T0;
                s.sink_kv = dsink; s.sink_len = SINK;
                s.tail_kv = dtail; s.tail_start = T0; s.kv_dt = DKV_F32;
                s.out = dout8; s.flags = DKV_LATE;
                if (dkv_decode_step(c, &s) != DKV_OK) { printf("  decode T0 failed\n"); bad = 1; }
            }
            dkv_sync(c);
            for (int di = 0; di < nd && !bad; ++di) {
                const int64_t d = depths[di];
                const int64_t ts = d > SINK + TAIL ? d - TAIL : SINK;
                const int ntail = (int)(d - ts);
                build_st_tile(hk, hv, ts, ntail, hsink, htail);
                cudaMemcpy(dtail, htail, (size_t)ntail * 2 * 4 * KD * 4, cudaMemcpyHostToDevice);
                if (dkv_rollback(c, d) != DKV_OK || dkv_valid_len(c) != d) {
                    printf("  rollback %lld failed\n", (long long)d); bad = 1; break;
                }
                for (int l = 0; l < L; ++l) {
                    dkv_step s; memset(&s, 0, sizeof s);
                    s.layer = l; s.q = dq; s.q_dt = DKV_F32; s.t_end = d;
                    s.sink_kv = dsink; s.sink_len = SINK;
                    s.tail_kv = dtail; s.tail_start = ts; s.kv_dt = DKV_F32;
                    s.out = dout8 + (size_t)l * 16 * KD; s.flags = DKV_LATE;
                    if (dkv_decode_step(c, &s) != DKV_OK) { printf("  decode %lld failed\n", (long long)d); bad = 1; }
                }
                dkv_sync(c);
                int stale = 0;
                int32_t gsel[4 * 128];
                const int n_units = (int)(ts / KU);
                for (int l = 0; l < L; ++l) {
                    cudaMemcpy(gsel, c->selected + (size_t)l * 4 * SEL, sizeof gsel, cudaMemcpyDeviceToHost);
                    for (int i = 0; i < 4 * SEL; ++i)
                        if (gsel[i] != -1 && (gsel[i] < 0 || gsel[i] >= n_units)) ++stale;
                }
                cudaMemcpy(hout, dout8, (size_t)L * 16 * KD * 4, cudaMemcpyDeviceToHost);
                /* fresh core at depth d */
                dkv_core *f = make_core(L, d, SEL, NULL);
                if (!f) { printf("  fresh init %lld failed\n", (long long)d); bad = 1; break; }
                if (encode_simple(f, dkt, dvt, d / KG) != 0) { printf("  fresh encode failed\n"); bad = 1; }
                for (int l = 0; l < L && !bad; ++l) {
                    dkv_step s; memset(&s, 0, sizeof s);
                    s.layer = l; s.q = dq; s.q_dt = DKV_F32; s.t_end = d;
                    s.sink_kv = dsink; s.sink_len = SINK;
                    s.tail_kv = dtail; s.tail_start = ts; s.kv_dt = DKV_F32;
                    s.out = doutf8 + (size_t)l * 16 * KD; s.flags = DKV_LATE;
                    if (dkv_decode_step(f, &s) != DKV_OK) { printf("  fresh decode failed\n"); bad = 1; }
                }
                dkv_sync(f);
                cudaMemcpy(houtf, doutf8, (size_t)L * 16 * KD * 4, cudaMemcpyDeviceToHost);
                double absdiff = 0.0;
                for (size_t i = 0; i < (size_t)L * 16 * KD; ++i) {
                    const double dd = fabs((double)hout[i] - (double)houtf[i]);
                    if (dd > absdiff) absdiff = dd;
                }
                printf("  rollback(%4lld) vs fresh: max abs diff %.3e  stale ids %d"
                       " (n_units=%d, expected -1 ranks: %d)\n",
                       (long long)d, absdiff, stale, n_units,
                       n_units - SINK / KU < SEL ? SEL - (n_units - SINK / KU) : 0);
                fflush(stdout);
                if (absdiff > 1e-6 || stale != 0) bad = 1;
                dkv_free(f);
            }
        } else {
            printf("  setup/encode failed\n"); bad = 1;
        }
    } else {
        printf("  alloc failed\n"); bad = 1;
    }
    cudaFree(dkt); cudaFree(dvt); cudaFree(dq); cudaFree(dsink); cudaFree(dtail);
    cudaFree(dout8); cudaFree(doutf8);
    free(hk); free(hv); free(hsink); free(htail); free(hq); free(hout); free(houtf);
    dkv_free(c);
    cudaDeviceSynchronize();
    return bad;
}

/* ------------------- Q3/Q4 driver --------------------------------------- */

static int q3_sweep(void)
{
    printf("\n== Q3: breakdown boundary - SFA16 vs exact FP32 (1 layer, sink 64 + tail 1024 exact) ==\n");
    cudaGetLastError();   /* clear any stale WDDM error */
    int64_t Ls[5] = { 4096, 16384, 32768, 65536, 131072 };
    int nL = 5, ns = 4;
    int sels[4] = { 16, 32, 64, 128 };
    if (getenv("DKV_STRESS_QUICK")) { Ls[0] = 4096; Ls[1] = 65536; nL = 2; sels[0] = 16; sels[1] = 128; ns = 2; }
    printf("  -- L sweep (sel=128), noise KV sig=2 (ESS ~ T*e^-4), 3 seeds averaged --\n");
    printf("  %-8s %12s %15s %10s\n", "L", "rel L2", "max head relL2", "min cos");
    for (int i = 0; i < nL; ++i) {
        acc_res r; double s1 = 0, s2 = 0, s3 = 0;
        for (int sd = 0; sd < 3; ++sd) {
            if (run_accuracy(Ls[i], 128, 0, 0.0f, 2.0f, 0x51u + 17u * sd + (uint32_t)i, &r) != 0) return -1;
            s1 += r.a_rel2; s2 += r.a_rel2max; s3 += r.a_cosmin;
        }
        printf("  %-8lld %12.3e %15.3e %10.5f\n", (long long)Ls[i], s1 / 3, s2 / 3, s3 / 3);
        fflush(stdout);
    }
    printf("  -- sel sweep at L=65536 (sig=2), 3 seeds averaged --\n");
    printf("  %-8s %12s %15s %10s\n", "sel", "rel L2", "max head relL2", "min cos");
    for (int i = 0; i < ns; ++i) {
        acc_res r; double s1 = 0, s2 = 0, s3 = 0;
        for (int sd = 0; sd < 3; ++sd) {
            if (run_accuracy(65536, sels[i], 0, 0.0f, 2.0f, 0x71u + 17u * sd + (uint32_t)i, &r) != 0) return -1;
            s1 += r.a_rel2; s2 += r.a_rel2max; s3 += r.a_cosmin;
        }
        printf("  %-8d %12.3e %15.3e %10.5f\n", sels[i], s1 / 3, s2 / 3, s3 / 3);
        fflush(stdout);
    }
    return 0;
}

static int q4_dists(void)
{
    printf("\n== Q4: scattered/diffuse stress @ L=65536, 1 layer, sel=128 units (2048 tok = 3.1 pct) ==\n");
    cudaGetLastError();   /* clear any stale WDDM error */
    printf("  A = SFA16 (3-bit shadow 100%% + 7-bit refine top-128); B = sparse drop (refined top-128 + sink + tail, rest 0); C = 3-bit shadow only\n");
    struct { const char *name; int n; float amp; float sig; } ds[4] = {
        { "single-needle", 1, 30.0f, 1.0f },
        { "multi-needle50", 50, 8.0f, 1.0f },
        { "multi-needle300", 300, 8.0f, 1.0f },
        { "flat-diffuse", 0, 0.0f, 0.05f },
    };
    int nds = 4;
    if (getenv("DKV_STRESS_QUICK")) { ds[1] = ds[3]; nds = 2; }
    printf("  %-16s %12s %10s | %12s %10s | %12s %10s\n",
           "distribution", "A relL2", "A cos", "B relL2", "B cos", "C relL2", "C cos");
    for (int i = 0; i < nds; ++i) {
        acc_res r;
        if (run_accuracy(65536, 128, ds[i].n, ds[i].amp, ds[i].sig, 0x91u + (uint32_t)i, &r) != 0) return -1;
        printf("  %-16s %12.3e %10.5f | %12.3e %10.5f | %12.3e %10.5f\n",
               ds[i].name, r.a_rel2, r.a_cosmin, r.b_rel2, r.b_cosmin, r.c_rel2, r.c_cosmin);
        fflush(stdout);
    }
    return 0;
}

/* ------------------- selection-stability probe (diagnostic) -------------- */
/* Fixed q, N steps: dump selected ids per step + ring misses. Answers whether
 * K2's top-128 churns across identical steps (tile-KV vs per-token noise KV). */
static int probe(void)
{
    printf("\n== PROBE: selection stability at L=65536, 1 layer, FIXED q ==\n");
    const int64_t T = 65536;
    const int64_t ts = T - TAIL;
    for (int mode = 0; mode < 2; ++mode) {
        dkv_core *c = make_core(1, T, 128, NULL);
        float *dK = NULL, *dV = NULL, *dq = NULL, *dsink = NULL, *dtail = NULL, *dout = NULL;
        float *hq = (float *)malloc((size_t)16 * KD * 4);
        int32_t *sel0 = (int32_t *)malloc(4 * 128 * 4), *sel1 = (int32_t *)malloc(4 * 128 * 4);
        if (!c || !hq || !sel0 || !sel1) { printf("  probe alloc failed\n"); return -1; }
        dK = dalloc_f((size_t)4 * T * KD); dV = dalloc_f((size_t)4 * T * KD);
        dq = dalloc_f((size_t)16 * KD);
        dout = dalloc_f((size_t)16 * KD);
        dsink = dalloc_f((size_t)SINK * 2 * 4 * KD);
        dtail = dalloc_f((size_t)TAIL * 2 * 4 * KD);
        if (!dK || !dV || !dq || !dsink || !dtail || !dout) { printf("  probe alloc2 failed\n"); return -1; }
        if (mode == 0) {
            /* tile-KV: identical units (selftest convention) */
            float *hk = (float *)malloc((size_t)KG * KD * 4), *hv = (float *)malloc((size_t)KG * KD * 4);
            for (size_t i = 0; i < (size_t)KG * KD; ++i) { hk[i] = sinf((float)i * 5e-4f); hv[i] = cosf((float)i * 3e-4f); }
            for (int kv = 0; kv < 4; ++kv)
                for (int64_t t = 0; t < T / KG; ++t)
                    dkv_prefill_encode_tile(c, 0, kv, t, dK, dV, DKV_F32); /* k/v unused: encode reads device */
            /* encode needs real data: fill dK/dV with the tile repeated */
            float *tileK = (float *)malloc((size_t)KG * KD * 4), *tileV = (float *)malloc((size_t)KG * KD * 4);
            memcpy(tileK, hk, (size_t)KG * KD * 4); memcpy(tileV, hv, (size_t)KG * KD * 4);
            cudaMemcpy(dK, tileK, (size_t)KG * KD * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dV, tileV, (size_t)KG * KD * 4, cudaMemcpyHostToDevice);
            for (int kv = 0; kv < 4; ++kv)
                for (int64_t t = 0; t < T / KG; ++t)
                    dkv_prefill_encode_tile(c, 0, kv, t, dK, dV, DKV_F32);
            free(tileK); free(tileV); free(hk); free(hv);
            printf("  mode 0: tile-KV (identical units)\n");
        } else {
            k_noise_fill<<<2048, 256>>>(dK, dV, (size_t)4 * T * KD, 0x77u, 1.0f);
            printf("  mode 1: per-token noise KV (sig=1)\n");
        }
        {
            float *hk = (float *)malloc((size_t)KG * KD * 4), *hv = (float *)malloc((size_t)KG * KD * 4);
            for (size_t i = 0; i < (size_t)KG * KD; ++i) { hk[i] = sinf((float)i * 5e-4f); hv[i] = cosf((float)i * 3e-4f); }
            gen_q(hq, 0xA1u);
            cudaMemcpy(dq, hq, (size_t)16 * KD * 4, cudaMemcpyHostToDevice);
            /* sink/tail rows: mode 0 from tile, mode 1 from dK/dV */
            if (mode == 0) {
                float *hsink = (float *)malloc((size_t)SINK * 2 * 4 * KD * 4);
                float *htail = (float *)malloc((size_t)TAIL * 2 * 4 * KD * 4);
                build_st_tile(hk, hv, ts, TAIL, hsink, htail);
                cudaMemcpy(dsink, hsink, (size_t)SINK * 2 * 4 * KD * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dtail, htail, (size_t)TAIL * 2 * 4 * KD * 4, cudaMemcpyHostToDevice);
                free(hsink); free(htail);
            } else {
                k_pack_st<<<64, 256>>>(dK, dV, 0, SINK, T, dsink);
                k_pack_st<<<64, 256>>>(dK, dV, ts, TAIL, T, dtail);
            }
            free(hk); free(hv);
        }
        dkv_sync(c);
        for (int kv = 0; kv < 4; ++kv)
            for (int64_t t = 0; t < T / KG; ++t)
                dkv_prefill_encode_tile(c, 0, kv, t,
                                        mode == 0 ? dK : dK + ((size_t)kv * T + t * KG) * KD,
                                        mode == 0 ? dV : dV + ((size_t)kv * T + t * KG) * KD,
                                        DKV_F32);
        dkv_sync(c);
        dkv_step s;
        memset(&s, 0, sizeof s);
        s.layer = 0; s.q = dq; s.q_dt = DKV_F32; s.t_end = T;
        s.sink_kv = dsink; s.sink_len = SINK; s.tail_kv = dtail; s.tail_start = ts;
        s.kv_dt = DKV_F32; s.out = dout; s.flags = DKV_LATE;
        int32_t c0 = 0, c1 = 0;
        for (int r = 0; r < 3; ++r) { dkv_decode_step(c, &s); dkv_sync(c); }  /* warm */
        int churn[8] = { 0 };
        for (int r = 0; r < 8; ++r) {
            cudaMemcpy(&c0, c->ring_clock, 4, cudaMemcpyDeviceToHost);
            dkv_decode_step(c, &s);
            dkv_sync(c);
            cudaMemcpy(&c1, c->ring_clock, 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(r == 0 ? sel0 : sel1, c->selected, 4 * 128 * 4, cudaMemcpyDeviceToHost);
            if (r > 0) {
                int d = 0;
                for (int i = 0; i < 4 * 128; ++i) if (sel0[i] != sel1[i]) ++d;
                churn[r] = d;
            }
            printf("    step %d: ring misses %d, sel churn vs step0 %d\n", r, c1 - c0,
                   r == 0 ? 0 : churn[r]);
        }
        printf("    first 8 ids step0: %d %d %d %d %d %d %d %d\n",
               sel0[0], sel0[1], sel0[2], sel0[3], sel0[4], sel0[5], sel0[6], sel0[7]);
        printf("    first 8 ids step7: %d %d %d %d %d %d %d %d\n",
               sel1[0], sel1[1], sel1[2], sel1[3], sel1[4], sel1[5], sel1[6], sel1[7]);
        dkv_free(c);
        cudaFree(dK); cudaFree(dV); cudaFree(dq); cudaFree(dsink); cudaFree(dtail);
        cudaFree(dout);
        free(hq); free(sel0); free(sel1);
        cudaDeviceSynchronize();
    }
    return 0;
}

/* -------------------------------- main ---------------------------------- */

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    int dev = 0;
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) { printf("no CUDA device\n"); return 1; }
    printf("dkv_stress: device %d = %s (sm_%d%d, %.0f MiB)\n",
           dev, p.name, p.major, p.minor, p.totalGlobalMem / 1048576.0);
    if (!strstr(p.name, "4070"))
        printf("  WARNING: expected RTX 4070 SUPER on GPU 0; verify CUDA_VISIBLE_DEVICES\n");
    printf("  GPU 1 (MIP) is not visible to this process; never touched.\n");
    fflush(stdout);

    if (getenv("DKV_STRESS_PROBE")) return probe();

    const float drift = calibrate_drift(65536);
    printf("  drift delta locked at %.5f\n", drift);
    fflush(stdout);

    int bad = 0;
    if (q0_batch_k1() != 0) bad = 1;
    if (q1_scale(drift) != 0) bad = 1;
    if (q2_endurance(drift) != 0) bad = 1;
    if (q2_rollback() != 0) bad = 1;
    if (q3_sweep() != 0) bad = 1;
    if (q4_dists() != 0) bad = 1;
    printf("\nSTRESS: %s\n", bad ? "FAIL (see sections above)" : "PASS");
    return bad ? 1 : 0;
}
