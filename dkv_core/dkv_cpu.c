/* SPDX-License-Identifier: Apache-2.0 */
/* dkv_cpu.c - exact fp32 CPU reference for the SFA16 encode/decode pipeline.
 *
 * Mirrors phase1a/kvarn.py op-for-op:
 *   C = 128 tokens, D = 256 channels (one group).
 *   rotate -> balance (log-domain Sinkhorn, 16 iters, lowest-imbalance state)
 *          -> per-row asymmetric RTN at `bits` -> nested refine r.
 *
 * Two deliberate choices make the port bit-exact against the Python reference
 * on this host:
 *   1. Rotation is the *sequential* fp32 dot product that torch's CPU
 *      `x @ H` actually performs here (verified in test_cpu_parity.py), not an
 *      FWHT. The FWHT is the GPU's fast path (K1); this file is the oracle.
 *   2. Every std is accumulated in double, because torch CPU computes
 *      std/var with double accumulators; the fp32 result is their rounding.
 * Everything else (division, rintf, floorf, fp16) stays fp32 as in kvarn.py.
 *
 * Reduction order is fixed: ascending index. The double accumulators make the
 * order irrelevant at fp32 resolution; fixed order is kept for determinism.
 */
#define DKV_CPU_BUILD 1
#include "dkv_core.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* IEEE binary16, round-to-nearest-even (same as torch's .half()).            */
/* ------------------------------------------------------------------------- */
DKV_API uint16_t dkv_cpu_f32_to_f16(float v)
{
    uint32_t f;
    memcpy(&f, &v, sizeof f);
    uint32_t sign = (f >> 16) & 0x8000u;
    uint32_t mant = f & 0x007fffffu;
    int32_t exp = (int32_t)((f >> 23) & 0xffu);

    if (exp == 0xff) return (uint16_t)(sign | (mant ? 0x7e00u : 0x7c00u));

    int32_t ne = exp - 127 + 15;
    if (ne >= 31) return (uint16_t)(sign | 0x7c00u);

    if (ne <= 0) {
        if (ne < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        int shift = 14 - ne;                  /* 14 <= shift <= 24 */
        uint32_t half = 1u << (shift - 1);
        uint32_t m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (m & 1u))) ++m;
        return (uint16_t)(sign | m);          /* m == 1024 promotes to normal */
    }

    uint32_t half = 0x00001000u;              /* 1 << 12 */
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > half || (rem == half && (m & 1u))) {
        ++m;
        if (m == 0x400u) { m = 0; ++ne; if (ne >= 31) return (uint16_t)(sign | 0x7c00u); }
    }
    return (uint16_t)(sign | ((uint32_t)ne << 10) | m);
}

DKV_API float dkv_cpu_f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) { f = sign; }
        else {
            int e = -1;
            do { ++e; mant <<= 1; } while (!(mant & 0x0400u));
            mant &= 0x03ffu;
            f = sign | ((uint32_t)(127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof out);
    return out;
}

/* ------------------------------------------------------------------------- */
/* helpers                                                                    */
/* ------------------------------------------------------------------------- */
static int sgn_neg(int j, int k) { int x = j & k; x = x - ((x >> 1) & 0x55555555); /* popcount */ 
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333);
    x = (x + (x >> 4)) & 0x0f0f0f0f;
    return (x & 1) != 0; }

/* std over `n` fp32 values with double accumulators; torch CPU equivalent. */
static float std_d(const float *v, int n)
{
    if (n <= 1) return 0.0f;
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += (double)v[i];
    mean /= (double)n;
    double ss = 0.0;
    for (int i = 0; i < n; ++i) { double d = (double)v[i] - mean; ss += d * d; }
    double var = ss / (double)(n - 1);
    return (float)sqrt(var);
}

#define DKV_CLIP(x, lo, hi) ((x) < (lo) ? (lo) : ((x) > (hi) ? (hi) : (x)))

/* row_stride: C. m is [R][C] fp32.
 * col_std over R (per column), row_std over C (per row), of m/(ec*er). */
static void col_std(const float *m, int R, int C, const float *ec, const float *er, float *out)
{
    float *tmp = (float *)malloc((size_t)R * sizeof(float));
    for (int c = 0; c < C; ++c) {
        for (int r = 0; r < R; ++r) {
            float v = m[(size_t)r * C + c] / ec[c];
            tmp[r] = v / er[r];
        }
        out[c] = std_d(tmp, R);
    }
    free(tmp);
}

static void row_std(const float *m, int R, int C, const float *ec, const float *er, float *out)
{
    float *tmp = (float *)malloc((size_t)C * sizeof(float));
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            float v = m[(size_t)r * C + c] / ec[c];
            tmp[c] = v / er[r];
        }
        out[r] = std_d(tmp, C);
    }
    free(tmp);
}

static float imbalance(const float *sc, int C, const float *sr, int R)
{
    float scmax = sc[0], scmin = sc[0];
    for (int c = 1; c < C; ++c) { if (sc[c] > scmax) scmax = sc[c]; if (sc[c] < scmin) scmin = sc[c]; }
    float srmax = sr[0], srmin = sr[0];
    for (int r = 1; r < R; ++r) { if (sr[r] > srmax) srmax = sr[r]; if (sr[r] < srmin) srmin = sr[r]; }
    float d0 = scmin < 1e-8f ? 1e-8f : scmin;
    float d1 = srmin < 1e-8f ? 1e-8f : srmin;
    return scmax / d0 + srmax / d1;
}

/* ------------------------------------------------------------------------- */
DKV_API int dkv_cpu_encode_tile(const dkv_cpu_tile *t)
{
    if (!t || !t->x || !t->q || !t->r || !t->scale_abs || !t->zp_abs || !t->s_other) return -1;
    const int G = t->n_tokens, D = t->head_dim;
    const int bits = t->bits > 0 ? t->bits : 3;
    const int RB = t->refine_bits > 0 ? t->refine_bits : 4;
    const int iters = t->iterations > 0 ? t->iterations : 16;
    if (G <= 0 || D <= 0 || bits > 8 || RB > 8) return -1;
    const int kind = t->kind;
    const int R = (kind == DKV_KIND_K) ? D : G;
    const int C = (kind == DKV_KIND_K) ? G : D;
    const float qmax = (float)((1u << bits) - 1u);
    const float nsub = (float)(1u << RB);
    const float inv = 1.0f / sqrtf((float)D);

    float *m = (float *)malloc((size_t)R * C * sizeof(float));
    float *ec = (float *)malloc((size_t)C * sizeof(float));
    float *er = (float *)malloc((size_t)R * sizeof(float));
    float *logc = (float *)calloc((size_t)C, sizeof(float));
    float *logr = (float *)calloc((size_t)R, sizeof(float));
    float *sc = (float *)malloc((size_t)C * sizeof(float));
    float *sr = (float *)malloc((size_t)R * sizeof(float));
    float *sccur = (float *)malloc((size_t)C * sizeof(float));
    float *srcur = (float *)malloc((size_t)R * sizeof(float));
    float *rowv = (float *)malloc((size_t)D * sizeof(float));
    if (!m || !ec || !er || !logc || !logr || !sc || !sr || !sccur || !srcur || !rowv) {
        free(m); free(ec); free(er); free(logc); free(logr);
        free(sc); free(sr); free(sccur); free(srcur); free(rowv);
        return -1;
    }

    /* rotate: out[t][j] = sum_k x[t][k] * H[k][j], H = (-1)^popcount(k&j)/sqrt(D).
     * tile[r][c]: K -> (token=c, chan=r); V -> (token=r, chan=c). */
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            const int tok = (kind == DKV_KIND_K) ? c : r;
            const int ch = (kind == DKV_KIND_K) ? r : c;
            const float *xr = t->x + (size_t)tok * D;
            float acc = 0.0f;
            for (int k = 0; k < D; ++k) {
                float h = sgn_neg(k, ch) ? -inv : inv;
                float term = xr[k] * h;      /* exact: |h| is a power of two */
                acc = acc + term;
            }
            m[(size_t)r * C + c] = acc;
        }
    }

    /* variance_normalize: log-domain Sinkhorn, lowest-imbalance snapshot. */
    for (int c = 0; c < C; ++c) { ec[c] = 1.0f; sc[c] = 1.0f; }
    for (int r = 0; r < R; ++r) { er[r] = 1.0f; sr[r] = 1.0f; }
    col_std(m, R, C, ec, er, sccur);
    row_std(m, R, C, ec, er, srcur);
    float best = imbalance(sccur, C, srcur, R);

    for (int it = 0; it < iters; ++it) {
        col_std(m, R, C, ec, er, sccur);
        for (int c = 0; c < C; ++c) {
            float s = DKV_CLIP(sccur[c], 1e-3f, 1e3f);
            logc[c] = logf(s) + logc[c];
            logc[c] = DKV_CLIP(logc[c], -0.3f, 10.0f);
            ec[c] = expf(logc[c]);
        }
        row_std(m, R, C, ec, er, srcur);
        for (int r = 0; r < R; ++r) {
            float s = DKV_CLIP(srcur[r], 1e-3f, 1e3f);
            logr[r] = logf(s) + logr[r];
            logr[r] = DKV_CLIP(logr[r], -0.3f, 10.0f);
            er[r] = expf(logr[r]);
        }
        col_std(m, R, C, ec, er, sccur);
        row_std(m, R, C, ec, er, srcur);
        float imb = imbalance(sccur, C, srcur, R);
        if (imb <= best) {
            for (int c = 0; c < C; ++c) sc[c] = ec[c];
            for (int r = 0; r < R; ++r) sr[r] = er[r];
            best = imb;
        }
    }

    /* balanced = m / sc / sr, fp32, and per-row asymmetric RTN. */
    for (int r = 0; r < R; ++r) {
        const float srr = sr[r];
        float lo = 0.0f, hi = 0.0f;
        for (int c = 0; c < C; ++c) {
            float v = m[(size_t)r * C + c] / sc[c];
            v = v / srr;
            m[(size_t)r * C + c] = v;
            if (c == 0 || v < lo) lo = v;
            if (c == 0 || v > hi) hi = v;
        }
        float scale = (hi - lo) / qmax;
        if (!(scale >= 1e-10f)) scale = 1e-10f;
        const float sub = scale / nsub;
        for (int c = 0; c < C; ++c) {
            float v = m[(size_t)r * C + c];
            float qf = rintf((v - lo) / scale);
            if (qf < 0.0f) qf = 0.0f;
            if (qf > qmax) qf = qmax;
            t->q[(size_t)r * C + c] = (uint8_t)qf;
            float num = v - (lo + (qf - 0.5f) * scale);
            float rf = floorf(num / sub);
            if (rf < 0.0f) rf = 0.0f;
            if (rf > nsub - 1.0f) rf = nsub - 1.0f;
            t->r[(size_t)r * C + c] = (uint8_t)rf;
        }
        t->scale_abs[r] = dkv_cpu_f32_to_f16(srr * scale);
        t->zp_abs[r] = dkv_cpu_f32_to_f16(srr * lo);
    }
    for (int c = 0; c < C; ++c) t->s_other[c] = dkv_cpu_f32_to_f16(sc[c]);
    if (t->balanced) memcpy(t->balanced, m, (size_t)R * C * sizeof(float));

    free(m); free(ec); free(er); free(logc); free(logr);
    free(sc); free(sr); free(sccur); free(srcur); free(rowv);
    return 0;
}

/* ------------------------------------------------------------------------- */
DKV_API int dkv_cpu_decode_tile(int kind, int n_tokens, int head_dim,
                        const uint8_t *q, const uint8_t *r,
                        const uint16_t *scale_abs, const uint16_t *zp_abs,
                        const uint16_t *s_other, int refined, float *out)
{
    if (!q || !scale_abs || !zp_abs || !s_other || !out) return -1;
    if (refined && !r) return -1;
    const int G = n_tokens, D = head_dim;
    const int R = (kind == DKV_KIND_K) ? D : G;
    const int C = (kind == DKV_KIND_K) ? G : D;
    const float inv = 1.0f / sqrtf((float)D);
    const float nsub = 16.0f;

    float *vr = (float *)malloc((size_t)R * C * sizeof(float));
    if (!vr) return -1;
    for (int rr = 0; rr < R; ++rr) {
        float sa = dkv_cpu_f16_to_f32(scale_abs[rr]);
        float zp = dkv_cpu_f16_to_f32(zp_abs[rr]);
        for (int c = 0; c < C; ++c) {
            float qf;
            if (refined) {
                float t0 = ((float)r[(size_t)rr * C + c] + 0.5f) / nsub;
                qf = ((float)q[(size_t)rr * C + c] - 0.5f) + t0;
            } else {
                qf = (float)q[(size_t)rr * C + c];
            }
            float so = dkv_cpu_f16_to_f32(s_other[c]);
            vr[(size_t)rr * C + c] = (qf * sa + zp) * so;
        }
    }

    for (int t = 0; t < G; ++t) {
        for (int j = 0; j < D; ++j) {
            float acc = 0.0f;
            for (int c = 0; c < D; ++c) {
                float rv = (kind == DKV_KIND_K) ? vr[(size_t)c * C + t] : vr[(size_t)t * C + c];
                float h = sgn_neg(j, c) ? -inv : inv;
                float term = rv * h;
                acc = acc + term;
            }
            out[(size_t)t * D + j] = acc;
        }
    }
    free(vr);
    return 0;
}
