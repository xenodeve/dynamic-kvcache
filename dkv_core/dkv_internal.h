/* SPDX-License-Identifier: Apache-2.0 */
/* dkv_internal.h - private shared definitions for the CUDA core.
 *
 * Everything here is internal: the fixed Phase-0 geometry, the fp16
 * conversion helpers shared by device code and the host-side parity checks,
 * and the dkv_core layout that dkv_selftest.cu must reach into. The public
 * ABI stays in dkv_core.h.
 */
#ifndef DKV_INTERNAL_H
#define DKV_INTERNAL_H

#include "dkv_core.h"

#include <cuda_runtime.h>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif

/* fixed geometry */
#define KG 128
#define KD 256
#define KU 16

#define K_ROW_BYTES   ((KG * 3) / 8)          /* 48  */
#define V_ROW_BYTES   ((KD * 3) / 8)          /* 96  */
#define K_CODES_BYTES (KD * K_ROW_BYTES)      /* 12288 */
#define K_META_BYTES  ((2 * KD + KG) * 2)     /* 1280  */
#define V_CODES_BYTES (KG * V_ROW_BYTES)      /* 12288 */
#define V_META_BYTES  ((2 * KG + KD) * 2)     /* 1024  */
#define BASE_TILE_BYTES (K_CODES_BYTES + K_META_BYTES + V_CODES_BYTES + V_META_BYTES)
#define REFINE_UNIT_BYTES 4096
#define REFINE_TILE_BYTES ((KG / KU) * REFINE_UNIT_BYTES)   /* 32768 */

/* head-dim-dependent tile geometry (Phase 4 A1: D in {128,256}). The macros
 * above are the D=256 Phase-3 constants kept for the D=256 stress/selftest
 * paths; these helpers are the generic form used by the templated kernels and
 * by the generic selftest. */
static inline int dkv_vrow_bytes(int D) { return (D * 3) / 8; }
static inline int dkv_k_codes_bytes(int D) { return D * K_ROW_BYTES; }
static inline int dkv_k_meta_bytes(int D) { return (2 * D + KG) * 2; }
static inline int dkv_v_codes_bytes(int D) { return KG * dkv_vrow_bytes(D); }
static inline int dkv_v_meta_bytes(int D) { return (2 * KG + D) * 2; }
static inline int dkv_base_tile_bytes(int D)
{
    return dkv_k_codes_bytes(D) + dkv_k_meta_bytes(D)
         + dkv_v_codes_bytes(D) + dkv_v_meta_bytes(D);
}
/* refine unit: K D channels * 8 B + V KU tokens * D/2 B = 16*D bytes */
static inline int dkv_refine_unit_bytes(int D) { return 16 * D; }
static inline int dkv_refine_tile_bytes(int D)
{
    return (KG / KU) * dkv_refine_unit_bytes(D);
}

/* K2 split-K: at most DKV_SPLIT_MAX splits; each split's workspace slot is
 * (m, l, num[KD]) floats. */
#define DKV_SPLIT_MAX  128
#define DKV_WS_STRIDE  (2 + KD)

/* K1 batched prefill: how many (tile, kv-head) pairs one batch launch may
 * cover. Each pair needs two KD*KG float slices (K and V kinds), so the
 * scratch is 2 * DKV_K1_PAIRS * KD * KG * 4 bytes = 8 MiB at 32 pairs
 * (8 tiles x 4 KV heads). A caller may pass more tiles; dkv_prefill_encode_batch
 * chunks them to this capacity. 32 pairs is still 8 tiles in flight per launch;
 * the chunk loop is throughput-neutral at these sizes. */
#define DKV_K1_PAIRS   32

/* fp16 round-trip helpers shared by device code and the host parity checks. */
static __host__ __device__ __forceinline__ uint16_t dkv_f2h(float v)
{
    uint32_t f; memcpy(&f, &v, 4);
    uint32_t sign = (f >> 16) & 0x8000u;
    uint32_t mant = f & 0x007fffffu;
    int32_t exp = (int32_t)((f >> 23) & 0xffu);
    if (exp == 0xff) return (uint16_t)(sign | (mant ? 0x7e00u : 0x7c00u));
    int32_t ne = exp - 127 + 15;
    if (ne >= 31) return (uint16_t)(sign | 0x7c00u);
    if (ne <= 0) {
        if (ne < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        int shift = 14 - ne;
        uint32_t half = 1u << (shift - 1);
        uint32_t m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (m & 1u))) ++m;
        return (uint16_t)(sign | m);
    }
    uint32_t half = 0x00001000u;
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > half || (rem == half && (m & 1u))) {
        ++m;
        if (m == 0x400u) { m = 0; ++ne; if (ne >= 31) return (uint16_t)(sign | 0x7c00u); }
    }
    return (uint16_t)(sign | ((uint32_t)ne << 10) | m);
}

static __host__ __device__ __forceinline__ float dkv_h2f(uint16_t h)
{
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(h));
#endif
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x03ffu, f;
    if (e == 0) {
        if (m == 0) f = sign;
        else { int k = -1; do { ++k; m <<= 1; } while (!(m & 0x0400u)); m &= 0x3ffu;
               f = sign | ((uint32_t)(127 - 15 - k) << 23) | (m << 13); }
    } else if (e == 31) f = sign | 0x7f800000u | (m << 13);
    else f = sign | ((e + 112u) << 23) | (m << 13);
    float out; memcpy(&out, &f, 4); return out;
}

/* Phase 4 A8: max KV heads whose ECC runtime state is tracked on the device. */
#define DKV_MAX_KV_HEADS 16

/* Per-decode-step scalars published to GPU memory so the K2/K4 kernels read
 * them from a device pointer. A CUDA graph captures the kernels once and a
 * replay picks up the fresh values instead of the values at capture time.
 *
 * A8 adds the KV-ECC runtime config and per-KV-head outputs. Everything here
 * is written on the device by K2b (sel_active, last_wsh) and never read back
 * inside the decode path, so the stream keeps 0 D2H syncs. */
struct dkv_dev_meta {
    int64_t t_end;
    int64_t tail_start;
    int64_t valid_len;
    int32_t sink_len;
    int32_t pad;
    /* --- A8 KV-ECC active config (staged from the host) --- */
    float   s1_wsh_tau;
    int32_t burst_max;
    int32_t halo_enable;
    int32_t halo_peaks;
    int32_t s2_burst_next;
    int32_t base_sel;       /* pages_per_sel (128) */
    int32_t ring_units;     /* selection/ring capacity (512) */
    int32_t max_sel;        /* selected_ids/ring_slots stride (== ring_units) */
    /* --- A8 per-KV-head device outputs (written by K2b) --- */
    int32_t sel_active[DKV_MAX_KV_HEADS];
    float   last_wsh[DKV_MAX_KV_HEADS];
};

/* Private core layout. dkv_kernels.cu owns the implementation; the selftest
 * reads the raw base/refine/ring buffers directly. */
struct dkv_core {
    dkv_config cfg;
    int L, HK, HQ, QG, SEL, RING;
    int D;                  /* head_dim (128 or 256) */
    int G;                  /* n_q / n_kv (1..8) */
    int Gpass;              /* (G + 3) / 4 query-head MMA sub-passes */
    int ws_stride;          /* DKV_WS_STRIDE at this D: 2 + D */
    int btb, rtb, rub;      /* base tile / refine tile / refine unit bytes */
    float logit_softcap;
    int64_t max_tiles, n_units_max, valid_len;
    uint32_t epoch;

    uint8_t *base;
    uint8_t *refine_host;
    uint8_t *refine_dev;
    uint32_t *tile_epoch;

    uint8_t *ring;
    uint32_t *ring_tag;
    uint32_t *ring_epoch;
    int32_t *ring_clock;

    uint8_t **stage_ptr;
    uint8_t *stage_shadow;

    float *mstat;
    float *num;
    float *qrot;
    float *umass;
    float *umax;         /* K2 split-K: per-unit freeze-time max, umass-shaped */
    float *split_ws;     /* K2 split-K: per-split partial (m, l, num) workspace */
    float *sagg_dev;     /* A6: global K2b per-unit aggregate fallback [L][HK][n_units_max] */
    int32_t *selected;   /* A8: [L][HK][RING] selected unit ids (stride RING) */
    int32_t *ring_slots; /* A8: [L][HK][RING] alias-free ring slot per selected rank */

    /* K1 per-block coefficient scratch: 2 (K,V kinds) * DKV_K1_PAIRS slices
     * of KD*KG floats. Owned by the core so parallel cores never collide
     * (the old module-global g_k1_val was single-worker only). */
    float *k1_scratch;

    dkv_dev_meta *dev_meta;  /* read by the K2/K4 decode kernels */
    dkv_dev_meta  meta_host; /* host shadow: always-current published meta */
    dkv_ecc_config ecc;      /* A8 active KV-ECC config (zero = OFF) */

    cudaStream_t stream;
    int owns_stream;         /* stream was created by dkv_init */
    int dev;
};

/* decode_step_impl with event instrumentation (bench timing); the selftest
 * calls this directly. */
dkv_status dkv_decode_step_impl(dkv_core *c, const dkv_step *s, cudaEvent_t ev[4]);

/* Internal test-only flag: force K2b's global-memory sagg path even when the
 * unit count fits in shared memory (A6 bit-identical 262K check). */
#define DKV_FORCE_GLOBAL_SAGG 2u

/* A6 dedicated 1M K2b gate (implemented in dkv_kernels.cu). Returns 0 on pass. */
int dkv_gpu_a6_test(void);

#endif /* DKV_INTERNAL_H */
