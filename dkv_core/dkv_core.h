/* SPDX-License-Identifier: Apache-2.0 */
/* dkv_core.h - engine-agnostic SFA16 CUDA core (Phase 0/1).
 *
 * Clean C11 / C++17 ABI for the dynamic KV-cache core: full KV exists for
 * every token; VRAM keeps the 3-bit KVarN base (kvarn33) plus fp16 metadata,
 * and a 4-bit nested refine (nest4) lives in pinned Host RAM (Phase 1: 0% SSD)
 * plus a Delta-Page Ring Buffer of refine bytes.
 *
 * Numeric contract (see phase1a/kvarn.py): the integer codes and all fp16
 * metadata are produced by the same algorithm as the Python reference. The
 * CPU reference below (dkv_cpu.c) exists to prove that contract without a GPU.
 */
#ifndef DKV_CORE_H
#define DKV_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(DKV_CPU_BUILD)
#define DKV_API __declspec(dllexport)
#else
#define DKV_API
#endif

#define DKV_ABI_VERSION 1

typedef enum {
    DKV_OK = 0,
    DKV_EINVAL = 1,
    DKV_ENOMEM = 2,
    DKV_ECUDA = 3,
    DKV_ESTATE = 4
} dkv_status;

typedef enum { DKV_F32 = 0, DKV_BF16 = 1, DKV_F16 = 2 } dkv_dt;

typedef struct {
    int n_layers;            /* L  = 8   */
    int n_kv;                /* H_kv = 4 */
    int n_q;                 /* H_q = 16 */
    int head_dim;            /* D = 256  */
    int group;               /* G = 128 tokens per base tile */
    int unit;                /* U = 16 tokens per refine unit */
    int pages_per_sel;       /* selected units per KV head (128) */
    int units_per_head;      /* M = 512 units/layer */
    int ring_units;          /* ring slots per KV head (512) */
    int sink;                /* 64 exact sink tokens */
    int64_t max_ctx;         /* capacity in tokens */
    int device;              /* CUDA device index */
    size_t pinned_refine_bytes; /* 0 = full refine copy in pinned RAM */
    float logit_softcap;     /* 0 = exact Phase-3 path; >0 caps raw scores */
} dkv_config;

/* Phase 4 Stage A8: KV-ECC runtime hooks. Every field defaults to OFF (zero),
 * which keeps the exact Phase 3 path bit-identical. No format change, no extra
 * KV VRAM: a burst reuses the already-allocated ring_units refine slots. */
typedef struct {
    float s1_wsh_tau;     /* 0 = OFF; when > 0, inline burst if per-head wsh > tau */
    int   burst_max;      /* 0 or <= pages_per_sel = OFF; 256/512 = burst ceiling */
    int   halo_enable;    /* 0 = OFF; 1 = proactive Boundary Halo (u +/- 1) */
    int   halo_peaks;     /* 0 = default 16 top peaks expanded by u +/- 1 */
    int   s2_burst_next;  /* 0 = OFF; > 0 = forced burst ceiling for this step */
} dkv_ecc_config;

typedef struct dkv_core dkv_core;

/* Allocate base VRAM, pinned refine store, ring + staging, streams. */
dkv_status dkv_init(const dkv_config *cfg, dkv_core **out);
void       dkv_free(dkv_core *c);
dkv_status dkv_sync(dkv_core *c);

/* Prefill/append: encode ONE group-token tile for (layer, kv_head).
 * k, v are POST-RoPE, row-major [group][head_dim] in dkv_dt. Writes the base
 * to VRAM and the nested refine r to the pinned store. Idempotent per tile. */
dkv_status dkv_prefill_encode_tile(dkv_core *c, int layer, int kv_head,
                                   int64_t tile_index, const void *k,
                                   const void *v, dkv_dt dt);

/* Batched prefill encode: encode `n_tiles` consecutive group-token tiles for
 * ALL n_kv KV heads in one launch (fills every SM instead of 2 blocks).
 *
 * k_batch / v_batch are the standard token-major prefill buffers:
 *   element(token_in_batch, kv_head, d) lives at
 *     ((token_in_batch) * n_kv + kv_head) * head_dim + d
 * i.e. shape [n_tiles * group][n_kv][head_dim] in dkv_dt, NOT interleaved by
 * KV. token_in_batch 0 is the first token of tile `tile_start`; only the
 * [n_tiles*group][n_kv][head_dim] prefix is read.
 *
 * Tiles [tile_start, tile_start + n_tiles) are encoded, writing both the base
 * (VRAM) and the nested refine (pinned host) exactly like the 1-tile call.
 * Work is queued on the core's stream in internal chunks sized to the core's
 * K1 scratch; the call does not synchronize. Returns DKV_EINVAL when a range
 * is invalid or a tile lies outside the configured max_ctx. */ 
dkv_status dkv_prefill_encode_batch(dkv_core *c, int layer, int64_t tile_start,
                                    int n_tiles, const void *k_batch,
                                    const void *v_batch, dkv_dt dt);

/* Rebind the core to the caller's CUDA stream (passed as cudaStream_t).
 * Passing NULL selects the default stream. Call before any work is queued;
 * the stream created by dkv_init (if still owned) is destroyed. */
void dkv_set_stream(dkv_core *c, void *cuda_stream);

/* One decode step for one layer. q = [n_q][head_dim] post-RoPE.
 * sink_kv / tail_kv are the engine's exact rows, K,V interleaved
 * [tokens][2][n_kv][head_dim]. out = [n_q][head_dim], post-RoPE.
 *
 * sink_len: when > 0, the exact sink rows cover [0, sink_len) - the shadow
 * scorer skips those tokens and units overlapping them, and K4 scores them
 * once, exactly (no double-count). When sink_len == 0 and sink_kv == NULL,
 * no exact sink is used. */
typedef struct {
    int layer;
    const void *q;
    dkv_dt q_dt;
    int64_t t_end;             /* tokens currently valid */
    const void *sink_kv;
    const void *tail_kv;
    int64_t tail_start;
    int32_t sink_len;          /* exact sink tokens; 0 = none (with NULL sink_kv) */
    dkv_dt kv_dt;
    void *out;
    unsigned flags;            /* DKV_LATE: shadow fallback on ring miss */
} dkv_step;

#define DKV_LATE 1u

dkv_status dkv_decode_step(dkv_core *c, const dkv_step *s);

/* Batched prefill: materialize the COMPLETE history as FP16 in the caller's
 * gather layout so a whole chunk's attention runs as FP16 GEMMs instead of
 * one dkv_decode_step per token.
 *
 *  - The 3-bit base tiles for tokens [t_begin, t_begin + n_base_tokens) are
 *    dequantized in parallel and un-rotated (inverse FWHT) back to post-RoPE
 *    space. Both are multiples of the group size (128).
 *  - Cells [0, sink_len) are overwritten with the exact sink rows and cells
 *    [tail_start, t_end) with the exact tail rows; both sources are f32
 *    [token][2][n_kv][head_dim], K then V. sink_len <= tail_start.
 *  - Cells [t_end, nkv) are zeroed (the GEMMs' padding); cells
 *    [sink_len, tail_start) are written only by the base dequant, so with
 *    t_begin == 0 the buffer covers the full history [0, t_end).
 * k_out: [n_kv][nkv][head_dim] FP16, v_out: [n_kv][nkv][head_dim] FP16 -
 * the engine's dense::kv_local_f16 / gather_kv_f16 layout. The exact/padding
 * part runs only for t_begin == 0 (a tiled caller handles it per its own
 * ranges). Must be called on the core's stream (see dkv_set_stream). */
dkv_status dkv_dequant_history_f16(dkv_core *c, int layer, int64_t t_begin,
                                   int64_t n_base_tokens, const float *sink_kv,
                                   const float *tail_kv, int64_t sink_len,
                                   int64_t tail_start, int64_t t_end,
                                   void *k_out, void *v_out, int64_t nkv);

/* Incremental base dequant: materialize only the base tiles in the range
 * [t_begin, t_begin + n_base_tokens) into k_out/v_out. Both are multiples of
 * the group size (128). No exact rows and no padding are touched, so a caller
 * that appends history keeps the already-materialized prefix. */
dkv_status dkv_dequant_base_f16(dkv_core *c, int layer, int64_t t_begin,
                                int64_t n_base_tokens, void *k_out, void *v_out,
                                int64_t nkv);

/* Chunked FP16 history materialization into a capped buffer.
 *
 * dkv_dequant_chunk_f16: base tiles for [t_begin, t_begin + n_base_tokens)
 * (both multiples of 128) are dequantized into the chunk buffer at LOCAL cell
 * (global cell - t_begin). nkv_stride is the chunk buffer's cell count (the
 * head-plane stride). No exact rows or padding are touched.
 *
 * dkv_exact_chunk_f16: overwrite the exact rows of the global window
 * [cell_base, cell_base + cell_count) into the chunk buffer at local cell.
 * Cells [0, sink_len) come from the sink and [tail_start, t_end) from the
 * exact tail (both [token][2][n_kv][head_dim] in kv_dt); other cells are left
 * untouched (the base dequant owns them). */
dkv_status dkv_dequant_chunk_f16(dkv_core *c, int layer, int64_t t_begin,
                                 int64_t n_base_tokens, void *k_out, void *v_out,
                                 int64_t nkv_stride);
dkv_status dkv_exact_chunk_f16(dkv_core *c, const void *sink_kv,
                               const void *tail_kv, dkv_dt kv_dt,
                               int64_t sink_len, int64_t tail_start,
                               int64_t t_end, int64_t cell_base,
                               int64_t cell_count, void *k_out, void *v_out,
                               int64_t nkv_stride);

/* Q8_0 variant of the history materialization. Same layout contract as
 * dkv_dequant_history_f16, but k_out/v_out hold ggml block_q8_0 rows: one
 * 32-token-wide block (2-byte fp16 scale + 32 int8) per 32 channels, i.e.
 * nkv * head_dim / 32 blocks per KV head, head planes (nkv*head_dim/32)
 * blocks apart. kw_dt gives the dtype of sink_kv/tail_kv (the exact rows). */
dkv_status dkv_dequant_history_q8(dkv_core *c, int layer, int64_t t_begin,
                                  int64_t n_base_tokens, const void *sink_kv,
                                  const void *tail_kv, dkv_dt kv_dt,
                                  int64_t sink_len, int64_t tail_start,
                                  int64_t t_end, void *k_out, void *v_out,
                                  int64_t nkv);

/* Publish the per-step decode scalars to GPU memory. Every decode kernel reads
 * them from the device struct, so a captured CUDA graph replays with the fresh
 * t_end/tail_start/valid_len. Enqueue this BEFORE the graph replays (the
 * adapter calls it from set_input); it is a no-op while the stream is being
 * captured. */
void dkv_set_dev_meta(dkv_core *c, int64_t t_end, int64_t tail_start,
                      int32_t sink_len, int64_t valid_len);

/* Stage A8: stage a KV-ECC config into the device step meta. The config is
 * copied into the core and the per-step meta is republished on the stream, so
 * the next decode step runs the selected arm with no rebuild and no realloc.
 * Passing NULL (or an all-zero struct) switches every hook OFF (Phase 3 path).
 * Must not be called while a CUDA stream capture is in flight. */
DKV_API dkv_status dkv_set_ecc_config(dkv_core *ctx, const dkv_ecc_config *ecc);

/* Stage A8 diagnostics: host-side readback of the last decode step's per-KV
 * head shadow-mass leak (wsh in [0,1]) and active selection count. Explicit
 * host readback ONLY - never called from dkv_decode_step, so the decode path
 * keeps 0 D2H syncs and stays CUDA-Graph-safe. Arrays are indexed by KV head
 * and each holds ctx->cfg.n_kv entries. Either output pointer may be NULL. */
DKV_API dkv_status dkv_get_last_wsh(dkv_core *ctx, int layer,
                                    float *out_wsh_per_kv, int *out_sel_active_per_kv);

/* O(1) rollback: bump the epoch watermark. No memory is cleared. */
dkv_status dkv_rollback(dkv_core *c, int64_t new_len);
int64_t    dkv_valid_len(const dkv_core *c);
const char *dkv_status_str(dkv_status st);

/* GPU self-test harness entry point (implemented in dkv_selftest.cu).
 * Runs the K1..K4 CPU-parity suite, the epoch-stamped rollback test and the
 * 8-layer decode microbenchmark, printing a report. Returns 0 when every
 * gate passes, non-zero otherwise. Requires a working CUDA device. */
int dkv_gpu_selftest(void);

/* ------------------------------------------------------------------------- */
/* CPU reference (dkv_cpu.c). One group-token tile, bit-parity with kvarn.py. */
/* ------------------------------------------------------------------------- */

enum { DKV_KIND_K = 0, DKV_KIND_V = 1 };

typedef struct {
    int kind;                /* DKV_KIND_K / DKV_KIND_V */
    int n_tokens;            /* group, 128 */
    int head_dim;            /* D, 256 */
    int bits;                /* 3 */
    int refine_bits;         /* 4 */
    int iterations;          /* 16 (0 -> default) */
    const float *x;          /* [n_tokens][head_dim], post-RoPE, unrotated */
    uint8_t *q;              /* tile layout: K [D][G], V [G][D] */
    uint8_t *r;              /* same layout */
    uint16_t *scale_abs;     /* rows: K D, V G */
    uint16_t *zp_abs;
    uint16_t *s_other;       /* cols: K G, V D */
    float *balanced;         /* optional [rows][cols], tile layout */
} dkv_cpu_tile;

/* Returns 0 on success, negative on invalid arguments. Meta values are raw
 * IEEE binary16 bit patterns so bit-exact comparison is possible. */
DKV_API int dkv_cpu_encode_tile(const dkv_cpu_tile *t);

/* Decode one tile back to post-RoPE [n_tokens][head_dim] fp32.
 * refined=0 -> base q, refined=1 -> nested r. */
DKV_API int dkv_cpu_decode_tile(int kind, int n_tokens, int head_dim,
                        const uint8_t *q, const uint8_t *r,
                        const uint16_t *scale_abs, const uint16_t *zp_abs,
                        const uint16_t *s_other, int refined, float *out);

/* fp16 helpers (round-to-nearest-even, matching torch's .half()). */
DKV_API uint16_t dkv_cpu_f32_to_f16(float v);
DKV_API float    dkv_cpu_f16_to_f32(uint16_t h);

#ifdef __cplusplus
}
#endif
#endif /* DKV_CORE_H */
