# Phase 0 report: dkv_core kernels + live Strata-xeno `--kv sfa16` E2E on RTX 4070 SUPER

<!-- lang:en -->

**Date:** 2026-12-08 · **Branches:** `feat/phase0-dkv-core` (kernels), `dkv/p23-integration` sync into Strata-xeno
**Hardware:** **RTX 4070 SUPER** (`sm_89`), driver 621.40, 12282 MiB. GPU 0 only: `CUDA_DEVICE_ORDER=PCI_BUS_ID`,
`CUDA_VISIBLE_DEVICES=0`, `--gpu 0`. GPU 1 (RTX 5060 Ti, reserved for MIP) was never opened.
**Build:** **Strata-xeno `7a6400b01` · Qwen3.5-4B NVFP4** (`--pack p2/nv/pack --native qwen35-4b-nvfp4.gguf`;
32 layers = 8 full attention + 24 GDN). dkv_core synced byte-identical (SHA-256 verified) into
`third_party/dkv_core/`.
**Scope:** CPU/GPU benchmarking and documentation only; **nothing committed yet** — this report records the
measured state of the working trees.
**Honesty caveats up front:** single runs, normal process priority, no ABBA claims; GPU 0 was up to ~15 % busy with
another worker's contexts during the kernel benches, so only same-session deltas are treated as trustworthy; and
**CUDA Graph capture was OFF in every Phase 0 run** — all latencies are launch-per-call.

## Part 1 — dkv_core kernel progression (decode step, GPU 0)

The dkv_core decode-step kernels went from a naive reference implementation to the current state across the
`feat/phase0-dkv-core` sessions:

| Kernel | Before | After | Speed-up |
|---|---:|---:|---|
| whole decode step (naive → current), T = 131,072 | 4,658 ms/tok | **16.00 ms/tok** | **291×** |
| K1 dequant, per tile | 13.18 ms/tile | **0.67 ms/tile** | **20×** (+ determinism fix, gate 10/10 repeatable) |
| K4 exact split/merge | 183.6 ms | **1.19 ms** (131K) | **154×** |
| K3 ring zero-copy PCIe gather | — | 0.05–1.46 ms | runs T 24K–131K, zero aliases |

**Compile hygiene:** `nvcc --ptxas-options=-v` before and after — **0 spills, 0 stack, 0 warnings in
`dkv_kernels.cu`** (score_split 128 regs / 29.7 KB smem; refined_split 128; refined_merge 48; merge_select 48).

**Gates (GPU 0, `dkv_bench --gpu`):** K2 selection 512/512, K3 ring 512/512 with 0 aliases, K4 rel err ≤ 1e-4
(best run 9.636e-06), rollback diff 0.000e+00 → **SELFTEST: PASS**, deterministic across repeated runs.

**The 12 ms target was NOT met at 131K** (16.0 ms/tok): K2 13.4 + K3 1.4 + K4 1.2. Same-session totals did drop
−21 % from the previous state (20.33 ms/tok), and −45 % at 24K (5.08 ms/tok) and −26 % at 65K (9.72 ms/tok).
The ~9 ms gap sits in K2a's logit/softmax section and resisted every lever tried; per-instruction models predict
~1 ms, so K2a is ~10× off any model in hand — left documented, not guessed at. That gap is the **K2 roofline**
item below.

En-route fixes worth keeping on record:

1. **Fast FWHT (K2a + K4b):** the O(KD²) hsign dot product and the O(KD²) epilogue both replaced by an
   in-register warp butterfly. A real bug was found and fixed: intra-lane pairs are `(k, k^h)` enumerated by
   `!(k & h)`, **not** by `k += 2h` strides (the stride form silently skips half the pairs; verified against H,
   max err 2.4e-06 vs 37.4 for the wrong form).
2. **K2a:** per-token dequant hoisted out of the 4-head loop; branch-free online softmax, bitwise-identical,
   1 `expf` per token per head (was 2–4); per-warp shared staging of the 16 V rows (1536 contiguous bytes) and
   per-token meta; `srot` transposed to conflict-free `[head][k][lane]`.
3. **K2b (selection):** rewritten from a 10-barriers-per-rank block tree to a warp-shuffle argmax
   (2 barriers/rank), coalesced Nf merge with one `expf` per split: ~6.7 → ~2.2 ms.
4. **K4a/K4b:** K base codes hoisted to `uint64_t kbits[8]`, refine nibbles to one 64-bit load per channel, V
   base via two aligned words, refine via one `uint32` per token; splits 8→16 (64 blocks, 8 ranks/split); merge
   loops s<17 with the exact sink+tail in slot 16.
5. Dead code removed (`unpack3_w32`, `hsign`, `pack3_row`, shadow/refine shadows) — the file compiles with zero
   warnings.

## Part 2 — Live Strata-xeno `--kv sfa16` E2E on RTX 4070 SUPER

dkv_core was synced into Strata-xeno `7a6400b01` (byte-identical SHA-256), built clean with VS 2022 BuildTools +
ninja, then exercised end-to-end on the card. **Three real E2E bugs were found and fixed on the path:**

1. **Engine, pre-existing: `kv_local_f16_kernel` OOB read** (`src/prefill/dense_kernels.cu`). The sfa16
   first-chunk staging indexed the source with `nkv` (the padded destination cell count, e.g. 2048) instead of
   `kv_heads` (4): at 4K it read ~1.05 GB past the 8 MiB `m.Kc` (illegal access under compute-sanitizer); at
   short contexts it silently read garbage → all-zero generations. Fix: stride by `kv_heads`.
2. **Core, exact-path semantics** (`dkv_kernels.cu`): the exact sink/tail was scored with the FWHT-rotated query
   against raw K, and raw V accumulated into a numerator that the merge's final FWHT un-rotates (an operation
   only valid in the base/refine rotated-V space). Fix: the exact slot is scored with raw `q · raw K` and added
   in raw-V space after the FWHT, without the scaling; the CPU reference updated to match. Evidence: exact-tail
   vs CPU exact attention max abs err 5.99e-02 → 9.42e-04; core K4 parity 9.636e-06, SELFTEST PASS.
3. **Core, `tail_start == 0` misread**: `tail_start = s->tail_start > 0 ? s->tail_start : t_end` treated a real
   `tail_start == 0` as "no tail given" → the step attended over nothing. Fix: `s->tail_kv ? s->tail_start :
   t_end`. Harness: T=10/tail_start=0 err 3.48e-01 → 5.96e-08.

**Short prompt is bit-identical to int8.** A 10-token smoke prompt ("Explain KV cache quantization in one
sentence.", greedy, `--max-new 32`) produced **identical token IDs in sfa16 and int8** — expected, since a
10-token context lives entirely in the exact tail. int8: prefill 365.0 ms, decode 98.5–109.4 tok/s, VRAM 6845 MiB;
sfa16: prefill 192–242 ms, decode 68.5–78.1 tok/s, VRAM 6869 MiB. Both exit 0.

### Context sweep (`--kv sfa16`, greedy, `--max-new 64`)

| ctx | prompt | prefill | prefill tok/s | decode tok/s | VRAM peak | status |
|---|---|---:|---:|---:|---:|---|
| 4K | gate first 4000 | 9,956 ms | 401.8 | 54.30 | 7,722 MiB | OK |
| 16K | gate first 16000 | 76,753 ms | 208.5 | 50.81 | 8,176 MiB | OK |
| 24K | gate full 24000 | 127,140 ms | 188.8 | 49.14 | 8,185 MiB | OK |
| 65K | tok-65k (65,000) | >300 s | — | — | 8,833 MiB | **TIMEOUT at 300 s cap, mid-prefill** |
| 131K | tok-131k (130,000) | >300 s | — | — | 9,700 MiB | **TIMEOUT at 300 s cap, mid-prefill** |

### Dense baseline on the same card (fp16 / int8 / q4_0, separate session, GPU 0)

| ctx | `--kv` | prefill tok/s | decode tok/s | peak total MiB | engine Δ MiB |
|---|---|---:|---:|---:|---:|
| 24K | fp16 | 3,916.2 | 94.40 | 8,993 | 5,863 |
| 24K | int8 | 1,183.3 | 102.10 | 8,411 | 5,516 |
| 24K | q4_0 | 929.3 | 102.76 | 8,518 | 5,616 |
| 65K | fp16 | 2,428.3 | 64.07 | 10,557 | 7,659 |
| 65K | int8 | 414.8 | 70.16 | 9,211 | 6,308 |
| 65K | q4_0 | 400.5 | 62.22 | 8,784 | 5,884 |
| 131K | int8 | 190.2 | 38.71 | 10,687 | 8,105 |
| 131K | q4_0 | 200.0 | 46.70 | 9,752 | 7,077 |

No OOM anywhere on the 12 GB board; the worst case is 131K int8 (10,687 MiB total peak, 4,685 MiB free at
decode). On this card fp16 wins wherever it fits, because KV quantization costs prefill (the quantized prefill
path is 4.2–6.3× slower than fp16) while decode is 2–12 % *faster*; at 131K q4_0 beats int8 on both axes.

### Honest 65K/131K prefill timeout diagnosis

65K and 131K sfa16 did **not** complete inside the 300 s cap and are **not measured to completion**. Killed
mid-prefill, no crash, no NaN. The diagnosis: with `pos0 > 0` chunks, Phase-0 prefill runs **one
`dkv_decode_step` per token** (the Phase-0 design as built), so the prefill rate falls with context
(4K → 24K: 402 → 209 → 189 tok/s) and 65K/131K exceed any practical wall clock. **CUDA Graph capture was OFF**
in every run, so each of those per-token steps also pays launch overhead — this is the primary known speed gap,
not a correctness problem. VRAM at the point of the kill stays honest and useful: **8,833 MiB at 65K and
9,700 MiB at 131K — about 1 GB less than int8** (9,211 / 10,687 MiB) at the same points.

### 24K comparisons and first tokens

Same-session comparison at 24K: sfa16 prefill ~5.6× slower than int8 (188.8 vs 1,057.1 tok/s in that run) and
decode ~1.85× slower (49.1 vs 90.7 tok/s). First 16 tokens (greedy): the first 5 tokens are identical across
sfa16/int8/q4_0; sfa16 then shares tokens 6–8 with q4_0 (both approximate formats) and diverges at token 10 —
the expected greedy trajectory of an approximate KV format, not a fault. All three decode coherent
continuations. Note: this engine shows documented run-to-run greedy divergence on this PC (2026-09-28 report);
these comparisons are single-run.

### 24K endurance (256 tokens) — PASS

`--max-new 256`, sfa16, 24K: 256/256 tokens generated, decode sustained **49.70 tok/s** (255 tokens in 5,131
ms), prefill 124,867 ms (192.2 tok/s), VRAM peak 8,189 MiB, exit 0, no NaN/crash. Mid-stream text is real
English continuation of the source.

## Part 2b — KV VRAM vs pinned Host RAM accounting

At the 131K sfa16 point, the resident KV accounting is:

| Component | Bytes | Notes |
|---|---:|---|
| VRAM (3-bit KVarN shadow + bf16 sink/tail + ring) | **0.89 GiB** | never leaves VRAM |
| Pinned Host RAM (+4-bit nested refine store) | **1.00 GiB** | fetched zero-copy on ring misses |
| **sfa16 KV total** | **1.89 GiB** | VRAM + RAM |
| int8 dense KV (comparison) | **2.06 GiB** | all in VRAM |

sfa16's KV costs **1.89 GiB total (0.89 GiB of it VRAM)** against int8's **2.06 GiB, all of it VRAM** — i.e.
sfa16 pays ~91 % of int8's bytes overall but frees **over half a GPU-GiB of VRAM** back to the model and
desktop, at q8_0-grade quality (held-out `#147`: KL/E2 1.016). This is the first live-engine confirmation of
the computed Phase -1A memory claims.

## Part 3 — Full 24K/65K/131K live Strata-xeno E2E with batched prefill & parallel K4 tail (Worker 14, same day, same card)

The "next speed items" above were executed in the same day: **batched prefill** replaced the
one-`dkv_decode_step`-per-token path, and **K4's exact 1024-token tail** (previously scanned serially by
split 0's warps 4-7, 4.2-7.5 ms of every step) got a parallel split-K: warps 4-7 of every split score a
1/16th slice of the tail into workspace slots 16-31 and the merge takes all 32 slots. Along the way
**4 real bugs were fixed**:

1. **#159-a (major):** K2's top-`sel` ranked *warp-cumulative* masses, not per-unit shadow masses — at
   T > 16384 the selected ids collapsed to one unit/split (440/512 ring misses/step). Fixed with a
   per-unit online softmax (`mloc/aloc`, reset each unit) for the snapshot; the split partial is unchanged.
2. **#159-b (minor):** K2b's dynamic-smem opt-in threshold (48 KB) sat above the real ~45 KB ceiling
   (merge_select carries ~3 KB static smem), so L = 196608 silently failed its launch. Now opts in from 40 KB.
3. **Batched-prefill launch bug 1:** `dkv_k_exact_f16` was launched with `gridDim.y = 1` but reads
   `kv = blockIdx.y` — the exact sink/tail rows were written for KV head 0 only. Fixed: `<<<dim3(nkv, HK), KD>>>`.
4. **Batched-prefill launch bug 2:** `dkv_dequant_history_f16` was launched with a **block size of 4
   instead of 256** — only 28 of 256 channels were written, ~95% of the history FP16 stayed stale garbage
   → NaN attention → **all-zero generations at every context**. Fixed: block = 256 (bisect evidence in the
   scratch log; smoke stayed bit-identical throughout).

### E2E after batched prefill (`--kv sfa16`, greedy, `--max-new 64`, batched prefill ON, CUDA Graph still OFF)

| ctx | prefill | prefill tok/s | vs int8 prefill | decode tok/s | VRAM peak | exit |
|---|---:|---:|---|---:|---:|---|
| 24K | 13,462.4 ms | **1,782.7** | int8 21,425.4 ms / 1,120.2 tok/s → **1.59× faster** | 58.43 | 8,257 MiB | 0 |
| 65K | 47,644.1 ms | **1,364.3** | int8 156.7 s → **3.29× faster** | 46.78 | 8,786 MiB | 0 |
| 131K | 138,897.3 ms | **935.9** | int8 683.4 s → **4.92× faster**; q4_0 → **4.68× faster** | 34.66 | 9,807 MiB | 0 |

At 131K the int8 same-build decode is 38.71 tok/s **with CUDA Graph ON** — sfa16's 34.66 tok/s is still
launch-per-call (Graph OFF), so the decode gap at long context is launch overhead, not kernel time. VRAM at
131K is **~880 MiB less than int8's 10,687 MiB**. The smoke prompt remains **bit-identical to int8**;
generated continuations are coherent English at every length (no NaN, no all-zero output).

> **Fairness caveat on the prefill speedup (`1.59×–4.92×` vs `int8`/`q4_0`):** In upstream Strata-xeno
> `7a6400b01` (`src/prefill/dense_prefill.cpp:413-455`), `gemm_attn` is enabled ONLY for `--kv fp16` (and now
> `--kv sfa16` via `sfa16_batch`), while `--kv int8` and `--kv q4_0` fall back to the non-Tensor-Core
> `qsa_decode_attn_batch` decode-kernel loop. Thus the `1.59×–4.92×` prefill lead over `int8`/`q4_0` is real
> against the unmodified baseline, **not** an apples-to-apples Tensor-Core comparison. Against `--kv fp16`'s
> Tensor-Core GEMM prefill (3,916.2 tok/s at 24K; 2,428.3 tok/s at 65K), `sfa16` runs at **0.46× (24K)** and
> **0.56× (65K)** — the cost of `K1` tile encoding + `dkv_dequant_history_f16`. If `int8`/`q4_0` were given
> the same dequant-to-FP16 GEMM path, they would reach a similar ~2,000–3,000 tok/s range at 24K.

### K4 exact-tail split-K — before/after (dkv_stress Q1, same harness, sink 64 + tail 1024 exact, 8 layers summed)

| L | K2 before/after | K3 before/after | **K4 before/after** | total before/after (ms/tok) |
|---|---|---|---|---|
| 4,096 | 0.911 / 0.821 | 0.053 / 0.054 | **4.564 / 1.289** | 5.527 / **2.164** |
| 16,384 | 2.336 / 2.776 | 0.092 / 0.089 | **4.486 / 0.986** | 6.914 / **3.851** |
| 24,576 | 2.805 / 3.012 | 0.109 / 0.117 | **4.202 / 1.181** | 7.117 / **4.311** |
| 65,536 | 5.960 / 6.465 | 0.138 / 0.162 | **6.752 / 1.282** | 12.850 / **7.910** |
| 131,072 | 11.789 / 12.277 | 0.139 / 0.158 | **7.210 / 1.633** | 19.138 / **14.068** |
| 196,608 | 18.107 / 16.384 | 0.115 / 0.113 | **7.445 / 1.056** | 25.666 / **17.554** |
| 262,144 | 21.538 / 21.082 | 0.122 / 0.126 | **6.911 / 1.053** | 28.571 / **22.261** |

**K4 with the 1024-token exact tail: 4.2-7.5 ms → 1.0-1.6 ms (3.5-7.0×)**, right at the predicted ~1.5 ms.
The 8-layer dkv_core decode totals are now **2.16 ms @ 4K, 4.31 ms @ 24K, 7.91 ms @ 65K,
14.07 ms @ 131K (331× vs the naive 4,658 ms), 17.55 ms @ 196K, 22.26 ms @ 262K** — a 22-39% total drop
across L. An engine cross-check agrees: at 24K decode moved 49-54 → 58.4 tok/s, consistent with the K4
4.20 → 1.18 ms saving.

## Part 4 — Scientific characterization: L-scaling (4K-262K), endurance, breakdown boundary & scattered/diffuse attention (Workers 11 + 14)

### L-scaling and memory (dkv_stress Q1, steady-state shifted query, drift δ=0.01/step)

All 7 context lengths **4K to 262K fit on the 12 GB board** (peak device use incl. the harness's fp32-KV
arrays ≈ 4 GB; the 11 GB guard never triggered). K3 is flat (**0.05-0.16 ms/tok**) across all L — the
zero-copy PCIe premise holds. Ring hit rate 88-95%; the K2 ~linear growth (0.9 → 21.5 ms) is the O(L)
shadow-scan term of SFA16.

| L | total ms/tok (after K4 split-K) | ring hit % | core VRAM MiB | pinned RAM MiB |
|---|---:|---:|---:|---:|
| 4,096 | 2.16 | 100.0 | 98 | 32 |
| 16,384 | 3.85 | 94.6 | 178 | 128 |
| 24,576 | 4.31 | 90.8 | 230 | 192 |
| 65,536 | 7.91 | 87.8 | 494 | 512 |
| 131,072 | 14.07 | 87.9 | 918 | 1,024 |
| 196,608 | 17.55 | 90.9 | 1,342 | 1,536 |
| 262,144 | 22.26 | 89.4 | 1,766 | 2,048 |

### Endurance and multi-depth O(1) rollback

- **200 drifting steps @ L=32,768 → p50 4.32 ms/tok** (8.69 before the K4 split-K), **NaN/Inf = 0** across
  200 × 8 layer outputs; steady ring hit 90.7%.
- **Multi-depth O(1) rollback** (encode 4096, then rollback → decode at each depth, 8 layers):
  depths 2048/1024/512/128 all give **max abs diff 0.000e+00 and 0 stale ids** — exact match to fresh cores
  at every depth (sentinel −1 ranks exercised at depths where n_units < sel).

### Breakdown boundary (SFA16 vs exact FP32 attention; 1 layer; synthetic noise KV σ_K=2; 3 seeds)

| L (sel=128) | rel L2 | min cos |
|---|---:|---:|
| 4,096 | 0.038 | 0.998 |
| 16,384 | 0.246 | 0.907 |
| 32,768 | 0.305 | 0.870 |
| 65,536 | 0.341 | 0.856 |
| 131,072 | 0.363 | 0.894 |

**The knee is between 4K and 16K** (rel L2 ×6.5, crosses 10% at 16K), then a slow plateau to 0.363 at 131K.
A sel sweep 16..128 at L=65536 is flat within seed noise (±0.03): **refine depth is not the bottleneck —
the 3-bit shadow's weight/value error over all tokens dominates the floor.**

### Scattered/diffuse attention @ L=65,536 (sel=128 units = 2,048 tokens = 3.1%; A = SFA16, B = sparse top-128 drop, C = 3-bit shadow only)

| distribution | SFA16 rel L2 / cos | Sparse drop rel L2 / cos | Shadow-only rel L2 / cos |
|---|---|---|---|
| single-needle | 1.41e-02 / **0.9999** | 1.41e-02 / 0.9999 | 2.22e-01 / 0.969 |
| multi-needle50 | 1.54e-01 / 0.985 | 1.58e+00 / 0.973 | 2.72e-01 / 0.954 |
| multi-needle300 (> 128 budget) | 2.09e-01 / **0.975** | 1.53e+00 / **0.668** | 2.80e-01 / 0.960 |
| flat-diffuse | 2.35e-01 / **0.971** | 7.50e+00 / **−0.024** | 2.42e-01 / 0.970 |

**Sparse-drop (B) collapses exactly where attention is diffuse** — flat-diffuse rel L2 7.50, cos ≈ 0 (total
collapse); multi-needle300 beyond the 128-unit budget drops to cos 0.668 — while SFA16 holds cos **0.971**
(rel L2 0.235) on diffuse and **0.975** on the over-budget multi-needle case. SFA16's single-needle cos
0.9999 is **15.8× better than shadow-only** in rel L2. The takeaway for the design: **the 3-bit shadow over
100% of tokens is the differentiator vs Quest/H2O/SnapKV-style drops**; the exact refine (A vs C) adds the
most for needles (0.222 → 0.014) and least for diffuse (0.242 → 0.235).

## Next speed items (Phase 0 → Phase 1)

1. ~~Batched prefill~~ — **done** (Part 3): 65K/131K prefill moved from ">300 s timeout" to 47.6 s / 138.9 s.
2. **CUDA Graph capture** — OFF in all Phase 0 runs; capturing the per-token step removes launch overhead
   (K2b/K3/K4 are 8 per-layer launches per token). The 131K decode gap vs int8 Graph-ON (34.66 vs 38.71 tok/s)
   is exactly this overhead.
3. **K2 roofline** — K2a is ~10× off per-instruction models (~13.4 ms vs ~1 ms predicted at 131K). Profile with
   ncu/nsys (skipped in Phase 0), fix occupancy (3 blocks/SM forces 228 B spills at 2), and re-run the
   per-instruction model against reality before touching the code again.
4. ~~Measure 65K/131K to completion~~ — **done** (Part 3); the sweep table no longer has timeout rows.

## Not done / limits

- 65K/131K sfa16 not measured to completion in the first session (300 s cap, honest timeout above) —
  **superseded by Part 3**: with batched prefill landed, the full sweep completed same-day on the same card.
- The stress harness crashed once with the WDDM "invalid device context" cleanup access violation
  (documented as intermittent/benign; it crashed after the L=4096 row printed and a second run passed
  end-to-end; no kept measurement was affected).
- No git commits; `dkv_core/` and the Strata-xeno fixes are working-tree state only.
- Kernel benches ran with GPU 0 up to ~15 % busy; cross-session totals vary, same-session deltas only.
- No ncu/nsys profiling in Phase 0.
- fp16 @ 131K was not attempted (est. ~13.4 GB total → would OOM); it is a matrix gap, not a failure.

<!-- lang:th -->

## ภาษาไทย

**วันที่:** 2026-12-08 · **ฮาร์ดแวร์:** **RTX 4070 SUPER** (`sm_89`) driver 621.40, 12282 MiB — ใช้ GPU 0 เท่านั้น
(`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0`, `--gpu 0`) GPU 1 (RTX 5060 Ti ที่จองไว้ให้ MIP) ไม่ได้แตะเลย
**Build:** **Strata-xeno `7a6400b01` · Qwen3.5-4B NVFP4** (32 layers = 8 full attention + 24 GDN) พร้อม dkv_core
ที่ sync แบบ byte-identical (ตรวจ SHA-256) ลง `third_party/dkv_core/`

**ข้อจำกัดที่ต้องพูดตรง ๆ:** ทุกตัวเลขเป็น single run ปกติ ไม่มี ABBA, ช่วง bench kernel GPU 0 มีงานอื่น busy ถึง ~15%
(เทียบได้เฉพาะ delta ใน session เดียวกัน) และ **ทุก run ใน Phase 0 ปิด CUDA Graph อยู่** — ค่า latency ทุกตัวจ่าย
launch overhead เต็ม ๆ

## ส่วน 1 — ความก้าวหน้าของ kernel dkv_core

| Kernel | ก่อน | หลัง | เร็วขึ้น |
|---|---:|---:|---|
| decode step ทั้ง step (naive → ปัจจุบัน) ที่ 131K | 4,658 ms/tok | **16.00 ms/tok** | **291×** |
| K1 dequant ต่อ tile | 13.18 ms/tile | **0.67 ms/tile** | **20×** (+ แก้ determinism gate ผ่าน 10/10) |
| K4 exact split/merge | 183.6 ms | **1.19 ms** (131K) | **154×** |
| K3 ring zero-copy PCIe | — | 0.05–1.46 ms | รองรับ T 24K–131K, alias 0 |

**ความสะอาดของ compile:** ก่อนและหลัง `--ptxas-options=-v` → **0 spills, 0 stack, 0 warnings ใน `dkv_kernels.cu`**
**Gates (GPU 0):** K2 512/512, K3 512/512 (alias 0), K4 rel err สูงสุด ≤ 1e-4 (best 9.636e-06), rollback diff
0.000e+00 → **SELFTEST: PASS** และซ้ำได้ทุกรอบ

**เป้า 12 ms ที่ 131K ยังไม่ถึง** (ได้ 16.0 ms/tok: K2 13.4 + K3 1.4 + K4 1.2) ช่องว่าง ~9 ms อยู่ในส่วน
logit/softmax ของ K2a ซึ่งหาไม่เจอด้วยวิธีที่ลองมาแล้วทั้งหมด โมเดลต่อ instruction ทำนายไว้ ~1 ms จึงตั้งเป็นงาน
**K2 roofline** ไว้ก่อน ไม่เดา

จุดแก้สำคัญระหว่างทาง: (1) แทน hsign dot product O(KD²) ด้วย warp butterfly แบบ in-register พร้อมเจอบั๊กจริง —
คู่ intra-lane คือ `(k, k^h)` นับด้วย `!(k & h)` ไม่ใช่ stride `k += 2h` (แบบ stride ข้ามครึ่งหนึ่งของคู่เงียบ ๆ;
พิสูจน์กับ H ตรง ๆ err 2.4e-06 เทียบ 37.4) (2) K2a: ยก dequant ออกนอกลูป 4 head, softmax แบบ branch-free
(bitwise-identical), expf ลดเหลือ 1 ต่อ token ต่อ head (3) K2b: selection เปลี่ยนเป็น warp-shuffle argmax
~6.7 → ~2.2 ms (4) K4: hoist โค้ดเป็น 64-bit load, splits 8→16 (5) ลบ dead code จนไฟล์ compile ผ่านแบบไม่มี warning

## ส่วน 2 — E2E จริง `--kv sfa16` บน Strata-xeno + RTX 4070 SUPER

เจอและแก้ **บั๊กจริง 3 ตัวบนเส้นทาง E2E:** (1) **`kv_local_f16_kernel` อ่านเกิน OOB** ใน `src/prefill/
dense_kernels.cu` — index ด้วย `nkv` แทน `kv_heads` ที่ 4K อ่านทับ ~1.05 GB นอก buffer (2) **exact-path ของ
core** ใช้ q หมุน FWHT คู่ K ดิบ และสะสม V ดิบลงตัวเลขที่ merge จะ un-rotate ทีหลัง (ผิดพื้นที่) — แก้ให้ score
raw q · raw K และเติม exact slot หลัง FWHT (err 5.99e-02 → 9.42e-04) (3) **`tail_start == 0`** ถูกอ่านเป็น
"ไม่มี tail" ทำให้ step attend ไม่เห็นอะไรเลย (err 3.48e-01 → 5.96e-08)

**Prompt สั้นเหมือน int8 แบบ bit-identical:** smoke 10 token ให้ token IDs ตรงกันทุกตัวระหว่าง sfa16 กับ int8
(คาดหมายได้ เพราะ context สั้นอยู่ใน exact tail ทั้งหมด)

**Sweep context (`--kv sfa16`):** 4K prefill 401.8 tok/s, 16K 208.5, 24K 188.8 (decode ราว 49–54 tok/s ทุกจุด,
VRAM 7,722 / 8,176 / 8,185 MiB) — **ส่วน 65K และ 131K ไม่จบใน 300 s ถูก kill กลาง prefill ตรง ๆ ไม่มี crash
ไม่มี NaN และไม่ได้วัดจนจบ** เพราะ Phase 0 ยังรัน **one `dkv_decode_step` ต่อ token** ในช่วง prefill ที่
`pos0 > 0` (อัตรา prefill จึงตกตาม context) และ **CUDA Graph ยังปิด** — ทุก step จ่าย launch overhead
อย่างไรก็ตาม VRAM ณ จุด kill วัดได้จริงและมีประโยชน์: **8,833 MiB ที่ 65K และ 9,700 MiB ที่ 131K — น้อยกว่า
int8 ราว 1 GB** (9,211 / 10,687 MiB)

**เทียบ 24K:** sfa16 prefill ช้ากว่า int8 ~5.6× (188.8 เทียบ 1,057.1 tok/s ใน run เดียวกัน) decode ช้า ~1.85×
5 token แรกตรงกันทุกรูปแบบ (sfa16/int8/q4_0) จากนั้น sfa16 คล้าย q4_0 (ทั้งคู่ approximate) และแยกที่ token 10 —
เป็นพฤติกรรม greedy ปกติของ approximate KV ไม่ใช่ความผิดพลาด

**Endurance 24K (256 token) — PASS:** สร้างครบ 256/256, decode รั้ง **49.70 tok/s**, VRAM 8,189 MiB, exit 0
ไม่มี NaN/crash ข้อความกลาง stream เป็นภาษาอังกฤษจริง

## ส่วน 2b — บัญชี VRAM เทียบ pinned Host RAM

ณ จุด 131K: **shadow 3-bit + sink/tail bf16 + ring อยู่ VRAM 0.89 GiB** และ **store refine nested +4-bit อยู่
pinned RAM 1.00 GiB** → **sfa16 KV รวม 1.89 GiB เทียบ int8 ที่ 2.06 GiB (ทั้งหมดอยู่ใน VRAM)** — ใช้ byte รวม ~91%
ของ int8 แต่คืน VRAM ให้ model/desktop ครึ่ง GiB ขึ้นไป ที่คุณภาพระดับ q8_0 (held-out `#147`: KL/E2 1.016)
นี่คือครั้งแรกที่ข้อความ memory ที่เคย *คำนวณ* ใน Phase -1A ถูกยืนยันบน engine จริง

## ส่วน 3 — E2E จริง 24K/65K/131K แบบ batched prefill + parallel K4 tail (Worker 14, วันเดียวกัน)

งานเร่งความเร็วข้างต้นลงตัวในวันเดียวกัน: **batched prefill** เข้ามาแทนการรัน decode step ทีละ token และ
**exact 1024-token tail ของ K4** (เดิม scan แบบ serial ใน split เดียว, 4.2–7.5 ms ต่อ step) ได้ split-K แบบ
ขนาน: warps 4-7 ของทุก split ให้คะแนน slice ของ tail ลง workspace slots 16-31 แล้ว merge รับทั้ง 32 slots
ระหว่างทาง **แก้บั๊กจริง 4 ตัว:** (1) **#159-a (major):** top-sel ของ K2 จัดอันดับ mass แบบ warp-cumulative
แทน per-unit — ที่ T > 16384 selected ids ยุบเหลือ unit เดียว (440/512 ring misses/step) แก้ด้วย online
softmax ต่อ unit (`mloc/aloc`) (2) **#159-b (minor):** threshold dynamic-smem 48 KB สูงกว่าเพดานจริง ~45 KB
(L = 196608 เงียบ ๆ fail) — opt-in จาก 40 KB (3) บั๊ก launch ของ batched prefill: `dkv_k_exact_f16` ยิง
gridDim.y = 1 แต่ kernel อ่าน `kv = blockIdx.y` — sink/tail เขียนให้ KV head 0 ตัวเดียว แก้เป็น
`<<<dim3(nkv, HK), KD>>>` (4) `dkv_dequant_history_f16` ยิง block size 4 แทน 256 — เขียนเพียง 28/256 ช่อง
ประวัติ FP16 ค้าง garbage → NaN → **generation เป็นศูนย์ทุก context** แก้ block = 256 (bisect evidence ใน
scratch log; smoke คง bit-identical ตลอด)

**E2E หลัง batched prefill (`--kv sfa16`, greedy, `--max-new 64`, CUDA Graph ยังปิด):**

| ctx | prefill | prefill tok/s | เทียบ int8 | decode tok/s | VRAM สูงสุด | exit |
|---|---:|---:|---|---:|---:|---|
| 24K | 13,462.4 ms | **1,782.7** | int8 21,425.4 ms / 1,120.2 tok/s → **เร็วกว่า 1.59×** | 58.43 | 8,257 MiB | 0 |
| 65K | 47,644.1 ms | **1,364.3** | int8 156.7 s → **เร็วกว่า 3.29×** | 46.78 | 8,786 MiB | 0 |
| 131K | 138,897.3 ms | **935.9** | int8 683.4 s → **เร็วกว่า 4.92×**; q4_0 → **เร็วกว่า 4.68×** | 34.66 | 9,807 MiB | 0 |

ที่ 131K decode ของ int8 คือ 38.71 tok/s **เมื่อเปิด CUDA Graph** — 34.66 tok/s ของ sfa16 ยัง launch-per-call
(Graph ปิด) ช่องว่างจึงเป็น launch overhead ไม่ใช่เวลา kernel VRAM ที่ 131K **น้อยกว่า int8 (~10,687 MiB)
ราว 880 MiB** smoke ยัง **bit-identical กับ int8** และ decode ได้ภาษาอังกฤษต่อเนื่องจริงทุกความยาว (ไม่มี NaN,
ไม่มี output เป็นศูนย์)

> **หมายเหตุความแฟร์ของตัวเลข prefill (`เร็วกว่า int8/q4_0 1.59×–4.92×`):** ในโค้ดต้นทางของ Strata-xeno
> `7a6400b01` (`src/prefill/dense_prefill.cpp:413-455`) ตัว `gemm_attn` (Tensor Core cuBLAS FP16 GEMM)
> เปิดให้เฉพาะ `--kv fp16` (และตอนนี้ `--kv sfa16` ผ่าน `sfa16_batch`) ส่วน `--kv int8` และ `--kv q4_0`
> ตกไปใช้ fallback `qsa_decode_attn_batch` ที่ไม่ใช่ Tensor Core GEMM ดังนั้นความเร็วที่นำ `1.59×–4.92×`
> จึงเป็นผลจริงเทียบกับ baseline ต้นทาง **แต่ยังไม่ใช่การเทียบ Tensor Core GEMM vs GEMM แบบเท่าเทียม**
> หากเทียบแบบแฟร์กับ `--kv fp16` (3,916.2 tok/s ที่ 24K; 2,428.3 tok/s ที่ 65K) `sfa16` ทำได้ **0.46× (24K)**
> และ **0.56× (65K)** (จ่ายต้นทุนค่า `K1` encode + `dkv_dequant_history_f16`) และหาก `int8`/`q4_0`
> เพิ่ม path dequant-to-FP16 GEMM แบบเดียวกันก็จะเร็วขึ้นมาแถว ~2,000–3,000 tok/s ที่ 24K เช่นกัน

**K4 split-K ก่อน/หลัง (dkv_stress Q1, same harness, sink 64 + tail 1024 exact, 8 layers รวมกัน):**
K4 4.564/1.289 @4K, 4.486/0.986 @16K, 4.202/1.181 @24K, 6.752/1.282 @65K, 7.210/1.633 @131K,
7.445/1.056 @196K, 6.911/1.053 @262K → **K4 ที่มี tail 1024 token: 4.2–7.5 → 1.0–1.6 ms (เร็วขึ้น 3.5–7.0×)**
รวมทั้ง step (8 layers) ตอนนี้คือ **2.16 ms @ 4K, 4.31 ms @ 24K, 7.91 ms @ 65K, 14.07 ms @ 131K
(331× เทียบ naive 4,658 ms), 17.55 ms @ 196K, 22.26 ms @ 262K** — ลดลง 22–39% ทุก L cross-check กับ engine
ตรงกัน: ที่ 24K decode ขยับ 49–54 → 58.4 tok/s สอดคล้องกับ K4 4.20 → 1.18 ms

## ส่วน 4 — การวิเคราะห์เชิงวิทยาศาสตร์: L-scaling (4K–262K), endurance, breakdown boundary และ scattered/diffuse attention (Workers 11 + 14)

**L-scaling และ memory (dkv_stress Q1, steady-state shifted query, drift δ=0.01/step):** ทั้ง 7 ความยาว
**4K ถึง 262K ลงการ์ด 12 GB ได้หมด** (peak device รวม fp32-KV ของ harness ≈ 4 GB; guard 11 GB ไม่เคย trigger)
K3 แบนราว **0.05–0.16 ms/tok** ทุก L — หลักการ zero-copy PCIe ยืนอยู่ ring hit 88–95% ส่วน K2 โตเชิงเส้น
(0.9 → 21.5 ms) คือเทอม O(L) shadow-scan ของ SFA16 ตารางจริง (ms/tok หลัง K4 split-K / ring hit % / VRAM
core / RAM pinned): 4K = 2.16 / 100.0 / 98 / 32; 16K = 3.85 / 94.6 / 178 / 128; 24K = 4.31 / 90.8 / 230 / 192;
65K = 7.91 / 87.8 / 494 / 512; 131K = 14.07 / 87.9 / 918 / 1,024; 196K = 17.55 / 90.9 / 1,342 / 1,536;
262K = 22.26 / 89.4 / 1,766 / 2,048

**Endurance และ rollback:** **200 drifting steps @ L=32,768 → p50 4.32 ms/tok** (เดิม 8.69 ก่อน K4 split-K),
**NaN/Inf = 0** ครบ 200×8 layer, ring hit ระยะพัก 90.7% **Multi-depth O(1) rollback** (encode 4096 แล้ว
rollback → decode ทุก depth, 8 layers): depth 2048/1024/512/128 ให้ **max abs diff 0.000e+00 และ stale ids 0**
ทุกค่า — ตรงกับ core สดทุก depth (sentinel −1 ranks ถูกใช้จริงใน depth ที่ n_units < sel)

**Breakdown boundary (SFA16 เทียบ exact FP32 attention; 1 layer; noise KV σ_K=2; เฉลี่ย 3 seeds):**
rel L2 = 0.038 @4K → **0.246 @16K (นี่คือหัวเข่า: ×6.5, ข้าม 10% ที่ 16K)** แล้วแพลโตจาก 0.305 @32K,
0.341 @65K ถึง 0.363 @131K (cos 0.894) การ sweep sel 16..128 ที่ 65K แบนใน noise ±0.03 —
**refine depth ไม่ใช่ bottleneck; error ด้าน weight/value ของ shadow 3-bit ต่อ token ทุกตัวคือค่าพื้น**

**Scattered/diffuse attention @ 65K (sel=128 units = 2,048 tokens = 3.1%; A = SFA16, B = sparse top-128
drop, C = shadow-only):** single-needle A cos **0.9999** (relL2 0.014 เทียบ shadow-only 0.222 → **ดีกว่า
15.8×**); multi-needle300 เกิน budget 128: A cos **0.975** เทียบ B **0.668**; flat-diffuse: A cos **0.971**
(relL2 0.235) เทียบ B **−0.024** (relL2 7.50, **พังสนิท**) — **sparse-drop ยุบตรงที่ attention แพร่
พอดี** ข้อสรุปต่อ design: **shadow 3-bit ต่อ token ทุกตัว คือตัวต่างของ SFA16 เทียบสาย Quest/H2O/SnapKV ที่
drop**; refine ช่วยบางเข็มมากที่สุด (0.222 → 0.014) และช่วย diffuse น้อยที่สุด (0.242 → 0.235)

## งานเร่งความเร็วถัดไป

1. ~~Batched prefill~~ — **เสร็จแล้ว** (ส่วน 3): prefill 65K/131K ย้ายจาก "timeout > 300 s" เป็น 47.6 s / 138.9 s
2. **CUDA Graph capture** — ปิดอยู่ทั้ง Phase 0; capture ตัด launch overhead ของ 8 launches ต่อ token
   ช่องว่าง decode ที่ 131K เทียบ int8 เปิด Graph (34.66 vs 38.71 tok/s) คือ overhead ตัวนี้เอง
3. **K2 roofline** — K2a ห่างโมเดล ~10×; ต้อง profile ด้วย ncu/nsys (ยังไม่ได้ทำใน Phase 0)
4. ~~วัด 65K/131K จนจบ~~ — **เสร็จแล้ว** (ส่วน 3); ตาราง sweep ไม่มีแถว timeout อีกแล้ว

**สิ่งที่ยังไม่ได้ทำ:** 65K/131K ใน session แรกไม่จบ (cap 300 s) — **ถูกส่วน 3 เขียนทับแล้ว**: เมื่อ batched
prefill ลงแล้ว sweep เต็มจบในวันเดียวบนการ์ดเดียวกัน; harness stress crash ครั้งเดียวด้วย WDDM "invalid
device context" (ตามที่ Worker 11 บันทึกว่า intermittent/benign, ล่มหลังพิมพ์แถว L=4096, run ที่สองผ่านจบ;
ไม่กระทบค่าที่ใช้), ยังไม่ commit อะไรเลย (ทุกอย่างอยู่ใน working tree), ไม่มี profiling, และ fp16 ที่ 131K
ไม่ได้ลอง (ประเมิน ~13.4 GB จะ OOM) — เป็นช่องว่างของ matrix ไม่ใช่ความล้มเหลว
