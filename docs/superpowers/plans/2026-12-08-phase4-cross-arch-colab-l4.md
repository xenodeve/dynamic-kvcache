# Phase 4 — Cross-Architecture Adapter Generalization & Colab L4 Multi-Family Benchmark — Plan

<!-- lang:en -->

**Date:** 2026-12-08
**Tracking issue:** [#168](https://github.com/xenodeve/dynamic-kvcache/issues/168)
**Status:** `LIVING`
**Branch:** `docs/phase4-cross-arch-l4-plan`
**Predecessors:** Phase 0/1/2/3 engine work (PRs #160, #162, #164, #165), `SFA16` held-out confirmation (#147), ADR 0003 (primary prototype engine = `llama.cpp`; [`../../adr/0003-primary-prototype-engine-llamacpp.md`](../../adr/0003-primary-prototype-engine-llamacpp.md)).

**Hardware target:** **Colab NVIDIA L4 (24 GB VRAM, `sm_89` Ada, ~53 GB System RAM)**, account **`colab-b`**
(balance **107.43 CU**; the four accounts `a/b/c/d` hold **238.64 CU** in total, about **115-130 L4 hours** at the
measured ~2.0 CU/hr). This plan follows [`../../agents/colab.md`](../../agents/colab.md) §1.1 (simulate first, one packed
session, stop the VM when the last stage ends) and §1.3 (what this PC can run is run here first). **Every kernel and adapter
change is built and verified on the local RTX 4070 SUPER (`sm_89`, 12 GB) at 0 CU before any VM opens.** Colab carries only
the live multi-model measurements the PC cannot run.

**Goal:** prove `SFA16` generalizes from one point in model space (`Qwen3.5-4B`, `D=256`, `GQA=4`, 8 full-attention layers)
to the four attention families that matter for adoption — larger GQA, `D=128`, no QK-Norm, SWA+Global hybrids, logit softcap,
and 32-40 full-attention layers — and measure both the accuracy and the 24 GB-VRAM value proposition on a Colab L4 in **one**
session.

**Architecture of the work:**
1. **Stage A (0 CU):** generalize `dkv_core/` and the `llama.cpp` adapter on the PC; pass `SELFTEST` and `STRESS` across all
   target geometries.
2. **Stage B (one L4 session):** the 3-model cross-architecture matrix, smallest model first.
3. **Stage C (same session, or Session 2):** multi-slot, multi-needle plus long-context PPL, the 32-40 layer PCIe roofline,
   and real-model rollback/fork.
4. **Stage D (dedicated L4 session):** 1M context scaling and the `SFA16` breaking-point curve against dense and sparse
   drop, across all three 1M regimes — a native-1M 7B (full attention), a native-1M sparse-attention + MoE `Qwen4-35B-A3B`,
   and a YaRN-extended 4B hybrid.
5. **Phase 4b (optional):** MoE and native-sparse/MXFP4 stretch models.

---

## 0. Scope and non-goals

**In scope**
- `head_dim ∈ {128, 256}` and GQA `G = n_q / n_kv ∈ {1..8}` in `dkv_core/`.
- Optional attention logit softcapping, `cap * tanhf(s / cap)`.
- Interception of **only** Global Full-Attention layers on SWA+Global hybrids; SWA layers stay on the native `llama.cpp` ring.
- Three-model matrix on one L4, plus the Stage C tests.
- Pre-registered pass gates and a hard CU stop rule.

**Out of scope for this plan**
- NVMe Tier 2 / 512K-1M+ overflow, 4-bit aligned format, and state restore (separate Phase 4 slices).
- MoE and native-sparse/MXFP4 are named only as Phase 4b stretch, not as a gate — with one pre-registered exception:
  the **single** `Qwen4-35B-A3B` native-sparse-attention + MoE probe in Stage D2 (one model, not a family matrix).
- Any pooling of results across cards or accounts. The 4070 SUPER and the L4 are different cards with different labels
  even though both are `sm_89` (`docs/agents/colab.md` §1.10, §1.13).

**Label discipline.** Every number carries its label: `model · GGUF quant · D / G · softcap · card · build`. The L4
results are `… · L4 24 GB sm_89 · <build>` and are never compared as if they were 4070 SUPER runs.

---

## 1. Hardware and compute-unit budget

| Item | Value | Source |
|---|---|---|
| Local card (Stage A) | RTX 4070 SUPER, `sm_89`, 12 GB | this PC |
| Colab card (Stage B/C) | NVIDIA L4, 24 GB, `sm_89`, ~53 GB system RAM | `docs/agents/colab.md` |
| Usable VRAM (L4, after ECC) | ~**22.49 GiB** (23,034 MiB `nvidia-smi` / 22.03 GiB `torch`) | `colab/README.md` |
| Account | `colab-b` (nobody else's results are read) | `docs/agents/colab.md` §1.13 |
| Balance | **107.43 CU** on `colab-b`; **238.64 CU** total across `a/b/c/d` (~115-130 L4 h) | developer, 2026-12-08 |
| L4 rate | ~**2.0 CU/hr** (estimate; the live rate is read from `colab usage` before the VM opens) | `docs/agents/colab.md` §1.9 |
| Session estimate | **~2.0-2.5 h** wall, **~4.5-5.0 CU**; **hard cap 7 CU** | this plan |

**Pre-session rule (colab.md §1.16).** Read the balance and tell the developer before opening the VM. Dry-run every stage
command on the PC. Open **one** VM, build once, reuse the binaries, pull results as each stage ends, and **stop the VM
immediately after the last stage** (colab.md §1.1). An idle VM burns units no test gets.

---

## 2. Stage A — Local PC prerequisite (0 CU, RTX 4070 SUPER `sm_89`)

Stage A is a hard prerequisite. No VM opens until every item below passes locally.

### A1. `dkv_core/`: template `head_dim ∈ {128, 256}`
- Make the head dimension a compile-time template parameter, keeping the Tensor-Core
  `mma.sync.aligned.m16n8k16` path optimal on both sizes.
- **16 MMAs on `D=128`** versus **32 MMAs on `D=256`** per unit; both are `sm_89`.
- The existing `D=256` `Qwen3.5-4B` path must stay byte-identical to Phases 1-3 when the template is instantiated at 256.

### A2. `dkv_core/`: generalize the GQA ratio `G = n_q / n_kv ∈ {1..8}`
- Support `G=2` (Gemma-3-12B), `G=4` (Llama-3.1-8B, Qwen3.5-4B), `G=5` (Qwen3-14B), and `G=8` (synthetic, and Qwen3-32B in
  its Phase 4b run).
- The MMA result has 8 columns. For `G` at most 4, **B columns 4..7 hold the ~fp22 rounding residual in a single MMA pass**.
- For `G` in 5..8 (e.g. Qwen3-14B `G=5`, synthetic `G=8`) **do not drop residual columns 4..7**; instead run **2 MMA
  sub-passes of up to 4 heads each**, each keeping its own residual in columns 4..7. On `D=128`, 2 sub-passes = **32 MMAs
  total** (the same MMA count as `D=256, G=4`) while preserving the full ~fp22 precision (**K4 rel below 2e-5**).
- `G=1` (MHA) is the degenerate case; `G=8` is the worst case for the packed pass.

### A3. `dkv_core/`: optional Logit Softcapping
- Add an opt-in `f_logit_softcap` path computing **`cap * tanhf(s / cap)`** on the attention scores, with `cap=0` (or
  unset) meaning the current exact path and **no added cost**.
- Keep the exact ordering: softcap is applied to the same raw score the dense path uses; the coarse-summary `+ ln(P)` term
  stays outside `tanh` where the design requires it (`docs/ERRATA.md` DKV-06).
- **Evidence note (carried into this plan).** `docs/ERRATA.md` DKV-06 records that **Gemma-3 has no attention softcap**; it
  replaced Gemma-2's soft-capping with QK-Norm (arXiv 2503.19786 §2). The softcap plumbing is still required (Gemma-2 and
  future softcap models), and it is exercised in Stage A by the synthetic `(D=256, G=2, softcap=50.0)` geometry. On the
  Gemma-3-12B run the adapter must pass whatever `f_logit_softcap` the model metadata actually reports (expected `0`), and
  the report states the value it read rather than assuming 50.0.

### A4. `llama.cpp` adapter: `dkv-adapter.cu` + `llama-graph.cpp`
- Remove the hardcoded guard `n_kv=4 / n_q=16 / D=256`.
- **Intercept only Global Full-Attention layers on SWA+Global hybrids.** SWA layers stay on native `llama.cpp` ring
  attention and must show **zero** DKV interceptions (counted, asserted in the report).
- Pass `f_logit_softcap` through to `dkv_core`; pass the real `n_kv`, `n_q`, and `head_dim` per layer.
- When `LLAMA_DKV_SFA16` is unset, the dense modes must be untouched: the Phase 3 regression smoke must remain
  **bit-identical** to dense f32-KV.

### A5. Local gate before Colab (all must pass)
| Geometry | `D` | `G` | `softcap` | Gate |
|---|---|---|---|---|
| Llama-3.1 / Qwen3.5 | 128 | 4 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |
| Qwen3-14B | 128 | 5 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |
| Qwen3-32B | 128 | 8 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |
| synthetic softcap | 256 | 2 | 50.0 | `SELFTEST: PASS`, `STRESS: PASS` |
| Gemma-style | 256 | 4 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |
| Qwen4 Sparse-Attn (MoE) | 256 | 8 | 0 | `SELFTEST: PASS`, `STRESS: PASS` (`n_kv=2`, `n_q=16`, 2-pass residual MMA at `D=256`) |
| Qwen2.5-7B-1M (D1) | 128 | 7 | 0 | `SELFTEST: PASS`, `STRESS: PASS` (`n_kv=4`, `n_q=28`, 2-pass residual MMA) |

Also required: the Qwen3.5-4B regression smoke is byte-identical to Phase 3, and the SWA-counter check is 0. If any row
fails, fix locally and re-run; **no Colab VM opens on a failed local gate.** The `(D=256, n_kv=2, n_q=16, G=8)` row is
the Stage D2 geometry: it exercises the worst-case packed pass (`G=8`) at `D=256` with only **2 KV heads**, so the
2-pass residual MMA (A2) must keep columns 4..7 precise when `n_kv=2` rather than the usual 4. The `(D=128, n_kv=4,
n_q=28, G=7)` row is the Stage D1 geometry (`Qwen2.5-7B-1M`): the 2-pass residual MMA must carry `G=7` at `D=128`
(32 MMAs in 2 sub-passes) to the same ~fp22 precision as the `G≤4` single pass.

### A6. Unlock above-262K / 1M context in `K2b` (`dkv_k_score_merge_select`)
- **The limit.** `sagg[]` (the per-unit shadow-mass accumulator) lives in **dynamic shared memory** as `n_units * 4`
  bytes: **64 KB at 262K** (`n_units = 16,384`), **128 KB at 512K** (`32,768`), and **256 KB at 1M** (`65,536`). Anything
  above 262K therefore **overflows `sm_89`'s 100 KB max smem/SM** (the current kernel already runs at 47.4 KB with
  2 blocks/SM, so 128 KB cannot even be requested).
- **Fix.** Pre-allocate a **global-memory `sagg_dev` workspace** (`n_units_max * 4` bytes = 256 KB/head, ~1 MB/layer at
  `n_units_max = 65,536`) in `dkv_init`, and have `K2b` read/accumulate `sagg` from that workspace whenever
  `n_units > 16,384`, keeping the fast in-smem path up to 262K (`n_units ≤ 16,384`). The global path must be
  bit-identical to the smem path at 262K where both fit.
- **Local verification (0 CU).** On the RTX 4070 SUPER, run the synthetic `K2b` selection/merge at `L = 524,288` and
  `L = 1,048,576` (and cross-check `L = 262,144` old-smem vs new-global equality), confirming `SELFTEST`/`STRESS` PASS
  **before opening any Colab VM**. Stage D is meaningless while `K2b` cannot select above 262K.

### A7. Pre-session engine check — `qwen4_moe` GGUF support (0 CU)
- **The check.** Before opening the Stage D L4 session, verify locally whether our `llama.cpp` fork
  (`agentionai/llama.cpp` @ `dc255f2`, `feat/dkv-sfa16`) loads the **`qwen4_moe`** GGUF architecture that
  `Qwen4-35B-A3B` (D2) exports. D2 needs native `qwen4_moe` support (Qwen Sparse Attention + MoE), not an adapter shim.
- **If unsupported:** **pull/rebase upstream `llama.cpp` `qwen4_moe` support BEFORE opening the Stage D L4 session**,
  then re-apply/re-verify the `dc255f2` SFA16 adapter on top and re-run the A5 gate. The D2 weights are a ~25-28 GiB
  download that cannot be fetched twice inside the capped session, so a missing architecture would waste the whole D2 row.
- This is a **0-CU local metadata/loader check**; it does not require a GPU, only `llama.cpp`'s `--model` load path
  (or the GGUF architecture string) on the PC.

### A8. KV-ECC Error-Protection Runtime Hooks (`S1`, `S2`, `Guard/Halo`, Burst `sel=128..512`) — ZERO format change, ZERO extra VRAM
- **No new allocation.** `ring_units = 512` is already allocated in VRAM, so a dynamic refine burst up to `sel = 512`
  reuses the existing ring buffer and the `K3` / `K4` kernels unchanged; the store keeps the same write-once nested
  `+4-bit` refine format, so the hooks add **zero format change and zero extra VRAM**.
- **`dkv_core` hooks.** `K2b` outputs a per-head shadow-mass leak **`wsh = 1 - sum(top_sel) / total_mass`**, and
  supports a per-step **`sel_active ∈ [128, 512]`** plus an optional top-peak **Boundary Halo `u ± 1`** for the guard arm.
- **Boundary Halo dedup + edge bounds (in `K2b`).** `K2b` deduplicates the halo neighbours (`u - 1`, `u + 1`) against the
  already-selected Top-128 units via a **shared-memory bitmask**, and guards the sink/tail bounds
  (`sink_units <= u < n_units`) so no `unit_id` is entered twice into `K4a` — a duplicate would double-weight its softmax
  mass.
- **CUDA Graph-safe device-side burst plumbing.** `K2b` writes per-head `sel_active` **directly into `dkv_dev_meta` on the
  GPU** (**0 D2H sync**), so CUDA Graph stays **default-ON**. `selected_ids` and `ring_slots` buffers are sized for
  **`512`** (not `128`). `K3` and `K4a` launch with **fixed grid dims** (`K4_SPLITS = 32` fixed) and read `sel_active`
  from `dkv_dev_meta`, so each split loops `ranks_per_split = sel_active / K4_SPLITS` (**4, 8, or 16**) and early-exits
  when `idx >= sel_active`.
- **`llama.cpp` adapter env flags.** `LLAMA_DKV_ECC_S1=tau` (shadow-mass leak trigger), `LLAMA_DKV_ECC_S2=delta`
  (output-confidence trigger), `LLAMA_DKV_ECC_HALO=1` (proactive boundary halo), `LLAMA_DKV_ECC_BURST=256|512`
  (burst ceiling). All flags default OFF; unset means the exact Phase 1-3 path.
- **In-process config API.** `dkv_set_ecc_config(...)` switches the same hooks in-process alongside the
  `LLAMA_DKV_ECC_*` env flags, so a caller can flip arms with no rebuild and no new process (the Stage D single-prefill
  ladder relies on this).
- **One binary, all arms.** A single compiled binary runs **all 5 ablation arms without rebuilding**, selected at run
  time by the flags or `dkv_set_ecc_config(...)`.
- **Zero-alias ring at full burst (mandatory local test).** Force `LLAMA_DKV_ECC_BURST=512` at a **100% trigger rate** and
  assert **0 intra-head ring-slot aliases** in `K3`, proving the ring-slot allocator never collides when
  `sel_active == ring_units (512)`.
- **Local verification (0 CU).** On the RTX 4070 SUPER, verify the `S1`, `S2`, `Halo`, and `Full` hooks locally with the
  flags unset **bit-identical** to the Phase 1-3 path, then each flag isolated and combined, plus the zero-alias-at-512
  test above, before any VM opens.

---

## 3. Stage B — 3-model cross-architecture matrix (ONE Colab L4 24 GB session, ~4-6 CU)

**Execution order = smallest first, so a later failure costs nothing already measured:** Llama-3.1-8B → Qwen3-14B →
Gemma-3-12B. Build the `sm_89` binary once and reuse it. Total download is **~21 GiB** for the three `Q4_K_M` files,
pulled with `HF_HUB_ENABLE_HF_TRANSFER=1` (hf_transfer) so the download does not eat the session.

**Verified hardware fact — why B4 is dropped.** The Colab L4 24 GB card has only **~22.49 GiB usable VRAM after ECC**
(23,034 MiB `nvidia-smi` / 22.03 GiB `torch`; `colab/README.md`). Qwen3-32B `Q4_K_M` (~19.8 GiB) + `SFA16` @ 65K
(~3.4 GiB) + prefill/compute scratch (~0.7 GiB) = **~23.9 GiB**, which **OOMs**. B4 is therefore **not** in Stage B;
Qwen3-32B moves to Phase 4b (C5) as optional stretch — either `IQ4_XS` on the L4 or `Q4_K_M` on an A100/48 GB. Stage B is
now a crisp, **zero-OOM-risk 3-model cross-architecture matrix**.

| # | Model | GGUF `Q4_K_M` | Layers | `D` | `n_kv` | `n_q` | `G` | Norms / layout | Why it is in the matrix |
|---|---|---|---|---|---|---|---|---|---|
| B1 | **Qwen3-14B** | ~9.0 GiB | 40 Full-Attn | 128 | 8 | 40 | 5 | QK-Norm | `5x` heavier KV than Qwen3.5-4B; `f16` KV OOMs at 131K while `SFA16` (~14 GiB model+KV) fits |
| B2 | **Llama-3.1-8B-Instruct** | ~4.9 GiB | 32 Full-Attn | 128 | 8 | 32 | 4 | **no QK-Norm** | classic massive-outlier family: tests KVarN rotation **without** QK-Norm; fits up to 262K |
| B3 | **Gemma-3-12B-IT** | ~7.3 GiB | 40 SWA (1024) + 8 Global | 256 | 8 | 16 | 2 | QK-Norm (no attention softcap, `docs/ERRATA.md` DKV-06; softcap plumbing per A3) | **Sparse/SWA-trained vs Full-Attention**: measures whether SWA models concentrate attention differently (`wsh`, ring-hit rate, recall, PPL) |

### Per-model measurements (pre-registered, same session)
1. VRAM peak and KV breakdown at 4K / 16K / 32K / 65K, and at 131K where the model fits.
2. Decode tok/s and prefill tok/s for `SFA16` vs dense `f16` / `q8_0` / `q4_0` at the same context.
3. Byte-identical smoke: `Graph ON == Graph OFF == dense f32-KV`.
4. Single needle at ≥50% depth, plus one multi-needle set (see C2).
5. Long-context PPL for the four KV modes, capped to a fixed **4,096-token evaluation window per depth** (65K / 131K) so
   PPL does not blow the time budget.
6. Long-context needle/PPL at the **longest context that fits all four modes**, then at the longest context that fits
   `SFA16` (the OOM-where-dense-OOMs row).

### B3's comparison (the scientific core)
Gemma-3-12B is the only matrix model trained with mixed SWA+Global attention. The run compares:
- `wsh` (attention-mass concentration) on Global layers, Global-layer ring-hit rate, and recall on the same probes used
  for the Full-Attention models;
- long-context PPL and multi-needle recall under `SFA16` vs dense `q4_0` / `f16`;
- the report answers directly: **do SWA-trained models show different attention concentration under `SFA16` than
  Full-Attention models?** If yes, the adapter's per-architecture defaults must reflect it; if no, the same defaults carry.

---

## 4. Stage C — additional high-value tests (same L4 session, or a dedicated Session 2 on `colab-b`)

### C1. Multi-slot concurrency (`-np 4..8`) on the 24 GB L4
Measure how many concurrent long-context slots fit and sustain decode on the L4, and prove the claim that `SFA16` serves
**2x-4x more concurrent long-context slots per GPU** than dense KV. This is the MIP capacity argument, not a single-slot
speed claim. Record per-slot tok/s, total tok/s, VRAM, and where the server refuses to start (that refusal is a finding).

### C2. Multi-needle (4-8 simultaneous needles) + long-context PPL
Compare `f16 / q8_0 / q4_0 / SFA16` across:
- Sparse/SWA: **Gemma-3-12B**;
- Full-Attention: **Qwen3-14B** and **Llama-3.1-8B**.
Use 4-8 needles placed at distinct depths; report per-needle recall, the count of needles lost that dense `q4_0` keeps, and
PPL at identical context and prompt.

### C3. 32-40 layer PCIe zero-copy gather roofline
Measure K3 miss latency at **40 full-attention layers (Qwen3-14B, 5x Qwen3.5-4B)**, **32 full-attention layers
(Llama-3.1-8B, 4x Qwen3.5-4B)**, with **Gemma-3-12B (8 Global layers, 40 SWA layers untouched) as the 8-layer control** —
it is **not** "40 layers on Gemma-3". Record MB/tok and ms/tok attributable to the zero-copy gather. **Decision output:**
whether CPU Partial Attention fallback is needed on 32-40 layer models, or whether PCIe still has headroom.

### C4. Real-model multi-turn `O(1)` rollback / fork consistency
On a real model, run **append → rollback → fork** across turn boundaries and verify:
- **0 stale summary/posting IDs** after rollback;
- exact parity of the forked continuation against the dense reference (max abs diff target `0.000e+00` as in Phase 3);
- no recurrent-state drift on the hybrid models.

### C5. Phase 4b optional stretch (not a gate)
- **Qwen3-32B:** `IQ4_XS` on the L4 or `Q4_K_M` on an A100/48 GB — the L4's ~22.49 GiB usable VRAM after ECC cannot hold
  `Q4_K_M` (~19.8 GiB) + `SFA16` @ 65K (~3.4 GiB) + scratch (~0.7 GiB) = ~23.9 GiB, so it lives here, not in Stage B.
- **MoE:** `Qwen3-30B-A3B` — VRAM pressure for hot experts, does `SFA16` leave room for expert routing on 24 GB?
- **Native-sparse / MXFP4:** `GPT-OSS-20B` and `Mistral-Small-24B` — does the adapter's rotation and precision logic hold
  on a native-sparse or MXFP4 checkpoint?

---

## 5. Stage D — 1M Context Scaling & Breaking-Point Curve (dedicated Colab L4 session on `colab-b`, ~4-6 CU)

**North-Star research goal.** Find the **true upper limit / breaking point `L_break`** of `SFA16` (fixed `sel=128` =
2,048 refined tokens = 0.20% at 1M) versus Dense (`f16` / `q8_0` / `q4_0`) and Sparse Drop (eviction without the 3-bit
shadow), and export plottable CSV/JSON curves across **`L ∈ {16K, 32K, 65K, 131K, 262K, 512K, 768K, 1M (1,048,576)}`**.
Stage D runs only after Stage A A6 (the A7 `qwen4_moe` engine check, and the A8 KV-ECC hooks) passes locally and is a
**separate VM session** from Stage B/C.

**Three 1M test models** — all fit inside the L4's ~22.49 GiB usable VRAM + ~53 GiB system RAM; together they compare
all three 1M regimes (native full-attention, native sparse-attention + MoE, and YaRN-extended hybrid).

### D1 — Native 1M full attention (`Qwen2.5-7B-Instruct-1M`, `Q4_K_M` ~4.7 GiB)
- 28 full-attention layers, `D=128`, `n_kv=4`, `n_q=28`, `G=7`; native 1M via dual-chunk/YaRN.
- At `L=1,048,576`: `f16` KV = **56 GiB** (**OOMs past ~262K**), `q8_0` = **29.8 GiB** (**OOMs past ~512K**),
  **`q4_0` = 15.75 GiB + 4.7 GiB weights = 20.45 GiB (fits)**, **`SFA16` = 11.38 GiB VRAM + ~14 GiB pinned RAM + 4.7 GiB
  weights ≈ 16.7 GiB VRAM (5.8 GiB headroom)**.
- Gives the baseline Native-1M dense full-attention curve: `SFA16` vs `q4_0` vs Sparse Drop all the way to 1M, plus
  `f16` / `q8_0` up to their OOM walls.

### D2 — Native 1M sparse attention + hybrid MoE (`Qwen4-35B-A3B`, `Q3_K_M` / `IQ4_XS`)
- 40 layers = **10 × (3 Gated DeltaNet + 1 Qwen Sparse Attention)**; `D=256`, `n_kv=2`, `n_q=16`, `G=8`; **native
  1,048,576** context (no YaRN extrapolation).
- Weights: the MoE is ~**15-17 GiB** in VRAM (`Q3_K_M` / `IQ4_XS`), plus a **20B N-gram lookup table ~10 GiB** offloaded
  to the Colab L4's ~53 GB **System RAM** (not VRAM). GGUF download is ~**25-28 GiB**.
- At `L=1,048,576`: `dense f16` = **20.0 GiB** (**OOM!**), `dense q8_0` = **10.6 GiB** (**OOM with the weights!**),
  `dense q4_0` = **5.6 GiB**, **`SFA16` = ONLY 4.06 GiB VRAM (+ 5.0 GiB pinned RAM)** — total VRAM ~**19.5-21 GiB**,
  inside the L4's ~22.49 GiB usable.
- Directly answers: **does a true Native 1M Sparse-Attention model (`Qwen Sparse Attention`) behave differently under
  `SFA16` than a Native 1M Full-Attention model (`Qwen2.5-7B-1M`)?**

### D3 — YaRN-extended 262K→1M hybrid (`Qwen3.5-4B`, `Q4_K_M` ~2.8 GiB)
- 8 full-attention + 24 GDN layers, `D=256`, `n_kv=4`, `n_q=16`, `G=4`; YaRN 4x scaling to 1M.
- At `L=1,048,576`: `q8_0` (~19.8 GiB), `q4_0` (~11.8 GiB), and **`SFA16` (~9.6 GiB VRAM + ~8 GiB RAM)** all fit on the
  L4.
- Directly isolates **YaRN positional extrapolation decay** (past the native 262K) from **KV-cache compression decay**
  (`SFA16` vs `q4_0` vs `q8_0` vs Sparse Drop).

### KV-ECC Error-Protection Ablation Ladder (`#133`) — 5 DKV arms per 1M model, over `16K..1M`
Alongside the four external baselines (`dense f16`, `dense q8_0`, `dense q4_0`, `Sparse Drop`), **every 1M model
(`D1`, `D2`, `D3`) runs 5 DKV arms across `16K..1M`** — isolating each mechanism first, then combining all of them:

**Execution protocol — single prefill, in-process switching.** All 5 DKV arms (plus the `Sparse Drop` baseline) share the
**same KV store**: prefill `0 → 16K → … → 1M` **ONCE per model**, keeping every length station live. At each station,
evaluate every arm in-process via `dkv_set_ecc_config(...)` followed by an **`O(1)` `dkv_rollback`** to the station's
prompt boundary. This cuts the 5-arm overhead from **5× full 1M prefills (~3-5 h, which would blow the 7 CU cap)** to
**~2-3 minutes per model**.

1. **`SFA16` (Base):** fixed `sel=128`, no ECC triggers.
2. **`SFA16 + S1` (shadow-mass-leak trigger only):** inline burst (`sel: 128 → 256/512`) when the per-head shadow-mass
   leak `wsh` exceeds the threshold `tau`.
3. **`SFA16 + S2` (output-confidence trigger only):** next-step (`t+1`) burst when the logit margin `p1 - p2` falls
   below `delta` — no DeltaNet state rollback needed, per `#133`.
4. **`SFA16 + Guard` (proactive Boundary Halo `u ± 1` / length-aware floor only):** prevents split-boundary needle
   misses across 16-token unit edges.
5. **`SFA16 + Full KV-ECC` (`S1 + S2 + Guard` all combined):** every mechanism active simultaneously.

Record per-arm columns in `curves-1m.csv` + `curves-1m.json`: `L_break`, single-/multi-needle recall, fixed-window PPL,
`wsh`, `trigger_rate_%`, extra `K3` PCIe I/O `%`, and average decode `tok/s` delta versus Base `SFA16`.

**Out of scope for this ladder (`#133`).** **Patrol Scrubbing** and **Auto I-Frame** stay out of scope: the write-once
nested `+4-bit` refine store has zero drift and all tokens stay in the 3-bit shadow, so neither is needed to isolate
`S1` / `S2` / `Guard`. Gate **G11** (§6) scores attribution and efficiency.

### Five plottable curves recorded vs `L` (16K through 1M) → `curves-1m.csv` + `curves-1m.json`
1. **Quality / decay vs `L`:** single-needle + multi-needle (4-8 needles) + fixed-window PPL (**4,096 eval tokens**) for
   `f16`, `q8_0`, `q4_0`, Sparse Drop, and `SFA16` — pinpoints the exact `L_break`.
2. **Shadow-mass leak `wsh(L)` and ring-hit % vs `L`:** tests whether fixed `sel=128` saturates at `512K-1M`, with the
   optional `sel=256` ablation at 1M if `wsh` climbs.
3. **Decode latency `ms/tok` and prefill `tok/s` vs `L`:** the exact scaling slope of `SFA16` vs `f16` / `q8_0` / `q4_0`
   up to 1M.
4. **Peak VRAM `MiB` vs `L`:** marks the exact OOM walls of `f16` and `q8_0` against `q4_0` and `SFA16`.
5. **Three 1M regimes delta:** Native 1M full-attention (`Qwen2.5-7B-1M`) vs Native 1M sparse-attention + MoE
   (`Qwen4-35B-A3B`) vs YaRN 262K→1M (`Qwen3.5-4B`) — isolates KV-compression decay, native-sparse-attention behaviour,
   and positional-extrapolation decay from each other.

**Why a dedicated session.** Stage D must not share a VM with Stage B/C: three 1M models (the 35B-A3B MoE the heaviest,
~25-28 GiB download + ~10 GiB RAM lookup table) over eight context lengths need long prefill and PPL time that would blow
the Stage B session's 7 CU cap. It runs on `colab-b` after A6 and A7 pass and Stage B/C are pulled, using ~4-5 CU of the
remaining balance with its own 7 CU / 3.5 h hard cap. **Allowed split:** if L4 disk or time gets tight because of the
~25-28 GiB `Qwen4-35B-A3B` download, run **D2 in its own clean L4 session** (pull D1 and D3 first, stop the VM, then
start a fresh one for D2).

---

## 6. Pre-registered pass gates

These are fixed before the run. The report states pass/fail per gate, per model, with its label.

| # | Gate | Pass condition |
|---|---|---|
| G1 | Graph parity (fail-closed) | `SFA16 graph ON == graph OFF`, byte-identical (SHA-256) per model — CUDA-graph capture must not change the numerics |
| G1b | Short-context numerical delta (recorded) | dense `f32` and dense `f16` vs SFA16 on the smoke prompt: SHA and first-divergence recorded per model; **never fail-closed** — quality is carried by G5a/G5b/G7 and the G2/G3 needles |
| G2 | Single-needle recall | **100%** at ≥50% depth on every model/context that fits |
| G3 | Multi-needle recall | No needle lost that dense `q4_0` keeps; per-needle recall reported |
| G4 | VRAM | `SFA16` peak **< dense `q4_0`** at the same context (and always `< f16`) |
| G5a | Decode speed vs dense `f16` | `SFA16` tok/s ≥ dense `f16` at the longest context where dense `f16` fits (e.g. 65K on Qwen3-14B, 131K on Llama-3.1-8B / Gemma-3-12B) |
| G5b | Decode speed vs dense `q4_0` | `SFA16` tok/s ≥ dense `q4_0` at 131K+ (the longest context where dense `q4_0` fits, e.g. 131K on Qwen3-14B, 131K-262K on Llama-3.1-8B / Gemma-3-12B) |
| G6 | Zero OOM where dense OOMs | Completes at the context where `f16` and `q4_0` OOM (e.g. Qwen3-14B `f16` @131K) |
| G7 | Long-context PPL | `ΔPPL(SFA16 − f16) ≤ ΔPPL(q4_0 − f16)` **and** `PPL(SFA16) ≤ PPL(q4_0)` at each context |
| G8 | Rollback / fork | max abs diff `0.000e+00`; **0 stale IDs** |
| G9 | SWA isolation | 0 SWA-layer interceptions on Gemma-3; dense modes untouched when `LLAMA_DKV_SFA16` is unset |
| G10 | 1M curve completeness | `curves-1m.csv` + `curves-1m.json` exported for **all eight context lengths 16K..1M** on all three — D1, D2, and D3 — the exact `L_break` (or "no degradation up to 1M") reported honestly, and the `K2b` global-fallback verified |
| G11 | KV-ECC attribution & efficiency (`#133`) | Each mechanism's isolated delta vs Base `SFA16` (and the combined `Full KV-ECC` delta) reported on `L_break` / PPL / multi-needle, with extra refine I/O **≤ 15%** on normal steps and **zero regression when the ECC flags are OFF** |

A gate that fails is reported as failed, with the model and context. No gate is moved after seeing data. If any of G1, G8,
or G9 fails, the run stops and the result goes back to Stage A — the later models are not measured on a broken adapter.

**Amendment 2026-12-09 — G1 (state before any result is judged by it).** The G1 row above replaces the
pre-registered `Graph ON == Graph OFF == dense f32-KV` byte-identity condition. That condition was
**impossible** on any build whose prefill takes the DKV path: on `e42685d`/`124f8cb` the gate compared dense
against dense because the DKV prefill hook never ran (`ERRATA DKV-19`), and `afbd83d` fixes the hook so dense
and SFA16 genuinely differ — but not because of the cache type: `p4b2r2` (suite rev 3) measured the L4 dense
f32 arm and the L4 dense f16 arm at the **same** SHA, both different from SFA16, while the same build and model
on the RTX 5060 Ti give one SHA for all four arms. The dense attention path's own numerics are machine-dependent,
so "dense == SFA16 byte-identical" is not a property the engine can have across machines. Making it a pass
condition would therefore either stop every valid run or invite re-labeling; splitting it is the only honest
option. **Nothing is re-judged:** no measured row changes verdict, no failing gate becomes passing, and `G1b`
is reported as a number, not a verdict (`ERRATA DKV-21`, suite rev 3). The claim the amendment drops — "SFA16
reproduces dense at short context" — is withdrawn, not replaced by a weaker pass; quality evidence at the
measured lengths stays where it was registered (G5a/G5b for memory and speed, G7 for PPL, G2/G3 for needles).

---

## 7. CU budget and stop rules

| Stage | Estimated wall | Estimated CU |
|---|---|---|
| VM start + `sm_89` build + model downloads (~21 GiB, hf_transfer) | ~0.4 h | ~0.8 CU |
| B1 Llama-3.1-8B | ~0.3 h | ~0.6 CU |
| B2 Qwen3-14B | ~0.4 h | ~0.8 CU |
| B3 Gemma-3-12B | ~0.4 h | ~0.8 CU |
| C1-C4 (same session, else Session 2) | ~0.6-1.0 h | ~1.2-2.0 CU |
| **Total (Stages A-C)** | **~2.0-2.5 h** | **~4.5-5.0 CU** |
| **Stage D — 1M curve (separate VM session on `colab-b`; D1/D2/D3, D2 may split into its own clean session)** | **~1.5-2.5 h** | **~4-6 CU** |

- **Downloads:** enable `HF_HUB_ENABLE_HF_TRANSFER=1`; the three `Q4_K_M` files are ~21 GiB (down from ~41 GiB with B4)
  and must finish inside the row estimate. Stage D adds the ~25-28 GiB `Qwen4-35B-A3B` GGUF; **if L4 disk or time gets
  tight, run D2 in its own clean L4 session** (pull D1/D3 first, stop the VM, then a fresh VM for D2).
- **PPL budget:** cap each long-context PPL evaluation to a fixed **4,096-token window per depth** (65K / 131K) so PPL
  cannot expand past its row estimate.
- **Session split (allowed):** if Stage B exceeds **120 minutes**, stop cleanly after Stage B — pull every report/log and
  stop the VM — then run Stage C (C1-C4) in a **dedicated Session 2** on `colab-b` (107.43 CU available) rather than
  rushing into the hard stop.

- **Hard cap: 7 CU or 3.5 h**, whichever comes first. The driver's own deadline is
  `min(max_minutes, max_cu / live_rate)` less a margin (colab.md §1.6). Stage D is a separate VM session with **its own
  7 CU / 3.5 h cap**; it never shares a VM or a cap with Stage B/C.
- **Hard stop rule:** stop the VM **immediately** after the last stage, pull every report/log first, and record the final
  balance. An idle VM burns units no test gets.
- Only **107.43 CU** on `colab-b` is available to this plan; the other accounts are not touched. If a stage would exceed
  the cap, cut at the last completed stage and report what was measured.
- The rate is read from `colab usage` while the VM is active, not assumed at 2.0 CU/hr; the report records the measured
  rate and the actual units.

---

## 8. Deliverables

1. **Report** at `docs/reports/2026-12-08-phase4-cross-arch-colab-l4.md` (written after the run; the path is named here,
   not linked, because it does not exist yet). Parts: header/labels, Stage A gate table, per-model tables, Stage C,
   Stage D curves (`curves-1m.csv`/`.json`), pass/fail per gate, CU actuals, honest limits.
2. **Ledger:** the Phase 4 row in [`docs/OPEN-WORK-LEDGER.md`](../../OPEN-WORK-LEDGER.md) moves from 🟢 plan to measured.
3. **Synced docs** after measurement: `README.md`, `CONTEXT.md`, `PRODUCT.md`, `docs/benchmarks.md`, and
   `docs/dynamic-precision-attention.md`, in the same PR as the report.
4. **Raw artifacts:** per-model `llama-bench` logs, needle/PPL JSON, VRAM logs, the PCIe roofline CSV, and the Stage D
   `curves-1m.csv` + `curves-1m.json` for all three 1M regimes (D1/D2/D3), pulled before the VM stops.

---

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| L4 24 GB usable VRAM (~22.49 GiB after ECC) cannot fit a matrix model + KV at the target context | smallest-first order; earlier results stand; each Stage-B model is checked against ~22.49 GiB usable; Qwen3-32B dropped to Phase 4b |
| Stage B runs past 120 min and eats the Stage C budget | session-split rule in §7: stop after Stage B and run Stage C in a dedicated Session 2 |
| L4 decode is bandwidth-bound and slower than the 4070 SUPER | Different card label, never pooled; the claim is VRAM fit and per-card parity, not the 4070 SUPER's tok/s |
| Gemma-3 SWA interception touches a local layer | G9 counter + smoke; SWA layers remain on native ring |
| Logit-softcap assumption is wrong for Gemma-3 | A3 evidence note; report the metadata value actually read (expected 0) |
| A dense mode regresses when the adapter is active | G9 byte-identical dense-mode smoke when `LLAMA_DKV_SFA16` is unset |
| CU overrun | 7 CU / 3.5 h hard cap, live rate, stop at last completed stage |
| Adapter works on synthetic geometry but not a real model | Stage A gate uses the real GGUF paths where possible, and Stage B starts with the smallest real model |
| `K2b` `sagg[]` overflows `sm_89` smem above 262K, so no 1M run is possible | A6 global-memory `sagg_dev` fallback, verified locally at 512K and 1M before any VM opens |
| 1M prefill/PPL blows the Stage D time budget | dedicated session and its own 7 CU / 3.5 h cap; fixed 4,096-token PPL window; stop at the last completed context length |
| The ~25-28 GiB `Qwen4-35B-A3B` download exhausts L4 disk/time | D2 may run in its own clean L4 session (D1/D3 first, stop the VM, fresh VM for D2); A7 checks `qwen4_moe` support locally before any download |
| Our `llama.cpp` fork cannot load the `qwen4_moe` GGUF architecture | A7 pre-session check; pull/rebase upstream `qwen4_moe` support and re-verify the SFA16 adapter before opening Stage D |

---

## 10. Definition of done

- Stage A: all seven geometries pass `SELFTEST` + `STRESS` locally at 0 CU, plus the byte-identical regression, the
  0-SWA-interception check, the A6 `K2b` 512K/1M global-fallback, the A7 `qwen4_moe` engine support, and the A8 KV-ECC
  hooks (one binary, all arms, bit-identical when the flags are unset, CUDA Graph-safe burst, zero-alias at `sel=512`,
  halo dedup, `dkv_set_ecc_config(...)`), all verified locally.
- Stage B: the three-model matrix runs in **one** L4 session, results pulled, VM stopped, gates G1-G9 reported per model.
- Stage C: C1-C4 measured or explicitly deferred with a reason; C5 named as Phase 4b.
- Stage D: `K2b` above-262K fallback verified locally; a dedicated L4 session exports `curves-1m.csv` + `curves-1m.json`
  for all eight context lengths on D1, D2, and D3, with the exact `L_break` or an honest "no degradation up to 1M", and
  G10/G11 reported; the 5 DKV arms are measured by single-prefill + in-process switching (§5), not 5× full prefills.
- Report, ledger, and synced docs merged with labels and CU actuals.
- The final balance on `colab-b` is recorded, and no VM is left running.

---

# แผน Phase 4 — ขยาย Adapter ข้ามสถาปัตยกรรม & Benchmark หลายตระกูลบน Colab L4

<!-- lang:th -->

**วันที่:** 2026-12-08
**Tracking issue:** [#168](https://github.com/xenodeve/dynamic-kvcache/issues/168)
**สถานะ:** `LIVING`
**branch:** `docs/phase4-cross-arch-l4-plan`
**งานก่อนหน้า:** engine Phase 0/1/2/3 (PR #160, #162, #164, #165), การยืนยัน `SFA16` บนชุด held-out (#147), ADR 0003
(engine หลักสำหรับ prototype = `llama.cpp`; [`../../adr/0003-primary-prototype-engine-llamacpp.md`](../../adr/0003-primary-prototype-engine-llamacpp.md))

**ฮาร์ดแวร์เป้าหมาย:** **Colab NVIDIA L4 (24 GB VRAM, `sm_89` Ada, System RAM ~53 GB)** บัญชี **`colab-b`**
(ยอดคงเหลือ **107.43 CU**; ทั้งสี่บัญชี `a/b/c/d` รวม **238.64 CU** ประมาณ **115-130 ชั่วโมง L4** ที่อัตราวัดได้ ~2.0 CU/ชม.)
แผนนี้ทำตาม [`../../agents/colab.md`](../../agents/colab.md) §1.1 (จำลองก่อน, ใช้ session เดียวแบบอัดแน่น, หยุด VM เมื่อสเตจ
สุดท้ายจบ) และ §1.3 (งานที่เครื่องนี้ทำได้ ให้ทำที่นี่ก่อน) **การแก้ kernel และ adapter ทุกจุดต้อง build และ verify บน
RTX 4070 SUPER (`sm_89`, 12 GB) ในเครื่องก่อน ที่ 0 CU** Colab รับเฉพาะการวัดหลายโมเดลแบบ live ที่เครื่องนี้ทำไม่ได้

**เป้าหมาย:** พิสูจน์ว่า `SFA16` ขยายจากจุดเดียวใน model space (`Qwen3.5-4B`, `D=256`, `GQA=4`, 8 ชั้น full-attention)
ไปยังสี่ตระกูล attention ที่สำคัญต่อการนำไปใช้ — GQA ใหญ่ขึ้น, `D=128`, ไม่มี QK-Norm, hybrid SWA+Global, logit softcap
และ 32-40 ชั้น full-attention — พร้อมวัดทั้งความแม่นยำและคุณค่าของ VRAM 24 GB บน Colab L4 ใน **session เดียว**

**โครงสร้างงาน:**
1. **Stage A (0 CU):** ขยาย `dkv_core/` และ adapter ของ `llama.cpp` บนเครื่อง PC; ผ่าน `SELFTEST` และ `STRESS` ทุก geometry
2. **Stage B (L4 session เดียว):** ชุดทดสอบ 3 โมเดลข้ามสถาปัตยกรรม โดยเริ่มจากโมเดลเล็กสุด
3. **Stage C (session เดียวกัน หรือ Session 2):** multi-slot, multi-needle + long-context PPL, PCIe roofline 32-40 ชั้น
   และ rollback/fork บนโมเดลจริง
4. **Stage D (L4 session แยก):** การขยาย context 1M และเส้นโค้ง breaking point ของ `SFA16` เทียบ dense และ sparse drop
   ครอบคลุมทั้งสามระบอบ 1M — 7B native-1M (full attention), `Qwen4-35B-A3B` native-1M sparse-attention + MoE และ
   4B hybrid ที่ขยายด้วย YaRN
5. **Phase 4b (ทางเลือก):** โมเดล MoE และ native-sparse/MXFP4 แบบ stretch

---

## 0. ขอบเขต และสิ่งที่ไม่ทำ

**อยู่ในขอบเขต**
- `head_dim ∈ {128, 256}` และ GQA `G = n_q / n_kv ∈ {1..8}` ใน `dkv_core/`
- Logit softcapping แบบเลือกเปิดได้ `cap * tanhf(s / cap)`
- ดักเฉพาะชั้น Global Full-Attention ใน hybrid SWA+Global; ชั้น SWA ปล่อยให้ `llama.cpp` ring ทำงานตามเดิม
- ชุดทดสอบ 3 โมเดลบน L4 หนึ่ง session พร้อมการทดสอบ Stage C
- ด่านผ่าน (pass gate) ที่ลงทะเบียนล่วงหน้า และกฎหยุด CU แบบแข็ง

**ไม่อยู่ในขอบเขตของแผนนี้**
- NVMe Tier 2 / 512K-1M+ overflow, รูปแบบ 4-bit aligned และ state restore (แยกเป็น slice ของ Phase 4)
- MoE และ native-sparse/MXFP4 เป็นเพียง stretch ของ Phase 4b ไม่ใช่ gate — ยกเว้นข้อยกเว้นที่ลงทะเบียนไว้ล่วงหน้าหนึ่งข้อ:
  probe **เดียว** `Qwen4-35B-A3B` (native sparse-attention + MoE) ใน Stage D2 (หนึ่งโมเดล ไม่ใช่ชุดทั้งตระกูล)
- ห้ามรวมผลข้ามการ์ดหรือข้ามบัญชี การ์ด 4070 SUPER กับ L4 เป็นคนละการ์ด คนละ label แม้ทั้งคู่จะเป็น `sm_89`
  (`docs/agents/colab.md` §1.10, §1.13)

**วินัยของ label** ทุกตัวเลขต้องมี label: `โมเดล · GGUF quant · D / G · softcap · การ์ด · build` ผลจาก L4 คือ
`… · L4 24 GB sm_89 · <build>` และห้ามนำไปเทียบเหมือนเป็นผลของ 4070 SUPER

---

## 1. ฮาร์ดแวร์และงบประมาณ compute unit

| รายการ | ค่า | ที่มา |
|---|---|---|
| การ์ดในเครื่อง (Stage A) | RTX 4070 SUPER, `sm_89`, 12 GB | เครื่องนี้ |
| การ์ด Colab (Stage B/C) | NVIDIA L4, 24 GB, `sm_89`, system RAM ~53 GB | `docs/agents/colab.md` |
| VRAM ที่ใช้ได้ (L4, หลัง ECC) | ~**22.49 GiB** (23,034 MiB `nvidia-smi` / 22.03 GiB `torch`) | `colab/README.md` |
| บัญชี | `colab-b` (ไม่อ่านผลของบัญชีอื่น) | `docs/agents/colab.md` §1.13 |
| ยอดคงเหลือ | **107.43 CU** บน `colab-b`; รวม **238.64 CU** ทั้ง `a/b/c/d` (~115-130 ชม. L4) | developer, 2026-12-08 |
| อัตรา L4 | ~**2.0 CU/ชม.** (ประมาณ; อัตราจริงอ่านจาก `colab usage` ก่อนเปิด VM) | `docs/agents/colab.md` §1.9 |
| ประมาณการ session | **~2.0-2.5 ชม.** เวลาจริง, **~4.5-5.0 CU**; **เพดานแข็ง 7 CU** | แผนนี้ |

**กฎก่อนเปิด session (colab.md §1.16)** อ่านยอดคงเหลือและแจ้ง developer ก่อนเปิด VM, dry-run ทุกคำสั่งของทุกสเตจบน PC,
เปิด VM **ครั้งเดียว**, build ครั้งเดียวแล้วใช้ binary ซ้ำ, ดึงผลเมื่อจบแต่ละสเตจ และ **หยุด VM ทันทีเมื่อสเตจสุดท้ายจบ**
(colab.md §1.1) VM ที่ว่างเปล่าเผา CU ที่ไม่มี test ไหนได้ประโยชน์

---

## 2. Stage A — ข้อกำหนดเบื้องต้นบนเครื่อง PC (0 CU, RTX 4070 SUPER `sm_89`)

Stage A เป็นข้อกำหนดแข็ง ห้ามเปิด VM จนกว่าทุกข้อจะผ่านในเครื่อง

### A1. `dkv_core/`: template `head_dim ∈ {128, 256}`
- ทำให้ head dimension เป็น template parameter ตั้งแต่ compile-time โดยคงเส้นทาง Tensor-Core
  `mma.sync.aligned.m16n8k16` ให้เหมาะที่สุดทั้งสองขนาด
- **16 MMA บน `D=128`** เทียบกับ **32 MMA บน `D=256`** ต่อ unit; ทั้งคู่เป็น `sm_89`
- เส้นทาง `D=256` ของ `Qwen3.5-4B` ต้องยัง byte-identical กับ Phase 1-3 เมื่อ instantiate template ที่ 256

### A2. `dkv_core/`: ขยาย GQA ratio `G = n_q / n_kv ∈ {1..8}`
- รองรับ `G=2` (Gemma-3-12B), `G=4` (Llama-3.1-8B, Qwen3.5-4B), `G=5` (Qwen3-14B) และ `G=8` (สังเคราะห์ และ Qwen3-32B
  ในรัน Phase 4b ของมัน)
- ผลของ MMA มี 8 คอลัมน์ สำหรับ `G` ไม่เกิน 4 **B columns 4..7 เก็บ residual การปัดเศษ ~fp22 ในการทำ MMA 1 pass**
- สำหรับ `G` ใน 5..8 (เช่น Qwen3-14B `G=5`, สังเคราะห์ `G=8`) **ห้ามทิ้ง residual columns 4..7**; ให้รัน **2 MMA
  sub-pass ครั้งละไม่เกิน 4 head** โดยแต่ละ pass เก็บ residual ของตัวเองไว้ใน columns 4..7 บน `D=128` 2 sub-pass =
  **32 MMA รวม** (จำนวน MMA เท่ากับ `D=256, G=4`) พร้อมคงความแม่นยำ ~fp22 เต็ม (**K4 rel ต่ำกว่า 2e-5**)
- `G=1` (MHA) เป็นกรณี degenerate; `G=8` เป็นกรณีแย่สุดของ packed pass

### A3. `dkv_core/`: Logit Softcapping แบบเลือกเปิดได้
- เพิ่มเส้นทาง `f_logit_softcap` แบบ opt-in คำนวณ **`cap * tanhf(s / cap)`** บน attention score โดย `cap=0` (หรือไม่ตั้ง)
  หมายถึงใช้เส้นทาง exact เดิมและ **ไม่มีค่าใช้จ่ายเพิ่ม**
- คงลำดับ exact: softcap ใช้กับ raw score ตัวเดียวกับที่ dense path ใช้; พจน์ `+ ln(P)` ของ coarse summary ยังอยู่นอก `tanh`
  ตามที่ design กำหนด (`docs/ERRATA.md` DKV-06)
- **หมายเหตุเชิงหลักฐาน (นำเข้าแผนนี้).** `docs/ERRATA.md` DKV-06 บันทึกว่า **Gemma-3 ไม่มี attention softcap**;
  มันแทน soft-capping ของ Gemma-2 ด้วย QK-Norm (arXiv 2503.19786 §2) แต่ยังต้องมี softcap plumbing เพราะรองรับ Gemma-2
  และโมเดล softcap ในอนาคต และมันถูกทดสอบใน Stage A ด้วย geometry สังเคราะห์ `(D=256, G=2, softcap=50.0)`
  ส่วนการรัน Gemma-3-12B adapter ต้องส่งค่าที่ metadata ของโมเดลรายงานจริง (คาดว่า `0`) และรายงานต้องระบุค่าที่อ่านได้
  ไม่ใช่สมมติเป็น 50.0

### A4. adapter ของ `llama.cpp`: `dkv-adapter.cu` + `llama-graph.cpp`
- ลบ guard ที่ hardcode `n_kv=4 / n_q=16 / D=256`
- **ดักเฉพาะชั้น Global Full-Attention ใน hybrid SWA+Global** ชั้น SWA อยู่ใน native `llama.cpp` ring ตามเดิม และต้องมี
  **ศูนย์** การดักของ DKV (นับและ assert ในรายงาน)
- ส่ง `f_logit_softcap` ต่อไปยัง `dkv_core`; ส่ง `n_kv`, `n_q` และ `head_dim` จริงต่อชั้น
- เมื่อไม่ตั้ง `LLAMA_DKV_SFA16` โหมด dense ต้องไม่ถูกแตะ: smoke regression ของ Phase 3 ต้องยัง **bit-identical** กับ dense f32-KV

### A5. ด่านในเครื่องก่อน Colab (ต้องผ่านทุกข้อ)
| Geometry | `D` | `G` | `softcap` | ด่าน |
|---|---|---|---|---|
| Llama-3.1 / Qwen3.5 | 128 | 4 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |
| Qwen3-14B | 128 | 5 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |
| Qwen3-32B | 128 | 8 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |
| softcap สังเคราะห์ | 256 | 2 | 50.0 | `SELFTEST: PASS`, `STRESS: PASS` |
| สไตล์ Gemma | 256 | 4 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |
| Qwen4 Sparse-Attn (MoE) | 256 | 8 | 0 | `SELFTEST: PASS`, `STRESS: PASS` (`n_kv=2`, `n_q=16`, 2-pass residual MMA ที่ `D=256`) |
| Qwen2.5-7B-1M (D1) | 128 | 7 | 0 | `SELFTEST: PASS`, `STRESS: PASS` (`n_kv=4`, `n_q=28`, 2-pass residual MMA) |

ต้องเพิ่มอีก: smoke regression ของ Qwen3.5-4B ต้อง byte-identical กับ Phase 3 และตัวนับ SWA ต้องเป็น 0 ถ้าแถวไหนไม่ผ่าน
ให้แก้ในเครื่องแล้วรันใหม่; **ห้ามเปิด VM Colab เมื่อด่านในเครื่องยังไม่ผ่าน** แถว `(D=256, n_kv=2, n_q=16, G=8)` คือ
geometry ของ Stage D2: ทดสอบ packed pass กรณีแย่สุด (`G=8`) ที่ `D=256` โดยมี KV head เพียง **2** ตัว ดังนั้น residual
MMA แบบ 2-pass (A2) ต้องคงความแม่นของคอลัมน์ 4..7 ไว้เมื่อ `n_kv=2` ไม่ใช่ 4 ตามปกติ แถว `(D=128, n_kv=4, n_q=28, G=7)`
คือ geometry ของ Stage D1 (`Qwen2.5-7B-1M`): residual MMA แบบ 2-pass ต้องพา `G=7` ที่ `D=128` (32 MMA ใน 2 sub-pass)
ไปถึงความแม่น ~fp22 เดียวกับ single pass ที่ `G≤4`

### A6. ปลดล็อก context เกิน 262K / 1M ใน `K2b` (`dkv_k_score_merge_select`)
- **ข้อจำกัด.** `sagg[]` (accumulator ของ shadow mass ต่อ unit) อยู่ใน **dynamic shared memory** ขนาด `n_units * 4`
  ไบต์: **64 KB ที่ 262K** (`n_units = 16,384`), **128 KB ที่ 512K** (`32,768`) และ **256 KB ที่ 1M** (`65,536`) ดังนั้น
  อะไรที่เกิน 262K จะ **ล้น `sm_89` ที่ smem/SM สูงสุด 100 KB** (kernel ปัจจุบันใช้ 47.4 KB ที่ 2 blocks/SM อยู่แล้ว จึงขอ
  128 KB ไม่ได้เลย)
- **วิธีแก้.** จอง workspace **global memory `sagg_dev`** ล่วงหน้า (`n_units_max * 4` ไบต์ = 256 KB/head, ~1 MB/layer ที่
  `n_units_max = 65,536`) ใน `dkv_init` แล้วให้ `K2b` อ่าน/สะสม `sagg` จาก workspace นั้นเมื่อ `n_units > 16,384` โดยคง
  เส้นทาง smem เร็วเดิมไว้ถึง 262K (`n_units ≤ 16,384`) เส้นทาง global ต้อง bit-identical กับเส้นทาง smem ที่ 262K ในจุด
  ที่ทั้งคู่ใส่ได้
- **Verify ในเครื่อง (0 CU).** บน RTX 4070 SUPER รัน selection/merge สังเคราะห์ของ `K2b` ที่ `L = 524,288` และ
  `L = 1,048,576` (พร้อม cross-check `L = 262,144` ว่า smem เดิมกับ global ใหม่เท่ากัน) และยืนยัน `SELFTEST`/`STRESS`
  PASS **ก่อนเปิด VM Colab ใด ๆ** Stage D ไม่มีความหมายขณะ `K2b` ยัง select เกิน 262K ไม่ได้

### A7. ตรวจ engine ก่อน session — รองรับ architecture `qwen4_moe` (0 CU)
- **สิ่งที่ต้องตรวจ.** ก่อนเปิด Stage D L4 session ให้ตรวจในเครื่องว่า `llama.cpp` fork ของเรา
  (`agentionai/llama.cpp` @ `dc255f2`, `feat/dkv-sfa16`) โหลด architecture **`qwen4_moe`** ที่ `Qwen4-35B-A3B` (D2)
  export ออกมาได้หรือไม่ D2 ต้องใช้ native `qwen4_moe` support (Qwen Sparse Attention + MoE) ไม่ใช่ adapter shim
- **ถ้ายังไม่รองรับ:** **pull/rebase upstream `llama.cpp` `qwen4_moe` support ก่อนเปิด Stage D L4 session**, แล้วนำ
  adapter SFA16 ของ `dc255f2` กลับมาใช้/verify ใหม่บนยอดนั้นและรันด่าน A5 ซ้ำ น้ำหนัก D2 เป็นดาวน์โหลด ~25-28 GiB ที่
  ดึงซ้ำใน session ที่มีเพดานไม่ได้ ถ้า architecture ไม่รองรับจะเสียแถว D2 ทั้งแถว
- นี่คือ **การตรวจ metadata/loader ในเครื่องที่ 0 CU** ไม่ต้องใช้ GPU ใช้เพียงเส้นทางโหลด `--model` ของ `llama.cpp`
  (หรือ architecture string ใน GGUF) บน PC

### A8. Runtime hook สำหรับการป้องกันข้อผิดพลาด KV-ECC (`S1`, `S2`, `Guard/Halo`, Burst `sel=128..512`) — ไม่เปลี่ยน format, ไม่เพิ่ม VRAM
- **ไม่มีการจองเพิ่ม.** `ring_units = 512` ถูกจองใน VRAM อยู่แล้ว ดังนั้น dynamic refine burst ที่สูงถึง `sel = 512`
  จึงใช้ ring buffer เดิมและ kernel `K3` / `K4` เดิมได้ทันที; store ยังคง format nested `+4-bit` refine แบบ write-once
  เดิม hook เหล่านี้จึง **ไม่เปลี่ยน format และไม่เพิ่ม VRAM**
- **hook ใน `dkv_core`.** `K2b` ส่งออก shadow-mass leak ต่อ head **`wsh = 1 - sum(top_sel) / total_mass`** และรองรับ
  **`sel_active ∈ [128, 512]`** ต่อ step พร้อม **Boundary Halo `u ± 1`** แบบ top-peak ที่เลือกเปิดได้สำหรับแขน guard
- **dedup Boundary Halo + ขอบเขตปลายทาง (ใน `K2b`).** `K2b` กำจัด halo ข้างเคียง (`u - 1`, `u + 1`) ที่ซ้ำกับ unit
  Top-128 ที่เลือกไว้แล้ว ผ่าน **bitmask ใน shared memory** และกันขอบ sink/tail (`sink_units <= u < n_units`) เพื่อไม่ให้
  `unit_id` ถูกใส่เข้า `K4a` สองครั้ง — ตัวซ้ำจะถ่วง softmax mass ของ unit นั้นเป็นสองเท่า
- **plumbing burst ฝั่ง device ที่ปลอดภัยกับ CUDA Graph.** `K2b` เขียน `sel_active` ต่อ head **ลงใน `dkv_dev_meta` บน GPU
  โดยตรง** (**0 D2H sync**) ดังนั้น CUDA Graph ยัง **default-ON** โดย buffer `selected_ids` และ `ring_slots` ตั้งขนาดไว้ที่
  **`512`** (ไม่ใช่ `128`) `K3` และ `K4a` launch ด้วย **grid dim ตายตัว** (`K4_SPLITS = 32` คงที่) และอ่าน `sel_active`
  จาก `dkv_dev_meta` ดังนั้นแต่ละ split วน `ranks_per_split = sel_active / K4_SPLITS` (**4, 8 หรือ 16**) และ early-exit
  เมื่อ `idx >= sel_active`
- **env flag ของ adapter `llama.cpp`.** `LLAMA_DKV_ECC_S1=tau` (trigger จาก shadow-mass leak), `LLAMA_DKV_ECC_S2=delta`
  (trigger จาก output-confidence), `LLAMA_DKV_ECC_HALO=1` (proactive boundary halo), `LLAMA_DKV_ECC_BURST=256|512`
  (เพดาน burst) flag ทั้งหมดปิดโดยค่าเริ่มต้น; เมื่อไม่ตั้งคือเส้นทาง exact ของ Phase 1-3
- **API ตั้งค่า in-process.** `dkv_set_ecc_config(...)` สลับ hook ชุดเดียวกันได้ใน process เคียงคู่กับ env flag
  `LLAMA_DKV_ECC_*` ผู้เรียกจึงเปลี่ยนแขนได้โดยไม่ต้อง rebuild และไม่ต้องเปิด process ใหม่ (บันได single-prefill ของ
  Stage D พึ่งกลไกนี้)
- **binary เดียว รันได้ทุกแขน.** binary ที่ compile ครั้งเดียวรัน **ทั้งห้าแขนของ ablation โดยไม่ต้อง rebuild** เลือกได้
  ตอนรันผ่าน flag หรือ `dkv_set_ecc_config(...)`
- **ring ไม่มี alias ที่ burst เต็ม (test ในเครื่องแบบบังคับ).** บังคับ `LLAMA_DKV_ECC_BURST=512` ที่ **trigger rate 100%**
  แล้ว assert **0 intra-head ring-slot alias** ใน `K3` พิสูจน์ว่า ring-slot allocator ไม่ชนกันเลยเมื่อ
  `sel_active == ring_units (512)`
- **Verify ในเครื่อง (0 CU).** บน RTX 4070 SUPER verify hook `S1`, `S2`, `Halo` และ `Full` ในเครื่อง โดยเมื่อไม่ตั้ง
  flag ต้อง **bit-identical** กับเส้นทาง Phase 1-3 แล้วจึงทดสอบทีละ flag และแบบรวม พร้อม test zero-alias-at-512 ข้างต้น
  ก่อนเปิด VM ใด ๆ

---

## 3. Stage B — ชุดทดสอบ 3 โมเดลข้ามสถาปัตยกรรม (Colab L4 24 GB หนึ่ง session, ~4-6 CU)

**ลำดับการรัน = เล็กสุดก่อน เพื่อให้การล้มเหลวทีหลังไม่เสียผลที่วัดไปแล้ว:** Llama-3.1-8B → Qwen3-14B → Gemma-3-12B
Build binary `sm_89` ครั้งเดียวแล้วใช้ซ้ำ ดาวน์โหลดรวม **~21 GiB** สำหรับไฟล์ `Q4_K_M` สามไฟล์ ดึงด้วย
`HF_HUB_ENABLE_HF_TRANSFER=1` (hf_transfer) เพื่อไม่ให้การดาวน์โหลดกินเวลา session

**ข้อเท็จจริงฮาร์ดแวร์ที่ยืนยันแล้ว — ทำไมตัด B4 ออก** การ์ด Colab L4 24 GB มี **VRAM ที่ใช้ได้เพียง ~22.49 GiB หลัง ECC**
(23,034 MiB `nvidia-smi` / 22.03 GiB `torch`; `colab/README.md`) Qwen3-32B `Q4_K_M` (~19.8 GiB) + `SFA16` @ 65K
(~3.4 GiB) + prefill/compute scratch (~0.7 GiB) = **~23.9 GiB** ซึ่ง **OOM** ดังนั้น B4 **ไม่อยู่** ใน Stage B;
Qwen3-32B ย้ายไป Phase 4b (C5) เป็น stretch ทางเลือก — จะเป็น `IQ4_XS` บน L4 หรือ `Q4_K_M` บน A100/48 GB ก็ได้
Stage B ตอนนี้เป็น **ชุดทดสอบ 3 โมเดลข้ามสถาปัตยกรรมที่ความเสี่ยง OOM เป็นศูนย์**

| # | โมเดล | GGUF `Q4_K_M` | ชั้น | `D` | `n_kv` | `n_q` | `G` | Norms / layout | เหตุผลที่อยู่ในชุด |
|---|---|---|---|---|---|---|---|---|---|
| B1 | **Qwen3-14B** | ~9.0 GiB | 40 Full-Attn | 128 | 8 | 40 | 5 | QK-Norm | KV หนักกว่า Qwen3.5-4B `5x`; `f16` KV OOM ที่ 131K แต่ `SFA16` (~14 GiB model+KV) ใส่ได้ |
| B2 | **Llama-3.1-8B-Instruct** | ~4.9 GiB | 32 Full-Attn | 128 | 8 | 32 | 4 | **ไม่มี QK-Norm** | ตระกูล massive-outlier คลาสสิก: ทดสอบ KVarN rotation **โดยไม่มี** QK-Norm; ใส่ได้ถึง 262K |
| B3 | **Gemma-3-12B-IT** | ~7.3 GiB | 40 SWA (1024) + 8 Global | 256 | 8 | 16 | 2 | QK-Norm (ไม่มี attention softcap, `docs/ERRATA.md` DKV-06; softcap plumbing ตาม A3) | **Sparse/SWA-trained vs Full-Attention**: วัดว่าโมเดล SWA กระจุก attention ต่างออกไปหรือไม่ (`wsh`, ring-hit rate, recall, PPL) |

### การวัดต่อโมเดล (ลงทะเบียนล่วงหน้า, session เดียวกัน)
1. VRAM peak และ KV breakdown ที่ 4K / 16K / 32K / 65K และที่ 131K ในกรณีที่โมเดลใส่ได้
2. Decode tok/s และ prefill tok/s ของ `SFA16` เทียบ dense `f16` / `q8_0` / `q4_0` ที่ context เดียวกัน
3. Smoke แบบ byte-identical: `Graph ON == Graph OFF == dense f32-KV`
4. Single needle ที่ความลึก ≥50% พร้อมชุด multi-needle (ดู C2)
5. Long-context PPL ของทั้งสี่โหมด KV จำกัดที่ **หน้าต่างประเมิน 4,096 token ต่อความลึก** (65K / 131K) เพื่อไม่ให้ PPL
   กินเกินงบเวลา
6. Needle/PPL ที่ **context ยาวสุดที่ทั้งสี่โหมดใส่ได้** แล้วจึงวัดที่ context ยาวสุดที่ `SFA16` ใส่ได้ (แถว OOM-where-dense-OOMs)

### การเปรียบเทียบของ B3 (แกนวิทยาศาสตร์)
Gemma-3-12B เป็นโมเดลเดียวในชุดที่ฝึกด้วย mixed SWA+Global attention การรันจะเทียบ:
- `wsh` (การกระจุกของ attention mass) บนชั้น Global, ring-hit rate ของชั้น Global และ recall บน probe ชุดเดียวกับโมเดล
  Full-Attention
- long-context PPL และ multi-needle recall ภายใต้ `SFA16` เทียบ dense `q4_0` / `f16`
- รายงานต้องตอบตรง ๆ ว่า **โมเดลที่ฝึกแบบ SWA แสดงการกระจุกของ attention ภายใต้ `SFA16` ต่างจากโมเดล Full-Attention
  หรือไม่?** ถ้าต่าง ค่า default ต่อสถาปัตยกรรมของ adapter ต้องสะท้อนความต่างนั้น; ถ้าไม่ต่าง ค่า default เดียวกันใช้ได้

---

## 4. Stage C — การทดสอบเพิ่มเติมที่มีคุณค่าสูง (session เดียวกัน หรือ Session 2 แยกบน `colab-b`)

### C1. Multi-slot concurrency (`-np 4..8`) บน L4 24 GB
วัดว่ามีกี่ slot ที่ context ยาวพร้อมกันและ decode ได้ต่อเนื่องบน L4 และพิสูจน์ข้ออ้างว่า `SFA16` ให้
**slot long-context พร้อมกันมากกว่า dense KV 2x-4x ต่อ GPU** นี่คือข้อโต้แย้งเรื่อง capacity ของ MIP ไม่ใช่ข้ออ้าง
ความเร็ว single-slot บันทึก tok/s ต่อ slot, tok/s รวม, VRAM และจุดที่ server เริ่มไม่ยอมสตาร์ท (การปฏิเสธนั้นคือ finding)

### C2. Multi-needle (4-8 เข็มพร้อมกัน) + long-context PPL
เทียบ `f16 / q8_0 / q4_0 / SFA16` ข้าม:
- Sparse/SWA: **Gemma-3-12B**
- Full-Attention: **Qwen3-14B** และ **Llama-3.1-8B**
ใช้ 4-8 เข็มที่ความลึกต่างกัน; รายงาน recall ต่อเข็ม, จำนวนเข็มที่หายแต่ dense `q4_0` ยังเก็บได้ และ PPL ที่ context
กับ prompt เดียวกัน

### C3. PCIe zero-copy gather roofline 32-40 ชั้น
วัด K3 miss latency ที่ **40 ชั้น full-attention (Qwen3-14B, 5x Qwen3.5-4B)**, **32 ชั้น full-attention
(Llama-3.1-8B, 4x Qwen3.5-4B)** โดยมี **Gemma-3-12B (8 Global layers, 40 SWA layers ไม่ถูกแตะ) เป็นตัวควบคุม 8 ชั้น** —
**ไม่ใช่** "40 layers บน Gemma-3" บันทึก MB/tok และ ms/tok ที่เกิดจาก zero-copy gather **ผลลัพธ์เพื่อตัดสินใจ:** ต้องมี
CPU Partial Attention fallback บนโมเดล 32-40 ชั้นหรือไม่ หรือ PCIe ยังมี headroom

### C4. ความสอดคล้องของ `O(1)` rollback / fork บนโมเดลจริง
บนโมเดลจริง รัน **append → rollback → fork** ข้ามเทิร์น และตรวจ:
- **0 stale summary/posting IDs** หลัง rollback
- fork ที่ต่อออกมาตรงกับ dense reference ทุกประการ (เป้า max abs diff `0.000e+00` เหมือน Phase 3)
- ไม่มี recurrent-state drift บนโมเดล hybrid

### C5. Phase 4b stretch (ทางเลือก, ไม่ใช่ gate)
- **Qwen3-32B:** `IQ4_XS` บน L4 หรือ `Q4_K_M` บน A100/48 GB — VRAM ที่ใช้ได้ของ L4 (~22.49 GiB หลัง ECC) ใส่ `Q4_K_M`
  (~19.8 GiB) + `SFA16` @ 65K (~3.4 GiB) + scratch (~0.7 GiB) = ~23.9 GiB ไม่ได้ จึงอยู่ตรงนี้ ไม่ใช่ใน Stage B
- **MoE:** `Qwen3-30B-A3B` — แรงกดดัน VRAM จาก hot experts, `SFA16` เหลือที่ให้ expert routing บน 24 GB หรือไม่?
- **Native-sparse / MXFP4:** `GPT-OSS-20B` และ `Mistral-Small-24B` — ตรรกะ rotation และ precision ของ adapter ยังใช้ได้
  กับ checkpoint native-sparse หรือ MXFP4 หรือไม่?

---

## 5. Stage D — การขยาย context 1M & เส้นโค้ง breaking point (Colab L4 session แยกบน `colab-b`, ~4-6 CU)

**เป้าหมายวิจัยหลัก (North-Star).** หา **ขีดจำกัดบนจริง / breaking point `L_break`** ของ `SFA16` (fix `sel=128` =
2,048 refined token = 0.20% ที่ 1M) เทียบกับ Dense (`f16` / `q8_0` / `q4_0`) และ Sparse Drop (eviction โดยไม่มี 3-bit
shadow) พร้อม export เส้นโค้ง CSV/JSON ที่ plot ได้ตลอด **`L ∈ {16K, 32K, 65K, 131K, 262K, 512K, 768K, 1M
(1,048,576)}`**

Stage D รันหลัง A6 (ด่าน A7 `qwen4_moe` และ hook A8 KV-ECC) ของ Stage A ผ่านในเครื่องเท่านั้น และเป็น **VM session แยก**
จาก Stage B/C

**สามโมเดลทดสอบ 1M** — ทั้งหมดใส่ใน VRAM ที่ใช้ได้ ~22.49 GiB ของ L4 + system RAM ~53 GiB ได้ และเมื่อรวมกันจะเทียบ
ทั้งสามระบอบ 1M (native full-attention, native sparse-attention + MoE และ hybrid ที่ขยายด้วย YaRN)

### D1 — Native 1M full attention (`Qwen2.5-7B-Instruct-1M`, `Q4_K_M` ~4.7 GiB)
- 28 ชั้น full-attention, `D=128`, `n_kv=4`, `n_q=28`, `G=7`; native 1M ผ่าน dual-chunk/YaRN
- ที่ `L=1,048,576`: `f16` KV = **56 GiB** (**OOM เกิน ~262K**), `q8_0` = **29.8 GiB** (**OOM เกิน ~512K**),
  **`q4_0` = 15.75 GiB + weight 4.7 GiB = 20.45 GiB (ใส่ได้)**, **`SFA16` = 11.38 GiB VRAM + pinned RAM ~14 GiB + weight
  4.7 GiB ≈ 16.7 GiB VRAM (headroom 5.8 GiB)**
- ให้เส้นโค้งฐาน Native-1M dense full-attention: `SFA16` vs `q4_0` vs Sparse Drop จนถึง 1M (พร้อม `f16` / `q8_0`
  จนถึงกำแพง OOM ของมัน)

### D2 — Native 1M sparse attention + hybrid MoE (`Qwen4-35B-A3B`, `Q3_K_M` / `IQ4_XS`)
- 40 ชั้น = **10 × (3 Gated DeltaNet + 1 Qwen Sparse Attention)**; `D=256`, `n_kv=2`, `n_q=16`, `G=8`; context
  **native 1,048,576** (ไม่ต้องใช้ YaRN extrapolation)
- น้ำหนัก: MoE ~**15-17 GiB** ใน VRAM (`Q3_K_M` / `IQ4_XS`) บวก **N-gram lookup table 20B ~10 GiB** ที่ offload ไปยัง
  **System RAM ~53 GB** ของ Colab L4 (ไม่ใช่ VRAM) ดาวน์โหลด GGUF ~**25-28 GiB**
- ที่ `L=1,048,576`: `dense f16` = **20.0 GiB** (**OOM!**), `dense q8_0` = **10.6 GiB** (**OOM เมื่อรวม weight!**),
  `dense q4_0` = **5.6 GiB**, **`SFA16` = เพียง 4.06 GiB VRAM (+ pinned RAM 5.0 GiB)** — VRAM รวม ~**19.5-21 GiB**
  ซึ่งอยู่ใน ~22.49 GiB ที่ใช้ได้ของ L4
- ตอบคำถามตรง ๆ: **โมเดล Native 1M Sparse-Attention จริง (`Qwen Sparse Attention`) ทำงานภายใต้ `SFA16` ต่างจากโมเดล
  Native 1M Full-Attention (`Qwen2.5-7B-1M`) หรือไม่?**

### D3 — Hybrid YaRN 262K→1M (`Qwen3.5-4B`, `Q4_K_M` ~2.8 GiB)
- 8 ชั้น full-attention + 24 GDN, `D=256`, `n_kv=4`, `n_q=16`, `G=4`; YaRN 4x ขยายถึง 1M
- ที่ `L=1,048,576`: `q8_0` (~19.8 GiB), `q4_0` (~11.8 GiB) และ **`SFA16` (~9.6 GiB VRAM + RAM ~8 GiB)** ใส่บน L4 ได้ทั้งหมด
- แยก **การเสื่อมจาก YaRN positional extrapolation** (เกิน native 262K) ออกจาก **การเสื่อมจากการบีบ KV cache** (`SFA16`
  vs `q4_0` vs `q8_0` vs Sparse Drop) ได้ตรง ๆ

### บันได-ablation การป้องกันข้อผิดพลาด KV-ECC (`#133`) — 5 แขน DKV ต่อโมเดล 1M ตลอด `16K..1M`
นอกจาก baseline ภายนอกสี่ตัว (`dense f16`, `dense q8_0`, `dense q4_0`, `Sparse Drop`) แล้ว **ทุกโมเดล 1M
(`D1`, `D2`, `D3`) รัน 5 แขน DKV** ตลอด `16K..1M` — แยกแต่ละกลไกก่อน แล้วจึงรวมทั้งหมด:

**โปรโตคอลการรัน — prefill ครั้งเดียว สลับ in-process.** ทั้ง 5 แขน DKV (บวก baseline `Sparse Drop`) ใช้ **KV store
เดียวกัน**: prefill `0 → 16K → … → 1M` **ครั้งเดียวต่อโมเดล** โดยคงทุกจุดความยาวให้ยัง live อยู่ ที่แต่ละจุดความยาว
ประเมินทุกแขน in-process ผ่าน `dkv_set_ecc_config(...)` แล้วตามด้วย **`O(1)` `dkv_rollback`** กลับไปยังขอบ prompt ของจุดนั้น
วิธีนี้ลด overhead ของ 5 แขน จาก **5× prefill 1M เต็ม (~3-5 ชม. ซึ่งจะทำให้เพดาน 7 CU แตก)** เหลือ **~2-3 นาทีต่อโมเดล**

1. **`SFA16` (Base):** fix `sel=128`, ไม่มี ECC trigger
2. **`SFA16 + S1` (เฉพาะ trigger จาก shadow-mass leak):** inline burst (`sel: 128 → 256/512`) เมื่อ shadow-mass leak
   ต่อ head `wsh` เกิน threshold `tau`
3. **`SFA16 + S2` (เฉพาะ trigger จาก output-confidence):** burst ที่ step ถัดไป (`t+1`) เมื่อ logit margin `p1 - p2`
   ต่ำกว่า `delta` — ไม่ต้อง rollback state ของ DeltaNet ตาม `#133`
4. **`SFA16 + Guard` (เฉพาะ proactive Boundary Halo `u ± 1` / length-aware floor):** กัน needle ที่ตกขอบหน่วย
   16 token ไม่ให้พลาดตรงรอยต่อ
5. **`SFA16 + Full KV-ECC` (`S1 + S2 + Guard` รวมกันทั้งหมด):** ทุกกลไกทำงานพร้อมกัน

บันทึกคอลัมน์ต่อแขนใน `curves-1m.csv` + `curves-1m.json`: `L_break`, single-/multi-needle recall, fixed-window PPL,
`wsh`, `trigger_rate_%`, PCIe I/O ของ `K3` ที่เพิ่ม `%` และเดลต้า decode `tok/s` เฉลี่ยเทียบ Base `SFA16`

**นอกขอบเขตของบันไดนี้ (`#133`).** **Patrol Scrubbing** และ **Auto I-Frame** ยังอยู่นอกขอบเขต: refine store แบบ
nested `+4-bit` write-once ไม่มี drift และทุก token อยู่ใน 3-bit shadow ตลอด จึงไม่จำเป็นต่อการแยก `S1` / `S2` / `Guard`
Gate **G11** (§6) เป็นตัวให้คะแนน attribution และ efficiency

### ห้าเส้นโค้งที่ plot ได้ บันทึกเทียบ `L` (16K ถึง 1M) → `curves-1m.csv` + `curves-1m.json`
1. **Quality / decay vs `L`:** single-needle + multi-needle (4-8 เข็ม) + fixed-window PPL (**4,096 eval token**) ของ
   `f16`, `q8_0`, `q4_0`, Sparse Drop และ `SFA16` — ชี้ `L_break` ที่แน่นอน
2. **Shadow-mass leak `wsh(L)` และ ring-hit % vs `L`:** ทดสอบว่า `sel=128` แบบ fix อิ่มตัวที่ `512K-1M` หรือไม่ พร้อม
   ablation `sel=256` แบบเลือกได้ที่ 1M ถ้า `wsh` ไต่ขึ้น
3. **Decode latency `ms/tok` และ prefill `tok/s` vs `L`:** ความชันการขยายจริงของ `SFA16` vs `f16` / `q8_0` / `q4_0`
   จนถึง 1M
4. **Peak VRAM `MiB` vs `L`:** ทำเครื่องหมายกำแพง OOM ที่แน่นอนของ `f16` และ `q8_0` เทียบ `q4_0` และ `SFA16`
5. **เดลต้าสามระบอบ 1M:** Native 1M full-attention (`Qwen2.5-7B-1M`) vs Native 1M sparse-attention + MoE
   (`Qwen4-35B-A3B`) vs YaRN 262K→1M (`Qwen3.5-4B`) — แยกการเสื่อมจากการบีบ KV, พฤติกรรมของ native sparse-attention และ
   การเสื่อมจาก positional extrapolation ออกจากกัน

**ทำไมต้องแยก session.** Stage D ห้ามใช้ VM ร่วมกับ Stage B/C: สามโมเดล 1M (ตัว MoE 35B-A3B หนักสุด ดาวน์โหลด ~25-28 GiB
+ lookup table ใน RAM ~10 GiB) และแปดความยาว context ต้องใช้เวลา prefill และ PPL ยาว ซึ่งจะทำให้งบ 7 CU ของ session
Stage B แตก มันรันบน `colab-b` หลัง A6 และ A7 ผ่านและ Stage B/C ถูกดึงผลแล้ว ใช้ ~4-5 CU จากยอดคงเหลือ พร้อมเพดานแข็ง
ของตัวเอง 7 CU / 3.5 ชม. **แยกได้ (อนุญาต):** ถ้า disk หรือเวลาบน L4 ตึงเพราะดาวน์โหลด `Qwen4-35B-A3B` ~25-28 GiB
ให้รัน **D2 ใน L4 session ใหม่ที่สะอาดแยกต่างหาก** (ดึง D1 และ D3 ก่อน หยุด VM แล้วเปิดใหม่สำหรับ D2)

---

## 6. ด่านผ่านที่ลงทะเบียนล่วงหน้า

ค่าต่อไปนี้ถูกกำหนดก่อนรัน รายงานต้องระบุ pass/fail ต่อ gate ต่อโมเดล พร้อม label

| # | ด่าน | เงื่อนไขผ่าน |
|---|---|---|
| G1 | Graph parity (fail-closed) | `SFA16 graph ON == graph OFF` byte-identical (SHA-256) ต่อโมเดล — การจับ CUDA graph ต้องไม่เปลี่ยนค่าเชิงตัวเลข |
| G1b | Short-context numerical delta (บันทึกผล) | dense `f32` และ dense `f16` เทียบ SFA16 บน smoke prompt: บันทึก SHA และตำแหน่งที่เริ่มต่างต่อโมเดล; **ไม่ทำให้ run ตาย (never fail-closed)** — คุณภาพถูกตัดสินด้วย G5a/G5b/G7 และเข็ม G2/G3 |
| G2 | Single-needle recall | **100%** ที่ความลึก ≥50% ทุกโมเดล/context ที่ใส่ได้ |
| G3 | Multi-needle recall | ไม่มีเข็มที่หายซึ่ง dense `q4_0` ยังเก็บได้; รายงาน recall ต่อเข็ม |
| G4 | VRAM | `SFA16` peak **< dense `q4_0`** ที่ context เดียวกัน (และน้อยกว่า `f16` เสมอ) |
| G5a | Decode speed เทียบ dense `f16` | `SFA16` tok/s ≥ dense `f16` ที่ context ยาวสุดที่ dense `f16` ใส่ได้ (เช่น 65K บน Qwen3-14B, 131K บน Llama-3.1-8B / Gemma-3-12B) |
| G5b | Decode speed เทียบ dense `q4_0` | `SFA16` tok/s ≥ dense `q4_0` ที่ 131K+ (context ยาวสุดที่ dense `q4_0` ใส่ได้ เช่น 131K บน Qwen3-14B, 131K-262K บน Llama-3.1-8B / Gemma-3-12B) |
| G6 | Zero OOM where dense OOMs | รันจบที่ context ที่ `f16` และ `q4_0` OOM (เช่น Qwen3-14B `f16` @131K) |
| G7 | Long-context PPL | `ΔPPL(SFA16 − f16) ≤ ΔPPL(q4_0 − f16)` **และ** `PPL(SFA16) ≤ PPL(q4_0)` ทุก context |
| G8 | Rollback / fork | max abs diff `0.000e+00`; **0 stale IDs** |
| G9 | SWA isolation | 0 การดักชั้น SWA บน Gemma-3; โหมด dense ไม่ถูกแตะเมื่อไม่ตั้ง `LLAMA_DKV_SFA16` |
| G10 | ความครบของเส้นโค้ง 1M | export `curves-1m.csv` + `curves-1m.json` ครบ **ทั้งแปดความยาว context 16K..1M** บนทั้งสาม — D1, D2 และ D3 — รายงาน `L_break` ที่แน่นอน (หรือ "ไม่เสื่อมถึง 1M") ตามจริง และยืนยัน `K2b` global-fallback |
| G11 | KV-ECC attribution & efficiency (`#133`) | รายงานเดลต้าแบบแยกของแต่ละกลไกเทียบ Base `SFA16` (และเดลต้าแบบรวม `Full KV-ECC`) บน `L_break` / PPL / multi-needle โดย refine I/O ที่เพิ่ม **≤ 15%** บน step ปกติ และ **ไม่ถอยหลังเลยเมื่อ flag ECC ปิด** |

gate ใดล้มเหลวให้รายงานว่าล้มเหลว พร้อมโมเดลและ context ห้ามเลื่อน gate หลังเห็นข้อมูล ถ้า G1, G8 หรือ G9 ตัวใดตัวหนึ่ง
ล้มเหลว ให้หยุดการรันและส่งผลกลับไป Stage A — ห้ามวัดโมเดลถัดไปบน adapter ที่พัง

**แก้ไขเพิ่มเติม 2026-12-09 — G1 (กำหนดก่อนมีผลลัพธ์ใดถูกตัดสินด้วยเกตนี้).** แถว G1 ข้างบนแทนเงื่อนไขที่
ลงทะเบียนไว้เดิม `Graph ON == Graph OFF == dense f32-KV` ซึ่ง**เป็นไปไม่ได้**บน build ที่ prefill เข้าเส้นทาง DKV:
บน `e42685d`/`124f8cb` เกตนี้เทียบ dense กับ dense เพราะ hook ของ DKV prefill ไม่เคยรัน (`ERRATA DKV-19`)
`afbd83d` แก้ hook นั้น ความต่างระหว่าง dense กับ SFA16 จึงเกิดจริง — แต่**ไม่ใช่เพราะ cache type**:
`p4b2r2` (suite rev 3) วัดแขน dense f32 และ dense f16 บน L4 ได้ SHA **เดียวกัน** `e1d53dbd…` ซึ่งต่างจาก SFA16,
ขณะที่ build และโมเดลเดียวกันบน RTX 5060 Ti ให้ SHA เดียวกันทั้งสี่แขน (`a4f2fedc…`). แปลว่า numerics ของ
**เส้นทาง dense เอง** ขึ้นกับเครื่อง (kernel ที่ L4 เลือกต่างจาก Blackwell; `n_threads` 6 กับ 14 ก็ต่าง) ส่วน kernel
ของ SFA16 ให้ผลตรงกันทั้งสองเครื่อง. การเอา "dense == SFA16 byte-identical" เป็นเงื่อนไขผ่านจะทำให้
ทุก run ที่ถูกต้องหยุด หรือเชิญให้เปลี่ยนป้ายผล — การแยกเกตจึงเป็นทางเดียวที่ซื่อตรง. **ไม่มีอะไรถูกตัดสินใหม่:**
ไม่มีแถวที่วัดแล้วเปลี่ยนผล ไม่มีเกตที่ล้มเหลวกลายเป็นผ่าน และ `G1b` รายงานเป็นตัวเลข ไม่ใช่คำตัดสิน
(`ERRATA DKV-21`, suite rev 3). ข้ออ้างที่การแก้ไขนี้ถอนคือ "SFA16 reproduces dense ที่ context สั้น" —
ถอน ไม่ใช่แทนด้วยเกตที่อ่อนลง; หลักฐานคุณภาพที่ความยาวที่วัดยังอยู่ที่เดิม (G5a/G5b สำหรับหน่วยความจำและความเร็ว,
G7 สำหรับ PPL, G2/G3 สำหรับเข็ม)

---

## 7. งบ CU และกฎการหยุด

| สเตจ | เวลาจริงประมาณ | CU ประมาณ |
|---|---|---|
| เปิด VM + build `sm_89` + ดาวน์โหลดโมเดล (~21 GiB, hf_transfer) | ~0.4 ชม. | ~0.8 CU |
| B1 Llama-3.1-8B | ~0.3 ชม. | ~0.6 CU |
| B2 Qwen3-14B | ~0.4 ชม. | ~0.8 CU |
| B3 Gemma-3-12B | ~0.4 ชม. | ~0.8 CU |
| C1-C4 (session เดียวกัน, หรือ Session 2) | ~0.6-1.0 ชม. | ~1.2-2.0 CU |
| **รวม (Stage A-C)** | **~2.0-2.5 ชม.** | **~4.5-5.0 CU** |
| **Stage D — เส้นโค้ง 1M (VM session แยกบน `colab-b`; D1/D2/D3 โดย D2 อาจแยกเป็น session ใหม่ที่สะอาด)** | **~1.5-2.5 ชม.** | **~4-6 CU** |

- **ดาวน์โหลด:** เปิด `HF_HUB_ENABLE_HF_TRANSFER=1`; ไฟล์ `Q4_K_M` สามไฟล์รวม ~21 GiB (ลดจาก ~41 GiB เมื่อมี B4)
  และต้องจบภายในเวลาประมาณของแถวนั้น Stage D เพิ่ม GGUF `Qwen4-35B-A3B` ~25-28 GiB; **ถ้า disk หรือเวลาบน L4 ตึง
  ให้รัน D2 ใน L4 session ใหม่ที่สะอาดแยกต่างหาก** (ดึง D1/D3 ก่อน หยุด VM แล้วเปิดใหม่สำหรับ D2)
- **งบ PPL:** จำกัดการประเมิน long-context PPL แต่ละครั้งที่ **หน้าต่าง 4,096 token ต่อความลึก** (65K / 131K) เพื่อไม่ให้
  PPL กินเกินเวลาประมาณของแถว
- **แยก session (อนุญาต):** ถ้า Stage B ใช้เกิน **120 นาที** ให้หยุดอย่างสะอาดหลัง Stage B — ดึง report/log ให้ครบแล้วหยุด
  VM — แล้วรัน Stage C (C1-C4) ใน **Session 2 แยกต่างหาก** บน `colab-b` (มี 107.43 CU) แทนที่จะเร่งจนชนเพดานแข็ง
- **เพดานแข็ง: 7 CU หรือ 3.5 ชม.** แล้วแต่ค่าใดถึงก่อน deadline ของ driver คือ
  `min(max_minutes, max_cu / rate ที่วัดได้)` ลบ margin (colab.md §1.6) Stage D เป็น VM session แยกที่มี **เพดานของตัวเอง
  7 CU / 3.5 ชม.**; ไม่ใช้ VM หรือเพดานร่วมกับ Stage B/C
- **กฎหยุดแข็ง:** หยุด VM **ทันที** หลังสเตจสุดท้าย ดึง report/log ให้ครบก่อน แล้วบันทึกยอดคงเหลือสุดท้าย
  VM ที่ว่างเปล่าเผา CU ที่ไม่มี test ไหนได้ประโยชน์
- แผนนี้ใช้ได้เฉพาะ **107.43 CU** บน `colab-b`; ไม่แตะบัญชีอื่น ถ้าสเตจใดจะเกินเพดาน ให้ตัดที่สเตจที่เสร็จล่าสุด
  และรายงานสิ่งที่วัดได้
- อัตราคิด CU อ่านจาก `colab usage` ขณะ VM ทำงาน ไม่ใช่สมมติ 2.0 CU/ชม.; รายงานต้องบันทึกอัตราที่วัดได้และ CU จริง

---

## 8. สิ่งที่ส่งมอบ

1. **รายงาน** ที่ `docs/reports/2026-12-08-phase4-cross-arch-colab-l4.md` (เขียนหลังรัน; ระบุ path ไว้ตรงนี้ ไม่ได้ link
   เพราะยังไม่มีไฟล์) ประกอบด้วย: header/label, ตาราง gate ของ Stage A, ตารางต่อโมเดล, Stage C, เส้นโค้ง Stage D
   (`curves-1m.csv`/`.json`), pass/fail ต่อ gate, CU จริง และข้อจำกัดตามตรง
2. **Ledger:** แถว Phase 4 ใน [`docs/OPEN-WORK-LEDGER.md`](../../OPEN-WORK-LEDGER.md) เปลี่ยนจาก 🟢 แผน เป็น วัดแล้ว
3. **Docs ที่ sync หลังวัด:** `README.md`, `CONTEXT.md`, `PRODUCT.md`, `docs/benchmarks.md` และ
   `docs/dynamic-precision-attention.md` ใน PR เดียวกับรายงาน
4. **Artifact ดิบ:** log `llama-bench` ต่อโมเดล, JSON ของ needle/PPL, log VRAM, CSV ของ PCIe roofline และ
   `curves-1m.csv` + `curves-1m.json` ของ Stage D สำหรับทั้งสามระบอบ 1M (D1/D2/D3) ดึงออกมาก่อน VM หยุด

---

## 9. ความเสี่ยงและการรับมือ

| ความเสี่ยง | การรับมือ |
|---|---|
| L4 24 GB VRAM ที่ใช้ได้ (~22.49 GiB หลัง ECC) ใส่โมเดลใน matrix + KV ไม่ได้ที่ context เป้าหมาย | เรียงเล็กสุดก่อน; ผลก่อนหน้ายังใช้ได้; ตรวจแต่ละโมเดล Stage B เทียบ ~22.49 GiB; Qwen3-32B ย้ายไป Phase 4b |
| Stage B ใช้เกิน 120 นาทีและกินงบ Stage C | กฎแยก session ใน §7: หยุดหลัง Stage B แล้วรัน Stage C ใน Session 2 |
| L4 decode ติด bandwidth และช้ากว่า 4070 SUPER | คนละ label ห้ามรวม; ข้ออ้างคือ VRAM ที่ใส่ได้และ parity ต่อการ์ด ไม่ใช่ tok/s ของ 4070 SUPER |
| การดัก SWA ของ Gemma-3 ไปโดน layer local | ตัวนับ G9 + smoke; ชั้น SWA อยู่บน native ring |
| สมมติฐาน logit softcap ของ Gemma-3 ผิด | หมายเหตุหลักฐาน A3; รายงานค่าที่อ่านจาก metadata จริง (คาดว่า 0) |
| โหมด dense ถอยหลังเมื่อ adapter ทำงาน | smoke byte-identical ของ dense mode เมื่อไม่ตั้ง `LLAMA_DKV_SFA16` (G9) |
| ใช้ CU เกิน | เพดานแข็ง 7 CU / 3.5 ชม., อัตราจริง, หยุดที่สเตจที่เสร็จล่าสุด |
| Adapter ผ่าน geometry สังเคราะห์แต่ไม่ผ่านโมเดลจริง | ด่าน Stage A ใช้ path GGUF จริงเท่าที่ทำได้ และ Stage B เริ่มจากโมเดลจริงที่เล็กสุด |
| `K2b` `sagg[]` ล้น smem ของ `sm_89` เกิน 262K จึงรัน 1M ไม่ได้ | fallback `sagg_dev` บน global memory ใน A6, verify ในเครื่องที่ 512K และ 1M ก่อนเปิด VM |
| prefill/PPL ที่ 1M กินงบเวลา Stage D | session แยกและเพดานของตัวเอง 7 CU / 3.5 ชม.; หน้าต่าง PPL fix 4,096 token; หยุดที่ความยาว context ที่เสร็จล่าสุด |
| ดาวน์โหลด `Qwen4-35B-A3B` ~25-28 GiB กิน disk/เวลาบน L4 | D2 อาจรันใน L4 session ใหม่ที่สะอาดแยก (D1/D3 ก่อน หยุด VM แล้วเปิดใหม่สำหรับ D2); A7 ตรวจ `qwen4_moe` ในเครื่องก่อนดาวน์โหลด |
| `llama.cpp` fork โหลด architecture GGUF `qwen4_moe` ไม่ได้ | ด่าน A7 ก่อน session; pull/rebase upstream `qwen4_moe` support และ verify adapter SFA16 ใหม่ก่อนเปิด Stage D |

---

## 10. นิยามของ "เสร็จ"

- Stage A: ทั้งเจ็ด geometry ผ่าน `SELFTEST` + `STRESS` ในเครื่องที่ 0 CU พร้อม regression byte-identical, การตรวจ
  0 การดัก SWA, fallback `K2b` 512K/1M ของ A6, การรองรับ engine `qwen4_moe` ของ A7 และ hook A8 KV-ECC (binary เดียว
  รันทุกแขน, bit-identical เมื่อไม่ตั้ง flag, burst ที่ปลอดภัยกับ CUDA Graph, zero-alias ที่ `sel=512`, halo dedup,
  `dkv_set_ecc_config(...)`) ที่ verify ในเครื่อง
- Stage B: ชุด 3 โมเดลรันใน L4 **session เดียว**, ดึงผลแล้ว, หยุด VM แล้ว, รายงาน gate G1-G9 ต่อโมเดล
- Stage C: C1-C4 วัดครบหรือเลื่อนออกอย่างชัดเจนพร้อมเหตุผล; C5 ระบุเป็น Phase 4b
- Stage D: verify fallback `K2b` เกิน 262K ในเครื่อง; L4 session แยก export `curves-1m.csv` + `curves-1m.json` ครบทั้ง
  แปดความยาว context บน D1, D2 และ D3 พร้อม `L_break` ที่แน่นอนหรือ "ไม่เสื่อมถึง 1M" ตามจริง และรายงาน G10/G11
  โดยวัด 5 แขน DKV ด้วย single-prefill + in-process switching (§5) ไม่ใช่ prefill เต็ม 5×
- รายงาน, ledger และ docs ที่ sync ถูก merge พร้อม label และ CU จริง
- บันทึกยอดคงเหลือสุดท้ายบน `colab-b` และไม่มี VM ถูกทิ้งไว้ให้ทำงาน
