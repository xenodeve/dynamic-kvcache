# DONE — Agent Session Log

> Newest entry on top. One dated `##` heading per shipped unit so an agent can jump to one.
> When this crosses ~a few hundred lines or a phase closes, move older entries to
> `DONE-archive-<period>.md` and leave a redirect line here.

---

## Engine re-pinned to ba903a7d1: opt-in refine cache, 64K decode 71.5 -> 47.4 ms/token, kept opt-in on mem_total (2026-12-19), #241

**Goal:** cut the PCIe copies of the default controller (D7d: 30.5 of 53.7 ms/token at 64K) by keeping reused refine
units on the device.

- **Engine (fork PR #12).** `LLAMA_DKV_REFINE_CACHE` (`off`, one share, or one share per DKV layer) keeps a unit-keyed slot pool per
  layer and KV head; `dkv_k_cache_assign` runs between K2b and K3, K3 copies only the misses, overflow uses the shared
  ring. Unset is byte-for-byte the old path. A failed allocation logs and runs without the cache.
- **Validated.** PREREG-C241 C1-C4: output identical to the cache off at 16K, 64K and 128K for every arm, overflow
  identical, ENOMEM logged; knee p75 (64K −33.7%, 16K −19.1%, 128K −39.0%). Re-gated on the final build `6d7964860` at
  16K (unset == off, C1, C2, C3, C1 under exact prefill). Pin tests red then green; the patch applied to upstream gives
  tree `99323ca9`.
- **Reviews.** code-review: the cache was allocated before the exact store and the controller's buffers, which decline
  on failure → moved last. scrutinize: `dkv_free` synced a stream it had already destroyed and leaked the cache → fixed.
- **Not adopted as default.** +0.107 of dense f16 KV gives computed `mem_total` 0.660 / 0.630 at 64K / 128K, above
  #114's 0.60. The first tally divided every cell by the 128K KV (dense_frac too low at 16K / 64K); corrected before
  posting.
- **Not covered.** A device-vs-reference slot parity test; a rollback-mid-decode cell with the cache on; the cache in
  `DKV_STATUS`; other machines.

## Engine re-pinned to de73dd632: K2b sorts once under the controller, decode 83.1 -> 72.3 ms/token at 64K (2026-12-19), #241

**Goal:** cut the default controller's decode cost (#241) without changing a single output byte.

- **Where the cost was (D7d, PC, 64K).** With the refine store in VRAM (`LLAMA_DKV_REFINE=vram`, byte-identical) the
  controller decodes at 52.6 ms/token against 83.1: the PCIe copies are 30.5 ms/token, 57% of the ctrl - off gap (53.7).
  The other 23 ms is on-device, and K2b's serial picks were about 12.9 ms of it (traced). `REFINE=vram` is a ceiling
  row only: it puts the +4-bit tier in VRAM and breaks the SFA16 design point.
- **Engine (fork PR #10).** Under the controller K2b bitonic-sorts the eligible units once instead of one block-wide
  argmax per pick; the walk keeps the same float adds and stop rule. Serial picks stay for the coverage curve, NaN or
  negative aggregates and a failed `ctrl_sort` allocation.
- **Validated.** PREREG-K2B on `1681a5cea` vs `a3658e7c5`: per-token byte-identical at 16K and 64K, with
  `SEL_UNITS=768`, and serial vs sorted; decode at 65537 83.14 -> 72.34 ms/token. Pin tests red then green; the patch
  applied to upstream gives tree `24dcf64c`.
- **Not covered.** Other lengths and machines; a synthetic tie test; the silent `ctrl_sort` allocation failure. The
  rest of #241 (PCIe copies of every refined unit each step, K4a) is open; `dkv_k_dequant_history_f16`'s extra time
  under nsys was a tracing artefact (untraced prefill equal, 112.65 vs 112.71 s).

## Engine re-pinned to 7594a4469: the default controller falls back to the fixed K when its ring does not fit (2026-12-19), #239

**Goal:** a default context that runs short of VRAM keeps running DKV instead of declining to dense.

- **Engine (fork PR #9).** On `DKV_ENOMEM` for the default controller's shared ring, `dkv_init` is retried once with the
  fixed K plan when that ring is smaller (about 64K tokens and up); DKV_STATUS `ctrl_fallback=fixed_k`. An explicit
  `LLAMA_DKV_SEL_CTRL` never falls back. A failed controller buffer declines as `ctrl_alloc`.
- **Runner.** `phase4/paper/run.py` refuses an SFA16 row whose DKV_STATUS names `ctrl_fallback`.
- **Validated.** Policy tests 8283142 checks, 0 failures (5 new, red first); PREREG-B239 G1-G3 on `a3658e7c5`: the
  injected fallback is byte-identical to `SEL_CTRL=off`, the default byte-identical to `04a141260`, an explicit setting
  declines. Pin tests red then green; patch applied to upstream gives tree `790b6901`.
- **Not covered.** The real free-VRAM pre-check (the gate injects the failure); the fixed-K core is rebuilt for every
  new context after a fallback. Decode cost is #241 (D7: K3 copies every refined unit each step).

## Engine re-pinned to 04a141260: the refine-count controller is the SFA16 default (2026-12-18), #227 D6

**Goal:** the refine count follows the attention data and the context by default, not a fixed 128 (developer ruling,
[#227](https://github.com/xenodeve/dynamic-kvcache/issues/227#issuecomment-7842554987)).

- Fork PR xenodeve/llama.cpp-dkv#8 merged as `04a141260` (tree `437c9685` = the gated `2b498890e`); `pin.json`,
  `phase4-rev4-227e.patch`; `8b8e81079` kept as history. Default = `ctrl` `0.92,1.79,0.5717,0.9`;
  `LLAMA_DKV_SEL_CTRL=off` = the old fixed K 128 / ring 512.
- Evidence: PREREG-D6 G1–G4 byte-identical (16385, 65537; RTX 5060 Ti); D5 held-out quality (`docs/benchmarks.md`).
- The paper runner proves the controller per row (`LLAMA_DKV_SEL_CTRL` in `PROVEN_KNOBS`, DKV_DIAG `ctrl=`), or
  every default SFA16 row would have been refused as `sel_mismatch` on this pin.
- Open: #239 (short-VRAM fallback), decode cost, quality at 16K/32K and above 128K (LANTA closed).


## Engine re-pinned to e1e3b7690: refined prefill + K2a umax fix (2026-12-11), #188

**Goal:** pin the engine whose SFA16 no longer prefills over a 3-bit-only history (DKV-29) and whose decode selection
matches its CPU reference (DKV-30).

- Fork PR xenodeve/llama.cpp-dkv#2, fork `main` fast-forwarded `3fabecc49` → `e1e3b769`; `pin.json`,
  `phase4-rev4-188.patch` (tree after apply `009128c2` = fork tree), the old rev 4 pin kept as history.
- Evidence (#188 ledger B25–B32): ablation `LLAMA_DKV_PREFILL=3bit LLAMA_DKV_UMAX_FIX=0` == `3fabecc49` field for
  field on the pilot rows (3 docs, 16/32/64K, 4B and 8B); default == diag build at 16/32/64K; K2 selection ==
  `cpu_select` with the fix at 4K/32K/64K (old kernel 84–96% of the IDs); pin gate GREEN; 64K needle 3/4, the same
  miss as dense f16. Pilot KL (3 docs, pooled, not paper-grade; #182 is): SFA16/q8_0 4B 1.11/1.18/1.25, 8B
  0.77/0.75/0.92 at 16/32/64K.
- Open: permanent multi-tile selection gate; the standalone `dkv_core/` still has the defect; split the paper
  ablation arm into one knob per arm.


## Phase 4 suite versioned and the DKV engine fork pinned (2026-12-10), PR #181 (merged `8b633d8`, closes #180)

**Goal:** put the Phase 4 measurement stack in the repo so a clone alone can rebuild what the runs used.

**Shipped:**
- `phase4/`: `run_vm_suite.py` (rev 3), `setup_and_build.sh`, `aggregate_phase4.py` and the 13 `plan-w*.json`, imported
  byte-identical (blob equality checked with `git hash-object --no-filters`); `.gitattributes` keeps `phase4/*.sh` LF
  and the CRLF plans `-text`. Four ruff findings cleared, lint only.
- `third_party/llama.cpp-dkv/`: `pin.json`, `README.md` and `phase4-rev3.patch` pin fork `xenodeve/llama.cpp-dkv`
  `phase4-rev3-source` @ `4069ba2` (upstream `agentionai/llama.cpp` @ `dc255f2`). Applying the patch gives tree
  `4c332ff`, equal to the fork commit's tree. `tests/cpu/test_phase4_pin.py` went red, then green.
- Verify now lints `phase4` (`.claude/t4.json`, the CI `test` job, `CLAUDE.md`).

**Found on the way:** the Phase 4 tarball `c0b45a97…` matched no commit. It was engine `4954c77` plus uncommitted edits
in six files, packed CRLF; `phase4-rev3-source` records it, equal file by file with CRs stripped. **Corrected after
merge (#182, `docs/ERRATA.md` DKV-28):** the pin is the source of the L4 Wave 2/3 runs only, not of every Phase 4
number. Wave 1 built from tarball `29bfb335…` (an earlier, superseded `p4b1` build used `2fed9f2e…`) and is unpinned, and the local rows are `201a347`.

**Open (#182):** suite rev 4, the engine fixes in the fork (DKV-24 chunk-prefill fix, shift guard) and the moved pin,
a binary/GGUF/pin id in every row, then the paper-grade re-measure.

---

## Phase 4: cross-architecture SFA16 on Colab L4 — what holds, what fails, and the quality-first split (2026-12-09), branch `feat/phase4-report`

**Goal:** run the three-model L4 matrix on the memfix build (`afbd83d`), report every pre-registered gate
honestly, and stop spending effort on anything that trades quality for speed. Full bilingual report:
[`docs/reports/2026-12-09-phase4-cross-arch-colab-l4.md`](docs/reports/2026-12-09-phase4-cross-arch-colab-l4.md);
decision record [`docs/adr/0004-quality-first-latency-and-dispatch.md`](docs/adr/0004-quality-first-latency-and-dispatch.md);
gate amendment in the Phase 4 plan §6; new ERRATA rows DKV-21/22/23.

**Measured (Colab L4 `sm_89` 22.5 GiB; RTX 5060 Ti `sm_120` locally; suite `run_vm_suite.py` rev 3):**
- **B2 Llama-3.1-8B is the model where the design's regime is reached:** SFA16 decode overtakes `f16`
  between 32K and 65K and `q4_0` by 65K (131K: 14.07 vs 9.39 / 9.63 tok/s; 262K: 9.02 vs 5.02, `f16` and
  `q8_0` OOM), peak VRAM drops below `q4_0` from 131K (9,328 vs 9,934) → **G5a and G5b pass**.
- **B3 Gemma-3-12B:** G5a pass (131K 18.58 vs 14.57), G5b fail by 1.7 % (vs `q4_0` 18.89), **G7 fail**
  (SFA16 PPL above both dense references at 16K/65K/131K), needles equal dense to 65K with plain SFA16 but
  the KV-ECC arms lose 1–2 of 4 needles at 65K.
- **B1 Qwen3-14B:** G5b pass (131K 6.70 vs 5.64), G5a fail (65K 9.78 vs 12.66), G4 fail below ~100K; the
  only arm that completes 131K (`f16` OOM) and the strongest prefill (128 vs 110 tok/s).
- **Local Blackwell 8B crossover:** ≈75K vs `f16`, ≈91K vs `q4_0`; that measured row seeds the dispatch.
- **Quality bar not reached where it matters:** SFA16 PPL sits above `q4_0` on B3 (G7 fail), and the
  B1/B2 ladders were cut before their dense arms, so their 65K needle loss is recorded as **unattributed**,
  not as a result. KL vs E2 `q8_0` — the project's actual worth-it bar — is still unmeasured by this suite.
- **Engine work landed in the fork (default-off, verified):** `LLAMA_DKV_AUTO`/`MIN_CTX` context dispatch and
  `LLAMA_DKV_REFINE=vram` (byte-identical; +0 % / +0.6 % / +4.1 % decode at d0/4K/16K, `ERRATA DKV-22`), plus
  a fix for a **pre-existing** core-reuse abort (`ERRATA DKV-23`). Adaptive Top-K was **rejected** on the
  developer's quality-first instruction and `pages_per_sel = 128` is frozen.

**Open:** B1/B2 dense-control ladder (`p4b1q` running), D1 1M curves (driver stall), D2 Qwen4-35B (model load
fails), C1 multi-slot (refused by design), `docs/benchmarks.md` + ledger sync for Phase 4.

**Corrected (#182, 2026-12-10):** the ≈75K/≈91K crossover is withdrawn: no `f16` crossover is measured and the `q4_0`
one lies between 65K and 131K (`docs/ERRATA.md` DKV-27); B3's G5b is indeterminate at n = 1, not a fail; the B1/B2
65K needle loss is the adapter bug of DKV-24, not a property of SFA16; `p4b1q` finished as an SFA16 ladder repeat,
and the dense control is `p4b1d`; Wave 1 is unpinned and the local rows are `201a347` (DKV-28). Every rev-3 row
is superseded by the #182 re-measure.

---


## Phase 3: Tensor-Core K2 roofline + llama.cpp runtime + dual-GPU showdown (2026-12-08), branch `feat/phase3-k2-roofline`

**Goal:** break the K2 compute wall with tensor cores, make the llama.cpp SFA16 runtime practical at long
context (32K-chunked prefill + exact CUDA Graph default-ON), and re-run the full dual-GPU showdown. Full
bilingual report:
[`docs/reports/2026-12-08-phase3-roofline-dual-gpu-showdown.md`](docs/reports/2026-12-08-phase3-roofline-dual-gpu-showdown.md);
Phase 3 section added to `docs/benchmarks.md`; ledger Track 3c updated.

**Measured (GPU 0 = RTX 4070 SUPER `sm_89` 12 GB, GPU 1 = RTX 5060 Ti `sm_120` 16 GB; Qwen3.5-4B Q4_K_M,
`-ngl 99 -fa 1`, multi-arch `89;120`, CUDA Graph ON in SFA16 mode):**
- **Roofline, then breakthrough:** coalesced streaming of the true **881 MB @ 131K = 1.63 ms = 540 GB/s (DRAM
  roofline)**; the wall was scalar fp32 arithmetic (10.18 ms), broken by **32 `mma.m16n8k16` calls per unit**
  (with a B-columns-4..7 residual, ~fp22), a **1-cycle `0x6400`/`__hsub2` 3-bit→FP16 register unpack**, an
  **8-warp prologue split (60 % → 13 %)**, and **MMA D-fragment layout + on-chip unit-major K repack +
  `K4_SPLITS=32`**.
- **Unified dkv_core @ 131K:** K2 **12.27 → 10.52 → 5.50–5.88 ms (−52 % vs Phase 1, −44 % vs Phase 2)**; 8-layer
  decode **6.58–7.02 ms (up to 707× the naive 4,658 ms)**, **0 spills on `sm_89` and `sm_120`**. SELFTEST PASS
  (K2 512/512 exact, K4 rel 7.53e-6), STRESS PASS (Q4 flat-diffuse cos 0.9717–0.9721, rollback 0.000e+00).
- **llama.cpp runtime:** **32K-chunked FP16 `k_hist`/`v_hist` with a fixed 128 MiB cap regardless of `max_ctx`**
  (FP16 tail/sink/staging/shift_tmp, `DKV_K1_PAIRS=32`, online-softmax LSE combine); **exact CUDA Graph
  default-ON** via device-side `dkv_dev_meta` (`cudaMemcpyAsync` before replay).
- **RTX 4070 SUPER (tok/s):** pp4096 **5,633**, tg64@d0 **87.1 (+37 %)**, pp24000 **4,785**, @24K
  **3,709 / 70.8**, @65K **2,810 / 64.8**, @131K **1,837 / 54.75 (+28.5 % vs Phase 2; beats dense f16 53.1)**;
  peak VRAM @131K **6,755 MiB = 4,895 MiB attributable**, lower than q4_0's 6,996 MiB.
- **RTX 5060 Ti (tok/s):** pp4096 **4,461**, tg64@d0 **97.2**, pp24000 **3,785**, @24K **3,144 / 73.5**, @65K
  **2,303 / 61.8**, @131K **1,553 / 51.28 (+63 % vs Phase 2; beats both f16 49.4 and q4_0 50.8)**, @262K
  **942.5 / 38.64 (+76 % vs Phase 2; f16 31.6 +22 %, q4_0 33.9 +14 %, q8_0 35.3 +9.5 %)**. Peak VRAM
  (0 MiB idle) @131K **4,790 MiB** (−132 MiB vs q4_0, −2.89 GiB vs f16); @262K **5,640 MiB** (−1,074 MiB vs
  q4_0, −3.05 GiB vs q8_0, −6.0 GiB vs f16).
- **Correctness / needles:** smoke `-n 64` Graph ON == Graph OFF == dense f32-KV byte-identical (SHA
  `68264f56…`); 220-token cross-encode ON == OFF byte-identical across the 1152-token boundary
  (`5375c3b1…` / `D1CAD9FE…`); needles **3/3 PASS** — 24K ZX-4471, 65K QK-8829 (multi-chunk), 131K MV-3194 (4+ chunks).
- **Honest headroom:** the remaining **~3.6 ms above the 1.9 ms streaming floor** in K2 is 3-bit unpacking +
  Pass 2 A-operand construction at 2 blocks/SM (47.4 KB smem); further gains need a **4-bit aligned format** or a
  **multi-slot / 14B–32B Phase 4** scale-up.

**Scope:** `dkv_core/` and this report land on `feat/phase3-k2-roofline`; the external llama.cpp fork changes stay
in the local `wt-llamacpp-dkv` (`feat/dkv-sfa16`).

**Next:** 4-bit aligned format or Phase 4 multi-slot scale-up to attack the K2 arithmetic residual; state restore.

**Verified:** `sh scripts/check-docs.sh` → ok; `uv run ruff check phase0 phase1a tests` → clean. Docs only;
nothing committed (per instruction).

## Phase 2: dkv_core kernel wins + llama.cpp dual-GPU showdown (2026-12-08), branch `feat/phase2-k1-batch-k2-roofline`

**Goal:** record the Phase 2 kernel results and the full dual-GPU llama.cpp comparison. Full bilingual report:
[`docs/reports/2026-12-08-phase2-llamacpp-dual-gpu-showdown.md`](docs/reports/2026-12-08-phase2-llamacpp-dual-gpu-showdown.md);
Phase 2 section added to `docs/benchmarks.md`; ledger Track 3c updated.

**Measured (GPU 0 = RTX 4070 SUPER `sm_89` 12 GB, GPU 1 = RTX 5060 Ti `sm_120` 16 GB; `agentionai/llama.cpp`
`dc255f2`, Qwen3.5-4B Q4_K_M, `-ngl 99 -fa 1`, multi-arch `89;120`, CUDA Graph OFF in SFA16 mode):**
- **dkv_core 8-layer decode: 11.71 ms/token @ 131K — under 12 ms, 398× vs naive 4,658 ms.** Batched K1 prefill
  (`dkv_prefill_encode_batch` + `c->k1_scratch`): 64 pairs **35.55 → 1.196 ms (29.7×, byte-identical 64/64)**.
  K2 fused dequant at `__launch_bounds__(256,2)`: **12.27 → 10.52 ms @ 131K, 0 spills**. All
  `cudaFuncSetAttribute` in `dkv_init`; SELFTEST PASS, STRESS PASS.
- **RTX 4070 SUPER SFA16 (tok/s):** pp4096 **5,673** (99.8 % of q8_0), pp24000 **4,683** (+68 % vs Phase 1,
  93 % of q8_0), pp512@131K **1,904** (+144 %, 85 % of q8_0), tg64@131K **42.6**; peak VRAM @131K **8,168 MiB**
  (−1.6 GiB vs f16).
- **RTX 5060 Ti SFA16 (tok/s):** pp4096 **4,410**, pp24000 **3,749**, pp512@131K **1,355**, pp512@262K **792**
  (85.7 % of q8_0), tg64 **31.4 / 21.9**. Peak VRAM **5,224 MiB @131K** (−2.4 GiB vs f16) and **6,584 MiB
  @262K** — lower than q4_0, −2.1 GiB vs q8_0, **−5.1 GiB vs f16** (shared per-layer history removed the P2-B
  13,734 MiB regression).
- **Correctness:** smoke byte-identical to dense f32-KV; needle ZX-4471 at 24,019 tokens (50 % depth) recalled;
  4 prefill bugs fixed in P2-B (2-D KV-head launch, F16 strides, cell-major V, gather row stride).
- **Blocker (honest):** CUDA Graph default-OFF — per-step `t_end` and the 1-in-128 encode boundary's
  `tail_start`/`n_units` are by-value with host-side grid dims, so a replay across an encode uses a stale
  history length. Device-side pointers are the next item to close the remaining decode gap.

**Next:** CUDA Graph exact-capture (device-side step args), then the remaining decode gap.

**Verified:** `sh scripts/check-docs.sh` → ok; `uv run ruff check phase0 phase1a tests` → clean. Docs only;
nothing committed (per instruction).

## Phase 1: byte-identical dkv_core (SFA16) into llama.cpp, E2E on RTX 4070 SUPER (2026-12-08), branch `docs/phase1-llamacpp-sfa16-4070s`

**Goal:** record the engine-agnostic portability result — the same `dkv_core/{dkv_core.h,dkv_internal.h,
dkv_kernels.cu}` (SHA-256 identical) plugged into `agentionai/llama.cpp` @ `dc255f2` (`feat/dkv-sfa16`,
env-gated `LLAMA_DKV_SFA16=1`, dense modes untouched). Full bilingual report:
[`docs/reports/2026-12-08-phase1-llamacpp-sfa16-4070s.md`](docs/reports/2026-12-08-phase1-llamacpp-sfa16-4070s.md);
Phase 1 section added to `docs/benchmarks.md`; ledger Track 3c updated.

**Measured (label: RTX 4070 SUPER `sm_89` · `agentionai/llama.cpp` `dc255f2` · Qwen3.5-4B Q4_K_M, GPU 0 only,
CUDA Graph OFF in SFA16 mode, `-ngl 99 -fa 1`):**
- `llama-bench` SFA16 vs dense f16/q8_0/q4_0 (same session, tok/s): pp4096 @ d0 **3,665** (f16 5,871);
  tg64 @ d0 **75.7** (94.1); pp24000 @ d0 **2,782**; pp512 @ d24576 **2,011** / tg **65.4**; d65536
  **1,216 / 52.3**; d131072 **781 / 45.5** (f16 2,418 / 53.1). SFA16 is the slowest prefill arm (K1 encode +
  fp16 history materialisation) and ~86 % of dense f16 decode at 131K.
- Peak GPU 0 VRAM @ d131072: SFA16 **7,638 MiB** vs dense f16 **9,768 MiB (−2.1 GiB)** vs q8_0 8,024 vs q4_0
  6,996 — despite the ~538 MiB Phase-1 shared FP16 prefill-history buffer. dkv core adds ~871 MiB base VRAM +
  1 GiB pinned host refine store (zero-copy).
- Accuracy: exact decode probe **~2e-6 max abs err** vs host exact attention, deterministic; smoke matches
  dense f32-KV bit-for-bit behaviour; 2 bring-up bugs fixed (private-stream vs compute-stream ordering;
  `rope -> set_rows` fusion disabled while adapter is active).
- Remaining gap vs dense FA at 131K (~3.2 ms/token): CUDA Graph OFF **~2.6 ms/token** + K2 shadow scan
  **~12.3 ms/token** (O(L) ground term) + K1 encode during deep prefill (~21 s per full 131K pass).

**Next:** CUDA Graph capture (the clearest removable decode cost), state restore, K2 roofline (ncu/nsys).

**Verified:** `sh scripts/check-docs.sh` → ok. Docs only; integration not committed (per instruction).

## Phase 0 finalized: full 24K/65K/131K E2E + scientific characterization (2026-12-08), branch `feat/phase0-dkv-core`

**Goal:** fold Workers 11 (stress suite) and 14 (full E2E) into the final report and docs — Parts 3 and 4 of
[`docs/reports/2026-12-08-phase0-dkv-core-strata-4070s.md`](docs/reports/2026-12-08-phase0-dkv-core-strata-4070s.md),
synced to `docs/benchmarks.md`, `docs/OPEN-WORK-LEDGER.md`; `dkv_core/` packaged (build artifacts git-ignored,
`WORKER11 FIX` tags cleaned to `Fix #159-a/b`).

**Final numbers (RTX 4070 SUPER `sm_89` · Strata-xeno `7a6400b01` · Qwen3.5-4B NVFP4, GPU 0 only):**
- Full sweep completed after batched prefill + parallel K4 tail: prefill 24K **1,782.7 tok/s** (1.59× int8),
  65K **1,364.3 tok/s** (3.29×), 131K **935.9 tok/s** (4.92× int8, 4.68× q4_0); decode 58.43/46.78/34.66 tok/s;
  VRAM 8,257/8,786/9,807 MiB (~880 MiB less than int8 at 131K). Smoke still bit-identical to int8.
- 8-layer decode totals **2.16 ms @ 4K → 22.26 ms @ 262K** (14.07 @ 131K = 331× the naive 4,658 ms);
  K4 exact-tail split-K 4.2–7.5 → **1.0–1.6 ms**. Bugs fixed: #159-a, #159-b + 2 batched-prefill launch bugs.
- Characterization: 4K–262K all fit on 12 GB; endurance p50 **4.32 ms/tok**, 0 NaN/Inf, rollback max abs diff
  **0.000e+00** at all 4 depths; breakdown knee between 4K and 16K (3-bit shadow error dominates); sparse-drop
  collapses on diffuse attention (cos −0.024) where SFA16 holds **0.971**.

**Next:** CUDA Graph capture (the 131K decode gap vs int8), K2 roofline (ncu/nsys).

**Verified:** `sh scripts/check-docs.sh` → ok; `uv run ruff check phase0 phase1a tests` → 0 errors;
`uv run pytest -q tests/cpu` → all pass. No commits in this packaging pass (per instruction).

## Phase 0: dkv_core kernels + Strata-xeno `--kv sfa16` E2E on RTX 4070 SUPER (2026-12-08), branch `docs/phase0-4070s-results`

**Goal:** record the measured Phase 0 results on the live card. Full bilingual report:
[`docs/reports/2026-12-08-phase0-dkv-core-strata-4070s.md`](docs/reports/2026-12-08-phase0-dkv-core-strata-4070s.md);
Phase 0 section added to `docs/benchmarks.md`; ledger Track 3c updated.

**Measured (label: RTX 4070 SUPER `sm_89` · Strata-xeno `7a6400b01` · Qwen3.5-4B NVFP4):**
- dkv_core: naive 4,658 → 16.00 ms/tok at 131K (291×); K1 13.18 → 0.67 ms/tile (20×, determinism 10/10); K4
  183.6 → 1.19 ms (154×); K3 zero-copy PCIe 0.05–1.46 ms; 0 spills / 0 warnings; SELFTEST PASS. 12 ms target
  NOT met at 131K — the K2a gap is the open roofline item.
- E2E `--kv sfa16`: 3 real bugs fixed; short prompt bit-identical to int8; 4K/16K/24K sweep done; 24K endurance
  49.7 tok/s PASS; 65K/131K VRAM 8,833/9,700 MiB (~1 GB less than int8) but honestly killed at a 300 s prefill
  cap (one dkv_decode_step per token, CUDA Graph OFF — not measured to completion).
- Memory confirmed on hardware for the first time: sfa16 KV 0.89 GiB VRAM + 1.00 GiB pinned RAM = 1.89 GiB vs
  int8 2.06 GiB all-VRAM.

**Next:** batched prefill, CUDA Graph capture, K2 roofline (ncu/nsys).

**Verified:** `sh scripts/check-docs.sh` → ok. Docs only; no commits in the underlying work yet.

## Top-level docs synced with the latest results (2026-12-06), branch `docs/sync-latest`

**Goal:** #140. README, CONTEXT, CLAUDE, PRODUCT, the RFC status line, the ledger and the vault no longer say "nothing measured". They lead with the common-convention number: A16's median KL is 1.064× plain `q8_0`. `docs/benchmarks.md` gains the Phase 0 replay section (#126, #127). The ledger gains Track 3c for #131, #132, #133 and #137.

## #134 merged: #131's harness, late refine and the A20 residual on A16 (2026-12-06), `d7c36d7`

**Goal:** #131. Adds A16L, A16R and A16LR, the Eq. 8 miss path, `verdict_131` (KL/E2 ≤ 1.5, E2S reported), `kl_topk`, the flip rate, and the `_kl_flip_s2` reference renormalisation. The GPU run is queued on Colab.

## Measurement strictness recorded (2026-12-06), PRs #136 (`ff17407`) and #138 (`4c6968f`)

**Goal:** #135. `docs/measurement-strictness.md` lists 8 stricter and 6 more lenient axes, with each number in the common convention. #138 fixed #136 forward: `mem_total` stays a gate, and easier primary bars are re-registered. #136 was merged before the reviewer saw its final head, which is a process skip.

## #127 Hot / Warm RAM cache (2026-12-06), PR #130 `278f0e0`

**Goal:** #127. The pick is 80 Hot Pages with coalesced reads: p95 9.54 ms per token against an assumed 12.2 ms, `mem_total` 0.2704. Cross-layer prefetch was disqualified, not measured.

## #126 NVMe replay microbenchmark (2026-12-06), PR #128 `300e9d6`

**Goal:** #126. A16's p50 is 4.69 ms per token at R = 80 on held-out, against 12.2 ms. Its p95 is 28 ms, from many 12 KB reads. That led to #127.

## #121 held-out gate PASSED (2026-12-06), branch `docs/121-heldout-result`

**Goal:** #121. DKV passes Phase -1A on 18 LongBench v2 held-out rows at harness `8c7c16f`.
- Primary A12 (NVMe tier, C = 48): 18 / 0 vs E3S, KL/E2 1.338, misses 3.80.
- S1: A16 at C = 64 is the design, KL 1.126x E2S, VRAM 0.2440, NVMe `mem_total` 0.2525.
- S2: A20 is non-inferior, with 41% less I/O.
- 64.65 CU over 3 sessions. Readout #121 c7442819134.

## #113 results recorded in benchmarks (2026-12-05), branch `docs/113-benchmarks`

**Goal:** #113. On 15 long dev rows: no new arm adopted. A12 meets the worth-it bar on the NVMe tier (KL/E2 1.262, `mem_total` 0.2478; RAM tier 0.7657 fails). A16 KL 0.826× A12 but misses 5.60 > G1 at C = 48. A20 tied A12 with 41% less I/O. E2 is not a true floor (it quantises sink and tail); E2S runs in #121. Readout #113 c7435947542, addendum c7435991112. 36.07 CU, Colab A100-80.

## #108 readout recorded (2026-12-05), branch `docs/108-readout`

**Goal:** #108. A12 vs E3S on 18 long-context rows (T 64-131K): 18 wins / 0 losses, median KL ratio 0.384; Design C = 48 (decision-bin misses 4.35, `vram_frac` <= 0.2394 computed). Readout: #108 c7427185959. 15.09 CU on Colab A100-80.

**Shipped:** `docs/benchmarks.md` (summary row, A12 paragraph, #108 section, not-yet-proven rows), `docs/ERRATA.md` DKV-12 update (C = 48 re-chosen by #108's rule), ledger row.

**Verified:** `sh scripts/check-docs.sh` -> ok. Docs only.

## The worth-it bar recorded for every agent (2026-12-05), branch `docs/114-worth-it-bar`

**Goal:** #114. The developer's bar: KL near dense q8_0 (E2, median ratio ≤ 1.5), VRAM below q4, and total memory (VRAM + RAM) ≤ 0.60 of bf16. A12's full q8_0 RAM copy (`mem_total` ≈ 0.80) fails it.

**Shipped:** the bar in `CLAUDE.md` (North star), `PRODUCT.md` (EN, TH), the Phase -1A plan's goal, `docs/benchmarks.md` (method: `mem_total`, E2 comparator) and the vault note `total-memory-bar`. It is registered for the next round on #113 Amendment 1, which adds A20 (residual refine, `mem_total` ≈ 0.58).

**Verified:** `sh scripts/check-docs.sh` → ok. Docs only.

## #108 PR 2: GPU prefill check, the Design C cause, CAP_LONG 25,000 from the pilot (2026-12-05), branch `feat/108-pr2-prefill-check`

**Goal:** #108. This PR addresses the #109 review's majors and sets CAP_LONG from the pilot. The pilot readout is #108 comment 7420045137.

**Shipped:**
- **The prefill check in `ablation-long-smoke`** (`--prefill-check 16000`, `ablation.prefill_check`):
  - It compares the chunked prefill (chunk 2,048) with the one-shot one on the real GPU kernels, before any replay.
  - **Gate (after the #112 review):** k_pre and v at the first full-attention layer (L3) ≤ `PREFILL_CHECK_TOL` = 0.15, and the first linear layer's (L0) final recurrent state ≤ `PREFILL_CHECK_STATE_TOL` = 0.02. Calibrated on a tiny model with the real Qwen3.5-4B decay (A_log / dt_bias fixture at 851bf6e): the first gate missed a recurrent-only carry fault (M5) because the old tiny model forgot its state within a token. L7 is printed only; the mask fault (M2) is covered by the CPU bottom-right-causal test. Every linear layer's state rel is in prefill_check.json.
  - **Where the tolerances come from:** CPU bf16, the real-decay tiny model, 12 cases; window [4× max noise, 0.25× min of M1, M3, M4, M5]: k_pre L3 [0.048, 0.213], v L3 [0.056, 0.191], recurrent L0 [1.1e-6, 0.0295]. CPU noise is a lower bound on GPU noise, so a GPU failure is fail-closed (one smoke session).
  - **Not gated (printed):** every full layer's k_pre/v, every linear layer's recurrent and conv state, and the logits.
  - **On failure:** the stage stops with exit 3 and writes no `.ok`, so `ablation-long` cannot run.
- **`_lines_108`:** "Design C: none" now names its cause, either rule 1 not met or no C passing rule 4. Rule 6 prints only in the second case.
- **A longbench2 `report.json`** no longer carries #103/#105's `verdict`.
- **The one-shot prefill** keeps its last logits. KV is unchanged.
- **README notes:**
  - C 224 and 256 can never pass rule 4 at T ≤ 131,072; 192 is the largest C that can. A test pins this.
  - `datasets` downloads the held-out bytes, but only `_id` is read from them.
  - `--pulled` must list every resume pull.
- **CAP_LONG = 25000** in every stage of `plan-long-gen-118.json` and `plan-long-gen-72.json`:
  - At 118K it does not bind: the cap is 13,072.
  - At 72K the context bin ends at 96K, so the cap is 24,000 plus 1,000 tokens for the answer.
- **Pilot, measured:** 27.9 min, 6.10 CU, gate 4/6, peak 57,086 MiB at batch 6, A100 80 GB, f9b0c63.

**Validation:**
- **Red then green** for every item. The README item 3 test pins existing behaviour, so it was green when written.
- **Mutants:** M1 (no cache carry), M2 (top-left mask) and M3 (DeltaNet state zeroed) each stop the check.
- **Review:** independent; its should-fixes land as follow-up commits.
- **Checks:** ruff, `pytest -q tests/cpu`, check-docs and `bash -n`.
## `docs/benchmarks.md`: every Phase -1A measurement and the state of each arm (2026-12-05), branch `docs/110-benchmarks`

**Goal:** #110. The proven results lived only in issue comments (#48, #99, #101, #103, #105). One file now holds them, with their setup, and says which arm stands.

**Shipped:**
- **`docs/benchmarks.md`**, laid out like mip-research's:
  - a summary table, one row per arm ever registered (E1-E7, E1b, E3S, A1-A14, A6b, A6q), with its best result, n and comparator, and its status;
  - the method: the replay, the sign test vs E3S and the early cut, the E1b noise floor (within-session only), the ring-buffer miss simulation and G1, `vram_frac` and the q4 line, the build label;
  - results per round (#48's dev reading, #99, #101, #103, #105), each with its registered rule, verdict, numbers, harness commit and card; #108 as rule only, pending;
  - what is not proven: A12 below q4 at 128K (#108), plan G on held-out (#54, #55), Phase 0.
- **Pointers** from `README.md` (both languages), `CLAUDE.md` (repo layout) and `Obsidian-dynamic-kvcache/Home.md`, and a ledger row.

**Validation:** every number links to the comment it came from and was checked against it; the harness commits and cards of #48's dev reading, #101 and #103 come from the local run folders' preflight logs, and the file says so. `scripts/check-docs.sh` passes.

---

## Long-context development rows (LongBench v2), chunked replay prefill and the #108 verdict, PR 1 of 2 (2026-12-04), branch `feat/108-long-context`

**Goal:** #108. A12 is settled, but its page-cache size C is not. Misses grow with T, and the VRAM claim is made at long context. This PR builds the pipeline to measure A12 vs E3S, and the LRU misses over a C grid, on development rows at T 64K–131K. The pilot measures the natural thinking length before `CAP_LONG` is set in PR 2.

**Shipped:**
- **The `longbench2` pool:**
  - `zai-org/LongBench-v2` at 2b48e494, split 257 dev / 246 held-out (only `_id` was read);
  - development rows only, and a spy test shows held-out rows are never tokenized;
  - LongBench's official 0-shot template, pinned at THUDM/LongBench 2e00731f, with thinking on;
  - the context middle-truncated in tokens to prompt targets of 72K and 118K.
- **Census gate:** a row also needs `think_end − n_prompt ≥ WINDOW`. The bins are context [64K, 96K) and decision [120K, 131,072], and the first 9 gated rows of each bin in hash order are registered.
- **Chunked replay prefill:** above t0 49,152, in 2,048-token chunks. Below that, the one-shot path is byte-identical.
- **`CACHE_C`:** adds 160, 192 and 224.
- **The #108 verdict:** the smallest C on the decision bin where misses are ≤ 5.05 q8_0 pages and `vram_frac` at the row's own T is < 0.28125, provided A12 wins against E3S on ≥ 13 rows.
- **Colab:** stages `gen-long-pilot`, `gen-long-118` and `gen-long-72` (`CAP_LONG` required, no default), `census-long`, `ablation-long-smoke` and `ablation-long`, with A100 plans that each fit one session.

**Validation:** red then green for each part.
- **Locks:** every lock holds, and `LOCKS_108` pins A6q and A11-A14.
- **Chunked prefill:** matches the one-shot prefill within 1.25e-5 on the tiny model. A spy shows rows below the threshold take the one-shot path.
- **Mutants killed:** the verdict reading 128K, the largest C chosen, all rows used instead of the decision bin, among others.
- **Review:** independent; its should-fixes land as follow-up commits.
- **Checks:** ruff, `pytest -q tests/cpu`, check-docs and `bash -n`.

---

## The q8_0 refine, 3- / 4-bit KIVI shadows A11-A14, A6q and the E1b noise floor (2026-12-04), branch `feat/105-q8-refine`

**Goal:** #105. #103's run found that V at 2 bits is the main error, and that bf16 refine and cache pages are too large for q4 VRAM. So refine and cache the selected pages at q8_0, which brings G1 back to the registered 5.05, and sweep the K and V bits.

**Shipped:**
- **`quant.kivi(k, v, b_k, b_v)`:** K per channel in page groups, V per token in 64-value groups. kivi2, k4v2 and q2g64 are thin wrappers and stay byte-identical.
- **A q8_0 refine of the selected pages** (`AblArm.refine`), the same q8_0 rows as E2. Sink and tail stay bf16.
- **Arms:** A6q (q4 shadow with the q8 refine) and A11-A14 (K/V bits (2,4), (3,3), (3,4), (4,3)). E1b is a separate dense bf16 decode, used as the noise floor.
- **The q8 arms in the report:** their `vram_frac` counts the refine and cache at 8.5 bits per value, and their G1 is the q8_0 page (5.05). The bf16 arms keep 2.685.
- **cache_sim:** C now covers 32, 48, 64, 96, 128 and 256.
- **Report:**
  - the verdict per #105;
  - the noise-floor line: a sign test between arms within 2× of each other is not trusted when E1b reaches ≥ 0.3× E3S;
  - the early cut, with "the run can stop";
  - the V-vs-K attribution lines.
- **README:** the #105 run, with `ARMS=E3,E3S,E1b,A6q,A11,A12,A13,A14` and `--local run-ablation-4`, about 142 min.

**Validation:** red then green for each part.
- **Locks:** every earlier lock holds, and `LOCKS_105` pins A9 / A10 at 411d107.
- **Tests:** numpy bit-match tests for the generalised kivi; the selected rows equal E2's q8_0 rows; a spy shows E1b runs its own decode; vram values pinned by hand. A13 and A14 at C 96 come to 0.28143, just over q4.
- **Review:** independent; its should-fixes land as follow-up commits.
- **Checks:** ruff, `pytest -q tests/cpu`, check-docs and `bash -n`.

---

## KIVI-style shadows A9 / A10, the selection log and the page-cache simulation (2026-12-04), branch `feat/103-kivi-shadow`

**Goal:** #103. #101's run found two root causes. The first is `q2g64`, which groups K per token, so K's outlier channels set the scale for the whole group. The second is churn counted with no VRAM page cache. This slice tests a KIVI-style shadow and models an LRU page cache.

**Shipped:**
- **`quant.kivi2` and `quant.k4v2`:**
  - K per channel in page-aligned 64-token groups, 2-bit for kivi2 and 4-bit for k4v2, with an fp16 scale and min per (page, channel);
  - V per token in 64-value groups, 2-bit;
  - the partial last page is its own group;
  - q8_0, q4_0 and q2g64 are byte-identical.
- **Arms A9 (kivi2) and A10 (k4v2)**, in A6's design.
- **The selection log:** int16 `sel_<arm>` for A6, A7, A9 and A10 in the per-question npz.
- **`phase1a/cache_sim.py`:**
  - a per-layer LRU of C ∈ {32, 64, 128, 256} pages, which counts the misses;
  - `vram_frac` with the cache, where the cache replaces the M·P staging, at row T and at 128K.
- **Report:** a verdict per (arm, C) under #103's rule and its Amendment 1 (the VRAM condition on `vram_frac_128k`). It also prints the A9/A7 root-cause line, the early cut and the "neither wins" line. #101's verdict is superseded.
- **Plans:** each `colab/plan-*.json` gains the `p1a-cache_sim.py` upload. The README gives the #103 run with `ARMS=E3,E3S,A6,A7,A9,A10` and `--local run-ablation-3`, at about 110 min.

**Validation:** red then green for each part.
- **Locks:** E1-E7, A1-A8, E3S and A6 / A6b are bit-identical; `LOCKS_103` pins A7, A7b and A8 at 33de578.
- **Tests:**
  - numpy spec tests for kivi2 and k4v2, and a K-outlier test showing the root cause;
  - fp64 references for A9 and A10;
  - hand-built LRU sequences;
  - the verdict checked by hand.
- **Mutants killed:** FIFO, step 0 counted, the row-T basis, K grouped per token.
- **Review:** independent; its should-fixes are applied.
- **Checks:** ruff, `pytest -q tests/cpu`, check-docs and `bash -n`.

---

## Shadow-selector arms E3S, A6, A6b, A7, A7b, A8, the q2g64 shadow and the Amendment 2/3 verdict (2026-12-04), branch `feat/101-q4-selector`

**Goal:** #101. A4 was the only #99 arm below E3 on the smoke row. Test whether a realisable selector keeps that, at resident KV VRAM below q4 KV. The selector takes the top M pages by mass from a resident shadow.

**Shipped:**
- **Arms in `phase1a/ablation.py`:**
  - E3S: A4 at M = 0. Sink and tail stay bf16 and every eligible token is q4_0. It is the comparator.
  - A6: A4 with selection by q4-mix page mass.
  - A6b: A6 at A3's budget.
  - A7 / A7b: A6 / A6b with a 2.5-bit `q2g64` shadow.
  - A8: A7's selection with the cold pages dropped.
- **`quant.q2g64`:** a separate function; q8_0 and q4_0 are unchanged.
- **Per-question fields:**
  - churn: misses per layer-step for each shadow arm with M > 0;
  - `vram_frac`: resident bits / bf16 bits at T;
  - `vram_frac_128k`: the same formula at T = 131072.
- **Report:**
  - one verdict line per arm against Amendments 2 and 3, exactly: VRAM < E3 on every row, wins against E3S ≥ 13, and median misses ≤ G1 counted in bf16 pages (2.685; the registered q8_0 value 5.05 is shown alongside), then `Adopted:`;
  - `vram_frac_128k` recomputes A3's budget at 128K for A6b and A7b;
  - a cut arm set is read on its intersection, with each dropped arm named.
- **`--arms`:** E1 always runs. vm.sh passes `ARMS` through. The colab README gives the #101 resume command (`--local run-ablation-2`) and the time table.

**Validation:** red then green for each part.
- **Locks:** sha256 digests pin E1-E7 and A1-A5 at the base, and E3S / A6 / A6b at ef5f996.
- **Tests:**
  - fp64 references for E3S, A6, A7 and A8, and a bit-for-bit spec test for q2g64;
  - crafted cases where the shadow selection differs from the oracle's, from eligible-only normalisation and from sink/tail-from-shadow;
  - vram_frac and the verdict checked by hand.
- **Bug found:** an in-place alias of an fp32 cache.
- **Review:** independent reviews over every range; their should-fixes are applied.
- **Checks:** ruff, `pytest -q tests/cpu`, check-docs and `bash -n`.

---

## Root-cause ablation arms A1-A5 (2026-12-04), branch `feat/ablation`

**Goal:** #99: build the ablation registered on #48 (comment 7401180452) on the 18 development gate rows: why does E4 lose to E3?

**Shipped:**
- **`phase1a/ablation.py`:** a subclass behind the `ArmAttention` seam, reached through one default-preserving hook in `arms.decode`.
- **The arms:** A1 (token-level oracle) and A2 (P_sel 16). For both, the cold tokens are summarised per 64-token page over the unselected tokens. A3 (budget at 20% of T). A4 (cold pages exact from q4_0). A5 (cold pages dropped). E1, E3 and E4 are run as controls.
- **The CLI:** per-question json and npz, resumable, and fail-closed on the partition invariant.
- **The registered readout:** the median KL ratio against E3 and against E4, and the sign test against E3.
- **`colab/plan-ablation.json`:** preflight, setup, ablation-smoke (the longest row, T 37,236), ablation.

**Validation:** red then green; E1-E7 logits pinned identical to the pre-hook decode; a direct fp64 reference from #99's definitions kills the ln(count) and A5-drop mutants; independent review (no blocking, should-fixes applied); ruff, pytest (593), check-docs, `bash -n` from a clean worktree.

---

## A100 generation, L4 replay, capped non-loop rows continued (2026-12-04), branch `feat/a100-gen`

**Goal:** #91 (advisor-directed): generate both halves on a Colab A100 80 GB at batch 40, replay on an L4, and continue capped non-loop rows to the L4 replay limit with their own seed.

**Shipped:**
- **Constants:** `CONT_CAP` 44,032 and `CONT_SEED` 20,261,204.
- **Continuation:** non-loop rows only, with `--src`.
- **Census and replay:** the census merges continued records, and its rows carry `tok`, so replay loads that file.
- **vm.sh:** new `cont-dev` / `cont-heldout` stages and the new stage needs (gen-heldout needs census-dev; replay-heldout needs dev-read). Kernels are compared per card, and preflight has a memory floor.
- **Budget:** counts only the plan's stages, and `.ok` stages count 0.
- **Plans:** `colab/plan-l4-smoke.json` (run first), `colab/plan-a100.json` and `colab/plan-l4.json` replace `plan.json` and `plan-dev.json`.
- **Smoke:** a non-vacuous continuation, and a long trace at the longest prompt + `CONT_CAP`.
- **Docs:** plan section I and the pre-run report amended.

**Validation:** red then green (three red commits); ruff, pytest (526), check-docs; independent review (no blocking, five should-fixes applied).

---

## Capped-row continuation to a raised cap (2026-12-04), branch `feat/cap-continue`

**Goal:** #86 (the 32,768 cap is under review in #48): a tool that continues a half's capped ('length') rows to a raised cap, without changing `CAP`.

**Shipped:** `phase1a.generate.continue_rows` and `--continue-capped --new-cap N [--card-gib G]`. Rows are taken in rank order in fixed batches, the seed is set before every batch, each row is cut to new_cap before the EOS search, and the outputs are `gen/<pool>-<half>.c<N>.jsonl` and `gen/tok/<pool>-<id>.c<N>.npy`; the originals are only read. The prefill runs in chunks of max(4096, longest left pad + 1), and the chunk is refused at or below the pad. `cont_batch_fits` is a derived (not measured) memory bound (on the L4 at new_cap 65,536 it allows batch 3), `--card-gib` refuses a batch size that does not fit it, and each batch logs its CUDA peak so the first L4 batch measures it.

**Validation:** red then green; on the tiny fp32 CPU model, a split greedy generation continued equals the unsplit one, including with chunked prefill and left padding; ruff, pytest (483), check-docs, from a clean worktree; re-reviewed twice (prefill memory).

---

## Premise read on development before held-out (2026-12-04), branch `feat/dev-read-first`

**Goal:** #84 (advisor-directed): replay-dev and an exploratory development reading run before held-out is generated, so a failed premise stops the run cheaply.

**Shipped:** the stage order gen-dev → census-dev → replay-dev → dev-read → gen-heldout → census-heldout → replay-heldout → report → reread; `phase1a.report.exploratory_dev` and `--exploratory-dev` / `--dev-replay` (labelled "exploratory, not a gate"; STOP when E3 leads under the mirrored rule); `plan-dev.json` ends at dev-read; plan section I and the pre-run report (the "smallest offline test" line withdrawn).

**Validation:** red then green; ruff, pytest (450), check-docs, `bash -n colab/vm.sh`; generation code and seed untouched.

---

## DeltaNet kernel set fixed on the torch fallback (2026-12-03), branch `fix/kernel-set`

**Goal:** #78: run-dev-1's causal-conv1d source build ran into its 900 s timeout (no wheel for torch 2.14.1+cu130 / Python 3.13).

**Shipped:** setup no longer builds causal-conv1d; the DeltaNet fast path stays off for the whole run, so every session loads the same kernels; README and pre-run report say so.

**Validation:** a vm.sh test (red, then green); ruff, pytest, check-docs; `bash -n colab/vm.sh`.

---

## Generation OOM fix after run-dev-1 (2026-12-03), branch `fix/gen-oom`

**Goal:** #76: run-dev-1 ran out of CUDA memory in gen-dev batch 1 at T ≈ 25K (6.03 CU, nothing saved).

**Shipped:** a GQA decode attention for generation (SDPA on the grouped query view) that never copies K / V to every query head (transformers' SDPA does whenever a padding mask is present); `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for every Colab stage; `generate.decode_peak`, which the smoke uses to decide on the measured decode peak at batch 8 near the cap, and a smoke stop on any allocator OOM retry; plan section I records the build change.

**Validation:** the crash arithmetic reproduced from the log (15.98 GiB allocated ≈ weights 7.83 + KV at T 25K 6.12 + one 1.53 GiB copy + DeltaNet state 0.38); on CPU, the copy path reproduced and shown gone; the GQA attention equals eager on a left-padded batch; ruff, pytest, check-docs. Not run on a GPU.

---

## Phase -1A Colab bundle and the nine-item pre-run report (2026-12-03), branch `pr/48-colab-bundle`

**Goal:** run every Phase -1A measurement through MIP's session driver, gated and resumable (#48; slices 3-7).

**Shipped:** `colab/` (vm.sh stages preflight, setup, smoke, budget, gen-dev, census-dev, gen-heldout, census-heldout, replay-dev (fail-closed), replay-heldout, report, reread; `plan.json`, `plan-dev.json`, bundle.py and preflight.py), the unread re-read report path in `phase1a/report.py`, and `docs/reports/phase-1a-pre-run-report.md`; the plan's Global constraints amended for the Colab run.

**Validation:** red then green in four rounds; an independent review with its blocking findings fixed; nothing launched; ruff on phase1a, tests and colab, pytest, check-docs from a clean worktree.

---

## Phase -1A Pass 1 logs and the replay driver (2026-12-03), branch `pr/53-replay`

**Goal:** plan F's Pass 1 logs and slices 5 / 6's per-question replay through E1-E7 (#53, #54).

**Shipped:** `phase1a/pass1.py` (every plan F log on E1's dense query, sync-free) and `phase1a/replay.py` with its CLI (per question: prefill once, E1 with Pass 1, E2-E7 one at a time; KL, flips, S2, selections, misses; the summary and .npz per question, resumable; development fail-closed with STOP); the logger hook in arms.py.

**Validation:** red then green in several rounds; independent reviews of Pass 1 and of the driver with their findings fixed; ruff, pytest, check-docs from a clean worktree.

---

## Phase -1A arms E1-E7 behind the attention seam (2026-12-03), branch `pr/50-arms`

**Goal:** plan E's arms on transformers' Qwen3.5 through a registered attention function (#50).

**Shipped:** `phase1a/replay_attn.py` (the seam: a registered attention function, unregistered after use, and a k_norm hook for the exact pre-RoPE keys) and `phase1a/arms.py` (one SDPA prefill, then per arm a teacher-forced decode of the window on a cache copy: dense, Oracle or Axis 1 selection with Foveated Summaries, q8_0 / q4_0 KV in an fp32 shadow, the Strict Partition check on).

**Validation:** red then green in three rounds; a decode step equals the dense prefill position; every page selected equals dense; review by an independent sub-agent with its memory, device and registry findings fixed; ruff, pytest, check-docs from a clean worktree.

---

## Phase -1A generation and the repeat_cycle port (2026-12-03), branch `pr/51-generate`

**Goal:** plan B's batched HF generation with records and resume, and C2's loop rule (#51).

**Shipped:** `phase1a/loops.py` (MIP's `exact_cycle`, every 16 tokens) and `phase1a/generate.py` and its CLI: pinned pools and split counts, the prompt, left-padded batches with the seed before every batch, records with `think_id`, torn-line resume, the held-out stop at the Nth exercised row.

**Validation:** four red commits then green; padded batch equals unbatched greedy on the tiny model; ruff, pytest, check-docs from a clean worktree.

---

## Phase -1A gates, routing and report (2026-12-03), branch `pr/55-report`

**Goal:** plan G's gates G1-G3, the routing table with precedence and the re-read, and slice 7's report (#55).

**Shipped:** `phase1a/report.py` and its CLI: the paired sign test, G1 at 5.05, every routing row with E6-before-E7 precedence, the re-read (unread turns only inconclusive gates into not passed), G2's Next on a not-passed gate, results by stratum and L bin with denominators.

**Validation:** five red commits then green; a table test for every routing row; ruff, pytest, check-docs from a clean worktree.

---

## Phase -1A census, C4 rule and gate set (2026-12-03), branch `pr/52-census`

**Goal:** plan C's census: strata, windows, the C4 ordered rule, the held-out gate-set prefix, C5 (#52).

**Shipped:** `phase1a/census.py` and its CLI: `exercised`, strata, window placement checked on the tokens (`</think>` id), 8-gram ratio, the C4 decision, the gate set up to the 40th exercised row, 'unread' for C5.

**Validation:** red then green in two rounds; table tests at the C4 thresholds; ruff, pytest, check-docs from a clean worktree.

---

## Phase -1A pages and Foveated Summary (2026-12-03), branch `pr/50-pages`

**Goal:** plan D's page layout, Oracle, cold pages under the Strict Partition Invariant, and plan F's selection metrics (#50).

**Shipped:** `phase1a/pages.py` (layout, top-M, Oracle, misses and reuse, Mass Recall, granularity) and `phase1a/foveated.py` (summaries, sparse attention with one softmax over exact tokens and cold summaries, S1), sync-free and device-following.

**Validation:** red then green in two rounds; all pages selected equals dense; partition perturbation tests; ruff, pytest, check-docs from a clean worktree.

---

## Phase -1A Axis 1 box bound (2026-12-03), branch `pr/50-bound`

**Goal:** plan D's Axis 1 selector and plan F's bound tightness and aggregations (#50).

**Shipped:** `phase1a/bound.py`: the Hybrid bound (fp32 box on exact pre-RoPE keys, exact rotation slack, each rotary pair capped by its radial term), group and page scores (`sum`, `max`), the self-normalised diagnostic, tightness, `Boxes.first(n)`.

**Validation:** three red commits then green; property tests that no exact q.k exceeds the bound (P 1-64, positions to the cap), 13 mutants caught in review; ruff, pytest, check-docs from a clean worktree.

---

## Phase -1A q8_0 / q4_0 quantise-dequantise (2026-12-03), branch `pr/50-quant`

**Goal:** plan D's quantised KV for E2, E3, E6, E7 (#50).

**Shipped:** `phase1a/quant.py`: `qdq` / `qdq_` in 32-value blocks with one fp16 scale, bitwise equal to gguf-py 0.19.0 on random, zero, tie, large, tiny and bf16 inputs; refuses non-finite input.

**Validation:** red (import) then green; review on the implementer's branch with fixes applied; ruff, pytest, check-docs from a clean worktree.

---

## Phase -1A harness scaffold (2026-12-03), branch `feat/50-scaffold`

**Goal:** the first code in the repo (#50, slice 2 part 1): Python 3.12 with `uv`, the `phase1a/` package with plan H as code, CPU tests, and `verify` / CI wired.

**Shipped:** `pyproject.toml`, `uv.lock`, `.python-version`, `phase1a/constants.py` (plan H), `schema.py` (the records the slices pass on), `data.py` (plan A split and order), `rope.py` (Qwen3.5 text RoPE), `tiny.py` (the tiny test model), with tests; `.claude/t4.json` `"verify"` and the CI `test` job run ruff and pytest; CLAUDE.md Commands and package-manager line; the implementation calls in plan section I.

**Validation:** the constants test red (import error) then green; `uv run ruff check`, `uv run pytest -q tests/cpu`, `sh scripts/check-docs.sh`.

---

## P3 dense-4B gate met at the pin (2026-12-03), branch `docs/41-p3-pin-met`

**Goal:** close the last "pending" in the P1-P3 preconditions: the P3 integration gate re-run on the pin build `7a6400b01`.

**Shipped:** ledger P3 row and ADR 0001 status line now cite Strata-xeno#346 c7365153758.

**Validation:** Colab L4 (account b, 1.30 CU): resident vs `--kv-resident 20480` byte-equal on both prompt paths (23,999 logpos rows, 64 generated tokens). The stage exited 1 on a case-sensitive guard (`KV streaming` vs the engine's `kv streaming`) before comparing; the stage's own comparison lines were run on the pulled files. The guard fix in `C:/Strata-exp/dkv-p1/intgate-colab/vm.sh` was not re-run.

---

## Engine preconditions met: P1 by P1′ (2026-12-03), branch `docs/41-p1-met`

**Goal:** record that the engine preconditions P1-P3 hold at the pin `7a6400b01` (P1 on positions 8,192-16,383; the P3 dense-4B gate re-run at the pin pending); #348 stays 🟡.

**Shipped:** ledger Track 3b P1 ✅ and the HF-above-8K row ✅; #348 back to 🟡 (logits-level correctness not met); two 🔴 rows (HF parity beyond 16K; the batched path's 1.25× KL and near-tie misses) (Strata-xeno#297 c7364140238, rule c7363204562; the first run's one-row batched failure, c7363107202, kept); dated notes in ADR 0001 (Status, Consequences) and the ADR index; the Phase -1A plan's engine-state line.

**Validation:** the three Strata-xeno comments read (results and band); `sh scripts/check-docs.sh`; review on the head that merges (see the PR).

---

## Ledger idea row: active async NVMe tier (2026-12-03), branch `docs/41-nvme-idea-row`

**Goal:** record #41 Turn 19's relayed Phase 2 idea in the same turn (`research.md` §9), scoped by Turn 20.

**Shipped:** one idea row in the ledger beside the RFC's NVMe pre-staging row: the new parts only (I/O backend, write-once flush, conditional Axis 2 cold postings), its reach (paused sessions and few slots, not `-np` 13) and its assumed figures.

**Validation:** `sh scripts/check-docs.sh`; the figures recomputed with `python -I`; review on the head that merges (see the PR).

---

## RFC v3.0: core / engine / candidates, bytes per step, DC-Centering cut (2026-12-03), branch `docs/60-rfc-v3`

**Goal:** land #41 Turns 14-17 (both sides [CONVERGED]; the developer authorised the direction in [DEV] 7361933001) as #60.

**Shipped:**
- RFC §2 opens with the v3.0 grouping: (A) what Phase -1A tests, (B) engine mechanics, (C) candidates with the number that admits each; every mechanism is tagged where it stands (a departure from Turn 16's "moves blocks", stated in #60). A bytes-per-step table, each figure with its tier, no total. The Non-Goal keeps a derived 76 ms.
- Channel DC-Centering cut: ERRATA `DKV-11`; RFC and glossary copies; DKV-10 cites pinned to `c4ec2fd`.
- Plan citations re-pointed (+50 lines; each checked to hit the same RFC text). README (both languages), PRODUCT, CONTEXT (flow labels) and glossary summaries; CLAUDE.md North-star lines 7-8 synced to v3.0; ledger idea rows updated, one added (micro-span, relayed).

**Validation:** `sh scripts/check-docs.sh`; a word-level diff of `master-plan.md` removes only DC-Centering text and version strings; code-review and scrutinize on the reviewed head named in the PR.

---

## DKV-10 scope corrected to one query head (2026-12-03), branch `docs/41-dkv10-per-head`

**Goal:** DKV-10 as merged in #58 said centering keeps the page order on unrotated dims. That holds per query head only; the RFC's **GQA Group Score** (`Score_group`) takes a max over a group's heads, whose shifts `q_h·μ` differ, so the order can change there too.

**Shipped:** the DKV-10 row and the RFC `:114` clause name the per-head scope; a banner and `has-errata` on PR #58, whose body states the too-broad correction.

**Validation:** the maintainer's CPU check, 4 groups × 4 query heads × 192 unrotated dims × 8 pages, top-4 order changed in 657 of 4,000 trials, 0 of 4,000 with `q_h·μ` added back per head ([#41 Turn 14](https://github.com/xenodeve/dynamic-kvcache/issues/41#issuecomment-7362392097)); `sh scripts/check-docs.sh`; code-review (one sub-agent, Standards and Spec) and scrutinize on `2cda40a`; its findings are fixed in the next commit, re-checked by the author against that diff.

---

## Phase -1A plan amendment, DKV-10, ledger idea rows (2026-12-03), branch `docs/48-phase-1a-amend`

**Goal:** land #41 Turns 10-13 (both sides [CONVERGED]; one new precedence rule for E6 / E7 is listed in plan section I as not yet accepted): a second pre-registered selector, two selection diagnostics, the selected-ids log, one erratum, and idea rows; and clear the stale engine sentences after #57.

**Shipped:**
- Plan: E7 (Axis 1 with `max`, `q8_0`) and its routing row; G1 on E7 when E7 carries the route; diagnostics (aggregations; granularity at 8,192 slots); selected-ids log; `L` bins aligned; Spec and section I updated; engine baseline pinned.
- ADR 0002: the stale "P2/P3 merge" sentences now point to the pin. ERRATA DKV-10 (DC-centering rank-invariance on unrotated dims only); RFC `:114` corrected in one clause with a pointer.
- Ledger: the Fixed `+M` row carries the per-step recurrent-state dependency and the layer-local candidate; four idea rows from #41 Turn 10 (Turn 12's "5 idea rows" counts the layer-local finisher, which went to the Fixed `+M` row).

**Validation:** `sh scripts/check-docs.sh`; code-review (Standards, Spec) and scrutinize on `023c8d2`, their findings fixed in the following commit (named in the PR).

---

## Phase -1A plan (2026-12-03), branch `docs/48-phase-1a-plan`

**Goal:** write down the Phase -1A plan that #41 converged on (Turns 6-9, the developer having asked for it there without `/grill-me`), and close #45 with its constants table.

**Shipped:**
- `docs/superpowers/plans/2026-12-03-phase-1a-trace-replay.md`: data (OlympiadBench, AIME re-read pool, salted split), generation, the replay, six arms (E1 plus five), online logs, gates G1-G3, routing to Phase -1B, the constants table, slices 1-7 (sub-issues of #48).
- ADR 0002 amendment note; `PRODUCT.md`, the glossary (**Phase -1**, **Temporal Page Reuse**, EN and TH), RFC §6's pointer line and the ledger's trace-replay row now point to the plan; the plans index lists it.

**Validation:** `sh scripts/check-docs.sh`; `code-review` (Standards and Spec, in parallel) on `1dbbcf0`; the commits after it are its fixes (see the PR).

---

## Step 1 of #41 and the two Step 2 decisions (2026-12-03), branch `docs/step1-ledger-rows`

**Goal:** give every open 🔴 row in ledger Tracks 1–2 an issue, add the two rows #41 agreed (Page Map idea, Phase -1B logs) plus the optional W4A8 check row, and record the Phase -1 trace-weight and evidence-order decisions.

**Shipped:**
- Issues #43 (parity gate / build label), #44 (sign test in the Phase 0 gate), #45 (a source for every constant), #46 (prior art); the four ledger rows link them.
- `docs/adr/0002-phase-1a-bf16-traces-and-evidence-order.md`: Phase -1A on HF bf16 traces as a premise test; Phase -1A's inclusion list; everything else in RFC §6 Phase -1 waits for a measured gap. ADR 0001's open item and the ADR index point to it; RFC §6 carries one pointer line.
- `docs/OPEN-WORK-LEDGER.md`: trace-weights row decided; new rows for the optional W4A8 check (Track 3b), the Phase -1B logs and the Unified KV Page Map idea (Track 3); the sweep row states the order; the Management Plan's tracking step marked done.

**Validation:** `sh scripts/check-docs.sh`; `code-review` (both axes) on `c10056b`; `d92e3cc` and later are its fixes (see the PR).

---

## Step 0 of #41: corrections-only errata DKV-05..09 (2026-12-03), branch `docs/step0-errata-dkv05-09`

**Goal:** withdraw or correct five statements on `main` (`c3df79d`) that the #41 discussion showed to be wrong, and nothing else (Turn 3 Amendment A, the allow-list; Turn 5 added the `+ b_sb` softcap rule under DKV-06).

**Shipped:**
- `docs/ERRATA.md`: rows DKV-05 (Dynamic Superblock key frame, probe VRAM), DKV-06 (Gemma 3 softcap, `+ b_sb` outside `tanh`), DKV-07 (21.5 → 17.4 KB/token and derived figures), DKV-08 (KV-ECC "SECDED" / "0% pollution" / "0 ms GPU stall"), DKV-09 ("Zero-Stall" CPU-First on Miss).
- `docs/master-plan.md`, `README.md`, `CONTEXT.md`, `UBIQUITOUS_LANGUAGE.md`, `PRODUCT.md`: each corrected sentence and its copies, EN and TH; `docs/OPEN-WORK-LEDGER.md` Track 2 rows "np 13 = 73 GB" and "21.5 KB/token" closed by derivation; the Track 3 Fixed `+M` row now carries the open S2 scheduling, and the Track 2 row carries the Tier 0 totals still to recompute.
- Out by design: S1b, per-layer S1, drift guards, adapter text, deferral markers (Step 2), the sign-test text (Step 1).

**Validation:** `sh scripts/check-docs.sh`; `code-review` + `scrutinize` on the final diff (see the PR).

---

## RFC v2.9 precision refinements, training-free Dense-model hardening & Model-Agnostic Adapter Contract (2026-12-03), branch `docs/39-v2.9-refinements-adapters`

**Goal:** integrate the final 5 precision refinements, 6 training-free Dense-model hardening mechanisms, and the **Model-Agnostic Adapter Contract** into the RFC v2.9 working plan while keeping all new thresholds unfixed before Phase -1 / Phase 0 measurement (#39).

**Shipped:**
- `docs/master-plan.md`, `UBIQUITOUS_LANGUAGE.md` (EN/TH 56/56 rows), `CONTEXT.md` (EN/TH), `README.md` (EN/TH), `docs/OPEN-WORK-LEDGER.md`: added **Hybrid Recurrent-State Checkpoint (`S_t`)** for rollback & Patrol Scrubbing (No-op on Pure Transformers), **Floor-Clamped Value-Norm-Aware Scoring** (`+ γ ln max(v_max/v̄, v_floor)`) + **Mid-Context Massive-Key Sink Pinning** (`κ`) preventing Softmax denominator collapse on Dense-trained models, **Pyramid Per-Layer Budget + Dense-Layer Floor / Layer-0 Exemption**, **Protected System Prompt Pin + Decaying Multi-Turn Goal Pin**, **Unified Page-Size Sweep (`P ∈ {16, 32, 64}`) + Per-Channel INT8 Scale**, **Norm-Preserving / Calibrated `K_mean` (`ln P + c_ℓ`)**, **Scale-Invariant KV-ECC S2 (`p_1` / `p_1 - p_2` paired with `Δ_logit`)**, **Periodic Intra-Turn Scrubbing (`W_scrub`)**, **15-Second Zero-Training Auto-Profile**, and the **Model-Agnostic Adapter Contract** (§4: Universal Core + 4 Thin Adapters including Post-QK-Norm hook order, Logit Softcap `+ ln(P)`/`+ b_sb` outside `tanh`, YaRN `mscale`, and Native Sparse `QSA`).

**Validation:** `sh scripts/check-docs.sh` → `check-docs: ok`; full diff scrutinized for math consistency, zero premature parameter locking, and EN/TH mirror parity.

---

## RFC v2.9 math fixes: query-exact Dynamic Superblock I-Frame & Layer-0 Patrol Scrubbing (2026-12-02), branch `docs/35-v2.9-math-fixes`

**Goal:** close the two mathematical precision gaps surfaced by external review of RFC v2.9 without adding scope or changing the v2.9 lock (#35).

**Shipped:**
- `docs/master-plan.md`, `UBIQUITOUS_LANGUAGE.md`, `CONTEXT.md`, `docs/OPEN-WORK-LEDGER.md`: replaced frozen `(O_bg, m_bg, l_bg)` with query-exact **Dynamic Superblock Probes `(K_sb, V_sb, b_sb)`** (`b_sb = ln Σ e^{Q_{t0}·K_i} - Q_{t0}·K_sb`, scored live on GPU with `Q_t` + Query-Drift Guard `cos < τ_drift` + exact untouched-superblock disjoint partition closing the I-Frame Overlap Invariant in spec); clarified **Turn-Boundary Patrol Scrubbing** discards decode-time hidden states/KV for `pos >= turn_gen_start` and runs fresh Layer-0-to-Layer-L Chunked Dense Prefill from raw `token_ids` against the exact Dense prefix. No thresholds (`N_sb`, `τ_drift`) locked before Phase -1.

**Validation:** `sh scripts/check-docs.sh` → `check-docs: ok`; full diff checked for math consistency and EN/TH parity.

---

## Rename `docs/rfc-v2.2.md` → `docs/master-plan.md` (2026-12-02), branch `chore/33-rename-master-plan`

**Goal:** remove the confusing `v2.2` filename on the active RFC (now v2.9) and update every active reference and relative link across the repository (#33).

**Shipped:** `git mv docs/rfc-v2.2.md docs/master-plan.md`; updated references in `CLAUDE.md`, `CONTEXT.md`, `PRODUCT.md`, `README.md`, `UBIQUITOUS_LANGUAGE.md`, `Obsidian-dynamic-kvcache/dkv-is-a-proposal.md`, `docs/OPEN-WORK-LEDGER.md`, `docs/adr/0001-engine-strata-xeno-qwen35-4b.md`, `docs/adr/README.md`, `docs/agents/domain.md`, `docs/reports/survey-manifest/README.md`, and `docs/research/README.md`.

**Validation:** `git grep "rfc-v2\.2"` returns zero active hits outside historical `DONE.md` entries; `sh scripts/check-docs.sh` → `check-docs: ok`.

---

## RFC v2.9: KV-ECC Single-Mode Auto Error Correction + Auto I-Frame Async Background Sweep (2026-12-02), branch `docs/31-rfc-v2.9-kv-ecc-iframe`

**Goal:** unify in-turn and cross-turn error control into a single-mode **KV-ECC** loop (catching confidently-wrong omissions via S1 `ρ_coarse` + S2 `Δ_logit` and correcting inline *before* token emission) and add **Auto I-Frame Async Background Sweep** (+ optional `LOD 3` Mipmap in Tier 1 RAM) to address Dense Global Synthesis with 0 ms GPU stall and 0 extra VRAM (#31).

**Shipped:** `docs/rfc-v2.2.md` (v2.9: **KV-ECC**, **Auto I-Frame Async Background Sweep**, **KV-Mipmap `LOD 3`**, Short-Context Bypass, updated Explicit Limitations, §5 #4/#6, §6 Phase -1/0/1 gates), `UBIQUITOUS_LANGUAGE.md` (4 new canonical terms, EN/TH), `CONTEXT.md` (EN/TH), `PRODUCT.md` (EN/TH), `README.md` (EN/TH), `docs/OPEN-WORK-LEDGER.md` (v2.9 empirical sweeps + **I-Frame Overlap Invariant**), `CLAUDE.md`, `Obsidian-dynamic-kvcache/dkv-is-a-proposal.md`. No thresholds locked before measurement.

**Validation:** `sh scripts/check-docs.sh` → `check-docs: ok`; diff scrutinized for I-Frame double-count overlap invariant, bilingual parity, and zero unsourced constants.

---

## Framing update: consumer-PC VRAM conservation & Q4-to-Q8/BF16 KV target (2026-12-02), branch `docs/29-vram-motivation`

**Goal:** state DKV's core motivation directly in `README.md`, `PRODUCT.md`, and `docs/rfc-v2.2.md` §1 — reserving costly consumer-PC VRAM for weights/hot experts (especially Dense models where weight offload is impractical), tiering KV onto underutilized Host RAM + NVMe, and targeting `q8_0`/FP16/BF16 near-lossless KV at less VRAM than Q4 KV (#29).

**Shipped:** EN/TH updates in `README.md` and `PRODUCT.md`, motivation block in `docs/rfc-v2.2.md` §1. RFC v2.8 technical spec and constants unchanged; all goals explicitly labelled as targets.

**Validation:** `sh scripts/check-docs.sh` → `check-docs: ok`.

---

## RFC v2.8: Lean Production Core (Locked for Phase -1) + Errata DKV-01..DKV-04 (2026-12-02), branch `docs/27-rfc-v2.8`

**Goal:** lock a lean, CUDA-Graph-safe spec for Phase -1, apply the three review precision fixes, close multi-turn KV pollution and page-boundary phase sensitivity, and log all pruned/corrected items in `docs/ERRATA.md` with `has-errata` banners on superseded issues (#27).

**Shipped:**
- `docs/ERRATA.md`: `DKV-01` (`K_var` superseded), `DKV-02` (dynamic `Top-p`/`P_summary=32`/importance-weighted `V_mean` superseded by Fixed 2-Level Budget), `DKV-03` (`Signal A` deferred to optional Phase 1.5, `Signal C` Phase 2 NVMe pre-staging only), `DKV-04` (Phase -1 trace contract corrected from `Q/K` to `Q/K/V + outputs/logits`). Banners + `has-errata` label applied to `#17`, `#21`, `#25`.
- `docs/rfc-v2.2.md` (v2.8 Lean Production Core), `UBIQUITOUS_LANGUAGE.md`, `CONTEXT.md`, `docs/OPEN-WORK-LEDGER.md`, `README.md`, `PRODUCT.md`, `CLAUDE.md`, `Obsidian-dynamic-kvcache/dkv-is-a-proposal.md`: added **Turn-Boundary Clean KV Refresh**, **Boundary Halo**, **Fixed 2-Level Budget**, **Exact Rotation Slack**, **Strict Partition Invariant**, and corrected Phase -1 `Q/K/V + logits` contract. Zero constants fixed before data.

**Validation:** `sh scripts/check-docs.sh` → `check-docs: ok`; full diff reviewed for bilingual parity, canonical glossary terms, errata banner compliance (`docs/agents/research.md` §9), and zero stale v2.7/superseded refs.

---

## RFC v2.7: Scrutinize Structural Fixes vs Full Dense KV (2026-12-02), branch `docs/25-rfc-v2.7`

**Goal:** address all seven `/scrutinize` findings against Full Dense KV (including NVMe Pre-staging and `O(1)` KV Rollback for MIP) with research-backed, empirically gated mechanisms before freezing the RFC for Phase -1 (#25).

**Shipped:** `docs/rfc-v2.2.md` (v2.7: **Overlap-Aware Union Selection** for MTP `n_q > 1`, **Hybrid RoPE-Invariant Bound** + channel DC-centering, **Retrieval-Head Calibration** + Per-KV-Head Page ablation, **Uncertainty-Gated Burst**, **`O(1)` Epoch-Stamped Rollback**, **NVMe Pre-staging & Split Cold-Miss Policy**, **Token-ID Direct N-gram Index**, updated §5–§7), `UBIQUITOUS_LANGUAGE.md` (7 new canonical terms, EN/TH), `CONTEXT.md` (prefill, decode/MTP, rollback, resume, EN/TH), `docs/OPEN-WORK-LEDGER.md` (Track 1 rollback status, Track 2 prior art, Track 3 v2.7 empirical sweeps), `README.md`, `CLAUDE.md`, `Obsidian-dynamic-kvcache/dkv-is-a-proposal.md`. Zero new thresholds are fixed before measurement.

**Validation:** `sh scripts/check-docs.sh` → `check-docs: ok`; full diff reviewed for bilingual mirror parity, canonical glossary terms, and no unsourced constants.

---

## RFC v2.6: Session Map Snapshot, Pre-warm & Optional Attention Hot-Page Map Export (2026-12-02), branch `docs/23-rfc-v2.6`

**Goal:** add Phase 2 **Session Map Snapshot** & **Delta-Page Ring Buffer** pre-warm on resume (cutting cold-start misses without rebuilding summaries/indexes) and opt-in **Attention Hot-Page Map** telemetry for external clients/agents, synced across all governance docs (#23).

**Shipped:** `docs/rfc-v2.2.md` (v2.6 header, Tier 2 row, §2 Session Map Snapshot & Optional Attention Hot-Page Map Export subsection, §6 Phase 2 gate), `UBIQUITOUS_LANGUAGE.md` (**Session Map Snapshot**, **Attention Hot-Page Map**, EN/TH), `CONTEXT.md` (`resume` data-flow + Tier 2 truth hierarchy, EN/TH), `docs/OPEN-WORK-LEDGER.md` (Phase 2 snapshot schema / `N`-token window / pre-warm sizing row), and version sync in `README.md`, `CLAUDE.md`, `Obsidian-dynamic-kvcache/dkv-is-a-proposal.md`. No `N`-token window or pre-warm count is fixed before Phase 2 measurement.

**Validation:** `sh scripts/check-docs.sh` → `check-docs: ok`; diff reviewed for bilingual mirror parity, canonical glossary terms, and no unsourced constants.

---

## RFC v2.3 → v2.5 from the developer's update briefs (2026-12-02), PRs #18, #20, branch `docs/21-rfc-v2.5`

**Goal:** apply three developer update briefs to `docs/rfc-v2.2.md` and the docs that follow it (glossary, CONTEXT, PRODUCT, README, ledger, ADR 0001, vault).

**Shipped:** v2.3 (#17/#18): Foveated Summary, Signal A/B/C, Proxy Query. v2.4 (#19/#20): CPU Partial Attention, Online Softmax Merge, Foveated Double-Count Guard, Hit-Rate-Gated Promotion, empirical CPU-vs-PCIe cutoff. v2.5 (#21): Foveated Variance Correction, Adaptive Mass-Threshold Selection with CPU Burst, summary ablations, all as Phase -1 ablation candidates. No cutoff, threshold or clamp is given a value.

**Validation:** `sh scripts/check-docs.sh` → ok for each; `code-review` (brief fidelity + standards) on each staged diff; `scrutinize` on v2.5 before merge. On v2.4 the `scrutinize=ran` trailer was false at merge and the skill was run on 923e3e6 afterwards (correction on PR #20). Open design questions from review are ledger Track 3 rows, not decisions. This entry was missed for v2.3 and v2.4 and is written with v2.5.

---

## Research rules adopted from mip-research (2026-12-02), branch `docs/11-research-rules`

**Goal:** the developer asked for every development and research rule from mip-research that DKV needs or can use.

**Shipped:** `docs/agents/research.md` (11 sections, source `93a5170`), `docs/ERRATA.md`, a `CLAUDE.md` pointer, a survey-manifest entry, a ledger row for the parked merge-rule decision.

**Validation:** `sh scripts/check-docs.sh` → ok; `engine_lock.py status --gpu 1` and `tools/igc/answer_check.py` exist as cited (run / listed).

**Decided in the same PR:** the merge rule left open here was decided by the developer (2026-12-02): merge once the
`t4-dev-workflow` is complete; `.claude/t4.json` `"autoMerge": true`, and its ledger row was closed (`docs/agents/research.md` §11).

---

## ADR 0001: engine and model (2026-12-02), branch `docs/9-adr-0001-engine`

**Goal:** record the developer's choice of Strata-xeno + Qwen3.5-4B NVFP4 (single GPU), which RFC §1 left open.

**Shipped:** `docs/adr/0001-engine-strata-xeno-qwen35-4b.md`, its index row, the `CONTEXT.md` scope line (EN/TH), ledger Track 3b (P1-P3).

**Validation:** facts cited from xenodeve/Strata-xeno#297 comments and `include/strata/kernels/kv_stream.hpp` (read, not run); `sh scripts/check-docs.sh` → ok.

---

## Tracker and triage-label conventions (2026-12-02, /setup-matt-pocock-skills + /code-review), branch `chore/7-tracker-conventions`

**Goal:** close the bootstrap follow-up: the engineering skills read `docs/agents/issue-tracker.md` and `triage-labels.md`, which `CLAUDE.md` already pointed at.

**Shipped:** `docs/agents/issue-tracker.md` (GitHub seed + pointer to the bilingual rule + close-with-reason), `docs/agents/triage-labels.md` (five roles + T4 groups), `CLAUDE.md` `## Agent skills` block; ledger row removed.

**Validation:** `sh scripts/check-docs.sh` → ok; every label in `triage-labels.md` found in `gh label list`. code-review (Standards + Spec) ran; findings fixed or skipped with reasons in the PR.

---

## T4 operating layer bootstrapped, Active tier (2026-12-02, /using-t4 + t4-project-bootstrap)

**Goal:** give this RFC-stage repo the T4 agent-primary operating layer before any code, so the
first Phase -1 work starts with memory, tracker rules and gates in place.

**Shipped:**
- `CLAUDE.md` — operating manual; `using-t4` as standing default; bootstrap decisions recorded.
- `.claude/` — `t4.json` marker (`verify` = `sh scripts/check-docs.sh`), `settings.json` hook wiring, `hooks/` (all upstream scripts + `using-t4.snapshot.md`).
- `.githooks/` — pre-push guards; `.gitattributes` pins LF for them (`core.autocrlf=true` here).
- `.github/workflows/t4-verify.yml` (`docs`, `guards` jobs), `.github/dependabot.yml` (actions only).
- `scripts/check-docs.sh` — relative-link, placeholder and hook-wiring check.
- `CONTEXT.md`, `UBIQUITOUS_LANGUAGE.md`, `PRODUCT.md` — bilingual, drawn from the RFC + README only.
- `docs/OPEN-WORK-LEDGER.md` (seeded from `README.md` lines 7, 12-15, 17), `Obsidian-dynamic-kvcache/` vault, `docs/agents/{workflow,domain}.md`, `docs/adr/README.md`, `docs/reports/*`, `docs/research/README.md`, `docs/superpowers/{plans,specs}/README.md`.
- Default branch renamed `master` → `main` on GitHub.

**Validation:** `sh scripts/check-docs.sh` → `check-docs: ok`; each of its three checks shown red on
a dirty probe (broken link, an unfilled org/repo placeholder, a removed hook) and green after. `t4-gate` fed through
`run-hook.cmd`: `gh pr create` with no issue → deny; with `Closes #1` → no output; `git reset --hard`
→ deny; `git status` → no output. **CI did not run:** GitHub Actions is blocked by an account
billing lock ("the job was not started because your account is locked due to a billing issue"), so
the ruleset requires no checks and restoring them is #3.

**Next:** developer runs `/setup-matt-pocock-skills` for `docs/agents/{issue-tracker,triage-labels}.md` (ledger Track 4).

---
