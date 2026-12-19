# llama.cpp-dkv: the DKV engine pin

The DKV engine code lives in its own fork, **`xenodeve/llama.cpp-dkv`** (private). Engine changes are reviewed there.
This directory pins the exact engine source that a result in this repo was measured with, so a clone of this repo
alone can rebuild it. The layout follows mip-research's `third_party/llama.cpp/`. Each engine gets its own fork and
its own directory here (#180).

## Pin: Phase 4 rev 4, opt-in refine cache (#241)

| field | value |
|---|---|
| upstream | `agentionai/llama.cpp` @ `dc255f2a4b6e4211b555b0c05260b2523281f314` |
| fork | `xenodeve/llama.cpp-dkv` branch `main` @ `ba903a7d1159ed9e8d81555f3270d86aad79c244` (merge of fork PR #12 `feat/241-refine-cache`; its tree equals the branch head `f01b0f059`, a message-only amend of `6d7964860`, the commit built and re-gated) |
| patch | `phase4-rev4-241-cache.patch` (upstream → fork commit, `git diff --binary --full-index`; sha256 in [`pin.json`](pin.json)) |
| tree after apply | `99323ca97a3a3551a252b7506ce7f13b1c45a150`, equal to the fork commit's tree (checked 2026-12-19, `git apply --cached` on a read-tree of upstream) |
| suite tarball | `git archive --format=tar.gz` of the fork commit, sha256 `4a48fb01fc6358412d544e995e6aa5567d052123bd39914d96feb80a751161de` with git 2.54.0.windows.1 |

**What changed from `de73dd632`: an opt-in knob; unset is the old path, byte for byte.**
`LLAMA_DKV_REFINE_CACHE` (`off`, one share, or one share per DKV layer, plain decimals in (0, 1]) keeps a unit-keyed slot
pool on the device beside the controller's shared ring, `C_l = ceil(share × units_per_head)` slots per KV head.
- `dkv_k_cache_assign` runs after K2b and before K3: hits keep their slot, misses take this step's free slots in cyclic
  order from a hand, overflow goes to the shared ring, a rank K3 skips takes no slot. K3 copies only the misses.
- `dkv_rollback`, clear and setup reuse bump the epoch, which invalidates every slot.
- The cache is the last allocation of setup, with its own free-VRAM check (256 MiB headroom). A failure logs
  `refine cache could not be allocated: off` and runs without it, never a decline. Without the controller's shared ring
  it logs `refine cache needs the controller's shared ring: off`. `LLAMA_DKV_TEST_CACHE_ENOMEM=1` is test-only fault
  injection (gate C3).
- The cache is not in `DKV_STATUS`; only the log line says it is on.

**Why it stays opt-in.** The timing rule of PREREG-C241 passes: the knee arm p75 (the controller profile × 0.75) decodes
64K at 71.47 → **47.36** ms/token (16K −19.1%, 128K −39.0%). It adds about 0.107 of dense f16 KV in VRAM and in
`mem_total`; with D5's computed steady state of the default that is `mem_total` 0.660 / 0.630 at 64K / 128K, above
#114's 0.60 clause (computed, not measured).

Evidence (records `C:\Strata-exp\paper-runs\c241-cache\PREREG-C241.md`,
[#241](https://github.com/xenodeve/dynamic-kvcache/issues/241#issuecomment-7862570542)). PC RTX 5060 Ti, 4B F16
weights, PG-19, S = 128:
- On fork `d1fa63612-dirty.4f626f73` (the kernels unchanged up to the pin): C1 per-token output identical to the cache
  off at 16K, 64K and 128K for every arm; C2 overflow (share 0.02) identical; C3 ENOMEM logged and ran without; C4
  test-dkv-policy 8283188 checks, 0 failures; the decode figures above.
- Re-gated on `6d7964860` (tree `99323ca9`) at 16K (pg19-28988): unset == `off`, C1 p75, C2, C3, and C1 under
  `LLAMA_DKV_DIAG_PREFILL=exact`; test-dkv-policy 8283194 checks, 0 failures.
- Not covered: a device-vs-reference slot parity test, a rollback-mid-decode cell with the cache on, other machines.

## History: Phase 4 rev 4, K2b sorts once under the controller (#241)

| field | value |
|---|---|
| upstream | `agentionai/llama.cpp` @ `dc255f2a4b6e4211b555b0c05260b2523281f314` |
| fork | `xenodeve/llama.cpp-dkv` branch `main` @ `de73dd632a2f9d53e31420c2a8f21cf29b625754` (merge of fork PR #10 `perf/241-k2b-select`; its tree equals the branch head `9fb3a8307`, a message-only amend of `1681a5cea`, the commit built and gated) |
| patch | `phase4-rev4-241.patch` (upstream → fork commit, `git diff --binary --full-index`; sha256 in [`pin.json`](pin.json)) |
| tree after apply | `24dcf64cf2e7217437e299e456f0a2953e3a28a1`, equal to the fork commit's tree (checked 2026-12-19) |
| suite tarball | `git archive --format=tar.gz` of the fork commit, sha256 `57f5787871fb8c5e2f28febcbdf5b0c5e2fbf2867a0602199e57dcbd111ad074` with git 2.54.0.windows.1 |

**What changed from `7594a4469`: speed only; the output is byte-identical.** With the controller on, K2b
(`dkv_k_score_merge_select`) used to pick each refined unit by a full block-wide argmax over every unit. It now
bitonic-sorts the eligible units once, keyed by the aggregate's bits (descending) and then the unit id (ascending), which
is the order the argmax extracted in, and thread 0 walks that order with the same float adds and stop rule.
- The serial picks stay for the coverage curve, for an aggregate the key cannot order (NaN, negative) and when the sort
  keys (`ctrl_sort`, 4 KV heads × next_pow2(units) × 8 B, 256 KiB at 64K) could not be allocated. That allocation
  failure is silent: no log line and no DKV_STATUS field.
- `LLAMA_DKV_SEL_CTRL=off` and the fixed-K path do not change.

Evidence (records `C:\Strata-exp\paper-runs\k2b-sort\PREREG-K2B.md`,
[#241](https://github.com/xenodeve/dynamic-kvcache/issues/241#issuecomment-7851533960)). Gates on `1681a5cea` against
`a3658e7c5` (the tree of `7594a4469`), PC RTX 5060 Ti, 4B F16 weights, pg19-22424, S = 128, each per-token
byte-identical:
- G1: the default at 16385 and at 65537 (two repeats).
- G2: an explicit `LLAMA_DKV_SEL_CTRL` beside `LLAMA_DKV_DIAG_SEL_UNITS=768`.
- G3: a coverage-curve run (serial picks) against the default (sorted).
- Decode at 65537: 83.14 → **72.34** ms/token (medians of two repeats; `LLAMA_DKV_SEL_CTRL=off` measured 29.4 on the same
  machine in D7d). Not measured: other lengths, other machines.

## History: Phase 4 rev 4, the default controller falls back to the fixed K (#239)

| field | value |
|---|---|
| upstream | `agentionai/llama.cpp` @ `dc255f2a4b6e4211b555b0c05260b2523281f314` |
| fork | `xenodeve/llama.cpp-dkv` branch `main` @ `7594a44692e319c96384f64278c2edea0db09715` (merge of fork PR #9 `fix/239-ctrl-fallback`; its tree equals the reviewed branch head `e47e44559`, a comment-only commit on top of `a3658e7c5`, the commit built and gated) |
| patch | `phase4-rev4-239.patch` (upstream → fork commit, `git diff --binary --full-index`; sha256 in [`pin.json`](pin.json)) |
| tree after apply | `790b690129c243b5378d3a9fc7db820f9cdb39a2`, equal to the fork commit's tree (checked 2026-12-19) |
| suite tarball | `git archive --format=tar.gz` of the fork commit, sha256 `c4a8f04cdcbb50f41225157bb62ac2e1d68d4055a722a2330feb9d7592013792` with git 2.54.0.windows.1 |

**What changed from `04a141260`. The default output does not change when the controller's ring fits.** When
`dkv_init` reports out of memory for the **default** controller's shared ring, the context retries once with the fixed
K plan (128 units, ring 512), provided that ring is the smaller one (from about 64K tokens up). It then runs as
`LLAMA_DKV_SEL_CTRL=off` instead of declining to dense, and DKV_STATUS carries `ctrl_fallback=fixed_k`.
- An explicit `LLAMA_DKV_SEL_CTRL` never falls back: it declines (`reason=init_failed`).
- Below about 64K tokens the fixed ring is the larger one, so an out-of-memory default context still declines to dense.
- A failed controller-buffer allocation now declines with `reason=ctrl_alloc` (was `diag_alloc`).
- `LLAMA_DKV_TEST_CTRL_INIT_ENOMEM=1` is test-only fault injection: it reports out of memory for the controller's ring
  without allocating, so the retry runs. Never set in a measurement.
- The phase4 paper runner refuses an SFA16 row whose DKV_STATUS names `ctrl_fallback` (`refusal=ctrl_fallback:fixed_k`).

Evidence (records `C:\Strata-exp\paper-runs\b239-fallback\PREREG-B239.md`,
[#239](https://github.com/xenodeve/dynamic-kvcache/issues/239#issuecomment-7848232539)): policy tests 8283142 checks, 0
failures (the 5 new checks red against stubs first). Gates on `a3658e7c5`, PC RTX 5060 Ti, 4B F16 weights, pg19-22424 at
65537 tokens:
- G1: the injected default runs with `ctrl_fallback=fixed_k` and is per-token byte-identical to `LLAMA_DKV_SEL_CTRL=off`.
- G2: the default (no injection) is per-token byte-identical to `04a141260` and prints no `ctrl_fallback`.
- G3: an explicit `LLAMA_DKV_SEL_CTRL` plus the injection declines (`active=0 reason=init_failed`).
- Not tested: the real free-VRAM pre-check (the gate injects the failure before it); the fixed plan skips that pre-check,
  so a real squeeze could overcommit, as before this pin.

## History: Phase 4 rev 4, the refine-count controller is the default (#227 D6)

| field | value |
|---|---|
| upstream | `agentionai/llama.cpp` @ `dc255f2a4b6e4211b555b0c05260b2523281f314` |
| fork | `xenodeve/llama.cpp-dkv` branch `main` @ `04a14126008a716c34140bca816cfe9c2e30aea5` (merge of fork PR #8 `feat/227-ctrl-default`; its tree equals the reviewed branch head `2b498890e`, the commit built and gated) |
| patch | `phase4-rev4-227e.patch` (upstream → fork commit, `git diff --binary --full-index`; sha256 in [`pin.json`](pin.json)) |
| tree after apply | `437c9685bdd80b5f36856eda180089d8c11bcf98`, equal to the fork commit's tree (checked 2026-12-18) |
| suite tarball | `git archive --format=tar.gz` of the fork commit, sha256 `031be3290cd498d42f3afa170e3c06ebb0f085f8347329004df9eaa049d2baf3` with git 2.54.0.windows.1 |

**What changed from `8b8e81079`. The default output changes.** With no selection variable set (`LLAMA_DKV_SEL_CTRL`,
`LLAMA_DKV_SEL_RULE`, `LLAMA_DKV_DIAG_SEL_UNITS` all unset), SFA16 now runs the refine-count controller at D5's `ctrl`
setting, `0.92,1.79,0.5717,0.9` (developer ruling 2026-12-18, recorded in [#227](https://github.com/xenodeve/dynamic-kvcache/issues/227#issuecomment-7842554987): a base feature of DKV, switch now, setting ctrl). It
plans one shared ring of every eligible unit (D4), so the count per step follows the attention data and the context,
not a fixed 128.
- The default is not a diagnostic knob: it turns on no DKV_DIAG line and no counters by itself.
- `LLAMA_DKV_SEL_CTRL=off` restores the old default exactly: fixed K, 128 units per KV head per layer, ring 512.
- `LLAMA_DKV_SEL_RULE`, `LLAMA_DKV_DIAG_SEL_UNITS` and an explicit `LLAMA_DKV_SEL_CTRL` take the same code paths as in
  `8b8e81079` (G3 checks `SEL_UNITS` at runtime; `SEL_RULE` is checked by code path only, PREREG-D6 Deviation).
  A malformed one is warned and keeps the fixed K; it never becomes the controller silently.
- **Memory.** The default ring grows with `max_ctx`; the computed sizes are in `docs/ERRATA.md` DKV-34 (amended
  2026-12-18). When free VRAM was short the context declined to dense; #239 (the pin above) added the fixed-K
  fallback.
- **Rows before this pin ran the old default.** Any SFA16 row with no selection variable, measured on `8b8e81079` or
  earlier, is the fixed K 128 / ring 512 arm. On this pin the same arm is `LLAMA_DKV_SEL_CTRL=off`.

Evidence (4B F16 weights, RTX 5060 Ti, pg19-22424; records `C:\Strata-exp\paper-runs\d6-ctrl-default\PREREG-D6.md`,
[#227 D6](https://github.com/xenodeve/dynamic-kvcache/issues/227#issuecomment-7842554987)). The review-fix unit tests were red against `862933c76` (3 of 8283132 checks) and then green;
`test-dkv-paper-eval` 126 checks. Gates on a clean build of `2b498890e`
(DKV_DIAG `commit=2b498890e`):
- G1: the default is per-token byte-identical to the explicit `ctrl` setting at 16385 and 65537, with no DKV_DIAG line.
- G2: `LLAMA_DKV_SEL_CTRL=off` is byte-identical to B84 slim sfa16 (the old default) at 16385.
- G3: `LLAMA_DKV_DIAG_SEL_UNITS=768` is byte-identical to B84 slim sfa16 sel768 at 16385.
- G4: the 65537 default runs, all values finite.
- Quality of the `ctrl` setting on 12 held-out books (LANTA A100): `docs/benchmarks.md` (#227 D5). At 64K and 128K
  the median KL/`q8_0` is 0.56–0.83 in every arm; against `q8_0+rot` the geometric mean is 0.861 and 0.992 (point
  estimates), with pg19-38214 about 3× `q8_0+rot` at 128K.
  At 16K and 32K, and above 128K, it is not measured.

## History: Phase 4 rev 4, realtime refine-count controller as a knob (#227 D1-D4)

| field | value |
|---|---|
| upstream | `agentionai/llama.cpp` @ `dc255f2a4b6e4211b555b0c05260b2523281f314` |
| fork | `xenodeve/llama.cpp-dkv` branch `main` @ `8b8e8107965d5f61ca075a9a85e393c5a63f6a78` (merge of fork PR #7 `diag/227-ring-copies` after fork PR #6 `feat/227-sel-ctrl`; its tree equals the reviewed branch head `d90e6298f`, the commit built and measured) |
| patch | `phase4-rev4-227d.patch` (upstream → fork commit, `git diff --binary --full-index`; sha256 in [`pin.json`](pin.json)) |
| tree after apply | `b8a45fce461495229dcc120c776f96ee479b2714`, equal to the fork commit's tree (checked 2026-12-18) |
| suite tarball | `git archive --format=tar.gz` of the fork commit, sha256 `fb7751193a109ccd40dc8496c20bfdefa127c9d8c91d8919dc3db1d122f8dedb` with git 2.54.0.windows.1 |

**What changed from `a12c169a1`.** The new knobs are off by default. With them unset the per-token output does not change:
- **#227 D1 (fork PR #6).** `LLAMA_DKV_SEL_CTRL=tau,gamma,m0,alpha` sets the refine count per decode step and per KV head
  from the attention data: the count that covers `tau` of the step's selection mass, scaled by `(m/m0)^gamma` on an
  EMA (`alpha`) of the shadow's mass share. `LLAMA_DKV_DIAG_COV_CURVE=1` records the coverage curve the controller was
  fitted on (diagnostic). The knob is refused beside `LLAMA_DKV_SEL_RULE`.
- **#227 D2-D4 (fork PR #7).**
  - `ring_copies` (DKV_DIAG_STATS, paper-eval JSON) counts the refine units K3 copies into the ring.
  - `LLAMA_DKV_DIAG_RING_SHARED=1` uses one refine ring for all layers; K3 always copies. The ring takes 1/L of the per-layer rings' memory.
  - `LLAMA_DKV_SEL_CTRL` alone (no `LLAMA_DKV_DIAG_SEL_UNITS`) plans a shared ring of every eligible unit. The count is
    then bounded by the context alone; ring plus slot arrays are 0.033 of dense f16 KV at every length (computed).
  - Alone, tau must be < 1. Beside `SEL_UNITS` the D1 diagnostic path is unchanged.
- The default output gains one field: DKV_DIAG_STATS lines and the paper-eval JSON carry `ring_copies`.

Evidence (4B F16 weights; #227 comments; records `C:\Strata-exp\paper-runs\d1-engine\`, `d2-ring\`, `d3-shared-ring\`, `d4-real-knob\`, `pin-8b8e\`):
- No #227 knob set, RTX 5060 Ti, a clean build of `8b8e81079` (DKV_STATUS `commit=8b8e81079`): sfa16 (default path)
  and sfa16 sel768 (diag `LLAMA_DKV_DIAG_SEL_UNITS=768`) per-token byte-identical to B84 slim on pg19-22424 at 16385,
  the gate B85e used for `a12c169a1`.
- Shared ring byte-identical to per-layer rings on the PC (16K) and on LANTA A100 for 3 books × 64K/128K (6/6).
- `LLAMA_DKV_SEL_CTRL` alone byte-identical to the every-unit diag run on the same 6 (K2).
- Decode time with no ceiling ×0.978–1.006 against the capped per-layer ring (one run per cell, no repeats).
- Held-out quality of the controller: `docs/benchmarks.md` (#227 D1).

## History: Phase 4 rev 4, prefill buffers freed on decode (#222) and the per-step refine count (#227)

| field | value |
|---|---|
| upstream | `agentionai/llama.cpp` @ `dc255f2a4b6e4211b555b0c05260b2523281f314` |
| fork | `xenodeve/llama.cpp-dkv` branch `main` @ `a12c169a12c80c724640e610f9d55535dad6a3e3` (fork `main` fast-forwarded from `aee8db5b9` to the reviewed branch `feat/227-sel-rule`, fork PR #5, so the pinned commit is the one built and measured) |
| patch | `phase4-rev4-227.patch` (upstream → fork commit, `git diff --binary --full-index`; sha256 in [`pin.json`](pin.json)) |
| tree after apply | `170d5bf27b2354a751e9fa8126de55c21054722a`, equal to the fork commit's tree (checked 2026-12-16) |
| suite tarball | `git archive --format=tar.gz` of the fork commit, sha256 `18898ecf652c47b31057e1ce29767c842441abfd802e88db911c13abae63e0ef` with git 2.54.0.windows.1 |

**What changed from `aee8db5b9`.** No change to the per-token output with the #222/#227 knobs unset. By default the engine now frees VRAM on decode and logs it. Two changes, then a note on memory:
- **#222 step 1 (`3e59a9d46`, `a12c169a1`).** The engine frees the FP16 prefill history (`k_hist`/`v_hist`) and the merge
  scratch on the first single-token batch and allocates them again on the next multi-token batch. Steady-state (decode)
  VRAM drops; the prefill peak does not. `LLAMA_DKV_DIAG_HOLD_PREFILL=1` keeps the old footprint (the message of
  `3e59a9d46` calls it `LLAMA_DKV_HOLD_PREFILL`; the code reads the `DIAG_` name). A failed re-allocation fails that
  batch (`llama_decode` returns an error) rather than ending the process. Steps 2 and 3 of #222 (the duplicate exact
  tail, `ws_k1`/`stage_shift`) are not in this pin.
- **#227 (`3bad1ab86`, `06f07648d`).** The refine count can change every decode step (`dkv_set_step_sel`), and
  `LLAMA_DKV_SEL_RULE=a,p[,lo]` sets it from the context length: `min(cap, max(ceil(a·(units/1024)^p), lo))` with
  `units = t_end/16`. The knob is off by default. DKV_DIAG echoes it as typed (`rule=`). A floor above the units runs no rule.
- The ring is sized for the rule at capacity (padded `n_ctx`/16; B85 G2b), which sets its VRAM. The rule is refused beside
  `LLAMA_DKV_DIAG_SEL_UNITS`.

**Memory note.** The measured VRAM drop depends on `LLAMA_DKV_HIST_CAP`. memprobe6 read −648 MiB at 128K and −332 MiB at
  64K with `LLAMA_DKV_HIST_CAP=131072` (sel 1728, RTX 5060 Ti, peak unchanged), on the slim build of `3e59a9d46` with its
  review fixes. `a12c169a1` changes only the failure path. At the default cap (32768) the history has the same size at both
  lengths, so the drop is expected (computed, not measured) to be about equal there. Quote the cap with the number.

Evidence (4B F16 weights, RTX 5060 Ti; DKV LEDGER and #227 comments):
- With the #222/#227 knobs unset (each arm keeps its own clean-path and budget knobs), per-token KL files are
  byte-identical to `aee8db5b9` for dense, q8_0, q4_0, f16 window+tail, sfa16, sfa16 sel768 and sfa16 with every unit
  refined on the clean path, on pg19-22424 (B84, `3e59a9d46`) and pg19-9931 (B84c,
  `06f07648d`), at 16385.
- B85e (`a12c169a1`) repeats sfa16 and sfa16 sel768 identical to B84.
- #227's gates: B85, B85d, B85e.

Known and not fixed: with `LLAMA_GRAPH_SLOTS=1` on CUDA, a reused prefill graph's views can keep a pointer to a freed
buffer struct (the data pointer is right; only debug asserts read it). Batches that alternate between one token and many
free and allocate each time. Neither occurs in the paper runner (one prefill, then decode).

## History: Phase 4 rev 4, engine update #188 with diagnostic provenance (aee8db5b9)

| field | value |
|---|---|
| upstream | `agentionai/llama.cpp` @ `dc255f2a4b6e4211b555b0c05260b2523281f314` |
| fork | `xenodeve/llama.cpp-dkv` branch `main` @ `aee8db5b905ec4eec87260153f15f086c4ca2a69` (fork `main` fast-forwarded from `e1e3b7690` to the reviewed branch `diag/188-ref-provenance`, fork PR #4, so the pinned commit is the one built and measured) |
| patch | `phase4-rev4-188b.patch` (upstream → fork commit, `git diff --binary --full-index`; sha256 in [`pin.json`](pin.json)) |
| tree after apply | `4fd5cd96e19e5703fad1f8005804bd294ad4105a`, equal to the fork commit's tree (checked 2026-12-13) |
| suite tarball | `git archive --format=tar.gz` of the fork commit, sha256 `eceb52f3b653fe0dedd3977fcd1f091ab331f164fba28ad86dd67ac1efa63363` with git 2.54.0.windows.1 |

**What changed from `e1e3b7690` (#188).** Nothing in the default path. The fork adds diagnostic knobs, all off by
default, and provenance stamps:
- `LLAMA_DKV_DIAG_TAIL_KEEP` / `DIAG_SINK` (exact-tail and exact-sink lengths; DKV_STATUS `tail_keep=` / `sink=`);
- `LLAMA_DKV_DIAG_FLOAT_MATMUL` (quantized-weight matmuls go to f32 cuBLAS; DKV_STATUS `float_matmul=1`; a KL reader
  refuses a reference written on the other matmul path);
- `LLAMA_DKV_DIAG_ROT_V_UNQUANT` (rotates an unquantized V; it leaves no stamp, so the paper runner refuses arms that
  set it, #208);
- `LLAMA_DKV_DIAG_FA_VEC` (batched FlashAttention goes to the VEC kernel; DKV_STATUS `fa_vec=1`);
- reference headers stamp `prefill_one=1` and `cublas_compute=`;
- rows count FlashAttention dispatches per kernel (`fa_prefill` / `fa_decode`: mma_f16 / vec / tile / other; lower
  bounds, a 0 is reliable only for the batched prefill).

With every diagnostic knob unset, `e1e3b7690` and `e77e1b1cd` give byte-identical per-token KL files (4B F16 weights,
pg19-22424: dense, q8_0 and SFA16 at 16385; dense and SFA16 at 65537, above the default history cap; #188 B71), and
`aee8db5b9`, which differs from `e77e1b1cd` by a comment, gives byte-identical files to the `e77e1b1cd` build at 16385
(dense, SFA16 knobs unset, SFA16 all units on the clean batched path; B73). The paper runner ran on `e77e1b1cd` in
#188 B70 (15/15 rows OK, every row proving its attention path); B73 carries that to this build. Evidence: fork PR #4,
#188 ledger B60–B73 (B71 and B73 results: issue comments), [`docs/ERRATA.md`](../../docs/ERRATA.md) DKV-31, DKV-32.

## History: Phase 4 rev 4, engine update #188 (e1e3b7690)

| field | value |
|---|---|
| upstream | `agentionai/llama.cpp` @ `dc255f2a4b6e4211b555b0c05260b2523281f314` |
| fork | `xenodeve/llama.cpp-dkv` branch `main` @ `e1e3b769009f6471b89004b466db533c7d9208a5` (fork `main` fast-forwarded from `3fabecc49` to the reviewed branch `fix/188-refined-prefill`, so the pinned commit is the one built and measured) |
| patch | `phase4-rev4-188.patch` (upstream → fork commit, `git diff --binary --full-index`; sha256 `53ec4389dbde036352aa8d6e8cc9a2d17d14d818333258eaa045ec4d7f9e05d5`) |
| tree after apply | `009128c28a4d71f55a7159ab0234939ccd88807b`, equal to the fork commit's tree (checked 2026-12-11) |
| suite tarball | `git archive --format=tar.gz` of the fork commit, sha256 `677f4f3d3d0f0f030e7e8a7134750fb0f22a60be3235ba41d0a296645fa4e255` with git 2.54.0.windows.1 |

The tarball's gzip bytes depend on the git version that packed it, so another git can give another sha256 for the
same files. What the L4 build trusts is the commit inside the tarball: `setup_and_build.sh` reads it with
`git get-tar-commit-id` and builds with `-DGGML_SOURCE_COMMIT`, so every `DKV_STATUS` line names the commit. On the
VM, `run_vm_suite.py` refuses a row whose commit is not the tarball's (`ENGINE_COMMIT`); on this PC,
`aggregate_phase4.py` checks every row against this pin and marks any other run `not-pinned`.

**What changed from `3fabecc49` (#188).** SFA16 now prefills the history through the 3-bit base plus the nested
+4-bit refine (7-bit), not the 3-bit base alone, and K2a stores the true per-unit mass maximum; with it the decode
selection equals its CPU reference in the kernel test (T = 4K/32K/64K, D128 and D256 geometries; DKV-30). Two production knobs restore the old behaviour as an ablation, and every
`DKV_STATUS` line shows both: `LLAMA_DKV_PREFILL=refined|3bit` (default `refined`) and `LLAMA_DKV_UMAX_FIX=1|0`
(default `1`). With `LLAMA_DKV_PREFILL=3bit LLAMA_DKV_UMAX_FIX=0` this engine's KL rows equal `3fabecc49`'s field for field on
the #188 pilot (3 PG19 docs, 16/32/64K, Qwen3.5-4B and Llama-3.1-8B), and so do its dense, q8_0 and q4_0 rows (B26). The
fork also carries the `LLAMA_DKV_DIAG*` diagnostic knobs, all off by default. Evidence: #188 (ledger B25–B30) and
[`docs/ERRATA.md`](../../docs/ERRATA.md) DKV-29, DKV-30.

Pin gate on this commit (2026-12-11, RTX 5060 Ti, `C:/Strata-exp/pin-gate-188`): `check_dkv24` GREEN ((a) multi vs
single-chunk PPL rel 0.0029, (b)(c) path markers, (k) KL(single‖multi) mean 4.6e-6, top-1 1.0); smoke SHA dense =
SFA16 on Llama-3.1-8B, Gemma-12B and Qwen3.5-4B, each equal to the `3fabecc49` SHA (the smoke prompt is short, so
it guards the dense path and the build, not the changed prefill or selection). The 64K needle line reads 3/4 where
`3fabecc49` read 4/4; dense f16 misses the same needle on the same haystack, so the miss is not a DKV regression
(#188 B32). Four needles on one haystack cannot rank the two engines.

## History: Phase 4 rev 4, first engine (3fabecc49)

| field | value |
|---|---|
| upstream | `agentionai/llama.cpp` @ `dc255f2a4b6e4211b555b0c05260b2523281f314` |
| fork | `xenodeve/llama.cpp-dkv` branch `main` @ `3fabecc49cc9d4ad95ad60d9f97c62fc0901cf63` (squash merge of fork PR #1) |
| patch | `phase4-rev4.patch` (upstream → fork commit, `git diff --binary --full-index`; sha256 `30c4c703ed9d12b49fb5ac37d80773233185a0bf1856fc1d5be4cd610307b86c`) |
| tree after apply | `55dbe8e532cc3103880dfdb3f94c620e3b793922`, equal to the fork commit's tree (checked 2026-12-11) |
| suite tarball | `git archive --format=tar.gz` of the fork commit (what `phase4/bundle.py` packs), sha256 `5dc6a083c1af28b6b9656eaf1db62de0fc2cfb94f633efe6c7be677e6bce946e` with git 2.54.0.windows.1 |

The pilot KL rows of #182/#188 before the re-pin were measured on this engine; its `DKV_STATUS` lines name
`3fabecc49`. It carries the DKV-24 multi-chunk prefill fix (`a626cbb`, #179), a per-cache shift guard, the rewind
rule, `tools/dkv-paper-eval` and the build stamp. Its SFA16 prefills the history through the 3-bit base only
(DKV-29). Rebuild it with `git checkout 3fabecc49cc9d4ad95ad60d9f97c62fc0901cf63` or `phase4-rev4.patch`. Fork PR #1 lists the four review rounds and the evidence: smoke SHAs
dense = SFA16 on Llama-3.1-8B, Gemma-12B and Qwen3.5-4B, and `check_dkv24` GREEN.

## History: Phase 4 rev 3 (the source of the L4 Wave 2/3 numbers only, #173 #177 #178)

The rev 3 pin is the source of the Colab L4 **Wave 2 and Wave 3** runs only (`p4b3r`, `p4d3`, `p4b1q`, `p4b1r`, `p4b2r`,
`p4b1d`, `p4b2r2` and `p4d2` record tarball `c0b45a97…` in their `setup.log`). It is **not** the source of every Phase 4 number: Wave 1
(`p4b1`, `p4b2`, `p4b3`, `p4d1`) built from tarball `29bfb335…` (an earlier, superseded `p4b1` build used `2fed9f2e…`), reconciled to no commit, so its
numbers are unpinned; and the local RTX 5060 Ti rows are build `201a347`. See
[`docs/ERRATA.md`](../../docs/ERRATA.md) DKV-28.

| field | value |
|---|---|
| upstream | `agentionai/llama.cpp` @ `dc255f2a4b6e4211b555b0c05260b2523281f314` (the fork's `main` until #182) |
| fork | `xenodeve/llama.cpp-dkv` branch `phase4-rev3-source` @ `4069ba2a899f3ff9e11192152fa2c77a2c4fe373` |
| patch | `phase4-rev3.patch` (upstream → fork commit; sha256 `945fc4199df55edd48382df299e18fa78ea66a65f68ea1dfef0a439f44ec1624`) |
| tree after apply | `4c332ff35a9f4aaaac95dfabe2ae71f66629db13`, equal to the fork commit's tree (checked 2026-12-10) |
| suite tarball | `llamacpp-dkv-src.tar.gz`, sha256 `c0b45a97c469bc0f4c4383fd3de19bbf4eb5973083aecca632c9abc754d96970` |

**Provenance gap, found 2026-12-10.** The tarball the Wave 2/3 runs built from matched no commit. It was engine commit
`4954c77` plus uncommitted edits in six files: `dkv_kernels.cu`, `llama-graph.cpp`, `llama-kv-cache.cpp`,
`llama-kv-cache.h`, `llama-model.cpp` and `tools/dkv-phase4-eval/main.cpp`. It was packed with CRLF line endings.
`phase4-rev3-source` is that commit plus those edits with the CRs stripped. Every tarball file, with its CRs
stripped, equals the branch tree, and neither side has a file the other lacks. A tarball re-packed from the branch
therefore holds the same source, but it cannot reproduce the sha256 `c0b45a97...`, because that hash covers the CRLF bytes.
The hash identifies the upload the runs used; equality with the pin rests on the file-by-file comparison.

To rebuild rev 3: check out `4069ba2a899f3ff9e11192152fa2c77a2c4fe373`, or apply `phase4-rev3.patch` to the
upstream commit as below. The patch file is kept for that reason.

## Rebuild

```sh
git clone https://github.com/xenodeve/llama.cpp-dkv && cd llama.cpp-dkv
git checkout ba903a7d1159ed9e8d81555f3270d86aad79c244
# or, from the upstream base and this repo alone:
git -c core.autocrlf=false checkout dc255f2a4b6e4211b555b0c05260b2523281f314
git -c core.autocrlf=false apply <this repo>/third_party/llama.cpp-dkv/phase4-rev4-241-cache.patch
```

On Windows, check out with `core.autocrlf=false`. The patch is LF, and a CRLF checkout rejects every hunk. To run
on a Colab L4, follow [`phase4/README.md`](../../phase4/README.md).
