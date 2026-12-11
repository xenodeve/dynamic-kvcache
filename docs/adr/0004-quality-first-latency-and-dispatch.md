# 0004 — Quality first: dispatch by measured crossover, and only numerics-neutral latency work

- **Status:** Accepted (developer, 2026-12-09) — **implemented** on branch `feat/dkv-quality-first`
  (`c1870cd`, parent `afbd83d`), both knobs env-gated and default-off, verified locally; the quality-risky
  option is **rejected**. The refine-store expectation was measured and **corrected** (`ERRATA DKV-22`).
  **Amended 2026-12-10 (Amendment 1, below):** the dispatch crossover is unconfirmed and `LLAMA_DKV_AUTO` may carry
  no default.
- **Area:** Engine — SFA16 activation policy and per-step latency work.
- **Supersedes:** nothing. Constrains #174/#175/#176's activation-crossover text (see `ERRATA DKV-18`).
- **Build labels:** measured on `afbd83d` (RTX 5060 Ti, local); Colab L4 numbers are cited where they exist.

## Context

SFA16's decode cost is `dense_ms(L)` plus a **fixed per-step tax** that does not grow with context:
the K4 refine read over a fixed 128 units per KV head per step (128 units × 16 tokens = 2,048 tokens
refined per head), the K1 encode, and the K3 gather/launch. Measured on the RTX 5060 Ti with
Llama-3.1-8B-Instruct Q4_K_M (`afbd83d`, ms/token, q4_0 / f16 / SFA16):

| depth | q4_0 | f16 | SFA16 |
|---|---|---|---|
| 0 | 12.74 | 12.31 | 14.77 |
| 4K | 14.43 | 13.74 | 22.47 |
| 16K | 18.87 | 17.76 | 26.95 |
| 32K | 25.06 | 25.38 | 31.15 |
| 65K | 36.63 | 38.02 | 39.06 |
| 131K | 59.38 | OOM | 55.25 |

The fixed tax is ≈ +8 ms/token at short context, and the K2 term (∝ L) dominates only past roughly
**75K against f16** and **91K against q4_0** — the crossover is therefore a property of the card and
the model, not of the design. Meanwhile SFA16 already spends **less VRAM than f16 at every depth**
(8B: 9,232 MiB peak at d0 vs f16 15,962; Gemma-3-12B at d65K: 9,632 vs f16 12,230), because the memfix
build elides the dense k/v cache for DKV-owned layers.

Four ways to cut that tax were on the table: (a) adaptive Top-K (`pages_per_sel` 128 → 64/32 at short
context), (b) move the refine store from pinned host RAM into VRAM when the context is small,
(c) overlap the K1 encode with the FFN, (d) capture the whole step in a CUDA graph. Only (a) changes
what the attention reads — it decides how many tokens get the +4-bit refine instead of the 3-bit
shadow — so only (a) can move quality. The developer's primary objective is **quality at the q8_0
level** (the standing worth-it bar: median per-question KL vs E2 ≤ 1.5, `vram_frac` < 0.28125,
`mem_total` ≤ 0.60; `CLAUDE.md`), not the shortest step time.

## Decision

1. **Adaptive Top-K is rejected.** `cfg.pages_per_sel` stays at 128 (`ggml/src/ggml-cuda/dkv-adapter.cu:364`)
   and is a frozen constant of the Phase 4 measurement build. Speeding up short-context decode by
   reading fewer refined units is "forcing the accelerator" at the cost of the thing the project is for.
   Revisiting it requires a pre-registered quality ladder (PPL + needle + ΔPPL against dense f16 and
   q4_0 at the same lengths, scored by the existing G7/G3 rules) **before** any default changes, and a
   new ERRATA row if the ladder is run.
2. **Dispatch on the measured crossover (option 1).** Below the crossover the engine should not pay the
   tax at all: it runs the plain dense arm; at or above it, SFA16. Implemented as an activation-policy
   decision at context creation, not as a mid-sequence switch — a mid-sequence switch cannot be
   correct, because the dense k/v of earlier tokens is elided for DKV-owned layers and would have to be
   re-prefilled. Defaults come from a per-card table seeded with the one measured row (RTX 5060 Ti,
   8B: 75K vs f16, 91K vs q4_0) and are labelled *measured here, unmeasured elsewhere* until each card
   is measured. The VRAM trade must be stated wherever the threshold is quoted: choosing dense below
   the crossover costs ≈ +6.7 GiB of VRAM on the 8B card, so the dispatch is a speed-or-memory choice,
   not a free win.
3. **Numerics-neutral latency work proceeds.** In order of expected value:
   - **VRAM refine store for small contexts** — the refine bytes already live in VRAM-mapped pinned
     host memory (`dkv_kernels.cu:2291-2292`), so every step pays PCIe for a fixed 128 units/head. A
     `cudaMalloc`-backed store removes that traffic with byte-identical contents and the same kernels.
   - **Full-step CUDA graph** — already present behind `LLAMA_DKV_GRAPHS`
     (`dkv-adapter.cu:1055`); Phase 4 gate **G1** now requires `graph ON == graph OFF` byte-identical,
     which is the acceptance test for this knob.
   - **K1/FFN overlap** — deferred: the core is already queued on the caller's stream and an overlap
     needs the llama.cpp graph to interleave layers, which is a graph-builder change for a smaller win
     than the refine store. It stays a candidate, not a commitment.
4. **Quality is gated where it was registered.** No knob here may add a new pass/fail gate or relax one:
   G5a/G5b (speed/VRAM), G7 (PPL), G2/G3 (needles) remain the judges. A numerics-neutral change is
   accepted only when it reproduces the same SHAs as the unmodified path on the same build.

## Alternatives considered

- **Adaptive Top-K, accept a small quality loss** (the rejected option): cheapest code (the kernel's
  stable top-`sel` selection is already parameterised, `dkv_kernels.cu:1331-1480`), largest speed win at
  short context. Rejected by the developer: it trades exactly the property the project is measured on,
  and the trade would be made on the strength of one smoke context, not a ladder.
- **Leave everything on SFA16** (no dispatch): keeps a single code path and the VRAM saving at every
  depth, but hands every short-context request an ≈ +8 ms/token penalty for no quality gain. Rejected.
- **Move the crossover into the quality gates**: rejected — the crossover is a latency/memory decision
  and has no quality content; mixing it into G5a/G5b would obscure both.
- **Re-measure the crossover before implementing the knob**: rejected as an ordering, because the
  dispatcher's own default must be a measured row of the card it ships on; the measurement is the
  input to the default, not a substitute for the feature.

## Consequences

- Short-context requests get dense-speed decode and pay SFA16's VRAM advantage back; long-context
  requests keep today's behaviour. The threshold is per (model, card) and the table starts with one row.
- `pages_per_sel = 128` is frozen; a future change is an architecture decision that needs an ADR
  superseding this one plus a quality ladder — not a knob hidden behind an environment variable.
- The VRAM refine store adds a context-dependent VRAM allocation (≈ 131 MiB at 4K → ≈ 1 GiB at 32K on
  the 8B) and must be refused when it does not fit, falling back to the host store rather than failing.
  **Corrected after review:** CUDA 13.3's VMM overcommit lets `cudaMalloc` succeed beyond physical VRAM
  (11.8 GB on a 16 GiB card), so "does not fit" must be decided by a `cudaMemGetInfo` check, not by the
  allocation's return code.
- Every claim in this ADR is from `afbd83d`; the L4 crossover, the refine-store win and the graph win
  are unmeasured until the Phase 4 report's local section is extended with them. Quote none of them as
  measured on L4.

## Measured outcome (2026-12-09, `feat/dkv-quality-first` @ `c1870cd`)

Both knobs are implemented, default-off, and verified against `afbd83d` (same binary behaviour with the
env unset: dense d0 81.5 tok/s, SFA16 d0 68.2–68.5 tok/s, within run noise of the `afbd83d` binary).

- **`LLAMA_DKV_AUTO` / `LLAMA_DKV_MIN_CTX`**: at `max_ctx < min_ctx` the adapter declines in
  `dkv_adapter_setup()` before any allocation (`g_dkv.armed = false` at entry, so `take_arm()` cannot
  shrink the dense cache), prints one `auto-dispatch max_ctx=… < min_ctx=… -> dense arm` line, and reports
  `DKV_ACTIVE=0`; at or above it activates. `AUTO` wins over `LLAMA_DKV_SFA16=1`, and a sequential second
  context in one process cannot inherit the first one's arm. Default `min_ctx = 75000` is logged when used.
- **`LLAMA_DKV_REFINE=vram`**: byte-identical output (same `SMOKE_SHA256` on 8B and Gemma-3-12B), but the
  speed win is **depth-shaped, not the short-context win this ADR anticipated**: +0 % at d0, +0.6 % at 4 K,
  **+4.1 % at 16 K**. The reason is that K3's ring already caches 512 selected refine units per KV head and
  skips the store read on a hit — i.e. the short-context tax is refine compute plus K1/K3 launches, not the
  store read. The expectation in Decision item 3 is therefore **corrected in place** (`ERRATA DKV-22`); the
  knob remains a genuine numerics-neutral long-context win, and the ~512-unit ring capacity (≈ 8 K tokens
  per head) is the real crossover for it.
- Both knobs stay **off by default**. Turning either on for a shipped configuration needs its own measured
  row on the target card and a report entry, not just this ADR.

## Amendment 1 (2026-12-10) — the crossover is unconfirmed, so the dispatch carries no default

This amends the record; the text above is kept as written on 2026-12-09. Decision 1 (Adaptive Top-K rejected,
`pages_per_sel = 128` frozen), Decision 3 (numerics-neutral work, with the `ERRATA DKV-22` correction) and Decision 4
(G5a/G5b/G7/G2/G3 remain the judges) stand unchanged.

- **The measured basis of Decision 2 does not exist.** The local latency table in Context is build **`201a347`**, not
  `afbd83d`: every row of `C:\Strata-exp\phase4-runs\local-bench\H-8B.csv` has `build_commit: 201a347` in its companion
  `H-*.stdout`, and no pack records `afbd83d`. At 65K, the deepest depth with a valid `f16` row, SFA16 is
  **25.593 tok/s / 39.07 ms/token** against `f16` 26.305 / 38.02 and `q4_0` 27.304 / 36.63: **slower than both**. The
  table's `f16` 131K cell is not an OOM: that row ran **0.292 tok/s (≈3,429 ms/token)** with rc 0 and is unusable. So
  `≈75K` vs `f16` is an extrapolation: **the `f16` crossover is unmeasured on this card**. SFA16 does beat `q4_0` at
  131K (18.106 vs 16.843), so the `q4_0` crossover is measured to lie between 65K and 131K, and `≈91K` is an
  interpolation inside that bracket (`ERRATA DKV-27`; the `ERRATA DKV-18` 2026-12-09 update is
  corrected to match).
- **The fixed tax is not a flat +8 ms.** Over `q4_0` it is +2.0 / +8.0 / +8.1 / +6.0 / +2.4 ms/token at
  d0 / 4K / 16K / 32K / 65K. Read Context's "≈ +8 ms/token at short context" as 4K–16K only.
- **Decision 2 is amended:** the dispatch stays implemented and default-off, but is **unconfirmed**. The per-card table
  holds one row that measures no `f16` crossover and only brackets the `q4_0` one, so it is labelled *unmeasured*, not "measured here", until one measured
  row per (model, card) exists.
- **No default threshold.** `LLAMA_DKV_AUTO` must not carry a default: the knob may activate only when
  `LLAMA_DKV_MIN_CTX` is set explicitly. The `min_ctx = 75000` default named in Measured outcome is **withdrawn**;
  removing it from the engine is tracked in #182. Re-adding a default needs one measured row on the target card and a
  report entry, not this ADR alone.
- **Build labels, corrected.** Only the Context latency table is `201a347`. Measured outcome and Review findings are
  `feat/dkv-quality-first` @ `c1870cd` as they say. "Every claim in this ADR is from `afbd83d`" (Consequences) is
  withdrawn: the L4 numbers carry a tarball, not a commit (`ERRATA DKV-28`).
- **The quality evidence near the crossover is not usable yet.** D3's 1M curves ran with a failed rollback: the
  adapter refused **96,796** mid-sequence removals, the tool warned once per process, and it still wrote `OK` rows for
  16K–524K (`w2-pulled/p4d3-ext/suite_out/logs/ladder_run_sfa16_16384-1048576_nd4_ppl4096.log`). Until they are
  re-measured with a fail-closed rollback (#182), no crossover or dispatch statement may cite them.

**Evidence:** `C:\Strata-exp\audit-2026-12-10\CONSOLIDATED-HUNT-2026-12-10.md` §3 R1–R3, R8, §32;
`n5\CLAIMS-REGISTER.md` D-05; `C:\Strata-exp\phase4-runs\local-bench\H-8B.csv`; Phase 4 report Part 4 (corrected).

## Review findings (independent review of `c1870cd`, 2026-12-09)

A second agent reviewed the commit against this ADR. It found **no defect in the default-off path** and
confirmed the three questions that mattered: (a) the only behaviour-affecting gates in llama.cpp are
post-setup (`g_dkv.armed`, `dkv_owned`, `g_dkv.active`), so an `AUTO` decline builds a stock dense cache and
a dense graph; (b) `dkv_free` cannot confuse host and device stores, and the two placement pointers are
mutually exclusive by construction; (c) nothing in the core depends on the store being host-mapped — every
access goes through `refine_dev` and no kernel changed. Two real items came out of it:

1. **Stale `active` on decline paths other than the threshold one (major, being fixed).** `armed` is cleared
   at setup entry but `active` was cleared only in the `max_ctx < min_ctx` branch, so a *different* decline
   (geometry mismatch, `dkv_init` OOM after a successful context) could leave `active` true with tensor
   pointers from a freed context, and `build_attn_dkv` would then be entered instead of the dense path. The
   fix clears the whole binding state at setup entry and adds a test-only forced-init-failure path so the
   scenario is exercised, not argued.
2. **One live context per process (documented, not fixed).** The adapter is a singleton: a second live
   context can silently flip `active` under the first. That is pre-existing, but `AUTO` gives a new, non-env
   way to reach it, so it must be stated in the adapter header and never combined with speculative decoding
   or multi-context serving until the adapter is per-context.
3. Smaller polish: log arithmetic on `int64_t`, a distinct "declined by policy" message, a warning for an
   ignored `LLAMA_DKV_MIN_CTX`, freeing by the placement flag rather than by a null check, the CUDA error
   string on the VRAM-fallback line, a `refine=` log on the core-reuse path, and a zeroing memset of the
   refine store so "same bytes" holds unconditionally.

There is **no automated gate** for either new branch yet (dispatch matrix, forced allocation failure); the
"verified" status therefore rests on the manual runs recorded above plus the re-run after the fix. That is
acceptable while both knobs are off, and is the first thing to add before either becomes a default.

**Round-2 outcome.** All seven items are fixed in `a597845` and re-verified: the context binding is cleared
at setup entry, the forced-init-failure test shows the second context running dense (81.3 tok/s) with no
crash, the refine store is zeroed on both placements with SHAs unchanged, and the dispatch matrix and
default-off behaviour are unchanged. Two items were still open at that point and are handled separately:
the store is zeroed but nothing forces a *fit* check (see the VMM-overcommit note above), and the review
surfaced a **pre-existing** abort on the `core reused` path (`dkv_set_ecc_config failed` after a context is
freed) that reproduces on `afbd83d` as well — recorded as `ERRATA DKV-23`, not caused by this work, and
fixable by resetting the stream at the top of the reuse branch.

**Round-3 outcome (`ca30924`).** Both open items are closed and re-verified by the developer independently
of the worker: (i) the reuse branch resets the stream (`dkv_set_stream(core, NULL)`) before the rollback and
the ECC publish, so `llama-bench -p 512 -n 0 -d 0,0` now returns rc 0 with two `pp512` rows and no
`dkv_set_ecc_config` error — `ERRATA DKV-23` updated with the fix commit; (ii) a `cudaMemGetInfo` fit check
now precedes the device allocation, so an overcommitting `cudaMalloc` cannot "succeed" beyond physical VRAM —
at `-c 360192` on the 16 GiB card the store falls back with `refine=host(fallback)` (free 0.79 GB, need
11.8 GB), peak VRAM equals the host arm, and the smoke SHA is unchanged. SHA parity, the dispatch matrix and
default-off behaviour are all unchanged, and `pages_per_sel` is still 128 at `dkv-adapter.cu:479`. What
remains before either knob can ship on: a per-(model, card) measured row, an automated gate for the two new
branches, and the single-live-context constraint staying enforced by documentation only.
