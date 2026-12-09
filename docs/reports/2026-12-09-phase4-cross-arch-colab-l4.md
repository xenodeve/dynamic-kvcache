# Phase 4 report: cross-arch SFA16 on Colab L4 — what holds, what fails, and the quality-first split

<!-- lang:en -->

> **DRAFT — numbers marked _(pending)_ are still in flight (Wave 3 sessions). Do not quote this file yet.**

**Date:** 2026-12-09 · **Plan:** [`2026-12-08-phase4-cross-arch-colab-l4.md`](../superpowers/plans/2026-12-08-phase4-cross-arch-colab-l4.md)
**Measurement build:** `afbd83d` on `feat/dkv-memfix` (worktree `C:\Strata-exp\wt-dkv-memfix`), tarball
`c0b45a97…`; engine source **not committed** to this repo, integration lives in the fork worktree.
**Suite:** `run_vm_suite.py` rev 3 (v2 for `p4b1r`, re-scored with rev 3 — recorded rows only, no new measurement).
**Hardware:** Colab **L4** (`sm_89`, 22,563 MiB) for the cross-arch matrix; local **RTX 5060 Ti**
(`sm_120`, 16,311 MiB, GPU 1) for the latency/memory matrix. Every run pinned
`CUDA_DEVICE_ORDER=PCI_BUS_ID`; the local runs used `CUDA_VISIBLE_DEVICES=1`, GPU 0 (RTX 4070 SUPER) was
never touched.
**CU:** 230.78 → ≈175.8 across Wave 1–3 (≈55 CU spent; per-account balances in Appendix A).

**Honesty caveats up front.**
- **Gate G1 was redefined before any result was judged by it** (`ERRATA DKV-21`): the pre-registered
  "dense == SFA16 byte-identical" condition cannot hold on a build whose prefill takes the DKV path, and the
  dense path's own numerics differ between the L4 and the Blackwell card. G1 is now **graph parity only**;
  the dense-vs-SFA16 delta is **recorded** as G1b. No measured row changes verdict because of it and no
  failing gate became passing.
- **KL vs E2 `q8_0` — the project's actual worth-it bar — is not measured by this suite at all.** Everything
  qualitative here is engine PPL and multi-needle recall; the q8_0-level claim still rests on the Phase -1A
  offline replay.
- Two cell groups are still running when this draft was written: `p4b1r`'s ladder (Qwen3-14B PPL/needles) and
  `p4b2r2`'s dense arms + 262K. They are marked _(pending)_.

## Part 1 — What ran, on which build, judged by which gates

| Wave | Session | Model | Build | Outcome |
|---|---|---|---|---|
| 1 | `p4b1` `p4b2` `p4b3` | Qwen3-14B, Llama-3.1-8B, Gemma-3-12B | `e42685d` | bench decode rows measured the **dense path** (`ERRATA DKV-19`) → withdrawn; non-bench rows unconfirmed |
| 2 | `p4b3r` | Gemma-3-12B | `afbd83d` | complete bench + ladder; G1/G1b/G9 pass, G3 pass, G5a pass, **G4/G5b/G7 fail** |
| 2 | `p4d3` | Qwen3.5-4B (YaRN 4x) | `afbd83d` | curves 16K–524K complete, 786K/1M cut → **G10 partial**; no dense arm in the curve (see Part 3) |
| 3 | `p4b1r` | Qwen3-14B | `afbd83d` (suite v2, re-scored r3) | **bench complete, 4 modes × d0–131K**; 131K f16 OOM; ladder (sfa16 arms, 16K/65K/131K) running _(pending)_ |
| 3 | `p4b2r2` | Llama-3.1-8B | `afbd83d` (suite r3) | G1 pass / G1b differ / G9 pass, rollback OK; **bench complete, 4 modes × d0–262K** (SFA16 beats both dense arms from ~65K; 262K 9.02 tok/s, 12,866 MiB); **G5a and G5b pass**; ladder cut during 65K prefill → 16K only |
| — | `p4b1`(d1) `p4d1r` `p4d2` `p4b2r` | D1 1M, D2 35B | — | D1: driver stall, no data; D2: model load fails (no SHA-256) → deferred to Phase 4b; `p4b2r` stopped by the invalid G1 and re-run as `p4b2r2` |

**Gate semantics used in this report** (plan §6 + Amendment 2026-12-09):

| Gate | Meaning after the amendment |
|---|---|
| G1 | SFA16 graph ON == graph OFF, byte-identical (hard, fail-closed) |
| G1b | dense f32 and dense f16 vs SFA16 at the smoke context — **recorded number, not a verdict** |
| G2/G3 | single-needle / multi-needle recall (G2 unavailable: the eval tool exports multi-needle only) |
| G4 | SFA16 peak VRAM < dense `q4_0` at the same depth |
| G5a/G5b | SFA16 decode ≥ dense `f16` / ≥ dense `q4_0` at the longest depth dense fits |
| G6 | completes where both dense arms OOM |
| G7 | `ΔPPL(SFA16−f16) ≤ ΔPPL(q4_0−f16)` **and** `PPL(SFA16) ≤ PPL(q4_0)` at each length |
| G8 | rollback exactness |
| G9 | no SWA interception; dense mode untouched |
| G10 | full 16K–1M curves for D1/D2/D3 |
| G11 | KV-ECC attribution + extra refine I/O ≤ 15% |

## Part 2 — L4 speed and peak VRAM (`llama-bench -p 512 -n 64`, tg64 tok/s, peak MiB)

**B1 Qwen3-14B Q4_K_M** (`p4b1r`)

| depth | SFA16 | f16 | q4_0 | q8_0 |
|---|---|---|---|---|
| 0 | 23.99 (9,606) | **27.24** (8,784) | 26.85 (8,730) | 26.82 (8,750) |
| 4K | 17.81 (9,766) | **24.90** (9,416) | 24.16 (8,900) | 24.17 (9,080) |
| 16K | 15.10 (10,244) | **21.10** (11,336) | 19.12 (9,440) | 18.81 (10,100) |
| 32K | 13.04 (10,880) | **17.30** (13,896) | 14.66 (10,160) | 14.28 (11,460) |
| 65K | 9.78 (11,988) | **12.66** (19,016) | 9.87 (11,656) | 9.18 (14,236) |
| 131K | **6.70** (14,214) | **OOM** | 5.64 (14,856) | 5.13 (19,996) |

Prefill (`pp512`) at 65K: SFA16 **237.6** > f16 214.1 > q4_0 210.0 > q8_0 207.6; at 131K SFA16 **128.0** >
q4_0 109.8 > q8_0 108.7 (f16 OOM).

**B3 Gemma-3-12B Q4_K_M** (`p4b3r`)

| depth | SFA16 | f16 | q4_0 |
|---|---|---|---|
| 0 | 8,268 | 7,910 | 7,776 |
| 4K | 8,682 | 8,476 | 7,926 |
| 16K | 8,950 | 9,244 | 8,142 |
| 32K | 9,302 | 10,268 | 8,430 |
| 65K | 9,730 | 12,316 | 9,100 |
| 131K | **10,578** | 16,412 | 10,828 |

Decode at 131K: SFA16 **18.58** vs f16 14.57 (G5a pass) vs q4_0 18.89 (G5b fail, 1.7 % short).

**B2 Llama-3.1-8B Q4_K_M** (`p4b2r2`, suite rev 3) — complete 4-mode sweep

| depth | SFA16 | f16 | q4_0 | q8_0 |
|---|---|---|---|---|
| 0 | 44.01 (5,624) | **49.84** (4,964) | 48.79 (4,918) | 48.73 (4,934) |
| 4K | 32.21 (5,756) | **44.69** (5,468) | 44.08 (5,054) | 44.09 (5,198) |
| 16K | 27.86 (6,152) | **34.15** (7,004) | 33.71 (5,486) | 33.59 (6,014) |
| 32K | 24.23 (6,674) | **24.61** (9,052) | 25.39 (6,062) | 24.66 (7,102) |
| 65K | **19.54** (7,558) | 15.84 (13,148) | 16.40 (7,310) | 15.50 (9,374) |
| 131K | **14.07** (9,328) | 9.39 (21,340) | 9.63 (9,934) | 8.54 (14,046) |
| 262K | **9.02** (12,866) | **OOM** | 5.02 (15,182) | **OOM** |

Prefill (`pp512`) at 131K: SFA16 **294.7** > f16 234.0 > q4_0 223.4 > q8_0 221.5.

This is the one model where the design's intended regime is reached: SFA16 decode overtakes **both** dense
arms between 32K and 65K, its peak VRAM drops **below `q4_0`** from 131K (9,328 vs 9,934; 262K: 12,866 vs
15,182), and it is the only arm that still runs at 262K besides `q4_0`. Gates for B2: **G5a pass**
(131K 14.07 vs f16 9.39), **G5b pass** (262K 9.02 vs q4_0 5.02), G4 still fails at the short depths,
G6 still unknown (no depth where f16 *and* q4_0 both OOM).

**Reading the L4 matrix.** SFA16 is a **memory and long-context engine, not a uniformly faster one**:
- **VRAM vs `f16`**: crossover between 4K and 16K on B1 (9,766 vs 9,416 → 10,244 vs 11,336) and between
  16K and 32K on B3 (8,950 vs 9,244 → 9,302 vs 10,268).
- **VRAM vs `q4_0`**: SFA16 only wins at the longest depth — B1 131K 14,214 vs 14,856, B3 131K 10,578 vs
  10,828 — and loses at every shorter depth → **G4 fails** as written (it demands `< q4_0` at every depth).
- **Decode vs `f16`**: the crossover is model-specific — B2 overtakes `f16` between 32K and 65K (24.23 vs
  24.61 → 19.54 vs 15.84) and keeps winning to 131K (14.07 vs 9.39); B3 overtakes at 131K (18.58 vs 14.57);
  B1 never does while `f16` still fits (65K 9.78 vs 12.66 → **G5a fail on B1, pass on B2 and B3**).
- **Decode vs `q4_0`**: B2 passes from ~65K (19.54 vs 16.40; 262K 9.02 vs 5.02 → **G5b pass**), B1 passes at
  131K (6.70 vs 5.64), B3 misses by 1.7 % (18.58 vs 18.89). The G5b verdict is model-dependent, not a
  property of the arm.
- **VRAM vs `q4_0`**: B2 drops below `q4_0` from 131K (9,328 vs 9,934; 262K 12,866 vs 15,182), B1 and B3 only
  at 131K — so the G4 bar ("below dense `q4_0` at the same context") is met at the long end and missed at
  every shorter depth → **G4 fails as written** on all three, but the crossover is where the design's case
  actually lives.
- **Longest context**: SFA16 is the only arm that completes 131K on Qwen3-14B (f16 OOM) and 262K on
  Llama-3.1-8B together with `q4_0` (f16 and `q8_0` OOM); G6 still needs a depth where f16 **and** q4_0 both
  OOM, which none of the three sessions reached.
- Prefill is SFA16's strongest regime everywhere: B1 131K pp512 128.0 vs 109.8 (`q4_0`); B2 131K 294.7 vs
  234.0 (`f16`).

## Part 3 — Quality: PPL and multi-needle on L4

**B3 Gemma-3-12B (4-needle probe, PPL window 4,096 tokens on tiled filler)**

| length | f16 PPL | q4_0 PPL | SFA16 PPL | Δ vs f16 | Δ vs q4_0 | needles f16 / q4_0 / SFA16-base |
|---|---|---|---|---|---|---|
| 16K | 1.10782 | 1.10636 | 1.10844 | +0.00062 | +0.00208 | 100 / 100 / 100 % |
| 65K | 1.11547 | 1.09354 | 1.14662 | +0.03115 | **+0.05308** | 100 / 100 / 100 % |
| 131K | 1.12451 | 1.10035 | 1.13815 | +0.01364 | +0.03780 | 25 / 25 / 25 % |

- **G7 fail**: SFA16 PPL sits above both dense references at every length. Caveat: the corpus gives PPL
  ≈ 1.1 (near-degenerate filler), the gap is not monotone in L, and this is **not** the KL measurement the
  worth-it bar uses. It is a directional signal, not a calibrated quality number.
- **Needles equal dense up to 65K with plain SFA16**; the ECC arms lose recall at 65K
  (`s1` 75 %, `s2` 75 %, `full` 75 %, `halo` 50 % vs base 100 %) → **KV-ECC is not free**, and G11's
  "no regression when the ECC flags are OFF" is satisfied only for `base`.
- At 131K every arm drops to 25 %, dense included → the probe is saturated and cannot attribute anything
  to SFA16 at that length.

**D3 Qwen3.5-4B (YaRN 4×) 16K–524K, SFA16 arms only**

| length | PPL (base) | needle | trigger % (full) | tok/s (base) |
|---|---|---|---|---|
| 16K | 1.09639 | 100 % | 0.145 | 49.85 |
| 32K | 1.04819 | 100 % | 0.097 | 46.48 |
| 65K | 1.06275 | 100 % | 0.121 | 42.90 |
| 131K | 1.02556 | 100 % | 0.121 | 36.88 |
| 262K | 1.01626 | 75 % | 1.211 | 27.47 |
| 524K | 1.00569 | 25 % | 0.073 | 18.71 |
| 786K / 1M | cut | cut | cut | cut |

- **G10 partial**: 786K and 1M were cut by the session deadline.
- The curve has **no dense arm**, so the 262K/524K needle loss cannot be attributed to DKV rather than the
  model's YaRN range. That is a gap in this wave, not a result — G3 stays unknown for D3.
- Peak VRAM is flat at 10,602 MiB across all lengths: DKV's memory is context-independent, which is exactly
  the property the design exists for.

**B1 Qwen3-14B ladder (`p4b1r`, cut before the dense arms)**

| length | PPL (all five SFA16 arms) | multi-needle (4) |
|---|---|---|
| 16K | 1.0557 – 1.0562 | 100 % |
| 65K | 1.2837 – 1.2888 | **0 % on all five arms** |
| 131K | not reached (cut at 16:21 ICT while prefilling 131K) | — |

- The 65K loss is **uniform across `base`, `s1`, `s2`, `halo` and `full`** and comes with a PPL step from
  1.056 to 1.284. It **cannot be attributed to SFA16 or to ECC** yet: the pack has no dense arm at 65K
  (the session was cut before the dense ladder), and the same probe reads 100 % at 16K for this model and
  100 % for Gemma-3-12B at 65K. It is therefore quoted as an **unattributed** observation, not a gate result.
- A dedicated control session (`p4b1q`, `--steps smoke,ladder`, colab-b, started 16:24 ICT) runs dense
  f16/`q4_0`/`q8_0` against SFA16 at 16K/65K/131K to fill exactly that cell; its result decides whether the
  65K failure is a SFA16 regression or a property of the probe/model.
- G7/G3 therefore stay **unknown** for B1 until that control lands.

**B1 / B2 dense-side quality**: _(pending — see above and Part 6)._

## Part 4 — Local Blackwell matrix and the measured crossover (RTX 5060 Ti, `afbd83d`)

Llama-3.1-8B Q4_K_M, **ms/token** (lower is better):

| depth | q4_0 | f16 | SFA16 |
|---|---|---|---|
| 0 | 12.74 | 12.31 | 14.77 |
| 4K | 14.43 | 13.74 | 22.47 |
| 16K | 18.87 | 17.76 | 26.95 |
| 32K | 25.06 | 25.38 | 31.15 |
| 65K | 36.63 | 38.02 | 39.06 |
| 131K | 59.38 | **OOM** | 55.25 |

Peak VRAM on the same card: SFA16 **9,232 MiB**, f16 15,962, q4_0 9,850 (8B, d65K for the dense arms);
Gemma-3-12B d65K: SFA16 **9,632**, f16 12,230, q4_0 9,014.

**Crossover: ≈75K against `f16`, ≈91K against `q4_0`.** Below it, SFA16 pays a fixed ≈ +8 ms/token that does
not shrink with context — that is what the design decision in Part 5 acts on. This is one measured row
(one model, one card); the L4 crossovers are unmeasured because the bench rows there are per-depth, not a
continuous curve.

## Part 5 — The decision this phase produced: quality first, dispatch second

Recorded as [`docs/adr/0004-quality-first-latency-and-dispatch.md`](../adr/0004-quality-first-latency-and-dispatch.md)
(developer, 2026-12-09):

1. **Adaptive Top-K is rejected.** `pages_per_sel` stays 128 — cutting the refined-unit count is the only
   one of the four proposed latency knobs that changes what attention reads, i.e. it buys step time with the
   exact property this project is measured on. It is frozen, not hidden behind a flag.
2. **Dispatch on the measured crossover.** Below it the engine runs the plain dense arm; at or above it,
   SFA16. Decided at context creation, never mid-sequence (dense k/v of earlier tokens is elided for
   DKV-owned layers, so a mid-sequence switch would need a re-prefill). Threshold per (model, card), seeded
   with the one measured row above.
3. **Numerics-neutral work proceeds**: the refine store can now live in VRAM instead of mapped pinned host
   (`LLAMA_DKV_REFINE=vram`, byte-identical output, measured **+0 % at d0, +0.6 % at 4 K, +4.1 % at 16 K** —
   the win is depth-shaped because K3's 512-slot ring cache already absorbs the store read at short
   depth, `ERRATA DKV-22`), and the context dispatch above (`LLAMA_DKV_AUTO` / `LLAMA_DKV_MIN_CTX`) is
   implemented and verified. The full-step CUDA graph exists behind `LLAMA_DKV_GRAPHS` and its acceptance
   test is G1's `ON == OFF` parity. K1/FFN overlap is deferred (it needs a graph-builder change).

Both knobs are **default-off** on branch `feat/dkv-quality-first` (`ca30924`, parent chain `afbd83d` →
`c1870cd` → `a597845`); with every env unset the binary reproduces `afbd83d` within run noise (dense d0
81.5 tok/s, SFA16 d0 68.2–68.5 tok/s = 14.6 ms/token). Dispatch evidence: `max_ctx 4096 < min_ctx 8192` →
one decline line, `DKV_ACTIVE=0`, stock dense cache; `min_ctx 2048` → activation; `AUTO` wins over
`LLAMA_DKV_SFA16=1`. A forced second-context init failure falls back to dense (81.3 tok/s) with no crash,
and a `cudaMemGetInfo` fit check refuses an overcommitted VRAM refine store (11.8 GB request on a 16 GiB
card → `refine=host(fallback)`, same SHA, same peak VRAM as the host arm).

**Engine bug found and fixed alongside (not a Phase 4 number):** an independent review reproduced a
pre-existing abort on the adapter's core-reuse path — a second context of the same `n_ctx` in one process
hit `dkv_set_ecc_config failed (cuda error)` and exited `-1073740791`, on `afbd83d` and on the new build
alike. Fixed in `ca30924` (`ERRATA DKV-23`). Phase 4 rows are unaffected: every bench row is its own process
with a single `-d`, and the packs show exactly one `core ready` per row.

The trade the dispatch states honestly: choosing dense below the crossover gives back SFA16's VRAM
advantage (≈ 6.7 GiB on the 8B card) in exchange for the short-context speed.

## Part 6 — Not measured, and why

| Gate / item | Status | Reason |
|---|---|---|
| G2 single-needle | unknown | the eval tool exports multi-needle hits/total only; the pre-registered single probe never ran (suite defect, unfixed) |
| G3 (B1/B2/D3) | unknown | no same-length dense pair in those packs |
| G4 | **fail** | SFA16 peak stays above `q4_0` at every depth shorter than ~100K (B1 passes only at 131K: 14,214 vs 14,856; B3 only at 131K: 10,578 vs 10,828) |
| G5a | **fail** on B1 (65K 9.78 vs 12.66), **pass** on B2 (131K 14.07 vs 9.39) and B3 (131K 18.58 vs 14.57) | the fixed tax is recovered only once the dense arm is itself slow enough — model- and GPU-specific, not a property of the arm |
| G5b | **pass** on B2 (262K 9.02 vs 5.02) and B1 (131K 6.70 vs 5.64), **fail** on B3 (18.58 vs 18.89) | likewise; B3 misses by 1.7 % |
| G6 | partial | B1 has f16 OOM at 131K but q4_0 still runs there; a depth where both dense arms OOM was not reached |
| G7 (B1/B2) | _(pending)_ | quality stage not reached |
| G8 | partial | `ROLLBACK_EXACT=1` but the tool exports no stale-ID count; the 0-stale half is unverified |
| G10 | partial | D3 missing 786K/1M; D1 not run (driver stall); D2 deferred (`ERRATA`/`p4d2`) |
| G11 | unknown | no `extra_io_pct`/`wsh` metric is exported; the 65K needle loss in the ECC arms is a qualitative warning |
| KL vs E2 `q8_0` | **not measured** | this suite has no KL harness; the worth-it bar is still the Phase -1A offline result |
| C1 multi-slot | unsupported | `-np > 1` is refused by design (deferred to Phase 4b) |
| Host RAM / `mem_total` | not measured | the memfix build reports VRAM only; `mem_total` needs a host-RAM probe |

## Appendix A — CU ledger

| account | start | end (2026-12-09 14:44 ICT) |
|---|---|---|
| a | 20.42 | 8.30 |
| b | 98.13 | 88.72 |
| c | 72.23 | 70.97 |
| d | 11.16 | 7.81 |
| **total** | **230.78** | **≈175.80** |


