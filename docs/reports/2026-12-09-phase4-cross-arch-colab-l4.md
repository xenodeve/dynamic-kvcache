# Phase 4 report: cross-arch SFA16 on Colab L4 — what holds, what fails, and the quality-first split

<!-- lang:en -->

> **Superseded — history only (2026-12-11, #182).** Every rev-3 row in this report is superseded by the paper-grade
> re-measure on the fixed engine (#182); quote none of them as a result. The Phase 4 "PPL" columns are a
> **repetition-window score**: the eval tool scores a strictly periodic filler paragraph (`dkv-phase4-eval`
> `main.cpp:327-334`, `:626`), so they detect catastrophic damage (they caught `ERRATA DKV-24`) but cannot rank arms
> or certify a small regression, and every G7 verdict here inherits that limit. Corrections:
> [`docs/ERRATA.md`](../ERRATA.md) DKV-24, DKV-27, DKV-28.
>
> **Status: all Wave 3 sessions are complete; no cell is _(pending)_.** Corrected 2026-12-10 from the audit
> (`C:\Strata-exp\audit-2026-12-10\n9\REPORT-CORRECTIONS.md`).

**Date:** 2026-12-09 · **Plan:** [`2026-12-08-phase4-cross-arch-colab-l4.md`](../superpowers/plans/2026-12-08-phase4-cross-arch-colab-l4.md)
**Measurement build:** tarball `c0b45a97…` (Wave 2/3, the pin in `third_party/llama.cpp-dkv/`; Wave 1 `29bfb335…`,
with an earlier superseded `p4b1` build on `2fed9f2e…`, unpinned, `ERRATA DKV-28`), operator-mapped to `afbd83d` — **no git commit is recorded in any pack**: every L4
`setup.log` says `fatal: not a git repository` / `ggml commit: unknown`, every L4 bench log says
`build_commit: "unknown"`, and **no pack contains `afbd83d`**. The local Blackwell rows are build **`201a347`**.
**Suite:** `run_vm_suite.py` rev 3 (v2 for `p4b1r`, re-scored with rev 3 — recorded rows only, no new measurement).
**Hardware:** Colab **L4** (`sm_89`, 22,563 MiB) for the cross-arch matrix; local **RTX 5060 Ti**
(`sm_120`, 16,311 MiB, GPU 1) for the latency/memory matrix. Every run pinned
`CUDA_DEVICE_ORDER=PCI_BUS_ID`; the local runs used `CUDA_VISIBLE_DEVICES=1`, GPU 0 (RTX 4070 SUPER) was
never touched.
**CU:** 230.78 → **142.75** across Waves 1–3 and the B1 controls (**≈88.03 CU** spent, of which ≈19.8 CU was a VM left idle; per-account balances in Appendix A).

**Honesty caveats up front.**
- **Gate G1 was redefined before any result was judged by it** (`ERRATA DKV-21`): the pre-registered
  "dense == SFA16 byte-identical" condition cannot hold on a build whose prefill takes the DKV path, and the
  dense path's own numerics differ between the L4 and the Blackwell card. G1 is now **graph parity only**;
  the dense-vs-SFA16 delta is **recorded** as G1b. No measured row changes verdict because of it and no
  failing gate became passing.
- **KL vs E2 `q8_0` — the project's actual worth-it bar — is not measured by this suite at all.** Everything
  qualitative here is engine PPL and multi-needle recall; the q8_0-level claim still rests on the Phase -1A
  offline replay.
- The two cell groups that were still running when the draft was written are complete: `p4b1r`'s ladder
  (16K and 65K for all five arms; 131K not reached) and `p4b2r2`'s dense arms + 262K. Nothing here is `(pending)`.

## Part 1 — What ran, on which build, judged by which gates

| Wave | Session | Model | Build | Outcome |
|---|---|---|---|---|
| 1 | `p4b1` `p4b2` `p4b3` | Qwen3-14B, Llama-3.1-8B, Gemma-3-12B | `e42685d` | bench decode rows measured the **dense path** (`ERRATA DKV-19`) → withdrawn; non-bench rows unconfirmed; tarball `29bfb335…`, **unpinned** (`ERRATA DKV-28`) |
| 2 | `p4b3r` | Gemma-3-12B | `afbd83d` | complete bench + ladder; G1/G1b/G9 pass, G3 pass, G5a pass, **G4 fail**, G5b indeterminate at n = 1, G7 indeterminate (repetition-window PPL, see banner) |
| 2 | `p4d3` | Qwen3.5-4B (YaRN 4x) | `afbd83d` | curves 16K–524K complete, 786K/1M cut → **G10 partial**; no dense arm in the curve (see Part 3) |
| 3 | `p4b1r` | Qwen3-14B | `afbd83d` (suite v2, re-scored r3) | **bench complete, 4 modes × d0–131K**; 131K f16 OOM; ladder final-cut: 16K and 65K complete for all five arms; 131K not reached |
| 3 | `p4b2r2` | Llama-3.1-8B | `afbd83d` (suite r3) | G1 pass / G1b differ / G9 pass, rollback OK; **bench complete, 4 modes × d0–262K** (SFA16 beats both dense arms from ~65K; 262K 9.02 tok/s, 12,866 MiB); **G5a and G5b pass**; ladder cut during 65K prefill → 16K only |
| 3 | `p4b1q` | Qwen3-14B | `afbd83d` | SFA16 ladder repeat only: 5 rows at 16K (PPL 1.05566–1.05618, 100 %), cut at 65K, **no dense rows** — not the dense control it was meant to be |
| 3 | `p4b1d` | Qwen3-14B | `afbd83d` | dense control: `f16` 16K 1.051921 / 4-of-4, 65K 1.031535 / 4-of-4; `q4_0` 16K 1.045192 / 4-of-4, 65K 1.016014 / 4-of-4, 131K 6.994423 / 0-of-4; `q8_0` 16K 1.051673 / 4-of-4 |
| — | `p4b1`(d1) `p4d1r` `p4d2` `p4b2r` | D1 1M, D2 35B | — | D1 (`p4d1`, Wave 1, unpinned) gave **21 dense bench rows** (`w1-pulled/p4d1/suite.tar.gz!suite_out/bench_sweep.csv`: `f16` 16K–262K OK then ERROR at 524K+; `q8_0` 16K–524K OK; `q4_0` 16K–262K OK; cut at 01:48:42Z inside `q4_0 d524288`; gates G1/G9/G8 pass, G5b fail) — only the rerun `p4d1r` stalled with no data; D2: model load fails (no SHA-256) → deferred to Phase 4b; `p4b2r` stopped by the invalid G1 and re-run as `p4b2r2` |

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

Decode at 131K: SFA16 **18.58** vs f16 14.57 (G5a pass) vs q4_0 18.89 (G5b **indeterminate**: 1.6 % short with n = 1 and no stddev, inside run-to-run noise; audit M14).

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
  131K (6.70 vs 5.64), B3 misses by 1.6 % (18.58 vs 18.89), a margin no n = 1 row can resolve, so B3's G5b is indeterminate. The G5b verdict is model-dependent, not a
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

- **G7 indeterminate (repetition-window PPL, see banner)**: SFA16 PPL sits above both dense references at every length (raw numbers in the table). Caveat: the corpus gives PPL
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
- **Not validated: this ladder ran with a failed rollback.** Only D3's ladder log contains the adapter's refusal —
  `dkv-phase4-eval: seq_rm(0,16384,-1) returned false (recurrent suffix rollback)`, then
  `dkv-adapter: seq_rm(16384, 16385) mid-sequence removal not supported in Phase 1`, **96,796 times** — and the tool
  warned once per process and still wrote `OK` rows for 16K–524K
  (`w2-pulled/p4d3-ext/suite_out/logs/ladder_run_sfa16_16384-1048576_nd4_ppl4096.log`). Every other ladder log
  (B3 ×4, B1 ×3, B2 ×2, local probes) has zero. The curve is internally consistent (one process, one ctx, one list)
  but the state rewind did not work, so these rows are **not validated**, and their absolutes carry ~0.7–1 %
  order/ctx effects (audit M20). Re-measure with a failed rollback made fatal (or a per-arm re-prefill) before using
  D3 as the prototype's evidence.
- Peak VRAM is flat at 10,602 MiB across all lengths because the eval tool allocates the run's max ctx (1M) for the
  whole `--lengths` list up front. **It is not evidence that DKV's memory is context-independent** (corrected
  2026-12-10; audit `CONSOLIDATED-HUNT-2026-12-10.md` §27).

**B1 Qwen3-14B ladder (`p4b1r`, cut before the dense arms)**

| length | PPL (all five SFA16 arms) | multi-needle (4) |
|---|---|---|
| 16K | 1.0557 – 1.0562 | 100 % |
| 65K | 1.2837 – 1.2888 | **0 % on all five arms** |
| 131K | not reached (cut at 16:21 ICT while prefilling 131K) | — |

- The 65K loss is **uniform across `base`, `s1`, `s2`, `halo` and `full`** and comes with a PPL step from
  1.056 to 1.284. It **cannot be attributed to SFA16 or to ECC** yet: the pack has no dense arm at 65K
  (the session was cut before the dense ladder), and the same probe reads 100 % at 16K for this model and
  100 % for Gemma-3-12B at 65K. It is therefore quoted as an **unattributed** observation, not a gate result — and the row itself is withdrawn by `ERRATA DKV-24`.
- A dedicated control session (`p4b1q`, `--steps smoke,ladder`, colab-b, started 16:24 ICT) runs dense
  f16/`q4_0`/`q8_0` against SFA16 at 16K/65K/131K to fill exactly that cell; its result decides whether the
  65K failure is a SFA16 regression or a property of the probe/model. (`p4b1q` was an SFA16 ladder repeat, 16K only — not the dense control; the control is `p4b1d`, which landed 2026-12-10.)
- **The control landed (2026-12-10, `p4b1d`, same build/card): dense f16 at 16K = PPL 1.0519 / needles 4/4, at 65K = PPL 1.0315 / needles **4/4**; dense `q4_0` at 16K = 1.0452 / 4/4 and at 65K = 1.0160 / **4/4**. Dense `q8_0` at 16K = 1.0517 / 4/4 (65K cut by the stage budget), and dense `q4_0` at 131K collapsed for the reference itself (PPL 6.99, 0/4), so 131K is not a usable quality length for this model.
- **This 65K pair is not a usable quality comparison, for two reasons.** (1) The SFA16 65K row (PPL 1.2837–1.2888, 0/4) is **withdrawn by `ERRATA DKV-24`**: Qwen3-14B is one of the `n_q ≥ 32` models whose multi-chunk prefill produced wrong hidden states on this build, so the row is a measurement artifact, not a result (`w3-b1r-final/suite_out/ladder.csv`). (2) In the dense control `p4b1d`, `f16` and `q8_0` ran `--lengths 16384,65536` while the SFA16 ladder ran `16384,65536,131072`, and the eval tool's haystack and needle ids depend on the whole list (audit M15): the same length under two lists reads 2/4 vs 4/4 needles and shifts PPL ~0.66 %, so those pairs are across different needle sets. `p4b1d`'s `q4_0` ran the ladder's list (`16384,65536,131072`, ctx 135,680; `dense_q4_0_16k65k131k`), so the `q4_0` pair is on one list; at 65K it is still void by (1). The `p4b1d` numbers stand as a dense reference. **No B1 65K quality verdict (G3/G7) may be quoted** until the fixed build is re-measured with one frozen `--lengths` list and a passing rollback.
- **Candidate mechanism, still to be tested:** the refine budget is fixed — SEL = 128 units/head × 16 = 2,048 tokens per head per step, 12.5 % of 16K but 3.1 % of 65K — while K2b selects top units from **3-bit** scores against 4× more competitors. Test only on the re-measured ladder: a needle in the last 2K tokens (tail-exact) at 65K, and SEL = 512 at 65K under a pre-registered ladder.

**B1 / B2 dense-side quality**: B1's dense control `p4b1d` landed (numbers above); the SFA16 side at 65K is withdrawn and pending re-measure; B2 has no 65K quality row.

**Update 2026-12-10 (corrected):** the dense control `p4b1d` stands as a dense reference, but the SFA16 65K row is withdrawn by `ERRATA DKV-24` and the control's `f16` and `q8_0` arms used a different `--lengths` list (M15; its `q4_0` used the ladder's list). B1's G3 is **pending re-measure**, not fail; G7 is indeterminate (repetition-window PPL, see banner): the one valid same-list pair, 16K below the DKV-24 boundary, reads SFA16 1.0560 vs `q4_0` 1.0452.

## Part 4 — Local Blackwell matrix and the crossover (RTX 5060 Ti, build `201a347`)

Llama-3.1-8B Q4_K_M, **ms/token** (lower is better):

| depth | q4_0 | f16 | SFA16 |
|---|---|---|---|
| 0 | 12.74 | 12.31 | 14.77 |
| 4K | 14.43 | 13.74 | 22.47 |
| 16K | 18.87 | 17.76 | 26.95 |
| 32K | 25.06 | 25.38 | 31.15 |
| 65K | 36.63 | 38.02 | 39.06 |
| 131K | 59.38 | ≈3,429 (0.292 tok/s; not OOM) | 55.25 |

Peak VRAM on the same card, each the run's maximum (the same value at every depth): 8B SFA16 **9,232 MiB**, f16
15,962, q4_0 9,850; Gemma-3-12B SFA16 **9,638**, f16 12,230, q4_0 9,014 (`H-Gemma12B.csv`; the earlier 9,632 was a typo).

**The `f16` crossover is unmeasured; the `q4_0` crossover lies between 65K and 131K.** At 65K — the deepest valid
`f16` row — SFA16 is 25.593 tok/s / 39.07 ms/token against `f16` 26.305 / 38.02 and `q4_0` 27.304 / 36.63, i.e.
slower than both; at 131K SFA16 beats `q4_0` (18.106 vs 16.843 tok/s). The only `f16` row above 65K ran 0.292 tok/s
(≈3,429 ms/token) and is unusable, not an OOM, so `≈75K` vs `f16` is an extrapolation; `≈91K` vs `q4_0` is an
interpolation inside the measured 65K–131K bracket. The SFA16 tax over `q4_0` is not a fixed +8 ms: it is
+2.0 / +8.0 / +8.1 / +6.0 / +2.4 ms/token at d0 / 4K / 16K / 32K / 65K (the cells above are rounded and differ from
`1000/tg64` by ≤ 0.043 ms). This is one local row on build `201a347`; the dispatch default is **unconfirmed**
(`ERRATA DKV-27`, `docs/adr/0004` Amendment 1), and the L4 crossovers are unmeasured.

## Part 5 — The decision this phase produced: quality first, dispatch second

Recorded as [`docs/adr/0004-quality-first-latency-and-dispatch.md`](../adr/0004-quality-first-latency-and-dispatch.md)
(developer, 2026-12-09):

1. **Adaptive Top-K is rejected.** `pages_per_sel` stays 128 — cutting the refined-unit count is the only
   one of the four proposed latency knobs that changes what attention reads, i.e. it buys step time with the
   exact property this project is measured on. It is frozen, not hidden behind a flag.
2. **Dispatch on the crossover (its measured basis is corrected below).** Below it the engine runs the plain dense arm; at or above it,
   SFA16. Decided at context creation, never mid-sequence (dense k/v of earlier tokens is elided for
   DKV-owned layers, so a mid-sequence switch would need a re-prefill). Threshold per (model, card), seeded
   with the one measured row above. **Corrected 2026-12-10:** that row measures no `f16` crossover and brackets the `q4_0` one only between
   65K and 131K (Part 4), so the
   dispatch is unconfirmed and carries no default (`ERRATA DKV-27`, ADR-0004 Amendment 1).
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
| G3 | **pending re-measure** on B1 (the withdrawn row read 0/4; its `f16`/`q8_0` pairs are across two `--lengths` lists, M15, the `q4_0` pair is on one); unknown on B2/D3; B3 passes | B1 needs one frozen list on the fixed build; B2's ladder was cut before 65K; D3 reached 524K but has no dense arm |
| G4 | **fail** | SFA16 peak stays above `q4_0` at every depth shorter than ~100K (B1 passes only at 131K: 14,214 vs 14,856; B3 only at 131K: 10,578 vs 10,828) |
| G5a | **fail** on B1 (65K 9.78 vs 12.66), **pass** on B2 (131K 14.07 vs 9.39) and B3 (131K 18.58 vs 14.57) | the fixed tax is recovered only once the dense arm is itself slow enough — model- and GPU-specific, not a property of the arm |
| G5b | **pass** on B2 (262K 9.02 vs 5.02) and B1 (131K 6.70 vs 5.64), **indeterminate** on B3 (18.58 vs 18.89) | likewise; B3 misses by 1.6 % at n = 1 with no stddev, inside run noise (audit M14) |
| G6 | partial | B1 has f16 OOM at 131K but q4_0 still runs there; a depth where both dense arms OOM was not reached |
| G7 | **indeterminate (repetition-window PPL, see banner)** on B1 and B3; B2 unknown. Raw: B1 16K SFA16 1.0560 vs `q4_0` 1.0452 (the one valid same-list pair; 65K withdrawn by DKV-24); B3 SFA16 above both dense arms at 16K/65K/131K (Part 3 table) | a non-repetitive PPL corpus in the #182 re-measure |
| G8 | partial | `ROLLBACK_EXACT=1` but the tool exports no stale-ID count; the 0-stale half is unverified |
| G10 | partial | D3 missing 786K/1M; D1 ran 21 dense bench rows but no 1M curve (cut inside `q4_0` 524K); D2 deferred (`ERRATA`/`p4d2`) |
| G11 | unknown | no `extra_io_pct`/`wsh` metric is exported; the 65K needle loss in the ECC arms is a qualitative warning |
| KL vs E2 `q8_0` | **not measured** | this suite has no KL harness; the worth-it bar is still the Phase -1A offline result |
| C1 multi-slot | unsupported | `-np > 1` is refused by design (deferred to Phase 4b) |
| Host RAM / `mem_total` | not measured | the memfix build reports VRAM only; `mem_total` needs a host-RAM probe. The 0.25/0.2525 quoted elsewhere is the Phase -1A **NVMe tier** (`mem_total_nvme`, 9 decision bins), not VRAM+RAM |

## Appendix A — CU ledger

| account | start (session opening) | end (2026-12-10 01:24 ICT) |
|---|---|---|
| a | 27.71 | 3.75 |
| b | 105.30 | 68.09 |
| c | 79.49 | 68.32 |
| d | 18.28 | 2.59 |
| **total** | **230.78** | **142.75** |

The earlier start column mixed two baselines: the per-account start values were the Wave-1 **closing** balances
(20.42/98.13/72.23/11.16 = 201.94) while the total 230.78 came from the driver-log **session openings**
(27.71/105.30/79.49/18.28, sum 230.78); the 28.84 discrepancy is exactly Wave 1's spend.

Total spent **≈88.03 CU**, of which **≈19.8 CU** was a VM left idle on colab-b for ~6.5 h after `p4b1q` was cut (the driver failed to stop it; the agent stopped it on return). All four accounts are back to `Active assignments = 0`.


---

# รายงาน Phase 4: SFA16 ข้ามสถาปัตยกรรมบน Colab L4 — อะไรที่ยังยืน อะไรที่พัง และการแยกงานแบบ quality-first

<!-- lang:th -->

> **ถูกแทนที่แล้ว เก็บไว้เป็นประวัติเท่านั้น (2026-12-11, #182)** ทุกแถวของ rev 3 ในรายงานนี้ถูกแทนที่ด้วยการวัดใหม่
> ระดับ paper บน engine ที่แก้แล้ว (#182) ห้ามอ้างแถวไหนเป็นผล · คอลัมน์ "PPL" ของ Phase 4 เป็น
> **คะแนนแบบ repetition-window**: eval tool ให้คะแนนการทำนาย filler ย่อหน้าเดียวที่วนซ้ำเป็นคาบ (`dkv-phase4-eval`
> `main.cpp:327-334`, `:626`) จึงจับความเสียหายรุนแรงได้ (จับ `ERRATA DKV-24` ได้) แต่ใช้จัดอันดับ arm หรือรับรอง
> regression เล็ก ๆ ไม่ได้ และคำตัดสิน G7 ทุกข้อในรายงานนี้ติดข้อจำกัดเดียวกัน · การแก้:
> [`docs/ERRATA.md`](../ERRATA.md) DKV-24, DKV-27, DKV-28
>
> **สถานะ: เซสชัน Wave 3 จบครบแล้ว ไม่มีเซลล์ไหน _(pending)_** แก้ตัวเลขเมื่อ 2026-12-10 ตาม audit
> (`C:\Strata-exp\audit-2026-12-10\n9\REPORT-CORRECTIONS.md`)

**วันที่:** 2026-12-09 · **Plan:** [`2026-12-08-phase4-cross-arch-colab-l4.md`](../superpowers/plans/2026-12-08-phase4-cross-arch-colab-l4.md)
**Measurement build:** tarball `c0b45a97…` (Wave 2/3 คือ pin ใน `third_party/llama.cpp-dkv/`; Wave 1 เป็น `29bfb335…`
(build `p4b1` ก่อนหน้าที่ถูกแทนแล้วใช้ `2fed9f2e…`) ซึ่งไม่ได้ pin, `ERRATA DKV-28`) ซึ่ง operator map ว่าเป็น `afbd83d` — **ไม่มี git commit ถูกบันทึกใน pack ไหนเลย**:
`setup.log` บน L4 ทุกไฟล์บอก `fatal: not a git repository` / `ggml commit: unknown`, bench log บน L4 ทุกไฟล์บอก
`build_commit: "unknown"` และ **ไม่มี pack ไหนมี `afbd83d`** ส่วนแถว Blackwell บนเครื่อง local เป็น build **`201a347`**
**Suite:** `run_vm_suite.py` rev 3 (v2 สำหรับ `p4b1r` แล้ว re-score ด้วย rev 3 — เฉพาะแถวที่บันทึกไว้ ไม่มีการวัดใหม่)
**Hardware:** Colab **L4** (`sm_89`, 22,563 MiB) สำหรับ matrix ข้ามสถาปัตยกรรม; เครื่อง local **RTX 5060 Ti**
(`sm_120`, 16,311 MiB, GPU 1) สำหรับ matrix latency/memory ทุก run pin
`CUDA_DEVICE_ORDER=PCI_BUS_ID`; run บนเครื่อง local ใช้ `CUDA_VISIBLE_DEVICES=1` ไม่ได้แตะ GPU 0 (RTX 4070 SUPER) เลย
**CU:** 230.78 → **142.75** ตลอด Wave 1–3 และ control ของ B1 (**ใช้ไป ≈88.03 CU** โดย ≈19.8 CU เป็น VM ที่ค้าง idle; ยอดคงเหลือรายบัญชีอยู่ใน Appendix A)

**ข้อควรระวังความซื่อตรงก่อนอื่น**
- **gate G1 ถูกนิยามใหม่ก่อนจะใช้ตัดสินผลแถวไหน** (`ERRATA DKV-21`): เงื่อนไข "dense == SFA16
  byte-identical" ที่ pre-register ไว้เป็นจริงไม่ได้บน build ที่ prefill เดินผ่าน DKV path และ numerics ของ
  dense path เองก็ต่างกันระหว่างการ์ด L4 กับ Blackwell ตอนนี้ G1 เหลือ **graph parity อย่างเดียว** ส่วน delta
  dense-vs-SFA16 ถูก **บันทึก** เป็น G1b ไม่มีแถวที่วัดแล้วแถวไหนเปลี่ยนคำตัดสินเพราะเรื่องนี้ และไม่มี gate
  ไหนที่เปลี่ยนจาก fail กลายเป็น pass
- **KL เทียบ E2 `q8_0` — เกณฑ์ความคุ้มค่าตัวจริงของโปรเจกต์ — suite นี้ไม่ได้วัดเลย** ทุกอย่างที่เป็น
  qualitative ในรายงานนี้คือ PPL ของ engine กับ multi-needle recall; คำกล่าวอ้างระดับ q8_0 ยังพึ่ง replay
  offline ของ Phase -1A อยู่
- สองกลุ่มเซลล์ที่ยังรันอยู่ตอนเขียนฉบับร่างจบแล้ว: ladder ของ `p4b1r` (16K กับ 65K ครบทั้งห้า arm; 131K ไม่ถึง) และ dense arms
  + 262K ของ `p4b2r2`; ไม่มีเซลล์ไหน _(pending)_ แล้ว

## ส่วนที่ 1 — อะไรได้รัน บน build ไหน และตัดสินด้วย gate ตัวไหน

| Wave | Session | Model | Build | ผลลัพธ์ |
|---|---|---|---|---|
| 1 | `p4b1` `p4b2` `p4b3` | Qwen3-14B, Llama-3.1-8B, Gemma-3-12B | `e42685d` | แถว decode ใน bench วัด **dense path** (`ERRATA DKV-19`) → ถอน claim; แถวที่ไม่ใช่ bench ยัง unconfirmed; tarball `29bfb335…` **ไม่ได้ pin** (`ERRATA DKV-28`) |
| 2 | `p4b3r` | Gemma-3-12B | `afbd83d` | bench + ladder ครบ; G1/G1b/G9 pass, G3 pass, G5a pass, **G4 fail**, G5b ตัดสินไม่ได้ที่ n = 1, G7 ตัดสินไม่ได้ (PPL แบบ repetition-window, ดู banner) |
| 2 | `p4d3` | Qwen3.5-4B (YaRN 4x) | `afbd83d` | curves 16K–524K ครบ, 786K/1M ถูกตัด → **G10 partial**; curve ไม่มี dense arm (ดูส่วนที่ 3) |
| 3 | `p4b1r` | Qwen3-14B | `afbd83d` (suite v2, re-score ด้วย r3) | **bench ครบ, 4 modes × d0–131K**; 131K f16 OOM; ladder final-cut: 16K กับ 65K ครบทั้งห้า arm; 131K ไม่ถึง |
| 3 | `p4b2r2` | Llama-3.1-8B | `afbd83d` (suite r3) | G1 pass / G1b differ / G9 pass, rollback OK; **bench ครบ, 4 modes × d0–262K** (SFA16 ชนะ dense ทั้งสอง arm ตั้งแต่ ~65K; 262K 9.02 tok/s, 12,866 MiB); **G5a กับ G5b pass**; ladder ถูกตัดระหว่าง prefill 65K → เหลือ 16K |
| 3 | `p4b1q` | Qwen3-14B | `afbd83d` | เป็นแค่ SFA16 ladder ซ้ำ: 5 แถวที่ 16K (PPL 1.05566–1.05618, 100 %), ถูกตัดที่ 65K, **ไม่มี dense row** — ไม่ใช่ dense control อย่างที่ตั้งใจ |
| 3 | `p4b1d` | Qwen3-14B | `afbd83d` | dense control: `f16` 16K 1.051921 / 4-of-4, 65K 1.031535 / 4-of-4; `q4_0` 16K 1.045192 / 4-of-4, 65K 1.016014 / 4-of-4, 131K 6.994423 / 0-of-4; `q8_0` 16K 1.051673 / 4-of-4 |
| — | `p4b1`(d1) `p4d1r` `p4d2` `p4b2r` | D1 1M, D2 35B | — | D1 (`p4d1`, Wave 1 ไม่ได้ pin) ได้ **bench dense 21 แถว** (`w1-pulled/p4d1/suite.tar.gz!suite_out/bench_sweep.csv`: `f16` 16K–262K OK แล้ว ERROR ที่ 524K+; `q8_0` 16K–524K OK; `q4_0` 16K–262K OK; ถูกตัดที่ 01:48:42Z ระหว่าง `q4_0 d524288`; gate G1/G9/G8 pass, G5b fail) — มีแค่ rerun `p4d1r` ที่ stall ไม่มีข้อมูล; D2: โหลด model พัง (ไม่มี SHA-256) → เลื่อนไป Phase 4b; `p4b2r` หยุดเพราะ G1 ที่นิยามผิด แล้วรันใหม่เป็น `p4b2r2` |

**ความหมายของ gate ที่ใช้ในรายงานนี้** (plan §6 + Amendment 2026-12-09):

| Gate | ความหมายหลัง amendment |
|---|---|
| G1 | SFA16 graph ON == graph OFF แบบ byte-identical (hard, fail-closed) |
| G1b | dense f32 กับ dense f16 เทียบ SFA16 ที่ smoke context — **ตัวเลขที่บันทึกไว้ ไม่ใช่คำตัดสิน** |
| G2/G3 | recall แบบ single-needle / multi-needle (G2 ใช้ไม่ได้: eval tool export มาแค่ multi-needle) |
| G4 | peak VRAM ของ SFA16 < dense `q4_0` ที่ depth เดียวกัน |
| G5a/G5b | decode ของ SFA16 ≥ dense `f16` / ≥ dense `q4_0` ที่ depth ยาวสุดที่ dense ยังอยู่ได้ |
| G6 | รันจบในจุดที่ dense ทั้งสอง arm OOM |
| G7 | `ΔPPL(SFA16−f16) ≤ ΔPPL(q4_0−f16)` **และ** `PPL(SFA16) ≤ PPL(q4_0)` ที่ทุกความยาว |
| G8 | rollback ต้อง exact |
| G9 | ไม่มีการ intercept SWA; dense mode ไม่ถูกแตะ |
| G10 | curves 16K–1M ครบสำหรับ D1/D2/D3 |
| G11 | attribut KV-ECC + refine I/O ที่เพิ่มขึ้น ≤ 15% |

## ส่วนที่ 2 — ความเร็วและ peak VRAM บน L4 (`llama-bench -p 512 -n 64`, tg64 tok/s, peak MiB)

**B1 Qwen3-14B Q4_K_M** (`p4b1r`)

| depth | SFA16 | f16 | q4_0 | q8_0 |
|---|---|---|---|---|
| 0 | 23.99 (9,606) | **27.24** (8,784) | 26.85 (8,730) | 26.82 (8,750) |
| 4K | 17.81 (9,766) | **24.90** (9,416) | 24.16 (8,900) | 24.17 (9,080) |
| 16K | 15.10 (10,244) | **21.10** (11,336) | 19.12 (9,440) | 18.81 (10,100) |
| 32K | 13.04 (10,880) | **17.30** (13,896) | 14.66 (10,160) | 14.28 (11,460) |
| 65K | 9.78 (11,988) | **12.66** (19,016) | 9.87 (11,656) | 9.18 (14,236) |
| 131K | **6.70** (14,214) | **OOM** | 5.64 (14,856) | 5.13 (19,996) |

Prefill (`pp512`) ที่ 65K: SFA16 **237.6** > f16 214.1 > q4_0 210.0 > q8_0 207.6; ที่ 131K SFA16 **128.0** >
q4_0 109.8 > q8_0 108.7 (f16 OOM)

**B3 Gemma-3-12B Q4_K_M** (`p4b3r`)

| depth | SFA16 | f16 | q4_0 |
|---|---|---|---|
| 0 | 8,268 | 7,910 | 7,776 |
| 4K | 8,682 | 8,476 | 7,926 |
| 16K | 8,950 | 9,244 | 8,142 |
| 32K | 9,302 | 10,268 | 8,430 |
| 65K | 9,730 | 12,316 | 9,100 |
| 131K | **10,578** | 16,412 | 10,828 |

Decode ที่ 131K: SFA16 **18.58** เทียบ f16 14.57 (G5a pass) เทียบ q4_0 18.89 (G5b **ตัดสินไม่ได้**: ขาด 1.6 % ที่ n = 1 ไม่มี stddev อยู่ในช่วง noise ระหว่างรัน; audit M14)

**B2 Llama-3.1-8B Q4_K_M** (`p4b2r2`, suite rev 3) — sweep ครบ 4 modes

| depth | SFA16 | f16 | q4_0 | q8_0 |
|---|---|---|---|---|
| 0 | 44.01 (5,624) | **49.84** (4,964) | 48.79 (4,918) | 48.73 (4,934) |
| 4K | 32.21 (5,756) | **44.69** (5,468) | 44.08 (5,054) | 44.09 (5,198) |
| 16K | 27.86 (6,152) | **34.15** (7,004) | 33.71 (5,486) | 33.59 (6,014) |
| 32K | 24.23 (6,674) | **24.61** (9,052) | 25.39 (6,062) | 24.66 (7,102) |
| 65K | **19.54** (7,558) | 15.84 (13,148) | 16.40 (7,310) | 15.50 (9,374) |
| 131K | **14.07** (9,328) | 9.39 (21,340) | 9.63 (9,934) | 8.54 (14,046) |
| 262K | **9.02** (12,866) | **OOM** | 5.02 (15,182) | **OOM** |

Prefill (`pp512`) ที่ 131K: SFA16 **294.7** > f16 234.0 > q4_0 223.4 > q8_0 221.5

นี่คือ model เดียวที่ไปถึง regime ที่ดีไซน์ตั้งใจไว้: decode ของ SFA16 แซง dense **ทั้งสอง** arm ระหว่าง 32K กับ
65K, peak VRAM ลดลง **ต่ำกว่า `q4_0`** ตั้งแต่ 131K (9,328 เทียบ 9,934; 262K: 12,866 เทียบ 15,182), และเป็น arm
เดียวที่ยังรันที่ 262K นอกจาก `q4_0` ส่วน gate ของ B2: **G5a pass** (131K 14.07 เทียบ f16 9.39), **G5b pass**
(262K 9.02 เทียบ q4_0 5.02), G4 ยัง fail ที่ depth สั้น, G6 ยัง unknown (ไม่มี depth ที่ f16 *และ* q4_0 OOM
พร้อมกัน)

**อ่าน matrix บน L4** SFA16 เป็น **engine ของ memory กับ long context ไม่ใช่ตัวที่เร็วกว่าทุกที่**:
- **VRAM เทียบ `f16`**: crossover อยู่ระหว่าง 4K กับ 16K บน B1 (9,766 เทียบ 9,416 → 10,244 เทียบ 11,336) และ
  ระหว่าง 16K กับ 32K บน B3 (8,950 เทียบ 9,244 → 9,302 เทียบ 10,268)
- **VRAM เทียบ `q4_0`**: SFA16 ชนะแค่ที่ depth ยาวสุด — B1 131K 14,214 เทียบ 14,856, B3 131K 10,578 เทียบ
  10,828 — และแพ้ที่ depth สั้นกว่าทุกช่วง → **G4 fail** ตามที่เขียนไว้ (มันบังคับว่า `< q4_0` ที่ทุก depth)
- **Decode เทียบ `f16`**: crossover ขึ้นกับ model — B2 แซง `f16` ระหว่าง 32K กับ 65K (24.23 เทียบ
  24.61 → 19.54 เทียบ 15.84) แล้วชนะต่อเนื่องถึง 131K (14.07 เทียบ 9.39); B3 แซงที่ 131K (18.58 เทียบ 14.57);
  B1 ไม่แซงเลยตราบที่ `f16` ยังอยู่ได้ (65K 9.78 เทียบ 12.66 → **G5a fail บน B1, pass บน B2 และ B3**)
- **Decode เทียบ `q4_0`**: B2 pass ตั้งแต่ ~65K (19.54 เทียบ 16.40; 262K 9.02 เทียบ 5.02 → **G5b pass**), B1 pass
  ที่ 131K (6.70 เทียบ 5.64), B3 พลาดไป 1.6 % (18.58 เทียบ 18.89) ซึ่งแถว n = 1 ตัดสินไม่ได้ G5b ของ B3 จึงยังไม่มีคำตัดสิน · คำตัดสิน G5b เลยขึ้นกับ model ไม่ใช่คุณสมบัติ
  ของ arm
- **VRAM เทียบ `q4_0`**: B2 ต่ำกว่า `q4_0` ตั้งแต่ 131K (9,328 เทียบ 9,934; 262K 12,866 เทียบ 15,182), B1 กับ B3
  ต่ำกว่าที่ 131K เท่านั้น — เกณฑ์ G4 ("ต่ำกว่า dense `q4_0` ที่ context เดียวกัน") เลยผ่านที่ปลายยาวและพลาดที่
  depth สั้นกว่าทุกช่วง → **G4 fail ตามที่เขียนไว้** ทั้งสามตัว แต่ crossover คือจุดที่เคสของดีไซน์อยู่จริง
- **Context ยาวสุด**: SFA16 เป็น arm เดียวที่รัน 131K จบบน Qwen3-14B (f16 OOM) และ 262K บน Llama-3.1-8B
  พร้อมกับ `q4_0` (f16 กับ `q8_0` OOM); G6 ยังต้องการ depth ที่ f16 **และ** q4_0 OOM พร้อมกัน ซึ่งทั้งสาม
  เซสชันยังไปไม่ถึง
- Prefill เป็น regime ที่แข็งที่สุดของ SFA16 ทุกที่: B1 131K pp512 128.0 เทียบ 109.8 (`q4_0`); B2 131K 294.7 เทียบ
  234.0 (`f16`)

## ส่วนที่ 3 — คุณภาพ: PPL กับ multi-needle บน L4

**B3 Gemma-3-12B (4-needle probe, PPL window 4,096 tokens บน tiled filler)**

| length | f16 PPL | q4_0 PPL | SFA16 PPL | Δ เทียบ f16 | Δ เทียบ q4_0 | needles f16 / q4_0 / SFA16-base |
|---|---|---|---|---|---|---|
| 16K | 1.10782 | 1.10636 | 1.10844 | +0.00062 | +0.00208 | 100 / 100 / 100 % |
| 65K | 1.11547 | 1.09354 | 1.14662 | +0.03115 | **+0.05308** | 100 / 100 / 100 % |
| 131K | 1.12451 | 1.10035 | 1.13815 | +0.01364 | +0.03780 | 25 / 25 / 25 % |

- **G7 ตัดสินไม่ได้ (PPL แบบ repetition-window, ดู banner)**: PPL ของ SFA16 อยู่สูงกว่าทั้งสอง dense reference ที่ทุกความยาว (ตัวเลขดิบอยู่ในตาราง) · caveat: corpus ให้ PPL ≈ 1.1
  (filler เกือบ degenerate), ช่องว่างไม่ monotone ตาม L, และนี่ **ไม่ใช่** การวัด KL ที่เกณฑ์ความคุ้มใช้ มันเป็น
  สัญญาณบอกทิศ ไม่ใช่ตัวเลขคุณภาพที่ calibrate แล้ว
- **needle เท่า dense ถึง 65K ด้วย SFA16 เปล่า**; พอเป็น ECC arm recall ตกที่ 65K (`s1` 75 %, `s2` 75 %,
  `full` 75 %, `halo` 50 % เทียบ base 100 %) → **KV-ECC ไม่ฟรี** และเงื่อนไขของ G11 ที่ว่า "ไม่ถอยหลังเมื่อ
  flag ECC ปิด" เป็นจริงแค่กับ `base`
- ที่ 131K ทุก arm ตกเหลือ 25 % รวม dense ด้วย → probe อิ่มตัวและ attribut อะไรให้ SFA16 ที่ความยาวนั้นไม่ได้

**D3 Qwen3.5-4B (YaRN 4×) 16K–524K, เฉพาะ SFA16 arms**

| length | PPL (base) | needle | trigger % (full) | tok/s (base) |
|---|---|---|---|---|
| 16K | 1.09639 | 100 % | 0.145 | 49.85 |
| 32K | 1.04819 | 100 % | 0.097 | 46.48 |
| 65K | 1.06275 | 100 % | 0.121 | 42.90 |
| 131K | 1.02556 | 100 % | 0.121 | 36.88 |
| 262K | 1.01626 | 75 % | 1.211 | 27.47 |
| 524K | 1.00569 | 25 % | 0.073 | 18.71 |
| 786K / 1M | cut | cut | cut | cut |

- **G10 partial**: 786K กับ 1M ถูกตัดเพราะหมดเวลาเซสชัน
- curve นี้ **ไม่มี dense arm** เพราะฉะนั้น needle ที่หลุดที่ 262K/524K จะโทษ DKV แทนช่วง YaRN ของ model ไม่ได้
  นี่เป็นช่องว่างของ wave นี้ ไม่ใช่ผลลัพธ์ — G3 ยัง unknown สำหรับ D3
- **ยังไม่ผ่านการ validate: ladder นี้รันด้วย rollback ที่ล้มเหลว** มีแค่ log ของ D3 ที่มีคำปฏิเสธของ adapter — `dkv-phase4-eval: seq_rm(0,16384,-1) returned false (recurrent suffix rollback)` แล้วตามด้วย `dkv-adapter: seq_rm(16384, 16385) mid-sequence removal not supported in Phase 1` **96,796 ครั้ง** — tool เตือนครั้งเดียวต่อ process แล้วยังเขียนแถว `OK` ที่ 16K–524K (`w2-pulled/p4d3-ext/suite_out/logs/ladder_run_sfa16_16384-1048576_nd4_ppl4096.log`) · log ของ ladder อื่น (B3 ×4, B1 ×3, B2 ×2, probe local) ไม่มีเลย · curve นี้สอดคล้องกันเองภายใน (process เดียว, ctx เดียว, list เดียว) แต่ state rewind ไม่ทำงาน ⇒ แถวเหล่านี้ **ยังไม่ผ่านการ validate** และค่าสัมบูรณ์มีผลจากลำดับ/ctx ประมาณ 0.7–1 % (audit M20) ต้องวัดใหม่โดยให้ rollback ที่ล้มเหลวเป็น fatal (หรือ re-prefill ต่อ arm) ก่อนใช้ D3 เป็นหลักฐานของ prototype
- peak VRAM แบนอยู่ที่ 10,602 MiB ทุกความยาว เพราะ eval tool จอง ctx สูงสุดของรัน (1M) ให้ทั้ง `--lengths` list ไว้ตั้งแต่ต้น
  **จึงไม่ใช่หลักฐานว่า memory ของ DKV ไม่ขึ้นกับ context** (แก้ไข 2026-12-10; audit `CONSOLIDATED-HUNT-2026-12-10.md` §27)

**Ladder B1 Qwen3-14B (`p4b1r`, ถูกตัดก่อนถึง dense arms)**

| length | PPL (ทั้งห้า SFA16 arms) | multi-needle (4) |
|---|---|---|
| 16K | 1.0557 – 1.0562 | 100 % |
| 65K | 1.2837 – 1.2888 | **0 % ทั้งห้า arm** |
| 131K | ไม่ถึง (ถูกตัดที่ 16:21 ICT ระหว่าง prefill 131K) | — |

- การหลุดที่ 65K **เท่ากันทุก arm คือ `base`, `s1`, `s2`, `halo` และ `full`** และมาพร้อม PPL ที่กระโดดจาก
  1.056 ไป 1.284 — ตอนนี้ยัง **โทษ SFA16 หรือโทษ ECC ไม่ได้**: pack นี้ไม่มี dense arm ที่ 65K (เซสชันถูกตัดก่อน
  ถึง dense ladder) และ probe เดียวกันอ่านได้ 100 % ที่ 16K สำหรับ model นี้ และ 100 % สำหรับ Gemma-3-12B ที่
  65K เพราะฉะนั้นจึงรายงานเป็นข้อสังเกตที่ **unattributed** ไม่ใช่ผลของ gate และแถวนี้เองก็ถูกถอนด้วย `ERRATA DKV-24`
- เซสชัน control แยก (`p4b1q`, `--steps smoke,ladder`, colab-b เริ่ม 16:24 ICT) รัน dense
  f16/`q4_0`/`q8_0` เทียบ SFA16 ที่ 16K/65K/131K เพื่อเติมเซลล์นั้นพอดี; ผลของมันตัดสินว่าอาการพังที่ 65K เป็น
  regression ของ SFA16 หรือเป็นคุณสมบัติของ probe/model (`p4b1q` กลายเป็นแค่ SFA16 ladder ซ้ำที่ 16K ไม่ใช่ dense control; control ตัวจริงคือ `p4b1d` ซึ่งมาถึง 2026-12-10)
- **คู่นี้ยังใช้ตัดสินคุณภาพไม่ได้ สองเหตุผล:** (1) แถว SFA16 ที่ 65K (PPL 1.2837–1.2888, 0/4) ถูก **ถอนด้วย `ERRATA DKV-24`** เพราะ Qwen3-14B อยู่ในกลุ่ม `n_q ≥ 32` ที่ multi-chunk prefill ให้ hidden state ผิดบน build นี้ แถวนี้จึงเป็น artifact ของการวัด ไม่ใช่ผล (`w3-b1r-final/suite_out/ladder.csv`); (2) ใน dense control `p4b1d` arm `f16` กับ `q8_0` รัน `--lengths 16384,65536` ขณะที่ ladder ของ SFA16 รัน `16384,65536,131072` และ haystack/needle id ขึ้นกับทั้ง list (audit M15) — ความยาวเดียวกันในสอง list อ่านได้ 2/4 กับ 4/4 needle และ PPL ต่าง ~0.66 % คู่พวกนั้นจึงอยู่คนละชุด needle ส่วน `q4_0` ของ `p4b1d` รัน list เดียวกับ ladder (`16384,65536,131072`, ctx 135,680; `dense_q4_0_16k65k131k`) คู่ `q4_0` จึงอยู่บน list เดียว แต่ที่ 65K ก็ยังใช้ไม่ได้ด้วยเหตุ (1) ตัวเลขของ `p4b1d` ยังใช้เป็น reference ของ dense ได้ แต่ **ห้ามอ้างผล G3/G7 ของ B1 ที่ 65K** จนกว่าจะวัดใหม่บน build ที่แก้แล้วด้วย list เดียวที่ freeze ไว้และ rollback ที่ผ่าน

**คุณภาพฝั่ง dense ของ B1 / B2**: dense control `p4b1d` ของ B1 มาถึงแล้ว (ตัวเลขข้างบนและในอัปเดต 2026-12-10); ฝั่ง SFA16 ที่ 65K ถูกถอนและรอวัดใหม่; B2 ไม่มีแถวคุณภาพที่ 65K

## ส่วนที่ 4 — matrix บน Blackwell เครื่อง local กับ crossover (RTX 5060 Ti, build `201a347`)

Llama-3.1-8B Q4_K_M, **ms/token** (ยิ่งน้อยยิ่งดี):

| depth | q4_0 | f16 | SFA16 |
|---|---|---|---|
| 0 | 12.74 | 12.31 | 14.77 |
| 4K | 14.43 | 13.74 | 22.47 |
| 16K | 18.87 | 17.76 | 26.95 |
| 32K | 25.06 | 25.38 | 31.15 |
| 65K | 36.63 | 38.02 | 39.06 |
| 131K | 59.38 | ≈3,429 (0.292 tok/s; not OOM) | 55.25 |

Peak VRAM บนการ์ดเดียวกัน แต่ละค่าเป็นค่าสูงสุดของทั้งรัน (เท่ากันทุก depth): 8B SFA16 **9,232 MiB**, f16 15,962,
q4_0 9,850; Gemma-3-12B SFA16 **9,638**, f16 12,230, q4_0 9,014 (`H-Gemma12B.csv`; 9,632 เดิมพิมพ์ผิด)

**crossover เทียบ `f16` ยังไม่ได้วัด ส่วน crossover เทียบ `q4_0` อยู่ระหว่าง 65K กับ 131K** ที่ 65K — แถว `f16` ที่ลึกที่สุด
ที่ยังใช้ได้ — SFA16 ได้ 25.593 tok/s / 39.07 ms/token เทียบ `f16` 26.305 / 38.02 และ `q4_0` 27.304 / 36.63 คือช้ากว่าทั้งคู่;
ที่ 131K SFA16 ชนะ `q4_0` (18.106 vs 16.843 tok/s) แถว `f16` เดียวที่สูงกว่า 65K ได้ 0.292 tok/s (≈3,429 ms/token)
ใช้ไม่ได้และไม่ใช่ OOM ⇒ `≈75K` เทียบ `f16` เป็นการ extrapolate ส่วน `≈91K` เทียบ `q4_0` เป็นการ interpolate ภายในช่วง
65K–131K ที่วัดได้ ภาษีของ SFA16 เทียบ `q4_0` ไม่ได้คงที่ +8 ms: เป็น +2.0 / +8.0 / +8.1 / +6.0 / +2.4
ms/token ที่ d0 / 4K / 16K / 32K / 65K (เซลล์ข้างบนถูกปัดเศษ ต่างจาก `1000/tg64` ไม่เกิน 0.043 ms) นี่คือแถว local
เดียวบน build `201a347`; default ของ dispatch ยัง **unconfirmed** (`ERRATA DKV-27`, ADR-0004 Amendment 1) และ
crossover บน L4 ยังไม่ได้วัด

## ส่วนที่ 5 — การตัดสินใจที่เฟสนี้ผลิตออกมา: quality มาก่อน dispatch ทีหลัง

บันทึกไว้เป็น [`docs/adr/0004-quality-first-latency-and-dispatch.md`](../adr/0004-quality-first-latency-and-dispatch.md)
(developer, 2026-12-09):

1. **Adaptive Top-K ถูกปฏิเสธ** `pages_per_sel` คงไว้ที่ 128 — การลดจำนวน refined unit เป็น knob latency
   ตัวเดียวในสี่ตัวที่เสนอมาที่เปลี่ยนสิ่งที่ attention อ่าน — มันซื้อเวลา step ด้วยคุณสมบัติที่โปรเจกต์นี้
   ถูกวัดด้วยพอดี มันถูก freeze ไว้ ไม่ได้ซ่อนหลัง flag
2. **Dispatch ตาม crossover (ฐานที่ว่าวัดได้ถูกแก้ไว้ข้างล่าง)** ต่ำกว่า crossover engine รัน dense arm เปล่า; ที่หรือสูงกว่าใช้ SFA16
   ตัดสินตอนสร้าง context ไม่ใช่กลาง sequence (k/v แบบ dense ของ token ก่อนหน้าถูก elide ไปแล้วสำหรับ layer
   ที่ DKV เป็นเจ้าของ การสลับกลาง sequence จึงต้อง re-prefill) ส่วน threshold แยกตาม (model, การ์ด) seed มาจากแถว
   ที่วัดได้แถวเดียวข้างบน **แก้ไข 2026-12-10:** แถวนั้นไม่ได้วัด crossover เทียบ `f16` และระบุ crossover เทียบ `q4_0` ได้แค่ช่วง 65K–131K (ส่วนที่ 4) dispatch จึงยัง
   unconfirmed และไม่มีค่า default (`ERRATA DKV-27`, ADR-0004 Amendment 1)
3. **งานที่ไม่แตะ numerics เดินต่อ**: refine store ย้ายมาอยู่ใน VRAM ได้แทน mapped pinned host
   (`LLAMA_DKV_REFINE=vram`, output byte-identical, วัดได้ **+0 % ที่ d0, +0.6 % ที่ 4 K, +4.1 % ที่ 16 K** —
   กำไรเป็นรูปตาม depth เพราะ ring cache 512 slot ของ K3 ดูดการอ่าน store ไปแล้วที่ depth สั้น,
   `ERRATA DKV-22`) และ context dispatch ข้างบน (`LLAMA_DKV_AUTO` / `LLAMA_DKV_MIN_CTX`) implement กับ
   verify แล้ว · full-step CUDA graph มีอยู่หลัง `LLAMA_DKV_GRAPHS` และ acceptance test ของมันคือ `ON == OFF`
   parity ของ G1 · K1/FFN overlap ถูกเลื่อน (ต้องแก้ graph-builder)

knob ทั้งคู่ **default-off** บน branch `feat/dkv-quality-first` (`ca30924`, chain พ่อคือ `afbd83d` →
`c1870cd` → `a597845`); พอ unset env ครบทุกตัว binary จะ reproduce `afbd83d` ได้ภายใน run noise (dense d0
81.5 tok/s, SFA16 d0 68.2–68.5 tok/s = 14.6 ms/token) · หลักฐาน dispatch: `max_ctx 4096 < min_ctx 8192` →
decline line บรรทัดเดียว, `DKV_ACTIVE=0`, stock dense cache; `min_ctx 2048` → activation; `AUTO` ชนะ
`LLAMA_DKV_SFA16=1` · บังคับให้ init context ที่สองพัง → fallback ไป dense (81.3 tok/s) ไม่ crash และ fit check
ด้วย `cudaMemGetInfo` ปฏิเสธ refine store ใน VRAM ที่ขอเกิน (ขอ 11.8 GB บนการ์ด 16 GiB →
`refine=host(fallback)`, SHA เดิม, peak VRAM เท่า host arm)

**บั๊กของ engine ที่เจอและแก้ไปพร้อมกัน (ไม่ใช่ตัวเลขของ Phase 4):** review แยกอีกชุด reproduce abort ที่มีอยู่
ก่อนแล้วบน core-reuse path ของ adapter — context ที่สองที่มี `n_ctx` เดียวกันใน process เดียวไปชน
`dkv_set_ecc_config failed (cuda error)` แล้ว exit `-1073740791` ทั้งบน `afbd83d` และบน build ใหม่ แก้ใน
`ca30924` (`ERRATA DKV-23`) · แถวของ Phase 4 ไม่ได้รับผลกระทบ: bench ทุกแถวเป็น process ของตัวเองที่มี `-d`
เดียว และ pack โชว์ `core ready` แถวละครั้งพอดี

ข้อแลกเปลี่ยนที่ dispatch บอกตรง ๆ: การเลือก dense ต่ำกว่า crossover คืนข้อดีเรื่อง VRAM ของ SFA16 ไป
(≈ 6.7 GiB บนการ์ด 8B) แลกกับความเร็วที่ context สั้น

## ส่วนที่ 6 — สิ่งที่ยังไม่ได้วัด และเพราะอะไร

| Gate / รายการ | สถานะ | เหตุผล |
|---|---|---|
| G2 single-needle | unknown | eval tool export แค่ hits/total ของ multi-needle; single probe ที่ pre-register ไว้ไม่เคยรัน (เป็น defect ของ suite ยังไม่แก้) |
| G3 | B1 รอวัดใหม่; B2/D3 unknown; B3 pass | B1 มี dense control แล้ว แต่คู่ `f16`/`q8_0` คนละ `--lengths` list (M15) คู่ `q4_0` อยู่ list เดียว และแถว SFA16 ที่ 65K ถูกถอนด้วย DKV-24; ladder ของ B2 ถูกตัดก่อน 65K; D3 ถึง 524K แต่ไม่มี dense arm |
| G4 | **fail** | peak ของ SFA16 ยังสูงกว่า `q4_0` ที่ทุก depth ที่สั้นกว่า ~100K (B1 ผ่านแค่ที่ 131K: 14,214 เทียบ 14,856; B3 แค่ที่ 131K: 10,578 เทียบ 10,828) |
| G5a | **fail** บน B1 (65K 9.78 เทียบ 12.66), **pass** บน B2 (131K 14.07 เทียบ 9.39) และ B3 (131K 18.58 เทียบ 14.57) | ภาษีคงที่ถูกคืนก็ต่อเมื่อ dense arm เองช้าพอ — ขึ้นกับ model และ GPU ไม่ใช่คุณสมบัติของ arm |
| G5b | **pass** บน B2 (262K 9.02 เทียบ 5.02) และ B1 (131K 6.70 เทียบ 5.64), **ตัดสินไม่ได้** บน B3 (18.58 เทียบ 18.89) | เหมือนกัน; B3 พลาดไป 1.6 % ที่ n = 1 ไม่มี stddev อยู่ในช่วง noise (audit M14) |
| G6 | partial | B1 มี f16 OOM ที่ 131K แต่ q4_0 ยังรันได้ที่นั่น; depth ที่ dense ทั้งสอง arm OOM พร้อมกันยังไปไม่ถึง |
| G7 | **ตัดสินไม่ได้ (PPL แบบ repetition-window, ดู banner)** บน B1 และ B3; B2 unknown | ตัวเลขดิบ: B1 16K SFA16 1.0560 เทียบ `q4_0` 1.0452 (คู่เดียวที่ใช้ได้บน list เดียวกัน; 65K ถูกถอนด้วย DKV-24); B3 SFA16 สูงกว่า dense ทั้งสอง arm ที่ 16K/65K/131K (ตารางส่วนที่ 3) · วัดใหม่ด้วย corpus PPL ที่ไม่วนซ้ำใน #182 |
| G8 | partial | `ROLLBACK_EXACT=1` แต่ tool ไม่ได้ export จำนวน stale-ID; ครึ่งที่ว่า 0 stale ยัง unverified |
| G10 | partial | D3 ขาด 786K/1M; D1 ได้ bench dense 21 แถวแต่ไม่มี curve 1M (ถูกตัดระหว่าง `q4_0` 524K); D2 เลื่อน (`ERRATA`/`p4d2`) |
| G11 | unknown | ไม่มี metric `extra_io_pct`/`wsh` ถูก export; needle ที่หลุดที่ 65K ใน ECC arms เป็น warning เชิง qualitative |
| KL เทียบ E2 `q8_0` | **ไม่ได้วัด** | suite นี้ไม่มี KL harness; เกณฑ์ความคุ้มยังเป็นผล offline ของ Phase -1A |
| C1 multi-slot | unsupported | `-np > 1` ถูกปฏิเสธโดยดีไซน์ (เลื่อนไป Phase 4b) |
| Host RAM / `mem_total` | ไม่ได้วัด | build memfix รายงานแค่ VRAM; `mem_total` ต้องมี host-RAM probe · ตัวเลข 0.25/0.2525 ที่อ้างที่อื่นเป็น **NVMe tier** ของ Phase -1A (`mem_total_nvme`, 9 decision bin) ไม่ใช่ VRAM+RAM |

## ภาคผนวก A — บัญชี CU

| account | เริ่ม (ตอนเปิดเซสชัน) | จบ (2026-12-10 01:24 ICT) |
|---|---|---|
| a | 27.71 | 3.75 |
| b | 105.30 | 68.09 |
| c | 79.49 | 68.32 |
| d | 18.28 | 2.59 |
| **รวม** | **230.78** | **142.75** |

คอลัมน์เริ่มต้นเดิมผสมสองฐาน: ค่ารายบัญชีเป็นยอด **ปิด** ของ Wave 1 (20.42/98.13/72.23/11.16 = 201.94) ขณะที่ยอดรวม 230.78 มาจาก **ยอดเปิดเซสชัน** ใน driver log (27.71/105.30/79.49/18.28 รวม 230.78); ส่วนต่าง 28.84 คือค่าใช้จ่ายของ Wave 1 พอดี

ใช้ไปทั้งหมด **≈88.03 CU** โดย **≈19.8 CU** เป็น VM ที่ค้าง idle บน colab-b ~6.5 ชม. หลัง `p4b1q` ถูกตัด (driver ไม่ยอม stop; agent สั่ง stop เองเมื่อกลับมา) — ตอนนี้ทุก account `Active assignments = 0`

## อัปเดต 2026-12-10 — ผล dense control ของ B1 (`p4b1d`)

รันเดียวกัน (build `afbd83d`, L4) ด้วย dense ล้วน เป็น reference ที่ขาดไปของ B1:
- dense **f16**: 16K = PPL 1.0519 / needle **4/4**, 65K = PPL 1.0315 / needle **4/4**
- dense **q4_0**: 16K = 1.0452 / **4/4**, 65K = 1.0160 / **4/4**
- dense **q8_0**: 16K = 1.0517 / **4/4** (65K ถูกตัดด้วย budget ของ stage)
- dense **q4_0** ที่ 131K: PPL 6.99 / needle 0/4 ⇒ 131K ไม่ใช่ความยาวที่ใช้ตัดสินคุณภาพของโมเดลนี้ได้ แม้แต่ reference เองก็พัง

**สรุป (แก้ไข 2026-12-10): คู่นี้ยังสรุปเป็น regression ไม่ได้** — ตัวเลข dense ของ `p4b1d` ใช้เป็น reference ของ dense ได้ แต่แถว SFA16 ที่ 65K ถูกถอนด้วย `ERRATA DKV-24` และ arm `f16` กับ `q8_0` ของ dense control รัน `--lengths 16384,65536` คนละ list กับ ladder (`16384,65536,131072`) จึงเทียบกันไม่ได้ (M15; `q4_0` รัน list เดียวกับ ladder) ⇒ **G3 ของ B1 ยังเป็น "รอวัดใหม่"** ไม่ใช่ fail ส่วน G7 ตัดสินไม่ได้ (PPL แบบ repetition-window, ดู banner): คู่เดียวที่ใช้ได้คือ 16K ใต้ขอบเขตของ DKV-24 ได้ SFA16 1.0560 เทียบ `q4_0` 1.0452; ต้องวัดใหม่บน build ที่แก้แล้วด้วย list เดียว (Gemma-3-12B ยังได้ 4/4 ที่ 65K; ladder ของ B2 ถูกตัดก่อน 65K; D3 ถึง 524K แต่ไม่มี dense arm)

**กลไกที่ต้องสงสัย (ยังต้องทดสอบ และทดสอบได้บน ladder ที่วัดใหม่เท่านั้น):** งบ refine คงที่ — SEL = 128 unit/head × 16 token = 2,048 token/head/step = 12.5 % ของ 16K แต่ 3.1 % ของ 65K — ขณะที่ K2b เลือก unit จากคะแนน **3-bit** ท่ามกลาง unit ที่แข่งขันมากกว่า 4 เท่า ⇒ unit ของเข็มอาจหลุดออกจากชุดที่ถูก refine และเหลืออยู่แค่ใน shadow หยาบ. การทดสอบที่ตั้งคิวไว้: วางเข็มใน 2K ท้ายที่ 65K (tail-exact) และทดลอง **SEL = 512** ที่ 65K ภายใต้ ladder ที่ลงทะเบียนก่อน (ADR 0004 อนุญาตให้ *เพิ่ม* SEL เพราะแลกความเร็ว ไม่ได้แลกคุณภาพ)



