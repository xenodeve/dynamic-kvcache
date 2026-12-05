# Benchmarks and method

Every Phase -1A measurement DKV has made so far, with its exact setup, and the state of each design arm. Phase -1A is an
**offline trace replay**: `Qwen/Qwen3.5-4B` in bf16 under HF `transformers` replays the last 512 decode steps of its own
OlympiadBench reasoning traces, and each arm's next-token distribution is compared with dense bf16 (E1) by logit KL.
**Nothing is built as an engine yet**: every arm below exists only in `phase1a/` (the replay harness), and no CUDA kernel
or Strata-xeno code runs any of it. Every reading here is an **exploratory development reading**: no plan-G gate has been
read. **The held-out half is unseen; no held-out number exists.** Withdrawn, corrected and superseded claims are in
[`ERRATA.md`](ERRATA.md); a number quoted from an issue is checked there first.

Build: **4B bf16 · HF transformers · L4** for every replay below (Colab L4). The traces themselves
were generated on **4B bf16 · HF transformers · A100** at harness `ba7b5df` ([census-dev][c48-census]). Nothing here is
the NVFP4 W4A8 build, and nothing here is pooled across builds.

## Summary

KL ratios are medians of per-question mean-KL ratios unless a range is given. **The comparator changes:** #48 and #99 read
against E3; #101 onward read against E3S. **n differs per round** (18, 6, 2, 3 and 13 rows). Win/loss counts are reported
by #48 (18 rows), #99 (6 rows) and #105 (13 rows); only #105's counts were read against a registered sign-test bar.

| Arm | What it does (one line) | Best measured result (n, comparator) | Status |
|---|---|---|---|
| E1 | Dense bf16, every token | Reference: every KL is against E1 | reference |
| E1b | Dense bf16 again, its own decode in the same session | median KL 4.07e-08 vs E3S's 4.98e-04 (13 rows) [#105][c105] | noise floor, within-session only |
| E2 | Dense q8_0 | No number published in any readout | no readout number |
| E3 | Dense q4_0, sink and tail quantised too | E3/E3S median 3.10, 0 / 13 wins (13 rows) [#105][c105] | comparator (the q4 line) |
| E3S | E3 with sink and tail kept bf16 | The comparator from #101 on; E3/E3S 0.96–3.01 (2 rows) [#101][c101] | comparator |
| E4 | Oracle top-32 Pages bf16, cold Pages as Foveated Summaries | vs E3: 1 win / 17 losses, median 2.79 (18 rows) [#48][c48-dev] | cut (#48): loses to dense q4_0 |
| E5 | Axis 1 (`sum`) selection, bf16 | E5/E4 ≈ 2–5×, median ≈ 3.3 (18 rows) [#48][c48-dev] | cut (#48): selector captures ≈ 0.46 vs oracle 0.66 |
| E6 | Axis 1 (`sum`) selection, q8_0 | vs E3: 0 / 18, ratio 9.7; misses 7.17 vs G1 5.05; E6/E5 = 1.00 [#48][c48-dev] | cut (#48): 0/18 vs E3 |
| E7 | Axis 1 (`max`) selection, q8_0 | vs E3: 0 / 18, ratio 11.3; misses 11.12 [#48][c48-dev] | cut (#48): 0/18 vs E3 |
| A1 | E4 with token-level oracle selection (same 2,048-token budget, [registration][c48-abl]) | vs E3: 6 / 6 wins, 0.29–0.96; A1/E4 0.12–0.22 (6 rows) [#99][c99] | cut (#99): diagnostic; granularity confirmed as root cause |
| A2 | E4 with oracle selection at 16 tokens, M 128 ([registration][c48-abl]) | vs E3: 1 / 6 wins, 0.93–4.45 (6 rows) [#99][c99] | cut (#99): diagnostic; recovers only part |
| A3 | E4 with M scaled to 20% of T | vs E3: 1 / 6 wins, 0.94–2.07; A3/E4 0.21–0.70 (6 rows) [#99][c99] | cut (#99): diagnostic; fixed budget is second cause |
| A4 | Oracle top-32 bf16, every other eligible Page exact from a q4_0 shadow | vs E3: 6 / 6 wins, 0.14–0.20 (6 rows) [#99][c99]; vs E3S 0.39, 0.46 (2 rows) [#101][c101] | cut (#101): oracle selector; replaced by A6 |
| A5 | E4 with cold Pages dropped | vs E3: 0 / 6 wins, 2.00–6.81; E4/A5 0.74–1.13 (6 rows) [#99][c99] | cut (#99): diagnostic; summaries buy nothing |
| A6 | A4 with top-M by q4-shadow Page mass (realisable selector) | vs E3S 0.33, 0.43 (2 rows) [#101][c101]; median 0.46 (2 rows) [#103][c103] | cut (#101): `vram_frac_128k` 0.30 > q4 line |
| A6b | A6 with A3's scaled M | Not in any run's arm set: #101 ran E3, E3S, A4, A6, A7, A7b, A8 ([`colab/README.md`](../colab/README.md)) | not measured |
| A6q | A6 with a q8_0 refine | Dropped before the run: `vram_frac_128k` > 0.28125 at every C [#105 Am. 1][c105-am1] | not measured |
| A7 | A6 with a 2-bit `q2g64` shadow | vs E3S 9.86, 13.25 (2 rows) [#101][c101] | cut (#101): 2-bit K per token breaks |
| A7b | A7 with A3's scaled M | vs E3S 1.96, 4.95 (2 rows) [#101][c101] | cut (#101): loses to E3S |
| A8 | A7's selection, unselected Pages dropped | vs E3S 6.18, 19.93 (2 rows) [#101][c101] | cut (#101): loses to E3S |
| A9 | A6 with a `kivi2` shadow (K2 per channel, V2 per token) | vs E3S median 3.28; A9/A7 0.30 (2 rows) [#103][c103] | cut (#103): V at 2 bits fails |
| A10 | A6 with a `k4v2` shadow (K4 per channel, V2 per token) | vs E3S median 1.85 (2 rows) [#103][c103] | cut (#103): V at 2 bits fails |
| A11 | K2 per channel / V4 per token shadow, q8_0 refine | vs E3S ≈ 1.27, 3 wins / 10 losses (13 rows) [#105][c105] | cut (#105): K below 3 bits fails |
| **A12** | **K3 per channel / V3 per token shadow (3.5 bit), shadow-mass top-32, q8_0 refine, sink and tail bf16** | **vs E3S ≈ 0.55, 13 / 0 (13 rows, T 19–37K)** [#105][c105]; **vs E3S 0.384, 18 / 0 (18 rows, T 64–131K)** [#108][c108] | **adopted (arm), Design C = 48** (#108): `vram_frac` ≤ 0.2394 (computed) on the decision bin; worth-it bar vs E2 not yet read (#113) |
| A13 | K3 / V4 shadow (4.0 bit), q8_0 refine | vs E3S ≈ 0.51, 13 / 0 (13 rows) [#105][c105] | kept as option: passed #105's rule, higher VRAM |
| A14 | K4 / V3 shadow (4.0 bit), q8_0 refine | vs E3S ≈ 0.48, 13 / 0 (13 rows) [#105][c105] | kept as option: passed #105's rule, higher VRAM |

**A12, plainly.** The arm is settled; its Delta-Page Ring Buffer size C is not. The verdict line "Adopted: A12 C=48" is
the output of #105's rule, but **C = 48 is withdrawn as a design value** ([#105 addendum][c105-add], [`ERRATA.md` DKV-12](ERRATA.md)): misses were measured
at T 16–37K while VRAM was computed at 128K. At the rows' own T (19–37K), A12's `vram_frac` is **0.37, above q4's 0.28**
([#105][c105]). **Every `vram_frac` in this file, at any T, is computed** from the arm's layout and bit widths
(`ablation.vram_frac`); no VRAM byte has been measured in Phase -1A. A12's misses and its KL vs E3S have no data at
T ≈ 128K; that is the open question of #108.

**#108 answered it** ([readout][c108]). On 18 long-context rows (9 at T 64–96K, 9 at T 120–131K), A12 beat E3S on all 18;
median KL ratio 0.384 (decision bin 0.394). The smallest C passing rule 4 on the decision bin is **48**: median misses 4.35
≤ 5.05, `vram_frac` ≤ 0.2394 at the rows' own T (computed), ≈ 15% below q4's 0.28125. C = 48 is therefore the design
value again, now by the rule DKV-12 asked for. It does not settle the worth-it bar (#114): E2 is unmeasured and A12's
`mem_total` is ≈ 0.77–0.80 (a full q8_0 copy in RAM), above the 0.60 bar.

## Method

### The replay

| Item | Setting | Source |
|---|---|---|
| Model, build | `Qwen/Qwen3.5-4B`, bf16, HF `transformers`; replay on a Colab L4 | [#48][c48-dev], `research.md` §7 |
| Rows | The 18 development gate rows (`olympiadbench-2152` … `-2979`), at their recorded windows, paired per question | [#48 registration][c48-abl], `phase1a/ablation.py` `REGISTERED_IDS` |
| Window | The last 512 steps (`WINDOW`) before the window end T; T 16.3K–37.2K | [#48][c48-dev], `phase1a/constants.py` |
| Metric | Per-question mean logit KL of each arm against E1 (dense bf16); arms are compared by the per-question ratio | [#99 body](https://github.com/xenodeve/dynamic-kvcache/issues/99) |
| Geometry | P 64, M 32, sink 64, W_recent 1,024 | `phase1a/constants.py` |
| Held-out | Never replayed or read; its generated rows are pulled and stay unseen | [#48][c48-dev] |

### Sign test vs E3S and the early cut

- **Adoption bar:** an arm wins its sign test vs E3S on **≥ 13 of 18** rows ([#101 body](https://github.com/xenodeve/dynamic-kvcache/issues/101), [#103 body](https://github.com/xenodeve/dynamic-kvcache/issues/103)). n is not rescaled when a run stops early.
- **Early cut:** an arm with **> 5 losses** vs its comparator is stopped: it can no longer reach 13/18. A run stops once every candidate is cut or decided ([#105 body](https://github.com/xenodeve/dynamic-kvcache/issues/105); `docs/agents/research.md` §10, #97).
- This is **not** plan G's sign test (lead ≥ 2, one-sided p < 0.05, on the held-out gate set), which has never been read ([#48](https://github.com/xenodeve/dynamic-kvcache/issues/48)).

### The E1b noise floor

- E1b reruns E1's decode in the same process on the same prefill. The floor trips at median KL(E1b) ≥ 0.3 × median KL(E3S); then a sign test between arms within 2× of each other (median ratio 0.5–2, inclusive) counts as **not trusted** and not met. This is fail-closed and applies to the verdict, the early cut and the V-vs-K lines ([#105 body](https://github.com/xenodeve/dynamic-kvcache/issues/105), [Am. 1][c105-am1]).
- **Within-session only.** A floor of 0 does not clear cross-session drift: on row 2846, rerun across harness versions, E3, E3S and A6 moved with no change to their code ([#103][c103], [`colab/README.md`](../colab/README.md)).

### Cache-miss simulation and G1

- **G1** is a bandwidth bound: BW 60e9 × T_STEP 12.2 ms × 10% / (NP 13 × L_FULL 8 × Page bytes) (`phase1a/constants.py` `g1_miss_budget`; BW and T_STEP are **assumed** inputs). At a q8_0 Page (139,264 B) it is **5.05** misses per layer-step; at a bf16 Page (262,144 B) it is **2.685** ([#101 Am. 3][c101-am3]).
- **Before #103**, misses were |sel_t \ sel_{t−1}| (only this step's M Pages in VRAM) ([#101][c101]).
- **From #103**, `phase1a/cache_sim.py` replays the logged selected Page ids offline (CPU only) through a Delta-Page Ring Buffer of C Pages per full-attention layer under LRU. Misses are the selected Pages not resident. The buffer starts empty; its bytes are added to `vram_frac` ([#103 body](https://github.com/xenodeve/dynamic-kvcache/issues/103)).
- The verdict uses the median across questions of the per-question mean misses, against G1 at the arm's refine format: 2.685 for bf16 (#101, #103; [#101 Am. 3][c101-am3]), 5.05 for q8_0 (#105, #108; [#105 body](https://github.com/xenodeve/dynamic-kvcache/issues/105)).

### `vram_frac` and the q4 line

- `vram_frac` = resident KV bits / (16 · T), K and V alike (`phase1a/ablation.py` `vram_frac`). For a shadow-selected arm with a ring buffer of C Pages: (16 · (sink + tail) + b_shadow · eligible + b_refine · C · P) / (16 · T).
- **The q4 line is E3's 4.5 / 16 = 0.28125** (`Q4_FRAC`). DKV's target is KV VRAM below q4 KV ([#101 Am. 1][c101-am1]).
- `vram_frac_128k` extrapolates to T = 131,072: the row's sink + tail and C stay fixed, and only the shadow part grows ([#101 Am. 2][c101-am2]). From #103 the VRAM condition is read at 128K, because at the dev rows' T the fixed bf16 parts ruled out every pair but one ([#103 Am. 1][c103-am1]). #108 reads it at the row's own T instead.

### Total memory and the worth-it bar

- `mem_total` = `vram_frac` + `ram_frac` (bits resident in RAM / (16 · T)), both computed. A12's RAM holds a full q8_0 copy (8.5 / 16 = 0.53), so its `mem_total` is ≈ 0.80, above dense q8_0 (E2, 0.53).
- **The worth-it bar** (developer, 2026-12-05, #114; registered for #113 in [Amendment 1](https://github.com/xenodeve/dynamic-kvcache/issues/113#issuecomment-7425541644)): median KL ratio vs **E2** ≤ 1.5, `vram_frac` < 0.28125, and `mem_total` ≤ 0.60.
- **No arm has met it.** E2 has no measured number yet, so no arm's KL vs E2 is known.

### KL target and the gap to q8

- **Target** (developer, 2026-12-05, #116): push KL as low as the design allows, because DKV pays more total memory than dense KV (A12 ≈ 0.80 vs q4 0.28 and q8 0.53).
  - Among arms that meet the worth-it bar, the lowest median KL wins.
  - The `mem_total` tie-break applies only within 5% of the best KL.
- **Where the gap comes from** (reasoning, not measured):
  - the M refined Pages carry q8_0's error;
  - every other Page carries the 3.5-bit shadow's error;
  - with every Page refined, A12 equals E2, so A12's gap to E2 is the shadow error on Pages that were not refined.
- **Routes to close it** (#113):
  - better selection: A15, A16;
  - a better shadow: A17, A18;
  - more refined Pages: A19, M = 96, which costs PCIe bandwidth;
  - less memory paid for the same KL: A20.
- **If E2 shows A12 far from q8** (for example > 3× E2), those arms are not expected to close the gap. The next step is a higher-precision shadow or a larger M, paid in VRAM or bandwidth, filed as its own issue.

### Build label

Every result names weights · engine · machine (`docs/agents/research.md` §7). Every replay here is **4B bf16 · HF
transformers · L4**; each run's preflight log prints that label with its harness commit.

## Results per round

Each round was registered on its issue before the run. #48's reading and #99, #101 and #103 were cut early under #97
once the outcome was clear; #105 stopped on its own registered rule (every candidate cut or decided).

### Dev reading of plan G's arms (#48): decided against the plan

- **Rule:** exploratory dev reading of plan G's directions (#84); dev-read stops the plan if E3 leads.
- **Verdict:** stopped at 18 of 37 dev questions; E3 leads on every gate direction ([readout][c48-dev]).
- **Numbers:** E4 vs E3 1 / 17 (median 2.79); E6 vs E3 0 / 18 (9.7); E7 vs E3 0 / 18 (11.3); G1 misses E6 7.17, E7 11.12 against 5.05. E6/E5 = 1.00; E5/E4 ≈ 2–5×; E4/E3 7–8× at 32–37K. ([readout][c48-dev])
- **Run:** harness `ba7b5df`, 4B bf16 · HF transformers · L4 (replay-dev, local run folder `run-rd1a`).

### #99: root-cause ablation A1–A5

- **Rule** ([#48 registration][c48-abl]): A5 ≈ E4 means summaries buy nothing; A1 or A2 far below E4 means granularity; A3 far below E4 means the fixed budget; A4 winning its sign test vs E3 is the candidate redesign.
- **Verdict:** cut at 6 / 18 rows, the question answered on every row ([readout][c99]). Granularity is the main root cause, the fixed budget the second, Foveated Summaries useless; A4 beats E3 6 / 6. No sign test is claimed (6 rows).
- **Numbers:** A1/E4 0.12–0.22; A3/E4 0.21–0.70; E4/A5 0.74–1.13; A4/E3 0.14–0.20. ([readout][c99])
- **Run:** harness `433df39`, Colab L4, accounts a/b ([run launched][c99-run]).

### #101: q4-shadow selector (E3S, A6) and the 2-bit shadow (A7, A7b, A8)

- **Rule** (issue body, then Amendments [1][c101-am1], [2][c101-am2], [3][c101-am3]): adopted = an arm with `vram_frac` < 0.28125 on every row, ≥ 13 / 18 wins vs E3S, median misses ≤ 2.685 bf16 Pages.
- **Verdict:** cut after the smoke row and row 1; no arm could meet the rule ([readout][c101]).
- **Numbers:** vs E3S, A6 0.33 / 0.43 (≤ A4's 0.39 / 0.46, so the q4 selector matches the oracle); A7 9.86 / 13.25; misses 6–21 per layer-step against 2.685. ([readout][c101])
- **Root causes found:** `q2g64` groups K per token along head_dim, so K's outlier channels set the scale; churn counted without a ring buffer.
- **Run:** harness `33de578`, Colab L4, account a (harness and card from the local run folder `run-ac1a`).

### #103: KIVI shadows (A9, A10) and the ring-buffer simulation

- **Rule** (issue body and [Am. 1][c103-am1]): adopted = an (arm, C) pair with `vram_frac_128k` < 0.28125, ≥ 13 / 18 wins vs E3S, median misses ≤ 2.685; A9/A7 < 0.5 confirms the K-per-channel cause.
- **Verdict:** cut after the smoke row and 2 full rows; no pair could still meet the rule ([readout][c103]).
- **Numbers:** A9/A7 0.30 (cause confirmed); vs E3S median of 2 rows A6 0.46, A10 1.85, A9 3.28, E3 2.77. A10 LRU misses fall from 4.14–6.85 at C 48 to 0.91–1.45 at C 128. ([readout][c103])
- **Reading:** V at 2 bits is the dominant remaining error; a bf16 ring buffer needs C ≥ 96 to meet 2.685, which breaks q4 VRAM. ([readout][c103])
- **Run:** harness `411d107`, Colab L4, account a (commit in [`colab/README.md`](../colab/README.md); card from the local run folder `run-ad1a`).

### #105: q8_0 refine and 3-/4-bit shadows (A11–A14), E1b noise floor

- **Rule** (issue body and [Am. 1][c105-am1]): adopted = an (arm, C) pair with max `vram_frac_128k` (q8_0 buffer) < 0.28125, ≥ 13 / 18 wins vs E3S, median misses ≤ 5.05 q8_0 Pages; lowest median `vram_frac_128k` wins.
- **Verdict:** "Adopted: A12 C=48" at 13 of 18 rows, every candidate cut or decided ([readout][c105]). **C = 48 is then withdrawn** as a design value; the arm stands ([addendum][c105-add]).
- **Numbers:** A12 ≈ 0.55, 13 / 0; A11/A12 2.36 (A11 lost 13 of 13), so K below 3 bits fails; K3V4 vs K4V3 0.98, 7 / 6. Noise floor 0.000. Misses at a q8_0 Page: C 48 4.91, C 64 3.15, C 96 1.59, C 128 1.02. `vram_frac_128k` (computed) max 0.2380 at C 48; break-even C with q4 at 128K ≈ 214 ([addendum][c105-add]). ([readout][c105])
- **Limits stated in the readout:** n = 13, not 18; C 48's margin is thin (4.91 vs 5.05; worst row 7.64, [addendum][c105-add]); VRAM at the rows' own T is 0.37; dev rows only. ([readout][c105])
- **Run:** harness `5dc0d53`, Colab L4, account d ([readout][c105]).

### #108: long-context rows (LongBench v2, T 64K–131K)

- **Rule** ([#108 body](https://github.com/xenodeve/dynamic-kvcache/issues/108), registered before any run): up to 18 gated dev rows, 9 in a context bin (T 64–96K) and 9 in a decision bin (T 120–131,072). A12 wins its sign test vs E3S on ≥ 13 / 18; > 5 losses stops the run. Design C = the smallest C in {48, 64, 96, 128, 160, 192, 224, 256} whose decision-bin median misses are ≤ 5.05 q8_0 Pages **and** whose max `vram_frac` **at the row's own T** is < 0.28125. If no C passes, the q4 claim at M = 32 fails as specified.
- **Run:** commit `7772530`, Colab A100-80; census-long registered 9 / 9 rows per bin; GPU prefill check passed (full layer 3 `k_pre` / `v` rel 0.013 vs 0.15; linear layer 0 state 0.000 vs 0.02; logits 0.006). 15.09 CU. ([readout][c108])
- **Verdict:** rule 1 met, A12 vs E3S **18 wins / 0 losses**; noise floor E1b/E3S 0.000 (sign test trusted). Median per-question KL ratio A12/E3S **0.384** (range 0.091–0.554; decision bin 0.394, context bin 0.375). **Design C = 48.**
- **Rule 4, decision bin** (median misses; max `vram_frac` at the row's own T, computed): C 48 4.35 / 0.2394; 64 2.66 / 0.2438; 96 1.40 / 0.2527; 128 0.96 / 0.2617; 160 0.79 / 0.2706; 192 0.75 / 0.2796 all pass; 224 (0.2886) and 256 (0.2975) fail on VRAM. Context bin: C ≤ 96 pass; C ≥ 128 above the q4 line.

## Not yet proven

| Claim | State | Where |
|---|---|---|
| A12's KV VRAM is below q4 KV at 128K (C = 48: 0.2394 computed on the decision bin, [#108][c108]); no VRAM byte measured | `vram_frac_128k` is computed, not measured; at the rows' own T (19–37K) the computed `vram_frac` is 0.37, above q4. A12's misses and KL vs E3S at T ≈ 128K have no data; the miss extrapolation to 131K is a hypothesis | #108 ([#105 addendum][c105-add]) |
| A12's Delta-Page Ring Buffer size C | C = 48, chosen by #108's rule 4 on long-context rows; a measured engine has no number | #108 |
| Plan G gates G1–G3 on the held-out gate set | Never read; A12 is not yet a plan-G arm ([#41 plan][c41]) | #54, #55 |
| A12's KL vs dense q8_0 (E2), and the worth-it bar | E2 never measured; KL gap to q8 unknown | #113 |
| Any held-out number | None exists; the held-out half is unseen | #54 |
| Phase 0 (quality, needle and long reasoning on the engine, RFC §6) | Not started; no engine exists | `docs/master-plan.md` §6 |
| Every RFC figure in `docs/master-plan.md` | A target or a premise, not a measurement | `docs/master-plan.md` |

[c108]: https://github.com/xenodeve/dynamic-kvcache/issues/108#issuecomment-7427185959
[c41]: https://github.com/xenodeve/dynamic-kvcache/issues/41#issuecomment-7415165985
[c48-census]: https://github.com/xenodeve/dynamic-kvcache/issues/48#issuecomment-7397822186
[c48-dev]: https://github.com/xenodeve/dynamic-kvcache/issues/48#issuecomment-7401165420
[c48-abl]: https://github.com/xenodeve/dynamic-kvcache/issues/48#issuecomment-7401180452
[c99-run]: https://github.com/xenodeve/dynamic-kvcache/issues/99#issuecomment-7402742317
[c99]: https://github.com/xenodeve/dynamic-kvcache/issues/99#issuecomment-7403928205
[c101-am1]: https://github.com/xenodeve/dynamic-kvcache/issues/101#issuecomment-7404054169
[c101-am2]: https://github.com/xenodeve/dynamic-kvcache/issues/101#issuecomment-7405123930
[c101-am3]: https://github.com/xenodeve/dynamic-kvcache/issues/101#issuecomment-7405663278
[c101]: https://github.com/xenodeve/dynamic-kvcache/issues/101#issuecomment-7407072859
[c103-am1]: https://github.com/xenodeve/dynamic-kvcache/issues/103#issuecomment-7407290077
[c103]: https://github.com/xenodeve/dynamic-kvcache/issues/103#issuecomment-7409762699
[c105-am1]: https://github.com/xenodeve/dynamic-kvcache/issues/105#issuecomment-7411521085
[c105]: https://github.com/xenodeve/dynamic-kvcache/issues/105#issuecomment-7415076312
[c105-add]: https://github.com/xenodeve/dynamic-kvcache/issues/105#issuecomment-7415154417
