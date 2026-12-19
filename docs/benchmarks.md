# Benchmarks and method

Every Phase -1A measurement DKV has made so far, with its exact setup, and the state of each design arm. Phase -1A is an
**offline trace replay**: `Qwen/Qwen3.5-4B` in bf16 under HF `transformers` replays the last 512 decode steps of its own
OlympiadBench reasoning traces, and each arm's next-token distribution is compared with dense bf16 (E1) by logit KL.
**Nothing is built as an engine yet**: every arm below exists only in `phase1a/` (the replay harness), and no CUDA kernel
or Strata-xeno code runs any of it. Every reading here is an **exploratory development reading**: no plan-G gate has been
read, except #121's held-out gate. **#121 (2026-12-06) is the one held-out reading: DKV passed Phase -1A** ([readout][c121]). Withdrawn, corrected and superseded claims are in
[`ERRATA.md`](ERRATA.md); a number quoted from an issue is checked there first.

Build: **4B bf16 · HF transformers · L4** for the replays through #105 (Colab L4); **4B bf16 · HF transformers · A100** for #108, #113 and #121 (long context, Colab A100-80). The traces themselves
were generated on **4B bf16 · HF transformers · A100** at harness `ba7b5df` ([census-dev][c48-census]). Nothing here is
the NVFP4 W4A8 build, and nothing here is pooled across builds.

**How strict these numbers are:** several axes here are stricter than common KV-cache practice (a q4 comparator with a bf16 tail, full-vocabulary KL, RAM counted in total memory), and one is more lenient (teacher-forced replay). See [`measurement-strictness.md`](measurement-strictness.md) for each axis and the numbers in the common convention.

## Summary

KL ratios are medians of per-question mean-KL ratios unless a range is given. **The comparator changes:** #48 and #99 read
against E3; #101 onward read against E3S. **n differs per round** (18, 6, 2, 3 and 13 rows). Win/loss counts are reported
by #48 (18 rows), #99 (6 rows), #105 (13 rows), #108 (18 rows) and #113 (15 rows, vs A12); #105, #108 and #113 read them against a registered sign-test bar.

| Arm | What it does (one line) | Best measured result (n, comparator) | Status |
|---|---|---|---|
| E1 | Dense bf16, every token | Reference: every KL is against E1 | reference |
| E1b | Dense bf16 again, its own decode in the same session | median KL 4.07e-08 vs E3S's 4.98e-04 (13 rows) [#105][c105] | noise floor, within-session only |
| E2 | Dense q8_0, sink and tail quantised too | A16/E2 **1.064**, A12/E2 1.338 (18 held-out rows) [#121][c121]; A16/E2 1.045, A12/E2 1.262 (15 dev rows, T 76–131K) [#113][c113] | comparator for the worth-it bar; **not a true floor** for the A-arms ([#113 addendum][c113-add]) |
| E2S | E2 with sink and tail kept bf16 | E2S/E2 0.962; A12/E2S 1.384, A16/E2S 1.126 (18 held-out rows) [#121][c121] | the true q8 floor |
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
| **A12** | **K3 per channel / V3 per token shadow (3.5 bit), shadow-mass top-32, q8_0 refine, sink and tail bf16** | **vs E3S ≈ 0.55, 13 / 0 (13 rows, T 19–37K)** [#105][c105]; **vs E3S 0.384, 18 / 0 (18 rows, T 64–131K)** [#108][c108] | **adopted (arm), Design C = 48** (#108): `vram_frac` ≤ 0.2394 (computed) on the decision bin; **meets the worth-it bar on the NVMe tier** (#113): KL/E2 1.262, `mem_total` 0.2478. **Held-out (#121): PRIMARY PASS**, 18 / 0 vs E3S, KL/E2 1.338, misses 3.80; replaced by A16 (S1) |
| A13 | K3 / V4 shadow (4.0 bit), q8_0 refine | vs E3S ≈ 0.51, 13 / 0 (13 rows) [#105][c105] | kept as option: passed #105's rule, higher VRAM |
| A14 | K4 / V3 shadow (4.0 bit), q8_0 refine | vs E3S ≈ 0.48, 13 / 0 (13 rows) [#105][c105] | kept as option: passed #105's rule, higher VRAM |
| A15 | A12 ranking Pages by shadow attention weighted by the V3 per-token scale (Σ â·s_v) | vs A12 1.045, 5 / 10; vs E2 1.283 (15 rows) [#113][c113] | cut (#113) |
| A16 | A12 selecting 1 KV head × 16 tokens (unit 8,704 B) instead of Pages | **vs A12 0.826, 15 / 0; vs E2 1.045** (15 rows) [#113][c113]; misses 5.60 > G1 at C = 48, 4.38 at C = 64 (computed after the fact) [#113 addendum][c113-add] | **the design** (#121 S1, held-out): 18 / 0 vs A12, KL/E2 **1.064**, KL/E2S **1.126**, misses 3.49 at C = 64, VRAM 0.2440, NVMe `mem_total` 0.2525; chosen on dev rows already seen |
| A17 | A12 with a V-only Hadamard rotation before the V3 quantiser | vs A12 0.989, 8 / 7; vs E2 1.224 (15 rows) [#113][c113] | cut (#113) |
| A18 | A12 with the K3 per-channel scale clipped at 2.5σ | vs A12 1.083, 2 / 13; vs E2 1.363 (15 rows) [#113][c113] | cut (#113) |
| A19 | A12 with M = 96 (3× the refine budget) | vs A12 0.801; vs E2 1.028; I/O 10.6 MB/token, 2.2× A12 (15 rows) [#113][c113] | diagnostic only |
| A20 | A12 with a 5-bit residual on the shadow in place of the q8_0 copy (20 B per 32 values) | vs A12 1.012, 7 / 8; vs E2 1.280; I/O 2.86 MB/token, 41% below A12; RAM-tier `mem_total` 0.5435 (15 rows) [#113][c113] | **non-inferior to A12 on held-out** (#121 S2): KL/A12 0.990, A12 beats it 8 vs 10; the lower-I/O refine format (2.49 MB/token) |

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

**#113 read the bar** ([readout][c113]). With the q8_0 copy in RAM, A12 fails it (`mem_total` 0.7657). With the copy on
NVMe it passes: KL / E2 **1.262** ≤ 1.5, `vram_frac` 0.2394, `mem_total` **0.2478** ≤ 0.60. SSD is not counted as memory
(developer, Amendment 2). No new arm was adopted. **The design is A12, NVMe tier, C = 48**, read once on held-out in #121.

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

### #113: closing the gap to q8, and total memory (A15–A20, E2)

- **Rule** ([#113 body](https://github.com/xenodeve/dynamic-kvcache/issues/113) with Amendments 1–3, registered before the run): the same 18 long dev rows as #108.
  - 2a: a candidate is adopted when it beats A12 on ≥ 13.
  - 2b: the worth-it bar vs E2 (KL / E2 ≤ 1.5, `vram_frac` < 0.28125, `mem_total` ≤ 0.60), on both tiers: RAM, and NVMe where SSD is not memory.
  - 2c: A20 is not worse than A12.
  - 3: ring misses ≤ G1 at C = 48.
  - 4 (#116): the lowest KL among the arms that meet the bar.
- **Run:** commit `6be13cf`, Colab A100-80, account d, 36.07 CU.
  - Cut by the session budget after **15 of 18 rows** (9 decision, 6 context). A row took ~615 s, against an estimate of 365–480 s.
  - The readout was computed locally from the pulled rows at `6be13cf`, where every candidate is already cut or decided.
  - Rule 2b holds with any values in the 3 missing rows: the worst-case 18-row median is 1.337.
- **Results** (median over 15 rows; `mem_total` and VRAM are maxima on the decision bin; computed, not measured):

| Arm | KL / A12 | KL / E2 | vs A12 | ring misses (dec) | VRAM | `mem_total` RAM / NVMe | I/O per token (4 KiB) |
|---|---|---|---|---|---|---|---|
| E2 | 0.792 | 1.000 | – | – | 0.5312 | 0.5312 / 0.5312 | – |
| A12 | 1.000 | 1.262 | – | 4.35 | 0.2394 | 0.7657 / 0.2478 | 4.85 MB |
| A15 | 1.045 | 1.283 | 5 / 10 | 4.49 | 0.2394 | 0.7657 / 0.2478 | 5.00 MB |
| A16 | 0.826 | 1.045 | 15 / 0 | 5.60 | 0.2394 | 0.7657 / 0.2478 | 8.81 MB |
| A17 | 0.989 | 1.224 | 8 / 7 | 4.35 | 0.2394 | 0.7657 / 0.2478 | 4.85 MB |
| A18 | 1.083 | 1.363 | 2 / 13 | 4.32 | 0.2394 | 0.7657 / 0.2478 | 4.81 MB |
| A19 | 0.801 | 1.028 | – | 9.55 | 0.2662 | 0.7926 / 0.2746 | 10.6 MB |
| A20 | 1.012 | 1.280 | 7 / 8 | 4.36 | 0.2339 | 0.5435 / 0.2423 | 2.86 MB |

- **Verdict:**
  - Adopted: none. A16 won 15 / 0, but its misses fail G1 at C = 48. A20 tied (rule 2c not met).
  - **A12 meets the bar on the NVMe tier**, so the design (#116, NVMe tier) is A12. On the RAM tier no arm meets the bar.
- **RAM cache in front of NVMe** (A12, decision bin, computed, LRU): R = 80 cuts NVMe misses from 4.35 to 0.96.
  - Exclusive 85 MiB: `mem_total` 0.270.
  - Inclusive 136 MiB: 0.284, which crosses the q4 line.
  - A20 at R = 80 stays under the line: 0.255 exclusive, 0.263 inclusive.
- **Correction** ([addendum][c113-add]):
  - E2 quantises the sink and the tail; the A-arms keep them bf16, so E2 is not a true floor. A19 is below it on the median row.
  - The readout's headroom and budget-share reading ("the gap is mostly budget") is withdrawn. E2S, the true floor, runs in #121.
- **Not claimed:** latency, tokens/s, the NVMe stall, the prefetch hit rate, the SSD write cost at prefill.

### #121: the held-out gate (LongBench v2 held-out half) — **DKV passes Phase -1A**

- **Rule** ([#121 body](https://github.com/xenodeve/dynamic-kvcache/issues/121), registered before any held-out row existed; amends plan G):
  - **Primary:** A12 on the NVMe tier at C = 48.
    - H1: A12 beats E3S on ≥ 13 of 18.
    - H2: KL / E2 ≤ 1.5, decision-bin VRAM < 0.28125, NVMe-tier `mem_total` ≤ 0.60.
    - H3: misses ≤ G1 5.05.
  - **Secondary**, read only on a primary pass, both chosen on dev rows already seen:
    - S1: A16 at C = 64 replaces A12.
    - S2: A20 is non-inferior to A12.
- **Run:** every held-out stage at harness `8c7c16f`, pinned with `EXPECT_COMMIT`. Colab A100-80.
  - Generation: 72K on account a (17.44 CU), 118K on account b (17.98 CU).
  - Census and ablation on account c (29.23 CU).
  - Census registered 9 / 9 rows in each bin, and all 18 rows ran. The noise floor E1b / E3S is 0.000.
- **Primary: PASS.** H1 18 / 0 vs E3S. H2: KL / E2 1.338, VRAM 0.2394, NVMe `mem_total` 0.2480. H3: misses 3.80.
- **S1 met: A16 at C = 64 is the design.**
  - 18 / 0 vs A12.
  - Misses 3.49 (units / 16), VRAM 0.2440, NVMe `mem_total` 0.2525.
  - I/O 1.30× A12.
- **S2 met: A20 is non-inferior.** KL / A12 0.990, and A12 beats A20 only 8 vs 10 (p 0.76). I/O is 41% below A12.

| Arm | KL / A12 | KL / E2 | KL / E2S | C | VRAM | `mem_total` NVMe | misses | I/O per token (4 KiB) |
|---|---|---|---|---|---|---|---|---|
| E2 | 0.747 | 1.000 | 1.039 | – | 0.5312 | 0.5312 | – | – |
| E2S | 0.722 | 0.962 | 1.000 | – | 0.5356 | 0.5356 | – | – |
| E3S | 2.459 | 3.310 | 3.443 | – | 0.2880 | 0.2880 | – | – |
| A12 | 1.000 | 1.338 | 1.384 | 48 | 0.2394 | 0.2480 | 3.80 | 4.23 MB |
| **A16** | **0.793** | **1.064** | **1.126** | 64 | 0.2440 | 0.2525 | 3.49 | 5.48 MB |
| A20 | 0.990 | 1.330 | 1.383 | 48 | 0.2339 | 0.2424 | 3.79 | 2.49 MB |

- **The design in plain terms:**
  - A16's KL is 1.13× a fair q8 (E2S), and its median KL is about 2.9× lower than q4's (E3S 9.65e-4 vs A16 3.35e-4).
  - VRAM 0.244 of bf16, below q4.
  - Resident memory 0.25 of bf16, under half of q8; the q8_0 copy is on NVMe.
- **RAM cache** (decision bin, computed): at R = 80, NVMe misses fall to 0.73 for A12 and 1.07 for A16. Resident memory with the cache, exclusive / inclusive:
  - A12: 0.271 / 0.284;
  - A16: 0.275 / 0.293;
  - A20: 0.256 / 0.264.
- **Not claimed:** latency, tokens/s, the NVMe stall, the prefetch hit rate, the SSD write cost, the NVFP4 W4A8 build. Every byte is computed. These are Phase 0 questions.

### Phase 0 replay: NVMe reads and the RAM cache (#126, #127)

These are **I/O measurements, not quality**. The replay reads A16's, A12's and A20's logged selections from a refine store on a WD_BLACK SN850X (drive C:), with MIP's llama-server running on the GPUs. The 12.2 ms step budget is ADR 0001's `T_STEP`, an assumption until the dense NVFP4 baseline measures the real step.

- **#126, NVMe only** ([readout][c126], PR #128 `300e9d6`). Per-token NVMe time on held-out, p50 / p95 / p99 in ms, median of 3 repeats:

| Arm | R = 0 | R = 80 | Cold step (R = 80), p50 |
|---|---|---|---|
| A16 | 13.71 / 45.2 / 61.1 | 4.69 / 28.2 / 44.6 | 40.3 |
| A12 | 2.36 / 5.76 / 8.20 | 0.54 / 3.70 / 5.33 | 4.81 |
| A20 | 2.08 / 5.20 / 7.16 | 0.48 / 2.97 / 4.57 | 4.01 |

  The early warning did not trip: A16's p50 at R = 80 is 4.69 ms (dev 5.63) against 12.2 ms. Its p95 (28 ms) and cold step (40 ms) are above it, because A16 issues many small reads (12 KB units, 26–67 per layer-step).
- **#127, Hot / Warm RAM cache** ([readout][c127], PR #130 `278f0e0`; rule from Amendment 2: unpaced, round-robin, 5 repeats). **The pick: 80 Hot Pages, coalesced reads, p95 9.54 ms per token (8.77–10.10), `mem_total` 0.2704.** The uncoalesced margin is thin (12.17 ms at 80). The predictive Warm tier (cross-layer prefetch) cut misses only about 13%, at precision 0.16 and recall 0.22; every cross run dropped 13–37% of its prefetches, so it was not measured, which is not a loss for it. The earlier 0.2704 pick made with post-hoc pacing, and a non-monotone rerun, are withdrawn.

### Phase 0 live engine: dkv_core kernels + Strata-xeno `--kv sfa16` E2E (RTX 4070 SUPER, 2026-12-08)

Full report: [`docs/reports/2026-12-08-phase0-dkv-core-strata-4070s.md`](reports/2026-12-08-phase0-dkv-core-strata-4070s.md).
**Label: RTX 4070 SUPER (`sm_89`) · Strata-xeno `7a6400b01` · Qwen3.5-4B NVFP4 · GPU 0 only; CUDA Graph OFF in
every run; the first session's 65K/131K timeout (300 s cap) was superseded same-day by the completed full sweep
(Part 3 of the report, below).**

- **dkv_core (decode step):** naive 4,658 → **16.00 ms/tok at 131K (291×)** before the K4 split-K, then
  **14.07 ms/tok at 131K (331×)** after; K1 13.18 → 0.67 ms/tile (20×, determinism 10/10); K4 183.6 → 1.19 ms
  (154×) and K4's exact 1024-token tail 4.2–7.5 → **1.0–1.6 ms (3.5–7.0×)**; K3 zero-copy PCIe 0.05–0.16 ms/tok;
  0 spills / 0 warnings; gates SELFTEST PASS. The 12 ms target was not met — the K2a gap (~10× off models) is
  the open roofline item.
- **E2E `--kv sfa16` (first session):** 3 real bugs fixed (engine OOB read, exact-path semantics,
  `tail_start == 0`); short prompt bit-identical to int8; 4K/16K/24K prefill 401.8/208.5/188.8 tok/s; 24K
  endurance 49.7 tok/s PASS; 65K/131K killed at a 300 s cap with VRAM 8,833/9,700 MiB recorded.
- **Final sweep, batched prefill + parallel K4 tail (Part 3):** 24K prefill **1,782.7 tok/s** (13.5 s vs int8
  21.4 s, **1.59× faster**), decode 58.43 tok/s, VRAM 8,257 MiB; 65K prefill **1,364.3 tok/s** (47.6 s vs
  156.7 s, **3.29×**), decode 46.78 tok/s, VRAM 8,786 MiB; 131K prefill **935.9 tok/s** (138.9 s vs 683.4 s,
  **4.92×** vs int8, **4.68×** vs q4_0), decode 34.66 tok/s (int8 38.71 tok/s with CUDA Graph ON — the gap is
  launch overhead, Graph still OFF here), VRAM 9,807 MiB (~880 MiB less than int8). 8-layer decode totals
  **2.16 ms @ 4K, 4.31 ms @ 24K, 7.91 ms @ 65K, 14.07 ms @ 131K, 17.55 ms @ 196K, 22.26 ms @ 262K**. 4 more
  bugs fixed: **#159-a** (K2 top-sel ranked warp-cumulative masses — selected ids collapsed at T > 16K),
  **#159-b** (dynamic-smem opt-in threshold), and 2 batched-prefill launch bugs (`dkv_k_exact_f16` missing the
  KV-head grid dimension; `dkv_dequant_history_f16` block size 4 instead of 256 → all-zero generations).
- **Characterization (Part 4):** all 7 context lengths 4K–262K fit on 12 GB (core VRAM 98–1,766 MiB, ring hit
  88–95%); endurance 200 drifting steps @ 32K → p50 **4.32 ms/tok**, 0 NaN/Inf, multi-depth O(1) rollback
  (2048/1024/512/128) = **0.000e+00** max abs diff, 0 stale ids; accuracy breakdown knee between 4K (rel L2
  0.038) and 16K (0.246), plateau to 0.363 @ 131K — the 3-bit shadow's error dominates the floor (sel 16–128
  flat within noise); on scattered/diffuse attention @ 65K, sparse top-128 **drop** collapses on diffuse
  (cos **−0.024**, rel L2 7.50) where SFA16 holds cos **0.971** — the 3-bit shadow over 100% of tokens is the
  differentiator.
- **Memory, live-engine first:** sfa16 KV = 0.89 GiB VRAM + 1.00 GiB pinned RAM = **1.89 GiB total vs int8's
  2.06 GiB all-VRAM** — the computed Phase -1A memory claim confirmed on hardware.
- **Next speed items:** batched prefill **done**; CUDA Graph capture (the 131K decode gap vs int8 is exactly
  this overhead); K2 roofline (ncu/nsys).

### Phase 1 live engine: dkv_core (SFA16) plugged into llama.cpp (RTX 4070 SUPER, 2026-12-08)

Full report: [`docs/reports/2026-12-08-phase1-llamacpp-sfa16-4070s.md`](reports/2026-12-08-phase1-llamacpp-sfa16-4070s.md).
**Label: RTX 4070 SUPER (`sm_89`) · `agentionai/llama.cpp` @ `dc255f2` (`feat/dkv-sfa16`) · Qwen3.5-4B
Q4_K_M · GPU 0 only; CUDA Graph OFF in SFA16 mode; ~538 MiB shared FP16 prefill-history buffer still
materialised in Phase 1.**

- **Portability proven:** the same three `dkv_core/{dkv_core.h,dkv_internal.h,dkv_kernels.cu}` files were
  copied **byte-identical** (SHA-256) into `ggml/src/ggml-cuda/dkv_core/`; the integration is env-gated by
  `LLAMA_DKV_SFA16=1` and leaves the dense llama.cpp path untouched when unset.
- **`llama-bench -ngl 99 -fa 1`** (same-session, tok/s) — SFA16 is the slowest prefill arm at every depth
  (the Phase-1 `K1` encode + `dkv_dequant_history_f16` cost) and reaches **~86 % of dense f16 decode at
  131K** (45.5 vs 53.1 tok/s):
  - pp4096 @ d0 **3,665** / tg64 @ d0 **75.7** (dense f16 5,871 / 94.1);
  - pp24000 @ d0 **2,782**; pp512 @ d24576 **2,011**, tg **65.4**;
  - pp512 @ d65536 **1,216**, tg **52.3**; pp512 @ d131072 **781**, tg **45.5** (dense f16 2,418 / 53.1).
- **VRAM (peak GPU 0 @ d131072, sfa16 250 ms polling):** SFA16 **7,638 MiB** vs dense f16 **9,768 MiB
  (−2.1 GiB)** vs q8_0 8,024 MiB vs q4_0 6,996 MiB — despite the ~538 MiB prefill history buffer. dkv core
  adds ~871 MiB base VRAM + 1 GiB pinned host refine store (zero-copy).
- **Accuracy / bring-up:** exact decode probe **~2e-6 max abs err** vs host exact attention, deterministic;
  smoke matches dense f32-KV bit-for-bit behaviour (greedy tie-flip direction), exact region (<1152 tokens)
  identical to dense f32 at 236 tokens × 32; approximate region (30K prompt) coherent at ~2,700 pp tok/s.
  Two bring-up bugs fixed: private-stream vs compute-stream ordering, and `rope -> set_rows` fusion disabled
  while the adapter is active.
- **Remaining gap vs dense FA:** ~3.2 ms/token at 131K = CUDA Graph OFF **~2.6 ms/token** + K2 shadow scan
  **~12.3 ms/token @ 131K** (the O(L) ground term, replaces dense FA's own scan) + K1 encode during deep
  prefill (~21 s per full 131K pass); dkv exact path ~1.6 ms/token.
- **Honest limits:** CUDA Graph OFF everywhere; single sequence / contiguous appends only; no state restore
  (depth cache falls back to reprocess); no ncu/nsys; nothing committed.

### Phase 2: dkv_core kernel wins + llama.cpp dual-GPU showdown (RTX 4070 SUPER + RTX 5060 Ti, 2026-12-08)

Full report: [`docs/reports/2026-12-08-phase2-llamacpp-dual-gpu-showdown.md`](reports/2026-12-08-phase2-llamacpp-dual-gpu-showdown.md).
**Label: GPU 0 = RTX 4070 SUPER (`sm_89`, 12 GB), GPU 1 = RTX 5060 Ti (`sm_120`, 16 GB) · `agentionai/llama.cpp`
@ `dc255f2` · Qwen3.5-4B Q4_K_M · `-ngl 99 -fa 1` · multi-arch `89;120` · CUDA Graph OFF in SFA16 mode.**

- **dkv_core (8 layers, sel 128):** **11.71 ms/token @ 131K** — under the 12 ms barrier and **398×** the naive
  4,658 ms. Batched K1 prefill (`dkv_prefill_encode_batch` + `c->k1_scratch`): 64 pairs **35.55 → 1.196 ms
  (29.7×, byte-identical 64/64)**. K2 fused dequant at `__launch_bounds__(256, 2)`: **12.27 → 10.52 ms @ 131K,
  0 spills** (the 3-blocks/SM variant spilled and lost). All `cudaFuncSetAttribute` in `dkv_init`; SELFTEST
  PASS, STRESS PASS. Ends 2.16/4.31/7.91/14.07/17.55/22.26 ms @ 4K…262K with K2 ~O(L), K3/K4 flat.
- **RTX 4070 SUPER SFA16 vs dense (tok/s):** pp4096 **5,673** (99.8 % of q8_0), pp24000 **4,683** (+68 % vs
  Phase 1, 93 % of q8_0), pp512@131K **1,904** (+144 %, 85 % of q8_0), tg64@131K **42.6** (Graph OFF); peak
  VRAM @131K **8,168 MiB** (−1.6 GiB vs f16).
- **RTX 5060 Ti SFA16 vs dense (tok/s):** pp4096 **4,410**, pp24000 **3,749**, pp512@131K **1,355**,
  pp512@262K **792** (85.7 % of q8_0), tg64 **31.4 @131K / 21.9 @262K**. Peak VRAM **5,224 MiB @131K**
  (−2.4 GiB vs f16, −726 MiB vs q8_0) and **6,584 MiB @262K** — lower than q4_0's 6,714, −2.1 GiB vs q8_0,
  **−5.1 GiB vs f16** (shared per-layer history removed the P2-B 13,734 MiB regression).
- **Correctness:** smoke byte-identical to dense f32-KV; needle ZX-4471 at 24,019 tokens (50 % depth) recalled;
  4 prefill bugs fixed in P2-B (2-D KV-head launch, F16 strides, cell-major V, gather row stride).
- **Blocker, honest:** CUDA Graph stays default-OFF — per-step `t_end` and the 1-in-128 encode boundary's
  `tail_start`/`n_units` are by-value and grid dims are host-side, so a replay across an encode uses a stale
  history length. Moving them to device-side pointers is the next item to close the remaining decode gap.

### Phase 3: Tensor-Core K2 roofline + llama.cpp runtime + dual-GPU showdown (RTX 4070 SUPER + RTX 5060 Ti, 2026-12-08)

Full report: [`docs/reports/2026-12-08-phase3-roofline-dual-gpu-showdown.md`](reports/2026-12-08-phase3-roofline-dual-gpu-showdown.md).
**Label: GPU 0 = RTX 4070 SUPER (`sm_89`, 12 GB, ~1,860 MiB idle), GPU 1 = RTX 5060 Ti (`sm_120`, 16 GB, 0 MiB
idle) × `agentionai/llama.cpp` @ `dc255f2` × Qwen3.5-4B Q4_K_M × `-ngl 99 -fa 1` × multi-arch `89;120` ×
CUDA Graph default-ON in SFA16 mode.** `dkv_core/` and the report land on `feat/phase3-k2-roofline`; the
llama.cpp fork changes stay in the local `wt-llamacpp-dkv` (`feat/dkv-sfa16`).

- **K2 roofline, then breakthrough (dkv_core, GPU 0):** pure coalesced streaming of the true **881 MB @ 131K
  is 1.63 ms = 540 GB/s (the DRAM roofline)**; the old K2 was already at ~94 % of peak, just of a ~5.7× bloated
  traffic figure. The wall was **scalar fp32 arithmetic (10.18 ms, IPC ≈ 0.9, 16 warps/SM)**, broken by
  (a) **32 `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` calls per unit** (Pass 1 K-dot + Pass 2
  transposed V-accumulate) with a B-columns-4..7 residual (~fp22), (b) a **1-cycle register-only `0x6400`
  `__hsub2` 3-bit→FP16 unpack** (no constant-cache LUT stalls), (c) an **8-warp prologue split (60 % → 13 %)**,
  and (d) **MMA D-fragment layout + on-chip unit-major K repack + `K4_SPLITS=32`**.
- **Unified dkv_core @ 131K:** K2 **12.27 → 10.52 → 5.50–5.88 ms (−52 % vs Phase 1, −44 % vs Phase 2)**; 8-layer
  decode **6.58–7.02 ms (up to 707× the naive 4,658 ms)**, **0 spills on `sm_89` and `sm_120`**. Quality
  unchanged: SELFTEST PASS (K2 512/512 exact, K4 rel 7.53e-6), STRESS PASS (Q4 flat-diffuse cos 0.9717–0.9721,
  rollback 0.000e+00).
- **llama.cpp runtime:** **32K-chunked FP16 `k_hist`/`v_hist` with a fixed 128 MiB cap regardless of `max_ctx`**
  (+ FP16 tail/sink/staging/shift_tmp, `DKV_K1_PAIRS=32`, online-softmax LSE combine across chunks); **exact
  CUDA Graph default-ON** via a device-side `dkv_dev_meta` updated by `cudaMemcpyAsync` before each replay.
- **RTX 4070 SUPER SFA16 (tok/s):** pp4096 **5,633**, tg64@d0 **87.1** (**+37 %**), pp24000 **4,785**,
  pp512/tg64 @24K **3,709 / 70.8**, @65K **2,810 / 64.8**, @131K **1,837 / 54.75 (28.5 % above Phase 2; beats
  dense f16 53.1)**. Peak VRAM @131K **6,755 MiB** = **4,895 MiB attributable**, lower than q4_0's 6,996 MiB.
- **RTX 5060 Ti SFA16 (tok/s):** pp4096 **4,461**, tg64@d0 **97.2**, pp24000 **3,785**, pp512/tg64 @24K
  **3,144 / 73.5**, @65K **2,303 / 61.8**, @131K **1,553 / 51.28 (+63 % vs Phase 2; beats both f16 49.4 and
  q4_0 50.8)**, @262K **942.5 / 38.64 (+76 % vs Phase 2; f16 31.6 +22 %, q4_0 33.9 +14 %, q8_0 35.3 +9.5 %**).
  Peak VRAM (0 MiB idle): @131K **4,790 MiB** (−132 MiB vs q4_0 4,922, −2.89 GiB vs f16 7,678); @262K
  **5,640 MiB** (−1,074 MiB/1.05 GiB vs q4_0 6,714, −3.05 GiB vs q8_0 8,766, −6.0 GiB vs f16 11,774). These Phase 3 peaks (both GPUs) are production-path peak VRAM from an uncommitted build (`feat/dkv-sfa16`, `llama-bench`), not allocation figures; how they relate to the engine's allocations is in `docs/ERRATA.md` DKV-34.
- **Correctness / needles:** smoke `-n 64` Graph ON == Graph OFF == dense f32-KV byte-identical (SHA
  `68264f56…`); 220-token cross-encode Graph ON == Graph OFF byte-identical across the 1152-token boundary
  (SHA `5375c3b1…` / `D1CAD9FE…`); needles **3/3 PASS** — 24K ZX-4471 (24,049 tok), 65K QK-8829 (65,056 tok,
  multi-chunk), 131K MV-3194 (131,073 tok, 4+ chunks).
- **Honest headroom:** the remaining **~3.6 ms above the 1.9 ms streaming floor** in K2 is 3-bit bit-unpacking
  + Pass 2 A-operand construction at 2 blocks/SM (47.4 KB smem); further gains need a **4-bit aligned format**
  or a **multi-slot / 14B–32B Phase 4** scale-up, not a tuning pass.

### Phase 4 engine: refine budget against context length, 16K to 128K (#188, 2026-12-14 to 16)

**Label: Qwen3.5-4B F16 weights (`ac9f52a5…`, converted from Q4_K_M) × engine pin `aee8db5b9` × RTX 5060 Ti (`sm_120`)
× clean path (dense `--prefill-one` reference; arms with the FA VEC kernel and f32 cuBLAS, rotation off for plain
`q8_0`/`q4_0`) × PG-19 dev books (not the #182 held-out set) × KL against the dense F16 reference over the last 512
tokens.** The statistic is the geometric mean of per-book KL ratios against plain `q8_0` with a 95% t-interval. It is
not the #114 statistic, a median per-question ratio vs E2. The ledger is `C:/Strata-exp/diag-sfa16-length/LEDGER.md`.
`sel` is the refine budget: the units per KV head per layer that are refined to 3 + 4 bits each decode step.

- **B72–B75: a fixed budget loses quality as context grows** (ERRATA DKV-33).
  - The default SFA16 of that pin (sel 128; `LLAMA_DKV_SEL_CTRL=off` since pin `04a141260`) is 2.18× [1.67, 2.83] at 16K and 4.93× [3.87, 6.26] at 64K.
  - sel 512 is 0.49× at 16K and 1.55× [1.27, 1.89] at 64K.
  - With the scored text held fixed (B75), going from 16K to 64K context multiplies the ratio by 2.00 [1.79, 2.23]
    at sel 128 and by 2.82 [2.21, 3.61] at sel 512.
- **B76, 64K budget bracket (12 books, pre-registered, [#188][c188-b76]).**
  - sel 512: 1.554 [1.274, 1.895]
  - sel 768: **1.058 [0.875, 1.278]** (PASS on KL)
  - sel 1024: 0.816 [0.684, 0.974]
  - Decode is 45.3 / 52.1 / 60.6 ms per token, against `q8_0` 27.1.
- **B77, 128K total context (65,024 own-book tokens + 65,536 tokens of unrelated text; 12 books; pre-registered,
  [#188][c188-b77]).**
  - **sel 1728: 0.683× [0.558, 0.836]** of plain `q8_0`. It is better than `q8_0` on 11 of 12 books (min 0.357,
    max 1.099).
  - sel 768: 1.266 [1.047, 1.531].
  - The repeat run is bit-identical, with no dense fallback.
  - At the same count of 768, 64K of unrelated context costs 1.197× [1.083, 1.323] against B76, while `q8_0` does
    not move (1.092 [0.996, 1.197]). A fixed count is diluted by context.
  - Decode is 91.3 ms per token, against `q8_0` 31.1. Speed is the next stage (kernel tuning with quality held), not
    part of this reading.
- **Memory at B77's point (computed with `engine_mem.py` for the #222 layout, which is not built yet; the calculator
  matches measured peaks of the as-built engine within 6–8 MiB, DKV-34).**

  | | KV VRAM (steady state) | VRAM + RAM (`mem_total`) |
  |---|---|---|
  | sel 1728 @ 128K | 0.2791 | 0.529 |
  | `q4_0` | 0.28125 | 0.28125 |
  | `q8_0` | 0.53125 | 0.53125 |

  - The steady state is decode with the prefill-only buffers freed. It is the definition that sets the cap
    (developer, 2026-12-16, #220).
  - The engine as built does not free them yet: it sits at 0.413 / 0.663 at 128K. Engine slimming is #222.
  - The 0.25 of `mem_total` above VRAM is the +4-bit refine held in pinned host RAM.
- **Holding KV VRAM at `q4_0`'s level** (the sizing used until 2026-12-16 ~09:00) leaves room for about 593 units at 64K
  and 1797 at 128K (steady state, computed; about 528–544 at 64K after the instrument margin).
  - At 64K, interpolating B76 puts that budget at about 1.35–1.51× `q8_0`. This is an estimate, not a run.
  - At 128K it is B77's measured 0.683×.
  - Below about 32K the shadow and the fixed buffers fill `q4_0`'s VRAM by themselves.
  - That sizing refines about 14% / 22% of the units at 64K / 128K, while 16K runs the ring minimum (512 units, 50%,
    over `q4_0`'s VRAM), so quality dips at 64K. The developer's
    rule since 2026-12-16 ([#114][c114-rule]): **the refine budget scales with context; VRAM is secondary** (reported,
    minimised by #222). The share is chosen on dev data before the finals.
- **Our finding: KL falls inversely with the refine budget.** At 64K, KL vs `q8_0` goes as about sel^-0.95
  (512 / 768 / 1024 = 1.554 / 1.058 / 0.816) and saturates near 0.41–0.48 when every unit is refined. A fixed budget
  loses quality as context grows (B75). At 128K a 21% share (0.683) beats a 25% share at 64K (0.816). Related work:
  The Sparse Frontier (arXiv 2504.17768), Twilight (2502.02770), Ada-KV (2407.11550), MiKV (2402.18096),
  ZipCache (2405.14256).
- **B80, coverage curves (binary: fork `ec532c25a` with a diagnostic knob, not the pin; exploratory, [#188][c188-b80], [correction][c188-b80c]).** This is the uncovered shadow mass
  per step, per layer and per KV head, at budgets 32–1728. It was taken on the B77 128K rows, whose `nll_mean`
  values are bit-equal to B77 on 12 of 12 books, and on 6 books at 64K.
  - Mean uncovered mass at 768 units is 0.2055 at 128K and 0.1797 at 64K. Restoring 64K's coverage at 128K takes
    1024 units (on the same 6 books).
  - Pooling the budget across the KV heads of a layer gives 0.2034; pooling across all 32 heads of a step (an
    oracle) gives 0.1994. The tail (p99 at 768 units, 128K) improves more under oracle pooling: from 0.4975 to 0.4438 (64K: 0.4324 to 0.3298).
  - A per-head coverage threshold (τ) is worse in the mean than a fixed count of the same average size.
- **B81, instrument controls at the finals configuration (6 books at 64K, pre-registered checks).**
  Runner `6fe811b`, engine `aee8db5b9`. Arms: `f16_aa` (a second dense run), `q8_0` (plain, rotation off), `q4_0` (plain, rotation off), `sfa16_sel1728`,
  `f16_window_tail` (only the tail kept). **6 of 6 books, all three checks PASS** ([#188][c188-b81]).
  - A/A: KL **0.0** on 6 of 6 books (the dense run repeats bit for bit).
  - Positive control: plain `q4_0` is 138–155× plain `q8_0` and 167–486× sel 1728 on every book.
  - Truncation control: the window-only arm is 6,351–15,928× sel 1728 on every book (the bar is >= 10×), so the
    scored text needs the far context.
  - sel 1728 vs plain `q8_0` (data from a controls run, not the design point: at 64K this count is over `q4_0`'s
    VRAM): 0.514, 0.547, 0.780, 0.306, 0.913, 0.495 (geometric mean 0.559).
- **D1, realtime refine-count controller (binary: fork `76ba2d132`, branch `feat/227-sel-ctrl`, diagnostic knob
  `LLAMA_DKV_SEL_CTRL`, not the pin; LANTA A100; 12 held-out books, Qwen3.5-4B BF16, clean path; pre-registered,
  [#227][c227-d1], [correction][c227-d1c]).** Per step and per (layer, KV head) the count is the units covering 92% of
  the shadow attention mass, times a gain from the measured shadow share (`ctrl`; `cov` is coverage alone). No context
  length enters the formula; in these runs the count was capped at a ring of 2× `rule2`. Against the measured `rule2`
  (a fixed count per length) on all 12 books, KL ratio [95% CI]:
  - 64K: `cov` **0.919 [0.868, 0.972]** at 0.98× the count, `ctrl` **0.858 [0.799, 0.924]** at 1.14×.
  - 128K: `cov` 0.983 [0.925, 1.036] at 0.92× the count, `ctrl` **0.903 [0.838, 0.969]** at 1.11×.
  - Registered rule (G vs the fixed-count curve at equal count): `cov` adopt (0.926 / 0.947; CI spans 0.95), `ctrl`
    parity (0.946 / 0.970).
  - Decode is 1.11–1.31× `rule2`. Against a fixed count of the same size (cross-job timings) the controller arms are
    1.13–1.20× slower; for `cov` at 64K the ring size costs no time (0.999), for `ctrl` 1.035 [0.999, 1.083]. Not the
    copies: K3 copies the same units per refined unit in every arm (D2, `ring_copies` readout, 64K, 3 books;
    record `C:\Strata-exp\paper-runs\d2-ring\PREREG-D2.md`).
  - Memory (computed): the 2× ring adds 0.082 / 0.073 of dense f16 KV over `rule2` at 64K / 128K; steady-state
    `vram_frac` is 0.434 / 0.384 and `mem_total` 0.684 / 0.634 (`rule2` 0.352 / 0.312 and 0.602 / 0.562), all above
    `q4_0`'s 0.28125, and the 2× ring moves 128K `mem_total` past 0.60.
  - Without a cap at 64K, `cov` moves its count ×1.0004 and KL ×0.9993. The hardest book (pg19-38214) gains about 5%
    for twice the count, tested up to 2672 / 3556 units only (no every-unit row; exploratory).
- **D5, the controller as a knob alone (binary: the pin at the time, fork `8b8e81079`; `LLAMA_DKV_SEL_CTRL` with no other selection
  knob, so one shared ring of every unit and no length-set ceiling; LANTA A100; the same 12 held-out books, Qwen3.5-4B
  BF16, clean path; pre-registered, [#227][c227-d5]).** Gates: the same-job `rule2` equals B101 on 24/24, all 72 timing
  repeats are byte-identical to their first run, and every book is within 0.966–1.015 of D1's capped run.
  - 64K, KL/`q8_0rot` geo (median): `rule2` 1.013 (1.227), `cov` 0.931 (1.098), `ctrl` **0.861 (0.905)**; mean count
    1323 / 1318 / 1587; decode over `rule2` 1.12× (`cov`, per book 0.81–1.28) and 1.31× (`ctrl`, 0.94–1.56).
  - 128K: `rule2` 1.114 (1.218), `cov` 1.092 (1.161), `ctrl` **0.992 (0.954)**; mean count 2358 / 2194 / 2776; decode
    1.12× (0.81–1.32) and 1.39× (1.07–1.63).
  - Median KL/`q8_0` is 0.56–0.83 in every arm. Memory (steady, computed): the shared every-unit ring has `mem_total`
    0.553 / 0.522 and `vram_frac` 0.303 / 0.272. The `rule2` row ran with per-layer rings (0.602 / 0.562). With the
    same shared ring, `rule2` would be 0.531 / 0.498 and `vram_frac` 0.281 / 0.248 (computed, not run). So the
    every-unit ring costs +0.022 / +0.023 of dense f16 KV over `rule2` at equal layout; the saving against the
    per-layer row comes from sharing (D3), which `rule2` can use too. All arms meet the #114 bar at equal layout
    (computed for `rule2`).
  - Registered reading (lowest KL among arms that meet the bar, at equal layout too): `ctrl` (`0.92,1.79,0.5717,0.9`) at both lengths. It
    refines 18–20% more than `rule2` for 11–15% lower KL. `cov` refines fewer units (−0.4% / −7%) at lower geo and median KL, but a
    worse worst book (1.545 vs 1.406 at 64K, one book over 1.5; 3.072 vs 2.894 at 128K).
  - pg19-38214 stays about 3× `q8_0rot` at 128K in every arm.
- **D6, the controller is the engine default (pin `04a141260`, fork PR #8; developer ruling 2026-12-18, [#227](https://github.com/xenodeve/dynamic-kvcache/issues/227#issuecomment-7842554987)).** With no
  selection variable set, SFA16 runs `ctrl` (`0.92,1.79,0.5717,0.9`); `LLAMA_DKV_SEL_CTRL=off` is the old fixed K (128
  units, ring 512). Gates (RTX 5060 Ti, pg19-22424, 4B F16 weights, record `C:\Strata-exp\paper-runs\d6-ctrl-default\PREREG-D6.md`):
  the default is byte-identical to the explicit `ctrl` at 16385 and 65537, and `off` to B84 slim sfa16. No new quality
  row: D5 is the evidence for the setting. **Every SFA16 row above with no selection variable, on `8b8e81079` or
  earlier, is the fixed K 128 / ring 512 arm**, which on this pin is `LLAMA_DKV_SEL_CTRL=off`. Not measured: 16K, 32K and
  above 128K.
- **C241, opt-in refine cache (pin `ba903a7d1`, fork PR #12; record `C:\Strata-exp\paper-runs\c241-cache\PREREG-C241.md`,
  [#241](https://github.com/xenodeve/dynamic-kvcache/issues/241#issuecomment-7862570542)).** `LLAMA_DKV_REFINE_CACHE`
  keeps a unit-keyed slot pool per layer and KV head on the device; K3 copies only the misses. Output identical to the
  cache off in every cell (C1); unset is the old path. **Build of the table: fork `d1fa63612-dirty.4f626f73`** (the
  kernels are unchanged up to the pin; the pin's adapter changes were re-gated at 16K on `6d7964860`, the pin's tree:
  unset 36.83, p75 29.82 ms/token, hit 0.771, every gate identical). RTX 5060 Ti, 4B F16 weights, one book per cell
  (16K / 128K pg19-28988, 64K pg19-22424), S = 128; hit from a paired `LLAMA_DKV_DIAG=1` run; dense_frac = cache bytes /
  f16 KV at the cell's hist_cap. Each cache arm is paired with the off run of its own stage (16K p100 and 128K p100 with
  `off`, the p75 rows with a fresh `off2`):

  | Cell | Arm | Decode ms/tok | Hit | dense_frac |
  |---|---|---|---|---|
  | 16K | off / p100 | 36.24 / 28.29 | 0.885 | 0.1426 |
  | 16K | off2 / p75 | 36.53 / 29.56 | 0.771 | 0.1072 |
  | 64K | off / p50 / p75 / p100 | 71.47 / 52.63 / 47.36 / 44.37 | 0.600 / 0.771 / 0.874 | 0.0716 / 0.1071 / 0.1426 |
  | 128K | off / p100 | 105.07 / 59.39 | 0.907 | 0.1431 |
  | 128K | off2 / p75 | 106.74 / 65.15 | 0.818 | 0.1075 |

  The knee by the pre-registered rule is p75. **It stays opt-in:** its +0.107 of dense f16 KV on D5's computed steady
  state gives `mem_total` 0.660 / 0.630 at 64K / 128K, above #114's 0.60 (computed, not measured). Within 0.60 at 64K
  needs ≤ 0.047 of dense (about ×0.33 of the profile; not measured).

[c188-b76]: https://github.com/xenodeve/dynamic-kvcache/issues/188#issuecomment-7710827410
[c188-b77]: https://github.com/xenodeve/dynamic-kvcache/issues/188#issuecomment-7744586972
[c188-b80]: https://github.com/xenodeve/dynamic-kvcache/issues/188#issuecomment-7749037242
[c188-b80c]: https://github.com/xenodeve/dynamic-kvcache/issues/188#issuecomment-7749134326
[c114-rule]: https://github.com/xenodeve/dynamic-kvcache/issues/114#issuecomment-7755908470

## Not yet proven

| Claim | State | Where |
|---|---|---|
| A12's KV VRAM is below q4 KV at 128K | Computed only: at C = 48, `vram_frac` ≤ 0.2394 at the decision-bin rows' own T (120–131K), below 0.28125 ([#108][c108]). No VRAM byte measured; at T 19–37K the computed value is 0.37, above q4, so the claim holds at long context only | #108 |
| A12's Delta-Page Ring Buffer size C | C = 48, chosen by #108's rule 4 on long-context rows; a measured engine has no number | #108 |
| A16 combined with A20's residual format | Not run yet: registered as A16R in #131, which is queued for Colab | #131 |
| A16 against plain q4_0 (E3) on the same rows | Not measured: #121 read E3S, not E3. On dev E3/E3S is 3.10 ([#105][c105]), so the gap to plain q4_0 is likely larger than A16's 2.9× vs E3S (hypothesis); #131 measures it on dev rows | #131 |
| NVMe stall on a real engine | Replay-measured only (#126, #127, below). The 12.2 ms step budget is an assumption (ADR 0001 `T_STEP`) until the dense NVFP4 baseline measures it | Phase 0 |
| Held-out beyond LongBench v2 | Only #121's 18 rows (T 64–131K); the OlympiadBench held-out half is unread | – |
| Phase 0 (quality, needle and long reasoning on the engine, RFC §6) | No engine exists. Task accuracy with free-running decode is #137 | `docs/master-plan.md` §6, #137 |
| Every RFC figure in `docs/master-plan.md` | A target or a premise, not a measurement | `docs/master-plan.md` |

[c108]: https://github.com/xenodeve/dynamic-kvcache/issues/108#issuecomment-7427185959
[c126]: https://github.com/xenodeve/dynamic-kvcache/issues/126#issuecomment-7444700837
[c127]: https://github.com/xenodeve/dynamic-kvcache/issues/127#issuecomment-7447811473
[c121]: https://github.com/xenodeve/dynamic-kvcache/issues/121#issuecomment-7442819134
[c113]: https://github.com/xenodeve/dynamic-kvcache/issues/113#issuecomment-7435947542
[c113-add]: https://github.com/xenodeve/dynamic-kvcache/issues/113#issuecomment-7435991112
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
[c188-b81]: https://github.com/xenodeve/dynamic-kvcache/issues/188#issuecomment-7756613447
[c227-d1]: https://github.com/xenodeve/dynamic-kvcache/issues/227#issuecomment-7824768785
[c227-d1c]: https://github.com/xenodeve/dynamic-kvcache/issues/227#issuecomment-7824810285
[c227-d5]: https://github.com/xenodeve/dynamic-kvcache/issues/227#issuecomment-7830080588
