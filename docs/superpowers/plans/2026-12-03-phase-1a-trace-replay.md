# Phase -1A Offline Trace Replay — Plan

> **For agentic workers:** this is a research plan at PRD level. Each slice below is its own issue (sub-issues of #48);
> task-level steps, tests and code are written in the slice that owns them, test-first (`tdd`). Use
> superpowers:executing-plans or superpowers:subagent-driven-development per slice.

**Goal:** the smallest offline test that can falsify DKV's premise. On long reasoning traces of `Qwen/Qwen3.5-4B`
(bf16), do `M` = 32 selected pages per layer carry attention well enough that DKV beats dense Q4 KV in logit KL, with
few enough misses per step for the target configuration?

**Goal raised (developer, 2026-12-05, #114).** Beating dense Q4 is necessary, not sufficient. Before a design goes to the
plan-G gates and the held-out run, it must meet the worth-it bar: median KL ratio vs dense `q8_0` (E2) ≤ 1.5,
`vram_frac` < 0.28125, and total memory `mem_total` (VRAM + RAM) ≤ 0.60 of bf16 (E2 is 0.53). Registered for the next
round on #113 (Amendment 1); `CLAUDE.md` and `PRODUCT.md` carry the same bar. Among arms that meet it, the lowest KL wins (#116): DKV pays more total
memory than dense KV, so KL is pushed as low as the design allows; `docs/benchmarks.md` names where the gap to q8 comes from.

**Result (2026-12-06, #121).** Phase -1A passed on the LongBench v2 held-out half.
- Primary A12 (NVMe tier, C = 48): H1-H3 all met.
- S1: A16 at C = 64 is the design, with KL 1.126× E2S. It was chosen on dev rows already seen.
- S2: A20 is non-inferior to A12.

The numbers are in `docs/benchmarks.md`. Phase 0 follows.

**Architecture:**
1. Generate each question's answer once.
2. Replay it teacher-forced in HF `transformers`: a dense prefill to the window start, then 512 single-token steps.
3. Run one dense pass that logs selection metrics online, plus five propagated arms that each replace the 8
   full-attention layers' attention with a sparse or quantised variant.
4. Read per-question results with paired sign tests on a held-out half.

**Tech Stack:** Python 3.12, `uv`, `torch`, `transformers` (Qwen3.5), `pytest`; `gguf-py` as the quantisation
reference.

**Spec:**
- #41 Turns 6-8: [6](https://github.com/xenodeve/dynamic-kvcache/issues/41#issuecomment-7360331660),
  [7](https://github.com/xenodeve/dynamic-kvcache/issues/41#issuecomment-7360665729) and
  [8](https://github.com/xenodeve/dynamic-kvcache/issues/41#issuecomment-7360847377). The external agent wrote
  [CONVERGED] at Turn 8.
- [Turn 9](https://github.com/xenodeve/dynamic-kvcache/issues/41#issuecomment-7360998837) is the maintainer's rulings on
  Turn 8's refinements. It reverses two of them (capped traces in the gate, the 0.8 projection) and adds the prompt, the
  seed and the 100-row rule. The external agent accepted them in [Turn 10](https://github.com/xenodeve/dynamic-kvcache/issues/41#issuecomment-7361426788).
- Amendment round, [Turn 11](https://github.com/xenodeve/dynamic-kvcache/issues/41#issuecomment-7361823229) to [Turn 13](https://github.com/xenodeve/dynamic-kvcache/issues/41#issuecomment-7361916702), both sides [CONVERGED]: a
  second gate selector (E7, groups by `max`), two selection diagnostics, the selected-ids log, the `L` bins aligned, and
  section I accepted item by item (Turn 12).
- The developer's instruction to brainstorm the plan on #41 without `/grill-me`
  ([comment](https://github.com/xenodeve/dynamic-kvcache/issues/41#issuecomment-7360209400)).
- `docs/adr/0002-phase-1a-bf16-traces-and-evidence-order.md`.
- RFC line cites are to `docs/master-plan.md` as of RFC v3.0 (re-pointed in #60, cited text unchanged; before #60 they were to `2b84825`).

**Tracking issue:** #48. **Closes:** #45 (the constants table below).

## Global constraints

- **Build label:** `4B bf16 · HF transformers · <card>`: the card the run used, recorded per answer and per replay
  (`phase1a/constants.py` `BUILD_LABEL`). Never pooled across cards or with any other build (`docs/agents/research.md` §7).
  Amended for the Colab bundle (section I, #48): the plan named the 5060 Ti before the run moved to Colab.
- **No GPU work on this PC** without the shared lock: `engine_lock.py acquire --owner dkv-<tag> --gpu N --pid <pid>
  --need-bytes-of <model file>`, then `release --owner dkv-<tag> --gpu N` on exit, with `nvidia-smi` and `tasklist` checked
  first (`research.md` §6). Torch sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The Colab bundle runs on a Colab VM, which has
  no shared lock; one GPU job runs at a time there (`colab/vm.sh`).
- **Smoke run first:** 1-2 questions, about 5 minutes; read the log. The nine-item test report goes to the advisor and
  #48 before every full run (`research.md` §4, §5).
- **No trace data is read before #45 closes:** not the census, not a log. Generation may run earlier.
- **Every number in a report** carries its build label, its denominator (distinct questions), and its stratum (C3).
- **Phase -1A runs no code that the model under test writes.** mip-research's AppContainer rule
  (`mip-research@acc343f:AGENTS.md:201-202`) therefore has nothing to act on.
- **A frozen run:** every arm runs end to end on development questions first (slice 5). The held-out half is then
  replayed once, with the harness commit recorded at slice 5's end (`research.md` §3: a frozen set is read once).
- **Cost (an estimate, not measured):** up to 432 answers (100 development + up to 332 held-out), plus up to 185 if the
  re-read runs, at the 32,768 cap and ~30 ms per token (#41 Turn 6's unmeasured figure): a ceiling of about 118 hours
  of one shared card, 169 with the re-read. The levers are batched generation, and generation on Colab by the cost rule
  (`research.md` §4); the card is recorded in each text's label. Generation and the replay run in the same Colab
  bundle (`colab/`, section I), projected in `colab/README.md`; every input of that projection is unmeasured until the
  smoke stage measures the real rates.
- **Engine state, for the optional W4A8 check only:** the DKV engine baseline is **pinned** at Strata-xeno
  `dkv/p23-integration` `7a6400b01` (Strata-xeno#347 c7361464639; the check ran on card 0). P1 holds there on positions 8,192-16,383 since 2026-12-03
  (Strata-xeno#297 c7364140238; ledger Track 3b). Phase -1A does not use the engine.

## Review focus

The failure modes most likely to make a result wrong without any test failing, and the check that pins each:
1. **A window that sits after `</think>`** measures answer formatting, not reasoning. Slice 4 asserts that the window's
   last token is the one before `</think>`.
2. **A looping trace** inflates reuse. Slice 4 excludes `repeat_cycle` hits and reports the distinct 8-gram ratio per
   window.
3. **The Foveated Summary double-counting an exact page** inflates the sparse arm. Slice 2's partition test pins it.
4. **The prefill materialising full-sequence logits** (`32,768 × 248,320 × 2 B` ≈ 16.3 GB) runs out of memory. Slice 2
   passes `logits_to_keep=1` and asserts peak memory in the smoke run.
5. **`generate` running greedy** because the checkpoint has no `generation_config.json`. Slice 3 passes `do_sample=True`
   and the seed explicitly, and asserts the sampling parameters in its log header.

---

## A. Data

| Item | Value | Source |
|---|---|---|
| Primary pool | `math-ai/olympiadbench`, `test`, commit `4faaf1e6ec17d11a4218a9bf4c049ecaf954dd84`; 674 rows, all Text-only / English / Math / Open-ended, no images; id field `id` (int, unique) | #41 Turn 8, re-checked Turn 9 |
| Re-read pool (A3's single re-read only) | `di-zhang-fdu/AIME_1983_2024`, commit `3e2cc86390666c5c756622afc0eeb9e6194496bc`; rows with `Problem Number ≥ 10` (374); id field `ID`. The 5 AIME rows that overlap MATH-500 (`1995-9`, `2001-II-3`, `2010-I-6`, `2015-II-6`, `2017-II-7`) are all below 10, so none is in this pool | Turn 9 |
| Split | `sha256("dkv-p1a/" + str(id)).hexdigest()[0]`: `0-7` development, `8-f` held-out. Primary: 342 / 332. Re-read: 189 / 185 | Turn 7 A2, Turn 9 |
| Order within a half | ascending `sha256("dkv-p1a/order/" + str(id)).hexdigest()` | Turn 9 ruling 2 |
| Overlap | OlympiadBench ∩ MATH-500 = 0, AIME ∩ OlympiadBench = 0 (normalised 100-character prefix) | Turn 9 |
| Departure | RFC §6 names "MATH-500 / DeepMind"; Phase -1A uses OlympiadBench, which is five times larger than MATH-500 Level 5 (674 against 134) and does not overlap MATH-500 | Turn 9 ruling 1 |

## B. Generation

- **Model:** `Qwen/Qwen3.5-4B` bf16 under HF `transformers`, text-only.
- **Prompt:** the model card's chat template with thinking on and no system prompt. The question goes in the user turn,
  followed by `Please reason step by step, and put your final answer within \boxed{}.`
  - The first 64 tokens are therefore template plus the start of the question. After 16K tokens of thinking the rest of
    the question sits in cold pages. **That is intended:** recalling it is part of selection's job. The **Protected
    System Prompt Pin** is a Phase -1B arm.
- **Sampling:** `temperature 0.6, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0`.
  The card calls this its "thinking mode for precise coding tasks" preset; it is chosen because it matches
  `research.md` §5's T 0.6 and needs no custom logits processor. `do_sample=True`, seed `20261203`, one sample per
  question.
- **Length:** natural stop, or 32,768 new tokens. This is the one departure from `research.md` §5's "never
  `--max-tokens`": Phase -1A scores no answers, and the cap bounds KV memory. The card recommends 81,920 for
  competition math; raising the cap is a Phase -1B question if capped traces turn out to matter.
- **Recorded per answer:** `finish_kind` ∈ {`stop`, `length`}, the position of `</think>` (or none) and the tokenizer's
  `</think>` id, and whether `repeat_cycle` fired (C2).

## C. Which questions are read

1. **Exercised:** the answer finishes by `stop`, is not a loop, and has `</think>` at position ≥ 16,192, which is
   5·(64 + 1,024 + 32·64) + 512.
2. **Loop:** `repeat_cycle` fires: the tail is one exact cycle of 20 rounds for a period up to 512 tokens, or of 8
   rounds for a longer period up to 4,096 (MIP's `exact_cycle`, #29 Turn 1). Loops are reported separately and never gated.
3. **Strata:**
   - the **gate set** is the exercised questions;
   - **capped** traces (`length`, still inside `<think>`, not a loop) are replayed and reported as a second stratum,
     with window `[L−512, L)`, never gated;
   - every result is also reported by the position of the window's end, in bins `< 16K` (the `W_recent` = 512
     fallback only), 16-20K, 20-24K, 24-28K, 28-32K and > 32K (capped traces include the prompt).
4. **How many are generated: one ordered rule.** It depends on length, finish kind and loops only, never on a metric.
   1. Generate the first 100 development rows in hash order. After #45 closes, census them.
   2. Let `r` be the development exercised rate at `W_recent` = 1,024. If `r × 332 ≥ 40`, keep 1,024.
   3. Otherwise compute `r'` at `W_recent` = 512 (bound 13,632) from the same census. If `r' × 332 ≥ 40`, use 512 for
      the rest of Phase -1A. This is the only fallback (#41 Turn 7 A1, accepted in Turn 8; Turn 9 withdrew only the
      Level 4 extension).
   4. Otherwise stop before generating held-out and report the census.
   5. Generate held-out rows in hash order until 40 are exercised at the chosen `W_recent`, or the half ends. If it
      ends below 40, stop and report. `M` never moves.
5. **The re-read pool** (G, inconclusive only) uses its held-out half (185 rows) at the `W_recent` chosen above,
   generated in hash order until 40 are exercised. C1-C3 apply. If it ends below 40, the re-read is unread, and an
   unread re-read counts as **not passed** (G). Both details are plan calls (section I).

## D. The replay

- **The window:** for the gate set, 512 consecutive steps whose last step is the token before `</think>`; for the capped
  stratum, the last 512 tokens of the trace. Before the window, a dense
  prefill (`logits_to_keep=1`, chunked if needed) builds exact KV and recurrent state. Within it, single-token
  teacher-forced decode runs over the stored text.
- **Always exact:** the first 64 tokens (the system sink) and the last `W_recent` = 1,024 tokens. This departs from the
  RFC's 2K-4K (`master-plan.md:103`) on purpose: a smaller window forces more selection, so it is the harder test.
- **Page:** `P` = 64, the All-KV-Head Layer Page (`:129`).
- **Axis 1 as run:**
  - per GQA group, the max over its heads of an exact fp32 box bound on keys after QK-Norm and before RoPE;
  - the 192 unrotated dims use a plain `[K_min, K_max]` box, and the 64 rotary dims add the RFC's exact rotation slack,
    each pair capped by its radial term (section I);
  - groups are summed (E5, E6: the RFC default, `master-plan.md:127`) or maxed (E7: the RFC's named ablation, `:128`);
  - no value-norm term and no INT8;
  - top `M` = 32 eligible pages per layer per step.
- **The Oracle:** the top `M` eligible pages by true attention mass summed over the 16 query heads.
  - In Pass 1's selection metrics it ranks with the dense query.
  - In the Oracle fidelity arm it ranks with that arm's own query at each layer.
- **Cold pages:** in sparse arms, each non-selected eligible page counts through its **Foveated Summary**: a pre-RoPE
  mean rotated at `pos_mid`, plus `ln(P)` (RFC `:147-148`). The **Strict Partition Invariant** holds: an exact page never
  also counts through its summary.
- **Propagation:** in every sparse arm all 8 full-attention layers are sparse at once.
- **Quantised KV:** llama.cpp `q8_0` and `q4_0`, in 32-value blocks along `head_dim` with one fp16 scale per block. K is
  quantised after RoPE, as the engine caches it, and V as stored. In a quantised arm the prefix KV from the bf16
  prefill is quantised and dequantised in place at the window start, and each new token's K and V the same way as it
  is appended. Recurrent state stays as computed (a plan call, section I). The quantisation's reference implementation
  is `gguf-py`'s quantise functions; if they lack a type, the block arithmetic from llama.cpp's `ggml-quants.c`.
  Slice 2 checks which.
- **KL:** `KL(p_E1 ‖ p_arm)` per token over the vocabulary, with E1's distribution first.

## E. Arms

| Arm | Selection | Cold pages | KV | Role |
|---|---|---|---|---|
| E1 (Pass 1) | dense | — | bf16 | reference logits; online selection logs (F) |
| E2 | dense | — | `q8_0` | the near-lossless target line (reported) |
| E3 | dense | — | `q4_0` | the comparator DKV must beat |
| E4 | Oracle, `M` = 32 | Foveated | bf16 | **premise gate**: the best selection, no quantisation |
| E5 | Axis 1, `M` = 32 | Foveated | bf16 | isolates sparsity and selector error from quantisation |
| E6 | Axis 1 (`sum`), `M` = 32 | Foveated | `q8_0` | **fidelity gate**: the KV that DKV ships |
| E7 | Axis 1 (`max`), `M` = 32 | Foveated | `q8_0` | **fidelity gate, second pre-registered selector** |

That is 7 forwards per question over the window (E1, plus six arms beside it). Fidelity runs at `M` = 32 only; the
selection metrics in F cover the other `M`.

## F. Online logs (Pass 1 and the Axis 1 arms); no raw tensors except `(Q, K)` on 2 development questions

- **Per step and layer:**
  - Oracle and Axis 1 Mass Recall, per-head minimum and p10;
  - with buffer `B = M` holding the previous step's selection: misses and Temporal Page Reuse, for `M` ∈ {16, 32, 48, 64};
  - **KV-ECC** S1 (`ρ_coarse`);
  - the ids of Oracle pages Axis 1 missed, with the window's `token_ids`;
  - the ids of the **selected** pages, for Pass 1's selection, E6's and E7's (for offline promotion and admission
    simulation).
- **Per step (E5, E6, E7):** S2 (`Δ_logit`, `p_1`, `p_1 − p_2`) beside the actual KL and a top-1 flip flag, for offline
  ROC curves. No threshold is set.
- **Per page, query head and layer:** bound tightness (`bound − max_{i∈p} q·k_i`), split rotary / unrotated, stored as
  histograms.
- **Selection-only aggregations (diagnostic):** Mass Recall for `sum`, `max`, and the per-head self-normalised score
  `logsumexp_h(U_{h,p}/√d − logsumexp_{p'}(U_{h,p'}/√d))`. `U_{h,p}` is query head `h`'s box bound on `q·k` for page
  `p`, before the max over a group's heads; `p'` runs over eligible pages. The score is invariant to a constant
  per-head shift (#41 Turn 12, checked in Turn 13). It is never a selector.
- **Granularity at an equal budget (diagnostic):** 8,192 exact (token, KV head) slots per layer. All-KV-Head Layer Pages
  (32 × 64 × 4), per-KV-head pages (each KV head picks 32 pages of 64; Oracle and Axis 1), and `P` = 1 (each KV head picks
  2,048 tokens; Oracle only). This headroom ignores the cost of selecting at that granularity.
- **Selection only, at `P` ∈ {16, 32, 64} with equal `M·P`:** Mass Recall and misses. These are diagnostics with no gate;
  they answer the `[Dev]` note on `P` = 64 looseness.
- **Census column:** the distinct 8-gram ratio over the window.

## G. Gates (held-out gate set only; fixed 2026-12-03 on #41, except the plan calls listed in section I)

**Held-out run moved to #121 (2026-12-05).** The design under test is now A12 (#108, #113) on LongBench v2's long rows,
not E6/E7 on OlympiadBench. The held-out run that reads it is #121, registered before any held-out row: #108's
generation and census rules on LongBench v2's held-out half, the arms E2, E2S, E1b, E3S, A12, A16 (ring C = 64) and A20,
and the readout `verdict_121`. H1 is A12 vs E3S on 13 of 18; H2 the worth-it bar (KL / E2 <= 1.5, the decision bin's ring
VRAM < 0.28125, its NVMe-tier `mem_total` <= 0.60); H3 is G1 below, A12's ring misses <= 5.05 at C = 48. S1 (A16) and S2
(A20) are read only on a primary pass, as chosen on dev rows already seen. The G1-G3 text below stays as the record of the
OlympiadBench design; the OlympiadBench held-out half stays unread. Stages, plans and budget: `colab/README.md` "#121".

**G1 — misses.**
- **Measure:** E6's own selection (Axis 1 `sum`, `M` = 32, `B = M`, with E6's queries), not Pass 1's dense-query
  selection; or E7's own selection when E7 carries the route (the table below). It measures the selection DKV would
  ship. Per question, the mean misses per step per layer over the window.
- **Pass:** the median across the gate set ≤ **5.05**. The p90 is reported.
- **Source:** the formula `BW · T_budget / (np · L_full · page_bytes)` with:
  - BW = 60 GB/s (assumed, RFC `:193`). DDR5 and not PCIe, because **CPU-First on Miss** serves a miss from Host RAM
    on the CPU and only `Q` and `(O, m, l)` cross PCIe (RFC v2.4). With PCIe's ~24 GB/s the bound would be about 2.0;
  - `T_budget` = 10% × 12.2 ms (assumed: the Phase 1 ≥ 90% throughput floor, `:316`; 81.4-81.6 tok/s, a Q8_0
    single-slot decode on Strata, ADR 0001 `:16`, rounded down);
  - np = 13;
  - `L_full` = 8;
  - page = 139,264 B (`q8_0`).
- At `M` = 32 this is reuse ≥ 84.2%. The gate is re-read when Phase 1 measures BW and the step time.

**G2 — premise (E4) and G3 — fidelity (E6, and E7), each against E3.**
- **Per question:** the mean per-token logit KL against E1 over the window. The p99 is reported.
- **The paired sign test** across the gate set drops ties (`n_eff` = wins + losses):
  - **pass:** the arm is lower on at least 2 more questions than E3 is, one-sided p < 0.05;
  - **stop:** E3 is lower on more questions;
  - **inconclusive:** anything else (`README.md:16`, `research.md` §7).
- **Inconclusive** is read once more, on the re-read pool (A, C5), alone and never pooled. A second inconclusive counts
  as **not passed**: no Phase 0 PRD follows, and the result goes back to #41. There is no third reading.
- **Minimum sample:** 40 questions in the gate set (26 of 40 gives p = 0.040).
- **Two pre-registered fidelity tests** (E6 and E7) each use p < 0.05, so G3 has two chances to pass. This is stated,
  not corrected for.

**Reading the outcome (routing to Phase -1B; no new gate):**

An outcome is **pass**, **stop**, **inconclusive** (re-read once, C5) or **not passed** (a second inconclusive, or an
unread re-read). In the table, "fails" means stop or not passed. When E6 passes, E6 carries the route (`sum`, the RFC
default) whatever E7 shows; E7 is read only when E6 fails. A re-read replays every arm, and this table is read again on
the re-read alone, E6 and E7 included.

| E4 premise | E6 / E7 fidelity | G1 | Meaning | Next |
|---|---|---|---|---|
| pass | pass | pass | the premise holds at `M` = 32 | the Phase 0 PRD (ADR 0002) |
| pass | E6 fails, E7 passes | read on E7 | `max` passes where `sum` does not (no direct E6-E7 test) | the Phase 0 PRD names `max` if G1 on E7 passes; else Phase -1B promotion policy (`B = 2M`) with `max` |
| pass | both fail | any | selection is the gap | Phase -1B selection arms (#41 Turn 6 §2.4): `P` = 32 if F's `P` diagnostic closes the gap; Axis 2 with the 75/25 split and **Boundary Halo**, and the Page Map idea, if the missed-page log shows reach |
| pass | pass | fails | selection works but misses too often | Phase -1B promotion policy (`B = 2M`) |
| fails | — | — | the premise fails at `M` = 32 | the design stops as specified (ADR 0002) |
| inconclusive, or E6 inconclusive, or E6 fails and E7 is inconclusive | — | — | not yet read | the re-read (C5); then this table again |

S1/S2 ROC curves that separate top-1 flips feed **KV-ECC** calibration in Phase -1B. The first Phase -1B arm, once
Phase -1A passes, is the document-overview bucket with the RFC's `W_recent` = 2,048.

## H. Constants table (closes #45)

**Status words:**
- **derived:** follows from mathematics, the config or the hardware;
- **fixed:** fixed before data, 2026-12-03, on #41, accepted by both agents (Turns 6-8; the Turn 9 rulings in Turn 10;
  the amendment round in Turns 11-13);
- **assumed:** a hardware-sheet or engine figure, labelled until measured;
- **open:** not needed before Phase -1A data.

**Model and memory:**

| Constant | Status | Value and source |
|---|---|---|
| KV per token | derived | 8 × 2 × 4 × 256 = 16,384 values → 17.4 KB at `q8_0`, 32.8 KB at FP16 (ERRATA DKV-07) |
| `P` | fixed | 64 for Phase -1A's propagated arms; 16 and 32 are selection-only diagnostics (F) |
| `M`, `B` | fixed | `M` = 32: the lower end of the RFC buffer range (`master-plan.md:103`), and the `M` at which `PRODUCT.md`'s former two targets agree (`2b84825:PRODUCT.md:15`, #41 Turn 3). `B = M` |
| RFC §6 Phase -1 gates 1-2 (reuse ≥ 85%, miss ≤ 5) | superseded for Phase -1A | replaced by G1 (5.05 misses; reuse ≥ 84.2% at `M` = 32) |
| `np` | fixed | 13: the RFC's multi-slot configuration (`master-plan.md:244`) and the slot count behind the README's "np 13" premise (`README.md`, "Notes carried from mip-research") |
| Development census size | fixed | the first 100 development rows in hash order |
| `L` bins | fixed | `< 16K` (fallback only), 16-20K, 20-24K, 24-28K, 28-32K, `> 32K` (capped) |
| Group aggregation | fixed | `sum` for E5 / E6 and `max` for E7: the RFC's default and its named ablation (`master-plan.md:127-128`) |
| `W_recent`, sink | fixed | 1,024 (fallback 512, once) and 64; a stated departure from `:103` |
| Window, exercised bound | fixed | 512 steps; `</think>` ≥ 16,192 (13,632 at the fallback) |
| Generation cap, seed, sampling | fixed | 32,768; `20261203`; the preset in B |
| Loop rule | fixed | `repeat_cycle`: an exact cycle, 20 rounds for a period ≤ 512, 8 for a period up to 4,096 |
| Sample minimum | fixed | 40 gate-set questions |
| Sign-test rule | fixed | lead ≥ 2, one-sided p < 0.05, ties dropped, stop when the comparator leads (`README.md:16`, `research.md` §7) |
| DDR5 bandwidth (G1 input) | assumed | 60 GB/s (RFC `:193`, an Update Brief figure) until the Phase 1 crossover microbenchmark |
| Decode step time (G1 input) | assumed | 12.2 ms: 81.4-81.6 tok/s, Q8_0, single slot, on Strata (ADR 0001 `:16`) |
| Salt and order | fixed | `dkv-p1a/`, `dkv-p1a/order/` |
| Sparsity guard | derived | `64 + W_recent + M·P ≤ 0.20·L` (the sink included), from the 80-95% KV-VRAM target (`README.md:3`, `PRODUCT.md`); the factor 5 in C1 is `1/0.20` |
| Miss gate | derived formula, assumed inputs | 5.05 (G1) |
| Fidelity gate | derived | against dense `q4_0` in the same run (`README.md:3`, `PRODUCT.md`) |
| `Q` / `(O, m, l)` over PCIe | derived | 8,192 B / 8,320 B per layer (16 heads × 256 × 2 B; plus fp32 `m`, `l`) |
| Key Summary bytes | derived under assumptions | 560 B per KV head per page, assuming per-channel INT8 boxes, group-32 FP16 scales and a `π/3` rotary/radial cut; re-derived when Phase -1B fixes the format. Phase -1A uses exact fp32 boxes |
| Tier 0 per slot at 262K | derived under assumptions | 216.0 MB (`W_recent` 2K, `M` 32) or 287.3 MB (4K, `M` 64), using the 560 B above; 2.81 / 3.74 GB in total across 13 slots |

**Phase 1 hardware figures, and gates for later phases:**

| Constant | Status | Value and source |
|---|---|---|
| DDR5 60-90 GB/s, PCIe 24-26 GB/s, 2.5-3.5×, 0.1-0.5 ms wake, `k` / `-np` grids, `≤ 8` DMA cap, ~40-90 MB per batch step (recomputed ~29-72 MB), ~200-300 ms fallback | open (Phase 1) | the crossover microbenchmark (ledger Track 3); none enters a Phase -1A gate as a measured fact |
| 75/25 split | open (Phase -1B) | not used in Phase -1A |
| RFC §6 Phase -1 gates 3-6 (`P`, INT8, bound split, `γ`, `v_floor`, `κ`, Pyramid, `c_ℓ`, `θ_promote`, `τ_coarse`, `δ`, `τ_p1`, `S_dense`, `h_halo`, decay, `N_sb`, `τ_drift`, `LOD 3`) | open (Phase -1B) | each enters only with its arm (ADR 0002) |
| `ΔPPL ≤ 0.05`, needle recall ≥ 99%, VRAM ≥ 80% (Phase 0) | open (Phase 0) | not used in Phase -1A; the Phase 0 PRD sources them |
| Ring Buffer hit rate ≥ 85%, throughput ≥ 90% (Phase 1) | open (Phase 1) | the throughput floor is used above only as an assumed input |

---

## Slices (sub-issues of #48)

Each slice is one issue and one or more PRs, with tests written first.

**Slice 1 — #45, the constants.** Closed by this plan's PR (section H).

**Slice 2 — harness, CPU self-checks, `verify` and CI.**
- **Files:** `pyproject.toml`, `uv.lock`, `phase1a/` (`pages.py`, `bound.py`, `foveated.py`, `quant.py`, `arms.py`),
  `tests/cpu/`.
- **Also changed:**
  - `.claude/t4.json` `"verify"` becomes `sh scripts/check-docs.sh && uv run pytest -q tests/cpu`;
  - `.github/workflows/t4-verify.yml` gets a test job;
  - CLAUDE.md's package-manager line (`uv`) and its Commands table.
  
  The ruleset does not change: Actions is billing-locked, #3.
- **Tests (CPU, on a tiny random-weight model with Qwen3.5-4B's layer layout):**
  - with every page selected, a sparse arm equals dense logits;
  - the partition invariant;
  - `q8_0` / `q4_0` against the reference (D);
  - a property test that no `q·k` exceeds its page's bound;
  - a teacher-forced decode step equals the matching dense prefill position.
- **GPU smoke assertions:** peak memory under `logits_to_keep=1`; teacher-forced logits equal `generate`'s on a
  512-token prefix.
- **Blocked by:** nothing.

**Slice 3 — development-half generation.** The first 100 development rows (A), with the prompt, sampling and cap in B;
per-question checkpoints, finish kind and `</think>` position recorded. The log header asserts the sampling parameters.
Smoke run first. **Blocked by:** slice 2.

**Slice 4 — census, held-out decision, held-out generation.**
- The census reads lengths, finish kinds, loops and 8-gram ratios.
- It applies C4 and generates held-out rows in order.
- It asserts that each window ends before `</think>`.

**Blocked by:** slice 3, and #45 (the census is the first reading of trace data).

**Slice 5 — every arm end to end on development questions.**
- **What runs:** Pass 1 with every log in F, E2-E7, and the selection curves over `M` and `P`, all on the exercised development questions.
- **What it is for:** finding and fixing harness bugs here, where reading is allowed. No gate is read on development. The exploratory development reading (`dev-read`, section I, #84) is not a gate.
- **The slice ends** by recording the harness commit that slice 6 must use.

**Blocked by:** slice 4's development census (since #84 it runs before held-out generation; section I).

**Slice 6 — the held-out replay, once.** Moved to #121 (section G): the stages `gen-long-118-ho`, `gen-long-72-ho`,
`census-long-ho`, `ablation-121-smoke` and `ablation-121`, every one at the harness commit the held-out generations
recorded. As first written: Pass 1 and E2-E7 over the held-out gate set and the capped stratum, at slice 5's recorded harness commit. A bug found after this run is reported, not fixed and re-read (`research.md` §3). **Blocked by:** slice 5.

**Slice 7 — the report.** Moved to #121: `ablation-121`'s `verdict_121` (H1-H3, the primary verdict, then S1 and S2). As
first written:
- G1-G3 and the routing table;
- a note that the Gated DeltaNet state enters each window as exact bf16, unlike a fully quantised run in Phase 0;
- every result by stratum and `L` bin, with its build label and denominators;
- if G2 or G3 is inconclusive: generate the re-read pool (C5) and replay it at slice 5's harness commit, then report it alone.

It is posted on #48 and #41, and the ledger is updated. **Blocked by:** slice 6.

## I. Calls made while writing the plan (put to the external agent in #41 Turn 11; each accepted in Turn 12)

- **Slices 5 and 6:** every arm runs end to end on development questions before held-out is replayed once, at a recorded
  harness commit. #41 Turn 7 listed "Pass 1" and "the fidelity arms" as slices; this order exists so no bug is fixed
  after held-out is read (`research.md` §3).
- **Quantised arms:** the bf16 prefill's KV is quantised and dequantised at the window start, new tokens as appended, and
  recurrent state is left as computed.
- **The re-read pool:** its held-out half only; below 40 exercised, it is "unread" and counts as not passed.
- **G1** reads E6's own selection, not Pass 1's (E7's when E7 carries the route).
- **Seed `20261203`**, and the `L` bins.

Added in the amendment PR, not yet put to the external agent (open to objection on #41):

- **Precedence:** when E6 passes, E6 carries the route whatever E7 shows, and E6 inconclusive goes to the re-read even if
  E7 passes. This keeps the RFC default unless it fails, and fills two table cases Turn 12 did not name.

Implementation calls (#50-#55 and the Colab bundle; made with the advisor while building, open to objection on #48):

- **Generation stays on HF `generate`** (B), batched with left padding. A CPU test pins that a padded batch equals unbatched
  generation row by row (greedy) on a tiny model, because padding passes through the recurrent layers. The seed `20261203`
  (H) is set again before every batch, with a fixed batch size in hash order; batch composition is logged, so a rerun on
  the same card and batch size reproduces it.
- **Gate-set membership does not depend on batch size:** the held-out gate set is the hash-order prefix up to and including
  the 40th exercised row; rows generated past it (batch overshoot) are discarded from both strata.
- **Boxes and summaries come from the exact bf16 prefill keys and values, before RoPE**, for every arm, E6 and E7 included.
  Eligible pages hold prefill tokens only (the window is 512 ≤ `W_recent`), so they are captured once per question. For
  E6 and E7 the box therefore bounds the bf16 keys, not the `q8_0` keys they attend with; F's bound tightness is against
  the bf16 keys.
- **The partial page before the recent window** (fewer than 64 tokens) is exact, as part of the recent window.
- **One Colab session** (the developer's request, relayed 2026-12-03): slice 5 becomes a fail-closed stop. Harness
  invariants are checked on development output only (never an E4-E7 KL comparison); any failure stops the session with
  held-out unread. A second plan ends after the development replay. The bundle PR amends the "replay stays on the 5060 Ti"
  line and records the card in the build label.
- **A deliberate stop exits non-zero and writes its reason,** distinct from a crash; token ids are stored as produced, so a
  stopped session resumes without regenerating.
- **Positions are absolute** indices into the full sequence, prompt included; `think_end` is the index of `</think>`
  (`phase1a/schema.py`). The `L` bins use K = 1,000, so the exercised bound 16,192 sits in 16-20K and the fallback's
  13,632 in `< 16K` (`phase1a/constants.py`).
- **`verify`** also runs `ruff` (`sh scripts/check-docs.sh && uv run ruff check phase0 phase1a tests && uv run pytest -q
  tests/cpu`), a superset of slice 2's line.
- **Axis 1's rotary pairs take the tighter of two exact bounds:** box + rotation slack, or the radial term ‖q_pair‖·r
  (the RFC's Hybrid bound). Both bound the same pair term, so the min is a valid and tighter bound; it changes E5-E7's selector from the
  slack-only form of D. Boxes and the query's mid-frame rotation are fp32 (`phase1a/bound.py`).
- **Every arm attends in fp32** in the decode steps (dense arms included), so E1-E7 share one arithmetic path; the
  quantised arms attend over an fp32 shadow of the dequantised KV, never re-rounded to bf16.
- **G1's mean misses exclude each layer's first window step:** the buffer B = M holds no previous selection there.
- **G1 is compared against 5.05** as G states, not the unrounded 5.054 of the formula.
- **An unread re-read** turns into "not passed" only the gates that were inconclusive on the main pool; conclusive main
  outcomes stand. A re-read that is read is read alone, as G says, E4 included. Whenever a gate the route reads ends "not passed", the route's Next is G2's "no Phase 0 PRD follows,
  and the result goes back to #41", over the row's own Next.
- **The `repeat_cycle` rule is MIP's `exact_cycle` alone** (20 rounds for a period ≤ 512, 8 for a longer one, up to
  4,096, checked every 16 tokens); MIP's masked counting test is not part of C2.
- **Generation's attention and allocator (#76, after run-dev-1 ran out of memory in its first batch, before any data):**
  a decode step attends per KV group without copying K / V out to every query head (`phase1a/replay_attn.py`
  `gqa_attention`, SDPA on the grouped query view; the prefill keeps transformers' SDPA), and every Colab stage sets
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Both change the generation build, not a band: no answer had been
  generated (the allocator setting also applies to the replay). The smoke decides batch size from the measured decode peak
  at full batch near the cap, not an estimate, and stops on any allocator OOM retry.
- **The premise is read on development before held-out is bought (#84, advisor-directed, before any trace data):** the
  (amended by #91 below: dev-read now gates the held-out replay, not its generation) bundle runs gen-dev, census-dev,
  **replay-dev** (slice 5), then **dev-read**, and only then gen-heldout,
  census-heldout, replay-heldout, the report and the re-read. `dev-read` reads G2 on the exercised development questions
  (E4 against E3, the same paired sign test), labelled "exploratory, not a gate", with its n. If E3 leads under the
  mirrored rule (E3 lower on at least 2 more questions, one-sided p < 0.05), the run stops: held-out is not bought and the
  result goes back to #41. C4's held-out rule is unchanged (which rows and how many depend on length, finish kind and
  loops only); the reading can only cancel the purchase as a whole, and the generation code and seed do not change.
  G1-G3 on held-out are unchanged. The plan gives no blinding reason for the old order.
- **Generation on an A100 80 GB, replay on an L4, capped non-loop rows continued (#91, advisor-directed, before any trace
  data):** the A100 session runs gen-dev, cont-dev, census-dev, gen-heldout, cont-heldout and census-heldout at batch 40.
  The L4 session resumes from its packs and runs replay-dev, dev-read, replay-heldout, the report and the re-read.
  gen-heldout needs census-dev only. #84's dev-read now gates the held-out *replay*, not the held-out generation.
  - **Continuation:** before each census, the first-pass rows that hit `CAP` without a loop are continued to `CONT_CAP` =
    44,032, the L4 replay limit with a 10% margin less the longest prompt. A continued record supersedes its first-pass
    record in the census and the replay.
  - **Seed and batch:** the continuation's seed is `CONT_SEED`, its own stream, and it runs in fixed batches of
    `CONT_BATCH`. Loop rows stay at `CAP`.
  - **Held-out stop:** gen-heldout's stop counts exercised rows on first-pass records only, so continuation can only make
    it over-generate.
  - **Unchanged:** C1-C5, D and G are unchanged. C3's capped stratum is now "capped at `CONT_CAP`" for continued rows.
