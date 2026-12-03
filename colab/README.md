# Phase -1A on Colab

The bundle runs every Phase -1A measurement (slices 3-7 of the [plan](../docs/superpowers/plans/2026-12-03-phase-1a-trace-replay.md))
on one Colab card, through mip-research's driver (`scripts/colab/session_driver.py`, which drives `vm_stages.py` on the VM).
The pre-run report (`research.md` §5) is [phase-1a-pre-run-report.md](../docs/reports/phase-1a-pre-run-report.md).

## Launch

```sh
# 1. stage the harness at HEAD, flat, with MANIFEST.json (refuses uncommitted changes under phase1a/ or colab/)
uv run python colab/bundle.py pack --out C:/Strata-exp/dkv-p1a/bundle
# 2. the session (plan-dev.json stops after the development replay)
python D:/Github/mip-research/scripts/colab/session_driver.py colab/plan.json
# 3. a session that stopped or was cut: the next one uploads the pulled packs and resumes from them
uv run python colab/bundle.py resume-plan --plan colab/plan.json --pulled C:/Strata-exp/dkv-p1a/run-1 \
  --local C:/Strata-exp/dkv-p1a/run-2 --write C:/Strata-exp/dkv-p1a/plan-run-2.json
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-run-2.json
```

The run records the commit in `MANIFEST.json`. The upload is that commit's blobs. Slice 6 refuses any commit other than the
one slice 5 recorded, so a resumed session must be packed at the same commit.

## Stages

A stage runs only when the stage before it wrote its `.ok`. A deliberate stop exits 3 and writes `$OUT/<stage>/STOP`.

| Stage | What it does |
|---|---|
| preflight | Checks the card against the plan's `CARD`, the disk and CUDA. Unpacks the harness and checks it against the manifest (MATCH / MISMATCH / MISSING, a mismatch is fatal). |
| setup | Restores any resume packs. Installs `transformers` at `constants.TRANSFORMERS` and `datasets` without touching the VM's torch, and tries `flash-linear-attention` and `causal-conv1d`. Downloads the pinned snapshot into `HF_HOME`, outside `$OUT`, with shas. Then the assertions: split counts, a clean load, the `</think>` id, and a generate through the installed kernels. A broken kernel is removed and the assertions run again. |
| smoke | Every path, on real questions. One batch of development rows at `SMOKE_CAP` 4,096, timed per step. Then the census logic, the replay CLI over all 7 arms on two windows that select, and a synthetic capped trace at the largest T (prompt + 32,768): prefill peak under `logits_to_keep=1`, the batch at full length, all 7 arms. Then teacher-forced E1 against batched greedy `generate` on 512 steps, and the report and re-read gate on fake summaries. Writes `timing.txt`. |
| budget | Projects every remaining stage from `timing.txt`. `FIT=all`: all of it must fit the session. `FIT=stage`: the next stage's first unit must fit. |
| gen-dev | The first 100 development rows, through the same load and `generate_rows` path the smoke ran (`colab/preflight.py gen`). |
| census-dev | C4: keep 1,024, fall back to 512, or stop. |
| gen-heldout | Held-out rows in hash order until 40 are exercised, or the half ends (`colab/preflight.py gen --until`). |
| census-heldout | The gate set. Below 40 exercised, stop. |
| replay-dev | Slice 5: every arm on the exercised development questions, plus 2 capped development rows, fail-closed. Records the commit. **plan-dev.json ends here.** |
| replay-heldout | Slice 6: the gate set and the capped stratum, once, at slice 5's commit. |
| report | Slice 7: G1-G3 and the route. |
| reread | Runs only when the report routes to row 6. The AIME held-out half until 40 exercised, its census, replay and report, read alone. |

Each long stage checks its own projection at its start. Generation resumes batch by batch and the replay question by
question, so a stage cut at the session's end loses at most one batch or one question.

## Budget

**Card: L4.** The cost rule picks it.
- **L4 rate:** 2.73 CU/h, the `colab usage` rate in DKV's own P1 and P2 driver logs (2026-12-03).
- **A100-40GB rate:** 8.16 CU/h, measured in mip-research on 2026-11-26 on another build.
- **The break-even:** the A100 is cheaper only if its batched throughput here is more than 8.16 / 2.73 = 3.0 times the
  L4's. That is not measured.
- **Plan settings:** `max_minutes` 700 (a notebook runs at most 12 hours), `max_cu` 31.9 = 2.73 × 700 / 60, batch size 8.

**Batch size 8** is derived, not measured. The cache is 32,768 B per token (8 full-attention layers × K, V × 4 KV heads ×
256 × 2 B), so about 1.1 GB per row at prompt + 32,768. With about 9 GB of weights, 8 rows plus one layer's copy during
`DynamicCache`'s concatenation come to about 19 GB, under 0.9 × 22.5 GB. The smoke checks this with the measured weights
and cache. Resume refuses a different batch size, so it is fixed per plan.

The smoke measures the real numbers, and the budget and each stage's gate use them. Everything below is **unmeasured**:

- **Step time:** a = 30 ms per decode step, #41 Turn 6's unmeasured figure, taken here for a batch of 8. The growth per step
  of context, b = 8 rows × 32,768 B / 300 GB/s (the L4's spec-sheet bandwidth, assumed) = 0.87 µs.
- **Replay:** 60 ms per arm step, twice the forward step for the arm's work in 8 layers. Assumed.
- **Rates:** the development exercised rate r and the capped share are read from the development census. r = 0.30 and a
  capped share of 0.30 below are placeholders, not estimates. The C4 floor is r = 40 / 332 = 0.12.

| Stage | Arithmetic | Minutes |
|---|---|---|
| a batch to the cap | 0.030 × 32,768 + 0.87e-6 × 32,768 × 32,767 / 2 = 983 + 469 s | 24.2 |
| gen-dev, padded batches | ⌈100 / 8⌉ = 13 batches × 24.2 | 315 |
| gen-dev, the brief's mean-length form | 100 rows × mean length × 30 ms ÷ 8; at the cap (mean 32,768): 100 × 32,768 × 0.030 / 8 s | 205 |
| gen-heldout, r = 0.30 | ⌈40 / 0.30⌉ = 134 rows, 17 batches × 24.2 | 411 |
| gen-heldout, r = 0.12 (floor) | 332 rows, 42 batches × 24.2 | 1,016 |
| replay, one question | 512 steps × 7 arms × 0.060 s = 215 s | 3.6 |
| replay-dev, r = 0.30 | 100 × 0.30 + 2 = 32 questions × 215 s | 115 |
| replay-heldout, r = 0.30 | 40 + 0.30 × 134 = 81 questions × 215 s | 290 |
| preflight, setup, smoke, budget, censuses, report | 2 + 25 + 30 + 1 + 4 + 3 | 65 |
| **the run at r = 0.30, no re-read** | 65 + 315 + 411 + 115 + 290 | **1,196 (19.9 h); × 2.73 / 60 = 54 CU** |
| the run at r = 0.12, no re-read | 65 + 315 + 1,016 + (14 × 3.6 = 50) + (140 × 3.6 = 502) | 1,948 (32.5 h), 89 CU |
| the re-read, if read (r = 0.30 stands in for AIME) | 411 + 290 | +701 (11.7 h), +32 CU |

**The whole run does not fit one 12-hour L4 session at these figures.** It needs about 20 hours. Whether an A100 fits
one session is unknown: it would need to be about 2× faster per step at twice the batch, and nothing on the A100 is
measured for this build. So the developer's request for one session and the cost rule pull apart, and **the choice
between several L4 sessions and one A100 session is the maintainer's**:
- **`plan.json` as committed:** L4, `FIT=stage`, and the run continues across sessions. That is about three sessions,
  with about 60 minutes of setup and smoke each: about 1,316 minutes and 60 CU at r = 0.30.
- **`FIT=all`:** the single-session switch. The budget stage stops unless everything left fits.
  **Before census-dev it cannot pass.** Until the development census exists, the projection uses the ceilings: all 332
  held-out rows, and every development and held-out row replayed at the largest T. So `FIT=all` is useful only on a
  resumed session, after census-dev.
- **`plan-dev.json` (through slice 5):** also about 15 hours at r = 0.30. It is the first session's natural stopping point,
  not a session that fits.

Check the unit balance before launch (`research.md` §4).
