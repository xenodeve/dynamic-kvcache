# Phase -1A on Colab

The bundle runs every Phase -1A measurement (slices 3-7 of the [plan](../docs/superpowers/plans/2026-12-03-phase-1a-trace-replay.md))
on Colab, through mip-research's driver (`scripts/colab/session_driver.py`, which drives `vm_stages.py` on the VM).
The pre-run report (`research.md` §5) is [phase-1a-pre-run-report.md](../docs/reports/phase-1a-pre-run-report.md).

**Two cards (#91).** Generation runs on an A100 80 GB at batch 40, both halves in one session (`plan-a100.json`). Each
half's capped non-loop rows are continued to `CONT_CAP` 44,032 with their own seed (`CONT_SEED`) before its census. The
replay, the development reading, the report and the re-read run on an L4 (`plan-l4.json`), resumed from the A100's packs.
Records keep their generation card. The old single-L4 plans (`plan.json`, `plan-dev.json`) are removed. An L4 smoke
alone (`plan-l4-smoke.json`) runs before any A100 time is spent.

## Launch

In this order: the L4 smoke, then the A100 plan, then the L4 plan.

```sh
# 1. stage the harness at HEAD, flat, with MANIFEST.json (refuses uncommitted changes under phase1a/ or colab/)
uv run python colab/bundle.py pack --out C:/Strata-exp/dkv-p1a/bundle
# 2. the L4 smoke alone (preflight, setup, smoke). Its long-trace replay at T 45,327 passes only when all three hold
#    (the CONT_CAP derivation extrapolated allocated memory from two points, #91):
#      peak_gb (allocated, smoke/replay-long.log)             <= 19.83 GiB  (0.9 x 22.03)
#      reserved_gb (reserved, the same line)                  <= 21.0 GiB   (>= 1 GiB under torch's 22.03: context, growth)
#      nvidia-smi peak over that replay (smoke/long-vram.txt) <= 22,528 MiB (the card shows 23,034)
#    The smoke checks this itself on CARD=L4 (`bundle.py long-peak`): any one over, or a value missing, writes
#    smoke/STOP with the three values and exits 3, so the session ends red. Then nothing is bought on the A100, and
#    CONT_CAP is re-derived from this third measured point
#    (with generation's ~1.6 GiB reserved-over-allocated gap the reserved rule binds first, at CONT_CAP 41,984)
python D:/Github/mip-research/scripts/colab/session_driver.py colab/plan-l4-smoke.json
# 3. only then the A100 session: preflight, setup, smoke, budget, then gen / cont / census for both halves. The 80 GB card needs
#    `--high-mem`, which the driver does not pass: run it through the colab80 stand-in (docs/agents/colab.md §2.x), with
#    USERPROFILE set to the account's folder. Preflight also refuses a card under MIN_MIB 70,000 MiB
python D:/Github/mip-research/scripts/colab/session_driver.py colab/plan-a100.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
# 4. then the L4 session, resumed from the A100 pulls: its setup restores the gen, cont and census packs
uv run python colab/bundle.py resume-plan --plan colab/plan-l4.json \
  --pulled C:/Strata-exp/dkv-p1a/run-a100-1 \
  --local C:/Strata-exp/dkv-p1a/run-l4-1 --write C:/Strata-exp/dkv-p1a/plan-run-l4-1.json
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-run-l4-1.json
# 5. a session that stopped or was cut: the next one on the same card uploads every earlier pull and resumes. --pulled
#    takes every earlier session's pull folder, oldest first (the A100's included); per stage the newest final pack wins,
#    else the newest partial one
uv run python colab/bundle.py resume-plan --plan colab/plan-l4.json \
  --pulled C:/Strata-exp/dkv-p1a/run-a100-1 C:/Strata-exp/dkv-p1a/run-l4-1 \
  --local C:/Strata-exp/dkv-p1a/run-l4-2 --write C:/Strata-exp/dkv-p1a/plan-run-l4-2.json
```

The run records the commit in `MANIFEST.json`. The upload is that commit's blobs. Slice 6 (replay-heldout) and the re-read
refuse any commit other than the one slice 5 (replay-dev) recorded, so every L4 session must be packed at the same commit.

**Across the two cards.**
- The census rows name the token file they read (`tok`, a path under `/content/dkv-out`, the same in every session). The
  replay loads exactly that file, a continued row's `.c44032.npy` included.
- The budget counts only the stages of the session's own plan (`/content/plan.json`), and a stage whose `.ok` exists
  counts 0 minutes. An L4 session therefore does not project the A100's generation.
- The DeltaNet kernel line is compared only between sessions on the same card. Each GPU stage records it the first time it
  runs, as `<stage>/kernels-<CARD>.txt`, and setup compares the session's line with every earlier record for its card.

**Restart after a fail-closed slice 5.** When replay-dev stops on a harness invariant (exit 3, `replay-dev/STOP` and
`replay-dev/replay/STOP` name the question and the invariant), held-out is still unread. The steps:
1. Fix the harness and commit.
2. Pack at the new commit.
3. Rerun slice 5 from scratch, in either of two ways. Leave `replay-dev`'s pack out of the resume plan (delete its line
   from the `uploads`). Or set `"FRESH_REPLAY": "1"` in replay-dev's `env`: the stage then removes `replay/`, `COMMIT`
   and `STOP` before it starts.

Every summary of that slice 5 is then made at the new commit, which slice 6 must use.

**The smoke is the research.md §4 smoke run, automated in each session.** It runs first, on BATCH real development rows.
It stops the session (exit 1, or 3 for a vacuous census) at the first path that fails. The operator reads, in the pulled
`smoke.tar.gz`:
- `smoke/timing.txt`: the measured step time, and the replay seconds at the short and the largest T;
- `smoke/cont.log`: the continuation's batches and their peak memory;
- `smoke/long.log`: the prefill peak at the largest T, the cache per row, and whether the first pass's batch fits;
- `smoke/tf.log`: the teacher-forcing agreement;
- `smoke/replay*.log`: each question's line, with its peak memory and its invariants;
- `budget/budget.log`: the projection.

## Stages

A stage runs only when the stages it needs wrote their `.ok` (this session's, or restored). A deliberate stop exits 3 and
writes `$OUT/<stage>/STOP`.

| Stage | Plan | Needs | What it does |
|---|---|---|---|
| preflight | both | | Checks the card against the plan's `CARD`, and its `memory.total` against the plan's `MIN_MIB` when set (an A100 40 GB passes `card-match A100`). Checks the disk and CUDA. Unpacks the harness and checks it against the manifest (MATCH / MISMATCH / MISSING, a mismatch is fatal). |
| setup | both | preflight | Restores any resume packs. Installs `transformers` at `constants.TRANSFORMERS` and `datasets` without touching the VM's torch, and tries `flash-linear-attention` with `fla-core`. It does not build `causal-conv1d` (#78), so the DeltaNet fast path is off: the torch fallback, fixed for the run. The kernel line must match every earlier session's on the same card. Downloads the pinned snapshot into `HF_HOME`, outside `$OUT`, with shas. Then the assertions: split counts, a clean load, the `</think>` id, and a generate through the installed kernels. A broken kernel is removed and the assertions run again. |
| smoke | both | setup | Every path, on real questions. One batch of BATCH development rows at `SMOKE_CAP` 4,096, timed per step. Their capped non-loop rows continued to `SMOKE_CAP` + 64 with the cont stages' own command (`$PF gen --model <snapshot>`, the checked load; `--src`, `CONT_BATCH`, `--card-gib`). The census logic on the merged records at that short cap (`--cont-cap`), which must hold a continued row. The replay CLI over all 7 arms on two windows that select. A synthetic capped trace at the longest development prompt + `CONT_CAP` = 1,295 + 44,032 = T 45,327 (the run's largest T is 45,359, an AIME held-out prompt of 1,327 in the re-read): prefill peak under `logits_to_keep=1` at that T, the first pass's batch decoded at its full length (prompt + `CAP`), all 7 arms at T 45,327. Then teacher-forced E1 against batched greedy `generate` on 512 steps. Tolerance: top-1 must agree at every step where `generate`'s own top-1 / top-2 logit gap is over 1.0, and at least half the steps must have such a gap (a plan call: bf16 kernels differ between the two paths; a wrong position, a leaked pad or a wrong cache moves top-1 on most steps). Then the report and re-read gate on fake summaries. Writes `timing.txt`. |
| budget | both | smoke | Projects the plan's remaining stages from `timing.txt`. `FIT=all`: all of it must fit the session. `FIT=stage`: one unit (a batch, or one question at its largest T) of the next unfinished stage must fit. |
| gen-dev | A100 | budget | The first 100 development rows: `python -m phase1a.generate`'s `main`, run through `colab/preflight.py gen` (the smoke's path, with a clean load and a step timer). |
| cont-dev | A100 | gen-dev | #91: the capped non-loop rows of gen-dev continued to `CONT_CAP` 44,032 with `CONT_SEED`, `CONT_BATCH` rows at a time, into its own folder (`--src $OUT/gen-dev`). Loop rows stay at 32,768. No such row is a pass. |
| census-dev | A100 | cont-dev | C4 on the merged records (each continued record in place of its first-pass one): keep 1,024, fall back to 512, or stop. |
| gen-heldout | A100 | census-dev | Held-out rows in hash order until 40 are exercised, or the half ends (generate's `--until-exercised 40 --census-dev`). It no longer waits for dev-read (#91 reverses that part of #84). |
| cont-heldout | A100 | gen-heldout | As cont-dev, for held-out. |
| census-heldout | A100 | cont-heldout | The gate set, on the merged records. Below 40 exercised, stop. |
| replay-dev | L4 | census-dev | Slice 5: every arm on the exercised development questions, plus 2 capped development rows, fail-closed. Records the commit. |
| dev-read | L4 | replay-dev | #84: G2's sign test on the exercised development questions, E4 against E3, labelled "exploratory, not a gate", with its n. Mirrored rule: when E3 is lower on at least 2 more questions than E4 with one-sided p < 0.05, it writes `STOP` and exits 3. Held-out is then not replayed, and the result goes back to #41. Otherwise (E4 leads, or no lead either way) the run continues. No exercised development question: it continues, and says so. CPU only. |
| replay-heldout | L4 | census-heldout, replay-dev, dev-read | Slice 6: the gate set and the capped stratum, once, at slice 5's commit. |
| report | L4 | replay-heldout | Slice 7: G1-G3 and the route. The exploratory development reading is carried beside them; it changes no gate and not the route. |
| reread | L4 | report | Runs only when the report routes to row 6. The AIME held-out half until 40 exercised, at the L4's batch 8; its capped non-loop rows continued to `CONT_CAP` at the L4's `CONT_BATCH` 3; its census, replay and report, read alone. Below 40 the census decides `unread`: no replay, and the report is written from that census, as not passed. |

Each long stage checks its own projection at its start. Generation and continuation resume batch by batch and the replay
question by question, so a stage cut at the session's end loses at most one batch or one question.

## Budget

**Every figure below is derived, not measured in a full run.** The smoke of each session measures the step and replay
times, and the budget stage and each stage's gate use those. Each long stage's `budget_min` is its projection × 1.25,
rounded up. setup 60 and smoke 120 are headroom, as before. The inputs:

- **A100 80 GB step:** 125.4 ms per decode step at batch 40 and T 34K (#91's A100 probe: 53.98 GiB allocated, 59.45 GiB
  reserved). It is taken as flat over the whole cap (b = 0); since the step grows with T, this over-projects the early
  steps. The continuation's batch of 16 is costed at the same step time, so it is also an over-projection, and its
  prefill of about 33K tokens per row is not counted.
- **L4 step:** 65.9 ms + 3.376 µs × T per step at batch 8, with T taken as the step index (the prompt, at most 1,327
  tokens, adds at most 4.5 ms).
- **Replay (L4):** about 330 s per question at T 4K and 360 s at T 34K, linear in T: 371 s at T 45,359.
- **The largest T, two numbers.** The smoke's long trace measures T 45,327: the longest olympiadbench development prompt,
  1,295, plus `CONT_CAP` 44,032. The largest T in the run is 45,359: the longest AIME held-out prompt, 1,327, plus
  44,032, reached only in the re-read. The smoke does not measure those last 32 tokens.
- **The L4's `CONT_BATCH` 3.** At 4, the derived peak (`generate.cont_batch_fits`) is 21.01 of the card's 22.49 GiB, with
  the Gated DeltaNet state and allocator slack not counted: 4 sits at the limit, so the plans use 3.
- **Rates from 16 rows (L4 batches 1-2, #91):** 6 of 16 exercised (r = 0.375); 4 of 16 capped (3 loops, 1 genuine). The
  continuation counts use 4 / 16, loops included, as a ceiling on the capped non-loop share. The capped stratum replayed
  after the continuation uses the genuine 1 / 16. Both come from 16 rows.
- **Card rates:** the L4 at 2.73 CU/h (DKV's P1 and P2 driver logs). The A100 80 GB at **13.1 CU/h**, measured: in
  run-a801a's driver log (account a) the usage rate read 2.73 with only the L4 running, then 15.83 CU/h once the 80 GB VM
  opened beside it, so 15.83 − 2.73 = 13.1. (The 40 GB card's 9.6 CU/h, docs/agents/colab.md §2.x, is not this card's.)
- **The census reports the continuation:** each census log has a line `continuation: K rows continued to 44032; M still
  at 44032 (finish 'length', no loop); J looped during the continuation; L first-pass loop rows left at CAP`. A row that
  loops during the continuation is counted in J only; L counts loop rows from the first pass, which were never continued.

**plan-a100.json** (BATCH 40, CONT_BATCH 16, MIN_MIB 70,000):

| Stage | Arithmetic | Projected min | `budget_min` |
|---|---|---|---|
| a batch to the cap | 32,768 × 0.1254 s = 4,109 s | 68.5 | |
| a continuation batch | (44,032 − 32,768) × 0.1254 s = 1,412.5 s | 23.5 | |
| gen-dev | ⌈100 / 40⌉ = 3 batches × 68.5 | 205.5 | 257 |
| cont-dev | 100 × 4 / 16 = 25 rows, ⌈25 / 16⌉ = 2 batches × 23.5 | 47.1 | 59 |
| gen-heldout | ⌈40 / 0.375⌉ = 107 rows, ⌈107 / 40⌉ = 3 batches × 68.5 | 205.5 | 257 |
| cont-heldout | ⌈107 × 4 / 16⌉ = 27 rows, 2 batches × 23.5 | 47.1 | 59 |
| census-dev, census-heldout | CPU | 2 each | 5 each |
| preflight, setup, smoke, budget | as before; the A100 smoke's gen is one batch of 40 to 4,096 (≤ 8.6 min) | 2 + 25 + 30 + 1 | 5, 60, 120, 3 |
| **the session** | 58 + 205.5 + 47.1 + 2 + 205.5 + 47.1 + 2 | **567 (9.5 h)**; × 13.1 / 60 = 124 CU | |

The cont rows above are a ceiling (4 / 16, loops included). At the genuine 1 / 16 each half has about 7 capped non-loop
rows, one batch of 23.5 min: cont-dev and cont-heldout 23.5 each, the session about 520 min, 114 CU.

`max_cu` 135 (accounts b and d hold about 179 and 181) at 13.1 CU/h is 135 / 13.1 × 60 = **618 min, the ceiling that
binds**; `max_minutes` is set to the same 618 (the driver takes the lower of the two). The expected 567 min fits under it
with 51 min to spare. The stages' `budget_min` sum to 830: they are per-stage cuts (each long stage × 1.25), not a
session total, and FIT=stage carries a cut stage into the next session. At the floor r = 0.12, gen-heldout is 332 rows,
9 batches, 617 min: the session does not hold both halves, and FIT=stage carries gen-heldout into a second A100
session.

**plan-l4.json** (BATCH 8, CONT_BATCH 3):

| Stage | Arithmetic | Projected min | `budget_min` |
|---|---|---|---|
| replay-dev | 100 × 0.375 = 38 gate × 360 s + 2 capped × 371 s = 14,422 s | 240.4 | 301 |
| replay-heldout | 40 gate × 360 s + ⌈107 / 16⌉ = 7 capped × 371 s = 16,997 s | 283.3 | 355 |
| dev-read, report | CPU | 3 each | 5 each |
| reread (only if the report routes there) | 107 AIME rows, ⌈107 / 8⌉ = 14 batches × (0.0659 × 32,768 + 3.376e-6 × 32,768 × 32,767 / 2 = 3,972 s) = 927 min, plus its continuation and replay | > 927 | 690: the session less the margin, not an estimate |
| preflight, setup, smoke, budget | as before | 2 + 25 + 30 + 1 | 5, 60, 120, 3 |
| **the session, no re-read** | 58 + 240.4 + 3 + 283.3 + 3 | **588 (9.8 h)**; × 2.73 / 60 = 27 CU | |

`max_minutes` 700 and `max_cu` 31.9 = 2.73 × 700 / 60. The re-read, if it is read, needs sessions of its own.

**plan-l4-smoke.json** (plan-l4's env; preflight, setup and smoke only): `budget_min` 5, 60 and 120 as above, about
2 + 25 + 30 = 57 minutes expected. `max_minutes` 200 holds the three budgets with the margin; `max_cu` 9.11 =
2.73 × 200 / 60.

Check the unit balance before launch (`research.md` §4).

## The root-cause ablation (#99)

Registered on #48 (comment 7401180452) before it runs: the 18 development gate rows already replayed, at their census
windows, through E1 (the reference), E3 and E4 (controls) and A1-A5, each one change from E4 (`phase1a/ablation.py`).
No held-out row is touched. One L4 session, `plan-ablation.json`: preflight, setup, ablation-smoke, ablation.

```sh
uv run python colab/bundle.py pack --out C:/Strata-exp/dkv-p1a/bundle
# setup restores the development gen, cont and census packs from the A100 pulls (the census rows name their token files)
uv run python colab/bundle.py resume-plan --plan colab/plan-ablation.json --pulled C:/Strata-exp/dkv-p1a/run-a11d-dev --local C:/Strata-exp/dkv-p1a/run-ablation-1 --write C:/Strata-exp/dkv-p1a/plan-run-ablation-1.json
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-run-ablation-1.json
```

`resume-plan` uploads every resumable pack it finds in the pull folder, held-out ones included if that folder has them;
nothing in the ablation reads them. The early-stop rule (#97) applies.

| stage | needs | what |
|---|---|---|
| ablation-smoke | setup, census-dev | Every arm on the longest registered row by its census window end (T 37,236), into `ablation-smoke/ablation`; the VRAM peak first. It does not use the run's own `smoke`, which generates and replays at T 45,327. |
| ablation | ablation-smoke | All 18 rows into `ablation/ablation` (the smoke's row runs again here), fail-closed (an invariant writes `STOP`, exit 3) and resumable (a written json is skipped; a cut session resumes from the partial pack). Then the readout into `ablation/report/report.json`: per arm, the median per-question KL ratio against E3 and against E4, the sign test against E3, and A3's mean exact share. |

Each question prints `ablation <pool>-<id> T=... seconds=... peak_gb=... reserved_gb=...`. There is no `timing.txt` and no
`gate`: the stage budgets are the cut. Each stage records its harness commit in its own `COMMIT` at its first run, and a
resumed session at another commit is refused (`commit_once`).

`a3_share` is A3's **exact** share of T: (sink + the selected pages + the tail) / T, averaged over the window's steps. #48's
readout says "selected share"; the selected pages alone are `a3_share` less (sink + tail) / T.

| stage | derivation | budget_min |
|---|---|---|
| preflight, setup | as plan-l4 | 5, 60 |
| ablation-smoke | one question at T 37,236, 8 arms | 15 |
| ablation | 345 s per question for 7 arms ≈ 49 s per arm; 8 arms × 18 = 118 min × 1.25 | 150 |

`max_minutes` 240; `max_cu` 10.92 = 2.73 × 240 / 60.

### The q4-shadow selector arms (#101)

Three arms added behind the same seam, on the same 18 rows, E1 the reference:
- **E3S:** A4 at M = 0. The sink and the tail stay bf16, and every eligible token comes from the q4_0 shadow. It is E3 with only the sink and tail kept exact, so it isolates that difference.
- **A6:** A4, except that the top-M pages are chosen by page mass of attention against the q4 mix. In that mix the sink and the tail come from the cache and the eligible tokens from the shadow. The selected pages are then re-read in bf16, as in A4. P 64, M 32.
- **A6b:** A6 at A3's per-question budget.

The scope change adds a resident shadow smaller than q4, because A4 / A6 keep a q4 shadow of every eligible token and so sit at or above E3's VRAM:
- **q2g64** (`quant.q2g64`): asymmetric 2-bit, groups of 64 values, an fp16 min and an fp16 step per group, 2.5 bits a value. It is not a llama.cpp kind and not in `quant.KINDS`, so E2 / E3 / E6 / E7 cannot take it.
- **A7:** A6 with the q2g64 shadow, for the selection and for the cold rows. P 64, M 32.
- **A7b:** A7 at A3's per-question budget.
- **A8:** A7's selection, with the unselected eligible pages dropped, as in A5. The shadow only selects. It measures whether the cold rows matter at 2 bits.

**Running #101.** It reuses `plan-ablation.json`, so the restore must not pick up #99's packs:

```sh
uv run python colab/bundle.py pack --out C:/Strata-exp/dkv-p1a/bundle
uv run python colab/bundle.py resume-plan --plan colab/plan-ablation.json --pulled C:/Strata-exp/dkv-p1a/run-a11d-dev --local C:/Strata-exp/dkv-p1a/run-ablation-2 --write C:/Strata-exp/dkv-p1a/plan-run-ablation-2.json
# then set "ARMS": "E3,E3S,A4,A6,A7,A7b,A8" in the ablation-smoke and ablation stages' env of plan-run-ablation-2.json, and run the driver on it
```

- The run's arm set is `ARMS=E3,E3S,A4,A6,A7,A7b,A8`: the priority set plus A8, 8 decodes (E1 included), about 126 min for 18 questions, inside the stage's 150. The stages sum 5 + 60 + 15 + 150 = 230 of max_minutes 240.

- `--pulled` lists only `run-a11d-dev`, the development gen, cont and census packs that `ablation-smoke` needs (`need setup census-dev`).
- Never list a #99 pull folder in `--pulled`: `run-ab1a`, `run-ab1b`, or `run-ablation-1` (the plan's own `local`). `run-ab1a` holds #99's final `ablation-smoke.tar.gz`. `resume-plan` uploads it, setup restores its `ablation-smoke.ok`, and the smoke then exits "nothing to run" on #99's arms. A partial `ablation` pack of #99's would make `commit_once` refuse at this commit.
- `--local` is a new folder. Packs are named `<stage>.tar.gz` inside the `--local` folder, so a new folder leaves #99's packs where they are.
- On the VM, `--out $O/ablation` is inside the new session's `/content/dkv-out`, which holds only what setup restored from the uploads.

**Cutting the arms.** Set `"ARMS": "E3,E3S,A4,A6,A7,A7b,A8"` (the run's set: the priority set plus A8) in the plan's stage `env`. Both ablation stages then pass `--arms "$ARMS"`. With `ARMS` unset or empty they pass nothing, and every arm runs. `plan-ablation.json` sets no `ARMS`.
- E1 always runs, as the reference.
- A question already written without a requested arm is refused, not merged. `vm.sh` always writes to `--out $O/ablation`, so a new arm set needs a fresh `--local` run folder and a new plan copy that points at it.
- Set `ARMS` in both the `ablation-smoke` and `ablation` stages' `env` of the run's plan copy. With `ARMS` unset, `ablation-smoke` decodes all 16 (E1 and 15 arms since #103) at T ≈ 37K, about 15 min, its whole budget.

**The summary.** A summary holds only the arms that ran. `a3_M` is always recorded, and `a3_share` is `null` unless A3 ran.
- `vram_frac` per arm: resident KV bits / (16·T) at the row's T (`ablation.vram_frac`). E3 is 0.28125. A shadow-selected arm counts its sink and tail in bf16, its eligible tokens at the shadow's bits, and the bf16 staging of its M pages.
- At T 37,236 (`ablation.vram_frac`; P 64, sink 64, W 1,024; A6b / A7b at a3_M 100): E3 0.28125, A7 0.2371 (below q4), A8 0.2371, E3S 0.3033, A7b 0.3540, A6 0.3583, A6b 0.4751, A4 1.2726.
- `vram_frac_128k`, the same rows at T 131,072: E3 0.28125, A7 0.1792, A8 0.1792, E3S 0.2875, A6 0.3031, A7b 0.3555, A6b 0.4794, A4 1.2788. A6b / A7b take A3's M at 128K, a3_m = 393 pages, not the row's 100.
- Summaries written before #101 (#99's run-ab1a / run-ab1b) carry no `vram_frac` and fail the schema now, so they are re-read at #99's harness, 433df39.

**Churn.** For A6, A6b, A7, A7b and A8 (every shadow-selected arm with M > 0, so not E3S), each question also records `<arm>_misses_mean` / `_med` / `_p90`, e.g. `a6_misses_mean`: misses per layer-step, |selected \ previous| with B = M, over every step ≥ 1 and layer, logged as `ArmAttention` logs E6 / E7. They are written only when the arm ran. A question written before these fields (or `vram_frac`) existed is refused on resume, like a missing arm. The report prints, per arm, the medians across questions of the three, next to G1's budget (`report.G1_BUDGET`, 5.05), with yes / no for "<= G1 (5.05 q8_0 pages)" and for "<= bf16-page equivalent": G1's formula at a bf16 page (`constants.PAGE_BYTES_BF16`, 262,144 B against q8_0's 139,264), 2.685 pages per layer-step, since the tiered arms fetch bf16 pages. The table is CONTEXT, not a gate, labelled "no cache" since #103, whose verdict reads the page cache's misses instead.

**The report.**
- An arm that did not run is skipped, and a ratio whose comparator did not run is omitted.
- Rows that ran different arm sets (a mid-run `--arms` cut, #97) are read on the arms every row has. Each dropped arm gets one line: `<arm> dropped: ran on k of n rows, not on every row`. Rows with no arm in common are refused.
- It adds the sign tests of A6, A6b, A7, A7b and A8 against E3S, and the median KL ratios A6 / A4, A7 / A6 and A7 / A4.
- It prints, per arm, the median and the max `vram_frac` across questions and the median `vram_frac_128k`, flagged "below q4 on every row" when the max is under E3's 0.28125.
- `vram_frac_128k` (Amendment 2): the same arm at T 131,072, with the row's sink + tail tokens and M·P staging kept in bf16 and only the shadow or KV part grown; A6b / A7b's M is A3's budget recomputed at 131,072. A7 at the T 37,236 row: 0.1792.
- #101's printed verdict (its Amendments 2 and 3: per arm, `vram_frac` < 0.28125 on every row, ≥ 13 wins against E3S, median misses ≤ 2.685) is superseded by #103's (arm, C) verdict below; the report no longer prints it.
- A6 within 1.25× of A4 (median KL) is printed as context only.

**Time estimate.**
- Measured on the #99 L4 run: `ablation olympiadbench-2152 T=34353 seconds=420.6 peak_gb=15.60` for 8 decodes (E1 + 7 arms). That is about 52.6 s per decode at T 34K.
- Every row below counts one 52.6 s decode per arm, E1 included. That assumes a selection pass against a shadow mix costs what the oracle's dense pass costs, and that A6b / A7b at A3's larger M cost what M 32 costs.

| `ARMS` | decodes (E1 + arms) | per question | 18 questions | vs the stage's 150 min |
|---|---|---|---|---|
| `E3,E3S,A4,A6,A7,A7b` (priority) | 7 | 368 s | 110 min | within |
| priority + `A8` | 8 | 421 s | 126 min | within |
| priority + `A8,A6b` | 9 | 473 s | 142 min | within, 8 min spare |
| unset (every arm, 15 since #103) | 16 | 842 s | 253 min | **over by 103 min** |

- With `ARMS` unset the CLI runs every arm, and the stage overruns its 150-minute budget. The #101 run MUST set `ARMS`, to the priority set or one of the two rows below it. `plan-ablation.json` sets no `ARMS`, so set it in the run's copy.
- On the CPU tiny model (T 4,064, 64 steps, P 64, M 32, best of 3, 4 threads), relative to A4: A6 1.06×, A7 1.07×, A7b 1.04× (M 11 at this T), A8 1.01×, E3S 0.97×. A7 / A8 add no cost that the table's per-decode count misses.

### KIVI-style shadows and the page cache (#103)

#101's run was cut after 2 rows (readout: #101 comment 7407072859). The q4-shadow selector (A6) matched the oracle, but the 2-bit shadow failed (A7 10-13× worse than E3S) and the no-cache churn was 6-21 pages per layer-step. #103 tests the two root causes.

**Shadow formats** (`phase1a/quant.py`; q8_0, q4_0 and q2g64 are unchanged):
- **kivi2:** K 2-bit asymmetric per channel, in groups of 64 tokens on the absolute page grid, so one fp16 scale and min per (page, channel) (`quant.kivi_k`). V 2-bit per token in groups of 64 along head_dim, exactly q2g64. 2.5 bits a value.
- **k4v2:** K as kivi2 but 4-bit (levels 0-15), V as kivi2. 3.5 bits a value (K 4.5, V 2.5).
- The level math is q2g64's, shared (`quant._asym`): m = fp16(min), s = fp16((max − m) / (2^b − 1)), q = clamp(floor((x − m) / s + 0.5), 0, 2^b − 1), x̂ = m + q·s in fp32.
- When the prefill does not end on a page boundary, its last K group is the partial page's own rows. That page is never eligible: `ArmAttention` refuses a window whose last eligible page reaches past the prefill, so every eligible page's per-channel K comes from its complete 64 rows.

**Arms:**
- **A9:** A6 with the kivi2 shadow, for the selection and for the cold rows. P 64, M 32.
- **A10:** A6 with the k4v2 shadow.
- A9's V shadow is bit-identical to A7's, so A9 against A7 compares K grouping only.

**Selection log.** A6, A7, A9 and A10 write their selected page ids per (step, layer) to the question's npz as `sel_<arm>`, int16 [steps, full layers, M], about 262 KB per arm per row. A resumed question whose npz lacks a requested arm's log is refused.

**The page cache** (`phase1a/cache_sim.py`, CPU only, run by the report). Per layer, an LRU cache of C ∈ {32, 64, 128, 256} pages. At each step S, the selected pages: misses = |S \ cache|; every page of S becomes most recent (in ascending page id within the step); the missing pages go in; the least-recent pages not in S are evicted until the cache holds ≤ C. Step 0, the cold fill, is left out, as for #101's churn, which this equals at C = M = 32.
- `vram_frac` with the cache: (16·(sink + tail) + b_shadow·eligible + 16·C·P) / (16·T). The cache replaces the M·P staging, since C ≥ M. Each question records `vram_frac_cache` and `vram_frac_cache_128k` per logged arm and C.
- Computed (`ablation.vram_frac(cache=C)`) at the T 37,236 row, C = 32 / 64 / 128 / 256: A9 0.2371 / 0.2921 / 0.4021 / 0.6221, A10 0.2977 / 0.3527 / 0.4627 / 0.6827. At 128K, sink, tail and C fixed: A9 0.1792 / 0.1948 / 0.2261 / 0.2886, A10 0.2412 / 0.2568 / 0.2880 / 0.3505.

**The report** (`--report`, on the CPU, reads the json summaries and the npz logs):
- The no-cache churn table stays, labelled "no cache".
- A page-cache table per (arm, C): the median across questions of the per-question mean cache misses, and the max `vram_frac` with the cache at the rows' T and at 128K.
- Beside it, `warm-excl`: the same median with the cache's warm-up left out, over steps > ceil(C / M) (NaN when a window has no step left). Context only, excludes warm-up; not used by the verdict, which counts from step 1 as registered.
- **The verdict (#103 with its Amendment 1), the only adoption reading.** For each (arm, C) of A6, A7, A9 and A10 that ran: VRAM, the max over rows of `vram_frac_128k` with the cache < 0.28125 (Amendment 1: at the dev rows' T the fixed bf16 parts ruled out every pair but A9 at C = 32); wins against E3S ≥ 13 of n (n not rescaled, a note when n ≠ 18); the median cache misses ≤ 2.685 bf16 pages (G1 at a bf16 page). Then `Adopted: <arm> C=<c>`, the lowest median `vram_frac_128k` among the pairs meeting all three, every tied pair named, or `Adopted: none`.
- A9 / A7, the median over rows of the KL ratio: < 0.5 "confirms the K-per-channel root cause", otherwise "does not confirm".
- The early cut: A9's and A10's losses against E3S, "cut" when > 5.
- When neither A9 nor A10 has ≥ 13 wins against E3S: "neither A9 nor A10 wins vs E3S: next round sweeps 3-bit K and pre-RoPE K".

**Running #103.** A new `--local`, and only the development packs pulled:

```sh
uv run python colab/bundle.py pack --out C:/Strata-exp/dkv-p1a/bundle
uv run python colab/bundle.py resume-plan --plan colab/plan-ablation.json --pulled C:/Strata-exp/dkv-p1a/run-a11d-dev --local C:/Strata-exp/dkv-p1a/run-ablation-3 --write C:/Strata-exp/dkv-p1a/plan-run-ablation-3.json
# then set "ARMS": "E3,E3S,A6,A7,A9,A10" in both the `ablation-smoke` and `ablation` stages' env of plan-run-ablation-3.json
```

- Set `"ARMS": "E3,E3S,A6,A7,A9,A10"` in both the `ablation-smoke` and `ablation` stages' `env` of the run's plan copy. `plan-ablation.json` sets no `ARMS`.
- Never list a #99 or #101 pull folder in `--pulled` (`run-ab1a`, `run-ab1b`, `run-ablation-1`, `run-ablation-2`, `run-ac1a`), for the reason given for #101.
- `p1a-cache_sim.py` is in every plan's uploads.

**Time.**
- 52.6 s per decode at T 34K (#99's L4 run), E1 included: 7 decodes (E1 + E3, E3S, A6, A7, A9, A10) ≈ 368 s per question, ≈ 110 min for 18 questions, within the `ablation` stage's 150.
- `ablation-smoke`: the same 7 decodes on the longest row, about 6 min plus the prefill, within its 15.
- The stages sum 5 + 60 + 15 + 150 = 230 of max_minutes 240.
- CPU tiny model (T 4,000, 64 steps, P 64, M 32, 4 threads, best of 3), relative to A6: A9 0.99×, A10 0.99×, A7 0.99×, E3S 0.87×. The kivi shadow is built once per question, at the prefill.
- `cache_sim` at the real log size (18 rows × 4 arms × 4 C, logs [512 steps, 8 layers, 32]): 16 s on this PC's CPU.

### The q8_0 refine and 3- / 4-bit KIVI shadows (#105)

#103's run was cut after 3 rows (readout: #103 comment 7409762699). V at 2 bits was the main remaining error: A10 (K4 per channel, V2) was 1.85× E3S, while A6 (K4, V4) was 0.46×. A bf16 page cache also needed C ≥ 96 for G1 at a bf16 page (2.685), which broke q4 VRAM. #105 refines and caches the selected pages at q8_0, and sweeps the K and V bits.

**Shadow formats** (`phase1a/quant.py`):
- `quant.kivi(k, v, b_k, b_v)`: K b_k-bit per channel in page groups (`kivi_k`), V b_v-bit per token in groups of 64 along head_dim (`kivi_v`). The level math is q2g64's, with 2^b − 1 levels.
- kivi2 is kivi(2, 2) and k4v2 is kivi(4, 2). Both are thin wrappers and stay bit-identical; `kivi_v` at 2 bits is q2g64 bit for bit.
- The new formats cost K's b_k + 0.5 and V's b_v + 0.5 bits, averaged: k2v4 3.5, k3v3 3.5, k3v4 4.0, k4v3 4.0.

**The q8_0 refine.** The selected pages' K and V rows are E2's own: `quant.qdq(·, 'q8_0')` of the prefill cache's post-RoPE rows, built once at the window start as E2 builds its cache. The selection, the sink and the tail are unchanged (bf16, as A6).
- The prefix is held at q8_0 in fp32 for the arm's decode. That adds about 2.4 GB at T 37,236: 8 layers × K and V × 4 heads × 256 × 4 B. #103's smoke peaked at 16.24 GB allocated (17.31 GB reserved) on the L4.

**Arms.** A6's design throughout: shadow-mass top-M selection at M 32, sink and tail bf16, the other eligible pages from the shadow.
- **A6q:** A6 (q4_0 shadow) with the q8_0 refine, the control for the refine. Out of the run since #105 Amendment 1 (it cannot be adopted: over 0.28125 at every C); the code is unchanged and still runnable through `--arms`.
- **A11:** k2v4. **A12:** k3v3. **A13:** k3v4. **A14:** k4v3. Each has the q8_0 refine.
- **E1b:** dense bf16 again, its own decode through E1's arm and path (not a copy). KL(E1, E1b) per question is the run's noise floor; it may be exactly 0 on a deterministic card. Scope: E1b measures only within-session decode nondeterminism (same prefill, same process). A floor of 0 does not clear the cross-session drift #103 saw on row 2846, where E3, E3S and A6 moved between harness versions with no change to their code.
- A6q and A11-A14 log their selection (`sel_<arm>`) and record churn, as A6 does.

**VRAM.** One formula: (16·(sink + tail) + b_shadow·eligible + b_refine·C·P) / (16·T). b_refine is 8.5 for a q8_0 refine and 16 for a bf16 one (`ablation.refine_bits`). The cache now simulates C ∈ {32, 48, 64, 96, 128, 256}, with warm-up ceil(C / M).

Computed (`ablation.vram_frac(cache=C, at=131072)`) at the T 37,236 row, 128K, C = 32 / 48 / 64 / 96 / 128 / 256:
- A6q 0.2958 / 0.3000 / 0.3041 / 0.3124 / 0.3207 / 0.3539
- A11 0.2338 / 0.2380 / 0.2421 / 0.2504 / 0.2587 / 0.2920 (A12 the same)
- A13 0.2648 / 0.2690 / 0.2731 / 0.2814 / 0.2897 / 0.3229 (A14 the same)
- A13 / A14 at C = 96 is 590,192 / 2,097,152 = 0.28143, just over E3's 0.28125.
- The max over the 18 registered rows at 128K (from the development census): A11 / A12 under 0.28125 at C ≤ 128, A13 / A14 at C ≤ 64 (0.2815 at C = 96), A6q at no C (0.2958 at C = 32). A6q is the control and can never be adopted.

**The report** adds:
- **G1 per arm**, from the page bytes of its refine: ≤ 5.05 q8_0 pages for the q8 arms (139,264 B), and ≤ 2.685 bf16 pages for A6, A7, A9 and A10 (262,144 B).
- **The verdict per (arm, C)**, for every logged arm that ran. A pair needs all three:
  - the max over rows of `vram_frac_128k` < 0.28125;
  - wins vs E3S ≥ 13 of n;
  - median cache misses ≤ the arm's G1.

  Then `Adopted:`, the lowest median `vram_frac_128k`, every tie named.
- **The noise floor**: median KL(E1b) / median KL(E3S).
  - At ≥ 0.3 the line reads "measurement problem first".
  - Then the sign test vs E3S of an arm whose median KL is within 2x of E3S's (1/2 to 2 times, inclusive) is "not trusted (noise floor)" and counts as not met. The rule is printed in the line.
  - The same holds for the early cut (an untrusted cut or decision is flagged and does not let the run stop) and for each V vs K sign test whose two arms are within 2x of each other.
- **The early cut** for A11-A14:
  - more than 5 losses vs E3S is "cut";
  - at least 13 wins is "decided";
  - else "open".

  When every candidate that ran is cut or decided: "every candidate cut or decided: the run can stop".
- **V vs K**: "K2V4 vs K3V3" (A11 / A12) and "K3V4 vs K4V3" (A13 / A14). Each line shows the median of the per-question KL ratios and the sign test, then names only which arm has the lower median KL.
- #103's lines stay, when their arms ran.
- #103's summaries (run-ad1a) predate the new `CACHE_C` (48 and 96 added) and fail the schema now, so they are re-read at #103's harness, 411d107.

**Running #105.** A new `--local`, and only the development packs pulled:

```sh
uv run python colab/bundle.py pack --out C:/Strata-exp/dkv-p1a/bundle
uv run python colab/bundle.py resume-plan --plan colab/plan-ablation.json --pulled C:/Strata-exp/dkv-p1a/run-a11d-dev --local C:/Strata-exp/dkv-p1a/run-ablation-4 --write C:/Strata-exp/dkv-p1a/plan-run-ablation-4.json
# then set "ARMS": "E3,E3S,E1b,A11,A12,A13,A14" in both the `ablation-smoke` and `ablation` stages' env of plan-run-ablation-4.json
```

- Set `"ARMS": "E3,E3S,E1b,A11,A12,A13,A14"` in both the `ablation-smoke` and `ablation` stages' `env` of the run's plan copy (#105 Amendment 1: A6q is out of the run).
- Never list an earlier pull folder in `--pulled`: `run-ab1a`, `run-ab1b`, `run-ablation-1`, `run-ablation-2`, `run-ac1a`, `run-ablation-3`, `run-ad1a`, `run-ad1b`.
- No new module: the plans' uploads are unchanged.

**Time.**
- 8 decodes (E1 + E3, E3S, E1b, A11-A14) × 52.6 s (#99's L4 rate at T 34K) ≈ 421 s per question. That is ≈ 126 min for 18 questions, within the `ablation` stage's 150.
- `ablation-smoke`: the same 8 decodes on the longest row (T 37,236): about 7 min at 52.6 s, or about 8.4 min at #103's measured 63.2 s there (below), within its 15 either way.
- The stages sum 5 + 60 + 15 + 150 = 230 of max_minutes 240.
- No time-based drop rule: #105 Amendment 1 took A6q out of the run, which then fits the stage.
- **Measured context (#103 on the L4):** 442.2 s for 7 decodes on the smoke row (T 37,236), which is 63.2 s a decode with the prefill included. Rows 2152 (T 34,353) and 2361 (T 22,202) took 421.2 s and 327.6 s.
  - The smoke row is the longest, so its per-decode time sits above the 18-row mean (T 23,239).
  - By a line through those three rows (seconds per 7 decodes ≈ 158 + 0.00765·T), 8 decodes over the 18 registered rows ≈ 115 min.
  - On that line, the 8-decode run stays within the 150 min stage while the smoke shows up to about 82 s per decode.
- CPU tiny model (T 4,000, 64 steps, P 64, M 32, 4 threads, best of 3), relative to A6: A6q 0.99× (not in the run), A11 1.02×, A12 1.02×, A13 1.02×, A14 1.01×, A10 0.98×, E3S 0.89×. The q8_0 prefix is built once per question per arm.
- `cache_sim` at the real log size (18 rows × 5 arms × 6 C, logs [512 steps, 8 layers, 32]): 30 s on this PC's CPU.

## #108 long context

Registered on #108 before any run. Development rows only: LongBench v2's held-out half is never tokenized, generated or read.
`datasets` still downloads the held-out rows' bytes, because the parquet comes whole. Only their `_id` is read, to count
the split, and a spy test (`test_long_prompts_tokenize_no_held_out_row`) proves that no held-out row is tokenized.

**The pool** (`phase1a/longctx.py`):
- `zai-org/LongBench-v2` at 2b48e494. The split is counted from the `_id` column alone: 257 dev, 246 held-out.
- The prompt is LongBench v2's official 0-shot template, verbatim from THUDM/LongBench 2e00731f `prompts/0shot.txt`. It goes inside the chat template, with thinking on and no system prompt.
- The document is cut in the middle, in tokens, so the prompt is exactly 118,000 or 72,000 tokens:
  - 118K if the uncut prompt has at least 118,000 tokens;
  - else 72K if it has at least 72,000;
  - else the row is not used.
- A document holding `</think>` or `<think>` is excluded and logged.

**The gate and the bins** (`census-long`):
- A row is gated when census.exercised holds and the whole window `[think_end - 512, think_end)` lies in the generation.
- Its bin is set by T = think_end:
  - context: [64,000, 96,000), the 72K target;
  - decision: [120,000, 131,072], the 118K target.
- In each bin, the first 9 gated rows of its target, in hash order, are registered.
- Rows outside both bins are not used. A gap in a target's hash order is refused.

**The rule** (`ablation-long`'s report prints it in place of #103's and #105's verdict):
1. A12 vs E3S: at least 13 wins over all n rows. When n ≠ 18 the line notes it, and the bar stays 13.
2. #105's noise floor, fail-closed.
3. The early cut: more than 5 losses.
4. For each C in 48, 64, 96, 128, 160, 192, 224, 256, on the decision-bin rows, both must hold:
   - the median per-question mean of LRU misses from step 1 is at most 5.05;
   - the largest `vram_frac` with the C-page cache, at the row's own T, is below 0.28125.
   - **Design C** is the smallest C that passes, given rule 1. Otherwise the line names the cause: "Design C: none: rule 1
     not met" (rule 1 failed or was not trusted), or "Design C: none: no C passes rule 4".
5. Context only:
   - the same per-C figures on the context bin;
   - the first C whose misses meet 5.05 in each bin;
   - the misses with the warm-up excluded.
6. Only when rule 1 holds and no C passes rule 4: "smallest C meeting misses: <c>, vram_frac <x>".

**Which C can pass rule 4's VRAM half.** This is A12's `vram_frac` with a C-page cache (`ablation.vram_frac`): a k3v3
shadow at 3.5 bits, the q8_0 refine at 8.5 bits, P 64, the sink 64 and W_recent 1,024. The bf16 part is
T − eligible = 1,088 + (T − 1,024) mod 64 tokens. Then

    vram_frac < 0.28125  ⇔  12.5 · (T − eligible) + 544 · C < T

The first T that passes is 118,080 at C = 192, 135,488 at C = 224 and 152,896 at C = 256. The decision bin ends at
T 131,072, so C = 224 and 256 can never pass there. C = 192 is the largest C that can, and it passes at every T in the
bin, as every smaller C does. `test_rule_4s_vram_bound_reaches_c_192_and_never_224_or_256_in_the_decision_bin` pins this
on the real function, over the whole bin. Rule 4 still lists 224 and 256 (registered); their lines read "not met".

`report.json` of a long run carries `verdict_108` and no #103 / #105 `verdict`.

Four plans, each one VM session (max_minutes <= 240, a Colab VM's deadline), on an A100 80 GB through the colab80
stand-in. The two generation plans can run at once on two accounts. Each target has its own stage (`gen-long-118`,
`gen-long-72`), so each has its own pack name, and the ablation plan restores both packs.

```sh
uv run python colab/bundle.py pack --out C:/Strata-exp/dkv-p1a/bundle
# 1. the pilot, a fresh local folder (the plan's "local": run-long-pilot-1)
python D:/Github/mip-research/scripts/colab/session_driver.py colab/plan-long-pilot.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
# 2. each target in its own session, in parallel. Both plans carry CAP_LONG 25,000, set from the pilot (#108 readout,
#    https://github.com/xenodeve/dynamic-kvcache/issues/108#issuecomment-7420045137). A copy of each plan with a fresh "local"
#    (run-long-gen-118-1, run-long-gen-72-1); no pilot pull is uploaded
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-run-long-gen-118-1.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-run-long-gen-72-1.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
# 3. a target cut before 9 gated rows landed in its bin: the same plan again, resumed from its own earlier pulls (oldest
#    first); the written copy keeps the plan's CAP_LONG
uv run python colab/bundle.py resume-plan --plan colab/plan-long-gen-118.json \
  --pulled C:/Strata-exp/dkv-p1a/run-long-gen-118-1 \
  --local C:/Strata-exp/dkv-p1a/run-long-gen-118-2 --write C:/Strata-exp/dkv-p1a/plan-run-long-gen-118-2.json
# 4. both targets finished: the census and the ablation, from both generation pulls
uv run python colab/bundle.py resume-plan --plan colab/plan-long-abl.json \
  --pulled C:/Strata-exp/dkv-p1a/run-long-gen-118-1 C:/Strata-exp/dkv-p1a/run-long-gen-72-1 \
  --local C:/Strata-exp/dkv-p1a/run-long-abl-1 --write C:/Strata-exp/dkv-p1a/plan-run-long-abl-1.json
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-run-long-abl-1.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
```

**`--pulled` must list every earlier pull of the plan's stages, oldest first** (`bundle.py resume-plan`, `resume_plan`).
Per resumable stage it uploads the newest final pack it finds in those folders, else the newest partial one. It cannot
know of a folder that is not listed. If one pull is left out:
- When that pull holds the only pack of a stage (for example `run-long-gen-72-1` left out of the plan-long-abl step),
  that stage is not restored. `census-long` then exits 1 at `need gen-long-118 gen-long-72`, after preflight and setup
  were paid for. Nothing wrong is recorded, but the session is lost.
- When an older pull of the same stage is listed, its older pack is restored instead, silently. A generation stage
  regenerates the batches the left-out pull had already finished (the same seed and batch, so the same rows), and
  `ablation-long` replays its rows again. Time and CU are lost, not data.
- The printed `upload /content/resume-<stage>.tar.gz` lines name the stages, not the folders they came from.

A cheap guard exists but is not built: print each pack's source folder next to its stage, or refuse when a stage that
one of the plan's stages `need`s, and that the plan does not run itself, has no pack.

**How a generation stage resumes.**
- `resume-plan` uploads the newest final pack of the stage, or else the newest partial one, and setup restores it into
  `/content/dkv-out/gen-long-<target>/`.
- A restored `.ok` means the stage finished, and nothing runs.
- Otherwise `longctx gen` continues through `generate_rows`. Every batch whose ids are all recorded is skipped. The torn
  last line of a partial pack is dropped, so its batch is generated again with the same seed and batch size.
- Generation stops once 9 gated rows are in the bin. A different card or batch size is refused on resume.
- `census-long` needs both stages' `.ok`, so it refuses to run while either target is unfinished.

**`CAP_LONG` is required** and has no default.
- `gen-long-118` and `gen-long-72` stop with a nonzero exit before anything loads when it is unset or empty (`${CAP_LONG:?}` in vm.sh). `longctx gen` also refuses a missing, empty or non-positive `--cap-long`.
- Each row's cap is min(CAP_LONG, 131,072 − n_prompt). For the 118K target that is at most 13,072.
- The two generation plans set **CAP_LONG 25,000**, decided from the pilot (https://github.com/xenodeve/dynamic-kvcache/issues/108#issuecomment-7420045137):
  - 118K: the cap is min(25,000, 13,072) = 13,072, so CAP_LONG does not bind there.
  - 72K: the context bin ends at T 96,000, so a row registers only with at most about 24,000 tokens of think. 25,000 is
    those 24,000 plus 1,000 for the answer after `</think>`, since the gate needs `finish == stop`.
  - The pilot's measured natural think on the rows that closed `</think>`: median 5,644, max 11,817. 2 of its 6 rows were
    capped at 13,072, their natural length unknown.
- The pilot plan and the ablation plan do not set it. vm.sh still refuses an unset or empty one.

**The plans' settings.**
- `BATCH` is 6. `generate.cont_batch_fits` allows 8 at a 118,000-token prefill with rows to 131,072 and chunk 4,096 on 80 GiB. The DeltaNet states and the allocator slack are not counted there, which is why the plan stays below 8. `--card-gib` refuses a batch that does not fit.
- `LONGBENCH=1` makes setup assert LongBench v2's split, and that the token pieces equal the whole prompt on two real development rows.
- `ARMS=E3S,E1b,A12` is set in every stage (one env per plan), and the two ablation stages read it.

**A100 estimate per stage.**

Measured inputs:
- **A100 decode step** (README Budget, #91): two points.
  - 125.4 ms at batch 40, T 34K (#91's A100 probe);
  - 78.7 ms at batch 16, T 33K–44K (run-a11d's cont-dev: 886.2 s for 11,264 steps, its 16 × 33K-token prefill included).
  - A line through the KV bytes read per step (40 × 34K and 16 × 38.5K tokens × 32 KiB): 40.0 ms + 1.92 ms per GB. It gives
    87 ms at batch 6, T 125K (24.6 GB), and 72 ms at batch 6, T 84K (16.5 GB). These are interpolated from measured points,
    not measured at these T.
- **Setup:** 169–218 s in nine DKV sessions; 1,057 s in one (run-dev-1).
- **L4 replay** (#103): seconds per 7 decodes ≈ 158 + 0.00765·T, fit on T 22K–37K. No A100 replay has been timed: the
  A100 smoke (run-a801a) wrote only a `gen` line to timing.txt.
- **A100 rate:** 13.1 CU/h (README Budget).
- **The pilot, measured** (session dkv-p1a-lpa, harness f9b0c63, A100 80 GB, batch 6; https://github.com/xenodeve/dynamic-kvcache/issues/108#issuecomment-7420045137):
  27.9 min and 6.10 CU for the whole session, gate 4 / 6, peak VRAM 57,086 MiB.

Assumed, not measured:
- **Prefill:** at most 1 min per 118K row in generation, in 4,096-token chunks.
- **Tokenizing the development rows:** at most 10 min on CPU (at most 5 min for the pilot, which stops at its sixth 118K
  row).
- **A100 replay vs the L4:** 3× faster, the low end of an unmeasured 3–5×. The L4 line is also extrapolated 3.5× past its
  largest measured T (37,236).
- **Rows needed:** a gated-and-in-bin rate of 0.5, so 18 rows (3 batches of 6) per target. The pilot measured 4 / 6 for
  the 118K target. The 72K rate is still assumed.
- **Context target length:** CAP_LONG 25,000: the context bin ends at T 96,000 = 72,000 + 24,000 of think, plus 1,000 for
  the answer.

| stage | estimate | arithmetic | CU (estimate) | budget_min | CU (budget) |
|---|---|---|---|---|---|
| preflight | < 1 min | measured | 0.2 | 5 | 1.09 |
| setup | 3–18 min | measured, plus LongBench v2's 177 MB download | 0.7–3.9 | 60 | 13.1 |
| gen-long-pilot | ≈ 30 min (estimate; the whole session measured 27.9 min) | 6 × 1 min prefill + 13,072 × 87 ms (19.0 min) + ≤ 5 min tokenizing | 6.6 | 45 | 9.83 |
| gen-long-118 | ≈ 85 min | 3 × (6 + 19.0) = 75 min + ≤ 10 min tokenizing | 18.6 | 165 | 36.03 |
| gen-long-72 | ≈ 111 min | 3 × (3.7 + 25,000 × 72 ms = 30.0) = 101 min + ≤ 10 min tokenizing | 24.2 | 165 | 36.03 |
| census-long | seconds | CPU | 0 | 5 | 1.09 |
| ablation-long-smoke | ≈ 4 min | 4 decodes (E1, E3S, E1b, A12) at T 131,072: (158 + 0.00765 × 131,072) × 4/7 = 663 s on the L4, ÷ 3 = 221 s; plus the load, 64 prefill chunks, and the prefill check's two 16,000-token prefills (seconds) | 0.9 | 20 | 4.37 |
| ablation-long | ≈ 54 min | 18 rows at mean T ≈ 102,500 (9 near 125K, 9 near 80K): (158 + 784) × 4/7 = 538 s a row; 18 × 538 s = 161 min on the L4, ÷ 3 = 54 min | 11.8 | 120 | 26.2 |

Margins and plan totals:
- **gen-long-pilot is one batch of 6**, so it is all or nothing. generate_rows writes the records when the batch ends, and
  a cut at 45 min loses all six rows. 45 is 1.5× the estimate.
- **gen-long-118:** its 165 min hold 6 batches (6 × 25 + 10 = 160 min), so the stage covers a gated-and-in-bin rate down to
  9 / 36 = 0.25 in one session.
- **gen-long-72:** its 165 min hold 4 batches (4 × 33.7 + 10 = 145 min), a rate down to 9 / 24 = 0.375. Below either rate,
  the same plan runs again, resumed.
- **ablation-long:** the 120 min need a 1.35× A100 speed-up over the L4 line. It is resumable if the speed-up is less.

Per plan. The pilot's row is measured; the others are estimates, counting setup at its usual 3 min, plus 1 min for
preflight. max_minutes is the stage budgets plus
10 (`bundle.MARGIN_MIN`). max_cu is max_minutes / 60 × 13.1, rounded up.

| plan | stages | estimate | budgets | max_minutes | max_cu |
|---|---|---|---|---|---|
| plan-long-pilot.json | preflight, setup, gen-long-pilot | 27.9 min (6.10 CU), measured | 5 + 60 + 45 = 110 | 120 | 26.2 |
| plan-long-gen-118.json | preflight, setup, gen-long-118 | ≈ 89 min (19.4 CU) | 5 + 60 + 165 = 230 | 240 | 52.4 |
| plan-long-gen-72.json | preflight, setup, gen-long-72 | ≈ 115 min (25.1 CU) | 5 + 60 + 165 = 230 | 240 | 52.4 |
| plan-long-abl.json | preflight, setup, census-long, ablation-long-smoke, ablation-long | ≈ 62 min (13.5 CU) | 5 + 60 + 5 + 20 + 120 = 210 | 220 | 48.04 |
| **total** | | ≈ 294 min (64.1 CU), the pilot measured | 780 | 820 | 179.04 |

**The replay's prefill above 49,152 tokens** runs in 2,048-token chunks (`arms.PREFILL_CHUNK_ABOVE`, `arms.PREFILL_CHUNK`).
- It uses an explicit bottom-right causal mask. Every earlier row (t0 ≤ 45,359) keeps the one-shot prefill.
- The worst case, SDPA's math kernel at T 131,072, is 8 GiB of scores and 8 GiB of softmax next to the replay's ~41 GiB.
- `ablation-long-smoke` prints the measured peak.
- **The prefill check** (`--prefill-check 16000`, `ablation.prefill_check`) runs first in `ablation-long-smoke`. The
  CPU tests prove the chunked prefill only against the torch fallback for DeltaNet. On the A100 it runs through fla's
  `chunk_gated_delta_rule` and `causal_conv1d`, so the smoke compares it there with the one-shot prefill, over the
  first 16,000 tokens of its row (7 chunks of 2,048 and a ragged 1,664).
  - The fault in scope is the DeltaNet state carry across chunks. Gated, as max|Δ| / max|ref|, with the layers read
    from the config:
    - k_pre and v at the first full-attention layer (3), each at most `PREFILL_CHECK_TOL` = 0.15;
    - the final recurrent state of the first linear-attention layer (0), at most `PREFILL_CHECK_STATE_TOL` = 0.02.
  - Printed, not gated: every full layer's k_pre and v, every linear layer's conv and recurrent state, and the last
    logits.
  - The tolerances were measured on CPU in bf16, on a deep tiny Qwen3.5 carrying Qwen3.5-4B's real state decay (each
    linear layer's A_log and dt_bias, `tests/cpu/fixtures/qwen35_4b_decay.json`). The tiny model's own init forgets its
    state within about a token, which would hide a carry fault.
  - Over 12 cases, the noise is at most 0.014 at layer 3 and 2.7e-7 on layer 0's state. Four broken carries (no cache,
    conv and recurrent reset, conv only, recurrent only) give at least 0.76 and 0.118 there. The table is in the
    constants' comment.
  - A top-left chunk mask is a fault in our own `_sdpa_chunk`, not a GPU kernel's. A CPU test covers it exactly, so it is
    out of this gate's scope.
  - **The tolerances are a CPU lower bound.** GPU kernels reorder the reductions, so GPU noise is likely larger. A GPU
    failure is fail-closed: it costs one smoke session, and `prefill_check.json` holds every layer's numbers. Kernel noise
    is small and even across layers; a carry failure is large from the first layers on.
  - The result goes to `ablation-long-smoke/ablation/prefill_check.json`. A failure exits 3 before any replay, so
    `ablation-long` does not run.

- #105's summaries (run-ae1d; run-ae1a and run-ae1b hold none) predate the new `CACHE_C` (160, 192 and 224 added) and fail the schema now, so they are re-read at #105's harness, 7de9eba.

## #113 A12's refinements on the long rows

Registered on #113 before any run, with Amendment 1 (comment 7425541644) and #116. The rows are #108's: the same census
(`census-long`, restored) and its registered `gate_ids`, both bins. C is 48 for every ring arm. The held-out half is never
read.

**The arms** (each A12 plus one change; `phase1a/ablation.py`, `phase1a/quant.py`):
- **E2**: dense q8_0 (`arms.ARMS['E2']`), the floor.
- **A15**: pages ranked by Σ p_{h,i} · s_v(g(h), i), multiplied at token level and then summed (`sv_mass`). s_v is the
  token's V3 scale: the RMS of its 4 group steps at head_dim 256 (`v_token_scale`).
- **A16**: units of 1 KV head × 16 tokens, 128 per KV head (M_sub 512, equal bytes to 32 pages). Each head's selection is
  read on its own query group's mass (`unit_select`). The ring holds 768 units, 48 pages' bytes. Misses are counted in
  page-equivalent bytes (units / 16).
- **A17**: V shadow = dequant(Q3(v·H)) · Hᵀ, H the orthonormal Hadamard of head_dim (`quant.kivi_v_rot`). K is not rotated.
- **A18**: K3 per channel with each group's range clipped to mean ± 2.5σ (population σ). Values beyond it clamp
  (`quant.kivi_k_clip`).
- **A19**: A12 at M = 96, with a 144-page ring. It is a diagnostic only.
- **A20**: the refined value is the shadow plus a 5-bit residual (`quant.residual_refine`). The code is midrise over
  [−s/2, s/2] at s/32, so the error is ≤ s/64, with s the shadow's own step. RAM holds 5 bits per eligible value, and the
  ring holds r at 5 bits. Its page is 81,920 B, so its G1 is 8.59 (5.05 at a q8_0 page).

**Memory, per arm, at the row's own T** (`ram_frac`, `vram_frac_ring`, `mem_total` in every summary):
- `ram_frac` = refine bits × eligible / (16 T): 8.5 for a q8_0 refine, 5 for A20, 0 for a dense arm.
- `mem_total` = the ring's VRAM (else `vram_frac`) + `ram_frac`.
- At T 125,000: A12 0.239 + 0.527 = 0.765; A20 0.233 + 0.310 = 0.543; E2 0.531.
- **Two tiers (Amendment 2).** `mem_total` is resident VRAM + resident Host RAM; SSD is not counted as memory.
  - RAM tier: `mem_total` as above.
  - NVMe tier (`mem_total_nvme`): the ring's VRAM + `bounce_frac`, a fixed 32 MiB pinned buffer / bf16 KV bytes at T
    (32,768 B a token over the 8 full layers). At T 125,000: A12 0.239 + 0.008 = 0.247; A20 0.233 + 0.008 = 0.241.
  - `ssd_frac` = refine-copy bytes / bf16 KV bytes, the copy `ram_frac` holds on the RAM tier (8.5/16, A20 5/16).

**The readout** (`ablation-113`'s report, `verdict_113` in `report.json`; every arm read on the rows it ran):
- **Noise floor:** median KL(E1b) / median KL(A12) ≥ 0.3 trips it. A candidate within 2× of A12's median KL is then not
  trusted, and not adopted.
- **2a (A15-A18):** at least 13 wins vs A12 of n.
- **2c (A20):** at most 5 losses vs A12 and a median KL / A12 of at most 1.10.
- **The early cut:** more than 5 losses. The report says "every candidate cut or decided: the run can stop". Nothing
  stops the run on its own (as #108). A mid-run `ARMS` cut drops an arm from later rows, and it is still read on the
  rows it ran.
- **Rule 3**, on the decision bin: the median ring misses ≤ G1 at the arm's unit, and the max ring VRAM < 0.28125.
- **2b, the bar**, for A12 and each adopted arm: the median KL / E2 ≤ 1.5 (all rows), the max `mem_total` on the decision
  bin ≤ 0.60, and the ring VRAM there < 0.28125. An adopted arm that misses it reads "better than A12, not worth its
  memory".
- **Rule 4:** the lowest median KL / A12 among the adopted. Within 5% of it, the lowest `mem_total` wins.
- **The design (#116):** the same choice among the arms that meet the bar, A12 included. With none, it reads "design:
  none" and nothing goes to plan G.
- **Diagnostics** per bin and over all rows:
  - h = median (KL(A12) − KL(E2)) / KL(A12);
  - b = median (KL(A12) − KL(A19)) / (KL(A12) − KL(E2)), over the rows where they differ;
  - 1 − b.
- The table prints KL / A12, KL / E2, `mem_total` on both tiers, the ring VRAM, `ssd_frac`, the ring misses and
  `io_bytes_per_token` for every arm.
- **2b on both tiers (Amendment 2):** the bar and the #116 design are read once with the RAM-tier `mem_total` and once
  with the NVMe tier's. On the NVMe tier the binding conditions are KL / E2 ≤ 1.5 and the VRAM < 0.28125.
- **I/O, computed, never measured (Amendments 2-3):**
  - `io_bytes_per_token` = the median ring misses on the decision bin × the refine bytes per Page (q8_0 139,264 B, A20's
    residual 81,920 B, A16's units at equal bytes) × 8 layers; also at 4 KiB sectors, where A16's 8,704-B unit reads
    12,288 B (+41%).
  - p95 and p99 of the per layer-step I/O bytes, each question's over every (step ≥ 1, layer), the median per bin.
  - RAM-cache sizing for the 48-Page ring arms (not A19): a RAM LRU of R = 80 / 144 / 208 Pages sends NVMe the misses of
    an LRU of 48 + R (C = 128 / 192 / 256). Each R is given as an exclusive (victim) cache of R Pages and an inclusive one
    of 48 + R, with its RAM bytes (× 8 layers) and the NVMe-tier `mem_total` plus the cache. A12 at R = 80: 85 MiB
    exclusive, 136 MiB inclusive.
- **What this round cannot claim:** decode latency, tokens/s or the NVMe stall; the hit rate of a cross-layer prefetch
  through the DeltaNet layers; SSD write cost at prefill. The readout says so; Phase 0 measures reads with Direct I/O.

**The plan** (`plan-long-113.json`, one A100 session): preflight, setup, census-long (restored), `ablation-113-smoke`,
`ablation-113`. `ARMS=E2,E1b,A12,A15,A16,A17,A18,A19,A20` is set in every stage. The stage names differ from #108's, so
no `.ok` or `COMMIT` is shared. `resume-plan` restores #108's own packs under #108's own names, and those stages do not
run here.

```sh
uv run python colab/bundle.py pack --out C:/Strata-exp/dkv-p1a/bundle
uv run python colab/bundle.py resume-plan --plan colab/plan-long-113.json \
  --pulled C:/Strata-exp/dkv-p1a/run-g1181b C:/Strata-exp/dkv-p1a/run-g721c C:/Strata-exp/dkv-p1a/run-labl1a \
  --local C:/Strata-exp/dkv-p1a/run-long-113-1 --write C:/Strata-exp/dkv-p1a/plan-run-long-113-1.json
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-run-long-113-1.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
# a session cut inside ablation-113: the same plan again, its own pull added last (rows written are kept)
uv run python colab/bundle.py resume-plan --plan colab/plan-long-113.json \
  --pulled C:/Strata-exp/dkv-p1a/run-g1181b C:/Strata-exp/dkv-p1a/run-g721c C:/Strata-exp/dkv-p1a/run-labl1a \
  C:/Strata-exp/dkv-p1a/run-long-113-1 \
  --local C:/Strata-exp/dkv-p1a/run-long-113-2 --write C:/Strata-exp/dkv-p1a/plan-run-long-113-2.json
```

**A100 estimate** (from #108's run-labl1a, harness 7772530, measured: 18 rows of E1 + 3 arms (E3S, E1b, A12) and the
prefill, 192 s per decision row (T ≈ 124K) and 164 s per context row (T ≈ 79K); the smoke row 198 s). The log has no
per-arm split, so #113's 10 decodes a row (E1 + 9 arms) are bounded two ways:
- **Upper:** the whole row scales with its decodes: 192 × 10/4 = 480 s and 164 × 10/4 = 410 s; 18 rows = 134 min.
- **Lower:** the T-independent part (115 s, the line through both bins) is the 4 decodes and the T part is the prefill:
  77 + 10/4 × 115 = 365 s and 49 + 288 = 337 s; 18 rows = 105 min.
- A16's per-head mix adds per-step copies over T (a V mix and two scatters) that #108's arms did not. These are not
  measured. A17's and A20's shadows and refines are built once per question, as A12's.
  `ablation-113-smoke` prints `  <arm> seconds=` for the prefill, E1 and each arm, so the next estimate is measured.

| stage | estimate | budget_min |
|---|---|---|
| preflight | < 1 min | 5 |
| setup | 4 min (run-labl1a: 4.0) | 60 |
| census-long | restored | 5 |
| ablation-113-smoke | 7–9 min: one decision row (365–480 s), plus the prefill check (≈ 45 s in run-labl1a) | 15 |
| ablation-113 | 105–134 min, plus the report: the ring simulations at C = 48, 128, 192, 256 (≈ 6 s a row on a laptop CPU, A16 4 s of it; ≈ 2 min) | 145 |

- max_minutes is 240 (the stage budgets plus 10), and max_cu is 52.4 (240 / 60 × 13.1).
- The estimate is 120–150 min, 26–33 CU, so the run fits one session even at its upper bound.
- Account a's 49 CU cannot hold a full 240-minute session, but it holds the estimate.
- A run cut at its budget resumes in a second session: `ablation-113` is resumable row by row. A split by row is that
  resume. A split by arm group would separate the arms from their A12 and E1b, so it is not proposed.

## #121 the held-out run (LongBench v2's held-out half)

Registered on #121 before any held-out row was read. The rules are #108's on the other half: CAP_LONG 25,000, the targets
118K and 72K, the bins by T, the first 9 gated rows per bin in the census. It is the only registration that generates or censuses the long
pool's held-out half (#147 later replays its census on the same 18 rows; see `## #147`).

**The guard.**
- `longctx gen` and `longctx census` read held-out only with `--half heldout --heldout-issue 121`. Without the issue they
  refuse, and a dev stage that carries `--heldout-issue` refuses too.
- `ablation` refuses a held-out census without `--heldout-issue 121`, a dev census with it, mixed halves, and any row whose
  id hashes (`data.half_of`) to the other half. It refuses before the model loads.
- The held-out stages (`gen-long-118-ho`, `gen-long-72-ho`, `census-long-ho`, `ablation-121-smoke`, `ablation-121`) are named
  apart from #108's and #113's, so no `.ok`, `COMMIT` or pack is shared with a development stage. No other stage carries
  `--heldout-issue` (`test_only_121s_stages_touch_the_long_pools_held_out_half`).
- One commit, refused before any model loads:
  - Every held-out plan carries `EXPECT_COMMIT`, empty in the repo. `bundle.py pin` writes a copy with the commit `pack`
    uploads. The first command of every held-out stage is `expect_commit`, which refuses an empty `EXPECT_COMMIT` or an
    upload at another commit. So the two generation sessions, run apart on two VMs, cannot run at two commits.
  - Each generation also matches the other's recorded `COMMIT` when that stage's pack is here (`same_commit_if_ran`).
    `census-long-ho` and both ablation stages match the generations' and the census's records (`same_commit_as`).

**The arms** (`ARMS=E2,E2S,E1b,E3S,A12,A16,A20`, E1 the reference):
- **E2S**: E2 (dense q8_0) with the sink and the W_recent tail in bf16, as E3S is to E3.
- **The ring C per arm** (`--ring-c A12=48,A16=64,A20=48`): A16 at C = 64 (1,024 units, 16 x 64), A12 and A20 at 48. Each
  summary records its `ring_c`; the ring VRAM, `mem_total` on both tiers, the misses, the I/O and the RAM cache (C + R) use
  the arm's own C. A row written at another C is refused on resume.

**The readout** (`ablation-121`'s report, `verdict_121` in `report.json`; refused on rows that are not held-out, without A12,
or at a ring C other than #121's):
- **Noise floor** (#105's, fail-closed): median KL(E1b) / median KL(E3S) >= 0.3 trips it. H1 is then not trusted, and not
  met, when A12's median KL is within 2x of E3S's.
- **H1:** A12 vs E3S, at least 13 wins of 18 and fewer losses than wins; with fewer than 18 rows, the one-sided sign test
  p < 0.05.
- **H2:** the median KL(A12) / KL(E2) <= 1.5; the max ring VRAM on the decision bin < 0.28125; the max NVMe-tier
  `mem_total` there <= 0.60. KL(A12) / KL(E2S) is printed beside it, not gated.
- **H3:** A12's median ring misses on the decision bin (LRU, C = 48, from step 1) <= 5.05.
- **PRIMARY** is H1, H2 and H3 together.
- **S1 and S2** are read only on a primary pass, and every line says "chosen on dev rows already seen":
  - S1: A16 at C = 64 replaces A12 on 13 of 18 (and p < 0.05), its misses <= 5.05 (units / 16), its ring VRAM < 0.28125
    and its NVMe-tier `mem_total` <= 0.60. Its 4 KiB I/O beside A12's is printed.
  - S2: A20 is non-inferior when its median KL / A12 <= 1.10 and the one-sided sign test of A12 beating A20 has p >= 0.05.
- **Reported, never gated:** io_bytes_per_token (and at 4 KiB), p95 / p99 per bin, the RAM-cache table (R = 80 / 144 / 208,
  exclusive and inclusive), and h = median (KL(A12) - KL(E2S)) / KL(A12) per bin.
- **A deviation from the issue: b is not computed.** #121 asks for h and b against E2S. b = median (KL(A12) - KL(A19)) /
  (KL(A12) - KL(E2S)) needs A19 (3x the refine budget), which is not one of #121's arms. The readout prints h and says so for
  b (`verdict_121`'s `diagnostics`).

**The plans**, each one A100 session through the colab80 stand-in. The two generation plans can run at once on two accounts:
- `plan-long-gen-118-ho.json`: preflight, setup, `gen-long-118-ho`.
- `plan-long-gen-72-ho.json`: preflight, setup, `gen-long-72-ho`.
- `plan-long-121.json`: preflight, setup, `census-long-ho`, `ablation-121-smoke`, `ablation-121`. It restores only the two
  held-out generation packs; nothing from a development pull.

```sh
uv run python colab/bundle.py pack --out C:/Strata-exp/dkv-p1a/bundle
# 0. pin all three plans to the commit just packed (a clean HEAD; pack refuses a dirty harness)
C=$(git rev-parse HEAD)
uv run python colab/bundle.py pin --plan colab/plan-long-gen-118-ho.json --commit $C \
  --write C:/Strata-exp/dkv-p1a/plan-long-gen-118-ho-pinned.json
uv run python colab/bundle.py pin --plan colab/plan-long-gen-72-ho.json --commit $C \
  --write C:/Strata-exp/dkv-p1a/plan-long-gen-72-ho-pinned.json
uv run python colab/bundle.py pin --plan colab/plan-long-121.json --commit $C \
  --write C:/Strata-exp/dkv-p1a/plan-long-121-pinned.json
# 1. each target in its own session, in parallel (each plan's "local": run-long-gen-118-ho-1, run-long-gen-72-ho-1)
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-long-gen-118-ho-pinned.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-long-gen-72-ho-pinned.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
# 2. a target cut before 9 gated rows landed in its bin: its pinned plan again, from its own earlier pulls (oldest first)
uv run python colab/bundle.py resume-plan --plan C:/Strata-exp/dkv-p1a/plan-long-gen-118-ho-pinned.json \
  --pulled C:/Strata-exp/dkv-p1a/run-long-gen-118-ho-1 \
  --local C:/Strata-exp/dkv-p1a/run-long-gen-118-ho-2 --write C:/Strata-exp/dkv-p1a/plan-run-long-gen-118-ho-2.json
# 3. both targets finished: the held-out census and the ablation, from both held-out generation pulls only
uv run python colab/bundle.py resume-plan --plan C:/Strata-exp/dkv-p1a/plan-long-121-pinned.json \
  --pulled C:/Strata-exp/dkv-p1a/run-long-gen-118-ho-1 C:/Strata-exp/dkv-p1a/run-long-gen-72-ho-1 \
  --local C:/Strata-exp/dkv-p1a/run-long-121-1 --write C:/Strata-exp/dkv-p1a/plan-run-long-121-1.json
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-run-long-121-1.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
# 4. a session cut inside ablation-121: the same pinned plan again, its own pull added last (rows written are kept)
uv run python colab/bundle.py resume-plan --plan C:/Strata-exp/dkv-p1a/plan-long-121-pinned.json \
  --pulled C:/Strata-exp/dkv-p1a/run-long-gen-118-ho-1 C:/Strata-exp/dkv-p1a/run-long-gen-72-ho-1 \
  C:/Strata-exp/dkv-p1a/run-long-121-1 \
  --local C:/Strata-exp/dkv-p1a/run-long-121-2 --write C:/Strata-exp/dkv-p1a/plan-run-long-121-2.json
```

All harness changes must be committed before step 0. A plan run unpinned, or pinned to another commit than the upload,
stops at its first held-out stage before anything loads. `resume-plan` keeps the pin of the plan it copies.

**A100 estimate**, from #113's run-t1131d (measured, `  <arm> seconds=` per arm). There a decision row took about 615 s
(604-624 s) for 10 decodes, and a context row 506-522 s. Per arm on a decision row: prefill 27-29 s, E1 31, E1b 31, E2 37,
A12 66, A16 81-82, A20 66. E3S is about 36 s (run-labl1a: 190 s a decision row for E3S, E1b and A12). E2S is not measured:
37 s like E2 up to 66 s like A12. #121 has 8 decodes (E1 + 7 arms):
- decision row 414-443 s; context row about 0.84 of it (#113's ratio), 347-372 s;
- 18 rows: 114-122 min; the report about 2 min (the ring simulations at C and C + R).
- A16 at C = 64 against 48 changes only the ring simulation, not the replay.

| plan | stage | estimate | budget_min |
|---|---|---|---|
| all | preflight | < 1 min | 5 |
| all | setup | 4 min | 60 |
| gen-118-ho | gen-long-118-ho | about 56 min (#108's gen-long-118) | 165 |
| gen-72-ho | gen-long-72-ho | about 90 min (#108's gen-long-72) | 165 |
| 121 | census-long-ho | about 1 min (CPU) | 5 |
| 121 | ablation-121-smoke | 8-9 min: one decision row (414-443 s) and the prefill check (about 45 s) | 15 |
| 121 | ablation-121 | 116-124 min: 18 rows and the report | 145 |

- Every plan: max_minutes 240 (the stage budgets 230 plus 10), max_cu 52.4 (240 / 60 x 13.1).
- The estimates: gen-118-ho about 61 min (13 CU), gen-72-ho about 95 min (21 CU), plan-long-121 128-138 min (28-30 CU).
  The ablation fits one session with about 100 min of margin, so it is not split by bin. A cut is a resume by row.
- The held-out rows are other questions: their lengths, and so the generation times, may differ from #108's dev rows.

## #131 the late refine and the 5-bit residual on A16 (dev rows)

Registered on #131 before any run. The rows are the 15 #113 dev rows that `ablation-113` finished
(`ablation.DEV_ROWS_131`, run-t1131d), passed as `--ids` against the same census (`census-long`, restored from run-t1131d).
A16 and its three variants run at ring C = 64, which is 1,024 units. The held-out half is never read.

**The arms** (`phase1a/ablation.py`):
- **A16L**: A16 with the late refine. A selected unit that is not in the layer's ring is attended from the k3v3 shadow on
  that step. It then enters the ring and is attended at q8_0 from the next step on.
  - The ring is an LRU of unit keys, updated as `cache_sim.lru_misses`, so the late counts are the LRU misses of the arm's
    own selection log.
  - Step 0's ring is empty, so every unit is late there. This is the issue's worst case: no prefetch.
- **A16R**: A16 with A20's 5-bit residual (`quant.residual_refine`) in place of the q8_0 refine.
  - A unit costs 5,120 B (8,192 B at 4 KiB).
- **A16LR**: both.
- **Comparators:** A16; E2 (plain q8_0) and E3 (plain q4_0) are primary; E2S and E3S are the secondary, harder bar.
- **Logs per late arm:**
  - `late_<arm>`: the late units, `[steps, layers]`.
  - `late_mass_<arm>`: the final pass's attention weight on the late rows, per query head, `[steps, layers, heads]`.
  - The summary's `late` holds the steps with a late unit, the KL on those steps and on all steps, and the late mass
    median and p99. The units and the mass are also given from step 1 (`_1`), because step 0's ring is cold.

**The readout** (`verdict_131`, in `ablation-131`'s report):
- **L:** median KL / E2 (plain q8_0) <= 1.5, median KL / A16 <= 1.10, and A16 beating A16L on at most 10 of 15 rows.
  The pre-run amendment (2026-12-06, `docs/measurement-strictness.md`) made E2 the bar; KL / E2S is the secondary bar,
  reported in each rule and never gated.
- **R:** the last two for A16R.
- **LR:** read under L's rule only when L and R both pass.
- The one-sided sign test of A16 beating each arm is reported, not gated. At another n the bars do not move.
- The table prints KL / E2, KL / E3, KL / E2S, KL / A16, the median top-1 flip rate, VRAM only, `mem_total` on both
  tiers, `ssd_frac`, the ring misses and the I/O per token.

**Eq. 8** (`ablation.eq8`, CPU only): StrataFlux's correction equals the mixed dense softmax on the tiny model's rows and at
logits far above 88. In fp32 the literal form subtracts the refined rows' shadow terms from Z_s. When the corrected normaliser
falls to about fp32 epsilon × Z_s, only rounding is left. That happens when the refined rows held nearly all the shadow mass
and the refine lowers their logits; the test case halves them, and the error is 3e5. The direct form, which sums the
non-refined rows masked, is exact there.

**The plan** (`plan-long-131.json`, one A100 session): preflight, setup, census-long (restored), `ablation-131-smoke`,
`ablation-131`. `ARMS=E2,E3,E2S,E3S,A16,A16L,A16R,A16LR`.
- #135: E2 (q8_0) and E3 (q4_0, the sink and the tail too) are the plain dense arms. E2 is L's and LR's bar; E3 gives the
  same-row ratio A16 / E3 (`standard_135` and the readout's table). Each arm's top-1 flip rate per question is in
  `flip_rate`. E3 and the flip rate are reported only.
- StrataFlux's KL convention (App. A): per question, KL over the bf16 reference's top 1,024 tokens plus one "other"
  bucket (`kl_top1024`, `ablation.kl_topk`). Reported only, never gated.
- Both #131 stages carry `EXPECT_COMMIT`, empty in the repo, and refuse an unpinned plan (`expect_commit`).
- Pin the plan to the commit you pack. A squash merge changes the SHA, so pin the HEAD of the checkout that was packed.

```sh
uv run python colab/bundle.py pack --out C:/Strata-exp/dkv-p1a/bundle
C=$(git rev-parse HEAD)
uv run python colab/bundle.py pin --plan colab/plan-long-131.json --commit $C \
  --write C:/Strata-exp/dkv-p1a/plan-long-131-pinned.json
uv run python colab/bundle.py resume-plan --plan C:/Strata-exp/dkv-p1a/plan-long-131-pinned.json \
  --pulled C:/Strata-exp/dkv-p1a/run-g1181b C:/Strata-exp/dkv-p1a/run-g721c C:/Strata-exp/dkv-p1a/run-t1131d \
  --local C:/Strata-exp/dkv-p1a/run-long-131-1 --write C:/Strata-exp/dkv-p1a/plan-run-long-131-1.json
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-run-long-131-1.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
# a session cut inside ablation-131: the same pinned plan again, its own pull added last (rows written are kept)
uv run python colab/bundle.py resume-plan --plan C:/Strata-exp/dkv-p1a/plan-long-131-pinned.json \
  --pulled C:/Strata-exp/dkv-p1a/run-g1181b C:/Strata-exp/dkv-p1a/run-g721c C:/Strata-exp/dkv-p1a/run-t1131d \
  C:/Strata-exp/dkv-p1a/run-long-131-1 \
  --local C:/Strata-exp/dkv-p1a/run-long-131-2 --write C:/Strata-exp/dkv-p1a/plan-run-long-131-2.json
```

**A100 estimate** (#113's run-t1131d, measured per row: prefill 27 s, E1 31 s, E2 37 s, A16 81 s, A12 66 s):
- 6 arms at about A16's 81 s, plus E2 and E3 at about 30-37 s each, the prefill and E1: about 610 s a row.
- 15 rows take about 150 min. `ablation-131` has 155 min; setup has 50, since run-t1131d's took about 7.
- The smoke prints each arm's `seconds=`; read it before the run.
- A cut is a resume by row.

## #132: StrataFlux's arms (KVarN shadow, nested +4/+4 refine) on #113's 15 dev rows

**The arms** (`phase1a/ablation.py`, registered on #132 before any run; KVarN in `phase1a/kvarn.py`):
- **SF22 / SF33:** a KVarN 2/2 or 3/3 shadow of the eligible tokens, tiled in 128-token groups from the arm's sink (the last
  partial group from the overlapping tile of the last 128 tokens, `kvarn.decode_span`). The first 128 tokens stay bf16.
  Each step selects 1/128 of the 2-token groups per KV head (fixed at the window end), scored by the max over the GQA
  query heads of the softmax against the resident keys (Eq. 7, `unit_select(agg='max')`). The selected groups are attended
  at the nested refine: each code's interval split into 16 sub-intervals, the refined value its middle (`refine='nest4'`).
- **SF22-B:** SF22 at A16's budget, 2,048 tokens per KV head.
- **SFA16** (Amendment 1): KVarN 3/3 with A16's sink 64, tail 1,024 and 16-token units per KV head, at ring C 64.
- The replay never quantises a decoded token, so SF22, SF33 and SF22-B keep a bf16 tail of W_recent 640 (the 512 decode
  steps plus one group), not StrataFlux's 128-token block. It is counted in their VRAM, as every arm's tail is.
- **Memory** as registered: VRAM = (2.25 or 3.25 x eligible + 16 x bf16 tokens) / (16 T), with no staging term (SFA16 adds
  its ring of 64 pages at 4 bits); RAM = 4 bits per eligible token. The release's fp16 metadata would be 0.3125 (K) and
  0.25 (V) bits a value (`kvarn.meta_bits`), not counted.
- **SF33:** KVarN at 3/3 has no published KVarN result (the paper and the release validate k4v2 and 2/2).

**The readout** (`verdict_132`, in `ablation-132`'s report):
- **Each SF arm passes** on median KL / E2 <= 1.5, VRAM max < 0.28125 and mem_total max <= 0.60 (RAM counted).
- **SFA16's secondary target** stays on E2S: median KL / E2S <= 1.05, KL / A16 < 1, and A16 beating it on at most 5 rows.
- Any pass: a speed slice next. None: the KL gap against A16 is recorded and A16 stays. Fewer than 15 rows is `partial`.
- The table prints KL / E2, KL / E3, KL / E2S, KL / A16, the flip rate, VRAM only, `mem_total` on both tiers; the report
  adds the top-1,024 KL per question (`kl_top1024`).

**The plan** (`plan-long-132.json`, one A100 session): preflight, setup, census-long (restored), `ablation-132-smoke`,
`ablation-132`. `ARMS=E2,E3,E2S,E3S,A16,SF22,SF33,SF22-B,SFA16`. Both #132 stages carry `EXPECT_COMMIT` and refuse an
unpinned plan.

```sh
uv run python colab/bundle.py pack --out C:/Strata-exp/dkv-p1a/bundle
C=$(git rev-parse HEAD)
uv run python colab/bundle.py pin --plan colab/plan-long-132.json --commit $C \
  --write C:/Strata-exp/dkv-p1a/plan-long-132-pinned.json
uv run python colab/bundle.py resume-plan --plan C:/Strata-exp/dkv-p1a/plan-long-132-pinned.json \
  --pulled C:/Strata-exp/dkv-p1a/run-g1181b C:/Strata-exp/dkv-p1a/run-g721c C:/Strata-exp/dkv-p1a/run-t1131d \
  --local C:/Strata-exp/dkv-p1a/run-long-132-1 --write C:/Strata-exp/dkv-p1a/plan-run-long-132-1.json
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-run-long-132-1.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
# a session cut inside ablation-132: the same pinned plan again, its own pull added last (rows written are kept)
uv run python colab/bundle.py resume-plan --plan C:/Strata-exp/dkv-p1a/plan-long-132-pinned.json \
  --pulled C:/Strata-exp/dkv-p1a/run-g1181b C:/Strata-exp/dkv-p1a/run-g721c C:/Strata-exp/dkv-p1a/run-t1131d \
  C:/Strata-exp/dkv-p1a/run-long-132-1 \
  --local C:/Strata-exp/dkv-p1a/run-long-132-2 --write C:/Strata-exp/dkv-p1a/plan-run-long-132-2.json
```

**A100 estimate** (run-t1131d per row: prefill 27-30 s, E1 31 s, E2 37 s, A16 81-85 s):
- E2, E3, E2S and E3S at about 30-37 s each, A16 and the four SF arms at about A16's 85 s, the prefill and E1: about 650 s a
  row; the KVarN encode (Sinkhorn per 128-token tile, once per arm and row) is not measured.
- 15 rows take about 163 min. `ablation-132` has 165 min; setup has 40, since run-t1131d's took about 7.
- The smoke prints each arm's `seconds=`; read it before the run. A cut is a resume by row.

## #137: RULER task accuracy with free-running decode (E1, E2, E3, A16, SFA16)

**The rule** is registered on #137 (c7452164668) with Amendments 1-4, before any main row ran. Amendment 2 replaces
Amendment 1's addendum; Amendment 4 adds `SFA16` (#147's picked design point) beside `A16`. The harness is
`phase1a/ruler.py`; the decode is `arms.free_decode`.

**The data:**
- `lighteval/RULER-65536-Qwen-3` and `lighteval/RULER-131072-Qwen-3` at pinned revisions. Each of the 8 parquets has its
  sha256 checked by `setup` (`RULER=1`).
- Splits: niah_single_2, niah_multikey_2, niah_multikey_3 and vt, all 500 rows each.
- Each row is put in Qwen3.5's non-thinking chat format (Amendment 3, `ruler.chat`), as RULER formats chat models:
  - the user turn holds the text up to the answer prefix;
  - the assistant turn opens with an empty think block, then the answer prefix.
  - The first smoke used the raw text (2026-12-06). It stopped because E1 opened `<think>`.
- With the Qwen3.5 tokenizer, rows 0-23 and 400-403 measure, as raw text (before the chat format), 64,734-68,023 tokens
  and 130,466-136,378 tokens; the chat format adds about 12 tokens a row. The readout names the sets "RULER-65K set
  (65–68K)" and "RULER-131K set (≈ 136K)".
- `LONG_T_MAX` does not gate this path.

**One item:**
- The prefill runs over [0, L − K), once, in exact bf16.
- Each arm then decodes free-running. The last K = 110 prompt tokens are teacher-forced through the arm, then the arm
  continues greedy to an EOS id or `max_new`.
- K = 110 has three parts:
  - 98, the longest question suffix (from the last question marker) over all 4,000 rows of the four splits, measured
    with the Qwen3.5 tokenizer on the raw text;
  - the 9-token chat tail (`ruler.CHAT_POST`);
  - a 3-token margin.
- A longer suffix is refused.
- An item is right when every reference is in the answer (string_match_all = 1, Amendment 2). Accuracy is the mean
  string_match_all x 100.
- A capped answer is scored by substring like any other (Amendment 2). A right answer followed by run-on text stays right.
- `A16` and `SFA16`'s ring misses at C 64 are counted from their selection logs, not simulated.

**The rows:**
- The smoke uses rows 300-303 (Amendment 2), the pilot 400-403 and the main run 0..N−1. The three sets are disjoint.
- `A16` and `SFA16` are refused on any pilot row and in the pilot stage.

**The stages:**
- `ruler-137-smoke`: the longest smoke row of the 131K set first.
  - It runs the prefill check, then all four arms, and prints each arm's seconds and the peak.
  - It writes no score.
  - E1 opening `<think>` stops the run (exit 3).
  - It logs whether E1 emitted EOS (`smoke: E1 emitted EOS: yes / no`).
- `ruler-137-pilot`: E1 runs first on 2 rows per task per length.
  - A task with 0 of those 4 right is dropped.
  - The others run E1, E2 and E3 on all 8 pilot rows. A task with E1 right on fewer than 25% of them is dropped.
  - `pilot.json` freezes the kept tasks, r, gap3 (surviving tasks only) and the main `max_new` = min(256, max(64, 2 x E1's
    longest pilot answer up to its first newline)) (Amendment 2).
  - A capped pilot answer is re-run once at 4x. It is then scored like any other.
- `ruler-137`: the main run over the kept tasks, round-robin over row x length x task, resumable.
  - It needs the smoke's and the pilot's packs. A missing `smoke.json` or `pilot.json` stops it with a message.
  - It stops (exit 3) if the smoke's seconds project it past 220 min at the pilot's `max_new` (Amendment 4: raised from 180
    for the fifth arm `SFA16`'s worst-case 136K projection; stage budget stays 195 min and resumes item by item).
  - `verdict_137` reads only main rows below N; rows left by a run at a larger N are ignored.
  - Then `verdict_137` runs for each DKV arm (`A16`, `SFA16`):
    - H1: `loss` <= max(2, ceil(N_main r / 2)).
    - H2: net win over E3 > 0 when gap3 >= 2, else >= 0.
    - A cut run reads `partial`.

**The plans** (A100 80 GB only, `MIN_MIB` 70000, both pinned):
- `plan-ruler-137-pilot.json`: smoke and pilot, 115 min.
- `plan-ruler-137.json`: the main run and its report, 230 min.

Between the two, record the pilot's drops, r, gap3 and `max_new` on #137.

```sh
uv run python colab/bundle.py pack --out C:/Strata-exp/dkv-p1a/bundle
C=$(git rev-parse HEAD)
uv run python colab/bundle.py pin --plan colab/plan-ruler-137-pilot.json --commit $C \
  --write C:/Strata-exp/dkv-p1a/plan-ruler-137-pilot-pinned.json
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-ruler-137-pilot-pinned.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
# after the pilot is recorded on #137: the main run, the pilot session's packs restored
uv run python colab/bundle.py pin --plan colab/plan-ruler-137.json --commit $C \
  --write C:/Strata-exp/dkv-p1a/plan-ruler-137-pinned.json
uv run python colab/bundle.py resume-plan --plan C:/Strata-exp/dkv-p1a/plan-ruler-137-pinned.json \
  --pulled C:/Strata-exp/dkv-p1a/run-ruler-137-pilot-1 \
  --local C:/Strata-exp/dkv-p1a/run-ruler-137-1 --write C:/Strata-exp/dkv-p1a/plan-run-ruler-137-1.json
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-run-ruler-137-1.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
```

**A100 estimate.** Per-step times are measured (run-t1131d: E1 60 ms, E2 72 ms, A16 130-165 ms; prefill 27-30 s at about
125K). The per-item figures are computed from them:
- About 80-100 s per item for all four arms at about 136K tokens, and 50-60 s at 65-68K. The peak is about 45 GB.
- The pilot takes about 30 min.
- The main run takes about 116 min at N = 12 and `max_new` 64.
- A larger `max_new` from the pilot raises the main run's time. The projection then stops it before any row runs.

## #146: length diagnostics (wsh, cov, bias, truncate)

**Offline diagnostics, no new arm and no gate.** They feed #146's two fast cuts: D2 (does the refined share of attention
fall with T?) and D1 (how large is the Jensen bias of the shadow keys?). Only the survivors are registered as arms, each
with its rule on #146 before any run.

**The logs** (`--log-146`, the A16 family: A16, A16L, A16R, A16LR, SFA16), float16 [512 steps, layers] in the row npz:
- `wsh_<arm>`: the arm's own final-pass mass on the shadow-served eligible tokens (not the sink, not the bf16 tail, not a
  refined unit; a late unit's rows are shadow-served), mean over query heads. The w in w + w(1 - w)b.
- `cov_<arm>`: per KV head, the selection mass (`mix` weights summed over the head's query group) on the selected units,
  over the eligible mass; mean over KV heads.
- `bias_<arm>`: the Jensen bias b = log E[exp(scaling q·δ)], δ uniform within each key's rounding step. It is weighted by
  the final mass over the shadow-served tokens, then averaged over query heads. k3v3 uses the exact log-sinh form on the
  per-(page, channel) steps. SFA16 uses the second-order form on KVarN's steps in its rotated domain.

**The truncation** (`--truncate N`): each row keeps its first `sink` tokens and the last N − sink up to the window end, so
the 512-token window and its question are unchanged. E1 and every arm replay the same N tokens. The row JSON's window is
the replayed one, with `truncate`, the row's true T (`t_full`) and `prompt_kept`: the user-turn tokens kept before the
assistant turn (the question is at their end). A cut at or past the assistant turn is refused. A row is never resumed at
another N.

**What a truncated replay is not** (PR #148 review):
- At 32K and 64K the model sees a different context than the one the trace was generated with: most of the document is
  gone, while the trace that was written from it is kept. KL is still against E1 at the same length, on the same tokens,
  so the comparison is fair, but it is not the trace's own context.
- 32K takes the one-shot prefill path (a prefill of 32,256 tokens, at most arms.PREFILL_CHUNK_ABOVE = 49,152); 64K and
  full length take the chunked one. #108's prefill check holds the two to tolerance, but the lengths do not share a path.
- The stage runs shortest first, so a cut stage loses the full-length runs, not the short ones. The stage resumes row by
  row and length by length.

**The stage** `diag-146` runs on #113's 15 dev rows only, never held-out. E1 (the reference), E2 and A16 at C = 64 run
with `--log-146`, at 32K, 64K and full length. Each length goes in its own folder (`t32768`, `t65536`, `full`), shortest
first. It prints `seconds=` per row and phase, and writes no readout.

**The plan** `plan-diag-146.json` (A100 80 GB, `MIN_MIB` 70000, 195 min) restores #113's census pack. It is pinned:
`pin` writes the commit into every stage's `EXPECT_COMMIT`. Its
`_comment` holds the budget estimate: about 123 min for the stage, from run-t1131d's per-step seconds, every row taken at
125K. The `--log-146` pass is not measured; its 5 min is an estimate.

```sh
uv run python colab/bundle.py pack --out C:/Strata-exp/dkv-p1a/bundle
C=$(git rev-parse HEAD)
uv run python colab/bundle.py pin --plan colab/plan-diag-146.json --commit $C \
  --write C:/Strata-exp/dkv-p1a/plan-diag-146-pinned.json
uv run python colab/bundle.py resume-plan --plan C:/Strata-exp/dkv-p1a/plan-diag-146-pinned.json \
  --pulled C:/Strata-exp/dkv-p1a/run-g1181b C:/Strata-exp/dkv-p1a/run-g721c C:/Strata-exp/dkv-p1a/run-t1131d \
  --local C:/Strata-exp/dkv-p1a/run-diag-146-1 --write C:/Strata-exp/dkv-p1a/plan-run-diag-146-1.json
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-run-diag-146-1.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
```

## #147: A16R's held-out confirmation (#121's 18 held-out rows)

**The rule** is registered on #147 before any run, and amended once before any run (Amendment 1). A16R (A16 with A20's
5-bit residual in place of the q8_0 refine) was adopted on #113's dev rows (#131's rule R); #132 passed SFA16 (KVarN 3/3
with the nested +4 refine at A16's units) on the same rows at the same KL. One held-out run decides between them.
- Rows: #121's 18 held-out rows (`HELDOUT_ROWS_121`, the gate_ids of run-h1211c's held-out census), no other row.
- Arms: E2, E3, E2S, A16, A16R and SFA16 at ring C = 64, in one run, so A16 is re-measured under the same harness and build.
- Each candidate (A16R, SFA16) is confirmed on its own when all three hold against same-run A16 (`verdict_147`): median
  KL / E2 <= 1.5; median KL / A16 <= 1.10; A16 beats it on at most 12 of 18 rows (#131's 10 of 15 at n = 18). Below 18
  rows the readout is partial, the bars do not move and nothing is picked.
- **The pick** (`pick_147`), among the confirmed candidates, by this order and not by held-out KL (KL ties sit inside
  #132's run-to-run noise): 1. the lower mem_total with the refine store in RAM, scale metadata counted (`META_BITS_132`
  for SFA16's KVarN fp16 scales; k3v3 already counts its own); 2. the lower raw refine bytes per token (the read units'
  own bytes x reads, not 4 KiB sectors); 3. the lower VRAM, metadata counted. None confirmed: A16 stays the design point.
  The readout prints the pick and each candidate's three order values.
- Reported, not gated: KL / E3, KL / E2S, the top-1 flip, p99 KL, VRAM, mem_total with the refine store in RAM and on
  NVMe, and I/O per token, raw beside the 4 KiB sector figure. The readout also states A16R's dev-vs-held-out gap against
  #131's dev readout.
- **The fast cut** (`--fast-cut-147`), per candidate, checked once: after the first 6 rows in run order (`HELDOUT_ROWS_121`'s
  order, not the id order the summaries are read in), a median KL / A16 over 1.25 drops that candidate. A drop is
  permanent and the candidate is never picked; later rows neither drop nor restore one. Both dropped stops the run (exit 3,
  STOP written, fail-closed). Pull, then root-cause.

**The held-out guard.** `--heldout-issue 147` replays #121's held-out census under #121's half rule (held-out only, never
dev rows), and `check_registration` holds the census's gate_ids to `HELDOUT_ROWS_121` and every id read to those 18, before
any model loads. Generation and the census CLI still take #121's registration alone.

**The stages** (pinned): `ablation-147-smoke` runs the prefill check, then E1 and the arms on the longest held-out row,
printing each arm's `seconds=` and the peak. `ablation-147` runs the 18 rows, resumable, then the readout. The plan
`plan-ablation-147.json` (A100 80 GB, `MIN_MIB` 70000, 215 min) restores #121's held-out packs: both generations (the
token files) and the census. It is pinned: `pin` writes the commit into every stage's `EXPECT_COMMIT`. Its `_comment`
holds the budget estimate from #131's per-arm seconds: about 93 min for the 18 rows, plus about 26 min for SFA16 (87 s a
row, #132's smoke).

```sh
uv run python colab/bundle.py pack --out C:/Strata-exp/dkv-p1a/bundle
C=$(git rev-parse HEAD)
uv run python colab/bundle.py pin --plan colab/plan-ablation-147.json --commit $C \
  --write C:/Strata-exp/dkv-p1a/plan-ablation-147-pinned.json
uv run python colab/bundle.py resume-plan --plan C:/Strata-exp/dkv-p1a/plan-ablation-147-pinned.json \
  --pulled C:/Strata-exp/dkv-p1a/run-h18r1b C:/Strata-exp/dkv-p1a/run-h721a C:/Strata-exp/dkv-p1a/run-h1211c \
  --local C:/Strata-exp/dkv-p1a/run-ablation-147-1 --write C:/Strata-exp/dkv-p1a/plan-run-ablation-147-1.json
python D:/Github/mip-research/scripts/colab/session_driver.py C:/Strata-exp/dkv-p1a/plan-run-ablation-147-1.json \
  --colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd
```
