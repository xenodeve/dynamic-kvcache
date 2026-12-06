#!/usr/bin/env bash
# DKV Phase -1A (#48; slices 3-7) on Colab, the VM side, run stage by stage by MIP's driver
# (mip-research scripts/colab/session_driver.py + vm_stages.py; colab/plan-a100.json, colab/plan-l4.json, colab/README.md).
#   bash vm.sh <stage>   stages: preflight | setup | smoke | budget | gen-dev | cont-dev | census-dev | gen-heldout |
#                        cont-heldout | census-heldout | replay-dev | dev-read | replay-heldout | report | reread |
#                        ablation-smoke | ablation | gen-long-pilot | gen-long-118 | gen-long-72 | census-long |
#                        ablation-long-smoke | ablation-long | ablation-113-smoke | ablation-113 | ... |
#                        ruler-137-smoke | ruler-137-pilot | ruler-137
# #137: RULER with free-running decode on an A100 80 GB, two pinned sessions: plan-ruler-137-pilot.json (the smoke and
# the pilot), then plan-ruler-137.json (the main run and verdict_137), so the pilot's drops are recorded on the issue
# in between. RULER=1 makes setup fetch the 8 pinned RULER parquets (every later stage is offline).
# #108: the long-context pool (LongBench v2, development rows only) on an A100 80 GB, each plan one VM session (<= 240 min):
# plan-long-pilot.json the pilot; plan-long-gen-118.json and plan-long-gen-72.json one target each (CAP_LONG required);
# plan-long-abl.json the long census and the ablation from both packs. LONGBENCH=1 makes setup assert LongBench v2 too.
# #113: plan-long-113.json, A12's refinements on the same rows, from #108's generation and census packs (its own stages).
# #91: both halves are generated on an A100 80 GB (plan-a100.json, batch 40); each half's capped non-loop rows are continued
# to CONT_CAP with their own seed (cont-*) before its census. The replay, the reading and the re-read run on an L4
# (plan-l4.json) from the A100's packs; records keep their generation card.
# #99: the root-cause ablation (plan-ablation.json, L4) replays the 18 registered development gate rows from the A100's
# development packs, restored by setup; it has no smoke of the run's own (that one generates), so no timing.txt and no gate.
# #84, as #91 leaves it: development is replayed and read (dev-read) before held-out is replayed; E3 leading E4 there stops
# the run (exit 3). Generating held-out no longer waits for that reading.
# Plan: docs/superpowers/plans/2026-12-03-phase-1a-trace-replay.md (C4, D, E, G and section I's implementation calls).
# Exit codes: 0 passed; 3 a deliberate stop (a plan stop condition; its reason in $OUT/<stage>/STOP); anything else, 1.
# Every stage runs only when the stages it needs wrote their .ok (`need`; this session's, or restored from an earlier
# session's packs): the runner starts the next stage after a budget cut, so .ok is the only gate. A long stage checks its own
# projection at its start (`gate`) and stops (3) rather than start a stage it cannot finish; its outputs are written as
# produced, so the next session resumes them (setup restores the packs).
# Lessons kept from DKV P1/P2 (C:/Strata-exp/dkv-p1/p1-hf16k2, p2/long-colab2): flat uploads (setup unpacks them); every
# stage writes only into $OUT/<stage>/ and the model and caches ($W) never into $OUT; LD_LIBRARY_PATH is never
# overwritten (this bundle adds no library to it); grep -a, never strings; a non-vacuous smoke through every path first;
# calibration (teacher-forced E1 against generate on real questions); sha checks with MATCH / MISMATCH / MISSING printed
# apart; budgets from this session's measured times; each output saved as it is produced; one GPU job at a time (every
# command in the foreground). On Colab there is no shared engine lock (research.md §6 is for this PC's two cards): the VM's
# card runs nothing else.
set -uo pipefail
STAGE=$1
W=/content/dkv; OUT=/content/dkv-out; P=/content
PKG=$W/pkg                                     # the harness, unpacked from the flat upload
O=$OUT/$STAGE
mkdir -p $W $O; cd $W
export PYTHONPATH=$PKG${PYTHONPATH:+:$PYTHONPATH}
export HF_HOME=$W/hf                           # the model and datasets: big, outside $OUT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # #76: the growing cache fragmented the allocator (4.29 GiB stranded)
case $STAGE in preflight|setup) ;; *) export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 ;; esac   # setup downloaded everything
CARD=${CARD:?the plan sets CARD}; BATCH=${BATCH:?the plan sets BATCH}; FIT=${FIT:?the plan sets FIT (all or stage)}
CONT_BATCH=${CONT_BATCH:?the plan sets CONT_BATCH (#91: fixed per card)}
MIN_MIB=${MIN_MIB:-}                           # #91: the plan's memory floor in MiB (an A100 40 GB passes card-match A100)
SMOKE_CAP=${SMOKE_CAP:-4096}   # > SINK + W_RECENT + (M + 1) P + WINDOW = 3,712, so the smoke's windows select (checked there)
BUNDLE="python3 -m colab.bundle"; PF="python3 -m colab.preflight"
CENSUS="python3 -m phase1a.census"; REPLAY="python3 -m phase1a.replay"
REPORT="python3 -m phase1a.report"; ABLATION="python3 -m phase1a.ablation"; LONGCTX="python3 -m phase1a.longctx"
RULER_CLI="python3 -m phase1a.ruler"
TIMING=$OUT/smoke/timing.txt                   # measured this session; budget and every gate read it
MODEL_FILE=$W/model-path.txt                   # the pinned snapshot's folder, written by setup

COMMIT=$(python3 -c "import json; print(json.load(open('$P/MANIFEST.json'))['commit'])" 2>/dev/null) \
  || { echo "MISSING: $P/MANIFEST.json (colab/bundle.py pack writes it)"; exit 1; }
const() { python3 -c "from phase1a.constants import $1; print($1)"; }
model() { cat $MODEL_FILE; }
need() { for s in "$@"; do [ -f $OUT/$s/$s.ok ] || { echo "no $s.ok: stage $s did not finish, nothing here is run"; exit 1; }; done; }
ok() { touch $O/$STAGE.ok; echo "$STAGE ok"; exit 0; }
restored() {   # a stage finished in an earlier session (its pack restored by setup) is not run again
  [ -f $O/$STAGE.ok ] && { echo "$STAGE: finished in an earlier session (restored $STAGE.ok); nothing to run"; exit 0; }
  return 0
}
# run LOG CMD...: the command's output into LOG and the stage log; exit 3 kept as a deliberate stop, any other failure 1
run() {
  local log=$1; shift
  "$@" 2>&1 | tee -a "$log"; local rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] && return 0
  if [ "$rc" = 3 ]; then echo "$STAGE: a deliberate stop (exit 3) from: $*" | tee -a $O/STOP; exit 3; fi
  echo "$STAGE: failed (exit $rc): $*"; exit 1
}
# gate STAGE: this session's measured times against the minutes left (and the stage's own budget_min); 3 when it does not fit
gate() { run $O/budget.log $BUNDLE budget --timing $TIMING --out $OUT --batch $BATCH --cont-batch $CONT_BATCH --fit stage --stages $1; }
same_commit() {   # slice 6 and the re-read run at slice 5's recorded harness commit (plan section I, research.md §3)
  local rec; rec=$(cat $OUT/replay-dev/COMMIT 2>/dev/null) || { echo "MISSING: $OUT/replay-dev/COMMIT"; exit 1; }
  [ -n "$rec" ] || { echo "MISSING: an empty $OUT/replay-dev/COMMIT"; exit 1; }
  [ "$rec" = "$COMMIT" ] || { echo "slice 5 ran at $rec, this upload is $COMMIT: refusing (a frozen set is read once)"; exit 1; }
  echo "harness commit $COMMIT: MATCH slice 5's"
}
commit_once() {   # #99: a stage records its harness commit at its first run; a resumed run at another commit is refused
  if [ ! -e $O/COMMIT ]; then echo $COMMIT > $O/COMMIT; echo "harness commit $COMMIT: recorded for $STAGE"; return 0; fi
  local rec; rec=$(cat $O/COMMIT)
  [ -n "$rec" ] || { echo "an empty $O/COMMIT: refusing (the commit $STAGE started at is unknown)"; exit 1; }
  [ "$rec" = "$COMMIT" ] || { echo "$STAGE started at $rec, this upload is $COMMIT: refusing (one stage, one commit)"; exit 1; }
  echo "harness commit $COMMIT: MATCH $STAGE's record"
}
expect_commit() {   # #121: a held-out stage runs only at the commit its plan was pinned to (bundle.py pin), before anything
  [ -n "${EXPECT_COMMIT:-}" ] || { echo "$STAGE: EXPECT_COMMIT is unset or empty: pin the plan first (bundle.py pin); refusing"; exit 1; }
  [ "$EXPECT_COMMIT" = "$COMMIT" ] || { echo "$STAGE: pinned to $EXPECT_COMMIT, this upload is $COMMIT: refusing"; exit 1; }
  echo "harness commit $COMMIT: MATCH the pinned EXPECT_COMMIT"
}
same_commit_if_ran() {   # #121: as same_commit_as, for each stage whose COMMIT is here (restored); one not here is skipped
  local s
  for s in "$@"; do [ -e $OUT/$s/COMMIT ] && same_commit_as $s; done
  return 0
}
same_commit_as() {   # #121: a held-out stage runs at the harness commit its held-out inputs were made at (one frozen read)
  local s rec
  for s in "$@"; do
    rec=$(cat $OUT/$s/COMMIT 2>/dev/null) || { echo "MISSING: $OUT/$s/COMMIT"; exit 1; }
    [ -n "$rec" ] || { echo "MISSING: an empty $OUT/$s/COMMIT"; exit 1; }
    [ "$rec" = "$COMMIT" ] || { echo "$s ran at $rec, this upload is $COMMIT: refusing (held-out is read once, at one commit)"; exit 1; }
    echo "harness commit $COMMIT: MATCH $s's"
  done
}
# #91: which DeltaNet kernels ran, recorded per card by each GPU stage's first run; setup compares every later session on
# this card with these (another card's records are not compared)
kernels_rec() { [ -f $O/kernels-$CARD.txt ] || cp $W/kernels.txt $O/kernels-$CARD.txt; }
card_gib() { nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{print $1 / 1024}'; }   # MiB to GiB
vram_on() { nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -lms 1000 > $O/vram.csv & SMI=$!; trap 'kill $SMI 2>/dev/null' EXIT; sleep 1; }
vram_peak() { cut -d, -f2 $O/vram.csv | tr -dc '0-9\n' | sort -n | tail -1; }

case $STAGE in
preflight)   # the card, the machine, the harness: the cheapest stop of all
  nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader | tee $O/gpu.txt
  free -g | tee $O/ram.txt; df -h /content | tee $O/disk.txt; nproc | tee $O/cpus.txt
  python3 -c "import sys, torch; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())" | tee $O/torch.txt
  grep -qa "True$" $O/torch.txt || { echo "torch sees no CUDA: stop"; exit 1; }
  name=$(head -1 $O/gpu.txt | cut -d, -f1)
  python3 $P/colab-bundle.py card-match "$name" "$CARD" \
    || { echo "this plan is for $CARD (its batch size and budgets), a whole part of the GPU name: stop"; exit 1; }
  python3 $P/colab-bundle.py mem-floor "$(head -1 $O/gpu.txt)" "$MIN_MIB" \
    || { echo "this plan needs at least $MIN_MIB MiB (its batch sizes): stop"; exit 1; }
  disk=$(df -BG --output=avail /content | tail -1 | tr -dc 0-9)
  [ "$disk" -ge 40 ] || { echo "disk ${disk} GB < 40 (the checkpoint 9.3 GB, pip, datasets, outputs): stop"; exit 1; }
  # the harness: unpacked from the flat upload and checked against the manifest (a MISMATCH is fatal: the run records a commit)
  python3 $P/colab-bundle.py unpack --flat $P --pkg $PKG | tee $O/manifest.txt; [ "${PIPESTATUS[0]}" = 0 ] || exit 1
  echo "build label: $(const BUILD_LABEL) · $CARD; harness $COMMIT; batch $BATCH; cont batch $CONT_BATCH; FIT=$FIT" | tee $O/build.txt
  ok ;;
setup)
  need preflight; rm -f $O/setup.ok; t0=$(date +%s)
  $BUNDLE restore --flat $P --out $OUT | tee $O/restore.txt; [ "${PIPESTATUS[0]}" = 0 ] || exit 1
  TF=$(const TRANSFORMERS); HF_REPO=$(const HF_REPO); HF_REV=$(const HF_REV)
  tb=$(python3 -c "import torch; print(torch.__version__)")
  pip -q install "transformers==$TF" datasets > $O/pip.log 2>&1 || { echo "pip failed"; tail -20 $O/pip.log; exit 1; }
  # optional DeltaNet kernels (generation speed depends on them); --no-deps so neither can replace the VM's CUDA torch
  timeout 900 pip -q install --no-deps flash-linear-attention fla-core einops > $O/pip-fla.log 2>&1 \
    && echo "pip: flash-linear-attention + fla-core installed" || echo "pip: flash-linear-attention / fla-core NOT installed (tail $O/pip-fla.log)"
  # causal-conv1d is not installed (#78): no wheel exists for this torch / CUDA 13 / Python 3.13, its source build ran into
  # the 900 s timeout on run-dev-1, and a build that only sometimes finishes would change the kernel set between sessions.
  # The DeltaNet fast path therefore stays off: the torch fallback, fixed for the whole run (kernels-<card>.txt checks it).
  ta=$(python3 -c "import torch; print(torch.__version__)")
  [ "$tb" = "$ta" ] || { echo "pip replaced torch ($tb -> $ta): stop"; exit 1; }
  echo "torch $ta kept"
  python3 - > $O/hf-download.log 2>&1 <<PY || { echo "HF download failed"; tail -10 $O/hf-download.log; exit 1; }
from huggingface_hub import snapshot_download
p = snapshot_download('$HF_REPO', revision='$HF_REV',
                      allow_patterns=['config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
                                      'vocab.json', 'merges.txt', 'model.safetensors.index.json', '*.safetensors'])
open('$MODEL_FILE', 'w').write(p)
print(p)
PY
  [ -s $MODEL_FILE ] || { echo "MISSING: $MODEL_FILE"; exit 1; }
  # #137: the pinned RULER parquets, each sha256 checked (MATCH / MISMATCH printed); only a RULER plan asks
  if [ -n "${RULER:-}" ]; then run $O/ruler-fetch.log $RULER_CLI fetch; fi
  ( cd "$(model)" && sha256sum -- * ) | tee $O/model.sha
  # the assertions: split counts on the real datasets, a clean load, the </think> id, a generate through the kernels.
  # A kernel that installs but breaks is removed and the assertions run once more on the torch fallback.
  if ! run_assert=$($PF assert --model "$(model)" ${LONGBENCH:+--long} 2>&1); then
    echo "$run_assert" | tail -20
    echo "the assertions failed with the optional kernels; removing them and trying once more on the torch fallback"
    pip -q uninstall -y flash-linear-attention fla-core causal-conv1d > /dev/null 2>&1
    run $O/assert.log $PF assert --model "$(model)" ${LONGBENCH:+--long}
  else
    echo "$run_assert" | tee $O/assert.log
  fi
  # which DeltaNet kernels ran is part of the environment: a resumed session on this card must load the same ones (#91:
  # another card's sessions, the A100's generation for an L4's replay, are not compared)
  k=$(grep -a "^DeltaNet kernels" $O/assert.log)
  run $O/kernels.log $BUNDLE kernels --line "$k" --out $OUT --card $CARD
  echo "$k" > $W/kernels.txt
  pip list 2>/dev/null | grep -aiE "^(torch|transformers|datasets|flash-linear-attention|fla-core|causal-conv1d|triton|numpy) " | tee $O/versions.txt
  df -h /content | tail -1; echo "setup: $(( $(date +%s) - t0 )) s"
  ok ;;
smoke)   # every path, non-vacuous, on real questions with a short cap, plus the largest T; writes timing.txt
  need setup; rm -f $O/smoke.ok $TIMING; vram_on
  M=$(model); WINDOW=$(const WINDOW); MIN_GATE=$(const MIN_GATE)
  # 1. generation: the first BATCH development rows, one batch at the run's batch size, generate.main itself, each step timed
  run $O/gen.log $PF gen --model "$M" --cap $SMOKE_CAP --timing $TIMING -- --pool olympiadbench --half dev --limit $BATCH \
    --out $O --batch-size $BATCH --card $CARD
  # 2. #91: their capped non-loop rows continued 64 tokens past SMOKE_CAP, the cont stages' command ($PF gen's checked load
  #    of the snapshot, --src, CONT_BATCH, --card-gib), into $O/cont
  run $O/cont.log $PF gen --model "$M" -- --continue-capped --src $O --out $O/cont --new-cap $((SMOKE_CAP + 64)) \
    --pool olympiadbench --half dev --batch-size $CONT_BATCH --card $CARD --card-gib $(card_gib)
  # 3. the census logic on the merged records (capped rows whose window selects; refuses a vacuous smoke, or a census that
  #    holds no continued row)
  run $O/census.log $PF smoke-census --gen $O/gen --cont $O/cont/gen --cont-cap $((SMOKE_CAP + 64)) --out $O/census/olympiadbench-dev.json
  # 4. the replay CLI, all 7 arms, fail-closed (development), on two of those windows (the continued token files)
  run $O/replay.log $REPLAY --model "$M" --census $O/census/olympiadbench-dev.json --out $O/replay --card $CARD \
    --commit $COMMIT --strata capped --limit 2
  # 5. the largest T (#91: the longest prompt + CONT_CAP, the replay's): the prefill's peak under logits_to_keep=1, the
  #    first pass's batch at its full length (prompt + CAP), then all 7 arms at the largest T
  run $O/long.log $PF long --model "$M" --out $O/long --card $CARD --batch-size $BATCH --cap $(const CONT_CAP)
  # #76: any allocator OOM retry in a smoke log means the batch only fits through retries (run-dev-1 had them from T 2.6K)
  if grep -aq 'memory allocation failed with OOM' $O/*.log; then echo "STOP: the allocator retried on OOM in the smoke" > $O/STOP; exit 3; fi
  n0=$(wc -l < $O/vram.csv)                         # #91: nvidia-smi over the largest-T replay alone (the L4 pass rule)
  run $O/replay-long.log $REPLAY --model "$M" --census $O/long/census.json --out $O/long/replay --card $CARD \
    --commit $COMMIT --strata capped
  echo "replay-long nvidia-smi peak: $(tail -n +$((n0 + 1)) $O/vram.csv | cut -d, -f2 | tr -dc '0-9\n' | sort -n | tail -1) MiB" \
    | tee $O/long-vram.txt
  if [ "$CARD" = L4 ]; then   # #91: CONT_CAP was extrapolated to this T; the smoke fails closed when it does not fit
    msg=$($BUNDLE long-peak --log $O/replay-long.log --vram $O/long-vram.txt) || { echo "$msg"; echo "STOP: $msg" > $O/STOP; exit 3; }
    echo "$msg"
  fi
  grep -ah "^replay " $O/replay.log $O/replay-long.log >> $TIMING
  # 6. calibration: teacher-forced E1 against batched greedy generate on two real questions, a WINDOW-token prefix
  run $O/tf.log $PF tf --model "$M" --rows 2 --steps $WINDOW
  # 7. the report on fake summaries, and the re-read gate on its report.json (fakes that pass: not needed)
  run $O/report.log $BUNDLE fake-summaries --out $O/fake --n $MIN_GATE --commit $COMMIT --card $CARD
  run $O/report.log $REPORT --replay $O/fake --dev-replay $O/replay --out $O/fake-report
  # the dev-read CLI on the smoke's real replay directory (capped rows only: it reads no question, it checks the path)
  run $O/report.log $REPORT --exploratory-dev --replay $O/replay --out $O/dev-read
  $BUNDLE reread-needed $O/fake-report/report.json; rc=$?
  [ $rc = 1 ] || { echo "the re-read gate on passing fakes gave $rc, want 1 (not needed)"; exit 1; }
  echo "--- timing.txt"; cat $TIMING
  grep -aq "^gen " $TIMING && [ "$(grep -ac '^replay ' $TIMING)" -ge 2 ] || { echo "timing.txt lacks a gen or replay line"; exit 1; }
  echo "peak VRAM (nvidia-smi): $(vram_peak) MiB"
  ok ;;
budget)   # this plan's remaining stages from this session's times; FIT=all: all of them must fit; FIT=stage: the next one
  need smoke; rm -f $O/budget.ok
  run $O/budget.log $BUNDLE budget --timing $TIMING --out $OUT --batch $BATCH --cont-batch $CONT_BATCH --fit $FIT
  ok ;;
gen-dev)   # C4.1: the first DEV_CENSUS development rows in hash order, through the smoke-tested load and generate_rows path
  need budget; restored; rm -f $O/gen-dev.ok; vram_on
  gate gen-dev
  kernels_rec
  N=$(const DEV_CENSUS)
  run $O/gen.log $PF gen --model "$(model)" -- --pool olympiadbench --half dev --limit $N --out $O --batch-size $BATCH --card $CARD
  n=$(grep -ac . $O/gen/olympiadbench-dev.jsonl); [ "$n" = "$N" ] || { echo "$n records, want $N"; exit 1; }
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
cont-dev)   # #91: development's capped non-loop rows on to CONT_CAP with CONT_SEED, into this folder; none is a pass
  need gen-dev; restored; rm -f $O/cont-dev.ok; vram_on
  gate cont-dev
  kernels_rec
  run $O/cont.log $PF gen --model "$(model)" -- --continue-capped --src $OUT/gen-dev --out $O --new-cap $(const CONT_CAP) \
    --batch-size $CONT_BATCH --card $CARD --card-gib $(card_gib) --pool olympiadbench --half dev
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
census-dev)   # C4 on the merged records (#91): keep 1,024, fall back to 512, or stop (exit 3) before held-out
  need cont-dev; restored; rm -f $O/census-dev.ok
  run $O/census.log $CENSUS --gen $OUT/gen-dev/gen --cont $OUT/cont-dev/gen --pool olympiadbench --half dev --out $O/census
  ok ;;
gen-heldout)   # C4.5: hash order until MIN_GATE are exercised at the chosen W_recent, or the half ends
  need census-dev; restored; rm -f $O/gen-heldout.ok; vram_on
  gate gen-heldout
  kernels_rec
  run $O/gen.log $PF gen --model "$(model)" -- --pool olympiadbench --half heldout --until-exercised $(const MIN_GATE) \
    --census-dev $OUT/census-dev/census/olympiadbench-dev.json --out $O --batch-size $BATCH --card $CARD
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
cont-heldout)   # #91: held-out's capped non-loop rows on to CONT_CAP with CONT_SEED, into this folder; none is a pass
  need gen-heldout; restored; rm -f $O/cont-heldout.ok; vram_on
  gate cont-heldout
  kernels_rec
  run $O/cont.log $PF gen --model "$(model)" -- --continue-capped --src $OUT/gen-heldout --out $O --new-cap $(const CONT_CAP) \
    --batch-size $CONT_BATCH --card $CARD --card-gib $(card_gib) --pool olympiadbench --half heldout
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
census-heldout)   # the gate set on the merged records: the prefix through the MIN_GATE-th exercised row; below it, stop (3)
  need cont-heldout; restored; rm -f $O/census-heldout.ok
  mkdir -p $O/census; cp $OUT/census-dev/census/olympiadbench-dev.json $O/census/   # the CLI reads the decision there
  run $O/census.log $CENSUS --gen $OUT/gen-heldout/gen --cont $OUT/cont-heldout/gen --pool olympiadbench --half heldout \
    --out $O/census
  ok ;;
replay-dev)   # slice 5: every arm on the exercised development questions, fail-closed; records the harness commit
  need census-dev; restored; rm -f $O/replay-dev.ok; vram_on
  if [ "${FRESH_REPLAY:-0}" = 1 ]; then   # a fixed-commit rerun after a fail-closed stop (README): slice 5 starts over
    echo "FRESH_REPLAY=1: removing $O/replay, $O/COMMIT and $O/STOP"; rm -rf "${O:?}/replay" "${O:?}/COMMIT" "${O:?}/STOP"
  fi
  gate replay-dev
  kernels_rec
  # the commit is recorded once: a resumed slice 5 must continue at the commit it started at
  if [ -f $O/COMMIT ]; then same_commit; else echo $COMMIT > $O/COMMIT; fi
  C=$OUT/census-dev/census/olympiadbench-dev.json
  run $O/replay.log $REPLAY --model "$(model)" --census $C --out $O/replay --card $CARD --commit $COMMIT \
    --strata gate
  # slice 6 also replays the capped stratum, at the largest T: a few development capped rows run that path first
  run $O/replay.log $REPLAY --model "$(model)" --census $C --out $O/replay --card $CARD --commit $COMMIT \
    --strata capped --limit $(python3 -c "from colab.bundle import DEV_CAPPED; print(DEV_CAPPED)")
  echo "slice 5 ends: harness commit $COMMIT recorded for slice 6"; echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
dev-read)   # #84: G2's sign test on the exercised development questions, exploratory, not a gate. E3 leading E4 under the
  # mirrored rule writes STOP and exits 3: held-out is not replayed, and the result goes back to #41. CPU only.
  need replay-dev; restored; rm -f $O/dev-read.ok $O/STOP
  run $O/dev-read.log $REPORT --exploratory-dev --replay $OUT/replay-dev/replay --out $O
  ok ;;
replay-heldout)   # slice 6: the gate set and the capped stratum, once, at slice 5's commit
  need census-heldout replay-dev dev-read; restored; rm -f $O/replay-heldout.ok; vram_on
  same_commit
  gate replay-heldout
  kernels_rec
  run $O/replay.log $REPLAY --model "$(model)" --census $OUT/census-heldout/census/olympiadbench-heldout.json --out $O/replay \
    --card $CARD --commit $COMMIT --strata gate,capped
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
report)   # slice 7: G1-G3 and the route
  need replay-heldout; restored; rm -f $O/report.ok
  run $O/report.log $REPORT --replay $OUT/replay-heldout/replay --census $OUT/census-heldout/census/olympiadbench-heldout.json \
    --dev-replay $OUT/replay-dev/replay --out $O/report
  ok ;;
reread)   # plan G / C5: only when the main reading routes to the re-read; the AIME held-out half, read alone
  need report; restored; rm -f $O/reread.ok
  $BUNDLE reread-needed $OUT/report/report/report.json; rc=$?
  [ $rc = 1 ] && { echo "the report is conclusive: no re-read"; ok; }
  [ $rc = 0 ] || { echo "the re-read gate failed (exit $rc)"; exit 1; }
  same_commit; vram_on
  gate reread
  kernels_rec
  C=$OUT/census-dev/census/olympiadbench-dev.json
  run $O/gen.log $PF gen --model "$(model)" -- --pool aime --half heldout --until-exercised $(const MIN_GATE) --census-dev $C \
    --out $O --batch-size $BATCH --card $CARD
  # #91: its capped non-loop rows continued to CONT_CAP before its census, at this card's CONT_BATCH
  run $O/cont.log $PF gen --model "$(model)" -- --continue-capped --src $O --out $O/cont --new-cap $(const CONT_CAP) \
    --batch-size $CONT_BATCH --card $CARD --card-gib $(card_gib) --pool aime --half heldout
  mkdir -p $O/census; cp $C $O/census/
  # below MIN_GATE exercised the census decides 'unread' and exits 3: the re-read is unread, counts as not passed (G), and
  # the final report is written from that census alone, with no replay
  $CENSUS --gen $O/gen --cont $O/cont/gen --pool aime --half heldout --out $O/census 2>&1 | tee -a $O/census.log; rc=${PIPESTATUS[0]}
  RC=$O/census/aime-heldout.json
  if [ "$rc" = 3 ] && grep -aq '"decision": "unread"' $RC; then
    echo "the re-read is unread (fewer than $(const MIN_GATE) exercised): it counts as not passed; reporting without a replay"
    run $O/report.log $REPORT --replay $OUT/replay-heldout/replay --census $OUT/census-heldout/census/olympiadbench-heldout.json \
      --reread-census $RC --dev-replay $OUT/replay-dev/replay --out $O/report
  else
    [ "$rc" = 0 ] || { echo "reread: the census failed (exit $rc)"; exit 1; }
    run $O/replay.log $REPLAY --model "$(model)" --census $RC --out $O/replay --card $CARD --commit $COMMIT \
      --strata gate,capped
    run $O/report.log $REPORT --replay $OUT/replay-heldout/replay --census $OUT/census-heldout/census/olympiadbench-heldout.json \
      --reread $O/replay --reread-census $RC --dev-replay $OUT/replay-dev/replay --out $O/report
  fi
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ablation-smoke)   # #99: every ablation arm on the longest registered row (by its census window end) first: its peak
  need setup census-dev; restored; rm -f $O/ablation-smoke.ok; vram_on
  kernels_rec
  commit_once
  run $O/ablation.log $ABLATION --census $OUT/census-dev/census/olympiadbench-dev.json --card $CARD --commit $COMMIT \
    --model "$(model)" --out $O/ablation --longest ${ARMS:+--arms "$ARMS"}
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ablation)   # #99: all 18 registered rows in this stage's own folder, fail-closed and resumable, then the readout (CPU)
  need ablation-smoke; restored; rm -f $O/ablation.ok; vram_on
  kernels_rec
  commit_once
  run $O/ablation.log $ABLATION --census $OUT/census-dev/census/olympiadbench-dev.json --card $CARD --commit $COMMIT \
    --model "$(model)" --out $O/ablation ${ARMS:+--arms "$ARMS"}
  run $O/report.log $ABLATION --report $O/ablation --out $O/report
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
gen-long-pilot)   # #108: the first LONG_PILOT development rows of the 118K target in hash order, cap 131,072 - n_prompt;
  # writes and prints the pilot summary (pilot-summary.txt), from which CAP_LONG is set for gen-long-118 and gen-long-72
  need setup; restored; rm -f $O/gen-long-pilot.ok; vram_on
  kernels_rec
  run $O/gen.log $LONGCTX pilot --model "$(model)" --out $O --batch-size $BATCH --card $CARD --card-gib $(card_gib)
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
gen-long-118)   # #108: the 118K target in hash order until 9 gated rows land in the decision bin or its rows run out; one
  # session of its own (plan-long-gen-118.json), resumed by re-running that plan with its previous pull
  CAP_LONG=${CAP_LONG:?is required and has no default: set it in the plan from the pilot (#108)}
  need setup; restored; rm -f $O/gen-long-118.ok; vram_on
  kernels_rec
  run $O/gen.log $LONGCTX gen --model "$(model)" --out $O --batch-size $BATCH --card $CARD --cap-long $CAP_LONG \
    --target 118000 --card-gib $(card_gib)
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
gen-long-72)   # #108: the 72K target until 9 gated rows land in the context bin; plan-long-gen-72.json, as gen-long-118
  CAP_LONG=${CAP_LONG:?is required and has no default: set it in the plan from the pilot (#108)}
  need setup; restored; rm -f $O/gen-long-72.ok; vram_on
  kernels_rec
  run $O/gen.log $LONGCTX gen --model "$(model)" --out $O --batch-size $BATCH --card $CARD --cap-long $CAP_LONG \
    --target 72000 --card-gib $(card_gib)
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
census-long)   # #108: the long census (CPU): the gate, the bins by T = think_end, the first 9 gated rows per bin registered;
  # both targets' packs restored by setup (plan-long-abl.json)
  need gen-long-118 gen-long-72; restored; rm -f $O/census-long.ok
  run $O/census.log $LONGCTX census --gen-long $OUT/gen-long-118 $OUT/gen-long-72 --out $O/census
  ok ;;
ablation-long-smoke)   # #108: E1 and the plan's ARMS on the longest registered long row first (T up to 131,072): its peak
  # First, the prefill check (#108 PR 2): the chunked replay prefill (2,048-token chunks) against the one-shot one over the
  # row's first 16,000 tokens (7 full chunks and a ragged 1,664, a multiple of fla's 64), on this card's fla and
  # causal_conv1d kernels. Gated: k_pre and v at the first full-attention layer (<= ablation.PREFILL_CHECK_TOL) and the
  # first linear layer's recurrent state (<= PREFILL_CHECK_STATE_TOL);
  # the result in $O/ablation/prefill_check.json. A failure means the chunked prefill does not carry the DeltaNet state or the
  # chunk's K/V as the one-shot does on these kernels: it exits 3 before any replay ($O/STOP, no .ok), so ablation-long
  # (need ablation-long-smoke) cannot spend its session on a wrong prefill.
  need setup census-long; restored; rm -f $O/ablation-long-smoke.ok; vram_on
  kernels_rec
  commit_once
  run $O/ablation.log $ABLATION --census $OUT/census-long/census/longbench2-dev.json --census-ids --card $CARD --commit $COMMIT \
    --model "$(model)" --out $O/ablation --longest ${ARMS:+--arms "$ARMS"} --prefill-check 16000
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ablation-long)   # #108: the registered long rows (the census's gate_ids, up to 9 per bin), resumable; then #108's verdict
  need ablation-long-smoke; restored; rm -f $O/ablation-long.ok; vram_on
  kernels_rec
  commit_once
  run $O/ablation.log $ABLATION --census $OUT/census-long/census/longbench2-dev.json --census-ids --card $CARD --commit $COMMIT \
    --model "$(model)" --out $O/ablation ${ARMS:+--arms "$ARMS"}
  run $O/report.log $ABLATION --report $O/ablation --out $O/report
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ablation-113-smoke)   # #113: the prefill check first (as ablation-long-smoke's, on this session's kernels), then E1 and the
  # plan's ARMS on the longest registered long row: its peak, and each arm's seconds (`  <arm> seconds=`) for the run's budget
  need setup census-long; restored; rm -f $O/ablation-113-smoke.ok; vram_on
  kernels_rec
  commit_once
  run $O/ablation.log $ABLATION --census $OUT/census-long/census/longbench2-dev.json --census-ids --card $CARD --commit $COMMIT     --model "$(model)" --out $O/ablation --longest ${ARMS:+--arms "$ARMS"} --prefill-check 16000
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ablation-113)   # #113: the registered long rows (#108's census gate_ids), resumable; then #113's readout (verdict_113)
  need ablation-113-smoke; restored; rm -f $O/ablation-113.ok; vram_on
  kernels_rec
  commit_once
  run $O/ablation.log $ABLATION --census $OUT/census-long/census/longbench2-dev.json --census-ids --card $CARD --commit $COMMIT     --model "$(model)" --out $O/ablation ${ARMS:+--arms "$ARMS"}
  run $O/report.log $ABLATION --report $O/ablation --out $O/report
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
gen-long-118-ho)   # #121: #108's gen-long-118 on LongBench v2's held-out half, the one registration that reads it; its own
  # session (plan-long-gen-118-ho.json), resumed as #108's; its commit recorded, so the census and ablation run at it
  CAP_LONG=${CAP_LONG:?is required and has no default: set it in the plan (25000, as #108)}
  expect_commit
  need setup; restored; rm -f $O/gen-long-118-ho.ok
  same_commit_if_ran gen-long-72-ho
  vram_on
  kernels_rec
  commit_once
  run $O/gen.log $LONGCTX gen --model "$(model)" --out $O --batch-size $BATCH --card $CARD --cap-long $CAP_LONG \
    --target 118000 --half heldout --heldout-issue 121 --card-gib $(card_gib)
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
gen-long-72-ho)   # #121: #108's gen-long-72 on the held-out half; plan-long-gen-72-ho.json, as gen-long-118-ho
  CAP_LONG=${CAP_LONG:?is required and has no default: set it in the plan (25000, as #108)}
  expect_commit
  need setup; restored; rm -f $O/gen-long-72-ho.ok
  same_commit_if_ran gen-long-118-ho
  vram_on
  kernels_rec
  commit_once
  run $O/gen.log $LONGCTX gen --model "$(model)" --out $O --batch-size $BATCH --card $CARD --cap-long $CAP_LONG \
    --target 72000 --half heldout --heldout-issue 121 --card-gib $(card_gib)
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
census-long-ho)   # #121: the held-out long census (CPU), #108's rules (the gate, the bins, 9 gated rows per bin), at the
  # generations' commit; both targets' packs restored by setup (plan-long-121.json)
  expect_commit
  need gen-long-118-ho gen-long-72-ho; restored; rm -f $O/census-long-ho.ok
  same_commit_as gen-long-118-ho gen-long-72-ho
  commit_once
  run $O/census.log $LONGCTX census --gen-long $OUT/gen-long-118-ho $OUT/gen-long-72-ho --out $O/census --half heldout \
    --heldout-issue 121
  ok ;;
ablation-121-smoke)   # #121: the prefill check first (as #108's smoke), then E1 and the plan's ARMS on the longest held-out
  # registered row: its peak and each arm's seconds. A16 at C = 64, A12 and A20 at 48 (#121's registration)
  expect_commit
  need setup census-long-ho; restored; rm -f $O/ablation-121-smoke.ok; vram_on
  kernels_rec
  same_commit_as census-long-ho
  commit_once
  run $O/ablation.log $ABLATION --census $OUT/census-long-ho/census/longbench2-heldout.json --census-ids --heldout-issue 121 \
    --ring-c A12=48,A16=64,A20=48 --card $CARD --commit $COMMIT --model "$(model)" --out $O/ablation --longest \
    ${ARMS:+--arms "$ARMS"} --prefill-check 16000
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ablation-121)   # #121: the held-out registered rows (up to 9 per bin), resumable row by row; then #121's readout (verdict_121)
  expect_commit
  need ablation-121-smoke; restored; rm -f $O/ablation-121.ok; vram_on
  kernels_rec
  same_commit_as census-long-ho
  commit_once
  run $O/ablation.log $ABLATION --census $OUT/census-long-ho/census/longbench2-heldout.json --census-ids --heldout-issue 121 \
    --ring-c A12=48,A16=64,A20=48 --card $CARD --commit $COMMIT --model "$(model)" --out $O/ablation ${ARMS:+--arms "$ARMS"}
  run $O/report.log $ABLATION --report $O/ablation --out $O/report
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ablation-131-smoke)   # #131: the prefill check first, then E1 and the plan's ARMS on the longest of #113's 15 dev rows:
  # its peak and each arm's seconds. A16, A16L, A16R and A16LR at C = 64 (#131's registration); pinned (EXPECT_COMMIT)
  expect_commit
  need setup census-long; restored; rm -f $O/ablation-131-smoke.ok; vram_on
  kernels_rec
  commit_once
  run $O/ablation.log $ABLATION --census $OUT/census-long/census/longbench2-dev.json --ids 66f2a414821e116aacb2a3af 66fa190bbb02136c067c5d32 66ec5e39821e116aacb1cee1 66f2d224821e116aacb2bb8a 672494e5bb02136c067d7697 66f2616e821e116aacb28e0c 66f947abbb02136c067c4ea6 6725d898bb02136c067d82d6 66f94f9ebb02136c067c4fde 66ec3644821e116aacb1c312 66eb873c5a08c7b9b35dd849 66ec2df6821e116aacb1bb7b 66fcf36fbb02136c067c919e 66efaf70821e116aacb234bd 66f3d10b821e116aacb2f14f \
    --ring-c A16=64,A16L=64,A16R=64,A16LR=64 --card $CARD --commit $COMMIT --model "$(model)" --out $O/ablation --longest \
    ${ARMS:+--arms "$ARMS"} --prefill-check 16000
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ablation-131)   # #131: #113's 15 dev rows (DEV_ROWS_131), resumable row by row; then #131's readout (verdict_131)
  expect_commit
  need ablation-131-smoke; restored; rm -f $O/ablation-131.ok; vram_on
  kernels_rec
  commit_once
  run $O/ablation.log $ABLATION --census $OUT/census-long/census/longbench2-dev.json --ids 66f2a414821e116aacb2a3af 66fa190bbb02136c067c5d32 66ec5e39821e116aacb1cee1 66f2d224821e116aacb2bb8a 672494e5bb02136c067d7697 66f2616e821e116aacb28e0c 66f947abbb02136c067c4ea6 6725d898bb02136c067d82d6 66f94f9ebb02136c067c4fde 66ec3644821e116aacb1c312 66eb873c5a08c7b9b35dd849 66ec2df6821e116aacb1bb7b 66fcf36fbb02136c067c919e 66efaf70821e116aacb234bd 66f3d10b821e116aacb2f14f \
    --ring-c A16=64,A16L=64,A16R=64,A16LR=64 --card $CARD --commit $COMMIT --model "$(model)" --out $O/ablation \
    ${ARMS:+--arms "$ARMS"}
  run $O/report.log $ABLATION --report $O/ablation --out $O/report
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ablation-132-smoke)   # #132: the prefill check first, then E1 and the plan's ARMS on the longest of #113's 15 dev rows:
  # its peak and each arm's seconds. A16 and SFA16 at C = 64 (#132 Amendment 1); pinned (EXPECT_COMMIT)
  expect_commit
  need setup census-long; restored; rm -f $O/ablation-132-smoke.ok; vram_on
  kernels_rec
  commit_once
  run $O/ablation.log $ABLATION --census $OUT/census-long/census/longbench2-dev.json --ids 66f2a414821e116aacb2a3af 66fa190bbb02136c067c5d32 66ec5e39821e116aacb1cee1 66f2d224821e116aacb2bb8a 672494e5bb02136c067d7697 66f2616e821e116aacb28e0c 66f947abbb02136c067c4ea6 6725d898bb02136c067d82d6 66f94f9ebb02136c067c4fde 66ec3644821e116aacb1c312 66eb873c5a08c7b9b35dd849 66ec2df6821e116aacb1bb7b 66fcf36fbb02136c067c919e 66efaf70821e116aacb234bd 66f3d10b821e116aacb2f14f \
    --ring-c A16=64,SFA16=64 --card $CARD --commit $COMMIT --model "$(model)" --out $O/ablation --longest \
    ${ARMS:+--arms "$ARMS"} --prefill-check 16000
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ablation-132)   # #132: #113's 15 dev rows (DEV_ROWS_132), resumable row by row; then #132's readout (verdict_132)
  expect_commit
  need ablation-132-smoke; restored; rm -f $O/ablation-132.ok; vram_on
  kernels_rec
  commit_once
  run $O/ablation.log $ABLATION --census $OUT/census-long/census/longbench2-dev.json --ids 66f2a414821e116aacb2a3af 66fa190bbb02136c067c5d32 66ec5e39821e116aacb1cee1 66f2d224821e116aacb2bb8a 672494e5bb02136c067d7697 66f2616e821e116aacb28e0c 66f947abbb02136c067c4ea6 6725d898bb02136c067d82d6 66f94f9ebb02136c067c4fde 66ec3644821e116aacb1c312 66eb873c5a08c7b9b35dd849 66ec2df6821e116aacb1bb7b 66fcf36fbb02136c067c919e 66efaf70821e116aacb234bd 66f3d10b821e116aacb2f14f \
    --ring-c A16=64,SFA16=64 --card $CARD --commit $COMMIT --model "$(model)" --out $O/ablation \
    ${ARMS:+--arms "$ARMS"}
  run $O/report.log $ABLATION --report $O/ablation --out $O/report
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ruler-137-smoke)   # #137: the longest of the smoke rows (300-303, Amendment 2: neither pilot nor main rows) in the
  # RULER-131K set first: the prefill check, then E1, E2, E3 and A16 free-running on it: its peak and each arm's seconds
  # (the main run's projection reads them); no score is written; it logs whether E1 emitted EOS (Amendment 2), and E1
  # opening <think> stops the run (exit 3)
  expect_commit
  need setup; restored; rm -f $O/ruler-137-smoke.ok; vram_on
  kernels_rec
  commit_once
  run $O/ruler.log $RULER_CLI smoke --model "$(model)" --out $O/ruler --card $CARD --commit $COMMIT --prefill-check 16000
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ruler-137-pilot)   # #137: the pilot, rows 400-403, E1 / E2 / E3 only: E1 first on 2 rows per task per length (the fast
  # cut), then the surviving tasks' full pilot; resumable item by item; writes pilot.json (kept tasks, r, gap3, max_new)
  expect_commit
  need ruler-137-smoke; restored; rm -f $O/ruler-137-pilot.ok; vram_on
  kernels_rec
  commit_once
  run $O/ruler.log $RULER_CLI pilot --model "$(model)" --out $O/ruler --card $CARD --commit $COMMIT
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ruler-137)   # #137: the main run, rows 0..N-1 of the pilot's kept tasks, all five arms (Amendment 4: SFA16 beside A16),
  # round-robin, resumable; stops (exit 3) when the worst-case 136K projection passes --budget-min 220 at the pilot's max_new
  # (stage budget remains 195 min; 65K items and actual answer lengths run faster, and the stage resumes item by item); then
  # verdict_137 (CPU)
  expect_commit
  N=${N:?the plan sets N}
  need setup ruler-137-smoke ruler-137-pilot; restored; rm -f $O/ruler-137.ok; vram_on
  kernels_rec
  commit_once
  run $O/ruler.log $RULER_CLI main --model "$(model)" --out $O/ruler --pilot $OUT/ruler-137-pilot/ruler \
    --smoke $OUT/ruler-137-smoke/ruler --n $N --budget-min 220 --card $CARD --commit $COMMIT
  run $O/report.log $RULER_CLI report --pilot $OUT/ruler-137-pilot/ruler --main $O/ruler --out $O/report --n $N
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
diag-146)   # #146: the length diagnostics, offline, no gate: #113's 15 dev rows (DEV_ROWS_131), never held-out. E1 (the
  # reference) and ARMS (E2, A16) with --log-146 (A16's wsh, cov and bias per step and layer), each row at 32K, 64K
  # (--truncate) and full length, each length in its own folder, shortest first; resumable row by row. No readout
  expect_commit
  need setup census-long; restored; rm -f $O/diag-146.ok; vram_on
  kernels_rec
  commit_once
  run $O/ablation-t32768.log $ABLATION --census $OUT/census-long/census/longbench2-dev.json --ids 66f2a414821e116aacb2a3af 66fa190bbb02136c067c5d32 66ec5e39821e116aacb1cee1 66f2d224821e116aacb2bb8a 672494e5bb02136c067d7697 66f2616e821e116aacb28e0c 66f947abbb02136c067c4ea6 6725d898bb02136c067d82d6 66f94f9ebb02136c067c4fde 66ec3644821e116aacb1c312 66eb873c5a08c7b9b35dd849 66ec2df6821e116aacb1bb7b 66fcf36fbb02136c067c919e 66efaf70821e116aacb234bd 66f3d10b821e116aacb2f14f \
    --ring-c A16=64 --card $CARD --commit $COMMIT --model "$(model)" --out $O/t32768 --truncate 32768 --log-146 \
    ${ARMS:+--arms "$ARMS"}
  run $O/ablation-t65536.log $ABLATION --census $OUT/census-long/census/longbench2-dev.json --ids 66f2a414821e116aacb2a3af 66fa190bbb02136c067c5d32 66ec5e39821e116aacb1cee1 66f2d224821e116aacb2bb8a 672494e5bb02136c067d7697 66f2616e821e116aacb28e0c 66f947abbb02136c067c4ea6 6725d898bb02136c067d82d6 66f94f9ebb02136c067c4fde 66ec3644821e116aacb1c312 66eb873c5a08c7b9b35dd849 66ec2df6821e116aacb1bb7b 66fcf36fbb02136c067c919e 66efaf70821e116aacb234bd 66f3d10b821e116aacb2f14f \
    --ring-c A16=64 --card $CARD --commit $COMMIT --model "$(model)" --out $O/t65536 --truncate 65536 --log-146 \
    ${ARMS:+--arms "$ARMS"}
  run $O/ablation-full.log $ABLATION --census $OUT/census-long/census/longbench2-dev.json --ids 66f2a414821e116aacb2a3af 66fa190bbb02136c067c5d32 66ec5e39821e116aacb1cee1 66f2d224821e116aacb2bb8a 672494e5bb02136c067d7697 66f2616e821e116aacb28e0c 66f947abbb02136c067c4ea6 6725d898bb02136c067d82d6 66f94f9ebb02136c067c4fde 66ec3644821e116aacb1c312 66eb873c5a08c7b9b35dd849 66ec2df6821e116aacb1bb7b 66fcf36fbb02136c067c919e 66efaf70821e116aacb234bd 66f3d10b821e116aacb2f14f \
    --ring-c A16=64 --card $CARD --commit $COMMIT --model "$(model)" --out $O/full --log-146 \
    ${ARMS:+--arms "$ARMS"}
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ablation-147-smoke)   # #147: the held-out confirmation, registered before any run (as amended). The prefill check first,
  # then E1 and ARMS (E2, E3, E2S, A16, A16R, SFA16) on the longest of #121's 18 held-out rows (the census's gate_ids, which
  # check_registration holds to HELDOUT_ROWS_121 before any model loads): its peak and each arm's
  # seconds. #121's held-out packs restored (census-long-ho and both generations); replayed under #147's registration, not
  # #121's: the census is #121's frozen read, so this stage is not held to its commit (it runs at its own pinned one)
  expect_commit
  need setup census-long-ho; restored; rm -f $O/ablation-147-smoke.ok; vram_on
  kernels_rec
  commit_once
  run $O/ablation.log $ABLATION --census $OUT/census-long-ho/census/longbench2-heldout.json --census-ids --heldout-issue 147 \
    --ring-c A16=64,A16R=64,SFA16=64 --card $CARD --commit $COMMIT --model "$(model)" --out $O/ablation --longest \
    ${ARMS:+--arms "$ARMS"} --prefill-check 16000
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
ablation-147)   # #147: the 18 held-out rows, resumable row by row, with the registered fast cut (--fast-cut-147: once, after
  # 6 rows in run order, a median KL / A16 over 1.25 drops a candidate; both dropped stops, exit 3, fail-closed); then #147's readout
  expect_commit
  need ablation-147-smoke; restored; rm -f $O/ablation-147.ok; vram_on
  kernels_rec
  commit_once
  run $O/ablation.log $ABLATION --census $OUT/census-long-ho/census/longbench2-heldout.json --census-ids --heldout-issue 147 \
    --ring-c A16=64,A16R=64,SFA16=64 --card $CARD --commit $COMMIT --model "$(model)" --out $O/ablation --fast-cut-147 \
    ${ARMS:+--arms "$ARMS"}
  run $O/report.log $ABLATION --report $O/ablation --out $O/report
  echo "peak VRAM: $(vram_peak) MiB"
  ok ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
