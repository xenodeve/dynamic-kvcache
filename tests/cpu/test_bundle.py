"""The Colab bundle (#48): the flat upload and its manifest, the plans, the budget projection, the stage gates, the smoke's
synthetic inputs and the model-side checks. CPU only: the tiny model, synthetic files, a throwaway git repo; no network."""
import gc
import json
import math
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from colab import bundle as B
from colab import preflight as PF
from phase1a import census, report, schema
from phase1a import constants as C
from phase1a.constants import CAP, DEV_CENSUS, HEAD_DIM, L_FULL, MIN_GATE, N_KV_HEADS, SPLIT_COUNTS, W_RECENT, WINDOW, M
from phase1a.tiny import TINY, tiny_model

ROOT = Path(__file__).resolve().parents[2]
COLAB = ROOT / 'colab'
HEAD = ('preflight', 'setup', 'smoke', 'budget')          # every session's own stages, then the plan's
# #91: generation (both halves) on an A100 80 GB, each half's capped non-loop rows continued before its census; replay on an L4
A100_STAGES = HEAD + ('gen-dev', 'cont-dev', 'census-dev', 'gen-heldout', 'cont-heldout', 'census-heldout')
L4_STAGES = HEAD + ('replay-dev', 'dev-read', 'replay-heldout', 'report', 'reread')
# #99: the root-cause ablation on an L4, from the A100's development packs; no smoke of the run's own (it generates)
ABL_STAGES = HEAD[:2] + ('ablation-smoke', 'ablation')
# #108: the long-context pilot; each target's generation (one session each, in parallel); then census and the ablation, on an
# A100 80 GB. Each fits one VM session (max_minutes <= 240); one stage per target, so each target's pack has its own name
LONG_PILOT_STAGES = HEAD[:2] + ('gen-long-pilot',)
LONG_GEN_118, LONG_GEN_72 = HEAD[:2] + ('gen-long-118',), HEAD[:2] + ('gen-long-72',)
LONG_ABL_STAGES = HEAD[:2] + ('census-long', 'ablation-long-smoke', 'ablation-long')
# #113: the same census (restored), then its own smoke and run, named apart from #108's so no .ok or COMMIT is shared
LONG_113_STAGES = HEAD[:2] + ('census-long', 'ablation-113-smoke', 'ablation-113')
# #121: the held-out half, each target in a session of its own as #108's, then the census and the ablation in one session;
# every stage named apart from #108's and #113's, so no .ok, COMMIT or pack is shared with a development stage
HO_GEN_118, HO_GEN_72 = HEAD[:2] + ('gen-long-118-ho',), HEAD[:2] + ('gen-long-72-ho',)
LONG_121_STAGES = HEAD[:2] + ('census-long-ho', 'ablation-121-smoke', 'ablation-121')
# #131: the late refine and the residual on A16, #113's 15 dev rows (the census restored, as #113's); pinned as #121's
LONG_131_STAGES = HEAD[:2] + ('census-long', 'ablation-131-smoke', 'ablation-131')
# #132: StrataFlux's arms on the same 15 dev rows (the census restored); pinned as #131's
LONG_132_STAGES = HEAD[:2] + ('census-long', 'ablation-132-smoke', 'ablation-132')
HO_STAGES = ('gen-long-118-ho', 'gen-long-72-ho', 'census-long-ho', 'ablation-121-smoke', 'ablation-121')
# #137: RULER, free-running decode; the pilot (and its smoke) in one session, the main run in another, so the pilot's drops
# are recorded on the issue before any main row runs; both pinned
RULER_PILOT_STAGES = HEAD[:2] + ('ruler-137-smoke', 'ruler-137-pilot')
RULER_MAIN_STAGES = HEAD[:2] + ('ruler-137',)
# #146: the length diagnostics on #113's 15 dev rows (the census restored), each row at 32K, 64K and full length; pinned
DIAG_146_STAGES = HEAD[:2] + ('census-long', 'diag-146')
# #147: A16R's held-out confirmation on #121's 18 held-out rows; #121's held-out packs restored (generation and census), its
# own smoke and run, named apart from #121's; pinned. Not one of HO_STAGES: #121's registration is its own
ABL_147_STAGES = HEAD[:2] + ('census-long-ho', 'ablation-147-smoke', 'ablation-147')
PINNED_STAGES = (HO_STAGES + LONG_131_STAGES[3:] + LONG_132_STAGES[3:] + RULER_PILOT_STAGES[2:] + RULER_MAIN_STAGES[2:]
                 + DIAG_146_STAGES[3:] + ABL_147_STAGES[3:])
STAGES = (A100_STAGES + L4_STAGES[len(HEAD):] + ABL_STAGES[2:] + LONG_PILOT_STAGES[2:] + LONG_GEN_118[2:] + LONG_GEN_72[2:]
          + LONG_ABL_STAGES[2:] + LONG_113_STAGES[3:] + HO_STAGES + LONG_131_STAGES[3:] + LONG_132_STAGES[3:]
          + RULER_PILOT_STAGES[2:] + RULER_MAIN_STAGES[2:] + DIAG_146_STAGES[3:] + ABL_147_STAGES[3:])
# #91 review: the L4 smoke runs alone first, so its long-trace replay peak is read before any A100 time is spent
PLANS = {'plan-a100.json': A100_STAGES, 'plan-l4.json': L4_STAGES, 'plan-l4-smoke.json': HEAD[:3],
         'plan-ablation.json': ABL_STAGES, 'plan-long-pilot.json': LONG_PILOT_STAGES,
         'plan-long-gen-118.json': LONG_GEN_118, 'plan-long-gen-72.json': LONG_GEN_72, 'plan-long-abl.json': LONG_ABL_STAGES,
         'plan-long-113.json': LONG_113_STAGES, 'plan-long-gen-118-ho.json': HO_GEN_118,
         'plan-long-gen-72-ho.json': HO_GEN_72, 'plan-long-121.json': LONG_121_STAGES,
         'plan-long-131.json': LONG_131_STAGES, 'plan-long-132.json': LONG_132_STAGES,
         'plan-ruler-137-pilot.json': RULER_PILOT_STAGES, 'plan-ruler-137.json': RULER_MAIN_STAGES,
         'plan-diag-146.json': DIAG_146_STAGES,
         'plan-ablation-147.json': ABL_147_STAGES}
# #91: what each stage needs (its .ok, this session or restored). gen-heldout no longer waits for dev-read (part of #84
# reversed); a dev-read STOP still blocks the held-out replay.
NEEDS = {'setup': {'preflight'}, 'smoke': {'setup'}, 'budget': {'smoke'}, 'gen-dev': {'budget'}, 'cont-dev': {'gen-dev'},
         'census-dev': {'cont-dev'}, 'gen-heldout': {'census-dev'}, 'cont-heldout': {'gen-heldout'},
         'census-heldout': {'cont-heldout'}, 'replay-dev': {'census-dev'}, 'dev-read': {'replay-dev'},
         'replay-heldout': {'census-heldout', 'replay-dev', 'dev-read'}, 'report': {'replay-heldout'}, 'reread': {'report'},
         'ablation-smoke': {'setup', 'census-dev'}, 'ablation': {'ablation-smoke'},
         'gen-long-pilot': {'setup'}, 'gen-long-118': {'setup'}, 'gen-long-72': {'setup'},
         'census-long': {'gen-long-118', 'gen-long-72'},
         'ablation-long-smoke': {'setup', 'census-long'}, 'ablation-long': {'ablation-long-smoke'},
         'ablation-113-smoke': {'setup', 'census-long'}, 'ablation-113': {'ablation-113-smoke'},
         'gen-long-118-ho': {'setup'}, 'gen-long-72-ho': {'setup'}, 'census-long-ho': {'gen-long-118-ho', 'gen-long-72-ho'},
         'ablation-121-smoke': {'setup', 'census-long-ho'}, 'ablation-121': {'ablation-121-smoke'},
         'ablation-131-smoke': {'setup', 'census-long'}, 'ablation-131': {'ablation-131-smoke'},
         'ablation-132-smoke': {'setup', 'census-long'}, 'ablation-132': {'ablation-132-smoke'},
         'ruler-137-smoke': {'setup'}, 'ruler-137-pilot': {'ruler-137-smoke'},
         'ruler-137': {'setup', 'ruler-137-smoke', 'ruler-137-pilot'}, 'diag-146': {'setup', 'census-long'},
         'ablation-147-smoke': {'setup', 'census-long-ho'}, 'ablation-147': {'ablation-147-smoke'}}


def _git(cwd, *args):
    return subprocess.run(['git', '-C', str(cwd), *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path):
    """A throwaway repo with the harness layout: two phase1a modules, the colab files, a doc that is not shipped."""
    r = tmp_path / 'repo'
    for rel, text in (('phase1a/__init__.py', ''), ('phase1a/constants.py', 'X = 1\n'), ('colab/bundle.py', '# b\n'),
                      ('colab/preflight.py', '# p\n'), ('colab/vm.sh', 'echo hi\n'), ('colab/README.md', '# r\n'),
                      ('docs/x.md', '# d\n')):
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        (r / rel).write_bytes(text.encode())
    _git(tmp_path, 'init', '-q', str(r))
    _git(r, 'config', 'user.email', 't@t')
    _git(r, 'config', 'user.name', 't')
    _git(r, 'config', 'core.autocrlf', 'false')
    _git(r, 'add', '-A')
    _git(r, 'commit', '-qm', 'x')
    return r


# --- the flat upload and its manifest ---------------------------------------------------------------------------------------

def test_flat_names_are_unique_and_folder_free():
    names = [B.flat_name(p) for p in ('phase1a/__init__.py', 'phase1a/replay.py', 'colab/bundle.py', 'colab/vm.sh')]
    assert names == ['p1a-__init__.py', 'p1a-replay.py', 'colab-bundle.py', 'colab-vm.sh']
    assert all('/' not in n for n in names)


def test_pack_ships_the_commit_blobs_and_a_manifest(repo, tmp_path):
    out = tmp_path / 'stage'
    man = B.pack(repo, out)
    assert man['commit'] == _git(repo, 'rev-parse', 'HEAD').strip()
    assert sorted(man['files']) == ['colab/bundle.py', 'colab/preflight.py', 'colab/vm.sh', 'phase1a/__init__.py',
                                    'phase1a/constants.py']
    for rel, sha in man['files'].items():
        assert B.sha256(out / B.flat_name(rel)) == sha
    assert json.loads((out / 'MANIFEST.json').read_text()) == man


def test_pack_refuses_a_dirty_harness(repo, tmp_path):
    (repo / 'phase1a' / 'constants.py').write_text('X = 2\n')
    with pytest.raises(SystemExit, match='uncommitted'):
        B.pack(repo, tmp_path / 'stage')


def test_unpack_then_check_prints_match_mismatch_missing_apart(repo, tmp_path):
    out, pkg = tmp_path / 'stage', tmp_path / 'pkg'
    man = B.pack(repo, out)
    B.unpack(out, pkg, man)
    lines, ok = B.check_manifest(man, pkg)
    assert ok and all(line.startswith('MATCH ') for line in lines)
    (pkg / 'phase1a' / 'constants.py').write_text('X = 3\n')
    (pkg / 'colab' / 'vm.sh').unlink()
    lines, ok = B.check_manifest(man, pkg)
    assert not ok
    assert [w.split()[0] for w in lines].count('MISMATCH') == 1 and [w.split()[0] for w in lines].count('MISSING') == 1


# --- the plans --------------------------------------------------------------------------------------------------------------

def _plan(name):
    return json.loads((COLAB / name).read_text(encoding='utf-8'))


@pytest.mark.parametrize('name, stages', PLANS.items())
def test_plan_stages_in_order_each_gated_and_budgeted(name, stages):
    plan = _plan(name)
    names = tuple(s['name'] for s in plan['stages'])
    assert names == stages
    assert [s for s in names if s in B.RESUMABLE] == [s for s in B.RESUMABLE if s in names]
    for s in plan['stages']:
        assert s['cmd'] == B.stage_cmd(s['name'])
        assert s['out'] == f"/content/dkv-out/{s['name']}"
        assert s['budget_min'] > 0
        assert s.get('setup', False) == (s['name'] == 'setup')
        assert {'CARD', 'BATCH', 'CONT_BATCH', 'FIT'} <= set(s['env']), s['name']
        assert s['env'] == plan['stages'][0]['env']          # one card, one batch size per plan (resume refuses another)
    assert plan['max_minutes'] <= 12 * 60                 # a notebook runs at most 12 hours in general
    # the driver's deadline is min(max_minutes, max_cu / rate x 60): max_cu is the minutes at the plan's rate, no lower
    assert plan['max_cu'] >= plan['rate_guess'] * plan['max_minutes'] / 60 - 0.05


# #108: batch 6 at 118K prompt tokens (generate.cont_batch_fits allows 8 on 80 GiB; 6 leaves the DeltaNet states and the
# allocator slack room); LONGBENCH makes setup assert LongBench v2; ARMS is read by the two ablation-long stages only
LONG_ENV = dict(CARD='A100', BATCH='6', CONT_BATCH='16', MIN_MIB='70000', FIT='stage', LONGBENCH='1', ARMS='E3S,E1b,A12')
ARMS_121 = 'E2,E2S,E1b,E3S,A12,A16,A20'
ARMS_131 = 'E2,E3,E2S,E3S,A16,A16L,A16R,A16LR'   # #135: E2 and E3, reported only
ARMS_132 = 'E2,E3,E2S,E3S,A16,SF22,SF33,SF22-B,SFA16'
# #137: RULER=1 makes setup fetch the 8 pinned RULER parquets (stages after setup are offline); N the main rows per task
RULER_ENV = dict(CARD='A100', BATCH='6', CONT_BATCH='16', MIN_MIB='70000', FIT='stage', RULER='1', N='12', EXPECT_COMMIT='')
ARMS_146 = 'E2,A16'   # #146: E1 always runs (the reference)
ARMS_147 = 'E2,E3,E2S,A16,A16R,SFA16'


@pytest.mark.parametrize('name, gpu, env, rate', [
    ('plan-a100.json', 'A100', dict(CARD='A100', BATCH='40', CONT_BATCH='16', MIN_MIB='70000', FIT='stage'), 13.1),
    ('plan-l4.json', 'L4', dict(CARD='L4', BATCH='8', CONT_BATCH='3', FIT='stage'), 2.73),
    ('plan-l4-smoke.json', 'L4', dict(CARD='L4', BATCH='8', CONT_BATCH='3', FIT='stage'), 2.73),
    ('plan-ablation.json', 'L4', dict(CARD='L4', BATCH='8', CONT_BATCH='3', FIT='stage'), 2.73),
    *((name, 'A100', {**LONG_ENV, **({'CAP_LONG': '25000'} if name.startswith('plan-long-gen') else {})}, 13.1)
      for name in PLANS if name.startswith('plan-long') and name != 'plan-long-113.json' and 'ho' not in name
      and '121' not in name and '131' not in name and '132' not in name and '146' not in name),
    ('plan-long-113.json', 'A100', {**LONG_ENV, 'ARMS': 'E2,E1b,A12,A15,A16,A17,A18,A19,A20'}, 13.1),
    *((name, 'A100', {**LONG_ENV, 'ARMS': ARMS_121, 'CAP_LONG': '25000', 'EXPECT_COMMIT': ''}, 13.1)
      for name in ('plan-long-gen-118-ho.json', 'plan-long-gen-72-ho.json')),
    ('plan-long-121.json', 'A100', {**LONG_ENV, 'ARMS': ARMS_121, 'EXPECT_COMMIT': ''}, 13.1),
    ('plan-long-131.json', 'A100', {**LONG_ENV, 'ARMS': ARMS_131, 'EXPECT_COMMIT': ''}, 13.1),
    ('plan-long-132.json', 'A100', {**LONG_ENV, 'ARMS': ARMS_132, 'EXPECT_COMMIT': ''}, 13.1),
    ('plan-ruler-137-pilot.json', 'A100', RULER_ENV, 13.1), ('plan-ruler-137.json', 'A100', RULER_ENV, 13.1),
    ('plan-diag-146.json', 'A100', {**LONG_ENV, 'ARMS': ARMS_146, 'EXPECT_COMMIT': ''}, 13.1),
    ('plan-ablation-147.json', 'A100', {**LONG_ENV, 'ARMS': ARMS_147, 'EXPECT_COMMIT': ''}, 13.1)])
def test_the_plans_cards_and_batches(name, gpu, env, rate):
    # #91: batch 40 and CONT_BATCH 16 on the A100 80 GB (its memory floor 70,000 MiB); batch 8 and CONT_BATCH 3 on the L4
    # (4 sat at the derived limit, 21.01 of 22.49 GiB, with the DeltaNet state and allocator slack uncounted)
    plan = _plan(name)
    assert plan['gpu'] == gpu and plan['rate_guess'] == rate
    assert all(s['env'] == env for s in plan['stages'])


def test_the_old_single_card_plans_are_gone():
    assert not (COLAB / 'plan.json').exists() and not (COLAB / 'plan-dev.json').exists()


@pytest.mark.parametrize('name', PLANS)
def test_plan_uploads_cover_the_harness_flat(name):
    plan = _plan(name)
    remote = {Path(r).name: Path(local).name for local, r in plan['uploads']}
    assert all(r.startswith('/content/') and r.count('/') == 2 for _, r in plan['uploads'])
    assert all(k == v for k, v in remote.items())        # the staged file keeps its flat name
    need = {B.flat_name(f'phase1a/{p.name}') for p in (ROOT / 'phase1a').glob('*.py')}
    need |= {B.flat_name(p) for p in B.LATE} | {B.flat_name(f'colab/{p.name}') for p in COLAB.glob('*.py')}
    need |= {B.flat_name('colab/vm.sh'), B.flat_name('colab/__init__.py')}       # colab is a package on the VM too
    need.add('MANIFEST.json')
    assert need <= set(remote), sorted(need - set(remote))
    assert len({local for local, _ in plan['uploads']}) == len(plan['uploads'])


def test_every_plan_stage_has_a_branch_in_vm_sh():
    text = (COLAB / 'vm.sh').read_text(encoding='utf-8')
    labels = {w for m in re.finditer(r'^([a-z0-9|-]+)\)', text, re.M) for w in m.group(1).split('|')}
    assert set(STAGES) <= labels, sorted(set(STAGES) - labels)


def _branch(stage):
    """The vm.sh case branch of one stage, its label line through its `;;`."""
    text = (COLAB / 'vm.sh').read_text(encoding='utf-8')
    m = re.search(rf'^{re.escape(stage)}\)(.*?)^\s*(?:ok\s*)?;;', text, re.M | re.S)
    assert m, stage
    return m.group(1)


def _needs(stage):
    return {w for m in re.finditer(r'^\s*need ([a-z0-9 -]+?);', _branch(stage), re.M) for w in m.group(1).split()}


@pytest.mark.parametrize('stage', STAGES[1:])
def test_every_stage_needs_exactly_its_stages(stage):
    assert _needs(stage) == NEEDS[stage]


def test_the_development_reading_comes_before_held_out_is_replayed():
    # #84, as #91 leaves it: replay-dev reads only the development census; the held-out replay waits for the exploratory
    # reading, held-out generation no longer does
    assert _needs('gen-heldout') == {'census-dev'}
    assert {'census-heldout', 'replay-dev', 'dev-read'} <= _needs('replay-heldout')


def _one_line(text):
    return re.sub(r' *\\\r?\n\s*', ' ', text)                                  # a call's continuation lines, one line


def _joined(stage):
    return _one_line(_branch(stage))


@pytest.mark.parametrize('half', ['dev', 'heldout'])
def test_each_half_is_continued_from_its_gen_stage_into_its_own_folder(half):
    b = _joined(f'cont-{half}')
    # #91 review: through $PF gen, so the snapshot loads with the clean-load refusal and the class check
    assert (f'$PF gen --model "$(model)" -- --continue-capped --src $OUT/gen-{half} --out $O --new-cap $(const CONT_CAP) '
            '--batch-size $CONT_BATCH --card $CARD --card-gib $(card_gib)') in b
    assert f'--pool olympiadbench --half {half}' in b and 'ok' in b
    # the card's memory from nvidia-smi, MiB to GiB
    gib = "card_gib() { nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{print $1 / 1024}'; }"
    assert gib in (COLAB / 'vm.sh').read_text(encoding='utf-8')
    c = _joined(f'census-{half}')
    assert f'$CENSUS --gen $OUT/gen-{half}/gen --cont $OUT/cont-{half}/gen ' in c


def test_the_reread_continues_its_capped_rows_before_its_census():
    b = _joined('reread')
    i = b.index('$PF gen --model "$(model)" -- --continue-capped --src $O --out $O/cont --new-cap $(const CONT_CAP) '
                '--batch-size $CONT_BATCH')
    assert i < b.index('$CENSUS --gen $O/gen --cont $O/cont/gen')


def test_replay_reads_the_census_rows_token_files_only():
    calls = [ln for ln in _one_line((COLAB / 'vm.sh').read_text(encoding='utf-8')).splitlines() if '$REPLAY --' in ln]
    assert len(calls) >= 6 and not any('--gen' in ln for ln in calls)


def test_every_budget_call_passes_the_continuation_batch():
    text = _one_line((COLAB / 'vm.sh').read_text(encoding='utf-8'))
    calls = [ln for ln in text.splitlines() if '$BUNDLE budget' in ln]
    assert len(calls) >= 2 and all('--cont-batch $CONT_BATCH' in ln for ln in calls)
    assert 'CONT_BATCH=${CONT_BATCH:?' in text


def test_the_kernels_are_compared_per_card():
    # #91: setup compares this session's DeltaNet kernels only with earlier sessions on the same card
    s = _joined('setup')
    assert 'kernels.txt 2>/dev/null' not in s and '$OUT/gen-dev/kernels.txt' not in s
    assert '$BUNDLE kernels --line "$k" --out $OUT --card $CARD' in s
    for stage in ('gen-dev', 'cont-dev', 'gen-heldout', 'cont-heldout', 'replay-dev', 'replay-heldout', 'reread'):
        assert 'kernels_rec' in _branch(stage), stage
    assert '[ -f $O/kernels-$CARD.txt ] || cp $W/kernels.txt $O/kernels-$CARD.txt' in (COLAB / 'vm.sh').read_text()


def test_preflight_refuses_a_card_below_the_plans_memory_floor():
    b = _joined('preflight')
    assert 'python3 $P/colab-bundle.py mem-floor "$(head -1 $O/gpu.txt)" "$MIN_MIB"' in b
    assert b.index('mem-floor') < b.index('unpack')       # the floor runs before the harness exists, stdlib only


def test_the_smoke_continues_through_src_and_reads_the_merged_census():
    b = _joined('smoke')
    i = b.index('$PF gen --model "$M" -- --continue-capped --src $O --out $O/cont --new-cap $((SMOKE_CAP + 64)) '
                '--pool olympiadbench --half dev --batch-size $CONT_BATCH --card $CARD --card-gib $(card_gib)')
    assert i < b.index('smoke-census --gen $O/gen --cont $O/cont/gen --cont-cap $((SMOKE_CAP + 64)) ')
    assert '$PF long --model "$M" --out $O/long --card $CARD --batch-size $BATCH --cap $(const CONT_CAP)' in b


def test_no_stage_loads_the_model_by_repo_id():
    assert 'python3 -m phase1a.generate' not in (COLAB / 'vm.sh').read_text(encoding='utf-8')


def test_dev_read_runs_the_exploratory_cli_and_the_reports_carry_it():
    assert '--exploratory-dev --replay $OUT/replay-dev/replay --out $O' in _branch('dev-read')
    for stage in ('report', 'reread'):
        calls = [ln for ln in _joined(stage).splitlines() if '$REPORT' in ln]
        assert calls and all('--dev-replay $OUT/replay-dev/replay' in ln for ln in calls), stage


def test_slice_6_keeps_its_commit_check_and_slice_5_its_fresh_restart():
    assert 'same_commit' in _branch('replay-heldout') and 'FRESH_REPLAY' in _branch('replay-dev')
    assert 'echo $COMMIT > $O/COMMIT' in _branch('replay-dev')


def test_resumable_stages_follow_the_stage_order():
    assert B.RESUMABLE == ('gen-dev', 'cont-dev', 'census-dev', 'gen-heldout', 'cont-heldout', 'census-heldout', 'replay-dev',
                           'dev-read', 'replay-heldout', 'report', 'reread', 'ablation-smoke', 'ablation', 'gen-long-pilot',
                           'gen-long-118', 'gen-long-72', 'census-long', 'ablation-long-smoke', 'ablation-long',
                           'ablation-113-smoke', 'ablation-113', 'gen-long-118-ho', 'gen-long-72-ho', 'census-long-ho',
                           'ablation-121-smoke', 'ablation-121', 'ablation-131-smoke', 'ablation-131',
                           'ablation-132-smoke', 'ablation-132', 'ruler-137-smoke', 'ruler-137-pilot', 'ruler-137',
                           'diag-146', 'ablation-147-smoke', 'ablation-147')
    assert list(B.RESUMABLE) == [s for s in STAGES if s in B.RESUMABLE]


ABL_ARGS = ('--census $OUT/census-dev/census/olympiadbench-dev.json --card $CARD --commit $COMMIT --model "$(model)"')


def test_the_ablation_smoke_runs_every_arm_on_the_longest_registered_row_first():
    b = _joined('ablation-smoke')
    assert f'$ABLATION {ABL_ARGS} --out $O/ablation --longest' in b
    assert 'vram_on' in b and 'vram_peak' in b and 'restored' in b and 'kernels_rec' in b
    assert 'gate ' not in b                                    # no smoke stage, so no timing.txt to project from


def test_the_ablation_runs_all_18_in_its_own_folder_then_its_report():
    b = _joined('ablation')
    i = b.index(f'$ABLATION {ABL_ARGS} --out $O/ablation')
    assert '--longest' not in b and '--ids' not in b and '--limit' not in b
    assert i < b.index('$ABLATION --report $O/ablation --out $O/report')
    assert 'restored' in b and 'kernels_rec' in b and 'gate ' not in b
    assert 'ABLATION="python3 -m phase1a.ablation"' in (COLAB / 'vm.sh').read_text(encoding='utf-8')


def test_the_ablation_plan_is_priced_from_the_measured_replay():
    plan = _plan('plan-ablation.json')
    budgets = {s['name']: s['budget_min'] for s in plan['stages']}
    # #99: 345 s per question for 7 arms, ~49 s per arm; 8 arms x 18 questions = 118 min x 1.25
    assert budgets['ablation-smoke'] == 15 and budgets['ablation'] == 150
    assert (plan['max_minutes'], plan['max_cu'], plan['local']) == (240, 10.92, 'C:/Strata-exp/dkv-p1a/run-ablation-1')
    assert plan['max_cu'] == round(plan['rate_guess'] * plan['max_minutes'] / 60, 2)


def test_resume_plan_restores_the_development_packs_for_the_ablation(tmp_path):
    pulled = _pulled(tmp_path / 'run-a11d-dev', 'gen-dev.tar.gz', 'cont-dev.tar.gz', 'census-dev.tar.gz')
    new = B.resume_plan(_plan('plan-ablation.json'), [pulled], tmp_path / 'run-ablation-1')
    remote = {r for _, r in new['uploads'] if 'resume-' in r}
    assert remote == {f'/content/resume-{s}.tar.gz' for s in ('gen-dev', 'cont-dev', 'census-dev')}


def _bash():
    """A bash that runs: Git's on Windows (System32's bash.exe is WSL's launcher and may have no distribution)."""
    cands = [shutil.which('bash')]
    try:
        cands.insert(0, str(Path(_git('.', '--exec-path').strip()).parents[2] / 'bin' / 'bash.exe'))
    except (OSError, subprocess.CalledProcessError):
        pass
    for c in cands:
        try:
            if c and subprocess.run([c, '-c', 'true'], capture_output=True, timeout=30).returncode == 0:
                return c
        except (OSError, subprocess.SubprocessError):
            pass
    return None


@pytest.mark.skipif(_bash() is None, reason='no bash')
def test_vm_sh_parses(tmp_path):
    lf = tmp_path / 'vm-lf.sh'                            # as the stage command runs it: CRs stripped (a CRLF checkout)
    lf.write_bytes((COLAB / 'vm.sh').read_bytes().replace(bytes([13]), b''))
    p = subprocess.run([_bash(), '-n', str(lf)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


@pytest.mark.parametrize('stage', ['ablation-smoke', 'ablation'])
def test_an_ablation_stage_checks_its_own_recorded_commit_before_it_runs(stage):
    b = _branch(stage)
    assert b.index('restored') < b.index('commit_once') < b.index('$ABLATION')
    assert 'same_commit' not in b                      # its own record, not replay-dev's


def _vm_function(name):
    text = (COLAB / 'vm.sh').read_text(encoding='utf-8').replace('\r', '')
    m = re.search(rf'^{name}\(\) \{{.*?^\}}', text, re.M | re.S)
    assert m, name
    return m.group(0)


@pytest.mark.skipif(_bash() is None, reason='no bash')
def test_commit_once_records_the_first_commit_then_refuses_another(tmp_path):
    fn = _vm_function('commit_once')

    def call(commit):
        return subprocess.run([_bash(), '-c', f'set -u; O={tmp_path.as_posix()}; STAGE=ablation; COMMIT={commit}\n{fn}\n'
                               'commit_once'], capture_output=True, text=True)
    assert call('abc').returncode == 0 and (tmp_path / 'COMMIT').read_text().strip() == 'abc'
    assert call('abc').returncode == 0                 # a resumed session at the same commit
    r = call('def')
    assert r.returncode == 1 and 'refusing' in r.stdout, r.stdout + r.stderr
    assert (tmp_path / 'COMMIT').read_text().strip() == 'abc'
    (tmp_path / 'COMMIT').write_text('')
    assert call('abc').returncode == 1                 # an empty record is not a match


ARMS_OPT = '${ARMS:+--arms "$ARMS"}'                   # #101: the plan's env may cut the arms (the fast-cut rule, #97)


@pytest.mark.parametrize('stage', ['ablation-smoke', 'ablation'])
def test_an_ablation_stage_passes_arms_only_from_the_env(stage):
    calls = [ln for ln in _joined(stage).splitlines() if '$ABLATION --census' in ln]
    assert calls and all(ln.rstrip().endswith(ARMS_OPT) for ln in calls)
    assert all('ARMS' not in s['env'] for s in _plan('plan-ablation.json')['stages'])     # every arm by default


@pytest.mark.skipif(_bash() is None, reason='no bash')
@pytest.mark.parametrize('env, want', [(None, []), ('', []), ('E3,A4,E3S,A6,A6b', ['--arms', 'E3,A4,E3S,A6,A6b'])])
def test_the_arms_option_expands_only_for_a_non_empty_arms(env, want):
    script = 'set -u; ' + ('' if env is None else f"ARMS='{env}'; ") + f'printf "%s\\n" x {ARMS_OPT}'
    r = subprocess.run([_bash(), '-c', script], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.split() == ['x', *want], r.stdout + r.stderr


def _pulled(d, *files):
    d.mkdir(parents=True)
    for f in files:
        (d / f).write_bytes(b'x')
    return d


def test_resume_plan_uploads_each_pulled_pack(tmp_path):
    pulled = _pulled(tmp_path / 'run-1', 'smoke.tar.gz', 'gen-dev.tar.gz', 'gen-heldout.partial.tar.gz', 'replay-dev.tar.gz',
                     'replay-dev.partial.tar.gz')
    plan = _plan('plan-a100.json')
    new = B.resume_plan(plan, [pulled], tmp_path / 'run-2')
    extra = [u for u in new['uploads'] if u not in plan['uploads']]
    assert sorted(Path(r).name for _, r in extra) == ['resume-gen-dev.tar.gz', 'resume-gen-heldout.tar.gz',
                                                      'resume-replay-dev.tar.gz']
    assert dict((Path(r).name, Path(lo).name) for lo, r in extra)['resume-replay-dev.tar.gz'] == 'replay-dev.tar.gz'
    assert new['local'] == str(tmp_path / 'run-2') and new['stages'] == plan['stages']


def test_resume_plan_reads_every_earlier_pull_newest_first(tmp_path):
    """Session 1 finished gen-dev and was cut in gen-heldout; session 2 went further in gen-heldout and was cut in
    replay-dev. Session 3 gets gen-dev's final pack from run-1 and the newest partial pack of each other stage."""
    r1 = _pulled(tmp_path / 'run-1', 'gen-dev.tar.gz', 'gen-heldout.partial.tar.gz')
    r2 = _pulled(tmp_path / 'run-2', 'gen-heldout.partial.tar.gz', 'replay-dev.partial.tar.gz')
    plan = _plan('plan-a100.json')
    new = B.resume_plan(plan, [r1, r2], tmp_path / 'run-3')
    got = {Path(r).name: Path(lo) for lo, r in new['uploads'] if 'resume-' in r}
    assert got == {'resume-gen-dev.tar.gz': r1 / 'gen-dev.tar.gz', 'resume-gen-heldout.tar.gz': r2 / 'gen-heldout.partial.tar.gz',
                   'resume-replay-dev.tar.gz': r2 / 'replay-dev.partial.tar.gz'}


def test_resume_plan_cli_takes_several_pull_folders(tmp_path):
    r1 = _pulled(tmp_path / 'run-1', 'gen-dev.tar.gz')
    r2 = _pulled(tmp_path / 'run-2', 'replay-dev.partial.tar.gz')
    assert B.main(['resume-plan', '--plan', str(COLAB / 'plan-a100.json'), '--pulled', str(r1), str(r2), '--local',
                   str(tmp_path / 'run-3'), '--write', str(tmp_path / 'p.json')]) == 0
    names = {Path(r).name for _, r in json.loads((tmp_path / 'p.json').read_text())['uploads']}
    assert {'resume-gen-dev.tar.gz', 'resume-replay-dev.tar.gz'} <= names


def test_restore_unpacks_into_out_and_drops_a_torn_last_line(tmp_path):
    src = tmp_path / 'src' / 'gen-dev' / 'gen'
    src.mkdir(parents=True)
    (src / 'olympiadbench-dev.jsonl').write_text('{"id": "1"}\n{"id": "2"}\n{"id": ')
    pack = tmp_path / 'resume-gen-dev.tar.gz'
    with tarfile.open(pack, 'w:gz') as t:
        t.add(tmp_path / 'src' / 'gen-dev', arcname='gen-dev')
    out = tmp_path / 'out'
    log = B.restore([pack], out)
    lines = (out / 'gen-dev' / 'gen' / 'olympiadbench-dev.jsonl').read_text().splitlines()
    assert lines == ['{"id": "1"}', '{"id": "2"}'] and any('torn' in x for x in log)


def test_the_bundle_keeps_no_copy_of_generates_helpers():
    assert not hasattr(B, 'repair_jsonl') and not hasattr(B, 'until_gate')


# --- the budget -------------------------------------------------------------------------------------------------------------

TIMING = """gen batch=8 rows=8 steps=4096 seconds=150.0 a=0.03 b=0.0
replay olympiadbench-17 T=4600 steps=512 arms=7 seconds=100.0 peak_gb=11.0
replay olympiadbench-17 T=33300 steps=512 arms=7 seconds=300.0 peak_gb=15.5
"""


def test_parse_timing():
    t = B.parse_timing(TIMING)
    assert t['gen'] == [dict(batch=8, rows=8, steps=4096, seconds=150.0, a=0.03, b=0.0)]
    assert [r['T'] for r in t['replay']] == [4600, 33300] and t['replay'][1]['peak_gb'] == 15.5


def test_a_batch_runs_to_the_cap_and_steps_grow_with_context():
    assert B.batch_seconds(0.03, 0.0) == pytest.approx(0.03 * CAP)
    assert B.batch_seconds(0.0, 1e-6) == pytest.approx(1e-6 * CAP * (CAP - 1) / 2)
    assert B.gen_minutes(100, 8, 0.03, 0.0) == pytest.approx(math.ceil(100 / 8) * 0.03 * CAP / 60)
    assert B.gen_minutes(0, 8, 0.03, 0.0) == 0


def test_replay_seconds_follow_t_linearly_between_the_measured_points():
    t = B.parse_timing(TIMING)['replay']
    assert B.replay_seconds(t, 4600) == pytest.approx(100.0)
    assert B.replay_seconds(t, (4600 + 33300) // 2) == pytest.approx(200.0, rel=1e-3)
    assert B.replay_seconds([t[0]], 33300) == pytest.approx(100.0 * 33300 / 4600)   # one point: proportional to T


def _gen_rec(i, *, kind='stop', te=20_000, loop=False, pool='olympiadbench', half='dev'):
    return dict(pool=pool, id=str(i), half=half, finish_kind=kind, think_end=te, repeat_cycle=loop)


def _write_gen(out, stage, pool, half, recs):
    d = out / stage / 'gen'
    d.mkdir(parents=True, exist_ok=True)
    (d / f'{pool}-{half}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs))


def _census(decision, r, r_prime=None, rows=(), gate_ids=()):
    w = {'keep-1024': W_RECENT, 'fallback-512': 512}.get(decision)
    return dict(rows=list(rows), w_recent=w, decision=decision, r=r, r_prime=r_prime, gate_ids=list(gate_ids), reason='x')


def test_projection_uses_ceilings_before_the_census_and_counts_after(tmp_path):
    out = tmp_path / 'out'
    t = B.parse_timing(TIMING)
    _write_gen(out, 'gen-dev', 'olympiadbench', 'dev', [_gen_rec(i) for i in range(20)])
    p = {x['stage']: x for x in B.project(out, t, batch=8, cont_batch=4)}
    assert p['gen-dev']['rows'] == DEV_CENSUS - 20 and p['gen-dev']['how'].startswith('known')
    assert p['gen-heldout']['rows'] == SPLIT_COUNTS['olympiadbench'][1] and 'ceiling' in p['gen-heldout']['how']
    # after census-dev: held-out rows = MIN_GATE / r at the chosen W_recent, capped at the half
    cen = out / 'census-dev' / 'census'
    cen.mkdir(parents=True)
    (cen / 'olympiadbench-dev.json').write_text(json.dumps(_census('keep-1024', 0.25)))
    p = {x['stage']: x for x in B.project(out, t, batch=8, cont_batch=4)}
    assert p['gen-heldout']['rows'] == math.ceil(MIN_GATE / 0.25)
    assert p['gen-heldout']['minutes'] == pytest.approx(B.gen_minutes(160, 8, 0.03, 0.0))
    (cen / 'olympiadbench-dev.json').write_text(json.dumps(_census('fallback-512', 0.05, 0.2)))
    assert {x['stage']: x for x in B.project(out, t, batch=8, cont_batch=4)}['gen-heldout']['rows'] == 200   # r' at the fallback


def test_projection_reads_replay_windows_from_the_census(tmp_path):
    out = tmp_path / 'out'
    t = B.parse_timing(TIMING)
    rows = [dict(id=str(i), stratum='gate', window_end=4600) for i in range(3)] + \
           [dict(id='9', stratum='capped', window_end=33300), dict(id='8', stratum='short', window_end=None)]
    cen = out / 'census-dev' / 'census'
    cen.mkdir(parents=True)
    (cen / 'olympiadbench-dev.json').write_text(json.dumps(_census('keep-1024', 0.4, rows=rows)))
    p = {x['stage']: x for x in B.project(out, t, batch=8, cont_batch=4)}
    # development: every gate row, plus at most DEV_CAPPED capped rows
    assert p['replay-dev']['questions'] == 3 + min(1, B.DEV_CAPPED)
    assert p['replay-dev']['minutes'] == pytest.approx((3 * 100.0 + min(1, B.DEV_CAPPED) * 300.0) / 60)


def test_projection_follows_the_stage_order(tmp_path):
    names = [p['stage'] for p in B.project(tmp_path, B.parse_timing(TIMING), batch=8, cont_batch=4)]
    assert names == [s for s in STAGES if s in names]
    assert names == ['gen-dev', 'cont-dev', 'gen-heldout', 'cont-heldout', 'replay-dev', 'dev-read', 'replay-heldout', 'report',
                     'reread']


def _cont_recs(out, stage, ids, pool='olympiadbench', half='dev'):
    d = out / stage / 'gen'
    d.mkdir(parents=True, exist_ok=True)
    (d / f'{pool}-{half}.c{C.CONT_CAP}.jsonl').write_text(''.join(json.dumps(dict(id=str(i))) + '\n' for i in ids))


def test_a_continuation_projects_its_capped_non_loop_rows_from_cap_to_cont_cap(tmp_path):
    out, t = tmp_path / 'out', B.parse_timing(TIMING)
    one = B.steps_seconds(0.03, 0.0, CAP, C.CONT_CAP)           # one batch, every row from CAP to CONT_CAP
    assert one == pytest.approx(0.03 * (C.CONT_CAP - CAP))
    assert B.steps_seconds(0.0, 1e-6, CAP, C.CONT_CAP) == pytest.approx(1e-6 * sum(range(CAP, C.CONT_CAP)))
    assert B.batch_seconds(0.0, 1e-6) == pytest.approx(B.steps_seconds(0.0, 1e-6, 0, CAP))
    assert B.cont_minutes(9, 4, 0.03, 0.0) == pytest.approx(3 * one / 60)
    p = {x['stage']: x for x in B.project(out, t, batch=8, cont_batch=4)}
    assert p['cont-dev']['rows'] == DEV_CENSUS and 'ceiling' in p['cont-dev']['how']   # no gen record yet: every row may cap
    recs = [_gen_rec(i, kind='length', te=None) for i in range(10)] + [_gen_rec(i, kind='length', te=None, loop=True)
                                                                       for i in range(10, 13)]
    recs += [_gen_rec(i) for i in range(13, DEV_CENSUS)]
    _write_gen(out, 'gen-dev', 'olympiadbench', 'dev', recs)
    p = {x['stage']: x for x in B.project(out, t, batch=8, cont_batch=4)}
    assert p['cont-dev']['rows'] == 10                       # the loops stay at the first cap
    assert p['cont-dev']['minutes'] == pytest.approx(B.cont_minutes(10, 4, 0.03, 0.0))
    assert p['cont-dev']['unit'] == pytest.approx(B.cont_minutes(1, 4, 0.03, 0.0))
    _cont_recs(out, 'cont-dev', range(4))
    p = {x['stage']: x for x in B.project(out, t, batch=8, cont_batch=4)}
    assert p['cont-dev']['rows'] == 6 and p['cont-dev']['minutes'] == pytest.approx(B.cont_minutes(6, 4, 0.03, 0.0))


def test_a_stage_with_its_ok_projects_zero_minutes(tmp_path):
    out, t = tmp_path / 'out', B.parse_timing(TIMING)
    for stage in ('gen-dev', 'cont-dev', 'gen-heldout', 'cont-heldout', 'replay-dev', 'replay-heldout'):
        assert {x['stage']: x for x in B.project(out, t, batch=8, cont_batch=4)}[stage]['minutes'] > 0
        (out / stage).mkdir(parents=True)
        (out / stage / f'{stage}.ok').touch()
        assert {x['stage']: x for x in B.project(out, t, batch=8, cont_batch=4)}[stage]['minutes'] == 0


def test_the_projection_counts_only_the_plans_stages(tmp_path):
    t = B.parse_timing(TIMING)
    names = [p['stage'] for p in B.project(tmp_path, t, batch=8, cont_batch=4, stages=L4_STAGES)]
    assert names == ['replay-dev', 'dev-read', 'replay-heldout', 'report', 'reread']
    names = [p['stage'] for p in B.project(tmp_path, t, batch=8, cont_batch=4, stages=A100_STAGES)]
    assert names == ['gen-dev', 'cont-dev', 'gen-heldout', 'cont-heldout']


def test_the_reread_projects_its_continuation_too(tmp_path):
    t = B.parse_timing(TIMING)
    p = {x['stage']: x for x in B.project(tmp_path, t, batch=8, cont_batch=4)}['reread']
    n = SPLIT_COUNTS['aime'][1]                               # no census: the whole half, every row may cap
    want = B.gen_minutes(n, 8, 0.03, 0.0) + B.cont_minutes(n, 4, 0.03, 0.0) + p['questions'] * 300.0 / 60
    assert p['minutes'] == pytest.approx(want)


def test_in_the_l4_plan_the_next_stage_is_replay_dev_then_dev_read_then_replay_heldout(tmp_path):
    out = tmp_path / 'out'
    t = B.parse_timing(TIMING)
    _write_gen(out, 'gen-dev', 'olympiadbench', 'dev', [_gen_rec(i) for i in range(DEV_CENSUS)])
    rows = [dict(id=str(i), stratum='gate', window_end=4600) for i in range(2)]
    cen = out / 'census-dev' / 'census'
    cen.mkdir(parents=True)
    (cen / 'olympiadbench-dev.json').write_text(json.dumps(_census('keep-1024', 0.4, rows=rows)))

    def next_stage():
        return next(p['stage'] for p in B.project(out, t, batch=8, cont_batch=4, stages=L4_STAGES) if p['minutes'] > 0)

    assert next_stage() == 'replay-dev'
    rep = out / 'replay-dev' / 'replay'
    rep.mkdir(parents=True)
    for i in range(2):
        (rep / f'olympiadbench-{i}.json').write_text('{}')
    assert next_stage() == 'dev-read'
    p = {x['stage']: x for x in B.project(out, t, batch=8, cont_batch=4)}
    assert p['dev-read']['minutes'] == B.REPORT_MIN and p['dev-read']['unit'] == B.REPORT_MIN
    (out / 'dev-read').mkdir()
    (out / 'dev-read' / 'dev-read.ok').touch()
    assert next_stage() == 'replay-heldout'
    proj = B.project(out, t, batch=8, cont_batch=4, stages=L4_STAGES)
    ok, why = B.fits([x for x in proj if not x.get('conditional')], 4, 'stage')
    assert not ok and 'replay-heldout' in why               # one question at the largest T does not fit 4 minutes


def test_remaining_minutes_from_the_runner_plan(tmp_path):
    (tmp_path / 'plan.json').write_text(json.dumps(dict(session_s=3600, stages=[])))
    (tmp_path / 'preflight.start').write_text('1000')
    assert B.remaining_minutes(tmp_path / 'plan.json', tmp_path / 'preflight.start', now=1600) == pytest.approx(50 - B.MARGIN_MIN)
    assert B.remaining_minutes(tmp_path / 'nope.json', tmp_path / 'preflight.start', now=1600) is None


@pytest.mark.parametrize('fit, minutes, left, stop', [
    ('all', [100, 100], 250, False), ('all', [100, 100], 150, True),
    ('stage', [100, 1000], 150, False), ('stage', [200, 10], 150, True), ('all', [100, 100], None, False)])
def test_fit_rule(fit, minutes, left, stop):
    proj = [dict(stage=f's{i}', minutes=m) for i, m in enumerate(minutes)]
    ok, why = B.fits(proj, left, fit)
    assert ok is (not stop) and why


def test_a_finished_stage_is_not_the_next_stage():
    proj = [dict(stage='gen-dev', minutes=0, unit=5), dict(stage='gen-heldout', minutes=400, unit=25)]
    ok, why = B.fits(proj, 10, 'stage')
    assert not ok and 'gen-heldout' in why


def test_a_resumable_stage_starts_when_one_unit_fits():
    proj = [dict(stage='gen-heldout', minutes=400, unit=25), dict(stage='replay-dev', minutes=100, unit=4)]
    assert B.fits(proj, 30, 'stage')[0] and not B.fits(proj, 20, 'stage')[0]
    assert not B.fits(proj, 450, 'all')[0]


def test_projected_units_are_one_batch_and_one_question_at_the_largest_t(tmp_path):
    p = {x['stage']: x for x in B.project(tmp_path, B.parse_timing(TIMING), batch=8, cont_batch=4)}
    assert p['gen-dev']['unit'] == pytest.approx(B.gen_minutes(1, 8, 0.03, 0.0))
    assert p['replay-heldout']['unit'] == pytest.approx(300.0 / 60)


def test_batch_fits_the_card_at_full_length():
    kv_row = (CAP + 1_000) * L_FULL * 2 * N_KV_HEADS * HEAD_DIM * 2       # bf16 K and V, the plan's 32.8 KB per token
    assert B.kv_bytes_per_token() == L_FULL * 2 * N_KV_HEADS * HEAD_DIM * 2
    assert B.batch_fits(8, total=23e9, weights=9e9, row=kv_row)
    assert not B.batch_fits(12, total=23e9, weights=9e9, row=kv_row)


# --- gates between stages ---------------------------------------------------------------------------------------------------

def test_fake_summaries_validate_and_route():
    for outcome, row in (('pass', 1), ('inconclusive', 6)):
        rows = B.fake_summaries(MIN_GATE, outcome, commit='abc', card='L4')
        assert len(rows) == MIN_GATE
        for r in rows:
            schema.validate_replay(r)
        rep = report.build_report(rows)
        assert rep['route']['row'] == row
        assert B.reread_needed(rep) is (row == 6)


def test_reread_is_not_needed_when_the_gates_were_not_read():
    rep = report.build_report(B.fake_summaries(MIN_GATE - 1, 'inconclusive', commit='abc', card='L4'))
    assert rep['route']['row'] is None and B.reread_needed(rep) is False


# --- the smoke's synthetic inputs -------------------------------------------------------------------------------------------

def _rec(qid, n_prompt, n_gen, kind='length', te=None, think_id=3):
    return schema.validate_gen(dict(
        pool='olympiadbench', id=qid, half='dev', rank=0, n_prompt=n_prompt, n_gen=n_gen, finish_kind=kind, think_end=te,
        repeat_cycle=False, loop_at=None, batch=0, batch_size=1, seed=1, card='L4', build='b', seconds=1.0,
        tok=f'gen/tok/olympiadbench-{qid}.npy', hf_rev='r', dataset_rev='d', transformers='t', think_id=think_id))


def test_smoke_census_keeps_capped_rows_that_exercise_selection():
    rng = np.random.default_rng(0)
    long_ = _rec('1', 150, 4_096)
    short = _rec('2', 150, 1_200)
    stopped = _rec('3', 150, 4_096, kind='stop', te=3_000)
    toks = {r['id']: rng.integers(10, 400, r['n_prompt'] + r['n_gen']) for r in (long_, short, stopped)}
    toks['3'][3_000] = 3
    cen = B.smoke_census([long_, short, stopped], lambda r: toks[r['id']])
    schema.validate_census(cen)
    assert cen['gate_ids'] == [] and [r['id'] for r in cen['rows']] == ['1']
    row = cen['rows'][0]
    assert (row['stratum'], row['window_end'], row['window_end'] - row['window_start']) == ('capped', 4_246, WINDOW)
    assert B.eligible_pages(row['window_start']) > M


def test_smoke_census_refuses_when_nothing_exercises_selection():
    r = _rec('2', 150, 1_200)
    with pytest.raises(SystemExit, match='vacuous'):
        B.smoke_census([r], lambda _: np.arange(1_350) % 300 + 10)


def test_long_record_is_a_capped_trace_at_the_largest_t():
    base = _rec('7', 300, 10)
    prompt = np.arange(300) % 200 + 10
    rec, toks = B.long_record(base, prompt, think_id=3, eos=[2, 5], vocab=TINY['vocab_size'])
    schema.validate_gen(rec)
    assert rec['n_gen'] == CAP and len(toks) == 300 + CAP and toks.dtype == np.int32
    assert not np.isin(toks[300:], [2, 3, 5]).any()
    row = census.census_row(rec, toks, W_RECENT)
    assert (row['stratum'], row['window_end']) == ('capped', 300 + CAP)


# --- the model side ---------------------------------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def saved(tmp_path_factory):
    """A tiny Qwen3_5ForConditionalGeneration checkpoint, as the real repo ships, saved locally."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
    torch.manual_seed(0)
    cfg = Qwen3_5Config(text_config=dict(TINY), tie_word_embeddings=True,
                        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                                           patch_size=4, spatial_merge_size=2, temporal_patch_size=2))
    d = tmp_path_factory.mktemp('ckpt')
    model = Qwen3_5ForConditionalGeneration(cfg).eval()
    model.save_pretrained(d)
    return d, model


def test_load_takes_the_text_model_with_every_weight(saved):
    d, full = saved
    model = PF.load(d, device='cpu')                     # replay.load_model: the loader every stage uses
    assert type(model).__name__ == 'Qwen3_5ForCausalLM' and model.dtype == torch.bfloat16
    want = {k.replace('model.language_model.', 'model.', 1): v for k, v in full.state_dict().items()
            if not k.startswith('model.visual.')}
    got = model.state_dict()
    assert set(got) == set(want)
    for k, v in got.items():                              # random weights: a weight not loaded would differ
        assert torch.equal(v, want[k].to(v.dtype)), k


def _broken(saved, tmp_path, how):
    """The saved checkpoint with one weight missing, or one unexpected weight added."""
    from safetensors.torch import load_file, save_file
    d, _ = saved
    bad = tmp_path / 'bad'
    shutil.copytree(d, bad)
    f = next(bad.glob('*.safetensors'))
    w = {k: v.clone() for k, v in load_file(f).items()}   # copies: Windows refuses to overwrite a mapped file
    gc.collect()
    key = next(k for k in w if k.endswith('layers.0.mlp.gate_proj.weight'))
    if how == 'missing':
        w.pop(key)
    else:
        w[key.replace('gate_proj', 'stray_proj')] = w[key].clone()
    f.unlink()
    save_file(w, f, metadata={'format': 'pt'})
    return bad


@pytest.mark.parametrize('how', ['missing', 'unexpected'])
def test_the_continuation_loads_through_the_checked_loader(saved, tmp_path, how):
    """#91 review: the cont stages run `$PF gen --model <snapshot> -- --continue-capped ...`, so a weight missing from or
    unexpected in the checkpoint stops the continuation before any row is generated."""
    src = tmp_path / 'gen-dev'
    (src / 'gen').mkdir(parents=True)
    (src / 'gen' / 'olympiadbench-dev.jsonl').write_text(json.dumps(_rec('1', 3, 4)) + chr(10), encoding='utf-8')
    with pytest.raises(SystemExit, match=how):
        PF.main(['gen', '--model', str(_broken(saved, tmp_path, how)), '--', '--pool', 'olympiadbench', '--half', 'dev',
                 '--continue-capped', '--new-cap', '9', '--src', str(src), '--out', str(tmp_path / 'cont-dev'),
                 '--batch-size', '2', '--card', 'CPU', '--device', 'cpu'])
    assert not (tmp_path / 'cont-dev' / 'gen').exists()


def test_load_fails_loudly_on_a_missing_weight(saved, tmp_path):
    from safetensors.torch import load_file, save_file
    d, _ = saved
    bad = tmp_path / 'bad'
    shutil.copytree(d, bad)
    f = next(bad.glob('*.safetensors'))
    w = {k: v.clone() for k, v in load_file(f).items()}   # copies: Windows refuses to overwrite a mapped file
    gc.collect()
    w.pop(next(k for k in w if k.endswith('layers.0.mlp.gate_proj.weight')))
    f.unlink()
    save_file(w, f, metadata={'format': 'pt'})
    with pytest.raises(SystemExit, match='missing'):
        PF.load(bad, device='cpu')


def _prompts():
    g = torch.Generator().manual_seed(1)
    return [torch.randint(10, 400, (n,), generator=g).tolist() for n in (70, 66)]


def test_teacher_forced_e1_equals_batched_generate():
    model = tiny_model(seed=2)
    res = PF.tf_check(model, _prompts(), steps=12, pad=0, gap=0.0)
    assert res['steps'] == 2 * 12 and res['top1_agree'] == res['steps'] and res['max_abs'] < 2e-4


def test_teacher_forcing_one_step_off_is_caught(monkeypatch):
    model = tiny_model(seed=2)
    real = PF.arms.decode

    def shifted(model, pre, tokens, steps, arm, **kw):
        res = real(model, pre, tokens, steps, arm, **kw)
        res.logits = torch.roll(res.logits, 1, 0)
        return res

    monkeypatch.setattr(PF.arms, 'decode', shifted)
    with pytest.raises(SystemExit, match='teacher-forced'):
        PF.tf_check(model, _prompts(), steps=12, pad=0, gap=0.0)


def test_compare_checks_top1_only_past_the_gap_and_refuses_a_vacuous_check():
    gen = torch.tensor([[5.0, 0.0, 0.0], [1.0, 0.9, 0.0], [0.0, 3.0, 0.0]])
    tf = torch.tensor([[5.0, 0.1, 0.0], [0.9, 1.0, 0.0], [0.0, 3.0, 0.1]])   # step 1 flips inside a 0.1 gap
    res = PF.compare(gen, tf, gap=0.5)
    assert (res['checked'], res['top1_agree'], res['near_ties']) == (2, 2, 1)
    with pytest.raises(SystemExit, match='teacher-forced'):
        PF.compare(gen, tf, gap=0.0)
    with pytest.raises(SystemExit, match='vacuous'):
        PF.compare(gen, tf, gap=10.0)


def test_timed_model_records_one_time_per_step_and_changes_nothing():
    model = tiny_model(seed=3)
    x = torch.randint(10, 400, (2, 20))
    kw = dict(do_sample=False, max_new_tokens=9, pad_token_id=0)
    want = model.generate(input_ids=x, attention_mask=torch.ones_like(x), **kw)
    timed = PF.TimedModel(model)
    got = timed.generate(input_ids=x, attention_mask=torch.ones_like(x), **kw)
    assert torch.equal(got, want) and len(timed.step_s) == 9 and all(s >= 0 for s in timed.step_s)
    assert timed.generation_config is model.generation_config


def test_fit_steps_recovers_a_linear_step_time():
    s = [0.03 + 2e-6 * i for i in range(4_000)]
    a, b = PF.fit_steps(s)
    assert a == pytest.approx(0.03, rel=1e-6) and b == pytest.approx(2e-6, rel=1e-6)


def test_cache_bytes_counts_kv_and_recurrent_state():
    model = tiny_model(seed=4)
    x = torch.randint(10, 400, (1, 80))
    with torch.no_grad():
        cache = model(x, use_cache=True, logits_to_keep=1).past_key_values
    n_full = TINY['layer_types'].count('full_attention')
    kv = n_full * 2 * TINY['num_key_value_heads'] * 80 * TINY['head_dim'] * 4
    assert PF.cache_bytes(cache) > kv                     # the recurrent and conv states come on top


def test_fit_steps_never_projects_a_falling_step_time():
    a, b = PF.fit_steps([0.04 - 1e-6 * i for i in range(1_000)])
    assert b == 0.0 and a == pytest.approx(0.04 - 1e-6 * 999 / 2)


def _budget(tmp_path, stage, session_s, budget_min, fit='stage'):
    (tmp_path / 't.txt').write_text(TIMING)
    (tmp_path / 'plan.json').write_text(json.dumps(dict(session_s=session_s, stages=[dict(name=stage, budget_min=budget_min)])))
    (tmp_path / 'start').write_text(str(int(time.time())))
    return B.main(['budget', '--timing', str(tmp_path / 't.txt'), '--out', str(tmp_path / 'out'), '--batch', '8',
                   '--cont-batch', '4', '--fit', fit, '--stages', stage, '--plan', str(tmp_path / 'plan.json'),
                   '--start', str(tmp_path / 'start')])


def test_budget_cli_stops_with_3_when_a_unit_does_not_fit_the_session_or_the_stage_budget(tmp_path, capsys):
    batch_min = B.gen_minutes(1, 8, 0.03, 0.0)                   # one batch to the cap at a = 30 ms: 16.4 min
    assert _budget(tmp_path, 'gen-dev', 3_600 * 10, 600) == 0
    assert _budget(tmp_path, 'gen-dev', (batch_min + B.MARGIN_MIN - 1) * 60, 600) == 3
    assert _budget(tmp_path, 'gen-dev', 3_600 * 10, batch_min - 1) == 3
    assert 'DOES NOT FIT' in capsys.readouterr().out


@pytest.mark.parametrize('name, card, ok', [
    ('NVIDIA L4', 'L4', True), ('NVIDIA L40S', 'L4', False), ('NVIDIA A100-SXM4-40GB', 'A100', True),
    ('NVIDIA A100-SXM4-40GB', 'A10', False), ('Tesla T4', 'T4', True), ('NVIDIA L4', 'L40S', False)])
def test_the_card_matches_by_whole_name_parts(name, card, ok):
    assert B.card_matches(name, card) is ok


def test_plan_stage_budgets_fit_the_session():
    for name in PLANS:
        plan = _plan(name)
        assert all(s['budget_min'] <= plan['max_minutes'] - B.MARGIN_MIN for s in plan['stages'])


# --- generation through generate.main -----------------------------------------------------------------------------------

EOS, PAD, THINK = 2, 0, 3


class Tok:
    """The calls generate.py makes on Qwen's tokenizer (transformers 5 returns a dict from apply_chat_template)."""
    eos_token_id, pad_token_id = EOS, PAD

    def apply_chat_template(self, conversation, **kw):
        text = conversation[-1]['content']
        return {'input_ids': [1] + [10 + ord(c) % 400 for c in text] + [4]}

    def convert_tokens_to_ids(self, token):
        return {'</think>': THINK}[token]


def _pool_rows(long_id=None):
    """OlympiadBench-shaped rows whose ids split exactly as SPLIT_COUNTS says; `long_id` gets the longest question."""
    from phase1a.data import half_of
    dev, held = SPLIT_COUNTS['olympiadbench']
    out, n, i = [], {'dev': 0, 'heldout': 0}, 0
    while n['dev'] < dev or n['heldout'] < held:
        h = half_of(i)
        if n[h] < (dev if h == 'dev' else held):
            n[h] += 1
            out.append({'id': i, 'question': 'q' * (500 if i == long_id else 5 + i % 7)})
        i += 1
    return out


def test_longest_prompt_comes_from_the_development_half_only():
    from phase1a.data import half_of
    rows = _pool_rows()
    held = next(r['id'] for r in rows if half_of(r['id']) == 'heldout')
    rows = _pool_rows(long_id=held)                       # the longest question of the pool is held-out
    qid, prompt = PF.longest_dev_prompt(Tok(), loader=lambda *a: rows)
    assert half_of(qid) == 'dev'
    dev_lens = [len(r['question']) for r in rows if half_of(r['id']) == 'dev']
    assert len(prompt) == max(dev_lens) + 2 + len('\n\n') + len(__import__('phase1a.constants').constants.PROMPT_SUFFIX)


def test_gen_runs_generate_main_with_a_timed_model_and_logs_the_step_times(tmp_path):
    model = tiny_model(seed=6)
    timing = tmp_path / 'timing.txt'
    rc = PF.gen(['--pool', 'olympiadbench', '--half', 'dev', '--limit', '4', '--out', str(tmp_path), '--batch-size', '2',
                 '--card', 'CPU', '--device', 'cpu'], load=lambda device: (model, Tok()), loader=lambda *a: _pool_rows(),
                cap=6, timing=timing)
    assert rc == 0 and len((tmp_path / 'gen' / 'olympiadbench-dev.jsonl').read_text().splitlines()) == 4
    g = B.parse_timing(timing.read_text())['gen']
    assert len(g) == 1 and g[0]['batch'] == 2 and g[0]['rows'] == 4 and g[0]['steps'] <= 6


def test_gen_stops_with_3_on_a_development_census_that_stopped(tmp_path):
    cen = tmp_path / 'dev.json'
    cen.write_text(json.dumps(_census('stop', 0.01, 0.01)))
    rc = PF.gen(['--pool', 'olympiadbench', '--half', 'heldout', '--until-exercised', str(MIN_GATE), '--census-dev', str(cen),
                 '--out', str(tmp_path), '--batch-size', '2', '--card', 'CPU', '--device', 'cpu'],
                load=lambda device: (_ for _ in ()).throw(AssertionError('no model is loaded for a stopped census')),
                loader=lambda *a: _pool_rows(), cap=6, timing=None)
    assert rc == 3


def test_the_decode_fit_is_read_from_the_measured_peak():
    # #76: the smoke decides on the measured decode peak (reserved, so fragmentation counts), not on an estimate
    assert B.decode_fits(peak_reserved=17e9, total=23.6e9)
    assert not B.decode_fits(peak_reserved=22.5e9, total=23.6e9)


def test_the_vm_sets_expandable_segments_for_every_stage():
    import pathlib
    vm = pathlib.Path(__file__).resolve().parents[2] / 'colab' / 'vm.sh'
    assert 'export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True' in vm.read_text(encoding='utf-8')


def test_the_smoke_fails_on_any_allocator_oom_retry():
    import pathlib
    vm = pathlib.Path(__file__).resolve().parents[2] / 'colab' / 'vm.sh'
    assert 'memory allocation failed with OOM' in vm.read_text(encoding='utf-8')


def test_setup_does_not_build_causal_conv1d():
    # run-dev-1: the source build ran into its 900 s timeout; the kernel set stays the torch fallback, fixed per run
    import pathlib
    vm = pathlib.Path(__file__).resolve().parents[2] / 'colab' / 'vm.sh'
    assert 'install --no-deps --no-build-isolation causal-conv1d' not in vm.read_text(encoding='utf-8')


# --- #91: the memory floor, the kernels per card, the A100 packs on an L4, the long trace and the smoke's continuation ------

A100_80 = 'NVIDIA A100-SXM4-80GB, 81920 MiB, 8.0'
A100_40 = 'NVIDIA A100-SXM4-40GB, 40960 MiB, 8.0'


def test_the_memory_floor_reads_nvidia_smis_memory_total():
    assert B.mem_ok(A100_80, 70_000) and not B.mem_ok(A100_40, 70_000)
    assert B.main(['mem-floor', A100_80, '70000']) == 0
    assert B.main(['mem-floor', A100_40, '70000']) == 1          # an A100 40 GB passes card-match A100, not this
    assert B.main(['mem-floor', A100_40, '']) == 0               # a plan with no MIN_MIB sets no floor


def test_the_kernels_are_compared_only_with_sessions_on_the_same_card(tmp_path):
    out = tmp_path / 'out'
    for stage, card, line in (('gen-dev', 'A100', 'DeltaNet kernels: fast path ON'),
                              ('replay-dev', 'L4', 'DeltaNet kernels: fast path OFF (torch fallback)')):
        (out / stage).mkdir(parents=True)
        (out / stage / f'kernels-{card}.txt').write_text(line + '\n')
    off = 'DeltaNet kernels: fast path OFF (torch fallback)'
    assert B.kernels_check(off, out, 'L4')[0] and not B.kernels_check(off, out, 'A100')[0]
    assert B.kernels_check(off, tmp_path / 'fresh', 'L4')[0]                    # a first session: nothing to compare
    assert B.main(['kernels', '--line', off, '--out', str(out), '--card', 'L4']) == 0
    assert B.main(['kernels', '--line', 'DeltaNet kernels: fast path ON', '--out', str(out), '--card', 'L4']) == 1


L4_TIMING = """gen batch=8 rows=8 steps=4096 seconds=300.0 a=0.0659 b=3.376e-06
replay olympiadbench-17 T=4204 steps=512 arms=7 seconds=330.0 peak_gb=10.3
replay olympiadbench-17 T=45359 steps=512 arms=7 seconds=371.0 peak_gb=19.8
"""


def _a100(rec):
    return dict(rec, card='A100', batch_size=40, build='4B bf16 · HF transformers · A100')


def _pack(pulled, out_src, stage, files):
    """One stage's folder as the driver pulls it (arcname `<stage>/...`), with its .ok."""
    d = out_src / stage
    for rel, text in files.items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(text, encoding='utf-8')
    (d / f'{stage}.ok').touch()
    pulled.mkdir(parents=True, exist_ok=True)
    with tarfile.open(pulled / f'resume-{stage}.tar.gz', 'w:gz') as t:
        t.add(d, arcname=stage)
    return pulled / f'resume-{stage}.tar.gz'


def test_an_l4_session_takes_the_a100_packs_without_a_refusal(tmp_path, capsys):
    """#91: generation, continuation and census made on the A100 at batch 40 restore into an L4 session at batch 8; the
    finished stages count 0 minutes, and the budget counts only the L4 plan's stages."""
    src, pulled, out = tmp_path / 'a100-out', tmp_path / 'pulled', tmp_path / 'out'
    jl = lambda recs: ''.join(json.dumps(r) + '\n' for r in recs)              # noqa: E731
    dev = [_a100(_gen_rec(i, kind='length', te=None)) for i in range(5)] + [_a100(_gen_rec(i)) for i in range(5, DEV_CENSUS)]
    held = [_a100(_gen_rec(i, half='heldout')) for i in range(60)]           # fewer than ceil(40 / r) = 107: a cut half
    rows = [dict(id=str(i), stratum='gate', window_end=20_000) for i in range(38)] + \
           [dict(id=str(i), stratum='capped', window_end=45_000) for i in range(38, 40)]
    kern = {'kernels-A100.txt': 'DeltaNet kernels: fast path ON\n'}
    cdev = json.dumps(_census('keep-1024', 0.375, rows=rows))
    packs = [_pack(pulled, src, 'gen-dev', {'gen/olympiadbench-dev.jsonl': jl(dev), **kern}),
             _pack(pulled, src, 'cont-dev', {f'gen/olympiadbench-dev.c{C.CONT_CAP}.jsonl': jl(dev[:5]), **kern}),
             _pack(pulled, src, 'census-dev', {'census/olympiadbench-dev.json': cdev}),
             _pack(pulled, src, 'gen-heldout', {'gen/olympiadbench-heldout.jsonl': jl(held), **kern}),
             _pack(pulled, src, 'cont-heldout', kern),
             _pack(pulled, src, 'census-heldout', {'census/olympiadbench-heldout.json': json.dumps(_census('keep-1024', 0.375))})]
    log = B.restore(packs, out)
    assert len([x for x in log if x.startswith('restored')]) == 6
    assert B.kernels_check('DeltaNet kernels: fast path OFF (torch fallback)', out, 'L4')[0]
    t = B.parse_timing(L4_TIMING)
    p = {x['stage']: x for x in B.project(out, t, batch=8, cont_batch=4)}
    assert all(p[s]['minutes'] == 0 for s in ('gen-dev', 'cont-dev', 'gen-heldout', 'cont-heldout'))
    assert p['replay-dev']['minutes'] > 0 and p['replay-dev']['how'].startswith('known')
    (tmp_path / 't.txt').write_text(L4_TIMING)
    plan = dict(session_s=3_600 * 100, stages=[dict(name=s, budget_min=600) for s in L4_STAGES])
    (tmp_path / 'plan.json').write_text(json.dumps(plan))
    (tmp_path / 'start').write_text(str(int(time.time())))
    capsys.readouterr()
    assert B.main(['budget', '--timing', str(tmp_path / 't.txt'), '--out', str(out), '--batch', '8', '--cont-batch', '4',
                   '--fit', 'all', '--plan', str(tmp_path / 'plan.json'), '--start', str(tmp_path / 'start')]) == 0
    text = capsys.readouterr().out
    assert 'projection replay-dev' in text and 'projection gen-' not in text and 'projection cont-' not in text


def test_the_budget_cli_without_a_plan_file_projects_every_stage(tmp_path, capsys):
    (tmp_path / 't.txt').write_text(TIMING)
    assert B.main(['budget', '--timing', str(tmp_path / 't.txt'), '--out', str(tmp_path / 'out'), '--batch', '8',
                   '--cont-batch', '4', '--fit', 'stage', '--plan', str(tmp_path / 'none.json'),
                   '--start', str(tmp_path / 'none')]) == 0
    text = capsys.readouterr().out
    assert all(f'projection {s}:' in text for s in ('gen-dev', 'cont-dev', 'replay-dev', 'reread'))


def test_the_long_trace_is_at_the_continuation_cap_and_its_row_names_an_openable_file(tmp_path):
    base = _rec('7', 300, 10)
    prompt = np.arange(300) % 200 + 10
    rec, toks = B.long_record(base, prompt, think_id=3, eos=[2, 5], vocab=TINY['vocab_size'], cap=C.CONT_CAP)
    assert rec['n_gen'] == C.CONT_CAP and len(toks) == 300 + C.CONT_CAP
    row, path = PF.long_files(tmp_path / 'long', rec, toks)
    cen = schema.validate_census(json.loads(path.read_text(encoding='utf-8')))
    assert cen['rows'] == [row] and (row['stratum'], row['window_end']) == ('capped', 300 + C.CONT_CAP)
    assert np.array_equal(np.load(row['tok']), toks)                          # replay opens exactly this path


def _smoke_first_pass(tmp_path):
    rng = np.random.default_rng(1)
    gen = tmp_path / 'smoke' / 'gen'
    (gen / 'tok').mkdir(parents=True)
    recs = [dict(_rec(q, 150, 4_096), rank=i) for i, q in enumerate('12')]
    for r in recs:
        np.save(gen.parent / r['tok'], rng.integers(10, 400, 150 + 4_096).astype(np.int32))
    (gen / 'olympiadbench-dev.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')
    return gen, recs, rng


def test_the_smoke_census_reads_the_continued_rows(tmp_path):
    gen, recs, rng = _smoke_first_pass(tmp_path)
    cgen = tmp_path / 'smoke' / 'cont' / 'gen'
    (cgen / 'tok').mkdir(parents=True)
    n = 4_096 + 64
    cont = [dict(r, n_gen=n, tok=f"gen/tok/olympiadbench-{r['id']}.c{n}.npy") for r in recs]
    for c, r in zip(cont, recs, strict=True):
        more = rng.integers(10, 400, 64)
        np.save(cgen.parent / c['tok'], np.concatenate([np.load(gen.parent / r['tok']), more]).astype(np.int32))
    (cgen / f'olympiadbench-dev.c{n}.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in cont), encoding='utf-8')
    out = tmp_path / 'smoke' / 'census' / 'olympiadbench-dev.json'
    assert PF.main(['smoke-census', '--gen', str(gen), '--cont', str(cgen), '--cont-cap', str(n), '--out', str(out)]) == 0
    cen = schema.validate_census(json.loads(out.read_text(encoding='utf-8')))
    assert [r['tok'] for r in cen['rows']] == [(cgen.parent / c['tok']).as_posix() for c in cont]
    assert all(r['window_end'] == 150 + n and len(np.load(r['tok'])) == 150 + n for r in cen['rows'])


def test_a_smoke_whose_continuation_continued_nothing_is_vacuous(tmp_path):
    gen, _, _ = _smoke_first_pass(tmp_path)
    with pytest.raises(SystemExit, match='vacuous'):
        PF.main(['smoke-census', '--gen', str(gen), '--cont', str(tmp_path / 'smoke' / 'cont' / 'gen'),
                 '--out', str(tmp_path / 'c.json')])


def test_the_a100_plan_is_priced_at_the_measured_80_gb_rate():
    """#91 follow-up: run-a801a's driver read 15.83 CU/h with the L4 (2.73) also running: the A100 80 GB is ~13.1 CU/h.
    max_cu 135 then binds at 135 / 13.1 x 60 = 618 min, so max_minutes is 618, not 700 (the driver takes the lower)."""
    plan = _plan('plan-a100.json')
    assert (plan['rate_guess'], plan['max_cu'], plan['max_minutes']) == (13.1, 135.0, 618)


def test_the_smoke_records_the_nvidia_smi_peak_of_the_largest_t_replay_alone():
    """#91 follow-up: the L4 pass rule reads allocated, reserved (the replay line) and nvidia-smi over replay-long only."""
    smoke = _branch('smoke')
    assert 'long-vram.txt' in smoke
    assert smoke.index('n0=$(wc -l < $O/vram.csv)') < smoke.index('run $O/replay-long.log') < smoke.index('long-vram.txt')


L4_LONG = 'replay olympiadbench-x T=45327 steps=512 arms=7 seconds=371.0 peak_gb={a} reserved_gb={r}'


@pytest.mark.parametrize('alloc, reserved, smi, ok', [
    (19.83, 21.0, 22528, True),                      # every bound met exactly
    (19.84, 20.0, 21000, False), (19.0, 21.01, 21000, False), (19.0, 20.0, 22529, False),
    (19.0, 20.0, None, False)])                      # no nvidia-smi sample over the replay: fail closed
def test_the_l4_long_replay_passes_only_under_all_three_bounds(alloc, reserved, smi, ok):
    """#91 review: the L4 smoke fails closed at T 45,327: allocated <= 19.83 GiB, reserved <= 21.0 GiB, nvidia-smi over
    that replay <= 22,528 MiB; the message prints all three values."""
    vram = f"replay-long nvidia-smi peak: {'' if smi is None else smi} MiB"
    got, msg = B.long_peak_check(L4_LONG.format(a=alloc, r=reserved), vram)
    assert got is ok
    assert f'allocated {alloc}' in msg and f'reserved {reserved}' in msg and 'nvidia-smi' in msg


def test_the_l4_smoke_stops_on_the_long_peak_check():
    smoke = _branch('smoke')
    i = smoke.index('long-vram.txt')
    check = smoke.index('long-peak', i)
    assert 'if [ "$CARD" = L4 ]' in smoke[i:check + 200]
    assert '> $O/STOP; exit 3' in smoke[check:check + 300]


def test_the_101_resume_command_restores_only_the_development_packs(tmp_path):
    """#101 reuses plan-ablation.json. A pull folder holding #99's ablation packs would restore its .ok files (the stages
    exit "nothing to run" with #99's readout) or its partial packs (commit_once refuses): only run-a11d-dev, and a new
    --local, so #99's pulls are never overwritten."""
    import shlex
    text = (COLAB / 'README.md').read_text(encoding='utf-8')
    sec = text[text.index('### The q4-shadow selector arms (#101)'):]
    cmd = next(ln for ln in sec.splitlines() if 'bundle.py resume-plan' in ln)
    a = shlex.split(cmd)
    pulled = a[a.index('--pulled') + 1:a.index('--local')]
    local = a[a.index('--local') + 1]
    assert [Path(x).name for x in pulled] == ['run-a11d-dev'] and a[a.index('--plan') + 1] == 'colab/plan-ablation.json'
    assert Path(local).name not in ('run-ablation-1', 'run-ab1a', 'run-ab1b', 'run-a11d-dev')
    assert 'run-ablation-1' in sec and 'run-ab1a' in sec and 'never' in sec.lower()
    dev = _pulled(tmp_path / 'run-a11d-dev', 'gen-dev.tar.gz', 'cont-dev.tar.gz', 'census-dev.tar.gz')
    new = B.resume_plan(_plan('plan-ablation.json'), [dev], tmp_path / Path(local).name)
    assert not [r for _, r in new['uploads'] if 'resume-ablation' in r]


def test_the_101_run_section_names_the_set_it_runs():
    sec = (COLAB / 'README.md').read_text(encoding='utf-8').split('### The q4-shadow selector arms (#101)')[1]
    assert '"ARMS": "E3,E3S,A4,A6,A7,A7b,A8"' in sec
    run = sec[sec.index('**Running #101.**'):sec.index('**Cutting the arms.**')]
    assert 'E3,E3S,A4,A6,A7,A7b,A8' in run and '126 min' in run
    assert 'ARMS' not in json.loads((COLAB / 'plan-ablation.json').read_text(encoding='utf-8'))['stages'][-1]['env']


def test_the_101_readme_says_how_to_cut_reread_and_set_arms():
    sec = (COLAB / 'README.md').read_text(encoding='utf-8').split('### The q4-shadow selector arms (#101)')[1]
    assert 'fresh output folder' not in sec and 'fresh `--local` run folder' in sec
    assert '433df39' in sec                                    # #99's summaries are re-read at #99's harness
    assert 'both the `ablation-smoke` and `ablation` stages' in sec
    for fig in ('A6b 0.4751', 'A7b 0.3540', 'A7 0.1792'):      # recomputed with ablation.vram_frac (T 37,236; 128K)
        assert fig in sec, fig
    run = sec[sec.index('**Running #101.**'):sec.index('**Cutting the arms.**')]
    assert '5 + 60 + 15 + 150 = 230 of max_minutes 240' in run
    k128 = sec[sec.index('`vram_frac_128k`, the same rows at T 131,072'):].splitlines()[0]
    assert 'A7b 0.3555' in k128 and 'A6b 0.4794' in k128          # A3's M recomputed at 128K (393 pages)


def _sec_103():
    text = (COLAB / 'README.md').read_text(encoding='utf-8')
    return text, text[text.index('### KIVI-style shadows and the page cache (#103)'):]


def test_the_103_resume_command_pulls_only_the_development_packs_into_a_new_local(tmp_path):
    import shlex
    _, sec = _sec_103()
    run = sec[sec.index('**Running #103.**'):sec.index('**Time.**')]
    a = shlex.split(next(ln for ln in run.splitlines() if 'bundle.py resume-plan' in ln))
    pulled = a[a.index('--pulled') + 1:a.index('--local')]
    local = a[a.index('--local') + 1]
    assert [Path(x).name for x in pulled] == ['run-a11d-dev'] and a[a.index('--plan') + 1] == 'colab/plan-ablation.json'
    assert Path(local).name == 'run-ablation-3'                      # not #99's run-ablation-1 nor #101's run-ablation-2
    assert '"ARMS": "E3,E3S,A6,A7,A9,A10"' in run and 'both the `ablation-smoke` and `ablation` stages' in run
    dev = _pulled(tmp_path / 'run-a11d-dev', 'gen-dev.tar.gz', 'cont-dev.tar.gz', 'census-dev.tar.gz')
    new = B.resume_plan(_plan('plan-ablation.json'), [dev], tmp_path / 'run-ablation-3')
    assert not [r for _, r in new['uploads'] if 'resume-ablation' in r]
    assert 'ARMS' not in json.loads((COLAB / 'plan-ablation.json').read_text(encoding='utf-8'))['stages'][-1]['env']


def test_the_103_readme_gives_the_time_the_vram_and_the_rule():
    text, sec = _sec_103()
    t = sec[sec.index('**Time.**'):]
    for want in ('52.6 s', '7 decodes', '368 s', '110 min', '5 + 60 + 15 + 150 = 230 of max_minutes 240'):
        assert want in t, want
    for fig in ('A9 0.2371 / 0.2921 / 0.4021 / 0.6221', 'A9 0.1792 / 0.1948 / 0.2261 / 0.2886',
                'A10 0.2977 / 0.3527 / 0.4627 / 0.6827', 'A10 0.2412 / 0.2568 / 0.2880 / 0.3505'):
        assert fig in sec, fig                                       # ablation.vram_frac(cache=C), T 37,236 and 128K
    assert 'Amendment 1' in sec and 'vram_frac_128k' in sec and 'Adopted: <arm> C=<c>' in sec
    s101 = text[text.index('### The q4-shadow selector arms (#101)'):text.index('### KIVI-style shadows')]
    assert 'the only adoption reading' not in s101 and 'superseded by #103' in s101


# --- #105: the q8_0 refine run -------------------------------------------------------------------------------------------

ARMS_105 = 'E3,E3S,E1b,A11,A12,A13,A14'   # #105 Amendment 1: A6q is out of the run


def _sec_105():
    text = (COLAB / 'README.md').read_text(encoding='utf-8')
    return text[text.index('### The q8_0 refine and 3- / 4-bit KIVI shadows (#105)'):]


def test_the_105_resume_command_pulls_only_the_development_packs_into_a_new_local(tmp_path):
    import shlex

    from phase1a import ablation
    sec = _sec_105()
    run = sec[sec.index('**Running #105.**'):sec.index('**Time.**')]
    a = shlex.split(next(ln for ln in run.splitlines() if 'bundle.py resume-plan' in ln))
    pulled = a[a.index('--pulled') + 1:a.index('--local')]
    assert [Path(x).name for x in pulled] == ['run-a11d-dev'] and a[a.index('--plan') + 1] == 'colab/plan-ablation.json'
    assert Path(a[a.index('--local') + 1]).name == 'run-ablation-4'       # not run-ablation-1 / -2 / -3
    assert f'"ARMS": "{ARMS_105}"' in run and 'both the `ablation-smoke` and `ablation` stages' in run
    assert ablation._arms(ARMS_105) == tuple(ARMS_105.split(','))          # known arms, already in run order
    for old in ('run-ablation-3', 'run-ad1a', 'run-ad1b'):
        assert old in run                                                  # named among the folders never to pull
    dev = _pulled(tmp_path / 'run-a11d-dev', 'gen-dev.tar.gz', 'cont-dev.tar.gz', 'census-dev.tar.gz')
    new = B.resume_plan(_plan('plan-ablation.json'), [dev], tmp_path / 'run-ablation-4')
    assert not [r for _, r in new['uploads'] if 'resume-ablation' in r]


def test_the_105_readme_gives_the_time_and_the_vram_and_no_drop_rule():
    sec = _sec_105()
    t = sec[sec.index('**Time.**'):]
    for want in ('8 decodes', '52.6 s', '421 s', '126 min', "within the `ablation` stage's 150", 'about 7 min',
                 '5 + 60 + 15 + 150 = 230 of max_minutes 240', 'relative to A6', 'Amendment 1', '115 min'):
        assert want in t, want
    for gone in ('55 s', 'drop A6q first', '9 decodes', '473 s', '142 min'):
        assert gone not in sec, gone                                       # Amendment 1: no time-based drop rule
    assert 'A6q' in sec and 'still runnable' in sec                        # the code stays; only the run set changes
    for fig in ('A6q 0.2958 / 0.3000 / 0.3041 / 0.3124 / 0.3207 / 0.3539', 'A11 0.2338 / 0.2380 / 0.2421 / 0.2504',
                'A13 0.2648 / 0.2690 / 0.2731 / 0.2814 / 0.2897 / 0.3229'):
        assert fig in sec, fig                                             # ablation.vram_frac(cache=C, at=128K), T 37,236
    for rule in ('0.28125', '5.05', 'measurement problem first', 'within 2x', 'K2V4 vs K3V3', 'K3V4 vs K4V3',
                 'the run can stop'):
        assert rule in sec, rule


def test_the_105_readme_scopes_e1b_and_names_the_103_reread_commit():
    sec = _sec_105()
    e1b = sec[sec.index('- **E1b:**'):]
    e1b = e1b[:e1b.index('\n- ')]
    for want in ('within-session', 'same prefill', 'same process', 'cross-session', '2846'):
        assert want in e1b, want                       # a 0 floor does not clear #103's cross-session drift on row 2846
    assert '411d107' in sec and "#103's" in sec        # #103's summaries fail the new CACHE_C schema: re-read at 411d107


# --- #108: the long-context stages --------------------------------------------------------------------------------------------

@pytest.mark.parametrize('stage', ['gen-long-118', 'gen-long-72'])
def test_gen_long_refuses_an_unset_or_empty_cap_long_before_anything_runs(stage):
    body = [ln.strip() for ln in _branch(stage).splitlines() if ln.strip() and not ln.strip().startswith('#')]
    assert body[0].startswith('CAP_LONG=${CAP_LONG:?')                  # ':?' refuses unset and empty alike, exit 1
    assert '--cap-long $CAP_LONG' in _joined(stage)
    for name in ('plan-long-gen-118.json', 'plan-long-gen-72.json',      # PR 2: 25,000 from the pilot (#108 readout)
                 'plan-long-gen-118-ho.json', 'plan-long-gen-72-ho.json'):   # #121: #108's cap
        assert all(s['env'].get('CAP_LONG') == '25000' for s in _plan(name)['stages'])
    for name in ('plan-long-pilot.json', 'plan-long-abl.json', 'plan-long-113.json', 'plan-long-121.json',
                 'plan-long-131.json', 'plan-long-132.json'):
        assert all('CAP_LONG' not in s['env'] for s in _plan(name)['stages'])


def test_the_long_generation_stages_call_longctx_with_the_cards_memory():
    for stage, sub in (('gen-long-pilot', 'pilot'), ('gen-long-118', 'gen'), ('gen-long-72', 'gen')):
        b = _joined(stage)
        assert f'$LONGCTX {sub} --model "$(model)" --out $O --batch-size $BATCH --card $CARD' in b
        assert '--card-gib $(card_gib)' in b and 'kernels_rec' in b
    assert '--target 118000' in _joined('gen-long-118') and '--target 72000' in _joined('gen-long-72')
    assert '$LONGCTX census --gen-long $OUT/gen-long-118 $OUT/gen-long-72 --out $O/census' in _joined('census-long')


def test_the_long_ablation_reads_the_long_census_ids_and_the_arms():
    for stage in ('ablation-long-smoke', 'ablation-long'):
        b = _joined(stage)
        assert '--census $OUT/census-long/census/longbench2-dev.json --census-ids' in b
        assert '${ARMS:+--arms "$ARMS"}' in b and 'commit_once' in b
    assert '--longest' in _joined('ablation-long-smoke') and '--longest' not in _joined('ablation-long')
    assert '$ABLATION --report $O/ablation --out $O/report' in _joined('ablation-long')


def test_only_the_long_smoke_checks_the_chunked_prefill_against_the_one_shot_first():
    # #108 PR 2: 16,000 = 7 chunks of 2,048 and a ragged 1,664, a multiple of fla's 64; a failure exits 3 (STOP, no .ok)
    assert '--prefill-check 16000' in _joined('ablation-long-smoke') and '--prefill-check' not in _joined('ablation-long')
    assert 16_000 % 2_048 == 1_664 and 16_000 % 64 == 0


def test_setup_asserts_longbench_only_when_the_plan_sets_it():
    assert _joined('setup').count('${LONGBENCH:+--long}') == 2              # the first try and the torch-fallback retry
    for name in PLANS:
        long_ = name.startswith('plan-long') or name in ('plan-diag-146.json',      # #146: the long census's rows
                                                         'plan-ablation-147.json')  # #147: #121's long rows
        assert all(('LONGBENCH' in s['env']) == long_ for s in _plan(name)['stages'])


@pytest.mark.parametrize('name, budgets, minutes, cu', [
    ('plan-long-pilot.json', dict(preflight=5, setup=60, **{'gen-long-pilot': 45}), 120, 26.2),
    ('plan-long-gen-118.json', dict(preflight=5, setup=60, **{'gen-long-118': 165}), 240, 52.4),
    ('plan-long-gen-72.json', dict(preflight=5, setup=60, **{'gen-long-72': 165}), 240, 52.4),
    ('plan-long-abl.json', dict(preflight=5, setup=60, **{'census-long': 5, 'ablation-long-smoke': 20,
                                                          'ablation-long': 120}), 220, 48.04),
    ('plan-long-113.json', dict(preflight=5, setup=60, **{'census-long': 5, 'ablation-113-smoke': 15,
                                                          'ablation-113': 145}), 240, 52.4),
    ('plan-long-gen-118-ho.json', dict(preflight=5, setup=60, **{'gen-long-118-ho': 165}), 240, 52.4),
    ('plan-long-gen-72-ho.json', dict(preflight=5, setup=60, **{'gen-long-72-ho': 165}), 240, 52.4),
    ('plan-long-121.json', dict(preflight=5, setup=60, **{'census-long-ho': 5, 'ablation-121-smoke': 15,
                                                          'ablation-121': 145}), 240, 52.4),
    ('plan-long-131.json', dict(preflight=5, setup=50, **{'census-long': 5, 'ablation-131-smoke': 15,   # #135
                                                          'ablation-131': 155}), 240, 52.4),
    ('plan-long-132.json', dict(preflight=5, setup=40, **{'census-long': 5, 'ablation-132-smoke': 15,
                                                          'ablation-132': 165}), 240, 52.4)])
def test_the_long_plans_budgets_are_the_readmes_estimate(name, budgets, minutes, cu):
    plan = _plan(name)
    assert {s['name']: s['budget_min'] for s in plan['stages']} == budgets
    assert plan['max_minutes'] == minutes == sum(budgets.values()) + B.MARGIN_MIN and plan['max_cu'] == cu


def test_every_long_plan_fits_one_vm_session():
    names = sorted(p.name for p in COLAB.glob('plan-long*.json'))
    assert names == ['plan-long-113.json', 'plan-long-121.json', 'plan-long-131.json', 'plan-long-132.json',
                     'plan-long-abl.json',
                     'plan-long-gen-118-ho.json',
                     'plan-long-gen-118.json', 'plan-long-gen-72-ho.json', 'plan-long-gen-72.json', 'plan-long-pilot.json']
    for name in names:                                    # a Colab VM's deadline is 240 min: one plan is one session
        plan = _plan(name)
        assert plan['max_minutes'] <= 240 and sum(s['budget_min'] for s in plan['stages']) <= plan['max_minutes'], name


def test_the_long_ablation_plan_restores_both_targets_packs_and_generates_nothing(tmp_path):
    g118 = _pulled(tmp_path / 'run-long-gen-118-1', 'gen-long-118.tar.gz')
    g72 = _pulled(tmp_path / 'run-long-gen-72-1', 'gen-long-72.partial.tar.gz', 'gen-long-72.tar.gz')
    plan = _plan('plan-long-abl.json')
    new = B.resume_plan(plan, [g118, g72], tmp_path / 'run-long-abl-1')
    remote = {r for _, r in new['uploads'] if 'resume-' in r}
    assert remote == {'/content/resume-gen-long-118.tar.gz', '/content/resume-gen-long-72.tar.gz'}
    assert not [s['name'] for s in plan['stages'] if s['name'].startswith('gen-')]
    assert _needs('census-long') == {'gen-long-118', 'gen-long-72'}


def test_a_gen_plan_resumes_its_own_target_from_its_previous_pull(tmp_path):
    first = _pulled(tmp_path / 'run-long-gen-118-1', 'gen-long-118.partial.tar.gz')
    new = B.resume_plan(_plan('plan-long-gen-118.json'), [first], tmp_path / 'run-long-gen-118-2')
    assert {r for _, r in new['uploads'] if 'resume-' in r} == {'/content/resume-gen-long-118.tar.gz'}
    assert 'restored' in _branch('gen-long-118') and 'restored' in _branch('gen-long-72')


# --- #113: A12's refinements on #108's long rows ------------------------------------------------------------------------------

def test_the_113_stages_replay_the_long_census_rows_with_the_plans_arms_into_their_own_folders():
    for stage in ('ablation-113-smoke', 'ablation-113'):
        b = _joined(stage)
        assert '--census $OUT/census-long/census/longbench2-dev.json --census-ids' in b
        assert '${ARMS:+--arms "$ARMS"}' in b and 'commit_once' in b and 'kernels_rec' in b and 'restored' in b
        assert '--out $O/ablation' in b and f'rm -f $O/{stage}.ok' in b
    assert '--longest' in _joined('ablation-113-smoke') and '--longest' not in _joined('ablation-113')
    assert '$ABLATION --report $O/ablation --out $O/report' in _joined('ablation-113')
    assert '--prefill-check 16000' in _joined('ablation-113-smoke') and '--prefill-check' not in _joined('ablation-113')
    assert not set(LONG_113_STAGES[3:]) & set(LONG_ABL_STAGES)           # no .ok or COMMIT shared with #108's stages


def test_the_113_plan_runs_every_arm_of_the_issue_and_amendment_1():
    from phase1a import ablation
    arms_ = _plan('plan-long-113.json')['stages'][0]['env']['ARMS'].split(',')
    assert ablation._arms(','.join(arms_)) == ('E1b', 'A12', 'E2', 'A15', 'A16', 'A17', 'A18', 'A19', 'A20')
    assert 'E3S' not in arms_                                             # the comparator is A12, the floor E2


def test_the_113_plan_restores_108s_generation_and_census_packs_and_none_into_its_own_stages(tmp_path):
    g118 = _pulled(tmp_path / 'run-g1181b', 'preflight.tar.gz', 'setup.tar.gz', 'gen-long-118.tar.gz')
    g72 = _pulled(tmp_path / 'run-g721c', 'preflight.tar.gz', 'setup.tar.gz', 'gen-long-72.tar.gz')
    labl = _pulled(tmp_path / 'run-labl1a', 'preflight.tar.gz', 'setup.tar.gz', 'census-long.tar.gz',
                   'ablation-long-smoke.tar.gz', 'ablation-long.tar.gz')
    plan = _plan('plan-long-113.json')
    new = B.resume_plan(plan, [g118, g72, labl], tmp_path / 'run-long-113-1')
    remote = {r for _, r in new['uploads'] if 'resume-' in r}
    assert {'/content/resume-gen-long-118.tar.gz', '/content/resume-gen-long-72.tar.gz',
            '/content/resume-census-long.tar.gz'} <= remote
    assert not [r for r in remote if 'ablation-113' in r]                 # #108's packs restore under #108's names only
    assert plan['local'].endswith('run-long-113-1') and plan['session'] == 'dkv-p1a-long-113'
    assert [u for u in plan['uploads']] == [u for u in _plan('plan-long-abl.json')['uploads']]   # the same harness files
    assert _needs('census-long') == {'gen-long-118', 'gen-long-72'} and 'restored' in _branch('census-long')


def test_the_readme_gives_the_113_run_commands():
    text = (COLAB / 'README.md').read_text(encoding='utf-8')
    sec = text[text.index('## #113'):]
    assert 'resume-plan --plan colab/plan-long-113.json' in sec
    assert ('--pulled C:/Strata-exp/dkv-p1a/run-g1181b C:/Strata-exp/dkv-p1a/run-g721c C:/Strata-exp/dkv-p1a/run-labl1a'
            in sec.replace(' \\\n  ', ' '))
    assert 'ablation-113-smoke' in sec and 'seconds=' in sec and 'verdict_113' in sec


# --- #121: the one held-out run (LongBench v2's held-out half) -----------------------------------------------------------------

@pytest.mark.parametrize('stage, target', [('gen-long-118-ho', 118_000), ('gen-long-72-ho', 72_000)])
def test_the_held_out_generation_is_108s_on_the_held_out_half_under_121(stage, target):
    body = [ln.strip() for ln in _branch(stage).splitlines() if ln.strip() and not ln.strip().startswith('#')]
    assert body[0].startswith('CAP_LONG=${CAP_LONG:?')
    b = _joined(stage)
    assert (f'$LONGCTX gen --model "$(model)" --out $O --batch-size $BATCH --card $CARD --cap-long $CAP_LONG --target '
            f'{target} --half heldout --heldout-issue 121 --card-gib $(card_gib)') in b
    assert 'kernels_rec' in b and 'restored' in b and 'commit_once' in b            # #121: its commit recorded at generation


def test_the_held_out_census_and_ablation_read_only_held_out_at_the_generations_commit():
    c = _joined('census-long-ho')
    assert ('$LONGCTX census --gen-long $OUT/gen-long-118-ho $OUT/gen-long-72-ho --out $O/census --half heldout '
            '--heldout-issue 121') in c
    assert 'same_commit_as gen-long-118-ho gen-long-72-ho' in c and 'commit_once' in c
    for stage in ('ablation-121-smoke', 'ablation-121'):
        b = _joined(stage)
        assert ('--census $OUT/census-long-ho/census/longbench2-heldout.json --census-ids --heldout-issue 121 '
                '--ring-c A12=48,A16=64,A20=48') in b
        assert '${ARMS:+--arms "$ARMS"}' in b and 'commit_once' in b and 'kernels_rec' in b and 'restored' in b
        assert 'same_commit_as census-long-ho' in b and '--out $O/ablation' in b
    assert '--longest' in _joined('ablation-121-smoke') and '--prefill-check 16000' in _joined('ablation-121-smoke')
    assert '--longest' not in _joined('ablation-121') and '--prefill-check' not in _joined('ablation-121')
    assert '$ABLATION --report $O/ablation --out $O/report' in _joined('ablation-121')
    text = (COLAB / 'vm.sh').read_text(encoding='utf-8')
    assert 'same_commit_as() {' in text


def test_only_121s_stages_touch_the_long_pools_held_out_half():
    for stage in STAGES:
        b = _joined(stage)
        held = '--heldout-issue' in b or 'longbench2-heldout' in b or '-ho' in b.replace('--', '')
        if stage in HO_STAGES:
            assert '--heldout-issue 121' in b, stage
        elif stage in ABL_147_STAGES[3:]:                                # #147's registration: #121's rows, replayed
            assert '--heldout-issue 147' in b and '--heldout-issue 121' not in b, stage
        else:
            assert not held, stage                                     # every other stage: development only
        if stage not in HO_STAGES and ('$LONGCTX' in b or 'longbench2' in b):
            assert '--half heldout' not in b, stage
    assert not set(HO_STAGES) & set(LONG_ABL_STAGES + LONG_113_STAGES + LONG_GEN_118 + LONG_GEN_72)


def test_the_121_plan_runs_the_registered_arms():
    from phase1a import ablation
    arms_ = _plan('plan-long-121.json')['stages'][0]['env']['ARMS'].split(',')
    assert ablation._arms(','.join(arms_)) == tuple(a for a in ablation.ORDER if a in ablation.ARMS_121)
    assert set(arms_) == set(ablation.ARMS_121)


def test_the_121_plans_restore_only_held_out_packs(tmp_path):
    g118 = _pulled(tmp_path / 'run-ho-118-1', 'preflight.tar.gz', 'setup.tar.gz', 'gen-long-118-ho.tar.gz')
    g72 = _pulled(tmp_path / 'run-ho-72-1', 'preflight.tar.gz', 'setup.tar.gz', 'gen-long-72-ho.tar.gz')
    plan = _plan('plan-long-121.json')
    new = B.resume_plan(plan, [g118, g72], tmp_path / 'run-long-121-1')
    remote = {r for _, r in new['uploads'] if 'resume-' in r}
    assert remote == {'/content/resume-gen-long-118-ho.tar.gz', '/content/resume-gen-long-72-ho.tar.gz'}
    assert plan['session'] == 'dkv-p1a-long-121' and plan['local'].endswith('run-long-121-1')
    for name, sess in (('plan-long-gen-118-ho.json', 'dkv-p1a-long-gen-118-ho'), ('plan-long-gen-72-ho.json',
                                                                                    'dkv-p1a-long-gen-72-ho')):
        assert _plan(name)['session'] == sess and _plan(name)['local'].endswith(sess.replace('dkv-p1a-', 'run-') + '-1')
    for name in ('plan-long-gen-118-ho.json', 'plan-long-gen-72-ho.json', 'plan-long-121.json'):
        assert _plan(name)['uploads'] == _plan('plan-long-abl.json')['uploads']      # the same harness files


def test_the_readme_gives_the_121_run_commands_and_its_budget():
    text = (COLAB / 'README.md').read_text(encoding='utf-8')
    sec = text[text.index('## #121'):].replace(' \\\n  ', ' ')
    for plan in ('plan-long-gen-118-ho.json', 'plan-long-gen-72-ho.json', 'plan-long-121.json'):
        assert plan in sec, plan
    assert ('resume-plan --plan C:/Strata-exp/dkv-p1a/plan-long-121-pinned.json '
            '--pulled C:/Strata-exp/dkv-p1a/run-long-gen-118-ho-1 '
            'C:/Strata-exp/dkv-p1a/run-long-gen-72-ho-1') in sec
    assert 'verdict_121' in sec and '615' in sec and 'seconds=' in sec and 'chosen on dev rows already seen' in sec


# --- #121 review: one commit pinned across the held-out stages, refused before any model load --------------------------------

HO_PLANS = ('plan-long-gen-118-ho.json', 'plan-long-gen-72-ho.json', 'plan-long-121.json')


def _commands(stage):
    """The branch's commands in order, comments and blank lines dropped."""
    return [ln.strip() for ln in _joined(stage).splitlines() if ln.strip() and not ln.strip().startswith('#')]


@pytest.mark.parametrize('stage', PINNED_STAGES)
def test_every_held_out_stage_checks_the_pinned_commit_before_anything_else(stage):
    cmds = [c for c in _commands(stage) if not c.startswith('CAP_LONG=')]
    assert cmds[0] == 'expect_commit', cmds[:2]
    for stage_ in STAGES:
        if stage_ not in PINNED_STAGES:
            assert 'expect_commit' not in _branch(stage_), stage_


@pytest.mark.parametrize('stage, other', [('gen-long-118-ho', 'gen-long-72-ho'), ('gen-long-72-ho', 'gen-long-118-ho')])
def test_each_held_out_generation_matches_the_others_commit_when_it_has_run(stage, other):
    b = _joined(stage)
    assert f'same_commit_if_ran {other}' in b and b.index(f'same_commit_if_ran {other}') < b.index('$LONGCTX')
    assert b.index('expect_commit') < b.index('need setup')


@pytest.mark.skipif(_bash() is None, reason='no bash')
@pytest.mark.parametrize('expect, code, said', [(None, 1, 'EXPECT_COMMIT'), ('', 1, 'EXPECT_COMMIT'),
                                                ('def', 1, 'refusing'), ('abc', 0, 'MATCH')])
def test_expect_commit_refuses_an_unpinned_or_another_commit(expect, code, said):
    fn = _vm_function('expect_commit')
    env = '' if expect is None else f"EXPECT_COMMIT='{expect}'; "
    r = subprocess.run([_bash(), '-c', f'set -u; {env}STAGE=gen-long-72-ho; COMMIT=abc\n{fn}\nexpect_commit'],
                       capture_output=True, text=True)
    assert r.returncode == code and said in r.stdout, r.stdout + r.stderr


@pytest.mark.skipif(_bash() is None, reason='no bash')
def test_same_commit_if_ran_passes_an_absent_stage_and_refuses_another_commit(tmp_path):
    fns = _vm_function('same_commit_as') + '\n' + _vm_function('same_commit_if_ran')

    def call():
        return subprocess.run([_bash(), '-c', f'set -u; OUT={tmp_path.as_posix()}; COMMIT=abc\n{fns}\n'
                               'same_commit_if_ran gen-long-118-ho'], capture_output=True, text=True)
    assert call().returncode == 0                                        # 118-ho not here (another VM): nothing to match
    (tmp_path / 'gen-long-118-ho').mkdir()
    (tmp_path / 'gen-long-118-ho' / 'COMMIT').write_text('abc\n')
    r = call()
    assert r.returncode == 0 and 'MATCH' in r.stdout
    (tmp_path / 'gen-long-118-ho' / 'COMMIT').write_text('def\n')
    r = call()
    assert r.returncode == 1 and 'refusing' in r.stdout, r.stdout + r.stderr


def test_pin_writes_the_commit_into_every_held_out_stage_and_refuses_otherwise(tmp_path):
    sha = 'a' * 40
    for name in HO_PLANS + ('plan-long-131.json', 'plan-long-132.json', 'plan-ablation-147.json'):
        out = tmp_path / f'pinned-{name}'
        assert B.main(['pin', '--plan', str(COLAB / name), '--commit', sha, '--write', str(out)]) in (0, None)
        plan = json.loads(out.read_text(encoding='utf-8'))
        assert all(s['env']['EXPECT_COMMIT'] == sha for s in plan['stages'])
        assert {k: v for k, v in plan.items() if k != 'stages'} == {k: v for k, v in _plan(name).items() if k != 'stages'}
        again = B.resume_plan(plan, [], tmp_path / 'run-x')                # a resumed copy keeps the pin
        assert all(s['env']['EXPECT_COMMIT'] == sha for s in again['stages'])
    with pytest.raises(SystemExit, match='EXPECT_COMMIT'):
        B.main(['pin', '--plan', str(COLAB / 'plan-long-113.json'), '--commit', sha, '--write', str(tmp_path / 'x.json')])
    with pytest.raises(SystemExit, match='commit'):
        B.main(['pin', '--plan', str(COLAB / 'plan-long-121.json'), '--commit', 'abc', '--write', str(tmp_path / 'y.json')])


def test_the_readme_pins_the_commit_and_records_b_not_computed():
    sec = (COLAB / 'README.md').read_text(encoding='utf-8')
    sec = sec[sec.index('## #121'):].replace(' \\\n  ', ' ')
    for name in HO_PLANS:
        assert f'pin --plan colab/{name}' in sec, name
    assert 'EXPECT_COMMIT' in sec and 'b is not computed' in sec and 'A19' in sec


# --- #131: the late refine and the residual on A16, #113's 15 dev rows, pinned -----------------------------------------------

def test_the_131_stages_replay_113s_15_dev_rows_at_c_64_into_their_own_folders():
    from phase1a import ablation
    ids = ' '.join(ablation.DEV_ROWS_131)
    for stage in ('ablation-131-smoke', 'ablation-131'):
        b = _joined(stage)
        assert f'--census $OUT/census-long/census/longbench2-dev.json --ids {ids}' in b, stage
        assert '--ring-c A16=64,A16L=64,A16R=64,A16LR=64' in b and '--census-ids' not in b
        assert '${ARMS:+--arms "$ARMS"}' in b and 'commit_once' in b and 'kernels_rec' in b and 'restored' in b
        assert '--out $O/ablation' in b and f'rm -f $O/{stage}.ok' in b and '--heldout-issue' not in b
    assert '--longest' in _joined('ablation-131-smoke') and '--prefill-check 16000' in _joined('ablation-131-smoke')
    assert '--longest' not in _joined('ablation-131') and '--prefill-check' not in _joined('ablation-131')
    assert '$ABLATION --report $O/ablation --out $O/report' in _joined('ablation-131')
    assert not set(LONG_131_STAGES[3:]) & set(LONG_113_STAGES + LONG_ABL_STAGES + LONG_121_STAGES)


def test_the_131_plan_runs_the_registered_arms_from_113s_census_pack(tmp_path):
    from phase1a import ablation
    arms_ = _plan('plan-long-131.json')['stages'][0]['env']['ARMS'].split(',')
    assert ablation._arms(','.join(arms_)) == tuple(a for a in ablation.ORDER if a in ablation.PLAN_ARMS_131)
    assert set(arms_) == set(ablation.PLAN_ARMS_131) == set(ablation.ARMS_131) and {'E2', 'E3'} <= set(arms_)
    t113 = _pulled(tmp_path / 'run-t1131d', 'preflight.tar.gz', 'setup.tar.gz', 'census-long.tar.gz',
                   'ablation-113-smoke.tar.gz', 'ablation-113.tar.gz')
    plan = _plan('plan-long-131.json')
    new = B.resume_plan(plan, [t113], tmp_path / 'run-long-131-1')
    remote = {r for _, r in new['uploads'] if 'resume-' in r}
    assert '/content/resume-census-long.tar.gz' in remote and not [r for r in remote if '131' in r]
    assert plan['session'] == 'dkv-p1a-long-131' and plan['local'].endswith('run-long-131-1')
    assert plan['uploads'] == _plan('plan-long-abl.json')['uploads']


# The census rows' token files live in the generation packs (/content/dkv-out/gen-long-118/.../tok): a census-long restore
# needs both, oldest first, as #113's command and the plan-l131r* / plan-l132r* runs (PR #148 review)
GEN_PULLS = 'C:/Strata-exp/dkv-p1a/run-g1181b C:/Strata-exp/dkv-p1a/run-g721c'


def test_the_readme_gives_the_131_run_commands():
    sec = (COLAB / 'README.md').read_text(encoding='utf-8')
    sec = sec[sec.index('## #131'):].replace(' \\\n  ', ' ')
    assert 'pin --plan colab/plan-long-131.json' in sec and 'EXPECT_COMMIT' in sec
    assert ('resume-plan --plan C:/Strata-exp/dkv-p1a/plan-long-131-pinned.json '
            f'--pulled {GEN_PULLS} C:/Strata-exp/dkv-p1a/run-t1131d --local') in sec
    assert (f'--pulled {GEN_PULLS} C:/Strata-exp/dkv-p1a/run-t1131d C:/Strata-exp/dkv-p1a/run-long-131-1 '
            '--local') in sec                                   # a cut session: the same packs, its own pull last
    assert 'verdict_131' in sec and 'seconds=' in sec


# --- #132: StrataFlux's arms on #113's 15 dev rows, pinned -------------------------------------------------------------------

def test_the_132_stages_replay_113s_15_dev_rows_into_their_own_folders():
    from phase1a import ablation
    ids = ' '.join(ablation.DEV_ROWS_132)
    for stage in ('ablation-132-smoke', 'ablation-132'):
        b = _joined(stage)
        assert f'--census $OUT/census-long/census/longbench2-dev.json --ids {ids}' in b, stage
        assert '--ring-c A16=64,SFA16=64' in b and 'expect_commit' in b
        assert '${ARMS:+--arms "$ARMS"}' in b and 'commit_once' in b and 'kernels_rec' in b and 'restored' in b
        assert '--out $O/ablation' in b and f'rm -f $O/{stage}.ok' in b and '--heldout-issue' not in b
    assert '--longest' in _joined('ablation-132-smoke') and '--prefill-check 16000' in _joined('ablation-132-smoke')
    assert '--longest' not in _joined('ablation-132') and '$ABLATION --report $O/ablation --out $O/report' in _joined(
        'ablation-132')
    assert not set(LONG_132_STAGES[3:]) & set(LONG_113_STAGES + LONG_131_STAGES + LONG_121_STAGES)


def test_the_132_plan_runs_the_registered_arms_from_113s_census_pack(tmp_path):
    from phase1a import ablation
    arms_ = _plan('plan-long-132.json')['stages'][0]['env']['ARMS'].split(',')
    assert ablation._arms(','.join(arms_)) == tuple(a for a in ablation.ORDER if a in ablation.PLAN_ARMS_132)
    assert set(arms_) == set(ablation.ARMS_132)
    t113 = _pulled(tmp_path / 'run-t1131d', 'preflight.tar.gz', 'setup.tar.gz', 'census-long.tar.gz',
                   'ablation-113-smoke.tar.gz', 'ablation-113.tar.gz')
    plan = _plan('plan-long-132.json')
    new = B.resume_plan(plan, [t113], tmp_path / 'run-long-132-1')
    remote = {r for _, r in new['uploads'] if 'resume-' in r}
    assert '/content/resume-census-long.tar.gz' in remote and not [r for r in remote if '132' in r]
    assert plan['session'] == 'dkv-p1a-long-132' and plan['local'].endswith('run-long-132-1')
    assert plan['uploads'] == _plan('plan-long-abl.json')['uploads']


def test_the_readme_gives_the_132_run_commands():
    sec = (COLAB / 'README.md').read_text(encoding='utf-8')
    sec = sec[sec.index('## #132'):].replace(' \\\n  ', ' ')
    assert 'pin --plan colab/plan-long-132.json' in sec and 'EXPECT_COMMIT' in sec
    assert ('resume-plan --plan C:/Strata-exp/dkv-p1a/plan-long-132-pinned.json '
            f'--pulled {GEN_PULLS} C:/Strata-exp/dkv-p1a/run-t1131d --local') in sec
    assert (f'--pulled {GEN_PULLS} C:/Strata-exp/dkv-p1a/run-t1131d C:/Strata-exp/dkv-p1a/run-long-132-1 '
            '--local') in sec                                   # a cut session: the same packs, its own pull last
    assert 'verdict_132' in sec and 'seconds=' in sec and 'no published KVarN result' in sec


# --- #137: RULER ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', ['plan-ruler-137-pilot.json', 'plan-ruler-137.json'])
def test_the_ruler_plans_fit_one_session_on_an_a100_80(name):
    plan = _plan(name)
    assert plan['gpu'] == 'A100' and plan['max_minutes'] <= 240
    assert sum(s['budget_min'] for s in plan['stages']) <= plan['max_minutes'] - 10   # PR #144 review: a 10 min margin
    assert all(s['env']['MIN_MIB'] == '70000' for s in plan['stages'])     # an A100 40 GB is refused at preflight


def test_the_main_runs_projection_budget_sits_inside_its_stage():
    stage = next(s for s in _plan('plan-ruler-137.json')['stages'] if s['name'] == 'ruler-137')
    m = _joined('ruler-137')
    assert '--budget-min 220' in m and stage['budget_min'] == 195          # Amendment 4: 5-arm projection; stage resumes


def test_setup_fetches_the_pinned_ruler_sets_only_when_the_plan_asks():
    b = _joined('setup')
    assert '${RULER:+' in b or '[ -n "${RULER:-}" ]' in b
    assert 'phase1a.ruler fetch' in b or '$RULER_CLI fetch' in b
    assert b.index('fetch') > b.index('snapshot_download')


def test_the_ruler_smoke_runs_the_prefill_check_and_every_arm_on_the_longest_smoke_row():
    b = _joined('ruler-137-smoke')
    assert '$RULER_CLI smoke' in b and '--prefill-check 16000' in b and 'commit_once' in b
    assert b.index('commit_once') < b.index('$RULER_CLI')


def test_the_ruler_pilot_and_main_run_their_own_commands_resumably():
    p, m = _joined('ruler-137-pilot'), _joined('ruler-137')
    assert '$RULER_CLI pilot' in p and 'A16' not in p
    assert '$RULER_CLI main' in m and '--pilot $OUT/ruler-137-pilot' in m and '--n $N' in m and '--budget-min' in m
    assert '$RULER_CLI report' in m and m.index('$RULER_CLI main') < m.index('$RULER_CLI report')
    assert all(s in B.RESUMABLE for s in ('ruler-137-smoke', 'ruler-137-pilot', 'ruler-137'))


# --- #146: the length diagnostics, #113's 15 dev rows at 32K, 64K and full length, pinned ----------------------------------

def test_the_146_stage_replays_113s_15_dev_rows_at_three_lengths_into_their_own_folders():
    from phase1a import ablation
    ids = ' '.join(ablation.DEV_ROWS_131)
    b = _joined('diag-146')
    runs = [c for c in _commands('diag-146') if '$ABLATION' in c]
    assert len(runs) == 3 and b.index('--truncate 32768') < b.index('--truncate 65536') < b.index('--out $O/full')
    for c, out in zip(runs, ('$O/t32768', '$O/t65536', '$O/full'), strict=True):
        assert f'--census $OUT/census-long/census/longbench2-dev.json --ids {ids}' in c
        assert '--ring-c A16=64' in c and '--log-146' in c and f'--out {out}' in c and '${ARMS:+--arms "$ARMS"}' in c
        assert '--heldout-issue' not in c and '--census-ids' not in c and '--report' not in c and '--longest' not in c
    assert '--truncate' not in runs[2]
    assert 'expect_commit' in b and 'commit_once' in b and 'kernels_rec' in b and 'restored' in b
    assert 'rm -f $O/diag-146.ok' in b
    assert not set(DIAG_146_STAGES[3:]) & set(LONG_113_STAGES + LONG_131_STAGES + LONG_132_STAGES + LONG_121_STAGES)


def test_the_146_plan_restores_113s_census_and_states_its_budget(tmp_path):
    from phase1a import ablation
    plan = _plan('plan-diag-146.json')
    arms_ = plan['stages'][0]['env']['ARMS']
    assert ablation._arms(arms_) == ('E2', 'A16')
    assert {s['name']: s['budget_min'] for s in plan['stages']} == {'preflight': 5, 'setup': 40, 'census-long': 5,
                                                                     'diag-146': 135}
    assert plan['max_minutes'] == 5 + 40 + 5 + 135 + B.MARGIN_MIN <= 240 and plan['max_cu'] == 42.6
    assert 'run-t1131d' in plan['_comment'] and 'estimate' in plan['_comment']
    t113 = _pulled(tmp_path / 'run-t1131d', 'preflight.tar.gz', 'setup.tar.gz', 'census-long.tar.gz',
                   'ablation-113-smoke.tar.gz', 'ablation-113.tar.gz')
    g118 = _pulled(tmp_path / 'run-g1181b', 'gen-long-118.tar.gz')
    g72 = _pulled(tmp_path / 'run-g721c', 'gen-long-72.tar.gz')
    new = B.resume_plan(plan, [g118, g72, t113], tmp_path / 'run-diag-146-1')
    remote = {r for _, r in new['uploads'] if 'resume-' in r}
    assert {'/content/resume-gen-long-118.tar.gz', '/content/resume-gen-long-72.tar.gz',   # the token files
            '/content/resume-census-long.tar.gz'} <= remote and not [r for r in remote if '146' in r]
    assert new['_comment'] == plan['_comment']
    assert plan['session'] == 'dkv-p1a-diag-146' and plan['local'].endswith('run-diag-146-1')
    assert plan['uploads'] == _plan('plan-long-abl.json')['uploads']
    sha = 'b' * 40
    out = tmp_path / 'pinned.json'
    assert B.main(['pin', '--plan', str(COLAB / 'plan-diag-146.json'), '--commit', sha, '--write', str(out)]) in (0, None)
    pinned = json.loads(out.read_text(encoding='utf-8'))
    assert pinned['_comment'] == plan['_comment'] and all(s['env']['EXPECT_COMMIT'] == sha for s in pinned['stages'])


def test_the_readme_gives_the_146_run_commands():
    sec = (COLAB / 'README.md').read_text(encoding='utf-8')
    sec = sec[sec.index('## #146'):].replace(' \\\n  ', ' ')
    assert 'pin --plan colab/plan-diag-146.json' in sec and 'EXPECT_COMMIT' in sec
    assert ('resume-plan --plan C:/Strata-exp/dkv-p1a/plan-diag-146-pinned.json '
            f'--pulled {GEN_PULLS} C:/Strata-exp/dkv-p1a/run-t1131d --local') in sec
    assert 'never held-out' in sec and 'seconds=' in sec
    # PR #148 review: what a truncated replay is and is not
    assert 'different context' in sec and 'one-shot' in sec and 'chunked' in sec and 'shortest first' in sec
    assert 'prompt_kept' in sec


# --- #147: A16R's held-out confirmation, #121's 18 held-out rows, pinned ------------------------------------------------------

def test_the_147_stages_replay_121s_18_held_out_rows_under_147s_registration():
    from phase1a import ablation
    for stage in ABL_147_STAGES[3:]:          # the census's gate_ids: check_registration holds them to HELDOUT_ROWS_121
        b = _joined(stage)
        assert ('--census $OUT/census-long-ho/census/longbench2-heldout.json --census-ids --heldout-issue 147') in b, stage
        assert '--ring-c A16=64,A16R=64,SFA16=64' in b and '--ids' not in b and 'expect_commit' in b
        assert '${ARMS:+--arms "$ARMS"}' in b and 'commit_once' in b and 'kernels_rec' in b and 'restored' in b
        assert '--out $O/ablation' in b and f'rm -f $O/{stage}.ok' in b and 'same_commit_as' not in b
        assert not set(ablation.DEV_ROWS_131) & set(b.split()) and not set(ablation.HELDOUT_ROWS_121) & set(b.split())
    smoke, main = _joined('ablation-147-smoke'), _joined('ablation-147')
    assert '--longest' in smoke and '--prefill-check 16000' in smoke and '--fast-cut-147' not in smoke
    assert '--longest' not in main and '--fast-cut-147' in main and '$ABLATION --report $O/ablation --out $O/report' in main
    assert not set(ABL_147_STAGES[3:]) & set(HO_STAGES + LONG_131_STAGES + LONG_132_STAGES)


def test_the_147_plan_runs_the_registered_arms_from_121s_held_out_packs(tmp_path):
    from phase1a import ablation
    plan = _plan('plan-ablation-147.json')
    arms_ = plan['stages'][0]['env']['ARMS']
    assert ablation._arms(arms_) == tuple(a for a in ablation.ORDER if a in ablation.ARMS_147)
    assert set(arms_.split(',')) == set(ablation.ARMS_147)
    assert {s['name']: s['budget_min'] for s in plan['stages']} == {'preflight': 5, 'setup': 40, 'census-long-ho': 5,
                                                                     'ablation-147-smoke': 15, 'ablation-147': 140}
    assert plan['max_minutes'] == 5 + 40 + 5 + 15 + 140 + B.MARGIN_MIN <= 240 and plan['max_cu'] == 46.9
    assert 'run-l1312d' in plan['_comment'] and 'estimate' in plan['_comment']
    assert 'SFA16' in plan['_comment'] and '87 s' in plan['_comment']             # #147 Amendment 1: #132's smoke
    g118 = _pulled(tmp_path / 'run-h18r1b', 'gen-long-118-ho.tar.gz')
    g72 = _pulled(tmp_path / 'run-h721a', 'gen-long-72-ho.tar.gz')
    c121 = _pulled(tmp_path / 'run-h1211c', 'preflight.tar.gz', 'census-long-ho.tar.gz', 'ablation-121-smoke.tar.gz',
                   'ablation-121.tar.gz')
    new = B.resume_plan(plan, [g118, g72, c121], tmp_path / 'run-ablation-147-1')
    remote = {r for _, r in new['uploads'] if 'resume-' in r}
    assert {'/content/resume-gen-long-118-ho.tar.gz', '/content/resume-gen-long-72-ho.tar.gz',
            '/content/resume-census-long-ho.tar.gz'} <= remote and not [r for r in remote if '147' in r]
    assert new['_comment'] == plan['_comment']
    assert plan['session'] == 'dkv-p1a-ablation-147' and plan['local'].endswith('run-ablation-147-1')
    assert plan['uploads'] == _plan('plan-long-abl.json')['uploads']


def test_the_readme_gives_the_147_run_commands():
    sec = (COLAB / 'README.md').read_text(encoding='utf-8')
    sec = sec[sec.index('## #147'):].replace(' \\\n  ', ' ')
    assert 'pin --plan colab/plan-ablation-147.json' in sec and 'EXPECT_COMMIT' in sec
    assert ('resume-plan --plan C:/Strata-exp/dkv-p1a/plan-ablation-147-pinned.json '
            '--pulled C:/Strata-exp/dkv-p1a/run-h18r1b C:/Strata-exp/dkv-p1a/run-h721a C:/Strata-exp/dkv-p1a/run-h1211c') in sec
    assert 'verdict_147' in sec and 'fast cut' in sec and '--heldout-issue 147' in sec
    # #147 Amendment 1: SFA16 a second candidate, the pick's order, raw bytes beside sectors, the grown plan
    assert 'SFA16' in sec and 'pick_147' in sec and 'META_BITS_132' in sec and 'raw' in sec and '215 min' in sec
