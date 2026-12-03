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
from phase1a.constants import CAP, DEV_CENSUS, HEAD_DIM, L_FULL, MIN_GATE, N_KV_HEADS, SPLIT_COUNTS, W_RECENT, WINDOW, M
from phase1a.tiny import TINY, tiny_model

ROOT = Path(__file__).resolve().parents[2]
COLAB = ROOT / 'colab'
STAGES = ('preflight', 'setup', 'smoke', 'budget', 'gen-dev', 'census-dev', 'replay-dev', 'dev-read', 'gen-heldout',
          'census-heldout', 'replay-heldout', 'report', 'reread')
DEV_PLAN_END = 'dev-read'                                 # #84: the premise is read on development before held-out is bought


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


@pytest.mark.parametrize('name, stages', [('plan.json', STAGES), ('plan-dev.json', STAGES[:STAGES.index(DEV_PLAN_END) + 1])])
def test_plan_stages_in_order_each_gated_and_budgeted(name, stages):
    plan = _plan(name)
    assert tuple(s['name'] for s in plan['stages']) == stages
    for s in plan['stages']:
        assert s['cmd'] == B.stage_cmd(s['name'])
        assert s['out'] == f"/content/dkv-out/{s['name']}"
        assert s['budget_min'] > 0
        assert s.get('setup', False) == (s['name'] == 'setup')
    assert plan['max_minutes'] <= 12 * 60                 # a notebook runs at most 12 hours in general
    # the driver's deadline is min(max_minutes, max_cu / rate x 60): max_cu is the minutes at the plan's rate, no lower
    assert plan['max_cu'] >= plan['rate_guess'] * plan['max_minutes'] / 60 - 0.05


@pytest.mark.parametrize('name', ['plan.json', 'plan-dev.json'])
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
    labels = {w for m in re.finditer(r'^([a-z|-]+)\)', text, re.M) for w in m.group(1).split('|')}
    assert set(STAGES) <= labels, sorted(set(STAGES) - labels)


def _branch(stage):
    """The vm.sh case branch of one stage, its label line through its `;;`."""
    text = (COLAB / 'vm.sh').read_text(encoding='utf-8')
    m = re.search(rf'^{re.escape(stage)}\)(.*?)^\s*(?:ok\s*)?;;', text, re.M | re.S)
    assert m, stage
    return m.group(1)


def _needs(stage):
    return {w for m in re.finditer(r'^\s*need ([a-z -]+?);', _branch(stage), re.M) for w in m.group(1).split()}


@pytest.mark.parametrize('stage', STAGES[1:])
def test_every_stage_needs_the_stage_before_it(stage):
    assert STAGES[STAGES.index(stage) - 1] in _needs(stage)


def test_the_development_reading_comes_before_held_out_is_bought():
    # #84: replay-dev reads only the development census; held-out generation waits for the exploratory reading
    assert _needs('replay-dev') == {'census-dev'}
    assert _needs('dev-read') == {'replay-dev'}
    assert _needs('gen-heldout') == {'dev-read'}
    assert {'census-heldout', 'replay-dev', 'dev-read'} <= _needs('replay-heldout')


def test_dev_read_runs_the_exploratory_cli_and_the_reports_carry_it():
    assert '--exploratory-dev --replay $OUT/replay-dev/replay --out $O' in _branch('dev-read')
    for stage in ('report', 'reread'):
        joined = re.sub(r'\\\r?\n\s*', ' ', _branch(stage))                     # a call's continuation lines, one line
        calls = [ln for ln in joined.splitlines() if '$REPORT' in ln]
        assert calls and all('--dev-replay $OUT/replay-dev/replay' in ln for ln in calls), stage


def test_slice_6_keeps_its_commit_check_and_slice_5_its_fresh_restart():
    assert 'same_commit' in _branch('replay-heldout') and 'FRESH_REPLAY' in _branch('replay-dev')
    assert 'echo $COMMIT > $O/COMMIT' in _branch('replay-dev')


def test_resumable_stages_follow_the_stage_order():
    assert 'dev-read' in B.RESUMABLE
    assert list(B.RESUMABLE) == [s for s in STAGES if s in B.RESUMABLE]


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


def _pulled(d, *files):
    d.mkdir(parents=True)
    for f in files:
        (d / f).write_bytes(b'x')
    return d


def test_resume_plan_uploads_each_pulled_pack(tmp_path):
    pulled = _pulled(tmp_path / 'run-1', 'smoke.tar.gz', 'gen-dev.tar.gz', 'gen-heldout.partial.tar.gz', 'replay-dev.tar.gz',
                     'replay-dev.partial.tar.gz')
    plan = _plan('plan.json')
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
    plan = _plan('plan.json')
    new = B.resume_plan(plan, [r1, r2], tmp_path / 'run-3')
    got = {Path(r).name: Path(lo) for lo, r in new['uploads'] if 'resume-' in r}
    assert got == {'resume-gen-dev.tar.gz': r1 / 'gen-dev.tar.gz', 'resume-gen-heldout.tar.gz': r2 / 'gen-heldout.partial.tar.gz',
                   'resume-replay-dev.tar.gz': r2 / 'replay-dev.partial.tar.gz'}


def test_resume_plan_cli_takes_several_pull_folders(tmp_path):
    r1 = _pulled(tmp_path / 'run-1', 'gen-dev.tar.gz')
    r2 = _pulled(tmp_path / 'run-2', 'replay-dev.partial.tar.gz')
    assert B.main(['resume-plan', '--plan', str(COLAB / 'plan.json'), '--pulled', str(r1), str(r2), '--local',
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
    p = {x['stage']: x for x in B.project(out, t, batch=8)}
    assert p['gen-dev']['rows'] == DEV_CENSUS - 20 and p['gen-dev']['how'].startswith('known')
    assert p['gen-heldout']['rows'] == SPLIT_COUNTS['olympiadbench'][1] and 'ceiling' in p['gen-heldout']['how']
    # after census-dev: held-out rows = MIN_GATE / r at the chosen W_recent, capped at the half
    cen = out / 'census-dev' / 'census'
    cen.mkdir(parents=True)
    (cen / 'olympiadbench-dev.json').write_text(json.dumps(_census('keep-1024', 0.25)))
    p = {x['stage']: x for x in B.project(out, t, batch=8)}
    assert p['gen-heldout']['rows'] == math.ceil(MIN_GATE / 0.25)
    assert p['gen-heldout']['minutes'] == pytest.approx(B.gen_minutes(160, 8, 0.03, 0.0))
    (cen / 'olympiadbench-dev.json').write_text(json.dumps(_census('fallback-512', 0.05, 0.2)))
    assert {x['stage']: x for x in B.project(out, t, batch=8)}['gen-heldout']['rows'] == 200   # r' at the fallback


def test_projection_reads_replay_windows_from_the_census(tmp_path):
    out = tmp_path / 'out'
    t = B.parse_timing(TIMING)
    rows = [dict(id=str(i), stratum='gate', window_end=4600) for i in range(3)] + \
           [dict(id='9', stratum='capped', window_end=33300), dict(id='8', stratum='short', window_end=None)]
    cen = out / 'census-dev' / 'census'
    cen.mkdir(parents=True)
    (cen / 'olympiadbench-dev.json').write_text(json.dumps(_census('keep-1024', 0.4, rows=rows)))
    p = {x['stage']: x for x in B.project(out, t, batch=8)}
    # development: every gate row, plus at most DEV_CAPPED capped rows
    assert p['replay-dev']['questions'] == 3 + min(1, B.DEV_CAPPED)
    assert p['replay-dev']['minutes'] == pytest.approx((3 * 100.0 + min(1, B.DEV_CAPPED) * 300.0) / 60)


def test_projection_follows_the_stage_order(tmp_path):
    names = [p['stage'] for p in B.project(tmp_path, B.parse_timing(TIMING), batch=8)]
    assert names == [s for s in STAGES if s in names]
    assert names == ['gen-dev', 'replay-dev', 'dev-read', 'gen-heldout', 'replay-heldout', 'report', 'reread']


def test_after_gen_dev_the_next_stage_is_replay_dev_then_dev_read_then_gen_heldout(tmp_path):
    out = tmp_path / 'out'
    t = B.parse_timing(TIMING)
    _write_gen(out, 'gen-dev', 'olympiadbench', 'dev', [_gen_rec(i) for i in range(DEV_CENSUS)])
    rows = [dict(id=str(i), stratum='gate', window_end=4600) for i in range(2)]
    cen = out / 'census-dev' / 'census'
    cen.mkdir(parents=True)
    (cen / 'olympiadbench-dev.json').write_text(json.dumps(_census('keep-1024', 0.4, rows=rows)))

    def next_stage():
        return next(p['stage'] for p in B.project(out, t, batch=8) if p['minutes'] > 0)

    assert next_stage() == 'replay-dev'
    rep = out / 'replay-dev' / 'replay'
    rep.mkdir(parents=True)
    for i in range(2):
        (rep / f'olympiadbench-{i}.json').write_text('{}')
    assert next_stage() == 'dev-read'
    p = {x['stage']: x for x in B.project(out, t, batch=8)}
    assert p['dev-read']['minutes'] == B.REPORT_MIN and p['dev-read']['unit'] == B.REPORT_MIN
    (out / 'dev-read').mkdir()
    (out / 'dev-read' / 'dev-read.ok').touch()
    assert next_stage() == 'gen-heldout'
    ok, why = B.fits([x for x in B.project(out, t, batch=8) if not x.get('conditional')], 10, 'stage')
    assert not ok and 'gen-heldout' in why                 # one batch to the cap does not fit 10 minutes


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
    p = {x['stage']: x for x in B.project(tmp_path, B.parse_timing(TIMING), batch=8)}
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
    return B.main(['budget', '--timing', str(tmp_path / 't.txt'), '--out', str(tmp_path / 'out'), '--batch', '8', '--fit', fit,
                   '--stages', stage, '--plan', str(tmp_path / 'plan.json'), '--start', str(tmp_path / 'start')])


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
    for name in ('plan.json', 'plan-dev.json'):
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
