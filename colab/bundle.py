"""The Colab bundle's logic (#48), CPU only: the flat upload and its manifest, resume, the budget projection and the gates
between stages. `python colab/bundle.py <command> ...` on the PC (pack, resume-plan) and `python3 -m colab.bundle ...` on
the VM (unpack, check, restore, budget, gate, reread-needed, smoke inputs). Imports nothing but the standard library at the
top, so `unpack` runs from the flat upload before the package exists.
"""
import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HARNESS = ('phase1a', 'colab')
SHIPPED = ('.py', '.sh')
LATE = ()                          # harness files a plan lists before they are merged (none now; phase1a/replay.py landed)
OUT = '/content/dkv-out'
VM_PLAN, VM_START = '/content/plan.json', '/content/stages/preflight.start'
MARGIN_MIN = 10                    # the driver keeps 5 for its pulls and stop (session_driver.MARGIN_MIN); 5 for the stage's end
DEV_CAPPED = 2                     # capped dev rows replayed in slice 5: slice 6's capped path (the largest T) runs on dev first
REPORT_MIN = 3
RESUMABLE = ('gen-dev', 'census-dev', 'replay-dev', 'dev-read', 'gen-heldout', 'census-heldout', 'replay-heldout', 'report',
             'reread')                     # in stage order (#84: development is replayed and read before held-out is bought)
MEM_FRACTION = 0.9                 # of the card's memory: allocator slack and activations (a stated margin, not measured)


# --- the flat upload ----------------------------------------------------------------------------------------------------

def flat_name(rel):
    """A harness path as one file name: an upload makes no folder (the P1 lesson)."""
    top, name = rel.split('/', 1)
    if '/' in name:
        raise ValueError(f'{rel}: nested harness files are not shipped')
    return {'phase1a': 'p1a-', 'colab': 'colab-'}[top] + name


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _git(root, *args, text=True):
    return subprocess.run(['git', '-C', str(root), *args], check=True, capture_output=True, text=text).stdout


def pack(root, out):
    """Stage the harness at HEAD, flat, plus MANIFEST.json (the commit and each file's sha256). The files are the commit's
    blobs, so the upload is the commit whatever the checkout's line endings; a dirty harness is refused."""
    dirty = _git(root, 'status', '--porcelain', '--', *HARNESS).strip()
    if dirty:
        raise SystemExit(f'uncommitted harness changes; commit them first, the run records a commit:\n{dirty}')
    commit = _git(root, 'rev-parse', 'HEAD').strip()
    files = [f for f in _git(root, 'ls-tree', '-r', '--name-only', 'HEAD', '--', *HARNESS).splitlines()
             if f.endswith(SHIPPED) and f.count('/') == 1]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    man = dict(commit=commit, files={})
    for rel in sorted(files):
        dst = out / flat_name(rel)
        dst.write_bytes(_git(root, 'show', f'HEAD:{rel}', text=False))
        man['files'][rel] = sha256(dst)
    (out / 'MANIFEST.json').write_text(json.dumps(man, indent=1) + '\n', encoding='utf-8')
    return man


def unpack(flat, pkg, man):
    """The flat upload back into package folders under pkg."""
    for rel in man['files']:
        src = Path(flat) / flat_name(rel)
        if src.exists():
            (Path(pkg) / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, Path(pkg) / rel)


def check_manifest(man, pkg):
    """One line per file, MATCH / MISMATCH / MISSING printed apart (the P1 lesson); ok only when every file matches."""
    lines = []
    for rel, want in sorted(man['files'].items()):
        p = Path(pkg) / rel
        if not p.exists():
            lines.append(f'MISSING {rel}')
        elif (got := sha256(p)) == want:
            lines.append(f'MATCH {rel} {got}')
        else:
            lines.append(f'MISMATCH {rel} vm {got} manifest {want}')
    return lines, all(x.startswith('MATCH ') for x in lines)


def card_matches(name, card):
    """The plan's card is one whole part of nvidia-smi's name: L4 is `NVIDIA L4`, never `NVIDIA L40S`."""
    return card in re.split(r'[\s-]+', name.strip())


def stage_cmd(name):
    """CR stripped first: a Windows checkout may hand the driver CRLF."""
    return f"tr -d '\\r' < /content/colab-vm.sh > /content/vm-lf.sh && bash /content/vm-lf.sh {name}"


# --- resume -------------------------------------------------------------------------------------------------------------

def resume_plan(plan, pulled, local):
    """A copy of `plan` for the next session. `pulled`: every earlier session's pull folder, oldest first. Per resumable
    stage, the newest final pack (a finished stage), else the newest partial pack (a cut one), is uploaded as
    /content/resume-<stage>.tar.gz, which setup restores into OUT; the new pulls go to `local`."""
    folders = [Path(d) for d in reversed(list(pulled))]           # newest first

    def newest(name):
        return next((d / name for d in folders if (d / name).is_file() and (d / name).stat().st_size), None)

    new = json.loads(json.dumps(plan))
    new['local'] = str(local)
    for stage in RESUMABLE:
        f = newest(f'{stage}.tar.gz') or newest(f'{stage}.partial.tar.gz')
        if f is not None:
            new['uploads'].append([str(f), f'/content/resume-{stage}.tar.gz'])
    return new


def restore(packs, out):
    """Unpack each resume pack into OUT (its arcnames are `<stage>/...`). A pack taken while a stage ran may end inside a
    jsonl's last line: generate.read_records drops that line (its batch is generated again)."""
    from phase1a.generate import read_records
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    for p in packs:
        with tarfile.open(p) as t:
            t.extractall(out, filter='data')
        log.append(f'restored {Path(p).name}')
    for j in sorted(out.rglob('*.jsonl')):
        before = sum(1 for line in j.read_text(encoding='utf-8').splitlines() if line)
        if len(read_records(j)) < before:
            log.append(f'{j}: dropped a torn last line (a pack taken mid-write)')
    return log


# --- the budget ---------------------------------------------------------------------------------------------------------

def parse_timing(text):
    """timing.txt: `gen batch= rows= steps= seconds= a= b=` (a + b * step seconds per decode step at that batch) and the
    replay CLI's own `replay <pool>-<id> T= steps= arms= seconds= peak_gb=` lines."""
    out = dict(gen=[], replay=[])
    for line in text.splitlines():
        f = line.split()
        if not f or f[0] not in out:
            continue
        kv = dict(x.split('=', 1) for x in f[1:] if '=' in x)
        if f[0] == 'gen':
            out['gen'].append(dict(batch=int(kv['batch']), rows=int(kv['rows']), steps=int(kv['steps']),
                                   seconds=float(kv['seconds']), a=float(kv['a']), b=float(kv['b'])))
        else:
            out['replay'].append(dict(id=f[1], T=int(kv['T']), seconds=float(kv['seconds']), peak_gb=float(kv['peak_gb'])))
    return out


def _cap():
    from phase1a.constants import CAP
    return CAP


def batch_seconds(a, b, cap=None):
    """One batch runs as long as its longest row: the ceiling is every batch to the cap, step k taking a + b k seconds."""
    cap = _cap() if cap is None else cap
    return a * cap + b * cap * (cap - 1) / 2


def gen_minutes(rows, batch, a, b, cap=None):
    return math.ceil(max(rows, 0) / batch) * batch_seconds(a, b, cap) / 60


def replay_seconds(points, T):
    """Seconds for one question at window end T: linear in T through the measured points (one point: proportional)."""
    pts = sorted((p['T'], p['seconds']) for p in points)
    if len({t for t, _ in pts}) == 1:
        t, s = pts[-1]
        return s * T / t
    (t0, s0), (t1, s1) = pts[0], pts[-1]
    return s0 + (s1 - s0) * (T - t0) / (t1 - t0)


def _jsonl_ids(path):
    p = Path(path)
    if not p.exists():
        return set()
    ids = set()
    for line in p.read_text(encoding='utf-8').splitlines():
        try:
            ids.add(json.loads(line)['id'])
        except (ValueError, KeyError):
            pass
    return ids


def _json(path):
    p = Path(path)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def rate_at(cen):
    """The development exercised rate at the W_recent the census chose (r at 1,024, r' at the fallback)."""
    return cen['r'] if cen['decision'] == 'keep-1024' else cen['r_prime']


def _need(cen, n_half):
    from phase1a.constants import MIN_GATE
    r = rate_at(cen) if cen and cen.get('w_recent') else None
    if not r:
        return n_half, f'ceiling: the whole half ({n_half} rows)'
    return min(n_half, math.ceil(MIN_GATE / r)), f'expected: {MIN_GATE} / r {r:.3f}, at most the half'


def project(out, timing, batch, t_max=None):
    """Minutes for each remaining stage from the measured times, in stage order (`fits` takes the first unfinished one).
    Counts are known when their files exist, else the ceiling (a whole half, every development row), and every line says
    which."""
    from phase1a.constants import CAP, DEV_CENSUS, MIN_GATE, SPLIT_COUNTS
    out = Path(out)
    g = timing['gen'][-1] if timing['gen'] else None
    reps = timing['replay']
    t_max = t_max or max((r['T'] for r in reps), default=CAP)
    rs = (lambda T: replay_seconds(reps, T)) if reps else (lambda T: math.nan)
    gm = (lambda rows: gen_minutes(rows, batch, g['a'], g['b'])) if g else (lambda rows: math.nan)
    pool, aime = 'olympiadbench', 'aime'
    cdev = _json(out / 'census-dev' / 'census' / f'{pool}-dev.json')
    cheld = _json(out / 'census-heldout' / 'census' / f'{pool}-heldout.json')
    proj = []

    done = len(_jsonl_ids(out / 'gen-dev' / 'gen' / f'{pool}-dev.jsonl'))
    unit = gm(1)                                      # one batch: generation resumes batch by batch
    proj.append(dict(stage='gen-dev', rows=DEV_CENSUS - done, minutes=gm(DEV_CENSUS - done), unit=unit,
                     how=f'known: {DEV_CENSUS} rows, {done} done'))
    if cdev:
        ts = [r['window_end'] for r in cdev['rows'] if r['stratum'] == 'gate']
        ts += [r['window_end'] for r in cdev['rows'] if r['stratum'] == 'capped'][:DEV_CAPPED]
        how = f'known: the development census ({len(ts)} questions at their window ends)'
    else:
        ts, how = [t_max] * (DEV_CENSUS + DEV_CAPPED), f'ceiling: every development row at T {t_max}'
    done = len(list((out / 'replay-dev' / 'replay').glob('*.json')))
    proj.append(dict(stage='replay-dev', questions=len(ts), minutes=sum(rs(t) for t in ts[done:]) / 60,
                     unit=rs(max(ts, default=t_max)) / 60, how=how))
    m = 0 if (out / 'dev-read' / 'dev-read.ok').exists() else REPORT_MIN
    proj.append(dict(stage='dev-read', minutes=m, unit=m, how='fixed: CPU only' + ('; done' if not m else '')))

    need, how = _need(cdev, SPLIT_COUNTS[pool][1])
    done = len(_jsonl_ids(out / 'gen-heldout' / 'gen' / f'{pool}-heldout.jsonl'))
    proj.append(dict(stage='gen-heldout', rows=max(need - done, 0), minutes=gm(need - done), unit=unit,
                     how=f'{how}; {done} done'))

    if cheld:
        ts = [r['window_end'] for r in cheld['rows'] if r['stratum'] in ('gate', 'capped')]
        how = f'known: the held-out census ({len(ts)} questions)'
    elif cdev:
        capped = sum(r['stratum'] == 'capped' for r in cdev['rows']) / max(len(cdev['rows']), 1)
        n = MIN_GATE + math.ceil(capped * need)
        ts, how = [t_max] * n, f'expected: {MIN_GATE} gate + the development capped share x {need} rows, at T {t_max}'
    else:
        n = SPLIT_COUNTS[pool][1]
        ts, how = [t_max] * n, f'ceiling: every held-out row at T {t_max}'
    done = len(list((out / 'replay-heldout' / 'replay').glob('*.json')))
    proj.append(dict(stage='replay-heldout', questions=len(ts), minutes=sum(rs(t) for t in ts[done:]) / 60,
                     unit=rs(max(ts, default=t_max)) / 60, how=how))
    proj.append(dict(stage='report', minutes=REPORT_MIN, how='fixed: CPU only'))

    need, how = _need(cdev, SPLIT_COUNTS[aime][1])
    n = MIN_GATE + (math.ceil(sum(r['stratum'] == 'capped' for r in cdev['rows']) / max(len(cdev['rows']), 1) * need)
                    if cdev else SPLIT_COUNTS[aime][1])
    proj.append(dict(stage='reread', rows=need, questions=n, minutes=gm(need) + n * rs(t_max) / 60, conditional=True, unit=unit,
                     how=f'only if the report is inconclusive; generation {how}; replay {n} questions at T {t_max} '
                         '(the primary pool rate stands in for the AIME rate: unmeasured)'))
    return proj


def remaining_minutes(plan=VM_PLAN, start=VM_START, now=None, margin=MARGIN_MIN):
    """The session's minutes left: the runner's session_s from its first stage's start, less a margin; None when either
    file is absent (not under the driver)."""
    try:
        session_s = float(json.loads(Path(plan).read_text(encoding='utf-8'))['session_s'])
        t0 = float(Path(start).read_text(encoding='utf-8').split()[0])
    except (OSError, KeyError, ValueError, TypeError, IndexError):
        return None
    now = time.time() if now is None else now
    return (t0 + session_s - now) / 60 - margin


def stage_budget(name, plan=VM_PLAN):
    """A stage's budget_min in the runner's plan (vm_stages cuts the stage there), or None."""
    try:
        stages = json.loads(Path(plan).read_text(encoding='utf-8'))['stages']
    except (OSError, KeyError, ValueError):
        return None
    return next((float(s['budget_min']) for s in stages if s['name'] == name and s.get('budget_min')), None)


def fits(proj, left, fit):
    """FIT=all (one session): every projected stage must fit what is left. FIT=stage (resumable): the first stage starts
    when one unit of it fits (a batch, a question at its largest T); it may then be cut at the session's end and the next
    session resumes it from its outputs. Either way the plan is never trimmed: a stage cut writes no .ok."""
    if left is None:
        return True, 'no session limit known (not under the driver): not checked'
    take = proj if fit == 'all' else [p for p in proj if p['minutes'] > 0][:1]      # the next stage not yet finished
    if not take:
        return True, 'nothing left to run'
    need = sum(p['minutes'] if fit == 'all' else p.get('unit', p['minutes']) for p in take)
    names = ', '.join(p['stage'] for p in take) + ('' if fit == 'all' else ' (one unit)')
    if not need <= left:
        return False, f'{names}: {need:.0f} min projected, {left:.0f} min left in the session (FIT={fit})'
    return True, f'{names}: {need:.0f} min projected, {left:.0f} min left (FIT={fit})'


def kv_bytes_per_token():
    """bf16 K and V of the full-attention layers (plan H: 32.8 KB per token at FP16)."""
    from phase1a.constants import HEAD_DIM, L_FULL, N_KV_HEADS
    return L_FULL * 2 * N_KV_HEADS * HEAD_DIM * 2


def decode_fits(peak_reserved, total):
    """#76: the smoke's verdict, from the measured decode peak at full batch and length (reserved bytes, so the allocator's
    fragmentation counts), against the same fraction of the card the estimate uses."""
    return peak_reserved <= MEM_FRACTION * total


def batch_fits(batch, total, weights, row):
    """Weights plus each row's cache at full length, plus one layer's cache again (DynamicCache concatenates per layer)."""
    from phase1a.constants import L_FULL
    return weights + batch * row * (1 + 1 / L_FULL) <= MEM_FRACTION * total


# --- gates between stages -----------------------------------------------------------------------------------------------

def reread_needed(rep):
    """Plan G: the re-read runs when the main reading routes to row 6 (not yet read); never when the gates went unread."""
    rt = rep['route']
    return rt['row'] == 6 and rt['reading'] == 'main'


# --- the smoke's synthetic inputs ---------------------------------------------------------------------------------------

def eligible_pages(window_start, w_recent=None):
    """Eligible pages at the window's first step (the cache holds [0, window_start + 1))."""
    from phase1a import pages
    from phase1a.constants import W_RECENT
    return len(pages.layout(window_start + 1, W_RECENT if w_recent is None else w_recent)[0])


def smoke_census(records, tokens_of):
    """The census logic on the smoke's short generations: the capped rows whose window has more than M eligible pages, so
    the sparse arms select (with M or fewer, every page is selected and sparse equals dense)."""
    from phase1a import census, schema
    from phase1a.constants import W_RECENT, M
    rows = []
    for rec in records:
        row = census.census_row(rec, tokens_of(rec), W_RECENT)
        if row['stratum'] == 'capped' and eligible_pages(row['window_start']) > M:
            rows.append(row)
    if not rows:
        raise SystemExit(f'smoke: no capped row with more than {M} eligible pages; a replay would be vacuous')
    return schema.validate_census(dict(rows=rows, w_recent=W_RECENT, decision='keep-1024', r=0.0, r_prime=None,
                                       gate_ids=[], reason='smoke: synthetic census of the short generations (not C4)'))


def long_record(base, prompt, think_id, eos, vocab, seed=0):
    """A capped trace at the largest T: a real prompt plus CAP random tokens, none of them `</think>` or an EOS."""
    import numpy as np

    from phase1a import schema
    from phase1a.constants import CAP
    rng = np.random.default_rng(seed)
    bad = np.asarray([think_id, *eos])
    gen = rng.integers(0, vocab, CAP)
    while (hit := np.isin(gen, bad)).any():
        gen[hit] = rng.integers(0, vocab, int(hit.sum()))
    toks = np.concatenate([np.asarray(prompt), gen]).astype(np.int32)
    rec = dict(base, n_prompt=len(prompt), n_gen=CAP, finish_kind='length', think_end=None, repeat_cycle=False, loop_at=None,
               think_id=int(think_id))
    return schema.validate_gen(rec), toks


def fake_summaries(n, outcome, commit, card):
    """n held-out gate summaries that route as `outcome` ('pass': every arm below E3, G1 met; 'inconclusive': E4 even with
    E3): the report path's smoke input, never data."""
    from phase1a import data
    from phase1a.constants import BUILD_LABEL, W_RECENT
    from phase1a.schema import ARMS
    ids = data.hash_order([str(i) for i in range(n)])
    rows = []
    for rank, qid in enumerate(ids):
        kl = {a: 1.0 for a in ARMS}
        for a in ('E2', 'E4', 'E5', 'E6', 'E7'):
            kl[a] = 0.5
        if outcome == 'inconclusive':
            kl['E4'] = 0.5 if rank % 2 else 1.5
        rows.append(dict(pool='olympiadbench', id=qid, half='heldout', rank=rank, stratum='gate', window_start=20_000,
                         window_end=20_512, l_bin='20-24K', w_recent=W_RECENT, kl_mean=kl, kl_p99=dict(kl),
                         misses_mean={'E6': 1.0, 'E7': 1.0}, harness_commit=commit, build=f'{BUILD_LABEL} · {card}',
                         card=card, invariants={'smoke': True}))
    return rows


# --- the command line ---------------------------------------------------------------------------------------------------

def _cmd_budget(a, plan=VM_PLAN, start=VM_START):
    t = parse_timing(Path(a.timing).read_text(encoding='utf-8'))
    if not t['gen'] or not t['replay']:
        raise SystemExit(f'{a.timing}: no measured generation or replay time; refusing to project')
    stages = a.stages.split(',') if a.stages else None
    proj = [p for p in project(a.out, t, a.batch) if stages is None or p['stage'] in stages]
    left = remaining_minutes(plan, start)
    if stages and len(stages) == 1 and (cap := stage_budget(stages[0], plan)) is not None:
        left = cap if left is None else min(left, cap)    # the runner cuts the stage at its budget_min
    for p in project(a.out, t, a.batch):
        n = p.get('rows', p.get('questions'))
        print(f"projection {p['stage']}: {p['minutes']:.0f} min" + (f' ({n})' if n is not None else '') + f"; {p['how']}")
    g = t['gen'][-1]
    print(f"measured: generation {g['a'] * 1e3:.1f} ms/step + {g['b'] * 1e6:.3f} us/step per step of context at batch "
          f"{g['batch']} (a batch to the cap: {batch_seconds(g['a'], g['b']) / 60:.0f} min); replay "
          + ', '.join(f"T {r['T']} {r['seconds']:.0f} s" for r in t['replay']))
    ok, why = fits([p for p in proj if not p.get('conditional')] or proj, left, a.fit)
    print(('fits: ' if ok else 'DOES NOT FIT: ') + why)
    return 0 if ok else 3


def main(argv=None):
    ap = argparse.ArgumentParser(prog='colab.bundle', description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pack', help='PC: stage the harness at HEAD, flat, with MANIFEST.json')
    p.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    p.add_argument('--out', required=True)
    p = sub.add_parser('resume-plan', help="PC: the next session's plan, uploading the pulled packs")
    p.add_argument('--plan', required=True)
    p.add_argument('--pulled', required=True, nargs='+', help="every earlier session's pull folder, oldest first")
    p.add_argument('--local', required=True)
    p.add_argument('--write', required=True)
    p = sub.add_parser('card-match', help='VM: exit 0 when the plan card is a whole part of the GPU name')
    p.add_argument('name')
    p.add_argument('card')
    p = sub.add_parser('unpack', help='VM: the flat upload into the package dir, then the manifest check')
    p.add_argument('--flat', default='/content')
    p.add_argument('--pkg', required=True)
    p = sub.add_parser('restore', help='VM: unpack /content/resume-*.tar.gz into OUT')
    p.add_argument('--flat', default='/content')
    p.add_argument('--out', default=OUT)
    p = sub.add_parser('budget', help='VM: project the remaining stages from timing.txt; exit 3 when they do not fit')
    p.add_argument('--timing', required=True)
    p.add_argument('--out', default=OUT)
    p.add_argument('--batch', type=int, required=True)
    p.add_argument('--fit', choices=('all', 'stage'), required=True)
    p.add_argument('--stages', help='only these stages (a long stage checks itself at its start)')
    p.add_argument('--plan', default=VM_PLAN, help="the runner's plan (session_s, budget_min)")
    p.add_argument('--start', default=VM_START, help="the first stage's start marker")
    p = sub.add_parser('reread-needed', help='VM: exit 0 when report.json routes to the re-read, 1 when not')
    p.add_argument('report')
    p = sub.add_parser('fake-summaries', help='VM smoke: write n fake held-out summaries for the report path')
    p.add_argument('--out', required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--commit', required=True)
    p.add_argument('--card', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'pack':
        man = pack(a.root, a.out)
        print(f"packed {len(man['files'])} files at {man['commit']} into {a.out}")
    elif a.cmd == 'resume-plan':
        new = resume_plan(json.loads(Path(a.plan).read_text(encoding='utf-8')), a.pulled, a.local)
        Path(a.write).write_text(json.dumps(new, indent=1) + '\n', encoding='utf-8')
        print('\n'.join(f'upload {r}' for _, r in new['uploads'] if 'resume-' in r) or 'no pack to resume from')
    elif a.cmd == 'card-match':
        ok = card_matches(a.name, a.card)
        print(f"the card '{a.name}' {'is' if ok else 'is not'} the plan's {a.card}")
        return 0 if ok else 1
    elif a.cmd == 'unpack':
        man = json.loads((Path(a.flat) / 'MANIFEST.json').read_text(encoding='utf-8'))
        unpack(a.flat, a.pkg, man)
        lines, ok = check_manifest(man, a.pkg)
        print(f"harness commit {man['commit']}")
        print('\n'.join(lines))
        if not ok:
            raise SystemExit('the uploaded harness is not the manifest commit (MISMATCH / MISSING above): refusing to run')
    elif a.cmd == 'restore':
        packs = sorted(Path(a.flat).glob('resume-*.tar.gz'))
        print('\n'.join(restore(packs, a.out)) if packs else 'no resume pack: a fresh session')
    elif a.cmd == 'budget':
        return _cmd_budget(a, a.plan, a.start)
    elif a.cmd == 'reread-needed':
        rep = json.loads(Path(a.report).read_text(encoding='utf-8'))
        need = reread_needed(rep)
        print(f"route row {rep['route']['row']} on the {rep['route']['reading']} reading: re-read "
              + ('needed' if need else 'not needed'))
        return 0 if need else 1
    elif a.cmd == 'fake-summaries':
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for r in fake_summaries(a.n, 'pass', a.commit, a.card):
            (out / f"{r['pool']}-{r['id']}.json").write_text(json.dumps(r), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
