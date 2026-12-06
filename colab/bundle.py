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
RESUMABLE = ('gen-dev', 'cont-dev', 'census-dev', 'gen-heldout', 'cont-heldout', 'census-heldout', 'replay-dev', 'dev-read',
             'replay-heldout', 'report', 'reread',   # in stage order (#91: both halves generated, then replayed on another card)
             'ablation-smoke', 'ablation',           # #99: the root-cause ablation, from the development packs
             'gen-long-pilot', 'gen-long-118', 'gen-long-72', 'census-long', 'ablation-long-smoke',   # #108
             'ablation-long', 'ablation-113-smoke', 'ablation-113',   # #113, named apart from #108's
             'gen-long-118-ho', 'gen-long-72-ho', 'census-long-ho', 'ablation-121-smoke',   # #121: held-out
             'ablation-121', 'ablation-131-smoke', 'ablation-131',   # #131: dev rows, pinned as #121's
             'ablation-132-smoke', 'ablation-132',                   # #132: StrataFlux's arms, the same rows, pinned
             'ruler-137-smoke', 'ruler-137-pilot', 'ruler-137',     # #137: RULER, free-running, pinned
             'diag-146',                                             # #146: the length diagnostics, dev rows, pinned
             'ablation-147-smoke', 'ablation-147')                   # #147: A16R on #121's held-out rows, pinned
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


def pin(plan, commit):
    """#121: a copy of a held-out plan with EXPECT_COMMIT = `commit` (40 hex, the harness commit `pack` will upload) in every
    stage; vm.sh's expect_commit refuses any other upload before a held-out stage does anything (#131's dev plan carries it
    too). Refuses a plan that does not carry EXPECT_COMMIT."""
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise SystemExit(f'pin: {commit!r} is not a full 40-hex commit')
    if not plan['stages'] or not all('EXPECT_COMMIT' in s['env'] for s in plan['stages']):
        raise SystemExit('pin: this plan carries no EXPECT_COMMIT in its stages: only the held-out (#121) plans are pinned')
    new = json.loads(json.dumps(plan))
    for s in new['stages']:
        s['env']['EXPECT_COMMIT'] = commit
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


def steps_seconds(a, b, lo, hi):
    """Steps k in [lo, hi), step k taking a + b k seconds."""
    return a * (hi - lo) + b * (hi * (hi - 1) - lo * (lo - 1)) / 2


def batch_seconds(a, b, cap=None):
    """One batch runs as long as its longest row: the ceiling is every batch to the cap, step k taking a + b k seconds."""
    return steps_seconds(a, b, 0, _cap() if cap is None else cap)


def gen_minutes(rows, batch, a, b, cap=None):
    return math.ceil(max(rows, 0) / batch) * batch_seconds(a, b, cap) / 60


def cont_minutes(rows, cont_batch, a, b):
    """#91: a continuation batch runs every row from CAP to CONT_CAP (the ceiling: a row that capped at CAP), at the
    generation's measured step time; the ~CAP-token prefill of each batch is not counted."""
    from phase1a.constants import CAP, CONT_CAP
    return math.ceil(max(rows, 0) / cont_batch) * steps_seconds(a, b, CAP, CONT_CAP) / 60


def replay_seconds(points, T):
    """Seconds for one question at window end T: linear in T through the measured points (one point: proportional)."""
    pts = sorted((p['T'], p['seconds']) for p in points)
    if len({t for t, _ in pts}) == 1:
        t, s = pts[-1]
        return s * T / t
    (t0, s0), (t1, s1) = pts[0], pts[-1]
    return s0 + (s1 - s0) * (T - t0) / (t1 - t0)


def _records(path):
    """A jsonl's parsed lines (a torn one skipped); none when the file is absent."""
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding='utf-8').splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def _jsonl_ids(path):
    return {r['id'] for r in _records(path) if 'id' in r}


def _cont_rows(gen_jsonl, cont_jsonl, expect):
    """#91: the capped non-loop rows still to continue: the first pass's, plus every row of the `expect` not yet generated
    (the census-free ceiling: any of them may cap), less those already continued."""
    recs = _records(gen_jsonl)
    capped = sum(r.get('finish_kind') == 'length' and not r.get('repeat_cycle') for r in recs)
    left, done = max(expect - len(recs), 0), len(_jsonl_ids(cont_jsonl))
    how = (f'{capped} capped non-loop of {len(recs)} generated rows' + (f' + ceiling: {left} not generated yet' if left else '')
           + f'; {done} continued')
    return max(capped + left - done, 0), how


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


def project(out, timing, batch, *, cont_batch, t_max=None, stages=None):
    """Minutes for each remaining stage from the measured times, in stage order (`fits` takes the first unfinished one).
    Counts are known when their files exist, else the ceiling (a whole half, every development row), and every line says
    which. A stage whose `<stage>.ok` exists counts 0 (finished, this session or restored); `stages` (the plan's) keeps only
    those (#91: one card's plan resumes from another card's packs)."""
    from phase1a.constants import CAP, CONT_CAP, DEV_CENSUS, MIN_GATE, SPLIT_COUNTS
    out = Path(out)
    g = timing['gen'][-1] if timing['gen'] else None
    reps = timing['replay']
    t_max = t_max or max((r['T'] for r in reps), default=CAP)
    rs = (lambda T: replay_seconds(reps, T)) if reps else (lambda T: math.nan)
    gm = (lambda rows: gen_minutes(rows, batch, g['a'], g['b'])) if g else (lambda rows: math.nan)
    cm = (lambda rows: cont_minutes(rows, cont_batch, g['a'], g['b'])) if g else (lambda rows: math.nan)
    pool, aime = 'olympiadbench', 'aime'
    cdev = _json(out / 'census-dev' / 'census' / f'{pool}-dev.json')
    cheld = _json(out / 'census-heldout' / 'census' / f'{pool}-heldout.json')
    proj = []

    def gen_jsonl(stage, p, half):
        return out / stage / 'gen' / f'{p}-{half}.jsonl'

    def cont(stage, gen, conts, expect):            # one batch from CAP to CONT_CAP: a continuation resumes batch by batch
        rows, how = _cont_rows(gen, conts, expect)
        proj.append(dict(stage=stage, rows=rows, minutes=cm(rows), unit=cm(1),
                         how=f'{how}; CAP to CONT_CAP at batch {cont_batch}, at the generation step time'))

    done = len(_jsonl_ids(gen_jsonl('gen-dev', pool, 'dev')))
    unit = gm(1)                                      # one batch: generation resumes batch by batch
    proj.append(dict(stage='gen-dev', rows=DEV_CENSUS - done, minutes=gm(DEV_CENSUS - done), unit=unit,
                     how=f'known: {DEV_CENSUS} rows, {done} done'))
    cont('cont-dev', gen_jsonl('gen-dev', pool, 'dev'), out / 'cont-dev' / 'gen' / f'{pool}-dev.c{CONT_CAP}.jsonl', DEV_CENSUS)

    need, how = _need(cdev, SPLIT_COUNTS[pool][1])
    done = len(_jsonl_ids(gen_jsonl('gen-heldout', pool, 'heldout')))
    proj.append(dict(stage='gen-heldout', rows=max(need - done, 0), minutes=gm(need - done), unit=unit,
                     how=f'{how}; {done} done'))
    cont('cont-heldout', gen_jsonl('gen-heldout', pool, 'heldout'),
         out / 'cont-heldout' / 'gen' / f'{pool}-heldout.c{CONT_CAP}.jsonl', need)

    if cdev:
        ts = [r['window_end'] for r in cdev['rows'] if r['stratum'] == 'gate']
        ts += [r['window_end'] for r in cdev['rows'] if r['stratum'] == 'capped'][:DEV_CAPPED]
        how = f'known: the development census ({len(ts)} questions at their window ends)'
    else:
        ts, how = [t_max] * (DEV_CENSUS + DEV_CAPPED), f'ceiling: every development row at T {t_max}'
    done = len(list((out / 'replay-dev' / 'replay').glob('*.json')))
    proj.append(dict(stage='replay-dev', questions=len(ts), minutes=sum(rs(t) for t in ts[done:]) / 60,
                     unit=rs(max(ts, default=t_max)) / 60, how=how))
    proj.append(dict(stage='dev-read', minutes=REPORT_MIN, unit=REPORT_MIN, how='fixed: CPU only'))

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
    rc, how_c = _cont_rows(out / 'reread' / 'gen' / f'{aime}-heldout.jsonl',
                           out / 'reread' / 'cont' / 'gen' / f'{aime}-heldout.c{CONT_CAP}.jsonl', need)
    proj.append(dict(stage='reread', rows=need, questions=n, minutes=gm(need) + cm(rc) + n * rs(t_max) / 60, conditional=True,
                     unit=unit, how=f'only if the report is inconclusive; generation {how}; continuation {how_c}; replay {n} '
                                    f'questions at T {t_max} (the primary pool rate stands in for the AIME rate: unmeasured)'))
    for p in proj:
        if (out / p['stage'] / f"{p['stage']}.ok").exists():
            p.update(minutes=0, how=p['how'] + '; done (its .ok)')
    return [p for p in proj if stages is None or p['stage'] in stages]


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


def plan_stages(plan=VM_PLAN):
    """The runner's plan's stage names (#91: the budget counts only this plan's), or None when there is no plan."""
    try:
        return [s['name'] for s in json.loads(Path(plan).read_text(encoding='utf-8'))['stages']]
    except (OSError, KeyError, ValueError, TypeError):
        return None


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


def mem_ok(gpu_line, min_mib):
    """#91: nvidia-smi's `name, memory.total, compute_cap` line holds at least the plan's floor in MiB (an A100 40 GB passes
    card-match A100; the plan needs 80 GB)."""
    return int(re.sub(r'\D', '', gpu_line.split(',')[1])) >= int(min_mib)


def kernels_check(line, out, card):
    """#91: this session's DeltaNet kernel line against every earlier session's on the same card (`<stage>/kernels-<card>.txt`,
    written by the first stage that ran on it); another card's sessions are not compared. (ok, lines)."""
    prev = sorted(Path(out).glob(f'*/kernels-{card}.txt'))
    bad = [f'MISMATCH {p}: {p.read_text(encoding="utf-8").strip()}' for p in prev
           if p.read_text(encoding='utf-8').strip() != line.strip()]
    return not bad, bad or [f'kernels: MATCH {len(prev)} earlier {card} record(s)']


L4_LONG_ALLOC_GIB, L4_LONG_RESERVED_GIB, L4_LONG_SMI_MIB = 19.83, 21.0, 22_528   # #91: the L4 smoke's pass rule at T 45,327


def long_peak_check(log_text, vram_text):
    """#91: the L4 smoke's largest-T replay passes only when allocated <= 19.83 GiB (0.9 x 22.03), reserved <= 21.0 GiB and
    the nvidia-smi peak over that replay <= 22,528 MiB; a value missing from either file fails closed. (ok, message)."""
    lines = [x.split() for x in log_text.splitlines() if x.startswith('replay ')]
    kv = dict(f.split('=', 1) for f in (lines[-1] if lines else []) if '=' in f)
    smi = re.search(r'peak: (\d+) MiB', vram_text)
    alloc, reserved = kv.get('peak_gb'), kv.get('reserved_gb')
    got = (f"allocated {alloc} GiB (<= {L4_LONG_ALLOC_GIB}), reserved {reserved} GiB (<= {L4_LONG_RESERVED_GIB}), "
           f"nvidia-smi {smi.group(1) if smi else None} MiB (<= {L4_LONG_SMI_MIB})")
    ok = (alloc is not None and reserved is not None and smi is not None and float(alloc) <= L4_LONG_ALLOC_GIB
          and float(reserved) <= L4_LONG_RESERVED_GIB and int(smi.group(1)) <= L4_LONG_SMI_MIB)
    return ok, f"long replay {'PASS' if ok else 'FAIL'}: {got}"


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


def long_record(base, prompt, think_id, eos, vocab, seed=0, cap=None):
    """A capped trace at the largest T: a real prompt plus `cap` (default CAP) random tokens, none of them `</think>` or an
    EOS."""
    import numpy as np

    from phase1a import schema
    cap = _cap() if cap is None else cap
    rng = np.random.default_rng(seed)
    bad = np.asarray([think_id, *eos])
    gen = rng.integers(0, vocab, cap)
    while (hit := np.isin(gen, bad)).any():
        gen[hit] = rng.integers(0, vocab, int(hit.sum()))
    toks = np.concatenate([np.asarray(prompt), gen]).astype(np.int32)
    rec = dict(base, n_prompt=len(prompt), n_gen=cap, finish_kind='length', think_end=None, repeat_cycle=False, loop_at=None,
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
    allp = project(a.out, t, a.batch, cont_batch=a.cont_batch, stages=plan_stages(plan))   # this plan's stages only (#91)
    stages = a.stages.split(',') if a.stages else None
    proj = [p for p in allp if stages is None or p['stage'] in stages]
    left = remaining_minutes(plan, start)
    if stages and len(stages) == 1 and (cap := stage_budget(stages[0], plan)) is not None:
        left = cap if left is None else min(left, cap)    # the runner cuts the stage at its budget_min
    for p in allp:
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
    p = sub.add_parser('pin', help='PC: a copy of a held-out plan pinned to one harness commit (EXPECT_COMMIT)')
    p.add_argument('--plan', required=True)
    p.add_argument('--commit', required=True, help='the full commit pack uploads (git rev-parse HEAD)')
    p.add_argument('--write', required=True)
    p = sub.add_parser('card-match', help='VM: exit 0 when the plan card is a whole part of the GPU name')
    p.add_argument('name')
    p.add_argument('card')
    p = sub.add_parser('mem-floor', help="VM: exit 0 when nvidia-smi's memory.total is at least the plan's MIN_MIB (or none)")
    p.add_argument('gpu_line', help='nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader')
    p.add_argument('min_mib', help="the plan's MIN_MIB; empty: no floor")
    p = sub.add_parser('kernels', help="VM: exit 0 when the DeltaNet kernels match every earlier session's on this card")
    p.add_argument('--line', required=True)
    p.add_argument('--out', default=OUT)
    p.add_argument('--card', required=True)
    p = sub.add_parser('long-peak', help="VM, L4 smoke: exit 0 when the largest-T replay's three peaks are under the bounds")
    p.add_argument('--log', required=True, help='smoke/replay-long.log')
    p.add_argument('--vram', required=True, help='smoke/long-vram.txt')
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
    p.add_argument('--cont-batch', type=int, required=True, help="the plan's CONT_BATCH (#91)")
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
    elif a.cmd == 'pin':
        new = pin(json.loads(Path(a.plan).read_text(encoding='utf-8')), a.commit)
        Path(a.write).write_text(json.dumps(new, indent=1) + '\n', encoding='utf-8')
        print(f'pinned {len(new["stages"])} stages to {a.commit}')
    elif a.cmd == 'card-match':
        ok = card_matches(a.name, a.card)
        print(f"the card '{a.name}' {'is' if ok else 'is not'} the plan's {a.card}")
        return 0 if ok else 1
    elif a.cmd == 'mem-floor':
        if not a.min_mib:
            print('no memory floor in this plan')
            return 0
        ok = mem_ok(a.gpu_line, a.min_mib)
        print(f"memory.total of '{a.gpu_line}' {'meets' if ok else 'is below'} the plan's floor {a.min_mib} MiB")
        return 0 if ok else 1
    elif a.cmd == 'kernels':
        ok, lines = kernels_check(a.line, a.out, a.card)
        print('\n'.join(lines))
        return 0 if ok else 1
    elif a.cmd == 'long-peak':
        ok, msg = long_peak_check(Path(a.log).read_text(encoding='utf-8', errors='replace'),
                                  Path(a.vram).read_text(encoding='utf-8', errors='replace'))
        print(msg)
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
