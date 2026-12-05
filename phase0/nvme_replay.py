"""#126: the NVMe replay microbenchmark, the first Phase 0 kill test (local, no GPU, no engine).

1. The refine store: one file per arm laid out as the store of a 131,072-token context, IO_LAYERS (8) full-attention layers x
   the arm's units, layer-major, each unit at a sector-aligned stride. It is written once with unbuffered sequential writes
   (the prefill write time) and deleted after the arm's runs.
2. The miss stream: each row's logged selection (`sel_<arm>` in its `.npz`) through cache_sim's per-layer LRU at the
   arm's ring (ablation.ring_units at C) or, with a RAM cache of R Pages, at C + R (an exclusive cache leaves NVMe the
   misses of an LRU of C + R: ablation.ring_io_question's convention). The miss ids are cache_sim.lru_miss_ids's.
3. The reads: every miss of one layer-step issued at once, up to Q in flight, unbuffered and overlapped (phase0.winio);
   the next layer starts when the last read of the previous one completes. A token's NVMe time is its 8 layers' sum.

The offset of a logged key: (layer x n_units + key) x unit_bytes. A page arm's key is its Page id (T / 64 of them). A16's
key is (absolute token // 16) x 4 + KV head (ablation's A16 log), so a 16-token span's four head-units are adjacent.

Only the SSD is timed: no GPU, no PCIe copy, no overlap with compute, no prefetch. Every read is issued from Python."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from phase1a import cache_sim
from phase1a.ablation import IO_LAYERS, RING_C_121, SECTOR, read_unit_bytes_4k, ring_units, units_per_page
from phase1a.constants import LONG_T_MAX, T_STEP, P

A16R_UNIT_BYTES = 8_192            # #126: A16 with a residual refine unit (I/O only; its KL is untested)
# #126's table: the arm read, the logged selection it replays, its ring C (Pages) and the bytes of one read
ARMS = {
    'A16': dict(sel='A16', c=RING_C_121['A16'], unit_bytes=read_unit_bytes_4k('A16'), io_only=False),   # 8,704 B as 12,288
    'A12': dict(sel='A12', c=RING_C_121['A12'], unit_bytes=read_unit_bytes_4k('A12'), io_only=False),   # 139,264 B Page
    'A20': dict(sel='A20', c=RING_C_121['A20'], unit_bytes=read_unit_bytes_4k('A20'), io_only=False),   # 81,920 B
    'A16r': dict(sel='A16', c=RING_C_121['A16'], unit_bytes=A16R_UNIT_BYTES, io_only=True),
}
assert all(a['unit_bytes'] % SECTOR == 0 for a in ARMS.values())     # every unit at a sector-aligned stride (unbuffered I/O)
R_PAGES = (0, 80)
QS = (1, 4, 16, 32)
STEP_EVERY = 16                    # the tokens timed: steps 2, 18, 34, ... of each row (the miss stream runs over every step)
COLD_STEPS = [1]                   # #126 review: the first step after the cold fill, reported on its own (not steady state)
REPEATS = 3                        # each (set, R, Q) timed this many times, interleaved over Q; read by the median
WARN_ARM, WARN_R = 'A16', 80       # #126's early warning: A16 at R = 80, p50, the best Q, against T_STEP


def n_units(arm):
    """The store's units per layer for a 131,072-token context: 2,048 Pages, or A16's 16 head-units a Page (32,768)."""
    return units_per_page(ARMS[arm]['sel']) * (LONG_T_MAX // P)


def capacity(arm, R):
    """The LRU's capacity in the arm's units: the ring of C Pages, plus R Pages of RAM cache (ring_io's C + R)."""
    a = ARMS[arm]
    return ring_units(a['sel'], c=a['c'] + R)


def store_bytes(arm):
    return IO_LAYERS * n_units(arm) * ARMS[arm]['unit_bytes']


def offset(arm, layer, key):
    if not (0 <= layer < IO_LAYERS and 0 <= key < n_units(arm)):
        raise ValueError(f'{arm}: layer {layer}, key {key} outside the store ({IO_LAYERS} x {n_units(arm)} units)')
    return (layer * n_units(arm) + int(key)) * ARMS[arm]['unit_bytes']


def miss_stream(sel, arm, R):
    """[steps][layers] int64 arrays of the missed keys, the LRU at capacity(arm, R) over every step."""
    return cache_sim.lru_miss_ids(sel, capacity(arm, R))


def sampled_steps(steps, every):
    """The steady-state steps timed: from step 2, every `every`. Step 0 is the cold fill (left out, as in every miss
    statistic); step 1, the first after it, misses far more than the steady state and is the cold row (COLD_STEPS)."""
    return list(range(2, steps, every))


def replay_tokens(reader, arm, stream, steps, q):
    """Time each sampled step: per layer, its misses as one batch at Q. Returns the per-token and per-layer-step seconds."""
    ub = ARMS[arm]['unit_bytes']
    out = dict(token_s=[], layer_s=[], bytes=0, reads=0, read_s=0.0)
    for t in steps:
        tok = 0.0
        for ly, keys in enumerate(stream[t]):
            s = reader.read_batch([offset(arm, ly, k) for k in keys], ub, q) if len(keys) else 0.0
            out['layer_s'].append(s)
            out['bytes'] += len(keys) * ub
            out['reads'] += len(keys)
            tok += s
        out['token_s'].append(tok)
        out['read_s'] += tok
    return out


def _merge(parts):
    out = dict(token_s=[], layer_s=[], bytes=0, reads=0, read_s=0.0)
    for p in parts:
        for k in out:
            out[k] = out[k] + p[k]
    return out


def _pcts(xs):
    a = np.asarray(xs, dtype=np.float64) * 1e3
    return {f'p{p}': float(np.percentile(a, p)) for p in (50, 95, 99)}


def summarize(t):
    """Milliseconds: the per-token and per-layer-step p50 / p95 / p99 (a layer-step without misses counts as 0); MB/s =
    bytes read / seconds reading (10^6 B)."""
    return dict(n_tokens=len(t['token_s']), token_ms=_pcts(t['token_s']), layer_ms=_pcts(t['layer_s']),
                mb_s=t['bytes'] / t['read_s'] / 1e6 if t['read_s'] else None, reads=t['reads'], bytes=t['bytes'],
                reads_per_layer_step=t['reads'] / len(t['layer_s']) if t['layer_s'] else None)


def aggregate(runs):
    """Repeats of one configuration: each percentile, MB/s and count the median across repeats; the spread is the min and
    max of the per-token p50 and p95 across them."""
    med = {g: {p: float(np.median([r[g][p] for r in runs])) for p in ('p50', 'p95', 'p99')} for g in ('token_ms', 'layer_ms')}
    mb = [r['mb_s'] for r in runs if r['mb_s'] is not None]
    return dict(runs[0], **med, mb_s=float(np.median(mb)) if mb else None, repeats=len(runs),
                spread={f'token_{p}': [min(r['token_ms'][p] for r in runs), max(r['token_ms'][p] for r in runs)]
                        for p in ('p50', 'p95')},
                runs=[r['token_ms'] for r in runs])


def early_warning(res):
    """#126 (registered on the issue): A16's per-token NVMe time at R = 80, p50, at the best Q; larger than T_STEP (the
    assumed 12.2 ms decode step) reads 'I/O breaks the design'. `res`: {arm: {R: {Q: summary}}}; the best Q is the one with
    the lowest p50, the median across repeats (aggregate)."""
    by_q = res[WARN_ARM][WARN_R]
    q = min(by_q, key=lambda x: by_q[x]['token_ms']['p50'])
    p50, thr = by_q[q]['token_ms']['p50'], T_STEP * 1e3
    broken = p50 > thr
    return dict(arm=WARN_ARM, R=WARN_R, best_q=q, p50_ms=p50, threshold_ms=thr, broken=broken,
                line='I/O breaks the design' if broken else 'I/O does not break the design')


def load_sels(folder, sel_arm):
    """[(row, sel)] of every row .npz in `folder` holding sel_<arm>, and the rows skipped for lacking it."""
    sels, skipped = [], []
    for f in sorted(Path(folder).glob('*.npz')):
        with np.load(f) as z:
            if f'sel_{sel_arm}' in z.files:
                sels.append((f.stem, z[f'sel_{sel_arm}']))
            else:
                skipped.append(f.stem)
    return sels, skipped


def table(res):
    lines = ['# #126 NVMe replay microbenchmark', '',
             f"Store: {res['meta']['tokens']:,} tokens, {IO_LAYERS} layers. Timed tokens: steps 1, 1 + k, ... (k = "
             f"{res['meta']['step_every']}) of each row, step 1 apart as the cold (step 1) row; the miss stream runs over every "
             f"step. Each configuration timed {res['meta']['repeats']} repeats (interleaved over Q): every figure is the median "
             'across repeats, min-max the spread of the per-token p50 and p95. Times are the SSD path alone (unbuffered, '
             'overlapped); no GPU, PCIe copy, overlap or prefetch.', '',
             'Every read pays a per-call submission cost on one thread (mostly the kernel I/O stack): about 15 us a small read '
             'at Q 32 (phase0/probe_submit.py, about 53k reads/s on a long stream). The replay reaches less (A16 about 26k '
             'reads/s): a layer-step batch (median about 28 reads at R = 80) cannot fill Q = 32 and waits on its last read.', '']
    for arm, a in res['arms'].items():
        spec = ARMS[arm]
        w = a['prefill_write']
        lines += [f"## {arm}{' (I/O only: KL untested)' if spec['io_only'] else ''}: read {spec['unit_bytes']:,} B, C = "
                  f"{spec['c']}, selections of {spec['sel']}", '',
                  f"prefill write: {w['bytes'] / 2 ** 30:.2f} GiB in {w['s']:.2f} s ({w['bytes'] / w['s'] / 1e6:,.0f} MB/s), "
                  'unbuffered sequential', '',
                  '| set | R | Q | tokens | reads / layer-step | token p50 ms | token p95 ms | token p99 ms | layer-step p50 ms '
                  '| layer-step p95 ms | layer-step p99 ms | MB/s | p50 min-max | p95 min-max |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for s, by_r in a['sets'].items():
            for R, by_q in by_r.items():
                for q, x in by_q.items():
                    t, ly = x['token_ms'], x['layer_ms']
                    mb = '-' if x['mb_s'] is None else f"{x['mb_s']:,.0f}"
                    ms = ' | '.join(f'{d[p]:.3f}' for d in (t, ly) for p in ('p50', 'p95', 'p99'))
                    sp = ' | '.join('{:.3f}-{:.3f}'.format(*x['spread'][k]) for k in ('token_p50', 'token_p95'))
                    lines.append(f"| {s} | {R} | {q} | {x['n_tokens']} | {x['reads_per_layer_step']:.1f} | {ms} | {mb} | {sp} |")
        lines += ['', 'cold (step 1), the first step after the cold fill, apart from the steady state:', '',
                  '| set | R | Q | tokens | reads / layer-step | token p50 ms | token p95 ms | token p99 ms |',
                  '|---|---|---|---|---|---|---|---|']
        for s, by_r in a['sets'].items():
            for R, by_q in by_r.items():
                for q, x in by_q.items():
                    cd = x['cold']
                    lines.append(f"| {s} | {R} | {q} | {cd['n_tokens']} | {cd['reads_per_layer_step']:.1f} | "
                                 + ' | '.join(f"{cd['token_ms'][p]:.3f}" for p in ('p50', 'p95', 'p99')) + ' |')
        lines.append('')
    lines.append('## Early warning (#126, registered): A16, R = 80, p50, best Q, per-token NVMe time vs 12.2 ms')
    lines.append('')
    for s, w in res['early_warning_by_set'].items():
        lines.append(f"- {s}: Q = {w['best_q']}, p50 {w['p50_ms']:.3f} ms vs {w['threshold_ms']:.1f} ms: {w['line']}")
    lines.append(f"- verdict: **{res['early_warning']['line']}**")
    return '\n'.join(lines) + '\n'


def run(io, sets, out, arms, qs, step_every, store_dir, log=print, repeats=REPEATS):
    out, store_dir = Path(out), Path(store_dir)
    out.mkdir(parents=True, exist_ok=True)
    store_dir.mkdir(parents=True, exist_ok=True)
    loaded, streams = {}, {}
    res = dict(meta=dict(tokens=LONG_T_MAX, layers=IO_LAYERS, step_every=step_every, qs=list(qs), r_pages=list(R_PAGES),
                         repeats=repeats, cold_steps=COLD_STEPS, sets={}), arms={})
    for arm in arms:
        spec = ARMS[arm]
        for s, folder in sets.items():
            if (s, spec['sel']) not in loaded:
                loaded[s, spec['sel']] = load_sels(folder, spec['sel'])
                sels, skipped = loaded[s, spec['sel']]
                res['meta']['sets'].setdefault(s, dict(folder=str(folder), rows={}, skipped={}))
                res['meta']['sets'][s]['rows'][spec['sel']] = len(sels)
                res['meta']['sets'][s]['skipped'][spec['sel']] = skipped
                log(f'{s}: {len(sels)} rows with sel_{spec["sel"]}; skipped {skipped}')
        path = store_dir / f'nvme-126-{arm}.store'
        size = store_bytes(arm)
        a = res['arms'][arm] = dict(spec=spec, sets={})
        try:
            ws = io.write_store(path, size)
            a['prefill_write'] = dict(bytes=size, s=ws)
            log(f'{arm}: store {size / 2 ** 30:.2f} GiB written in {ws:.2f} s')
            reader = io.open(path, max_bytes=spec['unit_bytes'], q=max(qs))
            try:
                for s in sets:
                    sels = loaded[s, spec['sel']][0]
                    a['sets'][s] = {}
                    for R in R_PAGES:
                        key = (s, spec['sel'], R)
                        if key not in streams:
                            streams[key] = [(miss_stream(sel, arm, R), sampled_steps(sel.shape[0], step_every))
                                            for _, sel in sels]
                        runs, cold = {q: [] for q in qs}, {}
                        for _ in range(repeats):                  # interleaved over Q, so drift spreads over every Q
                            for q in qs:
                                runs[q].append(summarize(_merge([replay_tokens(reader, arm, st, steps, q)
                                                                 for st, steps in streams[key]])))
                        for q in qs:
                            cold[q] = summarize(_merge([replay_tokens(reader, arm, st, COLD_STEPS, q)
                                                        for st, _ in streams[key]]))
                        a['sets'][s][R] = {q: dict(aggregate(runs[q]), cold=cold[q]) for q in qs}
                        for q in qs:
                            x = a['sets'][s][R][q]
                            log(f"{arm} {s} R={R} Q={q}: token p50 {x['token_ms']['p50']:.3f} ms "
                                f"({x['spread']['token_p50'][0]:.3f}-{x['spread']['token_p50'][1]:.3f}), p95 "
                                f"{x['token_ms']['p95']:.3f}, p99 {x['token_ms']['p99']:.3f} ms, {x['mb_s'] or 0:,.0f} MB/s; "
                                f"cold p50 {x['cold']['token_ms']['p50']:.3f} ms")
            finally:
                reader.close()
        finally:
            io.remove(path)
    if WARN_ARM in res['arms']:
        by_set = {s: early_warning({WARN_ARM: res['arms'][WARN_ARM]['sets'][s]}) for s in sets}
        res['early_warning_by_set'] = by_set
        res['early_warning'] = dict(max(by_set.values(), key=lambda w: w['p50_ms']),
                                    set=max(by_set, key=lambda s: by_set[s]['p50_ms']))
    else:
        res['early_warning_by_set'], res['early_warning'] = {}, dict(line=f'I/O not read: {WARN_ARM} did not run')
    res = json.loads(json.dumps(res))                       # R and Q keys as strings, as read back
    (out / 'results.json').write_text(json.dumps(res, indent=1) + '\n', encoding='utf-8')
    (out / 'table.md').write_text(table(res), encoding='utf-8')
    return res


def _set(v):
    name, _, path = v.partition('=')
    if not name or not path:
        raise argparse.ArgumentTypeError(f'--set NAME=FOLDER, got {v!r}')
    return name, Path(path)


def main(argv=None, io=None):
    ap = argparse.ArgumentParser(prog='phase0.nvme_replay', description=__doc__.splitlines()[0])
    ap.add_argument('--set', type=_set, action='append', required=True, help='NAME=FOLDER of row .npz files (repeatable)')
    ap.add_argument('--out', required=True, help='results.json and table.md')
    ap.add_argument('--store-dir', default=None, help='where each store file is written and deleted (default --out)')
    ap.add_argument('--arms', default=','.join(ARMS), help=f'a subset of {",".join(ARMS)}')
    ap.add_argument('--q', default=','.join(map(str, QS)))
    ap.add_argument('--step-every', type=int, default=STEP_EVERY)
    ap.add_argument('--repeats', type=int, default=REPEATS)
    a = ap.parse_args(argv)
    arms = [x for x in a.arms.split(',') if x]
    bad = [x for x in arms if x not in ARMS]
    if bad:
        raise SystemExit(f'unknown arms {bad}; known {list(ARMS)}')
    store_dir = Path(a.store_dir or a.out)
    if io is None:
        if sys.platform != 'win32':
            raise SystemExit('the real backend is Windows unbuffered I/O (phase0.winio)')
        from phase0.winio import WinIO
        io = WinIO()
        store_dir.mkdir(parents=True, exist_ok=True)
        free, need = shutil.disk_usage(store_dir).free, max(store_bytes(x) for x in arms) + 2 ** 30
        if free < need:
            raise SystemExit(f'{store_dir}: {free / 2 ** 30:.1f} GiB free, the largest store needs {need / 2 ** 30:.1f}')
    res = run(io, dict(a.set), a.out, arms, tuple(int(x) for x in a.q.split(',')), a.step_every, store_dir, repeats=a.repeats)
    print(res['early_warning']['line'])
    return 0


if __name__ == '__main__':
    sys.exit(main())

