"""#127: the two-tier RAM cache (developer's design, 2026-12-06), offline sizing and predictor study.

Three tiers per full-attention layer, one discrete step x layer simulator over the logged selections (`sel_<arm>`):
- the VRAM ring holds C units (the arm's ring, ablation.ring_units); LRU, its victims go to Hot;
- Hot (RAM, H units) holds units actually used: ring victims and promoted Warm hits; LRU;
- Warm (RAM, W units) holds units predicted to be needed soon, read from NVMe off the critical path; LRU, and a prediction
  expires TTL steps after it was issued; a hit moves the unit into the ring (from there to Hot). Mispredictions stay in
  Warm and never evict Hot.
A selected unit is served from the ring, then Hot, then Warm, else it is a critical-path NVMe miss. With W = 0 the ring
and Hot are one exclusive LRU of C + H: #126's RAM cache of R (cache_sim.lru_misses at C + R).

Predictors (issued at least one full-attention layer before the layer that needs them):
- cross: after layer l serves step t, its selection is prefetched for layers l+1 ... 7 at step t (model layers L+4,
  L+8, ...), nearest layer first;
- temporal: at the start of step t, the units any layer selected at step t-1, for every layer, where not already held.
  The literal reading (a layer's own t-1 selection not in its ring) is empty: C >= M keeps S(t-1) in the ring;
- heavy: HEAVY_LABEL (the rows carry no prefill attention).
Every prefetch that finds its unit already in the ring, Hot or Warm reads nothing (a Warm one is refreshed). The
cross and temporal reads of one token share one cap (cap_units: one decode step of the reader's measured reads or bytes);
the heavy load is one-off.

Rows: development only (#113's run-t1131d, #108's run-labl1a); a held-out id is refused. The #121 held-out rows
(run-h1211c) are not used to choose anything.

Stage 2 replays the chosen configurations' critical-path misses with #126's reader (foreground, timed) while their
prefetch reads run in a background thread at BG_Q; A16 may coalesce the adjacent head-units of one span into one
request."""
import argparse
import json
import queue
import sys
import threading
import time
from collections import Counter, OrderedDict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from phase0 import nvme_replay as nr
from phase1a import ablation, longctx
from phase1a.constants import T_STEP
from phase1a.data import half_of

ARMS = ('A16', 'A12', 'A20')                      # #127: A16 at C = 64 (the design), A12 and A20 at 48 (nr.ARMS's)
BAR_MEM = ablation.BAR_MEM                        # the worth-it bar's mem_total <= 0.60
RAM_LEVELS = (0, 32, 80, 160, 320, 480, 640, 960, 1280)   # H + W per layer in Pages, then the budget's own maximum
SPLITS = (0, 0.25, 0.5, 0.75)                     # W / (H + W)
PRED_SETS = (('cross',), ('temporal',), ('heavy',), ('cross', 'temporal', 'heavy'))
TTL = 2                                           # a prediction issued at step t serves steps t .. t + TTL
HEAVY_K = 16
HEAVY_LABEL = ('heavy hitters, a stand-in: the units selected most often in the first K decode steps (K = 16), loaded '
               'into Warm at step K (the rows carry no prefill attention)')
PREFETCH_BW = 1.5e9                               # B/s: #126's A12 throughput at Q 4, about 1.5 GB/s
READ_RATE = 26_000                                # reads/s: #126's A16 plateau on one thread (submission-bound)
CAP_SPAN = {'A16': 4}                             # A16 prefetches go out coalesced: one request a span of a layer
PACE = T_STEP                                     # stage 2: each token takes a decode step's compute before the next
BG_Q, BG_QUEUE, FG_Q = 8, 4, 32                   # stage 2: the background reader's Q and queued tokens; the foreground Q
READOUT_LEVELS = (32, 80, 160)                    # Amendment 2: the levels a verdict needs, unpaced, round-robin
READOUT_REPEATS = 5
JOIN_S = 60                                       # seconds to wait for a background reader to stop before giving up on it
DEV_FOLDERS = ('C:/Strata-exp/dkv-p1a/run-t1131d/ab/ablation-113/ablation',     # #113's 15 rows (A12, A16, A20)
               'C:/Strata-exp/dkv-p1a/run-labl1a/ab/ablation-long/ablation')    # #108's rows (A12)
NOT_USED = 'The #121 held-out rows (run-h1211c) are not used to choose anything: development rows only.'
_HUGE = 1 << 62


def _spec(arm):
    return nr.ARMS[arm]


def units_per_page(arm):
    return ablation.units_per_page(_spec(arm)['sel'])


def ring_units(arm):
    return ablation.ring_units(_spec(arm)['sel'], c=_spec(arm)['c'])


def cap_units(arm):
    """The prefetch requests one token may issue: one decode step of what the reader delivers, by requests or by bytes. A16's
    request is a span's run of head-units (up to CAP_SPAN units), so the byte bound is taken at the full span."""
    return int(T_STEP * min(READ_RATE, PREFETCH_BW / (_spec(arm)['unit_bytes'] * CAP_SPAN.get(arm, 1))))


def split_units(arm, ram_pages, split):
    """(H, W) in the arm's units for H + W = ram_pages Pages per layer."""
    total = round(ram_pages * units_per_page(arm))
    w = round(split * total)
    return total - w, w


def _per_page(arm):
    s = _spec(arm)
    return ablation.ram_cache_bytes(s['sel'], 1, 'exclusive', s['c']) / (ablation.KV_BYTES_BF16_PER_TOKEN * ablation.T_128K)


def mem_total(arm, ram_pages):
    """The NVMe tier's mem_total at 128K (ablation.mem_total_nvme, the arm's ring of C) plus H + W Pages of RAM over the 8
    layers (ablation.ram_cache_bytes, exclusive: the cache holds its own Pages)."""
    s = _spec(arm)
    m = ablation.budget(s['sel'], ablation.T_128K, ablation.W_RECENT)
    base = ablation.mem_total_nvme(s['sel'], ablation.T_128K, m, w_recent=ablation.W_RECENT, c=s['c'])
    return base + ram_pages * _per_page(arm)


def max_ram_pages(arm):
    """The most H + W Pages per layer within mem_total <= BAR_MEM, and no more than the store holds beyond the ring."""
    budget = int((BAR_MEM - mem_total(arm, 0)) / _per_page(arm) + 1e-9)
    return min(budget, nr.n_units(arm) // units_per_page(arm) - _spec(arm)['c'])


def ram_levels(arm, levels=RAM_LEVELS):
    top = max_ram_pages(arm)
    return sorted({x for x in levels if x < top} | {0, top}) if levels == RAM_LEVELS else sorted(x for x in levels if x <= top)


def configs(arm, levels=None):
    out = []
    for r in ram_levels(arm) if levels is None else ram_levels(arm, tuple(levels)):
        out.append(dict(arm=arm, ram_pages=r, split=0, predictors=()))
        if r:
            out += [dict(arm=arm, ram_pages=r, split=s, predictors=p) for s in SPLITS[1:] for p in PRED_SETS]
    return out


# --- the simulator -------------------------------------------------------------------------------------------------------------

def simulate(sel, c, h, w, predictors=(), ttl=TTL, cap=None, heavy_k=HEAVY_K, record=(), extra=None, span=None):
    """sel int [steps, layers, M] -> misses and warm_hits [steps, layers] (critical-path NVMe misses; Warm hits),
    prefetch_reads [steps] (cross + temporal + extra), heavy_reads, and for the steps in `record` the missed keys per layer
    ('critical') and the prefetch reads issued ('prefetch', (layer, key)). extra: {step: {layer: keys}} predictions
    injected at a step's start (tests). cap: prefetch requests a token, split into one share per capped predictor (cross
    and temporal; cross takes the remainder), so the one issued first cannot starve the other. span: a request is one span
    (key // span) of a layer, charged once a token however many of its units are read (A16 coalesced)."""
    steps, layers, m = sel.shape
    if c < m:
        raise ValueError(f'C {c} < M {m}: a step must fit in the ring')
    sl = sel.tolist()
    rings = [OrderedDict() for _ in range(layers)]
    hots = [OrderedDict() for _ in range(layers)]
    warms = [OrderedDict() for _ in range(layers)]
    misses = np.zeros((steps, layers), dtype=np.int64)
    whits = np.zeros((steps, layers), dtype=np.int64)
    pre = np.zeros(steps, dtype=np.int64)
    record, rec, heavy_reads = set(record), {}, 0
    cross, temporal, heavy = ('cross' in predictors) and w, ('temporal' in predictors) and w, ('heavy' in predictors) and w
    capped = [x for x, on in (('temporal', temporal), ('cross', cross)) if on]
    left, charged = {}, set()

    def fetch(ly, keys, expiry, who, r):
        ring, hot, warm = rings[ly], hots[ly], warms[ly]
        n = 0
        for p in keys:
            if who and left[who] <= 0 and not span:
                break
            if p in ring or p in hot:
                continue
            if p in warm:
                warm[p] = max(expiry, warm[p])
                warm.move_to_end(p)
                continue
            if who:
                sk = (ly, p // span) if span else None
                if sk is None or sk not in charged:
                    if left[who] <= 0:
                        continue
                    left[who] -= 1
                    if sk is not None:
                        charged.add(sk)
            warm[p] = expiry
            n += 1
            if r is not None:
                r['prefetch'].append((ly, p))
            if len(warm) > w:
                warm.popitem(last=False)
        return n

    for t in range(steps):
        total = _HUGE if cap is None else cap
        for i, x in enumerate(capped):
            left[x] = total if cap is None else total // len(capped) + (total % len(capped) if i == len(capped) - 1 else 0)
        charged.clear()
        r = dict(critical=[], prefetch=[]) if t in record else None
        if r is not None:
            rec[t] = r
        if extra and t in extra:
            for ly, keys in extra[t].items():
                pre[t] += fetch(ly, keys, t + ttl, None, r)
        if heavy and t == heavy_k:
            for ly in range(layers):
                cnt = Counter(p for s in sl[:heavy_k] for p in s[ly])
                top = [p for p, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:w]]
                heavy_reads += fetch(ly, top, _HUGE, None, r)
        if temporal and t:
            prev = sorted(set().union(*sl[t - 1]))
            for ly in range(layers):
                pre[t] += fetch(ly, prev, t + ttl, 'temporal', r)
        for ly in range(layers):
            ring, hot, warm = rings[ly], hots[ly], warms[ly]
            while warm:
                k0 = next(iter(warm))
                if warm[k0] >= t:
                    break
                warm.popitem(last=False)
            missed, nh = [], 0
            for p in sl[t][ly]:
                if p in ring:
                    ring.move_to_end(p)
                    continue
                if p in hot:
                    del hot[p]
                else:
                    e = warm.pop(p, None)
                    if e is not None and e >= t:
                        nh += 1
                    else:
                        missed.append(p)
                ring[p] = None
            misses[t, ly], whits[t, ly] = len(missed), nh
            while len(ring) > c:
                k0, _ = ring.popitem(last=False)
                if h:
                    hot[k0] = None
            while len(hot) > h:
                hot.popitem(last=False)
            if r is not None:
                r['critical'].append(np.array(missed, dtype=np.int64))
            if cross:
                for tgt in range(ly + 1, layers):
                    pre[t] += fetch(tgt, sl[t][ly], t + ttl, 'cross', r)
    return dict(misses=misses, warm_hits=whits, prefetch_reads=pre, heavy_reads=heavy_reads, record=rec)


# --- metrics -------------------------------------------------------------------------------------------------------------------

def row_metrics(res, arm):
    """One row, from step 1 (step 0 is the cold fill): the mean critical misses per layer-step (units and Pages), the
    Warm hits, the prefetch reads (every NVMe read off the critical path, heavy included: waste counts) and their bytes
    per token at the arm's read unit."""
    mis, wh = res['misses'][1:], res['warm_hits'][1:]
    tokens = mis.shape[0]
    units = int(res['prefetch_reads'].sum()) + int(res['heavy_reads'])
    return dict(misses_mean=float(mis.mean()), misses_mean_pages=float(mis.mean()) / units_per_page(arm),
                misses=int(mis.sum()), warm_hits=int(wh.sum()), prefetch_units=units, tokens=tokens,
                prefetch_bytes_per_token=units * _spec(arm)['unit_bytes'] / tokens)


def pooled(ms):
    wh, mi, pu = (sum(m[k] for m in ms) for k in ('warm_hits', 'misses', 'prefetch_units'))
    return dict(precision=wh / pu if pu else None, recall=wh / (wh + mi) if wh + mi else None)


def _median(xs):
    return float(np.median(xs)) if xs else None


def run_config(cfg, rows):
    arm = cfg['arm']
    h, w = split_units(arm, cfg['ram_pages'], cfg['split'])
    ms = []
    for r in rows:
        res = simulate(r['sel'], ring_units(arm), h, w, predictors=cfg['predictors'], cap=cap_units(arm),
                       span=CAP_SPAN.get(arm))
        ms.append(dict(row_metrics(res, arm), bin=longctx.long_bin(r['T'])))
    bins = {}
    for b in ('decision', 'context', 'all'):
        sub = [m for m in ms if b == 'all' or m['bin'] == b]
        bins[b] = dict(n=len(sub), misses_median=_median([m['misses_mean'] for m in sub]),
                       misses_median_pages=_median([m['misses_mean_pages'] for m in sub]))
    tok = sum(m['tokens'] for m in ms)
    return dict(cfg, predictors=list(cfg['predictors']), H=h, W=w, mem_total=mem_total(arm, cfg['ram_pages']), bins=bins,
                **pooled(ms), prefetch_bytes_per_token=sum(m['prefetch_units'] for m in ms) * _spec(arm)['unit_bytes'] / tok)


# --- rows ----------------------------------------------------------------------------------------------------------------------

def load_rows(folders, sel_arm):
    """Every development row holding sel_<arm>, the first folder's file where an id repeats; sorted by id. A held-out id
    is refused (#127: held-out chooses nothing)."""
    rows = {}
    for d in folders:
        for f in sorted(Path(d).glob('*.npz')):
            meta = json.loads(f.with_suffix('.json').read_text(encoding='utf-8'))
            q = meta['id']
            if half_of(q) != 'dev':
                raise ValueError(f'{f}: id {q} is of the held-out half; #127 chooses on development rows only')
            if q in rows:
                continue
            with np.load(f) as z:
                if f'sel_{sel_arm}' in z.files:
                    rows[q] = dict(id=q, T=int(meta['window_end']), sel=z[f'sel_{sel_arm}'], src=str(d))
    return [rows[q] for q in sorted(rows)]


# --- stage 1 -------------------------------------------------------------------------------------------------------------------

_ROWS = {}


def _init(rows):
    _ROWS.update(rows)


def _task(cfg):
    return run_config(cfg, _ROWS[cfg['arm']])


def best_of(cfgs):
    ok = [c for c in cfgs if c['mem_total'] <= BAR_MEM]
    return min(ok, key=lambda c: (c['bins']['all']['misses_median'], c['mem_total']))


def sweep(rows_by_arm, workers=8, levels=None, log=print):
    tasks = [c for arm in rows_by_arm for c in configs(arm, levels)]
    log(f'{len(tasks)} configurations over {[(a, len(r)) for a, r in rows_by_arm.items()]} rows')
    if workers > 1:
        with Pool(workers, initializer=_init, initargs=(rows_by_arm,)) as pool:
            done = list(pool.imap(_task, tasks, chunksize=1))
    else:
        _init(rows_by_arm)
        done = [_task(c) for c in tasks]
    out = {}
    for arm in rows_by_arm:
        cs = [c for c in done if c['arm'] == arm]
        curve = [best_of([c for c in cs if c['ram_pages'] == r]) for r in sorted({c['ram_pages'] for c in cs})]
        out[arm] = dict(rows=[r['id'] for r in rows_by_arm[arm]], configs=cs, curve=curve, best=best_of(cs))
    return out


def _cfg_name(c):
    return f"R {c['ram_pages']} (H {c['H']}, W {c['W']}), split {c['split']}, {'+'.join(c['predictors']) or 'none'}"


def stage1_table(res):
    lines = ['# #127 stage 1: Hot + Warm RAM cache, offline (CPU), development rows', '', NOT_USED, '',
             f'- Predictors: cross-layer, temporal (S(t-1) of every layer: the literal own-layer reading is empty), and '
             f'{HEAVY_LABEL}.', f'- Prediction TTL {TTL} steps; prefetch cap a token: {T_STEP * 1e3:.1f} ms of the '
             f'reader at min({READ_RATE} reads/s, {PREFETCH_BW / 1e9:.1f} GB/s) = '
             f"{', '.join(f'{a} {cap_units(a)}' for a in ARMS)} reads; a prefetch counts only if "
             'issued at least one full-attention layer before the layer that needs it.',
             '- Misses: critical-path NVMe misses per layer-step from step 1, the median of per-question means, in units '
             '(A16: head-units; Pages for A12 / A20) and Pages.', '']
    for arm, a in res['arms'].items():
        b = a['best']
        lines += [f'## {arm} ({len(a["rows"])} rows): best {_cfg_name(b)}, mem_total {b["mem_total"]:.4f}, misses (all) '
                  f'{b["bins"]["all"]["misses_median"]:.3f}', '',
                  '| H+W Pages | mem_total | best config | misses all | decision | context | Pages all | precision | recall '
                  '| prefetch MB/token |', '|---|---|---|---|---|---|---|---|---|---|']
        for c in a['curve']:
            bn = c['bins']

            def f(x, spec='.3f'):
                return '-' if x is None else format(x, spec)
            lines.append(f"| {c['ram_pages']} | {c['mem_total']:.4f} | split {c['split']}, "
                         f"{'+'.join(c['predictors']) or 'none'} | {f(bn['all']['misses_median'])} | "
                         f"{f(bn['decision']['misses_median'])} | {f(bn['context']['misses_median'])} | "
                         f"{f(bn['all']['misses_median_pages'])} | {f(c['precision'])} | {f(c['recall'])} | "
                         f"{c['prefetch_bytes_per_token'] / 1e6:.2f} |")
        lines.append('')
    return '\n'.join(lines) + '\n'


# --- stage 2 -------------------------------------------------------------------------------------------------------------------

def coalesce(keys):
    """A16: runs of adjacent head-units of one span (key // 4) as (first key, count); sorted keys in."""
    out = []
    for k in sorted(int(x) for x in keys):
        if out and k == out[-1][0] + out[-1][1] and k // 4 == out[-1][0] // 4:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((k, 1))
    return out


def _reqs(arm, ly, keys, merge):
    ub = _spec(arm)['unit_bytes']
    if merge:
        return [(nr.offset(arm, ly, k), n * ub) for k, n in coalesce(keys)]
    return [(nr.offset(arm, ly, k), ub) for k in keys]


def _prefetch_reqs(arm, pf):
    """A token's prefetch reads [(layer, key)] as requests: A16's coalesced per span run (CAP_SPAN), else one a unit."""
    ub = _spec(arm)['unit_bytes']
    if arm not in CAP_SPAN:
        return [(nr.offset(arm, ly, k), ub) for ly, k in pf]
    by = {}
    for ly, k in pf:
        by.setdefault(ly, []).append(k)
    return [(nr.offset(arm, ly, k), n * ub) for ly, ks in by.items() for k, n in coalesce(ks)]


def _background(reader, q, jobs, stats):
    try:
        while True:
            reqs = jobs.get()
            if reqs is None:
                return
            reader.read_reqs(reqs, q)
            stats['reads'] += len(reqs)
    except BaseException as e:                           # kept for the parent: submit and finish raise it
        stats['error'] = e


def _bg_worker(path, max_bytes, q, jobs, out):
    """The background reader in its own process (no GIL shared with the timed foreground): 'ready' once the store is open
    ('failed' if it cannot be), then reads each job and reports once."""
    from phase0.winio import WinIO
    n, err, reader = 0, None, None
    try:
        reader = WinIO().open(path, max_bytes=max_bytes, q=q)
    except Exception as e:
        out.put('failed')
        out.put(dict(reads=0, error=repr(e)))
        return
    out.put('ready')
    try:
        while True:
            reqs = jobs.get()
            if reqs is None:
                break
            reader.read_reqs(reqs, q)
            n += len(reqs)
    except Exception as e:                               # reported to the parent, which raises it
        err = repr(e)
        while jobs.get() is not None:                    # keep draining so the parent's puts never block
            pass
    finally:
        reader.close()
        out.put(dict(reads=n, error=err))


class _ThreadBG:
    def __init__(self, reader, q):
        self.jobs, self.stats = queue.Queue(maxsize=BG_QUEUE), dict(reads=0)
        self.th = threading.Thread(target=_background, args=(reader, q, self.jobs, self.stats), daemon=True)
        self.th.start()

    def _raise(self):
        e = self.stats.get('error')
        if e is not None:
            raise OSError(f'the background reader failed: {e!r}') from e

    def submit(self, reqs):
        self._raise()                                    # a dead reader is an error, not a run of drops
        try:
            self.jobs.put_nowait(reqs)
            return True
        except queue.Full:
            return False

    def finish(self):
        try:
            self.jobs.put(None, timeout=JOIN_S)
        except queue.Full:
            pass
        self.th.join(JOIN_S)
        if self.th.is_alive():
            raise OSError(f'the background reader did not stop within {JOIN_S} s')
        self._raise()
        return self.stats['reads']


class _ProcBG:
    def __init__(self, path, max_bytes, q):
        import multiprocessing as mp
        ctx = mp.get_context('spawn')
        self.jobs, self.out = ctx.Queue(maxsize=BG_QUEUE), ctx.Queue()
        self.proc = ctx.Process(target=_bg_worker, args=(str(path), max_bytes, q, self.jobs, self.out), daemon=True)
        self.proc.start()
        try:
            got = self.out.get(timeout=120)              # spawn and open before the timed loop, or its first jobs drop
        except queue.Empty:
            got = None
        if got != 'ready':
            self._stop()
            raise OSError(f'the background process did not start ({got!r})')

    def submit(self, reqs):
        try:
            self.jobs.put_nowait(reqs)
            return True
        except queue.Full:
            return False

    def _stop(self):
        """The child is gone when this returns, so nothing holds the store open."""
        self.proc.join(JOIN_S)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(JOIN_S)

    def finish(self):
        got = None
        try:
            self.jobs.put(None, timeout=JOIN_S)
            got = self.out.get(timeout=600)
        except (queue.Full, queue.Empty):
            pass
        finally:
            self._stop()
        if got is None:
            raise OSError('the background process did not report')
        if got['error']:
            raise OSError(f'the background process failed: {got["error"]}')
        return got['reads']


def _replay_on(fg, bg_of, cfg, sims, steps_of, q_fg, repeats, merge, pace):
    arm = cfg['arm']
    bg, stats = None, dict(dropped=0)

    def one(steps):
        out = dict(token_s=[], layer_s=[], bytes=0, reads=0, read_s=0.0)
        for sim, st in zip(sims, steps, strict=True):
            for t in st:
                rec = sim['record'][t]
                pf = _prefetch_reqs(arm, rec['prefetch'])
                if pf and not bg.submit(pf):
                    stats['dropped'] += len(pf)
                tok, t0 = 0.0, time.perf_counter()
                for ly, keys in enumerate(rec['critical']):
                    reqs = _reqs(arm, ly, keys, merge)
                    s = fg.read_reqs(reqs, q_fg) if reqs else 0.0
                    out['layer_s'].append(s)
                    out['bytes'] += sum(n for _, n in reqs)
                    out['reads'] += len(reqs)
                    tok += s
                out['token_s'].append(tok)
                out['read_s'] += tok
                if pace:
                    time.sleep(max(0.0, t0 + tok + pace - time.perf_counter()))   # the step's compute, the reads after
        return nr.summarize(out)
    done, failed = None, False
    try:
        bg = bg_of()
        runs = [one(steps_of) for _ in range(repeats)]
        cold = one([nr.COLD_STEPS] * len(sims))
    except BaseException:
        failed = True
        raise
    finally:
        if bg is not None:
            try:
                done = bg.finish()
            except Exception:
                if not failed:                           # the foreground's own error is the one to see
                    raise
    return dict(nr.aggregate(runs), cold=cold, prefetch_reads_done=done, prefetch_dropped=stats['dropped'], raw=runs)


def _anchor(r):
    return not r['predictors']


def _sims(cfg, rows, step_every):
    arm = cfg['arm']
    h, w = split_units(arm, cfg['ram_pages'], cfg['split'])
    steps_of = [nr.sampled_steps(r['sel'].shape[0], step_every) for r in rows]
    sims = [simulate(r['sel'], ring_units(arm), h, w, predictors=tuple(cfg['predictors']), cap=cap_units(arm),
                     record=st + nr.COLD_STEPS, span=CAP_SPAN.get(arm)) for r, st in zip(rows, steps_of, strict=True)]
    return sims, steps_of


def replay_arm(io, cfgs, rows, store_dir, q_fg=FG_Q, q_bg=BG_Q, repeats=nr.REPEATS, step_every=nr.STEP_EVERY, log=print,
               pace=PACE, bg_mode='thread'):
    """Each (cfg, coalesce) of one arm on one store, written once and deleted after. bg_mode: the background prefetch reader
    in a thread of this process, or in a process of its own (its own handle and GIL)."""
    if not cfgs:
        return []
    arm = cfgs[0]['arm']
    path = Path(store_dir) / f'hotwarm-127-{arm}.store'
    out = []
    try:
        io.write_store(path, nr.store_bytes(arm))
        ub = _spec(arm)['unit_bytes']
        fg = io.open(path, max_bytes=ub * (4 if arm == 'A16' else 1), q=q_fg)
        bg_bytes = ub * CAP_SPAN.get(arm, 1)
        bg = io.open(path, max_bytes=bg_bytes, q=q_bg) if bg_mode == 'thread' else None

        def bg_of():
            return _ThreadBG(bg, q_bg) if bg is not None else _ProcBG(path, bg_bytes, q_bg)
        try:
            for cfg in cfgs:
                sims, steps_of = _sims(cfg, rows, step_every)
                for merge in cfg.get('coalesce_runs', (False,)):
                    r = _replay_on(fg, bg_of, cfg, sims, steps_of, q_fg, repeats, merge, pace)
                    r.pop('raw')
                    r.update(arm=arm, ram_pages=cfg['ram_pages'], split=cfg['split'], predictors=list(cfg['predictors']),
                             mem_total=mem_total(arm, cfg['ram_pages']), coalesce=merge, pace=pace, bg=bg_mode)
                    r['anchor'] = _anchor(r)
                    out.append(r)
                    log(f"{arm} R {cfg['ram_pages']} split {cfg['split']} {'+'.join(cfg['predictors']) or 'none'}"
                        f"{' coalesced' if merge else ''}: p50 {r['token_ms']['p50']:.3f} p95 {r['token_ms']['p95']:.3f} "
                        f"p99 {r['token_ms']['p99']:.3f} ms (p95 {r['spread']['token_p95'][0]:.2f}-"
                        f"{r['spread']['token_p95'][1]:.2f}); cold p95 {r['cold']['token_ms']['p95']:.2f}; "
                        f"bg {r['prefetch_reads_done']} read, {r['prefetch_dropped']} dropped")
        finally:
            fg.close()
            if bg is not None:
                bg.close()
    finally:
        io.remove(path)
    return out


def expand(cfgs, coalesce=(False,), bg='thread'):
    """One run per (cfg, background mode, coalescing). bg 'both': a predictor config in a thread and in a process; a Hot-only
    config issues no prefetch, so it runs once (thread)."""
    out = []
    for c in cfgs:
        modes = ('thread',) if not c['predictors'] else ('thread', 'process') if bg == 'both' else (bg,)
        out += [dict(c, bg=m, coalesce=merge) for m in modes for merge in coalesce]
    return out


def _log_line(r):
    return (f"{r['arm']} R {r['ram_pages']} split {r['split']} {'+'.join(r['predictors']) or 'none'} {r['bg']}"
            f"{' coalesced' if r['coalesce'] else ''}: p50 {r['token_ms']['p50']:.3f} p95 {r['token_ms']['p95']:.3f} "
            f"p99 {r['token_ms']['p99']:.3f} ms (p95 {r['spread']['token_p95'][0]:.2f}-{r['spread']['token_p95'][1]:.2f}); "
            f"cold p95 {r['cold']['token_ms']['p95']:.2f}; bg {r['prefetch_reads_done']} read, {r['prefetch_dropped']} dropped")


def replay_interleaved(io, cfgs, rows, store_dir, q_fg=FG_Q, q_bg=BG_Q, repeats=5, step_every=nr.STEP_EVERY, log=print,
                       pace=PACE):
    """Amendment 2: expanded configs of one arm, `repeats` passes each, round-robin (pass r of every config before pass r + 1),
    so a disturbance that varies over time cannot land on one config. Returns (runs, order [(config, pass)])."""
    if not cfgs:
        return [], []
    arm = cfgs[0]['arm']
    path = Path(store_dir) / f'hotwarm-127-{arm}.store'
    passes, order, colds, done, dropped = [[] for _ in cfgs], [], [None] * len(cfgs), [0] * len(cfgs), [0] * len(cfgs)
    try:
        io.write_store(path, nr.store_bytes(arm))
        ub = _spec(arm)['unit_bytes']
        fg = io.open(path, max_bytes=ub * (4 if arm == 'A16' else 1), q=q_fg)
        bg_bytes = ub * CAP_SPAN.get(arm, 1)
        bg = io.open(path, max_bytes=bg_bytes, q=q_bg)
        try:
            sims = {}
            for c in cfgs:
                k = (c['ram_pages'], c['split'], tuple(c['predictors']))
                if k not in sims:
                    sims[k] = _sims(c, rows, step_every)
            for rpt in range(repeats):
                for i, c in enumerate(cfgs):
                    def bg_of(c=c):
                        return _ThreadBG(bg, q_bg) if c['bg'] == 'thread' else _ProcBG(path, bg_bytes, q_bg)
                    r = _replay_on(fg, bg_of, c, *sims[(c['ram_pages'], c['split'], tuple(c['predictors']))], q_fg, 1,
                                   c['coalesce'], pace)
                    passes[i] += r['raw']
                    colds[i] = colds[i] or r['cold']
                    done[i] += r['prefetch_reads_done']
                    dropped[i] += r['prefetch_dropped']
                    order.append((i, rpt))
                log(f'pass {rpt + 1} of {repeats} done')
        finally:
            fg.close()
            bg.close()
    finally:
        io.remove(path)
    runs = []
    for i, c in enumerate(cfgs):
        r = dict(nr.aggregate(passes[i]), cold=colds[i], prefetch_reads_done=done[i], prefetch_dropped=dropped[i], arm=arm,
                 ram_pages=c['ram_pages'], split=c['split'], predictors=list(c['predictors']),
                 mem_total=mem_total(arm, c['ram_pages']), coalesce=c['coalesce'], pace=pace, bg=c['bg'])
        r['anchor'] = _anchor(r)
        runs.append(r)
        log(_log_line(r))
    return runs, order


def replay_config(io, cfg, rows, store_dir, q_fg=FG_Q, q_bg=BG_Q, repeats=nr.REPEATS, step_every=nr.STEP_EVERY,
                  coalesce=False, pace=PACE):
    return replay_arm(io, [dict(cfg, coalesce_runs=(coalesce,))], rows, store_dir, q_fg, q_bg, repeats, step_every,
                      log=lambda *_: None, pace=pace)[0]


def rule(res):
    """#127's registered rule: the smallest mem_total whose A16 critical-path p95 <= T_STEP with mem_total <= BAR_MEM; else
    A12 or A20 is the fallback, compared. A run whose background dropped a prefetch does not qualify: the simulator counted
    every prefetch as delivered, so a dropped one may be a Warm hit that was really a critical-path miss."""
    thr = T_STEP * 1e3

    def ok(rs):
        return [r for r in rs if r['token_ms']['p95'] <= thr and r['mem_total'] <= BAR_MEM and not r.get('prefetch_dropped')]
    a16 = ok(res.get('A16', []))
    groups = {}
    for r in res.get('A16', []):
        if r['mem_total'] <= BAR_MEM:
            k = (bool(r.get('coalesce')), tuple(r.get('predictors') or ()), r.get('bg', 'thread'))
            groups.setdefault(k, {})[r['mem_total']] = groups.get(k, {}).get(r['mem_total'], False) or bool(ok([r]))
    # Amendment 2 / review 3: inside a group (coalescing, predictors, background mode) a smaller level that passes while a
    # larger one fails gives no pick. b is the smallest level from which every such group passes at every larger level
    # (chosen after the data: a conservative bound, not registered), else the largest level run
    bad = {k: g for k, g in groups.items()
           if any(g[lv] and not g[hi] for lv in g for hi in g if hi > lv)}
    if bad:
        a = min(lv for g in bad.values() for lv in g if g[lv])
        levels = sorted({lv for g in groups.values() for lv in g})
        tail = [lv for lv in levels if any(g.get(lv) for g in groups.values())
                and all(g[x] for g in bad.values() for x in g if x >= lv)]
        bound = min((r for r in a16 if tail and r['mem_total'] == tail[0]), key=lambda r: r['token_ms']['p95'], default=None)
        b = tail[0] if tail else levels[-1]
        return dict(met=False, unresolved=True, choice=None, bound=bound,
                    line=f"unresolved between {a:.4f} and {b:.4f}: A16's p95 <= {thr:.1f} ms is not monotone in mem_total "
                         f"inside {len(bad)} group(s)" + ('' if bound is None else
                                                          f"; post-hoc conservative bound mem_total {bound['mem_total']:.4f} "
                                                          f"(p95 {bound['token_ms']['p95']:.2f} ms)"))
    if a16:
        c = min(a16, key=lambda r: (r['mem_total'], r['token_ms']['p95']))
        return dict(met=True, unresolved=False, choice=c,
                    line=f"A16 meets the rule: smallest mem_total {c['mem_total']:.4f} with critical-path "
                    f"p95 {c['token_ms']['p95']:.2f} ms <= {thr:.1f} ms{' (coalesced)' if c.get('coalesce') else ''}, "
                    'every larger level passing too')
    alt = {a: min(ok(res.get(a, [])), key=lambda r: (r['mem_total'], r['token_ms']['p95']), default=None) for a in ('A12', 'A20')}
    parts = [f"{a}: none" if c is None else f"{a}: mem_total {c['mem_total']:.4f}, p95 {c['token_ms']['p95']:.2f} ms"
             for a, c in alt.items()]
    return dict(met=False, unresolved=False, choice=None, fallback=alt,
                line=f"no A16 configuration has critical-path p95 <= {thr:.1f} ms within mem_total <= {BAR_MEM}: fallback "
                     f"A12 / A20 (KL about 1.38x E2S per #121), compared: {'; '.join(parts)}")


def readout(runs, pace, interleave, levels):
    """Review 3: a verdict only for the registered run (unpaced, round-robin of READOUT_REPEATS or more, every
    READOUT_LEVELS); anything else returns the reason it is no readout, else None."""
    why = []
    if pace:
        why.append(f'paced ({pace * 1e3:.1f} ms a token; the rule is registered unpaced)')
    if interleave < READOUT_REPEATS:
        why.append(f'not round-robin over {READOUT_REPEATS} or more passes')
    have = {r['ram_pages'] for r in runs if r['arm'] == 'A16'}
    if not set(READOUT_LEVELS) <= have:
        why.append(f'levels {sorted(have)} do not cover {list(READOUT_LEVELS)}')
    return '; '.join(why) or None


def stage2_table(runs, verdict, pace=PACE, bg_mode='thread'):
    lines = ['# #127 stage 2: critical-path NVMe replay of the remaining misses (development rows)', '', NOT_USED, '',
             f'Foreground: the critical-path misses, Q {FG_Q}, timed. Background: the same tokens\' prefetch reads in a '
             f'{bg_mode} at Q {BG_Q} (A16 coalesced per span; a token\'s batch dropped when {BG_QUEUE} are queued). '
             + (f'Each token is paced: its reads, then {pace * 1e3:.1f} ms of stand-in compute, during which the '
                'background reads (closer to real decode; not the registered setting). ' if pace else
                'Tokens are not paced: back to back, as the rule was registered. ')
             + 'A run with a dropped prefetch does not qualify under the rule. Hot-only rows (split 0, no predictor; '
             f'"anchor") assume no prefetch at all. Every figure is the median of {nr.REPEATS} repeats; min-max the '
             'spread; cold = step 1, apart. SSD time only: no GPU, PCIe copy or overlap. The simulator counts a prefetch '
             'as arrived before the layer that needs it (three DeltaNet layers later): optimistic.',
             '', '| arm | H+W Pages | mem_total | split | predictors | coalesced | token p50 | p95 | p99 | p50 min-max | '
             'p95 min-max | cold p50 / p95 / p99 | bg reads | dropped |', '|---' * 14 + '|']
    for r in runs:
        t, sp, cd = r['token_ms'], r['spread'], r['cold']['token_ms']
        lines.append(f"| {r['arm']} | {r['ram_pages']} | {r['mem_total']:.4f} | {r['split']} | "
                     f"{'+'.join(r['predictors']) or 'none'} | {'yes' if r['coalesce'] else 'no'} | {t['p50']:.3f} | "
                     f"{t['p95']:.3f} | {t['p99']:.3f} | {sp['token_p50'][0]:.3f}-{sp['token_p50'][1]:.3f} | "
                     f"{sp['token_p95'][0]:.3f}-{sp['token_p95'][1]:.3f} | {cd['p50']:.2f} / {cd['p95']:.2f} / {cd['p99']:.2f} "
                     f"| {r['prefetch_reads_done']} | {r['prefetch_dropped']} |")
    hot = {}
    for r in runs:
        if r['arm'] == 'A16' and r.get('anchor'):
            hot[r['ram_pages']] = min(hot.get(r['ram_pages'], 1e9), r['token_ms']['p95'])
    lines += ['', f"## The registered rule: **{verdict['line']}**", '',
              'A16 Hot-only best p95 per level: ' + (', '.join(f'{lv}: {p:.2f}' for lv, p in sorted(hot.items())) or 'none')
              + ' ms (no prefetch assumed; read against the rule above, not a pick)', '']
    return '\n'.join(lines) + '\n'


# --- CLI -----------------------------------------------------------------------------------------------------------------------

def main(argv=None, io=None):
    ap = argparse.ArgumentParser(prog='phase0.hotwarm', description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('sweep', help='stage 1: the offline sweep (CPU)')
    p.add_argument('--rows', nargs='+', default=list(DEV_FOLDERS), help='development row folders, first wins on a repeat')
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--levels', default=None, help='H + W Pages, comma-separated (default RAM_LEVELS and the budget max)')
    p.add_argument('--arms', default=','.join(ARMS))
    p = sub.add_parser('replay', help="stage 2: each arm's curve replayed on NVMe")
    p.add_argument('--stage1', required=True)
    p.add_argument('--rows', nargs='+', default=list(DEV_FOLDERS))
    p.add_argument('--out', required=True)
    p.add_argument('--arms', default=','.join(ARMS))
    p.add_argument('--step-every', type=int, default=nr.STEP_EVERY)
    p.add_argument('--pace', type=float, default=PACE, help='seconds of stand-in compute after each token (0: unpaced)')
    p.add_argument('--levels', default=None, help='only these H + W levels, comma-separated')
    p.add_argument('--tag', default='', help='output stage2-<tag>.json / .md')
    p.add_argument('--bg', choices=('thread', 'process', 'both'), default='thread',
                   help="the background prefetch reader ('both': with --interleave, each predictor config in each)")
    p.add_argument('--interleave', type=int, default=0, help='N passes of every config, round-robin (Amendment 2)')
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = [x for x in a.arms.split(',') if x]
    if a.cmd == 'sweep':
        rows = {arm: load_rows(a.rows, _spec(arm)['sel']) for arm in arms}
        levels = None if a.levels is None else tuple(int(x) for x in a.levels.split(','))
        res = dict(meta=dict(rows=a.rows, not_used=NOT_USED, heavy=HEAVY_LABEL, ttl=TTL,
                             cap_reads={x: cap_units(x) for x in ARMS},
                             bar_mem=BAR_MEM), arms=sweep(rows, a.workers, levels))
        (out / 'stage1.json').write_text(json.dumps(res, indent=1) + '\n', encoding='utf-8')
        (out / 'stage1.md').write_text(stage1_table(res), encoding='utf-8')
        return 0
    if io is None:
        from phase0.winio import WinIO
        io = WinIO()
    s1 = json.loads(Path(a.stage1).read_text(encoding='utf-8'))
    if a.bg == 'both' and not a.interleave:
        ap.error("--bg both needs --interleave")
    runs, order = [], []
    for arm in arms:
        rows = load_rows(a.rows, _spec(arm)['sel'])
        curve = s1['arms'][arm]['curve']
        if a.levels:
            keep = {int(x) for x in a.levels.split(',')}
            curve = [c for c in curve if c['ram_pages'] in keep]
        if arm == 'A16':                                 # the Hot-only anchor and the best cross-only at every level
            levels, cs = {c['ram_pages'] for c in curve}, s1['arms'][arm]['configs']
            extra = [c for c in cs if c['split'] == 0 and c['ram_pages'] in levels]
            for lv in sorted(levels):
                cross = [c for c in cs if c['ram_pages'] == lv and c['predictors'] == ['cross']]
                if cross:
                    extra.append(min(cross, key=lambda c: c['bins']['all']['misses_median']))
            curve = curve + [c for i, c in enumerate(extra) if c not in curve and c not in extra[:i]]
        cfgs = [dict(c, predictors=tuple(c['predictors']), coalesce_runs=(False, True) if arm == 'A16' else (False,))
                for c in curve]
        if a.interleave:
            got, ordr = replay_interleaved(io, expand(cfgs, cfgs[0]['coalesce_runs'] if cfgs else (False,), a.bg), rows, out,
                                           repeats=a.interleave, step_every=a.step_every, pace=a.pace)
            order += [(i + len(runs), rpt) for i, rpt in ordr]
            runs += got
        else:
            runs += replay_arm(io, cfgs, rows, out, step_every=a.step_every, pace=a.pace, bg_mode=a.bg)
    by_arm = {arm: [r for r in runs if r['arm'] == arm] for arm in arms}
    why = readout(runs, a.pace, a.interleave, a.levels)
    verdict = dict(rule(by_arm), readout=True) if why is None else dict(readout=False, met=False, unresolved=False,
                                                                         choice=None, line=f'no readout: {why}')
    stem = f'stage2-{a.tag}' if a.tag else 'stage2'
    meta = dict(not_used=NOT_USED, fg_q=FG_Q, bg_q=BG_Q, pace=a.pace, bg=a.bg, levels=a.levels, interleave=a.interleave)
    (out / f'{stem}.json').write_text(json.dumps(dict(meta=meta, runs=runs, rule=verdict, order=order), indent=1) + '\n',
                                      encoding='utf-8')
    (out / f'{stem}.md').write_text(stage2_table(runs, verdict, a.pace, a.bg), encoding='utf-8')
    print(verdict['line'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
