"""Slice 4 (#52): which questions are read (plan C1-C5), the replay window (D) and the census column (F).

Reads only lengths, finish kinds, loops and the window's tokens, never a metric (C4). Positions are absolute (schema.py).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from phase1a import data, schema
from phase1a.constants import (
    CONT_CAP,
    DEV_CENSUS,
    MIN_GATE,
    SPLIT_COUNTS,
    STOP_EXIT,
    W_RECENT,
    W_RECENT_FALLBACK,
    WINDOW,
    exercised_bound,
    l_bin,
)

PRIMARY_POOL = 'olympiadbench'
STOPS = frozenset({'stop', 'unread'})                 # unread: C5, a re-read below MIN_GATE exercised; counts as not passed (G)


def exercised(rec, w_recent):
    """C1: a natural stop, not a loop, `</think>` at or past the bound for w_recent."""
    return (rec['finish_kind'] == 'stop' and not rec['repeat_cycle'] and rec['think_end'] is not None
            and rec['think_end'] >= exercised_bound(w_recent))


def stratum(rec, w_recent):
    """C3: gate, loop, capped (still inside <think>), short (stopped below the bound) or other."""
    if exercised(rec, w_recent):
        return 'gate'
    if rec['repeat_cycle']:
        return 'loop'
    if rec['finish_kind'] == 'length' and rec['think_end'] is None:
        return 'capped'
    if rec['finish_kind'] == 'stop' and rec['think_end'] is not None:
        return 'short'
    return 'other'


def window(rec, w_recent, L):
    """D: input positions [start, end) of the 512 replayed steps, or None outside the gate and capped strata."""
    s = stratum(rec, w_recent)
    if s == 'gate':
        te = rec['think_end']
        start, end = te - WINDOW, te
        # the window and </think> fit in the sequence; census_row checks </think> on the tokens (review focus 1)
        if not (0 <= start and te < L):
            raise AssertionError(f"{rec['id']}: gate window [{start}, {end}) vs think_end {te}, L {L}")
        return start, end
    if s == 'capped':
        if L < WINDOW:
            raise AssertionError(f"{rec['id']}: capped trace of {L} tokens")
        return L - WINDOW, L
    return None


def ngram8_ratio(tokens):
    """F: distinct 8-grams / total 8-grams (review focus 2)."""
    t = np.asarray(tokens)
    if t.ndim != 1 or len(t) < 8:
        raise ValueError(f'need >= 8 tokens, got shape {t.shape}')
    grams = np.lib.stride_tricks.sliding_window_view(t, 8)
    return len(np.unique(grams, axis=0)) / len(grams)


def ordered(records):
    """The records of one pool and half in plan A's hash order; ranks, split and uniqueness are checked."""
    if not records:
        raise ValueError('no records')
    pool, half = records[0]['pool'], records[0]['half']
    by_id = {r['id']: r for r in records}
    if len(by_id) != len(records):
        raise ValueError('duplicate ids')
    out = [by_id[q] for q in data.hash_order(list(by_id))]
    for r in out:
        if (r['pool'], r['half']) != (pool, half) or data.half_of(r['id']) != half:
            raise ValueError(f"{r['id']}: {r['pool']}/{r['half']} is not {pool}/{half} under plan A's split")
    if [r['rank'] for r in out] != list(range(len(out))):
        raise ValueError(f'{pool}-{half}: ranks are not 0..{len(out) - 1} in hash order (a row missing or out of order)')
    return out


def _passes(k, n, held_out):
    return k * held_out >= MIN_GATE * n               # r x held_out >= 40, in integers


def decide(dev_records, n=DEV_CENSUS):
    """C4: keep 1,024 if r x 332 >= 40; else 512 if r' x 332 >= 40 (the one fallback); else stop."""
    recs = ordered(dev_records)
    if (recs[0]['pool'], recs[0]['half']) != (PRIMARY_POOL, 'dev'):
        raise ValueError(f"C4 reads the {PRIMARY_POOL} development census, not {recs[0]['pool']}-{recs[0]['half']}")
    if len(recs) < n:
        raise ValueError(f'C4 needs the first {n} development rows, got {len(recs)}')
    recs, held_out = recs[:n], SPLIT_COUNTS[PRIMARY_POOL][1]
    k = sum(exercised(r, W_RECENT) for r in recs)
    r = k / n
    if _passes(k, n, held_out):
        return dict(decision='keep-1024', w_recent=W_RECENT, r=r, r_prime=None,
                    reason=f'r = {k}/{n}; r x {held_out} = {r * held_out:.2f} >= {MIN_GATE}: keep {W_RECENT}')
    k2 = sum(exercised(x, W_RECENT_FALLBACK) for x in recs)
    r2 = k2 / n
    if _passes(k2, n, held_out):
        return dict(decision='fallback-512', w_recent=W_RECENT_FALLBACK, r=r, r_prime=r2,
                    reason=f'r = {k}/{n} ({r * held_out:.2f} < {MIN_GATE}); r\' = {k2}/{n}; '
                           f'r\' x {held_out} = {r2 * held_out:.2f} >= {MIN_GATE}: fall back to {W_RECENT_FALLBACK}')
    return dict(decision='stop', w_recent=None, r=r, r_prime=r2,
                reason=f'r = {k}/{n}, r\' = {k2}/{n}: r x {held_out} = {r * held_out:.2f} and r\' x {held_out} = '
                       f'{r2 * held_out:.2f} are both < {MIN_GATE}; stop before held-out')


def heldout_stop(records, w_recent):
    """C4.5: generation's stop predicate; true once MIN_GATE rows are exercised."""
    return sum(exercised(r, w_recent) for r in records) >= MIN_GATE


def _gate_prefix(records, w_recent):
    """Section I: the hash-order prefix through the MIN_GATE-th exercised row, or None if there are fewer."""
    recs, k = ordered(records), 0
    for i, r in enumerate(recs):
        k += exercised(r, w_recent)
        if k == MIN_GATE:
            return recs[:i + 1]
    return None


def gate_ids(heldout_records, w_recent):
    """The gate set: the exercised ids in the prefix, in hash order (MIN_GATE of them), or None if the rows run out."""
    pre = _gate_prefix(heldout_records, w_recent)
    return None if pre is None else [r['id'] for r in pre if exercised(r, w_recent)]


def _check_think_end(rec, tokens):
    """Review focus 1, on the tokens: think_end is the first </think>, or there is none."""
    te, tid = rec['think_end'], rec['think_id']
    head = tokens if te is None else tokens[:te]
    if (te is not None and tokens[te] != tid) or (head == tid).any():
        raise AssertionError(f"{rec['id']}: think_end {te} is not the first </think> ({tid}) in the tokens")


def census_row(rec, tokens, w_recent):
    L = rec['n_prompt'] + rec['n_gen']
    if len(tokens) != L:
        raise ValueError(f"{rec['id']}: {len(tokens)} tokens, record says {L}")
    _check_think_end(rec, tokens)
    win = window(rec, w_recent, L)
    start, end = win if win else (None, None)
    return schema.validate_census_row(dict(
        pool=rec['pool'], id=rec['id'], half=rec['half'], rank=rec['rank'], stratum=stratum(rec, w_recent),
        window_start=start, window_end=end, l_bin=l_bin(end) if win else None,
        ngram8_ratio=ngram8_ratio(tokens[start:end]) if win else None,
        exercised_1024=exercised(rec, W_RECENT), exercised_512=exercised(rec, W_RECENT_FALLBACK), tok=rec['tok']))


def build_census(records, tokens_of, dev=None):
    """The census of one pool and half. `tokens_of(rec)` gives the full token ids. A held-out half (or the re-read pool,
    C5) needs `dev`, the primary development census's decision."""
    recs = ordered(records)
    pool, half = recs[0]['pool'], recs[0]['half']
    if half == 'dev':
        d = decide(recs)
        w, gate, keep = d['w_recent'], [], recs
        stratum_w = w or W_RECENT                     # a stop still reports strata, at the primary W_recent
    else:
        if dev is None or dev['decision'] in STOPS or dev['w_recent'] is None:
            raise ValueError(f'{pool}-{half}: no development decision to generate under: {dev}')
        w = stratum_w = dev['w_recent']
        d = dict(decision=dev['decision'], w_recent=w, r=dev['r'], r_prime=dev['r_prime'])
        pre, n_half = _gate_prefix(recs, w), SPLIT_COUNTS[pool][1]
        if pre is not None:
            gate, keep = [r['id'] for r in pre if exercised(r, w)], pre
            d['reason'] = (f'gate set: {MIN_GATE} exercised in the first {len(pre)} rows in hash order; '
                           f'{len(recs) - len(pre)} rows past it discarded from both strata')
        elif len(recs) < n_half:
            raise ValueError(f'{pool}-{half}: {len(recs)} of {n_half} rows generated and fewer than {MIN_GATE} exercised; '
                             'the half has not ended')
        else:
            k = sum(exercised(r, w) for r in recs)
            gate, keep = [], recs
            if pool == PRIMARY_POOL:
                d.update(decision='stop', reason=f'the held-out half ended with {k} < {MIN_GATE} exercised; stop and report')
            else:
                d.update(decision='unread',
                         reason=f'the re-read pool ended with {k} < {MIN_GATE} exercised; counts as not passed')
    rows = [census_row(r, np.asarray(tokens_of(r)), stratum_w) for r in keep]
    return schema.validate_census(dict(rows=rows, gate_ids=gate, **d))


def write_census(cen, out_dir, pool, half):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{pool}-{half}.json'
    path.write_text(json.dumps(cen, indent=1) + '\n', encoding='utf-8')
    return path


def _read_jsonl(path):
    return [schema.validate_gen(json.loads(x)) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


def read_gen(gen_dir, pool, half):
    return _read_jsonl(Path(gen_dir) / f'{pool}-{half}.jsonl')


def _located(gen_dir, recs):
    """Each record's `tok` (relative to its stage folder, the gen dir's parent) as the token file's path."""
    return [dict(r, tok=(Path(gen_dir).parent / r['tok']).as_posix()) for r in recs]


def _open_capped(rec):
    return rec['finish_kind'] == 'length' and not rec['repeat_cycle']


def cont_counts(recs, cont_cap=CONT_CAP):
    """#91: the merged records' continued rows (their token file is a `.c<cont_cap>.npy`); of those, how many hit
    `cont_cap` without a loop and how many looped during the continuation; and the first-pass loop rows left capped at CAP
    (never continued)."""
    cont = [r for r in recs if r['tok'].endswith(f'.c{cont_cap}.npy')]
    first = [r for r in recs if not r['tok'].endswith(f'.c{cont_cap}.npy')]
    return dict(continued=len(cont), at_cont_cap=sum(r['finish_kind'] == 'length' and not r['repeat_cycle'] for r in cont),
                cont_looped=sum(r['repeat_cycle'] for r in cont),
                loops=sum(r['finish_kind'] == 'length' and r['repeat_cycle'] for r in first))


def merged_records(gen_dirs, pool, half, cont_cap=CONT_CAP):
    """#91: the first pass in gen_dirs[0], each continued record (`<pool>-<half>.c<N>.jsonl` in a continuation dir,
    gen_dirs[1:]; never beside the first pass) in place of its first-pass record by id; every `tok` is its token file's
    path. Refuses a continuation file whose N is not `cont_cap`, two continuation files for the half, a continued id the
    first pass lacks or holds as anything but a capped non-loop row, and, once a continuation file exists, a capped non-loop
    row it did not continue. A dir that does not exist holds no continuation (a cont stage with no row)."""
    dirs = [Path(d) for d in gen_dirs]
    first = _located(dirs[0], read_gen(dirs[0], pool, half))
    found = {p.resolve(): p for d in dirs[1:] if d.is_dir() for p in d.glob(f'{pool}-{half}.c*.jsonl')}
    other = sorted(str(p) for p in found.values() if p.name != f'{pool}-{half}.c{cont_cap}.jsonl')
    if other:
        raise ValueError(f'{pool}-{half}: continuation files not at the pinned cap {cont_cap}: {other}')
    if len(found) > 1:
        raise ValueError(f'{pool}-{half}: {len(found)} continuation files, one at most: {sorted(map(str, found.values()))}')
    if not found:
        return first
    path, = found.values()
    recs = _located(path.parent, _read_jsonl(path))
    cont = {r['id']: r for r in recs}
    if len(cont) < len(recs):
        raise ValueError(f'{path}: an id continued twice')
    by_id = {r['id']: r for r in first}
    for qid, c in cont.items():
        o = by_id.get(qid)
        if o is None:
            raise ValueError(f'{path}: {qid} has no first-pass record')
        same = (c['pool'], c['half'], c['rank'], c['n_prompt']) == (o['pool'], o['half'], o['rank'], o['n_prompt'])
        if not (same and _open_capped(o)):
            raise ValueError(f'{path}: {qid} does not continue its first-pass record (a capped non-loop row of the half)')
    left = [r['id'] for r in first if _open_capped(r) and r['id'] not in cont]
    if left:
        raise ValueError(f'{path}: capped non-loop rows not continued: {left[:5]} ({len(left)}); the continuation is unfinished')
    return [cont.get(r['id'], r) for r in first]


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m phase1a.census', description=__doc__.splitlines()[0])
    ap.add_argument('--gen', required=True, help='OUT/gen: <pool>-<half>.jsonl and tok/<pool>-<id>.npy')
    ap.add_argument('--cont', default=None, help="the continuation stage's OUT/gen (#91); absent or missing: none")
    ap.add_argument('--cont-cap', type=int, default=CONT_CAP, help='the merged cap; another N is refused')
    ap.add_argument('--pool', required=True, choices=sorted(set(SPLIT_COUNTS) - {'longbench2'}))   # #108: longctx's
    ap.add_argument('--half', required=True, choices=sorted(schema.HALVES))
    ap.add_argument('--out', required=True, help=f'OUT/census; a held-out census reads {PRIMARY_POOL}-dev.json here')
    a = ap.parse_args(argv)
    gen = Path(a.gen)
    dev = None
    if a.half == 'heldout':
        dev = schema.validate_census(json.loads((Path(a.out) / f'{PRIMARY_POOL}-dev.json').read_text(encoding='utf-8')))
    recs = merged_records([gen] + ([a.cont] if a.cont else []), a.pool, a.half, a.cont_cap)
    for r in recs:
        if (r['pool'], r['half']) != (a.pool, a.half):
            raise ValueError(f"{r['id']}: a {r['pool']}-{r['half']} record in {a.pool}-{a.half}.jsonl")
    n = cont_counts(recs, a.cont_cap)
    print(f"continuation: {n['continued']} rows continued to {a.cont_cap}; {n['at_cont_cap']} still at {a.cont_cap} "
          f"(finish 'length', no loop); {n['cont_looped']} looped during the continuation; "
          f"{n['loops']} first-pass loop rows left at CAP")
    cen = build_census(recs, lambda r: np.load(r['tok']), dev)
    path = write_census(cen, a.out, a.pool, a.half)
    print(f"{path}: {cen['decision']} (w_recent {cen['w_recent']}); {cen['reason']}")
    if cen['decision'] in STOPS:
        print(f"{cen['decision'].upper()}: {cen['reason']}", file=sys.stderr)
        return STOP_EXIT
    return 0


if __name__ == '__main__':
    sys.exit(main())
