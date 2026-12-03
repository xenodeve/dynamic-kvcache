"""Plan G and slice 7: the paired sign tests (G2, G3), G1, the routing table with its precedence and single re-read, and the
report by stratum and L bin. `python -m phase1a.report --replay OUT/replay [--reread OUT/replay-reread]
[--census CENSUS.json] [--reread-census CENSUS.json] [--dev-replay OUT/replay-dev] --out OUT/report`; exits STOP_EXIT
when the gates are not read. `python -m phase1a.report --exploratory-dev --replay OUT/replay-dev --out OUT/dev-read`: the
exploratory development reading alone (#84), read before held-out is bought; exits STOP_EXIT when E3 leads.

One reading is one set of replay summaries (phase1a.schema.validate_replay): the main held-out replay, or the re-read
pool's. Gates read held-out `gate` rows only; capped and development rows are reported, never gated. A reading never
mixes pool, build, harness commit or W_recent, and the re-read is read alone, never pooled with the main reading. The
exploratory development reading is G2's sign test on development gate rows: labelled, never a gate, never in the route.
"""
import argparse
import json
import math
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np

from phase1a.constants import ALPHA, BW_DDR5, L_BINS, MIN_GATE, SIGN_LEAD, STOP_EXIT, T_STEP, g1_miss_budget
from phase1a.data import hash_order
from phase1a.schema import ARMS, validate_census, validate_replay

COMPARATOR = 'E3'
GATED = ('E4', 'E6', 'E7')                           # G2: E4; G3: E6 and E7; each against E3
SELECTORS = ('E6', 'E7')                             # G1 reads the selector's own selection
FAILS = frozenset({'stop', 'not passed'})
UNIFORM = ('pool', 'build', 'card', 'harness_commit', 'w_recent')
SHARED = ('build', 'harness_commit', 'w_recent')     # C5 / slice 7: the re-read runs at the main reading's W_recent and commit
G2_NEXT = 'no Phase 0 PRD follows, and the result goes back to #41'
NOT_PASSED = f'not passed: {G2_NEXT} (plan G2)'
G1_BUDGET = round(g1_miss_budget(), 2)               # plan G: "<= 5.05"
BIN_NAMES = tuple(name for _, _, name in L_BINS)
PCT_METHOD = 'linear'                                # numpy.percentile
EXPLORATORY = 'exploratory, not a gate'
DEV_STOP_NEXT = 'held-out is not bought; the result goes back to #41'
DEV_CONTINUE_NEXT = 'held-out is bought: gen-heldout follows'

# Plan G, "Reading the outcome": each row's Meaning and Next, verbatim.
ROWS = {
    1: ('the premise holds at `M` = 32', 'the Phase 0 PRD (ADR 0002)'),
    2: ('`max` passes where `sum` does not (no direct E6-E7 test)',
        'the Phase 0 PRD names `max` if G1 on E7 passes; else Phase -1B promotion policy (`B = 2M`) with `max`'),
    3: ('selection is the gap',
        "Phase -1B selection arms (#41 Turn 6 §2.4): `P` = 32 if F's `P` diagnostic closes the gap; Axis 2 with the 75/25 "
        'split and **Boundary Halo**, and the Page Map idea, if the missed-page log shows reach'),
    4: ('selection works but misses too often', 'Phase -1B promotion policy (`B = 2M`)'),
    5: ('the premise fails at `M` = 32', 'the design stops as specified (ADR 0002)'),
    6: ('not yet read', 'the re-read (C5); then this table again'),
}

NOTES = (
    'The Gated DeltaNet state enters each window as exact bf16, unlike a fully quantised run in Phase 0.',
    'Two pre-registered fidelity tests (E6 and E7) each use p < 0.05, so G3 has two chances to pass. '
    'This is stated, not corrected for.',
    'Gates read the held-out gate set only. Capped and development rows are reported, never gated.',
    'Every n is a count of distinct questions.',
    'kl_mean: per question, the mean per-token KL(p_E1 || p_arm) over the window. "kl_mean p99" is the p99 across '
    'questions of that mean; "kl_p99 median" is the median across questions of each question\'s per-token p99.',
    f'Medians are numpy.median; p90 and p99 are numpy.percentile, method "{PCT_METHOD}".',
    f'G1 budget = {G1_BUDGET!r}: plan G\'s "<= 5.05", BW * T_budget / (np * L_full * page_bytes) = {g1_miss_budget()!r} '
    f'misses per step per layer rounded to two places, from assumed inputs: {BW_DDR5 / 1e9:g} GB/s DDR5 and a '
    f'{T_STEP * 1e3:g} ms step.',
    'A second inconclusive, or an inconclusive gate whose re-read is unread, is not passed: no Phase 0 PRD follows, and the '
    'result goes back to #41 (plan G2).',
    "Gates are read even when a question's invariants are false: slice 5's fail-closed stop guards them upstream; "
    'such questions are listed per reading.',
)


def _pct(x, q):
    return float(np.percentile(np.asarray(x, dtype=np.float64), q, method=PCT_METHOD))


def _median(x):
    return float(np.median(np.asarray(x, dtype=np.float64)))


def sign_test(arm_kl, comparator_kl):
    """Paired per question, ties dropped; one-sided exact binomial p = P(X >= wins | n_eff, 1/2)."""
    a, c = list(arm_kl), list(comparator_kl)
    if len(a) != len(c):
        raise ValueError(f'sign test: {len(a)} arm values against {len(c)} comparator values')
    if not all(math.isfinite(x) for x in a + c):
        raise ValueError('sign test: a non-finite KL')
    wins = sum(x < y for x, y in zip(a, c, strict=True))
    losses = sum(x > y for x, y in zip(a, c, strict=True))
    n = wins + losses
    p = sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n
    if losses > wins:
        outcome = 'stop'
    elif wins - losses >= SIGN_LEAD and p < ALPHA:
        outcome = 'pass'
    else:
        outcome = 'inconclusive'
    return dict(wins=wins, losses=losses, ties=len(a) - n, n_eff=n, p=p, outcome=outcome)


def g1(misses):
    """G1: the median across the gate set of per-question mean misses per step per layer <= the plan's budget."""
    med, budget = _median(misses), G1_BUDGET
    return dict(median=med, p90=_pct(misses, 90), budget=budget, outcome='pass' if med <= budget else 'fail')


def _meta(rows):
    """Validate one reading's rows and refuse anything that would pool."""
    if not rows:
        raise ValueError('no replay summaries')
    for r in rows:
        validate_replay(r)
    meta = {}
    for k in UNIFORM:
        vals = {r[k] for r in rows}
        if len(vals) != 1:
            raise ValueError(f'one reading mixes {k}: {sorted(map(str, vals))} (never pooled, research.md §7)')
        meta[k] = vals.pop()
    keys = [(r['pool'], r['id']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f'duplicate questions: {sorted(k for k, c in Counter(keys).items() if c > 1)}')
    bad = sorted({r['l_bin'] for r in rows} - set(BIN_NAMES))
    if bad:
        raise ValueError(f'unknown l_bin {bad}')
    for half in sorted({r['half'] for r in rows}):
        # rank is the hash-order position within the half (plan A): distinct, and increasing in hash order
        by_id = {r['id']: r['rank'] for r in rows if r['half'] == half}
        ranks = [by_id[q] for q in hash_order(by_id)]
        if any(a >= b for a, b in pairwise(ranks)):
            raise ValueError(f'{half}: ranks are not distinct and increasing in hash order')
    meta['invariants_false'] = sorted(r['id'] for r in rows if any(v is False for v in r['invariants'].values()))
    return meta


def _check_census(gate, census, pool):
    """The held-out gate rows read are exactly the census gate set, id and rank."""
    validate_census(census)
    ids = set(census['gate_ids'])
    named_rows = [c for c in census['rows'] if c['id'] in ids]
    named = {(c['id'], c['rank']) for c in named_rows}
    if len(named) != len(ids) or any(c['pool'] != pool or c['half'] != 'heldout' for c in named_rows):
        raise ValueError(f'census gate set is not {len(ids)} held-out {pool} rows')
    read = {(r['id'], r['rank']) for r in gate}
    if read != named:
        raise ValueError(f'gate rows differ from the census gate set: replay only {sorted(read - named)}, '
                         f'census only {sorted(named - read)}')


def read_gates(rows, census=None):
    """One reading: G2 / G3 sign tests and G1 on each selector, over the held-out gate rows; unread below MIN_GATE.
    With the census, the gate rows must be exactly its gate set."""
    meta = _meta(rows)
    gate = [r for r in rows if r['stratum'] == 'gate' and r['half'] == 'heldout']
    if census is not None:
        _check_census(gate, census, meta['pool'])
    out = dict(meta=meta, n=len(gate), read=len(gate) >= MIN_GATE, outcomes=None, sign=None, g1=None, g1_detail=None)
    if not out['read']:
        return out
    comp = [r['kl_mean'][COMPARATOR] for r in gate]
    sign = {a: sign_test([r['kl_mean'][a] for r in gate], comp) for a in GATED}
    detail = {s: g1([r['misses_mean'][s] for r in gate]) for s in SELECTORS}
    out.update(outcomes={a: v['outcome'] for a, v in sign.items()}, sign=sign,
               g1={s: v['outcome'] for s, v in detail.items()}, g1_detail=detail)
    return out


def _table(o, g1_outcomes):
    """Plan G's table on one reading's outcomes: E4 first, then E6; E7 only when E6 fails."""
    if o['E4'] in FAILS:
        return 5, None
    if o['E4'] == 'inconclusive' or o['E6'] == 'inconclusive':
        return 6, None
    if o['E6'] == 'pass':
        return (1 if g1_outcomes['E6'] == 'pass' else 4), 'E6'
    if o['E7'] == 'pass':
        return 2, 'E7'
    if o['E7'] == 'inconclusive':
        return 6, None
    return 3, None


def _read_by_table(o):
    """The gates _table reads: E4; E6 when E4 passes; E7 when E6 then fails."""
    if o['E4'] != 'pass':
        return ('E4',)
    return ('E4', 'E6') if o['E6'] not in FAILS else ('E4', 'E6', 'E7')


def _row(row, carrier, g1_outcomes, reading, outcomes, note):
    meaning, nxt = ROWS[row] if row else (None, None)
    # Plan G2: "A second inconclusive counts as **not passed**: no Phase 0 PRD follows, and the result goes back to #41."
    # So a gate the route reads that ends not passed replaces the row's Next (row 2's Phase 0 PRD included).
    if row and any(outcomes[a] == 'not passed' for a in _read_by_table(outcomes)):
        nxt = G2_NEXT
    return dict(row=row, meaning=meaning, next=nxt, carrier=carrier, g1=g1_outcomes[carrier] if carrier else None,
                reading=reading, outcomes=outcomes, note=note)


def route(main, reread=None):
    """The routing row. The re-read is read alone and its inconclusive is not passed. An unread re-read turns only the
    main reading's inconclusive gates into not passed, keeping its conclusive outcomes and G1. There is no third reading."""
    if not main['read']:
        note = f'gates not read: {main["n"]} held-out gate questions, fewer than {MIN_GATE}'
        return _row(None, None, None, 'main', None, note + ('; re-read supplied but not read' if reread is not None else ''))
    row, carrier = _table(main['outcomes'], main['g1'])
    if row != 6:
        note = 're-read supplied but not read: the main reading is conclusive' if reread is not None else ''
        return _row(row, carrier, main['g1'], 'main', main['outcomes'], note)
    if reread is None:
        return _row(6, None, main['g1'], 'main', main['outcomes'], 're-read pending (C5)')
    if not reread['read']:
        o = _not_passed(main['outcomes'])
        row, carrier = _table(o, main['g1'])
        return _row(row, carrier, main['g1'], 'main, re-read unread', o,
                    f'unread re-read: {reread["n"]} held-out gate questions, fewer than {MIN_GATE}; '
                    f"the main reading's inconclusive gates are {NOT_PASSED}")
    o = _not_passed(reread['outcomes'])
    row, carrier = _table(o, reread['g1'])
    note = 'the re-read, read alone' + (f'; a second inconclusive is {NOT_PASSED}' if 'not passed' in o.values() else '')
    return _row(row, carrier, reread['g1'], 'reread', o, note)


def _not_passed(outcomes):
    return {a: 'not passed' if v == 'inconclusive' else v for a, v in outcomes.items()}


def _cell(rs, half, stratum, l_bin):
    kl, klp, mi = ({a: [r[f][a] for r in rs] for a in arms}
                   for f, arms in (('kl_mean', ARMS), ('kl_p99', ARMS), ('misses_mean', SELECTORS)))
    return dict(pool=rs[0]['pool'], half=half, stratum=stratum, l_bin=l_bin, n=len(rs), build=rs[0]['build'],
                kl_mean_median={a: _median(v) for a, v in kl.items()}, kl_mean_p99={a: _pct(v, 99) for a, v in kl.items()},
                kl_p99_median={a: _median(v) for a, v in klp.items()},
                misses_median={a: _median(v) for a, v in mi.items()}, misses_p90={a: _pct(v, 90) for a, v in mi.items()})


def cells(rows):
    """Every result by half, stratum and L bin ('all' = the stratum over every bin); n is distinct questions."""
    out = []
    for half, stratum in sorted({(r['half'], r['stratum']) for r in rows}):
        sub = [r for r in rows if (r['half'], r['stratum']) == (half, stratum)]
        out.append(_cell(sub, half, stratum, 'all'))
        for b in BIN_NAMES:
            rs = [r for r in sub if r['l_bin'] == b]
            if rs:
                out.append(_cell(rs, half, stratum, b))
    return out


def unread_reading(census):
    """C5: a re-read pool whose half ended below MIN_GATE exercised has no replay; its census stands in for the rows."""
    validate_census(census)
    if census['decision'] != 'unread':
        raise ValueError(f"a re-read census without replay rows must be 'unread', not {census['decision']!r}")
    pool = {r['pool'] for r in census['rows']}
    n = sum(r['stratum'] == 'gate' for r in census['rows'])
    return dict(meta=dict(pool=pool.pop() if len(pool) == 1 else None, build=None, card=None, harness_commit=None,
                          w_recent=census['w_recent'], invariants_false=[], unread=census['reason']),
                n=n, read=False, outcomes=None, sign=None, g1=None, g1_detail=None)


def exploratory_dev(rows):
    """#84: G2's sign test on the exercised development questions (half 'dev', stratum 'gate'), read before held-out is
    bought; exploratory, not a gate. Forward: E4 against E3, as G2 reads it. Mirrored: E3 against E4. The reading stops
    only when the mirrored test passes (E3 lower on SIGN_LEAD more questions than E4, one-sided p < ALPHA); E4 leading,
    or no lead either way, continues. No development gate row: nothing to read, and the run continues (a note says so)."""
    dev = [r for r in rows if r['half'] == 'dev' and r['stratum'] == 'gate']
    out = dict(label=EXPLORATORY, n=len(dev), meta=_meta(rows) if rows else None, forward=None, mirrored=None,
               outcome='continue', next=DEV_CONTINUE_NEXT, note='no exercised development question: nothing to read')
    if not dev:
        return out
    e3, e4 = [r['kl_mean'][COMPARATOR] for r in dev], [r['kl_mean']['E4'] for r in dev]
    fwd, mir = sign_test(e4, e3), sign_test(e3, e4)
    lead = f'mirrored sign test E3 vs E4: {mir["wins"]} vs {mir["losses"]}, p = {_f(mir["p"])}, n = {len(dev)}'
    if mir['outcome'] == 'pass':
        out.update(outcome='stop', next=DEV_STOP_NEXT, note=f'E3 leads E4 on the development gate questions ({lead})')
    else:
        out.update(note=f'E3 does not lead E4 under the mirrored rule ({lead})')
    out.update(forward=fwd, mirrored=mir)
    return out


def build_report(main_rows, reread_rows=None, census=None, reread_census=None, dev_rows=None):
    """The re-read's reading and cells are reported only when the route reads it. An unread re-read census with no rows
    stands in for the re-read (counted as not passed by `route`), and no shared-row check applies to it. `dev_rows` (the
    development replay) adds the exploratory reading beside the gates; it changes no gate and not the route."""
    main = read_gates(main_rows, census)
    if reread_rows is None and reread_census is not None:
        rr = unread_reading(reread_census)
    else:
        rr = read_gates(reread_rows, reread_census) if reread_rows is not None else None
    if rr is not None and not rr['meta'].get('unread'):
        m, r = main['meta'], rr['meta']
        if r['pool'] == m['pool']:
            raise ValueError(f'the re-read pool is the main pool ({m["pool"]}): never pooled')
        bad = [k for k in SHARED if r[k] != m[k]]
        if bad:
            raise ValueError(f're-read differs from the main reading in {bad} (C5, slice 7)')
    rt = route(main, rr)
    if rt['reading'] == 'main':
        rr, reread_rows = None, None
    rep = dict(main=main, reread=rr, route=rt,
               cells=cells(main_rows) + (cells(reread_rows) if reread_rows is not None else []), notes=list(NOTES))
    if dev_rows is not None:
        rep['exploratory_dev'] = exploratory_dev(dev_rows)
    return rep


def _f(x):
    return f'{x:.4g}'


def _reading_md(name, r):
    m = r['meta']
    if m.get('unread'):
        return [f'## {name}: {m["pool"]}', '', f'Unread: {m["unread"]} ({r["n"]} exercised; no replay).', '']
    lines = [f'## {name}: {m["pool"]}', '',
             f'Build **{m["build"]}** · harness `{m["harness_commit"]}` · W_recent {m["w_recent"]} · '
             f'held-out gate set n = {r["n"]} distinct questions', '']
    if m['invariants_false']:
        lines += [f'Invariants false on {len(m["invariants_false"])} questions: {", ".join(m["invariants_false"])}', '']
    if not r['read']:
        return lines + [f'Gates not read: fewer than {MIN_GATE} held-out gate questions.', '']
    lines += ['| Gate | Arm vs E3 | wins | losses | ties | n_eff | p | outcome |', '|---|---|---|---|---|---|---|---|']
    for a, s in r['sign'].items():
        lines.append(f'| {"G2" if a == "E4" else "G3"} | {a} | {s["wins"]} | {s["losses"]} | {s["ties"]} | {s["n_eff"]} | '
                     f'{_f(s["p"])} | {s["outcome"]} |')
    lines += ['', '| G1 selector | median misses | p90 | budget | outcome |', '|---|---|---|---|---|']
    for s, g in r['g1_detail'].items():
        lines.append(f'| {s} | {_f(g["median"])} | {_f(g["p90"])} | {g["budget"]!r} | {g["outcome"]} |')
    return lines + ['']


def exploratory_md(x, level='##'):
    lines = [f'{level} Development reading ({x["label"]})', '',
             f'Read on the exercised development questions before held-out is bought (#84). It changes no gate and not '
             f'the route. n = {x["n"]} distinct questions.', '']
    if x['meta']:
        m = x['meta']
        lines += [f'Build **{m["build"]}** · harness `{m["harness_commit"]}` · W_recent {m["w_recent"]}', '']
    if x['forward'] is not None:
        lines += ['| Reading | Arm vs comparator | wins | losses | ties | n_eff | p | sign-test outcome |',
                  '|---|---|---|---|---|---|---|---|']
        for name, arms, s in (("forward (G2's direction)", 'E4 vs E3', x['forward']), ('mirrored', 'E3 vs E4', x['mirrored'])):
            lines.append(f'| {name} | {arms} | {s["wins"]} | {s["losses"]} | {s["ties"]} | {s["n_eff"]} | {_f(s["p"])} | '
                         f'{s["outcome"]} |')
        lines += ['', f'The reading stops only when the mirrored row passes: E3 lower on at least {SIGN_LEAD} more questions '
                      f'than E4, one-sided p < {ALPHA}. The forward row names what G2\'s rule would say; it decides nothing '
                      'here.', '']
    return lines + [f'**Outcome: {x["outcome"]}.** {x["note"]}. Next: {x["next"]}.', '']


def to_markdown(rep):
    rt = rep['route']
    lines = ['# Phase -1A report', '']
    lines += _reading_md('Main reading', rep['main'])
    if rep['reread'] is not None:
        lines += _reading_md('Re-read (read alone)', rep['reread'])
    lines += ['## Route', '']
    if rt['row'] is None:
        lines += [rt['note'], '']
    else:
        lines += [f'Row {rt["row"]} on the {rt["reading"]} reading. Outcomes: '
                  + ', '.join(f'{a} {v}' for a, v in rt['outcomes'].items())
                  + (f'. Route carried by {rt["carrier"]}, G1 {rt["g1"]}.' if rt['carrier'] else '.'), '',
                  f'- **Meaning:** {rt["meaning"]}', f'- **Next:** {rt["next"]}', '']
        if rt['note']:
            lines += [rt['note'], '']
    if rep.get('exploratory_dev') is not None:
        lines += exploratory_md(rep['exploratory_dev'])
    lines += ['## Results by stratum and L bin', '']
    head = '| pool | half | stratum | L bin | n | build |'
    for title, key, arms in (('kl_mean median', 'kl_mean_median', ARMS), ('kl_mean p99', 'kl_mean_p99', ARMS),
                             ('kl_p99 median', 'kl_p99_median', ARMS), ('misses median', 'misses_median', SELECTORS),
                             ('misses p90', 'misses_p90', SELECTORS)):
        lines += [f'### {title}', '', head + ''.join(f' {a} |' for a in arms), '|---' * (6 + len(arms)) + '|']
        for c in rep['cells']:
            lines.append(f'| {c["pool"]} | {c["half"]} | {c["stratum"]} | {c["l_bin"]} | {c["n"]} | {c["build"]} |'
                         + ''.join(f' {_f(c[key][a])} |' for a in arms))
        lines.append('')
    lines += ['## Notes', ''] + [f'- {n}' for n in rep['notes']] + ['']
    return '\n'.join(lines)


def load(path):
    """The replay directory: one <pool>-<id>.json summary per question."""
    p = Path(path)
    rows = []
    for f in sorted(p.glob('*.json')):
        r = validate_replay(json.loads(f.read_text(encoding='utf-8')))
        if f.stem != f'{r["pool"]}-{r["id"]}':
            raise ValueError(f'{f.name} holds {r["pool"]}-{r["id"]}')
        rows.append(r)
    if not rows:
        raise ValueError(f'{p}: no replay summaries (<pool>-<id>.json)')
    return rows


def _census(path):
    return json.loads(Path(path).read_text(encoding='utf-8')) if path else None


def _exploratory_cli(rows, out):
    x = exploratory_dev(rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'exploratory.json').write_text(json.dumps(x, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (out / 'exploratory.md').write_text('\n'.join(exploratory_md(x, '#')), encoding='utf-8')
    if x['outcome'] == 'stop':                       # a deliberate stop (#84): held-out is never generated
        reason = f'dev-read: {x["note"]}; {x["next"]}'
        (out / 'STOP').write_text(reason + '\n', encoding='utf-8')
        print(f'STOP: {reason}', file=sys.stderr)
        raise SystemExit(STOP_EXIT)
    print(f'dev-read: {x["note"]}; {x["next"]}')
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m phase1a.report', description='Phase -1A gates, route and report (plan G).')
    ap.add_argument('--replay', required=True, help='the main replay summaries; with --exploratory-dev, the development replay')
    ap.add_argument('--exploratory-dev', action='store_true',
                    help='#84: only the exploratory development reading (exploratory.json, .md); STOP_EXIT when E3 leads')
    ap.add_argument('--dev-replay', help='the development replay: the report carries its exploratory reading (not a gate)')
    ap.add_argument('--reread', help="the re-read pool's replay summaries (read alone)")
    ap.add_argument('--census', help='the held-out census whose gate set the main gate rows must be')
    ap.add_argument('--reread-census', help="the re-read pool's held-out census; alone, when it decided 'unread'")
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.exploratory_dev:
        if a.reread or a.census or a.reread_census or a.dev_replay:
            ap.error('--exploratory-dev reads the development replay alone')
        return _exploratory_cli(load(a.replay), out)
    rep = build_report(load(a.replay), load(a.reread) if a.reread else None, _census(a.census), _census(a.reread_census),
                       load(a.dev_replay) if a.dev_replay else None)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'report.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (out / 'report.md').write_text(to_markdown(rep), encoding='utf-8')
    if rep['route']['row'] is None:                  # a plan stop (C4: below MIN_GATE), reason written above; not a crash
        print(rep['route']['note'], file=sys.stderr)
        raise SystemExit(STOP_EXIT)
    return rep


if __name__ == '__main__':
    main()
