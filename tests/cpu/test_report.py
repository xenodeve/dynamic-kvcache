"""Plan G and slice 7: the sign test, G1, the routing table with its precedence and the single re-read, and the report."""
import itertools
import json
import math
from pathlib import Path

import pytest

from phase1a import report
from phase1a.constants import MIN_GATE, STOP_EXIT, g1_miss_budget
from phase1a.data import hash_order
from phase1a.schema import ARMS, validate_census

PLAN = Path(__file__).resolve().parents[2] / 'docs/superpowers/plans/2026-12-03-phase-1a-trace-replay.md'
BUILD = '4B bf16 · HF transformers · 5060 Ti'
RANK = {q: r for r, q in enumerate(hash_order([str(i) for i in range(1000)]))}   # one hash order for every fixture id


def rep(i, *, kl=None, misses=(3.0, 3.0), stratum='gate', half='heldout', pool='olympiadbench', l_bin='16-20K',
        build=BUILD, commit='abc123', w_recent=1024, rank=None):
    kl = dict.fromkeys(ARMS, 1.0) | (kl or {})
    return dict(pool=pool, id=str(i), half=half, rank=RANK[str(i)] if rank is None else rank, stratum=stratum,
                window_start=16388, window_end=16900, l_bin=l_bin,
                w_recent=w_recent, kl_mean=kl, kl_p99=dict.fromkeys(ARMS, 2.0), misses_mean={'E6': misses[0], 'E7': misses[1]},
                harness_commit=commit, build=build, card='5060 Ti', invariants={'partition': True})


def gate_rows(n=MIN_GATE, lower=None, misses=(3.0, 3.0), **kw):
    """n gate rows; arm a is below E3 (kl 1.0) on the first lower[a] rows and above it on the rest."""
    lower = dict(E4=n, E6=n, E7=n) | (lower or {})
    return [rep(i, kl={a: 0.5 if i < lower[a] else 1.5 for a in ('E4', 'E6', 'E7')}, misses=misses, **kw) for i in range(n)]


# --- sign test ---------------------------------------------------------------------------------------------------------

def test_sign_test_26_of_40_passes_at_p_0_0403():
    s = report.sign_test([0.0] * 26 + [2.0] * 14, [1.0] * 40)
    assert (s['wins'], s['losses'], s['ties'], s['n_eff']) == (26, 14, 0, 40)
    assert s['p'] == pytest.approx(sum(math.comb(40, k) for k in range(26, 41)) / 2 ** 40)
    assert s['p'] == pytest.approx(0.0403, abs=1e-4)
    assert s['outcome'] == 'pass'


def test_sign_test_25_of_15_is_inconclusive():
    s = report.sign_test([0.0] * 25 + [2.0] * 15, [1.0] * 40)
    assert s['p'] == pytest.approx(0.0769, abs=1e-4) and s['outcome'] == 'inconclusive'


def test_sign_test_drops_ties_and_p_is_unchanged():
    s = report.sign_test([0.0] * 26 + [2.0] * 14 + [1.0] * 5, [1.0] * 45)
    assert (s['wins'], s['losses'], s['ties'], s['n_eff']) == (26, 14, 5, 40)
    assert s['p'] == pytest.approx(report.sign_test([0.0] * 26 + [2.0] * 14, [1.0] * 40)['p'])
    assert s['outcome'] == 'pass'


@pytest.mark.parametrize('w, loss, t, outcome', [
    (14, 26, 0, 'stop'),            # the comparator leads
    (20, 21, 0, 'stop'),            # by one question is still more
    (20, 20, 0, 'inconclusive'),
    (0, 0, 40, 'inconclusive'),     # n_eff 0: p = 1
    (3, 0, 0, 'inconclusive'),      # lead 3 but p = 0.125
    (6, 0, 0, 'pass'),              # p = 0.0156, lead 6
])
def test_sign_test_outcomes(w, loss, t, outcome):
    s = report.sign_test([0.0] * w + [2.0] * loss + [1.0] * t, [1.0] * (w + loss + t))
    assert s['outcome'] == outcome
    if w + loss == 0:
        assert s['p'] == 1.0


def test_sign_test_needs_the_lead_of_two_as_well_as_p():
    # lead < SIGN_LEAD never passes: with lead 1 the exact p is at least 0.5 ** 1
    s = report.sign_test([0.0], [1.0])
    assert s['outcome'] == 'inconclusive' and s['p'] == 0.5


@pytest.mark.parametrize('a, b', [([0.1, math.nan], [1.0, 1.0]), ([0.1, math.inf], [1.0, 1.0]), ([0.1], [1.0, 1.0])])
def test_sign_test_rejects_non_finite_and_unpaired(a, b):
    with pytest.raises(ValueError):
        report.sign_test(a, b)


# --- G1 ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('med, outcome', [
    (5.05, 'pass'), (math.nextafter(5.05, 9.0), 'fail'), (g1_miss_budget(), 'fail'), (5.06, 'fail'),
])
def test_g1_edge_is_the_plan_budget_of_5_05(med, outcome):
    # plan G: "the median across the gate set <= 5.05", the formula (5.054...) rounded to two places
    g = report.g1([med - 1.0, med, med + 1.0])
    assert g['median'] == med and g['outcome'] == outcome and g['budget'] == round(g1_miss_budget(), 2) == 5.05


def test_g1_reports_the_p90():
    g = report.g1([float(x) for x in range(11)])
    assert g['p90'] == pytest.approx(9.0) and g['median'] == 5.0


# --- one reading -------------------------------------------------------------------------------------------------------

def test_reading_gates_only_held_out_gate_rows_and_needs_min_gate():
    extra = [rep(100 + i, stratum='capped', l_bin='>32K') for i in range(5)]
    extra += [rep(200 + i, half='dev') for i in range(5)]
    r = report.read_gates(gate_rows(MIN_GATE - 1) + extra)
    assert r['n'] == MIN_GATE - 1 and r['read'] is False and r['outcomes'] is None
    r = report.read_gates(gate_rows(MIN_GATE) + extra)
    assert r['n'] == MIN_GATE and r['read'] is True


def test_reading_tests_e4_e6_e7_against_e3_and_g1_on_each_selector():
    rows = gate_rows(lower=dict(E4=26, E6=14, E7=25), misses=(4.0, 6.0))
    r = report.read_gates(rows)
    assert r['outcomes'] == {'E4': 'pass', 'E6': 'stop', 'E7': 'inconclusive'}
    assert r['sign']['E4']['p'] == pytest.approx(0.0403, abs=1e-4)
    assert r['g1'] == {'E6': 'pass', 'E7': 'fail'}
    assert r['g1_detail']['E7']['median'] == 6.0


# --- routing table -----------------------------------------------------------------------------------------------------

def reading(e4='pass', e6='pass', e7='pass', g1_e6='pass', g1_e7='pass', read=True):
    return dict(read=read, n=MIN_GATE if read else 0, outcomes=dict(E4=e4, E6=e6, E7=e7) if read else None,
                g1=dict(E6=g1_e6, E7=g1_e7) if read else None)


ROW_CASES = [
    # (E4, E6, E7, G1 on E6, G1 on E7) -> row, carrier
    (('pass', 'pass', 'pass', 'pass', 'pass'), 1, 'E6'),
    (('pass', 'pass', 'stop', 'pass', 'fail'), 1, 'E6'),                # E6 passes: E6 carries whatever E7 shows
    (('pass', 'pass', 'inconclusive', 'pass', 'pass'), 1, 'E6'),
    (('pass', 'stop', 'pass', 'fail', 'pass'), 2, 'E7'),                # G1 read on E7
    (('pass', 'stop', 'pass', 'pass', 'fail'), 2, 'E7'),
    (('pass', 'stop', 'stop', 'pass', 'pass'), 3, None),
    (('pass', 'pass', 'pass', 'fail', 'pass'), 4, 'E6'),                # G1 on E6 fails although E7's would pass
    (('pass', 'pass', 'stop', 'fail', 'fail'), 4, 'E6'),
    (('stop', 'pass', 'pass', 'pass', 'pass'), 5, None),
    (('stop', 'inconclusive', 'inconclusive', 'pass', 'pass'), 5, None),  # E4 fails before anything is inconclusive
    (('inconclusive', 'pass', 'pass', 'pass', 'pass'), 6, None),
    (('pass', 'inconclusive', 'pass', 'pass', 'pass'), 6, None),        # E6 inconclusive goes to the re-read even if E7 passes
    (('pass', 'inconclusive', 'stop', 'pass', 'pass'), 6, None),
    (('pass', 'stop', 'inconclusive', 'pass', 'pass'), 6, None),        # E6 fails and E7 is inconclusive
]


@pytest.mark.parametrize('o, row, carrier', ROW_CASES)
def test_every_routing_row_on_the_main_reading(o, row, carrier):
    r = report.route(reading(*o))
    assert (r['row'], r['carrier'], r['reading']) == (row, carrier, 'main')
    assert r['meaning'] == report.ROWS[row][0] and r['next'] == report.ROWS[row][1]
    if carrier:
        assert r['g1'] == reading(*o)['g1'][carrier]


def test_row_2_names_g1_on_e7_and_runs_no_e6_e7_test():
    r = report.route(reading('pass', 'stop', 'pass', 'pass', 'fail'))
    assert r['row'] == 2 and r['g1'] == 'fail' and 'promotion policy' in r['next'] and 'names `max`' in r['next']


def test_meaning_and_next_are_quoted_verbatim_from_the_plan():
    plan = PLAN.read_text(encoding='utf-8')
    assert sorted(report.ROWS) == [1, 2, 3, 4, 5, 6]
    for meaning, nxt in report.ROWS.values():
        assert f'| {meaning} | {nxt} |' in plan


def test_main_below_min_gate_is_not_read_and_has_no_row():
    r = report.route(reading(read=False))
    assert r['row'] is None and r['meaning'] is None and r['next'] is None
    assert str(MIN_GATE) in r['note']


def test_inconclusive_main_without_a_re_read_is_row_6():
    r = report.route(reading('pass', 'inconclusive', 'pass'))
    assert r['row'] == 6 and r['reading'] == 'main'


@pytest.mark.parametrize('rr, row, carrier', [
    (('pass', 'pass', 'pass', 'pass', 'pass'), 1, 'E6'),
    (('pass', 'inconclusive', 'pass', 'pass', 'pass'), 2, 'E7'),         # second inconclusive on E6 = not passed, E7 read
    (('pass', 'inconclusive', 'inconclusive', 'pass', 'pass'), 3, None),
    (('inconclusive', 'pass', 'pass', 'pass', 'pass'), 5, None),         # second inconclusive on E4 = not passed
    (('pass', 'stop', 'stop', 'pass', 'pass'), 3, None),
    (('pass', 'pass', 'pass', 'fail', 'pass'), 4, 'E6'),
])
def test_the_re_read_is_read_alone_and_a_second_inconclusive_is_not_passed(rr, row, carrier):
    r = report.route(reading('pass', 'inconclusive', 'pass', 'fail', 'fail'), reading(*rr))
    assert (r['row'], r['carrier'], r['reading']) == (row, carrier, 'reread')
    assert all(v != 'inconclusive' for v in r['outcomes'].values())


@pytest.mark.parametrize('main, row, carrier, outcomes', [
    (('pass', 'inconclusive', 'pass', 'fail', 'pass'), 2, 'E7', ('pass', 'not passed', 'pass')),
    (('pass', 'stop', 'inconclusive', 'pass', 'pass'), 3, None, ('pass', 'stop', 'not passed')),
    (('pass', 'inconclusive', 'stop', 'pass', 'pass'), 3, None, ('pass', 'not passed', 'stop')),
    (('inconclusive', 'pass', 'pass', 'pass', 'pass'), 5, None, ('not passed', 'pass', 'pass')),
])
def test_an_unread_re_read_turns_only_the_main_inconclusive_gates_into_not_passed(main, row, carrier, outcomes):
    # plan G: "not passed (a second inconclusive, or an unread re-read)"; only an inconclusive gate is re-read
    r = report.route(reading(*main), reading(read=False))
    assert (r['row'], r['carrier'], r['reading']) == (row, carrier, 'main, re-read unread')
    assert r['outcomes'] == dict(zip(('E4', 'E6', 'E7'), outcomes, strict=True))
    if carrier:
        assert r['g1'] == reading(*main)['g1'][carrier]                 # the main reading's G1
    assert 'unread' in r['note'] and 'no Phase 0 PRD follows, and the result goes back to #41' in r['note']


G2_NEXT = 'no Phase 0 PRD follows, and the result goes back to #41'


@pytest.mark.parametrize('main, rr, row, overridden', [
    # unread re-read: a gate the route reads ends not passed -> G2's Next, the row's Meaning kept
    (('pass', 'inconclusive', 'pass', 'pass', 'pass'), None, 2, True),     # E6 not passed, E7 carries: no Phase 0 PRD
    (('pass', 'stop', 'inconclusive', 'pass', 'pass'), None, 3, True),
    (('inconclusive', 'pass', 'pass', 'pass', 'pass'), None, 5, True),
    # read re-read
    (('pass', 'inconclusive', 'pass', 'pass', 'pass'), ('pass', 'inconclusive', 'pass', 'pass', 'pass'), 2, True),
    (('pass', 'inconclusive', 'pass', 'pass', 'pass'), ('inconclusive', 'pass', 'pass', 'pass', 'pass'), 5, True),
    (('pass', 'inconclusive', 'pass', 'pass', 'pass'), ('pass', 'pass', 'inconclusive', 'pass', 'pass'), 1, False),  # E7 unread
    (('pass', 'inconclusive', 'pass', 'pass', 'pass'), ('pass', 'stop', 'stop', 'pass', 'pass'), 3, False),
])
def test_a_not_passed_gate_the_route_reads_overrides_next_with_g2(main, rr, row, overridden):
    r = report.route(reading(*main), reading(*rr) if rr else reading(read=False))
    assert r['row'] == row and r['meaning'] == report.ROWS[row][0]
    assert r['next'] == (G2_NEXT if overridden else report.ROWS[row][1])
    assert G2_NEXT in PLAN.read_text(encoding='utf-8')


def test_a_second_inconclusive_carries_the_g2_consequence():
    r = report.route(reading('pass', 'inconclusive', 'pass'), reading('pass', 'inconclusive', 'stop'))
    assert r['row'] == 3 and 'no Phase 0 PRD follows, and the result goes back to #41' in r['note']
    assert any('no Phase 0 PRD follows, and the result goes back to #41' in n for n in report.NOTES)


def test_an_unread_re_read_is_reported_beside_the_main_reading():
    out = report.build_report(gate_rows(lower=dict(E6=25)), gate_rows(MIN_GATE - 1, pool='aime'))
    assert out['route']['reading'] == 'main, re-read unread' and out['reread']['n'] == MIN_GATE - 1


def test_the_re_read_never_routes_to_a_third_reading():
    outs = ('pass', 'stop', 'inconclusive')
    for o in itertools.product(outs, outs, outs, ('pass', 'fail'), ('pass', 'fail')):
        assert report.route(reading('inconclusive'), reading(*o))['row'] != 6


def test_a_re_read_is_not_read_when_the_main_reading_is_conclusive():
    r = report.route(reading(), reading('stop'))
    assert r['row'] == 1 and r['reading'] == 'main' and 're-read' in r['note']


# --- the report --------------------------------------------------------------------------------------------------------

def test_report_cells_by_half_stratum_and_l_bin_count_distinct_questions():
    rows = gate_rows() + [rep(100 + i, stratum='capped', l_bin='>32K') for i in range(3)]
    rows += [rep(200 + i, half='dev', l_bin='20-24K') for i in range(2)]
    out = report.build_report(rows)
    cells = {(c['half'], c['stratum'], c['l_bin']): c for c in out['cells']}
    assert cells[('heldout', 'gate', '16-20K')]['n'] == MIN_GATE
    assert cells[('heldout', 'gate', 'all')]['n'] == MIN_GATE
    assert cells[('heldout', 'capped', '>32K')]['n'] == 3
    assert cells[('dev', 'gate', '20-24K')]['n'] == 2
    c = cells[('heldout', 'gate', 'all')]
    assert c['build'] == BUILD and set(c['kl_mean_median']) == set(ARMS) and set(c['kl_mean_p99']) == set(ARMS)
    assert c['kl_p99_median']['E4'] == 2.0 and c['misses_p90']['E6'] == 3.0
    assert out['main']['n'] == MIN_GATE and out['route']['row'] == 1


@pytest.mark.parametrize('bad', [dict(build='4B bf16 · HF transformers · L4'), dict(commit='def456'), dict(w_recent=512),
                                 dict(pool='aime')])
def test_report_refuses_to_pool_builds_commits_w_recent_or_pools(bad):
    rows = gate_rows()
    rows[-1] = rep(MIN_GATE - 1, **bad)
    with pytest.raises(ValueError):
        report.build_report(rows)


def test_report_refuses_a_duplicate_question():
    rows = gate_rows()
    with pytest.raises(ValueError):
        report.build_report(rows + [rows[0]])


def test_report_validates_every_row():
    rows = gate_rows()
    del rows[3]['card']
    with pytest.raises(ValueError):
        report.build_report(rows)


@pytest.mark.parametrize('main_rows', [gate_rows(), gate_rows(MIN_GATE - 1)])    # conclusive main; main not read
def test_a_re_read_that_is_not_read_is_not_reported(main_rows):
    out = report.build_report(main_rows, gate_rows(pool='aime', lower=dict(E4=0)))
    assert out['reread'] is None and out['route']['reading'] == 'main' and 're-read' in out['route']['note']
    assert {c['pool'] for c in out['cells']} == {'olympiadbench'}
    md = report.to_markdown(out)
    assert 'aime' not in md and 'Re-read (read alone)' not in md


@pytest.mark.parametrize('bad', [dict(w_recent=512), dict(commit='def456'), dict(build='4B bf16 · HF transformers · L4')])
def test_the_re_read_matches_the_main_reading_in_w_recent_commit_and_build(bad):
    # plan C5: the re-read runs at the W_recent chosen above; slice 7: at slice 5's harness commit
    with pytest.raises(ValueError):
        report.build_report(gate_rows(lower=dict(E6=25)), gate_rows(pool='aime', **bad))


def test_notes_say_gates_are_read_even_when_invariants_are_false():
    assert any('invariants' in n and 'fail-closed' in n for n in report.NOTES)


def test_the_re_read_must_be_another_pool():
    with pytest.raises(ValueError):
        report.build_report(gate_rows(lower=dict(E6=25)), gate_rows())


def write_replay(d, rows):
    """The replay layout: one <pool>-<id>.json summary per question."""
    d.mkdir()
    for r in rows:
        (d / f"{r['pool']}-{r['id']}.json").write_text(json.dumps(r), encoding='utf-8')
    return d


def census_for(rows):
    """A held-out census whose gate set is exactly these rows."""
    crows = [dict(pool=r['pool'], id=r['id'], half=r['half'], rank=r['rank'], stratum='gate', window_start=r['window_start'],
                  window_end=r['window_end'], l_bin=r['l_bin'], ngram8_ratio=0.9, exercised_1024=True, exercised_512=True,
                  tok=f"gen/tok/{r['pool']}-{r['id']}.npy")
             for r in rows]
    return validate_census(dict(rows=crows, w_recent=1024, decision='keep-1024', r=0.5, r_prime=None,
                                gate_ids=[r['id'] for r in rows], reason='r x 332 >= 40'))


def test_rank_must_follow_the_hash_order_and_be_distinct():
    rows = gate_rows()
    a, b = sorted(rows, key=lambda r: r['rank'])[:2]
    a['rank'], b['rank'] = b['rank'], a['rank']                          # ranks no longer increase in hash order
    with pytest.raises(ValueError):
        report.build_report(rows)
    rows = gate_rows()
    rows[1]['rank'] = rows[0]['rank']
    with pytest.raises(ValueError):
        report.build_report(rows)


def test_the_gate_rows_read_are_exactly_the_census_gate_set():
    rows = gate_rows()
    assert report.build_report(rows, census=census_for(rows))['main']['n'] == MIN_GATE
    with pytest.raises(ValueError):                                      # a gate row the census does not name
        report.build_report(rows, census=census_for(rows[1:]))
    with pytest.raises(ValueError):                                      # a census gate id with no replay row
        report.build_report(rows[1:], census=census_for(rows))
    other = census_for(rows)
    other['rows'][0]['rank'] += 1000                                     # same ids, another rank
    with pytest.raises(ValueError):
        report.build_report(rows, census=other)


def test_cli_reads_the_census_file(tmp_path):
    rows = gate_rows()
    (tmp_path / 'census.json').write_text(json.dumps(census_for(rows[1:])), encoding='utf-8')
    with pytest.raises(ValueError):
        report.main(['--replay', str(write_replay(tmp_path / 'replay', rows)), '--census', str(tmp_path / 'census.json'),
                     '--out', str(tmp_path / 'report')])


def test_load_reads_one_pool_id_json_per_question(tmp_path):
    rows = gate_rows(3)
    d = write_replay(tmp_path / 'replay', rows)
    assert sorted(r['id'] for r in report.load(d)) == ['0', '1', '2']
    (d / 'olympiadbench-9.json').write_text(json.dumps(rows[0]), encoding='utf-8')   # name and content disagree
    with pytest.raises(ValueError):
        report.load(d)


def test_cli_stops_with_stop_exit_when_the_gates_are_not_read(tmp_path):
    out = tmp_path / 'report'
    with pytest.raises(SystemExit) as e:
        report.main(['--replay', str(write_replay(tmp_path / 'replay', gate_rows(MIN_GATE - 1))), '--out', str(out)])
    assert e.value.code == STOP_EXIT
    assert 'gates not read' in json.loads((out / 'report.json').read_text(encoding='utf-8'))['route']['note']
    assert 'gates not read' in (out / 'report.md').read_text(encoding='utf-8')


def test_cli_writes_json_and_markdown(tmp_path):
    rows = gate_rows(lower=dict(E6=25))                                  # E6 inconclusive -> the re-read
    rows += [rep(100 + i, stratum='capped', l_bin='>32K') for i in range(2)]
    main = write_replay(tmp_path / 'replay', rows)
    rr = write_replay(tmp_path / 'replay-reread', gate_rows(pool='aime'))
    out = tmp_path / 'report'
    report.main(['--replay', str(main), '--reread', str(rr), '--out', str(out)])
    rj = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert rj['route']['row'] == 1 and rj['route']['reading'] == 'reread'
    assert rj['main']['outcomes']['E6'] == 'inconclusive' and rj['reread']['n'] == MIN_GATE
    md = (out / 'report.md').read_text(encoding='utf-8')
    assert BUILD in md and 'Gated DeltaNet' in md and report.ROWS[1][0] in md and f'{g1_miss_budget()!r}' in md
    assert 'two chances' in md


def test_cli_fails_on_an_empty_replay_directory(tmp_path):
    (tmp_path / 'replay').mkdir()
    with pytest.raises(ValueError):
        report.main(['--replay', str(tmp_path / 'replay'), '--out', str(tmp_path / 'report')])


# --- an unread re-read with no replay rows (the census alone) ------------------------------------------------------------

def unread_census(k=MIN_GATE - 3, pool='aime'):
    rows = [dict(pool=pool, id=str(i), half='heldout', rank=i, stratum='gate' if i < k else 'short', window_start=None,
                 window_end=None, l_bin=None, ngram8_ratio=None, exercised_1024=i < k, exercised_512=i < k,
                 tok=f'gen/tok/{pool}-{i}.npy') for i in range(185)]
    for r in rows[:k]:
        r.update(window_start=16388, window_end=16900, l_bin='16-20K', ngram8_ratio=0.9)
    return validate_census(dict(rows=rows, w_recent=1024, decision='unread', r=0.3, r_prime=None, gate_ids=[],
                                reason=f'the re-read pool ended with {k} < {MIN_GATE} exercised; counts as not passed'))


def test_an_unread_re_read_census_alone_reaches_the_final_report():
    out = report.build_report(gate_rows(lower=dict(E6=25)), None, reread_census=unread_census())
    rt = out['route']
    assert rt['reading'] == 'main, re-read unread' and rt['outcomes']['E6'] == 'not passed'
    assert out['reread']['n'] == MIN_GATE - 3 and not out['reread']['read']
    assert 'unread' in report.to_markdown(out)


def test_only_an_unread_census_stands_in_for_re_read_rows():
    with pytest.raises(ValueError, match='unread'):
        report.build_report(gate_rows(lower=dict(E6=25)), None,
                            reread_census=unread_census() | dict(decision='keep-1024', gate_ids=['0']))


def test_the_cli_writes_the_report_with_an_unread_re_read_census(tmp_path):
    main_dir = tmp_path / 'replay'
    main_dir.mkdir()
    for r in gate_rows(lower=dict(E6=25)):
        (main_dir / f"{r['pool']}-{r['id']}.json").write_text(json.dumps(r), encoding='utf-8')
    cen = tmp_path / 'aime-heldout.json'
    cen.write_text(json.dumps(unread_census()), encoding='utf-8')
    rep_ = report.main(['--replay', str(main_dir), '--reread-census', str(cen), '--out', str(tmp_path / 'out')])
    assert rep_['route']['reading'] == 'main, re-read unread'
    assert (tmp_path / 'out' / 'report.md').exists()


# --- the exploratory development reading (#84): read before held-out is bought ------------------------------------------

def dev_rows(e3_lower, e4_lower, ties=0, **kw):
    """Development gate rows: E3 below E4 on e3_lower questions, E4 below E3 on e4_lower, equal on ties."""
    n = e3_lower + e4_lower + ties
    return [rep(i, half='dev', kl=dict(E3=1.0, E4=1.5 if i < e3_lower else 0.5 if i < e3_lower + e4_lower else 1.0), **kw)
            for i in range(n)]


def test_exploratory_dev_stops_when_e3_leads_under_the_mirrored_rule():
    x = report.exploratory_dev(dev_rows(26, 14))
    assert x['label'] == 'exploratory, not a gate' and x['n'] == 40
    m, f = x['mirrored'], x['forward']
    assert (m['wins'], m['losses'], m['ties'], m['n_eff']) == (26, 14, 0, 40)
    assert m['p'] == pytest.approx(sum(math.comb(40, k) for k in range(26, 41)) / 2 ** 40)
    assert m['p'] == pytest.approx(0.0403, abs=1e-4) and m['outcome'] == 'pass'
    assert (f['wins'], f['losses'], f['ties']) == (14, 26, 0)
    assert f['p'] == pytest.approx(sum(math.comb(40, k) for k in range(14, 41)) / 2 ** 40)
    assert x['outcome'] == 'stop' and x['next'] == 'held-out is not bought; the result goes back to #41'


@pytest.mark.parametrize('e3, e4, ties', [
    (14, 26, 0),        # E4 leads: G2's own direction
    (25, 15, 0),        # E3 ahead by 10 but p = 0.0769: inconclusive, not a stop
    (21, 20, 0),        # E3 ahead by one: G2's forward rule says 'stop', the mirrored rule does not
    (3, 0, 0),          # lead 3, p = 0.125
    (0, 0, 40),         # every question tied
])
def test_exploratory_dev_continues_unless_the_mirrored_rule_passes(e3, e4, ties):
    x = report.exploratory_dev(dev_rows(e3, e4, ties))
    assert x['outcome'] == 'continue' and x['mirrored']['outcome'] != 'pass'
    assert x['n'] == e3 + e4 + ties and x['mirrored']['ties'] == ties
    if (e3, e4) == (21, 20):
        assert x['forward']['outcome'] == 'stop'


def test_exploratory_dev_reads_only_development_gate_rows():
    rows = dev_rows(26, 14)
    rows += [rep(100 + i, half='dev', stratum='capped', l_bin='>32K', kl=dict(E4=5.0)) for i in range(5)]
    rows += [rep(200 + i, half='heldout', kl=dict(E4=5.0)) for i in range(5)]
    x = report.exploratory_dev(rows)
    assert x['n'] == 40 and (x['mirrored']['wins'], x['mirrored']['losses']) == (26, 14) and x['outcome'] == 'stop'


def test_exploratory_dev_with_no_development_gate_row_continues_with_a_note():
    x = report.exploratory_dev([rep(100 + i, half='dev', stratum='capped', l_bin='>32K') for i in range(2)])
    assert x['outcome'] == 'continue' and x['n'] == 0 and x['label'] == 'exploratory, not a gate'
    assert x['forward'] is None and x['mirrored'] is None and 'no exercised development question' in x['note']


def test_exploratory_dev_refuses_rows_that_would_pool():
    rows = dev_rows(26, 14)
    rows[-1] = rep(39, half='dev', commit='def456')
    with pytest.raises(ValueError):
        report.exploratory_dev(rows)


def test_cli_exploratory_dev_stops_with_stop_exit_and_writes_its_files(tmp_path):
    out = tmp_path / 'dev-read'
    replay = write_replay(tmp_path / 'replay', dev_rows(26, 14))
    with pytest.raises(SystemExit) as e:
        report.main(['--exploratory-dev', '--replay', str(replay), '--out', str(out)])
    assert e.value.code == STOP_EXIT
    x = json.loads((out / 'exploratory.json').read_text(encoding='utf-8'))
    assert x['outcome'] == 'stop' and x['n'] == 40
    md = (out / 'exploratory.md').read_text(encoding='utf-8')
    assert 'exploratory, not a gate' in md and 'goes back to #41' in md
    assert 'goes back to #41' in (out / 'STOP').read_text(encoding='utf-8')


def test_cli_exploratory_dev_continues_with_exit_0_and_no_stop_file(tmp_path):
    out = tmp_path / 'dev-read'
    replay = write_replay(tmp_path / 'replay', dev_rows(14, 26))
    x = report.main(['--exploratory-dev', '--replay', str(replay), '--out', str(out)])
    assert x['outcome'] == 'continue'
    assert (out / 'exploratory.json').exists() and (out / 'exploratory.md').exists() and not (out / 'STOP').exists()
    assert not (out / 'report.json').exists()


def test_the_final_report_carries_the_exploratory_reading_without_changing_the_gates_or_route():
    rows = gate_rows(lower=dict(E6=25))
    base = report.build_report(rows)
    with_dev = report.build_report(rows, dev_rows=dev_rows(14, 26))
    assert with_dev['exploratory_dev']['outcome'] == 'continue' and with_dev['exploratory_dev']['n'] == 40
    assert {k: v for k, v in with_dev.items() if k != 'exploratory_dev'} == base
    md = report.to_markdown(with_dev)
    assert 'exploratory, not a gate' in md and 'exploratory' not in report.to_markdown(base).lower()


def test_cli_dev_replay_adds_the_exploratory_reading_to_the_report(tmp_path):
    main_dir = write_replay(tmp_path / 'replay', gate_rows())
    dev_dir = write_replay(tmp_path / 'replay-dev', dev_rows(14, 26))
    out = tmp_path / 'report'
    rep_ = report.main(['--replay', str(main_dir), '--dev-replay', str(dev_dir), '--out', str(out)])
    assert rep_['route']['row'] == 1
    rj = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert rj['exploratory_dev']['label'] == 'exploratory, not a gate' and rj['route'] == rep_['route']
    assert 'exploratory, not a gate' in (out / 'report.md').read_text(encoding='utf-8')
