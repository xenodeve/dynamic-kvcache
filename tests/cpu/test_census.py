"""Slice 4 (#52): plan C1-C5 (which questions are read), D's window and F's census column (phase1a/census.py)."""
import itertools
import json

import numpy as np
import pytest

from phase1a import census, data, schema
from phase1a.constants import (
    CAP,
    CONT_CAP,
    DEV_CENSUS,
    MIN_GATE,
    SEED,
    SPLIT_COUNTS,
    STOP_EXIT,
    W_RECENT,
    W_RECENT_FALLBACK,
    WINDOW,
    exercised_bound,
)

B1024, B512 = exercised_bound(W_RECENT), exercised_bound(W_RECENT_FALLBACK)   # 16,192 and 13,632
N_PROMPT = 100
THINK_ID = 997                                          # never produced by tokens_of's filler (% 997)
GATE_TE, SHORT_TE, FALLBACK_TE = B1024 + 300, 9_000, B512 + 100   # exercised at both / neither / 512 only


def ids_of(half, n):
    """The first n ids (str(int)) that plan A's split puts in `half`, in hash order."""
    ids = itertools.islice((str(i) for i in itertools.count() if data.half_of(str(i)) == half), n)
    return data.hash_order(list(ids))


def rec(kind='gate', qid='1', half='dev', rank=0, pool='olympiadbench', **kw):
    te = {'gate': GATE_TE, 'fallback': FALLBACK_TE, 'short': SHORT_TE, 'capped': None, 'loop': GATE_TE,
          'nothink': None, 'cut': 30_000}[kind]
    finish = 'length' if kind in ('capped', 'cut') else 'stop'
    n_gen = CAP if finish == 'length' else te + 200 - N_PROMPT if te else 3_000
    r = dict(pool=pool, id=qid, half=half, rank=rank, n_prompt=N_PROMPT, n_gen=n_gen, finish_kind=finish, think_end=te,
             repeat_cycle=kind == 'loop', loop_at=GATE_TE - 1_000 if kind == 'loop' else None, batch=0, batch_size=8,
             seed=SEED, card='L4', build='4B bf16 · HF transformers · L4', seconds=1.0, tok=f'gen/tok/{pool}-{qid}.npy',
             hf_rev='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a', dataset_rev='4faaf1e6ec17d11a4218a9bf4c049ecaf954dd84',
             transformers='5.14.1', think_id=THINK_ID)
    r.update(kw)
    return schema.validate_gen(r)


def half_records(kinds, half='dev', pool='olympiadbench'):
    """One record per kind, in hash order, ranks 0..n-1."""
    return [rec(k, q, half, i, pool) for i, (k, q) in enumerate(zip(kinds, ids_of(half, len(kinds)), strict=True))]


def tokens_of(r):
    t = np.arange(r['n_prompt'] + r['n_gen'], dtype=np.int32) % 997
    if r['think_end'] is not None:
        t[r['think_end']] = r['think_id']
    return t


# C1 / C2 / C3


@pytest.mark.parametrize('w, te, finish, loop, want', [
    (W_RECENT, B1024, 'stop', False, True),
    (W_RECENT, B1024 - 1, 'stop', False, False),
    (W_RECENT_FALLBACK, B512, 'stop', False, True),
    (W_RECENT_FALLBACK, B512 - 1, 'stop', False, False),
    (W_RECENT, 20_000, 'stop', True, False),        # a loop is never exercised
    (W_RECENT, 20_000, 'length', False, False),     # cut after </think>: not a natural stop
    (W_RECENT, None, 'stop', False, False),
])
def test_exercised_is_stop_no_loop_and_think_end_at_the_bound(w, te, finish, loop, want):
    assert census.exercised(rec(think_end=te, finish_kind=finish, repeat_cycle=loop), w) is want


@pytest.mark.parametrize('kind, w, want', [
    ('gate', W_RECENT, 'gate'), ('fallback', W_RECENT, 'short'), ('fallback', W_RECENT_FALLBACK, 'gate'),
    ('loop', W_RECENT, 'loop'), ('capped', W_RECENT, 'capped'), ('short', W_RECENT, 'short'),
    ('nothink', W_RECENT, 'other'), ('cut', W_RECENT, 'other'),
])
def test_strata(kind, w, want):
    assert census.stratum(rec(kind), w) == want


def test_a_looping_capped_trace_is_a_loop_not_capped():
    assert census.stratum(rec('capped', repeat_cycle=True, loop_at=5_000), W_RECENT) == 'loop'


# D: the window (review focus 1)


def test_gate_window_ends_at_the_token_before_think_end():
    r = rec('gate')
    start, end = census.window(r, W_RECENT, r['n_prompt'] + r['n_gen'])
    assert (start, end) == (GATE_TE - WINDOW, GATE_TE)
    assert end - 1 == r['think_end'] - 1                    # last input position; </think> itself is outside


def test_capped_window_is_the_last_512_tokens():
    r = rec('capped')
    L = r['n_prompt'] + r['n_gen']
    assert census.window(r, W_RECENT, L) == (L - WINDOW, L)


@pytest.mark.parametrize('kind', ['short', 'loop', 'nothink', 'cut'])
def test_no_window_outside_the_two_replayed_strata(kind):
    r = rec(kind)
    assert census.window(r, W_RECENT, r['n_prompt'] + r['n_gen']) is None


@pytest.mark.parametrize('L', [GATE_TE, GATE_TE - 1])
def test_gate_window_asserts_think_end_is_inside_the_sequence(L):
    with pytest.raises(AssertionError):
        census.window(rec('gate'), W_RECENT, L)


@pytest.mark.parametrize('kind, shift', [('gate', 1), ('gate', -1), ('short', 1), ('capped', None)])
def test_census_row_checks_think_end_against_the_tokens(kind, shift):
    r = rec(kind)
    t = np.arange(r['n_prompt'] + r['n_gen'], dtype=np.int32) % 997
    t[(r['think_end'] or 20_000) + (shift or 0)] = THINK_ID   # off by one, or a </think> in a trace recorded as capped
    with pytest.raises(AssertionError):
        census.census_row(r, t, W_RECENT)


def test_census_row_rejects_an_earlier_think_id():
    r = rec('gate')
    t = tokens_of(r)
    t[GATE_TE - 600] = THINK_ID                           # think_end must be the first </think>
    with pytest.raises(AssertionError):
        census.census_row(r, t, W_RECENT)


# F: the census column (review focus 2)


@pytest.mark.parametrize('tokens, want', [
    (list(range(20)), 1.0),
    ([5] * 20, 1 / 13),
    ([0, 1, 2, 3] * 5, 4 / 13),
    (list(range(8)), 1.0),
])
def test_ngram8_ratio_is_distinct_over_total(tokens, want):
    assert census.ngram8_ratio(np.array(tokens)) == pytest.approx(want)


def test_ngram8_ratio_needs_eight_tokens():
    with pytest.raises(ValueError):
        census.ngram8_ratio(np.arange(7))


# C4: the ordered rule


def dev_rows(n, k1024, k512_only):
    """n dev records: k1024 exercised at both W, k512_only exercised at 512 only, the rest short."""
    return half_records(['gate'] * k1024 + ['fallback'] * k512_only + ['short'] * (n - k1024 - k512_only))


@pytest.mark.parametrize('n, k1024, k512_only, decision, w', [
    (100, 13, 0, 'keep-1024', W_RECENT),            # 13 x 3.32 = 43.2
    (100, 12, 1, 'fallback-512', W_RECENT_FALLBACK),  # 39.84 at 1,024; 43.2 at 512
    (100, 12, 0, 'stop', None),                     # 39.84 at both
    (83, 10, 0, 'keep-1024', W_RECENT),             # r x 332 = 40 exactly: keep
    (83, 9, 0, 'stop', None),                       # 36
    (83, 9, 1, 'fallback-512', W_RECENT_FALLBACK),  # r' x 332 = 40 exactly: fall back
])
def test_c4_ordered_rule_at_the_thresholds(n, k1024, k512_only, decision, w):
    d = census.decide(dev_rows(n, k1024, k512_only), n=n)
    assert (d['decision'], d['w_recent']) == (decision, w)
    assert d['r'] == pytest.approx(k1024 / n)
    assert d['r_prime'] == (None if decision == 'keep-1024' else pytest.approx((k1024 + k512_only) / n))
    assert d['reason']


def test_c4_reads_the_first_100_development_rows_in_hash_order_only():
    rows = dev_rows(DEV_CENSUS + 1, 12, 0)
    rows[-1] = rec('gate', rows[-1]['id'], rank=rows[-1]['rank'])   # a 13th exercised row, 101st in hash order
    assert census.decide(list(reversed(rows)))['decision'] == 'stop'


def test_c4_refuses_fewer_than_100_rows():
    with pytest.raises(ValueError):
        census.decide(dev_rows(DEV_CENSUS - 1, 50, 0))


def test_records_must_match_plan_a_split_and_order():
    rows = dev_rows(DEV_CENSUS, 13, 0)
    with pytest.raises(ValueError):                       # a held-out id in the development census
        census.decide(rows[:-1] + [rec('short', ids_of('heldout', 1)[0], rank=99)])
    with pytest.raises(ValueError):                       # ranks disagree with the hash order
        census.decide([dict(r, rank=DEV_CENSUS - 1 - r['rank']) for r in rows])


@pytest.mark.parametrize('ranks', [[*range(50), *range(51, DEV_CENSUS + 1)], list(range(1, DEV_CENSUS + 1))])
def test_ranks_must_be_exactly_0_to_n_minus_1(ranks):
    rows = dev_rows(DEV_CENSUS, 13, 0)
    with pytest.raises(ValueError):                       # a gap, or a start past 0: a row is missing from the jsonl
        census.decide([dict(r, rank=k) for r, k in zip(rows, ranks, strict=True)])


# C4.5 and section I: the held-out gate set


def test_heldout_stop_fires_at_the_40th_exercised_row():
    kinds = ['gate'] * (MIN_GATE - 1) + ['capped', 'short']
    assert not census.heldout_stop(half_records(kinds, 'heldout'), W_RECENT)
    assert census.heldout_stop(half_records(kinds + ['gate'], 'heldout'), W_RECENT)


def heldout_with_overshoot():
    """39 gate rows interleaved with capped / short / loop, the 40th gate, then a batch's overshoot."""
    head = ['gate', 'capped', 'short', 'loop'] * 13 + ['gate'] * 26 + ['gate']   # 13 + 26 + 1 = 40 exercised
    tail = ['gate', 'capped', 'gate', 'short']
    return half_records(head + tail, 'heldout'), len(head)


def test_gate_set_is_the_prefix_through_the_40th_exercised_row():
    recs, n_head = heldout_with_overshoot()
    ids = census.gate_ids(list(reversed(recs)), W_RECENT)
    want = [r['id'] for r in recs[:n_head] if r['think_end'] == GATE_TE and not r['repeat_cycle']]
    assert ids == want and len(ids) == MIN_GATE
    assert recs[n_head - 1]['id'] == ids[-1]


def test_overshoot_rows_are_dropped_from_both_strata():
    recs, n_head = heldout_with_overshoot()
    dev = dict(decision='keep-1024', w_recent=W_RECENT, r=0.2, r_prime=None)
    cen = census.build_census(recs, tokens_of, dev=dev)
    kept = {r['id'] for r in cen['rows']}
    assert kept == {r['id'] for r in recs[:n_head]}
    assert sum(r['stratum'] == 'gate' for r in cen['rows']) == MIN_GATE
    assert sum(r['stratum'] == 'capped' for r in cen['rows']) == 13
    assert cen['gate_ids'] == census.gate_ids(recs, W_RECENT) and cen['decision'] == 'keep-1024'


def test_heldout_below_40_stops_only_once_the_half_has_ended():
    n = SPLIT_COUNTS['olympiadbench'][1]
    recs = half_records(['gate'] * (MIN_GATE - 1) + ['short'] * (n - MIN_GATE + 1), 'heldout')
    assert census.gate_ids(recs, W_RECENT) is None
    dev = dict(decision='keep-1024', w_recent=W_RECENT, r=0.2, r_prime=None)
    cen = census.build_census(recs, tokens_of, dev=dev)
    assert cen['decision'] == 'stop' and cen['gate_ids'] == []
    with pytest.raises(ValueError):                       # half not finished: a generation in progress, not a stop
        census.build_census(recs[:-1], tokens_of, dev=dev)


def test_heldout_needs_a_development_decision_that_did_not_stop():
    recs, _ = heldout_with_overshoot()
    with pytest.raises(ValueError):
        census.build_census(recs, tokens_of, dev=dict(decision='stop', w_recent=None, r=0.1, r_prime=0.1))
    with pytest.raises(ValueError):
        census.build_census(recs, tokens_of)


# C5: the re-read pool


def test_reread_below_40_is_unread():
    n = SPLIT_COUNTS['aime'][1]
    dev = dict(decision='fallback-512', w_recent=W_RECENT_FALLBACK, r=0.1, r_prime=0.15)
    recs = half_records(['fallback'] * (MIN_GATE - 1) + ['short'] * (n - MIN_GATE + 1), 'heldout', 'aime')
    cen = census.build_census(recs, tokens_of, dev=dev)
    assert cen['decision'] == 'unread' and cen['gate_ids'] == []
    recs = half_records(['fallback'] * MIN_GATE + ['short'] * (n - MIN_GATE), 'heldout', 'aime')
    cen = census.build_census(recs, tokens_of, dev=dev)
    assert cen['decision'] == 'fallback-512' and len(cen['gate_ids']) == MIN_GATE and cen['w_recent'] == W_RECENT_FALLBACK


def test_reread_pool_has_no_development_census():
    with pytest.raises(ValueError):
        census.decide(half_records(['gate'] * DEV_CENSUS, 'dev', 'aime'))


# The census file and the CLI


def test_dev_census_rows_carry_window_bin_ratio_and_both_flags():
    recs = dev_rows(DEV_CENSUS, 13, 2)
    cen = schema.validate_census(census.build_census(recs, tokens_of))
    assert (cen['decision'], cen['w_recent'], cen['gate_ids']) == ('keep-1024', W_RECENT, [])
    row = cen['rows'][0]
    assert (row['stratum'], row['window_start'], row['window_end']) == ('gate', GATE_TE - WINDOW, GATE_TE)
    assert row['l_bin'] == '16-20K' and row['exercised_1024'] and row['exercised_512']
    assert row['ngram8_ratio'] == pytest.approx(census.ngram8_ratio(tokens_of(recs[0])[GATE_TE - WINDOW:GATE_TE]))
    fb = cen['rows'][13]
    assert (fb['stratum'], fb['window_start'], fb['l_bin'], fb['ngram8_ratio']) == ('short', None, None, None)
    assert not fb['exercised_1024'] and fb['exercised_512']


def write_gen(out, recs):
    (out / 'gen' / 'tok').mkdir(parents=True)
    for r in recs:
        np.save(out / r['tok'], tokens_of(r))
    pool, half = recs[0]['pool'], recs[0]['half']
    (out / 'gen' / f'{pool}-{half}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')


def test_cli_writes_a_valid_census_and_reads_the_dev_decision_for_heldout(tmp_path):
    write_gen(tmp_path, dev_rows(DEV_CENSUS, 12, 1))
    args = ['--gen', str(tmp_path / 'gen'), '--pool', 'olympiadbench', '--out', str(tmp_path / 'census')]
    assert census.main(args + ['--half', 'dev']) == 0
    dev = schema.validate_census(json.loads((tmp_path / 'census' / 'olympiadbench-dev.json').read_text(encoding='utf-8')))
    assert dev['decision'] == 'fallback-512'
    recs, _ = heldout_with_overshoot()
    recs = [dict(r, think_end=FALLBACK_TE, n_gen=FALLBACK_TE + 200 - N_PROMPT) if r['think_end'] == GATE_TE else r
            for r in recs]
    write_gen(tmp_path / 'h', recs)
    args = ['--gen', str(tmp_path / 'h' / 'gen'), '--pool', 'olympiadbench', '--out', str(tmp_path / 'census')]
    assert census.main(args + ['--half', 'heldout']) == 0
    held = schema.validate_census(json.loads((tmp_path / 'census' / 'olympiadbench-heldout.json').read_text(encoding='utf-8')))
    assert held['w_recent'] == W_RECENT_FALLBACK and len(held['gate_ids']) == MIN_GATE


def test_cli_stop_exits_nonzero_and_writes_its_reason(tmp_path):
    write_gen(tmp_path, dev_rows(DEV_CENSUS, 12, 0))
    args = ['--gen', str(tmp_path / 'gen'), '--pool', 'olympiadbench', '--half', 'dev', '--out', str(tmp_path / 'census')]
    assert census.main(args) == STOP_EXIT != 0
    cen = json.loads((tmp_path / 'census' / 'olympiadbench-dev.json').read_text(encoding='utf-8'))
    assert cen['decision'] == 'stop' and cen['reason']


def test_cli_validates_the_dev_census_it_reads(tmp_path):
    recs, _ = heldout_with_overshoot()
    write_gen(tmp_path, recs)
    (tmp_path / 'census').mkdir()
    bad = dict(decision='keep-1024', w_recent=W_RECENT, r=0.2, r_prime=None)   # no rows, gate_ids, reason
    (tmp_path / 'census' / 'olympiadbench-dev.json').write_text(json.dumps(bad), encoding='utf-8')
    args = ['--gen', str(tmp_path / 'gen'), '--pool', 'olympiadbench', '--half', 'heldout', '--out', str(tmp_path / 'census')]
    with pytest.raises(ValueError):
        census.main(args)


def test_cli_rejects_records_of_another_pool_or_half(tmp_path):
    write_gen(tmp_path, dev_rows(DEV_CENSUS, 13, 0))
    out = tmp_path / 'census'
    assert census.main(['--gen', str(tmp_path / 'gen'), '--pool', 'olympiadbench', '--half', 'dev', '--out', str(out)]) == 0
    (tmp_path / 'gen' / 'olympiadbench-dev.jsonl').rename(tmp_path / 'gen' / 'olympiadbench-heldout.jsonl')
    with pytest.raises(ValueError):
        census.main(['--gen', str(tmp_path / 'gen'), '--pool', 'olympiadbench', '--half', 'heldout', '--out', str(out)])


# #91: the merged view (a continued record in place of its first-pass record) and the token file a census row names


def cont_tokens(r):
    """A continued row's tokens, unlike any first-pass row's (tokens_of), so a test sees which file was read."""
    return (np.arange(r['n_prompt'] + r['n_gen'], dtype=np.int32) * 7 + 3) % 997


def write_cont(gen_dir, recs, n=CONT_CAP):
    """The continuation stage's records (each to its cap `n`) and npy files in `gen_dir` (its own stage folder)."""
    out = []
    (gen_dir / 'tok').mkdir(parents=True, exist_ok=True)
    for r in recs:
        c = dict(r, n_gen=n, tok=f"gen/tok/{r['pool']}-{r['id']}.c{n}.npy", seed=SEED + 1)
        np.save(gen_dir.parent / c['tok'], cont_tokens(c))
        out.append(c)
    (gen_dir / f"{recs[0]['pool']}-{recs[0]['half']}.c{n}.jsonl").write_text(
        ''.join(json.dumps(c) + '\n' for c in out), encoding='utf-8')
    return out


def capped_dev(tmp_path):
    """DEV_CENSUS development rows, the 14th capped (finish 'length', no loop), written as gen-dev's first pass."""
    recs = half_records(['gate'] * 13 + ['capped'] + ['short'] * (DEV_CENSUS - 14))
    write_gen(tmp_path / 'gen-dev', recs)
    return recs, recs[13]


def test_merged_records_put_each_continued_record_in_place_of_its_first_pass_record(tmp_path):
    recs, capped = capped_dev(tmp_path)
    gen, cgen = tmp_path / 'gen-dev' / 'gen', tmp_path / 'cont-dev' / 'gen'
    c, = write_cont(cgen, [capped])
    got = census.merged_records([gen, cgen], 'olympiadbench', 'dev')
    assert [r['id'] for r in got] == [r['id'] for r in recs]
    for g, r in zip(got, recs, strict=True):
        want = c if r['id'] == capped['id'] else r
        assert {k: v for k, v in g.items() if k != 'tok'} == {k: v for k, v in want.items() if k != 'tok'}
        root = tmp_path / ('cont-dev' if r['id'] == capped['id'] else 'gen-dev')
        assert g['tok'] == (root / want['tok']).as_posix()            # each record names its own file
    assert np.array_equal(np.load(got[13]['tok']), cont_tokens(c))
    assert np.array_equal(np.load(got[0]['tok']), tokens_of(recs[0]))


def test_merged_records_without_a_continuation_are_the_first_pass(tmp_path):
    recs, _ = capped_dev(tmp_path)
    gen = tmp_path / 'gen-dev' / 'gen'
    for dirs in ([gen], [gen, tmp_path / 'cont-dev' / 'gen']):           # a cont stage with no row writes no gen/
        got = census.merged_records(dirs, 'olympiadbench', 'dev')
        assert [r['n_gen'] for r in got] == [r['n_gen'] for r in recs]
        assert all(g['tok'] == (tmp_path / 'gen-dev' / r['tok']).as_posix() for g, r in zip(got, recs, strict=True))


def test_merged_records_refuse_a_continued_id_the_first_pass_lacks(tmp_path):
    recs, capped = capped_dev(tmp_path)
    cgen = tmp_path / 'cont-dev' / 'gen'
    stranger = next(q for q in ids_of('dev', DEV_CENSUS + 1) if q not in {r['id'] for r in recs})
    write_cont(cgen, [capped, dict(capped, id=stranger)])
    with pytest.raises(ValueError, match='no first-pass record'):
        census.merged_records([tmp_path / 'gen-dev' / 'gen', cgen], 'olympiadbench', 'dev')


def test_merged_records_refuse_two_continuation_files_for_one_half(tmp_path):
    recs, capped = capped_dev(tmp_path)
    cgen, cgen2 = tmp_path / 'cont-dev' / 'gen', tmp_path / 'cont-again' / 'gen'
    write_cont(cgen, [capped])
    write_cont(cgen2, [capped])
    with pytest.raises(ValueError, match='continuation files'):
        census.merged_records([tmp_path / 'gen-dev' / 'gen', cgen, cgen2], 'olympiadbench', 'dev')


def test_a_continuation_file_in_the_first_pass_dir_is_not_merged(tmp_path):
    """#91 review: only the --cont dirs are merged; a stale c-file beside the first pass (#86's in-place layout) is not."""
    recs, capped = capped_dev(tmp_path)
    gen = tmp_path / 'gen-dev' / 'gen'
    write_cont(gen, [capped])
    got = census.merged_records([gen], 'olympiadbench', 'dev')
    assert [r['n_gen'] for r in got] == [r['n_gen'] for r in recs]
    out = tmp_path / 'census'
    assert census.main(['--gen', str(gen), '--pool', 'olympiadbench', '--half', 'dev', '--out', str(out)]) == 0
    row = next(r for r in json.loads((out / 'olympiadbench-dev.json').read_text(encoding='utf-8'))['rows']
               if r['id'] == capped['id'])
    assert row['tok'] == (tmp_path / 'gen-dev' / capped['tok']).as_posix()
    assert row['window_end'] == capped['n_prompt'] + capped['n_gen']


def test_a_continuation_file_at_another_cap_is_refused(tmp_path):
    """#91 review: the merged cap is pinned (--cont-cap, default CONT_CAP); a c-file at another N is refused."""
    recs, capped = capped_dev(tmp_path)
    gen, cgen = tmp_path / 'gen-dev' / 'gen', tmp_path / 'cont-dev' / 'gen'
    short = CONT_CAP - 1_024
    write_cont(cgen, [capped], n=short)
    with pytest.raises(ValueError, match='cap'):
        census.merged_records([gen, cgen], 'olympiadbench', 'dev')
    args = ['--gen', str(gen), '--cont', str(cgen), '--pool', 'olympiadbench', '--half', 'dev', '--out', str(tmp_path / 'c')]
    with pytest.raises(ValueError, match='cap'):
        census.main(args)
    assert census.merged_records([gen, cgen], 'olympiadbench', 'dev', cont_cap=short)[13]['n_gen'] == short
    assert census.main(args + ['--cont-cap', str(short)]) == 0


def test_merged_records_refuse_a_continuation_that_left_a_capped_row_behind(tmp_path):
    recs, capped = capped_dev(tmp_path)
    gen = tmp_path / 'gen-dev'
    recs[14] = rec('capped', recs[14]['id'], rank=14)                     # a second capped non-loop row
    (gen / 'gen' / 'olympiadbench-dev.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')
    np.save(gen / recs[14]['tok'], tokens_of(recs[14]))
    cgen = tmp_path / 'cont-dev' / 'gen'
    write_cont(cgen, [capped])
    with pytest.raises(ValueError, match='not continued'):
        census.merged_records([gen / 'gen', cgen], 'olympiadbench', 'dev')


def test_a_census_row_names_the_token_file_it_read():
    r = rec('capped', tok='somewhere/gen/tok/olympiadbench-1.c44032.npy')
    assert census.census_row(r, tokens_of(r), W_RECENT)['tok'] == r['tok']


def test_a_continued_rows_census_window_and_replay_tokens_come_from_the_continued_npy(tmp_path, monkeypatch):
    """#91, end to end through both CLIs: census --cont, then replay loads exactly the file the census row names."""
    from phase1a import replay
    recs, capped = capped_dev(tmp_path)
    c, = write_cont(tmp_path / 'cont-dev' / 'gen', [capped])
    out = tmp_path / 'census-dev' / 'census'
    assert census.main(['--gen', str(tmp_path / 'gen-dev' / 'gen'), '--cont', str(tmp_path / 'cont-dev' / 'gen'),
                        '--pool', 'olympiadbench', '--half', 'dev', '--out', str(out)]) == 0
    cen = schema.validate_census(json.loads((out / 'olympiadbench-dev.json').read_text(encoding='utf-8')))
    row = next(r for r in cen['rows'] if r['id'] == capped['id'])
    L = c['n_prompt'] + c['n_gen']
    assert (row['stratum'], row['window_start'], row['window_end']) == ('capped', L - WINDOW, L)
    assert row['tok'] == (tmp_path / 'cont-dev' / c['tok']).as_posix()
    assert row['ngram8_ratio'] == pytest.approx(census.ngram8_ratio(cont_tokens(c)[L - WINDOW:L]))
    seen = {}

    def fake_run(model, rows, tokens_of, out, **kw):
        seen.update({r['id']: tokens_of(r) for r in rows})
        return []

    monkeypatch.setattr(replay, 'load_model', lambda path, device: object())
    monkeypatch.setattr(replay, 'pass1_factory', lambda model: None)
    monkeypatch.setattr(replay, 'run', fake_run)
    assert replay.main(['--model', 'm', '--census', str(out / 'olympiadbench-dev.json'), '--out', str(tmp_path / 'replay'),
                        '--card', 'L4', '--commit', 'abc', '--strata', 'capped', '--device', 'cpu']) == 0
    assert list(seen) == [capped['id']]
    assert np.array_equal(seen[capped['id']].numpy(), cont_tokens(c))


def test_the_census_reports_how_many_continued_rows_still_hit_the_cont_cap(tmp_path, capsys):
    """#91 follow-up: the census log says how many rows were continued and how many of them still hit CONT_CAP."""
    recs, capped = capped_dev(tmp_path)
    c, = write_cont(tmp_path / 'cont-dev' / 'gen', [capped])               # write_cont leaves it at the cap: 'length'
    merged = census.merged_records([tmp_path / 'gen-dev' / 'gen', tmp_path / 'cont-dev' / 'gen'], 'olympiadbench', 'dev')
    assert census.cont_counts(merged) == dict(continued=1, at_cont_cap=1, cont_looped=0, loops=0)
    assert census.cont_counts(recs) == dict(continued=0, at_cont_cap=0, cont_looped=0, loops=0)
    assert census.main(['--gen', str(tmp_path / 'gen-dev' / 'gen'), '--cont', str(tmp_path / 'cont-dev' / 'gen'),
                        '--pool', 'olympiadbench', '--half', 'dev', '--out', str(tmp_path / 'c')]) == 0
    assert f'continuation: 1 rows continued to {CONT_CAP}; 1 still at {CONT_CAP}' in capsys.readouterr().out


def test_a_row_that_loops_during_continuation_is_not_a_loop_left_at_cap_nor_at_the_cont_cap(tmp_path):
    """#91 review: `loops` counts first-pass loop rows only (left at CAP, not continued); a continued row that loops is
    counted apart, and `at_cont_cap` holds continued rows that hit CONT_CAP without a loop."""
    first = rec('capped', 'a', tok='gen-dev/gen/tok/olympiadbench-a.npy', repeat_cycle=True, loop_at=N_PROMPT + 100)
    looped = rec('capped', 'b', n_gen=CONT_CAP, repeat_cycle=True, loop_at=N_PROMPT + 40_000,
                 tok=f'cont-dev/gen/tok/olympiadbench-b.c{CONT_CAP}.npy')
    at_cap = rec('capped', 'c', n_gen=CONT_CAP, tok=f'cont-dev/gen/tok/olympiadbench-c.c{CONT_CAP}.npy')
    assert census.cont_counts([first, looped, at_cap]) == dict(continued=2, at_cont_cap=1, cont_looped=1, loops=1)
