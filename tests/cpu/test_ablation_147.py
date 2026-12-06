"""#147: the held-out confirmation on #121's 18 held-out rows (registered on the issue before any run, as amended). E2, E3,
E2S, A16, A16R and SFA16 (Amendment 1) at ring C = 64 in one run; each candidate (A16R, SFA16) is confirmed on its own when
the median KL / E2 <= 1.5, the median KL / A16 <= 1.10 and A16 beats it on at most 12 rows (#131's 10 of 15 at n = 18). The
design point is picked among the confirmed by mem_total (refine store in RAM, scale metadata counted), then raw refine bytes
per token, then VRAM (metadata counted); none confirmed, A16 stays. The fast cut drops a candidate when, after 6 rows, its
KL / A16 > 1.25; both dropped stops the run. The replay reads the held-out half under #147's registration, those rows only."""
import json
import math

import pytest
import torch

from phase1a import ablation, schema
from phase1a.data import half_of
from phase1a.tiny import tiny_model

ARMS = ('E2', 'E3', 'E2S', 'A16', 'A16R', 'SFA16')
CANDS = ('A16R', 'SFA16')
RUN_SMALL = dict(P=16, sink=16, w_recent=32, M=3, steps=24)
# run-h1211c's held-out census (census-long-ho/census/longbench2-heldout.json), its gate_ids: written here, not read from code
IDS_121 = ('66fa36c9bb02136c067c6517', '66f52d48821e116aacb32cf4', '66f535c5821e116aacb33168', '66f167c3821e116aacb274f4',
           '66f3fd3a821e116aacb30533', '66fa415cbb02136c067c671c', '6723a63bbb02136c067d71a1', '66ec088c821e116aacb194d9',
           '66f1ae08821e116aacb27c9c', '66ed4274821e116aacb1f8f1', '67286ab8bb02136c067d92e4', '66f2b11c821e116aacb2aeb6',
           '66f950acbb02136c067c5021', '66fd4f54bb02136c067c9987', '6725dc28bb02136c067d8555', '66f2a7a9821e116aacb2a721',
           '670fbbd0bb02136c067d2d04', '66f016e6821e116aacb25497')


def test_the_registered_rows_are_121s_18_held_out_rows():
    assert ablation.HELDOUT_ROWS_121 == IDS_121 and len(set(IDS_121)) == 18
    assert all(half_of(q) == 'heldout' for q in IDS_121)
    assert not set(IDS_121) & set(ablation.DEV_ROWS_131)
    assert ablation.ARMS_147 == ARMS and ablation.RING_C_147 == dict(A16=64, A16R=64, SFA16=64)
    assert ablation.CANDIDATES_147 == CANDS and ablation.META_ARMS_147 == ('SFA16',)   # k3v3 counts its own scales
    assert (ablation.RATIO_147, ablation.LOSSES_147, ablation.ROWS_147) == (1.10, 12, 18)
    assert (ablation.FAST_CUT_147, ablation.FAST_CUT_ROWS_147) == (1.25, 6)


def _summary(qid, kl, rc=None, half='heldout', mem=None, vram=None):
    return dict(pool='longbench2', id=qid, half=half, window_start=120_000 - 512, window_end=120_000, kl_mean=dict(kl),
                kl_p99={a: 2 * v for a, v in kl.items()}, a3_M=40, a3_share=None,
                invariants=dict(finite=True, kl_nonneg=True, steps=True, partition=True),
                harness_commit='abc', card='A100', build='4B bf16 · HF transformers · A100',
                vram_frac={a: 0.25 for a in kl}, vram_frac_128k={a: 0.25 for a in kl}, vram_frac_cache={},
                vram_frac_cache_128k={}, ram_frac={a: 0.3 for a in kl}, mem_total={a: (mem or {}).get(a, 0.55) for a in kl},
                ssd_frac={a: 0.3 for a in kl}, mem_total_nvme={a: 0.25 for a in kl},
                vram_frac_ring={a: (vram or {}).get(a, 0.244) for a in schema.RING_ARMS if a in kl},
                ring_c={a: (rc or {}).get(a, 64) for a in schema.RING_ARMS if a in kl},
                flip_rate={a: 0.01 for a in kl}, kl_top1024={a: v for a, v in kl.items()},
                **{k: 1.0 for a in schema.CHURN_ARMS if a in kl for k in schema.churn_keys(a)})


def _rows(kl=None, ids=IDS_121, arms_=ARMS, **kw):
    """Every arm 1.0 unless given ({arm: f(i)}): KL / E2 = KL / A16 = the arm's own KL."""
    f = {**{a: (lambda i: 1.0) for a in arms_}, **(kl or {})}
    return [schema.validate_ablation(_summary(q, {a: float(f[a](i)) for a in arms_}, **kw)) for i, q in enumerate(ids)]


def _split(k, worse, better=0.9):
    """k rows at `worse` (A16 wins them) and the rest at `better`."""
    return lambda i: worse if i < k else better


# --- the verdict -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('a, b', [('A16R', 'SFA16'), ('SFA16', 'A16R')])
def test_each_candidate_is_confirmed_on_its_own_at_its_three_bounds_and_not_one_past_any(a, b):
    v = ablation.verdict_147(_rows({a: _split(12, 1.10), b: _split(13, 1.05)}), {})     # b: 13 A16 wins
    e = v['cands'][a]
    assert e['ratio_a16_median'] == pytest.approx(1.10) and e['a16_wins'] == 12 and e['met'] and e['e2_gated']
    assert not v['cands'][b]['met'] and v['confirmed'] == [a] and v['pick'] == a
    assert not v['partial'] and v['note'] == '' and v['losses_bar'] == 12
    assert ablation.verdict_147(_rows({a: _split(10, 1.11), b: _split(13, 1.05)}), {})['confirmed'] == []   # median 1.11
    v = ablation.verdict_147(_rows({a: lambda i: 1.5, b: lambda i: 2.0, 'A16': lambda i: 1.5}), {})   # KL / E2 exactly 1.5
    assert v['cands'][a]['e2_met'] and v['confirmed'] == [a]
    v = ablation.verdict_147(_rows({a: lambda i: 1.51, b: lambda i: 2.0, 'A16': lambda i: 1.51}), {})
    assert not v['cands'][a]['e2_met'] and v['cands'][a]['ratio_met'] and v['confirmed'] == []
    assert v['pick'] == 'A16' and 'A16 stays the design point' in v['outcome']


def test_the_pick_orders_by_mem_total_with_metadata_then_raw_refine_bytes_then_vram():
    pick = ablation.pick_147
    o = dict(A16R=dict(mem_meta_max=0.50, io_raw=9.0, vram_meta_max=0.20),
             SFA16=dict(mem_meta_max=0.49, io_raw=10.0, vram_meta_max=0.30))
    assert pick(['A16R', 'SFA16'], o) == 'SFA16'                                         # 1: mem_total
    assert pick(['A16R'], o) == 'A16R' and pick([], o) == 'A16'                            # only the confirmed; none: A16
    o['SFA16']['mem_meta_max'] = 0.50
    assert pick(['A16R', 'SFA16'], o) == 'A16R'                                          # 2: raw refine bytes per token
    o['SFA16']['io_raw'] = 9.0
    assert pick(['A16R', 'SFA16'], o) == 'A16R'                                          # 3: VRAM
    o['A16R']['vram_meta_max'] = 0.31
    assert pick(['A16R', 'SFA16'], o) == 'SFA16'


def test_the_pick_counts_sfa16s_scale_metadata_and_reads_raw_bytes_not_sectors():
    meta = ablation.META_BITS_132 * 0.3 / ablation.refine_bits('SFA16')                 # ram_frac 0.3 over its 4 refine bits
    mem = dict(A16R=0.50, SFA16=0.50 - meta / 2)                                         # lower without its metadata only
    rows = _rows({'A16R': lambda i: 1.0, 'SFA16': lambda i: 1.0}, mem=mem)
    ring = {a: [2.0] * 18 for a in ('A16', 'A16R', 'SFA16')}
    v = ablation.verdict_147(rows, ring)
    assert v['confirmed'] == ['A16R', 'SFA16'] and v['pick'] == 'A16R'
    o = v['order']
    assert o['SFA16']['mem_meta_max'] == pytest.approx(0.50 + meta / 2) and o['A16R']['mem_meta_max'] == pytest.approx(0.50)
    assert o['SFA16']['vram_meta_max'] == pytest.approx(0.244 + meta) and o['A16R']['vram_meta_max'] == pytest.approx(0.244)
    for a in ('A16R', 'SFA16'):                     # raw: unit bytes x reads (2 page-equivalents x 16 units), every IO layer
        raw = 2.0 * ablation.units_per_page(a) * ablation.read_unit_bytes(a) * ablation.IO_LAYERS
        assert o[a]['io_raw'] == pytest.approx(raw) == v['table'][a]['io_bytes_per_token']
        assert raw <= v['table'][a]['io_bytes_per_token_4k']     # SFA16's 4,096-B unit is a sector
    assert o['SFA16']['io_raw'] < o['A16R']['io_raw']                                    # nest4 4 bits vs res5 5 bits
    v = ablation.verdict_147(_rows({'A16R': lambda i: 1.0, 'SFA16': lambda i: 1.0}, mem=dict(A16R=0.50, SFA16=0.50)), ring)
    assert v['pick'] == 'A16R'                                                           # SFA16's metadata breaks the tie
    text = '\n'.join(ablation._lines_147(v))
    assert 'pick: A16R' in text and 'raw' in text and '4 KiB' in text and 'META_BITS_132' in text


def test_the_readout_reports_e3_e2s_flip_p99_memory_and_io_and_the_dev_gap():
    rows = _rows({'A16R': _split(12, 1.10), 'E3': lambda i: 4.0, 'E2S': lambda i: 0.5})
    ring = {a: [2.0] * 18 for a in ('A16', 'A16R', 'SFA16')}
    v = ablation.verdict_147(rows, ring)
    t = v['table']['A16R']
    assert t['ratio_e3_median'] == pytest.approx(1.10 / 4) and t['ratio_e2s_median'] == pytest.approx(1.10 / 0.5)
    assert t['flip_rate_median'] == pytest.approx(0.01) and t['kl_p99_median'] == pytest.approx(2.2)
    assert t['mem_total_max'] == pytest.approx(0.55) and t['mem_total_nvme_max'] == pytest.approx(0.25)
    assert t['vram_max'] == pytest.approx(0.244) and not math.isnan(t['io_bytes_per_token'])
    assert set(v['table']) == set(ARMS)
    assert v['dev'] == ablation.DEV_131_A16R and v['dev']['ratio_a16_median'] == 0.992
    lines = ablation._lines_147(v)
    first = next(ln for ln in lines if ln.startswith('A16R:'))
    assert first.index('KL / E2 ') < first.index('KL / E3 ') < first.index('KL / A16 ')
    text = '\n'.join(lines)
    assert 'p99 KL' in text and 'RAM' in text and 'NVMe' in text and 'flip' in text and 'dev rows' in text


def test_the_readout_keeps_its_bars_below_18_rows_and_says_partial():
    v = ablation.verdict_147(_rows({'A16R': _split(10, 1.10)}, ids=IDS_121[:12]), {})
    assert v['n'] == 12 and v['pick'] is None and v['partial'] and '18' in v['note'] and v['losses_bar'] == 12
    assert 'PARTIAL' in ablation._lines_147(v)[0]


@pytest.mark.parametrize('bad, match', [
    (lambda: _rows(ids=ablation.DEV_ROWS_131[:3], half='dev'), 'held-out'),
    (lambda: _rows(ids=('0' * 24,) + IDS_121[1:]), 'held-out'),
    (lambda: _rows(arms_=('E2', 'E3', 'A16', 'A16R')), 'E2S'),
    (lambda: _rows(arms_=('E2', 'E3', 'E2S', 'A16', 'A16R')), 'SFA16'),
    (lambda: _rows(rc=dict(A16R=48)), 'ring C'),
    (lambda: _rows(rc=dict(SFA16=48)), 'ring C')])
def test_the_readout_refuses_rows_that_are_not_147s(bad, match):
    with pytest.raises(ValueError, match=match):
        ablation.verdict_147(bad(), {})


# --- the fast cut ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('a, b', [('A16R', 'SFA16'), ('SFA16', 'A16R')])
def test_the_fast_cut_drops_each_candidate_on_its_own_and_stops_when_both_are_dropped(a, b):
    worse = _rows({a: lambda i: 2.0})
    assert ablation.fast_drops_147(worse[:5]) == {a: None, b: None}                     # 5 rows: never cut
    d = ablation.fast_drops_147(worse[:6])
    assert 'fast cut' in d[a] and a in d[a] and d[b] is None
    assert ablation.fast_cut_147(worse[:6]) is None                                      # one dropped: the run goes on
    assert ablation.fast_drops_147(_rows({a: lambda i: 1.25})[:6])[a] is None            # exactly 1.25: no cut
    assert ablation.fast_drops_147(_rows({a: lambda i: 1.26})[:6])[a] is not None
    both = _rows({a: lambda i: 2.0, b: lambda i: 1.30})
    assert 'fast cut' in ablation.fast_cut_147(both[:6]) and ablation.fast_cut_147(both[:5]) is None


def test_the_fast_cut_reads_the_first_6_rows_in_run_order_not_in_id_order():
    # PR #149 review: the report and the run's stop read the summaries sorted by file name, i.e. by id; the registered
    # "first 6 rows" are the run's (HELDOUT_ROWS_121's order). Run-order rows 0-5 at 1.0; the lowest ids outside them
    # (run rows 7, 9, 17, 8 and 15: five of the six lowest ids, the sixth is run row 3) at 1.4
    bad = {7, 9, 17, 8, 15}
    rows = _rows({a: (lambda i: 1.4 if i in bad else 1.0) for a in CANDS})
    by_id = sorted(rows, key=lambda r: r['id'])
    assert [IDS_121.index(r['id']) for r in by_id[:6]] == [7, 9, 17, 3, 8, 15]          # id order: 5 of 6 at 1.4
    assert ablation.fast_drops_147(by_id) == {a: None for a in CANDS} and ablation.fast_cut_147(by_id) is None
    first6 = [r for r in by_id if IDS_121.index(r['id']) < 6]
    assert ablation.fast_drops_147(first6) == {a: None for a in CANDS}


def test_the_fast_cut_is_checked_once_at_6_rows():
    # coordinator's reading of "> 1.25 after 6 rows" (PR #149 review): one check, at exactly 6 run-order rows; later rows
    # neither drop a candidate nor undo a drop
    late = _rows({'A16R': lambda i: 1.0 if i < 6 else 2.0})                             # bad only after row 6
    assert ablation.fast_drops_147(late)['A16R'] is None
    assert ablation.fast_drops_147(late[:5])['A16R'] is None
    early = _rows({'A16R': lambda i: 2.0 if i < 6 else 0.5})                            # bad at 6, recovers by 18
    d = ablation.fast_drops_147(early)['A16R']
    assert d is not None and 'after 6 rows' in d


def test_a_dropped_candidate_stays_dropped_and_is_never_picked():
    rows = _rows({'A16R': lambda i: 2.0 if i < 6 else 0.5, 'SFA16': _split(12, 1.05)})   # A16R recovers
    v = ablation.verdict_147(rows, {})
    assert v['cands']['A16R']['met'] and v['fast_cut']['A16R'] is not None              # its bars met, yet dropped
    assert v['confirmed'] == ['SFA16'] and v['pick'] == 'SFA16'
    assert 'dropped' in '\n'.join(ablation._lines_147(v))


@pytest.fixture(scope='module')
def tiny():
    model = tiny_model(seed=5)
    tokens = torch.randint(0, 512, (264,), generator=torch.Generator().manual_seed(3))
    return model, tokens


def _row(qid):
    return dict(pool='longbench2', id=qid, half='heldout', rank=0, stratum='gate', window_start=240, window_end=264,
                l_bin='>=64K', ngram8_ratio=0.9, exercised_1024=True, exercised_512=True, tok='x.npy')


def test_run_stops_fail_closed_when_its_stop_rule_fires(tiny, tmp_path):
    model, tokens = tiny
    kw = dict(w_recent=1024, card='cpu', commit='abc', build='tiny', small=RUN_SMALL, names=('E2',))
    seen = []

    def rule(rows):
        seen.append(len(rows))
        return 'fast cut: test' if len(rows) >= 2 else None
    rows = [_row(q) for q in IDS_121[:3]]
    with pytest.raises(ablation.Stop, match='fast cut'):
        ablation.run(model, rows, lambda r: tokens, tmp_path, stop=rule, **kw)
    assert seen == [1, 2] and 'fast cut' in (tmp_path / 'STOP').read_text()
    assert len(list(tmp_path.glob('*.json'))) == 2
    with pytest.raises(ablation.Stop):                                                   # a fail-closed stop: not resumed
        ablation.run(model, rows, lambda r: tokens, tmp_path, **kw)


def test_run_and_the_report_on_the_tiny_model_read_147s_rows(tiny, tmp_path, monkeypatch):
    model, tokens = tiny
    rc = dict(A16=3, A16R=3, SFA16=3)
    ablation.run(model, [_row(IDS_121[0])], lambda r: tokens, tmp_path / 'abl', w_recent=1024, card='cpu', commit='abc',
                 build='tiny', small=RUN_SMALL, names=ablation._arms(','.join(ARMS)), ring_c=rc)
    monkeypatch.setattr(ablation, 'RING_C_147', rc)                       # the tiny run's C, not the plan's 64
    rep = ablation.write_report(tmp_path / 'abl', tmp_path / 'rep')
    v = rep['verdict_147']
    assert 'verdict_121' not in rep and 'verdict_131' not in rep
    assert v['n'] == 1 and v['partial'] and v['table']['A16R']['io_bytes_per_token'] is not None
    assert v['table']['SFA16']['io_bytes_per_token'] is not None and set(v['order']) == set(CANDS)
    assert json.loads((tmp_path / 'rep' / 'report.json').read_text())['verdict_147']['n'] == 1
    assert '#147 readout' in ablation.table(rep)


# --- the held-out guard: #147's registration replays #121's census, those 18 rows only --------------------------------------

def _census(ids, half='heldout'):
    return dict(gate_ids=list(ids), rows=[dict(id=q, half=half, stratum='gate', window_end=1000) for q in ids])


def test_the_147_registration_reads_held_out_rows_and_121_reads_as_before():
    ho, dev = _census(IDS_121)['rows'], _census(ablation.DEV_ROWS_131, 'dev')['rows']
    assert ablation.check_half(ho, 147) == 'heldout' and ablation.check_half(ho, 121) == 'heldout'
    assert ablation.check_half(dev, None) == 'dev'
    for rows, issue in ((ho, None), (ho, 146), (dev, 147), (dev, 121)):
        with pytest.raises(SystemExit):
            ablation.check_half(rows, issue)


def test_the_147_registration_takes_its_18_rows_and_nothing_else():
    ablation.check_registration(_census(IDS_121), list(IDS_121), 147)
    ablation.check_registration(_census(IDS_121), [IDS_121[3]], 147)                       # the smoke's --longest subset
    with pytest.raises(SystemExit, match='147'):
        ablation.check_registration(_census(IDS_121 + ('66f00000821e116aacb00000',)), list(IDS_121), 147)
    with pytest.raises(SystemExit, match='147'):
        ablation.check_registration(_census(IDS_121), list(IDS_121) + ['x'], 147)
    ablation.check_registration(_census(('a', 'b')), ['a'], 121)                              # other registrations: no check
    ablation.check_registration(_census(('a', 'b')), ['a'], None)


def test_main_refuses_an_id_outside_the_18_before_the_model_loads(tmp_path, monkeypatch):
    # PR #149 review (security): main's check_registration call is what keeps a 147 replay on the 18 rows. The outsider is
    # in the census and hashes held-out, so without the call select_rows would take it and the model would load
    outsider = next(q for q in (f'66f0{i:04d}821e116aacb0{i:04d}' for i in range(10_000)) if half_of(q) == 'heldout')
    row = dict(pool='longbench2', half='heldout', rank=0, stratum='gate', window_start=0, window_end=512, l_bin='>=64K',
               ngram8_ratio=0.9, exercised_1024=True, exercised_512=True, tok='x.npy')
    cen = dict(rows=[dict(row, id=q) for q in IDS_121 + (outsider,)], w_recent=1024, decision='long', r=1.0, r_prime=None,
               gate_ids=list(IDS_121), reason='x')
    (tmp_path / 'c.json').write_text(json.dumps(cen))
    monkeypatch.setattr(ablation, 'load_model', lambda *a, **k: pytest.fail('the model loaded'))
    monkeypatch.setattr(ablation, 'run', lambda *a, **k: pytest.fail('the replay ran'))
    base = ['--model', 'm', '--census', str(tmp_path / 'c.json'), '--out', str(tmp_path / 'o'), '--card', 'A100',
            '--commit', 'x', '--heldout-issue', '147']
    with pytest.raises(SystemExit, match='147'):
        ablation.main(base + ['--ids', outsider])
    with pytest.raises(SystemExit, match='147'):
        ablation.main(base + ['--ids', IDS_121[0], outsider])
    cen['gate_ids'] = list(IDS_121) + [outsider]               # a gate row: without the call, select_rows takes it
    (tmp_path / 'c.json').write_text(json.dumps(cen))
    with pytest.raises(SystemExit, match='147'):
        ablation.main(base + ['--census-ids'])


def test_the_cli_takes_the_147_registration_and_its_fast_cut():
    base = ['--out', 'o', '--model', 'm', '--census', 'c', '--card', 'A100', '--commit', 'x']
    a = ablation.parse_args(base)
    assert a.fast_cut_147 is False and a.heldout_issue is None
    a = ablation.parse_args(base + ['--heldout-issue', '147', '--fast-cut-147'])
    assert a.fast_cut_147 is True and a.heldout_issue == 147
