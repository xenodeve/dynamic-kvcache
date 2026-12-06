"""#147: A16R's held-out confirmation on #121's 18 held-out rows (registered on the issue before any run). E2, E3, E2S, A16
and A16R at ring C = 64 in one run; confirmed when the median KL / E2 <= 1.5, the median KL / A16 <= 1.10 and A16 beats A16R
on at most 12 rows (#131's 10 of 15 at n = 18); a fast cut stops the run when, after 6 rows, KL / A16 > 1.25. The replay
reads the held-out half under #147's registration, on those 18 rows only."""
import json
import math

import pytest
import torch

from phase1a import ablation, schema
from phase1a.data import half_of
from phase1a.tiny import tiny_model

ARMS = ('E2', 'E3', 'E2S', 'A16', 'A16R')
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
    assert ablation.ARMS_147 == ARMS and ablation.RING_C_147 == dict(A16=64, A16R=64)
    assert (ablation.RATIO_147, ablation.LOSSES_147, ablation.ROWS_147) == (1.10, 12, 18)
    assert (ablation.FAST_CUT_147, ablation.FAST_CUT_ROWS_147) == (1.25, 6)


def _summary(qid, kl, rc=None, half='heldout'):
    return dict(pool='longbench2', id=qid, half=half, window_start=120_000 - 512, window_end=120_000, kl_mean=dict(kl),
                kl_p99={a: 2 * v for a, v in kl.items()}, a3_M=40, a3_share=None,
                invariants=dict(finite=True, kl_nonneg=True, steps=True, partition=True),
                harness_commit='abc', card='A100', build='4B bf16 · HF transformers · A100',
                vram_frac={a: 0.25 for a in kl}, vram_frac_128k={a: 0.25 for a in kl}, vram_frac_cache={},
                vram_frac_cache_128k={}, ram_frac={a: 0.3 for a in kl}, mem_total={a: 0.55 for a in kl},
                ssd_frac={a: 0.3 for a in kl}, mem_total_nvme={a: 0.25 for a in kl},
                vram_frac_ring={a: 0.244 for a in schema.RING_ARMS if a in kl},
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

def test_confirmed_at_its_three_bounds_and_not_one_past_any():
    v = ablation.verdict_147(_rows({'A16R': _split(12, 1.10)}), {})
    r = v['r']
    assert r['ratio_a16_median'] == pytest.approx(1.10) and r['a16_wins'] == 12 and r['met'] and v['confirmed']
    assert not v['partial'] and v['note'] == '' and v['losses_bar'] == 12
    assert not ablation.verdict_147(_rows({'A16R': _split(13, 1.05)}), {})['confirmed']               # 13 A16 wins
    assert not ablation.verdict_147(_rows({'A16R': _split(10, 1.11)}), {})['confirmed']               # median 1.11
    v = ablation.verdict_147(_rows({'A16R': lambda i: 1.5, 'A16': lambda i: 1.5}), {})                  # KL / E2 exactly 1.5
    assert v['r']['e2_met'] and v['confirmed']
    v = ablation.verdict_147(_rows({'A16R': lambda i: 1.51, 'A16': lambda i: 1.51}), {})
    assert not v['r']['e2_met'] and v['r']['ratio_met'] and not v['confirmed']
    assert 'A16 stays the design point' in v['outcome']


def test_the_readout_reports_e3_e2s_flip_p99_memory_and_io_and_the_dev_gap():
    rows = _rows({'A16R': _split(12, 1.10), 'E3': lambda i: 4.0, 'E2S': lambda i: 0.5})
    ring = {a: [2.0] * 18 for a in ('A16', 'A16R')}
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
    assert v['n'] == 12 and v['partial'] and '18' in v['note'] and v['losses_bar'] == 12
    assert 'PARTIAL' in ablation._lines_147(v)[0]


@pytest.mark.parametrize('bad, match', [
    (lambda: _rows(ids=ablation.DEV_ROWS_131[:3], half='dev'), 'held-out'),
    (lambda: _rows(ids=('0' * 24,) + IDS_121[1:]), 'held-out'),
    (lambda: _rows(arms_=('E2', 'E3', 'A16', 'A16R')), 'E2S'),
    (lambda: _rows(rc=dict(A16R=48)), 'ring C')])
def test_the_readout_refuses_rows_that_are_not_147s(bad, match):
    with pytest.raises(ValueError, match=match):
        ablation.verdict_147(bad(), {})


# --- the fast cut ------------------------------------------------------------------------------------------------------------

def test_the_fast_cut_needs_6_rows_and_a_median_kl_over_a16_above_1_25():
    worse = _rows({'A16R': lambda i: 2.0})
    assert ablation.fast_cut_147(worse[:5]) is None                                     # 5 rows: never cut
    assert 'fast cut' in ablation.fast_cut_147(worse[:6])
    assert ablation.fast_cut_147(_rows({'A16R': lambda i: 1.25})[:6]) is None           # exactly 1.25: no cut
    assert ablation.fast_cut_147(_rows({'A16R': lambda i: 1.26})[:6]) is not None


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
    rc = dict(A16=3, A16R=3)
    ablation.run(model, [_row(IDS_121[0])], lambda r: tokens, tmp_path / 'abl', w_recent=1024, card='cpu', commit='abc',
                 build='tiny', small=RUN_SMALL, names=ablation._arms(','.join(ARMS)), ring_c=rc)
    monkeypatch.setattr(ablation, 'RING_C_147', rc)                       # the tiny run's C, not the plan's 64
    rep = ablation.write_report(tmp_path / 'abl', tmp_path / 'rep')
    v = rep['verdict_147']
    assert 'verdict_121' not in rep and 'verdict_131' not in rep
    assert v['n'] == 1 and v['partial'] and v['table']['A16R']['io_bytes_per_token'] is not None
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


def test_the_cli_takes_the_147_registration_and_its_fast_cut():
    base = ['--out', 'o', '--model', 'm', '--census', 'c', '--card', 'A100', '--commit', 'x']
    a = ablation.parse_args(base)
    assert a.fast_cut_147 is False and a.heldout_issue is None
    a = ablation.parse_args(base + ['--heldout-issue', '147', '--fast-cut-147'])
    assert a.fast_cut_147 is True and a.heldout_issue == 147
