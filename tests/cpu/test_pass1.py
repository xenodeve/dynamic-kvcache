"""phase1a/pass1.py: plan F's Pass 1 logs (E1's dense query), by hand on constructed attention and on the tiny model."""
import math

import numpy as np
import pytest
import torch

from phase1a import arms, pages, pass1, rope
from phase1a.tiny import TINY, tiny_model

# By hand: 2 KV heads, 1 query head each, D = 8, pages of 4 after a 4-token sink, 4 recent tokens exact. At T = 32 and 33 the
# eligible pages are 1-6 (columns 0-5). inv = 0: the rotary pair turns by angle 0, so post-RoPE keys equal pre-RoPE ones and
# a page holding one non-zero key in the query's dim has an exact box. Logits 40 / 41 put every probability on one token.
D, T0 = 8, 31
HAND = dict(P=4, sink=4, w_recent=4, M=2, n_kv=2, scale=1.0, m_curve=(1, 2), p_diag=(2, 4))
A, B, C, DD = 1, 2, 3, 5                                  # page ids


def _hand_prefill():
    kp = torch.zeros(2, T0, D)
    kp[0, 5, 2] = 1.0                                     # page A, KV head 0
    kp[1, 9, 3] = kp[1, 13, 3] = 1.0                      # pages B and C, KV head 1
    kp[1, 21, 4] = 1.0                                    # page DD, KV head 1
    v = torch.randn(2, T0, D, generator=torch.Generator().manual_seed(0))
    return arms.Prefill(None, {3: kp}, {3: v}, T0)


def _hand_steps(ws=(None, None)):
    """Two steps by hand; ws[t], when given, is the softmax weights [n_kv, g, T] handed to step t."""
    pre = _hand_prefill()
    log = pass1.Pass1Log(pre, torch.zeros(1), t_end=T0 + 2, **HAND)
    for t, dim1 in enumerate((3, 4)):                     # step 1: query head 1 turns from B and C to DD
        q = torch.zeros(2, D)
        q[0, 2], q[1, dim1] = 40.0, 41.0
        T = T0 + 1 + t
        k, v = torch.zeros(2, T, D), torch.zeros(2, T, D)
        k[:, :T0], v[:, :T0] = pre.k_pre[3], pre.v[3]
        log.step(3, q, k, v, 1.0, w=ws[t])
    return log


@pytest.fixture(scope='module')
def hand():
    return _hand_steps()


def test_oracle_and_axis1_pick_different_pages_by_hand(hand):
    a = hand.arrays()
    # step 0: Oracle by mass summed over heads {A: 1, B: .5, C: .5} -> {A, B}; Axis 1 sums U {A: 40, B: 41, C: 41} -> {B, C}
    assert a['oracle_recall'][0, 0] == pytest.approx([0.5, 0.55])           # heads 1 and 0.5; p10 interpolates
    assert a['axis1_recall'][0, 0] == pytest.approx([0.0, 0.1], abs=1e-6)   # heads 0 and 1
    assert a['axis1_ids'][0, 0].tolist() == [B, C]                         # page ids, not columns
    assert a['oracle_missed_ids'][0, 0].tolist() == [A, -1]
    # step 1: both pick {A, DD}
    assert a['oracle_recall'][1, 0] == pytest.approx([1.0, 1.0])
    assert a['axis1_recall'][1, 0] == pytest.approx([1.0, 1.0])
    assert a['axis1_ids'][1, 0].tolist() == [A, DD]
    assert a['oracle_missed_ids'][1, 0].tolist() == [-1, -1]


def test_pooled_mass_by_hand(hand):
    a = hand.arrays()
    # head-summed selected mass / head-summed eligible mass, (Oracle, Axis 1): (1 + .5) / 2 and (0 + 1) / 2
    assert a['pooled_mass'][0, 0] == pytest.approx([0.75, 0.5], abs=1e-6)


def test_selection_only_aggregations_by_hand(hand):
    a = hand.arrays()
    assert a['max_recall'][0, 0] == pytest.approx([0.0, 0.1], abs=1e-6)     # max over groups: {B, C}, as `sum`
    # self-normalised: A scores ~0, B and C ~-ln 2 -> {A, B}, the Oracle's pages
    assert a['selfnorm_recall'][0, 0] == pytest.approx([0.5, 0.55])


def test_misses_and_reuse_by_hand(hand):
    a = hand.arrays()
    assert a['m_curve'].tolist() == [1, 2]
    assert a['misses'][0, 0].tolist() == [-1, -1] and a['reuse'][0, 0].tolist() == [-1, -1]   # no buffer at the first step
    assert a['misses'][1, 0].tolist() == [1, 2]           # M = 1: {B} -> {DD}; M = 2: {B, C} -> {A, DD}
    assert a['reuse'][1, 0].tolist() == [0.0, 0.0]
    s = hand.summary()
    assert s['misses_m1'] == 1 and s['misses_m2'] == 2 and s['reuse_m2'] == 0   # step 0's -1 does not enter a mean


def test_s1_rho_coarse_by_hand(hand):
    # step 0, query head 0: cold A counts exp(40 / 4 + ln 4); cold pages 4, 5, 6 exp(ln 4) each; 16 exact tokens exp(0)
    rho = (4 * math.exp(10) + 12) / (4 * math.exp(10) + 12 + 16)
    assert hand.arrays()['rho'][0, 0] == pytest.approx(rho, rel=1e-5)


def test_granularity_by_hand(hand):
    a = hand.arrays()
    for name in ('gran_kv_oracle', 'gran_kv_axis1', 'gran_token'):         # each KV head holds its one hot page
        assert a[name][0, 0] == pytest.approx([1.0, 1.0])


def test_p_diagnostic_by_hand(hand):
    a = hand.arrays()
    assert a['p_diag'].tolist() == [2, 4] and a['m_diag'].tolist() == [4, 2]   # equal M·P = 8
    # P = 2, M = 4: U puts pages 4, 6 (41), 2 (40) first, then column 1 (page 3) on a tie; every head's page is in
    assert a['pdiag_recall'][0, 0].tolist() == pytest.approx([[1.0, 1.0], [0.0, 0.1]], abs=1e-6)
    assert a['pdiag_misses'][0, 0].tolist() == [-1, -1]
    assert a['pdiag_misses'][1, 0].tolist() == [1, 2]     # P = 2: page 6 -> page 10; P = 4 as Axis 1 at M = 2


def test_tightness_by_hand(hand):
    a = hand.arrays()
    # every box is exact and q is zero on the rotary pair: every gap is 0, in the first bin; 2 steps x 2 heads x 6 pages
    assert a['tight_edges'][0] == 0
    assert a['tight_hist'][0, :, 0].tolist() == [24, 24] and a['tight_hist'][0, :, 1:].sum() == 0
    assert a['tight_neg'][0].tolist() == [0, 0]


def test_constructor_rejects_a_p_that_does_not_divide_the_budget():
    with pytest.raises(ValueError, match='M·P'):
        pass1.Pass1Log(_hand_prefill(), torch.zeros(1), t_end=T0 + 2, **{**HAND, 'p_diag': (3, 4)})


def test_constructor_rejects_an_eligible_page_past_the_prefill():
    with pytest.raises(ValueError, match='prefill'):
        pass1.Pass1Log(_hand_prefill(), torch.zeros(1), t_end=T0 + 8, **HAND)


def test_step_ranks_with_the_weights_it_is_given_and_summary_skips_nan():
    w = torch.zeros(2, 1, T0 + 1)
    w[0, 0, 5] = w[1, 0, 0] = 1.0                         # head 0 on page A; head 1 all on the sink: no eligible mass
    log = _hand_steps((w, None))
    a = log.arrays()
    assert np.isnan(a['oracle_recall'][0, 0]).all()       # head 1's recall is 0 / 0; the dense q would have given 0.5
    assert a['pooled_mass'][0, 0] == pytest.approx([1.0, 0.0], abs=1e-6)   # head 0's mass, on A, which Axis 1 skips
    s = log.summary()
    assert s['nan_oracle_recall'] == 2 and s['nan_pooled_mass'] == 0
    assert s['oracle_recall_min'] == pytest.approx(1.0)   # step 1 alone
    assert all(np.isfinite(x) for x in s.values())


def test_step_rejects_a_cache_with_no_eligible_page():
    pre = _hand_prefill()
    log = pass1.Pass1Log(pre, torch.zeros(1), t_end=T0 + 1, **{**HAND, 'w_recent': 28})   # (32 - 28) // 4 = 1: none
    k = torch.zeros(2, T0 + 1, D)
    with pytest.raises(ValueError, match='no eligible page'):
        log.step(3, torch.zeros(2, D), k, k, 1.0)


def test_tightness_bins_a_gap_and_counts_a_negative():
    # one KV head, one query head; page 1 holds e_2 and e_3 on different tokens, so q = 1.5 (e_2 + e_3) has box bound 3
    # against an exact max of 1.5: an unrotated gap of 1.5, in bin [1, 10^0.25). A key planted in page 3's post-RoPE copy
    # (its box stays 0) sits 1.5 above the bound: a negative.
    kp = torch.zeros(1, T0, D)
    kp[0, 4, 2] = kp[0, 5, 3] = 1.0
    pre = arms.Prefill(None, {3: kp}, {3: torch.zeros(1, T0, D)}, T0)
    log = pass1.Pass1Log(pre, torch.zeros(1), t_end=T0 + 1, **{**HAND, 'n_kv': 1, 'M': 1, 'p_diag': (4,), 'm_curve': (1,)})
    log.k_post[3][0, 2, 0, 2] = 1.0
    q = torch.zeros(1, D)
    q[0, 2] = q[0, 3] = 1.5
    k = torch.zeros(1, T0 + 1, D)
    k[:, :T0] = kp
    log.step(3, q, k, k, 1.0)
    a = log.arrays()
    j = int(np.searchsorted(a['tight_edges'], 1.5, side='right')) - 1
    assert a['tight_edges'][j] == 1.0 and j == 13
    unrot = np.zeros(len(a['tight_edges']), dtype=np.int64)
    unrot[0], unrot[j] = 4, 1                             # 6 eligible pages: 4 exact, 1 gap, 1 negative
    assert a['tight_hist'][0, 1].tolist() == unrot.tolist() and a['tight_neg'][0].tolist() == [0, 1]
    assert a['tight_hist'][0, 0, 0] == 6 and a['tight_min'][0].tolist() == pytest.approx([0.0, -1.5])


def test_e1_hands_the_logger_its_softmax_weights(tiny):
    model, tokens, pre = tiny

    class Spy:
        def __init__(self):
            self.ws = []

        def step(self, layer, q, k, v, scale, w=None):
            self.ws.append(None if w is None else tuple(w.shape))

    spy = Spy()
    arms.decode(model, pre, tokens, 2, arms.ARMS['E1'], logger=spy, **SMALL)
    g = TINY['num_attention_heads'] // TINY['num_key_value_heads']
    assert spy.ws == [(TINY['num_key_value_heads'], g, TT0 + 1)] * 2 + [(TINY['num_key_value_heads'], g, TT0 + 2)] * 2


# The tiny model: sink 64 so every P in P_DIAG divides it. At T = 401-408 the eligible pages are 4-22 (P = 16, 19 pages),
# 2-10 (P = 32) and 1-4 (P = 64).
SMALL = dict(P=16, sink=64, w_recent=32)
TT0, STEPS = 400, 8


@pytest.fixture(scope='module')
def tiny():
    model = tiny_model(seed=5)
    tokens = torch.randint(0, 512, (TT0 + STEPS,), generator=torch.Generator().manual_seed(3))
    return model, tokens, arms.prefill(model, tokens, TT0)


def _run(tiny, M, **kw):
    model, tokens, pre = tiny
    cfg = model.config
    log = pass1.Pass1Log(pre, rope.inv_freq(cfg), t_end=TT0 + STEPS, M=M, n_kv=cfg.num_key_value_heads,
                         scale=cfg.head_dim ** -0.5, **SMALL, **kw)
    res = arms.decode(model, pre, tokens, STEPS, arms.ARMS['E1'], M=M, logger=log, **SMALL)
    return log, res


@pytest.fixture(scope='module')
def small(tiny):
    return _run(tiny, 4, m_curve=(4, 16))


@pytest.fixture(scope='module')
def full(tiny):
    return _run(tiny, 32, m_curve=(32, 64))


def test_a_decode_run_fills_every_array_with_finite_values(small):
    log, res = small
    a = log.arrays()
    assert a['layers'].tolist() == [3, 7] and res.logits.shape[0] == STEPS
    for name, x in a.items():
        assert np.isfinite(x).all(), name
    for name in ('oracle_recall', 'axis1_recall', 'max_recall', 'selfnorm_recall', 'pooled_mass', 'gran_kv_oracle',
                 'gran_kv_axis1', 'gran_token'):
        assert a[name].shape == (STEPS, 2, 2), name
        assert ((a[name] >= 0) & (a[name] <= 1 + 1e-6)).all(), name
    assert a['misses'].shape == a['reuse'].shape == (STEPS, 2, 2)
    assert a['rho'].shape == (STEPS, 2)
    assert a['axis1_ids'].shape == a['oracle_missed_ids'].shape == (STEPS, 2, 4)
    assert a['pdiag_recall'].shape == (STEPS, 2, 3, 2) and a['pdiag_misses'].shape == (STEPS, 2, 3)
    nb = a['tight_edges'].shape[0]
    assert a['tight_hist'].shape == (2, 2, nb) and a['tight_neg'].shape == a['tight_min'].shape == (2, 2)
    # every (step, query head, eligible page) lands in a bin or the negative count
    assert (a['tight_hist'].sum(-1) + a['tight_neg'] == STEPS * TINY['num_attention_heads'] * 19).all()
    assert all(np.isfinite(v) for v in log.summary().values())


def test_oracle_carries_at_least_axis1s_head_summed_mass(small):
    a = small[0].arrays()
    assert (a['pooled_mass'][..., 0] >= a['pooled_mass'][..., 1] - 1e-6).all()
    assert (a['pooled_mass'][..., 0] > a['pooled_mass'][..., 1] + 1e-3).any()   # M = 4 of 19: the two differ somewhere


def test_bound_tightness_has_no_negatives_on_the_tiny_models_keys(small):
    a = small[0].arrays()
    assert (a['tight_neg'] == 0).all() and (a['tight_min'] >= 0).all()


def test_p_diagnostic_at_equal_m_p_and_its_own_buffers(small):
    a = small[0].arrays()
    assert a['p_diag'].tolist() == [16, 32, 64] and (a['p_diag'] * a['m_diag'] == 4 * 16).all()
    j = a['p_diag'].tolist().index(16)                    # P = 16, M = 4 is the Axis 1 selection itself
    assert np.array_equal(a['pdiag_recall'][:, :, j], a['axis1_recall'])
    assert np.array_equal(a['pdiag_misses'][:, :, j], a['misses'][:, :, 0])
    assert (a['pdiag_misses'][0] == -1).all() and (a['pdiag_misses'][1:] >= 0).all()
    assert (a['pdiag_misses'][1:] <= a['m_diag']).all()


def test_selected_ids_are_ascending_eligible_page_ids(small):
    a = small[0].arrays()
    ids = a['axis1_ids']
    assert (ids >= 4).all() and (ids <= 22).all() and (np.diff(ids, axis=-1) > 0).all()
    missed = a['oracle_missed_ids']
    valid = missed >= 0
    assert ((missed == -1) | ((missed >= 4) & (missed <= 22))).all()
    assert (np.sort(valid, axis=-1)[..., ::-1] == valid).all()          # padding only at the end
    for s, ly in zip(*np.nonzero(valid.any(-1)), strict=True):
        assert not np.isin(missed[s, ly][valid[s, ly]], ids[s, ly]).any()  # Oracle pages Axis 1 did not select


def test_m_covering_every_eligible_page_gives_recall_one_and_no_misses(full):
    log, _ = full
    a = log.arrays()
    for name in ('oracle_recall', 'axis1_recall', 'max_recall', 'selfnorm_recall', 'pooled_mass', 'gran_kv_oracle',
                 'gran_kv_axis1', 'gran_token', 'pdiag_recall'):
        assert np.allclose(a[name], 1.0, atol=1e-6), name
    assert (a['misses'][1:] == 0).all() and (a['reuse'][1:] == 1).all() and (a['pdiag_misses'][1:] == 0).all()
    assert (a['oracle_missed_ids'] == -1).all()
    for s in range(STEPS):                                # 19 eligible pages of M = 32: the rest is padding
        n = pages.layout(TT0 + 1 + s, SMALL['w_recent'], SMALL['P'], SMALL['sink'])[0].numel()
        assert (a['axis1_ids'][s, :, :n] >= 0).all() and (a['axis1_ids'][s, :, n:] == -1).all()


def test_the_selectors_and_granularities_are_logged_apart(small):
    a = small[0].arrays()
    pairs = [('max_recall', 'axis1_recall'), ('selfnorm_recall', 'axis1_recall'), ('gran_kv_oracle', 'gran_kv_axis1'),
             ('gran_kv_oracle', 'gran_token'), ('gran_kv_axis1', 'gran_token')]
    for x, y in pairs:                                    # M = 4 of 19: each pair differs on some step
        assert (np.abs(a[x] - a[y]) > 1e-3).any(), (x, y)
