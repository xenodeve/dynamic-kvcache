"""#133 Step 1: the per-step logs KV-ECC's analysis reads, carried on #131's run. For every arm: S2 per step (logit_1 -
logit_2, p_1, p_1 - p_2, replay._kl_flip_s2's). For every unit arm (A16 and #131's): S1, the final pass's mass on the
eligible units not refined, per query head; and each KV head's top 2x-budget units by the selection mass, so a 2x budget
can be simulated. None of it changes an arm's attention, KL or readout.

The tiny model at small P / sink / W_recent: 2 KV heads of 4 query heads, 12 units (6 a KV head), 16-token units."""
import numpy as np
import pytest
import torch

from phase1a import ablation
from phase1a.tiny import tiny_model

T0, STEPS = 240, 24
RUN_SMALL = dict(P=16, sink=16, w_recent=32, M=3, steps=24)   # A16's budget 12 units, 6 a KV head
ARMS = ('E2S', 'E3S', 'A16', 'A16L', 'A16R', 'A16LR')
UNIT_ARMS = ('A16', 'A16L', 'A16R', 'A16LR')
RC = dict(A16=3, A16L=3, A16R=3, A16LR=3)


@pytest.fixture(scope='module')
def tiny():
    model = tiny_model(seed=5)
    tokens = torch.randint(0, 512, (T0 + STEPS,), generator=torch.Generator().manual_seed(3))
    return model, tokens


def _row(ws, we, qid='7'):
    return dict(pool='longbench2', id=qid, half='dev', rank=0, stratum='gate', window_start=ws, window_end=we,
                l_bin='<16K', ngram8_ratio=0.9, exercised_1024=True, exercised_512=True, tok='x.npy')


def _run(tiny, **kw):
    model, tokens = tiny
    return ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                 small=RUN_SMALL, names=ablation._arms(','.join(ARMS)), ring_c=RC, **kw)


@pytest.fixture(scope='module')
def logged(tiny):
    return _run(tiny)


def test_s2_is_logged_per_step_for_every_arm(logged):
    _, arr = logged
    for a in ARMS:
        s2 = arr[f's2_{a}']
        assert s2.shape == (3, STEPS) and s2.dtype == np.float32, a
        gap, p1, dp = s2
        assert (gap >= 0).all() and ((p1 > 0) & (p1 <= 1)).all() and ((dp >= 0) & (dp <= p1)).all()


def test_s1_is_the_unrefined_eligible_mass_per_query_head(logged):
    _, arr = logged
    for a in UNIT_ARMS:
        s1 = arr[f's1_{a}']
        assert s1.shape == (STEPS, arr[f'sel_{a}'].shape[1], 8) and s1.dtype == np.float32, a
        assert ((s1 >= 0) & (s1 <= 1 + 1e-6)).all()
    for a in ('A16L', 'A16LR'):              # a late unit is not refined: its mass is part of S1
        assert (arr[f's1_{a}'] >= arr[f'late_mass_{a}'] - 1e-6).all()
    assert (arr['s1_A16L'][0] > arr['s1_A16'][0]).all()          # step 0: A16L refines nothing, so S1 is all eligible mass
    assert 's1_E2S' not in arr and 'rank_ids_E3S' not in arr


def test_the_top_2x_budget_units_rank_the_selection_and_its_first_half_is_the_selection(logged):
    _, arr = logged
    for a in UNIT_ARMS:
        mass, ids, sel = arr[f'rank_mass_{a}'], arr[f'rank_ids_{a}'], arr[f'sel_{a}']
        steps, layers, _ = sel.shape
        assert mass.shape == ids.shape == (steps, layers, 2, 12), a          # [steps, layers, KV heads, 2 x 6 units]
        assert mass.dtype == np.float16 and ids.dtype == np.int16
        assert (np.diff(mass.astype(np.float32), axis=-1) <= 0).all()         # descending
        for t in range(steps):
            for ly in range(layers):
                keys = sel[t, ly].astype(np.int64)
                for h in range(2):
                    assert sorted(ids[t, ly, h, :6].tolist()) == sorted((keys[keys % 2 == h] // 2).tolist()), (a, t, ly)
                    assert len(set(ids[t, ly, h].tolist())) == 12


def test_logging_changes_no_kl_and_can_be_switched_off(tiny, logged):
    s_on, arr_on = logged
    s_off, arr_off = _run(tiny, log_133=False)
    np.testing.assert_array_equal(arr_on['kl'], arr_off['kl'])
    assert s_on == s_off
    for a in ARMS:
        np.testing.assert_array_equal(arr_on[f'late_{a}'] if f'late_{a}' in arr_on else 0,
                                      arr_off[f'late_{a}'] if f'late_{a}' in arr_off else 0)
    assert not [k for k in arr_off if k.startswith(('s1_', 's2_', 'rank_'))]


def test_the_plan_sized_rank_log_is_stated():
    # 512 steps x 8 layers x 4 KV heads x 256 units x (2 B mass + 2 B id) per unit arm and row, before compression
    assert ablation.rank_log_bytes(steps=512, layers=8, n_kv=4, k=256) == 512 * 8 * 4 * 256 * 4 == 16_777_216
    assert ablation.budget('A16', 125_000, 1_024) // 4 * 2 == 256
