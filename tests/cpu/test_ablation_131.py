"""#131: A16 with the late refine (A16L), with A20's 5-bit residual (A16R) and both (A16LR); StrataFlux's Eq. 8 against one
mixed dense softmax; the readout verdict_131 (registered on the issue before any run).

The arms run on the CPU tiny model at small P / sink / W_recent (test_ablation's SMALL): 2 KV heads of 4 query heads, units
of 16 tokens = one page. A ring of C page-equivalents holds C·P·N_KV_HEADS / 16 = 4·C units, at the plan's N_KV_HEADS (as
budget counts A16's units), so 12 units (one step's) at C = 3."""
import dataclasses
import math
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from phase1a import ablation, arms, cache_sim, rope, schema
from phase1a.data import half_of
from phase1a.tiny import tiny_model

SMALL = dict(P=16, sink=16, w_recent=32)
T0, STEPS, M_UNITS = 240, 24, 12
RUN_SMALL = dict(P=16, sink=16, w_recent=32, M=3, steps=24)   # A16's budget: 3·16·N_KV_HEADS / 16 = 12 units
NEW = ('A16L', 'A16R', 'A16LR')
ARMS = ('E2', 'E3', 'E2S', 'E3S', 'A16', 'A16L', 'A16R', 'A16LR')   # pre-run amendment: E2 is the bar, E3 reported


@pytest.fixture(scope='module')
def tiny():
    model = tiny_model(seed=5)
    tokens = torch.randint(0, 512, (T0 + STEPS,), generator=torch.Generator().manual_seed(3))
    return model, tokens, arms.prefill(model, tokens, T0)


def _late(ring):
    return dataclasses.replace(ablation.ABL['A16L'], ring=ring)


# --- the arm table ------------------------------------------------------------------------------------------------------------

def test_the_131_arms_are_a16_plus_the_late_refine_the_residual_or_both():
    a16 = ablation.ABL['A16']
    assert ablation.ABL['A16L'] == dataclasses.replace(a16, name='A16L', late=True)
    assert ablation.ABL['A16R'] == dataclasses.replace(a16, name='A16R', refine='res5')
    assert ablation.ABL['A16LR'] == dataclasses.replace(a16, name='A16LR', refine='res5', late=True)
    assert a16.late is False and a16.ring is None
    assert schema.ABLATION_ARMS[-7:-4] == NEW and ablation.ORDER == schema.ABLATION_ARMS   # #132's four follow
    assert set(NEW) <= set(schema.RING_ARMS) and set(NEW) <= set(schema.CHURN_ARMS)
    assert schema.LATE_ARMS == ('A16L', 'A16LR') and not set(NEW) & set(schema.SEL_ARMS)
    assert ablation.ARMS_131 == ARMS and ablation.NEW_131 == NEW
    assert ablation.RING_C_131 == dict(A16=64, A16L=64, A16R=64, A16LR=64)
    assert all(ablation.ring_units(a, c=64) == 1_024 for a in ('A16',) + NEW)        # 1,024 units of 1 KV head x 16 tokens


def test_the_131_rows_are_the_15_dev_rows_113_ran():
    rows = ablation.DEV_ROWS_131
    assert len(rows) == len(set(rows)) == 15 and all(half_of(r) == 'dev' for r in rows)
    assert ablation.LOSSES_131 == 10 and ablation.BAR_E2 == 1.5 and ablation.A20_RATIO == 1.10


def test_a16r_and_a16lr_fetch_the_residual_page_and_hold_it_in_ram():
    # A16R's unit is A20's residual at equal units: 81,920 B a page-equivalent / 16 units = 5,120 B (8,192 B at 4 KiB)
    assert ablation.page_bytes('A16R') == ablation.page_bytes('A16LR') == ablation.PAGE_BYTES_RES5 == 81_920
    assert ablation.read_unit_bytes('A16R') == 5_120 and ablation.read_unit_bytes_4k('A16R') == 8_192
    assert ablation.read_unit_bytes('A16L') == ablation.read_unit_bytes('A16') == 8_704
    kw = dict(P=64, sink=64, w_recent=1_024)
    m = ablation.budget('A16R', 125_000, 1_024)
    assert ablation.ram_frac('A16R', 125_000, m, **kw) == pytest.approx(ablation.ram_frac('A20', 125_000, 32, **kw))


# --- the late refine (A16L): first selected, shadow on that step; from the ring, the refine on the next -----------------------

def _layer_call(tiny, arm, M=M_UNITS):
    """(attention, call): one full-attention layer's call on the prefill cache with one new key / value appended, a fixed
    query; each call is one decode step of that layer."""
    model, _, pre = tiny
    ly = min(pre.k_pre)
    att = ablation.AblationAttention(arm, pre, rope.inv_freq(model.config), t_end=T0 + STEPS, M=M, **SMALL)
    g = torch.Generator().manual_seed(11)
    k, v = pre.cache.layers[ly].keys, pre.cache.layers[ly].values
    n_kv, d = k.shape[1], k.shape[-1]
    key = torch.cat([k, torch.randn(1, n_kv, 1, d, generator=g)], 2)
    value = torch.cat([v, torch.randn(1, n_kv, 1, d, generator=g)], 2)
    q = torch.randn(1, 4 * n_kv, 1, d, generator=g) * 3
    mod = SimpleNamespace(layer_idx=ly)
    return att, ly, lambda: att(mod, q, key, value, None, scaling=d ** -0.5)[0][0, 0]


def test_a16l_attends_a_first_selected_unit_from_the_shadow_then_from_the_refine(tiny):
    late, ly, step = _layer_call(tiny, _late(64))
    _, _, a16 = _layer_call(tiny, ablation.ABL['A16'])
    _, _, shadow = _layer_call(tiny, ablation.AblArm('S', 'shadow', shadow='k3v3'), M=0)   # no unit refined: all shadow
    o0, o1 = step(), step()
    torch.testing.assert_close(o0, shadow(), atol=1e-5, rtol=1e-5)       # step 0: every selected unit late (an empty ring)
    torch.testing.assert_close(o1, a16(), atol=1e-5, rtol=1e-5)          # step 1: the same units, now in the ring at q8_0
    assert not torch.allclose(o0, o1, atol=1e-4)
    assert late.res.late[ly] == [M_UNITS, 0]
    m0, m1 = (np.array(x) for x in late.res.late_mass[ly])                 # per query head
    assert m0.shape == m1.shape == (8,) and (m1 == 0).all() and ((m0 > 0) & (m0 <= 1 + 1e-6)).all()


def test_a16l_marks_late_per_kv_head_a_unit_resident_for_one_head_and_late_for_the_other(tiny):
    a16, ly, a16_step = _layer_call(tiny, ablation.ABL['A16'])
    ref = a16_step()
    keys = a16.res.selected[ly][0].tolist()                              # unit·n_kv + head, sorted
    late, _, step = _layer_call(tiny, _late(64))
    late.ring[ly] = OrderedDict((k, None) for k in keys if k % 2 == 0)    # head 0's units resident, head 1's not
    _, _, shadow = _layer_call(tiny, ablation.AblArm('S', 'shadow', shadow='k3v3'), M=0)
    out, sh = step(), shadow()
    torch.testing.assert_close(out[:4], ref[:4], atol=1e-5, rtol=1e-5)  # KV head 0's query group: refined
    torch.testing.assert_close(out[4:], sh[4:], atol=1e-5, rtol=1e-5)   # KV head 1's: its units late, from the shadow
    assert late.res.late[ly] == [M_UNITS // 2]
    assert sorted(late.ring[ly]) == sorted(keys)                          # every selected unit entered the ring


def test_a16l_late_counts_are_the_lru_misses_of_its_own_selection_log_at_its_ring(tiny):
    model, tokens, pre = tiny
    got = {}
    for c in (3, 6):                                                      # 12 units (one step's) and 24 (every unit)
        r = arms.decode(model, pre, tokens, STEPS, _late(c), M=M_UNITS, attention=ablation.AblationAttention, **SMALL)
        late = ablation.late_arrays(r)[0]                                 # [steps, layers]
        sel = ablation.selection_array(r.selected, M_UNITS).astype(np.int64)
        np.testing.assert_array_equal(late, cache_sim.lru_misses(sel, 4 * c))
        assert (late[0] == M_UNITS).all()                                 # step 0: a cold ring, every unit late
        got[c] = late
    assert not np.array_equal(got[3], got[6])                            # the ring C reaches the attention


def test_a16l_refuses_no_ring_and_a_ring_smaller_than_a_step(tiny):
    model, tokens, pre = tiny
    with pytest.raises(ValueError, match='ring'):
        arms.decode(model, pre, tokens, 2, ablation.ABL['A16L'], M=M_UNITS, attention=ablation.AblationAttention, **SMALL)
    with pytest.raises(ValueError, match='ring'):
        arms.decode(model, pre, tokens, 2, _late(2), M=M_UNITS, attention=ablation.AblationAttention, **SMALL)


def test_a16r_moves_the_logits_off_a16_and_a16lr_starts_from_the_shadow(tiny):
    model, tokens, pre = tiny

    def run(arm):
        return arms.decode(model, pre, tokens, STEPS, arm, M=M_UNITS, attention=ablation.AblationAttention, **SMALL)
    a16, a16r = run(ablation.ABL['A16']).logits, run(ablation.ABL['A16R']).logits
    assert torch.isfinite(a16r).all() and not torch.equal(a16, a16r)
    lr = run(dataclasses.replace(ablation.ABL['A16LR'], ring=6))
    l_ = run(_late(6))
    torch.testing.assert_close(lr.logits[0], l_.logits[0], atol=1e-4, rtol=1e-4)   # step 0: both all-shadow
    assert not torch.allclose(lr.logits[1:], l_.logits[1:], atol=1e-4)


# --- one question through the 131 arms: the late logs, the schema -------------------------------------------------------------

def _row(ws, we, qid='7'):
    return dict(pool='longbench2', id=qid, half='dev', rank=0, stratum='gate', window_start=ws, window_end=we,
                l_bin='<16K', ngram8_ratio=0.9, exercised_1024=True, exercised_512=True, tok='x.npy')


def test_one_question_through_the_131_arms_logs_the_late_units_and_their_mass(tiny):
    model, tokens, _ = tiny
    rc = dict(A16=3, A16L=3, A16R=3, A16LR=3)
    s, arr = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                   small=RUN_SMALL, names=ablation._arms(','.join(ARMS)), ring_c=rc)
    schema.validate_ablation(s)
    assert all(s['invariants'].values()) and s['ring_c'] == rc
    assert set(s['late']) == {'A16L', 'A16LR'}
    for a in ('A16L', 'A16LR'):
        late, mass = arr[f'late_{a}'], arr[f'late_mass_{a}']
        assert late.shape == arr[f'sel_{a}'].shape[:2] and late.shape[0] == STEPS
        assert mass.shape == (*late.shape, 8)                              # [steps, layers, query heads]
        np.testing.assert_array_equal(late, cache_sim.lru_misses(arr[f'sel_{a}'].astype(np.int64), 12))
        e = s['late'][a]
        steps = late.sum(1) > 0
        kl = arr['kl'][list(arr['arms']).index(a)]
        assert e['steps'] == int(steps.sum()) and e['units_mean'] == pytest.approx(float(late.mean()))
        assert e['kl_late'] == pytest.approx(float(kl[steps].mean())) and e['kl_all'] == pytest.approx(float(kl.mean()))
        assert e['mass_median'] == pytest.approx(float(np.median(mass)))     # every (step, layer, query head) cell
        assert e['mass_p99'] == pytest.approx(float(np.percentile(mass, 99)))
        assert e['units_mean_1'] == pytest.approx(float(late[1:].mean()))    # from step 1: the cold step 0 left out
        assert e['mass_median_1'] == pytest.approx(float(np.median(mass[1:])))
        assert e['mass_p99_1'] == pytest.approx(float(np.percentile(mass[1:], 99)))
        assert ((mass >= 0) & (mass <= 1 + 1e-6)).all() and (mass[late == 0] == 0).all()
    assert 'late_A16' not in arr and 'late_A16R' not in arr


def test_the_schema_requires_the_late_logs_of_exactly_the_late_arms_that_ran(tiny):
    model, tokens, _ = tiny
    s, _ = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                 small=RUN_SMALL, names=('A16', 'A16L'), ring_c=dict(A16=3, A16L=3))
    for bad in ({k: v for k, v in s.items() if k != 'late'}, {**s, 'late': {}},
                {**s, 'late': {'A16L': {k: v for k, v in s['late']['A16L'].items() if k != 'mass_p99'}}}):
        with pytest.raises(ValueError, match='late'):
            schema.validate_ablation(bad)


# --- Eq. 8: the shadow softmax corrected on the refined rows equals one mixed dense softmax -----------------------------------

def _mixed(q, ks, vs, rows, kr, vr, scaling):
    idx = rows[..., None].expand(-1, -1, ks.shape[-1])
    return arms._dense(q, ks.scatter(1, idx, kr), vs.scatter(1, idx, vr), scaling)[0]


def _case(seed, n_kv=2, grp=4, T=400, R=24, d=32, q_scale=1.0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n_kv * grp, d, generator=g) * q_scale
    ks, vs = torch.randn(n_kv, T, d, generator=g), torch.randn(n_kv, T, d, generator=g)
    rows = torch.stack([torch.randperm(T, generator=g)[:R].sort().values for _ in range(n_kv)])
    kr = ks.gather(1, rows[..., None].expand(-1, -1, d)) + 0.3 * torch.randn(n_kv, R, d, generator=g)
    vr = vs.gather(1, rows[..., None].expand(-1, -1, d)) + 0.3 * torch.randn(n_kv, R, d, generator=g)
    return q, ks, vs, rows, kr, vr, d ** -0.5


def test_eq8_equals_the_mixed_dense_softmax_on_the_tiny_models_own_rows(tiny):
    # the tiny prefill's own K / V at one full layer, the k3v3 shadow everywhere, A16's q8_0 refine on 6 units per head
    model, _, pre = tiny
    ly = min(pre.k_pre)
    k, v = (x[0].float() for x in (pre.cache.layers[ly].keys, pre.cache.layers[ly].values))
    ks, vs = ablation.shadow_kv(k, v, 'k3v3', SMALL['P'])
    kq, vq = ablation.qdq(k, 'q8_0'), ablation.qdq(v, 'q8_0')
    rows = torch.stack([torch.arange(16, 112), torch.arange(96, 192)])    # 6 units of 16 tokens per KV head, overlapping
    idx = rows[..., None].expand(-1, -1, k.shape[-1])
    q = torch.randn(8, k.shape[-1], generator=torch.Generator().manual_seed(2)) * 4
    args = (q, ks, vs, rows, kq.gather(1, idx), vq.gather(1, idx), k.shape[-1] ** -0.5)
    torch.testing.assert_close(ablation.eq8(*args), _mixed(*args), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ablation.eq8(*args, direct=True), _mixed(*args), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('q_scale', [1.0, 30.0, 80.0])
def test_eq8_equals_the_mixed_dense_softmax_at_large_logits(q_scale):
    # q x 30 / x 80: logits far above 88, where exp overflows fp32 without one max shared by the shadow and refined logits
    args = _case(3, q_scale=q_scale)
    q, ks = args[0], args[1]
    logits = torch.einsum('grd,gtd->grt', q.view(2, 4, -1), ks) * args[-1]
    if q_scale > 1:
        assert logits.abs().max() > 88
    out = ablation.eq8(*args)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, _mixed(*args), atol=1e-5, rtol=1e-4)


def _cancelling(refine):
    """Each group's queries near one direction and its refined rows' shadow keys along it: the refined rows hold > 0.999 of
    the shadow mass (Z_s - sum over them of e^l_s cancels); the refine scales those keys (their logits) by `refine`."""
    q, ks, vs, rows, kr, vr, sc = _case(5)
    qg = q.view(2, 4, -1)
    q = (qg.mean(1, keepdim=True) + 0.2 * qg).reshape(8, -1)
    for g in range(2):
        ks[g, rows[g]] = q.view(2, 4, -1)[g].mean(0) * 20
    kr = ks.gather(1, rows[..., None].expand(-1, -1, ks.shape[-1])) * refine
    w = torch.softmax(torch.einsum('grd,gtd->grt', q.view(2, 4, -1), ks) * sc, -1)
    assert w.gather(2, rows[:, None, :].expand(-1, 4, -1)).sum(-1).min() > 0.999        # the case is the cancelling one
    return q, ks, vs, rows, kr, vr, sc


@pytest.mark.parametrize('refine', [0.9, 0.99, 1.0])
def test_eq8_holds_where_the_refined_rows_held_nearly_all_the_shadow_mass(refine):
    # a refine moving the logits by <= 10% (measured max abs error 2.6e-5 at x0.9, 1.6e-6 at x0.99): within 1e-4
    args = _cancelling(refine)
    err = (ablation.eq8(*args) - _mixed(*args)).abs().max().item()
    assert err < 1e-4, f'measured max abs error {err:.3g}'


def test_eq8_in_fp32_loses_the_output_where_the_refine_halves_the_logits_the_mass_sat_on():
    # a finding, not a tolerance: the subtraction leaves only rounding where the true remainder underflowed (measured 3e5);
    # the direct form (the non-refined rows summed, masked) is exact on the same case
    args = _cancelling(0.5)
    assert (ablation.eq8(*args) - _mixed(*args)).abs().max() > 1.0
    torch.testing.assert_close(ablation.eq8(*args, direct=True), _mixed(*args), atol=1e-5, rtol=1e-5)


def test_eq8s_two_swaps_are_both_needed():
    # mutants: the normaliser not swapped (Z_s kept), or the logits not updated (the refined V on the shadow logits)
    q, ks, vs, rows, kr, vr, sc = args = _case(7)
    want = _mixed(*args)
    qg = q.view(2, 4, -1)
    ls, lr = (torch.einsum('grd,gtd->grt', qg, x) * sc for x in (ks, kr))
    lsr = ls.gather(2, rows[:, None, :].expand(-1, 4, -1))
    m = ls.amax(-1, keepdim=True)
    es, er, esr = (ls - m).exp(), (lr - m).exp(), (lsr - m).exp()
    vsr = vs.gather(1, rows[..., None].expand(-1, -1, vs.shape[-1]))
    num = torch.einsum('grt,gtd->grd', es, vs) - torch.einsum('grt,gtd->grd', esr, vsr) + torch.einsum('grt,gtd->grd', er, vr)
    no_norm = (num / es.sum(-1, keepdim=True)).reshape(8, -1)
    num_s = torch.einsum('grt,gtd->grd', es, vs) - torch.einsum('grt,gtd->grd', esr, vsr) + torch.einsum('grt,gtd->grd', esr, vr)
    no_logits = (num_s / es.sum(-1, keepdim=True)).reshape(8, -1)
    for bad in (no_norm, no_logits):
        assert (bad - want).abs().max() > 1e-3
    torch.testing.assert_close(ablation.eq8(*args), want, atol=1e-5, rtol=1e-5)


# --- the readout (#131's rule, registered before any run) ---------------------------------------------------------------------

def _summary(qid, kl, late=None, rc=None):
    return dict(pool='longbench2', id=qid, half='dev', window_start=80_000 - 512, window_end=80_000, kl_mean=dict(kl),
                kl_p99=dict(kl), a3_M=40, a3_share=None,
                invariants=dict(finite=True, kl_nonneg=True, steps=True, partition=True),
                harness_commit='abc', card='A100', build='4B bf16 · HF transformers · A100',
                vram_frac={a: 0.25 for a in kl}, vram_frac_128k={a: 0.25 for a in kl}, vram_frac_cache={},
                vram_frac_cache_128k={}, ram_frac={a: 0.3 for a in kl}, mem_total={a: 0.55 for a in kl},
                ssd_frac={a: 0.3 for a in kl}, mem_total_nvme={a: 0.25 for a in kl},
                vram_frac_ring={a: 0.244 for a in schema.RING_ARMS if a in kl},
                ring_c={a: (rc or ablation.RING_C_131).get(a, 64) for a in schema.RING_ARMS if a in kl},
                late={a: {**dict(steps=512, units_mean=60.0, kl_late=kl[a], kl_all=kl[a], mass_median=0.02, mass_p99=0.2,
                                 units_mean_1=59.0, mass_median_1=0.02, mass_p99_1=0.2),
                         **(late or {})} for a in schema.LATE_ARMS if a in kl},
                **{k: 1.0 for a in schema.CHURN_ARMS if a in kl for k in schema.churn_keys(a)})


def _rows(kl=None, ids=None, arms_=ARMS, **kw):
    """Every arm 1.0 unless given ({arm: f(i)}): KL / E2 = KL / A16 = the arm's own KL."""
    f = {**{a: (lambda i: 1.0) for a in arms_}, **(kl or {})}
    ids = ablation.DEV_ROWS_131 if ids is None else ids
    return [schema.validate_ablation(_summary(q, {a: float(f[a](i)) for a in arms_}, **kw)) for i, q in enumerate(ids)]


def _split(k, worse, better=0.9):
    """k rows at `worse` (A16 wins them) and the rest at `better`."""
    return lambda i: worse if i < k else better


def test_l_is_met_at_its_three_bounds_and_not_one_past_any():
    v = ablation.verdict_131(_rows({'A16L': _split(10, 1.10)}), {})
    assert v['l']['ratio_a16_median'] == pytest.approx(1.10) and v['l']['a16_wins'] == 10 and v['l']['met']
    assert not ablation.verdict_131(_rows({'A16L': _split(11, 1.05)}), {})['l']['met']            # 11 A16 wins
    assert not ablation.verdict_131(_rows({'A16L': _split(8, 1.11)}), {})['l']['met']             # median 1.11
    v = ablation.verdict_131(_rows({'A16L': lambda i: 1.5, 'A16': lambda i: 1.5}), {})              # KL / E2 exactly 1.5
    assert v['l']['ratio_e2_median'] == pytest.approx(1.5) and v['l']['met']
    v = ablation.verdict_131(_rows({'A16L': lambda i: 1.51, 'A16': lambda i: 1.51}), {})
    assert v['l']['ratio_a16_median'] == pytest.approx(1.0) and not v['l']['met']                  # only E2's bar fails


def test_r_has_no_e2_bar_and_the_same_non_inferiority():
    v = ablation.verdict_131(_rows({'A16R': lambda i: 2.0, 'A16': lambda i: 2.0}), {})
    assert v['r']['ratio_e2_median'] == pytest.approx(2.0) and v['r']['met']
    assert ablation.verdict_131(_rows({'A16R': _split(10, 1.10)}), {})['r']['met']
    assert not ablation.verdict_131(_rows({'A16R': _split(11, 1.05)}), {})['r']['met']
    assert not ablation.verdict_131(_rows({'A16R': _split(8, 1.11)}), {})['r']['met']


def test_lr_is_read_only_when_l_and_r_both_pass_and_then_under_ls_rule():
    v = ablation.verdict_131(_rows({'A16L': _split(11, 1.05)}), {})
    assert v['lr'] is None and not v['l']['met'] and v['r']['met']
    v = ablation.verdict_131(_rows({'A16R': _split(11, 1.05)}), {})
    assert v['lr'] is None
    v = ablation.verdict_131(_rows({'A16LR': _split(11, 1.05)}), {})
    assert v['lr'] is not None and not v['lr']['met'] and v['lr']['a16_wins'] == 11
    v = ablation.verdict_131(_rows({'A16LR': lambda i: 1.6, 'A16': lambda i: 1.6}), {})
    assert v['lr'] is not None and not v['lr']['met']                                                # L's E2 bar applies


def test_the_readout_reports_the_sign_test_the_late_columns_and_the_memory():
    v = ablation.verdict_131(_rows({'A16L': _split(10, 1.10)}, late=dict(mass_median=0.03, mass_p99=0.4)), {})
    st = v['l']
    assert (st['a16_wins'], st['a16_losses'], st['ties']) == (10, 5, 0) and 0 < st['p_a16_beats'] < 1
    lt = v['table']['A16L']['late']
    assert lt['mass_median'] == pytest.approx(0.03) and lt['mass_p99'] == pytest.approx(0.4)
    assert lt['units_mean_1_median'] == pytest.approx(59.0) and lt['mass_p99_1'] == pytest.approx(0.2)
    assert lt['kl_late_median'] == pytest.approx(1.10) and lt['steps_median'] == 512
    for a in ARMS:
        t = v['table'][a]
        assert {'kl_median', 'ratio_e2_median', 'ratio_e3_median', 'ratio_e2s_median', 'ratio_a16_median', 'flip_rate_median',
                'vram_max', 'mem_total_max', 'mem_total_nvme_max', 'ssd_frac_max', 'io_bytes_per_token',
                'io_bytes_per_token_4k'} <= set(t), a
    assert v['table']['A16L']['vram_max'] == pytest.approx(0.244) and v['table']['E2']['vram_max'] == pytest.approx(0.25)
    assert v['table']['A16']['flip_rate_median'] is None                                    # rows without flip_rate
    assert v['table']['A16']['late'] is None and v['n'] == 15 and v['note'] == ''


def test_the_readout_keeps_its_bars_below_15_rows():
    v = ablation.verdict_131(_rows({'A16L': _split(10, 1.10)}, ids=ablation.DEV_ROWS_131[:12]), {})
    assert v['n'] == 12 and '15' in v['note'] and v['l']['met'] and v['losses_bar'] == 10


@pytest.mark.parametrize('bad, match', [
    (lambda: _rows(ids=('0' * 24,) + ablation.DEV_ROWS_131[1:]), 'dev rows'),
    (lambda: _rows(arms_=('E2', 'E3', 'E2S', 'A16', 'A16L', 'A16R', 'A16LR')), 'E3S'),
    (lambda: _rows(arms_=('E3', 'E2S', 'E3S', 'A16', 'A16L', 'A16R', 'A16LR')), "'E2'"),
    (lambda: _rows(rc=dict(A16=48)), 'ring C')])
def test_the_readout_refuses_rows_that_are_not_131s(bad, match):
    with pytest.raises(ValueError, match=match):
        ablation.verdict_131(bad(), {})


def test_build_report_reads_131s_rows_with_verdict_131_not_121s():
    rows = _rows({'A16L': _split(10, 1.10)})
    ring = {a: [1.0] * len(rows) for a in schema.RING_ARMS if a in rows[0]['kl_mean']}
    rep = ablation.build_report(rows, {}, None, ring)
    assert 'verdict_131' in rep and 'verdict_121' not in rep and rep['verdict_131']['l']['met']
    text = ablation.table(rep)
    assert '#131 readout' in text and 'L (A16L' in text and 'LR' in text
    assert not math.isnan(rep['verdict_131']['table']['A16L']['io_bytes_per_token'])


def test_run_and_the_report_on_the_tiny_model_read_131s_rows_from_their_npz(tiny, tmp_path, monkeypatch):
    # the real path end to end: run writes the rows and npz, write_report reads sel_<arm> through ring_io at the recorded
    # C and serialises verdict_131. The tiny row's id is #131's first, so the row guard passes.
    model, tokens, _ = tiny
    rc = dict(A16=3, A16L=3, A16R=3, A16LR=3)
    row = _row(240, 264, qid=ablation.DEV_ROWS_131[0])
    ablation.run(model, [row], lambda r: tokens, tmp_path / 'abl', w_recent=1024, card='cpu', commit='abc', build='tiny',
                 small=RUN_SMALL, names=ablation._arms(','.join(ARMS)), ring_c=rc)
    monkeypatch.setattr(ablation, 'RING_C_131', rc)                       # the tiny run's C, not the plan's 64
    rep = ablation.write_report(tmp_path / 'abl', tmp_path / 'rep')
    v = rep['verdict_131']
    assert v['n'] == 1 and '15' in v['note'] and v['table']['A16L']['misses_median'] is not None
    assert v['table']['A16L']['io_bytes_per_token'] is not None and v['table']['A16L']['late']['steps_median'] > 0
    assert (tmp_path / 'rep' / 'report.json').exists() and '#131 readout' in ablation.table(rep)


# --- #135: the plain dense E2 and E3 beside #131's arms, and every arm's top-1 flip rate (reported, never gated) --------------

def test_standard_135_reports_a16_and_its_variants_over_e2_and_e3():
    # the pre-run amendment made E2 the gate's bar, so its presence is required; E3 and standard_135 stay reported only
    more = _rows({'A16L': _split(10, 1.10), 'E2': lambda i: 0.8, 'E3': lambda i: 3.0})
    ring = {a: [1.0] * 15 for a in schema.RING_ARMS if a in more[0]['kl_mean']}
    rep = ablation.build_report(more, {}, None, ring)
    assert rep['verdict_131'] == ablation.verdict_131(more, ring)
    std = rep['standard_135']
    assert std['A16']['ratio_e2_median'] == pytest.approx(1 / 0.8) and std['A16']['ratio_e3_median'] == pytest.approx(1 / 3)
    assert std['A16L']['ratio_e2_median'] == pytest.approx(np.median([x / 0.8 for x in [1.10] * 10 + [0.9] * 5]))
    assert set(std) == set(ablation.UNIT_ARMS_131)
    assert '#135' in ablation.table(rep)


def test_the_flip_rate_is_recorded_per_arm_and_reported_per_question(tiny):
    model, tokens, _ = tiny
    s, arr = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                   small=RUN_SMALL, names=('E2', 'E3', 'A16'), ring_c=dict(A16=3))
    assert set(s['flip_rate']) == {'E2', 'E3', 'A16'} and all(0 <= v <= 1 for v in s['flip_rate'].values())
    rows = _rows({'A16L': _split(10, 1.10)})
    for i, r in enumerate(rows):
        r['flip_rate'] = {a: i / 100 for a in r['kl_mean']}
        schema.validate_ablation(r)
    rep = ablation.build_report(rows, {}, None, {a: [1.0] * 15 for a in schema.RING_ARMS if a in rows[0]['kl_mean']})
    fr = rep['flip_rate']
    assert set(fr) == set(ARMS) and fr['A16']['per_question'][rows[3]['id']] == pytest.approx(0.03)
    assert fr['A16']['median'] == pytest.approx(0.07)
    with pytest.raises(ValueError, match='flip_rate'):
        schema.validate_ablation({**rows[0], 'flip_rate': {'A16': 0.1}})


# --- the pre-run amendment (developer, 2026-12-06; docs/measurement-strictness.md): the common convention is primary -------

def test_the_e2_bar_is_plain_q8_0_and_e2s_is_only_the_secondary_bar_reported():
    # E2S far below E2 (so KL / E2S = 10) does not move the verdict; E2 does
    v = ablation.verdict_131(_rows({'E2S': lambda i: 0.1}), {})
    assert v['l']['met'] and v['l']['ratio_e2s_median'] == pytest.approx(10.0) and v['l']['ratio_e2_median'] == 1.0
    assert v['lr']['met'] and v['lr']['ratio_e2s_median'] == pytest.approx(10.0)
    v = ablation.verdict_131(_rows({'E2': lambda i: 0.5}), {})                    # KL / E2 = 2 > 1.5
    assert not v['l']['e2_met'] and not v['l']['met'] and v['r']['met'] and v['lr'] is None
    assert ablation.BAR_E2 == 1.5


def test_e3_and_the_flip_rate_are_reported_and_do_not_move_the_verdict():
    base = _rows({'A16L': _split(10, 1.10)})
    ring = {a: [1.0] * 15 for a in schema.RING_ARMS if a in base[0]['kl_mean']}
    more = _rows({'A16L': _split(10, 1.10), 'E3': lambda i: 3.0})
    for i, r in enumerate(more):
        r['flip_rate'] = {a: i / 100 for a in r['kl_mean']}
    v, w = ablation.verdict_131(base, ring), ablation.verdict_131(more, ring)
    assert {k: w[k] for k in ('l', 'r', 'lr')} == {k: v[k] for k in ('l', 'r', 'lr')}
    assert w['table']['A16']['ratio_e3_median'] == pytest.approx(1 / 3) and w['table']['A16']['flip_rate_median'] == 0.07
    text = ablation.table(ablation.build_report(more, {}, None, ring))
    assert 'KL / E2 ' in text and 'KL/E3' in text and 'flip' in text and 'VRAM' in text


# --- the pre-run amendment, item 2: StrataFlux's KL over the reference's top 1,024 tokens plus one "other" bucket ------------

def test_kl_topk_matches_hand_computed_values():
    p = torch.tensor([[0.5, 0.3, 0.1, 0.06, 0.04], [0.7, 0.12, 0.08, 0.05, 0.05]], dtype=torch.float64)
    q = torch.tensor([[0.4, 0.4, 0.1, 0.05, 0.05], [0.6, 0.2, 0.1, 0.05, 0.05]], dtype=torch.float64)
    got = ablation.kl_topk(p.log(), q.log() + 3.0, k=2)          # the arm's logits need not be normalised
    # step 0: the reference's top 2 are tokens 0 and 1, "other" holds 0.2 under both
    want0 = 0.5 * math.log(0.5 / 0.4) + 0.3 * math.log(0.3 / 0.4) + 0.2 * math.log(0.2 / 0.2)
    # step 1: tokens 0 and 1, "other" 0.18 under the reference and 0.2 under the arm
    want1 = 0.7 * math.log(0.7 / 0.6) + 0.12 * math.log(0.12 / 0.2) + 0.18 * math.log(0.18 / 0.2)
    assert got.tolist() == pytest.approx([want0, want1], rel=1e-6)
    assert want0 == pytest.approx(0.025267154, rel=1e-6) and want1 == pytest.approx(0.02764152, rel=1e-5)
    full = (p * (p.log() - q.log())).sum(-1)
    torch.testing.assert_close(ablation.kl_topk(p.log(), q.log(), k=5), full.float(), rtol=1e-6, atol=1e-9)
    assert (ablation.kl_topk(p.log(), q.log(), k=2) <= full.float() + 1e-7).all()      # bucketing never raises the KL
    assert ablation.TOPK_SF == 1024


def test_the_top1024_kl_is_recorded_per_arm_and_reported_not_gated(tiny):
    model, tokens, _ = tiny
    s, _ = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                 small=RUN_SMALL, names=('E2', 'A16'), ring_c=dict(A16=3))
    assert set(s['kl_top1024']) == {'E2', 'A16'}
    assert all(0 <= s['kl_top1024'][a] <= s['kl_mean'][a] + 1e-7 for a in ('E2', 'A16'))
    base = _rows({'A16L': _split(10, 1.10)})
    ring = {a: [1.0] * 15 for a in schema.RING_ARMS if a in base[0]['kl_mean']}
    more = _rows({'A16L': _split(10, 1.10)})
    for i, r in enumerate(more):
        r['kl_top1024'] = {a: 10.0 + i for a in r['kl_mean']}
        schema.validate_ablation(r)
    v, w = ablation.verdict_131(base, ring), ablation.verdict_131(more, ring)
    assert {k: w[k] for k in ('l', 'r', 'lr')} == {k: v[k] for k in ('l', 'r', 'lr')}
    assert w['table']['A16']['kl_top1024_median'] == 17.0 and v['table']['A16']['kl_top1024_median'] is None
    rep = ablation.build_report(more, {}, None, ring)
    assert rep['kl_top1024']['A16']['per_question'][more[2]['id']] == 12.0 and 'top-1024' in ablation.table(rep)
    with pytest.raises(ValueError, match='kl_top1024'):
        schema.validate_ablation({**more[0], 'kl_top1024': {'A16': 0.1}})


# --- review of PR #134 (pre-existing): the bf16 reference's log-probs are renormalised before the KL -------------------------

def test_kl_flip_s2_renormalises_a_reference_whose_exp_does_not_sum_to_one():
    from phase1a.replay import _kl_flip_s2
    g = torch.Generator().manual_seed(11)
    lp = torch.log_softmax(torch.randn(5, 300, generator=g, dtype=torch.float64), -1)
    arm = torch.randn(5, 300, generator=g, dtype=torch.float64)
    off = lp + 3.6e-5                                   # exp sums to about 1 + 3.6e-5, the offset the review measured on CPU
    kl, flip, s2 = _kl_flip_s2(lp, arm)
    kl_off, flip_off, s2_off = _kl_flip_s2(off, arm)
    torch.testing.assert_close(kl_off, kl, rtol=1e-6, atol=1e-9)
    assert torch.equal(flip_off, flip) and torch.equal(s2_off, s2)
    assert (kl >= 0).all()


def test_run_question_logs_the_references_normalisation_gap(tiny, capsys):
    model, tokens, _ = tiny
    s, _ = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                 small=RUN_SMALL, names=('E2',))
    line = [x for x in capsys.readouterr().out.splitlines() if 'lp1 normalisation' in x]
    assert len(line) == 1 and float(line[0].split('max |sum(exp(lp1)) - 1| ')[1].split()[0]) >= 0


def test_a_readout_below_15_rows_is_marked_partial():
    v = ablation.verdict_131(_rows({'A16L': _split(10, 1.10)}, ids=ablation.DEV_ROWS_131[:12]), {})
    assert v['partial'] is True and 'PARTIAL' in '\n'.join(ablation._lines_131(v))
    v = ablation.verdict_131(_rows({'A16L': _split(10, 1.10)}), {})
    assert v['partial'] is False and 'PARTIAL' not in '\n'.join(ablation._lines_131(v))


def test_the_readme_names_e2_and_e3_as_the_primary_comparators():
    text = (Path(__file__).resolve().parents[2] / 'colab' / 'README.md').read_text(encoding='utf-8')
    assert '- **Comparators:** A16, E2S and E3S.' not in text
    assert '- **Comparators:** A16; E2 (plain q8_0) and E3 (plain q4_0) are primary' in text
