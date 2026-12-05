"""#113: A12's refinements A15-A18, A19 (the budget diagnostic), A20 (the residual refine, Amendment 1) and E2 (the floor)
behind the ablation seam; their memory (ram_frac, the ring's vram, mem_total) and the registered readout.

The arms run on the CPU tiny model at small P / sink / W_recent (test_ablation's SMALL); the code is the same at the plan's
values, which the budget and memory tests use."""
import re

import numpy as np
import pytest
import torch

from phase1a import ablation, arms, pages, quant, rope, schema
from phase1a.constants import N_KV_HEADS, PAGE_BYTES_Q8_0, W_RECENT, M, P, g1_miss_budget
from phase1a.tiny import tiny_model

SMALL = dict(P=16, sink=16, w_recent=32)
T0, STEPS = 240, 24
RUN_SMALL = dict(P=16, sink=16, w_recent=32, M=3, steps=24)
NEW = ('E2', 'A15', 'A16', 'A17', 'A18', 'A19', 'A20')
RING = ('A12', 'A15', 'A16', 'A17', 'A18', 'A19', 'A20')


@pytest.fixture(scope='module')
def tiny():
    model = tiny_model(seed=5)
    tokens = torch.randint(0, 512, (T0 + STEPS,), generator=torch.Generator().manual_seed(3))
    return model, tokens, arms.prefill(model, tokens, T0)


def _logits(tiny, name, M=3, arm=None):
    model, tokens, pre = tiny
    a, att = ablation._arm(name) if arm is None else (arm, ablation.AblationAttention)
    return arms.decode(model, pre, tokens, STEPS, a, M=M, attention=att, **SMALL).logits


# --- the arm table ------------------------------------------------------------------------------------------------------------

def test_the_113_arms_are_known_in_order_and_each_is_a12_plus_one_change():
    assert schema.ABLATION_ARMS[-7:] == NEW and ablation.ORDER == schema.ABLATION_ARMS
    a12 = ablation.ABL['A12']
    assert (a12.select, a12.shadow, a12.refine, a12.cold) == ('mix', 'k3v3', 'q8_0', 'shadow')
    changed = {'A15': dict(rank='sv'), 'A16': dict(unit=16, per_head=True), 'A17': dict(shadow='k3v3h'),
               'A18': dict(shadow='k3v3c'), 'A19': {}, 'A20': dict(refine='res5')}
    for name, diff in changed.items():
        arm = ablation.ABL[name]
        assert arm == ablation.AblArm(name, **{**{f: getattr(a12, f) for f in ('cold', 'select', 'shadow', 'refine')},
                                              **diff}), name
    assert ablation._arm('E2') == (arms.ARMS['E2'], arms.ArmAttention) and arms.ARMS['E2'].kv == 'q8_0'
    assert ablation._arms('E2,E1b,A12,A15,A16,A17,A18,A19,A20') == ('E1b', 'A12', *NEW)


def test_the_budgets_at_the_plan_constants():
    b = {n: ablation.budget(n, 125_000, W_RECENT) for n in ('A12', 'A15', 'A16', 'A17', 'A18', 'A19', 'A20', 'E2')}
    assert b['A16'] == 32 * 64 * 4 // 16 == 512 and N_KV_HEADS == 4            # M_sub: equal bytes to A12's 32 pages
    assert b['A19'] == 3 * M == 96
    assert all(b[n] == M == 32 for n in ('A12', 'A15', 'A17', 'A18', 'A20'))
    assert ablation.RING_C == dict(A12=48, A15=48, A16=48, A17=48, A18=48, A19=144, A20=48)   # A19's ring x3
    assert ablation.ring_units('A16', P=P) == 16 * 48 == 768 and ablation.ring_units('A12', P=P) == 48
    assert ablation.ring_units('A19', P=P) == 144


# --- A15: the ranking multiplies at token level ---------------------------------------------------------------------------

def test_a15_ranks_by_the_token_level_product_of_probability_and_v_scale_before_summing():
    # two pages of 2 tokens, one KV head, one query head. Page 0: a = (0.6, 0), s_v = (0, 1); page 1: a = (0.1, 0.1),
    # s_v = (1, 1). Token level: page 0 sums 0, page 1 0.2 -> page 1. Summed first (sum a x sum s): 0.6 vs 0.4 -> page 0.
    w = torch.tensor([[0.6, 0.0, 0.1, 0.1]])
    s_v = torch.tensor([[0.0, 1.0, 1.0, 1.0]])
    ids = torch.tensor([0, 1])
    mass = ablation.sv_mass(w, s_v, ids, 2)
    torch.testing.assert_close(mass, torch.tensor([[0.0, 0.2]]))
    assert pages.oracle(mass, 1).tolist() == [1]
    assert pages.oracle(pages.page_mass(w, ids, 2), 1).tolist() == [0]                  # A12's mass picks the other page


def test_a15s_scale_is_each_query_heads_kv_heads_scale():
    w = torch.ones(4, 2)                                     # 4 query heads over 2 KV heads, 2 tokens, one page of 2
    s_v = torch.tensor([[1.0, 2.0], [10.0, 20.0]])
    torch.testing.assert_close(ablation.sv_mass(w, s_v, torch.tensor([0]), 2), torch.tensor([[3.0], [3.0], [30.0], [30.0]]))


def test_a15s_per_token_v_scale_is_quants_v3_token_scale_at_head_dim_256():
    v = torch.randn(2, 70, 256, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(ablation.v_token_scale(v, 3), quant.kivi_v_token_scale(v, 3), atol=1e-7, rtol=1e-6)


def test_a15_moves_the_logits_off_a12(tiny):
    assert not torch.equal(_logits(tiny, 'A15'), _logits(tiny, 'A12'))


# --- A16: per-KV-head units of 16 tokens -----------------------------------------------------------------------------------

def test_a16_selects_per_kv_head_on_its_query_groups_mass():
    # 2 KV heads, 2 query heads each, 4 units of 2 tokens: head 0's queries weigh unit 3, head 1's unit 0
    w = torch.zeros(4, 8)
    w[:2, 6:8] = 1.0
    w[2:, 0:2] = 1.0
    w[:, 2:4] = 0.1
    sel = ablation.unit_select(w, torch.arange(8), 2, 4, n_kv=2, per_head=True)
    assert sel.tolist() == [[1, 3], [0, 1]]                  # [n_kv, m / n_kv] unit columns, ascending per head
    assert ablation.unit_select(w, torch.arange(8), 2, 4, per_head=False).tolist() == [[0, 1, 2, 3]]   # one set, all heads


def test_a16s_unit_path_at_a_whole_page_with_all_head_selection_is_a12(tiny):
    # the unit path differs from A12 in exactly its two factors: at unit = P and one selection for every head it is A12
    same = ablation.AblArm('A16x', 'shadow', select='mix', shadow='k3v3', refine='q8_0', unit=SMALL['P'], per_head=False)
    torch.testing.assert_close(_logits(tiny, None, M=3, arm=same), _logits(tiny, 'A12', M=3), atol=1e-4, rtol=1e-4)


def test_a16_attends_each_kv_heads_own_units_at_q8_0_and_moves_the_logits(tiny):
    model, tokens, pre = tiny
    r = arms.decode(model, pre, tokens, STEPS, ablation.ABL['A16'], M=12, attention=ablation.AblationAttention, **SMALL)
    assert torch.isfinite(r.logits).all() and not torch.equal(r.logits, _logits(tiny, 'A12'))
    ly = min(r.selected)
    keys = np.array(r.selected[ly])                          # [steps, 12] keys unit_id * n_kv + head
    assert keys.shape == (STEPS, 12) and ((keys % 2) == 0).sum(1).tolist() == [6] * STEPS   # 6 units per KV head
    assert len({tuple(k) for k in keys}) >= 1


def test_a16_refuses_a_unit_budget_not_divisible_by_the_kv_heads(tiny):
    with pytest.raises(ValueError, match='KV heads'):
        _logits(tiny, 'A16', M=7)


# --- A17, A18: the shadows --------------------------------------------------------------------------------------------------

def test_a17s_shadow_rotates_v_only_and_a18s_clips_k_only():
    g = torch.Generator().manual_seed(4)
    k, v = torch.randn(2, 128, 256, generator=g), torch.randn(2, 128, 256, generator=g)
    k12, v12 = ablation.shadow_kv(k, v, 'k3v3', 64)
    k17, v17 = ablation.shadow_kv(k, v, 'k3v3h', 64)
    k18, v18 = ablation.shadow_kv(k, v, 'k3v3c', 64)
    assert torch.equal(k17, k12) and torch.equal(v17, quant.kivi_v_rot(v, 3)) and not torch.equal(v17, v12)
    assert torch.equal(v18, v12) and torch.equal(k18, quant.kivi_k_clip(k, 3, 64, 2.5))


def test_a17_on_the_tiny_model_sizes_its_hadamard_from_head_dim(tiny):
    lg = _logits(tiny, 'A17')
    assert torch.isfinite(lg).all() and not torch.equal(lg, _logits(tiny, 'A12'))


def test_a18_moves_the_logits_off_a12(tiny):
    assert not torch.equal(_logits(tiny, 'A18'), _logits(tiny, 'A12'))


# --- A19 --------------------------------------------------------------------------------------------------------------------

def test_a19_is_a12_at_three_times_the_budget(tiny):
    torch.testing.assert_close(_logits(tiny, 'A19', M=9), _logits(tiny, 'A12', M=9), atol=0, rtol=0)


# --- A20: the residual refine ----------------------------------------------------------------------------------------------

def test_a20s_refined_rows_are_the_shadow_plus_the_5_bit_residual(tiny):
    model, tokens, pre = tiny
    att = ablation.AblationAttention(ablation.ABL['A20'], pre, rope.inv_freq(model.config), t_end=T0 + STEPS, M=3,
                                    **SMALL)
    ly = min(pre.k_pre)
    k, v = (x[0].float() for x in (pre.cache.layers[ly].keys, pre.cache.layers[ly].values))
    kh, ks = quant.kivi_k_steps(k, 3, SMALL['P'])
    vh, vs = (t.reshape(v.shape) for t in quant.kivi_v_steps(v.reshape(-1, quant.G2), 3))
    torch.testing.assert_close(att.ref[ly][0], quant.residual_refine(k, kh, ks), atol=0, rtol=0)
    torch.testing.assert_close(att.ref[ly][1], quant.residual_refine(v, vh, vs), atol=0, rtol=0)
    assert ((att.ref[ly][1] - v).abs() <= vs.abs() / 64 * (1 + 1e-3) + 1e-6).all()
    assert torch.equal(att.sh[ly][0], kh) and torch.equal(att.sh[ly][1], vh)            # A12's shadow for the cold rows


def test_a20_is_closer_to_bf16_than_the_shadow_and_q8_0_order(tiny):
    model, tokens, pre = tiny
    ly = min(pre.k_pre)
    v = pre.cache.layers[ly].values[0].float()
    att = ablation.AblationAttention(ablation.ABL['A20'], pre, rope.inv_freq(model.config), t_end=T0 + STEPS, M=3,
                                    **SMALL)
    e20, e8, esh = ((x - v).abs().mean() for x in (att.ref[ly][1], quant.qdq(v, 'q8_0'), att.sh[ly][1]))
    assert e20 <= 2 * e8 and 8 * e20 < esh


def test_a20s_page_is_5_bits_and_its_g1_is_at_that_page():
    assert ablation.page_bytes('A20') == P * N_KV_HEADS * 2 * 256 * 5 // 8 == 81_920
    assert ablation.g1('A20') == pytest.approx(g1_miss_budget(81_920)) and ablation.g1('A20') > ablation.g1('A12')
    assert ablation.refine_bits('A20') == 5 and ablation.refine_bits('A12') == 8.5
    assert ablation.page_bytes('A16') == PAGE_BYTES_Q8_0                         # A16's misses read in page-equivalent bytes


# --- memory: ram_frac, the ring, mem_total --------------------------------------------------------------------------------

def _elig(T, w=W_RECENT, sink=64):
    ids, _ = pages.layout(T, w, P, sink)
    return len(ids) * P


@pytest.mark.parametrize('T', [80_000, 125_000, 131_072])
def test_ram_frac_is_the_refine_copy_of_every_eligible_token(T):
    e = _elig(T)
    kw = dict(w_recent=W_RECENT)
    assert ablation.ram_frac('A12', T, M, **kw) == pytest.approx(8.5 * e / (16 * T))
    assert ablation.ram_frac('A20', T, M, **kw) == pytest.approx(5 * e / (16 * T)) and ablation.ram_frac(
        'A20', T, M, **kw) <= 5 / 16                                              # 5/16 with no overhead: the scale is implied
    for name in ('E1b', 'E2', 'E3', 'E3S'):
        assert ablation.ram_frac(name, T, ablation.budget(name, T, W_RECENT), **kw) == 0.0


def test_the_ring_vram_and_mem_total_at_the_plan_constants():
    T, kw = 125_000, dict(w_recent=W_RECENT)
    e = _elig(T)
    exact = T - e

    def ring(bits_ring, c):
        return (16 * exact + 3.5 * e + bits_ring * c * P) / (16 * T)
    assert ablation.vram_frac_ring('A12', T, M, **kw) == pytest.approx(ring(8.5, 48))
    assert ablation.vram_frac_ring('A16', T, 512, **kw) == pytest.approx(ring(8.5, 48))              # equal bytes
    assert ablation.vram_frac_ring('A19', T, 96, **kw) == pytest.approx(ring(8.5, 144))
    assert ablation.vram_frac_ring('A20', T, M, **kw) == pytest.approx(ring(5, 48))                  # the ring holds r
    assert ablation.mem_total('A12', T, M, **kw) == pytest.approx(ring(8.5, 48) + 8.5 * e / (16 * T))
    assert ablation.mem_total('A20', T, M, **kw) == pytest.approx(ring(5, 48) + 5 * e / (16 * T))
    # Amendment 1's ~0.58 and ~0.80 assumed 0.27 of VRAM; the ring at C = 48 holds less (A12 0.239, A20 0.233 here)
    assert 0.50 < ablation.mem_total('A20', T, M, **kw) < 0.60 < ablation.mem_total('A12', T, M, **kw) < 0.82
    assert ablation.mem_total('E2', T, M, **kw) == pytest.approx(8.5 / 16)
    assert ablation.vram_frac('A16', T, 512, **kw) == pytest.approx(ablation.vram_frac('A12', T, 32, **kw))


# --- one question through every new arm -------------------------------------------------------------------------------------

def _row(ws, we, qid='7'):
    return dict(pool='longbench2', id=qid, half='dev', rank=0, stratum='gate', window_start=ws, window_end=we,
                l_bin='<16K', ngram8_ratio=0.9, exercised_1024=True, exercised_512=True, tok='x.npy')


def test_one_question_through_the_113_arms_records_memory_logs_and_seconds(tiny, capsys):
    model, tokens, _ = tiny
    names = ablation._arms('E2,E1b,A12,A15,A16,A17,A18,A19,A20')
    s, arr = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                   small=RUN_SMALL, names=names)
    schema.validate_ablation(s)
    assert all(s['invariants'].values()) and set(s['kl_mean']) == set(names)
    assert set(s['ram_frac']) == set(s['mem_total']) == set(names) and set(s['vram_frac_ring']) == set(RING)
    for n in RING:
        assert s['mem_total'][n] == pytest.approx(s['vram_frac_ring'][n] + s['ram_frac'][n])
        assert arr[f'sel_{n}'].shape[0] == 24
    assert s['mem_total']['E2'] == pytest.approx(8.5 / 16) and s['ram_frac']['E2'] == 0.0
    assert arr['sel_A19'].shape[-1] == 9 and arr['sel_A16'].shape[-1] == 12
    out = capsys.readouterr().out
    assert all(re.search(rf'^  {n} seconds=\d+\.\d$', out, re.M) for n in ('prefill', 'E1', *names)), out


def test_the_schema_requires_ram_frac_and_mem_total_per_arm_and_the_ring_per_ring_arm(tiny):
    model, tokens, _ = tiny
    s, _ = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                 small=RUN_SMALL, names=('E2', 'A12'))
    for k in ('ram_frac', 'mem_total', 'vram_frac_ring'):
        bad = {**s, k: {a: v for a, v in s[k].items() if a != 'A12'}}
        with pytest.raises(ValueError):
            schema.validate_ablation(bad)

