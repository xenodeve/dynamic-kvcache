"""#113: A12's refinements A15-A18, A19 (the budget diagnostic), A20 (the residual refine, Amendment 1) and E2 (the floor)
behind the ablation seam; their memory (ram_frac, the ring's vram, mem_total) and the registered readout.

The arms run on the CPU tiny model at small P / sink / W_recent (test_ablation's SMALL); the code is the same at the plan's
values, which the budget and memory tests use."""
import json
import math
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
    assert schema.ABLATION_ARMS[-15:-8] == NEW and ablation.ORDER == schema.ABLATION_ARMS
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
    assert {a: c for a, c in ablation.RING_C.items() if a not in ablation.NEW_131 + ablation.NEW_132} == dict(
        A12=48, A15=48, A16=48, A17=48, A18=48, A19=144, A20=48)                       # A19's ring x3; #131's at 64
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



# --- the readout (#113's reading rule with Amendment 1, #116) -------------------------------------------------------------

DEC_T, CTX_T = 125_000, 80_000
ALL = ('E1b', 'E2', 'A12', 'A15', 'A16', 'A17', 'A18', 'A19', 'A20')


def _summary(i, kl, T, mem=None, ring=None):
    return dict(pool='longbench2', id=str(i), window_start=T - 512, window_end=T, kl_mean=dict(kl), kl_p99=dict(kl), a3_M=40,
                a3_share=None, invariants=dict(finite=True, kl_nonneg=True, steps=True, partition=True),
                harness_commit='abc', card='A100', build='4B bf16 · HF transformers · A100',
                vram_frac={a: 0.25 for a in kl}, vram_frac_128k={a: 0.25 for a in kl},
                vram_frac_cache={a: {str(c): 0.25 for c in schema.CACHE_C} for a in schema.SEL_ARMS if a in kl},
                vram_frac_cache_128k={a: {str(c): 0.25 for c in schema.CACHE_C} for a in schema.SEL_ARMS if a in kl},
                ram_frac={a: 0.3 for a in kl}, mem_total={a: (mem or {}).get(a, 0.55) for a in kl},
                ssd_frac={a: 0.3 for a in kl}, mem_total_nvme={a: 0.25 for a in kl},
                vram_frac_ring={a: (ring or {}).get(a, 0.24) for a in schema.RING_ARMS if a in kl},
                **{k: 1.0 for a in schema.CHURN_ARMS if a in kl for k in schema.churn_keys(a)})


def _rows(kl=None, mem=None, ring=None, n_dec=9, n_ctx=9, arms_=ALL):
    """n_dec decision rows then n_ctx context rows; kl: {arm: f(i)} over the defaults E1b 0.01, E2 0.4, A12 1.0, A19 0.7,
    and every candidate 1.5 (a loss to A12) unless given."""
    base = dict(E1b=lambda i: 0.01, E2=lambda i: 0.4, A12=lambda i: 1.0, A19=lambda i: 0.7)
    f = {**{a: (lambda i: 1.5) for a in arms_}, **base, **(kl or {})}
    return [schema.validate_ablation(_summary(i, {a: float(f[a](i)) for a in arms_}, DEC_T if i < n_dec else CTX_T, mem,
                                              ring)) for i in range(n_dec + n_ctx)]


def _ring(rows, misses=None):
    """{ring arm: [per-question mean ring misses, page-equivalents]} aligned with rows (default 1.0, under every G1)."""
    return {a: [float((misses or {}).get(a, 1.0)) if a in r['kl_mean'] else None for r in rows] for a in schema.RING_ARMS
            if any(a in r['kl_mean'] for r in rows)}


def _report(rows, ring=None):
    cache = {'A12': {c: [1.0] * len(rows) for c in schema.CACHE_C}}
    rep = ablation.build_report(rows, cache, None, ring if ring is not None else _ring(rows))
    return rep['verdict_113'], ablation.table(rep), rep


def _wins(k, good=0.5, bad=1.5):
    return lambda i: good if i < k else bad


def test_a_candidate_is_adopted_on_13_wins_vs_a12_and_cut_past_5_losses():
    v, out, _ = _report(_rows(dict(A15=_wins(13), A16=_wins(12), A17=_wins(12, bad=1.0))))
    a = v['arms']
    assert (a['A15']['wins'], a['A15']['rule_2a'], a['A15']['adopted']) == (13, True, True)
    assert (a['A16']['wins'], a['A16']['losses'], a['A16']['adopted'], a['A16']['cut']) == (12, 6, False, 'cut')
    assert (a['A17']['wins'], a['A17']['ties'], a['A17']['cut'], a['A17']['adopted']) == (12, 6, 'open', False)
    assert a['A15']['cut'] == 'decided' and v['adopted'] == ['A15']
    assert 'A15 rule 2a: 13 wins of 18 vs A12 (>= 13) met' in out and 'A16' in out and 'cut' in out


def test_a20_is_adopted_when_not_worse_without_a_win_count():
    kl = dict(A20=lambda i: 1.05 if i % 3 else 0.97)                 # 12 losses at +5%: median ratio 1.05 but 12 losses
    v, *_ = _report(_rows(kl))
    assert v['arms']['A20']['losses'] == 12 and v['arms']['A20']['adopted'] is False and v['arms']['A20']['cut'] == 'cut'
    kl = dict(A20=lambda i: 1.08 if i < 5 else 0.99)                 # 5 losses, median ratio 0.99
    v, out, _ = _report(_rows(kl))
    a = v['arms']['A20']
    assert (a['losses'], a['wins'], a['rule_2c'], a['adopted']) == (5, 13, True, True)
    assert 'A20 rule 2c' in out and '<= 5 losses' in out and '<= 1.1' in out
    kl = dict(A20=lambda i: 1.2 if i < 13 else 0.9)                  # 13 losses: not worse fails on the losses first
    assert _report(_rows(kl))[0]['arms']['A20']['adopted'] is False
    a = _report(_rows(dict(A20=lambda i: 1.12)))[0]['arms']['A20']                # ratio 1.12 > 1.10 (and 18 losses)
    assert a['ratio_a12_median'] == pytest.approx(1.12) and a['rule_2c'] is False


def test_rule_3_reads_ring_misses_and_vram_on_the_decision_bin_at_each_arms_g1():
    rows = _rows(dict(A15=_wins(18), A16=_wins(18), A20=lambda i: 1.0))
    miss = dict(A15=ablation.g1('A15') + 0.01, A16=5.0, A20=ablation.g1('A20') - 0.01)   # A20's G1 is 8.59, not 5.05
    v, out, _ = _report(rows, _ring(rows, miss))
    a = v['arms']
    assert a['A15']['rule_2a'] and not a['A15']['misses_met'] and not a['A15']['adopted']
    assert a['A16']['misses_met'] and a['A16']['adopted']
    assert a['A20']['misses_met'] and a['A20']['g1'] == pytest.approx(ablation.g1('A20')) and 7.0 < a['A20']['misses_median']
    rows = _rows(dict(A16=_wins(18)), ring=dict(A16=ablation.Q4_FRAC))
    a = _report(rows)[0]['arms']['A16']
    assert a['vram_max'] == ablation.Q4_FRAC and not a['vram_met'] and not a['adopted']


def test_the_worth_it_bar_reads_kl_vs_e2_mem_total_and_vram_for_a12_and_each_adopted_arm():
    rows = _rows(dict(A15=_wins(18, good=0.55), A16=_wins(18, good=0.7)), mem=dict(A12=0.77, A15=0.55, A16=0.77))
    v, out, _ = _report(rows)
    b = v['bar']
    assert set(b) == {'A12', 'A15', 'A16'}                            # A12 and the adopted arms only
    assert b['A12']['ratio_e2_median'] == pytest.approx(2.5) and not b['A12']['met']          # 1.0 / 0.4
    assert b['A15']['ratio_e2_median'] == pytest.approx(1.375) and b['A15']['met']            # 0.55 / 0.4, mem 0.55
    assert b['A16']['ratio_e2_median'] == pytest.approx(1.75) and not b['A16']['met']
    assert b['A16']['mem_total_max'] == 0.77 and not b['A16']['mem_met']
    assert 'A16 on the RAM tier: better than A12, not worth its memory' in out
    assert 'A15 meets the bar' in out


def test_the_bar_reads_mem_total_on_the_decision_bin_only():
    rows = _rows(dict(A15=_wins(18, good=0.5)))
    for r in rows[9:]:
        r['mem_total']['A15'] = 0.9                                   # context rows over the bar: not read
    assert _report(rows)[0]['bar']['A15']['met']
    rows[0]['mem_total']['A15'] = 0.61
    assert not _report(rows)[0]['bar']['A15']['met']


def test_rule_4_takes_the_lowest_kl_and_within_5_percent_the_lowest_mem_total():
    rows = _rows(dict(A15=_wins(18, good=0.50), A17=_wins(18, good=0.52), A18=_wins(18, good=0.60)),
                 mem=dict(A15=0.59, A17=0.56, A18=0.50))
    v, out, _ = _report(rows)
    assert v['adopted'] == ['A15', 'A17', 'A18']
    assert v['rule4'] == dict(best='A15', within_5pct=['A15', 'A17'], winner='A17')   # 0.52 <= 1.05 x 0.50; 0.60 is not
    assert v['design'] == 'A17'                                                      # every one meets the bar here
    assert 'rule 4: lowest median KL / A12 A15' in out and 'winner A17' in out


def test_the_design_is_the_lowest_kl_among_arms_meeting_the_bar_116():
    rows = _rows(dict(A15=_wins(18, good=0.3)), mem=dict(A15=0.8, A12=0.55))
    for r in rows:
        r['kl_mean']['E2'] = 0.9                                      # A12 / E2 = 1.11: A12 meets the bar
    v, out, _ = _report(rows)
    assert v['adopted'] == ['A15'] and not v['bar']['A15']['met'] and v['bar']['A12']['met']
    assert v['design'] == 'A12' and 'design (#116' in out
    rows = _rows(dict(A15=_wins(4)))
    v, out, _ = _report(rows)
    assert v['adopted'] == [] and v['design'] is None and 'no arm meets the bar' in out


def test_the_noise_floor_is_read_against_a12_and_distrusts_arms_within_2x():
    rows = _rows(dict(E1b=lambda i: 0.35, A15=_wins(18, good=0.6), A16=_wins(18, good=0.2)))
    v, out, _ = _report(rows)
    assert v['noise_floor']['tripped'] and v['noise_floor']['ratio'] == pytest.approx(0.35)
    assert not v['arms']['A15']['trusted'] and not v['arms']['A15']['adopted']          # 0.6 within 2x of A12's 1.0
    assert v['arms']['A16']['trusted'] and v['arms']['A16']['adopted']                  # 0.2: beyond 2x
    assert 'noise floor' in out and 'not trusted' in out


def test_the_diagnostics_headroom_and_budget_share_per_bin():
    kl = dict(E2=lambda i: 0.2 if i < 9 else 0.5, A19=lambda i: 0.6 if i < 9 else 0.9)
    v, out, _ = _report(_rows(kl))
    d = v['diagnostics']
    assert d['decision']['h'] == pytest.approx(0.8) and d['decision']['b'] == pytest.approx(0.5)   # (1-.6)/(1-.2)
    assert d['decision']['selection'] == pytest.approx(0.5)
    assert d['context']['h'] == pytest.approx(0.5) and d['context']['b'] == pytest.approx(0.2)     # (1-.9)/(1-.5)
    assert d['all']['n'] == 18 and 'headroom h' in out and 'budget share b' in out


def test_the_budget_share_skips_a_row_whose_a12_equals_e2():
    kl = dict(E2=lambda i: 1.0 if i == 0 else 0.2)
    d = _report(_rows(kl))[0]['diagnostics']['decision']
    assert d['n'] == 9 and d['n_b'] == 8 and math.isfinite(d['b'])


def test_the_table_has_kl_vs_e2_and_mem_total_for_every_arm():
    v, out, rep = _report(_rows(dict(A15=_wins(13))))
    for a in ALL:
        assert re.search(rf'^{a}\s', out, re.M), a
    assert 'KL/E2 med' in out and 'mem_total' in out
    assert v['arms']['A15']['ratio_e2_median'] == pytest.approx(1.25)                  # 13 x 0.5 / 0.4, 5 x 1.5 / 0.4
    assert v['table']['E2']['ratio_e2_median'] == 1.0 and v['table']['A12']['mem_total_max'] == 0.55


def test_every_candidate_cut_or_decided_lets_the_run_stop():
    rows = _rows(dict(A15=_wins(13), A16=_wins(3), A17=_wins(3), A18=_wins(3), A20=_wins(3)))
    v, out, _ = _report(rows)
    assert v['can_stop'] and 'every candidate cut or decided: the run can stop' in out
    rows = _rows(dict(A15=_wins(13), A16=_wins(3), A17=_wins(3), A18=_wins(3), A20=lambda i: 1.0))
    assert not _report(rows)[0]['can_stop']                                         # A20 open (0 losses)


def test_an_arm_cut_from_later_rows_is_read_on_the_rows_it_ran():
    rows = _rows(dict(A16=_wins(0)))
    for r in rows[8:]:                                                  # --arms cut after 8 rows
        for k in ('kl_mean', 'kl_p99', 'vram_frac', 'vram_frac_128k', 'ram_frac', 'mem_total', 'vram_frac_ring'):
            r[k].pop('A16')
        for k in schema.churn_keys('A16'):
            r.pop(k)
    v, out, rep = _report(rows)
    assert v['arms']['A16']['n'] == 8 and v['arms']['A16']['losses'] == 8 and v['arms']['A16']['cut'] == 'cut'
    assert 'A16' in rep.get('dropped', {})


def test_the_113_report_end_to_end_reads_the_ring_from_the_selection_logs(tmp_path):
    rows = _rows(dict(A15=_wins(13)), n_dec=2, n_ctx=1)
    d = tmp_path / 'abl'
    d.mkdir()
    steps, layers = 4, 2
    for r in rows:
        (d / f"longbench2-{r['id']}.json").write_text(json.dumps(r))
        logs = {}
        for a in set(schema.SEL_ARMS + schema.RING_ARMS) & set(r['kl_mean']):
            m = ablation.budget(a, DEC_T, W_RECENT)
            sel = np.tile(np.arange(m, dtype=np.int16), (steps, layers, 1))
            sel[2:] += m                                                # a new set at step 2: m misses there
            logs[f'sel_{a}'] = sel
        np.savez_compressed(d / f"longbench2-{r['id']}.npz", kl=np.zeros(1), **logs)
    rep = ablation.write_report(d, tmp_path / 'rep')
    v = rep['verdict_113']
    assert v['arms']['A15']['misses_median'] == pytest.approx(32 / 3)              # steps 1-3: 0, 32, 0 pages
    assert v['arms']['A16']['misses_median'] == pytest.approx(512 / 3 / 16)        # units / 16: page-equivalent bytes
    assert v['table']['A19']['misses_median'] == pytest.approx(96 / 3)                 # A19 read as context
    assert json.loads((tmp_path / 'rep' / 'report.json').read_text())['verdict_113']['adopted'] == v['adopted']
    assert 'verdict_108' not in rep and 'verdict' not in rep


def test_a_108_style_report_is_unchanged_by_113():
    rows = _rows(arms_=('E1b', 'A12'))
    for r in rows:
        r['kl_mean']['E3S'] = r['kl_p99']['E3S'] = 2.0
        for k in ('vram_frac', 'vram_frac_128k', 'ram_frac', 'mem_total'):
            r[k]['E3S'] = 0.25
    rep = ablation.build_report(rows, {'A12': {c: [1.0] * 18 for c in schema.CACHE_C}}, None)
    assert 'verdict_108' in rep and 'verdict_113' not in rep


# --- Amendment 2: the NVMe tier --------------------------------------------------------------------------------------------

def test_the_nvme_tier_moves_the_refine_copy_to_ssd_and_keeps_a_32_mib_bounce_buffer_in_ram():
    T, kw = 131_072, dict(w_recent=W_RECENT)
    kv_bf16 = T * 8 * 4 * 256 * 2 * 2                                    # bf16 K + V bytes, 8 full layers: 4 GiB here
    assert ablation.KV_BYTES_BF16_PER_TOKEN == 32_768 and ablation.BOUNCE_BYTES == 32 * 2 ** 20
    assert ablation.bounce_frac('A12', T, M, **kw) == pytest.approx(32 * 2 ** 20 / kv_bf16)
    assert ablation.ssd_frac('A12', T, M, **kw) == pytest.approx(ablation.ram_frac('A12', T, M, **kw))   # the same copy
    assert ablation.ssd_frac('A12', T, M, **kw) == pytest.approx(8.5 / 16, abs=0.01)
    assert ablation.ssd_frac('A20', T, M, **kw) == pytest.approx(5 / 16, abs=0.01)
    assert ablation.mem_total_nvme('A12', T, M, **kw) == pytest.approx(ablation.vram_frac_ring('A12', T, M, **kw)
                                                                       + 32 * 2 ** 20 / kv_bf16)
    for name in ('E2', 'E1b'):                                          # no refine copy: no SSD, no bounce buffer
        m = ablation.budget(name, T, W_RECENT)
        assert ablation.ssd_frac(name, T, m, **kw) == ablation.bounce_frac(name, T, m, **kw) == 0.0
        assert ablation.mem_total_nvme(name, T, m, **kw) == ablation.mem_total(name, T, m, **kw)


def test_the_summary_records_both_tiers(tiny):
    model, tokens, _ = tiny
    s, _ = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                 small=RUN_SMALL, names=('E2', 'A12', 'A20'))
    schema.validate_ablation(s)
    assert set(s['ssd_frac']) == set(s['mem_total_nvme']) == {'E2', 'A12', 'A20'}
    assert s['ssd_frac']['A12'] == s['ram_frac']['A12'] and s['mem_total_nvme']['E2'] == s['mem_total']['E2']
    assert s['mem_total_nvme']['A12'] == pytest.approx(s['vram_frac_ring']['A12'] + 32 * 2 ** 20 / (32_768 * 264))
    bad = {**s, 'mem_total_nvme': {'E2': 0.5}}
    with pytest.raises(ValueError):
        schema.validate_ablation(bad)


def _nvme(rows, mem=None):
    for r in rows:
        for a in r['kl_mean']:
            r['ssd_frac'][a] = r['ram_frac'][a]
            r['mem_total_nvme'][a] = (mem or {}).get(a, 0.25)
    return rows


def test_the_bar_is_read_on_both_tiers():
    # A12 / E2 = 1.11 (E2 0.9); RAM tier mem 0.77 > 0.60 misses the bar; NVMe tier mem 0.25 meets it
    rows = _nvme(_rows(dict(E2=lambda i: 0.9)), mem=dict(A12=0.25))
    for r in rows:
        r['mem_total']['A12'] = 0.77
    v, out, _ = _report(rows)
    b = v['bar']['A12']
    assert not b['met'] and b['nvme']['met'] and b['nvme']['mem_total_max'] == 0.25
    assert v['design'] is None and v['design_nvme'] == 'A12'
    assert 'NVMe tier' in out and 'RAM tier' in out


def test_the_io_bytes_per_token_are_ring_misses_times_refine_bytes_times_8_layers():
    rows = _nvme(_rows(dict(A16=_wins(18), A20=lambda i: 1.0)))
    v, out, _ = _report(rows, _ring(rows, dict(A12=2.0, A16=2.0, A20=2.0)))
    t = v['table']
    assert t['A12']['io_bytes_per_token'] == pytest.approx(2.0 * 139_264 * 8)
    assert t['A16']['io_bytes_per_token'] == pytest.approx(2.0 * 139_264 * 8)          # page-equivalent misses, equal bytes
    assert t['A20']['io_bytes_per_token'] == pytest.approx(2.0 * 81_920 * 8)
    assert t['E2']['io_bytes_per_token'] is None and 'io B/token' in out


def test_the_readout_says_what_this_round_cannot_claim():
    out = _report(_nvme(_rows()))[1]
    for s in ('decode latency', 'prefetch', 'SSD write cost', 'not measured'):
        assert s in out, s


# --- Amendment 3: tail I/O, 4 KiB alignment, RAM-cache sizing --------------------------------------------------------------

def test_read_units_round_up_to_4_kib_sectors():
    assert ablation.read_unit_bytes('A12') == ablation.read_unit_bytes_4k('A12') == 139_264         # 34 sectors
    assert ablation.read_unit_bytes('A20') == ablation.read_unit_bytes_4k('A20') == 81_920          # 20 sectors, no scale
    assert ablation.RES_BITS == 5 and ablation.PAGE_BYTES_RES5 == 4_096 * 20
    assert ablation.read_unit_bytes('A16') == 8_704 and ablation.read_unit_bytes_4k('A16') == 12_288   # +41%
    assert ablation.units_per_page('A16') == 16 and ablation.units_per_page('A12') == 1


def _cycle(m, steps=9, layers=2, sets=3):
    """Pages cycling through `sets` disjoint sets of m: an LRU of < 2m misses every step, of >= sets*m only the cold ones."""
    return np.stack([np.tile(np.arange(m, dtype=np.int16) + (t % sets) * m, (layers, 1)) for t in range(steps)])


def test_one_questions_ring_io_has_the_tail_and_the_ram_cache_sizes():
    q = ablation.ring_io_question('A12', _cycle(32))
    assert q['misses'] == 32.0                                               # C = 48 holds 1.5 sets: 32 misses every step
    assert q['p95'] == q['p99'] == 32 * 139_264                              # per layer-step bytes
    assert set(q['ram']) == {80, 144, 208}
    r = q['ram'][80]                                                         # C = 128 holds all 3 sets: steps 1, 2 cold
    assert r['misses'] == pytest.approx(2 * 32 / 8) and r['p95'] == 32 * 139_264
    q16 = ablation.ring_io_question('A16', _cycle(512))                       # 512 units = 32 page-equivalents
    assert q16['misses'] == pytest.approx(32.0) and q16['p95'] == 512 * 8_704
    assert 'A19' not in ablation.RAM_CACHE_ARMS and ablation.ring_io_question('A19', _cycle(96))['ram'] is None


def _io(rows, p95=1e6, p99=2e6):
    q = dict(misses=1.0, p95=p95, p99=p99, ram={R: dict(misses=0.5, p95=p95 / 2) for R in ablation.RAM_R})
    return {a: [dict(q, ram=None if a not in ablation.RAM_CACHE_ARMS else q['ram']) if a in r['kl_mean'] else None
                for r in rows] for a in schema.RING_ARMS}


def test_the_readout_reports_the_tail_the_4k_bytes_and_the_ram_cache():
    rows = _rows()
    rep = ablation.build_report(rows, {'A12': {c: [1.0] * len(rows) for c in schema.CACHE_C}}, None,
                                _ring(rows, dict(A16=2.0)), _io(rows))
    v, out = rep['verdict_113'], ablation.table(rep)
    t = v['table']
    assert t['A12']['io_p95'] == dict(decision=1e6, context=1e6) and t['A12']['io_p99']['decision'] == 2e6
    assert t['A16']['io_bytes_per_token_4k'] == pytest.approx(2.0 * 16 * 12_288 * 8)
    assert t['A12']['io_bytes_per_token_4k'] == t['A12']['io_bytes_per_token']
    rc = t['A20']['ram_cache'][80]
    assert (rc['C'], rc['misses_median'], rc['io_p95_median']) == (128, 0.5, 5e5)
    for form, n_pages in (('exclusive', 80), ('inclusive', 128)):
        assert rc[form]['ram_bytes'] == n_pages * 81_920 * 8
        assert rc[form]['mem_total_nvme'] == pytest.approx(0.25 + n_pages * 81_920 * 8 / (32_768 * DEC_T))
    assert t['A19']['ram_cache'] is None and t['E2']['io_p95'] is None
    for s in ('p95', 'p99', '4 KiB', 'R = 80', 'inclusive LRU', 'exclusive (victim)', 'inclusive 128 Pages'):
        assert s in out, s


def test_the_113_report_end_to_end_reads_the_tail_from_the_selection_logs(tmp_path):
    rows = _rows(n_dec=2, n_ctx=1)
    d = tmp_path / 'abl'
    d.mkdir()
    for r in rows:
        (d / f"longbench2-{r['id']}.json").write_text(json.dumps(r))
        logs = {f'sel_{a}': _cycle(ablation.budget(a, DEC_T, W_RECENT))
                for a in set(schema.SEL_ARMS + schema.RING_ARMS) & set(r['kl_mean'])}
        np.savez_compressed(d / f"longbench2-{r['id']}.npz", kl=np.zeros(1), **logs)
    t = ablation.write_report(d, tmp_path / 'rep')['verdict_113']['table']
    assert t['A12']['io_p95']['decision'] == 32 * 139_264 and t['A20']['io_p99']['context'] == 32 * 81_920
    assert t['A12']['ram_cache'][80]['misses_median'] == pytest.approx(8.0)


def test_the_ram_cache_holds_r_pages_exclusive_or_48_plus_r_inclusive():
    # Amendment 3 correction: a victim (exclusive) RAM cache holds R Pages, an inclusive one 48 + R; both send the misses of
    # an LRU of 48 + R to NVMe. Bytes x 8 full-attention layers, at the arm's refine Page.
    for R in ablation.RAM_R:
        assert ablation.ram_cache_bytes('A12', R, 'exclusive') == R * 139_264 * 8
        assert ablation.ram_cache_bytes('A12', R, 'inclusive') == (48 + R) * 139_264 * 8
        assert ablation.ram_cache_bytes('A20', R, 'exclusive') == R * 81_920 * 8
        assert ablation.ram_cache_bytes('A20', R, 'inclusive') == (48 + R) * 81_920 * 8


def test_a_113_report_without_a12_is_refused():
    rows = _rows(arms_=('E2', 'E1b', 'A15'))
    with pytest.raises(ValueError, match='A12'):
        ablation.build_report(rows, {}, None, {})
