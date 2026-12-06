"""The root-cause ablation (#99, registered on #48): arms A1-A5 behind the ArmAttention seam, the CLI and its report.

Small P / sink / W_recent so a 300-token tiny trace has eligible pages; the code is the same at the plan's values."""
import json
import math
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from phase1a import ablation, arms, foveated, pages, quant, replay, rope, schema
from phase1a.constants import STOP_EXIT, W_RECENT
from phase1a.quant import qdq
from phase1a.tiny import tiny_config, tiny_model

SMALL = dict(P=16, sink=16, w_recent=32)
T0, STEPS = 240, 24
RUN_SMALL = dict(P=16, sink=16, w_recent=32, M=3, steps=24)


@pytest.fixture(scope='module')
def tiny():
    model = tiny_model(seed=5)
    tokens = torch.randint(0, 512, (T0 + STEPS,), generator=torch.Generator().manual_seed(3))
    return model, tokens, arms.prefill(model, tokens, T0)


def _decode(tiny, arm, **kw):
    model, tokens, pre = tiny
    return arms.decode(model, pre, tokens, STEPS, arm, **{**SMALL, **kw})


def _abl(tiny, name, M):
    return _decode(tiny, ablation.ABL[name], M=M, attention=ablation.AblationAttention).logits


# --- the seam: E1-E7 unchanged ---------------------------------------------------------------------------------------------

def _decode_before_the_hook(model, pre, tokens, steps, arm, **kw):
    """arms.decode's body at a9e3797, before the hook: ArmAttention constructed directly."""
    import copy

    from phase1a.replay_attn import register_attention, unregister_attention
    att = arms.ArmAttention(arm, pre, rope.inv_freq(model.config), t_end=pre.t0 + steps, check=True, keep_kv=False,
                            logger=None, **kw)
    name = register_attention(att)
    old = model.config._attn_implementation
    model.config._attn_implementation = name
    cache = copy.deepcopy(pre.cache)
    out = []
    try:
        with torch.no_grad():
            for i in range(steps):
                o = model(tokens[None, pre.t0 + i:pre.t0 + i + 1], past_key_values=cache, use_cache=True)
                out.append(o.logits[0, -1].float())
    finally:
        model.config._attn_implementation = old
        unregister_attention(name)
    return torch.stack(out)


@pytest.mark.parametrize('name', list(arms.ARMS))
def test_the_hooked_decode_equals_the_pre_hook_decode_for_every_existing_arm(tiny, name):
    model, tokens, pre = tiny
    want = _decode_before_the_hook(model, pre, tokens, STEPS, arms.ARMS[name], M=3, **SMALL)
    assert torch.equal(_decode(tiny, arms.ARMS[name], M=3).logits, want)


def test_the_hook_constructs_the_given_class_with_decodes_arguments(tiny):
    seen = []

    class Spy(arms.ArmAttention):
        def __init__(self, arm, pre, inv, **kw):
            seen.append((arm.name, kw))
            super().__init__(arm, pre, inv, **kw)
    _decode(tiny, arms.ARMS['E4'], M=3, attention=Spy)
    assert seen == [('E4', dict(t_end=T0 + STEPS, P=16, sink=16, w_recent=32, M=3, check=True, keep_kv=False,
                                logger=None))]


# --- the arms ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', ['A1', 'A2'])
def test_a_subset_arm_selecting_every_eligible_token_equals_dense(tiny, name):
    dense = _decode(tiny, arms.ARMS['E1']).logits
    assert torch.allclose(_abl(tiny, name, 10_000), dense, atol=2e-4)


@pytest.mark.parametrize('name', ['A4', 'A5'])
def test_a4_and_a5_with_every_page_selected_equal_e4(tiny, name):
    e4 = _decode(tiny, arms.ARMS['E4'], M=10_000).logits
    assert torch.allclose(_abl(tiny, name, 10_000), e4, atol=2e-4)


@pytest.mark.parametrize('name, m', [('A1', 48), ('A2', 3), ('A4', 2), ('A5', 2)])
def test_each_ablation_arm_at_a_small_budget_moves_the_logits_but_stays_close(tiny, name, m):
    dense = _decode(tiny, arms.ARMS['E1']).logits
    d = (_abl(tiny, name, m) - dense).abs().max()
    assert 0 < d < 5


def test_a2_with_whole_page_chunks_is_e4(tiny):
    """At P 16 an A2 chunk is a whole page: the subset path must then reproduce E4 (a cross-check of that path)."""
    e4 = _decode(tiny, arms.ARMS['E4'], M=3).logits
    assert torch.allclose(_abl(tiny, 'A2', 3), e4, atol=1e-4)


SUB = dict(P=64, sink=64, w_recent=32)          # 2 eligible pages of 64: A2's 16-token chunks split pages


def test_a2_selects_sub_pages_that_split_a_page(tiny):
    dense = _decode(tiny, arms.ARMS['E1'], **SUB).logits
    e4 = _decode(tiny, arms.ARMS['E4'], M=1, **SUB).logits
    a2 = _decode(tiny, ablation.ABL['A2'], M=3, attention=ablation.AblationAttention, **SUB).logits
    assert not torch.allclose(a2, e4, atol=1e-4) and not torch.allclose(a2, dense, atol=1e-4)
    full = _decode(tiny, ablation.ABL['A2'], M=10_000, attention=ablation.AblationAttention, **SUB).logits
    assert torch.allclose(full, dense, atol=2e-4)


def test_a1_differs_from_e4_at_the_same_token_budget(tiny):
    """Token-level selection is a different arm from page-level selection, not E4 again."""
    e4 = _decode(tiny, arms.ARMS['E4'], M=3).logits
    assert not torch.allclose(_abl(tiny, 'A1', 3 * SMALL['P']), e4, atol=1e-4)


def test_a4_with_no_page_selected_is_q4_0_on_the_eligible_tokens_and_bf16_elsewhere(tiny):
    model, _, pre = tiny
    inv = rope.inv_freq(model.config)
    att = ablation.AblationAttention(ablation.ABL['A4'], pre, inv, t_end=T0 + 1, M=0, **SMALL)
    layer = 3
    k, v = pre.cache.layers[layer].keys, pre.cache.layers[layer].values          # [1, n_kv, T0, D]
    n_kv, d = k.shape[1], k.shape[-1]
    g = torch.Generator().manual_seed(7)
    key = torch.cat([k, torch.randn(1, n_kv, 1, d, generator=g)], 2)
    value = torch.cat([v, torch.randn(1, n_kv, 1, d, generator=g)], 2)
    q = torch.randn(1, 4 * n_kv, 1, d, generator=g)
    out, _ = att(SimpleNamespace(layer_idx=layer), q, key, value, None, scaling=d ** -0.5)
    ids, _ = pages.layout(T0 + 1, SMALL['w_recent'], SMALL['P'], SMALL['sink'])
    elig = pages.page_tokens(ids, SMALL['P']).flatten()
    km, vm = key[0].float().clone(), value[0].float().clone()
    km[:, elig], vm[:, elig] = qdq(k[0].float(), 'q4_0')[:, elig], qdq(v[0].float(), 'q4_0')[:, elig]
    want, _ = arms._dense(q[0, :, 0], km, vm, d ** -0.5)
    bf16, _ = arms._dense(q[0, :, 0], key[0], value[0], d ** -0.5)
    assert len(elig) and not torch.allclose(want, bf16, atol=1e-4)                 # the shadow is not vacuous
    assert torch.allclose(out[0, 0], want, atol=1e-5)


REF_KIVI = {'A11': (2, 4), 'A12': (3, 3), 'A13': (3, 4), 'A14': (4, 3)}   # #105, written here, not read from the code


def _ref_asym(b, L):
    """fp32 groups along the last dim: m = fp16(min), s = fp16((max - m) / L), q = clamp(floor((x - m) / s + 0.5), 0, L)."""
    m = b.amin(-1, keepdim=True).half().float()
    st = ((b.amax(-1, keepdim=True) - m) / L).half().float()
    return m + torch.where(st == 0, 0.0, ((b - m) / torch.where(st == 0, 1.0, st) + 0.5).floor().clamp(0, L)) * st


def _reference(name, q, key, value, pre, layer, inv, *, P, sink, w_recent, M, p_sel):
    """One decode step's attention output per query head, fp64, written from #99's and #101's definitions with plain loops;
    it calls nothing in phase1a.ablation, phase1a.pages or phase1a.foveated. Returns (output [n_q, D], cold positions, the
    number of partially selected pages)."""
    import math
    qh, K, V = q[0, :, 0].double(), key[0].double(), value[0].double()
    n_q, n_kv, T, d = qh.shape[0], K.shape[0], K.shape[1], K.shape[2]
    rep, scale = n_q // n_kv, d ** -0.5
    first = sink // P
    end = max(first, (T - w_recent) // P)                       # eligible: full pages after the sink, (p+1)P <= T - W
    elig = [t for p in range(first, end) for t in range(p * P, (p + 1) * P)]
    k0, v0 = pre.cache.layers[layer].keys[0].float(), pre.cache.layers[layer].values[0].float()
    if name in ('A7', 'A7b', 'A8'):                             # #101: the 2.5-bit shadow; 64 consecutive values a group
        kq, vq = (quant.q2g64(x.reshape(-1, 64)).reshape(x.shape).double() for x in (k0, v0))
    elif name in ('A9', 'A10'):                                 # #103: K per channel per page (2 / 4 bits), V as A7's
        L = 3 if name == 'A9' else 15
        kq = k0.clone()
        for p0 in range(0, k0.shape[1], P):                     # each page's rows; a partial last page on its own rows
            b = k0[:, p0:p0 + P]
            m = b.amin(1, keepdim=True).half().float()
            st = ((b.amax(1, keepdim=True) - m) / L).half().float()
            lv = torch.where(st == 0, 0.0, ((b - m) / torch.where(st == 0, 1.0, st) + 0.5).floor().clamp(0, L))
            kq[:, p0:p0 + P] = m + lv * st
        kq, vq = kq.double(), quant.q2g64(v0.reshape(-1, 64)).reshape(v0.shape).double()
    elif name in REF_KIVI:                                      # #105: K b_k-bit per channel per page, V b_v-bit per 64
        bk, bv = REF_KIVI[name]
        kq, vq = k0.clone(), v0.clone().reshape(-1, 64)
        for p0 in range(0, k0.shape[1], P):
            kq[:, p0:p0 + P] = _ref_asym(k0[:, p0:p0 + P].transpose(1, 2), 2 ** bk - 1).transpose(1, 2)
        kq, vq = kq.double(), _ref_asym(vq, 2 ** bv - 1).reshape(v0.shape).double()
    else:
        kq, vq = qdq(k0, 'q4_0').double(), qdq(v0, 'q4_0').double()
    Ks = K.clone()
    if name in ('A6', 'A6b', 'A7', 'A7b', 'A8', 'A9', 'A10', 'A6q', *REF_KIVI):   # #101: scores against the shadow mix
        Ks[:, elig] = kq[:, elig]
    weights = [torch.softmax(Ks[h // rep] @ qh[h] * scale, 0) for h in range(n_q)]
    chunk = P if p_sel is None else p_sel
    chunks = [elig[i:i + chunk] for i in range(0, len(elig), chunk)]
    mass = [sum(float(weights[h][c].sum()) for h in range(n_q)) for c in chunks]
    top = sorted(range(len(chunks)), key=lambda j: (-mass[j], j))[:M]
    sel = {t for j in top for t in chunks[j]}
    exact = list(range(sink)) + sorted(sel) + list(range(end * P, T))
    cold = [t for t in elig if t not in sel]
    Kx, Vx = K.clone(), V.clone()
    if name in ('A6q', *REF_KIVI):                              # #105: the selected pages' rows q8_0, as E2's cache holds them
        k8, v8 = qdq(k0, 'q8_0').double(), qdq(v0, 'q8_0').double()
        for t in sel:
            Kx[:, t], Vx[:, t] = k8[:, t], v8[:, t]
    partial, out = 0, []
    for h in range(n_q):
        g = h // rep
        logits = [Kx[g, t] @ qh[h] * scale for t in exact]
        vals = [Vx[g, t] for t in exact]
        if name in ('A4', 'E3S', 'A6', 'A6b', 'A7', 'A7b', 'A9', 'A10', 'A6q', *REF_KIVI):   # cold eligible tokens: shadow
            logits += [kq[g, t] @ qh[h] * scale for t in cold]
            vals += [vq[g, t] for t in cold]
        elif name in ('A1', 'A2'):                              # one row per 64-token page over its unselected tokens
            for p in range(first, end):
                rest = [t for t in range(p * P, (p + 1) * P) if t not in sel]
                if not rest:
                    continue
                partial += h == 0 and len(rest) < P
                km = pre.k_pre[layer][g, rest].double().mean(0)
                kr = rope.rotate(km[None], torch.tensor([p * P + P // 2]), inv.double())[0]
                logits.append(kr @ qh[h] * scale + math.log(len(rest)))
                vals.append(pre.v[layer][g, rest].double().mean(0))
        w = torch.softmax(torch.stack(logits), 0)                # A5, A8: the exact rows only
        out.append(sum(wi * vi for wi, vi in zip(w, vals, strict=True)))
    return torch.stack(out), cold, partial


@pytest.mark.parametrize('name, layout, M', [
    ('A1', SMALL, 40),                                           # 40 tokens of 192: pages partially selected
    ('A2', dict(P=32, sink=32, w_recent=32), 3),                 # 16-token chunks split the 32-token pages
    ('A4', SMALL, 3),
    ('A5', SMALL, 3),
    ('E3S', SMALL, 0),                                           # #101: A4 at M 0
    ('A6', SMALL, 3),                                            # #101: q4-mix selection, 3 of 12 pages
    ('A7', SMALL, 3),                                            # #101: q2g64-mix selection, q2g64 cold
    ('A8', SMALL, 3),                                            # #101: q2g64-mix selection, cold dropped
    ('A9', SMALL, 3),                                            # #103: kivi2-mix selection, kivi2 cold
    ('A10', SMALL, 3),                                           # #103: k4v2-mix selection, k4v2 cold
    ('A6q', SMALL, 3),                                           # #105: A6 with the selected pages q8_0
    ('A11', SMALL, 3),                                           # #105: k2v4-mix selection and cold, q8_0 refine
    ('A14', SMALL, 3)])                                          # #105: k4v3
def test_one_step_matches_a_direct_reference_from_the_definitions(tiny, name, layout, M):
    model, _, pre = tiny
    inv = rope.inv_freq(model.config)
    att = ablation.AblationAttention(ablation.ABL[name], pre, inv, t_end=T0 + 1, M=M, **layout)
    layer = 3
    k, v = pre.cache.layers[layer].keys, pre.cache.layers[layer].values
    n_kv, d = k.shape[1], k.shape[-1]
    g = torch.Generator().manual_seed(11)
    key = torch.cat([k, torch.randn(1, n_kv, 1, d, generator=g)], 2)
    value = torch.cat([v, torch.randn(1, n_kv, 1, d, generator=g)], 2)
    q = torch.randn(1, 4 * n_kv, 1, d, generator=g) * 3                # sharper weights than N(0, 1) gives
    kv = (key.clone(), value.clone())                              # the reference reads the untouched cache
    got, _ = att(SimpleNamespace(layer_idx=layer), q, *kv, None, scaling=d ** -0.5)
    assert torch.equal(kv[0], key) and torch.equal(kv[1], value), 'the arm wrote into the cache'
    want, cold, partial = _reference(name, q, key, value, pre, layer, inv, M=M, p_sel=ablation.ABL[name].p_sel, **layout)
    assert cold                                                  # a non-empty cold set: summarised, shadowed or dropped
    if name in ('A1', 'A2'):
        assert partial, 'no page is partially selected: ln(count) would equal ln(P)'
    assert torch.allclose(got[0, 0].double(), want, atol=1e-5), (got[0, 0].double() - want).abs().max()


def _synthetic(seed=0, n_kv=2, T=96, d=32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n_kv, T, d, generator=g), torch.randn(n_kv, T, d, generator=g)


def test_a_subset_summary_with_no_selected_token_is_e4s_summary():
    k_pre, v = _synthetic()
    inv = rope.inv_freq(tiny_config())
    ids = torch.arange(1, 5)
    sums = ablation.page_sums(k_pre, v, ids, 16)
    ks, vs, count = ablation.subset_summaries(*sums, k_pre, v, ids, torch.empty(0, dtype=torch.long), 16, inv)
    want_k, want_v = foveated.summaries(k_pre, v, ids, inv, 16)
    assert torch.equal(count, torch.full((4,), 16))
    assert torch.allclose(ks, want_k, atol=1e-6) and torch.allclose(vs, want_v, atol=1e-6)


def test_a_subset_summary_is_the_mean_over_its_pages_unselected_tokens():
    k_pre, v = _synthetic(1)
    inv = rope.inv_freq(tiny_config())
    ids = torch.arange(1, 5)
    sel = torch.tensor([16, 17, 40, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63])   # page 3 all selected
    ks, vs, count = ablation.subset_summaries(*ablation.page_sums(k_pre, v, ids, 16), k_pre, v, ids, sel, 16, inv)
    assert count.tolist() == [14, 15, 0, 16]
    for j, p in enumerate(ids.tolist()):
        rest = [t for t in range(p * 16, p * 16 + 16) if t not in set(sel.tolist())]
        if not rest:
            continue
        km = rope.rotate(k_pre[:, rest].mean(1, keepdim=True), torch.tensor([p * 16 + 8]), inv)[:, 0]
        assert torch.allclose(ks[:, j], km, atol=1e-5) and torch.allclose(vs[:, j], v[:, rest].mean(1), atol=1e-5)


def test_the_cover_check_refuses_a_position_counted_twice_or_never():
    ok = torch.arange(10)
    ablation.check_cover(10, ok[:6], ok[6:])
    for exact, cold in ((ok[:7], ok[6:]), (ok[:5], ok[6:])):
        with pytest.raises(ValueError, match='^Strict Partition Invariant'):
            ablation.check_cover(10, exact, cold)


def test_a3s_budget_scales_with_t_at_the_real_constants():
    # M = ceil(0.20 T / 64) - (SINK + W_recent) // 64: ceil(51.03) - 17 at T 16,331; ceil(116.36) - 17 at T 37,236
    assert ablation.a3_m(16_331, W_RECENT) == 35
    assert ablation.a3_m(37_236, W_RECENT) == 100
    assert ablation.a3_m(5 * 64 * 18, W_RECENT) == 1                    # an exact multiple: no float tip-over to 2
    assert ablation.a3_m(1_100, W_RECENT) == 1                          # at least 1


def test_a3s_share_counts_the_sink_its_selected_pages_and_the_tail():
    # T = t0 + i + 1 at step i; P 16, sink 16, W_recent 32: T 241 -> eligible 1..12, tail from 208 (33 tokens)
    sel = {3: [[1, 2], [4, 5]], 7: [[1, 2], [4, 5]]}
    got = ablation.a3_share(sel, 240, 16, 16, 32)
    assert got == pytest.approx(((16 + 32 + 33) / 241 + (16 + 32 + 34) / 242) / 2)


# --- the run -----------------------------------------------------------------------------------------------------------------

REGISTERED = ('2152', '2361', '2422', '2527', '2604', '2644', '2649', '2670', '2680', '2706', '2722', '2825', '2827', '2846',
              '2854', '2892', '2893', '2979')


def test_the_registered_ids_are_the_18_of_comment_7401180452_in_order():
    assert ablation.REGISTERED_IDS == REGISTERED
    # #101 adds E3S, A6 and A6b after #99's seven
    assert ablation.ORDER == schema.ABLATION_ARMS == ('E3', 'E4', 'A1', 'A2', 'A3', 'A4', 'A5', 'E3S', 'A6', 'A6b', 'A7',
                                                      'A7b', 'A8', 'A9', 'A10',   # #103 adds A9, A10
                                                      'E1b', 'A6q', 'A11', 'A12', 'A13', 'A14',   # #105
                                                      'E2', 'A15', 'A16', 'A17', 'A18', 'A19', 'A20',   # #113
                                                      'E2S',                                            # #121
                                                      'A16L', 'A16R', 'A16LR',                          # #131
                                                      'SF22', 'SF33', 'SF22-B', 'SFA16')                # #132
    assert ablation.parse_args(['--report', 'x', '--out', 'y']).arms == ablation.ORDER      # no --arms: every arm


def test_the_arm_table_derives_each_budget_from_the_plan_constants():
    assert ablation.budget('A1', 37_236, W_RECENT) == 2_048
    assert ablation.budget('A2', 37_236, W_RECENT) == 128
    assert ablation.budget('A3', 37_236, W_RECENT) == 100
    assert {ablation.budget(n, 37_236, W_RECENT) for n in ('E3', 'E4', 'A4', 'A5')} == {32}


def _row(ws, we, qid='7', stratum='gate'):
    return dict(pool='olympiadbench', id=qid, half='dev', rank=0, stratum=stratum, window_start=ws, window_end=we,
                l_bin='<16K', ngram8_ratio=0.9, exercised_1024=True, exercised_512=True, tok=f'gen/tok/olympiadbench-{qid}.npy')


def test_one_question_yields_a_valid_summary_and_the_per_step_kl(tiny):
    model, tokens, _ = tiny
    s, arr = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                   small=RUN_SMALL)
    schema.validate_ablation(s)
    assert all(s['invariants'].values()), s['invariants']
    assert all(np.isfinite(x) and x > 0 for a, x in s['kl_mean'].items() if a != 'E1b'), s['kl_mean']
    assert s['kl_mean']['E1b'] >= 0                               # #105: E1 recomputed; may be exactly 0 on CPU
    assert s['a3_M'] == 1 and 0 < s['a3_share'] < 1
    assert arr['kl'].shape == (len(ablation.ORDER), 24) and list(arr['arms']) == list(ablation.ORDER)
    assert np.allclose(arr['kl'].mean(1), [s['kl_mean'][a] for a in ablation.ORDER], rtol=1e-5)


def test_run_writes_one_file_per_question_resumes_and_prints_its_line(tiny, tmp_path, capsys):
    model, tokens, _ = tiny
    rows = [_row(240, 264, qid=q) for q in 'ab']
    kw = dict(w_recent=1024, card='cpu', commit='abc', build='tiny', small=RUN_SMALL)
    assert ablation.run(model, rows, lambda r: tokens, tmp_path, **kw) == ['a', 'b']
    for q in 'ab':
        schema.validate_ablation(json.loads((tmp_path / f'olympiadbench-{q}.json').read_text()))
        assert np.load(tmp_path / f'olympiadbench-{q}.npz')['kl'].shape == (len(ablation.ORDER), 24)
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith('ablation '))
    assert re.fullmatch(r'ablation olympiadbench-a T=264 seconds=\d+\.\d peak_gb=\d+\.\d\d reserved_gb=\d+\.\d\d', line), line
    assert ablation.run(model, rows, lambda r: tokens, tmp_path, **kw) == []


def test_a_partition_failure_stops_fail_closed_and_writes_no_summary(tiny, tmp_path, monkeypatch):
    model, tokens, _ = tiny

    def bad(*a, **k):
        raise ValueError('Strict Partition Invariant: forced')
    monkeypatch.setattr(ablation, 'check_cover', bad)
    with pytest.raises(replay.Stop):
        ablation.run(model, [_row(240, 264)], lambda r: tokens, tmp_path, w_recent=1024, card='cpu', commit='abc',
                     build='tiny', small=RUN_SMALL)
    assert 'partition' in (tmp_path / 'STOP').read_text()
    assert not (tmp_path / 'olympiadbench-7.json').exists()


def test_another_error_in_an_arm_is_a_crash_not_a_stop(tiny, tmp_path, monkeypatch):
    model, tokens, _ = tiny

    def bad(*a, **k):
        raise ValueError('something else')
    monkeypatch.setattr(ablation, 'check_cover', bad)
    with pytest.raises(ValueError, match='something else'):
        ablation.run(model, [_row(240, 264)], lambda r: tokens, tmp_path, w_recent=1024, card='cpu', commit='abc',
                     build='tiny', small=RUN_SMALL)
    assert not (tmp_path / 'STOP').exists()


def _census(rows):
    return schema.validate_census(dict(rows=rows, w_recent=1024, decision='keep-1024', r=0.5, r_prime=None, gate_ids=[],
                                       reason='test'))


def test_the_rows_come_from_the_census_in_the_ids_order_and_the_longest_is_by_window_end():
    cen = _census([_row(100, 612, '2152'), _row(900, 1412, '2361'), _row(300, 812, '9', 'capped')])
    assert [r['id'] for r in ablation.select_rows(cen, ['2361', '2152'])] == ['2361', '2152']
    assert [r['id'] for r in ablation.select_rows(cen, ['2152', '2361'], longest=True)] == ['2361']


@pytest.mark.parametrize('ids', [['2152', '404'], ['9']])
def test_an_id_not_in_the_census_or_not_a_gate_row_is_refused(ids):
    cen = _census([_row(100, 612, '2152'), _row(300, 812, '9', 'capped')])
    with pytest.raises(SystemExit):
        ablation.select_rows(cen, ids)


def test_a_census_gate_list_also_bounds_the_rows():
    cen = dict(_census([_row(100, 612, '2152'), _row(900, 1412, '2361')]), gate_ids=['2152'])
    with pytest.raises(SystemExit):
        ablation.select_rows(cen, ['2361'])


def test_the_cli_reads_the_census_w_recent_and_exits_stop_exit_on_a_stop(tmp_path, monkeypatch):
    cen = _census([_row(100, 612, '2152')])
    (tmp_path / 'c.json').write_text(json.dumps(cen))
    seen = {}

    def fake_run(model, rows, tokens_of, out, **kw):
        seen.update(rows=[r['id'] for r in rows], **kw)
        raise replay.Stop('forced')
    monkeypatch.setattr(ablation, 'load_model', lambda path, device: None)
    monkeypatch.setattr(ablation, 'run', fake_run)
    argv = ['--model', 'm', '--census', str(tmp_path / 'c.json'), '--out', str(tmp_path / 'o'), '--card', 'L4', '--commit',
            'abc', '--ids', '2152']
    with pytest.raises(SystemExit) as e:
        ablation.main(argv)
    assert e.value.code == STOP_EXIT
    assert seen['rows'] == ['2152'] and seen['w_recent'] == 1024 and seen['commit'] == 'abc' and seen['card'] == 'L4'


def test_the_cli_defaults_to_the_registered_ids():
    a = ablation.parse_args(['--model', 'm', '--census', 'c', '--out', 'o', '--card', 'L4', '--commit', 'x'])
    assert tuple(a.ids) == REGISTERED


# --- the report --------------------------------------------------------------------------------------------------------------

def _summary(qid, kl, a3_share=0.2, commit='abc', churn=(2.0, 1.0, 4.0)):
    s = dict(pool='olympiadbench', id=qid, window_start=1000, window_end=1512, kl_mean=dict(kl), kl_p99=dict(kl), a3_M=40,
             a3_share=a3_share, invariants=dict(finite=True, kl_nonneg=True, steps=True, partition=True),
             harness_commit=commit, card='L4', build='4B bf16 · HF transformers · L4', vram_frac={a: 0.5 for a in kl},
             vram_frac_128k={a: 0.4 for a in kl},
             vram_frac_cache={a: {str(c): 0.5 for c in schema.CACHE_C} for a in schema.SEL_ARMS if a in kl},
             vram_frac_cache_128k={a: {str(c): 0.4 for c in schema.CACHE_C} for a in schema.SEL_ARMS if a in kl},
             ram_frac={a: 0.0 for a in kl}, mem_total={a: 0.5 for a in kl},           # #113
             ssd_frac={a: 0.0 for a in kl}, mem_total_nvme={a: 0.5 for a in kl},      # #113 Amendment 2
             vram_frac_ring={a: 0.25 for a in schema.RING_ARMS if a in kl})
    for a in schema.CHURN_ARMS:                                          # churn (mean, med, p90), only for an arm that ran
        if a in kl:
            s.update({f'{a.lower()}_misses_{k}': v for k, v in zip(('mean', 'med', 'p90'), churn, strict=True)})
    return s


def _kl(e3, e4, a):
    return dict(E3=e3, E4=e4, A1=a, A2=a, A3=a, A4=a, A5=a)


def test_the_report_reads_the_registered_readout(tmp_path):
    rows = [_summary('1', _kl(1.0, 2.0, 0.5), 0.2), _summary('2', _kl(1.0, 4.0, 2.0), 0.3),
            _summary('3', _kl(2.0, 2.0, 1.0), 0.4)]
    for r in rows:
        (tmp_path / f"olympiadbench-{r['id']}.json").write_text(json.dumps(r))
    rep = ablation.write_report(tmp_path, tmp_path / 'rep')
    assert json.loads((tmp_path / 'rep' / 'report.json').read_text()) == rep
    assert rep['n'] == 3 and set(rep['arms']) == {'E4', 'A1', 'A2', 'A3', 'A4', 'A5'}
    a1 = rep['arms']['A1']
    assert a1['n'] == 3
    assert a1['ratio_e3_median'] == pytest.approx(0.5)              # 0.5, 2.0, 0.5
    assert a1['ratio_e4_median'] == pytest.approx(0.5)              # 0.25, 0.5, 0.5
    assert (a1['sign_e3']['wins'], a1['sign_e3']['losses'], a1['sign_e3']['ties']) == (2, 1, 0)
    assert a1['sign_e3']['p'] == pytest.approx(0.5)
    assert rep['arms']['E4']['ratio_e4_median'] == 1.0
    assert rep['a3_share_mean'] == pytest.approx(0.3)


def test_the_report_refuses_a_failed_invariant_or_two_commits(tmp_path):
    bad = _summary('1', _kl(1.0, 2.0, 0.5))
    bad['invariants']['partition'] = False
    for rows in ([bad], [_summary('1', _kl(1, 2, 1)), _summary('2', _kl(1, 2, 1), commit='def')]):
        d = tmp_path / str(len(rows))
        d.mkdir()
        for r in rows:
            (d / f"olympiadbench-{r['id']}.json").write_text(json.dumps(r))
        with pytest.raises(ValueError):
            ablation.write_report(d, d / 'rep')


def test_the_schema_refuses_a_missing_arm_or_invariant():
    s = _summary('1', _kl(1.0, 2.0, 0.5))
    schema.validate_ablation(s)
    for broken in (dict(s, kl_mean={k: v for k, v in s['kl_mean'].items() if k != 'A5'}),
                   dict(s, invariants={k: v for k, v in s['invariants'].items() if k != 'partition'})):
        with pytest.raises(ValueError):
            schema.validate_ablation(broken)


# --- #101: the q4-shadow selector arms (E3S, A6, A6b), --arms, the locks --------------------------------------------------

# sha256 of the decode logits (`.numpy().tobytes()`) recorded at base 433df39, before #101 changed anything: tiny model seed
# 5, tokens seed 3, T0 240, 24 steps, P 16, sink 16, W_recent 32, M 3 (A1 48 tokens, A2 3 chunks, A3 M 1), CPU, ONE
# thread. They are CPU-, thread-count-, platform- and torch-build-specific: elsewhere the test skips, it does not fail.
LOCK_PLATFORM = ('2.15.0+cpu', 'win32', 'AMD64')
LOCKS = {
    'E1': 'ea0aeda6d99de82499e17e23f2448d9695a5e05985708d7f2054e89e4fdd7a75',
    'E2': '55495a4758fac557f72547befd20e4f113106d0c1c75a6d36018e3352afb6c70',
    'E3': '5ea305f4309bbe7cfa274b1470fe525af975cfed97dcb1f4a093145a5ccdbbb0',
    'E4': '7683b3c45c5fa836a6de072cf0bcf951e595068b3792f341b316cbc738e694aa',
    'E5': '0e7018d184feb90631ebb653952b1a2bdc6ea9df2a1e8f53f6fbe7630207e52a',
    'E6': '802d05852b10f77b1ef1d540febb025a67c22651f5bdee0ccc347f5138608d62',
    'E7': '51745ab402d1e1237c959ea05fc7db2662bd1651d0a19a98d608663303905848',
    'A1': '7885dd65518a448c00ffcb627bf5823da86ddc6f2484db450faa18c5f85d7bc9',
    'A2': 'ddc4bd0b5be4a05bf2b1c14875a695ad4a97ea7ab0937fccdd8e24fca7905bbe',
    'A3': '1b8cf982f456ad34e9c76acabb895dded8c16155d980b5192ee0ac6401c4e929',
    'A4': '84bbd1922f7bdd229d926b4fb61914b364f021f84246c65f0d23b9035f400556',
    'A5': '861ddd71cec3d133933dcc70fbb3952449b462d58719750c4e3c634855449bab',
}


def test_e1_e7_and_a1_a5_logits_are_bit_identical_to_the_base():
    import hashlib
    import platform
    import sys
    if (torch.__version__, sys.platform, platform.machine()) != LOCK_PLATFORM:
        pytest.skip(f'the locks were recorded on {LOCK_PLATFORM}; {RERECORD}')
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = tiny_model(seed=5)
        tokens = torch.randint(0, 512, (T0 + STEPS,), generator=torch.Generator().manual_seed(3))
        pre = arms.prefill(model, tokens, T0)
        got = {}
        for name in LOCKS:
            if name in arms.ARMS:
                arm, att, m = arms.ARMS[name], arms.ArmAttention, 3
            else:
                arm, att = ablation._arm(name)
                m = ablation.budget(name, T0 + STEPS, SMALL['w_recent'], P=16, sink=16, M=3)
            lg = arms.decode(model, pre, tokens, STEPS, arm, M=m, attention=att, **SMALL).logits
            got[name] = hashlib.sha256(lg.numpy().tobytes()).hexdigest()
    finally:
        torch.set_num_threads(threads)
    assert got == LOCKS


def test_a6_with_every_page_selected_equals_e4(tiny):
    e4 = _decode(tiny, arms.ARMS['E4'], M=10_000).logits
    assert torch.allclose(_abl(tiny, 'A6', 10_000), e4, atol=2e-4)


def test_the_new_arms_budgets():
    assert ablation.budget('E3S', 37_236, W_RECENT) == 0
    assert ablation.budget('A6', 37_236, W_RECENT) == 32
    assert ablation.budget('A6b', 37_236, W_RECENT) == ablation.budget('A3', 37_236, W_RECENT) == 100
    assert ablation.budget('A7', 37_236, W_RECENT) == ablation.budget('A8', 37_236, W_RECENT) == 32
    assert ablation.budget('A7b', 37_236, W_RECENT) == 100


def _crafted(t0=T0, n_kv=2, d=32):
    """Page 2 carries a strong signal under a q4_0 block outlier (dim 31, where q is 0), so q4_0 rounds the signal to 0;
    page 5 a weaker one that q4_0 keeps. The oracle picks page 2, the q4-mix mass page 5."""
    g = torch.Generator().manual_seed(0)
    k = torch.randn(1, n_kv, t0 + 1, d, generator=g) * 0.1
    v = torch.randn(1, n_kv, t0 + 1, d, generator=g)
    k[..., 32:48, 0], k[..., 32:48, 31] = 3.0, 100.0
    k[..., 80:96, 0] = 2.0
    q = torch.zeros(1, 4 * n_kv, 1, d)
    q[..., 0] = 10.0
    cache = SimpleNamespace(layers={3: SimpleNamespace(keys=k[:, :, :t0], values=v[:, :, :t0])})
    return arms.Prefill(cache, {3: k[0, :, :t0]}, {3: v[0, :, :t0]}, t0), q, k, v


def test_a6_selects_by_q4_mix_mass_where_it_differs_from_the_oracle():
    pre, q, k, v = _crafted()
    inv = rope.inv_freq(tiny_config())
    got = {}
    for name in ('A4', 'A6'):
        att = ablation.AblationAttention(ablation.ABL[name], pre, inv, t_end=T0 + 1, M=1, **SMALL)
        out, _ = att(SimpleNamespace(layer_idx=3), q, k, v, None, scaling=32 ** -0.5)
        got[name] = (out, [s.tolist() for s in att.res.selected[3]])
    assert got['A4'][1] == [[2]] and got['A6'][1] == [[5]]
    assert not torch.allclose(got['A6'][0], got['A4'][0], atol=1e-3)


def test_a_run_restricted_to_some_arms_records_only_those(tiny):
    model, tokens, _ = tiny
    s, arr = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                   small=RUN_SMALL, names=('E3', 'A4', 'E3S', 'A6'))
    schema.validate_ablation(s)
    assert set(s['kl_mean']) == set(s['kl_p99']) == {'E3', 'A4', 'E3S', 'A6'}
    assert all(s['invariants'].values()) and s['a3_M'] == 1 and s['a3_share'] is None
    assert arr['kl'].shape == (4, 24) and list(arr['arms']) == ['E3', 'A4', 'E3S', 'A6']


def test_the_arms_option_keeps_the_canonical_order_and_refuses_an_unknown_arm():
    base = ['--model', 'm', '--census', 'c', '--out', 'o', '--card', 'L4', '--commit', 'x']
    assert ablation.parse_args(base).arms == ablation.ORDER
    assert ablation.parse_args(base + ['--arms', 'A6b,E3,A4']).arms == ('E3', 'A4', 'A6b')
    for bad in ('E3,A99', 'E1', ''):
        with pytest.raises(SystemExit):
            ablation.parse_args(base + ['--arms', bad])


def test_resume_refuses_a_written_question_that_lacks_a_requested_arm(tiny, tmp_path):
    model, tokens, _ = tiny
    kw = dict(w_recent=1024, card='cpu', commit='abc', build='tiny', small=RUN_SMALL)
    assert ablation.run(model, [_row(240, 264)], lambda r: tokens, tmp_path, names=('E3', 'A4'), **kw) == ['7']
    assert ablation.run(model, [_row(240, 264)], lambda r: tokens, tmp_path, names=('A4',), **kw) == []
    with pytest.raises(SystemExit, match='A6'):
        ablation.run(model, [_row(240, 264)], lambda r: tokens, tmp_path, names=('E3', 'A6'), **kw)


def test_the_schema_takes_any_non_empty_subset_of_the_known_arms():
    s = _summary('1', dict(E3=1.0, E3S=0.9, A6=0.5), a3_share=None)
    schema.validate_ablation(s)
    no_a6 = {k: v for k, v in s.items() if k != 'a6_misses_p90'}
    for broken in (dict(s, kl_mean={}, kl_p99={}), dict(s, kl_mean={'A99': 1.0}, kl_p99={'A99': 1.0}),
                   dict(s, kl_p99={'E3': 1.0}), no_a6, dict(s, a6b_misses_mean=1.0)):
        with pytest.raises(ValueError):
            schema.validate_ablation(broken)


def _write(d, rows, sels=None):
    """Each summary as json, and its npz with a selection log per logged arm that ran: `sels` {(id, arm): int16 [steps,
    layers, M]}, else 4 steps x 2 layers of pages 1, 2 (no miss after the cold fill)."""
    d.mkdir()
    for r in rows:
        (d / f"olympiadbench-{r['id']}.json").write_text(json.dumps(r))
        logs = {f'sel_{a}': (sels or {}).get((r['id'], a), np.tile(np.array([1, 2], np.int16), (4, 2, 1)))
                for a in schema.SEL_ARMS if a in r['kl_mean']}
        np.savez_compressed(d / f"olympiadbench-{r['id']}.npz", kl=np.zeros(1), **logs)
    return d


def test_the_report_reads_101s_comparisons_and_skips_absent_arms(tmp_path, capsys):
    kls = [dict(E3=1.0, A4=0.4, E3S=0.8, A6=0.5, A6b=0.9), dict(E3=1.0, A4=0.2, E3S=0.6, A6=0.4, A6b=0.5),
           dict(E3=2.0, A4=1.0, E3S=1.0, A6=1.5, A6b=1.0)]
    d = _write(tmp_path / 'a', [_summary(str(i), kl, a3_share=None) for i, kl in enumerate(kls)])
    rep = ablation.write_report(d, tmp_path / 'rep')
    assert set(rep['arms']) == {'A4', 'E3S', 'A6', 'A6b'} and 'a3_share_mean' not in rep
    a6, a6b = rep['arms']['A6'], rep['arms']['A6b']
    assert 'ratio_e4_median' not in a6                               # E4 did not run
    assert a6['ratio_a4_median'] == pytest.approx(1.5)               # 1.25, 2.0, 1.5
    assert (a6['sign_e3s']['wins'], a6['sign_e3s']['losses']) == (2, 1)
    assert (a6b['sign_e3s']['wins'], a6b['sign_e3s']['losses']) == (1, 1) and a6b['sign_e3s']['ties'] == 1
    assert 'ratio_a4_median' not in a6b and 'sign_e3s' not in rep['arms']['A4']
    ablation.main(['--report', str(d), '--out', str(tmp_path / 'rep2')])
    out = capsys.readouterr().out
    assert '#101 context (not a gate)' in out and '1.25' in out
    assert 'is the redesign' not in out and 'refine is' not in out      # Amendment 2's verdict is the only adoption reading


def test_the_report_refuses_arm_sets_with_no_arm_in_common(tmp_path):
    d = _write(tmp_path / 'm', [_summary('1', dict(E3=1.0, A6=0.5)), _summary('2', dict(A4=0.5))])
    with pytest.raises(ValueError, match='no arm in common'):
        ablation.write_report(d, tmp_path / 'rep')


# --- #101 add-on: A6 / A6b churn (misses per layer-step, B = M, as E6 / E7) -----------------------------------------------

# sha256 of E3S / A6 / A6b decode logits at ef5f996 (before the churn bookkeeping), at the LOCKS settings, one thread
LOCKS_101 = {
    'E3S': 'aec4b6a53c69bc14bef1cb2922e45c294af94c8ed93d9a71a6b78e99ad8991fd',
    'A6': '43e993d49658beee123c28292f70fa3b0d9b71f77e165a7abfd5f9e2e7b5aecb',
    'A6b': '1dca6764e7154a96d5f27de940d7e95fa3595ec689db82ee1d3469053de201ae',
}


def test_e3s_a6_a6b_logits_are_unchanged_by_the_churn_bookkeeping():
    import hashlib
    import platform
    import sys
    if (torch.__version__, sys.platform, platform.machine()) != LOCK_PLATFORM:
        pytest.skip(f'the locks were recorded on {LOCK_PLATFORM}; {RERECORD}')
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = tiny_model(seed=5)
        tokens = torch.randint(0, 512, (T0 + STEPS,), generator=torch.Generator().manual_seed(3))
        pre = arms.prefill(model, tokens, T0)
        got = {}
        for name in LOCKS_101:
            arm, att = ablation._arm(name)
            m = ablation.budget(name, T0 + STEPS, SMALL['w_recent'], P=16, sink=16, M=3)
            lg = arms.decode(model, pre, tokens, STEPS, arm, M=m, attention=att, **SMALL).logits
            got[name] = hashlib.sha256(lg.numpy().tobytes()).hexdigest()
    finally:
        torch.set_num_threads(threads)
    assert got == LOCKS_101


def test_a6_misses_are_the_new_pages_against_the_previous_step(tiny):
    r = _decode(tiny, ablation.ABL['A6'], M=3, attention=ablation.AblationAttention)
    assert set(r.misses) == set(r.selected) == {3, 7}
    for ly in r.misses:
        sel, mis = r.selected[ly], r.misses[ly]
        assert len(sel) == len(mis) == STEPS and mis[0] is None          # step 0: no previous selection
        assert mis[1:] == [len(set(sel[i]) - set(sel[i - 1])) for i in range(1, STEPS)]
    assert any(m for ly in r.misses for m in r.misses[ly][1:])        # the selection churns: not vacuous


def test_a6_misses_count_pages_new_to_the_selection_not_pages_dropped_from_it(tiny):
    """At M above the eligible count every eligible page is selected; when a page becomes eligible, |sel \\ prev| = 1 and
    |prev \\ sel| = 0. At a fixed |sel| = M the two are equal, so this is the case that pins the direction."""
    r = _decode(tiny, ablation.ABL['A6'], M=10_000, attention=ablation.AblationAttention)
    assert set(r.misses) == {3, 7}
    for ly in r.misses:
        sel, mis = r.selected[ly], r.misses[ly]
        grew = [i for i in range(1, STEPS) if len(sel[i]) > len(sel[i - 1])]
        assert grew                                                       # a page became eligible inside the window
        for i in grew:
            assert len(set(sel[i]) - set(sel[i - 1])) == 1 and len(set(sel[i - 1]) - set(sel[i])) == 0
            assert mis[i] == 1


def test_the_churn_fields_summarise_every_layer_from_step_1(tiny):
    model, tokens, _ = tiny
    s, arr = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                   small=RUN_SMALL, names=('A6', 'A6b'))
    schema.validate_ablation(s)
    for a in ('A6', 'A6b'):
        mis = arr[f'misses_{a}']
        assert mis.shape == (24, 2) and (mis[0] == -1).all()            # [steps, layers]; step 0 excluded, as E6 / E7
        cells = mis[1:].ravel()
        p = a.lower()
        assert s[f'{p}_misses_mean'] == pytest.approx(float(np.mean(cells)))
        assert s[f'{p}_misses_med'] == pytest.approx(float(np.median(cells)))
        assert s[f'{p}_misses_p90'] == pytest.approx(float(np.percentile(cells, 90)))
    m = ablation.budget('A6', 264, 32, P=16, sink=16, M=3)
    with_step0 = np.concatenate([np.full(2, m), arr['misses_A6'][1:].ravel()])     # step 0 counted as |sel| = M
    assert s['a6_misses_mean'] != pytest.approx(float(np.mean(with_step0)))
    assert 'a6_misses_mean' not in ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu',
                                                         commit='abc', build='tiny', small=RUN_SMALL, names=('A4',))[0]


def test_resume_refuses_a_written_a6_question_without_its_churn(tiny, tmp_path):
    model, tokens, _ = tiny
    kw = dict(w_recent=1024, card='cpu', commit='abc', build='tiny', small=RUN_SMALL)
    ablation.run(model, [_row(240, 264)], lambda r: tokens, tmp_path, names=('A6',), **kw)
    f = tmp_path / 'olympiadbench-7.json'
    old = {k: v for k, v in json.loads(f.read_text()).items() if not k.startswith('a6_misses')}   # written before #101's churn
    f.write_text(json.dumps(old))
    with pytest.raises(SystemExit, match='A6 churn'):
        ablation.run(model, [_row(240, 264)], lambda r: tokens, tmp_path, names=('A6',), **kw)


def test_the_report_prints_the_churn_against_g1s_budget_as_context(tmp_path, capsys):
    from phase1a.report import G1_BUDGET
    churn = [(2.0, 1.0, 4.0), (6.0, 5.0, 9.0), (3.0, 2.0, 7.0)]
    rows = [_summary(str(i), dict(E3=1.0, E3S=0.8, A6=0.5, A6b=0.6), a3_share=None, churn=c) for i, c in enumerate(churn)]
    d = _write(tmp_path / 'c', rows)
    rep = ablation.write_report(d, tmp_path / 'rep')
    from phase1a.constants import PAGE_BYTES_BF16, g1_miss_budget
    bf16 = g1_miss_budget(PAGE_BYTES_BF16)
    assert rep['churn']['A6'] == dict(misses_mean_median=3.0, misses_med_median=2.0, misses_p90_median=7.0,
                                      budget=G1_BUDGET, under_g1=True, budget_bf16=bf16, under_bf16=False)   # 3.0 > 2.69
    ablation.main(['--report', str(d), '--out', str(tmp_path / 'rep2')])
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if 'churn' in ln.lower()]
    assert any('CONTEXT, not a gate' in ln for ln in lines)
    assert any(ln.startswith('A6 ') and '5.05' in ln and 'yes' in ln and 'no' in ln for ln in lines), lines
    assert '<= G1 (5.05 q8_0 pages)' in out and '<= bf16-page equivalent' in out
    assert 'no cache' in out and 'Amendment 3' not in out                     # #103: the verdict reads the cache misses
    assert any(ln.startswith('A6b ') for ln in lines)
    d2 = _write(tmp_path / 'n', [_summary(str(i), dict(E3=1.0, A4=0.5)) for i in range(3)])
    rep2 = ablation.write_report(d2, tmp_path / 'rep3')
    assert 'churn' not in rep2
    ablation.main(['--report', str(d2), '--out', str(tmp_path / 'rep4')])
    assert 'churn' not in capsys.readouterr().out.lower()


# --- #101 scope change: the 2.5-bit q2g64 shadow arms A7, A7b, A8; resident-KV fraction --------------------------------------

def test_a7_with_every_page_selected_equals_e4(tiny):
    e4 = _decode(tiny, arms.ARMS['E4'], M=10_000).logits
    assert torch.allclose(_abl(tiny, 'A7', 10_000), e4, atol=2e-4)


def test_a8_selects_exactly_a7s_pages(tiny):
    # layer 3 is the first full-attention layer: its queries do not depend on the arm, so the selections are comparable at
    # every step (layer 7's queries follow layer 3's output, which A7 and A8 compute differently)
    sel = {n: _decode(tiny, ablation.ABL[n], M=3, attention=ablation.AblationAttention).selected[3] for n in ('A7', 'A8')}
    assert sel['A7'] == sel['A8'] and len(sel['A7']) == STEPS
    assert not torch.equal(_abl(tiny, 'A7', 3), _abl(tiny, 'A8', 3))     # the cold contribution is what differs


def test_a7_selects_by_q2_mix_mass_where_it_differs_from_the_oracle():
    pre, q, k, v = _crafted()
    inv = rope.inv_freq(tiny_config())
    got = {}
    for name in ('A4', 'A7', 'A8'):
        att = ablation.AblationAttention(ablation.ABL[name], pre, inv, t_end=T0 + 1, M=1, **SMALL)
        att(SimpleNamespace(layer_idx=3), q, k, v, None, scaling=32 ** -0.5)
        got[name] = [s.tolist() for s in att.res.selected[3]]
    assert got['A4'] == [[2]] and got['A7'] == got['A8'] == [[5]]


def test_a7_and_a8_record_churn_and_e3s_does_not():
    assert schema.CHURN_ARMS == ('A6', 'A6b', 'A7', 'A7b', 'A8', 'A9', 'A10',   # shadow-selected arms with M > 0
                                 'A6q', 'A11', 'A12', 'A13', 'A14', 'A15', 'A16', 'A17', 'A18', 'A19', 'A20',   # #113
                                 'A16L', 'A16R', 'A16LR',                                                      # #131
                                 'SFA16')                                                                      # #132


@pytest.mark.parametrize('name', ['A7', 'A7b', 'A8'])
def test_the_q2_arms_churn_is_the_new_pages_against_the_previous_step(tiny, name):
    r = _decode(tiny, ablation.ABL[name], M=3, attention=ablation.AblationAttention)
    assert set(r.misses) == {3, 7}
    for ly in r.misses:
        sel, mis = r.selected[ly], r.misses[ly]
        assert mis[0] is None and mis[1:] == [len(set(sel[i]) - set(sel[i - 1])) for i in range(1, STEPS)]


def test_vram_frac_by_hand_at_t_37236():
    # P 64, sink 64, W_recent 1,024: eligible pages 1..564 (564·64 = 36,096 tokens), sink + tail = 1,140
    T, kw = 37_236, dict(P=64, sink=64, w_recent=1_024)
    assert ablation.vram_frac('E3', T, 32, **kw) == 4.5 / 16 == 0.28125
    assert ablation.vram_frac('E4', T, 32, **kw) == ablation.vram_frac('A5', T, 32, **kw) == 1.0
    assert ablation.vram_frac('A4', T, 32, **kw) == pytest.approx(1 + 36_096 * 4.5 / (16 * T))
    assert ablation.vram_frac('E3S', T, 0, **kw) == pytest.approx((16 * 1_140 + 4.5 * 36_096) / (16 * T))
    a7 = ablation.vram_frac('A7', T, 32, **kw)
    assert a7 == pytest.approx((16 * 1_140 + 2.5 * 36_096 + 16 * 32 * 64) / (16 * T)) == pytest.approx(0.237082, abs=1e-6)
    assert ablation.vram_frac('A8', T, 32, **kw) == a7                  # A8 keeps the q2 shadow resident to select
    assert a7 < ablation.vram_frac('E3', T, 32, **kw) <= ablation.vram_frac('A6', T, 32, **kw)
    assert ablation.vram_frac('A6', T, 32, **kw) == pytest.approx(0.358255, abs=1e-6)


def test_the_summary_records_vram_frac_per_arm_that_ran(tiny):
    model, tokens, _ = tiny
    s, _ = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                 small=RUN_SMALL, names=('E3', 'A7', 'A8'))
    assert set(s['vram_frac']) == {'E3', 'A7', 'A8'} and s['vram_frac']['E3'] == 0.28125
    assert s['vram_frac']['A7'] == ablation.vram_frac('A7', 264, 3, P=16, sink=16, w_recent=32)
    for a in ('a7', 'a8'):
        assert {f'{a}_misses_mean', f'{a}_misses_med', f'{a}_misses_p90'} <= set(s)
    with pytest.raises(ValueError):
        schema.validate_ablation(dict(s, vram_frac={'E3': 0.28125}))
    with pytest.raises(ValueError):
        schema.validate_ablation(dict(s, vram_frac_128k={'E3': 0.28125}))
    assert set(s['vram_frac_128k']) == {'E3', 'A7', 'A8'} and s['vram_frac_128k']['E3'] == 0.28125
    assert s['vram_frac_128k']['A7'] == ablation.vram_frac('A7', 264, 3, P=16, sink=16, w_recent=32, at=ablation.T_128K)


def test_resume_refuses_a_written_question_without_vram_frac(tiny, tmp_path):
    model, tokens, _ = tiny
    kw = dict(w_recent=1024, card='cpu', commit='abc', build='tiny', small=RUN_SMALL)
    ablation.run(model, [_row(240, 264)], lambda r: tokens, tmp_path, names=('E3',), **kw)
    f = tmp_path / 'olympiadbench-7.json'
    f.write_text(json.dumps({k: v for k, v in json.loads(f.read_text()).items() if k != 'vram_frac'}))
    with pytest.raises(SystemExit, match='vram_frac'):
        ablation.run(model, [_row(240, 264)], lambda r: tokens, tmp_path, names=('E3',), **kw)


def test_the_report_reads_the_q2_arms_and_the_resident_fraction(tmp_path, capsys):
    kls = [dict(E3=1.0, A4=0.4, E3S=0.8, A6=0.5, A7=0.6, A7b=0.5, A8=0.9),
           dict(E3=1.0, A4=0.2, E3S=0.6, A6=0.4, A7=0.5, A7b=0.4, A8=0.7),
           dict(E3=2.0, A4=1.0, E3S=1.0, A6=1.5, A7=2.0, A7b=0.9, A8=1.2)]
    vf = dict(E3=0.28125, A4=1.27, E3S=0.30, A6=0.36, A7=0.237, A7b=0.30, A8=0.237)
    d = _write(tmp_path / 'q2', [dict(_summary(str(i), kl, a3_share=None), vram_frac=dict(vf),
                                      vram_frac_128k={a: v * 0.75 for a, v in vf.items()}) for i, kl in enumerate(kls)])
    rep = ablation.write_report(d, tmp_path / 'rep')
    a7 = rep['arms']['A7']
    assert a7['ratio_a6_median'] == pytest.approx(1.25)                  # 1.2, 1.25, 1.333
    assert a7['ratio_a4_median'] == pytest.approx(2.0)                   # 1.5, 2.5, 2.0
    assert (a7['sign_e3s']['wins'], a7['sign_e3s']['losses']) == (2, 1)
    assert (rep['arms']['A8']['sign_e3s']['wins'], rep['arms']['A8']['sign_e3s']['losses']) == (0, 3)
    assert (rep['arms']['A7b']['sign_e3s']['wins'], rep['arms']['A7b']['sign_e3s']['losses']) == (3, 0)
    assert rep['vram']['A7'] == dict(median=0.237, max=0.237, median_128k=pytest.approx(0.237 * 0.75), below_q4=True)
    assert rep['vram']['A6']['below_q4'] is False and rep['vram']['E3']['below_q4'] is False   # E3 is the line itself
    assert 'sign_e3s' not in rep['arms']['E3S'] and 'sign_e3s' not in rep['arms']['A4']
    assert set(rep['churn']) == {'A6', 'A7', 'A7b', 'A8'}
    ablation.main(['--report', str(d), '--out', str(tmp_path / 'rep2')])
    out = capsys.readouterr().out
    assert 'A7 vs E3S' in out and 'A7 / A6 median KL ratio' in out and 'below q4 on every row' in out and '128K' in out
    assert any(ln.startswith('A8 ') and '(churn)' in ln for ln in out.splitlines())


# --- #101 review: the shadow selector's clauses, the report on a cut arm set, the skip notes ------------------------------

RERECORD = 'when torch changes (a uv.lock bump), re-record the digests at the base commit, before the change under test'


def test_a_lock_skip_says_to_re_record_at_the_base():
    import inspect
    for t in (test_e1_e7_and_a1_a5_logits_are_bit_identical_to_the_base,
              test_e3s_a6_a6b_logits_are_unchanged_by_the_churn_bookkeeping):
        assert 'RERECORD' in inspect.getsource(t)


def _heads_disagree(seed, amp, t0=T0, n_kv=2, d=32):
    """Random keys with the sink scaled by amp, a different random q per head: the heads disagree on pages and on how much
    the sink and the tail take, so each softmax's normaliser moves the summed page mass."""
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(1, n_kv, t0 + 1, d, generator=g)
    v = torch.randn(1, n_kv, t0 + 1, d, generator=g)
    k[..., :SMALL['sink'], :] *= amp
    q = torch.randn(1, 4 * n_kv, 1, d, generator=g) * 2
    cache = SimpleNamespace(layers={3: SimpleNamespace(keys=k[:, :, :t0], values=v[:, :, :t0])})
    return arms.Prefill(cache, {3: k[0, :, :t0]}, {3: v[0, :, :t0]}, t0), q, k, v


def _selection(q, k, sh, variant, M, *, P, sink, w_recent):
    """fp64, from the definitions: 'mix' scores the eligible tokens from the shadow and the sink and tail from the cache,
    one softmax per head over all T; 'oracle' the cache everywhere; 'eligible_only' the mix, normalised over the eligible
    tokens only; 'sink_tail_shadow' the shadow for every prefill token. Page mass summed over heads, top M, ties low."""
    qh, K, S = q[0, :, 0].double(), k[0].double(), sh.double()
    n_q, n_kv, T = qh.shape[0], K.shape[0], K.shape[1]
    rep, scale = n_q // n_kv, K.shape[-1] ** -0.5
    first, end = sink // P, max(sink // P, (T - w_recent) // P)
    elig = list(range(first * P, end * P))
    Ks = K.clone()
    if variant in ('mix', 'eligible_only'):
        Ks[:, elig] = S[:, elig]
    elif variant == 'sink_tail_shadow':
        Ks[:, :S.shape[1]] = S
    mass = [0.0] * (end - first)
    for h in range(n_q):
        lg = Ks[h // rep] @ qh[h] * scale
        w = torch.softmax(lg[elig], 0) if variant == 'eligible_only' else torch.softmax(lg, 0)[elig]
        for j, m in enumerate(w.reshape(-1, P).sum(1).tolist()):
            mass[j] += m
    return sorted(first + j for j in sorted(range(end - first), key=lambda j: (-mass[j], j))[:M])


@pytest.mark.parametrize('name, seed, amp', [('A6', 9, 6.0), ('A7', 2, 3.0)])   # seeds searched for three differences
def test_the_shadow_selector_normalises_over_all_t_with_the_sink_and_tail_from_the_cache(name, seed, amp):
    pre, q, k, v = _heads_disagree(seed, amp)
    sh = ablation.shadow(pre.cache.layers[3].keys[0].float(), ablation.ABL[name].shadow)
    want = {vt: _selection(q, k, sh, vt, 2, **SMALL) for vt in ('mix', 'oracle', 'eligible_only', 'sink_tail_shadow')}
    for other in ('oracle', 'eligible_only', 'sink_tail_shadow'):
        assert want['mix'] != want[other], other                     # each clause changes the selection here
    att = ablation.AblationAttention(ablation.ABL[name], pre, rope.inv_freq(tiny_config()), t_end=T0 + 1, M=2, **SMALL)
    att(SimpleNamespace(layer_idx=3), q, k, v, None, scaling=32 ** -0.5)
    assert sorted(att.res.selected[3][0].tolist()) == want['mix']


def test_the_report_reads_the_intersection_of_a_cut_arm_set(tmp_path, capsys):
    # a mid-run cut (#97): the first question ran every arm, the next two only the narrower --arms
    rows = [_summary('0', dict(E3=1.0, A4=0.4, E3S=0.8, A6=0.5, A7=0.6), a3_share=None)]
    rows += [_summary(str(i), dict(E3=1.0, A4=0.4, E3S=0.8, A6=0.5), a3_share=None) for i in (1, 2)]
    d = _write(tmp_path / 'cut', rows)
    rep = ablation.write_report(d, tmp_path / 'rep')
    assert set(rep['arms']) == {'A4', 'E3S', 'A6'} and set(rep['vram']) == {'E3', 'A4', 'E3S', 'A6'}
    assert rep['dropped'] == {'A7': 1} and set(rep['churn']) == {'A6'}
    assert ablation.main(['--report', str(d), '--out', str(tmp_path / 'rep2')]) == 0     # exit 0: vm.sh then writes .ok
    out = capsys.readouterr().out
    assert 'A7 dropped: ran on 1 of 3 rows, not on every row' in out


@pytest.mark.parametrize('name', ['A1', 'A2'])
def test_a_subset_arm_at_m_0_still_runs_its_own_path(tiny, name):
    # E3S's M 0 shortcut skips the scoring pass; a subset arm has no shadow, so it must not take it
    r = _decode(tiny, ablation.ABL[name], M=0, attention=ablation.AblationAttention)
    assert torch.isfinite(r.logits).all() and r.logits.shape[0] == STEPS


# --- #101 Amendment 2: vram_frac at 128K and the adoption verdict ------------------------------------------------------------

def test_vram_frac_at_128k_keeps_the_rows_fixed_bf16_part():
    # the 37,236 row: sink + tail = 1,140 tokens (sink 64, tail 1,076), M·P = 2,048; at 128K only the shadow part grows
    kw = dict(P=64, sink=64, w_recent=1_024, at=131_072)
    assert ablation.T_128K == 131_072 == 2 ** 17
    assert ablation.vram_frac('E3', 37_236, 32, **kw) == 0.28125
    assert ablation.vram_frac('E4', 37_236, 32, **kw) == 1.0
    a7 = ablation.vram_frac('A7', 37_236, 32, **kw)
    assert a7 == pytest.approx((16 * (1_140 + 2_048) + 2.5 * (131_072 - 1_140)) / (16 * 131_072))
    assert a7 == pytest.approx(0.179214, abs=1e-6)
    assert ablation.vram_frac('A8', 37_236, 32, **kw) == a7
    assert ablation.vram_frac('A4', 37_236, 32, **kw) == pytest.approx(1 + (131_072 - 1_140) * 4.5 / (16 * 131_072))
    assert ablation.vram_frac('A7', 37_236, 32, P=64, sink=64, w_recent=1_024) == ablation.vram_frac(
        'A7', 37_236, 32, P=64, sink=64, w_recent=1_024, at=37_236)        # at the row's own T: the row's value


def test_vram_frac_at_128k_recomputes_the_a3_budget_for_a6b_and_a7b():
    # round-3 review: A6b / A7b take A3's M, which grows with T: a3_m(131,072) = ceil(0.20·131,072 / 64) - 17 = 393 pages
    kw = dict(P=64, sink=64, w_recent=1_024, at=131_072)
    assert ablation.a3_m(131_072, 1_024) == 393 and ablation.a3_m(37_236, 1_024) == 100
    a7b = ablation.vram_frac('A7b', 37_236, 100, **kw)                      # the row's m, 100, is not held at 128K
    assert a7b == pytest.approx((16 * (1_140 + 393 * 64) + 2.5 * (131_072 - 1_140)) / (16 * 131_072))
    assert a7b == pytest.approx(0.355483, abs=1e-6) and a7b > ablation.Q4_FRAC
    a6b = ablation.vram_frac('A6b', 37_236, 100, **kw)
    assert a6b == pytest.approx((16 * (1_140 + 393 * 64) + 4.5 * (131_072 - 1_140)) / (16 * 131_072))
    assert a6b == pytest.approx(0.479396, abs=1e-6)
    assert ablation.vram_frac('A7', 37_236, 32, **kw) == pytest.approx(0.179214, abs=1e-6)   # the fixed M 32 stays
    assert ablation.vram_frac('A7b', 37_236, 100, P=64, sink=64, w_recent=1_024) == pytest.approx(0.3540, abs=1e-4)


# --- #103: KIVI-style shadow arms A9 / A10, the selection log, the page cache ------------------------------------------------

# sha256 of A7 / A7b / A8 decode logits at 33de578 (before #103), at the LOCKS settings, one thread
LOCKS_103 = {
    'A7': 'a59d9e5ebd1c695dd91c8d76c7f78e88ca34f3268c5d48645d3c79e414acd95c',
    'A7b': '8b04b7cb820bd988116d35d207db24d0f551df375d718278df539b41e396c339',
    'A8': '50f9436bc33af9f050926047af09ec4aef034d4f711bb6aee22f7d699c033076',
}


def test_a7_a7b_a8_logits_are_unchanged_by_103():
    import hashlib
    import platform
    import sys
    if (torch.__version__, sys.platform, platform.machine()) != LOCK_PLATFORM:
        pytest.skip(f'the locks were recorded on {LOCK_PLATFORM}; {RERECORD}')
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = tiny_model(seed=5)
        tokens = torch.randint(0, 512, (T0 + STEPS,), generator=torch.Generator().manual_seed(3))
        pre = arms.prefill(model, tokens, T0)
        got = {}
        for name in LOCKS_103:
            arm, att = ablation._arm(name)
            m = ablation.budget(name, T0 + STEPS, SMALL['w_recent'], P=16, sink=16, M=3)
            lg = arms.decode(model, pre, tokens, STEPS, arm, M=m, attention=att, **SMALL).logits
            got[name] = hashlib.sha256(lg.numpy().tobytes()).hexdigest()
    finally:
        torch.set_num_threads(threads)
    assert got == LOCKS_103


@pytest.mark.parametrize('name', ['A9', 'A10'])
def test_a9_and_a10_with_every_page_selected_equal_e4(tiny, name):
    e4 = _decode(tiny, arms.ARMS['E4'], M=10_000).logits
    assert torch.allclose(_abl(tiny, name, 10_000), e4, atol=1e-5)


def test_a9_a10_are_a6_with_the_kivi_shadows_at_m_plan():
    assert ablation.ABL['A9'] == ablation.AblArm('A9', 'shadow', select='mix', shadow='kivi2')
    assert ablation.ABL['A10'] == ablation.AblArm('A10', 'shadow', select='mix', shadow='k4v2')
    assert ablation.budget('A9', 37_236, W_RECENT) == ablation.budget('A10', 37_236, W_RECENT) == 32
    assert {'A9', 'A10'} <= set(schema.CHURN_ARMS)
    assert schema.SEL_ARMS == ('A6', 'A7', 'A9', 'A10', 'A6q', 'A11', 'A12', 'A13', 'A14')   # #105 adds the q8 arms


def test_the_kivi_shadow_groups_k_by_page_and_shares_a7s_v(tiny):
    model, _, pre = tiny
    inv = rope.inv_freq(model.config)
    a7 = ablation.AblationAttention(ablation.ABL['A7'], pre, inv, t_end=T0 + 1, M=3, **SMALL)
    for name, bits in (('A9', 2), ('A10', 4)):
        att = ablation.AblationAttention(ablation.ABL[name], pre, inv, t_end=T0 + 1, M=3, **SMALL)
        for ly, (sk, sv) in att.sh.items():
            k0 = pre.cache.layers[ly].keys[0].float()
            assert torch.equal(sk, quant.kivi_k(k0, bits, SMALL['P']))         # one group per 16-token page here
            assert torch.equal(sv, a7.sh[ly][1])                               # V exactly A7's: A9 vs A7 is a K comparison


def test_a_kivi_page_is_never_eligible_before_all_its_rows_are_in_the_prefill(tiny):
    # the shadow is built once from the prefill [0, t0); an eligible page must lie wholly inside it, else its per-channel
    # K would depend on rows not yet written. ArmAttention refuses such a window at construction (fail closed)
    model, tokens, _ = tiny
    pre = arms.prefill(model, tokens, 245)                                    # 245 = 15·16 + 5: a partial last page
    inv = rope.inv_freq(model.config)
    att = ablation.AblationAttention(ablation.ABL['A9'], pre, inv, t_end=245 + 19, M=3, **SMALL)
    assert (int(att.ids_all[-1]) + 1) * SMALL['P'] <= 240                     # the partial page [240, 245) is tail only
    with pytest.raises(ValueError, match='reaches past the prefill'):
        ablation.AblationAttention(ablation.ABL['A9'], pre, inv, t_end=245 + 64, M=3, **SMALL)


def _outlier_channel(t0=T0, n_kv=2, d=32):
    """K channel 31 offset by 100 on every token (q is 0 there); page 2 carries a strong signal on channel 0, every other
    token noise. q2g64's 64-value groups (two tokens' rows at d 32) take their step from the outlier and flatten channel 0;
    kivi2's per-channel page groups keep page 2's signal."""
    g = torch.Generator().manual_seed(0)
    k = torch.randn(1, n_kv, t0 + 1, d, generator=g) * 0.1
    v = torch.randn(1, n_kv, t0 + 1, d, generator=g)
    k[..., 31] += 100.0
    k[..., 32:48, 0] = 3.0
    q = torch.zeros(1, 4 * n_kv, 1, d)
    q[..., 0] = 10.0
    cache = SimpleNamespace(layers={3: SimpleNamespace(keys=k[:, :, :t0], values=v[:, :, :t0])})
    return arms.Prefill(cache, {3: k[0, :, :t0]}, {3: v[0, :, :t0]}, t0), q, k, v


def test_a9_selects_the_page_a7s_per_token_shadow_flattens():
    pre, q, k, v = _outlier_channel()
    inv = rope.inv_freq(tiny_config())
    got = {}
    for name in ('A4', 'A7', 'A9'):
        att = ablation.AblationAttention(ablation.ABL[name], pre, inv, t_end=T0 + 1, M=1, **SMALL)
        att(SimpleNamespace(layer_idx=3), q, k, v, None, scaling=32 ** -0.5)
        got[name] = [s.tolist() for s in att.res.selected[3]]
    assert got['A4'] == got['A9'] == [[2]] and got['A7'] != [[2]], got


# --- #103: the selection log ---------------------------------------------------------------------------------------------

def test_the_selection_log_is_int16_steps_by_layers_by_m_for_a6_a7_a9_a10(tiny):
    model, tokens, pre = tiny
    names = ('E3S', 'A6', 'A7', 'A9', 'A10', 'A6q', 'A11', 'A12', 'A13', 'A14')      # #105: the q8 arms are logged too
    s, arr = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                   small=RUN_SMALL, names=names)
    assert 'sel_E3S' not in arr
    for name in schema.SEL_ARMS:
        sel = arr[f'sel_{name}']
        assert sel.dtype == np.int16 and sel.shape == (24, len(pre.k_pre), 3)
        r = arms.decode(model, pre, tokens, 24, ablation.ABL[name], M=3, attention=ablation.AblationAttention, **SMALL)
        want = np.array([r.selected[ly] for ly in sorted(r.selected)]).transpose(1, 0, 2)
        assert np.array_equal(sel, want), name


def test_the_selection_log_refuses_ids_past_int16_and_a_short_step():
    assert ablation.selection_array({3: [[1, 2]], 7: [[3, 4]]}, 2).shape == (1, 2, 2)
    with pytest.raises(ValueError, match='int16'):
        ablation.selection_array({3: [[1, 40_000]]}, 2)
    with pytest.raises(ValueError, match='ids'):
        ablation.selection_array({3: [[1, 2], [3]]}, 2)


def test_resume_refuses_a_question_whose_npz_lacks_a_requested_selection_log(tiny, tmp_path):
    model, tokens, _ = tiny
    kw = dict(w_recent=1024, card='cpu', commit='abc', build='tiny', small=RUN_SMALL)
    assert ablation.run(model, [_row(240, 264)], lambda r: tokens, tmp_path, names=('E3S', 'A9'), **kw) == ['7']
    npz = tmp_path / 'olympiadbench-7.npz'
    kept = {k: v for k, v in np.load(npz).items() if k != 'sel_A9'}
    np.savez_compressed(npz, **kept)
    with pytest.raises(SystemExit, match='A9 selection log'):
        ablation.run(model, [_row(240, 264)], lambda r: tokens, tmp_path, names=('E3S', 'A9'), **kw)


# --- #103: vram_frac with the page cache ---------------------------------------------------------------------------------

@pytest.mark.parametrize('name, b', [('A6', 4.5), ('A7', 2.5), ('A9', 2.5), ('A10', 3.5)])
def test_vram_frac_with_a_cache_replaces_the_m_p_staging_by_c_p(name, b):
    kw = dict(P=64, sink=64, w_recent=1_024)
    assert ablation.vram_frac(name, 37_236, 32, cache=32, **kw) == ablation.vram_frac(name, 37_236, 32, **kw)   # C = M
    for c in (64, 128, 256):
        assert ablation.vram_frac(name, 37_236, 32, cache=c, **kw) == pytest.approx(
            (16 * (1_140 + c * 64) + b * 36_096) / (16 * 37_236))
        assert ablation.vram_frac(name, 37_236, 32, cache=c, at=131_072, **kw) == pytest.approx(
            (16 * (1_140 + c * 64) + b * (131_072 - 1_140)) / (16 * 131_072))           # sink, tail and C fixed at 128K


def test_the_kivi_arms_vram_frac_by_hand():
    kw = dict(P=64, sink=64, w_recent=1_024)
    want = {'A9': ((0.2371, 0.2921, 0.4021, 0.6221), (0.1792, 0.1948, 0.2261, 0.2886)),
            'A10': ((0.2977, 0.3527, 0.4627, 0.6827), (0.2412, 0.2568, 0.2880, 0.3505))}
    for name, (row, k128) in want.items():
        assert [round(ablation.vram_frac(name, 37_236, 32, cache=c, **kw), 4) for c in (32, 64, 128, 256)] == list(row)
        assert [round(ablation.vram_frac(name, 37_236, 32, cache=c, at=131_072, **kw), 4) for c in (32, 64, 128, 256)] == \
            list(k128)


def test_a_cache_smaller_than_m_or_on_an_arm_without_a_selector_is_refused():
    kw = dict(P=64, sink=64, w_recent=1_024)
    with pytest.raises(ValueError, match='cache'):
        ablation.vram_frac('A9', 37_236, 32, cache=16, **kw)
    for name in ('E3', 'A4', 'E3S'):
        with pytest.raises(ValueError, match='cache'):
            ablation.vram_frac(name, 37_236, 32, cache=64, **kw)


def test_the_summary_records_vram_frac_per_cache_capacity_for_the_logged_arms(tiny):
    model, tokens, _ = tiny
    s, _ = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                 small=RUN_SMALL, names=('E3S', 'A9'))
    kw = dict(P=16, sink=16, w_recent=32)
    assert s['vram_frac_cache'] == {'A9': {str(c): ablation.vram_frac('A9', 264, 3, cache=c, **kw) for c in schema.CACHE_C}}
    assert s['vram_frac_cache_128k'] == {'A9': {str(c): ablation.vram_frac('A9', 264, 3, cache=c, at=ablation.T_128K, **kw)
                                                for c in schema.CACHE_C}}
    for broken in (dict(s, vram_frac_cache={}), dict(s, vram_frac_cache={'A9': {'32': 0.3}}),
                   dict(s, vram_frac_cache_128k={'A9': {str(c): 1 for c in schema.CACHE_C}})):
        with pytest.raises(ValueError):
            schema.validate_ablation(broken)


# --- #103: the report, the (arm, C) verdict ------------------------------------------------------------------------------

V128 = {'A6': (0.303, 0.319, 0.350, 0.413), 'A7': (0.179, 0.195, 0.226, 0.289), 'A9': (0.179, 0.195, 0.226, 0.289),
        'A10': (0.241, 0.257, 0.288, 0.351)}                    # vram_frac_cache_128k at C = 32 / 64 / 128 / 256 (by hand)


C_103, C_105 = (32, 64, 128, 256), (32, 48, 64, 96, 128, 256)   # the capacities #103's and #105's fixtures were written at


def _per_c(t, fill):
    """{C: value} from a tuple over every C in CACHE_C, or over #103's four or #105's six; every other C gets `fill` (a
    failing value, so the earlier readings are unchanged)."""
    if len(t) == len(schema.CACHE_C):
        return dict(zip(schema.CACHE_C, t, strict=True))
    d = dict(zip(C_105 if len(t) == len(C_105) else C_103, t, strict=True))
    return {c: d.get(c, fill) for c in schema.CACHE_C}


def _pairs_rows(wins, misses, n=18, v128=None, vrow=None, kl=None):
    """n rows with E3, E3S and the arms of `wins` ({arm: rows where it beats E3S}); vram_frac_cache_128k from v128 ({arm:
    per-C tuple, or per-C tuple of per-row lists}, default V128); the cache dict {arm: {C: [per-question mean misses]}}
    from `misses` ({arm: per-C tuple})."""
    v128, vrow, rows = {**V128, **(v128 or {})}, vrow or {}, []
    for i in range(n):
        k = {'E3': 1.2, 'E3S': 1.0, **{a: (0.5 if i < w else 1.5) for a, w in wins.items()},
             **{a: f(i) for a, f in (kl or {}).items()}}
        r = _summary(str(i), k, a3_share=None)
        for key, src in (('vram_frac_cache_128k', v128), ('vram_frac_cache', vrow)):
            for a in r[key]:
                if a in src:
                    r[key][a] = {str(c): float(v[i] if isinstance(v, list) else v) for c, v in _per_c(src[a], 0.5).items()}
        rows.append(r)
    cache = {a: {c: [float(m)] * n for c, m in _per_c(misses[a], 99.0).items()} for a in wins if a in schema.SEL_ARMS}
    return rows, cache


def _read(rows, cache):
    rep = ablation.build_report(rows, cache)
    return rep, ablation.table(rep)


def test_the_103_verdict_adopts_the_one_pair_meeting_all_three():
    rows, cache = _pairs_rows(dict(A6=14, A7=3, A9=14, A10=14),
                              dict(A6=(1, 1, 1, 1), A7=(9, 5, 2, 1), A9=(6, 3, 2.0, 1), A10=(6, 4, 3, 2)))
    rep, out = _read(rows, cache)
    v = rep['verdict']
    assert set(v['pairs']) == {(a, c) for a in ('A6', 'A7', 'A9', 'A10') for c in schema.CACHE_C}
    assert v['pairs'][('A9', 128)] == dict(vram_max=0.226, vram_met=True, wins=14, n=18, sign_met=True, misses_median=2.0,
                                           misses_met=True, vram_median=0.226, g1=ablation.G1_BF16, sign_trusted=True)
    assert v['pairs'][('A9', 256)]['vram_met'] is False and v['pairs'][('A9', 64)]['misses_met'] is False
    assert v['pairs'][('A6', 32)]['vram_met'] is False and v['pairs'][('A7', 128)]['sign_met'] is False
    assert v['adopted'] == [('A9', 128)] and 'Adopted: A9 C=128' in out
    assert 'vram_frac_128k' in out and 'Amendment 1' in out                  # the line names its VRAM basis


def test_two_passing_pairs_adopt_the_lower_vram_and_a_tie_names_both():
    rows, cache = _pairs_rows(dict(A9=14, A10=14), dict(A9=(6, 2, 2, 1), A10=(2, 2, 2, 2)))
    rep, out = _read(rows, cache)
    assert rep['verdict']['adopted'] == [('A9', 64)] and 'Adopted: A9 C=64' in out      # 0.195 < A10 C=32's 0.241
    rows, cache = _pairs_rows(dict(A9=14, A10=14), dict(A9=(6, 2, 2, 1), A10=(2, 2, 2, 2)),
                              v128=dict(A10=(0.195, 0.257, 0.288, 0.351)))
    rep, out = _read(rows, cache)
    assert rep['verdict']['adopted'] == [('A9', 64), ('A10', 32)] and 'Adopted: A9 C=64, A10 C=32' in out


def test_a_pair_over_q4_at_128k_on_one_row_fails_vram():
    one = [0.226] * 17 + [0.29]                                              # median 0.226, one row over E3's line
    at = [0.226] * 17 + [0.28125]                                            # equal to E3's on one row: not below
    rows, cache = _pairs_rows(dict(A9=18, A10=18), dict(A9=(9, 9, 2, 1), A10=(9, 9, 2, 1)),
                              v128=dict(A9=(0.179, 0.195, one, 0.289), A10=(0.241, 0.257, at, 0.351)))
    rep, out = _read(rows, cache)
    p = rep['verdict']['pairs']
    assert p[('A9', 128)]['vram_max'] == 0.29 and p[('A9', 128)]['vram_met'] is False and p[('A9', 128)]['misses_met']
    assert p[('A10', 128)]['vram_met'] is False                              # < is strict
    assert rep['verdict']['adopted'] == [] and 'Adopted: none' in out


def test_amendment_1_the_vram_condition_is_128k_not_the_rows_t():
    # A9 at C 64: over q4 at the rows' T (0.29), under it at 128K (0.195): met under Amendment 1
    rows, cache = _pairs_rows(dict(A9=14), dict(A9=(6, 2, 2, 1)), vrow=dict(A9=(0.237, 0.292, 0.402, 0.622)))
    rep, out = _read(rows, cache)
    assert rep['verdict']['pairs'][('A9', 64)]['vram_met'] is True and rep['verdict']['adopted'] == [('A9', 64)]


def test_the_cache_misses_bound_is_g1_at_a_bf16_page_and_n_is_noted():
    rows, cache = _pairs_rows(dict(A9=13), dict(A9=(9, 2.7, ablation.G1_BF16, 1)), n=16)
    rep, out = _read(rows, cache)
    p = rep['verdict']['pairs']
    assert p[('A9', 64)]['misses_met'] is False and p[('A9', 128)]['misses_met'] is True     # 2.7 > 2.685 >= itself
    assert rep['verdict']['adopted'] == [('A9', 128)]
    line = next(ln for ln in out.splitlines() if ln.startswith('A9 ') and 'C=128' in ln)
    assert '13/16' in line and 'n = 16, not the registered 18' in line and '2.685 bf16 pages' in line


def test_the_a9_over_a7_reading_and_the_early_cut():
    rows, cache = _pairs_rows(dict(A7=0, A9=12, A10=13), dict(A7=(9,) * 4, A9=(9,) * 4, A10=(9,) * 4),
                              kl=dict(A7=lambda i: 2.0))
    rep, out = _read(rows, cache)
    assert rep['a9_a7'] == dict(median=pytest.approx(0.25), confirms=True)   # 0.5 / 2.0 and 1.5 / 2.0: median 0.25
    assert 'confirms the K-per-channel root cause' in out
    assert rep['early_cut'] == {'A9': dict(losses=6, cut=True), 'A10': dict(losses=5, cut=False)}
    assert 'A9 vs E3S: 6 losses, cut (> 5 losses)' in out and 'A10 vs E3S: 5 losses' in out
    assert 'A10 vs E3S: 5 losses, cut' not in out
    assert 'neither A9 nor A10 wins' not in out                              # A10 has 13
    rows, cache = _pairs_rows(dict(A7=18, A9=12), dict(A7=(9,) * 4, A9=(9,) * 4), kl=dict(A7=lambda i: 0.9))
    rep, out = _read(rows, cache)
    assert rep['a9_a7']['confirms'] is False and 'does not confirm' in out    # 0.5 / 0.9 and 1.5 / 0.9
    assert 'neither A9 nor A10 wins vs E3S: next round sweeps 3-bit K and pre-RoPE K' in out


def test_the_103_lines_only_for_arms_that_ran():
    rows, cache = _pairs_rows(dict(A6=14), dict(A6=(1, 1, 1, 1)))
    rep, out = _read(rows, cache)
    assert set(rep['verdict']['pairs']) == {('A6', c) for c in schema.CACHE_C}
    assert 'a9_a7' not in rep and 'early_cut' not in rep and 'neither A9 nor A10' not in out and 'Adopted: none' in out


def test_the_report_reads_the_cache_misses_from_the_selection_logs(tmp_path, capsys):
    # A9's log: two new pages every step, never re-referenced: 2 misses a step at every C; A6's: the same two pages
    rows, _ = _pairs_rows(dict(A6=14, A9=14), dict(A6=(0,) * 4, A9=(0,) * 4), n=3)
    new = np.arange(8, dtype=np.int16).reshape(4, 1, 2).repeat(2, 1)        # [4 steps, 2 layers, 2]
    d = _write(tmp_path / 'c', rows, sels={(r['id'], 'A9'): new for r in rows})
    rep = ablation.write_report(d, tmp_path / 'rep')
    assert all(rep['cache']['A9'][c]['misses_mean_median'] == 2.0 for c in schema.CACHE_C)
    assert all(rep['cache']['A6'][c]['misses_mean_median'] == 0.0 for c in schema.CACHE_C)
    ablation.main(['--report', str(d), '--out', str(tmp_path / 'rep2')])
    out = capsys.readouterr().out
    assert 'page cache (LRU)' in out and 'no cache' in out
    (d / 'olympiadbench-1.npz').unlink()
    np.savez_compressed(d / 'olympiadbench-1.npz', kl=np.zeros(1))
    with pytest.raises(ValueError, match='selection log'):
        ablation.write_report(d, tmp_path / 'rep3')


def test_the_warm_up_excluded_misses_are_context_and_the_verdict_ignores_them():
    rows, cache = _pairs_rows(dict(A9=14), dict(A9=(6, 3.0, 2.0, 1)))
    warm = {'A9': {c: [m] * 18 for c, m in _per_c((1.0, 1.0, 9.0, 9.0), 9.0).items()}}
    rep = ablation.build_report(rows, cache, warm)
    out = ablation.table(rep)
    assert rep['cache']['A9'][64]['misses_warm_mean_median'] == 1.0 and rep['cache']['A9'][64]['misses_mean_median'] == 3.0
    p = rep['verdict']['pairs']
    assert p[('A9', 64)]['misses_met'] is False and p[('A9', 128)]['misses_met'] is True    # from step 1, as registered
    assert rep['verdict']['adopted'] == [('A9', 128)]
    assert 'context, excludes warm-up; not used by the verdict' in out
    rep = ablation.build_report(rows, cache)                                     # no warm-up figures: the column is '-'
    assert 'misses_warm_mean_median' not in rep['cache']['A9'][64]


def test_the_report_reads_the_warm_up_excluded_misses_from_the_logs(tmp_path):
    # A9 cycles 4 steps of two new pages (8 pages, 40 steps, 2 layers): from step 1, 2 misses at steps 1-3 then none;
    # after the warm-up (C 32 / M 2 = 16 steps) none; at C 128 / 256 (64 / 128 steps) no step is left: NaN
    rows, _ = _pairs_rows(dict(A9=14), dict(A9=(0,) * 4), n=3)
    cyc = np.array([[2 * (t % 4), 2 * (t % 4) + 1] for t in range(40)], np.int16)[:, None, :].repeat(2, 1)
    d = _write(tmp_path / 'w', rows, sels={(r['id'], 'A9'): cyc for r in rows})
    rep = ablation.write_report(d, tmp_path / 'rep')
    c = rep['cache']['A9']
    assert c[32]['misses_mean_median'] == pytest.approx(6 / 39) and c[32]['misses_warm_mean_median'] == 0.0
    assert c[64]['misses_warm_mean_median'] == 0.0 and math.isnan(c[128]['misses_warm_mean_median'])


# --- #105: the q8_0 refine (A6q, A11-A14), E1b, the A9 / A10 locks ---------------------------------------------------------

# sha256 of the decode logits recorded at base 411d107, before #105 changed anything; as LOCKS (same setup, platform-specific)
LOCKS_105 = {
    'A9': '1d0c6c144058580fa200b07eab626e91a6fbd9eaeb1b1493240a661d1511100a',
    'A10': 'b0213333d1b860cfccd5a2d7ca490b89ff21bea64b3aacdc41e9ddc166518f6d',
}
Q8_ARMS = ('A6q', 'A11', 'A12', 'A13', 'A14')


def test_a9_a10_logits_are_unchanged_by_105():
    import hashlib
    import platform
    import sys
    if (torch.__version__, sys.platform, platform.machine()) != LOCK_PLATFORM:
        pytest.skip(f'the locks were recorded on {LOCK_PLATFORM}; {RERECORD}')
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = tiny_model(seed=5)
        tokens = torch.randint(0, 512, (T0 + STEPS,), generator=torch.Generator().manual_seed(3))
        pre = arms.prefill(model, tokens, T0)
        got = {}
        for name in LOCKS_105:
            arm, att = ablation._arm(name)
            m = ablation.budget(name, T0 + STEPS, SMALL['w_recent'], P=16, sink=16, M=3)
            lg = arms.decode(model, pre, tokens, STEPS, arm, M=m, attention=att, **SMALL).logits
            got[name] = hashlib.sha256(lg.numpy().tobytes()).hexdigest()
    finally:
        torch.set_num_threads(threads)
    assert got == LOCKS_105


def test_the_105_arms_are_a6s_design_with_their_shadow_and_a_q8_0_refine():
    want = {'A6q': 'q4_0', 'A11': 'k2v4', 'A12': 'k3v3', 'A13': 'k3v4', 'A14': 'k4v3'}
    for name, sh in want.items():
        a = ablation.ABL[name]
        assert (a.cold, a.select, a.shadow, a.refine, a.kv) == ('shadow', 'mix', sh, 'q8_0', 'bf16'), name
        assert ablation.budget(name, 37_236, W_RECENT) == 32
    assert all(a.refine == 'bf16' for n, a in ablation.ABL.items()                                     # #113; #132's nest4
               if n not in want and n not in ablation.RING_C and n not in ablation.NEW_132)
    assert ablation._arm('E1b') == (arms.ARMS['E1'], arms.ArmAttention)          # E1's own arm and path
    assert schema.ABLATION_ARMS[-21:-15] == ('E1b', 'A6q', 'A11', 'A12', 'A13', 'A14')                   # #113 follows
    assert set(Q8_ARMS) <= set(schema.CHURN_ARMS) and 'E1b' not in schema.CHURN_ARMS
    assert ablation._arms('E3,E3S,E1b,A6q,A11,A12,A13,A14') == ('E3', 'E3S', 'E1b', 'A6q', 'A11', 'A12', 'A13', 'A14')


@pytest.mark.parametrize('kind', ['k2v4', 'k3v3', 'k3v4', 'k4v3'])
def test_the_ablation_kivi_shadow_is_quants_kivi_at_head_dim_256(kind):
    g = torch.Generator().manual_seed(4)
    k, v = torch.randn(2, 200, 256, generator=g), torch.randn(2, 200, 256, generator=g) * 3
    got, want = ablation.shadow_kv(k, v, kind, 64), quant.kivi(k, v, *quant.KIVI[kind], 64)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


class _Rows(ablation.AblationAttention):
    """Records each step's exact rows as the arm attends them: {layer: (exact positions, K rows, V rows)}, the last step."""
    seen = {}

    def _exact_rows(self, layer, k, v, exact, tail):
        ke, ve = super()._exact_rows(layer, k, v, exact, tail)
        _Rows.seen[layer] = (exact.clone(), ke.clone(), ve.clone(), tail)
        return ke, ve


def test_a6qs_selected_rows_are_e2s_q8_0_rows_bit_for_bit_and_the_rest_bf16(tiny):
    e2 = _decode(tiny, arms.ARMS['E2'], M=3, keep_kv=True).kv          # E2's q8_0 cache, as attended at the last step
    e1 = _decode(tiny, arms.ARMS['E1'], M=3, keep_kv=True).kv          # the bf16 cache
    _Rows.seen = {}
    r = _decode(tiny, ablation.ABL['A6q'], M=3, attention=_Rows)
    assert set(_Rows.seen) == set(e2) and _Rows.seen
    for layer, (exact, ke, ve, tail) in _Rows.seen.items():
        tok = torch.tensor([p * 16 + i for p in r.selected[layer][-1] for i in range(16)])
        ref = (exact >= SMALL['sink']) & (exact < tail)
        assert torch.equal(exact[ref], tok)                             # the refined rows are the selected pages' tokens
        assert ke.dtype == ve.dtype == torch.float32
        assert torch.equal(ke[:, ref].view(torch.int32), e2[layer][0][:, tok].view(torch.int32))
        assert torch.equal(ve[:, ref].view(torch.int32), e2[layer][1][:, tok].view(torch.int32))
        pre = ~ref & (exact < T0)              # the sink and the tail stay bf16: the prefill's rows are E1's (the window's
        assert pre.sum() > SMALL['sink']       # rows depend on the arm's own earlier outputs)
        assert torch.equal(ke[:, pre], e1[layer][0][:, exact[pre]].float())
        assert torch.equal(ve[:, pre], e1[layer][1][:, exact[pre]].float())
        assert not torch.equal(ke[:, ref], e1[layer][0][:, tok].float())       # the refine changed something


def test_a6s_exact_rows_stay_the_bf16_cache(tiny):
    e1 = _decode(tiny, arms.ARMS['E1'], M=3, keep_kv=True).kv
    _Rows.seen = {}
    _decode(tiny, ablation.ABL['A6'], M=3, attention=_Rows)
    assert _Rows.seen
    for layer, (exact, ke, ve, _) in _Rows.seen.items():
        pre = exact < T0                       # the prefill's rows; the window's depend on the arm's own outputs
        assert ke.dtype == e1[layer][0].dtype
        assert torch.equal(ke[:, pre], e1[layer][0][:, exact[pre]]) and torch.equal(ve[:, pre], e1[layer][1][:, exact[pre]])


@pytest.mark.parametrize('seed', [11, 12, 13])
def test_a6q_selects_what_a6_selects_from_the_same_inputs(tiny, seed):
    # the refine is applied after the selection: the same (q, K, V) into both arms gives the same pages
    model, _, pre = tiny
    inv = rope.inv_freq(model.config)
    layer = 3
    k, v = pre.cache.layers[layer].keys, pre.cache.layers[layer].values
    n_kv, d = k.shape[1], k.shape[-1]
    g = torch.Generator().manual_seed(seed)
    key = torch.cat([k, torch.randn(1, n_kv, 1, d, generator=g)], 2)
    value = torch.cat([v, torch.randn(1, n_kv, 1, d, generator=g)], 2)
    q = torch.randn(1, 4 * n_kv, 1, d, generator=g) * 3
    sel = {}
    for name in ('A6', 'A6q'):
        att = ablation.AblationAttention(ablation.ABL[name], pre, inv, t_end=T0 + 1, M=3, **SMALL)
        att(SimpleNamespace(layer_idx=layer), q, key.clone(), value.clone(), None, scaling=d ** -0.5)
        sel[name] = att.res.selected[layer]
    assert [s.tolist() for s in sel['A6']] == [s.tolist() for s in sel['A6q']]


def test_a6q_selects_what_a6_selects_at_the_first_full_attention_layer_over_a_decode(tiny):
    # the first full-attention layer's query does not depend on any attention output, so its selection is A6's at every
    # step; deeper layers see the refined outputs, and their selection may differ by construction
    a6 = _decode(tiny, ablation.ABL['A6'], M=3, attention=ablation.AblationAttention).selected
    a6q = _decode(tiny, ablation.ABL['A6q'], M=3, attention=ablation.AblationAttention).selected
    first = min(a6)
    assert a6q[first] == a6[first]


class _EligibleQ8(arms.ArmAttention):
    """An independent formulation of 'every eligible page selected, refined to q8_0': dense attention over the bf16 cache
    with every eligible token's K and V replaced by its q8_0 row (quant.qdq on the cache rows); nothing from ablation."""

    def _kv(self, layer, key, value):
        k, v = key[0].float().clone(), value[0].float().clone()
        T = k.shape[1]
        first, end = SMALL['sink'] // SMALL['P'], max(SMALL['sink'] // SMALL['P'], (T - SMALL['w_recent']) // SMALL['P'])
        tok = torch.arange(first * SMALL['P'], end * SMALL['P'])
        k[:, tok], v[:, tok] = qdq(k[:, tok], 'q8_0'), qdq(v[:, tok], 'q8_0')
        return k, v


@pytest.mark.parametrize('name', Q8_ARMS)
def test_a_q8_arm_with_every_page_selected_equals_dense_attention_over_q8_0_eligible_rows(tiny, name):
    want = _decode(tiny, arms.ARMS['E1'], M=3, attention=_EligibleQ8).logits
    got = _abl(tiny, name, 10_000)
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()
    assert not torch.allclose(got, _decode(tiny, arms.ARMS['E4'], M=10_000).logits, atol=1e-7)   # the refine is visible


def test_e1b_runs_the_dense_bf16_decode_again(tiny):
    model, tokens, _ = tiny
    calls = []
    h = model.register_forward_pre_hook(lambda mod, args: calls.append(1))
    try:
        kw = dict(w_recent=1024, card='cpu', commit='abc', build='tiny', small=RUN_SMALL)
        ablation.run_question(model, tokens, _row(240, 264), names=('E3',), **kw)
        base = len(calls)
        s, arr = ablation.run_question(model, tokens, _row(240, 264), names=('E3', 'E1b'), **kw)
    finally:
        h.remove()
    assert base == 1 + 2 * 24                                     # the prefill, E1, E3
    assert len(calls) - base == 1 + 3 * 24                        # E1b is a third decode, not a copy of E1's logits
    assert s['kl_mean']['E1b'] >= 0 and np.isfinite(s['kl_mean']['E1b'])
    assert s['vram_frac']['E1b'] == 1.0 and list(arr['arms']) == ['E3', 'E1b']


def test_the_q8_arms_count_the_m_p_staging_and_the_cache_at_8_5_bits():
    T, kw = 37_236, dict(P=64, sink=64, w_recent=1_024)
    for name, b in (('A6q', 4.5), ('A11', 3.5), ('A12', 3.5), ('A13', 4.0), ('A14', 4.0)):
        assert ablation.refine_bits(name) == 8.5
        assert ablation.vram_frac(name, T, 32, **kw) == pytest.approx((16 * 1_140 + b * 36_096 + 8.5 * 32 * 64) / (16 * T))
        assert ablation.vram_frac(name, T, 32, cache=64, at=131_072, **kw) == pytest.approx(
            (16 * 1_140 + b * 129_932 + 8.5 * 64 * 64) / (16 * 131_072))
    for name in ('A6', 'A6b', 'A7', 'A7b', 'A8', 'A9', 'A10', 'E3S', 'A4'):
        assert ablation.refine_bits(name) == 16


def test_a_q8_arms_run_records_kl_vram_and_churn(tiny):
    model, tokens, _ = tiny
    s, arr = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                   small=RUN_SMALL, names=('E3S', 'A6q', 'A12'))
    assert all(s['invariants'].values()) and set(s['kl_mean']) == {'E3S', 'A6q', 'A12'}
    assert s['vram_frac']['A6q'] == ablation.vram_frac('A6q', 264, 3, P=16, sink=16, w_recent=32)
    assert {'a6q_misses_mean', 'a12_misses_mean'} <= set(s) and 'misses_A6q' in arr


# --- #105: the page cache at C = 48 and 96, q8_0 cache bytes -----------------------------------------------------------------

def test_the_q8_arms_cache_vram_at_128k_by_hand_at_t_37236():
    # sink + tail 1,140, eligible 129,932 at 128K; the C·P cache at 8.5 bits (q8_0), at 16 for a bf16 refine
    kw = dict(P=64, sink=64, w_recent=1_024, at=131_072)
    want = {('A6q', 48): 0.2999525, ('A11', 48): 0.2379961, ('A12', 48): 0.2379961, ('A13', 96): 0.2814255,
            ('A14', 96): 0.2814255, ('A6', 48): 0.3109388}
    for (name, c), v in want.items():
        assert ablation.vram_frac(name, 37_236, 32, cache=c, **kw) == pytest.approx(v, abs=1e-7), (name, c)
    # by hand: (16·1,140 + 4.0·129,932 + 8.5·96·64) / (16·131,072) = 590,192 / 2,097,152, just over E3's line
    assert ablation.vram_frac('A13', 37_236, 32, cache=96, **kw) == pytest.approx(590_192 / 2_097_152)
    assert ablation.vram_frac('A13', 37_236, 32, cache=96, **kw) > ablation.Q4_FRAC
    assert ablation.vram_frac('A13', 37_236, 32, cache=64, **kw) < ablation.Q4_FRAC


def test_the_summary_records_the_q8_arms_cache_vram_at_every_c(tiny):
    model, tokens, _ = tiny
    s, arr = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                   small=RUN_SMALL, names=('E3S', 'A6q', 'A13'))
    kw = dict(P=16, sink=16, w_recent=32)
    for a in ('A6q', 'A13'):
        assert s['vram_frac_cache'][a] == {str(c): ablation.vram_frac(a, 264, 3, cache=c, **kw) for c in schema.CACHE_C}
        assert s['vram_frac_cache_128k'][a] == {str(c): ablation.vram_frac(a, 264, 3, cache=c, at=ablation.T_128K, **kw)
                                                for c in schema.CACHE_C}
        assert arr[f'sel_{a}'].shape == (24, 2, 3)


# --- #105: the report: G1 per arm, the noise floor, the early cut, V vs K -------------------------------------------------

V128_Q8 = {'A6q': (0.296, 0.300, 0.304, 0.312, 0.321, 0.354), 'A11': (0.234, 0.238, 0.242, 0.250, 0.259, 0.292),
           'A12': (0.234, 0.238, 0.242, 0.250, 0.259, 0.292), 'A13': (0.265, 0.269, 0.273, 0.2814, 0.290, 0.323),
           'A14': (0.265, 0.269, 0.273, 0.2814, 0.290, 0.323)}     # vram_frac_cache_128k at every C, near the hand values
NOT_MET = (99.0,) * 6


def _rows_105(wins, misses, kl=None, n=18):
    return _pairs_rows(wins, misses, n=n, v128={a: V128_Q8[a] for a in wins if a in V128_Q8}, kl=kl)


def test_g1_is_per_arm_from_the_page_bytes_of_its_refine():
    from phase1a.constants import PAGE_BYTES_BF16, PAGE_BYTES_Q8_0
    assert {a: ablation.page_bytes(a) for a in ('A6q', 'A11', 'A14')} == dict.fromkeys(('A6q', 'A11', 'A14'), PAGE_BYTES_Q8_0)
    assert {a: ablation.page_bytes(a) for a in ('A6', 'A7', 'A9', 'A10')} == dict.fromkeys(('A6', 'A7', 'A9', 'A10'),
                                                                                         PAGE_BYTES_BF16)
    assert ablation.g1('A6q') == ablation.G1_BUDGET == 5.05 and ablation.g1('A6') == ablation.G1_BF16
    assert round(ablation.G1_BF16, 3) == 2.685
    rows, cache = _rows_105(dict(A6q=14, A6=14), dict(A6q=(9, 5.05, 5.06, 9, 9, 9), A6=(9, 2.7, 2.68, 9, 9, 9)))
    rep, out = _read(rows, cache)
    p = rep['verdict']['pairs']
    assert p[('A6q', 48)]['misses_met'] is True and p[('A6q', 64)]['misses_met'] is False      # <= 5.05, a q8_0 page
    assert p[('A6', 48)]['misses_met'] is False and p[('A6', 64)]['misses_met'] is True        # <= 2.685, a bf16 page
    assert p[('A6q', 48)]['g1'] == 5.05 and p[('A6', 48)]['g1'] == ablation.G1_BF16
    q8 = next(ln for ln in out.splitlines() if ln.startswith('A6q') and 'C=48' in ln)
    bf = next(ln for ln in out.splitlines() if ln.startswith('A6 ') and 'C=48' in ln)
    assert '<= 5.050 q8_0 pages' in q8 and '<= 2.685 bf16 pages' in bf


def test_a_q8_arm_passing_all_three_is_adopted_at_its_lowest_vram():
    rows, cache = _rows_105(dict(A11=14, A6q=14), dict(A11=(9, 4.0, 3.0, 2.0, 1.0, 1.0), A6q=(9, 4.0, 3.0, 2.0, 1.0, 1.0)))
    rep, out = _read(rows, cache)
    assert rep['verdict']['adopted'] == [('A11', 48)] and 'Adopted: A11 C=48' in out        # 4.0 misses: over 2.685
    assert rep['verdict']['pairs'][('A6q', 48)]['vram_met'] is False                          # 0.300: over q4


def _noise_kl(e1b, **arms_):
    return dict(E1b=lambda i: e1b, **{a: (lambda i, v=v: v) for a, v in arms_.items()})


def test_the_noise_floor_trips_at_0_3_and_distrusts_the_sign_test_of_an_arm_within_2x_of_e3s():
    # E3S's KL is 1.0 on every row; E1b's 0.3: the ratio of medians is exactly 0.3, which trips (>=)
    kl = dict(_noise_kl(0.3), A11=lambda i: 0.45 if i < 14 else 1.5,        # median 0.45: outside 2x (below 0.5)
              A13=lambda i: 0.6 if i < 14 else 1.5,                         # median 0.6: within
              A12=lambda i: 2.5, A14=lambda i: 2.0)                         # 2.5: outside (above 2); 2.0: within, inclusive
    rows, cache = _rows_105(dict(A11=14, A12=0, A13=14, A14=0, E1b=0), dict(A11=(9, 4.0, 9, 9, 9, 9), A12=NOT_MET,
                                                                           A13=(4.0,) * 6, A14=NOT_MET), kl=kl)
    rep, out = _read(rows, cache)
    assert rep['noise_floor'] == dict(e1b_median=0.3, e3s_median=1.0, ratio=pytest.approx(0.3), tripped=True)
    p = rep['verdict']['pairs']
    assert p[('A11', 48)]['sign_trusted'] is True and p[('A11', 48)]['sign_met'] is True
    assert p[('A13', 32)]['sign_trusted'] is False and p[('A13', 32)]['sign_met'] is False and p[('A13', 32)]['wins'] == 14
    assert p[('A12', 32)]['sign_trusted'] is True and p[('A14', 32)]['sign_trusted'] is False
    assert rep['verdict']['adopted'] == [('A11', 48)]                       # A13 C=32 met VRAM and misses, not the sign
    line = next(ln for ln in out.splitlines() if ln.startswith('noise floor'))
    assert 'median KL(E1b) / median KL(E3S) 0.300' in line and 'measurement problem first' in line
    assert '>= 0.3' in line and 'within 2x' in line and 'not met' in line   # the rule, printed
    a13 = next(ln for ln in out.splitlines() if ln.startswith('A13') and 'C=32' in ln)
    assert '14/18 not trusted (noise floor)' in a13 and 'vs E3S 14/18 met' not in a13
    # the 0.5 bound is inclusive too
    rows, cache = _rows_105(dict(A13=14, E1b=0), dict(A13=(4.0,) * 6), kl=dict(_noise_kl(0.3), A13=lambda i: 0.5 if i < 14
                                                                                        else 1.5))
    assert _read(rows, cache)[0]['verdict']['pairs'][('A13', 32)]['sign_trusted'] is False


def test_the_noise_floor_below_0_3_trusts_every_sign_test():
    kl = dict(_noise_kl(0.29), A13=lambda i: 0.6 if i < 14 else 1.5)
    rows, cache = _rows_105(dict(A13=14, E1b=0), dict(A13=(4.0,) * 6), kl=kl)
    rep, out = _read(rows, cache)
    assert rep['noise_floor']['tripped'] is False
    assert rep['verdict']['pairs'][('A13', 32)]['sign_trusted'] is True and rep['verdict']['adopted'] == [('A13', 32)]
    line = next(ln for ln in out.splitlines() if ln.startswith('noise floor'))
    assert '0.290' in line and 'measurement problem first' not in line
    rows, cache = _rows_105(dict(A13=14, E1b=0), dict(A13=(4.0,) * 6), kl=dict(_noise_kl(0.0), A13=lambda i: 0.6))
    assert _read(rows, cache)[0]['noise_floor'] == dict(e1b_median=0.0, e3s_median=1.0, ratio=0.0, tripped=False)


def test_no_noise_floor_without_e1b():
    rows, cache = _rows_105(dict(A13=14), dict(A13=(4.0,) * 6))
    rep, out = _read(rows, cache)
    assert 'noise_floor' not in rep and 'noise floor' not in out
    assert rep['verdict']['pairs'][('A13', 32)]['sign_trusted'] is True


def test_the_105_early_cut_reads_cut_decided_or_open():
    kl = dict(A14=lambda i: 0.5 if i < 10 else (1.0 if i < 15 else 1.5))     # 10 wins, 5 ties, 3 losses
    rows, cache = _rows_105(dict(A11=14, A12=12, A13=13, A14=0), dict(A11=NOT_MET, A12=NOT_MET, A13=NOT_MET, A14=NOT_MET),
                            kl=kl)
    rep, out = _read(rows, cache)
    assert rep['early_cut_105'] == {'A11': dict(wins=14, losses=4, state='decided', trusted=True),
                                    'A12': dict(wins=12, losses=6, state='cut', trusted=True),
                                    'A13': dict(wins=13, losses=5, state='decided', trusted=True),
                                    'A14': dict(wins=10, losses=3, state='open', trusted=True)}
    assert rep['can_stop'] is False and 'the run can stop' not in out
    assert 'A12 vs E3S: 12 wins, 6 losses: cut' in out and 'A13 vs E3S: 13 wins, 5 losses: decided' in out
    assert 'A14 vs E3S: 10 wins, 3 losses: open' in out
    rows, cache = _rows_105(dict(A11=14, A12=12), dict(A11=NOT_MET, A12=NOT_MET))
    rep, out = _read(rows, cache)
    assert rep['can_stop'] is True and 'every candidate cut or decided: the run can stop' in out
    rows, cache = _rows_105(dict(A6q=0), dict(A6q=NOT_MET))
    rep, out = _read(rows, cache)
    assert 'early_cut_105' not in rep and 'can stop' not in out              # A6q is the control, not a candidate


def test_the_v_vs_k_attribution_names_only_the_lower_median_kl():
    kl = dict(A11=lambda i: 0.5, A12=lambda i: 1.0 if i < 10 else 0.25, A13=lambda i: 1.0, A14=lambda i: 1.0)
    rows, cache = _rows_105(dict(A11=0, A12=0, A13=0, A14=0), dict(A11=NOT_MET, A12=NOT_MET, A13=NOT_MET, A14=NOT_MET),
                            kl=kl)
    rep, out = _read(rows, cache)
    a = rep['attribution']
    assert a['K2V4 vs K3V3']['ratio_median'] == pytest.approx(0.5)          # 0.5 on 10 rows, 2.0 on 8
    assert (a['K2V4 vs K3V3']['sign']['wins'], a['K2V4 vs K3V3']['sign']['losses']) == (10, 8)
    assert a['K2V4 vs K3V3']['lower'] == 'A11' and a['K3V4 vs K4V3']['lower'] is None
    line = next(ln for ln in out.splitlines() if ln.startswith('K2V4 vs K3V3'))
    assert 'A11 / A12 median KL ratio 0.500' in line and 'A11 vs A12: 10 wins, 8 losses, 0 ties' in line
    assert line.endswith('lower median KL: A11')
    assert next(ln for ln in out.splitlines() if ln.startswith('K3V4 vs K4V3')).endswith('lower median KL: neither (equal)')
    assert not any(w in out.lower() for w in ('dominant', 'root cause of v', 'v precision', 'k precision'))
    rows, cache = _rows_105(dict(A11=0, A13=0), dict(A11=NOT_MET, A13=NOT_MET))
    rep, out = _read(rows, cache)
    assert 'attribution' not in rep and 'K2V4 vs K3V3' not in out           # each pair only when both arms ran


def test_a_tripped_noise_floor_also_distrusts_the_early_cut_and_the_v_vs_k_sign_tests_within_2x():
    # the registered rule: sign tests between arms within 2x of each other are not trusted. A11 (median 0.6) and A13
    # (median 1.5) are within 2x of E3S (1.0); A12 (median 2.5) is not; A11 / A12 are 0.24 apart, A13 / A14 within 2x
    kl = dict(_noise_kl(0.5), A11=lambda i: 0.6 if i < 14 else 1.5, A12=lambda i: 2.5, A13=lambda i: 1.5,
              A14=lambda i: 1.2)
    rows, cache = _rows_105(dict(A11=14, A12=0, A13=0, A14=0), dict(A11=NOT_MET, A12=NOT_MET, A13=NOT_MET, A14=NOT_MET),
                            kl=kl)
    rep, out = _read(rows, cache)
    assert rep['noise_floor']['tripped'] is True
    cut = rep['early_cut_105']
    assert cut['A11'] == dict(wins=14, losses=4, state='decided', trusted=False)
    assert cut['A12'] == dict(wins=0, losses=18, state='cut', trusted=True)
    assert cut['A13']['trusted'] is False and cut['A14']['trusted'] is False
    assert rep['can_stop'] is False and 'the run can stop' not in out       # an untrusted decision does not stop the run
    assert 'A11 vs E3S: 14 wins, 4 losses: decided (cut > 5 losses, decided >= 13 wins); not trusted (noise floor)' in out
    att = rep['attribution']
    assert att['K2V4 vs K3V3']['trusted'] is True and att['K3V4 vs K4V3']['trusted'] is False
    k34 = next(ln for ln in out.splitlines() if ln.startswith('K3V4 vs K4V3'))
    assert k34.endswith('lower median KL: A14; sign test not trusted (noise floor)')
    assert next(ln for ln in out.splitlines() if ln.startswith('K2V4 vs K3V3')).endswith('lower median KL: A11')
    rows, cache = _rows_105(dict(A11=14, A12=12), dict(A11=NOT_MET, A12=NOT_MET))      # no E1b: every reading trusted
    rep, out = _read(rows, cache)
    assert all(e['trusted'] for e in rep['early_cut_105'].values()) and rep['can_stop'] is True


def test_the_105_arm_set_runs_and_reports_end_to_end(tiny, tmp_path, capsys):
    # the smoke's exact path on the tiny model: run() with ARMS, then --report; E1b's KL may be exactly 0 here
    model, tokens, _ = tiny
    names = ablation._arms('E3,E3S,E1b,A6q,A11,A12,A13,A14')
    rows = [_row(240, 264, qid=q) for q in 'ab']
    kw = dict(w_recent=1024, card='cpu', commit='abc', build='tiny', small=RUN_SMALL)
    assert ablation.run(model, rows, lambda r: tokens, tmp_path / 'run', names=names, **kw) == ['a', 'b']
    capsys.readouterr()
    assert ablation.main(['--report', str(tmp_path / 'run'), '--out', str(tmp_path / 'rep')]) == 0
    out = capsys.readouterr().out
    rep = json.loads((tmp_path / 'rep' / 'report.json').read_text())
    assert set(rep['arms']) == set(names) - {'E3'} and 'noise_floor' in rep and 'noise floor:' in out
    assert {k.split(' ')[0] for k in rep['verdict']['pairs']} == {'A6q', 'A11', 'A12', 'A13', 'A14'}
    assert set(rep['early_cut_105']) == {'A11', 'A12', 'A13', 'A14'} and set(rep['attribution']) == set(ablation.ATTRIBUTION)
    assert 'Adopted:' in out and 'K2V4 vs K3V3' in out


# #108: the q8_0-refine arms' logits, recorded at 7de9eba before the chunked prefill (#108 changes arms.prefill above
# PREFILL_CHUNK_ABOVE only; at T0 = 240 the prefill is the one-shot path these were recorded on)
LOCKS_108 = {
    'A6q': '8513cd48e0a65e674ea0c408fb8e894bb91bbfb01047ee6e511d9db4231f6203',
    'A11': 'c1f9ede343bb3b764b0946b49d2e17463c8856a1cbf79afbff247e99601b1e27',
    'A12': '4119f0751dfaa11ee0c67f9fc1d90362bf8f511f0bc120b2352d058ce4087481',
    'A13': '9ca84ca84d252636c15f2dd24f9524bd2351498108ecbff1c8c042cf5ca36c73',
    'A14': '9afd1bbbfe18397d1cb8301c6779600b1ddaaf5c5d2a5b84864438f015d4dd0b',
}


def test_the_q8_arms_logits_are_unchanged_by_108():
    import hashlib
    import platform
    import sys
    if (torch.__version__, sys.platform, platform.machine()) != LOCK_PLATFORM:
        pytest.skip(f'the locks were recorded on {LOCK_PLATFORM}; {RERECORD}')
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = tiny_model(seed=5)
        tokens = torch.randint(0, 512, (T0 + STEPS,), generator=torch.Generator().manual_seed(3))
        pre = arms.prefill(model, tokens, T0)
        got = {}
        for name in LOCKS_108:
            arm, att = ablation._arm(name)
            m = ablation.budget(name, T0 + STEPS, SMALL['w_recent'], P=16, sink=16, M=3)
            lg = arms.decode(model, pre, tokens, STEPS, arm, M=m, attention=att, **SMALL).logits
            got[name] = hashlib.sha256(lg.numpy().tobytes()).hexdigest()
    finally:
        torch.set_num_threads(threads)
    assert got == LOCKS_108


# --- #108: the long-context verdict ------------------------------------------------------------------------------------------

def test_the_cache_capacities_are_108s_nine():
    assert schema.CACHE_C == (32, 48, 64, 96, 128, 160, 192, 224, 256)
    assert ablation.DESIGN_C == (48, 64, 96, 128, 160, 192, 224, 256)


def test_rule_4s_vram_bound_reaches_c_192_and_never_224_or_256_in_the_decision_bin():
    # A12: k3v3 shadow 3.5 bits, q8_0 refine 8.5, P 64, sink 64, W_recent 1,024. frac < 0.28125 <=> 12.5 (T - eligible) +
    # 544 C < T, T - eligible = 1,088 + (T - 1,024) mod 64; the first T that passes: 118,080 at C 192, 135,488 at C 224
    def frac(c, t):
        return ablation.vram_frac('A12', t, ablation.M, w_recent=W_RECENT, cache=c)
    assert frac(224, 131_072) >= ablation.Q4_FRAC and frac(192, 120_000) < ablation.Q4_FRAC
    assert frac(192, 118_080) < ablation.Q4_FRAC <= frac(192, 118_079)
    assert frac(224, 135_488) < ablation.Q4_FRAC <= frac(224, 135_487)
    bin_ = range(120_000, 131_073)
    assert all(frac(c, t) < ablation.Q4_FRAC for t in bin_ for c in (48, 64, 96, 128, 160, 192))
    assert all(frac(c, t) >= ablation.Q4_FRAC for t in bin_ for c in (224, 256))


DEC_T, CTX_T = 125_000, 80_000          # a window end in the decision bin, one in the context bin


def _rows_108(wins=14, n_dec=9, n_ctx=9, dec=None, ctx=None, vrow=None, v128=None, kl=None, warm=None):
    """n_dec decision-bin rows, then n_ctx context-bin rows, of longbench2 with E3S, E1b and A12; A12 beats E3S on the first
    `wins` rows. dec / ctx: {C: per-question misses (a value, or a list per row of the bin)} (default 1.0 at every C);
    vrow / v128: {C: vram_frac_cache / _128k of A12 (a value, or a list over all rows)} (default 0.25 / 0.2)."""
    rows, n = [], n_dec + n_ctx
    for i in range(n):
        k = {'E3S': 1.0, 'E1b': 0.01, 'A12': 0.5 if i < wins else 1.5, **{a: f(i) for a, f in (kl or {}).items()}}
        r = _summary(str(i), k, a3_share=None)
        r.update(pool='longbench2', window_start=(DEC_T if i < n_dec else CTX_T) - 512,
                 window_end=DEC_T if i < n_dec else CTX_T)
        for key, src, d in (('vram_frac_cache', vrow or {}, 0.25), ('vram_frac_cache_128k', v128 or {}, 0.2)):
            r[key]['A12'] = {str(c): float(v[i] if isinstance(v, list) else v)
                             for c, v in ((c, src.get(c, d)) for c in schema.CACHE_C)}
        rows.append(r)

    def per_q(c):
        out = []
        for count, m in ((n_dec, dec), (n_ctx, ctx)):
            v = (m or {}).get(c, 1.0)
            out += [float(v[j] if isinstance(v, list) else v) for j in range(count)]
        return out

    cache = {'A12': {c: per_q(c) for c in schema.CACHE_C}}
    return rows, cache, warm


def _v108(rows, cache, warm=None):
    rep = ablation.build_report(rows, cache, warm)
    return rep['verdict_108'], ablation.table(rep)


def _bad_below(c0, good=1.0, bad=9.0):
    """misses over G1 below C = c0, under it from c0 on."""
    return {c: (bad if c < c0 else good) for c in schema.CACHE_C}


def test_design_c_is_the_smallest_c_meeting_misses_and_vram_on_the_decision_bin():
    rows, cache, _ = _rows_108(dec=_bad_below(64))
    v, out = _v108(rows, cache)
    assert v['rule4_pass'] == [64, 96, 128, 160, 192, 224, 256] and v['design_c'] == 64     # not the largest
    assert 'Design C: 64' in out.splitlines()


def test_rule_4_reads_vram_at_the_rows_own_t_not_128k():
    # C = 64 passes at 128K (0.2) but not at the rows' own T (0.29): it fails; 96 is the design
    rows, cache, _ = _rows_108(dec=_bad_below(64), vrow={64: 0.29}, v128={64: 0.2})
    v, out = _v108(rows, cache)
    assert v['decision'][64]['vram_met'] is False and v['design_c'] == 96 and 'Design C: 96' in out


def test_rule_4s_vram_is_strictly_below_q4():
    rows, cache, _ = _rows_108(vrow={48: ablation.Q4_FRAC})
    v, _ = _v108(rows, cache)
    assert v['decision'][48]['vram_met'] is False and v['design_c'] == 64


def test_rule_4s_vram_is_the_max_over_the_decision_rows_only():
    over = [0.25] * 8 + [0.3] + [0.5] * 9                               # one decision row over q4 fails C = 48
    rows, cache, _ = _rows_108(vrow={48: over, 64: [0.25] * 9 + [0.5] * 9})
    v, _ = _v108(rows, cache)
    assert v['decision'][48]['vram_met'] is False and v['decision'][64]['vram_met'] is True and v['design_c'] == 64


def test_rule_4s_misses_are_the_decision_bins_median_not_all_rows_and_not_the_mean():
    # decision: 5 rows at 0 and 4 at 100 (median 0, mean 44); context: 50 at every C (all rows' median would be 50)
    rows, cache, _ = _rows_108(dec={c: [0.0] * 5 + [100.0] * 4 for c in schema.CACHE_C},
                               ctx={c: 50.0 for c in schema.CACHE_C})
    v, out = _v108(rows, cache)
    assert v['decision'][48]['misses_median'] == 0.0 and v['design_c'] == 48
    assert v['context'][48]['misses_median'] == 50.0 and v['first_misses']['context'] is None


def test_without_rule_1_there_is_no_design_c_its_cause_is_named_and_rule_6_is_not_printed():
    rows, cache, _ = _rows_108(wins=12, dec=_bad_below(96), vrow={96: 0.3, 128: 0.27})
    v, out = _v108(rows, cache)
    assert v['rule1'] is False and v['rule4_pass'] == [128, 160, 192, 224, 256] and v['design_c'] is None
    assert 'Design C: none: rule 1 not met' in out.splitlines()
    assert 'smallest C meeting misses' not in out                       # rule 6 reads only a rule-4 failure


def test_with_rule_1_and_no_c_passing_rule_4_the_cause_and_the_smallest_c_meeting_misses_are_printed():
    rows, cache, _ = _rows_108(dec=_bad_below(96), vrow={c: 0.3 for c in schema.CACHE_C})
    v, out = _v108(rows, cache)
    assert v['rule1'] is True and v['rule4_pass'] == [] and v['design_c'] is None
    assert 'Design C: none: no C passes rule 4' in out.splitlines()
    assert 'smallest C meeting misses: 96, vram_frac 0.3000' in out.splitlines()


def test_no_c_meeting_misses_prints_none():
    rows, cache, _ = _rows_108(dec={c: 9.0 for c in schema.CACHE_C})
    v, out = _v108(rows, cache)
    assert v['design_c'] is None and 'Design C: none: no C passes rule 4' in out.splitlines()
    assert 'smallest C meeting misses: none' in out.splitlines()


def test_a_design_c_prints_no_cause_and_no_rule_6_line():
    rows, cache, _ = _rows_108(dec=_bad_below(64))
    _, out = _v108(rows, cache)
    assert 'Design C: 64' in out.splitlines() and 'Design C: none' not in out and 'smallest C meeting misses' not in out


def test_rule_1_counts_wins_over_all_rows_and_notes_an_n_other_than_18():
    rows, cache, _ = _rows_108(wins=13, n_dec=9, n_ctx=7)
    v, out = _v108(rows, cache)
    assert (v['wins'], v['n'], v['rule1']) == (13, 16, True) and v['design_c'] == 48
    assert 'n = 16, not the registered 18; the bar stays 13' in out


def test_a_tripped_noise_floor_within_2x_of_e3s_fails_rule_1_closed():
    # E1b at 0.4 x E3S trips the floor; A12's median KL (0.5) is within 2x of E3S's (1.0)
    rows, cache, _ = _rows_108(kl={'E1b': lambda i: 0.4})
    v, out = _v108(rows, cache)
    assert v['trusted'] is False and v['rule1'] is False and v['design_c'] is None
    assert 'Design C: none: rule 1 not met' in out.splitlines() and 'smallest C meeting misses' not in out


def test_the_early_cut_at_more_than_5_losses():
    rows, cache, _ = _rows_108(wins=12)                                 # 6 losses
    v, out = _v108(rows, cache)
    assert v['cut'] == 'cut' and 'A12 vs E3S: 12 wins, 6 losses: cut' in out
    rows, cache, _ = _rows_108(wins=13)                                 # 5 losses
    assert _v108(rows, cache)[0]['cut'] == 'decided'


def test_the_context_bin_and_the_warm_up_excluded_misses_are_printed_as_context():
    rows, cache, _ = _rows_108(dec=_bad_below(96), ctx=_bad_below(64))
    warm = {'A12': {c: [0.5] * 18 for c in schema.CACHE_C}}
    v, out = _v108(rows, cache, warm)
    assert v['first_misses'] == {'decision': 96, 'context': 64}
    assert v['decision'][96]['misses_warm_median'] == 0.5
    assert 'first C with misses <= 5.05: decision 96, context 64' in out
    assert any(ln.startswith('context') and 'C=64' in ln for ln in out.splitlines())


def test_the_108_verdict_prints_for_longbench2_and_the_105_verdict_for_olympiad():
    rows, cache, _ = _rows_108()
    _, out = _v108(rows, cache)
    assert '#108 verdict' in out and 'Adopted:' not in out
    rows, cache = _rows_105(dict(A12=14), dict(A12=(9, 4.0, 3.0, 2.0, 1.0, 1.0)))
    rep, out = _read(rows, cache)
    assert 'verdict_108' not in rep and '#108' not in out and 'Adopted:' in out


def _write_108(d, rows, sel):
    d.mkdir()
    for r in rows:
        (d / f"longbench2-{r['id']}.json").write_text(json.dumps(r))
        np.savez_compressed(d / f"longbench2-{r['id']}.npz", kl=np.zeros(1), sel_A12=sel)


def test_a_longbench2_report_json_has_the_108_verdict_and_no_103_105_verdict(tmp_path):
    rows, _, _ = _rows_108()
    _write_108(tmp_path / 's', rows, np.tile(np.arange(32, dtype=np.int16), (2, 2, 1)))
    ablation.write_report(tmp_path / 's', tmp_path / 'r')
    got = json.loads((tmp_path / 'r' / 'report.json').read_text())
    assert 'verdict_108' in got and 'verdict' not in got


def test_a_non_long_report_json_keeps_the_103_105_verdict_unchanged():
    rows, cache = _rows_105(dict(A12=14, A11=12), dict(A12=(9, 4.0, 3.0, 2.0, 1.0, 1.0), A11=(9, 9, 9, 9, 9, 9)))
    rep = ablation.build_report(rows, cache)
    assert 'verdict_108' not in rep and 'noise_floor' not in rep                   # no E1b: nothing distrusted
    ran = tuple(a for a in ablation.ORDER if all(a in r['kl_mean'] for r in rows))
    want = ablation.verdict(rows, ran, cache)
    got = json.loads(json.dumps(ablation._jsonable(rep)))
    assert got['verdict'] == json.loads(json.dumps(dict(pairs={f'{a} C={c}': v for (a, c), v in want['pairs'].items()},
                                                        adopted=[f'{a} C={c}' for a, c in want['adopted']])))
    assert got['verdict']['adopted'] == ['A12 C=48']


def test_the_misses_leave_out_step_0_end_to_end(tmp_path, capsys):
    # every step selects the same 32 pages: 32 cold misses at step 0, none after; counted, the mean would be 16 > 5.05
    rows, _, _ = _rows_108()
    d = tmp_path / 's'
    d.mkdir()
    for r in rows:
        (d / f"longbench2-{r['id']}.json").write_text(json.dumps(r))
        np.savez_compressed(d / f"longbench2-{r['id']}.npz", kl=np.zeros(1),
                            sel_A12=np.tile(np.arange(32, dtype=np.int16), (2, 2, 1)))
    rep = ablation.write_report(d, tmp_path / 'r')
    assert rep['verdict_108']['decision'][48]['misses_median'] == 0.0 and rep['verdict_108']['design_c'] == 48


def test_the_cli_takes_the_ids_from_the_census_gate_list_with_census_ids(tmp_path, monkeypatch):
    cen = dict(_census([_row(100, 612, '2152'), _row(900, 1412, '2361'), _row(300, 812, '7')]), gate_ids=['2361', '2152'])
    (tmp_path / 'c.json').write_text(json.dumps(cen))
    seen = {}
    monkeypatch.setattr(ablation, 'load_model', lambda path, device: None)
    monkeypatch.setattr(ablation, 'run', lambda model, rows, tokens_of, out, **kw: seen.update(rows=[r['id'] for r in rows]))
    argv = ['--model', 'm', '--census', str(tmp_path / 'c.json'), '--out', str(tmp_path / 'o'), '--card', 'A100', '--commit',
            'abc', '--census-ids']
    assert ablation.main(argv) == 0 and seen['rows'] == ['2361', '2152']
    assert ablation.main(argv + ['--longest']) == 0 and seen['rows'] == ['2361']
    with pytest.raises(SystemExit):
        ablation.parse_args(argv + ['--ids', '2152'])                    # one source of ids


def test_the_108_arm_set_runs_on_a_chunked_prefill_and_reports_the_108_verdict_end_to_end(tiny, tmp_path, capsys, monkeypatch):
    # ablation-long's path on the tiny model: a longbench2 row, the plan's ARMS, a chunked prefill (threshold lowered), then
    # --report; the tiny window end (264) is in neither bin, so the verdict reads no row in either and Design C is none
    model, tokens, _ = tiny
    monkeypatch.setattr(arms, 'PREFILL_CHUNK_ABOVE', 100)
    monkeypatch.setattr(arms, 'PREFILL_CHUNK', 64)
    seen = []
    real = arms._prefill_chunked
    monkeypatch.setattr(arms, '_prefill_chunked', lambda *a, **kw: seen.append(1) or real(*a, **kw))
    rows = [dict(_row(240, 264, qid=q), pool='longbench2', tok=f'gen/tok/longbench2-{q}.npy') for q in 'ab']
    kw = dict(w_recent=1024, card='cpu', commit='abc', build='tiny', small=RUN_SMALL)
    names = ablation._arms('E3S,E1b,A12')
    assert ablation.run(model, rows, lambda r: tokens, tmp_path / 'run', names=names, **kw) == ['a', 'b'] and seen
    assert sorted(p.name for p in (tmp_path / 'run').iterdir()) == ['longbench2-a.json', 'longbench2-a.npz',
                                                                    'longbench2-b.json', 'longbench2-b.npz']
    capsys.readouterr()
    assert ablation.main(['--report', str(tmp_path / 'run'), '--out', str(tmp_path / 'rep')]) == 0
    out = capsys.readouterr().out
    rep = json.loads((tmp_path / 'rep' / 'report.json').read_text())
    v = rep['verdict_108']
    assert (v['n'], v['n_decision'], v['n_context'], v['design_c']) == (2, 0, 0, None)
    assert '#108 verdict' in out and 'Design C: none' in out and 'Adopted:' not in out
