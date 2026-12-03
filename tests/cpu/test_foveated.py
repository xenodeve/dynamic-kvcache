"""phase1a/foveated.py: plan D "Cold pages" (Foveated Summary, `+ ln(P)`, Strict Partition Invariant) and F's S1 rho_coarse.

The dense reference is transformers' own Qwen3.5 eager attention (its repeat_kv GQA expansion), not this module's.
"""
import math
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import eager_attention_forward, repeat_kv

from phase1a import foveated, pages, rope
from phase1a.constants import N_KV_HEADS, N_Q_HEADS, SINK, P
from phase1a.tiny import tiny_config

REP = N_Q_HEADS // N_KV_HEADS
INV = rope.inv_freq(tiny_config())
D = tiny_config().head_dim
SCALE = D ** -0.5


def _case(T, seed=0, k_pre=None):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(N_Q_HEADS, D, generator=g)
    if k_pre is None:
        k_pre = torch.randn(N_KV_HEADS, T, D, generator=g)
    v = torch.randn(N_KV_HEADS, T, D, generator=g)
    return q, k_pre, rope.rotate(k_pre, torch.arange(T), INV), v


def _dense(q, k, v):
    mod = SimpleNamespace(num_key_value_groups=REP, training=False)
    out, _ = eager_attention_forward(mod, q[None, :, None], k[None], v[None], None, SCALE)
    return out[0, 0]                                        # [n_q, D]


def _brute(q, k, v, exact_pos, ks, vs, cold_rows, p):
    """Float64 softmax over hand-listed exact positions and cold summary rows, GQA by transformers' repeat_kv."""
    kr, vr = repeat_kv(k[None].double(), REP)[0], repeat_kv(v[None].double(), REP)[0]
    ksr, vsr = repeat_kv(ks[None].double(), REP)[0], repeat_kv(vs[None].double(), REP)[0]
    ke, ve, kc, vc = kr[:, exact_pos], vr[:, exact_pos], ksr[:, cold_rows], vsr[:, cold_rows]
    logits = torch.cat([torch.einsum('hd,htd->ht', q.double(), ke) * SCALE,
                        torch.einsum('hd,hpd->hp', q.double(), kc) * SCALE + math.log(p)], -1)
    w = torch.softmax(logits, -1)
    n = len(exact_pos)
    out = torch.einsum('ht,htd->hd', w[:, :n], ve) + torch.einsum('hp,hpd->hd', w[:, n:], vc)
    return out, w[:, n:].sum(-1)


def _setup(T=1_000, w=128, sel=(0, 4), seed=0, k_pre=None):
    ids, tail = pages.layout(T, w)
    q, k_pre, k, v = _case(T, seed, k_pre)
    sel = torch.tensor(sel, dtype=torch.long)
    ks, vs = foveated.summaries(k_pre, v, ids, INV)
    return q, k, v, ids, tail, sel, ks, vs


def test_summary_is_the_pre_rope_mean_rotated_at_pos_mid():
    T = 210 * P
    g = torch.Generator().manual_seed(1)
    x = torch.randn(N_KV_HEADS, 1, D, generator=g)
    k_pre = torch.randn(N_KV_HEADS, T, D, generator=g)
    k_pre[:, 200 * P:201 * P] = x                       # page 200: every pre-RoPE key equal
    v = torch.randn(N_KV_HEADS, T, D, generator=g)
    ks, vs = foveated.summaries(k_pre, v, torch.tensor([3, 200]), INV)
    assert ks.shape == vs.shape == (N_KV_HEADS, 2, D) and ks.dtype == vs.dtype == torch.float32
    assert torch.allclose(ks[:, 1], rope.rotate(x, torch.tensor([200 * P + P // 2]), INV)[:, 0], atol=1e-6)
    assert torch.allclose(vs[:, 0], v[:, 3 * P:4 * P].mean(1), atol=1e-6)
    want = rope.rotate(k_pre[:, 3 * P:4 * P].mean(1, keepdim=True), torch.tensor([3 * P + P // 2]), INV)[:, 0]
    assert torch.allclose(ks[:, 0], want, atol=1e-6)


def test_summaries_upcast_bf16_before_the_mean():
    T = 4 * P
    _, k_pre, _, v = _case(T)
    ks, vs = foveated.summaries(k_pre.bfloat16(), v.bfloat16(), torch.tensor([1, 2]), INV)
    ks32, vs32 = foveated.summaries(k_pre.bfloat16().float(), v.bfloat16().float(), torch.tensor([1, 2]), INV)
    assert ks.dtype == torch.float32 and torch.equal(ks, ks32) and torch.equal(vs, vs32)


def test_cold_mask_is_eligible_minus_selected():
    ids = torch.arange(1, 13)
    assert foveated.cold_mask(ids, torch.tensor([0, 4])).tolist() == [i not in (0, 4) for i in range(12)]


def test_every_page_selected_equals_dense():
    q, k, v, ids, tail, _, ks, vs = _setup()
    sel = torch.arange(ids.numel())
    out, rho = foveated.sparse_attention(q, k, v, pages.exact_index(1_000, ids, sel, tail), ks, vs,
                                         foveated.cold_mask(ids, sel), SCALE, P, ids=ids, check=True)
    assert out.dtype == torch.float32 and out.shape == (N_Q_HEADS, D)
    assert torch.allclose(out, _dense(q, k, v), atol=1e-6, rtol=1e-5)
    assert torch.equal(rho, torch.zeros(N_Q_HEADS))


def test_selection_columns_end_to_end_against_hand_ranges():
    # layout -> scores -> top_m -> exact_index -> sparse_attention; columns 0 and 4 are pages 1 and 5
    q, k, v, ids, tail, _, ks, vs = _setup()
    scores = torch.zeros(ids.numel())
    scores[0], scores[4] = 2.0, 1.0
    sel = pages.top_m(scores, 2)
    out, rho = foveated.sparse_attention(q, k, v, pages.exact_index(1_000, ids, sel, tail), ks, vs,
                                         foveated.cold_mask(ids, sel), SCALE, P)
    exact_pos = [*range(0, 128), *range(320, 384), *range(832, 1_000)]
    cold_rows = [1, 2, 3, 5, 6, 7, 8, 9, 10, 11]            # pages 2-4 and 6-12
    want, want_rho = _brute(q, k, v, exact_pos, ks, vs, cold_rows, P)
    assert torch.allclose(out.double(), want, atol=1e-6) and torch.allclose(rho.double(), want_rho, atol=1e-6)
    assert (rho > 0).all()


def test_zero_query_closed_form():
    # q = 0: every logit is 0, so a cold page weighs exactly P tokens (ln P) and its V_mean stands for their values:
    # rho = cold tokens / T and the output is the plain mean of every value
    q, k, v, ids, tail, sel, ks, vs = _setup()
    cold = foveated.cold_mask(ids, sel)
    out, rho = foveated.sparse_attention(torch.zeros_like(q), k, v, pages.exact_index(1_000, ids, sel, tail), ks, vs, cold,
                                         SCALE, P)
    assert torch.allclose(rho, torch.full((N_Q_HEADS,), cold.sum().item() * P / 1_000), atol=1e-6)
    assert torch.allclose(out, repeat_kv(v[None], REP)[0].mean(1), atol=1e-5)


def test_cold_page_of_equal_keys_counts_as_its_tokens():
    # no rotary component and one key per page: every post-RoPE key in a page is its summary, so sparse equals dense
    T = 1_000
    g = torch.Generator().manual_seed(3)
    k_pre = torch.randn(N_KV_HEADS, T // P + 1, 1, D, generator=g).expand(-1, -1, P, -1).reshape(N_KV_HEADS, -1, D)[:, :T]
    k_pre = k_pre.clone()
    k_pre[..., :2 * INV.numel()] = 0
    q, k, v, ids, tail, sel, ks, vs = _setup(k_pre=k_pre)
    out, _ = foveated.sparse_attention(q, k, v, pages.exact_index(T, ids, sel, tail), ks, vs, foveated.cold_mask(ids, sel),
                                       SCALE, P)
    assert torch.allclose(out, _dense(q, k, v), atol=1e-5)


def test_partition_selected_summary_is_never_read():
    q, k, v, ids, tail, sel, ks, vs = _setup()
    exact, cold = pages.exact_index(1_000, ids, sel, tail), foveated.cold_mask(ids, sel)
    base = foveated.sparse_attention(q, k, v, exact, ks, vs, cold, SCALE, P, ids=ids, check=True)
    for c in sel.tolist():
        ks2, vs2 = ks.clone(), vs.clone()
        ks2[:, c], vs2[:, c] = float('nan'), float('inf')
        got = foveated.sparse_attention(q, k, v, exact, ks2, vs2, cold, SCALE, P, ids=ids, check=True)
        assert torch.equal(got[0], base[0]) and torch.equal(got[1], base[1])
    ks2 = ks.clone()
    ks2[:, 1] += 1.0                                       # column 1 (page 2) is cold
    got = foveated.sparse_attention(q, k, v, exact, ks2, vs, cold, SCALE, P, ids=ids, check=True)
    assert not torch.allclose(got[0], base[0]) and not torch.allclose(got[1], base[1])


def test_partition_check_needs_every_token_counted_exactly_once():
    # RFC: each eligible page is exactly one of {selected, cold}; with sink and tail, every token counts once
    q, k, v, ids, tail, sel, ks, vs = _setup()
    exact, cold = pages.exact_index(1_000, ids, sel, tail), foveated.cold_mask(ids, sel)
    bad = {
        'cold and exact': (exact, torch.ones(ids.numel(), dtype=torch.bool)),
        'neither': (exact, cold & (torch.arange(ids.numel()) != 1)),           # page 2 dropped from both
        'twice exact': (torch.cat([exact, exact[:1]]), cold),
        'partly exact': (exact[exact != 64], cold),                            # selected page 1 missing a token
        'tail missing': (exact[exact < 999], cold),
    }
    for name, (e, c) in bad.items():
        try:
            foveated.sparse_attention(q, k, v, e, ks, vs, c, SCALE, P, ids=ids, check=True)
        except ValueError as err:
            assert 'Strict Partition Invariant' in str(err), name
        else:
            pytest.fail(f'{name}: not refused')
        foveated.sparse_attention(q, k, v, e, ks, vs, c, SCALE, P)                 # the hot path never checks
    foveated.sparse_attention(q, k, v, exact, ks, vs, cold, SCALE, P, ids=ids, check=True)


def test_check_needs_ids():
    q, k, v, ids, tail, sel, ks, vs = _setup()
    with pytest.raises(ValueError, match='ids'):
        foveated.sparse_attention(q, k, v, pages.exact_index(1_000, ids, sel, tail), ks, vs, foveated.cold_mask(ids, sel),
                                  SCALE, P, check=True)


def test_sparse_attention_takes_exact_and_cold_by_keyword():
    q, k, v, ids, tail, sel, ks, vs = _setup()
    exact, cold = pages.exact_index(1_000, ids, sel, tail), foveated.cold_mask(ids, sel)
    a = foveated.sparse_attention(q, k, v, exact, ks, vs, cold, SCALE, P)
    b = foveated.sparse_attention(q, k, v, exact=exact, ks=ks, vs=vs, cold=cold, scale=SCALE, P=P)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_every_tensor_follows_the_inputs_device():
    # no CUDA here: the 'meta' device stands in, so a CPU tensor made inside any function would raise or show
    meta = torch.device('meta')
    T, w = 1_000, 128
    ids, tail = pages.layout(T, w, device=meta)
    assert ids.device == meta and tail == 832
    scores = torch.empty(ids.numel(), device=meta)
    sel = pages.top_m(scores, 2)
    exact, cold = pages.exact_index(T, ids, sel, tail), foveated.cold_mask(ids, sel)
    assert sel.device == exact.device == cold.device == pages.exact_mask(T, ids, sel, tail).device == meta
    k_pre, v = torch.empty(N_KV_HEADS, T, D, device=meta), torch.empty(N_KV_HEADS, T, D, device=meta)
    ks, vs = foveated.summaries(k_pre, v, ids, INV)
    out, rho = foveated.sparse_attention(torch.empty(N_Q_HEADS, D, device=meta), k_pre, v, exact, ks, vs, cold, SCALE, P)
    assert ks.device == vs.device == out.device == rho.device == meta
    probs = torch.empty(N_Q_HEADS, T, device=meta)
    pm = pages.page_mass(probs, ids)
    got = [*pages.misses_reuse(sel, sel), *pages.mass_recall(pm, pages.oracle(pm, 2)),
           *[x for pair in pages.granularity(probs, ids, m=2).values() for x in pair]]
    assert all(isinstance(x, torch.Tensor) and x.device == meta for x in got)


@pytest.mark.parametrize('w', [128, 300])
def test_exact_and_cold_cover_the_cache_once(w):
    g = torch.Generator().manual_seed(4)
    for T in range(SINK + w, SINK + w + 6 * P, 7):
        ids, tail = pages.layout(T, w)
        sel = torch.randperm(ids.numel(), generator=g)[:2].sort().values
        cover = pages.exact_mask(T, ids, sel, tail).long()
        for p in ids[foveated.cold_mask(ids, sel)].tolist():
            cover[p * P:(p + 1) * P] += 1
        assert torch.equal(cover, torch.ones(T, dtype=torch.long)), T


def test_page_size_one_sanity():
    # P = 1: each summary is its own post-RoPE key and value, ln 1 = 0, so sparse equals dense with every page cold
    T, w = 400, 100
    ids, tail = pages.layout(T, w, P=1)
    assert ids.tolist() == list(range(SINK, T - w)) and tail == T - w
    q, k_pre, k, v = _case(T, seed=5)
    ks, vs = foveated.summaries(k_pre, v, ids, INV, P=1)
    assert torch.allclose(ks, k[:, SINK:T - w], atol=1e-6) and torch.equal(vs, v[:, SINK:T - w])
    sel = torch.tensor([], dtype=torch.long)
    out, rho = foveated.sparse_attention(q, k, v, pages.exact_index(T, ids, sel, tail, P=1), ks, vs,
                                         foveated.cold_mask(ids, sel), SCALE, 1, ids=ids, check=True)
    assert torch.allclose(out, _dense(q, k, v), atol=1e-5)
    assert (rho > 0).all() and (rho < 1).all()
