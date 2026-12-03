"""phase1a/bound.py: Axis 1's per-head box bound (plan D) never sits below an exact q·k, is exact at P = 1, rotates as
transformers does, and its selection-only aggregations (plan F) behave as specified."""
import math

import pytest
import torch

from phase1a import bound, rope
from phase1a.constants import CAP, HEAD_DIM, N_KV_HEADS, N_Q_HEADS, P_DIAG, P
from phase1a.tiny import tiny_config, tiny_model

# fp32 angles. The score turns a pair by fl(pos_i·θ) − fl(pos_mid·θ) (t's rounding cancels in q_mid), which is off δ·θ by
# ε ≤ eps·CAP·θ = eps·CAP·α/(P//2). Past the slack's 2 sin(α/2), that adds at most ε·cos(α/2)·‖q_pair‖·‖k_pair‖, and only on
# a pair where box + slack is the min with α < π (the radial term ignores angle). So the excess is at most
# eps·CAP/(P//2) · max_{α≤π} α·cos(α/2) · ‖q‖·‖k‖: 1.37e-4 at P = 64, 2.7e-4 at 32, 5.5e-4 at 16 (P = 1: no slack, and the
# two roundings are one). The attained-slack sweep below reaches it; REL doubles it for positions past CAP (the prompt).
_A = torch.linspace(0, math.pi, 100_001, dtype=torch.float64)
ACOS = float((_A * torch.cos(_A / 2)).max())                                  # 1.1222


def rel(page):
    return 2 * torch.finfo(torch.float32).eps * CAP * ACOS / max(page // 2, 1)

CFGS = {
    'tiny': tiny_config(),
    '4b-dims': tiny_config(head_dim=HEAD_DIM, num_attention_heads=N_Q_HEADS, num_key_value_heads=N_KV_HEADS),
}


def _scores(q, k_post, n_kv):
    """Exact q·k [n_q, n_pages, P_page] against post-RoPE keys [n_kv, n_pages, P_page, D]."""
    g = q.shape[0] // n_kv
    return torch.einsum('hd,hnpd->hnp', q, k_post.repeat_interleave(g, 0))


def _tol(q, k_post):
    return rel(k_post.shape[2]) * q.norm(dim=-1).max() * k_post.norm(dim=-1).max()


def _reference(q, k_pre, starts, inv):
    """The Hybrid bound page by page through rope.rotate, as the module docstring writes it; guards the vectorised path."""
    n_kv, n_pages, page, _ = k_pre.shape
    half, g = inv.numel(), q.shape[0] // n_kv
    slack = 2 * torch.sin((page // 2 * inv).clamp(max=math.pi) / 2)
    out = torch.empty(q.shape[0], n_pages)
    for n in range(n_pages):
        qm = rope.rotate(q[:, None], torch.tensor([-(int(starts[n]) + page // 2)]), inv)[:, 0]
        k = k_pre[:, n].repeat_interleave(g, 0)
        per = torch.maximum(qm * k.amin(1), qm * k.amax(1))
        rad = bound._pair_norm(qm, half) * bound._pair_norm(k, half).amax(1)
        rot = torch.minimum(per[:, :half] + per[:, half:2 * half] + slack * rad, rad).sum(-1)
        out[:, n] = rot + per[:, 2 * half:].sum(-1)
    return out


def _draw(gen, cfg, page, n_pages, spread):
    """Random pre-RoPE keys as page centres plus `spread` noise (small spread: the box is tight and the slack carries
    the bound), a heavy-tailed channel scale, page starts anywhere up to CAP and the query at a later position."""
    n_q, n_kv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    chan = torch.exp(torch.randn(d, generator=gen))
    centre = torch.randn(n_kv, n_pages, 1, d, generator=gen) * chan
    k_pre = centre + spread * torch.randn(n_kv, n_pages, page, d, generator=gen) * chan
    starts = torch.randperm(CAP // page - 1, generator=gen)[:n_pages].sort().values * page
    t = int(starts.max()) + page + int(torch.randint(0, 4096, (1,), generator=gen))
    q_pre = torch.randn(n_q, 1, d, generator=gen) * chan
    return k_pre, starts, rope.rotate(q_pre, torch.tensor([t]), rope.inv_freq(cfg))[:, 0]


@pytest.mark.parametrize('name', CFGS)
def test_no_exact_qk_exceeds_the_bound(name):
    cfg = CFGS[name]
    inv = rope.inv_freq(cfg)
    assert (P // 2 * inv > math.pi).any() and (P // 2 * inv < math.pi).any()     # both saturated and partial slack
    gen = torch.Generator().manual_seed(0)
    for draw in range(60):
        page = (*P_DIAG, 1)[draw % 4]
        spread = (1.0, 0.05, 0.0)[draw % 3]
        k_pre, starts, q = _draw(gen, cfg, page, 12, spread)
        u = bound.bound(q, bound.boxes(k_pre, starts, inv), inv)
        assert torch.allclose(u, _reference(q, k_pre, starts, inv), rtol=1e-5, atol=1e-4 * float(u.abs().max()))
        k_post = bound.rotate_pages(k_pre, starts, inv)
        s = _scores(q, k_post, cfg.num_key_value_heads).amax(-1)
        assert u.shape == s.shape == (cfg.num_attention_heads, 12)
        assert (s <= u + _tol(q, k_post)).all(), (draw, (s - u).max())


def test_no_exact_qk_exceeds_the_bound_on_the_tiny_models_own_keys():
    """Post-QK-Norm, pre-RoPE q and k captured from the tiny model's full-attention layers, at its own scale."""
    cfg = tiny_config()
    model = tiny_model(seed=1)
    inv = rope.inv_freq(cfg)
    n, page = 512, 16
    cap = {}
    for i, kind in enumerate(cfg.layer_types):
        if kind == 'full_attention':
            attn = model.model.layers[i].self_attn
            attn.q_norm.register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(('q', i), o))
            attn.k_norm.register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(('k', i), o))
    ids = torch.randint(0, cfg.vocab_size, (1, n), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        model(ids)
    assert len(cap) == 4
    starts = torch.arange(0, n - page, page)
    for i in {i for _, i in cap}:
        k_pre = cap['k', i][0, : len(starts) * page].transpose(0, 1).reshape(cfg.num_key_value_heads, len(starts), page, -1)
        box = bound.boxes(k_pre, starts, inv)
        k_post = bound.rotate_pages(k_pre, starts, inv)
        for t in (n - page, n - 1):
            q = rope.rotate(cap['q', i][0, t][:, None], torch.tensor([t]), inv)[:, 0]
            s = _scores(q, k_post, cfg.num_key_value_heads).amax(-1)
            assert (s <= bound.bound(q, box, inv) + _tol(q, k_post)).all()


def test_p1_bound_equals_qk_rotated_by_transformers():
    """P = 1: the box is the key and the slack is 0, so U is q·k. q and k are rotated by transformers' own code, and the
    GQA map (query head h reads KV head h // (n_q // n_kv)) is pinned by n_kv > 1."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    cfg = tiny_config()
    emb = M.Qwen3_5TextRotaryEmbedding(cfg)
    inv = rope.inv_freq(cfg)
    n_q, n_kv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    assert n_kv > 1 and n_q > n_kv
    gen = torch.Generator().manual_seed(3)
    starts = torch.randperm(CAP - 1, generator=gen)[:40].sort().values
    t = CAP - 1
    k_pre = torch.randn(1, n_kv, len(starts), d, generator=gen)
    q_pre = torch.randn(1, n_q, 1, d, generator=gen)
    cos, sin = emb(k_pre, starts[None])
    _, k_post = M.apply_rotary_pos_emb(k_pre, k_pre, cos, sin)
    cos, sin = emb(q_pre, torch.tensor([[t]]))
    q, _ = M.apply_rotary_pos_emb(q_pre, q_pre, cos, sin)
    q, k_post = q[0, :, 0], k_post[0]
    want = torch.einsum('hd,hnd->hn', q, k_post.repeat_interleave(n_q // n_kv, 0))
    u = bound.bound(q, bound.boxes(k_pre[0][:, :, None], starts, inv), inv)
    assert torch.allclose(u, want, atol=1e-4, rtol=1e-5)
    rot, unrot = bound.tightness(q, k_post[:, :, None], bound.boxes(k_pre[0][:, :, None], starts, inv), inv)
    assert rot.abs().max() < 1e-4 and unrot.abs().max() < 1e-4


def test_a_bf16_query_is_rotated_in_the_boxes_fp32():
    """The replay's q is bf16; rope.rotate casts cos / sin to x.dtype, so un-rotating a bf16 q would round the trig."""
    cfg = CFGS['4b-dims']
    inv = rope.inv_freq(cfg)
    k_pre, starts, q = _draw(torch.Generator().manual_seed(7), cfg, P, 8, 0.3)
    box = bound.boxes(k_pre, starts, inv)
    qb = q.bfloat16()
    assert torch.equal(bound.bound(qb, box, inv), bound.bound(qb.float(), box, inv))
    k_post = bound.rotate_pages(k_pre, starts, inv)
    for got, want in zip(bound.tightness(qb, k_post, box, inv), bound.tightness(qb.float(), k_post, box, inv), strict=True):
        assert torch.equal(got, want)


def test_a_bf16_k_pre_gives_fp32_boxes():
    """A bf16 k_pre made bf16 boxes, and the query was then un-rotated with bf16 trig."""
    cfg = CFGS['4b-dims']
    inv = rope.inv_freq(cfg)
    k_pre, starts, q = _draw(torch.Generator().manual_seed(9), cfg, P, 8, 0.3)
    kb = k_pre.bfloat16()
    box = bound.boxes(kb, starts, inv)
    assert all(t.dtype == torch.float32 for t in box if t.is_floating_point())
    assert torch.equal(bound.bound(q, box, inv), bound.bound(q, bound.boxes(kb.float(), starts, inv), inv))


def test_tightness_takes_bf16_keys_in_fp32_and_reuses_given_parts():
    cfg = CFGS['4b-dims']
    inv = rope.inv_freq(cfg)
    k_pre, starts, q = _draw(torch.Generator().manual_seed(10), cfg, P, 8, 0.3)
    box = bound.boxes(k_pre, starts, inv)
    kb = bound.rotate_pages(k_pre, starts, inv).bfloat16()
    want = bound.tightness(q, kb.float(), box, inv)
    for got, w in zip(bound.tightness(q, kb, box, inv), want, strict=True):
        assert torch.equal(got, w)
    rot, unrot = bound.bound_parts(q, box, inv)
    for got, w in zip(bound.tightness(q, kb, box, inv, parts=(rot, unrot)), want, strict=True):
        assert torch.equal(got, w)
    got_rot, got_unrot = bound.tightness(q, kb, box, inv, parts=(rot + 1, unrot + 2))     # the given parts are used
    assert torch.allclose(got_rot - want[0], 1 + 0 * rot, atol=1e-3)
    assert torch.allclose(got_unrot - want[1], 2 + 0 * rot, atol=1e-3)


@pytest.mark.parametrize('page', P_DIAG)
def test_attained_slack_sweep_stays_within_the_fp32_angle_tolerance(page):
    """Every unsaturated pair at the 4B dims, pages near 0, 16K and CAP, q along the worst rotation: U is attained, and the
    fp32 angle error stays inside rel(page) (the derivation at the top of this file)."""
    cfg = CFGS['4b-dims']
    inv = rope.inv_freq(cfg)
    half, d, n_kv, n_q = inv.numel(), cfg.head_dim, cfg.num_key_value_heads, cfg.num_attention_heads
    for j in torch.nonzero(page // 2 * inv < math.pi).flatten().tolist():
        for start in (0, 16_000 // page * page, (CAP - page) // page * page):
            k = torch.zeros(d)
            k[j], k[j + half] = 0.8, -0.6
            k_pre = k.expand(n_kv, 1, page, d).clone()
            worst = rope.rotate(k[None], torch.tensor([-(page // 2)]), inv)[0] - k
            q = rope.rotate(worst.expand(n_q, 1, d), torch.tensor([start + page // 2]), inv)[:, 0]
            starts = torch.tensor([start])
            u = bound.bound(q, bound.boxes(k_pre, starts, inv), inv)
            k_post = bound.rotate_pages(k_pre, starts, inv)
            s = _scores(q, k_post, n_kv).amax(-1)
            tol = rel(page) / 2 * q.norm(dim=-1).max() * k_post.norm(dim=-1).max()
            assert ((s - u).abs() <= tol).all(), (j, start, float((s - u).max() / tol))


def test_first_n_boxes_bound_the_first_n_pages():
    """The eligible set grows over the window; callers take box.first(n) rather than rebuilding boxes."""
    cfg = CFGS['4b-dims']
    inv = rope.inv_freq(cfg)
    k_pre, starts, q = _draw(torch.Generator().manual_seed(11), cfg, P, 9, 0.3)
    box = bound.boxes(k_pre, starts, inv)
    u = bound.bound(q, box, inv)
    for n in (1, 4, 9):
        sub = box.first(n)
        assert torch.allclose(bound.bound(q, sub, inv), u[:, :n], rtol=1e-6, atol=1e-5)
        assert torch.equal(sub.slack, box.slack) and torch.equal(sub.pos_mid, starts[:n] + P // 2)
        k_post = bound.rotate_pages(k_pre[:, :n], starts[:n], inv)
        fresh = bound.boxes(k_pre[:, :n], starts[:n], inv)
        for got, w in zip(bound.tightness(q, k_post, sub, inv), bound.tightness(q, k_post, fresh, inv), strict=True):
            assert torch.allclose(got, w, rtol=1e-6, atol=1e-4)


def test_rotate_pages_matches_rope_rotate_at_absolute_positions():
    cfg = tiny_config()
    inv = rope.inv_freq(cfg)
    k_pre = torch.randn(2, 3, 16, cfg.head_dim, generator=torch.Generator().manual_seed(4))
    starts = torch.tensor([0, 160, 30_000])
    got = bound.rotate_pages(k_pre, starts, inv)
    for n, s in enumerate(starts.tolist()):
        assert torch.equal(got[:, n], rope.rotate(k_pre[:, n], torch.arange(s, s + 16), inv))


@pytest.mark.parametrize('name', CFGS)
def test_each_pair_takes_the_tighter_of_box_plus_slack_and_the_radial_norm(name):
    """The Hybrid bound: per rotary pair, min(box + slack, ‖q_pair‖·r). So the rotary part never exceeds the radial sum,
    and on a page whose keys sit on one saturated pair (α ≥ π), U is exactly ‖q_pair‖·r."""
    cfg = CFGS[name]
    inv = rope.inv_freq(cfg)
    half, d, n_kv, n_q = inv.numel(), cfg.head_dim, cfg.num_key_value_heads, cfg.num_attention_heads
    gen = torch.Generator().manual_seed(8)
    for page in (P, *P_DIAG):
        k_pre, starts, q = _draw(gen, cfg, page, 8, 0.3)
        box = bound.boxes(k_pre, starts, inv)
        rot, _ = bound.bound_parts(q, box, inv)
        q_pair = torch.sqrt(q[:, :half] ** 2 + q[:, half:2 * half] ** 2)        # rotation keeps a pair's norm
        radial = torch.einsum('hj,hnj->hn', q_pair, box.r.repeat_interleave(n_q // n_kv, 0))
        assert (rot <= radial + 1e-4 * radial.abs().max()).all()
    j = int(torch.nonzero(P // 2 * inv >= math.pi)[0])
    k_pre = torch.zeros(n_kv, 1, P, d)
    k_pre[..., j] = torch.randn(n_kv, 1, P, generator=gen)
    k_pre[..., j + half] = torch.randn(n_kv, 1, P, generator=gen)
    q = torch.randn(n_q, d, generator=gen)
    box = bound.boxes(k_pre, torch.tensor([4096]), inv)
    want = torch.sqrt(q[:, j] ** 2 + q[:, j + half] ** 2)[:, None] * box.r[:, :, j].repeat_interleave(n_q // n_kv, 0)
    assert torch.allclose(bound.bound(q, box, inv), want, atol=1e-5)


def test_slack_is_exact_when_the_query_aligns_with_the_worst_rotation():
    """One key repeated over a page (K_min = K_max) on one low-frequency pair, and q_mid along (R(δ*) − I)k at
    δ* = −P//2: the slack term is attained, so U equals the true max. A wrong α, pos_mid or pairing fails this."""
    cfg = tiny_config()
    inv = rope.inv_freq(cfg)
    half, d, n_kv, n_q = inv.numel(), cfg.head_dim, cfg.num_key_value_heads, cfg.num_attention_heads
    j = int(torch.nonzero(P // 2 * inv < math.pi)[0])
    start = 20_000 // P * P
    mid = start + P // 2
    k = torch.zeros(d)
    k[j], k[j + half] = 0.8, -0.6
    k_pre = k.expand(n_kv, 1, P, d).clone()
    worst = rope.rotate(k[None], torch.tensor([-(P // 2)]), inv)[0] - k
    q = rope.rotate(worst.expand(n_q, 1, d), torch.tensor([mid]), inv)[:, 0]
    starts = torch.tensor([start])
    box = bound.boxes(k_pre, starts, inv)
    u = bound.bound(q, box, inv)
    k_post = bound.rotate_pages(k_pre, starts, inv)
    s = _scores(q, k_post, n_kv).amax(-1)
    assert torch.allclose(u, s, atol=float(_tol(q, k_post)))
    assert box.pos_mid.tolist() == [mid]
    rot, unrot = bound.tightness(q, k_post, box, inv)
    assert rot.abs().max() <= _tol(q, k_post) and unrot.abs().max() <= _tol(q, k_post)


def test_tightness_splits_rotary_and_unrotated_parts():
    cfg = CFGS['4b-dims']
    inv = rope.inv_freq(cfg)
    r = 2 * inv.numel()
    k_pre, starts, q = _draw(torch.Generator().manual_seed(5), cfg, P, 8, 0.3)
    box = bound.boxes(k_pre, starts, inv)
    k_post = bound.rotate_pages(k_pre, starts, inv)
    rot, unrot = bound.tightness(q, k_post, box, inv)
    u_rot, u_unrot = bound.bound_parts(q, box, inv)
    g = cfg.num_attention_heads // cfg.num_key_value_heads
    kk = k_post.repeat_interleave(g, 0)
    want_rot = u_rot - torch.einsum('hd,hnpd->hnp', q[:, :r], kk[..., :r]).amax(-1)
    want_unrot = u_unrot - torch.einsum('hd,hnpd->hnp', q[:, r:], kk[..., r:]).amax(-1)
    assert torch.allclose(rot, want_rot, atol=1e-4) and torch.allclose(unrot, want_unrot, atol=1e-4)
    assert torch.allclose(u_rot + u_unrot, bound.bound(q, box, inv))
    tol = _tol(q, k_post)
    assert (rot >= -tol).all() and (unrot >= -tol).all()


def test_group_and_page_scores_sum_and_max_rank_pages_differently():
    # 2 KV groups of 2 query heads; group max: g0 = [5, 3], g1 = [0, 3]; sum = [5, 6], max = [5, 3]
    u = torch.tensor([[5., 1.], [2., 3.], [0., -1.], [-2., 3.]])
    assert torch.equal(bound.group_score(u, 2), torch.tensor([[5., 3.], [0., 3.]]))
    assert torch.equal(bound.page_score(u, 2, 'sum'), torch.tensor([5., 6.]))
    assert torch.equal(bound.page_score(u, 2, 'max'), torch.tensor([5., 3.]))
    with pytest.raises(ValueError):
        bound.page_score(u, 2, 'mean')


def test_self_norm_score_by_hand_and_shift_invariant():
    u = torch.tensor([[1., 2., 4.], [0., -3., 1.]])
    scale = 0.5

    def lse(xs):
        return math.log(sum(math.exp(x) for x in xs))

    rows = [[x * scale - lse([y * scale for y in row]) for x in row] for row in u.tolist()]
    want = torch.tensor([lse([rows[0][p], rows[1][p]]) for p in range(3)])
    got = bound.self_norm_score(u, scale)
    assert torch.allclose(got, want, atol=1e-6)
    shifted = u + torch.tensor([[7.], [-120.]])
    assert torch.allclose(bound.self_norm_score(shifted, scale), got, atol=1e-5)
    big = torch.randn(N_Q_HEADS, 300, generator=torch.Generator().manual_seed(6)) * 40
    s = bound.self_norm_score(big, HEAD_DIM ** -0.5)
    assert s.shape == (300,)
    assert torch.allclose(bound.self_norm_score(big + 1e3 * torch.randn(N_Q_HEADS, 1), HEAD_DIM ** -0.5), s, atol=1e-4)
