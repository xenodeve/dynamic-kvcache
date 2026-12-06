"""#132: KVarN's quantiser ported to torch (phase1a/kvarn.py), and StrataFlux's nested +4/+4 refinement on top of it.

The reference single-tile Sinkhorn below has its logic copied verbatim (type hints, docstring and device arg removed) from
huawei-csl/KVarN at commit 7586257
(vllm/model_executor/layers/quantization/kvarn/sinkhorn.py, Copyright contributors to the vLLM project, Apache License 2.0)
so the port is checked against the released code, not against our reading of it."""
import pytest
import torch

from phase1a import kvarn
from phase1a.quant import hadamard

# --- the released reference (logic verbatim; type hints, docstring, device arg removed; Apache-2.0) ---------------------------
_CLIP_STD_MIN, _CLIP_STD_MAX, _LOG_S_MIN, _LOG_S_MAX = 1e-3, 1e3, -0.3, 10.0


def _imbalance(tile):
    sc = tile.std(dim=-2)
    sr = tile.std(dim=-1)
    return sc.amax(dim=-1) / sc.amin(dim=-1).clamp_min(1e-8) + sr.amax(dim=-1) / sr.amin(dim=-1).clamp_min(1e-8)


def _ref_variance_normalize(tile, iterations=16):
    m = tile.float()
    R, C = m.shape
    log_s_col = torch.zeros(1, C)
    log_s_row = torch.zeros(R, 1)
    cur = m / log_s_col.exp() / log_s_row.exp()
    imb_best = _imbalance(cur)
    sc_best = log_s_col.exp().clone()
    sr_best = log_s_row.exp().clone()
    for _ in range(iterations):
        col_std = cur.std(dim=0, keepdim=True).clamp(_CLIP_STD_MIN, _CLIP_STD_MAX)
        log_s_col = (log_s_col + col_std.log()).clip(_LOG_S_MIN, _LOG_S_MAX)
        cur = m / log_s_col.exp() / log_s_row.exp()
        row_std = cur.std(dim=1, keepdim=True).clamp(_CLIP_STD_MIN, _CLIP_STD_MAX)
        log_s_row = (log_s_row + row_std.log()).clip(_LOG_S_MIN, _LOG_S_MAX)
        cur = m / log_s_col.exp() / log_s_row.exp()
        imb = _imbalance(cur)
        if imb <= imb_best:
            imb_best = imb
            sc_best = log_s_col.exp().clone()
            sr_best = log_s_row.exp().clone()
    return m / sc_best / sr_best, sc_best, sr_best


def _kv(seed, n_kv=2, T=256, D=32, outlier=True):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n_kv, T, D, generator=g)
    if outlier:                                          # K's outlier channels and V's loud tokens, the case KVarN is for
        x[:, :, 3] *= 20
        x[:, 17] *= 8
    return x


# --- the Sinkhorn port --------------------------------------------------------------------------------------------------------

def test_the_batched_sinkhorn_equals_the_released_single_tile_one_on_every_tile():
    tiles = _kv(1).reshape(-1, 128, 32)                  # 4 tiles [128, 32]
    bal, s_col, s_row = kvarn.variance_normalize(tiles)
    assert s_col.shape == (4, 1, 32) and s_row.shape == (4, 128, 1)
    for i in range(4):
        rb, rc, rr = _ref_variance_normalize(tiles[i])
        torch.testing.assert_close(bal[i], rb, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(s_col[i], rc, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(s_row[i], rr, atol=1e-6, rtol=1e-6)
    assert kvarn.SINKHORN_ITERS == 16


def test_the_sinkhorn_scales_stay_in_the_released_log_clip():
    bal, s_col, s_row = kvarn.variance_normalize(_kv(2).reshape(-1, 128, 32) * 1e4)
    for s in (s_col, s_row):
        assert (s.log() >= -0.3 - 1e-5).all() and (s.log() <= 10 + 1e-5).all()
    torch.testing.assert_close(bal * s_col * s_row, _kv(2).reshape(-1, 128, 32) * 1e4, rtol=1e-5, atol=1e-2)


def _ulps(c):
    """fp32 rounding of the balanced values themselves (measured excess 3e-7 at |b| about 3): 4 ulps of |b|."""
    return 4 * torch.finfo(torch.float32).eps * c.balanced.abs()


# --- the code: Hadamard, tiles, RTN; the nested refinement ----------------------------------------------------------------------

@pytest.mark.parametrize('kind', ['k', 'v'])
@pytest.mark.parametrize('bits', [2, 3])
def test_the_codes_and_the_base_error_bound_per_tile(kind, bits):
    c = kvarn.encode(_kv(3), bits, kind, meta_fp16=False)
    assert c.q.min() >= 0 and c.q.max() <= 2 ** bits - 1 and c.r.min() >= 0 and c.r.max() <= 15
    err = (c.balanced - kvarn.base_balanced(c)).abs()
    assert (err <= c.scale / 2 + _ulps(c)).all()                     # round to nearest: half a step


@pytest.mark.parametrize('kind', ['k', 'v'])
@pytest.mark.parametrize('bits', [2, 3])
def test_the_nested_refinement_is_within_a_32nd_of_the_codes_interval(kind, bits):
    # StrataFlux §3.2.2: each code's interval split into 16 equal sub-intervals; the refined value is the sub-interval's
    # middle, so |x - x_ref| <= interval / 32, the interval being the RTN step
    c = kvarn.encode(_kv(4), bits, kind, meta_fp16=False)
    err = (c.balanced - kvarn.refined_balanced(c)).abs()
    assert (err <= c.scale / 32 + _ulps(c)).all()
    assert err.max() > c.scale.min() / 64                              # the bound is reached, not vacuous
    # and in the tensor's own (rotated) domain: each element's interval is the row step times both Sinkhorn scales
    x_rot = _kv(4) @ hadamard(32)
    ref_rot = kvarn.decode(c, refined=True) @ hadamard(32)
    step = kvarn.element_step(c)
    assert ((x_rot - ref_rot).abs() <= step / 32 * (1 + 1e-4) + 1e-6).all()


@pytest.mark.parametrize('kind', ['k', 'v'])
def test_decode_undoes_the_rotation_and_refinement_cuts_the_error(kind):
    x = _kv(5)
    c = kvarn.encode(x, 2, kind)
    base, ref = kvarn.decode(c), kvarn.decode(c, refined=True)
    assert base.shape == ref.shape == x.shape
    e_base, e_ref = (base - x).pow(2).mean(), (ref - x).pow(2).mean()
    assert e_ref < e_base / 100                                        # 16x finer: about 256x less error power
    c8 = kvarn.encode(x, 8, kind, meta_fp16=False)
    assert (kvarn.decode(c8) - x).abs().max() < 0.05 * x.abs().max()   # the round trip through H and back


def test_k_tiles_scale_rows_per_channel_and_v_tiles_per_token():
    # the released orientation: a K tile is [D, group] (RTN per channel), a V tile [group, D] (RTN per token)
    ck, cv = kvarn.encode(_kv(6), 2, 'k'), kvarn.encode(_kv(6), 2, 'v')
    assert ck.q.shape == (4, 32, 128) and ck.scale.shape == (4, 32, 1)
    assert cv.q.shape == (4, 128, 32) and cv.scale.shape == (4, 128, 1)


def test_the_metadata_is_stored_at_fp16_as_the_release_does():
    c = kvarn.encode(_kv(7), 2, 'k')
    for t in (c.scale_abs, c.zp_abs, c.s_other):
        assert torch.equal(t, t.half().float())
    # bits per value of the metadata at Qwen3.5-4B's head_dim 256, group 128: K two [D] + one [group] fp16 vectors a
    # tile, V two [group] + one [D]
    assert kvarn.meta_bits('k', 256) == pytest.approx((2 * 256 + 128) * 16 / (256 * 128)) == pytest.approx(0.3125)
    assert kvarn.meta_bits('v', 256) == pytest.approx((2 * 128 + 256) * 16 / (256 * 128)) == pytest.approx(0.25)


def test_a_partial_group_is_refused():
    with pytest.raises(ValueError, match='group'):
        kvarn.encode(torch.randn(2, 200, 32), 2, 'k')


def test_a_tile_whose_imbalance_ties_every_round_keeps_the_last_state_as_the_release_does():
    # (-1)^(i + j): every row and every column has the same std, so the imbalance is exactly 2 at every round; the release
    # keeps a state when imb <= best, so the last round's scales win (with < they would stay at 1)
    i, j = torch.meshgrid(torch.arange(128), torch.arange(32), indexing='ij')
    tile = ((-1.0) ** (i + j)).float()[None]
    _, s_col, s_row = kvarn.variance_normalize(tile)
    _, rc, rr = _ref_variance_normalize(tile[0])
    torch.testing.assert_close(s_col[0], rc)
    torch.testing.assert_close(s_row[0], rr)
    assert not torch.allclose(s_col, torch.ones_like(s_col)) and torch.equal(s_col, s_col[..., :1].expand_as(s_col))
