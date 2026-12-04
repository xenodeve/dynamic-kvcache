"""phase1a/quant.py reproduces gguf-py's Q8_0 / Q4_0 quantise-dequantise round trip bit for bit (plan D)."""
import gguf
import pytest
import torch
from gguf import quants

from phase1a import quant

GT = {'q8_0': gguf.GGMLQuantizationType.Q8_0, 'q4_0': gguf.GGMLQuantizationType.Q4_0}


def ref(x: torch.Tensor, kind: str) -> torch.Tensor:
    """gguf-py's round trip on x's fp32 values, as fp32."""
    t = GT[kind]
    return torch.from_numpy(quants.dequantize(quants.quantize(x.float().numpy(), t), t))


def bits(x: torch.Tensor) -> torch.Tensor:
    return x.view({torch.float32: torch.int32, torch.bfloat16: torch.int16}[x.dtype])


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(bits(a), bits(b))


def randn(*shape, seed=0, scale=1.0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)) * scale


def zero_blocks():
    x = randn(4, 8 * quant.QK, seed=1)
    x[:, :quant.QK] = 0.0
    x[1] = 0.0
    x[2, 3 * quant.QK:4 * quant.QK] = -0.0
    return x


def q8_ties():
    """d = 127 / 127 = 1 exactly, so x * id = x: half-integers in both signs are exact ties for roundf."""
    half = torch.arange(-63, 63, dtype=torch.float32) + 0.5
    rows = half[:124].reshape(-1, quant.QK - 1)
    return torch.cat((torch.full((rows.shape[0], 1), 127.0), rows), dim=1)


def q4_ties():
    """d = max / -8 = +-1 exactly, so x * id + 8.5 lands on integers: ties for the trunc rule, both signs of d."""
    half = torch.tensor([-7.5, -6.5, -3.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 5.5, 6.5, 7.5] * 2 + [0.0] * 7)
    return torch.stack((torch.cat((torch.tensor([-8.0]), half)), torch.cat((torch.tensor([8.0]), half))))


def q4_sign_ties():
    """+m and -m in one block: the reference takes the sign of d from the first index of max |x|."""
    body = randn(4, quant.QK, seed=2)
    body[0, 3], body[0, 20] = 5.0, -5.0
    body[1, 3], body[1, 20] = -5.0, 5.0
    body[2, 0], body[2, 31] = -4.0, 4.0
    body[3, 0], body[3, 31] = 4.0, -4.0
    return body


CASES = {
    'random': lambda: randn(3, 5, 4 * quant.QK, seed=3),
    'zero_blocks': zero_blocks,
    'q8_ties': q8_ties,
    'q4_ties': q4_ties,
    'q4_sign_ties': q4_sign_ties,
    'large': lambda: randn(16, 8 * quant.QK, seed=4, scale=3e4),      # q4_0 scale <= ~1.7e4, inside fp16's 65,504
    'tiny': lambda: randn(16, 8 * quant.QK, seed=5, scale=1e-6),      # fp16 subnormal and zero scales
}


def test_block_layout_is_gguf_py_s():
    assert gguf.GGML_QUANT_SIZES[GT['q8_0']] == (quant.QK, 2 + quant.QK)
    assert gguf.GGML_QUANT_SIZES[GT['q4_0']] == (quant.QK, 2 + quant.QK // 2)
    assert set(quant.KINDS) == set(GT)


@pytest.mark.parametrize('case', sorted(CASES))
@pytest.mark.parametrize('kind', quant.KINDS)
def test_qdq_is_bitwise_gguf_py_fp32(kind, case):
    x = CASES[case]()
    assert same_bits(quant.qdq(x, kind), ref(x, kind))


@pytest.mark.parametrize('case', ['random', 'large', 'zero_blocks'])
@pytest.mark.parametrize('kind', quant.KINDS)
def test_qdq_is_bitwise_gguf_py_bf16(kind, case):
    x = CASES[case]().to(torch.bfloat16)
    assert same_bits(quant.qdq(x, kind), ref(x, kind).to(torch.bfloat16))


def test_ties_are_real():
    """The tie cases pin the rounding rule: half-to-even (torch.round) disagrees with the reference on them."""
    x = q8_ties()
    assert not torch.equal(ref(x, 'q8_0'), torch.round(x))
    x = q4_ties()
    d = x[:, :1] / -8
    assert not torch.equal(ref(x, 'q4_0'), torch.round(x / d).clamp(-8, 7) * d)


def test_signed_zeros_match():
    x = zero_blocks()
    for kind in quant.KINDS:
        z = ref(x, kind)[1]
        assert (z == 0).all()
        assert same_bits(quant.qdq(x, kind)[1], z)
    assert torch.signbit(ref(x, 'q4_0')[1]).all() and not torch.signbit(ref(x, 'q8_0')[1]).any()


@pytest.mark.parametrize('kind', quant.KINDS)
def test_qdq_keeps_shape_dtype_and_input(kind):
    for dtype in (torch.float32, torch.bfloat16):
        x = randn(2, 3, 7, 2 * quant.QK, seed=6).to(dtype)
        before = x.clone()
        y = quant.qdq(x, kind)
        assert y.shape == x.shape and y.dtype == dtype and y.device == x.device
        assert same_bits(x, before)


@pytest.mark.parametrize('kind', quant.KINDS)
def test_qdq_in_place_matches_qdq(kind):
    for dtype in (torch.float32, torch.bfloat16):
        x = randn(2, 4, 9, 2 * quant.QK, seed=7).to(dtype)
        want = quant.qdq(x, kind)
        ptr = x.data_ptr()
        out = quant.qdq_(x, kind)
        assert out is x and x.data_ptr() == ptr
        assert same_bits(x, want)


def test_each_kind_moves_values_and_q4_0_errs_more():
    x = randn(64, 8 * quant.QK, seed=8)
    err = {}
    for kind in quant.KINDS:
        y = quant.qdq(x, kind)
        assert (y != x).float().mean() > 0.9
        err[kind] = (y - x).abs().mean().item()
    assert err['q4_0'] > 4 * err['q8_0'] > 0


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        quant.qdq(randn(2, quant.QK + 1), 'q8_0')
    with pytest.raises(ValueError):
        quant.qdq(randn(2, quant.QK), 'q5_0')



@pytest.mark.parametrize('bad', [float('nan'), float('inf'), float('-inf')])
@pytest.mark.parametrize('kind', quant.KINDS)
def test_rejects_non_finite_input(kind, bad):
    """A diverged arm must not be masked; the reference is undefined there."""
    for dtype in (torch.float32, torch.bfloat16):
        x = randn(2, 2 * quant.QK, seed=10).to(dtype)
        x[1, 5] = bad
        before = x.clone()
        with pytest.raises(ValueError):
            quant.qdq(x, kind)
        with pytest.raises(ValueError):
            quant.qdq_(x, kind)
        assert same_bits(x, before)


# --- q2g64: #101's 2.5-bit shadow (asymmetric 2-bit, groups of 64, fp16 scale and min); not a llama.cpp kind -------------

def test_q2g64_is_not_a_kv_kind_and_costs_2_5_bits():
    assert 'q2g64' not in quant.KINDS                                   # E2 / E3 / E6 / E7 cannot take it
    assert quant.G2 == 64 and quant.BITS['q2g64'] == 2.5                 # (64·2 + 16 + 16) / 64
    assert {k: quant.BITS[k] for k in ('q8_0', 'q4_0', 'q2g64')} == {'q8_0': 8.5, 'q4_0': 4.5, 'q2g64': 2.5}


def test_q2g64_levels_round_trip_exactly():
    # every group is b + c·{0, 1, 2, 3} in some order, b and c exact in fp16, so m = b, s = c and each value is a level
    g = torch.Generator().manual_seed(1)
    b = torch.tensor([-1.5, 0.0, 3.25, -40.0, 0.125, 7.0, -0.75, 1024.0])
    c = torch.tensor([0.25, 1.0, 0.5, 8.0, 0.0625, 2.0, 0.375, 16.0])
    lv = torch.arange(4.0).repeat(16)
    x = torch.stack([b[i] + c[i] * lv[torch.randperm(64, generator=g)] for i in range(8)]).reshape(2, 256)
    assert torch.equal(quant.q2g64(x), x)
    assert torch.equal(quant.q2g64(x.to(torch.bfloat16)), x.to(torch.bfloat16))   # each value exact in bf16 too


def test_q2g64_follows_the_spec_by_hand():
    # one group: min -1, max 2 -> m = -1, s = 1; x = 0.4 -> floor(1.4 + 0.5) = 1 -> 0; x = 0.6 -> 2 -> 1; the other 60 are -1
    x = torch.full((64,), -1.0)
    x[1], x[2], x[3] = 2.0, 0.4, 0.6
    want = x.clone()
    want[2], want[3] = 0.0, 1.0
    assert torch.equal(quant.q2g64(x), want)


def _group_bound(x):
    """Per group of 64: s / 2 + slack, from the spec's own m and s, in fp64. Inside [m, m + 3s] the nearest level is at most
    s / 2 away. The fp16 rounding moves the levels off the data's range by |m - min| at the bottom and by
    3·|s - (max - m) / 3| at the top, where a clamped value is that far out. Plus 1e-6 relative for the fp32 arithmetic."""
    gx = x.double().reshape(-1, 64)
    lo, hi = gx.min(-1).values, gx.max(-1).values
    m = lo.float().half().double()
    s = ((hi.float() - m.float()) / 3).half().double()
    slack = (m - lo).abs() + 3 * (s - (hi - m) / 3).abs() + 1e-6 * torch.maximum(lo.abs(), hi.abs())
    return s, (s / 2 + slack)[:, None]


@pytest.mark.parametrize('scale', [1e-3, 1.0, 30.0, 3e3])
def test_q2g64_error_is_within_half_a_step_plus_fp16_slack(scale):
    x = randn(512, 256, seed=7, scale=scale)                           # 2,048 groups
    err = (x.double() - quant.q2g64(x).double()).abs().reshape(-1, 64)
    s, bound = _group_bound(x)
    assert (s > 0).all() and (err <= bound).all()
    assert (err.amax(-1) > 0.4 * s).float().mean() > 0.5                 # the bound is near tight: half a step is reached


def test_q2g64_constant_group():
    # s == 0 only when the constant is exact in fp16 (max - m is then 0): q = 0 and x_hat = m = x
    x = torch.cat([torch.full((64,), 0.75), torch.full((64,), -3.0), torch.full((64,), 0.1), randn(64, seed=2)])
    y = quant.q2g64(x)
    assert torch.equal(y[:128], x[:128])
    # 0.1 is not: m = fp16(0.1) and s = fp16((0.1 - m) / 3) > 0, a subnormal step, so 0.1 is still within the bound
    s, bound = _group_bound(x)
    assert s[0] == s[1] == 0 and s[2] > 0
    assert ((x.double() - y.double()).abs().reshape(-1, 64) <= bound).all()


def test_q2g64_keeps_shape_dtype_and_input_and_rejects_bad_input():
    x = randn(3, 4, 256, seed=3).to(torch.bfloat16)
    before = x.clone()
    y = quant.q2g64(x)
    assert y.shape == x.shape and y.dtype == x.dtype and torch.equal(x, before)
    with pytest.raises(ValueError, match='multiple of 64'):
        quant.q2g64(randn(2, 96))
    with pytest.raises(ValueError, match='non-finite'):
        quant.q2g64(torch.full((64,), float('nan')))
    with pytest.raises(ValueError, match='fp16'):
        quant.q2g64(torch.full((64,), 7e4))                           # fp16's range is 65,504


def _q2g64_numpy(x):
    """The spec again, in numpy fp32, written apart from quant.q2g64."""
    import numpy as np
    b = x.float().numpy().reshape(-1, 64)
    m = b.min(1, keepdims=True).astype(np.float16).astype(np.float32)
    s = ((b.max(1, keepdims=True) - m) / np.float32(3)).astype(np.float16).astype(np.float32)
    with np.errstate(divide='ignore', invalid='ignore'):
        q = np.where(s == 0, np.float32(0), np.clip(np.floor((b - m) / s + np.float32(0.5)), 0, 3)).astype(np.float32)
    return torch.from_numpy((m + q * s).reshape(x.shape))


def _q2g64_edges():
    rows = []
    mid = torch.zeros(64)
    mid[:6] = torch.tensor([0.0, 3.0, 0.5, 1.5, 2.5, 1.0])        # m 0, s 1: the half-way points round up, not to even
    rows.append(mid)
    # a range below fp16's ulp at 1,000 (0.5): m = fp16(1000.26) = 1000.5 sits above the min by more than s / 2, so the
    # clamp at 0 is what holds the min; and m = fp16(1000.3) = 1000.5 above the max, so s < 0 and the levels descend
    rows.append(torch.cat([torch.tensor([1000.26, 1000.6]), torch.linspace(1000.3, 1000.55, 62)]))
    rows.append(torch.cat([torch.tensor([1000.26, 1000.4]), torch.linspace(1000.27, 1000.39, 62)]))
    rows.append(torch.cat([torch.tensor([0.1, 1.0]), torch.full((62,), 0.1)]))       # m = fp16(0.1), not 0.1
    rows.append(torch.cat([torch.tensor([-0.3, 0.7]), torch.linspace(-0.3, 0.7, 62)]))   # s = fp16(1/3), not 1/3
    return torch.stack(rows)


@pytest.mark.parametrize('case', ['edges', 'random'])
def test_q2g64_matches_the_spec_bit_for_bit(case):
    x = _q2g64_edges() if case == 'edges' else torch.cat([randn(64, 256, seed=s, scale=c) for s, c in ((5, 1.0), (6, 300.0))])
    want = _q2g64_numpy(x)
    assert same_bits(quant.q2g64(x), want)
    if case == 'edges':
        assert want[0, 2:5].tolist() == [1.0, 2.0, 3.0]
        assert want[1, 0] == 1000.5 and want[2, 0] < 1000.5             # the clamp at 0 / the descending levels


# --- #103: KIVI-style shadows; K per channel in groups of 64 tokens (one page), V per token as q2g64 ----------------------

def test_the_kivi_formats_cost_2_5_and_3_5_bits():
    # kivi2: K and V each 64 2-bit codes + fp16 scale and min per group; k4v2: K 4-bit (4.5), V 2-bit (2.5), the mean 3.5
    assert quant.BITS['kivi2'] == (64 * 2 + 32) / 64 == 2.5
    assert quant.BITS['k4v2'] == ((64 * 4 + 32) / 64 + (64 * 2 + 32) / 64) / 2 == 3.5
    assert 'kivi2' not in quant.KINDS and 'k4v2' not in quant.KINDS


def _kivi_k_numpy(k, bits, group=64):
    """The spec, in numpy fp32, written apart from quant: for each run of `group` tokens on the absolute grid [g·group,
    (g+1)·group) (the last one shorter when T is not a multiple) and each channel: m = fp16(min), s = fp16((max - m) / L),
    L = 2^bits - 1, q = clamp(floor((x - m) / s + 0.5), 0, L), 0 where s == 0, x_hat = m + q·s, fp32."""
    import numpy as np
    x = k.float().numpy()
    out = np.empty_like(x)
    L = np.float32(2 ** bits - 1)
    T = x.shape[-2]
    for g0 in range(0, T, group):
        b = x[..., g0:g0 + group, :]
        m = b.min(-2, keepdims=True).astype(np.float16).astype(np.float32)
        s = ((b.max(-2, keepdims=True) - m) / L).astype(np.float16).astype(np.float32)
        with np.errstate(divide='ignore', invalid='ignore'):
            q = np.where(s == 0, np.float32(0), np.clip(np.floor((b - m) / s + np.float32(0.5)), 0, L)).astype(np.float32)
        out[..., g0:g0 + group, :] = m + q * s
    return torch.from_numpy(out)


def _kivi_edges():
    """q2g64's edge rows as K channels: one 64-token page, each column a channel (half-way ties, m above the min so the clamp
    holds it, m above the max so s < 0, m = fp16(0.1), s = fp16(1/3)), plus a constant channel exact in fp16 (s == 0)."""
    cols = list(_q2g64_edges()) + [torch.full((64,), 0.75)]
    return torch.stack(cols, -1)                                          # [64 tokens, 6 channels]


@pytest.mark.parametrize('bits', [2, 4])
@pytest.mark.parametrize('case', ['edges', 'random'])
def test_kivi_k_matches_the_spec_bit_for_bit(bits, case):
    x = _kivi_edges() if case == 'edges' else torch.cat([randn(2, 192, 256, seed=s, scale=c) for s, c in ((5, 1.0), (6, 300.0))])
    want = _kivi_k_numpy(x, bits)
    assert same_bits(quant.kivi_k(x, bits), want)
    if case == 'edges':
        assert torch.equal(want[:, 5], x[:, 5])                           # s == 0: the constant channel is exact
        if bits == 2:
            assert want[0, 1] == 1000.5 and want[0, 2] < 1000.5          # the clamp at 0 / s < 0, descending levels


def test_kivi2_and_k4v2_quantise_v_per_token_exactly_as_q2g64():
    k, v = randn(2, 128, 256, seed=8), randn(2, 128, 256, seed=9)
    for fmt, bits in ((quant.kivi2, 2), (quant.k4v2, 4)):
        kh, vh = fmt(k, v)
        assert same_bits(vh, quant.q2g64(v)) and same_bits(kh, quant.kivi_k(k, bits))
        assert same_bits(kh, _kivi_k_numpy(k, bits))


@pytest.mark.parametrize('bits', [2, 4])
def test_kivi_k_levels_round_trip_exactly(bits):
    # each channel of a page is b + c·{0..L} in some order, b and c exact in fp16: m = b, s = c, every value a level
    L, g = 2 ** bits - 1, torch.Generator().manual_seed(4)
    b = torch.tensor([-1.5, 0.0, 3.25, -40.0, 0.125, 7.0, -0.75, 1024.0])
    c = torch.tensor([0.25, 1.0, 0.5, 8.0, 0.0625, 2.0, 0.375, 16.0])
    lv = torch.arange(L + 1.0).repeat(64 // (L + 1))
    x = torch.stack([b[i] + c[i] * lv[torch.randperm(64, generator=g)] for i in range(8)], -1)   # [64 tokens, 8 channels]
    assert torch.equal(quant.kivi_k(x, bits), x)


@pytest.mark.parametrize('r', [1, 5, 63])
@pytest.mark.parametrize('n', [0, 2])
def test_a_partial_last_page_is_its_own_group(n, r):
    # T = 64n + r: the last r tokens are one group, scale and min over those rows only; the full pages are unchanged
    if n == 0 and r == 0:
        return
    x = randn(2, 64 * n + r, 32, seed=10 + r, scale=3.0)
    y = quant.kivi_k(x, 2)
    assert same_bits(y, _kivi_k_numpy(x, 2))
    assert same_bits(y[:, 64 * n:], quant.kivi_k(x[:, 64 * n:].clone(), 2))
    if n:
        assert same_bits(y[:, :64 * n], quant.kivi_k(x[:, :64 * n].clone(), 2))
    if r == 1:
        assert ((y[:, -1] - x[:, -1]).abs() <= 1e-3 * x[:, -1].abs() + 1e-6).all()   # one row: m = fp16(x)


@pytest.mark.parametrize('bits', [2, 4])
def test_kivi_k_error_is_within_half_a_step_plus_fp16_slack(bits):
    L = 2 ** bits - 1
    x = randn(4, 512, 64, seed=12, scale=5.0)
    err = (x.double() - quant.kivi_k(x, bits).double()).abs()
    g = x.double().reshape(4, 8, 64, 64)                                  # [n_kv, page, token, channel]
    lo, hi = g.min(2, keepdim=True).values, g.max(2, keepdim=True).values
    m = lo.float().half().double()
    s = ((hi.float() - m.float()) / L).half().double()
    slack = (m - lo).abs() + L * (s - (hi - m) / L).abs() + 1e-6 * torch.maximum(lo.abs(), hi.abs())
    assert (err.reshape(4, 8, 64, 64) <= s / 2 + slack).all()


def test_kivi_k_keeps_an_outlier_channel_out_of_the_others_scale():
    # #101's root cause: one K channel far out of the others' range. Per token (q2g64) it sets the step of every group it is
    # in, so that group's other channels collapse to its lowest level; per channel (kivi2) their own range sets their step.
    # The outlier channel is offset, as K's massive channels are: 100 + N(0, 1)
    base = randn(2, 256, 256, seed=13)
    x = base.clone()
    x[..., 7] += 100
    other = torch.zeros(256, dtype=torch.bool)
    other[:64] = True                                                     # channel 7's q2g64 group, less channel 7
    other[7] = False
    assert torch.equal(quant.kivi_k(x, 2)[..., other], quant.kivi_k(base, 2)[..., other])   # channels are independent
    e_kivi = (quant.kivi_k(x, 2) - x)[..., other].abs().mean()
    e_q2 = (quant.q2g64(x) - x)[..., other].abs().mean()
    e_q2_base = (quant.q2g64(base) - base)[..., other].abs().mean()
    assert e_kivi < 0.5 and e_q2 > 4 * e_kivi and e_q2 > 4 * e_q2_base, (float(e_kivi), float(e_q2), float(e_q2_base))


def test_kivi_keeps_shape_dtype_and_input_and_rejects_bad_input():
    k, v = randn(3, 70, 256, seed=14).to(torch.bfloat16), randn(3, 70, 256, seed=15).to(torch.bfloat16)
    before = k.clone(), v.clone()
    kh, vh = quant.kivi2(k, v)
    assert kh.shape == k.shape and kh.dtype == k.dtype and vh.shape == v.shape and vh.dtype == v.dtype
    assert torch.equal(k, before[0]) and torch.equal(v, before[1])
    with pytest.raises(ValueError, match='non-finite'):
        quant.kivi_k(torch.full((64, 4), float('nan')), 2)
    with pytest.raises(ValueError, match='fp16'):
        quant.kivi_k(torch.full((64, 4), 7e4), 2)
    with pytest.raises(ValueError, match='bits'):
        quant.kivi_k(randn(64, 4), 5)                                    # #105: 2, 3 and 4 bits are formats


# --- #105: the general KIVI-style shadow kivi(k, v, b_k, b_v): K per channel per page, V per token in groups of 64 -------

def test_the_105_formats_cost_their_layouts_bits():
    # K (b_k·64 + 32) / 64 = b_k + 0.5, V likewise, the mean of the two
    assert quant.KIVI == {'kivi2': (2, 2), 'k4v2': (4, 2), 'k2v4': (2, 4), 'k3v3': (3, 3), 'k3v4': (3, 4), 'k4v3': (4, 3)}
    assert {f: quant.BITS[f] for f in ('k2v4', 'k3v3', 'k3v4', 'k4v3')} == {'k2v4': 3.5, 'k3v3': 3.5, 'k3v4': 4.0, 'k4v3': 4.0}
    assert quant.BITS['kivi2'] == 2.5 and quant.BITS['k4v2'] == 3.5


def test_kivi2_and_k4v2_are_the_general_kivi_at_2_2_and_4_2():
    k, v = randn(2, 150, 256, seed=20), randn(2, 150, 256, seed=21, scale=4.0)
    for fmt, (bk, bv) in ((quant.kivi2, (2, 2)), (quant.k4v2, (4, 2))):
        got, want = fmt(k, v), quant.kivi(k, v, bk, bv)
        assert same_bits(got[0], want[0]) and same_bits(got[1], want[1])


@pytest.mark.parametrize('case', ['edges', 'random'])
def test_kivi_v_at_2_bits_is_q2g64_bit_for_bit(case):
    x = _q2g64_edges() if case == 'edges' else torch.cat([randn(64, 256, seed=s, scale=c) for s, c in ((5, 1.0), (6, 300.0))])
    assert same_bits(quant.kivi_v(x, 2), quant.q2g64(x))


def _kivi_v_numpy(x, bits):
    """The spec in numpy fp32, apart from quant: groups of 64 consecutive values along the last dim, L = 2^bits - 1."""
    import numpy as np
    b = x.float().numpy().reshape(-1, 64)
    L = np.float32(2 ** bits - 1)
    m = b.min(1, keepdims=True).astype(np.float16).astype(np.float32)
    s = ((b.max(1, keepdims=True) - m) / L).astype(np.float16).astype(np.float32)
    with np.errstate(divide='ignore', invalid='ignore'):
        q = np.where(s == 0, np.float32(0), np.clip(np.floor((b - m) / s + np.float32(0.5)), 0, L)).astype(np.float32)
    return torch.from_numpy((m + q * s).reshape(x.shape))


@pytest.mark.parametrize('bits', [3, 4])
@pytest.mark.parametrize('case', ['edges', 'random'])
def test_kivi_v_matches_the_spec_bit_for_bit(bits, case):
    x = _q2g64_edges() if case == 'edges' else torch.cat([randn(64, 256, seed=s, scale=c) for s, c in ((7, 1.0), (8, 300.0))])
    assert same_bits(quant.kivi_v(x, bits), _kivi_v_numpy(x, bits))


@pytest.mark.parametrize('case', ['edges', 'random'])
def test_kivi_k_at_3_bits_matches_the_spec_bit_for_bit(case):
    x = _kivi_edges() if case == 'edges' else torch.cat([randn(2, 200, 256, seed=s, scale=c) for s, c in ((9, 1.0), (10, 300.0))])
    assert same_bits(quant.kivi_k(x, 3), _kivi_k_numpy(x, 3))


def test_the_general_kivi_takes_each_half_from_its_own_bits():
    k, v = randn(2, 130, 256, seed=22), randn(2, 130, 256, seed=23)
    for bk, bv in ((2, 4), (3, 3), (3, 4), (4, 3)):
        kh, vh = quant.kivi(k, v, bk, bv)
        assert same_bits(kh, _kivi_k_numpy(k, bk)) and same_bits(vh, _kivi_v_numpy(v, bv))
    with pytest.raises(ValueError, match='multiple of 64'):
        quant.kivi_v(randn(2, 96), 3)
