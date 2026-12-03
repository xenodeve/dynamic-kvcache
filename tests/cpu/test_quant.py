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
