"""llama.cpp `q8_0` / `q4_0` KV, quantised then dequantised (plan D): blocks of QK values along the last dim, one fp16
scale per block, arithmetic in fp32. Reference: gguf-py 0.19.0's Q8_0 / Q4_0 `quantize_blocks` / `dequantize_blocks`;
tests/cpu/test_quant.py pins the match bit for bit. Pure torch, so it runs on any device; gguf is a dev dependency only."""
import torch

KINDS = ('q8_0', 'q4_0')
QK = 32   # the block size of both kinds; a format constant, pinned against gguf.GGML_QUANT_SIZES in the tests


def _inv(d: torch.Tensor) -> torch.Tensor:
    """1 / d, 0 where d == 0; a true division, as the reference does."""
    return torch.where(d == 0, 0.0, torch.ones_like(d).div(d))


def _roundf(x: torch.Tensor) -> torch.Tensor:
    """C roundf (half away from zero), as gguf-py's np_roundf computes it; torch.round is half to even."""
    a = x.abs()
    f = a.floor()
    return torch.sign(x) * (f + (2 * (a - f)).floor())


def _qdq_blocks(b: torch.Tensor, kind: str) -> torch.Tensor:
    """b: fp32 [..., QK]. Returns fp32 [..., QK]."""
    if kind == 'q8_0':
        d = b.abs().amax(-1, keepdim=True) / 127
        q = _roundf(b * _inv(d)).to(torch.int8)                  # the int cast drops roundf's -0.0, as the reference's does
    else:
        a = b.abs()
        # CUDA's argmax does not guarantee the first index on ties; weighting by descending position makes it unique
        pos = torch.arange(QK, 0, -1, device=b.device)
        first = ((a == a.amax(-1, keepdim=True)) * pos).argmax(-1, keepdim=True)
        d = b.gather(-1, first) / -8
        q = ((b * _inv(d) + 8.5).trunc().clamp(0, 15) - 8).to(torch.int8)
    return q.to(torch.float32) * d.to(torch.float16).to(torch.float32)


def qdq(x: torch.Tensor, kind: str) -> torch.Tensor:
    """x [..., n * QK] -> the same shape and dtype, each block quantised to `kind` and back."""
    if kind not in KINDS:
        raise ValueError(f'kind {kind!r} is not one of {KINDS}')
    if x.shape[-1] % QK:
        raise ValueError(f'last dim {x.shape[-1]} is not a multiple of {QK}')
    if not torch.isfinite(x).all():
        raise ValueError('non-finite input: a diverged arm is not masked, and the reference is undefined there')
    b = x.to(torch.float32).reshape(*x.shape[:-1], -1, QK)
    return _qdq_blocks(b, kind).reshape(x.shape).to(x.dtype)


def qdq_(x: torch.Tensor, kind: str) -> torch.Tensor:
    """qdq written into x (the replay's cache tensors)."""
    return x.copy_(qdq(x, kind))
