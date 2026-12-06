"""llama.cpp `q8_0` / `q4_0` KV, quantised then dequantised (plan D): blocks of QK values along the last dim, one fp16
scale per block, arithmetic in fp32. Reference: gguf-py 0.19.0's Q8_0 / Q4_0 `quantize_blocks` / `dequantize_blocks`;
tests/cpu/test_quant.py pins the match bit for bit. Pure torch, so it runs on any device; gguf is a dev dependency only."""
import torch

KINDS = ('q8_0', 'q4_0')
QK = 32   # the block size of both kinds; a format constant, pinned against gguf.GGML_QUANT_SIZES in the tests
G2 = 64   # q2g64's group size (#101): not a llama.cpp kind, so not in KINDS; the replay's KV arms cannot take it
# KIVI-style formats (#103, #105): (K bits per channel, V bits per token), each half in groups of 64 with an fp16 scale and min
KIVI = {'kivi2': (2, 2), 'k4v2': (4, 2), 'k2v4': (2, 4), 'k3v3': (3, 3), 'k3v4': (3, 4), 'k4v3': (4, 3)}
KIVI_BITS = (2, 3, 4)   # the code widths the KIVI-style halves take


def _asym_bits(b):
    """Resident bits per value of a b-bit asymmetric code in groups of G2 with an fp16 scale and min."""
    return (G2 * b + 16 + 16) / G2


# resident bits per value, from each format's layout: QK values + one fp16 scale; q2g64: 64 2-bit codes + fp16 scale and min;
# the KIVI formats (#103, #105): K and V each in groups of 64 (K per channel along tokens, V per token), the mean of the two
BITS = {'q8_0': (QK * 8 + 16) / QK, 'q4_0': (QK * 4 + 16) / QK, 'q2g64': _asym_bits(2),
        **{f: (_asym_bits(kb) + _asym_bits(vb)) / 2 for f, (kb, vb) in KIVI.items()}}
# #113: A17's V-only Hadamard shadow (k3v3h) and A18's clipped-K shadow (k3v3c) keep k3v3's layout, so its bits; A20's
# residual is 5 bits per value with no scale of its own (it is derived from the shadow's step)
BITS.update(k3v3h=BITS['k3v3'], k3v3c=BITS['k3v3'])
# #132: KVarN 2/2 and 3/3 as registered (App. D: two FP8 scales and one FP16 zero-point per 128 values, 2 + 32 / 128);
# the release's fp16 layout is phase1a.kvarn.meta_bits
BITS.update(kvarn22=2.25, kvarn33=3.25)
RES_BITS = 5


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


def q2g64(x: torch.Tensor) -> torch.Tensor:
    """#101's 2.5-bit shadow: x [..., n * 64] -> the same shape and dtype; asymmetric 2-bit per group of 64 along the last dim.
    m = fp16(group min), s = fp16((group max - m) / 3) with m the fp16 value, q = clamp(floor((x - m) / s + 0.5), 0, 3) and
    q = 0 where s == 0, x_hat = m + q·s; arithmetic in fp32 from the fp16 m and s. Separate from qdq: q8_0 / q4_0 untouched."""
    return kivi_v(x, 2)


def kivi_v(x: torch.Tensor, bits: int) -> torch.Tensor:
    """#105: V per token, asymmetric `bits`-bit in groups of 64 along the last dim (head_dim); q2g64 is bits = 2."""
    _check_bits(bits)
    if x.shape[-1] % G2:
        raise ValueError(f'last dim {x.shape[-1]} is not a multiple of {G2}')
    _finite(x)
    b = x.to(torch.float32).reshape(*x.shape[:-1], -1, G2)
    return _asym(b, bits).reshape(x.shape).to(x.dtype)


def _check_bits(bits):
    if bits not in KIVI_BITS:
        raise ValueError(f'bits {bits} is not one of {list(KIVI_BITS)}')


def _finite(x):
    if not torch.isfinite(x).all():
        raise ValueError('non-finite input: a diverged arm is not masked')


def _asym(b: torch.Tensor, bits: int) -> torch.Tensor:
    """fp32 groups along the last dim of b, b-bit asymmetric, L = 2^bits - 1: m = fp16(min), s = fp16((max - m) / L) with
    m the fp16 value, q = clamp(floor((x - m) / s + 0.5), 0, L), q = 0 where s == 0, x_hat = m + q·s in fp32."""
    return _asym_step(b, bits)[0]


def _asym_step(b, bits, lo=None, hi=None):
    """_asym's (x_hat, s [..., 1]); lo / hi replace the group's min / max (#113 A18's clip: values beyond them clamp)."""
    L = 2 ** bits - 1
    lo = b.amin(-1, keepdim=True) if lo is None else lo
    hi = b.amax(-1, keepdim=True) if hi is None else hi
    m = lo.to(torch.float16).to(torch.float32)
    s = ((hi - m) / L).to(torch.float16).to(torch.float32)
    if not (torch.isfinite(m).all() and torch.isfinite(s).all()):
        raise ValueError('a group min or step overflows fp16')
    q = torch.where(s == 0, 0.0, ((b - m) / torch.where(s == 0, 1.0, s) + 0.5).floor().clamp(0, L))   # a true division
    return m + q * s, s


def kivi_k(k: torch.Tensor, bits: int, group: int = G2) -> torch.Tensor:
    """#103: K [..., T, D] per channel, asymmetric `bits`-bit (KIVI_BITS) in groups of `group` tokens on the absolute grid
    [g·group, (g+1)·group): with group = P one group is one page, one fp16 scale and min per (page, channel). When T is not
    a multiple, the last group is the remaining rows, its scale and min over those rows only. Level math as q2g64's."""
    _check_bits(bits)
    _finite(k)
    x = k.to(torch.float32)
    T, full = x.shape[-2], x.shape[-2] // group * group
    parts = []
    if full:
        g = x[..., :full, :].reshape(*x.shape[:-2], full // group, group, x.shape[-1]).transpose(-1, -2)
        parts.append(_asym(g, bits).transpose(-1, -2).reshape(*x.shape[:-2], full, x.shape[-1]))
    if T > full:
        parts.append(_asym(x[..., full:, :].transpose(-1, -2), bits).transpose(-1, -2))
    return torch.cat(parts, -2).to(k.dtype)


def _k_groups(k, group, fn):
    """fn(fp32 [..., n, D, rows]) -> a tuple of [..., n, D, rows] tensors, applied per channel to the token groups of k [..., T,
    D] on the absolute grid [g·group, (g+1)·group) (the last group the remaining rows); each result back as [..., T, D]."""
    x = k.to(torch.float32)
    T, full = x.shape[-2], x.shape[-2] // group * group
    parts = []
    if full:
        g = x[..., :full, :].reshape(*x.shape[:-2], full // group, group, x.shape[-1]).transpose(-1, -2)
        parts.append(tuple(y.expand_as(g).transpose(-1, -2).reshape(*x.shape[:-2], full, x.shape[-1]) for y in fn(g)))
    if T > full:
        g = x[..., full:, :].transpose(-1, -2)
        parts.append(tuple(y.expand_as(g).transpose(-1, -2) for y in fn(g)))
    return tuple(torch.cat(ys, -2) for ys in zip(*parts, strict=True))


def kivi_k_steps(k: torch.Tensor, bits: int, group: int = G2) -> tuple[torch.Tensor, torch.Tensor]:
    """#113 A20: (kivi_k's fp32 shadow, its step s per element, one per (group, channel))."""
    _check_bits(bits)
    _finite(k)
    return _k_groups(k, group, lambda g: _asym_step(g, bits))


def kivi_k_clip(k: torch.Tensor, bits: int, group: int = G2, sigmas: float = 2.5) -> torch.Tensor:
    """#113 A18: kivi_k with each (group, channel)'s range clipped to [max(min, mu - sigmas·sd), min(max, mu + sigmas·sd)],
    mu and sd the group's mean and population standard deviation; values beyond clamp to the end levels."""
    _check_bits(bits)
    _finite(k)

    def clip(g):
        mu, sd = g.mean(-1, keepdim=True), g.std(-1, unbiased=False, keepdim=True)
        lo = torch.maximum(g.amin(-1, keepdim=True), mu - sigmas * sd)
        hi = torch.minimum(g.amax(-1, keepdim=True), mu + sigmas * sd)
        return (_asym_step(g, bits, lo, hi)[0],)
    return _k_groups(k, group, clip)[0].to(k.dtype)


def kivi_v_steps(v: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """#113: (kivi_v's fp32 shadow of v [..., D] per token in groups of 64 along D, its step s per element)."""
    _check_bits(bits)
    if v.shape[-1] % G2:
        raise ValueError(f'last dim {v.shape[-1]} is not a multiple of {G2}')
    _finite(v)
    b = v.to(torch.float32).reshape(*v.shape[:-1], -1, G2)
    xh, s = _asym_step(b, bits)
    return xh.reshape(v.shape), s.expand_as(b).reshape(v.shape)


def kivi_v_token_scale(v: torch.Tensor, bits: int) -> torch.Tensor:
    """#113 A15: a token's V scale [..., T] from v [..., T, D]: the root mean square of its V3 group steps (head_dim 256
    holds 4 groups of 64 per token; RMS so the scale tracks the token's expected error norm)."""
    s = kivi_v_steps(v, bits)[1].reshape(*v.shape[:-1], -1, G2)[..., 0]
    return s.pow(2).mean(-1).sqrt()


def hadamard(d: int, device=None) -> torch.Tensor:
    """#113 A17: the orthonormal Sylvester Hadamard matrix d x d (d a power of 2), fp32, entries +-1/sqrt(d)."""
    if d < 1 or d & (d - 1):
        raise ValueError(f'd {d} is not a power of 2')
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / d ** 0.5


def kivi_v_rot(v: torch.Tensor, bits: int) -> torch.Tensor:
    """#113 A17: V's shadow through the V-only Hadamard: dequant(Q_bits(v·H)) · H^T, H = hadamard(head_dim); Q is kivi_v on
    64 consecutive values in row-major order, as the plain V shadow (per token along D at head_dim 256)."""
    h = hadamard(v.shape[-1], device=v.device)
    vh = v.to(torch.float32) @ h
    return (kivi_v(vh.reshape(-1, G2), bits).reshape(v.shape) @ h.T).to(v.dtype)


def residual_refine(x: torch.Tensor, x_hat: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """#113 A20: the refined value x_hat + dequant(r), r = x - x_hat coded at RES_BITS bits, symmetric midrise over
    [-s/2, s/2] with step s / 2^RES_BITS (s the shadow's own step, so no scale is stored): q = clamp(floor((r + s/2) /
    step), 0, 2^RES_BITS - 1), r_hat = -s/2 + (q + 1/2)·step; |r - r_hat| <= step / 2 = s / 64 while |r| <= s / 2. A
    zero step (a constant group) refines nothing. fp32."""
    n = 2 ** RES_BITS
    x, x_hat, s = (t.to(torch.float32) for t in (x, x_hat, s))
    step = s / n
    q = ((x - x_hat + s / 2) / torch.where(step == 0, 1.0, step)).floor().clamp(0, n - 1)
    return x_hat + torch.where(step == 0, 0.0, -s / 2 + (q + 0.5) * step)


def kivi(k: torch.Tensor, v: torch.Tensor, b_k: int, b_v: int, group: int = G2) -> tuple[torch.Tensor, torch.Tensor]:
    """#105's general KIVI-style shadow: K b_k-bit per channel in `group`-token groups (kivi_k; group = P is one page),
    V b_v-bit per token in groups of 64 along head_dim (kivi_v)."""
    return kivi_k(k, b_k, group), kivi_v(v, b_v)


def kivi2(k: torch.Tensor, v: torch.Tensor, group: int = G2) -> tuple[torch.Tensor, torch.Tensor]:
    """#103's 2.5-bit KIVI-style shadow: K 2-bit per channel, V 2-bit per token, exactly q2g64."""
    return kivi(k, v, *KIVI['kivi2'], group)


def k4v2(k: torch.Tensor, v: torch.Tensor, group: int = G2) -> tuple[torch.Tensor, torch.Tensor]:
    """#103's 3.5-bit shadow: K 4-bit per channel, V as kivi2's."""
    return kivi(k, v, *KIVI['k4v2'], group)
