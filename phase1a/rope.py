"""RoPE as transformers' Qwen3.5 applies it to text: the first `2 * len(inv_freq)` dims rotate, pair (j, j + half) at
angle `pos * inv_freq[j]` (rotate_half layout); the rest pass through. With text-only input every mrope position is equal,
so the interleaved mrope reduces to this."""
import torch


def inv_freq(cfg) -> torch.Tensor:
    """float32 [rotary_dim // 2], as Qwen3_5TextRotaryEmbedding.compute_default_rope_parameters."""
    p = cfg.rope_parameters
    assert p['rope_type'] == 'default', p['rope_type']   # no attention_scaling: Qwen3.5-4B is default RoPE
    dim = int(cfg.head_dim * p.get('partial_rotary_factor', 1.0))
    return 1.0 / (p['rope_theta'] ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))


def angles(pos: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """[..., n_pos, rotary_dim // 2] angles in fp32."""
    return pos.to(torch.float32)[..., None] * inv.to(pos.device)


def rotate(x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """Rotate x [..., n_pos, head_dim] by its positions pos [n_pos]. Negative positions un-rotate, but only up to rounding
    (fp32 ~1e-7, bf16 ~1 ulp): exact pre-RoPE keys must be captured before RoPE, never recovered by un-rotating."""
    half = inv.numel()
    a = angles(pos, inv)
    cos, sin = torch.cos(a).to(x.dtype), torch.sin(a).to(x.dtype)
    x1, x2, rest = x[..., :half], x[..., half:2 * half], x[..., 2 * half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest), dim=-1)
