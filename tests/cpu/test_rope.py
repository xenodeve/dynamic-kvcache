"""phase1a/rope.py rotates exactly as transformers' Qwen3.5 does for text (all mrope positions equal)."""
import torch

from phase1a import rope
from phase1a.tiny import tiny_config


def test_rotate_matches_transformers_for_text_positions():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    cfg = tiny_config()
    emb = M.Qwen3_5TextRotaryEmbedding(cfg)
    pos = torch.arange(0, 300).unsqueeze(0)
    x = torch.randn(1, 3, 300, cfg.head_dim, generator=torch.Generator().manual_seed(0))
    cos, sin = emb(x, pos)
    want, _ = M.apply_rotary_pos_emb(x, x, cos, sin)
    inv = rope.inv_freq(cfg)
    got = rope.rotate(x, pos[0], inv)
    assert torch.allclose(got, want, atol=1e-5)


def test_unrotate_inverts_rotate_and_leaves_the_unrotated_dims():
    cfg = tiny_config()
    inv = rope.inv_freq(cfg)
    x = torch.randn(2, 50, cfg.head_dim, generator=torch.Generator().manual_seed(1))
    pos = torch.arange(1000, 1050)
    r = rope.rotate(x, pos, inv)
    assert torch.allclose(rope.rotate(r, -pos, inv), x, atol=1e-5)
    assert torch.equal(r[..., 2 * inv.numel():], x[..., 2 * inv.numel():])
