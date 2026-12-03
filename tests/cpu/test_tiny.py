"""The tiny Qwen3.5 model the CPU tests build on has Qwen3.5-4B's layout and runs a cached decode."""
import torch

from phase1a.tiny import tiny_config, tiny_model


def test_tiny_layout_matches_the_4b_pattern():
    cfg = tiny_config()
    assert cfg.layer_types.count('full_attention') == 2 and cfg.layer_types[3::4] == ['full_attention'] * 2
    assert cfg.num_attention_heads // cfg.num_key_value_heads == 4          # 16 / 4 on the 4B
    assert cfg.rope_parameters['partial_rotary_factor'] == 0.25


def test_tiny_is_deterministic_and_decodes_with_a_cache():
    a, b = tiny_model(seed=3), tiny_model(seed=3)
    ids = torch.randint(0, 512, (1, 40), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        full = a(ids).logits
        assert torch.equal(full, b(ids).logits)
        out = a(ids[:, :39], use_cache=True)
        step = a(ids[:, 39:], past_key_values=out.past_key_values, use_cache=True).logits
    assert torch.isfinite(full).all()
    assert torch.allclose(step[0, -1], full[0, -1], atol=1e-4)
