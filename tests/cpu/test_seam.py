"""The seam the replay hooks into: a registered attention function sees post-RoPE q / k and the whole cached K/V in a
single-token decode; a forward hook on `k_norm` sees the exact pre-RoPE keys."""
import torch

from phase1a import rope
from phase1a.replay_attn import capture_pre_rope_keys, register_attention
from phase1a.tiny import tiny_model


def _ids(n, seed=0):
    return torch.randint(0, 512, (1, n), generator=torch.Generator().manual_seed(seed))


def test_registered_attention_reproduces_eager_in_prefill_and_cached_decode():
    seen = []

    def passthrough(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
        seen.append((module.layer_idx, query.shape[-2], key.shape[-2]))
        return register_attention.reference(module, query, key, value, attention_mask, scaling=scaling)

    name = register_attention(passthrough)
    ref, m = tiny_model(seed=1), tiny_model(seed=1, attn=name)
    ids = _ids(70)
    with torch.no_grad():
        want = ref(ids).logits[0, -1]
        out = m(ids[:, :69], use_cache=True)
        got = m(ids[:, 69:], past_key_values=out.past_key_values, use_cache=True).logits[0, -1]
    assert torch.allclose(got, want, atol=1e-4)
    full = [layer for layer, q, k in seen if q == 1]
    assert sorted(full) == [3, 7]                                  # the two full-attention layers, once each in the decode
    assert all(k == 70 for _, q, k in seen if q == 1)              # the decode sees all 70 cached positions, its own included


def test_k_norm_hook_gives_the_exact_pre_rope_keys():
    m = tiny_model(seed=2)
    ids = _ids(40, seed=1)
    with torch.no_grad(), capture_pre_rope_keys(m) as pre:
        out = m(ids, use_cache=True)
    inv = rope.inv_freq(m.config)
    for layer in (3, 7):
        k_pre = pre[layer]                                         # [B, H_kv, T, D]
        cached = out.past_key_values.layers[layer].keys
        assert k_pre.shape == cached.shape
        assert torch.allclose(rope.rotate(k_pre, torch.arange(40), inv), cached, atol=1e-5)
