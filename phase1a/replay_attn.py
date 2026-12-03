"""The seam between transformers' Qwen3.5 and the replay.

- `register_attention(fn)`: register `fn` with transformers' AttentionInterface under a fresh name and return that name.
  The function receives the module (it carries `layer_idx`), post-RoPE `query` [B, Hq, Tq, D], the cached post-RoPE `key`
  and `value` [B, Hkv, T, D] (the current token's included), the mask, and `scaling`; it returns ([B, Tq, Hq, D], None).
- `register_attention.reference`: exact causal fp32 attention with that signature (a dense reference, any Tq).
- `capture_pre_rope_keys(model)`: a context manager that records the full-attention layers' keys after QK-Norm and
  before RoPE (a forward hook on `self_attn.k_norm`), as {layer: [B, Hkv, T, D]}.
"""
import contextlib
import itertools

import torch

_names = itertools.count()


def reference_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    """Causal attention in fp32 with the query block placed at the end of the key range."""
    _, hq, tq, _ = query.shape
    t = key.shape[-2]
    rep = hq // key.shape[1]
    k = key.repeat_interleave(rep, dim=1).float()
    v = value.repeat_interleave(rep, dim=1).float()
    sc = torch.matmul(query.float(), k.transpose(-1, -2)) * scaling
    q_pos = torch.arange(t - tq, t, device=query.device)[:, None]
    sc = sc.masked_fill(torch.arange(t, device=query.device)[None, :] > q_pos, float('-inf'))
    out = torch.matmul(torch.softmax(sc, dim=-1), v).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def register_attention(fn):
    from transformers import AttentionInterface
    name = f'dkv_replay_{next(_names)}'
    AttentionInterface.register(name, fn)
    return name


def unregister_attention(name):
    from transformers import AttentionInterface
    AttentionInterface._global_mapping.pop(name, None)


register_attention.reference = reference_attention


@contextlib.contextmanager
def capture_pre_rope_keys(model):
    store, hooks = {}, []
    for layer in model.model.layers:
        attn = getattr(layer, 'self_attn', None)
        if attn is None or not hasattr(attn, 'k_norm'):
            continue

        def hook(mod, args, out, idx=attn.layer_idx):
            store[idx] = out.transpose(1, 2).detach()            # [B, T, Hkv, D] -> [B, Hkv, T, D]

        hooks.append(attn.k_norm.register_forward_hook(hook))
    try:
        yield store
    finally:
        for h in hooks:
            h.remove()
