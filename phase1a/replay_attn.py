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

GQA = 'dkv_gqa'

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


def gqa_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    """Generation's attention (#76). A decode step (one query) attends per KV group without copying K / V out to every query
    head: SDPA runs on the grouped query view [B, Hkv, Hq / Hkv, D], so scores are B x Hq x T and K / V are never
    copied x (Hq / Hkv). transformers' SDPA path copies them (`repeat_kv`) whenever a
    padding mask is present, which left-padded batches always pass: at batch 8 and T 25K that copy alone is 1.53 GiB per
    tensor. The prefill (the prompt) keeps transformers' SDPA. The mask is the boolean SDPA mask (True = attend) or None."""
    if query.shape[-2] != 1:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    import torch.nn.functional as F
    b, hq, _, d = query.shape
    hkv, t = key.shape[1], key.shape[2]
    q = query.view(b, hkv, hq // hkv, d)                      # the group's query heads as its "queries": no K / V copy
    m = None if attention_mask is None else attention_mask[..., -1:, -t:].reshape(b, 1, 1, t)
    out = F.scaled_dot_product_attention(q, key, value, attn_mask=m, scale=scaling)   # SDPA's own precision
    return out.reshape(b, hq, 1, d).transpose(1, 2).contiguous(), None


def _register_gqa():
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import sdpa_mask
    AttentionInterface.register(GQA, lambda *a, **k: gqa_attention(*a, **k))   # looked up at call time, so tests can spy
    AttentionMaskInterface.register(GQA, sdpa_mask)


@contextlib.contextmanager
def gqa_attention_used(model):
    """Run `model` with the GQA decode attention, then restore its implementation."""
    _register_gqa()
    old = model.config._attn_implementation
    model.config._attn_implementation = GQA
    try:
        yield model
    finally:
        model.config._attn_implementation = old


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
