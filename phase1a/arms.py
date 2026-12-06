"""Plan E's arms as one attention function behind the seam (phase1a/replay_attn.py).

A question is replayed as: one dense prefill over [0, t0) (SDPA, `logits_to_keep=1`), which also records the full-attention
layers' exact pre-RoPE keys; then, per arm, a copy of that cache decodes the window one teacher-forced token at a time.
In a decode step each full-attention layer calls `ArmAttention`, which attends as the arm says:

- dense (E1, E2, E3): softmax over every cached token;
- oracle (E4) / axis1 (E5-E7): the sink, the top-M eligible pages and the exact tail, plus each cold eligible page through
  its Foveated Summary (phase1a/pages.py, foveated.py, bound.py);
- q8_0 / q4_0 KV (E2, E3, E6, E7): the prefix is quantised once at the window start and each new token's K and V as it is
  appended, into an fp32 shadow the arm attends over (no bf16 re-rounding of the dequantised values); the model's own
  cache and the recurrent state stay as computed (plan section I).

Boxes and summaries come from the bf16 prefill's exact pre-RoPE keys and values, for every arm (plan section I): eligible
pages only ever hold prefill tokens, because the window (512) is no longer than W_recent.
"""
import copy
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from phase1a import bound, foveated, pages, rope
from phase1a.constants import SINK, W_RECENT
from phase1a.constants import M as M_PLAN
from phase1a.constants import P as P_PLAN
from phase1a.quant import qdq
from phase1a.replay_attn import capture_pre_rope_keys, register_attention, unregister_attention


@dataclass(frozen=True)
class Arm:
    name: str
    select: str            # 'dense' | 'oracle' | 'axis1'
    agg: str | None        # 'sum' | 'max' for axis1
    kv: str                # 'bf16' | 'q8_0' | 'q4_0'


ARMS = {a.name: a for a in (
    Arm('E1', 'dense', None, 'bf16'), Arm('E2', 'dense', None, 'q8_0'), Arm('E3', 'dense', None, 'q4_0'),
    Arm('E4', 'oracle', None, 'bf16'), Arm('E5', 'axis1', 'sum', 'bf16'), Arm('E6', 'axis1', 'sum', 'q8_0'),
    Arm('E7', 'axis1', 'max', 'q8_0'))}


@dataclass
class Prefill:
    cache: object                 # transformers cache after [0, t0)
    k_pre: dict                   # {layer: [n_kv, t0, D] fp32}: exact keys after QK-Norm, before RoPE
    v: dict                       # {layer: [n_kv, t0, D] fp32}: the bf16 prefill's values
    t0: int
    logits: torch.Tensor | None = None   # #108: the last position's logits [vocab] fp32, both paths (prefill_check)


@dataclass
class Result:
    logits: torch.Tensor                                  # [steps, vocab] fp32
    selected: dict = field(default_factory=dict)          # {layer: [steps][M] page ids}
    misses: dict = field(default_factory=dict)            # {layer: [steps] misses, B = M; None at the first step}
    rho: dict = field(default_factory=dict)               # {layer: [steps] S1 rho_coarse, max over query heads}
    kv: dict = field(default_factory=dict)                # {layer: (k, v)} the fp32 KV attended at the last step


def _sdpa(query, key, value, scaling):
    """Causal attention for a whole-sequence prefill (the only use: SDPA's is_causal is top-left aligned, so a chunk on a
    non-empty cache would be wrong and is refused)."""
    if query.shape[-2] != key.shape[-2]:
        raise ValueError('a chunked prefill is not supported by this path: query and key lengths differ')
    rep = query.shape[1] // key.shape[1]
    return F.scaled_dot_product_attention(query, key.repeat_interleave(rep, 1), value.repeat_interleave(rep, 1),
                                          is_causal=True, scale=scaling)


# #108: a prefill longer than PREFILL_CHUNK_ABOVE tokens runs in chunks. The threshold sits above every row replayed before
# #108 (the largest t0 so far is 45,359, #105), so their one-shot path is unchanged, and below every long row (t0 >= the
# 72,000-token prompt, the window being in the generation). PREFILL_CHUNK bounds the chunk's attention transient in the
# worst case, SDPA falling back to its math kernel for the boolean mask: scores N_Q_HEADS x chunk x T, bf16, at T 131,072:
# 16 x 2,048 x 131,072 x 2 B = 8 GiB, and as much again for the softmax, next to the ~41 GiB the replay holds at 131K
# (#108's A100 estimate); 4,096 would double that to 32 GiB. The efficient kernel needs a 2 B x chunk x T mask bias at most
# (0.5 GiB). The long smoke prints the measured peak.
PREFILL_CHUNK_ABOVE = 49_152
PREFILL_CHUNK = 2_048


def _sdpa_chunk(query, key, value, scaling):
    """Causal attention for a chunk on a cache: query i (absolute position T - Tq + i) attends keys [0, T - Tq + i], an
    explicit bottom-right mask (SDPA's is_causal is top-left aligned)."""
    tq, t = query.shape[-2], key.shape[-2]
    mask = torch.ones(tq, t, dtype=torch.bool, device=query.device).tril(t - tq)
    rep = query.shape[1] // key.shape[1]
    return F.scaled_dot_product_attention(query, key.repeat_interleave(rep, 1), value.repeat_interleave(rep, 1),
                                          attn_mask=mask, scale=scaling)


def _prefill_chunked(model, tokens, t0):
    """prefill over [0, t0) in PREFILL_CHUNK pieces on one cache (the Gated DeltaNet conv and recurrent states carried by
    it): the pre-RoPE keys written per chunk into one tensor per layer, logits for each chunk's last position only (the
    last chunk's kept)."""
    name = register_attention(lambda m, q, k, v, mask, scaling=None, **kw: (_sdpa_chunk(q, k, v, scaling).transpose(1, 2),
                                                                            None))
    old = model.config._attn_implementation
    model.config._attn_implementation = name
    cache, k_pre, logits = None, {}, None
    try:
        with torch.no_grad():
            for s in range(0, t0, PREFILL_CHUNK):
                e = min(s + PREFILL_CHUNK, t0)
                with capture_pre_rope_keys(model) as pre:
                    out = model(tokens[None, s:e], past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache, logits = out.past_key_values, out.logits[0, -1].float()
                del out
                for layer, kp in pre.items():
                    if layer not in k_pre:
                        k_pre[layer] = torch.empty(kp.shape[1], t0, kp.shape[3], dtype=torch.float32, device=kp.device)
                    k_pre[layer][:, s:e] = kp[0].float()
    finally:
        model.config._attn_implementation = old
        unregister_attention(name)
    v = {layer: cache.layers[layer].values[0].float() for layer in k_pre}
    return Prefill(cache, k_pre, v, t0, logits)


def _dense(q, k, v, scaling):
    """One query step over every cached token, fp32. q [n_q, D], k / v [n_kv, T, D] -> [n_q, D]."""
    n_q, d = q.shape
    n_kv = k.shape[0]
    qg = q.float().view(n_kv, n_q // n_kv, d)
    w = torch.softmax(torch.einsum('grd,gtd->grt', qg, k.float()) * scaling, -1)
    return torch.einsum('grt,gtd->grd', w, v.float()).reshape(n_q, d), w


class ArmAttention:
    """The attention function for one arm over one window; holds the per-question precompute and the step logs."""

    def __init__(self, arm, pre: Prefill, inv, *, t_end, P, sink, w_recent, M, check=True, keep_kv=False, logger=None):
        self.arm, self.inv, self.P, self.sink, self.w, self.M, self.check = arm, inv, P, sink, w_recent, M, check
        self.keep_kv, self.logger = keep_kv, logger
        self.res = Result(logits=torch.empty(0))
        self.prev, self.box, self.summ, self.shadow = {}, {}, {}, {}
        dev = next(iter(pre.k_pre.values())).device if pre.k_pre else None
        ids, _ = pages.layout(t_end, w_recent, P, sink, device=dev)
        if len(ids) and (int(ids[-1]) + 1) * P > pre.t0:
            raise ValueError('an eligible page reaches past the prefill: the window is longer than W_recent')
        self.ids_all = ids
        if arm.select != 'dense':
            tok = pages.page_tokens(ids, P)
            for layer, kp in pre.k_pre.items():
                if arm.select == 'axis1':
                    self.box[layer] = bound.boxes(kp[:, tok], ids * P, inv)
                self.summ[layer] = foveated.summaries(kp, pre.v[layer], ids, inv, P)
        if arm.kv != 'bf16':
            for layer in pre.k_pre:
                k, v = pre.cache.layers[layer].keys[0], pre.cache.layers[layer].values[0]
                n_kv, t0, d = k.shape
                sk = torch.empty(n_kv, t_end, d, dtype=torch.float32, device=k.device)
                sv = torch.empty_like(sk)
                sk[:, :t0], sv[:, :t0] = qdq(k.float(), arm.kv), qdq(v.float(), arm.kv)
                self.shadow[layer] = [sk, sv, t0]

    def _kv(self, layer, key, value):
        if self.arm.kv == 'bf16':
            return key[0], value[0]
        sk, sv, n = self.shadow[layer]
        t = key.shape[-2]
        sk[:, n:t] = qdq(key[0, :, n:t].float(), self.arm.kv)
        sv[:, n:t] = qdq(value[0, :, n:t].float(), self.arm.kv)
        self.shadow[layer][2] = t
        return sk[:, :t], sv[:, :t]

    def __call__(self, module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
        if query.shape[-2] != 1:
            return _sdpa(query, key, value, scaling).transpose(1, 2).contiguous(), None
        layer = module.layer_idx
        q = query[0, :, 0]
        k, v = self._kv(layer, key, value)
        if self.keep_kv:
            self.res.kv[layer] = (k, v)
        if self.arm.select == 'dense':
            out, w = _dense(q, k, v, scaling)
            if self.logger:
                self.logger.step(layer, q, k, v, scaling, w=w)
        else:
            out = self._sparse(layer, q, k, v, scaling)
        return out.to(query.dtype)[None, None], None

    def _sparse(self, layer, q, k, v, scaling):
        T = k.shape[1]
        ids, tail = pages.layout(T, self.w, self.P, self.sink, device=k.device)
        n = len(ids)
        if self.arm.select == 'oracle':
            _, w = _dense(q, k, v, scaling)
            mass = pages.page_mass(w.reshape(q.shape[0], T), ids, self.P)
            sel = pages.oracle(mass, self.M)
        else:
            u = bound.bound(q.float(), self.box[layer].first(n), self.inv)
            sel = pages.top_m(bound.page_score(u, k.shape[0], self.arm.agg), self.M)
        ks, vs = (s[:, :n] for s in self.summ[layer])
        exact = pages.exact_index(T, ids, sel, tail, self.P, self.sink)
        cold = foveated.cold_mask(ids, sel)
        out, rho = foveated.sparse_attention(q, k, v, exact, ks, vs, cold, scaling, self.P, ids=ids, check=self.check)
        chosen = ids[sel]
        prev = self.prev.get(layer)
        self.res.misses.setdefault(layer, []).append(None if prev is None else pages.misses_reuse(chosen, prev)[0])
        self.prev[layer] = chosen
        self.res.selected.setdefault(layer, []).append(chosen)
        self.res.rho.setdefault(layer, []).append(rho.amax())
        return out


def prefill(model, tokens, t0) -> Prefill:
    """Dense prefill over tokens[:t0] with the exact pre-RoPE keys recorded; logits for the last position only. Above
    PREFILL_CHUNK_ABOVE tokens it runs in chunks (#108, _prefill_chunked); at or below, in one forward, as before #108."""
    if t0 > PREFILL_CHUNK_ABOVE:
        return _prefill_chunked(model, tokens, t0)
    name = register_attention(lambda m, q, k, v, mask, scaling=None, **kw: (_sdpa(q, k, v, scaling).transpose(1, 2), None))
    old = model.config._attn_implementation
    model.config._attn_implementation = name
    try:
        with torch.no_grad(), capture_pre_rope_keys(model) as pre:
            out = model(tokens[None, :t0], use_cache=True, logits_to_keep=1)
    finally:
        model.config._attn_implementation = old
        unregister_attention(name)
    cache = out.past_key_values
    k_pre = {layer: kp[0].float() for layer, kp in pre.items()}
    v = {layer: cache.layers[layer].values[0].float() for layer in k_pre}
    return Prefill(cache, k_pre, v, t0, out.logits[0, -1].float())


def decode(model, pre: Prefill, tokens, steps, arm, *, P=P_PLAN, sink=SINK, w_recent=W_RECENT, M=M_PLAN, check=True,
           keep_kv=False, logger=None, attention=ArmAttention) -> Result:
    """Teacher-forced decode on a copy of the prefill cache: step i feeds the input at position t0 + i, so the window is
    input positions [t0, t0 + steps) (plan D: t0 = window_start); logits[i] is the prediction after position t0 + i.
    `attention` is the class constructed for the arm (#99: the ablation's subclass); the default is E1-E7's."""
    inv = rope.inv_freq(model.config)
    att = attention(arm, pre, inv, t_end=pre.t0 + steps, P=P, sink=sink, w_recent=w_recent, M=M, check=check,
                    keep_kv=keep_kv, logger=logger)
    name = register_attention(att)
    old = model.config._attn_implementation
    model.config._attn_implementation = name
    cache = copy.deepcopy(pre.cache)
    out = []
    try:
        with torch.no_grad():
            for i in range(steps):
                o = model(tokens[None, pre.t0 + i:pre.t0 + i + 1], past_key_values=cache, use_cache=True)
                out.append(o.logits[0, -1].float())
    finally:
        model.config._attn_implementation = old
        unregister_attention(name)
        del cache
    res = att.res
    res.logits = torch.stack(out)
    res.selected = {ly: [s.tolist() for s in v] for ly, v in res.selected.items()}       # to the host once, at the end
    res.misses = {ly: [None if m is None else int(m) for m in v] for ly, v in res.misses.items()}
    res.rho = {ly: [float(r) for r in v] for ly, v in res.rho.items()}
    return res


def free_decode(model, pre: Prefill, tail, arm, *, max_new, eos, P=P_PLAN, sink=SINK, w_recent=W_RECENT, M=M_PLAN, check=True,
                attention=ArmAttention):
    """#137: free-running greedy decode on a copy of the prefill cache. The prompt's last len(tail) tokens are fed one at a
    time through the arm (teacher-forced: positions t0 .. t0 + len(tail) - 1), so the arm makes the first answer token;
    then each token is the argmax of the last logits and is fed back, until an id in `eos` (kept) or max_new tokens.
    Every K / V the steps write, and the DeltaNet state, come from the arm's own hidden states, as in `decode`. Returns
    (generated ids, 'eos' | 'max_new', Result with the logits of every step)."""
    k = len(tail)
    if k < 1 or max_new < 1:
        raise ValueError('free_decode: a prompt tail and max_new of at least one token each')
    if k + max_new > w_recent:
        raise ValueError(f'free_decode: the tail {k} + max_new {max_new} is longer than W_recent {w_recent}: every token '
                         'the run attends past the prefill must sit in the bf16 tail')
    inv = rope.inv_freq(model.config)
    att = attention(arm, pre, inv, t_end=pre.t0 + k + max_new, P=P, sink=sink, w_recent=w_recent, M=M, check=check)
    name = register_attention(att)
    old = model.config._attn_implementation
    model.config._attn_implementation = name
    cache = copy.deepcopy(pre.cache)
    eos, out, gen, stop = {int(e) for e in eos}, [], [], None
    try:
        with torch.no_grad():
            x = tail[0:1]
            for i in range(k + max_new - 1):
                o = model(x[None], past_key_values=cache, use_cache=True)
                out.append(o.logits[0, -1].float())
                if i + 1 < k:
                    x = tail[i + 1:i + 2]
                    continue
                t = int(out[-1].argmax())
                gen.append(t)
                if t in eos:
                    stop = 'eos'
                    break
                if len(gen) == max_new:
                    stop = 'max_new'
                    break
                x = torch.tensor([t], dtype=tail.dtype, device=tail.device)
    finally:
        model.config._attn_implementation = old
        unregister_attention(name)
        del cache
    res = att.res
    res.logits = torch.stack(out)
    res.selected = {ly: [s.tolist() for s in v] for ly, v in res.selected.items()}
    res.misses = {ly: [None if m is None else int(m) for m in v] for ly, v in res.misses.items()}
    res.rho = {ly: [float(r) for r in v] for ly, v in res.rho.items()}
    return gen, stop, res


def replay(model, tokens, t0, steps, arm, **kw) -> Result:
    return decode(model, prefill(model, tokens, t0), tokens, steps, arm, **kw)
