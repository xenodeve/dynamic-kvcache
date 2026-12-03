"""Plan F's online logs for Pass 1 (E1): while E1 decodes dense, every full-attention layer at every step also runs the
selections with the dense query and logs how they fare against the true attention. `arms.ArmAttention` calls `step` from
its dense branch (`logger=`); nothing here changes E1's output.

Precomputed once per question from the bf16 prefill's exact pre-RoPE keys and values (plan I; eligible pages only ever hold
prefill tokens): boxes at P and at every P of the P diagnostic, the Foveated Summaries at P, and the fp32 post-RoPE page keys
(`bound.rotate_pages`) that bound tightness is taken against. A step stays on the device; `arrays()` moves everything to the
host once. Every recall is one row of a [rows, n_q] matrix with one min and one quantile per step.

`arrays()`, the question's .npz. L = the full-attention layers, ascending; NM = len(m_curve); NP = len(p_diag);
(min, p10) is `pages.mass_recall` over query heads; "Axis 1" is the `sum` selector (E5, E6) with the dense query.
Per step, [steps, L, ...]:
  oracle_recall [2]          Oracle at M, (min, p10)
  axis1_recall [2]           Axis 1 at M
  max_recall [2]             groups maxed (E7's selector) at M
  selfnorm_recall [2]        `bound.self_norm_score` at M (a diagnostic, never a selector)
  pooled_mass [2]            (Oracle, Axis 1) at M: selected eligible mass summed over query heads / eligible mass summed
                             likewise. The Oracle maximises it, so Oracle >= Axis 1 always; min and p10 carry no such order
                             (each head divides by its own eligible mass)
  misses [NM] int32          Axis 1 at each M of m_curve against B = M, this layer's previous selection at that M
  reuse [NM]                 Temporal Page Reuse, likewise
  rho []                     KV-ECC S1 rho_coarse of Axis 1 at M, as `foveated.sparse_attention` returns it, max over heads
  axis1_ids [M] int32        page ids Axis 1 selects at M, ascending, -1 padded when fewer than M are eligible
  oracle_missed_ids [M]      page ids in the Oracle at M and not in Axis 1 at M, ascending, -1 padded
  gran_kv_oracle [2]         equal budget, M·P·n_kv (token, KV head) slots: per-KV-head pages, Oracle (each KV head takes M
                             pages by its own heads' mass). The All-KV-Head Layer Pages entry is oracle_recall
  gran_kv_axis1 [2]          per-KV-head pages, Axis 1 (each KV head takes M pages by `bound.group_score`)
  gran_token [2]             P = 1, Oracle (each KV head takes M·P tokens). The granularity rows reuse the step's page mass
                             and come from pages.oracle directly: pages.granularity takes no precomputed mass
  pdiag_recall [NP, 2]       Axis 1 at P = p_diag[j], M = m_diag[j] (equal M·P). The eligible span differs with P (the
                             sink is the same, the full pages before the recent window are not), so each P's recall divides
                             by its own eligible mass
  pdiag_misses [NP] int32    likewise, against that P's own buffer
  misses, reuse and pdiag_misses are -1 at step 0, which has no buffer; `summary` leaves step 0 out (a plan call).
  A recall is NaN for a query head with no eligible mass (0 / 0); `summary` skips NaN and counts it per array.
Per layer, over the window: bound tightness (`bound.tightness`: bound - max_{i in p} q·k_i, raw q·k units), part 0 rotary,
part 1 unrotated, one value per (step, query head, eligible page):
  tight_hist [L, 2, NB] int64  non-negative gaps; bin i is [tight_edges[i], tight_edges[i + 1]), the last [tight_edges[-1], inf)
  tight_neg [L, 2] int64       gaps < 0, the bound below an exact q·k: should be 0, though fp32 angles near CAP allow a
                               tiny one (bound.py); tight_min tells the two apart
  tight_min [L, 2]             the smallest gap
Meta: layers [L], m_curve [NM], p_diag [NP], m_diag [NP], tight_edges [NB].
"""
import numpy as np
import torch

from phase1a import arms, bound, foveated, pages
from phase1a.constants import M_CURVE, P_DIAG

TIGHT_EDGES = (0.0, *np.logspace(-3, 4, 29).tolist())   # fixed once: 0, then 4 bins a decade from 1e-3 to 1e4 (raw q·k)
_NB = len(TIGHT_EDGES)
_RECALLS = ('oracle_recall', 'axis1_recall', 'max_recall', 'selfnorm_recall', 'gran_kv_oracle', 'gran_kv_axis1',
            'gran_token')
_NO_ID = torch.iinfo(torch.int64).max


def _per_head(mass, sel):
    """pages.mass_recall's per-head recall [n_q], before its (min, p10), so a step takes one quantile over every row."""
    mass = mass.float()
    if sel.dim() == 1:
        got = mass[:, sel].sum(-1)
    else:
        got = mass.gather(-1, sel.repeat_interleave(mass.shape[0] // sel.shape[0], 0)).sum(-1)
    return got / mass.sum(-1)


class Pass1Log:
    """One question's Pass 1 logs: `step` per decode step per full-attention layer, then `arrays` and `summary`."""

    def __init__(self, pre: arms.Prefill, inv, *, t_end, P, sink, w_recent, M, n_kv, scale, m_curve=M_CURVE,
                 p_diag=P_DIAG):
        bad = [p for p in p_diag if M * P % p]
        if bad:
            raise ValueError(f'M·P = {M * P} is not whole pages of P = {bad}')
        self.inv, self.P, self.sink, self.w, self.M, self.n_kv, self.scale = inv, P, sink, w_recent, M, n_kv, scale
        self.m_curve, self.p_diag = tuple(m_curve), tuple(p_diag)
        self.m_diag = tuple(M * P // p for p in self.p_diag)
        self.layers = sorted(pre.k_pre)
        self.li = {ly: i for i, ly in enumerate(self.layers)}
        self.dev = dev = pre.k_pre[self.layers[0]].device
        self.box = {}
        for p in {P, *self.p_diag}:
            ids, tail = pages.layout(t_end, w_recent, p, sink, device=dev)
            if tail > pre.t0:
                raise ValueError(f'P = {p}: an eligible page reaches past the prefill: the window is longer than W_recent')
            tok = pages.page_tokens(ids, p)
            self.box[p] = {ly: bound.boxes(kp[:, tok], ids * p, inv) for ly, kp in pre.k_pre.items()}
            if p == P:
                self.summ = {ly: foveated.summaries(kp, pre.v[ly], ids, inv, P) for ly, kp in pre.k_pre.items()}
                self.k_post = {ly: bound.rotate_pages(kp[:, tok], ids * P, inv) for ly, kp in pre.k_pre.items()}
        S, L, NM, NP = t_end - pre.t0, len(self.layers), len(self.m_curve), len(self.p_diag)

        def buf(*shape, fill=0, dtype=torch.float32):
            return torch.full((S, L, *shape), fill, dtype=dtype, device=dev)

        self.buf = {name: buf(2) for name in _RECALLS + ('pooled_mass',)}
        self.buf |= {'misses': buf(NM, fill=-1, dtype=torch.int32), 'reuse': buf(NM, fill=-1), 'rho': buf(),
                     'axis1_ids': buf(M, fill=-1, dtype=torch.int32), 'oracle_missed_ids': buf(M, fill=-1, dtype=torch.int32),
                     'pdiag_recall': buf(NP, 2), 'pdiag_misses': buf(NP, fill=-1, dtype=torch.int32)}
        self.edges = torch.tensor(TIGHT_EDGES[1:], device=dev)
        self.hist = torch.zeros(L, 2, _NB + 1, dtype=torch.int64, device=dev)   # bin _NB counts the negatives
        self.tmin = torch.full((L, 2), float('inf'), device=dev)
        self.prev = {}                                                         # (layer, 'm' | 'p', M or P) -> page ids
        self.t = dict.fromkeys(self.layers, 0)

    def _miss(self, key, sel):
        prev, self.prev[key] = self.prev.get(key), sel
        return None if prev is None else pages.misses_reuse(sel, prev)

    def step(self, layer, q, k, v, scale, w=None):
        """One decode step of one layer: the dense query q [n_q, D] post-RoPE, the cache k, v [n_kv, T, D], and w, E1's
        softmax weights [n_kv, g, T] when the caller has them (arms' dense branch); else they are computed here."""
        t, li, b = self.t[layer], self.li[layer], self.buf
        T, q = k.shape[1], q.float()
        if w is None:
            _, w = arms._dense(q, k, v, scale)             # E1's own softmax, as the Oracle arm ranks with
        probs = w.reshape(q.shape[0], T)
        ids, tail = pages.layout(T, self.w, self.P, self.sink, device=self.dev)
        n = ids.numel()
        if n == 0:
            raise ValueError(f'no eligible page at T = {T}: Pass 1 needs T >= sink + w_recent + P')
        mass = pages.page_mass(probs, ids, self.P)
        box = self.box[self.P][layer].first(n)          # the eligible pages at T are a prefix of those at t_end
        parts = bound.bound_parts(q, box, self.inv)
        u = parts[0] + parts[1]
        order = torch.sort(bound.page_score(u, self.n_kv, 'sum'), descending=True, stable=True).indices

        def axis1(m):                                    # pages.top_m(sum score, m), from the one sort
            return order[:m].sort().values

        o, a = pages.oracle(mass, self.M), axis1(self.M)
        tok = probs[:, pages.page_tokens(ids, self.P).flatten()]
        rows = [(mass, o), (mass, a),                    # one (mass, selection) per name in _RECALLS, in order
                (mass, pages.top_m(bound.page_score(u, self.n_kv, 'max'), self.M)),
                (mass, pages.top_m(bound.self_norm_score(u, self.scale), self.M)),
                (mass, pages.oracle(mass, self.M, self.n_kv)),
                (mass, pages.top_m(bound.group_score(u, self.n_kv), self.M)),
                (tok, pages.oracle(tok, self.M * self.P, self.n_kv))]
        diag = []
        for p, m in zip(self.p_diag, self.m_diag, strict=True):
            if p == self.P:
                ids_p, sel = ids, axis1(m)
                rows.append((mass, sel))
            else:
                ids_p, _ = pages.layout(T, self.w, p, self.sink, device=self.dev)
                u_p = bound.bound(q, self.box[p][layer].first(ids_p.numel()), self.inv)
                sel = pages.top_m(bound.page_score(u_p, self.n_kv, 'sum'), m)
                rows.append((pages.page_mass(probs, ids_p, p), sel))
            diag.append(ids_p[sel])
        r = torch.stack([_per_head(x, sel) for x, sel in rows])                   # [n_rows, n_q]
        rec = torch.stack([r.amin(-1), torch.quantile(r, 0.1, dim=-1)], -1)        # (min, p10), as pages.mass_recall
        for i, name in enumerate(_RECALLS):
            b[name][t, li] = rec[i]
        b['pdiag_recall'][t, li] = rec[len(_RECALLS):]

        b['pooled_mass'][t, li] = torch.stack([mass[:, o].sum(), mass[:, a].sum()]) / mass.sum()
        oi, ai = ids[o], ids[a]
        b['axis1_ids'][t, li, :ai.numel()] = ai.int()
        missed = torch.where(torch.isin(oi, ai, assume_unique=True), _NO_ID, oi).sort().values
        b['oracle_missed_ids'][t, li, :oi.numel()] = torch.where(missed == _NO_ID, -1, missed).int()
        for j, m in enumerate(self.m_curve):
            mr = self._miss((layer, 'm', m), ids[axis1(m)])
            if mr is not None:
                b['misses'][t, li, j], b['reuse'][t, li, j] = mr
        for j, (p, sel_ids) in enumerate(zip(self.p_diag, diag, strict=True)):
            mr = self._miss((layer, 'p', p), sel_ids)
            if mr is not None:
                b['pdiag_misses'][t, li, j] = mr[0]

        exact = pages.exact_index(T, ids, a, tail, self.P, self.sink)
        ks, vs = (x[:, :n] for x in self.summ[layer])
        _, rho = foveated.sparse_attention(q, k, v, exact, ks, vs, foveated.cold_mask(ids, a), scale, self.P)
        b['rho'][t, li] = rho.amax()

        for j, x in enumerate(bound.tightness(q, self.k_post[layer][:, :n], box, self.inv, parts)):
            x = x.flatten()
            idx = torch.where(x < 0, _NB, torch.bucketize(x, self.edges, right=True))
            self.hist[li, j].index_add_(0, idx, torch.ones_like(idx))
            self.tmin[li, j] = torch.minimum(self.tmin[li, j], x.min())
        self.t[layer] = t + 1

    def arrays(self) -> dict:
        """Numpy arrays for the question's .npz (names in the module docstring); the steps every layer has logged."""
        s = min(self.t.values())
        out = {name: x[:s].cpu().numpy() for name, x in self.buf.items()}
        hist = self.hist.cpu().numpy()
        out |= {'tight_hist': hist[..., :_NB], 'tight_neg': hist[..., _NB], 'tight_min': self.tmin.cpu().numpy(),
                'layers': np.array(self.layers), 'm_curve': np.array(self.m_curve), 'p_diag': np.array(self.p_diag),
                'm_diag': np.array(self.m_diag), 'tight_edges': np.array(TIGHT_EDGES)}
        return out

    def summary(self) -> dict:
        """Per-question means over steps and layers (step 0 left out of misses and reuse) and the negative tightness count.
        A query head with no eligible mass has recall 0 / 0 = NaN: means skip NaN (np.nanmean), and nan_<array> counts the
        NaN entries of each float array."""
        a = self.arrays()

        def mean(x):
            return float(np.nanmean(x))

        out = {}
        for name in _RECALLS:
            out[f'{name}_min'], out[f'{name}_p10'] = mean(a[name][..., 0]), mean(a[name][..., 1])
        out['pooled_oracle'], out['pooled_axis1'] = mean(a['pooled_mass'][..., 0]), mean(a['pooled_mass'][..., 1])
        for j, m in enumerate(self.m_curve):
            out[f'misses_m{m}'] = mean(a['misses'][1:, :, j])
            out[f'reuse_m{m}'] = mean(a['reuse'][1:, :, j])
        for j, p in enumerate(self.p_diag):
            out[f'pdiag_p{p}_min'] = mean(a['pdiag_recall'][:, :, j, 0])
            out[f'pdiag_p{p}_p10'] = mean(a['pdiag_recall'][:, :, j, 1])
            out[f'pdiag_p{p}_misses'] = mean(a['pdiag_misses'][1:, :, j])
        out['rho'] = mean(a['rho'])
        out['tight_neg'] = int(a['tight_neg'].sum())
        out |= {f'nan_{name}': int(np.isnan(a[name]).sum()) for name, x in self.buf.items() if x.is_floating_point()}
        return out
