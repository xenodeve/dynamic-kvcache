"""Pages and selection: plan D (always exact, page, the Oracle) and F (Mass Recall, misses, Temporal Page Reuse, granularity).

A page axis runs over the eligible pages `ids` (ascending, from `layout`); a selection is a set of columns of that axis
(column j is page `ids[j]`), so selections from different steps compare directly: the first eligible page never moves.
Page ids enter only where token positions do (`exact_mask`, `page_mass`); log `ids[sel]` for page ids.
Query head h reads KV head h // (n_q // n_kv), as transformers' repeat_kv.
"""
import torch

from phase1a.constants import N_KV_HEADS, SINK, W_RECENT, M, P


def layout(T: int, w_recent: int = W_RECENT, P: int = P, sink: int = SINK) -> tuple[torch.Tensor, int]:
    """The cache holds positions [0, T). Page p is [pP, (p+1)P); the sink is the first sink // P pages. Eligible: the full
    pages after the sink with (p+1)P <= T - w_recent. Exact: [0, sink) and [tail_start, T), the recent window plus the
    partial page before it (plan I). Returns (eligible page ids, ascending, int64; tail_start)."""
    if sink % P or T < sink:
        raise ValueError(f'sink {sink} is not whole pages of {P}, or T {T} < sink')
    first = sink // P
    end = max(first, (T - w_recent) // P)
    return torch.arange(first, end), end * P


def exact_mask(T: int, ids: torch.Tensor, sel: torch.Tensor, tail_start: int, P: int = P, sink: int = SINK) -> torch.Tensor:
    """bool [T]: the sink, the selected pages (columns `sel` of `ids`) and [tail_start, T)."""
    mask = torch.zeros(T, dtype=torch.bool, device=ids.device)
    mask[:sink] = True
    mask[tail_start:] = True
    mask[page_tokens(ids[sel], P).flatten()] = True
    return mask


def page_mass(probs: torch.Tensor, ids: torch.Tensor, P: int = P) -> torch.Tensor:
    """[..., T] attention probabilities -> [..., n_eligible] mass per eligible page."""
    return probs[..., page_tokens(ids, P)].sum(-1)


def top_m(scores: torch.Tensor, m: int) -> torch.Tensor:
    """The m highest-scoring columns of [..., n], ties to the lower column, returned ascending; all n if m >= n."""
    order = torch.sort(scores, dim=-1, descending=True, stable=True).indices
    return order[..., :m].sort(dim=-1).values


def oracle(mass: torch.Tensor, m: int, n_kv: int | None = None) -> torch.Tensor:
    """Top m columns by true attention mass [n_q, n] summed over the query heads: [m] (All-KV-Head Layer Pages), or with
    n_kv, summed over each KV head's query heads: [n_kv, m] (per-KV-head pages)."""
    if n_kv is None:
        return top_m(mass.sum(0), m)
    return top_m(mass.reshape(n_kv, -1, mass.shape[-1]).sum(1), m)


def mass_recall(mass: torch.Tensor, sel: torch.Tensor) -> tuple[float, float]:
    """Per query head, selected eligible mass / total eligible mass, for mass [n_q, n] and sel [k] (shared by every head)
    or [n_kv, k] (per KV head). Returns (min, p10) over heads; p10 is torch.quantile's linear interpolation."""
    mass = mass.float()
    if sel.dim() == 1:
        got = mass[:, sel].sum(-1)
    else:
        got = mass.gather(-1, sel.repeat_interleave(mass.shape[0] // sel.shape[0], 0)).sum(-1)
    r = got / mass.sum(-1)
    return r.min().item(), torch.quantile(r, 0.1).item()


def misses(sel: torch.Tensor, prev: torch.Tensor) -> int:
    """|sel \\ prev|: pages selected now that the buffer B = M (the previous step's selection) does not hold. The caller
    decides the first step, which has no previous selection."""
    return int((~torch.isin(sel, prev)).sum())


def reuse(sel: torch.Tensor, prev: torch.Tensor) -> float:
    """Temporal Page Reuse |sel & prev| / |sel|; |sel| = M whenever at least M pages are eligible."""
    return torch.isin(sel, prev).sum().item() / sel.numel()


def granularity(probs: torch.Tensor, ids: torch.Tensor, m: int = M, P: int = P, n_kv: int = N_KV_HEADS) -> dict:
    """F's equal-budget diagnostic (Oracle only): Mass Recall (min, p10) for m layer pages, m pages per KV head, and m*P
    tokens per KV head (P = 1), from one step's attention probabilities [n_q, T]."""
    pm = page_mass(probs, ids, P)
    tok = probs[..., page_tokens(ids, P).flatten()]
    return {'layer': mass_recall(pm, oracle(pm, m)), 'kv_head': mass_recall(pm, oracle(pm, m, n_kv)),
            'token': mass_recall(tok, oracle(tok, m * P, n_kv))}


def page_tokens(ids: torch.Tensor, P: int) -> torch.Tensor:
    """[n, P] token positions of pages ids."""
    return ids[:, None] * P + torch.arange(P, device=ids.device)
