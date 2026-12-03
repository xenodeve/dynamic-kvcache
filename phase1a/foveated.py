"""Cold pages: plan D's Foveated Summary under the Strict Partition Invariant, and F's KV-ECC S1 rho_coarse.

Summary rows and `cold_mask` run over the eligible pages `ids` (phase1a/pages.py); a selection is columns of that axis.
"""
import math

import torch

from phase1a import rope
from phase1a.constants import P
from phase1a.pages import page_tokens


def summaries(k_pre: torch.Tensor, v: torch.Tensor, page_ids: torch.Tensor, inv_freq: torch.Tensor,
              P: int = P) -> tuple[torch.Tensor, torch.Tensor]:
    """k_pre (post-QK-Norm, pre-RoPE) and v [n_kv, T, D] -> fp32 (K_mean, V_mean) [n_kv, n_pages, D]. K_mean is the mean of
    each page's pre-RoPE keys rotated to pos_mid = start + P // 2 (RFC :147); both means are taken in fp32."""
    tok = page_tokens(page_ids, P)
    k_mean = k_pre[:, tok].float().mean(2)
    v_mean = v[:, tok].float().mean(2)
    return rope.rotate(k_mean, (page_ids * P + P // 2).to(k_mean.device), inv_freq), v_mean


def cold_mask(ids: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    """bool [n_eligible]: cold = eligible \\ selected. The only pages whose summary may count."""
    mask = torch.ones(ids.numel(), dtype=torch.bool, device=ids.device)
    mask[sel] = False
    return mask


def sparse_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, exact: torch.Tensor, ks: torch.Tensor,
                     vs: torch.Tensor, cold: torch.Tensor, scale: float, P: int, *, ids: torch.Tensor | None = None,
                     check: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """One query step, all query heads, GQA (query head h reads KV head h // (n_q // n_kv), as repeat_kv).

    q [n_q, D] post-RoPE; k, v [n_kv, T, D] the cache (post-RoPE keys); exact int64 [n_exact] positions (exact_index);
    ks, vs [n_kv, n_eligible, D] summaries; cold bool [n_eligible] (cold_mask). Exact tokens weigh exp(q.k * scale), each
    cold page exp(q.K_mean * scale + ln P) with value V_mean; one softmax over both, in fp32. Every summary row is scored
    and the non-cold rows are masked (logit -inf, V_mean 0), so a selected page's summary never counts, NaN included, and
    nothing syncs with the host. check=True (tests, development runs; it syncs) needs ids and raises unless every position
    in [0, T) counts exactly once: exact, or inside one cold page. Returns (output [n_q, D], rho_coarse
    = Z_coarse / (Z_exact + Z_coarse) [n_q])."""
    if check:
        _check_partition(k.shape[1], exact, cold, ids, P)
    n_q, d = q.shape
    n_kv = k.shape[0]
    qg = q.float().reshape(n_kv, n_q // n_kv, d)
    ke, ve = k.index_select(1, exact).float(), v.index_select(1, exact).float()
    lc = (torch.einsum('grd,gpd->grp', qg, ks.float()) * scale + math.log(P)).masked_fill(~cold, float('-inf'))
    vc = vs.float().masked_fill(~cold[:, None], 0.0)
    w = torch.softmax(torch.cat([torch.einsum('grd,gtd->grt', qg, ke) * scale, lc], -1), -1)
    we, wc = w[..., :ke.shape[1]], w[..., ke.shape[1]:]
    out = torch.einsum('grt,gtd->grd', we, ve) + torch.einsum('grp,gpd->grd', wc, vc)
    return out.reshape(n_q, d), wc.sum(-1).reshape(n_q)


def _check_partition(T: int, exact: torch.Tensor, cold: torch.Tensor, ids: torch.Tensor | None, P: int) -> None:
    """Strict Partition Invariant: each eligible page is exactly one of {selected (all P tokens exact), cold}, the sink and
    the tail are exact, and no position is exact twice."""
    if ids is None:
        raise ValueError('check=True needs ids')
    cover = torch.zeros(T, dtype=torch.long, device=exact.device)
    cover.index_add_(0, exact, torch.ones_like(exact))
    cold_tok = page_tokens(ids[cold], P).flatten()
    cover.index_add_(0, cold_tok, torch.ones_like(cold_tok))
    if not bool((cover == 1).all()):
        raise ValueError('Strict Partition Invariant: a position in [0, T) is not counted exactly once (exact or cold)')
