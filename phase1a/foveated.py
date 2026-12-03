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


def sparse_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, exact_mask: torch.Tensor, ks: torch.Tensor,
                     vs: torch.Tensor, cold_mask: torch.Tensor, scale: float, P: int,
                     *, ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """One query step, all query heads, GQA (query head h reads KV head h // (n_q // n_kv), as repeat_kv).

    q [n_q, D] post-RoPE; k, v [n_kv, T, D] the cache (post-RoPE keys); exact_mask bool [T]; ks, vs [n_kv, n_eligible, D]
    summaries; cold_mask bool [n_eligible]. Exact tokens weigh exp(q.k * scale), each cold page exp(q.K_mean * scale + ln P)
    with value V_mean; one softmax over both, in fp32. Only the cold rows of ks, vs are read, so a selected page's summary
    never counts. With ids, raises if a cold page has an exact token. Returns (output [n_q, D], rho_coarse
    = Z_coarse / (Z_exact + Z_coarse) [n_q])."""
    if ids is not None and exact_mask[page_tokens(ids[cold_mask], P)].any():
        raise ValueError('Strict Partition Invariant: a cold page has an exact token')
    n_q, d = q.shape
    n_kv = k.shape[0]
    qg = q.float().reshape(n_kv, n_q // n_kv, d)
    ke, ve = k[:, exact_mask].float(), v[:, exact_mask].float()
    kc, vc = ks[:, cold_mask].float(), vs[:, cold_mask].float()
    logits = torch.cat([torch.einsum('grd,gtd->grt', qg, ke) * scale,
                        torch.einsum('grd,gpd->grp', qg, kc) * scale + math.log(P)], -1)
    w = torch.softmax(logits, -1)
    we, wc = w[..., :ke.shape[1]], w[..., ke.shape[1]:]
    out = torch.einsum('grt,gtd->grd', we, ve) + torch.einsum('grp,gpd->grd', wc, vc)
    return out.reshape(n_q, d), wc.sum(-1).reshape(n_q)
