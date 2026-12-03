"""Axis 1 as run (plan D): per query head, an exact upper bound U[h, p] on the raw q·k (no 1/√d) over page p.

The RFC's Hybrid RoPE-Invariant Bound with exact rotation slack (master-plan.md, item 1 of the selection list). With
δ_i = pos_i − pos_mid, q·R(pos_i)k_i = q_mid·R(δ_i)k_i where q_mid = R(−pos_mid)q, and per rotary pair
‖(R(δ)−I)k_pair‖ ≤ 2 sin(|δθ|/2)‖k_pair‖; and by Cauchy-Schwarz a pair's term is at most ‖q_pair‖·r_{p,j} at any angle.
Per rotary pair j, with box_j = Σ_{d∈pair j} max(q_mid_d·K_min_d, q_mid_d·K_max_d) and α_j = max|δ|·θ_j, the Hybrid bound is
    U = Σ_j min(box_j + 2 sin(min(α_j, π)/2)·‖q_mid_pair_j‖·r_{p,j},  ‖q_mid_pair_j‖·r_{p,j})  +  Σ_{d unrotated} box_d.
Pairs follow rope.py's rotate_half layout (dim j with dim j + half). Boxes come from exact pre-RoPE keys (plan I).
Exact in real arithmetic. The angles fl(pos·θ) are fp32, as in the model, so near CAP a slack-tight q·k can exceed U by
up to ~4e-4·‖q‖·‖k‖ (derived; 1.4e-4 seen) on a pair the slack leaves unsaturated (tests/cpu/test_bound.py, REL).
"""
import math
from typing import NamedTuple

import torch

from phase1a import rope


class Boxes(NamedTuple):
    kmin: torch.Tensor      # [n_kv, n_pages, D]   pre-RoPE per-dim box
    kmax: torch.Tensor      # [n_kv, n_pages, D]
    r: torch.Tensor         # [n_kv, n_pages, half] max radial norm per rotary pair
    pos_mid: torch.Tensor   # [n_pages]            start + P // 2
    slack: torch.Tensor     # [half]               2 sin(min(α_j, π) / 2)


def _pair_norm(x: torch.Tensor, half: int) -> torch.Tensor:
    return torch.sqrt(x[..., :half] ** 2 + x[..., half:2 * half] ** 2)


def boxes(k_pre: torch.Tensor, starts: torch.Tensor, inv: torch.Tensor) -> Boxes:
    """Once per page: k_pre [n_kv, n_pages, P, D] exact pre-RoPE keys, starts [n_pages] absolute page starts."""
    page, half = k_pre.shape[2], inv.numel()
    alpha = (page // 2) * inv.to(k_pre.device, torch.float32)        # max|δ| = P // 2 with pos_mid = start + P // 2
    slack = 2 * torch.sin(alpha.clamp(max=math.pi) / 2)
    return Boxes(k_pre.amin(2), k_pre.amax(2), _pair_norm(k_pre, half).amax(2), starts + page // 2, slack.to(k_pre.dtype))


def rotate_pages(k_pre: torch.Tensor, starts: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """Post-RoPE keys [n_kv, n_pages, P, D] at their absolute positions; once per question, for `tightness`."""
    n_kv, n_pages, page, d = k_pre.shape
    pos = (starts[:, None] + torch.arange(page, device=starts.device)).reshape(-1)
    return rope.rotate(k_pre.reshape(n_kv, n_pages * page, d), pos, inv).reshape(k_pre.shape)


def _mid(q: torch.Tensor, box: Boxes, inv: torch.Tensor) -> torch.Tensor:
    """q [n_q, D] post-RoPE at its position, into each page's mid frame: [n_kv, g, n_pages, D]."""
    n_kv, n_pages, d = box.kmin.shape
    q = q.to(box.kmin.dtype)                       # rotate casts cos / sin to x.dtype: un-rotate a bf16 q in fp32
    q_mid = rope.rotate(q[:, None].expand(-1, n_pages, -1), -box.pos_mid, inv)
    return q_mid.view(n_kv, q.shape[0] // n_kv, n_pages, d)            # query head h reads KV head h // g


def bound_parts(q: torch.Tensor, box: Boxes, inv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(rotary, unrotated) parts of U, each [n_q, n_pages]; the rotary part is the per-pair Hybrid min."""
    half = inv.numel()
    q_mid = _mid(q, box, inv)
    lo, hi = box.kmin[:, None], box.kmax[:, None]
    per_dim = torch.maximum(q_mid * lo, q_mid * hi)
    radial = _pair_norm(q_mid, half) * box.r[:, None]                  # [n_kv, g, n_pages, half]
    box_slack = per_dim[..., :half] + per_dim[..., half:2 * half] + box.slack * radial
    rot = torch.minimum(box_slack, radial).sum(-1)
    unrot = per_dim[..., 2 * half:].sum(-1)
    return rot.flatten(0, 1), unrot.flatten(0, 1)


def bound(q: torch.Tensor, box: Boxes, inv: torch.Tensor) -> torch.Tensor:
    """U [n_q, n_pages]."""
    rot, unrot = bound_parts(q, box, inv)
    return rot + unrot


def tightness(q: torch.Tensor, k_post: torch.Tensor, box: Boxes, inv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Plan F: (bound part) − max_{i∈p} (that part of q·k_i), rotary and unrotated, each [n_q, n_pages].
    k_post [n_kv, n_pages, P, D] are the keys the scores are taken against (bf16 prefill keys, plan I)."""
    r = 2 * inv.numel()
    n_kv = k_post.shape[0]
    qg = q.to(k_post.dtype).view(n_kv, q.shape[0] // n_kv, -1)
    true_rot = torch.einsum('kgd,knpd->kgnp', qg[..., :r], k_post[..., :r]).amax(-1).flatten(0, 1)
    true_unrot = torch.einsum('kgd,knpd->kgnp', qg[..., r:], k_post[..., r:]).amax(-1).flatten(0, 1)
    u_rot, u_unrot = bound_parts(q, box, inv)
    return u_rot - true_rot, u_unrot - true_unrot


def group_score(u: torch.Tensor, n_kv: int) -> torch.Tensor:
    """[n_kv, n_pages]: max over each GQA group's query heads."""
    return u.view(n_kv, u.shape[0] // n_kv, -1).amax(1)


def page_score(u: torch.Tensor, n_kv: int, agg: str) -> torch.Tensor:
    """[n_pages]: groups summed (E5, E6) or maxed (E7)."""
    g = group_score(u, n_kv)
    if agg == 'sum':
        return g.sum(0)
    if agg == 'max':
        return g.amax(0)
    raise ValueError(agg)


def self_norm_score(u: torch.Tensor, scale: float) -> torch.Tensor:
    """Plan F diagnostic, never a selector: logsumexp_h(U_h·scale − logsumexp_p'(U_h,p'·scale)), scale = 1/√d. [n_pages]."""
    s = u * scale
    return torch.logsumexp(s - torch.logsumexp(s, -1, keepdim=True), 0)
