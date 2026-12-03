"""Axis 1 as run (plan D): per query head, an exact upper bound U[h, p] on the raw q·k (no 1/√d) over page p.

The RFC's Hybrid RoPE-Invariant Bound with exact rotation slack (master-plan.md, item 1 of the selection list). With
δ_i = pos_i − pos_mid, q·R(pos_i)k_i = q_mid·R(δ_i)k_i where q_mid = R(−pos_mid)q, and per rotary pair
‖(R(δ)−I)k_pair‖ ≤ 2 sin(|δθ|/2)‖k_pair‖; and by Cauchy-Schwarz a pair's term is at most ‖q_pair‖·r_{p,j} at any angle.
Per rotary pair j, with box_j = Σ_{d∈pair j} max(q_mid_d·K_min_d, q_mid_d·K_max_d) and α_j = max|δ|·θ_j, the Hybrid bound is
    U = Σ_j min(box_j + 2 sin(min(α_j, π)/2)·‖q_mid_pair_j‖·r_{p,j},  ‖q_mid_pair_j‖·r_{p,j})  +  Σ_{d unrotated} box_d.
Pairs follow rope.py's rotate_half layout (dim j with dim j + half). Boxes come from exact pre-RoPE keys (plan I).
Exact in real arithmetic. The angles fl(pos·θ) are fp32, as in the model, so a slack-tight q·k can exceed U by up to
~1.4e-4·‖q‖·‖k‖ at P = 64 near CAP (2.7e-4 at 32, 5.5e-4 at 16; derived and swept in tests/cpu/test_bound.py, `rel`).
Everything here runs in fp32 whatever the input dtype: rope.rotate casts cos / sin to x.dtype.
"""
import math
from typing import NamedTuple

import torch

from phase1a import rope


class Boxes(NamedTuple):
    rot_min: torch.Tensor   # [n_kv, n_pages, 2·half]  pre-RoPE box over the rotary dims
    rot_max: torch.Tensor   # [n_kv, n_pages, 2·half]
    unrot: torch.Tensor     # [n_kv, n_pages, 2·(D − 2·half)]  (K_max, K_min) over the unrotated dims
    r: torch.Tensor         # [n_kv, n_pages, half]    max radial norm per rotary pair
    pos_mid: torch.Tensor   # [n_pages]                start + P // 2
    cos: torch.Tensor       # [n_pages, half]          cos / sin of −pos_mid·θ, to bring q into each page's mid frame
    sin: torch.Tensor
    slack: torch.Tensor     # [half]                   2 sin(min(α_j, π) / 2)

    def first(self, n: int) -> 'Boxes':
        """Pages [0, n): the eligible set grows over the window. Per-pair fields stay as they are."""
        return Boxes(self.rot_min[:, :n], self.rot_max[:, :n], self.unrot[:, :n], self.r[:, :n], self.pos_mid[:n],
                     self.cos[:n], self.sin[:n], self.slack)


def _pair_norm(x: torch.Tensor, half: int) -> torch.Tensor:
    return torch.sqrt(x[..., :half] ** 2 + x[..., half:2 * half] ** 2)


def boxes(k_pre: torch.Tensor, starts: torch.Tensor, inv: torch.Tensor) -> Boxes:
    """Once per page: k_pre [n_kv, n_pages, P, D] exact pre-RoPE keys, starts [n_pages] absolute page starts."""
    k_pre = k_pre.float()
    page, half = k_pre.shape[2], inv.numel()
    rd = 2 * half
    alpha = (page // 2) * inv.to(k_pre.device, torch.float32)        # max|δ| = P // 2 with pos_mid = start + P // 2
    kmin, kmax = k_pre.amin(2), k_pre.amax(2)
    pos_mid = starts + page // 2
    a = rope.angles(-pos_mid, inv)                                     # as rope.rotate(q, -pos_mid, inv) would
    slack = 2 * torch.sin(alpha.clamp(max=math.pi) / 2)
    return Boxes(kmin[..., :rd], kmax[..., :rd], torch.cat((kmax[..., rd:], kmin[..., rd:]), -1),
                 _pair_norm(k_pre, half).amax(2), pos_mid, torch.cos(a), torch.sin(a), slack)


def rotate_pages(k_pre: torch.Tensor, starts: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """fp32 post-RoPE keys [n_kv, n_pages, P, D] at their absolute positions; once per question, for `tightness`."""
    n_kv, n_pages, page, d = k_pre.shape
    pos = (starts[:, None] + torch.arange(page, device=starts.device)).reshape(-1)
    return rope.rotate(k_pre.float().reshape(n_kv, n_pages * page, d), pos, inv).reshape(k_pre.shape)


def bound_parts(q: torch.Tensor, box: Boxes, inv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(rotary, unrotated) parts of U, each [n_q, n_pages]; the rotary part is the per-pair Hybrid min.
    q [n_q, D] post-RoPE at its position. Query head h reads KV head h // g. Only the rotary dims enter each page's mid
    frame; the unrotated part is q⁺·K_max + q⁻·K_min, one einsum."""
    half = inv.numel()
    n_kv = box.r.shape[0]
    qg = q.float().view(n_kv, q.shape[0] // n_kv, -1)                  # [n_kv, g, D]
    x1, x2 = qg[..., None, :half], qg[..., None, half:2 * half]       # [n_kv, g, 1, half]
    m1, m2 = x1 * box.cos - x2 * box.sin, x2 * box.cos + x1 * box.sin   # q_mid's pairs, [n_kv, g, n_pages, half]
    lo, hi = box.rot_min[:, None], box.rot_max[:, None]
    box_pair = (torch.maximum(m1 * lo[..., :half], m1 * hi[..., :half])
                + torch.maximum(m2 * lo[..., half:], m2 * hi[..., half:]))
    radial = _pair_norm(qg, half)[..., None, :] * box.r[:, None]       # a pair's norm is rotation-invariant
    rot = torch.minimum(box_pair + box.slack * radial, radial).sum(-1)
    qu = qg[..., 2 * half:]
    unrot = torch.einsum('kgd,knd->kgn', torch.cat((qu.clamp(min=0), qu.clamp(max=0)), -1), box.unrot)
    return rot.flatten(0, 1), unrot.flatten(0, 1)


def bound(q: torch.Tensor, box: Boxes, inv: torch.Tensor) -> torch.Tensor:
    """U [n_q, n_pages]."""
    rot, unrot = bound_parts(q, box, inv)
    return rot + unrot


def tightness(q: torch.Tensor, k_post: torch.Tensor, box: Boxes, inv: torch.Tensor,
              parts: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Plan F: (bound part) − max_{i∈p} (that part of q·k_i), rotary and unrotated, each [n_q, n_pages], in fp32.
    k_post [n_kv, n_pages, P, D] is rotate_pages(k_pre): fp32 RoPE of the exact bf16 prefill keys (plan I), not the cache's
    bf16 post-RoPE keys, whose bf16 rotation can sit above U by a few 1e-3·‖q‖·‖k‖. `parts` reuses a bound_parts result."""
    r = 2 * inv.numel()
    n_kv = k_post.shape[0]
    k_post = k_post.float()
    qg = q.float().view(n_kv, q.shape[0] // n_kv, -1)
    true_rot = torch.einsum('kgd,knpd->kgnp', qg[..., :r], k_post[..., :r]).amax(-1).flatten(0, 1)
    true_unrot = torch.einsum('kgd,knpd->kgnp', qg[..., r:], k_post[..., r:]).amax(-1).flatten(0, 1)
    u_rot, u_unrot = bound_parts(q, box, inv) if parts is None else parts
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
