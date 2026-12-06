# SPDX-License-Identifier: Apache-2.0
#
# Portions of this file are ported from huawei-csl/KVarN (https://github.com/huawei-csl/KVarN, commit
# 7586257f1c632e63187bfacbbe21ccb51540f7b3):
#   vllm/model_executor/layers/quantization/kvarn/sinkhorn.py  (the log-domain variance normalisation)
#   vllm/v1/attention/ops/kvarn_store.py                        (the tile orientation, per-row asymmetric RTN, the scale
#                                                                absorption and the fp16 metadata)
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the
# License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.
#
# Changes from the original: a batched fp32 replay quantiser over whole [n_kv, T, D] K / V tensors (no packing, no Triton,
# no vLLM); any bit width (the release validates 4-bit K / 2-bit V); dequantisation; and StrataFlux's nested refinement
# (arXiv 2611.08363 §3.2.2), which is not part of KVarN.
"""#132: KVarN (arXiv 2606.03458) for the Phase -1A replay, plus StrataFlux's nested +4/+4 refinement.

Per KV head, along the token axis in groups of G_KVARN = 128 tokens:
1. Rotate: x · H, H the orthonormal Hadamard of head_dim (quant.hadamard), as the release's external GEMM.
2. Tile: K as [D, group] (rows = channels, KIVI's per-channel axis), V as [group, D] (rows = tokens).
3. Balance each tile (variance_normalize, the release's log-domain Sinkhorn, 16 iterations, best-imbalance state).
4. Per-row asymmetric RTN at `bits`: step s = (max - min) / (2^bits - 1), zero = the row minimum, q = round((b - zero) / s).
5. Store as the release does: the row's Sinkhorn scale absorbed into s and zero (scale_abs, zp_abs), the other axis' scale
   (s_other), all three at fp16 (meta_fp16).
6. Nested refinement (StrataFlux §3.2.2): each code's interval [q - 1/2, q + 1/2]·s is split into 2^REFINE_BITS = 16 equal
   sub-intervals; r is the one b falls in, and the refined value is its middle, within s / 32 of b.
The codes are chosen against the fp32 scales, as the release quantises before it rounds its metadata to fp16."""
from dataclasses import dataclass

import torch

from phase1a.quant import hadamard

G_KVARN = 128                  # tokens per group (the release's and the paper's G = 128)
SINKHORN_ITERS = 16            # the release's default (the paper's timing used 8)
REFINE_BITS = 4                # StrataFlux's +4: 16 sub-intervals of each code's interval
_CLIP_STD_MIN, _CLIP_STD_MAX = 1e-3, 1e3
_LOG_S_MIN, _LOG_S_MAX = -0.3, 10.0


def _imbalance(t):
    sc, sr = t.std(dim=-2), t.std(dim=-1)
    return sc.amax(-1) / sc.amin(-1).clamp_min(1e-8) + sr.amax(-1) / sr.amin(-1).clamp_min(1e-8)


def variance_normalize(tiles, iterations=SINKHORN_ITERS):
    """The release's log-domain Sinkhorn over tiles [N, R, C], fp32: alternate column and row std normalisation, log scales
    clipped to [-0.3, 10], the lowest-imbalance state kept per tile. Returns (balanced, s_col [N, 1, C], s_row [N, R, 1])
    with balanced = tiles / s_col / s_row. Per tile it equals the release's single-tile variance_normalize (tested)."""
    m = tiles.float()
    n, r, c = m.shape
    log_c = torch.zeros(n, 1, c, device=m.device)
    log_r = torch.zeros(n, r, 1, device=m.device)
    cur = m.clone()
    best = _imbalance(cur)
    sc, sr = log_c.exp(), log_r.exp()
    for _ in range(iterations):
        log_c = (log_c + cur.std(dim=1, keepdim=True).clamp(_CLIP_STD_MIN, _CLIP_STD_MAX).log()).clip(_LOG_S_MIN, _LOG_S_MAX)
        cur = m / log_c.exp() / log_r.exp()
        log_r = (log_r + cur.std(dim=2, keepdim=True).clamp(_CLIP_STD_MIN, _CLIP_STD_MAX).log()).clip(_LOG_S_MIN, _LOG_S_MAX)
        cur = m / log_c.exp() / log_r.exp()
        imb = _imbalance(cur)
        better = (imb <= best).view(n, 1, 1)
        sc, sr = torch.where(better, log_c.exp(), sc), torch.where(better, log_r.exp(), sr)
        best = torch.where(better.view(n), imb, best)
    return m / sc / sr, sc, sr


@dataclass
class Code:
    kind: str                  # 'k': tiles [D, group]; 'v': tiles [group, D]
    shape: tuple               # the input [n_kv, T, D]
    balanced: torch.Tensor     # [N, R, C] the balanced tiles (fp32, kept for tests and the error bound)
    q: torch.Tensor            # [N, R, C] int64 codes in [0, 2^bits - 1]
    r: torch.Tensor            # [N, R, C] int64 refinement codes in [0, 2^REFINE_BITS - 1]
    scale: torch.Tensor        # [N, R, 1] the RTN step in the balanced domain (fp32)
    zp: torch.Tensor           # [N, R, 1] the RTN zero (the row minimum, fp32)
    scale_abs: torch.Tensor    # [N, R, 1] stored: the row's Sinkhorn scale x the step
    zp_abs: torch.Tensor       # [N, R, 1] stored: the row's Sinkhorn scale x the zero
    s_other: torch.Tensor      # [N, 1, C] stored: the other axis' Sinkhorn scale


def _tiles(x, kind, group):
    n_kv, t, d = x.shape
    if t % group:
        raise ValueError(f'{t} tokens is not a whole number of {group}-token groups (the FP16 regions are the caller\'s)')
    x = x.reshape(n_kv * t // group, group, d)
    return x.transpose(1, 2) if kind == 'k' else x


def _untiles(tiles, kind, shape):
    return (tiles.transpose(1, 2) if kind == 'k' else tiles).reshape(shape)


def encode(x, bits, kind, *, group=G_KVARN, iterations=SINKHORN_ITERS, meta_fp16=True):
    """KVarN codes of x [n_kv, T, D] (post-RoPE K or V; T a multiple of `group`) at `bits`, with the nested refinement."""
    if kind not in ('k', 'v'):
        raise ValueError(f'kind {kind!r} is not k or v')
    x = x.float()
    h = hadamard(x.shape[-1], device=x.device)
    b, s_col, s_row = variance_normalize(_tiles(x @ h, kind, group), iterations)
    qmax = 2 ** bits - 1
    lo, hi = b.amin(-1, keepdim=True), b.amax(-1, keepdim=True)
    scale = ((hi - lo) / qmax).clamp_min(1e-10)
    q = ((b - lo) / scale).round().clamp(0, qmax)
    sub = scale / 2 ** REFINE_BITS
    r = ((b - (lo + (q - 0.5) * scale)) / sub).floor().clamp(0, 2 ** REFINE_BITS - 1)
    meta = (lambda t: t.half().float()) if meta_fp16 else (lambda t: t)
    return Code(kind, tuple(x.shape), b, q.long(), r.long(), scale, lo, meta(s_row * scale), meta(s_row * lo), meta(s_col))


def base_balanced(c):
    """The resident code's value in the balanced domain (fp32 scales): zero + q·s."""
    return c.zp + c.q * c.scale


def refined_balanced(c):
    """The nested-refined value in the balanced domain: the middle of sub-interval r of code q's interval."""
    return c.zp + (c.q - 0.5 + (c.r + 0.5) / 2 ** REFINE_BITS) * c.scale


def element_step(c):
    """Each element's RTN interval in the rotated domain, [n_kv, T, D], from the stored metadata."""
    return _untiles((c.scale_abs * c.s_other).expand_as(c.balanced), c.kind, c.shape)


def decode(c, refined=False):
    """x_hat [n_kv, T, D] from the stored metadata: (q·scale_abs + zp_abs)·s_other, or with the refinement
    ((q - 1/2 + (r + 1/2) / 16)·scale_abs + zp_abs)·s_other, rotated back by H^T."""
    q = c.q - 0.5 + (c.r + 0.5) / 2 ** REFINE_BITS if refined else c.q
    rot = _untiles((q * c.scale_abs + c.zp_abs) * c.s_other, c.kind, c.shape)
    return rot @ hadamard(c.shape[-1], device=rot.device).T


def meta_bits(kind, head_dim, group=G_KVARN):
    """The release's metadata bits per value: three fp16 vectors a tile, K two [D] (scale, zero) and one [group], V two
    [group] and one [D]. At head_dim 256: K 0.3125, V 0.25 (the paper's App. D states 0.25 for both, FP8 scales)."""
    rows, other = (head_dim, group) if kind == 'k' else (group, head_dim)
    return (2 * rows + other) * 16 / (head_dim * group)


def decode_span(x, bits, kind, *, start=0, group=G_KVARN, steps=False):
    """#132: (base, refined) [n_kv, T, D] fp32 for a prefix x [n_kv, T, D]: tokens before `start` (the arm's bf16 sink) are
    x's own; from `start` on, whole `group`-token tiles on a grid from `start`, and the last partial group's tokens from the
    overlapping tile of the last `group` tokens (a span shorter than a group is one tile). Each Code is dropped once read, so
    only the two fp32 results stay alive. #146: with `steps`, a third [n_kv, T, D]: each base value's stored RTN step in the
    rotated domain (x · H), scale_abs · s_other, 0 before `start`."""
    x = x.float()
    base, ref = x.clone(), x.clone()
    step = torch.zeros_like(x) if steps else None
    out = (base, ref, step) if steps else (base, ref)
    span = x.shape[1] - start
    if span <= 0:
        return out

    g = min(group, span)
    full = span // g * g

    def put(a, b, keep):
        c = encode(x[:, a:b], bits, kind, group=g)
        base[:, keep:b] = decode(c)[:, keep - a:]
        ref[:, keep:b] = decode(c, refined=True)[:, keep - a:]
        if steps:
            step[:, keep:b] = _untiles((c.scale_abs * c.s_other).expand_as(c.balanced), c.kind, c.shape)[:, keep - a:]
    put(start, start + full, start)
    if full < span:
        put(x.shape[1] - g, x.shape[1], start + full)
    return out
