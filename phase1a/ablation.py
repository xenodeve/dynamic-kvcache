"""The root-cause ablation (#99, registered on #48 in comment 7401180452): why E4 loses to E3, one change from E4 per arm.

Every arm selects by the Oracle on the current step's dense attention weights, summed over the query heads (pages.oracle):

- A1 / A2: selection over the eligible tokens (E4's eligible span, pages.layout at P) in chunks of P_sel = 1 / 16 tokens,
  M_sel = M·P / P_sel. Cold = the eligible tokens not selected, summarised per P-token page over that page's unselected
  tokens only: K = RoPE(mean pre-RoPE key, page start + P/2), V = the mean value, logit q·K·scale + ln(count); a page
  with every token selected has no row. The sums come from per-page sums precomputed once, less the selected tokens'.
- A3: E4 itself (the existing path) at M = ceil(0.20·T / P) - (sink + W_recent) // P, T the window end, at least 1.
- A4: E4's selection; every cold eligible token is attended exactly from a q4_0 shadow of the prefill's K and V (fp32,
  quant.qdq, as E3's); the sink, the selected pages and the tail from the cache. One softmax over all T positions.
- A5: E4's selection; cold eligible pages dropped: one softmax over the exact positions only.

#101 adds the q4-shadow selector arms (A4's shadow already holds every eligible token at q4_0):
- E3S: A4 at M = 0: the sink and the tail bf16, every eligible token from the q4_0 shadow; one softmax over all T.
- E2S (#121): E3S with a q8_0 shadow: the sink and the tail bf16, every eligible token q8_0; E2 as E3S is to E3.
- A6: A4 with the top-M pages chosen by page mass of attention against the q4 mix (the sink and the tail from the cache,
  the eligible tokens from the shadow; softmax over all T, summed over query heads, ties to the lower page, as
  pages.oracle). Then attended exactly as A4.
- A6b: A6 at A3's budget.
- A7 / A7b: A6 / A6b with the 2.5-bit q2g64 shadow (quant.q2g64) in place of q4_0, for selection and for the cold rows.
- A8: A7's selection (q2g64-mix mass); the unselected eligible pages dropped, as A5: the shadow only selects.

#103 adds KIVI-style shadows (quant.kivi2 / quant.k4v2: K per channel in groups of one page, V per token as q2g64):
- A9 / A10: A6 with the kivi2 / k4v2 shadow in place of q4_0, for selection and for the cold rows; M = M_PLAN.
A6, A7, A9 and A10 log their selected page ids per (step, layer) to the npz (`sel_<arm>`, int16) for the page-cache
simulation (phase1a.cache_sim).

#105 refines the selected pages at q8_0 instead of bf16 (`refine`): their K and V rows are E2's, quant.qdq(·, 'q8_0') of the
prefill cache's post-RoPE rows, built at the window start as E2 builds its cache; the sink and the tail stay bf16:
- A6q: A6 with the q8_0 refine (the refine's control).
- A11 / A12 / A13 / A14: A6 with the k2v4 / k3v3 / k3v4 / k4v3 shadow (quant.kivi) and the q8_0 refine.
- E1b: E1 again, its own decode through E1's arm and path: KL(E1, E1b) is the run's noise floor.
The q8 arms log their selection as A6 does; the page cache adds C = 48 and 96 and holds a q8 arm's pages at 8.5 bits.
Each question also records vram_frac per arm (resident KV bits / 16·T, `vram_frac`) and, for the shadow-selected arms with
M > 0, the churn (misses per layer-step, B = M).

The arms run behind arms.decode's `attention` hook; E1-E7 are untouched. `python -m phase1a.ablation --model PATH --census
CENSUS --out DIR --card C --commit SHA [--ids ...] [--limit N] [--longest]` replays the registered development gate rows at
their census windows (one prefill, E1 first as the reference, then the arms in ORDER, or `--arms A,B,...`), fail-closed
and resumable; `python -m phase1a.ablation --report DIR --out REPORTDIR` writes the registered readout. #108 PR 2:
`--prefill-check N` first compares the chunked prefill with the one-shot one on the first row (prefill_check).
#146: `--log-146` logs the A16 family's shadow share, coverage and Jensen bias per step and layer (AblationAttention._log_146);
`--truncate N` replays each row cut to N tokens around its unchanged window (truncate_input).
"""
import argparse
import json
import math
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
from pathlib import Path

import numpy as np
import torch

from phase1a import arms, cache_sim, foveated, kvarn, longctx, pages, rope, schema
from phase1a.constants import (
    BUILD_LABEL,
    HEAD_DIM,
    L_FULL,
    LONG_HELDOUT_ISSUE,
    N_KV_HEADS,
    PAGE_BYTES_BF16,
    PAGE_BYTES_Q8_0,
    SINK,
    SPARSITY,
    STOP_EXIT,
    W_RECENT,
    WINDOW,
    M,
    P,
    g1_miss_budget,
)
from phase1a.data import half_of
from phase1a.quant import (
    BITS,
    G2,
    KIVI,
    RES_BITS,
    hadamard,
    kivi_k,
    kivi_k_clip,
    kivi_k_steps,
    kivi_v,
    kivi_v_rot,
    kivi_v_steps,
    q2g64,
    qdq,
    residual_refine,
)
from phase1a.replay import Stop, _kl_flip_s2, load_model, write_json_atomic
from phase1a.report import G1_BUDGET, _median, _pct, sign_test

# comment 7401180452's abl-ids, in its order: the 18 development gate rows already replayed
REGISTERED_IDS = ('2152', '2361', '2422', '2527', '2604', '2644', '2649', '2670', '2680', '2706', '2722', '2825', '2827',
                  '2846', '2854', '2892', '2893', '2979')
ORDER = schema.ABLATION_ARMS                     # E3, E4, A1-A5, E3S, A6, A6b: after E1, one arm alive at a time
PARTITION = 'Strict Partition Invariant'         # a ValueError starting so is the invariant, not a crash


@dataclass(frozen=True)
class AblArm:
    name: str
    cold: str                    # 'subset' (A1, A2) | 'shadow' (A4, E3S, A6, A6b, A7, A7b) | 'drop' (A5, A8)
    p_sel: int | None = None     # 'subset': the selection chunk in tokens
    select: str = 'oracle'       # 'oracle' (bf16 weights) | 'mix' (#101: weights against the shadow mix); ArmAttention reads
                                 # select, agg and kv
    shadow: str | None = None    # 'q4_0' | 'q2g64' | 'kivi2' | 'k4v2': the eligible prefill tokens' shadow, for the cold
                                 # rows and / or 'mix'
    agg: str | None = None
    kv: str = 'bf16'
    refine: str = 'bf16'         # #105: 'bf16' | 'q8_0': the format the selected pages are attended (and cached) in;
                                 # #113 A20: 'res5', the shadow plus a 5-bit residual (quant.residual_refine)
    rank: str = 'mass'           # #113 A15: 'sv' ranks pages by sum of p x the token's V3 scale (sv_mass)
    unit: int | None = None      # #113 A16: the selection unit in tokens (a fetch unit of `unit` tokens), None: a page
    per_head: bool = False       # #113 A16: the units selected per KV head (pages.oracle with n_kv), else for every head
    late: bool = False           # #131 A16L: a selected unit not in the ring is attended from the shadow on that step
    ring: int | None = None      # #131: the late arm's ring C in page-equivalents (run_question sets the run's C)
    head_agg: str = 'sum'        # #132: a per-head unit's score over its query group, 'sum' (A16) or 'max' (StrataFlux Eq. 7)
    frac: int | None = None      # #132 SF22 / SF33: the budget is 1/frac of the eligible units per KV head, at the window end
    sink: int | None = None      # #132: the arm's own bf16 sink and W_recent at the plan's layout (layout_of), else the run's
    w_recent: int | None = None


ABL = {a.name: a for a in (
    AblArm('A1', 'subset', 1), AblArm('A2', 'subset', 16), AblArm('A4', 'shadow', shadow='q4_0'), AblArm('A5', 'drop'),
    AblArm('E3S', 'shadow', shadow='q4_0'), AblArm('E2S', 'shadow', shadow='q8_0'),   # #121: E2S, E3S with a q8_0 shadow
    AblArm('A6', 'shadow', select='mix', shadow='q4_0'),
    AblArm('A6b', 'shadow', select='mix', shadow='q4_0'), AblArm('A7', 'shadow', select='mix', shadow='q2g64'),
    AblArm('A7b', 'shadow', select='mix', shadow='q2g64'), AblArm('A8', 'drop', select='mix', shadow='q2g64'),
    AblArm('A9', 'shadow', select='mix', shadow='kivi2'), AblArm('A10', 'shadow', select='mix', shadow='k4v2'),
    *(AblArm(n, 'shadow', select='mix', shadow=sh, refine='q8_0')
      for n, sh in (('A6q', 'q4_0'), ('A11', 'k2v4'), ('A12', 'k3v3'), ('A13', 'k3v4'), ('A14', 'k4v3'))),
    # #113: each A12 plus one change (registered on the issue before any run)
    *(AblArm(n, 'shadow', select='mix', shadow=kw.pop('shadow', 'k3v3'), refine=kw.pop('refine', 'q8_0'), **kw)
      for n, kw in (('A15', dict(rank='sv')), ('A16', dict(unit=16, per_head=True)), ('A17', dict(shadow='k3v3h')),
                    ('A18', dict(shadow='k3v3c')), ('A19', {}), ('A20', dict(refine='res5')))),
    # #131: A16 with the late refine, with A20's 5-bit residual in place of the q8_0 refine, and both (registered)
    *(AblArm(n, 'shadow', select='mix', shadow='k3v3', refine=r, unit=16, per_head=True, late=lt)
      for n, r, lt in (('A16L', 'q8_0', True), ('A16R', 'res5', False), ('A16LR', 'res5', True))),
    # #132: StrataFlux (registered on #132 before any run): a KVarN shadow and its nested +4/+4 refine ('nest4')
    *(AblArm(n, 'shadow', select='mix', shadow=sh, refine='nest4', unit=2, per_head=True, head_agg='max', frac=fr, sink=128,
             w_recent=640) for n, sh, fr in (('SF22', 'kvarn22', 128), ('SF33', 'kvarn33', 128), ('SF22-B', 'kvarn22', None))),
    AblArm('SFA16', 'shadow', select='mix', shadow='kvarn33', refine='nest4', unit=16, per_head=True))}
# #132: SF22 / SF33 / SF22-B keep StrataFlux's 128-token bf16 sink; the replay never quantises a decoded token, so their bf16
# tail is the 512 decode steps plus one 128-token group (counted in their VRAM as every arm's tail is)
SF_W_RECENT = 640
A3_BUDGET = ('A3', 'A6b', 'A7b')                 # the arms at A3's scaled budget
EXTRA_RATIOS = {'A6': ('A4',), 'A7': ('A6', 'A4')}   # #101's median KL ratios beyond E3 and E4
Q4_FRAC = BITS['q4_0'] / 16                       # E3's resident fraction, 0.28125: the line DKV must be under
T_128K = 2 ** 17                                  # Amendment 2: vram_frac extrapolated to T 131,072
G1_BF16 = g1_miss_budget(PAGE_BYTES_BF16)          # Amendment 3: G1's bandwidth at a bf16 page, the tiered arms' churn bound
A6_NEAR_A4 = 1.25                                 # #101: A6 within 1.25x of A4 (median KL) reads near-oracle; context only
# #103's reading rules (registered before any run): the sign-test bar against E3S of the 18 rows, the A9 / A7 ratio that
# confirms the K-per-channel root cause, and the early cut
WINS, ROWS, A9_A7_CONFIRMS, CUT_LOSSES = 13, 18, 0.5, 5
# #105's reading rules (registered before any run): the noise floor trips at median KL(E1b) >= 0.3 x median KL(E3S), and
# then an arm within 2x of E3S's median KL (0.5x to 2x, inclusive) has its sign test vs E3S not trusted; the candidates
# the early cut reads; the V vs K pairs (each: the same total bits, K and V bits swapped)
NOISE_FLOOR, NOISE_WITHIN = 0.3, 2.0
CANDIDATES = ('A11', 'A12', 'A13', 'A14')
ATTRIBUTION = {'K2V4 vs K3V3': ('A11', 'A12'), 'K3V4 vs K4V3': ('A13', 'A14')}
PAGE_BYTES_RES5 = P * N_KV_HEADS * 2 * HEAD_DIM * RES_BITS // 8   # #113 A20: a page of r at 5 bits, 81,920 B (no scale)
NEST_BITS = 4                                     # #132: StrataFlux's +4/+4, the sub-interval index (kvarn.REFINE_BITS)
PAGE_BYTES_NEST4 = P * N_KV_HEADS * 2 * HEAD_DIM * NEST_BITS // 8   # a page of the 4 refinement bits, 65,536 B
PAGE_BYTES = {'bf16': PAGE_BYTES_BF16, 'q8_0': PAGE_BYTES_Q8_0, 'res5': PAGE_BYTES_RES5,   # a selected page's bytes
              'nest4': PAGE_BYTES_NEST4}
G1_AT = {PAGE_BYTES_Q8_0: G1_BUDGET, PAGE_BYTES_BF16: G1_BF16,      # G1 at that page: plan G's 5.05, Amendment 3's 2.685,
         PAGE_BYTES_RES5: g1_miss_budget(PAGE_BYTES_RES5),          # A20's 8.59
         PAGE_BYTES_NEST4: g1_miss_budget(PAGE_BYTES_NEST4)}        # #132's nested refine
PAGE_NAME = {PAGE_BYTES_Q8_0: 'q8_0', PAGE_BYTES_BF16: 'bf16', PAGE_BYTES_RES5: 'res5', PAGE_BYTES_NEST4: 'nest4'}
REFINE_BITS = {'bf16': 16, 'q8_0': BITS['q8_0'], 'res5': RES_BITS,   # resident bits per value of a refined (cached) value;
               'nest4': NEST_BITS}                                   # #132: the base code is resident already
DESIGN_C = (48, 64, 96, 128, 160, 192, 224, 256)   # #108 rule 4's capacities (registered on the issue before any run)
# #113: every ring arm's Delta-Page Ring Buffer at #108's design C = 48 pages, in page-equivalent bytes: A16's 768 units of
# (1 KV head x 16 tokens) are 48 pages' bytes; A19 (M = 96) scales its ring x3. A20's ring holds r (5 bits) for its pages.
RING_C = dict(A12=48, A15=48, A16=48, A17=48, A18=48, A19=144, A20=48,
              A16L=64, A16R=64, A16LR=64,     # #131: A16's three variants at its #121 C = 64 (1,024 units)
              SFA16=64)                       # #132 Amendment 1: SFA16 at A16's C = 64
# #121: the ring C per arm of the held-out run (registered on #121): A16 at C = 64 (1,024 units, equal bytes), A12 and A20 at
# 48. A run records each ring arm's C in its rows (`ring_c`); every ring byte, VRAM, miss and I/O column reads the row's C.
RING_C_121 = dict(A12=48, A16=64, A20=48)
A19_SCALE = 3                                     # A19: 3x the refine budget, M = 96
CLIP_SIGMAS = 2.5                                 # A18: the K3 per-channel range clipped at mean +- 2.5 sigma of its group
# #108 PR 2: the prefill check (`--prefill-check N`, ablation-long-smoke). Before any replay, the chunked prefill
# (arms._prefill_chunked, PREFILL_CHUNK) is compared with the one-shot one over the first row's N tokens on the real kernels:
# fla's chunk_gated_delta_rule and causal_conv1d on the GPU, where the CPU tests prove only the torch fallback. The fault in
# scope is the DeltaNet state carry across chunks. rel = max|chunked - one-shot| / max|one-shot|. Gated, the layers read
# from the config's layer_types:
# - k_pre and v at the first full-attention layer (3 in Qwen3.5-4B), <= PREFILL_CHECK_TOL. It reads only DeltaNet layers
#   0-2, before bf16 rounding compounds.
# - recurrent_states of the final cache at the first linear-attention layer (0), <= PREFILL_CHECK_STATE_TOL: the state at
#   risk, read directly.
# Printed, not gated: every full layer's k_pre and v, every linear layer's conv and recurrent state, the last logits.
# Measured on CPU, bf16, a deep tiny Qwen3.5 with Qwen3.5-4B's 32 layers, layer_types, 16 key / 32 value heads per linear
# layer and each linear layer's real A_log and dt_bias (tests/cpu/fixtures/qwen35_4b_decay.json, Qwen/Qwen3.5-4B at
# 851bf6e). Seeds 0-2, each at (t0, chunk) = (300, 64), (500, 96), (700, 128), (2,100, 512): several chunks and a ragged tail.
# Max over the 12 cases of the noise (the real chunked prefill), min of each broken prefill:
#   M1 no cache carried between chunks; M2 SDPA's top-left is_causal in place of the bottom-right mask; M3 the DeltaNet conv
#   and recurrent states zeroed before each chunk; M4 the conv state only; M5 the recurrent state only (fla ignoring
#   initial_state).
#                     noise    M1     M2     M3     M4     M5    window [4x noise, 0.25x min of M1, M3-M5]
#   k_pre L3          0.012    0.904  0*     0.904  0.854  0.901  [0.048, 0.213]
#   v     L3          0.014    0.888  0*     0.888  0.763  0.860  [0.056, 0.191]
#   recurrent L0      2.7e-7   0.453  0*     0.453  0.118  0.465  [1.1e-6, 0.0295]
#   k_pre L7          0.043    1.25   0.462  1.18   0.976  1.16   none with M2 (4x 0.174 > 0.25x 0.462); printed only
#   v     L7          0.029    1.14   0.417  1.21   0.989  1.16   none with M2 (4x 0.116 > 0.25x 0.417); printed only
#   * 0 by construction: no attention runs before layer 3, and layer 0's state precedes any.
# M2 is a fault of our own _sdpa_chunk (torch SDPA, an explicit boolean mask), not of a GPU kernel: its semantics are
# covered exactly on CPU (test_arms.test_the_chunk_attention_is_bottom_right_causal_against_the_reference), so it is out
# of this gate's scope, and L7 (no window with M2 in it) is printed only.
# The registered tiny init (A ~ U(0, 16), dt_bias 1: a decay of about exp(-1.31 A) per token, against the real model's
# median 0.965) forgets its state within about a token, so a state-carry fault is invisible there by construction. Same 12
# cases: k_pre L3 noise 0.0070, M1 0.776, M3 0.776, M4 0.78, M5 0.022; v L3 0.0056, 0.841, 0.841, 0.843, 0.019; recurrent
# L0 9.8e-8 and 0 under every mutant; k_pre L7 0.021, M2 0.737, M5 0.104. Hence the real-decay model.
# TOL 0.15 lies in both L3 windows on both models. STATE_TOL 0.02 lies in [1.1e-6, 0.0295], above the 0.01 midpoint for GPU
# headroom: fla's chunked recurrence reorders the fp32 accumulation. Both come from CPU noise, which is only a lower bound
# on GPU noise. A GPU failure is fail-closed: it costs one smoke session, and prefill_check.json holds every layer's numbers
# to tell kernel noise (uniform and small across layers) from a carry failure (large from the first layers on).
# #113's reading rules (registered on the issue before any run, with Amendment 1; #116): the candidates against A12 and
# A20's not-worse bound (2c); the worth-it bar against E2 (2b); rule 4's tie-break; the noise floor as #105's, against A12
CANDIDATES_113 = ('A15', 'A16', 'A17', 'A18', 'A20')
NEW_113 = ('E2', 'A15', 'A16', 'A17', 'A18', 'A19', 'A20')
A20_LOSSES, A20_RATIO = 5, 1.10
BAR_E2, BAR_MEM = 1.5, 0.60
TIE_KL = 1.05                                     # rule 4: within 5% of the best median KL, the lowest mem_total
# #121's reading rules (registered on the issue before any held-out row): H1 A12 vs E3S (WINS of ROWS, fewer losses than
# wins; below ROWS rows the one-sided sign test p < ALPHA_121), the noise floor as #105's (fail-closed); H2 the worth-it bar
# (BAR_E2, Q4_FRAC on the decision bin's ring VRAM, BAR_MEM on its NVMe-tier mem_total); H3 A12's decision-bin ring misses
# <= G1 at C = 48. S1 (A16 at C = 64) and S2 (A20, non-inferior: median KL / A12 <= A20_RATIO and A12 not beating it at
# p < ALPHA_121) are read only on a primary pass, each chosen on dev rows already seen.
ARMS_121 = ('E1b', 'E2', 'E2S', 'E3S', 'A12', 'A16', 'A20')
ALPHA_121 = 0.05
SECONDARY_NOTE = 'chosen on dev rows already seen'
# #131's reading rules (registered on the issue before any run), on #113's 15 dev rows, A16 and its variants at C = 64:
# L (A16L): median KL / E2 <= BAR_E2, median KL / A16 <= A20_RATIO, A16 beating it on at most LOSSES_131 rows; R (A16R):
# the last two; LR (A16LR): read only when L and R both pass, under L's rule. The bars do not move at another n.
# Pre-run amendment (developer, 2026-12-06, docs/measurement-strictness.md): the bar is plain q8_0 (E2), the common
# convention; KL / E2S is the secondary bar, reported only. E3 (plain q4_0) and #135's columns are reported only.
NEW_131 = ('A16L', 'A16R', 'A16LR')
ARMS_131 = ('E2', 'E3', 'E2S', 'E3S', 'A16', 'A16L', 'A16R', 'A16LR')
RING_C_131 = dict(A16=64, A16L=64, A16R=64, A16LR=64)
PLAN_ARMS_131 = ARMS_131                       # #135: the plan runs exactly the arms the readout requires
TOPK_SF = 1024                                 # StrataFlux App. A: KL over the reference's top 1,024 plus 'other'
UNIT_ARMS_131 = ('A16', 'A16L', 'A16R', 'A16LR')
LOSSES_131 = 10
ROWS_131 = 15
# #132's reading rules (registered on the issue before any run, as amended: the 1.5 bars on E2, SFA16's secondary target on
# E2S), on the same 15 dev rows: each SF arm passes on median KL / E2 <= BAR_E2, VRAM max < Q4_FRAC and mem_total max <=
# BAR_MEM (RAM counted); SFA16's secondary target: median KL / E2S <= SEC_E2S_132, KL / A16 < 1, A16 winning <= 5 rows.
NEW_132 = ('SF22', 'SF33', 'SF22-B', 'SFA16')
ARMS_132 = ('E2', 'E3', 'E2S', 'E3S', 'A16') + NEW_132
PLAN_ARMS_132 = ARMS_132
RING_C_132 = dict(A16=64, SFA16=64)
SEC_E2S_132, SEC_LOSSES_132 = 1.05, 5
SF33_NOTE = 'SF33: KVarN at 3/3 has no published KVarN result (the paper and the release validate k4v2 and 2/2)'
DEV_ROWS_131 = ('66f2a414821e116aacb2a3af', '66fa190bbb02136c067c5d32', '66ec5e39821e116aacb1cee1', '66f2d224821e116aacb2bb8a',
                '672494e5bb02136c067d7697', '66f2616e821e116aacb28e0c', '66f947abbb02136c067c4ea6', '6725d898bb02136c067d82d6',
                '66f94f9ebb02136c067c4fde', '66ec3644821e116aacb1c312', '66eb873c5a08c7b9b35dd849', '66ec2df6821e116aacb1bb7b',
                '66fcf36fbb02136c067c919e', '66efaf70821e116aacb234bd', '66f3d10b821e116aacb2f14f')   # run-t1131d's, census order
DEV_ROWS_132 = DEV_ROWS_131
# #146: the length diagnostics (offline, no gate) on the same 15 dev rows, never held-out: --log-146 logs these arms' wsh / cov /
# bias; the diag-146 stage replays E1, E2 and A16 at 32K, 64K and full length (--truncate)
DIAG_146 = ('A16', 'A16L', 'A16R', 'A16LR', 'SFA16')
# #146 (PR #148 review): Qwen3.5's <|im_start|>; its last one before the window opens the assistant turn, so the user turn (the
# question at its end) is the prompt before it. A long row's token file reads: <|im_start|> at 0, the user turn, <|im_end|>,
# <|im_start|>assistant, <think> ... </think> at the window end (checked on run-g1181b's 66f2a414821e116aacb2a3af)
TURN_ID = 248045
# #147's rule (registered on the issue before any run, as amended): the held-out confirmation on #121's 18 held-out rows
# (HELDOUT_ROWS_121), E2, E3, E2S, A16, A16R and SFA16 (Amendment 1) at ring C = 64 in one run. Each candidate
# (CANDIDATES_147) is confirmed on its own when the median KL / E2 <= BAR_E2, the median KL / A16 <= RATIO_147 and A16 beats
# it on at most LOSSES_147 rows (#131's 10 of 15 at n = 18); the bars do not move at another n. The design point is picked
# among the confirmed by pick_147's order (not by held-out KL); none confirmed, A16 stays. Fast cut, per candidate, checked
# once after FAST_CUT_ROWS_147 rows in run order: a median KL / A16 over FAST_CUT_147 drops it; both dropped stops the run.
ARMS_147 = ('E2', 'E3', 'E2S', 'A16', 'A16R', 'SFA16')
RING_C_147 = dict(A16=64, A16R=64, SFA16=64)
CANDIDATES_147 = ('A16R', 'SFA16')
META_ARMS_147 = ('SFA16',)      # KVarN's fp16 scales (META_BITS_132) are outside its accounting; k3v3 counts its own
RATIO_147, LOSSES_147, ROWS_147 = 1.10, 12, 18
FAST_CUT_147, FAST_CUT_ROWS_147 = 1.25, 6
HELDOUT_ISSUE_147 = 147
# #121's held-out census (run-h1211c, census-long-ho/census/longbench2-heldout.json), its gate_ids in order: the only rows
# #147's registration reads (check_registration holds the census to them before any model loads)
HELDOUT_ROWS_121 = ('66fa36c9bb02136c067c6517', '66f52d48821e116aacb32cf4', '66f535c5821e116aacb33168',
                    '66f167c3821e116aacb274f4', '66f3fd3a821e116aacb30533', '66fa415cbb02136c067c671c',
                    '6723a63bbb02136c067d71a1', '66ec088c821e116aacb194d9', '66f1ae08821e116aacb27c9c',
                    '66ed4274821e116aacb1f8f1', '67286ab8bb02136c067d92e4', '66f2b11c821e116aacb2aeb6',
                    '66f950acbb02136c067c5021', '66fd4f54bb02136c067c9987', '6725dc28bb02136c067d8555',
                    '66f2a7a9821e116aacb2a721', '670fbbd0bb02136c067d2d04', '66f016e6821e116aacb25497')
# #131's dev readout of A16R (run-l1312d, as quoted on #147): the readout states the dev-vs-held-out gap
DEV_131_A16R = dict(n=15, ratio_e2_median=1.028, ratio_a16_median=0.992, a16_wins=7)
# #132 (PR #139 review): the release's fp16 scale metadata, K 0.3125 and V 0.25 bits a value at head_dim 256, mean 0.28125;
# reported beside VRAM and mem_total (vram_meta_max, mem_meta_max), never gated: the registered accounting has none
META_BITS_132 = (kvarn.meta_bits('k', HEAD_DIM) + kvarn.meta_bits('v', HEAD_DIM)) / 2
DEVIATIONS_132 = (
    'bf16 tail: SF22, SF33 and SF22-B keep a bf16 tail of 640 tokens, not StrataFlux\'s 128-token current block, because the '
    'replay never quantises a decoded token and the tail must cover the 512 decoded window tokens; this favours the SF arms '
    'on KL, so if one passes, the speed slice must first confirm it with a 128 tail',
    'budget: SF22 and SF33 take 1/128 of the groups per KV head counted at the window end, so the early window steps get up '
    'to about 512 / T more than 1/128 (under 0.7% at these rows)',
    'implementation: a CPU / HF replay re-implementation of KVarN and StrataFlux (fp32 fake-quantised K and V), not their '
    'kernels (promised in the #132 Step 0 comment)',
    'metadata: the fp16 scale metadata (META_BITS_132, about 0.281 bits a value) is not counted in VRAM or mem_total, as '
    'registered; the "VRAM incl. fp16 meta" and "mem_total incl. fp16 meta" columns add it (reported, never gated)')
PREFILL_CHECK_TOL = 0.15
PREFILL_CHECK_STATE_TOL = 0.02
PREFILL_CHECK_JSON = 'prefill_check.json'


def _refine(name):
    return getattr(_arm(name)[0], 'refine', 'bf16')


def page_bytes(name):
    """#105: the bytes of one selected page as the arm fetches and caches it (its refine format)."""
    return PAGE_BYTES[_refine(name)]


def g1(name):
    """#105: the arm's cache-miss bound, G1 at its page: 5.05 for a q8_0 refine, 2.685 for a bf16 one."""
    return G1_AT[page_bytes(name)]


def refine_bits(name):
    """#105: resident bits per value of an arm's selected (staged or cached) pages: 16 for a bf16 refine, 8.5 for q8_0;
    #113 A20: 5, the residual (the shadow under it is resident already)."""
    return REFINE_BITS[_refine(name)]


def m_pages(name, m, P=P):
    """#113: an arm's budget m in page-equivalents (bytes): A16's m units of (1 KV head x unit tokens) are m·unit / (P·N_KV)
    pages; every other arm's m is pages."""
    arm = ABL.get(name)
    if arm is None or arm.unit is None:
        return m
    return m * arm.unit / (P * (N_KV_HEADS if arm.per_head else 1))


def ring_c(name, rc=None):
    """#121: the arm's ring C in page-equivalents: `rc` ({arm: C}, a row's or a run's) where it names the arm, else RING_C."""
    return (rc or {}).get(name, RING_C[name])


ring_c_ = ring_c                                  # for the callers whose `ring_c` is a parameter


def ring_c_of(rows, name):
    """#121: the one ring C the rows ran `name` at (a row without `ring_c` is #113's, RING_C); rows at two Cs are refused."""
    cs = {ring_c(name, r.get('ring_c')) for r in rows if name in r['kl_mean']}
    if len(cs) > 1:
        raise ValueError(f'{name}: the rows ran at more than one ring C ({sorted(cs)}); one reading is one C')
    return cs.pop() if cs else ring_c(name)


def ring_units(name, P=P, c=None):
    """#113: the ring's capacity in the arm's own selection units: C pages (default RING_C), A16's 16·C (1 KV head x 16
    tokens): 768 at 48, 1,024 at 64."""
    arm, c = ABL[name], ring_c(name) if c is None else c
    if arm.unit is None:
        return c
    return c * P * (N_KV_HEADS if arm.per_head else 1) // arm.unit


def a3_m(t_end, w_recent, P=P, sink=SINK):
    """A3's M: ceil(SPARSITY·T / P) - (sink + W_recent) // P, at least 1; exact rational arithmetic (no float tip-over)."""
    return max(1, math.ceil(Fraction(str(SPARSITY)) * t_end / P) - (sink + w_recent) // P)


def layout_of(name, kw, small=False):
    """#132: the arm's P / sink / w_recent: its own sink and W_recent (SF22, SF33, SF22-B) at the plan's layout, else kw's;
    the CPU tests' small layout is every arm's."""
    arm = ABL.get(name)
    if small or arm is None or arm.sink is None:
        return dict(kw)
    return {**kw, 'sink': arm.sink, 'w_recent': arm.w_recent}


def budget(name, t_end, w_recent, *, P=P, sink=SINK, M=M, small=False):
    """The arm's M: chunks of p_sel tokens for A1 / A2 (the same M·P tokens), A3's scaled pages for A3, A6b and A7b, none
    for E3S (A4 at M 0), else M pages. #132 SF22 / SF33: N_KV_HEADS x ceil(eligible units / frac) at the window end, at the
    arm's own layout (layout_of)."""
    if name in ABL and ABL[name].frac:
        lay = layout_of(name, dict(P=P, sink=sink, w_recent=w_recent), small)
        units = _eligible(t_end, P, lay['sink'], lay['w_recent']) // ABL[name].unit
        return N_KV_HEADS * max(1, math.ceil(units / ABL[name].frac))
    if name in ABL and ABL[name].cold == 'subset':
        return M * P // ABL[name].p_sel
    if name in ('E3S', 'E2S'):                  # #121: E2S is E3S's form at q8_0, nothing selected
        return 0
    if name == 'A19':
        return A19_SCALE * M
    if name in ABL and ABL[name].unit:            # #113 A16: M_sub = M·P·N_KV / unit (equal bytes), 512 at the plan's
        return M * P * (N_KV_HEADS if ABL[name].per_head else 1) // ABL[name].unit
    return a3_m(t_end, w_recent, P, sink) if name in A3_BUDGET else M


def shadow(x, kind):
    """fp32 x [n_kv, T, D] round-tripped through `kind`: q4_0 per 32-value block along D (quant.qdq, as E3's); q2g64 per 64
    consecutive values in row-major order: 4 groups a row at head_dim 256, and at the CPU tiny model's head_dim 32 a group
    spans two tokens' rows (the format's 2.5 bits are unchanged)."""
    if kind == 'q2g64':
        return q2g64(x.reshape(-1, G2)).reshape(x.shape)
    return qdq(x, kind)


def shadow_kv(k, v, kind, P):
    """(K, V) shadows of fp32 [n_kv, T, D]: per tensor through `shadow` for q4_0 / q2g64; for the KIVI formats (#103, #105)
    K b_k-bit per channel in groups of one page of P tokens on the absolute grid (quant.kivi_k), V b_v-bit in 64 consecutive
    values in row-major order as `shadow`'s q2g64 (per token along D at head_dim 256; at b_v = 2 exactly A7's V).
    The prefix [0, t0) may end in a partial page, its own group; it is never eligible: ArmAttention
    refuses a window whose last eligible page reaches past the prefill."""
    if kind == 'k3v3h':                          # #113 A17: V through the V-only Hadamard; K as k3v3's
        return kivi_k(k, 3, P), kivi_v_rot(v, 3)
    if kind == 'k3v3c':                          # #113 A18: K3 clipped at mean +- CLIP_SIGMAS sigma; V as k3v3's
        return kivi_k_clip(k, 3, P, CLIP_SIGMAS), kivi_v(v.reshape(-1, G2), 3).reshape(v.shape)
    if kind in KIVI:
        b_k, b_v = KIVI[kind]
        return kivi_k(k, b_k, P), kivi_v(v.reshape(-1, G2), b_v).reshape(v.shape)
    return shadow(k, kind), shadow(v, kind)


def v_steps(v, bits):
    """(the V shadow of v [n_kv, T, D], its step per element), V grouped as shadow_kv's (64 consecutive values, row-major)."""
    vh, s = kivi_v_steps(v.reshape(-1, G2), bits)
    return vh.reshape(v.shape), s.reshape(v.shape)


def v_token_scale(v, bits):
    """#113 A15: s_v [n_kv, T], each token's V scale: the root mean square of its values' V3 steps (at head_dim 256, the RMS of
    its 4 group steps, quant.kivi_v_token_scale)."""
    return v_steps(v, bits)[1].pow(2).mean(-1).sqrt()


def sv_mass(w, s_v, ids, P):
    """#113 A15: [n_q, n] per page, sum over its tokens of p_{h,i} x s_v[g(h), i] (multiplied at token level, then summed);
    pages.oracle then sums over the query heads as A12 sums its mass."""
    tok = pages.page_tokens(ids, P)
    s_q = s_v.repeat_interleave(w.shape[0] // s_v.shape[0], 0)
    return (w[:, tok] * s_q[:, tok]).sum(-1)


def unit_mass(w, tok, unit, n_kv):
    """[n_kv, units]: w [n_q, T] on the eligible tokens `tok`, summed per unit of `unit` tokens and over each KV head's
    query group (unit_select's 'sum' score; #133's rank log and #146's coverage)."""
    return w[:, tok].reshape(w.shape[0], -1, unit).sum(-1).reshape(n_kv, -1, tok.numel() // unit).sum(1)


def unit_select(w, tok, unit, m, n_kv=None, per_head=True, agg='sum'):
    """#113 A16: the top units of `unit` consecutive eligible tokens (`tok`, ascending) by attention mass: per KV head over its
    query group, m / n_kv each ([n_kv, m / n_kv] unit columns, ascending), or one set for every head ([1, m]). #132: agg
    'max' scores a KV head's unit by the max over its query heads (StrataFlux Eq. 7) in place of the sum."""
    if agg not in ('sum', 'max'):
        raise ValueError(f'agg {agg!r} is not sum or max')
    mass = w[:, tok].reshape(w.shape[0], -1, unit).sum(-1)
    if not per_head:
        return pages.oracle(mass, m)[None]
    if m % n_kv:
        raise ValueError(f'a unit budget of {m} is not divisible by the {n_kv} KV heads')
    if agg == 'max':
        return pages.top_m(mass.reshape(n_kv, -1, mass.shape[-1]).amax(1), m // n_kv)
    return pages.oracle(mass, m // n_kv, n_kv)


def jensen_bias(a, step, exact=True):
    """#146 D1: b = log E[exp(a·δ)] per key, for a key error δ uniform in [-Δ_c / 2, Δ_c / 2] on each channel c, independent:
    a [n_kv, grp, D] the scaled query (scaling·q, so b is in logit units), step Δ [n_kv, N, D] -> b [n_kv, grp, N].
    exact: Σ_c log(sinh(x_c) / x_c), x_c = |a_c|·Δ_c / 2, elementwise over [n_kv, grp, N, D] (the series x² / 6 - x⁴ / 180
    below x = 0.1); else the second-order Σ_c a_c²·Δ_c² / 24, one matmul. log(sinh x / x) <= x² / 6; both 0 at Δ_c = 0."""
    if not exact:
        return torch.einsum('grd,gnd->grn', a.square(), step.square()) / 24
    x = a[:, :, None, :].abs() * step[:, None, :, :] / 2
    small = x < 0.1
    xs = torch.where(small, 1.0, x)
    big = xs + torch.log(-torch.expm1(-2 * xs)) - math.log(2) - torch.log(xs)
    return torch.where(small, x.square() / 6 - x.pow(4) / 180, big).sum(-1)


def eq8(q, k_s, v_s, rows, k_r, v_r, scaling, direct=False):
    """#131: StrataFlux's Eq. 8, fp32. The shadow-only softmax (logits l_s over every row of k_s / v_s, the all-shadow mix)
    corrected on each KV head's refined rows: their shadow terms leave the numerator and the normaliser and their refined
    terms enter, o = (sum e^l_s v_s - sum_R e^l_s v_s + sum_R e^l_r v_r) / (Z_s - sum_R e^l_s + sum_R e^l_r), with one max
    over the union of l_s and l_r. q [n_q, D]; k_s / v_s [n_kv, T, D]; rows [n_kv, R] distinct positions per head; k_r / v_r
    [n_kv, R, D] their refined rows -> [n_q, D], arms._dense's grouping.
    Algebraically one mixed dense softmax. In fp32 the subtraction leaves only rounding once the corrected normaliser falls
    to about eps·Z_s: refined rows that held nearly all of the shadow's mass, their logits lowered by the refine (tests: x0.5
    logits on rows holding > 0.999 of the mass, error 3e5).
    `direct`: the non-refined rows' shadow terms summed directly (masked), not as Z_s less the refined rows': exact there,
    but the shadow pass must then know the refined rows."""
    n_q, d = q.shape
    n_kv = k_s.shape[0]
    qg = q.float().view(n_kv, n_q // n_kv, d)
    v_s, v_r = v_s.float(), v_r.float()
    ls = torch.einsum('grd,gtd->grt', qg, k_s.float()) * scaling
    lr = torch.einsum('grd,gtd->grt', qg, k_r.float()) * scaling
    lsr = ls.gather(2, rows[:, None, :].expand(-1, qg.shape[1], -1))
    m = torch.maximum(ls.amax(-1, keepdim=True), lr.amax(-1, keepdim=True))
    es, er, esr = (ls - m).exp(), (lr - m).exp(), (lsr - m).exp()
    vsr = v_s.gather(1, rows[..., None].expand(-1, -1, d))
    if direct:
        keep = torch.ones(n_kv, k_s.shape[1], device=q.device).scatter(1, rows, 0.0)[:, None, :]
        num = torch.einsum('grt,gtd->grd', es * keep, v_s) + torch.einsum('grt,gtd->grd', er, v_r)
        z = (es * keep).sum(-1) + er.sum(-1)
    else:
        num = (torch.einsum('grt,gtd->grd', es, v_s) - torch.einsum('grt,gtd->grd', esr, vsr)
               + torch.einsum('grt,gtd->grd', er, v_r))
        z = es.sum(-1) - esr.sum(-1) + er.sum(-1)
    return (num / z[..., None]).reshape(n_q, d)


def vram_frac(name, T, m, *, P=P, sink=SINK, w_recent, at=None, cache=None):
    """Resident KV bits / (16·T') at T' = `at` (default the row's T), K and V alike (#101: DKV's target is below q4 KV,
    E3's 4.5 / 16). The row's layout fixes the bf16 part: sink + tail = T - eligible(T) tokens stay as at the row's T; at
    T' the variable part grows, eligible = T' - (sink + tail) (Amendment 2's 128K extrapolation). The m·P staging stays,
    except for an arm at A3's budget (A6b, A7b), whose m is a3_m at T' since it scales with T (round-3 review).
    - An arm that reads its resident cache for every token (dense, oracle, axis1; E1-E7, A1, A2, A3, A5): all T tokens at
      its kv format's bits (bf16 16, q8_0 8.5, q4_0 4.5).
    - The oracle at m > 0 on top of a shadow (A4): every exact key stays resident for the oracle, so it is not tierable:
      1 + eligible·b_shadow / (16·T).
    - A shadow-selected arm (E3S, A6, A6b, A7, A7b, A8): (16·(sink + tail) + b_shadow·eligible + b_refine·m·P) / (16·T);
      m·P is the staging of the selected pages at the arm's refine bits (refine_bits: 16 bf16, #105's q8_0 8.5). A8 keeps
      its shadow resident to select, so it equals A7.
    - With a VRAM page cache of C pages (#103, a shadow-selected arm with C >= m): (16·(sink + tail) + b_shadow·eligible +
      b_refine·C·P) / (16·T). The cache replaces the m·P staging, since the selected pages are inserted before attention and
      C >= m; at C = m it equals the arm's vram_frac. At T' (`at`) C stays fixed, as the sink and the tail do.
    eligible = pages.layout's eligible pages · P at the row's T; sink + tail = T - eligible; m the arm's budget."""
    first = sink // P
    exact = T - (max(first, (T - w_recent) // P) - first) * P      # the row's sink + tail tokens
    m = m_pages(name, m, P)                                        # #113: A16's units as page-equivalent bytes
    if at is not None:
        T, m = at, a3_m(at, w_recent, P, sink) if name in A3_BUDGET else m
    eligible = T - exact
    arm = _arm(name)[0]
    shadow_kind = getattr(arm, 'shadow', None)
    if cache is not None:
        if getattr(arm, 'select', None) != 'mix' or cache < m:
            raise ValueError(f'{name}: a cache of {cache} pages needs a shadow-selected arm and C >= M ({m})')
        m = cache
    if shadow_kind is None:
        return (16 if arm.kv == 'bf16' else BITS[arm.kv]) / 16
    if arm.select == 'oracle' and m > 0:
        return 1 + eligible * BITS[shadow_kind] / (16 * T)
    staged = 0 if cache is None and _refine(name) == 'nest4' else m * P   # #132: its registered VRAM has no staging term
    return (16 * (T - eligible) + BITS[shadow_kind] * eligible + refine_bits(name) * staged) / (16 * T)


def _eligible(T, P, sink, w_recent):
    first = sink // P
    return (max(first, (T - w_recent) // P) - first) * P


def ram_frac(name, T, m, *, P=P, sink=SINK, w_recent):
    """#113 Amendment 1: resident RAM bits / (16·T) at the row's T. A shadow-selected arm with m > 0 keeps its refine copy of
    every eligible token in RAM: refine_bits·eligible / (16·T) (q8_0 8.5, A20's residual 5, a bf16 refine 16); every other
    arm (dense, oracle, E3S at m = 0) holds nothing in RAM."""
    arm = _arm(name)[0]
    if getattr(arm, 'select', None) != 'mix' or m == 0:
        return 0.0
    return refine_bits(name) * _eligible(T, P, sink, w_recent) / (16 * T)


def vram_frac_ring(name, T, m, *, P=P, sink=SINK, w_recent, at=None, c=None):
    """#113: vram_frac with the arm's own ring of C page-equivalents (default RING_C[name]; #121: the run's), vram_frac's
    cache term."""
    return vram_frac(name, T, m, P=P, sink=sink, w_recent=w_recent, at=at, cache=ring_c(name) if c is None else c)


def _vram_of(name, T, m, kw, c):
    """A ring arm's VRAM with its ring of C, else vram_frac."""
    return vram_frac_ring(name, T, m, **kw, c=c) if name in RING_C else vram_frac(name, T, m, **kw)


def mem_total(name, T, m, *, P=P, sink=SINK, w_recent, c=None):
    """#113 Amendment 1: vram_frac (with the ring of C, for a ring arm) + ram_frac, both at the row's own T."""
    kw = dict(P=P, sink=sink, w_recent=w_recent)
    return _vram_of(name, T, m, kw, c) + ram_frac(name, T, m, **kw)


# #113 Amendment 2: the NVMe tier. The refine copy lives on NVMe (SSD is not counted as memory); Host RAM keeps only a fixed
# pinned bounce buffer. Fractions are of the bf16 K + V bytes of the 8 full-attention layers at the row's T.
KV_BYTES_BF16_PER_TOKEN = L_FULL * N_KV_HEADS * 2 * HEAD_DIM * 2   # 32,768 B
BOUNCE_BYTES = 32 * 2 ** 20                                                # 32 MiB pinned
IO_LAYERS = L_FULL


def ssd_frac(name, T, m, *, P=P, sink=SINK, w_recent):
    """#113 Amendment 2: refine-copy bytes / bf16 KV bytes on the NVMe tier; the same copy ram_frac holds on the RAM tier."""
    return ram_frac(name, T, m, P=P, sink=sink, w_recent=w_recent)


def bounce_frac(name, T, m, *, P=P, sink=SINK, w_recent):
    """#113 Amendment 2: the 32 MiB bounce buffer / bf16 KV bytes at T, for an arm that has a refine copy; else 0."""
    if ssd_frac(name, T, m, P=P, sink=sink, w_recent=w_recent) == 0:
        return 0.0
    return BOUNCE_BYTES / (KV_BYTES_BF16_PER_TOKEN * T)


# #113 Amendment 3: Direct I/O reads whole 4,096-B sectors; a RAM LRU of R Pages behind the C-Page ring (an inclusive LRU,
# the stack property) leaves the misses of one LRU of C + R Pages to NVMe (C = 48: the C sweep's 128 / 192 / 256).
SECTOR = 4096
RAM_R = (80, 144, 208)
RAM_CACHE_ARMS = tuple(a for a in RING_C if a != 'A19')   # A19 (M = 96, ring 3 x 48) is a diagnostic: not this sizing


def ram_cache_bytes(name, R, form, c=None):
    """#113 Amendment 3: the RAM cache's bytes over the 8 full layers at the arm's refine Page: an exclusive (victim) cache
    holds R Pages, an inclusive one C + R (it repeats the ring of C, default RING_C). Both leave NVMe the misses of an LRU
    of C + R."""
    return (R if form == 'exclusive' else (ring_c(name) if c is None else c) + R) * page_bytes(name) * IO_LAYERS


def units_per_page(name):
    """Read units per page-equivalent: A16's 16 (64 tokens x 4 KV heads / 16-token, 1-head units), else 1."""
    return round(1 / m_pages(name, 1))


def read_unit_bytes(name):
    """One read: a Page in the arm's refine format, or A16's unit at equal bytes (8,704 B)."""
    return page_bytes(name) // units_per_page(name)


def read_unit_bytes_4k(name):
    """read_unit_bytes rounded up to whole 4 KiB sectors (A16: 12,288 B)."""
    return -(-read_unit_bytes(name) // SECTOR) * SECTOR


def ring_io_question(name, sel, c=None):
    """#113 Amendments 2-3, one question's selection log at the arm's ring of C (default RING_C; #121: the row's): mean
    misses from step 1 (page-equivalents), the p95 and p99 of per layer-step I/O bytes over every (step >= 1, layer) cell,
    and for RAM_CACHE_ARMS {R: the same mean and p95 at an LRU of C + R Pages} (None for the rest)."""
    u, unit, c = units_per_page(name), read_unit_bytes(name), ring_c(name) if c is None else c

    def at(units):
        cells = cache_sim.lru_misses(sel, units)[1:].ravel()
        return float(np.mean(cells)) / u, _pct(cells * unit, 95), _pct(cells * unit, 99)
    mis, p95, p99 = at(ring_units(name, c=c))
    ram = None
    if name in RAM_CACHE_ARMS:
        ram = {R: dict(zip(('misses', 'p95'), at((c + R) * u)[:2], strict=True)) for R in RAM_R}
    return dict(misses=mis, p95=p95, p99=p99, ram=ram)


def mem_total_nvme(name, T, m, *, P=P, sink=SINK, w_recent, c=None):
    """#113 Amendment 2: mem_total on the NVMe tier, vram_frac (the ring's of C, for a ring arm) + bounce_frac."""
    kw = dict(P=P, sink=sink, w_recent=w_recent)
    return _vram_of(name, T, m, kw, c) + bounce_frac(name, T, m, **kw)


def page_sums(k_pre, v, ids, P):
    """fp32 per-page sums of the pre-RoPE keys and the values [n_kv, n, D], once per question."""
    tok = pages.page_tokens(ids, P)
    return k_pre[:, tok].float().sum(2), v[:, tok].float().sum(2)


def subset_summaries(ksum, vsum, k_pre, v, ids, picked, P, inv):
    """Each page's summary over its tokens not in `picked` (absolute positions of selected eligible tokens): the page
    sums less the scatter-added selected sums, over count = P - selected. Returns (K rotated to the page's middle, V,
    count int64 [n]); a count-0 row is finite but must be masked."""
    j = torch.searchsorted(ids, picked // P)
    sk = torch.zeros_like(ksum).index_add_(1, j, k_pre[:, picked].float())
    sv = torch.zeros_like(vsum).index_add_(1, j, v[:, picked].float())
    count = P - torch.bincount(j, minlength=ids.numel())
    c = count.clamp(min=1)[:, None].to(ksum.dtype)
    return rope.rotate((ksum - sk) / c, ids * P + P // 2, inv), (vsum - sv) / c, count


def check_cover(T, exact, cold):
    """Every position in [0, T) counts exactly once: in `exact`, or in `cold` (a summary's, a shadow's or a dropped one)."""
    cover = torch.zeros(T, dtype=torch.long, device=exact.device)
    cover.index_add_(0, exact, torch.ones_like(exact))
    cover.index_add_(0, cold, torch.ones_like(cold))
    if not bool((cover == 1).all()):
        raise ValueError(f'{PARTITION}: a position in [0, T) is not counted exactly once (exact or cold)')


def attend(q, ke, ve, scale, kc=None, vc=None, bias=None):
    """One query step, GQA, fp32: one softmax over the exact rows and the extra rows (logit q·k·scale + bias)."""
    n_q, d = q.shape
    qg = q.float().reshape(ke.shape[0], n_q // ke.shape[0], d)
    logits, vals = [torch.einsum('grd,gtd->grt', qg, ke.float()) * scale], [ve.float()]
    if kc is not None:
        logits.append(torch.einsum('grd,gpd->grp', qg, kc.float()) * scale + bias)
        vals.append(vc.float())
    w = torch.softmax(torch.cat(logits, -1), -1)
    return torch.einsum('grt,gtd->grd', w, torch.cat(vals, 1)).reshape(n_q, d)


class AblationAttention(arms.ArmAttention):
    """A1, A2, A4, A5, E3S, A6, A6b behind the seam; the parent's precompute, `_kv` and dense path are reused unchanged."""
    LOG_133 = True                               # #133 Step 1: a unit arm's S1 and top 2x-budget units (read only)

    def __init__(self, arm, pre, inv, *, log_146=False, **kw):
        super().__init__(arm, pre, inv, **kw)
        if self.LOG_133 and getattr(arm, 'unit', None) and arm.per_head and arm.unit >= 16:   # #132: not 2-token units
            self.res.s1, self.res.rank_mass, self.res.rank_ids = {}, {}, {}
        self.k_pre, self.v_pre, self.sums, self.sh, self.ref, self.sv = pre.k_pre, pre.v, {}, {}, {}, {}
        self.log_146, self.kstep = log_146, {}
        if log_146:                              # #146: the unit arms on a KIVI or a KVarN shadow only
            if not getattr(arm, 'unit', None) or not (arm.shadow in KIVI or arm.refine == 'nest4'):
                raise ValueError(f'{arm.name}: the #146 logs are for the unit arms on a KIVI or KVarN shadow ({DIAG_146})')
            self.res.wsh, self.res.cov, self.res.bias = {}, {}, {}
            if arm.shadow in KIVI:               # one step per (page, channel) on the absolute grid: [n_kv, pages, D]
                b_k = KIVI[arm.shadow][0]
                self.kstep = {ly: kivi_k_steps(pre.cache.layers[ly].keys[0].float(), b_k, self.P)[1][:, ::self.P].clone()
                              for ly in pre.k_pre}
        if arm.refine == 'nest4':                # #132: the KVarN shadow and its nested refine, tiled from the arm's sink
            bits = {'kvarn22': 2, 'kvarn33': 3}[arm.shadow]
            for ly in pre.k_pre:
                k, v = pre.cache.layers[ly].keys[0], pre.cache.layers[ly].values[0]
                sk, rk, *step = kvarn.decode_span(k, bits, 'k', start=self.sink, steps=log_146)
                sv, rv = kvarn.decode_span(v, bits, 'v', start=self.sink)
                self.sh[ly], self.ref[ly] = (sk, sv), (rk, rv)
                if log_146:                      # #146: [n_kv, T, D], in the rotated domain
                    self.kstep[ly] = step[0]
            if log_146:
                self.h146 = hadamard(k.shape[-1], device=k.device)
        elif arm.refine == 'res5':               # #113 A20: the shadow + its 5-bit residual, once, at the window start
            b_k, b_v = KIVI[arm.shadow]
            for ly in pre.k_pre:
                k, v = (x[0].float() for x in (pre.cache.layers[ly].keys, pre.cache.layers[ly].values))
                (kh, ks), (vh, vs) = kivi_k_steps(k, b_k, self.P), v_steps(v, b_v)
                self.ref[ly] = residual_refine(k, kh, ks), residual_refine(v, vh, vs)
        elif arm.refine != 'bf16':               # #105: the prefix at q8_0 once, at the window start, exactly as E2's cache
            for ly in pre.k_pre:
                k, v = pre.cache.layers[ly].keys[0], pre.cache.layers[ly].values[0]
                self.ref[ly] = qdq(k.float(), arm.refine), qdq(v.float(), arm.refine)
        if arm.rank == 'sv':                     # #113 A15: each prefill token's V3 scale per KV head
            b_v = KIVI[arm.shadow][1]
            self.sv = {ly: v_token_scale(pre.cache.layers[ly].values[0].float(), b_v) for ly in pre.k_pre}
        if arm.cold == 'subset':
            if self.P % arm.p_sel:
                raise ValueError(f'P_sel {arm.p_sel} does not divide P {self.P}')
            self.sums = {ly: page_sums(kp, pre.v[ly], self.ids_all, self.P) for ly, kp in pre.k_pre.items()}
        elif arm.shadow and arm.refine != 'nest4':   # eligible tokens are prefill tokens only: the prefix's shadow covers them
            for ly in pre.k_pre:
                k, v = pre.cache.layers[ly].keys[0], pre.cache.layers[ly].values[0]
                self.sh[ly] = shadow_kv(k.float(), v.float(), arm.shadow, self.P)
        if getattr(arm, 'late', False):          # #131: the ring per layer, across the window's steps
            if arm.ring is None:
                raise ValueError(f'{arm.name}: a late-refine arm needs its ring C (run_question sets the run\'s)')
            self.ring = {}
            self.res.late, self.res.late_mass = {}, {}

    def _sparse(self, layer, q, k, v, scaling):
        T = k.shape[1]
        ids, tail = pages.layout(T, self.w, self.P, self.sink, device=k.device)
        if self.M == 0 and self.arm.shadow:      # E3S: nothing to select, so no scoring pass (subset arms keep theirs)
            return self._attend_pages(layer, q, k, v, scaling, T, ids, tail, ids[:0])
        if self.arm.select == 'mix':             # #101: the sink and the tail from the cache, the eligible tokens shadowed
            tok = pages.page_tokens(ids, self.P).flatten()
            mix = k.to(torch.float32, copy=True)   # a copy even when k is fp32: the cache must not change
            mix[:, tok] = self.sh[layer][0].index_select(1, tok)
            _, w = arms._dense(q, mix, v, scaling)
        else:
            _, w = arms._dense(q, k, v, scaling)
        w = w.reshape(q.shape[0], T)
        if self.arm.cold == 'subset':
            return self._subset(layer, q, k, v, w, ids, tail, scaling)
        if self.arm.unit:
            return self._units(layer, q, k, v, scaling, T, ids, tail, w, mix)
        mass = sv_mass(w, self.sv[layer], ids, self.P) if self.arm.rank == 'sv' else pages.page_mass(w, ids, self.P)
        sel = pages.oracle(mass, self.M)
        return self._attend_pages(layer, q, k, v, scaling, T, ids, tail, sel)

    def _units(self, layer, q, k, v, scaling, T, ids, tail, w, mix):
        """#113 A16: units of `unit` eligible tokens per KV head (unit_select). Head g attends its own units from the refine,
        the sink and the tail from the cache and its other eligible tokens from the shadow: one softmax over all T, as A12
        (a dense pass over a per-head mix of those rows equals A12's exact-plus-cold softmax). Logs keys unit·n_kv + head."""
        U, n_kv, dev = self.arm.unit, k.shape[0], k.device
        if self.P % U:
            raise ValueError(f'the unit {U} does not divide P {self.P}')
        tok = pages.page_tokens(ids, self.P).flatten()
        cols = unit_select(w, tok, U, self.M, n_kv, per_head=self.arm.per_head, agg=self.arm.head_agg).expand(n_kv, -1)
        start = tok[cols * U]
        keys = ((start // U) * n_kv + torch.arange(n_kv, device=dev)[:, None]).flatten().sort().values
        prev = self.prev.get(layer)
        self.res.misses.setdefault(layer, []).append(None if prev is None else pages.misses_reuse(keys, prev)[0])
        self.prev[layer] = keys
        self.res.selected.setdefault(layer, []).append(keys)
        rows = (start[..., None] + torch.arange(U, device=dev)).reshape(n_kv, -1)       # [n_kv, units·U] token positions
        if self.check:
            for g in range(n_kv):
                cold = tok[~torch.isin(tok, rows[g])]
                exact = torch.cat([torch.arange(self.sink, device=dev), rows[g], torch.arange(tail, T, device=dev)])
                check_cover(T, exact, cold)
        mv = v.to(torch.float32, copy=True)
        mv[:, tok] = self.sh[layer][1].index_select(1, tok)
        idx = rows[..., None].expand(-1, -1, k.shape[-1])
        rk, rv = (x.gather(1, idx) for x in self.ref[layer])
        late = None
        if self.arm.late:                        # #131 A16L: a late unit's rows stay the shadow's on this step
            late = self._late(layer, (start // U) * n_kv + torch.arange(n_kv, device=dev)[:, None], keys, U)
            lt = late.repeat_interleave(U, 1)[..., None]                     # [n_kv, units·U, 1], aligned with rows
            rk, rv = torch.where(lt, mix.gather(1, idx), rk), torch.where(lt, mv.gather(1, idx), rv)
        out, wf = arms._dense(q, mix.scatter(1, idx, rk), mv.scatter(1, idx, rv), scaling)
        if hasattr(self.res, 's1'):              # #133: read from w and wf only; nothing above depends on it
            self._log_133(layer, w, wf, tok, rows, U, n_kv, None if late is None else lt)
        if self.log_146:                         # #146: read from q, w and wf only, as #133's
            self._log_146(layer, q * scaling, w, wf, tok, rows, cols, U, None if late is None else lt)
        if late is not None:                     # the attended (final) weights on the late rows, per query head
            on = wf.gather(2, rows[:, None, :].expand(-1, wf.shape[1], -1)) * lt[:, None, :, 0]
            self.res.late_mass.setdefault(layer, []).append(on.sum(-1).flatten().tolist())
        return out

    def _log_133(self, layer, w, wf, tok, rows, U, n_kv, lt):
        """#133 Step 1. S1 [n_q]: the final pass's mass on the eligible tokens not refined (a late unit's rows count as not
        refined). The ranks: each KV head's top 2·(M / n_kv) units by the selection mass (unit_select's, w summed over the
        head's query group), descending, ties to the lower unit (pages.top_m's order); masses and absolute unit ids
        (token // U). Kept on the device, to the host once in unit_logs."""
        grp = wf.shape[1]
        refined = wf.gather(2, rows[:, None, :].expand(-1, grp, -1))
        if lt is not None:
            refined = refined * ~lt[:, None, :, 0]
        self.res.s1.setdefault(layer, []).append((wf[..., tok].sum(-1) - refined.sum(-1)).flatten())
        gm = unit_mass(w, tok, U, n_kv)
        order = torch.sort(gm, dim=-1, descending=True, stable=True).indices[:, :2 * (self.M // n_kv)]
        self.res.rank_mass.setdefault(layer, []).append(gm.gather(1, order))
        self.res.rank_ids.setdefault(layer, []).append(tok[order * U] // U)

    def _log_146(self, layer, a, w, wf, tok, rows, cols, U, lt):
        """#146, one scalar each per step and layer. wsh: the final pass's mass on the shadow-served tokens (eligible, not in
        the KV head's refined rows; a late unit's rows are shadow-served, as S1 counts them), mean over query heads: the w
        in w + w(1 - w)·b. cov: per KV head, the selection mass (w summed over the head's query group and per unit, the 'sum'
        score; SFA16's too) on the selected units, a late one included, over the eligible mass; mean over KV heads. bias:
        per query head, jensen_bias weighted by the final mass over the shadow-served tokens (0 for a head with none),
        mean over query heads; exact (log-sinh) on a KIVI shadow's per-(page, channel) steps, second order on KVarN's
        per-element steps in its rotated domain (a·H, so a·δ is unchanged). `a` is scaling·q."""
        n_kv, grp, T = wf.shape
        shadow = torch.zeros(n_kv, T, dtype=torch.bool, device=wf.device)
        shadow[:, tok] = True
        shadow.scatter_(1, rows, torch.zeros_like(rows, dtype=torch.bool) if lt is None else lt[..., 0])
        ws = wf[..., tok] * shadow[:, None, tok]                          # [n_kv, grp, eligible]
        wsh = ws.sum(-1)
        gm = unit_mass(w, tok, U, n_kv)
        cov = gm.gather(1, cols).sum(-1) / gm.sum(-1)
        a = a.float().view(n_kv, grp, -1)
        if self.arm.refine == 'nest4':
            b = jensen_bias(a @ self.h146, self.kstep[layer], exact=False)[..., tok]
        else:
            b = jensen_bias(a, self.kstep[layer]).index_select(2, tok // self.P)
        bias = (ws * b).sum(-1) / wsh.clamp_min(1e-30)                    # 0 for a head with no shadow mass
        for log, x in ((self.res.wsh, wsh), (self.res.cov, cov), (self.res.bias, bias)):
            log.setdefault(layer, []).append(x.mean())

    def _late(self, layer, kmat, keys, U):
        """#131: [n_kv, units] bool, each selected unit (kmat: its key unit·n_kv + head, per head in `start`'s order) not in the
        layer's ring before this step. The ring is an LRU of arm.ring·P·N_KV_HEADS / U unit keys (budget's count, 1,024 at
        C = 64), updated as cache_sim.lru_misses: the step's sorted keys moved to the end, then the front evicted to the
        capacity; so the late counts are lru_misses of the arm's own selection log. Step 0's ring is empty: every unit late."""
        cap = self.arm.ring * self.P * N_KV_HEADS // U
        if cap < keys.numel():
            raise ValueError(f'{self.arm.name}: a ring of {cap} units is smaller than a step\'s {keys.numel()}')
        ring = self.ring.setdefault(layer, OrderedDict())
        late = torch.tensor([[k not in ring for k in row] for row in kmat.tolist()], dtype=torch.bool,
                            device=kmat.device).reshape(kmat.shape)
        for k in keys.tolist():
            ring[k] = None
            ring.move_to_end(k)
        while len(ring) > cap:
            ring.popitem(last=False)
        self.res.late.setdefault(layer, []).append(int(late.sum()))
        return late

    def _attend_pages(self, layer, q, k, v, scaling, T, ids, tail, sel):
        """The selected pages exact with the sink and the tail; the other eligible pages from the shadow, or dropped."""
        exact = pages.exact_index(T, ids, sel, tail, self.P, self.sink)
        cold = pages.page_tokens(ids[foveated.cold_mask(ids, sel)], self.P).flatten()
        chosen, prev = ids[sel], self.prev.get(layer)   # churn as ArmAttention logs it for E6 / E7: |sel \ prev|, B = M
        self.res.misses.setdefault(layer, []).append(None if prev is None else pages.misses_reuse(chosen, prev)[0])
        self.prev[layer] = chosen
        self.res.selected.setdefault(layer, []).append(chosen)
        if self.check:
            check_cover(T, exact, cold)          # A5: the exact set is sink + selected + tail, the rest dropped by design
        ke, ve = self._exact_rows(layer, k, v, exact, tail)
        if self.arm.cold == 'drop':
            return attend(q, ke, ve, scaling)
        sk, sv = self.sh[layer]
        return attend(q, ke, ve, scaling, sk.index_select(1, cold), sv.index_select(1, cold),
                      torch.zeros(cold.numel(), device=k.device))

    def _exact_rows(self, layer, k, v, exact, tail):
        """The exact rows' K and V: the cache's, except a q8_0 refine's selected pages (#105), whose rows are the prefix's
        q8_0 rows in fp32. `exact` is the sink, the selected pages and [tail, T): its positions in [sink, tail) are the
        selected pages' tokens, all prefill tokens."""
        ke, ve = k.index_select(1, exact), v.index_select(1, exact)
        if self.arm.refine == 'bf16':
            return ke, ve
        sel = (exact >= self.sink) & (exact < tail)
        rows = exact[sel]
        ke, ve = ke.float(), ve.float()          # fresh tensors (index_select copies), so writing them leaves the cache alone
        ke[:, sel], ve[:, sel] = (x.index_select(1, rows) for x in self.ref[layer])
        return ke, ve

    def _subset(self, layer, q, k, v, w, ids, tail, scaling):
        T, P, ps, n = k.shape[1], self.P, self.arm.p_sel, len(ids)
        dev = k.device
        tok = pages.page_tokens(ids, P).flatten()
        chunks = pages.oracle(w[:, tok].reshape(w.shape[0], -1, ps).sum(-1), self.M)
        picked = tok[(chunks[:, None] * ps + torch.arange(ps, device=dev)).flatten()]
        exact = torch.cat([torch.arange(self.sink, device=dev), picked, torch.arange(tail, T, device=dev)])
        ksum, vsum = (s[:, :n] for s in self.sums[layer])
        ks, vs, count = subset_summaries(ksum, vsum, self.k_pre[layer], self.v_pre[layer], ids, picked, P, self.inv)
        if self.check:                           # from the exact index and the counts actually used
            hit = torch.zeros(T, dtype=torch.long, device=dev).index_add_(0, exact, torch.ones_like(exact))
            cold = tok[hit[tok] == 0]
            check_cover(T, exact, cold)
            if not torch.equal(torch.bincount(torch.searchsorted(ids, cold // P), minlength=n), count):
                raise ValueError(f'{PARTITION}: a cold summary does not count its page\'s unselected tokens')
        bias = torch.where(count > 0, count.clamp(min=1).float().log(), float('-inf'))
        return attend(q, k.index_select(1, exact), v.index_select(1, exact), scaling, ks, vs, bias)


def _arm(name):
    """(arm, attention class): A3 is E4's own arm and path at its budget; E1b (#105) is E1's, decoded again."""
    if name in ABL:
        return ABL[name], AblationAttention
    return arms.ARMS[{'A3': 'E4', 'E1b': 'E1'}.get(name, name)], arms.ArmAttention


def late_arrays(res):
    """#131: (late units [steps, layers], late mass [steps, layers, query heads]) in layer order, from a late arm's decode
    Result."""
    lys = sorted(res.late)
    return (np.array([res.late[ly] for ly in lys], dtype=np.int64).T,
            np.array([res.late_mass[ly] for ly in lys], dtype=np.float64).transpose(1, 0, 2))


class _NoLog133(AblationAttention):
    """#133: the same attention with Step 1's logging off (the test that it changes no KL)."""
    LOG_133 = False


def unit_logs(res):
    """#133 Step 1: (S1 float32 [steps, layers, n_q], rank masses float16 and rank unit ids int16 [steps, layers, n_kv, 2k])
    from a unit arm's decode Result, layers in order."""
    return (_stack_logs(res.s1, np.float32), _stack_logs(res.rank_mass, np.float16),
            _stack_logs(res.rank_ids, np.int16))


def _stack_logs(d, dtype):
    """{layer: [steps] device tensors} -> numpy [steps, layers, ...] in layer order, to the host once."""
    return torch.stack([torch.stack(d[ly]) for ly in sorted(d)], 1).cpu().numpy().astype(dtype)


def diag_logs(res):
    """#146: (wsh, cov, bias) float16 [steps, layers], layers in order, from a unit arm's decode Result (_log_146)."""
    return tuple(_stack_logs(d, np.float16) for d in (res.wsh, res.cov, res.bias))


def truncate_input(tokens, row, n, *, sink, w_recent):
    """#146: the row's input cut to n tokens, the first `sink` and the last n - sink up to the window end, so the window and
    the whole trace are the same tokens, at positions [n - steps, n). Returns (tokens [n], a copy of the row with the window
    moved there, prompt_kept: the user-turn tokens kept before the assistant turn, whose end holds the question). Refuses an n
    not below the row's T (run the full row), one whose prefill holds less than the sink and W_recent, and a cut at or after
    the assistant turn (the last TURN_ID before the window; none found counts as cut): the question would be lost."""
    ws, we = row['window_start'], row['window_end']
    if n >= we:
        raise ValueError(f"truncate {n}: not below the row's T {we}; run the full row without --truncate")
    if n - (we - ws) < sink + w_recent:
        raise ValueError(f'truncate {n}: a prefill of {n - (we - ws)} holds less than the sink {sink} and W_recent {w_recent}')
    cut = we - (n - sink)
    turns = (tokens[:ws] == TURN_ID).nonzero()
    kept = int(turns[-1]) - cut if len(turns) else -1
    if kept <= 0:
        raise ValueError(f'truncate {n}: the cut at {cut} is not before the assistant turn '
                         f"({int(turns[-1]) if len(turns) else 'none found'}): the question would not be kept")
    return (torch.cat([tokens[:sink], tokens[cut:we]]), {**row, 'window_start': n - (we - ws), 'window_end': n}, kept)


def rank_log_bytes(*, steps, layers, n_kv, k):
    """#133: the rank log's bytes for one unit arm and row before compression: a float16 mass and an int16 id a unit."""
    return steps * layers * n_kv * k * (2 + 2)


def late_summary(late, mass, kl):
    """#131: one question's late columns: steps with a late unit in any layer, late units per layer-step, the mean KL on those
    steps (NaN with none) and on every step, the median and p99 of the late mass over every (step, layer, query head) cell;
    the units and the mass again from step 1 (_1), step 0's ring being cold (as the ring-miss columns count)."""
    on = late.sum(1) > 0
    return dict(steps=int(on.sum()), units_mean=float(late.mean()), kl_late=float(kl[on].mean()) if on.any() else math.nan,
                kl_all=float(kl.mean()), mass_median=float(np.median(mass)), mass_p99=float(np.percentile(mass, 99)),
                units_mean_1=float(late[1:].mean()), mass_median_1=float(np.median(mass[1:])),
                mass_p99_1=float(np.percentile(mass[1:], 99)))


def a3_share(selected, t0, P, sink, w_recent):
    """Mean over steps of |exact positions| / T, the cache holding T = t0 + i + 1 at step i; from A3's logged selection."""
    sel = selected[min(selected)]
    shares = []
    for i, s in enumerate(sel):
        T = t0 + i + 1
        _, tail = pages.layout(T, w_recent, P, sink)
        shares.append((sink + len(s) * P + T - tail) / T)
    return sum(shares) / len(shares)


def run_question(model, tokens, row, *, w_recent, card, commit, build, small=None, names=ORDER, ring_c=None,
                 log_133=True, log_146=False, truncate=None):
    """Returns (ablation summary, arrays) for the arms `names` (after E1, the reference). `small` overrides P / sink / M / steps /
    w_recent for the CPU tests only. a3_M is always recorded; a3_share only when A3 ran (else None). #121: `ring_c` {arm: C}
    sets a ring arm's C (default RING_C); each ring arm's C is recorded (`ring_c`) and its ring columns read it. #146:
    `log_146` adds the DIAG_146 arms' wsh / cov / bias arrays; `truncate` N replays truncate_input's N tokens (every arm, E1
    included), the summary's window the replayed one, with `truncate`, the row's true T (`t_full`) and the prompt tokens
    kept before the assistant turn (`prompt_kept`)."""
    names = tuple(names)
    rc = {n: ring_c_(n, ring_c) for n in names if n in schema.RING_ARMS}
    s = {'P': P, 'sink': SINK, 'M': M, 'steps': WINDOW, **(small or {})}
    t_full, prompt_kept = row['window_end'], None
    if truncate is not None:
        tokens, row, prompt_kept = truncate_input(tokens, row, truncate, sink=s['sink'], w_recent=s.get('w_recent', w_recent))
    ws, we, steps = row['window_start'], row['window_end'], s['steps']
    if we - ws != steps:
        raise ValueError(f'window [{ws}, {we}) is not {steps} steps')
    kw = dict(P=s['P'], sink=s['sink'], w_recent=s.get('w_recent', w_recent))
    m = {name: budget(name, we, kw['w_recent'], P=s['P'], sink=s['sink'], M=s['M'], small=small is not None) for name in ORDER}
    lay = {name: layout_of(name, kw, small is not None) for name in names}   # #132: SF22 / SF33 / SF22-B's own sink
    clock = _Clock()
    pre = arms.prefill(model, tokens, ws)
    clock.lap('prefill')
    e1 = arms.decode(model, pre, tokens, steps, arms.ARMS['E1'], M=s['M'], **kw)
    clock.lap('E1')
    lp1 = torch.log_softmax(e1.logits, -1)
    gap = max(float((lp1[i:i + 64].double().exp().sum(-1) - 1).abs().max()) for i in range(0, lp1.shape[0], 64))
    print(f"{row['id']} lp1 normalisation: max |sum(exp(lp1)) - 1| {gap:.3e} (renormalised before every KL)", flush=True)
    finite, n_steps = {'E1': bool(torch.isfinite(e1.logits).all())}, {'E1': e1.logits.shape[0]}
    del e1
    kl, partition, share, churn, sels, lates, s2s, units, flips, top1024 = {}, True, None, {}, {}, {}, {}, {}, {}, {}
    diags = {}
    for name in names:
        arm, attention = _arm(name)
        if not log_133 and attention is AblationAttention:
            attention = _NoLog133
        if log_146 and name in DIAG_146:
            attention = partial(attention, log_146=True)
        if getattr(arm, 'late', False):           # #131: the late arm's ring at the run's C
            arm = replace(arm, ring=rc[name])
        try:
            r = arms.decode(model, pre, tokens, steps, arm, M=m[name], attention=attention, **lay[name])
        except ValueError as e:
            if not str(e).startswith(PARTITION):
                raise
            print(f'{name}: {e}', file=sys.stderr)
            partition = False
            break
        finite[name], n_steps[name] = bool(torch.isfinite(r.logits).all()), r.logits.shape[0]
        kl[name], flip, s2 = _kl_flip_s2(lp1, r.logits)
        flips[name] = float(flip.float().mean())          # #135: the top-1 flip rate, reported only
        top1024[name] = float(kl_topk(lp1, r.logits).double().mean())   # StrataFlux's KL convention, reported only
        if log_133:                               # #133 Step 1: S2 per step, every arm; S1 and the ranks, every unit arm
            s2s[name] = s2.numpy().astype(np.float32)
            if hasattr(r, 's1'):
                units[name] = unit_logs(r)
        if name == 'A3':
            share = a3_share(r.selected, ws, kw['P'], kw['sink'], kw['w_recent'])
        if name in schema.CHURN_ARMS:
            churn[name] = misses_array(r.misses)
        if name in schema.SEL_ARMS or name in schema.RING_ARMS:
            sels[name] = selection_array(r.selected, m[name])
        if name in schema.LATE_ARMS:
            lates[name] = late_arrays(r)
        if hasattr(r, 'wsh'):
            diags[name] = diag_logs(r)
        del r
        clock.lap(name)
    del pre, lp1
    kl = torch.stack([kl.get(n, torch.full((steps,), math.nan)) for n in names])
    late = {n: late_summary(*lates[n], kl[i].numpy()) if n in lates else dict.fromkeys(schema.LATE_KEYS, math.nan)
            for i, n in enumerate(names) if n in schema.LATE_ARMS}
    summary = dict(pool=row['pool'], id=row['id'], **({'half': row['half']} if 'half' in row else {}),
                   window_start=ws, window_end=we,
                   **({'truncate': truncate, 't_full': t_full, 'prompt_kept': prompt_kept} if truncate else {}),
                   kl_mean={n: float(kl[i].mean()) for i, n in enumerate(names)},
                   kl_p99={n: float(torch.quantile(kl[i].double(), 0.99)) for i, n in enumerate(names)},
                   a3_M=m['A3'], a3_share=share, harness_commit=commit, card=card, build=build,
                   vram_frac={n: float(vram_frac(n, we, m[n], **lay[n])) for n in names},
                   vram_frac_128k={n: float(vram_frac(n, we, m[n], **lay[n], at=T_128K)) for n in names},
                   vram_frac_cache={n: {str(c): float(vram_frac(n, we, m[n], **lay[n], cache=c)) for c in schema.CACHE_C}
                                    for n in names if n in schema.SEL_ARMS},
                   vram_frac_cache_128k={n: {str(c): float(vram_frac(n, we, m[n], **lay[n], at=T_128K, cache=c))
                                             for c in schema.CACHE_C} for n in names if n in schema.SEL_ARMS},
                   ram_frac={n: float(ram_frac(n, we, m[n], **lay[n])) for n in names},
                   mem_total={n: float(mem_total(n, we, m[n], **lay[n], c=rc.get(n))) for n in names},
                   ssd_frac={n: float(ssd_frac(n, we, m[n], **lay[n])) for n in names},
                   mem_total_nvme={n: float(mem_total_nvme(n, we, m[n], **lay[n], c=rc.get(n))) for n in names},
                   vram_frac_ring={n: float(vram_frac_ring(n, we, m[n], **lay[n], c=c)) for n, c in rc.items()},
                   ring_c=rc, **({'late': late} if late else {}),
                   flip_rate={n: flips.get(n, math.nan) for n in names},
                   kl_top1024={n: top1024.get(n, math.nan) for n in names},
                   invariants=dict(finite=all(finite.values()), kl_nonneg=bool((kl >= -1e-6).all()),
                                   steps=len(n_steps) == len(names) + 1 and all(n == steps for n in n_steps.values()),
                                   partition=partition))
    for name in (n for n in names if n in schema.CHURN_ARMS):     # NaN for an arm a partition failure stopped, as its KL
        summary.update(zip(schema.churn_keys(name), churn_stats(churn[name]) if name in churn else (math.nan,) * 3,
                           strict=True))
    arr = dict(kl=kl.numpy(), arms=np.array(names), token_ids=tokens[ws:we].cpu().numpy(),
               **{f'misses_{n}': mis for n, mis in churn.items()}, **{f'sel_{n}': sel for n, sel in sels.items()},
               **{f'late_{n}': u for n, (u, _) in lates.items()}, **{f'late_mass_{n}': w for n, (_, w) in lates.items()},
               **{f's2_{n}': s for n, s in s2s.items()}, **{f's1_{n}': u[0] for n, u in units.items()},
               **{f'rank_mass_{n}': u[1] for n, u in units.items()}, **{f'rank_ids_{n}': u[2] for n, u in units.items()},
               **{f'{k}_{n}': x for n, d in diags.items() for k, x in zip(('wsh', 'cov', 'bias'), d, strict=True)})
    return schema.validate_ablation(summary), arr


class _Clock:
    """#113: seconds per phase of a question (the prefill, E1, each arm), printed as measured; the GPU synchronised first."""

    def __init__(self):
        self.t = self._now()

    @staticmethod
    def _now():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.time()

    def lap(self, name):
        t = self._now()
        print(f'  {name} seconds={t - self.t:.1f}', flush=True)
        self.t = t


def misses_array(misses):
    """{layer: [steps] misses, None at step 0} -> int array [steps, layers] in layer order, -1 where there is no count."""
    return np.array([[-1 if m is None else m for m in misses[ly]] for ly in sorted(misses)], dtype=np.int64).T


def selection_array(selected, m):
    """{layer: [steps][m] page ids} (host lists, as arms.decode returns them) -> int16 [steps, layers, m] in layer order.
    Refuses a step with other than m ids (the stack would be ragged) and an id outside int16."""
    lys = sorted(selected)
    if any(len(s) != m for ly in lys for s in selected[ly]):
        raise ValueError(f'a step selected other than {m} page ids')
    a = np.array([selected[ly] for ly in lys], dtype=np.int64).reshape(len(lys), -1, m)
    if a.size and (a.min() < 0 or a.max() > np.iinfo(np.int16).max):
        raise ValueError(f'page ids {a.min()}..{a.max()} do not fit int16')
    return a.transpose(1, 0, 2).astype(np.int16)


def churn_stats(mis):
    """(mean, median, p90) over every (step >= 1, layer) cell: step 0 has no previous selection, as for E6 / E7."""
    cells = mis[1:].ravel()
    return float(np.mean(cells)), _median(cells), _pct(cells, 90)


def run(model, rows, tokens_of, out, *, w_recent, card, commit, build, small=None, names=ORDER, ring_c=None, log_146=False,
        truncate=None, stop=None):
    """Every row in order, skipping questions already written (a written one must hold every requested arm: arms are
    never merged into it; #146: and the logs asked for, at the same truncation); development only, so always fail-closed.
    #147: `stop` (every summary in `out` -> a reason or None) is read after each row written; a reason writes STOP and
    stops (fail-closed, not resumed)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'STOP').exists():
        raise Stop(f"{out / 'STOP'} exists: a fail-closed stop is not resumed ({(out / 'STOP').read_text().strip()})")
    done = []
    for row in rows:
        stem = f"{row['pool']}-{row['id']}"
        if (out / f'{stem}.json').exists():
            have = json.loads((out / f'{stem}.json').read_text(encoding='utf-8'))
            missing = [a for a in names if a not in have['kl_mean']]
            missing += [k for k in ('vram_frac', 'vram_frac_cache', 'ram_frac', 'mem_total', 'vram_frac_ring', 'ssd_frac',
                                        'mem_total_nvme')
                        if k not in have]
            missing += [f'{a} churn' for a in names if a in schema.CHURN_ARMS and a not in missing
                        and not set(schema.churn_keys(a)) <= set(have)]   # written before #101's churn fields
            npz = out / f'{stem}.npz'
            logs = set(np.load(npz).files) if npz.exists() else set()
            missing += [f'{a} selection log' for a in names if (a in schema.SEL_ARMS or a in schema.RING_ARMS)
                        and f'sel_{a}' not in logs]
            missing += [f'{a} #146 logs' for a in names if log_146 and a in DIAG_146 and f'wsh_{a}' not in logs]
            if missing:
                raise SystemExit(f'{out / stem}.json was written without {missing}: refusing to merge arms into it '
                                 '(write these arms to another --out)')
            other = {a: ring_c_(a, have.get('ring_c')) for a in names if a in schema.RING_ARMS
                     if ring_c_(a, have.get('ring_c')) != ring_c_(a, ring_c)}
            if other:
                raise SystemExit(f'{out / stem}.json was written at another ring C {other}: refusing to resume it at '
                                 f'{ {a: ring_c_(a, ring_c) for a in other} } (write to another --out)')
            if have.get('truncate') != truncate:
                raise SystemExit(f"{out / stem}.json was written at truncate {have.get('truncate')}: refusing to resume it "
                                 f'at truncate {truncate} (write to another --out)')
            continue
        t0 = time.time()
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        summary, arr = run_question(model, tokens_of(row), row, w_recent=w_recent, card=card, commit=commit, build=build,
                                    small=small, names=names, ring_c=ring_c, log_146=log_146, truncate=truncate)
        bad = [k for k, v in summary['invariants'].items() if not v]
        if bad:
            (out / 'STOP').write_text(f'{stem}: invariants failed: {bad}\n')
            raise Stop(f'{stem}: invariants failed: {bad}')
        np.savez_compressed(out / f'{stem}.npz', **arr)
        write_json_atomic(out / f'{stem}.json', summary)
        peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
        reserved = torch.cuda.max_memory_reserved() / 2**30 if cuda else 0.0
        print(f"ablation {stem} T={row['window_end']} seconds={time.time() - t0:.1f} peak_gb={peak:.2f} "
              f'reserved_gb={reserved:.2f}', flush=True)
        done.append(row['id'])
        why = stop and stop([json.loads(p.read_text(encoding='utf-8')) for p in sorted(out.glob('*.json'))
                             if p.name != PREFILL_CHECK_JSON])
        if why:
            (out / 'STOP').write_text(f'{why}\n')
            raise Stop(why)
    return done


def check_half(rows, heldout_issue):
    """#121: the census rows a replay reads are of one half, each id hashing there (data.half_of); held-out rows of the long
    pool only under #121's registration (heldout_issue == LONG_HELDOUT_ISSUE), and that registration reads held-out only.
    #147's registration (HELDOUT_ISSUE_147) replays #121's held-out census under the same rule, on its 18 rows only
    (check_registration); generation and the census keep #121's alone. Returns the half. Refuses before any model or token
    loads."""
    lying = [r['id'] for r in rows if half_of(r['id']) != r['half']]
    if lying:
        raise SystemExit(f'census rows whose id hashes to the other half: {lying[:5]}')
    halves = {r['half'] for r in rows}
    if len(halves) > 1:
        raise SystemExit(f'a replay of dev and held-out rows together: {sorted(halves)}')
    half = halves.pop() if halves else 'dev'
    try:
        longctx.check_half_issue(half, LONG_HELDOUT_ISSUE if heldout_issue == HELDOUT_ISSUE_147 else heldout_issue)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    return half


def check_registration(cen, ids, heldout_issue):
    """#147: its registration reads #121's 18 held-out rows only: the census's gate_ids must be HELDOUT_ROWS_121, in order
    (a transcription error fails closed), and every id read one of them. Another registration: nothing checked here."""
    if heldout_issue != HELDOUT_ISSUE_147:
        return
    if tuple(cen['gate_ids']) != HELDOUT_ROWS_121:
        raise SystemExit(f"#147: the census's gate_ids are not #121's 18 held-out rows (HELDOUT_ROWS_121): "
                         f"{cen['gate_ids'][:3]}...")
    other = [i for i in ids if i not in HELDOUT_ROWS_121]
    if other:
        raise SystemExit(f"#147 reads #121's 18 held-out rows only (HELDOUT_ROWS_121): {other[:5]}")


def select_rows(cen, ids, longest=False):
    """The census rows of `ids`, in that order; each must be a gate row (and in gate_ids when the census lists them).
    longest: only the row with the largest window end (the smoke's)."""
    by_id = {r['id']: r for r in cen['rows']}
    gate = set(cen['gate_ids'])
    bad = [i for i in ids if i not in by_id or by_id[i]['stratum'] != 'gate' or (gate and i not in gate)]
    if bad:
        raise SystemExit(f'not a gate row of this census: {bad}')
    rows = [by_id[i] for i in ids]
    return [max(rows, key=lambda r: r['window_end'])] if longest and rows else rows


# --- the report --------------------------------------------------------------------------------------------------------------

def _rel(ref, got):
    """max|got - ref|, max|ref| and their ratio; a shape mismatch is an infinite rel (never a pass)."""
    r = float(ref.abs().max())
    if got.shape != ref.shape:
        return dict(abs=math.inf, ref=r, rel=math.inf)
    d = float((got.float() - ref.float()).abs().max())
    return dict(abs=d, ref=r, rel=d / r if r else (0.0 if d == 0 else math.inf))


def _linear_states(cache):
    """{layer: {'conv': fp32 copy, 'recurrent': fp32 copy}} of every linear-attention layer's final cache states."""
    out = {}
    for i, ly in enumerate(getattr(cache, 'layers', None) or []):
        st = {f: getattr(ly, f'{f}_states', None) for f in ('conv', 'recurrent')}
        if all(isinstance(d, dict) and torch.is_tensor(d.get(0)) for d in st.values()):
            out[i] = {f: d[0].detach().float().clone() for f, d in st.items()}
    return out


def prefill_check(model, tokens, n, out):
    """#108 PR 2 (PREFILL_CHECK_TOL, PREFILL_CHECK_STATE_TOL): the one-shot prefill (arms.prefill at n <=
    PREFILL_CHUNK_ABOVE) against the chunked one (arms._prefill_chunked, PREFILL_CHUNK) over tokens[:n]. Gated: rel of
    k_pre and v at the config's first full-attention layer <= PREFILL_CHECK_TOL, and of the recurrent state at its first
    linear-attention layer <= PREFILL_CHECK_STATE_TOL. Printed: every full layer's k_pre and v, every linear layer's conv
    and recurrent state, the last logits. Writes <out>/prefill_check.json (it travels in the pack), frees both prefills,
    then raises Stop on a failure."""
    if not arms.PREFILL_CHUNK < n <= arms.PREFILL_CHUNK_ABOVE:
        raise ValueError(f'prefill check: n = {n} must be over PREFILL_CHUNK ({arms.PREFILL_CHUNK}: two chunks at least) and '
                         f'at most PREFILL_CHUNK_ABOVE ({arms.PREFILL_CHUNK_ABOVE}: the one-shot path)')
    if len(tokens) < n:
        raise ValueError(f'prefill check: the row has {len(tokens)} tokens, fewer than n = {n}')
    types = model.config.layer_types
    full = [i for i, t in enumerate(types) if t == 'full_attention']
    linear = [i for i, t in enumerate(types) if t == 'linear_attention']
    g_full, g_state = full[:1], linear[:1]
    one = arms.prefill(model, tokens, n)
    chunked = arms._prefill_chunked(model, tokens, n)
    if sorted(one.k_pre) != full:
        raise ValueError(f'prefill check: the captured layers {sorted(one.k_pre)} are not the config\'s full layers {full}')
    s1, s2 = _linear_states(one.cache), _linear_states(chunked.cache)          # read before the prefills are freed
    if sorted(s1) != linear:
        raise ValueError(f'prefill check: the one-shot cache\'s linear layers {sorted(s1)} are not the config\'s {linear}')
    none = torch.empty(0)
    res = dict(n=n, chunk=arms.PREFILL_CHUNK, gated_full_layers=g_full, tol=PREFILL_CHECK_TOL, gated_state_layers=g_state,
               state_tol=PREFILL_CHECK_STATE_TOL,
               **{f: {str(ly): _rel(getattr(one, f)[ly], getattr(chunked, f).get(ly, none)) for ly in full}
                  for f in ('k_pre', 'v')},
               **{f: {str(ly): _rel(s1[ly][f], s2.get(ly, {}).get(f, none)) for ly in linear} for f in ('conv', 'recurrent')},
               logits=_rel(one.logits, chunked.logits))
    del one, chunked, s1, s2
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gates = [(f, ly, PREFILL_CHECK_TOL) for f in ('k_pre', 'v') for ly in g_full] + \
        [('recurrent', ly, PREFILL_CHECK_STATE_TOL) for ly in g_state]
    res['failed'] = [f"{f} layer {ly} rel {res[f][str(ly)]['rel']:.4g} > {tol}" for f, ly, tol in gates
                     if not res[f][str(ly)]['rel'] <= tol]                          # a NaN fails
    res['passed'] = not res['failed']
    print(f'prefill check (#108): chunked (chunk {arms.PREFILL_CHUNK}) vs one-shot over {n} tokens; gated: max|d| / max|ref| '
          f'of k_pre and v at full layer {g_full} <= {PREFILL_CHECK_TOL}, of the recurrent state at linear layer {g_state} '
          f'<= {PREFILL_CHECK_STATE_TOL}')
    for f, ly, tol in gates:
        e = res[f][str(ly)]
        print(f"  {f} layer {ly}: max|d| {e['abs']:.4g}, max|ref| {e['ref']:.4g}, rel {e['rel']:.4g} (gated, <= {tol})")
    for f, layers, kind in (('k_pre', full, 'full'), ('v', full, 'full'), ('recurrent', linear, 'linear'),
                            ('conv', linear, 'linear')):
        print(f'  {f} rel per {kind} layer: ' + ' '.join(f"{ly}:{res[f][str(ly)]['rel']:.3g}" for ly in layers))
    lg = res['logits']
    print(f"  logits: max|d| {lg['abs']:.4g}, max|ref| {lg['ref']:.4g}, rel {lg['rel']:.4g} (not gated)")
    print(f"prefill check: {'passed' if res['passed'] else 'FAILED: ' + '; '.join(res['failed'])}", flush=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / PREFILL_CHECK_JSON, res)
    if not res['passed']:
        raise Stop(f"prefill check: the chunked prefill differs from the one-shot over {n} tokens: {'; '.join(res['failed'])}")
    return res


def build_report(rows, cache, warm=None, ring=None, io=None):
    """The registered readout per arm that ran: n, the median per-question kl_mean ratios against E3 and E4, the paired
    sign test against E3; #101's shadow-selected arms' sign tests against E3S, the ratios A6 / A4, A7 / A6 and A7 / A4, the
    median vram_frac per arm with a below-q4 flag, the no-cache churn table (context); A3's mean exact share; #103's page
    cache per (arm, C) from `cache` ({arm: {C: [per-question mean misses]}}, cache_misses; `warm` the same after the
    warm-up, context only), its verdict, the A9 / A7 ratio
    and the early cut. A comparison whose comparator did not run is omitted. Refuses an empty set, a failed invariant, a
    repeated id, mixed runs, or arm sets with no arm in common; rows with different arm sets (a mid-run --arms cut) are
    read on the arms every row has, each dropped arm counted in rep['dropped']."""
    if not rows:
        raise ValueError('no ablation summaries')
    for k in ('pool', 'harness_commit', 'card', 'build'):
        if len({r[k] for r in rows}) > 1:
            raise ValueError(f'the summaries mix {k}: {sorted({r[k] for r in rows})}')
    failed = [r['id'] for r in rows if not all(r['invariants'].values())]
    if failed:
        raise ValueError(f'invariants failed for {failed}')
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('a question is counted twice')
    sets = [set(r['kl_mean']) for r in rows]
    common = set.intersection(*sets)
    if not common:
        raise ValueError(f'the summaries have no arm in common: {sorted(tuple(sorted(s)) for s in sets)}')
    ran = tuple(a for a in ORDER if a in common)
    # a mid-run --arms cut (#97): the rows are read on the arms every row has; each dropped arm is counted, not hidden
    dropped = {a: sum(a in s for s in sets) for a in ORDER if a in set.union(*sets) - common}

    def kl(a):
        return [r['kl_mean'][a] for r in rows]

    def ratio(a, c):
        return float(np.median([x / y for x, y in zip(kl(a), kl(c), strict=True)]))

    out = {}
    for a in ran:
        if a == 'E3':
            continue
        e = dict(n=len(rows))
        for c in ('E3', 'E4', *EXTRA_RATIOS.get(a, ())):
            if c in ran:
                e[f'ratio_{c.lower()}_median'] = ratio(a, c)
        if 'E3' in ran:
            e['sign_e3'] = sign_test(kl(a), kl('E3'))
        if a in schema.CHURN_ARMS and 'E3S' in ran:
            e['sign_e3s'] = sign_test(kl(a), kl('E3S'))
        out[a] = e
    rep = dict(n=len(rows), ids=ids, pool=rows[0]['pool'], harness_commit=rows[0]['harness_commit'], card=rows[0]['card'],
               build=rows[0]['build'], arms=out, a3_M={r['id']: r['a3_M'] for r in rows},
               note='development rows only, exploratory (#99, #101); KL ratios are per-question kl_mean ratios, medians by '
                    'numpy.median; the sign tests are report.sign_test against E3, and for the shadow-selected arms with '
                    'M > 0 also against E3S; vram_frac is resident KV bits / (16·T), ablation.vram_frac')
    rep['vram'] = {}
    for a in ran:
        v = [r['vram_frac'][a] for r in rows]
        rep['vram'][a] = dict(median=_median(v), max=max(v), median_128k=_median([r['vram_frac_128k'][a] for r in rows]),
                              below_q4=max(v) < Q4_FRAC)      # Amendment 2: on every row
    logged = [a for a in schema.SEL_ARMS if a in ran]
    if [a for a in logged if a not in cache]:
        raise ValueError(f'no cache misses (selection log) for {[a for a in logged if a not in cache]}')
    rep['cache'] = {a: {c: dict(misses_mean_median=_median(cache[a][c]), vram_128k_max=max(_v128(rows, a, c)),
                                vram_max=max(r['vram_frac_cache'][a][str(c)] for r in rows)) for c in schema.CACHE_C}
                    for a in logged}
    for a in (a for a in logged if warm and a in warm):        # context only: excludes the warm-up; the verdict never reads it
        for c in schema.CACHE_C:
            rep['cache'][a][c]['misses_warm_mean_median'] = _median(warm[a][c])
    untrusted, tripped = set(), False                # #105: a tripped floor distrusts a sign test between arms within 2x
    if 'E1b' in ran and 'E3S' in ran:
        rep['noise_floor'] = noise_floor(rows)
        tripped = rep['noise_floor']['tripped']
        if tripped:
            e3s = rep['noise_floor']['e3s_median']
            untrusted = {a for a in ran if a != 'E3S' and _within(_median(kl(a)), e3s)}
    if rep['pool'] == longctx.POOL and any(r.get('half') == 'heldout' and 'A16R' in r['kl_mean'] for r in rows):   # #147
        rep['verdict_147'] = verdict_147(rows, ring or {}, io or {})
    elif rep['pool'] == longctx.POOL and any(a in r['kl_mean'] for r in rows for a in NEW_132):   # #132, before #131's
        rep['verdict_132'] = verdict_132(rows, ring or {}, io or {})
    elif rep['pool'] == longctx.POOL and any(a in r['kl_mean'] for r in rows for a in NEW_131):   # #131, before #121's E2S
        rep['verdict_131'] = verdict_131(rows, ring or {}, io or {})
        rep['standard_135'] = {a: {f'ratio_{c.lower()}_median': _ratio_med(rows, a, c) for c in ('E2', 'E3')}
                               for a in UNIT_ARMS_131}        # #135: reported, never gated (None: E2 / E3 not run)
    elif rep['pool'] == longctx.POOL and any(r.get('half') == 'heldout' or 'E2S' in r['kl_mean'] for r in rows):   # #121
        rep['verdict_121'] = verdict_121(rows, ring or {}, io or {})
    elif rep['pool'] == longctx.POOL and any(a in r['kl_mean'] for r in rows for a in NEW_113):   # #113's own reading
        if not any('A12' in r['kl_mean'] for r in rows):                                     # every rule reads vs A12
            raise ValueError('#113 readout: no row ran A12, the arm every candidate is read against')
        rep['verdict_113'] = verdict_113(rows, ring or {}, io or {})
    elif rep['pool'] == longctx.POOL and 'A12' in ran and 'E3S' in ran:    # #108: the long-context rows' own reading,
        rep['verdict_108'] = verdict_108(rows, cache, warm, untrusted)    # in place of #103's and #105's verdict
    else:
        rep['verdict'] = verdict(rows, ran, cache, untrusted)
    for k in ('flip_rate', 'kl_top1024'):      # #135's top-1 flip rate, StrataFlux's top-1,024 KL: per question, reported only
        if all(k in r for r in rows):
            rep[k] = {a: dict(per_question={r['id']: r[k][a] for r in rows}, median=_median([r[k][a] for r in rows]))
                      for a in ran}
    cands = [a for a in CANDIDATES if a in ran and 'E3S' in ran]
    if cands:
        rep['early_cut_105'] = {a: dict(wins=out[a]['sign_e3s']['wins'], losses=out[a]['sign_e3s']['losses'],
                                        state=_cut_state(out[a]['sign_e3s']), trusted=a not in untrusted) for a in cands}
        rep['can_stop'] = all(e['state'] != 'open' and e['trusted'] for e in rep['early_cut_105'].values())
    pairs = {k: (x, y) for k, (x, y) in ATTRIBUTION.items() if x in ran and y in ran}
    if pairs:
        rep['attribution'] = {}
        for k, (x, y) in pairs.items():
            mx, my = _median(kl(x)), _median(kl(y))
            rep['attribution'][k] = dict(a=x, b=y, ratio_median=ratio(x, y), sign=sign_test(kl(x), kl(y)),
                                         lower=x if mx < my else y if my < mx else None,
                                         trusted=not (tripped and _within(mx, my)))
    if 'A9' in ran and 'A7' in ran:
        med = ratio('A9', 'A7')
        rep['a9_a7'] = dict(median=med, confirms=med < A9_A7_CONFIRMS)
    if 'E3S' in ran and [a for a in ('A9', 'A10') if a in ran]:
        rep['early_cut'] = {a: dict(losses=out[a]['sign_e3s']['losses'], cut=out[a]['sign_e3s']['losses'] > CUT_LOSSES)
                            for a in ('A9', 'A10') if a in ran}
        rep['neither_wins'] = all(out[a]['sign_e3s']['wins'] < WINS for a in rep['early_cut'])
    if dropped:
        rep['dropped'] = dropped
    if 'A3' in ran:
        rep['a3_share_mean'] = float(np.mean([r['a3_share'] for r in rows]))
    churn = {}
    for a in (a for a in schema.CHURN_ARMS if a in ran):
        c = {f'misses_{s}_median': _median([r[k] for r in rows]) for s, k in zip(schema.CHURN_STATS, schema.churn_keys(a),
                                                                                 strict=True)}
        churn[a] = dict(c, budget=G1_BUDGET, under_g1=c['misses_mean_median'] <= G1_BUDGET, budget_bf16=G1_BF16,
                        under_bf16=c['misses_mean_median'] <= G1_BF16)
    if churn:
        rep['churn'] = churn
    return rep


def _v128(rows, a, c):
    return [r['vram_frac_cache_128k'][a][str(c)] for r in rows]


def noise_floor(rows):
    """#105: median KL(E1b) / median KL(E3S), a ratio of the medians across questions; tripped at >= NOISE_FLOOR, compared
    multiplicatively (E1b may be exactly 0 on a deterministic card)."""
    e1b, e3s = (_median([r['kl_mean'][a] for r in rows]) for a in ('E1b', 'E3S'))
    return dict(e1b_median=e1b, e3s_median=e3s, ratio=e1b / e3s if e3s else math.inf, tripped=e1b >= NOISE_FLOOR * e3s)


def _within(x, ref):
    """x within NOISE_WITHIN x of ref, both ways, inclusive: ref / 2 <= x <= 2 ref."""
    return ref <= NOISE_WITHIN * x and x <= NOISE_WITHIN * ref


def _cut_state(st):
    """#105's early cut of a candidate against E3S: more than CUT_LOSSES losses is cut, at least WINS wins decided."""
    return 'cut' if st['losses'] > CUT_LOSSES else 'decided' if st['wins'] >= WINS else 'open'


def verdict(rows, ran, cache, untrusted=()):
    """#103's adoption rule (with its Amendment 1) and #105's: for every logged arm that ran and every C in CACHE_C,
    (1) VRAM: vram_frac with the C-page cache at T 131,072 (vram_frac_cache_128k) < E3's 0.28125 on every row (the max
    over rows); (2) wins against E3S >= 13 of the n rows (n as it is, not rescaled), counted as not met for an arm in
    `untrusted` (#105's noise floor); (3) the median across questions of the per-question mean cache misses <= G1 at the
    arm's page (g1: 5.05 for a q8_0 refine, 2.685 for a bf16 one). Adopted: of the pairs meeting all three, the lowest
    median vram_frac_cache_128k; every pair tied there."""
    out = {}
    for a in (a for a in schema.SEL_ARMS if a in ran):
        wins = sign_test([r['kl_mean'][a] for r in rows], [r['kl_mean']['E3S'] for r in rows])['wins'] \
            if 'E3S' in ran else None
        trusted, bound = a not in untrusted, g1(a)
        for c in schema.CACHE_C:
            v, mis = _v128(rows, a, c), _median(cache[a][c])
            out[(a, c)] = dict(vram_max=max(v), vram_met=max(v) < Q4_FRAC, wins=wins, n=len(rows),
                               sign_met=trusted and wins is not None and wins >= WINS, misses_median=mis,
                               misses_met=mis <= bound, vram_median=_median(v), g1=bound, sign_trusted=trusted)
    ok = [k for k, v in out.items() if v['vram_met'] and v['sign_met'] and v['misses_met']]
    low = min((out[k]['vram_median'] for k in ok), default=None)
    return dict(pairs=out, adopted=[k for k in ok if out[k]['vram_median'] == low])


def verdict_108(rows, cache, warm=None, untrusted=()):
    """#108's reading rule (registered on the issue before any run), for A12 on the long-context rows:
    1. A12 vs E3S: wins >= WINS (13) of n over all rows (n as it is, noted when not 18);
    2. the noise floor as #105's, fail-closed: rule 1 is not met when A12 is in `untrusted`;
    3. the early cut: more than CUT_LOSSES (5) losses is cut (_cut_state);
    4. per C in DESIGN_C, on the decision-bin rows (T = window_end in [120,000, 131,072]): the median across questions of
       the per-question mean LRU misses from step 1 (cache[A12][C], cache_sim.question_stats) <= g1('A12') (5.05), AND the
       max over those rows of vram_frac_cache at the row's own T (not 128K) < Q4_FRAC. Design C: the smallest C passing 4,
       given rule 1; else none;
    5. context: the same per C on the context-bin rows ([64,000, 96,000)), the first C of DESIGN_C whose misses meet G1 in
       each bin, and the warm-up-excluded misses (`warm`, never read by 1-4);
    6. with no design C: the smallest C of DESIGN_C meeting rule 4's misses on the decision bin, and its vram_frac.
    `cache` and `warm` are aligned with `rows` by position (cache_misses appends in the rows' order)."""
    a, bound = 'A12', g1('A12')
    st = sign_test([r['kl_mean'][a] for r in rows], [r['kl_mean']['E3S'] for r in rows])
    trusted = a not in untrusted
    out = dict(wins=st['wins'], losses=st['losses'], ties=st['ties'], p=st['p'], n=len(rows), trusted=trusted,
               rule1=trusted and st['wins'] >= WINS, cut=_cut_state(st), g1=bound)
    for name in ('decision', 'context'):
        idx = [i for i, r in enumerate(rows) if longctx.long_bin(r['window_end']) == name]
        out[f'n_{name}'] = len(idx)
        per = {}
        for c in schema.CACHE_C:
            mis = _median([cache[a][c][i] for i in idx]) if idx else None
            v = max(rows[i]['vram_frac_cache'][a][str(c)] for i in idx) if idx else None
            w = _median([warm[a][c][i] for i in idx]) if idx and warm and a in warm else None
            per[c] = dict(misses_median=mis, misses_met=mis is not None and mis <= bound, vram_max=v,
                          vram_met=v is not None and v < Q4_FRAC, misses_warm_median=w)
        out[name] = per
        out.setdefault('first_misses', {})[name] = next((c for c in DESIGN_C if per[c]['misses_met']), None)
    out['rule4_pass'] = [c for c in DESIGN_C if out['decision'][c]['misses_met'] and out['decision'][c]['vram_met']]
    out['design_c'] = out['rule4_pass'][0] if out['rule1'] and out['rule4_pass'] else None
    return out


def _pairs(rows, a, c):
    """The (KL(a), KL(c)) pairs and their row indices over the rows holding both (an arm cut from later rows is read on the
    rows it ran)."""
    idx = [i for i, r in enumerate(rows) if a in r['kl_mean'] and c in r['kl_mean']]
    return idx, [rows[i]['kl_mean'][a] for i in idx], [rows[i]['kl_mean'][c] for i in idx]


def _ratio_med(rows, a, c):
    _, x, y = _pairs(rows, a, c)
    return float(np.median([p / q for p, q in zip(x, y, strict=True)])) if x else None


def _dec(rows, idx):
    return [i for i in idx if longctx.long_bin(rows[i]['window_end']) == 'decision']


def _io_cols(rows, a, idx, dec, misses, q):
    """#113 Amendments 2-3 (and #121's report): an arm's I/O columns at its ring C (ring_c_of the rows): io_bytes_per_token
    (and at 4 KiB sectors) from the median decision-bin misses; from `q` (ring_io per row, or None) the median per bin of
    each question's p95 / p99 per layer-step I/O bytes; the RAM cache {R: C + R, misses, p95, exclusive / inclusive RAM bytes
    and the NVMe-tier mem_total max with it}. Computed, never measured."""
    t = dict(io_bytes_per_token=None if misses is None else misses * page_bytes(a) * IO_LAYERS,
             io_bytes_per_token_4k=None if misses is None else misses * units_per_page(a) * read_unit_bytes_4k(a) * IO_LAYERS)
    for k in ('p95', 'p99'):
        t[f'io_{k}'] = None if q is None else {
            b: _median(v) if (v := [q[i][k] for i in idx if q[i] is not None and longctx.long_bin(rows[i]['window_end'])
                                    == b]) else None for b in ('decision', 'context')}
    rq = [q[i]['ram'] for i in dec if q[i] is not None and q[i]['ram'] is not None] if q else []
    c = ring_c_of(rows, a) if a in RING_C else None

    def form(R, f):
        b = ram_cache_bytes(a, R, f, c)
        return dict(ram_bytes=b, mem_total_nvme=max(rows[i]['mem_total_nvme'][a] + b / (KV_BYTES_BF16_PER_TOKEN
                                                                                          * rows[i]['window_end'])
                                                    for i in dec))
    t['ram_cache'] = {R: dict(C=c + R, misses_median=_median([x[R]['misses'] for x in rq]),
                              io_p95_median=_median([x[R]['p95'] for x in rq]),
                              **{f: form(R, f) for f in ('exclusive', 'inclusive')}) for R in RAM_R} if rq else None
    return t


def _sign_rule(st, n):
    """#121's sign-test bar: at n >= ROWS, wins >= WINS and fewer losses than wins; below, the one-sided p < ALPHA_121."""
    if n >= ROWS:
        return f'wins >= {WINS} of {ROWS}, fewer losses than wins', st['wins'] >= WINS and st['losses'] < st['wins']
    return f'one-sided sign test p < {ALPHA_121}', st['p'] < ALPHA_121


def verdict_121(rows, ring, io=None):
    """#121's reading rule (registered on the issue before any held-out row), every arm on the rows it ran.
    Refuses rows that are not #121's: an id that does not hash to held-out, a ring C other than RING_C_121, no A12.
    - noise floor (#105's, fail-closed): median KL(E1b) / median KL(E3S) >= NOISE_FLOOR trips it; then H1 is not trusted when
      A12's median KL is within NOISE_WITHIN x of E3S's, and not met. No E1b: not trusted.
    - H1: A12 vs E3S, _sign_rule over the rows holding both.
    - H2: the median per-question KL(A12) / KL(E2) <= BAR_E2 (all rows); the max vram_frac_ring of A12 on the decision bin
      < Q4_FRAC; the max NVMe-tier mem_total there <= BAR_MEM. KL / E2S is reported, not gated.
    - H3: A12's median ring misses on the decision bin (LRU at its C = 48, from step 1) <= g1('A12').
    - primary: H1, H2 and H3. S1 and S2 only on a primary pass:
      S1 A16 (C = 64) vs A12, _sign_rule with p < ALPHA_121 at n >= ROWS too; its decision-bin ring misses (units / 16) <=
      g1('A16'); its ring VRAM max < Q4_FRAC; its NVMe-tier mem_total max <= BAR_MEM. Its I/O (4 KiB) is reported.
      S2 A20: the median KL(A20) / KL(A12) <= A20_RATIO and the one-sided sign test of A12 beating A20 has p >= ALPHA_121.
    - reported, never gated: the I/O columns (_io_cols), and h = median (KL(A12) - KL(E2S)) / KL(A12) per bin; b needs A19,
      which is not an arm of #121, so it is not computed."""
    io = io or {}
    wrong = [r['id'] for r in rows if half_of(r['id']) != 'heldout' or r.get('half') != 'heldout']
    if wrong:
        raise ValueError(f'#121 readout: rows not of the held-out half (by id hash or by their recorded half): {wrong[:5]}')
    lacking = {r['id']: [a for a in ARMS_121 if a not in r['kl_mean']] for r in rows}
    lacking = {q: a for q, a in lacking.items() if a}
    if lacking:
        raise ValueError(f'#121 readout: held-out rows without an arm #121 requires ({ARMS_121}): '
                         f'{dict(list(lacking.items())[:5])}')
    for a, c in RING_C_121.items():
        if any(a in r['kl_mean'] for r in rows) and ring_c_of(rows, a) != c:
            raise ValueError(f'#121 readout: {a} ran at ring C {ring_c_of(rows, a)}, registered at {c}')

    def kl(a, c):
        return _pairs(rows, a, c)

    def dec_max(key, a):
        return max((rows[i][key][a] for i in _dec(rows, [i for i, r in enumerate(rows) if a in r['kl_mean']])),
                   default=None)

    def dec_misses(a):
        idx = _dec(rows, [i for i, r in enumerate(rows) if a in r['kl_mean']])
        return _median([ring[a][i] for i in idx]) if a in ring and idx else None

    out = dict(n=len(rows), n_decision=len(_dec(rows, range(len(rows)))))
    out['n_context'] = out['n'] - out['n_decision']
    trusted = False
    if any('E1b' in r['kl_mean'] for r in rows) and any('E3S' in r['kl_mean'] for r in rows):
        e1b, e3s = _median(kl('E1b', 'E3S')[1]), _median(kl('E1b', 'E3S')[2])
        a12 = _median(kl('A12', 'E3S')[1])
        nf = dict(e1b_median=e1b, e3s_median=e3s, ratio=e1b / e3s if e3s else math.inf, tripped=e1b >= NOISE_FLOOR * e3s,
                  a12_within=_within(a12, e3s))
        out['noise_floor'] = nf
        trusted = not (nf['tripped'] and nf['a12_within'])
    _, x, y = kl('A12', 'E3S')
    st = sign_test(x, y)
    rule, met = _sign_rule(st, len(x))
    out['h1'] = dict(n=len(x), **{k: st[k] for k in ('wins', 'losses', 'ties', 'n_eff', 'p')}, rule=rule, trusted=trusted,
                     met=met and trusted)
    h2 = dict(ratio_e2_median=_ratio_med(rows, 'A12', 'E2'), ratio_e2s_median=_ratio_med(rows, 'A12', 'E2S'),
              vram_max=dec_max('vram_frac_ring', 'A12'), mem_max=dec_max('mem_total_nvme', 'A12'))
    h2['kl_met'] = h2['ratio_e2_median'] is not None and h2['ratio_e2_median'] <= BAR_E2
    h2['vram_met'] = h2['vram_max'] is not None and h2['vram_max'] < Q4_FRAC
    h2['mem_met'] = h2['mem_max'] is not None and h2['mem_max'] <= BAR_MEM
    h2['met'] = h2['kl_met'] and h2['vram_met'] and h2['mem_met']
    out['h2'] = h2
    h3 = dict(misses_median=dec_misses('A12'), g1=g1('A12'), c=ring_c_of(rows, 'A12'))
    h3['met'] = h3['misses_median'] is not None and h3['misses_median'] <= h3['g1']
    out['h3'] = h3
    out['primary'] = out['h1']['met'] and h2['met'] and h3['met']
    table = {}
    for a in (x for x in ARMS_121 if any(x in r['kl_mean'] for r in rows)):
        idx = [i for i, r in enumerate(rows) if a in r['kl_mean']]
        dec = _dec(rows, idx)
        table[a] = dict(n=len(idx), kl_median=_median([rows[i]['kl_mean'][a] for i in idx]),
                        ratio_a12_median=_ratio_med(rows, a, 'A12'), ratio_e2_median=_ratio_med(rows, a, 'E2'),
                        ratio_e2s_median=_ratio_med(rows, a, 'E2S'),
                        vram_max=max((rows[i]['vram_frac_ring'].get(a, rows[i]['vram_frac'][a]) for i in dec), default=None),
                        mem_total_nvme_max=max((rows[i]['mem_total_nvme'][a] for i in dec), default=None),
                        mem_total_max=max((rows[i]['mem_total'][a] for i in dec), default=None),
                        c=ring_c_of(rows, a) if a in RING_C else None, misses_median=dec_misses(a))
        table[a].update(_io_cols(rows, a, idx, dec, table[a]['misses_median'], io.get(a)))
    out['table'] = table
    out['s1'] = out['s2'] = None
    if out['primary'] and 'A16' in table:
        _, x, y = kl('A16', 'A12')
        st = sign_test(x, y)
        rule, met = _sign_rule(st, len(x))
        s1 = dict(n=len(x), **{k: st[k] for k in ('wins', 'losses', 'ties', 'p')}, rule=rule,
                  sign_met=met and st['p'] < ALPHA_121, c=table['A16']['c'], misses_median=table['A16']['misses_median'],
                  g1=g1('A16'), vram_max=table['A16']['vram_max'], mem_max=table['A16']['mem_total_nvme_max'],
                  io_4k=table['A16']['io_bytes_per_token_4k'], io_4k_a12=table['A12']['io_bytes_per_token_4k'])
        s1['misses_met'] = s1['misses_median'] is not None and s1['misses_median'] <= s1['g1']
        s1['vram_met'] = s1['vram_max'] is not None and s1['vram_max'] < Q4_FRAC
        s1['mem_met'] = s1['mem_max'] is not None and s1['mem_max'] <= BAR_MEM
        s1['met'] = s1['sign_met'] and s1['misses_met'] and s1['vram_met'] and s1['mem_met']
        out['s1'] = s1
    if out['primary'] and 'A20' in table:
        _, x, y = kl('A12', 'A20')
        st = sign_test(x, y)                       # A12's KL lower is A12's win: p is that of A12 beating A20
        s2 = dict(n=len(x), a12_wins=st['wins'], a20_wins=st['losses'], ties=st['ties'], p_a12_beats=st['p'],
                  ratio_a12_median=table['A20']['ratio_a12_median'])
        s2['ratio_met'] = s2['ratio_a12_median'] is not None and s2['ratio_a12_median'] <= A20_RATIO
        s2['sign_met'] = st['p'] >= ALPHA_121
        s2['met'] = s2['ratio_met'] and s2['sign_met']
        out['s2'] = s2
    diag = {}
    for name in ('decision', 'context', 'all'):
        idx = [i for i in kl('A12', 'E2S')[0] if name == 'all' or longctx.long_bin(rows[i]['window_end']) == name]
        h = [(rows[i]['kl_mean']['A12'] - rows[i]['kl_mean']['E2S']) / rows[i]['kl_mean']['A12'] for i in idx
             if rows[i]['kl_mean']['A12']]
        diag[name] = dict(n=len(idx), h=_median(h) if h else None, b=None,
                          b_note='b needs A19 (3x the refine budget), which is not an arm of #121: not computed')
    out['diagnostics'] = diag
    return out


def kl_topk(lp_ref, logits, k=TOPK_SF, chunk=64):
    """Per step, StrataFlux's truncated KL (App. A), reported only: the reference's top k tokens by lp_ref (log-probs) and one
    "other" bucket holding the rest of each distribution's mass, KL(p_ref || p_arm) over those k + 1 outcomes, in fp64. It
    is never above the full KL (bucketing loses information). Returns a CPU float32 tensor [steps]."""
    out = []
    for i in range(0, logits.shape[0], chunk):
        lr = torch.log_softmax(lp_ref[i:i + chunk].double(), -1)   # renormalised: a bf16/fp32 lp_ref sums to 1 only roughly,
        lp = torch.log_softmax(logits[i:i + chunk].double(), -1)   # and the gap would land in 'other'
        idx = torch.topk(lr, min(k, lr.shape[-1]), -1).indices
        a, b = lr.gather(-1, idx), lp.gather(-1, idx)
        pa, pb = a.exp(), b.exp()
        oa = (1 - pa.sum(-1)).clamp_min(0)
        ob = (1 - pb.sum(-1)).clamp_min(1e-300)
        other = torch.where(oa > 0, oa * (oa.clamp_min(1e-300).log() - ob.log()), torch.zeros_like(oa))
        out.append(((pa * (a - b)).sum(-1) + other).float().cpu())
    return torch.cat(out)


def verdict_131(rows, ring, io=None):
    """#131's reading rule (registered on the issue before any run), on #113's 15 dev rows (DEV_ROWS_131). Refuses another
    row, a row without one of ARMS_131, and A16 or a variant at a ring C other than RING_C_131's 64.
    - rule(a): the median per-question KL(a) / KL(E2) <= BAR_E2 (gated for L and LR), the median KL(a) / KL(A16) <=
      A20_RATIO, and A16 beating a (a lower KL) on at most LOSSES_131 rows; ties are no win. The one-sided sign test of A16
      beating a is reported, not gated.
    - L: rule(A16L) with the E2 bar; R: rule(A16R) without it; LR: rule(A16LR) under L's, only when L and R both pass.
      KL / E2S, the secondary (harder) bar, is reported in each rule and never gated (the pre-run amendment).
    - reported per arm: n, the median KL and its ratios to E2, E3, E2S and A16; the median top-1 flip rate (rows that
      record it); VRAM only (vram_max: the ring's, for a ring arm; max over rows); mem_total and its NVMe tier (max),
      ssd_frac (max, the NVMe store); the ring misses (median, page-equivalents) and _io_cols; for the late arms the medians
      over rows of their late columns (late_summary). At n other than ROWS_131 the bars do not move."""
    io = io or {}
    other = [r['id'] for r in rows if r['id'] not in DEV_ROWS_131 or half_of(r['id']) != 'dev'
             or r.get('half', 'dev') != 'dev']
    if other:
        raise ValueError(f"#131 readout: rows not among #113's 15 dev rows (DEV_ROWS_131): {other[:5]}")
    lacking = {r['id']: [a for a in ARMS_131 if a not in r['kl_mean']] for r in rows}
    lacking = {q: a for q, a in lacking.items() if a}
    if lacking:
        raise ValueError(f'#131 readout: rows without an arm #131 requires ({ARMS_131}): {dict(list(lacking.items())[:5])}')
    for a, c in RING_C_131.items():
        if ring_c_of(rows, a) != c:
            raise ValueError(f'#131 readout: {a} ran at ring C {ring_c_of(rows, a)}, registered at {c}')

    def rule(a, e2_gated):
        return _vs_a16(rows, a, e2_gated, A20_RATIO, LOSSES_131)

    n = len(rows)
    out = dict(n=n, losses_bar=LOSSES_131, l=rule('A16L', True), r=rule('A16R', False),
               note='' if n == ROWS_131 else f'n = {n}, not the registered {ROWS_131}; the bars do not move',
               partial=n < ROWS_131)
    out['lr'] = rule('A16LR', True) if out['l']['met'] and out['r']['met'] else None
    table = {}
    for a in ARMS_131:
        t = _arm_cols(rows, a, ring, io)
        t['late'] = None
        if a in schema.LATE_ARMS:
            col = {k: [r['late'][a][k] for r in rows] for k in schema.LATE_KEYS}
            t['late'] = dict(steps_median=_median(col['steps']), units_mean_median=_median(col['units_mean']),
                             kl_late_median=_median(col['kl_late']), kl_all_median=_median(col['kl_all']),
                             mass_median=_median(col['mass_median']), mass_p99=_median(col['mass_p99']),
                             mass_p99_max=max(col['mass_p99']), units_mean_1_median=_median(col['units_mean_1']),
                             mass_median_1=_median(col['mass_median_1']), mass_p99_1=_median(col['mass_p99_1']))
        table[a] = t
    out['table'] = table
    return out


def _vs_a16(rows, a, e2_gated, ratio_bar, losses_bar):
    """#131 / #147: arm a against A16: the median KL(a) / KL(E2) <= BAR_E2 (gated when e2_gated), the median KL(a) / KL(A16)
    <= ratio_bar, and A16 beating a (a lower KL) on at most losses_bar rows; ties are no win. The one-sided sign test of A16
    beating a and the median KL / E2S are reported, not gated."""
    _, x, y = _pairs(rows, 'A16', a)
    st = sign_test(x, y)                       # A16's KL lower is A16's win
    e = dict(arm=a, n=len(x), ratio_e2_median=_ratio_med(rows, a, 'E2'), ratio_a16_median=_ratio_med(rows, a, 'A16'),
             ratio_e2s_median=_ratio_med(rows, a, 'E2S'), a16_wins=st['wins'], a16_losses=st['losses'], ties=st['ties'],
             p_a16_beats=st['p'], e2_gated=e2_gated)
    e['e2_met'] = e['ratio_e2_median'] <= BAR_E2
    e['ratio_met'] = e['ratio_a16_median'] <= ratio_bar
    e['wins_met'] = st['wins'] <= losses_bar
    e['met'] = (e['e2_met'] or not e2_gated) and e['ratio_met'] and e['wins_met']
    return e


def verdict_147(rows, ring, io=None):
    """#147's rule (registered on the issue before any run, as amended): the held-out confirmation on #121's 18 held-out rows
    (HELDOUT_ROWS_121). Refuses another row (a dev row above all), a row without one of ARMS_147, and a ring arm at a ring C
    other than RING_C_147's 64. Each candidate (CANDIDATES_147) is confirmed when _vs_a16 holds with the E2 bar gated,
    RATIO_147 and LOSSES_147, and the fast cut has not dropped it (fast_drops_147); the pick among the confirmed is pick_147's
    on the order values (_order_147), A16 when none; a partial readout (n under ROWS_147, the bars unmoved) picks nothing.
    Reported per arm (_arm_cols): the ratios to E2, E3, E2S and A16, the top-1 flip, VRAM, mem_total with the refine store
    in RAM and on NVMe, ssd_frac, the ring misses and the I/O per token (raw and at 4 KiB sectors); and the median p99 KL.
    Also #131's dev readout of A16R (DEV_131_A16R)."""
    io = io or {}
    other = [r['id'] for r in rows if r['id'] not in HELDOUT_ROWS_121 or half_of(r['id']) != 'heldout'
             or r.get('half') != 'heldout']
    if other:
        raise ValueError(f"#147 readout: rows not among #121's 18 held-out rows (HELDOUT_ROWS_121): {other[:5]}")
    lacking = {r['id']: [a for a in ARMS_147 if a not in r['kl_mean']] for r in rows}
    lacking = {q: a for q, a in lacking.items() if a}
    if lacking:
        raise ValueError(f'#147 readout: rows without an arm #147 requires ({ARMS_147}): {dict(list(lacking.items())[:5])}')
    for a, c in RING_C_147.items():
        if ring_c_of(rows, a) != c:
            raise ValueError(f'#147 readout: {a} ran at ring C {ring_c_of(rows, a)}, registered at {c}')
    n = len(rows)
    cands = {a: _vs_a16(rows, a, True, RATIO_147, LOSSES_147) for a in CANDIDATES_147}
    drops = fast_drops_147(rows)
    table = {a: dict(_arm_cols(rows, a, ring, io), kl_p99_median=_median([x['kl_p99'][a] for x in rows])) for a in ARMS_147}
    order = {a: _order_147(rows, a, table[a]) for a in CANDIDATES_147}
    confirmed = [a for a in CANDIDATES_147 if cands[a]['met'] and drops[a] is None]
    pick = None if n < ROWS_147 else pick_147(confirmed, order)
    outcome = ('partial: no pick' if pick is None else 'none confirmed: A16 stays the design point' if pick == 'A16'
               else f"confirmed: {', '.join(confirmed)}; the design point: {pick} (pick_147's order)")
    return dict(n=n, losses_bar=LOSSES_147, cands=cands, confirmed=confirmed, pick=pick, order=order, outcome=outcome,
                partial=n < ROWS_147,
                note='' if n == ROWS_147 else f'n = {n}, not the registered {ROWS_147}; the bars do not move',
                fast_cut=drops, dev=DEV_131_A16R, table=table)


def _order_147(rows, a, t):
    """#147 Amendment 1's order values for candidate a (max over rows, as #132's columns): mem_total with the refine store in
    RAM and VRAM only, each with the fp16 scale metadata added for META_ARMS_147 (META_BITS_132 over the eligible tokens);
    the raw refine bytes per token, the read units' own bytes x reads (io_bytes_per_token, not the 4 KiB sector figure)."""
    def meta(r):
        return META_BITS_132 * _meta_eligible(r, a) if a in META_ARMS_147 else 0.0
    return dict(mem_meta_max=max(r['mem_total'][a] + meta(r) for r in rows), io_raw=t['io_bytes_per_token'],
                vram_meta_max=max(_vram_only(r, a) + meta(r) for r in rows))


ORDER_147 = ('mem_meta_max', 'io_raw', 'vram_meta_max')


def pick_147(confirmed, order):
    """#147 Amendment 1: the design point among the confirmed candidates, the lowest by ORDER_147 (mem_total, then raw refine
    bytes per token, then VRAM; a missing value last); none confirmed, A16 stays."""
    if not confirmed:
        return 'A16'
    return min(confirmed, key=lambda a: tuple(math.inf if order[a][k] is None else order[a][k] for k in ORDER_147))


def fast_drops_147(rows):
    """#147's fast cut, per candidate (as amended): checked once, on the first FAST_CUT_ROWS_147 rows in run order
    (HELDOUT_ROWS_121's, not the id order the summaries are read in); a candidate whose median KL / A16 there is over
    FAST_CUT_147 is dropped for good. Fewer rows: none dropped. {candidate: the reason, else None}."""
    first = sorted(rows, key=lambda r: HELDOUT_ROWS_121.index(r['id']))[:FAST_CUT_ROWS_147]
    out = {a: None for a in CANDIDATES_147}
    if len(first) < FAST_CUT_ROWS_147:
        return out
    for a in CANDIDATES_147:
        x = _ratio_med(first, a, 'A16')
        if x is not None and x > FAST_CUT_147:
            out[a] = (f'#147 fast cut: {a} dropped, median KL / A16 {x:.3f} > {FAST_CUT_147} after {FAST_CUT_ROWS_147} '
                      'rows (run order)')
    return out


def fast_cut_147(rows):
    """#147's fast cut as the run's `stop` (--fast-cut-147): both candidates dropped (fast_drops_147) stops the run. Returns
    the reason, else None."""
    d = fast_drops_147(rows)
    if any(v is None for v in d.values()):
        return None
    return '; '.join(d.values()) + ': both candidates dropped, stop, pull and root-cause (registered on #147)'


def _vram_only(r, a):
    """A row's VRAM for arm a: its ring's (a ring arm) else vram_frac."""
    return r['vram_frac_ring'][a] if a in r['vram_frac_ring'] else r['vram_frac'][a]


def _arm_cols(rows, a, ring, io):
    """#131 / #132: an arm's reported columns: the median KL, its ratios to E2, E3, E2S and A16, the median top-1 flip rate
    and top-1,024 KL (None for rows without them), VRAM only, mem_total on both tiers and ssd_frac (max over rows), its ring
    C, its median ring misses and _io_cols."""
    n = len(rows)
    idx = list(range(n))
    mis = _median([ring[a][i] for i in idx]) if a in ring else None
    t = dict(n=n, kl_median=_median([r['kl_mean'][a] for r in rows]), ratio_e2_median=_ratio_med(rows, a, 'E2'),
             ratio_e3_median=_ratio_med(rows, a, 'E3'), ratio_e2s_median=_ratio_med(rows, a, 'E2S'),
             ratio_a16_median=_ratio_med(rows, a, 'A16'),
             flip_rate_median=(_median([r['flip_rate'][a] for r in rows]) if all('flip_rate' in r for r in rows)
                               else None),
             kl_top1024_median=(_median([r['kl_top1024'][a] for r in rows]) if all('kl_top1024' in r for r in rows)
                                else None),
             vram_max=max(_vram_only(r, a) for r in rows),
             mem_total_max=max(r['mem_total'][a] for r in rows),
             mem_total_nvme_max=max(r['mem_total_nvme'][a] for r in rows),
             ssd_frac_max=max(r['ssd_frac'][a] for r in rows), c=ring_c_of(rows, a) if a in RING_C else None,
             misses_median=mis)
    t.update(_io_cols(rows, a, idx, idx, mis, io.get(a)))
    return t


def _meta_eligible(r, a):
    """#132: a row's eligible tokens for arm a over 16·T, read from the gate accounting's own ram_frac (refine_bits ×
    eligible / (16·T) for a shadow-selected arm), so a row run at the fallback W_recent 512 is read at 512."""
    return r['ram_frac'][a] / refine_bits(a)


def verdict_132(rows, ring, io=None):
    """#132's reading rule (registered on the issue before any run, as amended), on #113's 15 dev rows (DEV_ROWS_132). Refuses
    another row, a row without one of ARMS_132, and A16 or SFA16 at a ring C other than 64.
    - each SF arm (NEW_132): median per-question KL(a) / KL(E2) <= BAR_E2, its VRAM max over rows < Q4_FRAC (the ring's for
      SFA16) and its mem_total max <= BAR_MEM (RAM counted); KL / E2S and KL / A16 reported.
    - SFA16's secondary target (on E2S, as first registered): median KL / E2S <= SEC_E2S_132, median KL / A16 < 1, and A16
      beating it (a lower KL) on at most SEC_LOSSES_132 rows; the one-sided sign test reported.
    - outcome: any arm passing sends #132 to a speed slice; none, the KL gap against A16 is recorded and A16 stays.
    - reported per arm of ARMS_132: _arm_cols. Fewer than 15 rows is `partial`; the bars do not move."""
    io = io or {}
    other = [r['id'] for r in rows if r['id'] not in DEV_ROWS_132 or half_of(r['id']) != 'dev'
             or r.get('half', 'dev') != 'dev']
    if other:
        raise ValueError(f"#132 readout: rows not among #113's 15 dev rows (DEV_ROWS_132): {other[:5]}")
    lacking = {r['id']: [a for a in ARMS_132 if a not in r['kl_mean']] for r in rows}
    lacking = {q: a for q, a in lacking.items() if a}
    if lacking:
        raise ValueError(f'#132 readout: rows without an arm #132 requires ({ARMS_132}): {dict(list(lacking.items())[:5])}')
    for a, c in RING_C_132.items():
        if ring_c_of(rows, a) != c:
            raise ValueError(f'#132 readout: {a} ran at ring C {ring_c_of(rows, a)}, registered at {c}')
    n = len(rows)
    sf = {}
    for a in NEW_132:
        e = dict(arm=a, n=n, ratio_e2_median=_ratio_med(rows, a, 'E2'), ratio_e2s_median=_ratio_med(rows, a, 'E2S'),
                 ratio_a16_median=_ratio_med(rows, a, 'A16'), vram_max=max(_vram_only(r, a) for r in rows),
                 vram_meta_max=max(_vram_only(r, a) + META_BITS_132 * _meta_eligible(r, a) for r in rows),
                 mem_total_max=max(r['mem_total'][a] for r in rows),
                 mem_meta_max=max(r['mem_total'][a] + META_BITS_132 * _meta_eligible(r, a) for r in rows))
        e['e2_met'] = e['ratio_e2_median'] <= BAR_E2
        e['vram_met'] = e['vram_max'] < Q4_FRAC
        e['mem_met'] = e['mem_total_max'] <= BAR_MEM
        e['met'] = e['e2_met'] and e['vram_met'] and e['mem_met']
        sf[a] = e
    _, x, y = _pairs(rows, 'A16', 'SFA16')
    st = sign_test(x, y)                           # A16's KL lower is A16's win
    sec = dict(arm='SFA16', ratio_e2s_median=_ratio_med(rows, 'SFA16', 'E2S'), ratio_a16_median=_ratio_med(rows, 'SFA16', 'A16'),
               a16_wins=st['wins'], a16_losses=st['losses'], ties=st['ties'], p_a16_beats=st['p'])
    sec['met'] = (sec['ratio_e2s_median'] <= SEC_E2S_132 and sec['ratio_a16_median'] < 1
                  and sec['a16_wins'] <= SEC_LOSSES_132)
    passed = [a for a in NEW_132 if sf[a]['met']]
    outcome = (f"passed: {', '.join(passed)}; next a speed slice (the PCIe fetch per step), and the NVMe arms are re-scoped "
               'as a RAM saving' if passed else
               'none passed: record the KL gap against A16 and stop; A16 stays the design')
    return dict(n=n, partial=n < ROWS_131, note='' if n == ROWS_131 else f'n = {n}, not the registered {ROWS_131}; the bars '
                'do not move', arms=sf, secondary=sec, any_pass=bool(passed), outcome=outcome, sf33_note=SF33_NOTE,
                deviations=DEVIATIONS_132,
                table={a: _arm_cols(rows, a, ring, io) for a in ARMS_132})


def _fmt(x):
    return '-' if x is None else f'{x:.3f}'


def _lines_131(v):
    def f(x, spec):
        return '-' if x is None else format(x, spec)

    def met(x):
        return 'met' if x else 'not met'
    lines = [('PARTIAL readout: fewer rows than the registered 15, not a verdict. ' if v.get('partial') else '')
             + f"#131 readout (registered before any run): #113's dev rows, n {v['n']}; A16 and its variants at ring C 64"
             + (f"; {v['note']}" if v['note'] else '')]
    for key, label in (('l', 'L (A16L, the late refine as the miss policy)'), ('r', 'R (A16R, non-inferior to A16)'),
                       ('lr', 'LR (A16LR, under L\'s rule)')):
        e = v[key]
        if e is None:
            lines.append(f'{label}: not read (L and R must both pass)')
            continue
        e2 = met(e['e2_met']) if e['e2_gated'] else 'reported, not gated'
        lines.append(f"{label}: KL / E2 {e['ratio_e2_median']:.3f} <= {BAR_E2} {e2}; KL / A16 {e['ratio_a16_median']:.3f} "
                     f"<= {A20_RATIO} {met(e['ratio_met'])}; A16 beats it on {e['a16_wins']} of {e['n']} (losses "
                     f"{e['a16_losses']}, ties {e['ties']}, one-sided p {e['p_a16_beats']:.4f}) <= {v['losses_bar']} "
                     f"{met(e['wins_met'])}: {met(e['met'])}; the secondary bar KL / E2S {e['ratio_e2s_median']:.3f} (reported)")
    lines += _table_lines(v['table'])
    for a, t in v['table'].items():
        lt = t['late']
        if lt:
            lines.append(f"{a} late units (medians over rows; step 0's ring is cold, so every unit is late there): steps with "
                         f"a late unit {lt['steps_median']:g}, late units per layer-step {lt['units_mean_median']:.2f}; KL on "
                         f"those steps {lt['kl_late_median']:.4g} vs every step {lt['kl_all_median']:.4g}; late attention "
                         f"mass median {lt['mass_median']:.4f}, p99 {lt['mass_p99']:.4f} (row max {lt['mass_p99_max']:.4f})")
            lines.append(f"{a} from step 1 (the ring warm): late units per layer-step {lt['units_mean_1_median']:.2f}; late "
                         f"mass median {lt['mass_median_1']:.4f}, p99 {lt['mass_p99_1']:.4f} (per query head cells)")
    return lines


def _lines_147(v):
    def met(x):
        return 'met' if x else 'not met'
    d = v['dev']
    lines = [('PARTIAL readout: fewer rows than the registered 18, not a verdict. ' if v['partial'] else '')
             + f"#147 readout (registered before any run, as amended): the held-out confirmation on #121's held-out rows, "
             f"n {v['n']}; A16, A16R and SFA16 at ring C 64" + (f"; {v['note']}" if v['note'] else '')]
    for a, e in v['cands'].items():
        t, drop = v['table'][a], v['fast_cut'][a]
        lines += [f"{a}: KL / E2 {e['ratio_e2_median']:.3f} <= {BAR_E2} {met(e['e2_met'])}; KL / E3 "
                  f"{_fmt(t['ratio_e3_median'])} (reported); KL / A16 {e['ratio_a16_median']:.3f} <= {RATIO_147} "
                  f"{met(e['ratio_met'])}; A16 beats it on {e['a16_wins']} of {e['n']} (losses {e['a16_losses']}, ties "
                  f"{e['ties']}, one-sided p {e['p_a16_beats']:.4f}) <= {v['losses_bar']} {met(e['wins_met'])}"
                  + (f'; dropped by the fast cut ({drop})' if drop else '')
                  + f": {'confirmed' if a in v['confirmed'] else 'not confirmed'}",
                  f"  reported, not gated: KL / E2S {_fmt(e['ratio_e2s_median'])}; top-1 flip {_fmt(t['flip_rate_median'])}; "
                  f"p99 KL {t['kl_p99_median']:.4g} (median over rows)"]
    lines.append("pick order (lower first; scale metadata counted, META_BITS_132 for SFA16, k3v3 counts its own): "
                 'mem_total (refine store in RAM) max, raw refine B/token, VRAM max')
    lines += [f"  {a}: mem {o['mem_meta_max']:.4f}, raw {_fmt0(o['io_raw'])} B/token, VRAM {o['vram_meta_max']:.4f}"
              for a, o in v['order'].items()]
    lines += [f"pick: {v['pick'] or '-'}", f"outcome: {v['outcome']}"]
    r = v['cands']['A16R']
    lines += [f"dev rows (#131, A16R, n {d['n']}): KL / E2 {d['ratio_e2_median']:.3f}, KL / A16 {d['ratio_a16_median']:.3f}, "
              f"A16 wins {d['a16_wins']} of {d['n']}; held-out minus dev: KL / E2 "
              f"{r['ratio_e2_median'] - d['ratio_e2_median']:+.3f}, KL / A16 "
              f"{r['ratio_a16_median'] - d['ratio_a16_median']:+.3f}",
              'fast cut: ' + ('; '.join(x for x in v['fast_cut'].values() if x)
                              or f'none dropped (median KL / A16 <= {FAST_CUT_147} on the first {FAST_CUT_ROWS_147} rows in '
                                 f'run order, or under {FAST_CUT_ROWS_147} rows)'),
              'memory: mem max holds the refine store in RAM, nvme max on NVMe (ssd max its share); I/O per token from the '
              'ring misses, raw (the read units\' own bytes) and at 4 KiB sectors']
    lines += _table_lines(v['table'])
    lines.append(f"{'arm':<6} {'p99 KL med':>11} {'IO B/tok raw':>13} {'IO B/tok 4k':>12}")
    lines += [f"{a:<6} {x['kl_p99_median']:>11.4g} {_fmt0(x['io_bytes_per_token']):>13} "
              f"{_fmt0(x['io_bytes_per_token_4k']):>12}" for a, x in v['table'].items()]
    return lines


def _fmt0(x):
    return '-' if x is None else f'{x:,.0f}'


def _table_lines(table):
    """#131 / #132: the per-arm column table (_arm_cols)."""
    def f(x, spec):
        return '-' if x is None else format(x, spec)
    lines = [f"{'arm':<6} {'KL med':>9} {'KL/E2':>7} {'KL/E3':>7} {'KL/E2S':>7} {'KL/A16':>7} {'flip':>7} {'VRAM max':>8} "
             f"{'mem max':>8} {'nvme max':>8} {'ssd max':>8} {'misses':>7} {'IO B/tok 4k':>12}"]
    for a, t in table.items():
        lines.append(f"{a:<6} {t['kl_median']:>9.4g} {f(t['ratio_e2_median'], '>7.3f')} {f(t['ratio_e3_median'], '>7.3f')} "
                     f"{f(t['ratio_e2s_median'], '>7.3f')} {f(t['ratio_a16_median'], '>7.3f')} "
                     f"{f(t['flip_rate_median'], '>7.4f')} {t['vram_max']:>8.4f} {t['mem_total_max']:>8.4f} "
                     f"{t['mem_total_nvme_max']:>8.4f} {t['ssd_frac_max']:>8.4f} "
                     f"{f(t['misses_median'], '>7.2f')} {f(t['io_bytes_per_token_4k'], '>12,.0f')}")
    return lines


def _lines_132(v):
    def met(x):
        return 'met' if x else 'not met'
    lines = [('PARTIAL readout: fewer rows than the registered 15, not a verdict. ' if v['partial'] else '')
             + f"#132 readout (registered before any run, as amended): #113's dev rows, n {v['n']}; A16 and SFA16 at ring C 64"
             + (f"; {v['note']}" if v['note'] else '')]
    for a, e in v['arms'].items():
        lines.append(f"{a}: KL / E2 {e['ratio_e2_median']:.3f} <= {BAR_E2} {met(e['e2_met'])}; VRAM max {e['vram_max']:.4f} < "
                     f"{Q4_FRAC} {met(e['vram_met'])}; mem_total max {e['mem_total_max']:.4f} <= {BAR_MEM} "
                     f"{met(e['mem_met'])}: {met(e['met'])} (KL / E2S {e['ratio_e2s_median']:.3f}, KL / A16 "
                     f"{e['ratio_a16_median']:.3f}, reported)")
    s = v['secondary']
    lines.append(f"SFA16 secondary target (on E2S): KL / E2S {s['ratio_e2s_median']:.3f} <= {SEC_E2S_132}; KL / A16 "
                 f"{s['ratio_a16_median']:.3f} < 1; A16 beats it on {s['a16_wins']} of {v['n']} (losses {s['a16_losses']}, "
                 f"ties {s['ties']}, one-sided p {s['p_a16_beats']:.4f}) <= {SEC_LOSSES_132}: {met(s['met'])}")
    lines += [f"outcome: {v['outcome']}", v['sf33_note'], 'Deviations from StrataFlux:']
    lines += [f'- {d}' for d in v['deviations']]
    lines.append(f"{'arm':<7} {'VRAM max':>9} {'VRAM incl. fp16 meta':>21} {'mem max':>8} {'mem_total incl. fp16 meta':>26}")
    lines += [f"{a:<7} {e['vram_max']:>9.4f} {e['vram_meta_max']:>21.4f} {e['mem_total_max']:>8.4f} {e['mem_meta_max']:>26.4f}"
              for a, e in v['arms'].items()]
    return lines + _table_lines(v['table'])


def _lines_121(v):
    def f(x, spec):
        return format('-', '>' + spec.lstrip('>').split('.')[0]) if x is None else format(x, spec)

    def met(x):
        return 'met' if x else 'not met'
    h1, h2, h3 = v['h1'], v['h2'], v['h3']
    note = '' if v['n'] == ROWS else f"; n = {v['n']}, not the registered {ROWS}; the bars do not move"
    lines = [f"#121 readout (registered before any held-out row): LongBench v2 held-out rows, n {v['n']} (decision "
             f"{v['n_decision']}, context {v['n_context']}){note}"]
    if 'noise_floor' in v:
        nf = v['noise_floor']
        untrusted = '; A12 within 2x of E3S: H1 not trusted' if not h1['trusted'] else ''
        lines.append(f"noise floor (#105, fail-closed): median KL(E1b) / median KL(E3S) {nf['ratio']:.3f}"
                     f"{'; tripped' if nf['tripped'] else ''}{untrusted}")
    else:
        lines.append('noise floor: E1b or E3S did not run: H1 not trusted (fail-closed)')
    lines.append(f"H1 A12 vs E3S: {h1['wins']} wins, {h1['losses']} losses, {h1['ties']} ties of {h1['n']}, p {h1['p']:.4f} "
                 f"({h1['rule']}){'' if h1['trusted'] else ', not trusted'}: {met(h1['met'])}")
    lines.append(f"H2 the worth-it bar: median KL(A12) / KL(E2) {f(h2['ratio_e2_median'], '.3f')} <= {BAR_E2} "
                 f"{met(h2['kl_met'])}; VRAM (ring, decision bin) max {f(h2['vram_max'], '.4f')} < {Q4_FRAC} "
                 f"{met(h2['vram_met'])}; NVMe-tier mem_total (decision bin) max {f(h2['mem_max'], '.4f')} <= {BAR_MEM} "
                 f"{met(h2['mem_met'])}: {met(h2['met'])}")
    lines.append(f"    KL(A12) / KL(E2S) median {f(h2['ratio_e2s_median'], '.3f')}: reported beside H2, not gated (E2S has no "
                 'development number)')
    lines.append(f"H3 A12 ring misses (decision bin, LRU, C = {h3['c']}, from step 1) median {f(h3['misses_median'], '.2f')} "
                 f"<= G1 {h3['g1']:.2f}: {met(h3['met'])}")
    if v['primary']:
        lines.append('PRIMARY: PASS. DKV (A12, NVMe tier, C = 48) passes Phase -1A; the Phase 0 PRD follows')
    else:
        lines.append('PRIMARY: FAIL. No Phase 0 PRD on this design; the failure is reported and root-caused, held-out is not '
                     're-read. S1 and S2 are not read')
    s1, s2 = v['s1'], v['s2']
    if s1:
        lines.append(f"S1 ({SECONDARY_NOTE}) A16 at C = {s1['c']} vs A12: {s1['wins']} wins, {s1['losses']} losses of "
                     f"{s1['n']}, p {s1['p']:.4f} ({s1['rule']}, p < {ALPHA_121}) {met(s1['sign_met'])}")
        lines.append(f"S1 ({SECONDARY_NOTE}) A16 ring misses (decision bin, units / 16) {f(s1['misses_median'], '.2f')} <= "
                     f"{s1['g1']:.2f} {met(s1['misses_met'])}; VRAM max {f(s1['vram_max'], '.4f')} {met(s1['vram_met'])}; "
                     f"NVMe-tier mem_total max {f(s1['mem_max'], '.4f')} {met(s1['mem_met'])}: "
                     f"{'A16 replaces A12 as the design' if s1['met'] else 'A12 stays the design'}")
        ratio = s1['io_4k'] / s1['io_4k_a12'] if s1['io_4k'] and s1['io_4k_a12'] else None
        lines.append(f"S1 ({SECONDARY_NOTE}) I/O, 4 KiB-aligned bytes per token: A16 {f(s1['io_4k'], '.0f')}, A12 "
                     f"{f(s1['io_4k_a12'], '.0f')} (x{f(ratio, '.2f')}), reported")
    if s2:
        lines.append(f"S2 ({SECONDARY_NOTE}) A20 non-inferior to A12: median KL / A12 {f(s2['ratio_a12_median'], '.3f')} <= "
                     f"{A20_RATIO} {met(s2['ratio_met'])}; A12 beats A20 {s2['a12_wins']} vs {s2['a20_wins']} "
                     f"({s2['ties']} ties), one-sided p {s2['p_a12_beats']:.4f} >= {ALPHA_121} {met(s2['sign_met'])}: "
                     f"{'A20 is the lower-I/O refine format' if s2['met'] else 'q8_0 stays'}")
    lines.append('reported, never gated (computed, not measured; not a latency claim):')
    lines.append(f"{'arm':<4} {'n':>3} {'KL med':>9} {'KL/A12':>7} {'KL/E2':>7} {'KL/E2S':>7} {'C':>3} {'VRAM max':>8} "
                 f"{'NVMe max':>8} {'misses':>6} {'io B/tok 4K':>11} {'p95 dec':>9} {'p99 dec':>9} {'p95 ctx':>9} {'p99 ctx':>9}")
    for a, t in v['table'].items():
        p95, p99 = t['io_p95'] or {}, t['io_p99'] or {}
        lines.append(f"{a:<4} {t['n']:>3} {t['kl_median']:>9.4g} {f(t['ratio_a12_median'], '>7.3f')} "
                     f"{f(t['ratio_e2_median'], '>7.3f')} {f(t['ratio_e2s_median'], '>7.3f')} {f(t['c'], '>3')} "
                     f"{f(t['vram_max'], '>8.4f')} {f(t['mem_total_nvme_max'], '>8.4f')} {f(t['misses_median'], '>6.2f')} "
                     f"{f(t['io_bytes_per_token_4k'], '>11.0f')} {f(p95.get('decision'), '>9.0f')} "
                     f"{f(p99.get('decision'), '>9.0f')} {f(p95.get('context'), '>9.0f')} {f(p99.get('context'), '>9.0f')}")
    lines.append('RAM cache in front of NVMe (decision bin): a ring of C Pages + a RAM LRU of R Pages sends NVMe the misses '
                 'of an LRU of C + R; exclusive holds R Pages, inclusive C + R; mem_total = the NVMe tier plus the cache')
    for a, t in v['table'].items():
        for R, c in (t['ram_cache'] or {}).items():
            ex, inc = c['exclusive'], c['inclusive']
            lines.append(f"{a:<4} R = {R} (C + R = {c['C']}): NVMe misses {c['misses_median']:.2f}, p95 "
                         f"{c['io_p95_median']:.0f} B; exclusive RAM {ex['ram_bytes'] / 2 ** 20:.1f} MiB, mem_total "
                         f"{ex['mem_total_nvme']:.4f}; inclusive RAM {inc['ram_bytes'] / 2 ** 20:.1f} MiB, mem_total "
                         f"{inc['mem_total_nvme']:.4f}")
    lines.append('h against E2S = median (KL(A12) - KL(E2S)) / KL(A12), not gated:')
    for name, d in v['diagnostics'].items():
        lines.append(f"{name:<8} n {d['n']}: h {f(d['h'], '.3f')}; b: {d['b_note']}")
    return lines


def verdict_113(rows, ring, io=None):
    """#113's reading rule (registered before any run, with Amendment 1 and #116), on the long-context rows; every arm read
    on the rows it ran. `ring`: {arm: [per-question mean ring misses, page-equivalents, None where it did not run]} aligned
    with rows (ring_misses).
    - noise floor: median KL(E1b) / median KL(A12) >= NOISE_FLOOR trips it; then a candidate whose median KL is within
      NOISE_WITHIN x of A12's is not trusted (fail-closed: not adopted).
    - 2a (A15-A18): wins vs A12 >= WINS of n (n as it is); 2c (A20): losses vs A12 <= A20_LOSSES and the median per-question
      KL ratio vs A12 <= A20_RATIO. The early cut: more than CUT_LOSSES losses.
    - rule 3: on the decision bin, the median of the per-question ring misses <= g1 at the arm's unit, and the max
      vram_frac_ring (C = RING_C, the row's own T) < Q4_FRAC. Adopted: 2a or 2c, trusted, and rule 3.
    - 2b, the worth-it bar, for A12 and each adopted arm: the median per-question KL ratio vs E2 (all its rows) <= BAR_E2, the
      max mem_total on the decision bin <= BAR_MEM, and the max vram_frac_ring there < Q4_FRAC.
    - rule 4 (registered) among the adopted arms: the lowest median KL ratio vs A12; within TIE_KL of it, the lowest max
      mem_total on the decision bin. #116's design: the same choice among the arms meeting the bar (A12 and the adopted), or
      none: the design goes to plan G only once an arm meets it.
    - diagnostics per bin and over all rows: h = median of (KL(A12) - KL(E2)) / KL(A12), b = median of (KL(A12) - KL(A19)) /
      (KL(A12) - KL(E2)) over the rows where KL(A12) != KL(E2), and 1 - b.
    - Amendments 2-3, computed and never adopted: io_bytes_per_token (and at 4 KiB sectors), from `io` ({arm: [ring_io_question
      per row or None]}) the median per bin of each question's p95 / p99 per layer-step I/O bytes, and the RAM-cache sizing
      {R: C + R at the ring C, its RAM bytes, the median misses and p95 on the decision bin}."""
    io = io or {}
    def kl(a):
        return [r['kl_mean'][a] for r in rows if a in r['kl_mean'] and 'A12' in r['kl_mean']]

    out = dict(n=len(rows))
    have = [a for a in ('E1b', *NEW_113, 'A12') if any(a in r['kl_mean'] for r in rows)]
    untrusted = set()
    if 'E1b' in have:
        e1b, a12 = _median(kl('E1b')), _median(kl('A12'))
        nf = dict(e1b_median=e1b, a12_median=a12, ratio=e1b / a12 if a12 else math.inf, tripped=e1b >= NOISE_FLOOR * a12)
        out['noise_floor'] = nf
        if nf['tripped']:
            untrusted = {a for a in CANDIDATES_113 if a in have and _within(_median(kl(a)), a12)}
    table = {}
    for a in (x for x in ('E1b', 'E2', 'A12', *NEW_113[1:]) if x in have):
        idx = [i for i, r in enumerate(rows) if a in r['kl_mean']]
        dec = _dec(rows, idx)
        table[a] = dict(n=len(idx), kl_median=_median([rows[i]['kl_mean'][a] for i in idx]),
                        ratio_a12_median=_ratio_med(rows, a, 'A12'), ratio_e2_median=_ratio_med(rows, a, 'E2'),
                        mem_total_median=_median([rows[i]['mem_total'][a] for i in idx]),
                        mem_total_max=max((rows[i]['mem_total'][a] for i in dec), default=None),
                        mem_total_nvme_max=max((rows[i]['mem_total_nvme'][a] for i in dec), default=None),
                        ssd_frac_max=max((rows[i]['ssd_frac'][a] for i in dec), default=None),
                        vram_max=max((rows[i]['vram_frac_ring'].get(a, rows[i]['vram_frac'][a]) for i in dec), default=None),
                        misses_median=_median([ring[a][i] for i in dec]) if a in ring and dec else None)
        table[a].update(_io_cols(rows, a, idx, dec, table[a]['misses_median'], io.get(a)))
    out['table'] = table
    res = {}
    for a in (x for x in CANDIDATES_113 if x in have):
        idx, x, y = _pairs(rows, a, 'A12')
        st = sign_test(x, y)
        dec = _dec(rows, idx)
        mis = [ring[a][i] for i in dec] if a in ring else []
        e = dict(n=len(idx), wins=st['wins'], losses=st['losses'], ties=st['ties'], p=st['p'],
                 ratio_a12_median=table[a]['ratio_a12_median'], ratio_e2_median=table[a]['ratio_e2_median'],
                 trusted=a not in untrusted, g1=g1(a), misses_median=_median(mis) if mis else None,
                 vram_max=table[a]['vram_max'], n_decision=len(dec))
        e['misses_met'] = e['misses_median'] is not None and e['misses_median'] <= e['g1']
        e['vram_met'] = e['vram_max'] is not None and e['vram_max'] < Q4_FRAC
        if a == 'A20':
            e['rule_2c'] = e['losses'] <= A20_LOSSES and e['ratio_a12_median'] <= A20_RATIO
            rule = e['rule_2c']
            e['cut'] = 'cut' if e['losses'] > CUT_LOSSES else 'open'
        else:
            e['rule_2a'] = e['wins'] >= WINS
            rule = e['rule_2a']
            e['cut'] = _cut_state(st)
        e['adopted'] = rule and e['trusted'] and e['misses_met'] and e['vram_met']
        res[a] = e
    out['arms'] = res
    out['adopted'] = [a for a in CANDIDATES_113 if a in res and res[a]['adopted']]
    out['can_stop'] = bool(res) and all(e['cut'] != 'open' and e['trusted'] for e in res.values())
    bar = {}
    for a in (x for x in ('A12', *out['adopted']) if x in table):
        t = table[a]
        b = dict(ratio_e2_median=t['ratio_e2_median'], mem_total_max=t['mem_total_max'], vram_max=t['vram_max'])
        b['kl_met'] = b['ratio_e2_median'] is not None and b['ratio_e2_median'] <= BAR_E2
        b['mem_met'] = b['mem_total_max'] is not None and b['mem_total_max'] <= BAR_MEM
        b['vram_met'] = b['vram_max'] is not None and b['vram_max'] < Q4_FRAC
        b['met'] = b['kl_met'] and b['mem_met'] and b['vram_met']
        nv = dict(mem_total_max=t['mem_total_nvme_max'])
        nv['mem_met'] = nv['mem_total_max'] is not None and nv['mem_total_max'] <= BAR_MEM
        nv['met'] = b['kl_met'] and nv['mem_met'] and b['vram_met']
        b['nvme'] = nv
        bar[a] = b
    out['bar'] = bar

    def pick(names, mem='mem_total_max'):
        if not names:
            return None
        ratio = {a: 1.0 if a == 'A12' else table[a]['ratio_a12_median'] for a in names}
        best = min(names, key=lambda a: (ratio[a], names.index(a)))
        near = [a for a in names if ratio[a] <= TIE_KL * ratio[best]]
        return dict(best=best, within_5pct=near,
                    winner=min(near, key=lambda a: (table[a][mem], ratio[a], names.index(a))))
    out['rule4'] = pick(out['adopted'])
    d = pick([a for a in bar if bar[a]['met']])
    out['design'] = d['winner'] if d else None
    d = pick([a for a in bar if bar[a]['nvme']['met']], 'mem_total_nvme_max')
    out['design_nvme'] = d['winner'] if d else None
    diag = {}
    for name in ('decision', 'context', 'all'):
        idx = [i for i, r in enumerate(rows) if all(a in r['kl_mean'] for a in ('A12', 'E2'))
               and (name == 'all' or longctx.long_bin(r['window_end']) == name)]
        k12 = [rows[i]['kl_mean']['A12'] for i in idx]
        k2 = [rows[i]['kl_mean']['E2'] for i in idx]
        h = [(p - q) / p for p, q in zip(k12, k2, strict=True) if p]
        bi = [i for i in idx if 'A19' in rows[i]['kl_mean'] and rows[i]['kl_mean']['A12'] != rows[i]['kl_mean']['E2']]
        b = [(rows[i]['kl_mean']['A12'] - rows[i]['kl_mean']['A19']) / (rows[i]['kl_mean']['A12'] - rows[i]['kl_mean']['E2'])
             for i in bi]
        bm = _median(b) if b else None
        diag[name] = dict(n=len(idx), n_b=len(b), h=_median(h) if h else None, b=bm,
                          selection=None if bm is None else 1 - bm)
    out['diagnostics'] = diag
    return out


def _lines_113(v):
    def f(x, spec):                                     # a missing value keeps its column's width
        return format('-', '>' + spec.lstrip('>').split('.')[0]) if x is None else format(x, spec)

    def met(x):
        return 'met' if x else 'not met'
    note = '' if v['n'] == ROWS else f"; n = {v['n']}, not the registered {ROWS}; the bar stays {WINS}"
    lines = [f"#113 readout (registered, with Amendment 1 and #116): {v['n']} rows{note}; per arm on the rows it ran; decision "
             'bin = T in [120,000, 131,072]',
             f"{'arm':<4} {'n':>3} {'KL med':>9} {'KL/A12 med':>10} {'KL/E2 med':>9} {'mem_total med':>13} "
             f"{'RAM tier max(dec)':>17} {'NVMe tier max(dec)':>18} {'VRAM max(dec)':>13} {'ssd_frac':>8} "
             f"{'ring misses(dec)':>16} {'io B/token':>10}"]
    for a, t in v['table'].items():
        lines.append(f"{a:<4} {t['n']:>3} {t['kl_median']:>9.4g} {f(t['ratio_a12_median'], '>10.3f')} "
                     f"{f(t['ratio_e2_median'], '>9.3f')} {t['mem_total_median']:>13.4f} {f(t['mem_total_max'], '>17.4f')} "
                     f"{f(t['mem_total_nvme_max'], '>18.4f')} {f(t['vram_max'], '>13.4f')} {f(t['ssd_frac_max'], '>8.4f')} "
                     f"{f(t['misses_median'], '>16.2f')} {f(t['io_bytes_per_token'], '>10.0f')}")
    lines.append('mem_total = resident VRAM + resident Host RAM (Amendment 2). RAM tier: vram_frac + ram_frac; NVMe tier: '
                 'vram_frac + bounce_frac (a 32 MiB pinned buffer); SSD is not counted as memory. ssd_frac = refine-copy bytes '
                 '/ bf16 KV bytes; io B/token = median ring misses (decision bin, page-equivalents) x refine bytes per Page x '
                 f'{IO_LAYERS} layers, computed, not measured')
    lines.append("Amendment 3 (computed, never adopted): io B/token at 4 KiB sectors (Direct I/O; A16's 8,704-B unit reads "
                 "12,288 B); p95 / p99 of per layer-step I/O bytes, each question's over every (step >= 1, layer), median per "
                 'bin; RAM-cache sizing: a ring of C Pages + a RAM LRU of R Pages: NVMe sees the misses of one LRU of '
                 'C + R (an inclusive LRU, the stack property), whether the RAM cache is exclusive (a victim cache of R Pages) '
                 'or inclusive (C + R Pages); mem_total max (decision bin) is the NVMe tier mem_total plus the RAM cache')
    lines.append(f"{'arm':<4} {'io B/token 4 KiB':>16} {'p95 dec':>11} {'p99 dec':>11} {'p95 ctx':>11} {'p99 ctx':>11}")
    for a, t in v['table'].items():
        p95, p99 = t['io_p95'] or {}, t['io_p99'] or {}
        lines.append(f"{a:<4} {f(t['io_bytes_per_token_4k'], '>16.0f')} {f(p95.get('decision'), '>11.0f')} "
                     f"{f(p99.get('decision'), '>11.0f')} {f(p95.get('context'), '>11.0f')} {f(p99.get('context'), '>11.0f')}")
        for R, c in (t['ram_cache'] or {}).items():
            ex, inc = c['exclusive'], c['inclusive']
            lines.append(f"     R = {R} (C = {c['C']}): NVMe misses (dec) {c['misses_median']:.2f}, p95 "
                         f"{c['io_p95_median']:.0f} B; exclusive (victim) {R} Pages RAM {ex['ram_bytes'] / 2 ** 20:.1f} MiB, "
                         f"NVMe-tier mem_total max {ex['mem_total_nvme']:.4f}; inclusive {c['C']} Pages RAM "
                         f"{inc['ram_bytes'] / 2 ** 20:.1f} MiB, mem_total max {inc['mem_total_nvme']:.4f}")
    if 'noise_floor' in v:
        nf = v['noise_floor']
        lines.append(f"noise floor: median KL(E1b) / median KL(A12) {nf['ratio']:.3f}{'; tripped' if nf['tripped'] else ''} "
                     f'(at >= {NOISE_FLOOR}, a candidate within {NOISE_WITHIN:g}x of A12\'s median KL is not trusted: '
                     'not adopted)')
    for a, e in v['arms'].items():
        trust = '' if e['trusted'] else '; not trusted (noise floor)'
        if a == 'A20':
            lines.append(f"A20 rule 2c (not worse): {e['losses']} losses vs A12 (<= {A20_LOSSES} losses) and median KL / A12 "
                         f"{f(e['ratio_a12_median'], '.3f')} (<= {A20_RATIO}) {met(e['rule_2c'])}{trust}")
        else:
            lines.append(f"{a} rule 2a: {e['wins']} wins of {e['n']} vs A12 (>= {WINS}) {met(e['rule_2a'])}{trust}")
        lines.append(f"{a} rule 3 on the decision bin ({e['n_decision']} rows): ring misses {f(e['misses_median'], '.2f')} <= "
                     f"G1 {e['g1']:.2f} {met(e['misses_met'])}; VRAM (ring) max {f(e['vram_max'], '.4f')} < {Q4_FRAC} "
                     f"{met(e['vram_met'])}; early cut: {e['wins']} wins, {e['losses']} losses, {e['ties']} ties: "
                     f"{e['cut']}; {'adopted' if e['adopted'] else 'not adopted'}")
    lines.append(f"adopted: {', '.join(v['adopted']) or 'none'}")
    if v['can_stop']:
        lines.append('every candidate cut or decided: the run can stop')
    lines.append(f'rule 2b, the worth-it bar (A12 and each adopted arm), on both tiers: median KL / E2 <= {BAR_E2}, '
                 f'mem_total max on the decision bin <= {BAR_MEM}, VRAM max there < {Q4_FRAC}')
    for a, b in v['bar'].items():
        nv = b['nvme']
        lines.append(f"{a}: KL / E2 {f(b['ratio_e2_median'], '.3f')} {met(b['kl_met'])}; VRAM {f(b['vram_max'], '.4f')} "
                     f"{met(b['vram_met'])}; mem_total RAM tier {f(b['mem_total_max'], '.4f')} {met(b['mem_met'])}, "
                     f"NVMe tier {f(nv['mem_total_max'], '.4f')} {met(nv['mem_met'])}")
        for tier, ok in (('RAM tier', b['met']), ('NVMe tier', nv['met'])):
            if ok:
                lines.append(f'{a} meets the bar on the {tier}')
            elif a != 'A12':                            # 2b's record; A20 is adopted as not worse (2c), not better
                lines.append(f"{a} on the {tier}: {'not worse than' if a == 'A20' else 'better than'} A12, not worth its "
                             'memory')
    r4 = v['rule4']
    if r4:
        lines.append(f"rule 4: lowest median KL / A12 {r4['best']}; within {TIE_KL - 1:.0%}: {', '.join(r4['within_5pct'])}; "
                     f"lowest mem_total among them: winner {r4['winner']}")
    for tier, d in (('RAM tier', v['design']), ('NVMe tier', v['design_nvme'])):
        lines.append(f'design (#116, {tier}, the lowest KL among the arms meeting the bar): {d}' if d else
                     f'design (#116, {tier}): none: no arm meets the bar, the design does not go to plan G')
    lines.append('what this round cannot claim (Amendment 2): decode latency, tokens/s or the stall from NVMe reads; the hit '
                 'rate of a cross-layer prefetch through the DeltaNet layers; SSD write cost at prefill (about 2.3 GB per 128K '
                 'prompt on the q8_0 copy). None is measured; io B/token is the only I/O number, and Phase 0 must measure the '
                 'reads with Direct I/O (FILE_FLAG_NO_BUFFERING / O_DIRECT)')
    lines.append('diagnostics (read, never adopted): headroom h = median (KL(A12) - KL(E2)) / KL(A12); budget share b = '
                 'median (KL(A12) - KL(A19)) / (KL(A12) - KL(E2)); selection share 1 - b')
    for name, d in v['diagnostics'].items():
        lines.append(f"{name:<8} n {d['n']}: h {f(d['h'], '.3f')}, b {f(d['b'], '.3f')} (n {d['n_b']}), 1 - b "
                     f"{f(d['selection'], '.3f')}")
    return lines


def _lines_108(v):
    def met(x):
        return 'met' if x else 'not met'

    def f(x, spec):
        return '-' if x is None else format(x, spec)

    note = '' if v['n'] == ROWS else f"; n = {v['n']}, not the registered {ROWS}; the bar stays {WINS}"
    lines = [f"#108 verdict (A12, registered): rule 1 A12 vs E3S {v['wins']} wins of {v['n']} (>= {WINS}) "
             f"{met(v['rule1']) if v['trusted'] else 'not met: not trusted (noise floor)'}{note}",
             f"rule 3 early cut: {v['losses']} losses: {v['cut']} (cut > {CUT_LOSSES} losses)",
             f"rule 4 per C on the decision bin ({v['n_decision']} rows, T in [120,000, 131,072]): the median across "
             f"questions of the per-question mean LRU misses from step 1 <= {v['g1']:.2f} AND the max vram_frac with the "
             f'C-page cache at the row\'s own T < {Q4_FRAC}']
    for name in ('decision', 'context'):
        if name == 'context':
            lines.append(f"context bin ({v['n_context']} rows, T in [64,000, 96,000)): the same per C, context only")
        for c in DESIGN_C:
            e = v[name][c]
            lines.append(f"{name} C={c:<3} misses {f(e['misses_median'], '.2f')} {met(e['misses_met'])}; vram_frac max "
                         f"{f(e['vram_max'], '.4f')} {met(e['vram_met'])}; warm-excl misses {f(e['misses_warm_median'], '.2f')}"
                         + ('; passes rule 4' if name == 'decision' and c in v['rule4_pass'] else ''))
    fm = v['first_misses']
    lines.append(f"first C with misses <= {v['g1']:.2f}: decision {fm['decision'] or 'none'}, context {fm['context'] or 'none'}")
    if v['design_c'] is not None:
        lines.append(f"Design C: {v['design_c']}")
    elif not v['rule1']:                                # not met, or not trusted: rule 4 is not read for a design
        lines.append('Design C: none: rule 1 not met')
    else:                                               # rule 6 reads only this case
        c = fm['decision']
        lines += ['Design C: none: no C passes rule 4',
                  f"smallest C meeting misses: {c}, vram_frac {v['decision'][c]['vram_max']:.4f}" if c is not None
                  else 'smallest C meeting misses: none']
    return lines


def cache_misses(src, rows):
    """({arm: {C: [per-question mean cache misses from step 1]}}, the same over step > ceil(C / M), context only) for
    every logged arm every row ran, from each row's npz selection log (`sel_<arm>`), by cache_sim; a row without a log
    its arm needs is refused."""
    arms_ = [a for a in schema.SEL_ARMS if all(a in r['kl_mean'] for r in rows)]
    out = {a: {c: [] for c in schema.CACHE_C} for a in arms_}
    warm = {a: {c: [] for c in schema.CACHE_C} for a in arms_}
    for r in rows:
        npz = Path(src) / f"{r['pool']}-{r['id']}.npz"
        logs = np.load(npz) if npz.exists() else {}
        for a in arms_:
            if f'sel_{a}' not in logs:
                raise ValueError(f'{npz}: no {a} selection log (sel_{a})')
            for c, st in cache_sim.question_stats(logs[f'sel_{a}']).items():
                out[a][c].append(st[0])
            for c, st in cache_sim.warm_stats(logs[f'sel_{a}']).items():
                warm[a][c].append(st[0])
    return out, warm


def ring_io(src, rows):
    """#113: {ring arm: [ring_io_question of the row's selection log; None where the row did not run it]} for every RING_ARMS
    arm some row ran. Only the per-question numbers are kept; the per-step cells are not written."""
    out = {a: [None] * len(rows) for a in schema.RING_ARMS if any(a in r['kl_mean'] for r in rows)}
    for i, r in enumerate(rows):
        npz = Path(src) / f"{r['pool']}-{r['id']}.npz"
        logs = np.load(npz) if npz.exists() else {}
        for a in (a for a in out if a in r['kl_mean']):
            if f'sel_{a}' not in logs:
                raise ValueError(f'{npz}: no {a} selection log (sel_{a})')
            out[a][i] = ring_io_question(a, logs[f'sel_{a}'], c=ring_c(a, r.get('ring_c')))
    return out


def ring_misses(src, rows):
    """#113: {ring arm: [per-question mean misses from step 1 at its ring (ring_units, LRU), in page-equivalent bytes; None
    where the row did not run it]} for every RING_ARMS arm some row ran, from each row's selection log (A16: units / 16)."""
    return {a: [None if q is None else q['misses'] for q in v] for a, v in ring_io(src, rows).items()}


def write_report(src, out):
    rows = [schema.validate_ablation(json.loads(p.read_text(encoding='utf-8'))) for p in sorted(Path(src).glob('*.json'))
            if p.name != PREFILL_CHECK_JSON]
    io = ring_io(src, rows) if any(a in r['kl_mean'] for r in rows for a in NEW_113) else None
    ring = None if io is None else {a: [None if q is None else q['misses'] for q in v] for a, v in io.items()}
    rep = build_report(rows, *cache_misses(src, rows), ring, io)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / 'report.json', _jsonable(rep))
    return rep


def _jsonable(rep):
    """report.json's form: (arm, C) pair keys as 'A9 C=64', C keys as strings; a #108 report has no #103 / #105 verdict."""
    rep = dict(rep, cache={a: {str(c): v for c, v in d.items()} for a, d in rep['cache'].items()})
    if 'verdict' in rep:
        rep['verdict'] = dict(pairs={f'{a} C={c}': v for (a, c), v in rep['verdict']['pairs'].items()},
                              adopted=[f'{a} C={c}' for a, c in rep['verdict']['adopted']])
    return rep


def table(rep):
    # sign_test's `outcome` is G2's gate vocabulary; this reading is exploratory, so the table prints wins, losses and p only
    def f(x, spec):
        return '-' if x is None else format(x, spec)

    kind = ('LongBench v2 held-out rows, #147' if 'verdict_147' in rep else 'LongBench v2 held-out rows, #121'
            if 'verdict_121' in rep else 'exploratory, development rows')
    lines = [f"ablation readout ({kind}): n {rep['n']}, harness {rep['harness_commit']}, {rep['build']}",
             f"{'arm':<4} {'n':>3} {'KL/E3 med':>10} {'KL/E4 med':>10} {'wins':>5} {'losses':>6} {'p':>8}  (sign test vs E3)"]
    for a, r in rep['arms'].items():
        st = r.get('sign_e3', {})
        lines.append(f"{a:<4} {r['n']:>3} {f(r.get('ratio_e3_median'), '>10.3f')} {f(r.get('ratio_e4_median'), '>10.3f')} "
                     f"{f(st.get('wins'), '>5')} {f(st.get('losses'), '>6')} {f(st.get('p'), '>8.4f')}")
    for a in schema.CHURN_ARMS:
        r = rep['arms'].get(a, {})
        if 'sign_e3s' in r:
            st = r['sign_e3s']
            lines.append(f"{a} vs E3S: {st['wins']} wins, {st['losses']} losses, {st['ties']} ties, p {st['p']:.4f}")
        for c in EXTRA_RATIOS.get(a, ()):
            if f'ratio_{c.lower()}_median' in r:
                lines.append(f"{a} / {c} median KL ratio: {r[f'ratio_{c.lower()}_median']:.3f}")
    lines.append(f'resident KV / bf16 KV across questions (below q4 on every row = max under E3\'s {Q4_FRAC}); 128K: the '
                 'same arm at T 131,072, the fixed bf16 part kept')
    lines.append(f"{'arm':<4} {'median':>7} {'max':>7} {'128K med':>8}")
    for a, v in rep['vram'].items():
        lines.append(f"{a:<4} {v['median']:>7.4f} {v['max']:>7.4f} {v['median_128k']:>8.4f}  "
                     f"{'below q4 on every row' if v['below_q4'] else ''}".rstrip())
    for a, k in rep.get('dropped', {}).items():
        lines.append(f"{a} dropped: ran on {k} of {rep['n']} rows, not on every row")
    if 'a3_share_mean' in rep:
        lines.append(f"A3 mean exact share of T: {rep['a3_share_mean']:.3f}")
    if 'churn' in rep:
        lines.append(f"churn with no cache, |sel \\ prev| per layer-step (B = M), medians across questions (CONTEXT, not a gate; "
                     f"G1's form is the median of per-question means <= {G1_BUDGET} q8_0 pages, {G1_BF16:.3f} at a bf16 page)")
        g1h, bfh = f'<= G1 ({G1_BUDGET} q8_0 pages)', f'<= bf16-page equivalent ({G1_BF16:.3f})'
        lines.append(f"{'arm':<4} {'mean':>7} {'med':>7} {'p90':>7} {'budget':>7}  {g1h}  {bfh}")
        for a, c in rep['churn'].items():
            lines.append(f"{a:<4} {c['misses_mean_median']:>7.2f} {c['misses_med_median']:>7.2f} "
                         f"{c['misses_p90_median']:>7.2f} {c['budget']:>7.2f}  {'yes' if c['under_g1'] else 'no':<{len(g1h)}}  "
                         f"{'yes' if c['under_bf16'] else 'no':<{len(bfh)}}  (churn)")
    lines.append(f'#101 context (not a gate): A6 within {A6_NEAR_A4}x of A4 (median KL) -> the q4 selector is near-oracle')
    if rep['cache']:
        lines.append('page cache (LRU), C pages per layer; cache misses per layer-step from step 1: the median across questions '
                     'of the per-question means; vram_frac with the cache at the rows\' T (max) and at 128K (max)')
        lines.append('warm-excl: the same median after the first ceil(C / M) steps (context, excludes warm-up; not used by '
                     'the verdict)')
        lines.append(f"{'arm':<4} {'C':>4} {'misses':>7} {'warm-excl':>9} {'vram max':>9} {'128K max':>9}")
        for a, d in rep['cache'].items():
            for c, v in d.items():
                w = v.get('misses_warm_mean_median')
                lines.append(f"{a:<4} {c:>4} {v['misses_mean_median']:>7.2f} {'-' if w is None else format(w, '.2f'):>9} "
                             f"{v['vram_max']:>9.4f} {v['vram_128k_max']:>9.4f}")
    if 'a9_a7' in rep:
        r = rep['a9_a7']
        lines.append(f"A9 / A7 median KL ratio {r['median']:.3f} (< {A9_A7_CONFIRMS}): "
                     f"{'confirms' if r['confirms'] else 'does not confirm'} the K-per-channel root cause")
    for a, e in rep.get('early_cut', {}).items():
        lines.append(f"{a} vs E3S: {e['losses']} losses, {'cut' if e['cut'] else 'not cut'} (> {CUT_LOSSES} losses)")
    if rep.get('neither_wins'):
        lines.append('neither A9 nor A10 wins vs E3S: next round sweeps 3-bit K and pre-RoPE K')
    for a, e in rep.get('early_cut_105', {}).items():
        lines.append(f"{a} vs E3S: {e['wins']} wins, {e['losses']} losses: {e['state']} (cut > {CUT_LOSSES} losses, decided "
                     f">= {WINS} wins){'' if e['trusted'] else '; not trusted (noise floor)'}")
    if rep.get('can_stop'):
        lines.append('every candidate cut or decided: the run can stop')
    for k, e in rep.get('attribution', {}).items():
        st = e['sign']
        lines.append(f"{k}: {e['a']} / {e['b']} median KL ratio {e['ratio_median']:.3f}; {e['a']} vs {e['b']}: {st['wins']} "
                     f"wins, {st['losses']} losses, {st['ties']} ties, p {st['p']:.4f}; lower median KL: "
                     f"{e['lower'] or 'neither (equal)'}{'' if e['trusted'] else '; sign test not trusted (noise floor)'}")
    if 'noise_floor' in rep:
        nf = rep['noise_floor']
        lines.append(f"noise floor: median KL(E1b) / median KL(E3S) {nf['ratio']:.3f} ({nf['e1b_median']:.3g} / "
                     f"{nf['e3s_median']:.3g}){'; measurement problem first' if nf['tripped'] else ''}; rule: at >= "
                     f'{NOISE_FLOOR}, the sign test vs E3S of an arm whose median KL is within {NOISE_WITHIN:g}x of E3S\'s '
                     f'(1/{NOISE_WITHIN:g} to {NOISE_WITHIN:g} times, inclusive) is not trusted and counts as not met')
    if 'verdict_147' in rep:
        return '\n'.join(_lines_147(rep['verdict_147']) + ['', 'the general per-arm tables (context, not #147 gates):']
                         + lines)
    if 'verdict_132' in rep:
        std = [f"#135 top-1 flip rate, median over rows: {a} {v['median']:.4f}" for a, v in rep.get('flip_rate', {}).items()]
        std += [f"StrataFlux top-1024 + other KL (reported, not gated), median over rows: {a} {v['median']:.4g}"
                for a, v in rep.get('kl_top1024', {}).items()]
        return '\n'.join(_lines_132(rep['verdict_132']) + std + ['', 'the general per-arm tables (context, not #132 gates):']
                         + lines)
    if 'verdict_131' in rep:
        std = [f"#135 (reported, not a #131 gate): {a} median KL / E2 {_fmt(v['ratio_e2_median'])}, KL / E3 "
               f"{_fmt(v['ratio_e3_median'])}" for a, v in rep['standard_135'].items()]
        std += [f"#135 top-1 flip rate, median over rows: {a} {v['median']:.4f}" for a, v in rep.get('flip_rate', {}).items()]
        std += [f"StrataFlux top-1024 + other KL (reported, not gated), median over rows: {a} {v['median']:.4g}"
                for a, v in rep.get('kl_top1024', {}).items()]
        return '\n'.join(_lines_131(rep['verdict_131']) + std + ['', 'the general per-arm tables (context, not #131 gates):']
                         + lines)
    if 'verdict_108' in rep:                            # #108's rows: its verdict in place of #103's and #105's
        return '\n'.join(lines + _lines_108(rep['verdict_108']))
    if 'verdict_113' in rep:
        return '\n'.join(lines + _lines_113(rep['verdict_113']))
    if 'verdict_121' in rep:
        return '\n'.join(_lines_121(rep['verdict_121']) + ['', 'the general per-arm tables (context, not #121 gates):'] + lines)
    lines.append(f'#103 verdict (with Amendment 1) and #105\'s: VRAM = vram_frac_128k with the cache, max over rows < '
                 f'{Q4_FRAC}; wins vs E3S >= {WINS} of n; median cache misses <= G1 at the arm\'s page ({G1_BUDGET} q8_0 '
                 f'pages for a q8_0 refine, {G1_BF16:.3f} bf16 pages for a bf16 one)')

    def met(x):
        return 'met' if x else 'not met'

    for (a, c), v in rep['verdict']['pairs'].items():
        sign = 'E3S did not run' if v['wins'] is None else f"{v['wins']}/{v['n']}"
        verdict_ = met(v['sign_met']) if v['sign_trusted'] else 'not trusted (noise floor)'
        note = '' if v['n'] == ROWS else f"; n = {v['n']}, not the registered {ROWS}"
        lines.append(f"{a:<4} C={c:<3} VRAM (vram_frac_128k) {v['vram_max']:.4f} {met(v['vram_met'])}; vs E3S {sign} "
                     f"{verdict_}{note}; cache misses {v['misses_median']:.2f} <= {v['g1']:.3f} "
                     f"{PAGE_NAME[page_bytes(a)]} pages {met(v['misses_met'])}")
    lines.append(f"Adopted: {', '.join(f'{a} C={c}' for a, c in rep['verdict']['adopted']) or 'none'}")
    return '\n'.join(lines)


# --- the command line --------------------------------------------------------------------------------------------------------

def _arms(text):
    """--arms: a non-empty comma list of known arms, returned in ORDER."""
    names = [x for x in text.split(',') if x]
    bad = [x for x in names if x not in ORDER]
    if not names or bad:
        raise argparse.ArgumentTypeError(f"{text!r}: unknown {bad or 'none given'}; want a non-empty comma list of "
                                         f"{','.join(ORDER)}")
    return tuple(a for a in ORDER if a in names)


def _ring_c_arg(text):
    """--ring-c: a comma list of ARM=C, each a ring arm and C pages at least the arm's M in page-equivalents (#121)."""
    out = {}
    for part in text.split(','):
        name, _, c = part.partition('=')
        if name not in RING_C or not c.isdigit():
            raise argparse.ArgumentTypeError(f'{part!r}: want ARM=C with ARM one of {sorted(RING_C)} and C an integer')
        need = m_pages(name, budget(name, T_128K, W_RECENT))
        if int(c) < need:
            raise argparse.ArgumentTypeError(f'{part!r}: C {c} < the M of {need:g} page-equivalents')
        out[name] = int(c)
    return out


def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('--report', help='DIR of ablation summaries: write the readout (report.json) into --out, then stop')
    a.add_argument('--out', required=True)
    a.add_argument('--model')
    a.add_argument('--census', help="the development census; each row's `tok` is the file replayed")
    a.add_argument('--card')
    a.add_argument('--commit', help='the harness commit (recorded)')
    a.add_argument('--ids', nargs='+', default=None, help='bare census ids; default: the 18 registered')
    a.add_argument('--census-ids', action='store_true', help="#108: the census's gate_ids (its registered rows), in order")
    a.add_argument('--limit', type=int)
    a.add_argument('--longest', action='store_true', help='only the id with the largest census window end (the smoke)')
    a.add_argument('--arms', type=_arms, default=ORDER, help=f"comma-separated, of {','.join(ORDER)} (default: all); E1 "
                   'always runs as the reference')
    a.add_argument('--ring-c', type=_ring_c_arg, default=None, help='#121: ARM=C[,ARM=C]: the C in pages of a ring arm '
                   f'(default ablation.RING_C; #121 runs {",".join(f"{k}={v}" for k, v in RING_C_121.items())})')
    a.add_argument('--heldout-issue', type=int, default=None, help='#121: the registration that reads the held-out half of '
                   'the long pool; refused on a development census, and a held-out census is refused without it')
    a.add_argument('--device', default='cuda')
    a.add_argument('--prefill-check', type=int, metavar='N', help='#108: before the replay, the chunked prefill against the '
                   f'one-shot over the first row\'s N tokens ({arms.PREFILL_CHUNK} < N <= {arms.PREFILL_CHUNK_ABOVE}); '
                   'a failure stops (exit 3)')
    a.add_argument('--truncate', type=int, metavar='N', help="#146: replay each row cut to N tokens (the sink and the last "
                   'N - sink up to the window end; truncate_input); default: the full row')
    a.add_argument('--log-146', action='store_true', help=f'#146: log wsh / cov / bias per step and layer for {DIAG_146}')
    a.add_argument('--fast-cut-147', action='store_true', help=f'#147: stop (exit 3) once both candidates are dropped: after '
                   f'{FAST_CUT_ROWS_147} rows in run order, a median KL / A16 over {FAST_CUT_147} drops one (fast_cut_147); '
                   'with --heldout-issue 147 only')
    args = a.parse_args(argv)
    if args.truncate is not None and args.truncate < 1:
        a.error(f'--truncate {args.truncate}: want a positive token count')
    if args.fast_cut_147 and args.heldout_issue != HELDOUT_ISSUE_147:
        a.error('--fast-cut-147 is #147\'s registered cut: give --heldout-issue 147')
    if args.prefill_check is not None and not arms.PREFILL_CHUNK < args.prefill_check <= arms.PREFILL_CHUNK_ABOVE:
        a.error(f'--prefill-check {args.prefill_check}: want over {arms.PREFILL_CHUNK} (two chunks at least) and at most '
                f'{arms.PREFILL_CHUNK_ABOVE} (the one-shot path)')
    if not args.report and (missing := [f'--{k}' for k in ('model', 'census', 'card', 'commit') if getattr(args, k) is None]):
        a.error(f'a replay needs {missing}')
    if args.census_ids and args.ids is not None:
        a.error('--census-ids and --ids are two sources of ids: give one')
    if not args.census_ids and args.ids is None:
        args.ids = list(REGISTERED_IDS)
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.report:
        print(table(write_report(args.report, args.out)))
        return 0
    cen = schema.validate_census(json.loads(Path(args.census).read_text(encoding='utf-8')))
    if cen['w_recent'] is None:
        raise SystemExit(f"{args.census}: no W_recent was chosen (decision {cen['decision']})")
    check_half(cen['rows'], args.heldout_issue)                   # #121: the whole census, before any row is chosen
    ids = cen['gate_ids'] if args.census_ids else args.ids
    check_registration(cen, ids, args.heldout_issue)              # #147: #121's 18 held-out rows only
    rows = select_rows(cen, ids, longest=args.longest)
    rows = rows[:args.limit] if args.limit else rows

    def tokens_of(row):                          # #91: the file the census read, a continuation's included
        return torch.from_numpy(np.load(row['tok']).astype(np.int64)).to(args.device)

    model = load_model(args.model, args.device)
    try:
        if args.prefill_check:
            if not rows:
                raise SystemExit('--prefill-check: no row selected')
            prefill_check(model, tokens_of(rows[0]), args.prefill_check, args.out)
        run(model, rows, tokens_of, args.out, w_recent=cen['w_recent'], card=args.card, commit=args.commit,
            build=f'{BUILD_LABEL} · {args.card}', names=args.arms, ring_c=args.ring_c, log_146=args.log_146,
            truncate=args.truncate,
            stop=fast_cut_147 if args.fast_cut_147 else None)
    except Stop as e:
        print(f'STOP: {e}', file=sys.stderr)
        raise SystemExit(STOP_EXIT) from e
    return 0


if __name__ == '__main__':
    sys.exit(main())
