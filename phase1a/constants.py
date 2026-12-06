"""Plan section H, as code. Every value here is fixed, derived or assumed exactly as the plan's constants table says;
change one only through the plan."""

# Model (derived from Qwen/Qwen3.5-4B config.json; plan H, ERRATA DKV-07)
HF_REPO = 'Qwen/Qwen3.5-4B'
HF_REV = '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'   # the revision the P1 oracle used (Strata-xeno#297)
TRANSFORMERS = '5.14.1'
BUILD_LABEL = '4B bf16 · HF transformers'            # plus the card, recorded at run time (plan Global constraints)
L_FULL = 8
N_KV_HEADS = 4
N_Q_HEADS = 16
HEAD_DIM = 256
ROTARY_DIMS = 64                                     # partial_rotary_factor 0.25
ROPE_THETA = 1e7                                     # config.json rope_theta

# Pages and selection (fixed)
P = 64
M = 32
B = M
SINK = 64
W_RECENT = 1_024
W_RECENT_FALLBACK = 512
WINDOW = 512
SPARSITY = 0.20                                      # 64 + W_recent + M*P <= 0.20 * L; the factor 5 in C1
M_CURVE = (16, 32, 48, 64)                           # F: misses and reuse
P_DIAG = (16, 32, 64)                                # F: equal M*P
SLOTS = M * P * N_KV_HEADS                           # F: 8,192 (token, KV head) slots per layer

# Generation (fixed, plan B)
CAP = 32_768
SEED = 20_261_203
CONT_CAP = 44_032                                    # #91: capped non-loop rows continued to here (L4 replay limit, derived)
CONT_SEED = 20_261_204                               # #91: the continuation's own seed, set before every continuation batch
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)
PROMPT_SUFFIX = r'Please reason step by step, and put your final answer within \boxed{}.'
LOOP_ROUNDS, LOOP_ROUNDS_LONG, LOOP_LONG_PERIOD, LOOP_LONGEST = 20, 8, 512, 4_096

# Data (fixed, plan A)
PRIMARY = ('math-ai/olympiadbench', 'test', '4faaf1e6ec17d11a4218a9bf4c049ecaf954dd84', 'id')
REREAD = ('di-zhang-fdu/AIME_1983_2024', 'train', '3e2cc86390666c5c756622afc0eeb9e6194496bc', 'ID')
REREAD_MIN_PROBLEM = 10                              # rows with `Problem Number >= 10` (plan A)
# #108: the long-context pool; its split counted once from the real `_id` column at this revision (ids only, 2026-12-04)
LONGBENCH2 = ('zai-org/LongBench-v2', 'train', '2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9', '_id')
SPLIT_COUNTS = {'olympiadbench': (342, 332), 'aime': (189, 185),   # (dev, held-out); asserted at preflight
                'longbench2': (257, 246)}
SALT, ORDER_SALT = 'dkv-p1a/', 'dkv-p1a/order/'
DEV_CENSUS = 100
# #108: prompt lengths in tokens (the chat template included), the replay's largest T, the two T bins by think_end
# ((name, lo, hi, hi inclusive)), and the rows registered per bin
LONG_TARGETS = (72_000, 118_000)
LONG_T_MAX = 131_072
LONG_BINS = (('context', 64_000, 96_000, False), ('decision', 120_000, 131_072, True))
LONG_PER_BIN = 9
LONG_HELDOUT_ISSUE = 121                             # #121: the one registration that reads LongBench v2's held-out half
#                                                      (#147 replays #121's census on its 18 rows: ablation.check_half)
LONG_PILOT = 6                                       # #108: the pilot's rows at the 118K target

# Gates (plan G)
MIN_GATE = 40
SIGN_LEAD = 2
ALPHA = 0.05
BW_DDR5 = 60e9                                       # assumed (RFC)
T_STEP = 12.2e-3                                     # assumed (ADR 0001)
T_BUDGET_FRAC = 0.10
NP = 13
QK = 32                                              # ggml block: 32 values, one fp16 scale (q8_0: 34 B, q4_0: 18 B)
PAGE_BYTES_Q8_0 = P * N_KV_HEADS * 2 * (HEAD_DIM // QK) * (QK + 2)   # 139,264 B
PAGE_BYTES_BF16 = P * N_KV_HEADS * 2 * HEAD_DIM * 2                  # 262,144 B: a page the tiered arms fetch in bf16 (#101)
STOP_EXIT = 3                                        # a deliberate stop (a plan stop condition), distinct from a crash

# L bins (fixed, plan C3/H): K = 1,000, so the exercised bound 16,192 sits in 16-20K and the fallback 13,632 in <16K
L_BINS = ((0, 16_000, '<16K'), (16_000, 20_000, '16-20K'), (20_000, 24_000, '20-24K'),
          (24_000, 28_000, '24-28K'), (28_000, 32_000, '28-32K'), (32_000, None, '>32K'))


def exercised_bound(w_recent: int) -> int:
    """C1: the smallest </think> position at which the window's sparsity guard holds."""
    return int(round((SINK + w_recent + M * P) / SPARSITY)) + WINDOW


def g1_miss_budget(page_bytes: int = PAGE_BYTES_Q8_0) -> float:
    """G1: BW * T_budget / (np * L_full * page_bytes); registered at a q8_0 page."""
    return BW_DDR5 * T_STEP * T_BUDGET_FRAC / (NP * L_FULL * page_bytes)


def l_bin(end: int) -> str:
    for lo, hi, name in L_BINS:
        if end >= lo and (hi is None or end < hi):
            return name
    raise ValueError(end)
