"""C2: `repeat_cycle`, ported from mip-research tools/igc/stream_detect.py (exact_cycle and RepeatCycle's 16-token cadence).

C2's rule is MIP's `exact_cycle` alone: the tail of the generated tokens is one exact cycle of 20 rounds for a period
<= 512, or 8 rounds for a longer period, up to 4,096. MIP's `masked_counting`, its line-end checks and its reset at
`</think>` are not part of C2. The rule is checked every 16 generated tokens, so `loop_at` can land up to 15 tokens
after the token at which the cycle first holds.
"""
from phase1a.constants import LOOP_LONG_PERIOD, LOOP_LONGEST, LOOP_ROUNDS, LOOP_ROUNDS_LONG

CHECK_EVERY = 16                                     # stream_detect.py:38, "the engine checks every 16"
LOOP_WINDOW = LOOP_LONGEST * LOOP_ROUNDS_LONG        # stream_detect.py:39, the most the test reads back


def exact_cycle(tokens, longest=LOOP_LONGEST, rounds=LOOP_ROUNDS):
    """The tail is one exact cycle of `rounds` rounds (LOOP_ROUNDS_LONG past LOOP_LONG_PERIOD tokens)."""
    tokens = [int(t) for t in tokens]
    n = len(tokens)
    for period in range(1, longest + 1):
        if n < period * LOOP_ROUNDS_LONG:
            break                                    # every count is >= LOOP_ROUNDS_LONG: no longer period fits either
        count = rounds if period <= LOOP_LONG_PERIOD else LOOP_ROUNDS_LONG
        if n < period * count or tokens[-1] != tokens[-1 - period]:
            continue
        tail = tokens[-period * count:]
        if tail == tail[:period] * count:
            return True
    return False


def first_loop(gen_tokens):
    """The first generated index at which repeat_cycle fires, checked after every CHECK_EVERY-th generated token, or None."""
    gen = [int(t) for t in gen_tokens]
    for i in range(CHECK_EVERY - 1, len(gen), CHECK_EVERY):
        if exact_cycle(gen[max(0, i + 1 - LOOP_WINDOW):i + 1]):
            return i
    return None
