"""C2: the repeat_cycle rule, ported from mip-research tools/igc/stream_detect.py (exact_cycle, RepeatCycle's cadence).

The truth table was derived by running MIP's own exact_cycle on each case (2026-12-03); the module is not imported here
because it imports tir4b and lives outside this repo.
"""
import numpy as np
import pytest

from phase1a.loops import CHECK_EVERY, LOOP_WINDOW, exact_cycle, first_loop


def cyc(period, rounds, pre=0):
    return list(range(5000, 5000 + pre)) + list(range(1000, 1000 + period)) * rounds


TRUTH = [
    ('p1x20', [7] * 20, True),
    ('p1x19', [7] * 19, False),
    ('p3x20', cyc(3, 20), True),
    ('p3x19', cyc(3, 19), False),
    ('p3x19+partial', cyc(3, 19) + [1000, 1001], False),
    ('p3x20+partial', cyc(3, 20) + [1000], True),          # a rotated cycle still counts
    ('p512x20', cyc(512, 20), True),
    ('p512x19', cyc(512, 19), True),                       # fires as period 1,024 over 8 rounds
    ('p513x8', cyc(513, 8), True),
    ('p513x7', cyc(513, 7), False),
    ('p4096x8', cyc(4096, 8), True),
    ('p4097x8', cyc(4097, 8), False),
    ('prefix+p5x20', cyc(5, 20, pre=37), True),
    ('p5x20+break', cyc(5, 20) + [1], False),
    ('empty', [], False),
    ('distinct', list(range(10_000)), False),
    ('p2x10', [1, 2] * 10, False),
]


@pytest.mark.parametrize('name,tokens,want', TRUTH, ids=[t[0] for t in TRUTH])
def test_exact_cycle_matches_mip_truth_table(name, tokens, want):
    assert exact_cycle(tokens) is want


def test_exact_cycle_takes_arrays_as_sequences():
    # an ndarray's `*` multiplies elementwise; the port must compare token sequences
    assert exact_cycle(np.array([7] * 20, dtype=np.int32)) is True
    assert exact_cycle(np.array(cyc(3, 19), dtype=np.int32)) is False


def test_constants_are_mips():
    assert CHECK_EVERY == 16
    assert LOOP_WINDOW == 4096 * 8


def test_first_loop_checks_every_16_tokens():
    # 20 rounds of period 1 hold at index 19, but the first check after it is at index 31 (the 32nd generated token)
    assert first_loop([7] * 40) == 31
    assert first_loop([7] * 31) is None
    assert first_loop([7] * 32) == 31


def test_first_loop_after_a_non_cyclic_prefix():
    gen = list(range(100, 200)) + [1, 2, 3] * 40
    # 20 rounds of period 3 are in at index 159, itself a check (the 160th token); one token earlier is not
    assert first_loop(gen) == 159
    assert first_loop(gen[:159]) is None


def test_first_loop_none_without_a_cycle():
    assert first_loop(list(range(3_000))) is None
    assert first_loop([]) is None


def test_first_loop_on_a_trace_longer_than_the_window():
    # checks at 40,015 (16 rounds) and 40,031 (32 rounds); the window only bounds the cost
    assert first_loop(list(range(40_000)) + [9] * 32) == 40_031
