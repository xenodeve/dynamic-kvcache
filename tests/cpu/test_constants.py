"""Plan section H: the constants the gates are built from, and the derived bounds in C1 and G1."""
import pytest

from phase1a import constants as C


def test_exercised_bound_is_five_times_the_exact_set_plus_the_window():
    # C1: </think> >= 5 * (sink + W_recent + M * P) + window
    assert C.exercised_bound(C.W_RECENT) == 16_192
    assert C.exercised_bound(C.W_RECENT_FALLBACK) == 13_632


def test_g1_miss_budget_from_the_plan_formula():
    # G1: BW * T_budget / (np * L_full * page_bytes), assumed inputs
    assert C.g1_miss_budget() == pytest.approx(5.054, abs=1e-3)


def test_page_bytes_q8_0():
    # 64 tokens x 4 KV heads x 256 x (K, V), q8_0 = 34 B per 32 values
    assert C.PAGE_BYTES_Q8_0 == 139_264


def test_fixed_values():
    assert (C.P, C.M, C.SINK, C.WINDOW, C.CAP, C.SEED) == (64, 32, 64, 512, 32_768, 20_261_203)
    assert C.SAMPLING == dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)
    assert C.MIN_GATE == 40
    assert C.STOP_EXIT == 3 and C.QK == 32
    assert C.PROMPT_SUFFIX.endswith(r'within \boxed{}.') and '\x08' not in C.PROMPT_SUFFIX
    # K = 1,000: the exercised bound 16,192 must fall in 16-20K and the fallback bound 13,632 in <16K (plan C3)
    assert C.L_BINS == ((0, 16_000, '<16K'), (16_000, 20_000, '16-20K'), (20_000, 24_000, '20-24K'),
                        (24_000, 28_000, '24-28K'), (28_000, 32_000, '28-32K'), (32_000, None, '>32K'))
    assert C.l_bin(16_192) == '16-20K' and C.l_bin(13_632) == '<16K' and C.l_bin(40_000) == '>32K'


def test_installed_transformers_is_the_pinned_one():
    from importlib.metadata import version
    assert version('transformers') == C.TRANSFORMERS


def test_the_continuation_cap_and_seed_are_their_own():
    # #91: the L4 replay limit less the longest prompt, rounded down to 1,024s; its own seed, CAP and SEED unchanged
    assert (C.CONT_CAP, C.CONT_SEED) == (43 * 1_024, 20_261_204)
    assert C.CONT_CAP > C.CAP and C.CONT_SEED != C.SEED


def test_page_bytes_bf16_and_g1_at_a_bf16_page():
    # #101 review: the tiered arms fetch bf16 pages, 64 tokens x 4 KV heads x (K, V) x 256 x 2 B
    assert C.PAGE_BYTES_BF16 == 64 * 4 * 2 * 256 * 2 == 262_144
    assert C.g1_miss_budget() == C.g1_miss_budget(C.PAGE_BYTES_Q8_0)                # the registered G1 is unchanged
    assert C.g1_miss_budget(C.PAGE_BYTES_BF16) == pytest.approx(60e9 * 12.2e-3 * 0.10 / (13 * 8 * 262_144))
    assert C.g1_miss_budget(C.PAGE_BYTES_BF16) == pytest.approx(2.685, abs=1e-3)
