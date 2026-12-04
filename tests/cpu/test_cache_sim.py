"""#103: the offline VRAM page cache (phase1a.cache_sim): per layer, LRU of capacity C over the logged selections."""
import numpy as np
import pytest
import torch

from phase1a import cache_sim, pages, schema


def _sel(steps):
    """[[ids per step]] for one layer -> int16 [steps, 1, M]."""
    return np.array(steps, dtype=np.int16)[:, None, :]


def test_the_capacities_are_103s():
    assert schema.CACHE_C == cache_sim.CAPACITIES == (32, 48, 64, 96, 128, 160, 192, 224, 256)   # #105: 48, 96; #108: 160-224


def test_at_c_equal_to_m_the_cache_is_the_previous_step_and_misses_are_the_old_churn():
    g = np.random.default_rng(0)
    sel = np.stack([np.sort(g.choice(12, 4, replace=False)) for _ in range(40)])[:, None, :].astype(np.int16)
    mis = cache_sim.lru_misses(sel, 4)
    assert mis.shape == (40, 1) and mis[0, 0] == 4                                 # the cold fill
    for t in range(1, 40):
        cur, prev = (torch.from_numpy(sel[i, 0].astype(np.int64)) for i in (t, t - 1))
        assert mis[t, 0] == int(pages.misses_reuse(cur, prev)[0])


def test_a_re_reference_after_eviction_is_a_miss():
    seq = _sel([[1], [2], [3], [1]])
    assert cache_sim.lru_misses(seq, 2)[:, 0].tolist() == [1, 1, 1, 1]            # 1 left when 3 came in
    assert cache_sim.lru_misses(seq, 3)[:, 0].tolist() == [1, 1, 1, 0]            # room for all three


def test_a_hit_refreshes_a_page_so_lru_evicts_another_than_fifo_would():
    # C 2: [1] [2] [1] [3] [1]: the hit at step 2 makes 1 most recent, so 3 evicts 2 and the last 1 hits (FIFO: misses)
    assert cache_sim.lru_misses(_sel([[1], [2], [1], [3], [1]]), 2)[:, 0].tolist() == [1, 1, 0, 1, 0]


def test_pages_of_one_step_become_most_recent_in_ascending_id_order():
    # C 3: [1, 2] then [3, 4] evicts 1 (the lower id of the older step) and keeps 2: so 2 then hits and 1 misses
    assert cache_sim.lru_misses(_sel([[1, 2], [3, 4], [2, 5]]), 3)[:, 0].tolist() == [2, 2, 1]
    assert cache_sim.lru_misses(_sel([[1, 2], [3, 4], [1, 5]]), 3)[:, 0].tolist() == [2, 2, 2]


def test_layers_are_independent():
    g = np.random.default_rng(1)
    sel = np.stack([np.stack([np.sort(g.choice(30, 3, replace=False)) for _ in range(3)]) for _ in range(50)]).astype(np.int16)
    both = cache_sim.lru_misses(sel, 8)
    for ly in range(3):
        assert np.array_equal(both[:, ly], cache_sim.lru_misses(sel[:, ly:ly + 1], 8)[:, 0])


def test_the_capacity_must_hold_a_step():
    with pytest.raises(ValueError, match='C 2 < M 3'):
        cache_sim.lru_misses(_sel([[1, 2, 3]]), 2)


def test_the_stats_leave_out_step_0s_cold_fill():
    mis = np.array([[32, 32], [1, 3], [2, 4], [0, 8]])
    mean, med, p90 = cache_sim.stats(mis)
    assert mean == pytest.approx(3.0) and med == 2.5 and p90 == pytest.approx(np.percentile([1, 3, 2, 4, 0, 8], 90))


def test_question_stats_per_capacity():
    sel = _sel([[1], [2], [1], [3], [1]])
    q = cache_sim.question_stats(sel)
    assert set(q) == set(cache_sim.CAPACITIES)
    assert all(q[c] == (0.5, 0.5, pytest.approx(np.percentile([1, 0, 1, 0], 90))) for c in cache_sim.CAPACITIES)


# --- context only: cache misses after the warm-up (the first ceil(C / M) steps), not used by the verdict -------------------

def test_the_warm_up_is_ceil_c_over_m_steps():
    assert [cache_sim.warm_steps(c, 32) for c in cache_sim.CAPACITIES] == [1, 2, 2, 3, 4, 5, 6, 7, 8]
    assert cache_sim.warm_steps(33, 32) == 2 and cache_sim.warm_steps(2, 1) == 2


def test_the_warm_up_excluded_stats_by_hand():
    # C 2, M 1: misses 1, 1, 1, 1, 0 (1 evicted by 3). From step 1: 1, 1, 1, 0. After the warm-up (steps > 2): 1, 0
    sel = _sel([[1], [2], [3], [1], [1]])
    assert cache_sim.lru_misses(sel, 2)[:, 0].tolist() == [1, 1, 1, 1, 0]
    assert cache_sim.stats(cache_sim.lru_misses(sel, 2))[0] == 0.75
    w = cache_sim.warm_stats(sel, (2, 4))
    assert w[2] == (0.5, 0.5, pytest.approx(0.9))
    assert all(np.isnan(x) for x in w[4])                                       # steps > 4: none left in 5 steps
