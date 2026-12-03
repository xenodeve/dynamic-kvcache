"""phase1a/pages.py: plan D (always exact, page, the Oracle) and F (Mass Recall, misses, Temporal Page Reuse, granularity).

Selections are columns of the eligible axis (column j is page `ids[j]`); page ids enter only where token positions do.
"""

import pytest
import torch

from phase1a import pages
from phase1a.constants import N_Q_HEADS, P_DIAG, SINK, W_RECENT, W_RECENT_FALLBACK, M, P


@pytest.mark.parametrize('w', [W_RECENT, W_RECENT_FALLBACK])
def test_layout_first_eligible_page_threshold(w):
    # page 1 = [64, 128) is eligible once 128 <= T - w
    ids, tail = pages.layout(SINK + w + P - 1, w)
    assert ids.tolist() == [] and tail == SINK
    ids, tail = pages.layout(SINK + w + P, w)
    assert ids.tolist() == [1] and tail == 2 * P


def test_layout_thresholds_by_hand():
    assert pages.layout(1_151, W_RECENT)[0].tolist() == [] and pages.layout(1_152, W_RECENT)[0].tolist() == [1]
    assert pages.layout(639, W_RECENT_FALLBACK)[0].tolist() == [] and pages.layout(640, W_RECENT_FALLBACK)[0].tolist() == [1]
    ids, tail = pages.layout(16_191, W_RECENT)     # 15,167 // 64 = 236: pages 1..235, the partial page [15,104, 15,167) exact
    assert ids.tolist() == list(range(1, 236)) and tail == 15_104


@pytest.mark.parametrize('w', [W_RECENT, W_RECENT_FALLBACK])
@pytest.mark.parametrize('k', [2, 3, 50, 240])
def test_layout_around_page_boundaries(w, k):
    for T in (w + k * P - 1, w + k * P, w + k * P + 1):
        ids, tail = pages.layout(T, w)
        assert ids.tolist() == list(range(1, (T - w) // P))
        if ids.numel() == 0:                    # T = w + 2P - 1: no full page fits yet, everything is exact
            assert tail == SINK
            continue
        assert tail == ids[-1].item() * P + P
        assert w <= T - tail < w + P            # the recent window plus the partial page before it


@pytest.mark.parametrize('p', P_DIAG)
def test_layout_with_page_size_below_the_sink(p):
    # the sink stays 64 tokens: at P = 16 it is pages 0-3
    ids, tail = pages.layout(SINK + W_RECENT + 3 * p, W_RECENT, P=p)
    assert ids[0].item() == SINK // p and ids.numel() == 3 and tail == SINK + 3 * p


def test_layout_rejects_a_sink_that_is_not_whole_pages():
    with pytest.raises(ValueError, match='sink 64 is not whole pages of 48'):
        pages.layout(5_000, W_RECENT, P=48)


def test_layout_rejects_a_cache_shorter_than_the_sink():
    with pytest.raises(ValueError, match='T 10 < sink 64'):
        pages.layout(10, W_RECENT)


def test_exact_mask_is_sink_selected_pages_and_tail():
    ids, tail = pages.layout(1_000, 128)           # pages 1..12, tail 832
    assert ids.tolist() == list(range(1, 13)) and tail == 832
    mask = pages.exact_mask(1_000, ids, torch.tensor([0, 4]), tail)   # columns 0 and 4 = pages 1 and 5
    want = torch.zeros(1_000, dtype=torch.bool)
    want[:64] = want[64:128] = want[320:384] = want[832:] = True
    assert torch.equal(mask, want)


def test_top_m_breaks_ties_by_lower_column():
    s = torch.tensor([1.0, 3.0, 2.0, 3.0, 2.0, 0.0])
    assert pages.top_m(s, 3).tolist() == [1, 2, 3]
    assert pages.top_m(torch.zeros(6), 2).tolist() == [0, 1]
    assert pages.top_m(s, 10).tolist() == list(range(6))
    # batched: each row picks its own
    assert pages.top_m(torch.stack([s, -s]), 2).tolist() == [[1, 3], [0, 5]]


def test_misses_and_reuse_by_hand():
    sel, prev = torch.tensor([1, 2, 3, 5]), torch.tensor([2, 3, 4, 6])
    m, r = pages.misses_reuse(sel, prev)
    assert isinstance(m, torch.Tensor) and isinstance(r, torch.Tensor)            # moved to the host once per step
    assert m.item() == 2 and r.item() == 0.5
    assert [x.item() for x in pages.misses_reuse(sel, sel)] == [0, 1.0]
    assert pages.misses_reuse(sel, torch.tensor([], dtype=torch.long))[0].item() == 4


def test_mass_recall_min_and_p10_by_hand():
    mass = torch.tensor([[4.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    lo, p10 = pages.mass_recall(mass, torch.tensor([0]))
    assert isinstance(lo, torch.Tensor) and isinstance(p10, torch.Tensor)
    # per head 1.0 and 0.25; p10 is linear interpolation between the two order statistics
    assert lo == 0.25 and p10 == pytest.approx(0.25 + 0.1 * 0.75)


def test_mass_recall_per_kv_head_selection_maps_query_heads_as_gqa():
    # 4 query heads, 2 KV heads: query heads 0, 1 read KV head 0
    mass = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    assert pages.mass_recall(mass, torch.tensor([[0], [1]]))[0] == 1.0
    assert pages.mass_recall(mass, torch.tensor([[1], [0]]))[0] == 0.0


def test_mass_recall_p10_over_sixteen_heads():
    mass = torch.stack([torch.tensor([float(h), 16.0 - h]) for h in range(N_Q_HEADS)])
    r = torch.arange(N_Q_HEADS, dtype=torch.float32) / 16
    lo, p10 = pages.mass_recall(mass, torch.tensor([0]))
    assert lo == 0.0 and p10 == pytest.approx(torch.quantile(r, 0.1).item()) and p10 == pytest.approx(1.5 / 16)


def test_oracle_sums_over_query_heads():
    mass = torch.tensor([[0.9, 0.1, 0.0], [0.0, 0.5, 0.5], [0.0, 0.5, 0.5]])
    assert pages.oracle(mass, 1).tolist() == [1]          # column sums 0.9, 1.1, 1.0
    assert pages.oracle(mass, 2).tolist() == [1, 2]


def test_page_mass_sums_each_eligible_page():
    probs = torch.arange(2 * 14, dtype=torch.float32).reshape(2, 14)
    got = pages.page_mass(probs, torch.tensor([1, 2]), P=4)      # tokens [4, 8) and [8, 12)
    assert got.tolist() == [[4 + 5 + 6 + 7, 8 + 9 + 10 + 11], [18 + 19 + 20 + 21, 22 + 23 + 24 + 25]]


def test_granularity_at_equal_budget():
    # 2 KV heads, 2 query heads each; 4 eligible pages of P = 2 tokens; budget 1 page per KV head = 2 tokens per KV head
    probs = torch.zeros(4, 12)
    probs[0:2, 2] = probs[0:2, 4] = 1.0       # KV head 0: one token in page 1, one in page 2
    probs[2:4, 6] = probs[2:4, 7] = 1.0       # KV head 1: both tokens of page 3
    ids = torch.tensor([1, 2, 3, 4])
    got = {k: tuple(x.item() for x in v) for k, v in pages.granularity(probs, ids, m=1, P=2, n_kv=2).items()}
    assert got['layer'][0] == 0.0                         # one page for every head: page 3 (mass 4) leaves KV head 0 empty
    assert got['kv_head'] == (0.5, 0.5)                   # KV head 0 picks page 1 (tie, lower), KV head 1 picks page 3
    assert got['token'] == (1.0, 1.0)                     # 2 tokens per KV head


def test_granularity_defaults_spend_the_plan_budget():
    # F: M pages of P per KV head (8,192 slots per layer) at every granularity: M eligible pages fit whole, M + 1 do not
    g = torch.Generator().manual_seed(0)
    for n, full in ((M, True), (M + 1, False)):
        probs = torch.rand(N_Q_HEADS, SINK + n * P, generator=g) + 0.1
        got = pages.granularity(probs, torch.arange(1, 1 + n))
        for lo, _ in got.values():
            assert (lo == pytest.approx(1.0)) is full


def test_misses_reuse_runs_no_unique():
    # selections hold distinct columns, so isin may assume_unique; aten::_unique syncs host and device on CUDA
    from torch.profiler import ProfilerActivity, profile
    sel, prev = torch.arange(M), torch.arange(M // 2, M + M // 2)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        m, r = pages.misses_reuse(sel, prev)
    names = {e.key for e in prof.key_averages()}
    assert 'aten::isin' in names and not any('unique' in n for n in names), sorted(names)
    assert m.item() == M // 2 and r.item() == 0.5
