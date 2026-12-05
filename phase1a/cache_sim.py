r"""#103: the offline VRAM page cache, CPU only, from the selection logs (ablation's npz `sel_<arm>`, int16 [steps, layers,
M]). Each full-attention layer has its own LRU cache of C pages. At each step, per layer, with S the step's selected pages:

- misses = |S \ cache|;
- every page of S becomes most recent, in the log's order (ascending page id), so within one step the higher id is the
  more recent;
- the missing pages are inserted, and the least-recent pages not in S are evicted until the cache holds <= C pages.

C >= M is required, so S always fits. The cache starts empty, so step 0 (its cold fill) is left out of the stats, as for
#101's churn (|sel \ prev|, which this equals at C = M)."""
import math
from collections import OrderedDict

import numpy as np

from phase1a import schema
from phase1a.report import _median, _pct

CAPACITIES = schema.CACHE_C


def lru_misses(sel, C):
    """sel [steps, layers, M] page ids -> int64 misses [steps, layers]."""
    ids = lru_miss_ids(sel, C)
    return np.array([[len(x) for x in step] for step in ids], dtype=np.int64).reshape(sel.shape[:2])


def lru_miss_ids(sel, C):
    """sel [steps, layers, M] page ids -> [steps][layers] int64 arrays of the ids each step misses, in the log's order
    (#126: the NVMe replay reads exactly these)."""
    steps, layers, m = sel.shape
    if C < m:
        raise ValueError(f'C {C} < M {m}: a step must fit in the cache')
    out = [[None] * layers for _ in range(steps)]
    for ly in range(layers):
        cache = OrderedDict()                        # least recent first
        for t in range(steps):
            s = [int(p) for p in sel[t, ly]]
            out[t][ly] = np.array([p for p in s if p not in cache], dtype=np.int64)
            for p in s:
                cache[p] = None
                cache.move_to_end(p)
            while len(cache) > C:                    # the front is never in S: S was just moved to the end and C >= M
                cache.popitem(last=False)
    return out


def stats(misses):
    """(mean, median, p90) over every (step >= 1, layer) cell; median and p90 as report's (numpy linear)."""
    cells = misses[1:].ravel()
    return float(np.mean(cells)), _median(cells), _pct(cells, 90)


def question_stats(sel, capacities=CAPACITIES):
    """{C: (mean, median, p90)} of one question's selection log."""
    return {c: stats(lru_misses(sel, c)) for c in capacities}


def warm_steps(C, m):
    """The cache's warm-up: ceil(C / M) steps, the most it takes M new pages a step to fill C."""
    return math.ceil(C / m)


def warm_stats(sel, capacities=CAPACITIES):
    """CONTEXT only, never the verdict's: {C: (mean, median, p90)} over every (step > warm_steps(C, M), layer) cell; NaN
    when the window has no step left after the warm-up."""
    out = {}
    for c in capacities:
        cells = lru_misses(sel, c)[warm_steps(c, sel.shape[-1]) + 1:].ravel()
        out[c] = (float(np.mean(cells)), _median(cells), _pct(cells, 90)) if cells.size else (math.nan,) * 3
    return out
