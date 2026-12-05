"""#126: the NVMe replay microbenchmark. The miss stream from the logged selections (cache_sim's LRU, ring_io's units), the
refine store's layout and offsets, the stats, the replay against a fake I/O backend, the early-warning rule and the CLI.
The Windows backend is exercised only on a tiny temp file; no other disk path is touched."""
import json
import sys

import numpy as np
import pytest

from phase0 import nvme_replay as nr
from phase1a import ablation, cache_sim
from phase1a.constants import LONG_T_MAX, T_STEP

GiB = 2 ** 30


# --- the miss ids: cache_sim's LRU, one implementation --------------------------------------------------------------------------

def test_lru_miss_ids_are_the_ids_lru_misses_counts():
    rng = np.random.default_rng(0)
    sel = np.stack([[np.sort(rng.choice(40, 6, replace=False)) for _ in range(3)] for _ in range(30)]).astype(np.int16)
    ids = cache_sim.lru_miss_ids(sel, 10)
    counts = cache_sim.lru_misses(sel, 10)
    assert [[len(ids[t][ly]) for ly in range(3)] for t in range(30)] == counts.tolist()
    assert all(set(ids[t][ly]) <= set(sel[t, ly].tolist()) for t in range(30) for ly in range(3))


def test_lru_miss_ids_by_hand():
    sel = np.array([[[1, 2]], [[2, 3]], [[1, 4]]], dtype=np.int16)    # C = 3: {1,2} -> 3 in, {1,2,3} -> 1 hit, 4 in, 2 out
    ids = cache_sim.lru_miss_ids(sel, 3)
    assert [list(ids[t][0]) for t in range(3)] == [[1, 2], [3], [4]]


# --- the arms, the units, the store ---------------------------------------------------------------------------------------------

def test_the_arms_of_the_issue_table():
    a = nr.ARMS
    assert (a['A16']['sel'], a['A16']['c'], a['A16']['unit_bytes']) == ('A16', 64, 12_288)
    assert (a['A12']['sel'], a['A12']['c'], a['A12']['unit_bytes']) == ('A12', 48, 139_264)
    assert (a['A20']['sel'], a['A20']['c'], a['A20']['unit_bytes']) == ('A20', 48, 81_920)
    assert (a['A16r']['sel'], a['A16r']['c'], a['A16r']['unit_bytes'], a['A16r']['io_only']) == ('A16', 64, 8_192, True)
    assert not any(a[k]['io_only'] for k in ('A16', 'A12', 'A20'))
    assert a['A16']['unit_bytes'] == ablation.read_unit_bytes_4k('A16') and ablation.read_unit_bytes('A16') == 8_704
    assert nr.R_PAGES == (0, 80) and nr.QS == (1, 4, 16, 32)


@pytest.mark.parametrize('arm, units, cap0, cap80', [('A16', 32_768, 1_024, 2_304), ('A16r', 32_768, 1_024, 2_304),
                                                     ('A12', 2_048, 48, 128), ('A20', 2_048, 48, 128)])
def test_units_and_capacities_follow_ring_io(arm, units, cap0, cap80):
    assert nr.n_units(arm) == units                                  # 131,072 tokens: 2,048 Pages; A16 x16 (head-units)
    assert nr.capacity(arm, 0) == cap0 and nr.capacity(arm, 80) == cap80


def test_the_store_is_8_layers_of_sector_aligned_units_under_4_gib():
    for arm in nr.ARMS:
        size = nr.store_bytes(arm)
        assert size == 8 * nr.n_units(arm) * nr.ARMS[arm]['unit_bytes'] and size < 4 * GiB, arm
        assert nr.ARMS[arm]['unit_bytes'] % nr.SECTOR == 0
    assert nr.store_bytes('A16') == 3 * GiB


def test_the_offset_is_layer_major_then_the_logged_key():
    s = nr.ARMS['A16']['unit_bytes']
    assert nr.offset('A16', 0, 0) == 0
    assert nr.offset('A16', 0, 4 * 7 + 2) == (4 * 7 + 2) * s           # A16's key: 16-token unit x 4 + KV head
    assert nr.offset('A16', 3, 5) == (3 * 32_768 + 5) * s
    assert nr.offset('A12', 7, 2_047) + 139_264 == nr.store_bytes('A12')
    with pytest.raises(ValueError, match='outside'):
        nr.offset('A12', 0, 2_048)
    with pytest.raises(ValueError, match='outside'):
        nr.offset('A12', 8, 0)


def test_the_a16_key_range_covers_131072_tokens():
    assert (LONG_T_MAX // 16) * 4 == nr.n_units('A16')


# --- the miss stream ------------------------------------------------------------------------------------------------------------

def _sel(steps=40, layers=8, m=4, ids=60, seed=1):
    rng = np.random.default_rng(seed)
    return np.stack([[np.sort(rng.choice(ids, m, replace=False)) for _ in range(layers)] for _ in range(steps)]).astype(np.int16)


def test_the_miss_stream_is_the_lru_at_c_then_at_c_plus_r():
    sel = _sel(m=4)
    for R, cap in ((0, 48), (80, 128)):
        stream = nr.miss_stream(sel, 'A12', R)
        assert [[len(x) for x in s] for s in stream] == cache_sim.lru_misses(sel, cap).tolist()


def test_the_sampled_tokens_start_at_step_1_every_k():
    assert nr.sampled_steps(512, 16) == list(range(1, 512, 16))
    assert nr.sampled_steps(5, 1) == [1, 2, 3, 4]


# --- the replay against a fake backend ------------------------------------------------------------------------------------------

class FakeIO:
    """Each batch costs ceil(n / q) x lat plus bytes / bw; records every call."""
    def __init__(self, lat=1e-4, bw=2e9):
        self.lat, self.bw, self.reads, self.created, self.removed = lat, bw, [], [], []

    def write_store(self, path, size):
        self.created.append((str(path), size))
        return size / self.bw

    def read_batch(self, offsets, nbytes, q):
        self.reads.append((list(offsets), nbytes, q))
        return -(-len(offsets) // q) * self.lat + len(offsets) * nbytes / self.bw

    def open(self, path, max_bytes, q):
        return self

    def close(self):
        pass

    def remove(self, path):
        self.removed.append(str(path))


def test_one_token_sums_its_8_layers_and_a_layer_without_misses_reads_nothing():
    io = FakeIO()
    stream = [[np.array([], dtype=np.int64)] * 8, [np.array([1, 2])] + [np.array([], dtype=np.int64)] * 6 + [np.array([3])]]
    t = nr.replay_tokens(io, 'A12', stream, [1], q=4)
    assert len(io.reads) == 2 and io.reads[0] == ([nr.offset('A12', 0, 1), nr.offset('A12', 0, 2)], 139_264, 4)
    assert io.reads[1][0] == [nr.offset('A12', 7, 3)]
    assert t['token_s'] == [pytest.approx(io.lat + 2 * 139_264 / io.bw + io.lat + 139_264 / io.bw)]
    assert len(t['layer_s']) == 8 and t['layer_s'].count(0.0) == 6
    assert t['bytes'] == 3 * 139_264 and t['reads'] == 3


def test_stats_are_percentiles_in_ms_and_mb_per_s():
    s = nr.summarize(dict(token_s=[0.001, 0.002, 0.003, 0.004], layer_s=[0.0005] * 8, bytes=10_000_000, reads=10,
                          read_s=0.01))
    assert s['token_ms']['p50'] == pytest.approx(2.5) and s['token_ms']['p95'] == pytest.approx(3.85)
    assert s['layer_ms']['p99'] == pytest.approx(0.5) and s['mb_s'] == pytest.approx(1000.0) and s['n_tokens'] == 4


@pytest.mark.parametrize('p50, broken', [(T_STEP * 1e3 + 0.1, True), (T_STEP * 1e3, False), (3.0, False)])
def test_the_early_warning_reads_a16_at_r_80_p50_best_q(p50, broken):
    res = {q: dict(token_ms=dict(p50=p50 + (q == 1) * 5.0)) for q in nr.QS}       # the best Q is the lowest p50
    w = nr.early_warning({'A16': {80: res, 0: {q: dict(token_ms=dict(p50=99.0)) for q in nr.QS}}})
    assert w['best_q'] != 1 and w['p50_ms'] == pytest.approx(p50) and w['broken'] is broken
    assert w['line'] == ('I/O breaks the design' if broken else 'I/O does not break the design')
    assert w['threshold_ms'] == pytest.approx(12.2)


def _rows(tmp_path, name, n=3, arms=('A12', 'A16', 'A20'), steps=20):
    d = tmp_path / name
    d.mkdir()
    for i in range(n):
        z = {}
        for a in arms:
            m = 512 if a == 'A16' else 32
            hi = nr.n_units(a)
            z[f'sel_{a}'] = np.stack([[np.sort(np.random.default_rng(i + t).choice(min(hi, 4_000), m, replace=False))
                                       for _ in range(8)] for t in range(steps)]).astype(np.int16)
        np.savez(d / f'longbench2-q{i}.npz', **z)
    return d


def test_rows_without_an_arms_selection_are_skipped_and_reported(tmp_path):
    d = _rows(tmp_path, 'dev', n=2)
    np.savez(d / 'longbench2-qx.npz', sel_A12=np.zeros((3, 8, 32), dtype=np.int16))
    sels, skipped = nr.load_sels(d, 'A16')
    assert len(sels) == 2 and skipped == ['longbench2-qx']


def test_the_cli_runs_every_arm_r_and_q_writes_json_and_a_table_and_removes_each_store(tmp_path, monkeypatch):
    dev, held = _rows(tmp_path, 'dev'), _rows(tmp_path, 'held', n=2)
    io = FakeIO()
    out = tmp_path / 'out'
    rc = nr.main(['--set', f'dev={dev}', '--set', f'heldout={held}', '--out', str(out), '--step-every', '4'], io=io)
    assert rc == 0
    res = json.loads((out / 'results.json').read_text(encoding='utf-8'))
    assert set(res['arms']) == set(nr.ARMS)
    for arm in nr.ARMS:
        a = res['arms'][arm]
        assert a['prefill_write']['bytes'] == nr.store_bytes(arm) and a['prefill_write']['s'] > 0
        for s in ('dev', 'heldout'):
            assert set(a['sets'][s]) == {str(R) for R in nr.R_PAGES}
            for R in nr.R_PAGES:
                assert set(a['sets'][s][str(R)]) == {str(q) for q in nr.QS}
                assert a['sets'][s][str(R)]['1']['n_tokens'] == (3 if s == 'dev' else 2) * len(nr.sampled_steps(20, 4))
    assert [p for p, _ in io.created] == io.removed and len(io.created) == len(nr.ARMS)    # each store deleted
    assert 'I/O' in res['early_warning']['line'] and res['early_warning']['set'] in ('dev', 'heldout')
    table = (out / 'table.md').read_text(encoding='utf-8')
    assert 'A16r' in table and 'I/O only' in table and 'p99' in table and 'MB/s' in table and 'prefill write' in table


def test_the_store_is_removed_even_when_the_replay_fails(tmp_path):
    dev = _rows(tmp_path, 'dev', n=1)

    class Boom(FakeIO):
        def read_batch(self, offsets, nbytes, q):
            raise OSError('boom')
    io = Boom()
    with pytest.raises(OSError):
        nr.main(['--set', f'dev={dev}', '--out', str(tmp_path / 'o'), '--arms', 'A12'], io=io)
    assert io.removed == [p for p, _ in io.created] and len(io.removed) == 1


# --- the Windows backend, on a tiny temp file only ------------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform != 'win32', reason='Windows unbuffered I/O')
def test_the_windows_backend_writes_and_reads_unbuffered_on_a_tiny_file(tmp_path):
    from phase0 import winio
    path = tmp_path / 'tiny.store'
    io = winio.WinIO()
    size = 16 * 4096
    assert io.write_store(path, size, chunk=8192) > 0 and path.stat().st_size == size
    r = io.open(path, max_bytes=8192, q=4)
    try:
        offs = [0, 4096 * 3, 4096 * 9, 4096 * 14]
        assert r.read_batch(offs, 8192, 4) > 0 and r.read_batch(offs, 4096, 1) > 0
        for o in offs:
            assert r.read_one(o, 4096) == winio.pattern(o, 4096)          # the bytes written at that offset
        with pytest.raises(ValueError, match='aligned'):
            r.read_batch([100], 4096, 1)
        with pytest.raises(ValueError, match='slots'):
            r.read_batch([0], 4096, 8)
    finally:
        r.close()
    io.remove(path)
    assert not path.exists()


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows unbuffered I/O')
def test_the_windows_reader_reaps_completions_from_a_port_and_every_read_lands_its_own_bytes(tmp_path):
    # #126 smoke: an event per slot and one WaitForMultipleObjects per completion capped Q 32 near 17k reads/s (Python
    # per read). The reader reaps completions in batches from an I/O completion port; check=True verifies each read
    from phase0 import winio
    path = tmp_path / 'tiny.store'
    io = winio.WinIO()
    io.write_store(path, 32 * 4096, chunk=8192)
    r = io.open(path, max_bytes=8192, q=4)
    try:
        assert r.port
        offs = [4096 * i for i in (30, 2, 17, 9, 0, 25, 11, 6, 21, 14, 3, 28)]
        assert r.read_batch(offs, 8192, 4, check=True) > 0 and r.read_batch(offs, 4096, 1, check=True) > 0
    finally:
        r.close()
    io.remove(path)
