"""#126: the NVMe replay microbenchmark. The miss stream from the logged selections (cache_sim's LRU, ring_io's units), the
refine store's layout and offsets, the stats, the replay against a fake I/O backend, the early-warning rule and the CLI.
The Windows backend is exercised only on a tiny temp file; no other disk path is touched."""
import ctypes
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


def test_the_steady_state_sample_starts_at_step_2_and_step_1_is_the_cold_row():
    # #126 review: step 1 (the first after the cold fill) is ~0.2% of all steps but was 3% of the timed ones, and inflated
    # A16's p99 misses by ~33%; it is reported on its own
    assert nr.sampled_steps(512, 16) == list(range(2, 512, 16)) and 1 not in nr.sampled_steps(512, 16)
    assert nr.sampled_steps(5, 1) == [2, 3, 4] and nr.COLD_STEPS == [1]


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
                x = a['sets'][s][str(R)]['1']
                assert x['n_tokens'] == (3 if s == 'dev' else 2) * len(nr.sampled_steps(20, 4))
                assert x['repeats'] == 3 and len(x['runs']) == 3 and set(x['spread']) == {'token_p50', 'token_p95'}
                assert x['cold']['n_tokens'] == (3 if s == 'dev' else 2)
    assert [p for p, _ in io.created] == io.removed and len(io.created) == len(nr.ARMS)    # each store deleted
    assert 'I/O' in res['early_warning']['line'] and res['early_warning']['set'] in ('dev', 'heldout')
    table = (out / 'table.md').read_text(encoding='utf-8')
    assert 'A16r' in table and 'I/O only' in table and 'p99' in table and 'MB/s' in table and 'prefill write' in table
    assert 'cold (step 1)' in table and 'repeats' in table and 'min-max' in table
    assert 'per-call submission cost on one thread (mostly the kernel I/O stack)' in table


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


# --- #126 review: the cold row, repeats, the error paths, the probe -----------------------------------------------------------

def test_step_1_is_timed_only_in_the_cold_row():
    io = FakeIO()
    hit = [np.array([5, 6, 7])] * 8
    empty = [np.array([], dtype=np.int64)] * 8
    stream = [empty, hit] + [empty] * 30                                  # misses only at step 1
    steady = nr.summarize(nr.replay_tokens(io, 'A12', stream, nr.sampled_steps(32, 4), q=4))
    cold = nr.summarize(nr.replay_tokens(io, 'A12', stream, nr.COLD_STEPS, q=4))
    assert steady['token_ms']['p99'] == 0 and steady['reads'] == 0
    assert cold['n_tokens'] == 1 and cold['token_ms']['p50'] > 0 and cold['reads'] == 24


def _summ(p50, p95, p99=None):
    return dict(n_tokens=10, token_ms=dict(p50=p50, p95=p95, p99=p99 or p95), layer_ms=dict(p50=p50 / 8, p95=p95 / 8,
                p99=(p99 or p95) / 8), mb_s=100.0, reads=5, bytes=50, reads_per_layer_step=0.5)


def test_repeats_are_summarized_by_their_median_with_the_spread():
    a = nr.aggregate([_summ(5.0, 20.0), _summ(4.0, 30.0), _summ(9.0, 25.0)])
    assert a['token_ms']['p50'] == 5.0 and a['token_ms']['p95'] == 25.0 and a['repeats'] == 3
    assert a['spread'] == dict(token_p50=[4.0, 9.0], token_p95=[20.0, 30.0]) and len(a['runs']) == 3


def test_the_best_q_is_the_lowest_median_p50_not_one_runs_minimum():
    by_q = {1: nr.aggregate([_summ(20.0, 40.0)] * 3), 4: nr.aggregate([_summ(1.0, 9.0), _summ(8.0, 9.0), _summ(8.0, 9.0)]),
            16: nr.aggregate([_summ(6.0, 9.0)] * 3), 32: nr.aggregate([_summ(7.0, 9.0)] * 3)}
    w = nr.early_warning({'A16': {80: by_q}})
    assert w['best_q'] == 16 and w['p50_ms'] == 6.0                     # Q 4's single 1.0 ms run does not choose it


class FakeK32:
    """kernel32 as the Reader calls it: reads complete in order through a fake port; fail_at: the 1-based ReadFile call that
    fails at submission; short_at: the read that completes short. Records CancelIoEx, CloseHandle and VirtualFree."""
    def __init__(self, fail_at=None, short_at=None, fail_alloc=False):
        self.fail_at, self.short_at, self.fail_alloc = fail_at, short_at, fail_alloc
        self.calls, self.pending, self.n_reads, self.log = 0, [], 0, []

    def CreateFileW(self, *a):
        return 11

    def CreateIoCompletionPort(self, *a):
        return 22

    def VirtualAlloc(self, *a):
        return 0 if self.fail_alloc else 4096 * 1000

    def ReadFile(self, h, buf, n, _, ov):
        self.calls += 1
        if self.calls == self.fail_at:
            ctypes.set_last_error(5)
            return 0
        self.pending.append((ctypes.addressof(ov._obj), n // 2 if self.calls == self.short_at else n))
        ctypes.set_last_error(997)
        return 0

    def GetQueuedCompletionStatusEx(self, port, entries, count, got, timeout, alertable):
        k = min(count, len(self.pending), 1)
        for i in range(k):
            addr, n = self.pending.pop(0)
            entries[i].lpOverlapped, entries[i].dwNumberOfBytesTransferred = addr, n
        got._obj.value = k
        self.log.append(('reap', k))
        return 1

    def CancelIoEx(self, h, ov):
        self.log.append(('cancel', len(self.pending)))
        return 1

    def CloseHandle(self, h):
        self.log.append(('close', h))
        return 1

    def VirtualFree(self, *a):
        self.log.append(('free', len(self.pending)))
        return 1


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows ctypes structures and error text')
@pytest.mark.parametrize('kw', [dict(fail_at=4), dict(short_at=1)])
def test_a_read_batch_that_fails_mid_batch_cancels_and_drains_before_it_raises(kw):
    from phase0 import winio
    k = FakeK32(**kw)
    r = winio.Reader(k, 'x', 4096, 4)
    with pytest.raises(OSError):
        r.read_batch([4096 * i for i in range(10)], 4096, 4)
    assert any(e[0] == 'cancel' for e in k.log)
    assert not k.pending                                                  # every in-flight read reaped before the raise
    r.close()
    assert ('free', 0) in k.log and ('close', 11) in k.log and ('close', 22) in k.log


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows ctypes structures and error text')
def test_a_reader_whose_setup_fails_closes_what_it_opened():
    from phase0 import winio
    k = FakeK32(fail_alloc=True)
    with pytest.raises(OSError):
        winio.Reader(k, 'x', 4096, 4)
    assert ('close', 11) in k.log and ('close', 22) in k.log


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows unbuffered I/O')
def test_the_submission_probe_is_a_script_that_reports_each_size_and_q(tmp_path):
    from phase0 import probe_submit
    rows = probe_submit.probe(tmp_path / 'probe.store', size=64 * 4096, sizes=(4096, 8192), qs=(1, 4), n=16)
    assert [(r['bytes'], r['q']) for r in rows] == [(4096, 1), (4096, 4), (8192, 1), (8192, 4)]
    assert all(r['iops'] > 0 and 0 < r['submit_us'] <= r['total_us'] for r in rows)
    assert not (tmp_path / 'probe.store').exists()
