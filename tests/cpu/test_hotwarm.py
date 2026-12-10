"""#127: the two-tier RAM cache (Hot + predictive Warm). Stage 1: the step x layer simulator (VRAM ring -> Hot -> Warm ->
NVMe), its predictors, metrics, the mem_total sweep and the development-only row loader. Stage 2: the replay of the
remaining critical-path misses with #126's reader (a fake backend here), A16 read coalescing, and the registered rule."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from phase0 import hotwarm as hw
from phase0 import nvme_replay as nr
from phase1a import ablation, cache_sim
from phase1a.constants import T_STEP
from phase1a.data import half_of

ROOT = Path(__file__).resolve().parents[2]


def _sel(steps=60, layers=8, m=6, ids=80, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([[np.sort(rng.choice(ids, m, replace=False)) for _ in range(layers)] for _ in range(steps)]).astype(np.int16)


# --- the simulator -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('c, h', [(6, 0), (8, 10), (12, 30)])
def test_with_no_warm_ring_plus_hot_is_126s_exclusive_lru_of_c_plus_r(c, h):
    sel = _sel()
    res = hw.simulate(sel, c, h, 0)
    assert res['misses'].tolist() == cache_sim.lru_misses(sel, c + h).tolist()
    assert res['warm_hits'].sum() == 0 and res['prefetch_reads'].sum() == 0


def test_the_sanity_check_at_126s_r_80_on_an_a16_shaped_log():
    sel = _sel(steps=40, m=64, ids=600, seed=3)
    u = ablation.units_per_page('A16')
    h, w = hw.split_units('A16', 80, 0.0)
    assert (h, w) == (80 * u, 0)
    res = hw.simulate(sel, 64 * u // 16, h // 16, 0)                    # scaled down x16, the same identity
    assert res['misses'].tolist() == cache_sim.lru_misses(sel, 64 * u // 16 + h // 16).tolist()


def test_a_misprediction_stays_in_warm_and_never_evicts_hot():
    # one layer, ring 2, Hot 2, Warm 2: step 0 {1,2}, step 1 {3,4} (1,2 to Hot); the cross-layer predictor is off, the
    # temporal one predicts junk (5, 6 never used); Hot still serves 1 and 2 at step 2
    sel = np.array([[[1, 2]], [[3, 4]], [[1, 2]]], dtype=np.int16)
    res = hw.simulate(sel, 2, 2, 2, predictors=('temporal',), extra={1: {0: [5, 6, 7, 8]}})
    assert res['misses'][2, 0] == 0 and res['prefetch_reads'].sum() >= 2


def test_a_warm_hit_is_not_a_miss_and_is_promoted():
    # two layers: layer 0 selects {1, 2}; the cross-layer predictor prefetches {1, 2} for layer 1 in the same step
    sel = np.array([[[1, 2], [1, 2]], [[3, 4], [3, 4]], [[1, 2], [1, 2]]], dtype=np.int16)
    res = hw.simulate(sel, 2, 2, 4, predictors=('cross',))
    assert res['misses'][0].tolist() == [2, 0] and res['warm_hits'][0].tolist() == [0, 2]
    assert res['misses'][2].tolist() == [0, 0]                         # 1, 2 left the ring for Hot in both layers


def test_a_prediction_for_its_own_layer_step_is_never_a_hit():
    sel = np.array([[[1, 2], [5, 6]]], dtype=np.int16)                 # layer 0 never predicts layer 0, nor layer 1 layer 0
    res = hw.simulate(sel, 2, 0, 8, predictors=('cross',))
    assert res['misses'][0].tolist() == [2, 2] and res['warm_hits'].sum() == 0


def test_the_temporal_predictor_reads_step_t_minus_1s_selections_of_every_layer():
    # the literal reading (the layer's own t-1 selection, not in its ring) is empty: C >= M keeps S(t-1) in the ring.
    # Layer 1 selects at step 1 what layer 0 selected at step 0
    sel = np.array([[[1, 2], [7, 8]], [[3, 4], [1, 2]]], dtype=np.int16)
    res = hw.simulate(sel, 2, 0, 8, predictors=('temporal',))
    assert res['warm_hits'][1].tolist() == [0, 2] and res['misses'][1].tolist() == [2, 0]


def test_a_prediction_expires_after_its_ttl():
    sel = np.array([[[1, 2], [7, 8]]] + [[[3, 4], [9, 10]]] * 4 + [[[3, 4], [1, 2]]], dtype=np.int16)
    res = hw.simulate(sel, 2, 0, 8, predictors=('temporal',), ttl=1)
    assert res['warm_hits'][5, 1] == 0                                 # predicted at step 0, needed at step 5


def test_the_heavy_hitter_stand_in_loads_the_k_most_selected_units_at_step_k():
    sel = np.array([[[1, 2]], [[1, 3]], [[5, 6]], [[7, 8]], [[1, 9]]], dtype=np.int16)
    res = hw.simulate(sel, 2, 0, 1, predictors=('heavy',), heavy_k=3)
    assert res['heavy_reads'] == 1 and res['warm_hits'][4, 0] == 1    # unit 1 (2 of 3 steps) loaded at step 3, hit at 4
    assert 'stand-in' in hw.HEAVY_LABEL and 'first K decode steps' in hw.HEAVY_LABEL


def test_prefetch_reads_per_token_respect_the_cap():
    sel = _sel(m=6, ids=300)
    res = hw.simulate(sel, 6, 0, 200, predictors=('cross', 'temporal'), cap=5)
    assert res['prefetch_reads'].max() <= 5 and res['prefetch_reads'].sum() > 0


def test_the_cap_is_one_step_of_what_the_reader_delivers_in_requests_or_bytes():
    # #126: about 26k reads/s on one thread (A16's plateau) and about 1.5 GB/s (A12). A16's prefetches are coalesced: a
    # request is up to one span (4 head-units, 49,152 B), so the cap counts requests and is still bound by the read rate
    for arm in hw.ARMS:
        req = nr.ARMS[arm]['unit_bytes'] * hw.CAP_SPAN.get(arm, 1)
        assert hw.cap_units(arm) == int(T_STEP * min(hw.READ_RATE, hw.PREFETCH_BW / req))
    assert hw.CAP_SPAN == {'A16': 4} and hw.cap_units('A16') == 317 and hw.cap_units('A12') == 131


def test_with_a_span_the_cap_charges_one_request_per_span_of_a_layer():
    sel = np.array([[[0, 1, 2, 3], [20, 21, 22, 23]], [[40, 41, 42, 43], [40, 41, 42, 43]]], dtype=np.int16)
    per_unit = hw.simulate(sel, 4, 0, 8, predictors=('cross',), cap=1)
    per_span = hw.simulate(sel, 4, 0, 8, predictors=('cross',), cap=1, span=4)
    assert per_unit['warm_hits'][1, 1] == 1 and per_span['warm_hits'][1, 1] == 4
    assert per_span['prefetch_reads'][1] == 4                          # bytes still count every unit


def test_in_the_union_each_capped_predictor_has_its_own_share_of_the_cap():
    # step 1: temporal (issued first) finds 2 fresh units (12, 13 for layer 0; layer 1 already holds 10, 11 from step 0's
    # cross); cross then needs 1 and 2 for layer 1. A shared cap of 2 would go to temporal alone; with a share each, 1 + 1
    sel = np.array([[[10, 11], [12, 13]], [[1, 2], [1, 2]]], dtype=np.int16)
    res = hw.simulate(sel, 2, 0, 8, predictors=('cross', 'temporal'), cap=2)
    assert res['warm_hits'][1, 1] == 1 and res['prefetch_reads'][1] == 2


def test_a16_prefetch_requests_are_coalesced_runs_of_one_span():
    ub = nr.ARMS['A16']['unit_bytes']
    got = hw._prefetch_reqs('A16', [(0, 4), (0, 5), (0, 7), (1, 4)])
    assert got == [(nr.offset('A16', 0, 4), 2 * ub), (nr.offset('A16', 0, 7), ub), (nr.offset('A16', 1, 4), ub)]
    assert hw._prefetch_reqs('A12', [(0, 5), (0, 6)]) == [(nr.offset('A12', 0, 5), 139_264), (nr.offset('A12', 0, 6), 139_264)]


def test_metrics_precision_recall_and_prefetch_bytes():
    res = dict(misses=np.array([[9, 9], [1, 2], [0, 1]]), warm_hits=np.array([[0, 0], [3, 1], [2, 0]]),
               prefetch_reads=np.array([0, 8, 4]), heavy_reads=4)
    m = hw.row_metrics(res, 'A12')
    assert m['misses_mean'] == pytest.approx(1.0) and m['warm_hits'] == 6 and m['misses'] == 4   # from step 1
    assert m['prefetch_units'] == 16 and m['tokens'] == 2
    assert m['prefetch_bytes_per_token'] == pytest.approx(16 * 139_264 / 2)
    agg = hw.pooled([m, m])
    assert agg['precision'] == pytest.approx(6 / 16) and agg['recall'] == pytest.approx(6 / 10)


# --- memory and the sweep ------------------------------------------------------------------------------------------------------

def test_mem_total_is_the_nvme_tier_plus_the_ram_cache_at_128k():
    for arm in hw.ARMS:
        sel, c = nr.ARMS[arm]['sel'], nr.ARMS[arm]['c']
        m = ablation.budget(sel, ablation.T_128K, ablation.W_RECENT)
        base = ablation.mem_total_nvme(sel, ablation.T_128K, m, w_recent=ablation.W_RECENT, c=c)
        extra = ablation.ram_cache_bytes(sel, 100, 'exclusive', c) / (ablation.KV_BYTES_BF16_PER_TOKEN * ablation.T_128K)
        assert hw.mem_total(arm, 0) == pytest.approx(base) and hw.mem_total(arm, 100) == pytest.approx(base + extra)
        levels = hw.ram_levels(arm)
        assert levels[0] == 0 and all(hw.mem_total(arm, r) <= hw.BAR_MEM for r in levels)
        assert levels == sorted(levels) and levels[-1] == hw.max_ram_pages(arm)
    assert hw.max_ram_pages('A20') == 2048 - 48                       # the whole store fits: no more than it holds


def test_the_split_divides_the_ram_cache_in_the_arms_units():
    assert hw.split_units('A16', 160, 0.25) == (1920, 640) and hw.split_units('A12', 160, 0.5) == (80, 80)


def test_the_configs_cover_each_predictor_alone_and_the_union_at_every_split():
    cfgs = hw.configs('A12')
    w0 = [c for c in cfgs if c['split'] == 0]
    assert all(c['predictors'] == () for c in w0) and len(w0) == len(hw.ram_levels('A12'))
    sets = {c['predictors'] for c in cfgs if c['split'] > 0}
    assert sets == {('cross',), ('temporal',), ('heavy',), ('cross', 'temporal', 'heavy')}
    assert {c['split'] for c in cfgs} == {0, 0.25, 0.5, 0.75}
    assert not [c for c in cfgs if c['ram_pages'] == 0 and c['split'] > 0]


# --- rows: development only ----------------------------------------------------------------------------------------------------

def _ids(half, n):
    out, i = [], 0
    while len(out) < n:
        q = f'{half}-{i}'
        if half_of(q) == half:
            out.append(q)
        i += 1
    return out


def _write_rows(d, ids, arms=('A12',), T=125_000, steps=12, m=None):
    d.mkdir(parents=True, exist_ok=True)
    for i, q in enumerate(ids):
        z = {f'sel_{a}': _sel(steps=steps, m=m or (512 if a == 'A16' else 32), ids=2000, seed=i) for a in arms}
        np.savez(d / f'longbench2-{q}.npz', **z)
        (d / f'longbench2-{q}.json').write_text(json.dumps(dict(id=q, window_end=T, window_start=T - 512)), encoding='utf-8')


def test_rows_are_development_only_and_deduplicated_across_folders(tmp_path):
    dev = _ids('dev', 4)
    _write_rows(tmp_path / 'a', dev[:3])
    _write_rows(tmp_path / 'b', dev[1:], T=80_000)
    rows = hw.load_rows([tmp_path / 'a', tmp_path / 'b'], 'A12')
    assert [r['id'] for r in rows] == sorted(dev) and {r['T'] for r in rows if r['id'] in dev[1:3]} == {125_000}
    _write_rows(tmp_path / 'h', _ids('heldout', 1))
    with pytest.raises(ValueError, match='held-out'):
        hw.load_rows([tmp_path / 'h'], 'A12')


def test_the_stage_1_cli_writes_the_sweep_the_curve_and_the_best_per_arm(tmp_path):
    dev = _ids('dev', 3)
    _write_rows(tmp_path / 'r', dev, arms=('A12', 'A20', 'A16'), steps=10, m=None)
    out = tmp_path / 'out'
    assert hw.main(['sweep', '--rows', str(tmp_path / 'r'), '--out', str(out), '--workers', '1', '--levels', '0,32,80']) == 0
    res = json.loads((out / 'stage1.json').read_text(encoding='utf-8'))
    for arm in hw.ARMS:
        a = res['arms'][arm]
        assert a['best']['mem_total'] <= hw.BAR_MEM and a['curve'] and len(a['configs']) == len(hw.configs(arm, (0, 32, 80)))
        for c in a['configs']:
            assert {'decision', 'context', 'all'} <= set(c['bins']) and 'precision' in c and 'prefetch_bytes_per_token' in c
    text = (out / 'stage1.md').read_text(encoding='utf-8')
    assert 'held-out' in text and 'not used' in text and 'stand-in' in text


# --- stage 2 -------------------------------------------------------------------------------------------------------------------

def test_a16_coalescing_merges_adjacent_head_units_of_one_span_only():
    keys = np.array([4 * 7 + 0, 4 * 7 + 1, 4 * 7 + 3, 4 * 8 + 0, 4 * 8 + 1, 4 * 8 + 2, 4 * 8 + 3, 4 * 9 + 0])
    assert hw.coalesce(keys) == [(28, 2), (31, 1), (32, 4), (36, 1)]   # 4*7+3 and 4*8+0 are adjacent but two spans


class FakeIO:
    def __init__(self):
        self.created, self.removed, self.fg, self.bg = [], [], [], []

    def write_store(self, path, size):
        self.created.append(str(path))
        return 0.1

    def open(self, path, max_bytes, q):
        return _FakeReader(self, q)

    def remove(self, path):
        self.removed.append(str(path))


class _FakeReader:
    def __init__(self, io, q):
        self.io, self.q = io, q

    def read_reqs(self, reqs, q):
        (self.io.bg if q == hw.BG_Q else self.io.fg).append(list(reqs))
        return 1e-4 * len(reqs)

    def close(self):
        pass


def test_stage_2_times_only_the_critical_misses_and_sends_prefetches_to_the_background(tmp_path):
    rows = [dict(id='r', T=125_000, sel=_sel(steps=40, m=32, ids=2000, seed=5))]
    cfg = dict(arm='A12', ram_pages=80, split=0.5, predictors=('cross', 'temporal', 'heavy'))
    io = FakeIO()
    r = hw.replay_config(io, cfg, rows, tmp_path, q_fg=4, repeats=3, step_every=8, pace=0)
    assert r['repeats'] == 3 and set(r['spread']) == {'token_p50', 'token_p95'} and r['cold']['n_tokens'] == 1
    assert r['n_tokens'] == len(nr.sampled_steps(40, 8))
    steps = nr.sampled_steps(40, 8)
    sim = hw.simulate(rows[0]['sel'], 48, *hw.split_units('A12', 80, 0.5), predictors=cfg['predictors'],
                      cap=hw.cap_units('A12'), record=steps + nr.COLD_STEPS)
    fg_units = sum(n for reqs in io.fg for _, n in reqs) // 139_264
    crit = {t: sum(len(k) for k in sim['record'][t]['critical']) for t in sim['record']}
    assert fg_units == 3 * sum(crit[t] for t in steps) + crit[1]        # 3 repeats of the sample, the cold row once
    assert io.removed == io.created and io.bg


def test_each_token_is_paced_to_one_decode_step_so_the_background_gets_a_steps_time(tmp_path):
    rows = [dict(id='r', T=125_000, sel=_sel(steps=40, m=32, ids=2000, seed=5))]
    cfg = dict(arm='A12', ram_pages=80, split=0.5, predictors=('cross',))
    t0 = time.perf_counter()
    r = hw.replay_config(FakeIO(), cfg, rows, tmp_path, q_fg=4, repeats=3, step_every=8, pace=0.02)
    assert time.perf_counter() - t0 >= (3 * r['n_tokens'] + 1) * 0.02 * 0.95
    assert hw.PACE == T_STEP


def test_the_registered_rule_reads_a16s_smallest_mem_total_at_p95_within_12_2_ms():
    res = {'A16': [dict(mem_total=0.40, token_ms=dict(p95=13.0), coalesce=False),
                   dict(mem_total=0.40, token_ms=dict(p95=11.5), coalesce=True),     # a level passes if one config does
                   dict(mem_total=0.45, token_ms=dict(p95=11.0), coalesce=False),
                   dict(mem_total=0.30, token_ms=dict(p95=12.0), coalesce=True),
                   dict(mem_total=0.62, token_ms=dict(p95=1.0), coalesce=False)],
           'A12': [dict(mem_total=0.30, token_ms=dict(p95=2.0), coalesce=False)]}
    r = hw.rule(res)
    assert r['met'] and r['choice']['mem_total'] == 0.30 and r['choice']['coalesce']
    res['A16'][3]['prefetch_dropped'] = 5                               # a dropped prefetch was a Warm hit the sim assumed
    r = hw.rule(res)
    assert r['met'] and r['choice']['mem_total'] == 0.40
    r = hw.rule({'A16': [dict(mem_total=0.5, token_ms=dict(p95=20.0), coalesce=False)], **{k: v for k, v in res.items()
                                                                                         if k != 'A16'}})
    assert not r['met'] and 'fallback' in r['line'] and 'A12' in r['line']


def _run(mem, p95, **kw):
    return dict(dict(mem_total=mem, token_ms=dict(p95=p95), coalesce=False), **kw)


def test_amendment_2_a_pick_must_be_monotone_in_size_or_the_rule_is_unresolved():
    r = hw.rule({'A16': [_run(0.258, 12.05), _run(0.270, 15.3), _run(0.291, 9.3)]})
    assert not r['met'] and r['unresolved'] and r['choice'] is None and 'fallback' not in r['line']
    assert 'unresolved between 0.2580 and 0.2910' in r['line'] and r['bound']['mem_total'] == 0.291
    assert 'post-hoc' in r['line']
    r = hw.rule({'A16': [_run(0.258, 12.5), _run(0.270, 12.1), _run(0.291, 9.3)]})
    assert r['met'] and not r['unresolved'] and r['choice']['mem_total'] == 0.270
    text = hw.stage2_table([], hw.rule({'A16': [_run(0.258, 12.05), _run(0.270, 15.3), _run(0.291, 9.3)]}))
    assert 'unresolved' in text and 'meets the rule' not in text


def test_round_3_monotonicity_is_judged_inside_each_group_the_observed_case():
    # rerun2, Hot-only coalesced: H+W 32 passed at 12.05 ms, 80 failed at 15.34; another group passing at 80 must not hide it
    runs = [_run(0.2579, 12.05, coalesce=True, predictors=[]), _run(0.2704, 15.34, coalesce=True, predictors=[]),
            _run(0.2579, 13.6, predictors=[]), _run(0.2704, 11.46, predictors=[])]
    r = hw.rule({'A16': runs})
    assert not r['met'] and r['unresolved'] and 'unresolved between 0.2579 and 0.2704' in r['line']
    ok = [_run(0.2579, 13.6, coalesce=True, predictors=[]), _run(0.2704, 11.0, coalesce=True, predictors=[]),
          _run(0.2579, 12.1, predictors=['cross'], bg='process'), _run(0.2704, 12.0, predictors=['cross'], bg='process'),
          _run(0.2579, 12.15, predictors=['cross'], bg='thread', prefetch_dropped=3),
          _run(0.2704, 12.0, predictors=['cross'], bg='thread')]
    r = hw.rule({'A16': ok})
    assert r['met'] and r['choice']['mem_total'] == 0.2579 and r['choice']['bg'] == 'process'


def test_the_stage_2_table_lists_hot_only_per_level_and_never_names_a_smallest_one():
    runs = [dict(_run(m, p, anchor=True), arm='A16', ram_pages=lv, split=0, predictors=[], coalesce=False,
                 spread=dict(token_p50=[1, 2], token_p95=[p, p]), cold=dict(token_ms=dict(p50=1, p95=2, p99=3)),
                 prefetch_reads_done=0, prefetch_dropped=0)
            for m, p, lv in ((0.258, 12.0, 32), (0.270, 15.0, 80))]
    for r in runs:
        r['token_ms'].update(p50=1.0, p99=20.0)
    text = hw.stage2_table(runs, hw.rule({'A16': runs}))
    assert 'smallest mem_total' not in text.split('## The registered rule')[1].split('\n', 2)[2]
    assert 'Hot-only best p95 per level: 32: 12.00, 80: 15.00' in text


def test_interleaved_repeats_go_round_robin_over_the_configs(tmp_path):
    rows = [dict(id='r', T=125_000, sel=_sel(steps=40, m=32, ids=2000, seed=5))]
    cfgs = [dict(arm='A12', ram_pages=80, split=0, predictors=(), coalesce=False, bg='thread'),
            dict(arm='A12', ram_pages=80, split=0.5, predictors=('cross',), coalesce=False, bg='thread')]
    io = FakeIO()
    runs, order = hw.replay_interleaved(io, cfgs, rows, tmp_path, repeats=3, step_every=8, pace=0, log=lambda *_: None)
    assert order == [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
    assert [r['repeats'] for r in runs] == [3, 3] and all(len(r['runs']) == 3 for r in runs)
    assert runs[1]['bg'] == 'thread' and runs[0]['anchor'] and not runs[1]['anchor'] and io.removed == io.created


def test_bg_both_runs_each_cross_config_in_a_thread_and_in_a_process_and_hot_only_once():
    cfgs = [dict(arm='A16', ram_pages=80, split=0, predictors=()), dict(arm='A16', ram_pages=80, split=0.25,
                                                                        predictors=('cross',))]
    out = hw.expand(cfgs, coalesce=(False, True), bg='both')
    assert [(c['predictors'], c['coalesce'], c['bg']) for c in out] == [
        ((), False, 'thread'), ((), True, 'thread'),
        (('cross',), False, 'thread'), (('cross',), True, 'thread'), (('cross',), False, 'process'),
        (('cross',), True, 'process')]


def _cli_rows(tmp_path):
    dev = _ids('dev', 2)
    _write_rows(tmp_path / 'r', dev, arms=('A16',), steps=20, m=None)
    out = tmp_path / 'out'
    assert hw.main(['sweep', '--rows', str(tmp_path / 'r'), '--out', str(out), '--workers', '1', '--arms', 'A16',
                    '--levels', '0,32,80,160']) == 0
    return out, ['replay', '--stage1', str(out / 'stage1.json'), '--rows', str(tmp_path / 'r'), '--out', str(out),
                 '--step-every', '8', '--arms', 'A16']


@pytest.mark.parametrize('extra, why', [(['--levels', '32,80,160', '--pace', '0.001', '--interleave', '5'], 'paced'),
                                        (['--levels', '32,80', '--pace', '0', '--interleave', '5'], 'levels'),
                                        (['--levels', '32,80,160', '--pace', '0'], 'round-robin'),
                                        (['--levels', '32,80,160', '--pace', '0', '--interleave', '4'], 'round-robin')])
def test_round_3_only_a_complete_unpaced_round_robin_run_prints_a_verdict(tmp_path, extra, why):
    out, base = _cli_rows(tmp_path)
    assert hw.main(base + extra + ['--tag', 't'], io=FakeIO()) == 0
    res = json.loads((out / 'stage2-t.json').read_text(encoding='utf-8'))
    assert res['rule']['line'].startswith('no readout') and why in res['rule']['line'] and not res['rule'].get('met')
    text = (out / 'stage2-t.md').read_text(encoding='utf-8')
    assert 'no readout' in text and 'meets the rule' not in text and 'unresolved between' not in text


def test_round_3_a_complete_run_prints_the_verdict(tmp_path):
    out, base = _cli_rows(tmp_path)
    assert hw.main(base + ['--levels', '32,80,160', '--pace', '0', '--interleave', '5', '--tag', 't'], io=FakeIO()) == 0
    res = json.loads((out / 'stage2-t.json').read_text(encoding='utf-8'))
    assert not res['rule']['line'].startswith('no readout') and res['rule']['readout']


class _BadReader:
    def read_reqs(self, reqs, q):
        raise OSError('disk gone')


def test_round_3_a_failed_background_thread_raises_instead_of_hanging_or_counting_drops():
    bg = hw._ThreadBG(_BadReader(), 1)
    assert bg.submit([(0, 4096)])
    bg.th.join(10)
    assert not bg.th.is_alive()
    with pytest.raises(OSError, match='disk gone'):
        for _ in range(hw.BG_QUEUE + 2):                                # the error surfaces, never a silent drop
            bg.submit([(0, 4096)])
    with pytest.raises(OSError, match='disk gone'):
        bg.finish()


class _FgFails:
    def read_reqs(self, reqs, q):
        raise ValueError('foreground broke')


class _BgFinishFails:
    def submit(self, reqs):
        return True

    def finish(self):
        raise OSError('background broke')


def test_round_3_a_background_failure_at_finish_does_not_mask_the_foregrounds():
    sel = _sel(steps=10, m=32, ids=2000)
    cfg = dict(arm='A12', ram_pages=80, split=0.5, predictors=('cross',))
    sims, steps_of = hw._sims(cfg, [dict(id='r', T=125_000, sel=sel)], 4)
    with pytest.raises(ValueError, match='foreground broke'):
        hw._replay_on(_FgFails(), _BgFinishFails, cfg, sims, steps_of, 4, 1, False, 0)
    with pytest.raises(OSError, match='background broke'):                  # alone, it surfaces
        hw._replay_on(FakeIO().open('x', 1, 4), _BgFinishFails, cfg, sims, steps_of, 4, 1, False, 0)


def test_round_3_bg_process_really_uses_the_process_reader(tmp_path, monkeypatch):
    made = []

    class _FakeProc:
        def __init__(self, path, max_bytes, q):
            made.append((str(path), max_bytes, q))

        def submit(self, reqs):
            return True

        def finish(self):
            return 0
    monkeypatch.setattr(hw, '_ProcBG', _FakeProc)
    rows = [dict(id='r', T=125_000, sel=_sel(steps=20, m=32, ids=2000, seed=5))]
    cfg = dict(arm='A12', ram_pages=80, split=0.5, predictors=('cross',))
    hw.replay_arm(FakeIO(), [dict(cfg, coalesce_runs=(False,))], rows, tmp_path, repeats=1, step_every=8, log=lambda *_: None,
                  pace=0, bg_mode='process')
    assert len(made) == 1
    hw.replay_interleaved(FakeIO(), [dict(cfg, coalesce=False, bg='process'), dict(cfg, coalesce=False, bg='thread')], rows,
                          tmp_path, repeats=2, step_every=8, pace=0, log=lambda *_: None)
    assert len(made) == 3                                                    # the process config, both passes; not the thread
    out, base = _cli_rows(tmp_path)
    made.clear()
    assert hw.main(base + ['--levels', '32', '--pace', '0', '--bg', 'process', '--tag', 'p'], io=FakeIO()) == 0
    assert made


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows unbuffered I/O')
def test_round_3_the_parent_waits_for_the_child_and_a_child_that_cannot_open_fails_the_parent(tmp_path):
    with pytest.raises(OSError, match='did not start'):
        hw._ProcBG(tmp_path / 'missing.store', 8192, 2)                  # the child sends 'failed'; the parent raises
    from phase0 import winio
    path = tmp_path / 'tiny.store'
    winio.WinIO().write_store(path, 16 * 4096, chunk=8192)
    bg = hw._ProcBG(path, 8192, 2)
    assert bg.proc.is_alive() and bg.submit([(0, 4096), (8192, 8192)])
    assert bg.finish() == 2 and not bg.proc.is_alive()
    winio.WinIO().remove(path)                                               # no child holds the store open


def test_the_replay_cli_interleaves_on_request(tmp_path):
    dev = _ids('dev', 2)
    _write_rows(tmp_path / 'r', dev, arms=('A12', 'A20', 'A16'), steps=20, m=None)
    out = tmp_path / 'out'
    assert hw.main(['sweep', '--rows', str(tmp_path / 'r'), '--out', str(out), '--workers', '1', '--levels', '0,32,80']) == 0
    assert hw.main(['replay', '--stage1', str(out / 'stage1.json'), '--rows', str(tmp_path / 'r'), '--out', str(out),
                    '--step-every', '8', '--pace', '0', '--levels', '32,80', '--arms', 'A16', '--interleave', '5',
                    '--tag', 'rr'], io=FakeIO()) == 0
    res = json.loads((out / 'stage2-rr.json').read_text(encoding='utf-8'))
    assert res['meta']['interleave'] == 5 and all(r['repeats'] == 5 for r in res['runs'])
    assert res['order'][:2] == [[0, 0], [1, 0]] and len(res['order']) == 5 * len(res['runs'])


def test_the_stage_2_cli_replays_the_curve_and_a16s_hot_only_anchors(tmp_path):
    dev = _ids('dev', 2)
    _write_rows(tmp_path / 'r', dev, arms=('A12', 'A20', 'A16'), steps=20, m=None)
    out = tmp_path / 'out'
    assert hw.main(['sweep', '--rows', str(tmp_path / 'r'), '--out', str(out), '--workers', '1', '--levels', '0,32,80']) == 0
    io = FakeIO()
    assert hw.main(['replay', '--stage1', str(out / 'stage1.json'), '--rows', str(tmp_path / 'r'), '--out', str(out),
                    '--step-every', '8', '--pace', '0'], io=io) == 0
    res = json.loads((out / 'stage2.json').read_text(encoding='utf-8'))
    a16 = [r for r in res['runs'] if r['arm'] == 'A16']
    anchors = {(r['ram_pages'], r['coalesce']) for r in a16 if r['anchor']}
    assert anchors == {(lv, c) for lv in (0, 32, 80) for c in (False, True)}
    assert all(r['split'] == 0 and r['predictors'] == [] for r in a16 if r['anchor'])
    assert 'Hot-only' in (out / 'stage2.md').read_text(encoding='utf-8') and 'rule' in res


def test_the_replay_cli_filters_levels_and_tags_its_output(tmp_path):
    dev = _ids('dev', 2)
    _write_rows(tmp_path / 'r', dev, arms=('A12', 'A20', 'A16'), steps=20, m=None)
    out = tmp_path / 'out'
    assert hw.main(['sweep', '--rows', str(tmp_path / 'r'), '--out', str(out), '--workers', '1', '--levels', '0,32,80']) == 0
    assert hw.main(['replay', '--stage1', str(out / 'stage1.json'), '--rows', str(tmp_path / 'r'), '--out', str(out),
                    '--step-every', '8', '--pace', '0', '--levels', '32', '--tag', 'unpaced'], io=FakeIO()) == 0
    res = json.loads((out / 'stage2-unpaced.json').read_text(encoding='utf-8'))
    assert {r['ram_pages'] for r in res['runs']} == {32} and res['meta']['pace'] == 0 and res['meta']['bg'] == 'thread'
    assert (out / 'stage2-unpaced.md').exists()


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows unbuffered I/O')
def test_the_background_process_reads_its_jobs_on_its_own_handle(tmp_path):
    import multiprocessing as mp

    from phase0 import winio
    path = tmp_path / 'tiny.store'
    winio.WinIO().write_store(path, 16 * 4096, chunk=8192)
    ctx = mp.get_context('spawn')
    jobs, out = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=hw._bg_worker, args=(str(path), 8192, 2, jobs, out))
    proc.start()
    bad_out = ctx.Queue()
    bad = ctx.Process(target=hw._bg_worker, args=(str(tmp_path / 'missing.store'), 8192, 2, ctx.Queue(), bad_out))
    bad.start()
    assert bad_out.get(timeout=60) == 'failed' and bad_out.get(timeout=60)['error']   # cannot open: 'failed', the error
    bad.join(60)
    assert bad.exitcode == 0
    assert out.get(timeout=60) == 'ready'                               # the store is open before the first job: the
    for job in ([(0, 4096), (8192, 8192)], [(4096 * 5, 4096)], None):   # parent waits for it, so spawn time drops nothing
        jobs.put(job)
    got = out.get(timeout=60)
    proc.join(60)
    winio.WinIO().remove(path)
    assert got['reads'] == 3 and got['error'] is None and proc.exitcode == 0


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows unbuffered I/O')
def test_the_reader_reads_requests_of_their_own_lengths_and_shares_the_file(tmp_path):
    from phase0 import winio
    path = tmp_path / 'tiny.store'
    io = winio.WinIO()
    io.write_store(path, 32 * 4096, chunk=8192)
    a, b = io.open(path, max_bytes=16384, q=4), io.open(path, max_bytes=8192, q=2)    # two handles: FILE_SHARE_READ
    try:
        assert a.read_reqs([(0, 16384), (4096 * 9, 4096), (4096 * 20, 12288)], 4, check=True) > 0
        assert b.read_reqs([(4096 * 3, 8192)], 2, check=True) > 0
        with pytest.raises(ValueError, match='slot'):
            a.read_reqs([(0, 20480)], 1)
    finally:
        a.close()
        b.close()
    io.remove(path)


def test_the_merge_gate_lints_phase0_and_phase4():
    t4 = json.loads((ROOT / '.claude' / 't4.json').read_text(encoding='utf-8'))
    assert 'uv run ruff check phase0 phase1a phase4 tests' in t4['verify']
    assert 'uv run ruff check phase0 phase1a phase4 tests' in (ROOT / '.github' / 'workflows' / 't4-verify.yml').read_text()
    assert 'uv run ruff check phase0 phase1a phase4 tests' in (ROOT / 'CLAUDE.md').read_text(encoding='utf-8')
