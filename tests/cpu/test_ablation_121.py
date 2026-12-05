"""#121: the held-out run of DKV's design (A12 on the NVMe tier at C = 48). E2S (dense q8_0 with the sink and the tail bf16,
as E3S is to E3), a ring C per arm (A16 at 64), the held-out guard on the ablation, and the readout verdict_121.

The arms run on the CPU tiny model at small P / sink / W_recent (test_ablation's SMALL); memory at the plan's values."""
import json

import numpy as np
import pytest
import torch

from phase1a import ablation, arms, schema
from phase1a.constants import W_RECENT
from phase1a.tiny import tiny_model

T0, STEPS = 240, 24
RUN_SMALL = dict(P=16, sink=16, w_recent=32, M=3, steps=24)


@pytest.fixture(scope='module')
def tiny():
    model = tiny_model(seed=5)
    tokens = torch.randint(0, 512, (T0 + STEPS,), generator=torch.Generator().manual_seed(3))
    return model, tokens, arms.prefill(model, tokens, T0)


def _row(ws, we, qid='7', half='dev'):
    return dict(pool='longbench2', id=qid, half=half, rank=0, stratum='gate', window_start=ws, window_end=we,
                l_bin='<16K', ngram8_ratio=0.9, exercised_1024=True, exercised_512=True, tok='x.npy')


# --- E2S: E2 as E3S is to E3 ------------------------------------------------------------------------------------------------

def test_e2s_is_e3s_with_a_q8_0_shadow_at_m_0():
    assert schema.ABLATION_ARMS[-1] == 'E2S' and ablation.ORDER == schema.ABLATION_ARMS
    e3s = ablation.ABL['E3S']
    assert ablation.ABL['E2S'] == ablation.AblArm('E2S', e3s.cold, shadow='q8_0') and e3s.shadow == 'q4_0'
    assert ablation.budget('E2S', 125_000, W_RECENT) == ablation.budget('E3S', 125_000, W_RECENT) == 0
    assert 'E2S' not in schema.SEL_ARMS + schema.RING_ARMS + schema.CHURN_ARMS


def test_e2s_memory_by_hand_at_t_37236():
    # P 64, sink 64, W_recent 1,024: eligible 36,096 tokens, sink + tail 1,140 (test_ablation's E3S case)
    T, kw = 37_236, dict(P=64, sink=64, w_recent=1_024)
    want = (16 * 1_140 + 8.5 * 36_096) / (16 * T)
    assert ablation.vram_frac('E2S', T, 0, **kw) == pytest.approx(want)
    assert ablation.vram_frac('E3S', T, 0, **kw) == pytest.approx((16 * 1_140 + 4.5 * 36_096) / (16 * T))
    assert ablation.ram_frac('E2S', T, 0, **kw) == ablation.ssd_frac('E2S', T, 0, **kw) == 0.0
    assert ablation.mem_total('E2S', T, 0, **kw) == ablation.mem_total_nvme('E2S', T, 0, **kw) == pytest.approx(want)


def test_e2s_runs_behind_the_seam_and_is_closer_to_e1_than_e3s(tiny):
    model, tokens, _ = tiny
    s, arr = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                   small=RUN_SMALL, names=('E2', 'E3S', 'E2S'))
    schema.validate_ablation(s)
    assert all(s['invariants'].values()) and 'sel_E2S' not in arr
    assert 0 < s['kl_mean']['E2S'] < s['kl_mean']['E3S']
    assert s['vram_frac']['E3S'] < s['vram_frac']['E2S'] < 1 and s['ram_frac']['E2S'] == 0.0


# --- the ring C per arm (A16 at C = 64 in #121) -------------------------------------------------------------------------------

def _cycle(m, steps=9, layers=2, sets=2):
    """Units cycling through `sets` disjoint sets of m: an LRU of < sets*m misses every step, of >= sets*m only the cold ones."""
    return np.stack([np.tile(np.arange(m, dtype=np.int16) + (t % sets) * m, (layers, 1)) for t in range(steps)])


def test_the_121_ring_c_is_a12_48_a16_64_a20_48_and_113s_stays():
    assert ablation.RING_C_121 == dict(A12=48, A16=64, A20=48)
    assert ablation.RING_C['A16'] == 48 and ablation.ring_c('A16') == 48 and ablation.ring_c('A16', ablation.RING_C_121) == 64
    assert ablation.ring_units('A16') == 768 and ablation.ring_units('A16', c=64) == 1_024     # 16 units a page-equivalent
    assert ablation.ring_units('A12', c=48) == 48


def test_every_ring_byte_and_fraction_reads_the_arms_own_c():
    T, kw = 125_000, dict(w_recent=W_RECENT)
    m = ablation.budget('A16', T, W_RECENT)
    v64 = ablation.vram_frac('A16', T, m, **kw, cache=64)
    assert ablation.vram_frac_ring('A16', T, m, **kw, c=64) == v64 > ablation.vram_frac_ring('A16', T, m, **kw)
    assert ablation.mem_total('A16', T, m, **kw, c=64) == pytest.approx(v64 + ablation.ram_frac('A16', T, m, **kw))
    assert ablation.mem_total_nvme('A16', T, m, **kw, c=64) == pytest.approx(v64 + ablation.bounce_frac('A16', T, m, **kw))
    assert ablation.ram_cache_bytes('A16', 80, 'inclusive', c=64) == (64 + 80) * 139_264 * 8
    assert ablation.ram_cache_bytes('A16', 80, 'exclusive', c=64) == 80 * 139_264 * 8
    assert 'A16' in ablation.RAM_CACHE_ARMS and 'A19' not in ablation.RAM_CACHE_ARMS   # not a C == 48 filter


def test_one_questions_ring_io_runs_at_the_arms_own_c():
    sel = _cycle(512)                                         # 2 sets of 32 page-equivalents; 48 keeps 16 of the other set
    assert ablation.ring_io_question('A16', sel)['misses'] == pytest.approx((32 + 7 * 16) / 8)
    q = ablation.ring_io_question('A16', sel, c=64)
    assert q['misses'] == pytest.approx(32 / 8)               # step 1's cold set only, over 8 steps
    assert set(q['ram']) == set(ablation.RAM_R) and q['ram'][80]['misses'] == pytest.approx(32 / 8)


def test_the_summary_records_each_ring_arms_c_and_reads_it(tiny):
    model, tokens, _ = tiny
    s, _ = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                 small=RUN_SMALL, names=('E2S', 'A12', 'A16', 'A20'), ring_c=ablation.RING_C_121)
    schema.validate_ablation(s)
    assert s['ring_c'] == dict(A12=48, A16=64, A20=48)
    kw = dict(P=16, sink=16, w_recent=32)
    m = ablation.budget('A16', 264, 32, P=16, sink=16, M=3)
    assert s['vram_frac_ring']['A16'] == pytest.approx(ablation.vram_frac('A16', 264, m, **kw, cache=64))
    assert s['mem_total_nvme']['A16'] == pytest.approx(ablation.mem_total_nvme('A16', 264, m, **kw, c=64))
    d, _ = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                 small=RUN_SMALL, names=('A16',))
    assert d['ring_c'] == dict(A16=48)                                            # no ring_c given: #113's RING_C
    old = {k: v for k, v in d.items() if k != 'ring_c'}                           # a #113 row has no ring_c: still read
    schema.validate_ablation(old)
    for bad in ({'A12': 48}, {'A16': 64.0}, {'A16': 64, 'E2S': 48}):
        with pytest.raises(ValueError, match='ring_c'):
            schema.validate_ablation({**d, 'ring_c': bad})


def test_a_resumed_row_written_at_another_ring_c_is_refused(tiny, tmp_path):
    model, tokens, _ = tiny
    kw = dict(w_recent=1024, card='cpu', commit='abc', build='tiny', small=RUN_SMALL, names=('A16',))
    assert ablation.run(model, [_row(240, 264)], lambda r: tokens, tmp_path, **kw) == ['7']
    with pytest.raises(SystemExit, match='ring'):
        ablation.run(model, [_row(240, 264)], lambda r: tokens, tmp_path, **kw, ring_c=ablation.RING_C_121)
    assert ablation.run(model, [_row(240, 264)], lambda r: tokens, tmp_path, **kw) == []


def test_the_ring_c_option_parses_arm_equals_pages():
    base = ['--model', 'm', '--census', 'c', '--out', 'o', '--card', 'A100', '--commit', 'x']
    assert ablation.parse_args(base).ring_c is None
    assert ablation.parse_args(base + ['--ring-c', 'A16=64']).ring_c == dict(A16=64)
    assert ablation.parse_args(base + ['--ring-c', 'A16=64,A12=48']).ring_c == dict(A16=64, A12=48)
    for bad in ('E2=64', 'A16=x', 'A16=16', 'A16'):                  # not a ring arm; not an int; below M; no C
        with pytest.raises(SystemExit):
            ablation.parse_args(base + ['--ring-c', bad])


def test_the_report_reads_each_rows_recorded_ring_c(tmp_path):
    rows = []
    for i, T in enumerate((125_000, 125_500, 80_000)):
        kl = dict(E1b=0.01, E2=0.4, E2S=0.5, E3S=2.0, A12=1.0, A16=0.8, A20=1.0)
        s = dict(pool='longbench2', id=f'q{i}', window_start=T - 512, window_end=T, kl_mean=kl, kl_p99=kl, a3_M=40,
                 a3_share=None, invariants=dict(finite=True, kl_nonneg=True, steps=True, partition=True),
                 harness_commit='abc', card='A100', build='b', vram_frac={a: 0.25 for a in kl},
                 vram_frac_128k={a: 0.25 for a in kl}, vram_frac_cache={'A12': {str(c): 0.25 for c in schema.CACHE_C}},
                 vram_frac_cache_128k={'A12': {str(c): 0.25 for c in schema.CACHE_C}}, ram_frac={a: 0.0 for a in kl},
                 mem_total={a: 0.25 for a in kl}, ssd_frac={a: 0.0 for a in kl}, mem_total_nvme={a: 0.25 for a in kl},
                 vram_frac_ring=dict(A12=0.24, A16=0.244, A20=0.234), ring_c=dict(ablation.RING_C_121),
                 **{k: 1.0 for a in ('A12', 'A16', 'A20') for k in schema.churn_keys(a)})
        rows.append(schema.validate_ablation(s))
        (tmp_path / f'longbench2-q{i}.json').write_text(json.dumps(s))
        np.savez_compressed(tmp_path / f'longbench2-q{i}.npz', kl=np.zeros(1), sel_A12=_cycle(32), sel_A16=_cycle(512),
                            sel_A20=_cycle(32))
    io = ablation.ring_io(tmp_path, rows)
    assert [q['misses'] for q in io['A16']] == pytest.approx([4.0] * 3)        # 64 holds both sets: the cold set only
    assert [q['misses'] for q in io['A12']] == pytest.approx([18.0] * 3)       # 48 keeps 16 of the other set: (32 + 7 x 16) / 8
    rows[1] = {**rows[1], 'ring_c': dict(A12=48, A16=48, A20=48)}
    with pytest.raises(ValueError, match='ring C'):
        ablation.ring_c_of(rows, 'A16')
    assert ablation.ring_c_of(rows, 'A12') == 48


# --- the held-out guard on the replay ---------------------------------------------------------------------------------------

def _ids(half, n, prefix='q'):
    from phase1a.data import half_of
    out, i = [], 0
    while len(out) < n:
        if half_of(f'{prefix}{i}') == half:
            out.append(f'{prefix}{i}')
        i += 1
    return out


def test_the_replay_reads_held_out_rows_only_under_121_and_121_reads_only_held_out():
    dev = [_row(0, 512, q) for q in _ids('dev', 2)]
    held = [_row(0, 512, q, 'heldout') for q in _ids('heldout', 2)]
    assert ablation.check_half(dev, None) == 'dev' and ablation.check_half(held, 121) == 'heldout'
    for rows, issue in ((held, None), (held, 113), (dev, 121), (dev + held, 121), (dev + held, None)):
        with pytest.raises(SystemExit, match='held-out'):
            ablation.check_half(rows, issue)
    lying = [dict(held[0], id=_ids('dev', 1, 'z')[0])]                   # a row whose id hashes to the other half
    with pytest.raises(SystemExit, match='hashes'):
        ablation.check_half(lying, 121)


def test_a_dev_ablation_stage_refuses_a_held_out_census_before_the_model_loads(tmp_path, monkeypatch):
    held = [_row(0, 512, q, 'heldout') for q in _ids('heldout', 2)]
    cen = dict(rows=held, w_recent=1024, decision='long', r=1.0, r_prime=None, gate_ids=[r['id'] for r in held], reason='x')
    (tmp_path / 'c.json').write_text(json.dumps(cen))
    monkeypatch.setattr(ablation, 'load_model', lambda *a: pytest.fail('the model loaded'))
    base = ['--model', 'm', '--census', str(tmp_path / 'c.json'), '--census-ids', '--out', str(tmp_path / 'o'),
            '--card', 'A100', '--commit', 'x']
    with pytest.raises(SystemExit, match='held-out'):
        ablation.main(base)
    assert ablation.parse_args(base + ['--heldout-issue', '121']).heldout_issue == 121


# --- the readout: verdict_121 (H1-H3, the primary verdict, S1 and S2), registered on #121 before any held-out row ----------

DEC_T, CTX_T = 125_000, 80_000
ARMS_121 = ('E1b', 'E2', 'E2S', 'E3S', 'A12', 'A16', 'A20')
BASE = dict(E1b=0.01, E2=0.8, E2S=0.9, E3S=2.0, A12=1.0, A16=1.1, A20=1.0)
HELD = _ids('heldout', 30, 'r')
DEV = _ids('dev', 18, 'r')


def _summ(qid, kl, T, nvme=None, vram=None, rc=None, half='heldout'):
    return schema.validate_ablation(dict(
        pool='longbench2', id=qid, half=half, window_start=T - 512, window_end=T, kl_mean=dict(kl), kl_p99=dict(kl), a3_M=40,
        a3_share=None, invariants=dict(finite=True, kl_nonneg=True, steps=True, partition=True), harness_commit='abc',
        card='A100', build='4B bf16 · HF transformers · A100', vram_frac={a: 0.25 for a in kl},
        vram_frac_128k={a: 0.25 for a in kl}, vram_frac_cache=_per(kl, schema.SEL_ARMS, cache),
        vram_frac_cache_128k=_per(kl, schema.SEL_ARMS, cache), ram_frac={a: 0.0 for a in kl},
        mem_total={a: 0.5 for a in kl}, ssd_frac={a: 0.3 for a in kl},
        mem_total_nvme={a: (nvme or {}).get(a, 0.25) for a in kl},
        vram_frac_ring=_per(kl, schema.RING_ARMS, lambda a: (vram or {}).get(a, 0.24)),
        ring_c=_per(kl, schema.RING_ARMS, lambda a: {**ablation.RING_C, **(rc or ablation.RING_C_121)}[a]),
        **{k: 1.0 for a in kl if a in schema.CHURN_ARMS for k in schema.churn_keys(a)}))


def _per(kl, arms, f):
    """{arm: f(arm)} for the arms of `arms` that ran (the schema's key sets follow the arms of the row)."""
    return {a: f(a) for a in kl if a in arms}


def cache(a):
    return {str(c): 0.25 for c in schema.CACHE_C}


def _rows121(kl=None, n_dec=9, n_ctx=9, ids=HELD, **kw):
    """n_dec decision rows then n_ctx context rows; kl: {arm: f(i)} over BASE (A12 beats E3S on every row)."""
    f = {**{a: (lambda i, v=v: v) for a, v in BASE.items()}, **(kl or {})}
    return [_summ(ids[i], {a: float(f[a](i)) for a in ARMS_121}, DEC_T if i < n_dec else CTX_T, **kw)
            for i in range(n_dec + n_ctx)]


def _ring121(rows, misses=None):
    return {a: [float((misses or {}).get(a, 4.0)) for _ in rows] for a in ('A12', 'A16', 'A20')}


def _v(rows, ring=None, io=None):
    rep = ablation.build_report(rows, {'A12': {c: [1.0] * len(rows) for c in schema.CACHE_C}}, None,
                                ring if ring is not None else _ring121(rows), io)
    return rep['verdict_121'], ablation.table(rep), rep


def _wins(k, good, bad):
    return lambda i: good if i < k else bad


def test_the_primary_passes_on_h1_h2_h3_and_the_121_readout_replaces_113s():
    v, out, rep = _v(_rows121())
    assert 'verdict_113' not in rep and 'verdict_108' not in rep and 'verdict' not in rep
    assert (v['h1']['wins'], v['h1']['losses'], v['h1']['met']) == (18, 0, True)
    assert v['h2']['ratio_e2_median'] == pytest.approx(1.25) and v['h2']['met']
    assert v['h2']['ratio_e2s_median'] == pytest.approx(1 / 0.9) and 'ratio_e2s_met' not in v['h2']   # reported, not gated
    assert v['h3']['misses_median'] == 4.0 and v['h3']['c'] == 48 and v['h3']['met']
    assert v['primary'] is True
    assert 'PRIMARY: PASS' in out and 'held-out' in out


@pytest.mark.parametrize('n, wins, met', [(18, 13, True), (18, 12, False), (10, 9, True), (10, 8, False)])
def test_h1_is_13_of_18_with_fewer_losses_and_below_18_the_one_sided_p(n, wins, met):
    rows = _rows121(dict(A12=_wins(wins, 1.0, 3.0)), n_dec=n // 2, n_ctx=n - n // 2)
    h1 = _v(rows)[0]['h1']
    assert (h1['n'], h1['wins'], h1['losses'], h1['met']) == (n, wins, n - wins, met)
    assert h1['rule'] == ('wins >= 13 of 18, fewer losses than wins' if n >= 18 else 'one-sided sign test p < 0.05')


def test_the_noise_floor_is_fail_closed_on_h1():
    rows = _rows121(dict(E1b=lambda i: 1.0, E3S=lambda i: 1.5))         # E1b / E3S 0.67 >= 0.3; A12 within 2x of E3S
    v, out, _ = _v(rows)
    assert v['noise_floor']['tripped'] and not v['h1']['trusted'] and not v['h1']['met'] and v['h1']['wins'] == 18
    assert v['primary'] is False and v['s1'] is None and v['s2'] is None
    assert 'PRIMARY: FAIL' in out and 'not read' in out


@pytest.mark.parametrize('kw, failed', [(dict(kl=dict(E2=lambda i: 0.6)), 'kl'),            # 1.0 / 0.6 = 1.67 > 1.5
                                        (dict(vram=dict(A12=0.29)), 'vram'),
                                        (dict(nvme=dict(A12=0.61)), 'mem')])
def test_h2_gates_kl_over_e2_the_decision_bins_ring_vram_and_the_nvme_tier_mem(kw, failed):
    h2 = _v(_rows121(**kw))[0]['h2']
    assert not h2['met'] and not h2[f'{failed}_met'] and all(h2[f'{k}_met'] for k in ('kl', 'vram', 'mem') if k != failed)


def test_h2_reads_vram_and_mem_on_the_decision_bin_only():
    rows = _rows121(n_dec=9, n_ctx=9)
    for r in rows[9:]:
        r['vram_frac_ring']['A12'], r['mem_total_nvme']['A12'] = 0.29, 0.61
    assert _v(rows)[0]['h2']['met']


def test_h3_reads_a12s_ring_misses_on_the_decision_bin_at_c_48():
    rows = _rows121()
    v = _v(rows, ring=_ring121(rows, dict(A12=5.2)))[0]
    assert v['h3']['misses_median'] == 5.2 and v['h3']['g1'] == pytest.approx(5.05, abs=0.01) and not v['h3']['met']
    assert v['primary'] is False


def test_the_121_readout_refuses_rows_off_its_registration():
    with pytest.raises(ValueError, match='held-out'):
        _v(_rows121(ids=DEV, half='dev'))                                 # development rows never read as #121's
    with pytest.raises(ValueError, match='held-out'):
        _v(_rows121(ids=DEV))                                             # a row marked held-out whose id hashes to dev
    with pytest.raises(ValueError, match='held-out'):
        _v(_rows121(half='dev'))                                          # held-out ids in a row not marked held-out
    with pytest.raises(ValueError, match='ring C'):
        _v(_rows121(rc=dict(A12=48, A16=48, A20=48)))                     # A16 registered at 64
    rows = [dict(r, kl_mean={a: k for a, k in r['kl_mean'].items() if a != 'A12'}) for r in _rows121()]
    with pytest.raises(ValueError, match='A12'):
        ablation.verdict_121(rows, {}, {})


def test_s1_a16_replaces_a12_on_13_of_18_and_its_own_misses_vram_and_mem():
    rows = _rows121(dict(A16=_wins(14, 0.8, 1.2)))
    v, out, _ = _v(rows, ring=_ring121(rows, dict(A16=4.38)))
    s1 = v['s1']
    assert (s1['wins'], s1['losses'], s1['c'], s1['met']) == (14, 4, 64, True)
    assert s1['misses_median'] == 4.38 and s1['vram_met'] and s1['mem_met']
    lines = [x for x in out.splitlines() if x.startswith(('S1', 'S2'))]
    assert lines and all('chosen on dev rows already seen' in x for x in lines)
    v = _v(rows, ring=_ring121(rows, dict(A16=5.6)))[0]
    assert not v['s1']['misses_met'] and not v['s1']['met']


def test_s2_is_non_inferiority_a12_beating_a20_is_the_sign_test_read():
    # A20 a little worse on 10 of 18 (A12 wins 10, A20 8): p(A12 beats A20) = P(X >= 10 | 18) = 0.41 >= 0.05, ratio 1.02
    rows = _rows121(dict(A20=lambda i: 1.02 if i < 10 else 0.99))
    s2 = _v(rows)[0]['s2']
    assert (s2['a12_wins'], s2['a20_wins']) == (10, 8) and s2['p_a12_beats'] == pytest.approx(0.4073, abs=1e-4)
    assert s2['ratio_a12_median'] <= 1.10 and s2['met']
    # A20 worse on 14 of 18 by 5%: the ratio passes, but A12 beats it significantly (p 0.015): not non-inferior
    rows = _rows121(dict(A20=lambda i: 1.05 if i < 14 else 0.99))
    s2 = _v(rows)[0]['s2']
    assert s2['ratio_met'] and s2['p_a12_beats'] < 0.05 and not s2['met']
    # A20 better on 14 of 18: A20 winning is not a loss of A12's test, so it holds
    rows = _rows121(dict(A20=lambda i: 0.95 if i < 14 else 1.01))
    assert _v(rows)[0]['s2']['met']


def test_the_reported_columns_io_ram_cache_and_h_against_e2s_are_never_gated():
    rows = _rows121()
    q = dict(misses=4.0, p95=1.6e6, p99=2.0e6, ram={R: dict(misses=1.0, p95=7e5) for R in ablation.RAM_R})
    io = {a: [q for _ in rows] for a in ('A12', 'A16', 'A20')}
    v, out, _ = _v(rows, io=io)
    t = v['table']
    assert t['A12']['io_bytes_per_token_4k'] == pytest.approx(4.0 * 139_264 * 8)
    assert t['A16']['io_bytes_per_token_4k'] == pytest.approx(4.0 * 16 * 12_288 * 8)
    assert t['A16']['ram_cache'][80]['C'] == 144 and t['A12']['ram_cache'][80]['C'] == 128
    assert t['A12']['io_p95']['decision'] == 1.6e6
    d = v['diagnostics']['all']
    assert d['h'] == pytest.approx((1.0 - 0.9) / 1.0) and d['b'] is None and 'A19' in d['b_note']
    for s in ('p95', 'R = 80', 'exclusive', 'inclusive', 'E2S', 'not gated', 'not a latency claim'):
        assert s in out, s


# --- review fixes: the held-out dispatch, the arms #121 requires, the half recorded, two surviving mutants ---------------------

def test_the_summary_records_its_census_rows_half(tiny):
    model, tokens, _ = tiny
    for half in ('dev', 'heldout'):
        s, _ = ablation.run_question(model, tokens, _row(240, 264, half=half), w_recent=1024, card='cpu', commit='abc',
                                     build='tiny', small=RUN_SMALL, names=('E2',))
        assert schema.validate_ablation(s)['half'] == half
    with pytest.raises(ValueError, match='half'):
        schema.validate_ablation({**s, 'half': 'test'})


@pytest.mark.parametrize('drop', ARMS_121)
def test_a_held_out_row_without_an_arm_121_requires_is_refused_never_read_by_another_verdict(drop):
    rows = [_summ(r['id'], {a: k for a, k in r['kl_mean'].items() if a != drop}, r['window_end']) for r in _rows121()]
    with pytest.raises(ValueError, match=drop):
        _v(rows)


def test_held_out_rows_get_the_121_readout_whatever_else_ran():
    rows = [_summ(r['id'], {**r['kl_mean'], 'A15': 1.0, 'A19': 0.9}, r['window_end']) for r in _rows121()]
    _, _, rep = _v(rows)                                                  # #113's arms beside #121's: still #121's reading
    assert 'verdict_121' in rep and 'verdict_113' not in rep and 'verdict_108' not in rep and 'verdict' not in rep


def test_h1_fails_on_13_wins_with_more_losses_than_wins():
    rows = _rows121(dict(A12=_wins(13, 1.0, 3.0)), n_dec=15, n_ctx=15)
    h1 = _v(rows)[0]['h1']
    assert (h1['n'], h1['wins'], h1['losses']) == (30, 13, 17) and not h1['met']


def test_s1_fails_when_its_count_passes_but_its_p_does_not():
    rows = _rows121(dict(A16=_wins(16, 0.8, 1.2)), n_dec=15, n_ctx=15)      # 16 wins, 14 losses of 30: p 0.43
    s1 = _v(rows)[0]['s1']
    assert (s1['wins'], s1['losses']) == (16, 14) and s1['p'] >= 0.05 and not s1['sign_met'] and not s1['met']
