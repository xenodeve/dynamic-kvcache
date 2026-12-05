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
