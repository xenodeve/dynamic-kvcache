"""#121: the held-out run of DKV's design (A12 on the NVMe tier at C = 48). E2S (dense q8_0 with the sink and the tail bf16,
as E3S is to E3), a ring C per arm (A16 at 64), the held-out guard on the ablation, and the readout verdict_121.

The arms run on the CPU tiny model at small P / sink / W_recent (test_ablation's SMALL); memory at the plan's values."""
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
