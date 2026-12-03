"""The arms of plan E on the tiny Qwen3.5: prefill once, then single-token teacher-forced decode per arm.

Small P / sink / W_recent so a 300-token tiny trace has eligible pages; the code is the same at the plan's values."""
import pytest
import torch

from phase1a import arms
from phase1a.quant import qdq
from phase1a.tiny import tiny_model

SMALL = dict(P=16, sink=16, w_recent=32)
T0, STEPS = 240, 24


@pytest.fixture(scope='module')
def run():
    torch.manual_seed(0)
    model = tiny_model(seed=5)
    tokens = torch.randint(0, 512, (T0 + STEPS,), generator=torch.Generator().manual_seed(3))
    return model, tokens


def _logits(model, tokens, arm, **kw):
    return arms.replay(model, tokens, T0, STEPS, arm, **{**SMALL, **kw}).logits


def test_a_teacher_forced_decode_step_equals_the_dense_prefill_position(run):
    model, tokens = run
    with torch.no_grad():
        full = model(tokens[None]).logits[0, T0:T0 + STEPS]
    got = _logits(model, tokens, arms.ARMS['E1'])
    assert torch.allclose(got, full.float(), atol=2e-4)


@pytest.mark.parametrize('name', ['E4', 'E5'])
def test_a_sparse_arm_with_every_page_selected_equals_dense(run, name):
    model, tokens = run
    dense = _logits(model, tokens, arms.ARMS['E1'])
    got = _logits(model, tokens, arms.ARMS[name], M=10_000)
    assert torch.allclose(got, dense, atol=2e-4)


@pytest.mark.parametrize('name', ['E4', 'E5', 'E7'])
def test_a_sparse_arm_at_small_m_moves_the_logits_but_stays_close(run, name):
    model, tokens = run
    dense = _logits(model, tokens, arms.ARMS['E1'])
    got = _logits(model, tokens, arms.ARMS[name], M=2)
    d = (got - dense).abs().max()
    assert 0 < d < 5


def test_a_quantised_dense_arm_attends_over_the_quantised_kv(run):
    model, tokens = run
    r = arms.replay(model, tokens, T0, STEPS, arms.ARMS['E2'], keep_kv=True, **SMALL)
    for k, v in r.kv.values():                  # the fp32 KV the arm attended over at the last step
        assert torch.equal(k, qdq(k, 'q8_0')) and torch.equal(v, qdq(v, 'q8_0'))
    dense = _logits(model, tokens, arms.ARMS['E1'])
    e3 = _logits(model, tokens, arms.ARMS['E3'])
    e2_err, e3_err = (r.logits - dense).abs().mean(), (e3 - dense).abs().mean()
    assert 0 < e2_err < e3_err


def test_selections_are_logged_per_step_and_layer(run):
    model, tokens = run
    r = arms.replay(model, tokens, T0, STEPS, arms.ARMS['E6'], M=3, **SMALL)
    assert set(r.selected) == {3, 7}
    assert all(len(s) == STEPS and all(len(x) == 3 for x in s) for s in r.selected.values())
    assert set(r.misses) == {3, 7} and all(len(m) == STEPS for m in r.misses.values())
    assert all(0 <= x <= 3 for m in r.misses.values() for x in m[1:])


def test_decode_unregisters_its_attention_and_keeps_no_kv_by_default(run):
    from transformers import AttentionInterface
    model, tokens = run
    before = set(AttentionInterface._global_mapping)
    r = arms.replay(model, tokens, T0, STEPS, arms.ARMS['E6'], **SMALL)
    assert set(AttentionInterface._global_mapping) == before
    assert r.kv == {}


def test_a_chunked_prefill_through_the_sdpa_path_is_refused():
    q = torch.zeros(1, 4, 3, 8)
    kv = torch.zeros(1, 2, 5, 8)
    with pytest.raises(ValueError):
        arms._sdpa(q, kv, kv, 1.0)
