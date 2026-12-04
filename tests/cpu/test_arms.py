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


# --- #108: the chunked prefill above PREFILL_CHUNK_ABOVE ----------------------------------------------------------------------

CHUNK_TOL = 1e-4        # fp32 tiny model: the spike measured <= 1.3e-5 on K, V, k_pre and the last logits (3-4 chunks)


def test_the_threshold_sits_above_every_existing_row_and_below_every_long_row():
    assert 45_359 < arms.PREFILL_CHUNK_ABOVE < 72_000 - 512          # the largest replay t0 so far; the smallest long t0
    assert arms.PREFILL_CHUNK_ABOVE == 49_152 and arms.PREFILL_CHUNK == 2_048


def test_below_the_threshold_the_prefill_is_one_forward_of_t0_tokens_and_never_chunked(run, monkeypatch):
    model, tokens = run
    calls = []
    h = model.register_forward_pre_hook(lambda m, a, kw: calls.append(int(kw['input_ids'].shape[-1] if 'input_ids' in kw
                                                                          else a[0].shape[-1])), with_kwargs=True)

    def boom(*a, **kw):
        raise AssertionError('the chunked path was entered')

    monkeypatch.setattr(arms, '_prefill_chunked', boom)
    try:
        arms.prefill(model, tokens, T0)
    finally:
        h.remove()
    assert calls == [T0]


def test_the_chunk_attention_is_bottom_right_causal_against_the_reference():
    from phase1a.replay_attn import reference_attention
    g = torch.Generator().manual_seed(0)
    q, k, v = torch.randn(1, 4, 5, 8, generator=g), torch.randn(1, 2, 13, 8, generator=g), torch.randn(1, 2, 13, 8, generator=g)
    got = arms._sdpa_chunk(q, k, v, 0.3).transpose(1, 2)
    want, _ = reference_attention(None, q, k, v, None, scaling=0.3)
    torch.testing.assert_close(got, want, atol=1e-6, rtol=0)
    with pytest.raises(ValueError):
        arms._sdpa(q, k, v, 0.3)                                       # the whole-sequence path still refuses a chunk


def _layer_tensors(cache):
    """Every tensor a cache layer holds: a DynamicLayer's keys / values, a LinearAttentionLayer's conv_states and
    recurrent_states (dicts of tensors)."""
    out = []
    for i, ly in enumerate(cache.layers):
        for n, x in vars(ly).items():
            for k, y in (x.items() if isinstance(x, dict) else [(None, x)]):
                if torch.is_tensor(y) and y.dim():
                    out.append((i, (n, k), y))
    return out


@pytest.mark.parametrize('chunk', [64, 100])
def test_above_the_threshold_the_chunked_prefill_matches_the_one_shot_within_fp32_tolerance(run, monkeypatch, chunk):
    model, tokens = run
    one = arms.prefill(model, tokens, T0)
    with torch.no_grad():
        want_logits = model(tokens[None, :T0], logits_to_keep=1).logits[0, -1].float()
    monkeypatch.setattr(arms, 'PREFILL_CHUNK_ABOVE', T0 - 1)
    monkeypatch.setattr(arms, 'PREFILL_CHUNK', chunk)
    seen = []
    real = arms._prefill_chunked
    monkeypatch.setattr(arms, '_prefill_chunked', lambda *a, **kw: seen.append(1) or real(*a, **kw))
    got = arms.prefill(model, tokens, T0)
    assert seen and got.t0 == T0
    for ly in one.k_pre:
        torch.testing.assert_close(got.k_pre[ly], one.k_pre[ly], atol=CHUNK_TOL, rtol=0)
        torch.testing.assert_close(got.v[ly], one.v[ly], atol=CHUNK_TOL, rtol=0)
    a, b = _layer_tensors(one.cache), _layer_tensors(got.cache)
    assert [(i, n, x.shape) for i, n, x in a] == [(i, n, x.shape) for i, n, x in b]
    linear = [i for i, _, _ in a if i not in one.k_pre]
    assert linear                                                       # the DeltaNet conv and recurrent states compared
    for (_, _, x), (_, _, y) in zip(a, b, strict=True):
        torch.testing.assert_close(y.float(), x.float(), atol=CHUNK_TOL, rtol=0)
    torch.testing.assert_close(got.logits, want_logits, atol=CHUNK_TOL, rtol=0)


def test_a_decode_after_the_chunked_prefill_matches_the_one_shot(run, monkeypatch):
    model, tokens = run
    want = _logits(model, tokens, arms.ARMS['E1'])
    monkeypatch.setattr(arms, 'PREFILL_CHUNK_ABOVE', T0 - 1)
    monkeypatch.setattr(arms, 'PREFILL_CHUNK', 64)
    torch.testing.assert_close(_logits(model, tokens, arms.ARMS['E1']), want, atol=CHUNK_TOL, rtol=0)


def test_the_one_shot_prefill_keeps_the_last_logits_of_a_plain_forward(run):
    # #108 PR 2: prefill_check compares the one-shot logits with the chunked ones; the one-shot path no longer returns None
    model, tokens = run
    got = arms.prefill(model, tokens, T0)
    with torch.no_grad():
        want = model(tokens[None, :T0]).logits[0, -1].float()
    assert got.logits is not None and got.logits.dtype == torch.float32 and got.logits.shape == want.shape
    torch.testing.assert_close(got.logits, want, atol=CHUNK_TOL, rtol=0)
