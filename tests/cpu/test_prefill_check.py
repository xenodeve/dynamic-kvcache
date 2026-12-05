"""#108 PR 2: the chunked replay prefill checked against the one-shot one before ablation-long (ablation.prefill_check).

The model is a deep bf16 tiny Qwen3.5 with Qwen3.5-4B's layer layout and its real state decay. It has 32 layers, with full
attention at 3, 7, ..., 31, and 16 key / 32 value heads per Gated DeltaNet layer. Each linear layer carries the real A_log
and dt_bias from tests/cpu/fixtures/qwen35_4b_decay.json (the fixture records its provenance). The tiny init's A ~ U(0, 16)
forgets its state within about one token, which hides a state-carry fault by construction.

The gate's noise and the broken prefills were measured on this model (the comment on ablation.PREFILL_CHECK_TOL). The
tolerances come from CPU noise, which is only a lower bound on GPU noise. A GPU failure fails closed: it costs one smoke
session, and prefill_check.json holds the numbers to diagnose it.

The tests run seed 0 at (300, 64) and (500, 96), two of the 12 measured cases. (500, 96) has the largest noise at the
gated layers. (2,100, 512) is left out for runtime."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from phase1a import ablation, arms, replay
from phase1a.constants import STOP_EXIT
from phase1a.replay_attn import capture_pre_rope_keys, reference_attention, register_attention, unregister_attention
from phase1a.tiny import tiny_model

DEEP = dict(num_hidden_layers=32, layer_types=(['linear_attention'] * 3 + ['full_attention']) * 8)
DECAY = json.loads((Path(__file__).parent / 'fixtures' / 'qwen35_4b_decay.json').read_text(encoding='utf-8'))
N, CHUNK = 300, 64                       # 4 full chunks and a ragged 44: one of the measured cases
CASES = ((300, 64), (500, 96))
FULL, LINEAR = list(range(3, 32, 4)), [i for i in range(32) if i % 4 != 3]


def real_decay_model(seed=0):
    """The deep tiny model with Qwen3.5-4B's head counts per linear layer and each layer's real A_log and dt_bias."""
    model = tiny_model(seed=seed, attn='sdpa', dtype=torch.bfloat16, linear_num_key_heads=16, linear_num_value_heads=32,
                       **DEEP)
    for i, layer in enumerate(model.model.layers):
        if hasattr(layer, 'linear_attn'):
            with torch.no_grad():
                for name in ('A_log', 'dt_bias'):
                    getattr(layer.linear_attn, name).copy_(torch.tensor(DECAY['layers'][str(i)][name]))
    return model


@pytest.fixture(scope='module')
def deep():
    return real_decay_model(0), torch.randint(0, 512, (500 + 8,), generator=torch.Generator().manual_seed(100))


@pytest.fixture
def chunk(monkeypatch):
    monkeypatch.setattr(arms, 'PREFILL_CHUNK', CHUNK)


def test_the_fixture_holds_every_linear_layers_real_decay_and_its_provenance():
    p = DECAY['provenance']
    assert p['repo'] == 'Qwen/Qwen3.5-4B' and p['revision'] == '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
    assert sorted(map(int, DECAY['layers'])) == LINEAR
    assert all(len(d['A_log']) == len(d['dt_bias']) == 32 for d in DECAY['layers'].values())
    assert len(p['tensors']) == 2 * len(LINEAR) and all({'file', 'dtype', 'shape'} <= set(t) for t in p['tensors'].values())


def _no_carry(model, tokens, t0):
    """M1: past_key_values=None at every chunk; k_pre and v assembled per chunk (the one-shot's shapes); the last chunk's
    cache kept, so its DeltaNet states are compared."""
    name = register_attention(lambda m, q, k, v, mask, scaling=None, **kw: (arms._sdpa_chunk(q, k, v, scaling).transpose(1, 2),
                                                                            None))
    old = model.config._attn_implementation
    model.config._attn_implementation = name
    k_pre, vv, logits, cache = {}, {}, None, None
    try:
        with torch.no_grad():
            for s in range(0, t0, arms.PREFILL_CHUNK):
                with capture_pre_rope_keys(model) as pre:
                    out = model(tokens[None, s:min(s + arms.PREFILL_CHUNK, t0)], use_cache=True, logits_to_keep=1)
                logits, cache = out.logits[0, -1].float(), out.past_key_values
                for ly, kp in pre.items():
                    k_pre.setdefault(ly, []).append(kp[0].float())
                    vv.setdefault(ly, []).append(cache.layers[ly].values[0].float())
    finally:
        model.config._attn_implementation = old
        unregister_attention(name)
    return arms.Prefill(cache, {ly: torch.cat(x, 1) for ly, x in k_pre.items()}, {ly: torch.cat(x, 1) for ly, x in vv.items()},
                        t0, logits)


def _top_left(query, key, value, scaling):
    """M2: SDPA's top-left is_causal on a chunk over a cache, in place of the bottom-right mask."""
    rep = query.shape[1] // key.shape[1]
    return F.scaled_dot_product_attention(query, key.repeat_interleave(rep, 1), value.repeat_interleave(rep, 1),
                                          is_causal=True, scale=scaling)


def _states_dropped(*names):
    """The Gated DeltaNet states `names` zeroed before each chunk, the rest (and the full-attention KV) carried. M3: conv and
    recurrent; M4: conv only; M5: recurrent only (fla's chunk_gated_delta_rule ignoring initial_state)."""
    def chunked(model, tokens, t0):
        real = model.forward

        def forward(*a, past_key_values=None, **kw):
            for ly in (past_key_values.layers if past_key_values is not None else []):
                for n in names:
                    for x in (getattr(ly, n, None) or {}).values():
                        if torch.is_tensor(x):
                            x.zero_()
            return real(*a, past_key_values=past_key_values, **kw)
        model.forward = forward
        try:
            return REAL_CHUNKED(model, tokens, t0)
        finally:
            del model.forward
    return chunked


REAL_CHUNKED = arms._prefill_chunked
DROPPED = {'M3': ('conv_states', 'recurrent_states'), 'M4': ('conv_states',), 'M5': ('recurrent_states',)}


@pytest.mark.parametrize('n, size', CASES)
def test_the_real_chunked_prefill_passes_on_the_real_decay_model(deep, tmp_path, capsys, monkeypatch, n, size):
    model, tokens = deep
    monkeypatch.setattr(arms, 'PREFILL_CHUNK', size)
    res = ablation.prefill_check(model, tokens, n, tmp_path)
    assert res['passed'] is True and res['gated_full_layers'] == [3] and res['gated_state_layers'] == [0]
    assert all(res[f]['3']['rel'] <= ablation.PREFILL_CHECK_TOL for f in ('k_pre', 'v'))
    assert res['recurrent']['0']['rel'] <= ablation.PREFILL_CHECK_STATE_TOL
    out = capsys.readouterr().out
    assert 'prefill check' in out and 'logits' in out and 'recurrent rel per linear layer' in out and 'passed' in out


@pytest.mark.parametrize('n, size', CASES)
@pytest.mark.parametrize('mutant', ['M1', 'M3', 'M4', 'M5'])
def test_each_broken_state_carry_stops_the_smoke(deep, tmp_path, monkeypatch, mutant, n, size):
    model, tokens = deep
    monkeypatch.setattr(arms, 'PREFILL_CHUNK', size)
    monkeypatch.setattr(arms, '_prefill_chunked', _no_carry if mutant == 'M1' else _states_dropped(*DROPPED[mutant]))
    with pytest.raises(replay.Stop, match='prefill check'):
        ablation.prefill_check(model, tokens, n, tmp_path)
    res = json.loads((tmp_path / ablation.PREFILL_CHECK_JSON).read_text())      # written before the stop, for the pack
    assert res['passed'] is False and res['failed']


@pytest.mark.parametrize('n, size', CASES)
def test_a_top_left_chunk_mask_is_out_of_the_gpu_gates_scope_and_caught_by_the_cpu_mask_test(deep, tmp_path, monkeypatch, n,
                                                                                            size):
    # M2 breaks our own _sdpa_chunk (torch SDPA, an explicit boolean mask), not a GPU kernel: the CPU test
    # test_arms.test_the_chunk_attention_is_bottom_right_causal_against_the_reference covers its semantics exactly. It is
    # 0 at the gated layers by construction (no attention before layer 3; layer 0's state), so the GPU gate passes it.
    g = torch.Generator().manual_seed(0)
    q, k, v = torch.randn(1, 4, 5, 8, generator=g), torch.randn(1, 2, 13, 8, generator=g), torch.randn(1, 2, 13, 8, generator=g)
    want, _ = reference_attention(None, q, k, v, None, scaling=0.3)
    torch.testing.assert_close(arms._sdpa_chunk(q, k, v, 0.3).transpose(1, 2), want, atol=1e-6, rtol=0)
    assert not torch.allclose(_top_left(q, k, v, 0.3).transpose(1, 2), want, atol=1e-3)           # the CPU test catches M2
    model, tokens = deep
    monkeypatch.setattr(arms, 'PREFILL_CHUNK', size)
    monkeypatch.setattr(arms, '_sdpa_chunk', _top_left)
    res = ablation.prefill_check(model, tokens, n, tmp_path)
    assert res['passed'] is True and res['k_pre']['7']['rel'] > ablation.PREFILL_CHECK_TOL      # printed, not gated


def test_the_check_writes_its_json_naming_both_gates_and_every_layer(deep, chunk, tmp_path):
    model, tokens = deep
    ablation.prefill_check(model, tokens, N, tmp_path / 'o')
    res = json.loads((tmp_path / 'o' / ablation.PREFILL_CHECK_JSON).read_text())
    assert (res['gated_full_layers'], res['tol'], res['gated_state_layers'], res['state_tol']) == (
        [3], ablation.PREFILL_CHECK_TOL, [0], ablation.PREFILL_CHECK_STATE_TOL)
    assert res['n'] == N and res['chunk'] == CHUNK
    assert set(res['k_pre']) == set(res['v']) == {str(i) for i in FULL}                     # every full layer, printed
    assert set(res['recurrent']) == set(res['conv']) == {str(i) for i in LINEAR}             # every linear layer, printed
    assert {'abs', 'ref', 'rel'} <= set(res['k_pre']['3']) and {'abs', 'ref', 'rel'} <= set(res['recurrent']['0'])
    assert {'abs', 'ref', 'rel'} <= set(res['logits'])
    with pytest.raises(ValueError, match='no ablation summaries'):
        ablation.write_report(tmp_path / 'o', tmp_path / 'r')                # the check's json is not a summary


def test_the_gated_layers_are_the_first_full_and_the_first_linear_layer_of_the_config(chunk, tmp_path):
    types = ['full_attention', 'linear_attention', 'linear_attention', 'full_attention', 'linear_attention',
             'linear_attention', 'full_attention', 'linear_attention']
    model = tiny_model(seed=1, attn='sdpa', dtype=torch.bfloat16, layer_types=types)
    tokens = torch.randint(0, 512, (N,), generator=torch.Generator().manual_seed(1))
    res = ablation.prefill_check(model, tokens, 200, tmp_path)
    assert res['gated_full_layers'] == [0] and res['gated_state_layers'] == [1]
    assert set(res['k_pre']) == {'0', '3', '6'} and set(res['recurrent']) == {'1', '2', '4', '5', '7'}


@pytest.mark.parametrize('n', [arms.PREFILL_CHUNK_ABOVE + 1, CHUNK, 0])
def test_a_check_length_outside_two_chunks_to_the_one_shot_threshold_is_refused(deep, chunk, tmp_path, n):
    model, tokens = deep
    with pytest.raises(ValueError, match='prefill check'):
        ablation.prefill_check(model, tokens, n, tmp_path)


def test_the_cli_refuses_a_check_above_the_one_shot_threshold():
    argv = ['--model', 'm', '--census', 'c.json', '--out', 'o', '--card', 'A100', '--commit', 'abc', '--census-ids']
    assert ablation.parse_args(argv + ['--prefill-check', '16000']).prefill_check == 16_000
    assert ablation.parse_args(argv).prefill_check is None
    with pytest.raises(SystemExit):
        ablation.parse_args(argv + ['--prefill-check', str(arms.PREFILL_CHUNK_ABOVE + 1)])


def test_the_cli_checks_the_first_rows_tokens_before_the_replay_and_a_failure_exits_stop(tmp_path, monkeypatch):
    np.save(tmp_path / 'tok.npy', np.arange(20_000, dtype=np.int32))
    row = dict(id='7', pool='longbench2', stratum='gate', window_start=19_000, window_end=19_512, tok=str(tmp_path / 'tok.npy'))
    (tmp_path / 'c.json').write_text(json.dumps(dict(w_recent=1024, decision='long', gate_ids=['7'], rows=[])))
    calls, fail = [], []
    monkeypatch.setattr(ablation, 'load_model', lambda path, device: 'model')
    monkeypatch.setattr(ablation, 'run', lambda *a, **kw: calls.append('run'))
    monkeypatch.setattr(ablation.schema, 'validate_census', lambda c: c)
    monkeypatch.setattr(ablation, 'select_rows', lambda cen, ids, longest=False: [row])

    def check(model, tokens, n, out):
        calls.append(('check', model, int(tokens.shape[0]), n, str(out)))
        if fail:
            raise replay.Stop('prefill check: forced')
    monkeypatch.setattr(ablation, 'prefill_check', check)
    argv = ['--model', 'm', '--census', str(tmp_path / 'c.json'), '--out', str(tmp_path / 'o'), '--card', 'cpu', '--commit',
            'abc', '--census-ids', '--longest', '--device', 'cpu', '--prefill-check', '16000']
    want = ('check', 'model', 20_000, 16_000, str(tmp_path / 'o'))
    assert ablation.main(argv) == 0 and calls == [want, 'run']
    calls.clear()
    fail.append(1)
    with pytest.raises(SystemExit) as e:
        ablation.main(argv)
    assert e.value.code == STOP_EXIT and calls == [want]                                  # no replay after a failed check
    calls.clear()
    assert ablation.main(argv[:-2]) == 0 and calls == ['run']                             # off by default
