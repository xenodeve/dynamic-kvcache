"""#108 PR 2: the chunked replay prefill checked against the one-shot one before ablation-long (ablation.prefill_check).

A deep bf16 tiny Qwen3.5 with Qwen3.5-4B's layer layout (32 layers, full attention at 3, 7, ..., 31): the gated layers'
rounding noise and the three broken prefills are measured on it (PREFILL_CHECK_TOL's comment)."""
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from phase1a import ablation, arms, replay
from phase1a.constants import STOP_EXIT
from phase1a.replay_attn import capture_pre_rope_keys, register_attention, unregister_attention
from phase1a.tiny import tiny_model

DEEP = dict(num_hidden_layers=32, layer_types=(['linear_attention'] * 3 + ['full_attention']) * 8)
N, CHUNK = 300, 64                       # 4 full chunks and a ragged 44: one of the measured cases


@pytest.fixture(scope='module')
def deep():
    model = tiny_model(seed=0, attn='sdpa', dtype=torch.bfloat16, **DEEP)
    return model, torch.randint(0, 512, (N + 8,), generator=torch.Generator().manual_seed(100))


@pytest.fixture
def chunk(monkeypatch):
    monkeypatch.setattr(arms, 'PREFILL_CHUNK', CHUNK)


def _no_carry(model, tokens, t0):
    """M1: past_key_values=None at every chunk; k_pre and v assembled per chunk, so the shapes match the one-shot's."""
    name = register_attention(lambda m, q, k, v, mask, scaling=None, **kw: (arms._sdpa_chunk(q, k, v, scaling).transpose(1, 2),
                                                                            None))
    old = model.config._attn_implementation
    model.config._attn_implementation = name
    k_pre, vv, logits = {}, {}, None
    try:
        with torch.no_grad():
            for s in range(0, t0, arms.PREFILL_CHUNK):
                with capture_pre_rope_keys(model) as pre:
                    out = model(tokens[None, s:min(s + arms.PREFILL_CHUNK, t0)], use_cache=True, logits_to_keep=1)
                logits = out.logits[0, -1].float()
                for ly, kp in pre.items():
                    k_pre.setdefault(ly, []).append(kp[0].float())
                    vv.setdefault(ly, []).append(out.past_key_values.layers[ly].values[0].float())
    finally:
        model.config._attn_implementation = old
        unregister_attention(name)
    return arms.Prefill(None, {ly: torch.cat(x, 1) for ly, x in k_pre.items()}, {ly: torch.cat(x, 1) for ly, x in vv.items()},
                        t0, logits)


def _top_left(query, key, value, scaling):
    """M2: SDPA's top-left is_causal on a chunk over a cache, in place of the bottom-right mask."""
    rep = query.shape[1] // key.shape[1]
    return F.scaled_dot_product_attention(query, key.repeat_interleave(rep, 1), value.repeat_interleave(rep, 1),
                                          is_causal=True, scale=scaling)


def _states_dropped(model, tokens, t0):
    """M3: the Gated DeltaNet conv and recurrent states zeroed before each chunk; the full-attention KV carried."""
    real = model.forward

    def forward(*a, past_key_values=None, **kw):
        for ly in (past_key_values.layers if past_key_values is not None else []):
            for n in ('conv_states', 'recurrent_states'):
                for x in (getattr(ly, n, None) or {}).values():
                    if torch.is_tensor(x):
                        x.zero_()
        return real(*a, past_key_values=past_key_values, **kw)
    model.forward = forward
    try:
        return REAL_CHUNKED(model, tokens, t0)
    finally:
        del model.forward


REAL_CHUNKED = arms._prefill_chunked


def test_the_real_chunked_prefill_passes_on_the_deep_bf16_model(deep, chunk, tmp_path, capsys):
    model, tokens = deep
    res = ablation.prefill_check(model, tokens, N, tmp_path)
    assert res['passed'] is True and res['gated_layers'] == [3, 7] and res['tol'] == ablation.PREFILL_CHECK_TOL
    assert all(res[f][str(ly)]['rel'] <= ablation.PREFILL_CHECK_TOL for f in ('k_pre', 'v') for ly in (3, 7))
    out = capsys.readouterr().out
    assert 'prefill check' in out and 'logits' in out and 'passed' in out


@pytest.mark.parametrize('mutant', ['M1', 'M2', 'M3'])
def test_each_broken_chunked_prefill_stops_the_smoke(deep, chunk, tmp_path, monkeypatch, mutant):
    model, tokens = deep
    if mutant == 'M1':
        monkeypatch.setattr(arms, '_prefill_chunked', _no_carry)
    elif mutant == 'M2':
        monkeypatch.setattr(arms, '_sdpa_chunk', _top_left)
    else:
        monkeypatch.setattr(arms, '_prefill_chunked', _states_dropped)
    with pytest.raises(replay.Stop, match='prefill check'):
        ablation.prefill_check(model, tokens, N, tmp_path)
    res = json.loads((tmp_path / ablation.PREFILL_CHECK_JSON).read_text())      # written before the stop, for the pack
    assert res['passed'] is False and res['failed']


def test_the_check_writes_its_json_naming_the_gated_layers(deep, chunk, tmp_path):
    model, tokens = deep
    ablation.prefill_check(model, tokens, N, tmp_path / 'o')
    res = json.loads((tmp_path / 'o' / ablation.PREFILL_CHECK_JSON).read_text())
    assert res['gated_layers'] == [3, 7] and res['n'] == N and res['chunk'] == CHUNK and res['tol'] == ablation.PREFILL_CHECK_TOL
    assert set(res['k_pre']) == set(res['v']) == {str(i) for i in range(3, 32, 4)}         # every full layer, printed
    assert {'abs', 'ref', 'rel'} <= set(res['k_pre']['3']) and {'abs', 'ref', 'rel'} <= set(res['logits'])
    with pytest.raises(ValueError, match='no ablation summaries'):
        ablation.write_report(tmp_path / 'o', tmp_path / 'r')                # the check's json is not a summary


def test_the_gated_layers_are_the_first_two_full_attention_layers_of_the_config(chunk, tmp_path):
    types = ['linear_attention', 'full_attention', 'linear_attention', 'linear_attention', 'full_attention',
             'linear_attention', 'full_attention', 'linear_attention']
    model = tiny_model(seed=1, attn='sdpa', dtype=torch.bfloat16, layer_types=types)
    tokens = torch.randint(0, 512, (N,), generator=torch.Generator().manual_seed(1))
    res = ablation.prefill_check(model, tokens, 200, tmp_path)
    assert res['gated_layers'] == [1, 4] and set(res['k_pre']) == {'1', '4', '6'}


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
    (tmp_path / 'c.json').write_text(json.dumps(dict(w_recent=1024, decision='long', gate_ids=['7'])))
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
