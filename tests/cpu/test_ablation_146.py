"""#146: the length diagnostics. For the A16 family (A16, A16L, A16R, A16LR, SFA16), behind --log-146: per step and layer the
shadow share wsh (the arm's own final-pass mass on shadow-served eligible tokens, mean over query heads), the coverage cov
(the selection mass the selected units cover, mean over KV heads) and the Jensen bias b of the shadow keys (mass-weighted
over the shadow tokens, mean over query heads). And --truncate N: the first `sink` tokens and the last N - sink up to the
window end, so the window and its question are unchanged. Both off: every output as before.

The tiny model at small P / sink / W_recent: 2 KV heads of 4 query heads, 16-token units."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from phase1a import ablation, arms, kvarn, pages, rope, schema
from phase1a.quant import hadamard, kivi_k_steps
from phase1a.tiny import tiny_model

T0, STEPS = 240, 24
SMALL = dict(P=16, sink=16, w_recent=32)
RUN_SMALL = dict(P=16, sink=16, w_recent=32, M=3, steps=24)   # A16's budget 12 units, 6 a KV head
DIAG = ('A16', 'A16L', 'A16R', 'A16LR', 'SFA16')
RC = dict(A16=3, A16L=3, A16R=3, A16LR=3, SFA16=3)
LAYER = 3                                                      # a full-attention layer of the tiny model
# the summary keys of a pre-#146 run of E2 and A16 (no `half`-less row, no late arm): written here, not read from the code
KEYS_OFF = {'pool', 'id', 'half', 'window_start', 'window_end', 'kl_mean', 'kl_p99', 'a3_M', 'a3_share', 'harness_commit',
            'card', 'build', 'vram_frac', 'vram_frac_128k', 'vram_frac_cache', 'vram_frac_cache_128k', 'ram_frac', 'mem_total',
            'ssd_frac', 'mem_total_nvme', 'vram_frac_ring', 'ring_c', 'flip_rate', 'kl_top1024', 'invariants',
            'a16_misses_mean', 'a16_misses_med', 'a16_misses_p90'}


@pytest.fixture(scope='module')
def tiny():
    model = tiny_model(seed=5)
    tokens = torch.randint(0, 512, (T0 + STEPS,), generator=torch.Generator().manual_seed(3))
    return model, tokens


def _row(ws=T0, we=T0 + STEPS, qid='7'):
    return dict(pool='longbench2', id=qid, half='dev', rank=0, stratum='gate', window_start=ws, window_end=we,
                l_bin='<16K', ngram8_ratio=0.9, exercised_1024=True, exercised_512=True, tok='x.npy')


def _run(tiny, names, **kw):
    model, tokens = tiny
    return ablation.run_question(model, tokens, _row(), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                 small=RUN_SMALL, names=ablation._arms(','.join(names)),
                                 ring_c={n: c for n, c in RC.items() if n in names}, **kw)


@pytest.fixture(autouse=True)
def turn(tiny, monkeypatch):
    """The tiny row's assistant turn: the token at 230 stands for <|im_start|> (its last one before the window)."""
    monkeypatch.setattr(ablation, 'TURN_ID', int(tiny[1][230]))


@pytest.fixture(scope='module')
def logged(tiny):
    return _run(tiny, ('E2',) + DIAG, log_146=True)


# --- the Jensen bias -----------------------------------------------------------------------------------------------------

def test_the_jensen_bias_is_log_sinh_over_x_summed_over_channels_and_zero_with_no_rounding():
    a = torch.tensor([[[2.0, 0.0, -1.0]]])                    # [n_kv 1, grp 1, D 3]: the scaled query
    step = torch.tensor([[[1.0, 5.0, 0.0], [0.0, 0.0, 0.0]]])  # [n_kv 1, N 2, D 3]: two keys' steps
    exact = ablation.jensen_bias(a, step, exact=True)
    assert exact.shape == (1, 1, 2)
    assert exact[0, 0, 0].item() == pytest.approx(math.log(math.sinh(1.0)), rel=1e-6)   # x = 2·1/2; the 0 channels add 0
    assert exact[0, 0, 1].item() == 0.0
    second = ablation.jensen_bias(a, step, exact=False)
    assert second[0, 0, 0].item() == pytest.approx(4 * 1 / 24, rel=1e-6) and second[0, 0, 1].item() == 0.0
    small = ablation.jensen_bias(a, step * 1e-3, exact=True)
    assert small[0, 0, 0].item() == pytest.approx(4e-6 / 24, rel=1e-3)                # second order for small x
    assert (exact <= second + 1e-7).all()                     # log(sinh x / x) <= x^2 / 6


def test_kvarn_steps_bound_the_base_error_in_the_rotated_domain():
    x = torch.randn(2, 200, 32, generator=torch.Generator().manual_seed(1))
    base, ref = kvarn.decode_span(x, 3, 'k', start=16, group=64)
    b2, r2, step = kvarn.decode_span(x, 3, 'k', start=16, group=64, steps=True)
    assert torch.equal(base, b2) and torch.equal(ref, r2) and step.shape == x.shape
    assert (step[:, :16] == 0).all() and (step[:, 16:] > 0).all()
    h = hadamard(32)
    err = (x @ h - base @ h).abs()[:, 16:]
    assert (err <= step[:, 16:] / 2 * 1.01 + 1e-4).all()


# --- the per-step logs ---------------------------------------------------------------------------------------------------

def test_wsh_cov_and_bias_are_logged_per_step_and_layer_for_the_a16_family_and_lie_in_range(logged):
    _, arr = logged
    layers = arr['sel_A16'].shape[1]
    for a in DIAG:
        for k in ('wsh', 'cov', 'bias'):
            x = arr[f'{k}_{a}']
            assert x.shape == (STEPS, layers) and x.dtype == np.float16, (a, k)
            assert np.isfinite(x).all(), (a, k)
        wsh, cov, bias = (arr[f'{k}_{a}'].astype(np.float32) for k in ('wsh', 'cov', 'bias'))
        assert ((wsh > 0) & (wsh <= 1)).all() and ((cov > 0) & (cov <= 1 + 1e-3)).all(), a
        assert (bias > 0).all(), a                            # a 3-bit shadow rounds every eligible key
    assert not [k for k in arr if k.split('_')[0] in ('wsh', 'cov', 'bias') and k.endswith('_E2')]


def test_wsh_is_s1_averaged_over_query_heads(logged):
    _, arr = logged
    for a in ('A16', 'A16L', 'A16R', 'A16LR'):                 # a late unit's rows are shadow-served in both
        assert np.allclose(arr[f'wsh_{a}'].astype(np.float32), arr[f's1_{a}'].mean(-1), atol=2e-3), a
    assert (arr['wsh_A16L'][0] >= arr['wsh_A16'][0]).all()    # step 0: A16L refines nothing


def _attention(tiny, name, m):
    model, tokens = tiny
    pre = arms.prefill(model, tokens, T0)
    inv = rope.inv_freq(model.config)
    att = ablation.AblationAttention(ablation.ABL[name], pre, inv, t_end=T0 + 1, M=m, log_146=True, **SMALL)
    k, v = pre.cache.layers[LAYER].keys, pre.cache.layers[LAYER].values      # [1, n_kv, T0, D]
    n_kv, d = k.shape[1], k.shape[-1]
    g = torch.Generator().manual_seed(7)
    key = torch.cat([k, torch.randn(1, n_kv, 1, d, generator=g)], 2)
    value = torch.cat([v, torch.randn(1, n_kv, 1, d, generator=g)], 2)
    q = torch.randn(1, 4 * n_kv, 1, d, generator=g)
    return att, lambda: att(SimpleNamespace(layer_idx=LAYER), q, key, value, None, scaling=d ** -0.5), q, k


def test_with_every_eligible_unit_refined_wsh_is_0_cov_is_1_and_bias_is_0(tiny):
    att, call, _, _ = _attention(tiny, 'A16', 2 * 16)               # 16 units a KV head; T0 + 1 holds (241 - 32) // 16 - 1 = 12
    call()
    assert att.res.wsh[LAYER][0].item() == 0.0
    assert att.res.cov[LAYER][0].item() == pytest.approx(1.0, abs=1e-6)
    assert att.res.bias[LAYER][0].item() == 0.0              # no shadow mass: defined as 0


def test_the_bias_is_0_for_a_lossless_shadow_and_positive_for_k3v3(tiny):
    att, call, _, _ = _attention(tiny, 'A16', 4)
    call()
    assert att.res.wsh[LAYER][0].item() > 0 and att.res.bias[LAYER][0].item() > 0
    att, call, _, _ = _attention(tiny, 'A16', 4)
    att.kstep[LAYER] = torch.zeros_like(att.kstep[LAYER])  # a bf16 shadow: no rounding step on any key
    call()
    assert att.res.wsh[LAYER][0].item() > 0 and att.res.bias[LAYER][0].item() == 0.0


def _final_weights(monkeypatch):
    """Every arms._dense call's weights, in order: _units' last one is the final pass (wf [n_kv, grp, T])."""
    seen, dense = [], arms._dense

    def spy(q, k, v, scaling):
        out, w = dense(q, k, v, scaling)
        seen.append(w)
        return out, w
    monkeypatch.setattr(arms, '_dense', spy)
    return seen


def _hand_bias(att, q, wf, step_of, exact, rotate):
    """b by hand, in float64: a = scaling·q (post-RoPE, as the hook gets it), rotated by H for KVarN; per shadow token
    (eligible, not in its KV head's selected units) b = Σ_c log(sinh x / x) with x = |a_c|·Δ_c / 2 (exact) or Σ_c x² / 6
    (second order, a²Δ² / 24); weighted by the final mass over the shadow tokens, per query head, then the mean."""
    n_kv, grp, T = wf.shape
    d = q.shape[-1]
    keys = att.res.selected[LAYER][0].tolist()                   # unit·n_kv + head
    ids, _ = pages.layout(T, SMALL['w_recent'], SMALL['P'], SMALL['sink'])
    tok = pages.page_tokens(ids, SMALL['P']).flatten().tolist()
    a = q[0, :, 0].double().view(n_kv, grp, d) * d ** -0.5
    if rotate:
        a = a @ hadamard(d).double()
    heads = []
    for g in range(n_kv):
        units = {k // n_kv for k in keys if k % n_kv == g}
        shadow = [t for t in tok if t // 16 not in units]
        for r in range(grp):
            num = den = 0.0
            for t in shadow:
                x = (a[g, r].abs() * step_of(g, t) / 2).tolist()
                b = sum(math.log(math.sinh(v) / v) for v in x if v > 0) if exact else sum(v * v / 6 for v in x)
                w = float(wf[g, r, t])
                num, den = num + w * b, den + w
            heads.append(num / den)
    return sum(heads) / len(heads)


def test_the_k3v3_bias_is_the_exact_log_sinh_form_of_the_scaled_query_on_kivis_page_steps(tiny, monkeypatch):
    seen = _final_weights(monkeypatch)
    att, call, q, k = _attention(tiny, 'A16', 4)
    call()
    ks = kivi_k_steps(k[0].float(), 3, SMALL['P'])[1].double()      # k3v3: 3-bit K per (page, channel), the page grid
    want = _hand_bias(att, q, seen[-1].double(), lambda g, t: ks[g, t], exact=True, rotate=False)
    assert want > 0 and att.res.bias[LAYER][0].item() == pytest.approx(want, rel=1e-4)


def test_the_kvarn_bias_rotates_the_query_onto_kvarns_steps(tiny, monkeypatch):
    seen = _final_weights(monkeypatch)
    att, call, q, k = _attention(tiny, 'SFA16', 4)
    call()
    step = kvarn.decode_span(k[0].float(), 3, 'k', start=SMALL['sink'], steps=True)[2].double()
    want = _hand_bias(att, q, seen[-1].double(), lambda g, t: step[g, t], exact=False, rotate=True)
    unrotated = _hand_bias(att, q, seen[-1].double(), lambda g, t: step[g, t], exact=False, rotate=False)
    assert want > 0 and abs(unrotated / want - 1) > 0.01                      # the rotation is not vacuous here
    assert att.res.bias[LAYER][0].item() == pytest.approx(want, rel=1e-4)


def test_the_logs_are_refused_outside_the_unit_arms(tiny):
    model, tokens = tiny
    pre = arms.prefill(model, tokens, T0)
    with pytest.raises(ValueError, match='#146'):
        ablation.AblationAttention(ablation.ABL['A12'], pre, rope.inv_freq(model.config), t_end=T0 + 1, M=3, log_146=True,
                                   **SMALL)


# --- truncation ----------------------------------------------------------------------------------------------------------

def test_truncate_keeps_the_sink_and_the_window_and_shifts_the_row(monkeypatch):
    tokens = torch.arange(1000)
    monkeypatch.setattr(ablation, 'TURN_ID', 850)             # the assistant turn at 850: the question ends before it
    row = _row(ws=900, we=924)
    t, r, kept = ablation.truncate_input(tokens, row, 200, sink=16, w_recent=32)
    assert t.shape == (200,) and torch.equal(t[:16], tokens[:16]) and torch.equal(t[16:], tokens[924 - 184:924])
    assert (r['window_start'], r['window_end']) == (176, 200) and torch.equal(t[176:200], tokens[900:924])
    assert kept == 850 - (924 - 184)                          # the prompt tokens kept before the assistant turn
    assert row['window_end'] == 924                           # the caller's row is not changed
    with pytest.raises(ValueError, match='truncate'):
        ablation.truncate_input(tokens, row, 924, sink=16, w_recent=32)   # not shorter than T: run the full row
    with pytest.raises(ValueError, match='truncate'):
        ablation.truncate_input(tokens, row, 16 + 24 + 31, sink=16, w_recent=32)   # no room for the sink and W_recent


@pytest.mark.parametrize('turn_at', [700, 740, 5000])
def test_truncate_refuses_a_cut_through_the_question(monkeypatch, turn_at):
    # the cut starts at 924 - 184 = 740: an assistant turn at or before it (or none) means the question is not kept whole
    monkeypatch.setattr(ablation, 'TURN_ID', turn_at)
    with pytest.raises(ValueError, match='question'):
        ablation.truncate_input(torch.arange(1000), _row(ws=900, we=924), 200, sink=16, w_recent=32)


def test_a_truncated_replay_keeps_the_window_ids_and_records_the_true_t(tiny):
    # #133's rank log keeps 2x the budget, 12 units a KV head: more than the 8 the tiny row holds at 208 tokens
    full_s, full_a = _run(tiny, ('E2', 'A16'), log_133=False)
    s, a = _run(tiny, ('E2', 'A16'), truncate=208, log_133=False)
    assert np.array_equal(a['token_ids'], full_a['token_ids'])
    assert (s['window_start'], s['window_end'], s['truncate'], s['t_full']) == (184, 208, 208, T0 + STEPS)
    tokens = tiny[1]
    turn = max(i for i in range(T0) if tokens[i] == tokens[230])   # the last assistant turn before the window
    assert s['prompt_kept'] == turn - (T0 + STEPS - 192)            # the cut at 264 - 192 = 72
    assert s['invariants'] == full_s['invariants'] and all(s['invariants'].values())
    assert s['kl_mean'] != full_s['kl_mean']                  # E1 replays the same shorter input: a new reference
    schema.validate_ablation(s)


# --- with the options off, nothing changes -------------------------------------------------------------------------------

def test_with_the_options_off_the_row_json_and_npz_are_unchanged(tiny):
    off_s, off_a = _run(tiny, ('E2', 'A16'))
    on_s, on_a = _run(tiny, ('E2', 'A16'), log_146=True)
    assert set(off_s) == KEYS_OFF
    assert json.dumps(off_s, sort_keys=True) == json.dumps(on_s, sort_keys=True)   # the logs are read only
    assert set(on_a) - set(off_a) == {'wsh_A16', 'cov_A16', 'bias_A16'}
    for k in off_a:
        assert np.array_equal(off_a[k], on_a[k], equal_nan=off_a[k].dtype.kind == 'f'), k


def test_the_schema_takes_truncate_t_full_and_prompt_kept_together_only(tiny):
    s, _ = _run(tiny, ('E2',), truncate=208)
    schema.validate_ablation(s)
    for k in ('truncate', 't_full', 'prompt_kept'):
        bad = {x: y for x, y in s.items() if x != k}
        with pytest.raises(ValueError):
            schema.validate_ablation(bad)


def test_run_refuses_to_resume_a_row_written_at_another_length(tiny, tmp_path):
    model, tokens = tiny
    kw = dict(w_recent=1024, card='cpu', commit='abc', build='tiny', small=RUN_SMALL, names=('E2',))
    assert ablation.run(model, [_row()], lambda r: tokens, tmp_path, truncate=208, **kw) == ['7']
    assert json.loads((tmp_path / 'longbench2-7.json').read_text())['truncate'] == 208
    with pytest.raises(SystemExit, match='truncate'):
        ablation.run(model, [_row()], lambda r: tokens, tmp_path, **kw)
    assert ablation.run(model, [_row()], lambda r: tokens, tmp_path, truncate=208, **kw) == []


def test_run_refuses_to_resume_a_row_without_the_146_logs(tiny, tmp_path):
    model, tokens = tiny
    kw = dict(w_recent=1024, card='cpu', commit='abc', build='tiny', small=RUN_SMALL, names=('A16',), ring_c=dict(A16=3))
    ablation.run(model, [_row()], lambda r: tokens, tmp_path, **kw)
    with pytest.raises(SystemExit, match='#146'):
        ablation.run(model, [_row()], lambda r: tokens, tmp_path, log_146=True, **kw)


def test_the_cli_takes_truncate_and_log_146():
    base = ['--out', 'o', '--model', 'm', '--census', 'c', '--card', 'A100', '--commit', 'x']
    a = ablation.parse_args(base)
    assert a.truncate is None and a.log_146 is False
    a = ablation.parse_args(base + ['--truncate', '32768', '--log-146'])
    assert a.truncate == 32768 and a.log_146 is True
    with pytest.raises(SystemExit):
        ablation.parse_args(base + ['--truncate', '0'])
