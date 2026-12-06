"""#132: StrataFlux's arms on #113's 15 dev rows, with the rules as amended before any run.

- SF22 / SF33: a KVarN 2/2 or 3/3 shadow (phase1a.kvarn) over the eligible tokens, the first 128 tokens bf16, and StrataFlux's
  nested +4/+4 refine of the selected 2-token groups. The selection takes 1/128 of the groups per KV head, scored by the max
  over the GQA query heads of the softmax against the resident keys (Eq. 7).
- SF22-B: SF22 at A16's budget, 2,048 tokens per KV head.
- SFA16: KVarN 3/3 with A16's sink 64 and tail 1,024, the nested refine, and A16's 16-token units per KV head at ring C 64.
- verdict_132:
  - each SF arm passes on median KL / E2 <= 1.5, VRAM < 0.28125 and mem_total <= 0.60 with RAM counted;
  - SFA16's secondary target stays on E2S: median KL / E2S <= 1.05, KL / A16 < 1, and A16 winning <= 5 of 15 rows.

The tiny model at small P / sink / W_recent: 2 KV heads of 4 query heads, head_dim 32."""
import dataclasses
import math
from types import SimpleNamespace

import pytest
import torch

from phase1a import ablation, arms, kvarn, rope, schema
from phase1a.constants import N_KV_HEADS, SINK, W_RECENT, P
from phase1a.data import half_of
from phase1a.tiny import tiny_model

SMALL = dict(P=16, sink=16, w_recent=32)
T0, STEPS = 240, 24
RUN_SMALL = dict(P=16, sink=16, w_recent=32, M=3, steps=24)
SF = ('SF22', 'SF33', 'SF22-B', 'SFA16')
ARMS = ('E2', 'E3', 'E2S', 'E3S', 'A16') + SF


@pytest.fixture(scope='module')
def tiny():
    model = tiny_model(seed=5)
    tokens = torch.randint(0, 512, (T0 + STEPS,), generator=torch.Generator().manual_seed(3))
    return model, tokens, arms.prefill(model, tokens, T0)


def _row(ws, we, qid='7'):
    return dict(pool='longbench2', id=qid, half='dev', rank=0, stratum='gate', window_start=ws, window_end=we,
                l_bin='<16K', ngram8_ratio=0.9, exercised_1024=True, exercised_512=True, tok='x.npy')


# --- the arm table ------------------------------------------------------------------------------------------------------------

def test_the_132_arms_are_kvarn_shadows_with_the_nested_refine():
    a = ablation.ABL
    for n, sh, u in (('SF22', 'kvarn22', 2), ('SF33', 'kvarn33', 2), ('SF22-B', 'kvarn22', 2), ('SFA16', 'kvarn33', 16)):
        assert (a[n].shadow, a[n].refine, a[n].unit, a[n].per_head, a[n].select) == (sh, 'nest4', u, True, 'mix'), n
    assert a['SF22'].head_agg == a['SF33'].head_agg == a['SF22-B'].head_agg == 'max' and a['SFA16'].head_agg == 'sum'
    assert a['SF22'].frac == a['SF33'].frac == 128 and a['SF22-B'].frac is None and a['SFA16'].frac is None
    assert (a['SF22'].sink, a['SF22'].w_recent) == (2 * SINK, ablation.SF_W_RECENT) == (128, 640)
    assert a['SFA16'].sink is None and a['SFA16'].w_recent is None and a['A16'].head_agg == 'sum'
    assert schema.ABLATION_ARMS[-4:] == SF and ablation.ORDER == schema.ABLATION_ARMS
    assert 'SFA16' in schema.RING_ARMS and 'SFA16' in schema.CHURN_ARMS
    assert not {'SF22', 'SF33', 'SF22-B'} & set(schema.RING_ARMS + schema.CHURN_ARMS + schema.SEL_ARMS)
    assert ablation.ARMS_132 == ARMS and ablation.NEW_132 == SF and ablation.PLAN_ARMS_132 == ARMS
    assert ablation.RING_C_132 == dict(A16=64, SFA16=64) and ablation.ring_units('SFA16', c=64) == 1_024


def test_the_registered_bits_and_the_refine_pages():
    from phase1a.quant import BITS
    assert BITS['kvarn22'] == 2.25 and BITS['kvarn33'] == 3.25          # #132: KVarN App. D's 2 + 32 / 128, and 3.25
    assert ablation.refine_bits('SF22') == 4 and ablation.page_bytes('SFA16') == P * N_KV_HEADS * 2 * 256 * 4 // 8 == 65_536
    assert ablation.read_unit_bytes('SFA16') == 4_096 and ablation.units_per_page('SF22') == P * N_KV_HEADS // 2
    assert ablation.g1('SFA16') > ablation.g1('A16')                      # a 4-bit page is cheaper to fetch than q8_0's


# --- the KVarN shadow over a prefix: a grid from the arm's sink, the last partial group from an overlapping tile ----------

def test_decode_span_tiles_from_the_sink_and_leaves_the_sink_alone():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(2, 400, 32, generator=g)
    base, ref = kvarn.decode_span(x, 2, 'k', start=16)
    assert torch.equal(base[:, :16], x[:, :16]) and torch.equal(ref[:, :16], x[:, :16])
    c = kvarn.encode(x[:, 16:16 + 384], 2, 'k')                         # three whole groups from the sink
    torch.testing.assert_close(base[:, 16:400], kvarn.decode(c))
    torch.testing.assert_close(ref[:, 16:400], kvarn.decode(c, refined=True))
    base2, ref2 = kvarn.decode_span(x[:, :300], 3, 'v', start=16)       # 284 tokens: 2 groups and 28 from [172, 300)
    c2 = kvarn.encode(x[:, 172:300], 3, 'v')
    torch.testing.assert_close(base2[:, 272:300], kvarn.decode(c2)[:, 100:])
    torch.testing.assert_close(ref2[:, 272:300], kvarn.decode(c2, refined=True)[:, 100:])
    assert (ref2 - x[:, :300]).pow(2).mean() < (base2 - x[:, :300]).pow(2).mean() / 50


def test_decode_span_takes_a_span_shorter_than_a_group_as_one_tile():
    x = torch.randn(2, 100, 32, generator=torch.Generator().manual_seed(4))
    base, _ = kvarn.decode_span(x, 2, 'v', start=16)
    torch.testing.assert_close(base[:, 16:], kvarn.decode(kvarn.encode(x[:, 16:], 2, 'v', group=84)))


# --- the selection: Eq. 7's max over the GQA heads ---------------------------------------------------------------------------

def test_unit_select_max_takes_the_max_over_each_kv_heads_query_heads():
    w = torch.zeros(4, 8)                       # 2 KV heads x 2 query heads, 8 eligible tokens = 4 units of 2
    w[0, 0:2] = 0.30                            # head 0's query 0: unit 0 at 0.6
    w[1, 2:4] = 0.20                            # query 1: unit 1 at 0.4
    w[1, 4:6] = 0.25                            #          unit 2 at 0.5
    w[0, 4:6] = 0.06                            # query 0: unit 2 at 0.12; summed, unit 2 is 0.62 > unit 0's 0.6; by max 0.5
    tok = torch.arange(8)
    assert ablation.unit_select(w, tok, 2, 2, 2, agg='max')[0].tolist() == [0]
    assert ablation.unit_select(w, tok, 2, 2, 2)[0].tolist() == [2]       # the sum (A16's) picks the other
    with pytest.raises(ValueError, match='agg'):
        ablation.unit_select(w, tok, 2, 2, 2, agg='mean')


# --- the budgets and the memory, at the plan's layout ------------------------------------------------------------------------

def test_the_budgets_at_the_plan():
    T = 100_000
    elig = ablation._eligible(T, P, 128, 640)
    assert ablation.budget('SF22', T, W_RECENT) == N_KV_HEADS * math.ceil(elig / (2 * 128))   # its own sink and W_recent
    assert ablation.budget('SF33', T, W_RECENT) == ablation.budget('SF22', T, W_RECENT)
    assert ablation.budget('SF22-B', T, W_RECENT) == 4_096 == N_KV_HEADS * 2_048 // 2         # A16's 2,048 tokens a head
    assert ablation.budget('SFA16', T, W_RECENT) == ablation.budget('A16', T, W_RECENT) == 512
    assert ablation.layout_of('SF22', dict(P=P, sink=SINK, w_recent=W_RECENT)) == dict(P=P, sink=128, w_recent=640)
    assert ablation.layout_of('SFA16', dict(P=P, sink=SINK, w_recent=W_RECENT)) == dict(P=P, sink=SINK, w_recent=W_RECENT)
    assert ablation.layout_of('SF22', dict(P=16, sink=16, w_recent=32), small=True) == dict(P=16, sink=16, w_recent=32)


def test_the_memory_is_the_registered_formula():
    T, kw = 100_000, dict(P=P, sink=128, w_recent=640)
    elig = ablation._eligible(T, P, 128, 640)
    m = ablation.budget('SF22', T, W_RECENT)
    # #132: VRAM = (resident bits x eligible + 16 x the bf16 tokens) / (16 T), no staging term; RAM = 4 bits x eligible
    assert ablation.vram_frac('SF22', T, m, **kw) == pytest.approx((2.25 * elig + 16 * (T - elig)) / (16 * T))
    assert ablation.vram_frac('SF33', T, m, **kw) == pytest.approx((3.25 * elig + 16 * (T - elig)) / (16 * T))
    assert ablation.ram_frac('SF22', T, m, **kw) == pytest.approx(4 * elig / (16 * T))
    assert ablation.mem_total('SF22', T, m, **kw) == pytest.approx((6.25 * elig + 16 * (T - elig)) / (16 * T))
    kw16 = dict(P=P, sink=SINK, w_recent=W_RECENT)
    e16 = ablation._eligible(T, P, SINK, W_RECENT)
    ring = ablation.vram_frac_ring('SFA16', T, 512, **kw16, c=64)              # the ring of 64 pages at 4 bits
    assert ring == pytest.approx((3.25 * e16 + 16 * (T - e16) + 4 * 64 * P) / (16 * T))
    assert ablation.mem_total('SFA16', T, 512, **kw16, c=64) == pytest.approx(ring + 4 * e16 / (16 * T))


# --- the attention: the shadow and the refine ---------------------------------------------------------------------------------

def _layer_call(tiny, arm, M):
    model, _, pre = tiny
    ly = min(pre.k_pre)
    att = ablation.AblationAttention(arm, pre, rope.inv_freq(model.config), t_end=T0 + STEPS, M=M, **SMALL)
    g = torch.Generator().manual_seed(11)
    k, v = pre.cache.layers[ly].keys, pre.cache.layers[ly].values
    n_kv, d = k.shape[1], k.shape[-1]
    key = torch.cat([k, torch.randn(1, n_kv, 1, d, generator=g)], 2)
    value = torch.cat([v, torch.randn(1, n_kv, 1, d, generator=g)], 2)
    q = torch.randn(1, 4 * n_kv, 1, d, generator=g) * 3
    out = att(SimpleNamespace(layer_idx=ly), q, key, value, None, scaling=d ** -0.5)[0][0, 0]
    return att, ly, key[0].float(), value[0].float(), q[0, :, 0], out


@pytest.mark.parametrize('name', ['SF22', 'SF33', 'SFA16'])
def test_the_shadow_is_kvarn_from_the_sink_and_a_full_budget_attends_every_eligible_row_refined(tiny, name):
    _, _, pre = tiny
    arm = ablation.ABL[name]
    bits = 2 if arm.shadow == 'kvarn22' else 3
    ly = min(pre.k_pre)
    k0, v0 = (x[0].float() for x in (pre.cache.layers[ly].keys, pre.cache.layers[ly].values))
    (bk, rk), (bv, rv) = kvarn.decode_span(k0, bits, 'k', start=16), kvarn.decode_span(v0, bits, 'v', start=16)
    n_units = (208 - 16) // arm.unit                                    # eligible [16, 208) at T 241, per KV head
    att, ly, key, value, q, out = _layer_call(tiny, arm, 2 * n_units)
    for got, want in zip((*att.sh[ly], *att.ref[ly]), (bk, bv, rk, rv), strict=True):
        torch.testing.assert_close(got, want)
    km, vm = key.clone(), value.clone()
    km[:, 16:208], vm[:, 16:208] = rk[:, 16:208], rv[:, 16:208]
    torch.testing.assert_close(out.float(), arms._dense(q, km, vm, key.shape[-1] ** -0.5)[0], atol=1e-5, rtol=1e-5)


def test_a_small_budget_attends_the_rest_from_the_kvarn_shadow(tiny):
    att, ly, key, value, q, out = _layer_call(tiny, ablation.ABL['SF22'], 2)   # one 2-token group per KV head
    sel = att.res.selected[ly][0]
    assert sel.numel() == 2
    km, vm = key.clone(), value.clone()
    km[:, 16:208], vm[:, 16:208] = att.sh[ly][0][:, 16:208], att.sh[ly][1][:, 16:208]
    for key_ in sel.tolist():
        g, start = key_ % 2, (key_ // 2) * 2
        km[g, start:start + 2], vm[g, start:start + 2] = att.ref[ly][0][g, start:start + 2], att.ref[ly][1][g, start:start + 2]
    torch.testing.assert_close(out.float(), arms._dense(q, km, vm, key.shape[-1] ** -0.5)[0], atol=1e-5, rtol=1e-5)


def test_one_question_through_the_132_arms(tiny):
    model, tokens, _ = tiny
    s, arr = ablation.run_question(model, tokens, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                   small=RUN_SMALL, names=ablation._arms(','.join(ARMS)), ring_c=dict(A16=3, SFA16=3))
    assert set(s['kl_mean']) == set(ARMS) and all(math.isfinite(x) and x >= 0 for x in s['kl_mean'].values())
    assert s['invariants'] == dict(finite=True, kl_nonneg=True, steps=True, partition=True)
    assert s['ring_c'] == dict(A16=3, SFA16=3) and set(s['vram_frac_ring']) == {'A16', 'SFA16'}
    assert 'sel_SFA16' in arr and 's1_SFA16' in arr and not [k for k in arr if k.endswith(('SF22', 'SF33', 'SF22-B'))
                                                               and not k.startswith('s2_')]
    assert s['ram_frac']['SF22'] > 0 and s['kl_top1024']['SF22'] <= s['kl_mean']['SF22'] + 1e-7


# --- the readout (#132's rules as amended before any run) ---------------------------------------------------------------------

def _summary(qid, kl, vram=None, mem=None, rc=None):
    ring = [a for a in schema.RING_ARMS if a in kl]
    return dict(pool='longbench2', id=qid, half='dev', window_start=80_000 - 512, window_end=80_000, kl_mean=dict(kl),
                kl_p99=dict(kl), a3_M=40, a3_share=None,
                invariants=dict(finite=True, kl_nonneg=True, steps=True, partition=True),
                harness_commit='abc', card='A100', build='4B bf16 · HF transformers · A100',
                vram_frac={a: (vram or {}).get(a, 0.25) for a in kl}, vram_frac_128k={a: 0.25 for a in kl},
                vram_frac_cache={}, vram_frac_cache_128k={}, ram_frac={a: 0.3 for a in kl},
                mem_total={a: (mem or {}).get(a, 0.55) for a in kl}, ssd_frac={a: 0.3 for a in kl},
                mem_total_nvme={a: 0.25 for a in kl},
                vram_frac_ring={a: (vram or {}).get(a, 0.244) for a in ring},
                ring_c={a: (rc or ablation.RING_C_132).get(a, 64) for a in ring},
                flip_rate={a: 0.01 for a in kl}, kl_top1024={a: kl[a] / 2 for a in kl},
                **{k: 1.0 for a in schema.CHURN_ARMS if a in kl for k in schema.churn_keys(a)})


def _rows(kl=None, ids=None, arms_=ARMS, **kw):
    """Every arm 1.0 unless given ({arm: f(i)}): KL / E2 = KL / E2S = KL / A16 = the arm's own KL."""
    f = {**{a: (lambda i: 1.0) for a in arms_}, **(kl or {})}
    ids = ablation.DEV_ROWS_131 if ids is None else ids
    return [schema.validate_ablation(_summary(q, {a: float(f[a](i)) for a in arms_}, **kw)) for i, q in enumerate(ids)]


def _split(k, worse, better=0.9):
    return lambda i: worse if i < k else better


def test_the_132_rows_are_113s_15_dev_rows():
    assert ablation.DEV_ROWS_132 == ablation.DEV_ROWS_131 and all(half_of(r) == 'dev' for r in ablation.DEV_ROWS_132)
    assert ablation.BAR_E2 == 1.5 and ablation.BAR_MEM == 0.60 and ablation.Q4_FRAC == 0.28125
    assert (ablation.SEC_E2S_132, ablation.SEC_LOSSES_132) == (1.05, 5)


@pytest.mark.parametrize('a', SF)
def test_each_sf_arm_passes_at_its_three_bounds_and_not_one_past_any(a):
    v = ablation.verdict_132(_rows({a: lambda i: 1.5}, vram={a: 0.2812}, mem={a: 0.60}), {})
    e = v['arms'][a]
    assert e['ratio_e2_median'] == pytest.approx(1.5) and e['vram_max'] == 0.2812 and e['mem_total_max'] == 0.60
    assert e['met'] and v['any_pass']
    assert not ablation.verdict_132(_rows({a: lambda i: 1.51}), {})['arms'][a]['met']
    assert not ablation.verdict_132(_rows(vram={a: 0.28125}), {})['arms'][a]['met']            # strictly below q4_0
    assert not ablation.verdict_132(_rows(mem={a: 0.601}), {})['arms'][a]['met']


def test_the_bar_is_e2_not_e2s():
    v = ablation.verdict_132(_rows({'E2S': lambda i: 0.1}), {})
    assert all(v['arms'][a]['met'] for a in SF) and v['arms']['SF22']['ratio_e2s_median'] == pytest.approx(10.0)
    v = ablation.verdict_132(_rows({'E2': lambda i: 0.5}), {})
    assert not any(v['arms'][a]['met'] for a in SF) and not v['any_pass']
    assert 'stop' in v['outcome'] and 'A16 stays' in v['outcome']


def test_sfa16s_secondary_target_stays_on_e2s():
    v = ablation.verdict_132(_rows({'SFA16': _split(5, 1.05, 0.9), 'A16': lambda i: 1.0}), {})['secondary']
    assert v['ratio_e2s_median'] == pytest.approx(0.9) and v['a16_wins'] == 5 and v['met']
    v = ablation.verdict_132(_rows({'SFA16': _split(6, 1.05, 0.9), 'A16': lambda i: 1.0}), {})['secondary']
    assert v['a16_wins'] == 6 and not v['met']
    v = ablation.verdict_132(_rows({'SFA16': lambda i: 1.05, 'A16': lambda i: 1.1}), {})['secondary']
    assert v['ratio_e2s_median'] == pytest.approx(1.05) and v['ratio_a16_median'] < 1 and v['met']
    v = ablation.verdict_132(_rows({'SFA16': lambda i: 1.06, 'A16': lambda i: 1.1}), {})['secondary']
    assert not v['met']                                                                          # KL / E2S 1.06
    v = ablation.verdict_132(_rows({'SFA16': lambda i: 1.0, 'A16': lambda i: 1.0}), {})['secondary']
    assert v['ratio_a16_median'] == 1.0 and not v['met']                                         # KL / A16 strictly < 1
    v = ablation.verdict_132(_rows({'E2': lambda i: 0.1, 'A16': lambda i: 1.1}), {})['secondary']
    assert v['met']                                                                              # E2 does not enter it


def test_the_readout_reports_the_common_and_the_strict_columns():
    v = ablation.verdict_132(_rows({'E3': lambda i: 4.0}), {})
    for a in ARMS:
        t = v['table'][a]
        assert {'kl_median', 'ratio_e2_median', 'ratio_e3_median', 'ratio_e2s_median', 'ratio_a16_median',
                'flip_rate_median', 'kl_top1024_median', 'vram_max', 'mem_total_max', 'mem_total_nvme_max'} <= set(t), a
    assert v['table']['SF22']['ratio_e3_median'] == 0.25 and v['table']['SF22']['flip_rate_median'] == 0.01
    assert v['table']['SF22']['kl_top1024_median'] == 0.5 and v['table']['SFA16']['vram_max'] == 0.244
    assert v['n'] == 15 and not v['partial'] and 'no published KVarN result' in v['sf33_note']


def test_a_readout_below_15_rows_is_partial_and_its_bars_do_not_move():
    v = ablation.verdict_132(_rows(ids=ablation.DEV_ROWS_132[:12]), {})
    assert v['partial'] and v['n'] == 12 and '15' in v['note'] and 'PARTIAL' in '\n'.join(ablation._lines_132(v))


@pytest.mark.parametrize('bad, match', [
    (lambda: _rows(ids=('0' * 24,) + ablation.DEV_ROWS_132[1:]), 'dev rows'),
    (lambda: _rows(arms_=tuple(a for a in ARMS if a != 'SF33')), 'SF33'),
    (lambda: _rows(arms_=tuple(a for a in ARMS if a != 'E2')), "'E2'"),
    (lambda: _rows(rc=dict(A16=64, SFA16=48)), 'ring C')])
def test_the_readout_refuses_rows_that_are_not_132s(bad, match):
    with pytest.raises(ValueError, match=match):
        ablation.verdict_132(bad(), {})


def test_build_report_reads_132s_rows_with_verdict_132():
    rows = _rows({'SF22': lambda i: 1.2})
    ring = {a: [1.0] * len(rows) for a in schema.RING_ARMS if a in rows[0]['kl_mean']}
    rep = ablation.build_report(rows, {}, None, ring)
    assert 'verdict_132' in rep and 'verdict_131' not in rep and 'verdict_121' not in rep
    assert rep['verdict_132']['arms']['SF22']['met'] and rep['flip_rate']['SF22']['median'] == 0.01
    text = ablation.table(rep)
    assert '#132 readout' in text and 'SF22-B' in text and 'secondary' in text and 'top-1024' in text


def test_the_131_readout_is_untouched_by_the_132_arms():
    from test_ablation_131 import _rows as rows_131
    from test_ablation_131 import _split as split_131
    v = ablation.verdict_131(rows_131({'A16L': split_131(10, 1.10)}), {})
    assert v['l']['met'] and 'arms' not in v and dataclasses.is_dataclass(ablation.ABL['A16'])


# --- review of PR #139: the deviations from StrataFlux, and VRAM with the fp16 scale metadata ---------------------------------

def test_the_readout_names_the_four_deviations_from_strataflux():
    v = ablation.verdict_132(_rows(), {})
    d = v['deviations']
    assert len(d) == 4
    assert '640' in d[0] and '128-token' in d[0] and '512' in d[0] and 'favours' in d[0] and '128 tail' in d[0]
    assert 'window end' in d[1] and '0.7%' in d[1]
    assert 'replay re-implementation' in d[2] and 'kernels' in d[2]
    assert 'fp16' in d[3] and 'not counted' in d[3]
    text = '\n'.join(ablation._lines_132(v))
    assert 'Deviations from StrataFlux' in text and all(x in text for x in d)


def test_the_readout_reports_vram_and_mem_total_with_the_simulated_fp16_scales_at_each_rows_own_layout():
    # the eligible tokens are the gate accounting's own: ram_frac = 4 x eligible / (16 T) for a nested-refine arm, so a
    # row run at the fallback W_recent 512 is read at 512 (SFA16 takes the run's W_recent; SF22 keeps its own 640)
    assert ablation.META_BITS_132 == pytest.approx((kvarn.meta_bits('k', 256) + kvarn.meta_bits('v', 256)) / 2) == 0.28125
    we = 80_000                                            # _summary's window end
    lays = {'SF22': (128, 640), 'SF33': (128, 640), 'SF22-B': (128, 640), 'SFA16': (SINK, 512)}
    rows = _rows()
    for r in rows:
        for a, lay in lays.items():
            r['ram_frac'][a] = 4 * ablation._eligible(we, P, *lay) / (16 * we)
    v = ablation.verdict_132(rows, {})
    for a, vram in (('SF22', 0.25), ('SFA16', 0.244)):
        extra = 0.28125 * ablation._eligible(we, P, *lays[a]) / (16 * we)
        assert v['arms'][a]['vram_meta_max'] == pytest.approx(vram + extra), a
        assert v['arms'][a]['mem_meta_max'] == pytest.approx(0.55 + extra), a
    assert ablation._eligible(we, P, SINK, 512) != ablation._eligible(we, P, SINK, W_RECENT)   # the fallback is read
    assert v['arms']['SF22']['mem_meta_max'] > v['arms']['SF22']['mem_total_max']
    text = '\n'.join(ablation._lines_132(v))
    assert 'VRAM incl. fp16 meta' in text and 'mem_total incl. fp16 meta' in text
    assert 'mem_total incl. fp16 meta' in v['deviations'][3]
