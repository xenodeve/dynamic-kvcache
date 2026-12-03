"""Capped-row continuation (#48): a 'length' row's full stored sequence, generated on to a raised cap, as a new record.
Tiny model and a fake tokenizer; no network."""
import hashlib
import json

import numpy as np
import pytest
import torch
from transformers import GenerationConfig

from phase1a import constants as C
from phase1a import generate as G
from phase1a.constants import BUILD_LABEL, CAP, HF_REV, PRIMARY, SEED
from phase1a.schema import validate_gen
from phase1a.tiny import tiny_model

EOS, PAD, THINK_CLOSE = 2, 0, 3
QS = [('0', 'a'), ('1', 'a much longer question than the first one'), ('2', 'mid length q')]


class Tok:
    """generate.py's tokenizer calls; the EOS and `</think>` ids are settable so a test can pick tokens greedy emits."""
    pad_token_id = PAD

    def __init__(self, eos=EOS, think=THINK_CLOSE):
        self.eos_token_id, self.think = eos, think

    def apply_chat_template(self, conversation, **kw):
        text = conversation[-1]['content']
        return {'input_ids': [1] + [10 + ord(c) % 400 for c in text] + [4]}

    def convert_tokens_to_ids(self, token):
        return {'</think>': self.think}[token]


@pytest.fixture(scope='module')
def model():
    return tiny_model()


@pytest.fixture
def greedy(monkeypatch):
    """Both passes run greedy, so a split run can be compared token for token with a direct one."""
    monkeypatch.setattr(G, 'sampling_config', lambda cap=CAP, pad=None, eos=None: GenerationConfig(
        do_sample=False, max_new_tokens=cap, pad_token_id=pad, eos_token_id=eos))
    monkeypatch.setattr(G, 'sampling_header', lambda gc, seed=SEED: 'greedy')
    monkeypatch.setattr(G, 'PREFILL_CHUNK', 1)                 # the continuation prefills in the smallest safe chunks


def first(model, out, qrows, cap, batch_size=3, tok=None):
    return G.generate_rows(model, tok or Tok(), qrows, pool='olympiadbench', half='dev', out=out, batch_size=batch_size,
                           card='CPU', cap=cap, log=lambda *_: None)


def loader(out):
    return lambda r: np.load(out / r['tok'])


def cont(model, out, recs, new_cap, batch_size=3, tok=None, tokens_of=None, log=lambda *_: None):
    return G.continue_rows(model, tok or Tok(), recs, tokens_of or loader(out), new_cap=new_cap, batch_size=batch_size,
                           out=out, card='CPU', log=log)


def toks(out, recs):
    return [np.load(out / r['tok']).tolist() for r in recs]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def digest(out):
    return {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*'))
            if p.is_file()}


# --- greedy: a split run equals a direct one ---

def test_split_equals_direct_single_row(model, tmp_path, greedy):
    direct = first(model, tmp_path / 'd', QS[:1], cap=20)
    a = first(model, tmp_path / 'a', QS[:1], cap=6)
    assert a[0]['finish_kind'] == 'length' and a[0]['n_gen'] == 6
    c = cont(model, tmp_path / 'a', a, new_cap=20)
    assert toks(tmp_path / 'a', c) == toks(tmp_path / 'd', direct)
    assert c[0]['n_gen'] == 20 and c[0]['finish_kind'] == direct[0]['finish_kind'] == 'length'


@pytest.mark.parametrize('batch_size', [3, 2])
def test_split_equals_direct_left_padded_batch(model, tmp_path, greedy, batch_size):
    direct = first(model, tmp_path / 'd', QS, cap=20)
    a = first(model, tmp_path / 'a', QS, cap=7)
    assert len({r['n_prompt'] for r in a}) == 3 and all(r['finish_kind'] == 'length' for r in a)
    c = cont(model, tmp_path / 'a', a, new_cap=20, batch_size=batch_size)
    assert [r['id'] for r in c] == ['0', '1', '2']
    assert toks(tmp_path / 'a', c) == toks(tmp_path / 'd', direct)


def test_rows_with_different_generated_lengths_end_at_new_cap(model, tmp_path, greedy):
    direct = first(model, tmp_path / 'd', QS[:2], cap=20)
    a = first(model, tmp_path / 'a', QS[:2], cap=4)
    b = first(model, tmp_path / 'b', QS[:2], cap=12)
    recs = [a[0], b[1]]                                       # n_gen 4 and 12 in one batch: max_new_tokens 16, row 1 cut to 8
    where = {'0': tmp_path / 'a', '1': tmp_path / 'b'}
    c = cont(model, tmp_path / 'c', recs, new_cap=20, batch_size=2, tokens_of=lambda r: np.load(where[r['id']] / r['tok']))
    assert [r['n_gen'] for r in c] == [20, 20] and all(r['finish_kind'] == 'length' for r in c)
    assert toks(tmp_path / 'c', c) == toks(tmp_path / 'd', direct)


def fresh_tokens(seq, lo, hi):
    """(index, token) for each token whose first occurrence in `seq` lies in [lo, hi)."""
    seen, out = set(), []
    for i, t in enumerate(seq):
        if t not in seen and lo <= i < hi and t != PAD:
            out.append((i, t))
        seen.add(t)
    return out


def test_eos_and_think_in_the_continuation(model, tmp_path, greedy):
    k, cap = 6, 30
    d, = first(model, tmp_path / 'd', QS[:1], cap=cap)
    seq = toks(tmp_path / 'd', [d])[0]
    n = d['n_prompt']
    (t_at, think), *_, (e_at, eos) = fresh_tokens(seq, n + k, n + cap - 2)
    assert t_at < e_at
    tok = Tok(eos=eos, think=think)
    a = first(model, tmp_path / 'a', QS[:1], cap=k, tok=tok)
    assert a[0]['finish_kind'] == 'length' and a[0]['think_end'] is None
    c, = cont(model, tmp_path / 'a', a, new_cap=cap, tok=tok)
    assert c['finish_kind'] == 'stop' and c['n_gen'] == e_at + 1 - n
    assert c['think_end'] == t_at and c['think_id'] == think
    assert toks(tmp_path / 'a', [c])[0] == seq[:e_at + 1]


# --- chunked prefill: one chunk must reach a real token of every row ---

def test_prefill_chunk_must_exceed_the_longest_left_pad(model):
    prompts = [G.prompt_ids(Tok(), q) for _, q in QS]
    pad = max(map(len, prompts)) - min(map(len, prompts))
    gc = GenerationConfig(do_sample=False, max_new_tokens=12, pad_token_id=PAD, eos_token_id=[EOS])
    ref = G.batch_generate(model, prompts, gc)
    gc.prefill_chunk_size = pad
    with pytest.raises(ValueError, match='prefill_chunk_size'):
        G.batch_generate(model, prompts, gc)
    for chunk in (pad + 1, pad + 7):
        gc.prefill_chunk_size = chunk
        assert G.batch_generate(model, prompts, gc) == ref


@pytest.mark.parametrize('floor,want', [(None, 4_096), (1, 'pad + 1')])
def test_the_continuation_prefills_in_chunks(model, tmp_path, monkeypatch, floor, want):
    a = first(model, tmp_path, QS, cap=4)
    if floor is not None:
        monkeypatch.setattr(G, 'PREFILL_CHUNK', floor)
    seen, real = [], G.batch_generate

    def spy(m, prompts, gc):
        seen.append((max(map(len, prompts)) - min(map(len, prompts)), gc.prefill_chunk_size))
        return real(m, prompts, gc)

    monkeypatch.setattr(G, 'batch_generate', spy)
    cont(model, tmp_path, a, new_cap=8)
    (pad, chunk), = seen
    assert pad > 0 and chunk == (pad + 1 if want == 'pad + 1' else want)


def test_the_first_pass_does_not_chunk(model, tmp_path, monkeypatch):
    seen, real = [], G.batch_generate
    monkeypatch.setattr(G, 'batch_generate', lambda m, p, gc: (seen.append(gc.prefill_chunk_size), real(m, p, gc))[1])
    first(model, tmp_path, QS, cap=4)
    assert seen == [None]


# --- memory: the batch must fit the card ---

GIB = 2 ** 30


def per_row(prefill, row, chunk):
    """Re-derived here: full-attention K and V (bf16, 8 layers x 4 heads x 256) for every row token; repeat_kv's K and V
    copies to 16 query heads, the chunk's bool mask and its bf16 bias for every prefill token; 1 GiB fixed (the chunk's
    activations and the Gated DeltaNet torch fallback)."""
    return 2 * 8 * 4 * 256 * 2 * row + (2 * 16 * 256 * 2 + 3 * chunk) * prefill + GIB


def test_cont_batch_fits_an_l4():
    total, weights = 22.03 * GIB, 7.83 * GIB
    one = per_row(33_768, 66_536, 4_096)                                         # 3.93 GiB: 14.2 GiB free holds 3.6 rows
    assert weights + 3 * one <= total < weights + 4 * one
    assert G.cont_batch_fits(3, 33_768, 66_536, 4_096, total, weights)
    assert not G.cont_batch_fits(4, 33_768, 66_536, 4_096, total, weights)
    assert G.cont_batch_fits(1, 33_768, 66_536, 4_096, weights + one, weights)
    assert not G.cont_batch_fits(1, 33_768, 66_536, 4_096, weights + one - 1, weights)


def test_prefill_chunk_is_shared_and_past_the_longest_pad(monkeypatch):
    assert G.prefill_chunk([10, 50]) == 4_096
    assert G.prefill_chunk([5_000, 10_000, 7_000]) == 5_001
    monkeypatch.setattr(G, 'PREFILL_CHUNK', 1)
    assert G.prefill_chunk([10, 50]) == 41 and G.prefill_chunk([7]) == 1


# --- the measured peak, logged after every continuation batch on CUDA ---

def test_cuda_peak_gib_reads_and_resets(monkeypatch):
    resets = []
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda *a: 3 * GIB)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda *a: resets.append(1))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    assert G.cuda_peak_gib() is None and resets == []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    assert G.cuda_peak_gib() == 3.0 and resets == [1]


@pytest.mark.parametrize('peak', [None, 1.5])
def test_each_continuation_batch_logs_its_peak(model, tmp_path, monkeypatch, peak):
    a = first(model, tmp_path, QS, cap=4)
    monkeypatch.setattr(G, 'cuda_peak_gib', lambda: peak)
    logs = []
    cont(model, tmp_path, a, new_cap=8, batch_size=2, log=logs.append)
    done = [line for line in logs if line.startswith('continuation batch') and ' s, ' in line]
    assert len(done) == 2
    assert all(('peak_allocated=1.50 GiB' in line) is (peak is not None) for line in done)


# --- the cut to new_cap comes before the EOS search (constructed generate output) ---

def rec(qid, rank, n_prompt, n_gen, finish='length', **kw):
    return validate_gen(dict(
        pool='olympiadbench', id=qid, half='dev', rank=rank, n_prompt=n_prompt, n_gen=n_gen, finish_kind=finish,
        think_end=None, repeat_cycle=False, loop_at=None, batch=0, batch_size=1, seed=SEED, card='L4',
        build=f'{BUILD_LABEL} · L4', seconds=1.0, tok=f'gen/tok/olympiadbench-{qid}.npy', hf_rev=HF_REV,
        dataset_rev=PRIMARY[2], transformers='5.14.1', think_id=THINK_CLOSE) | kw)


def stored(r):
    return np.array([1] * r['n_prompt'] + [7 + int(r['id'])] * r['n_gen'], dtype=np.int32)


def test_each_row_is_cut_to_new_cap_before_its_eos_is_found(model, tmp_path, monkeypatch):
    recs = [rec('0', 0, 3, 4), rec('1', 1, 5, 10), rec('2', 2, 2, 9)]
    seen = []

    def fake(model, prompts, gc):
        seen.append(([len(p) for p in prompts], [p[-1] for p in prompts], gc.max_new_tokens, gc.do_sample))
        return [[8] * (gc.max_new_tokens - 2) + [EOS, PAD],    # row 0: EOS as its 16th token, inside its budget of 16
                [8] * 10 + [EOS] + [PAD] * 5,                  # row 1: budget 10, EOS the 11th token: past the cap
                [8] * 10 + [EOS] + [PAD] * 5]                  # row 2: budget 11, EOS the 11th token: the last allowed

    monkeypatch.setattr(G, 'batch_generate', fake)
    c = cont(model, tmp_path, recs, new_cap=20, tokens_of=stored)
    assert seen == [([7, 15, 11], [7, 8, 9], 16, True)]        # full stored sequences; max_new_tokens = 20 - min(n_gen)
    assert [(r['n_gen'], r['finish_kind']) for r in c] == [(19, 'stop'), (20, 'length'), (20, 'stop')]
    new = [[8] * 14 + [EOS], [8] * 10, [8] * 10 + [EOS]]
    assert toks(tmp_path, c) == [stored(r).tolist() + n for r, n in zip(recs, new, strict=True)]


# --- the record ---

def test_the_continued_record(model, tmp_path, monkeypatch):
    out = tmp_path
    a = first(model, out, QS, cap=5, batch_size=2)
    assert all(r['finish_kind'] == 'length' for r in a)
    loops = []

    def fake_loop(gen):
        loops.append(list(gen))
        return 4

    monkeypatch.setattr(G, 'first_loop', fake_loop)
    c = cont(model, out, a, new_cap=12, batch_size=2)
    assert read_jsonl(out / 'gen' / 'olympiadbench-dev.c12.jsonl') == c
    for j, (r, o) in enumerate(zip(c, a, strict=True)):
        validate_gen(r)
        seq = np.load(out / r['tok'])
        assert r['tok'] == f"gen/tok/olympiadbench-{o['id']}.c12.npy" and seq.dtype == np.int32
        assert seq.tolist()[:o['n_prompt'] + o['n_gen']] == np.load(out / o['tok']).tolist()
        assert (r['id'], r['rank'], r['n_prompt'], r['n_gen']) == (o['id'], o['rank'], o['n_prompt'], 12)
        assert r['n_prompt'] + r['n_gen'] == len(seq)
        assert loops[j] == seq.tolist()[r['n_prompt']:]                 # the full generated tokens, not the continuation
        assert r['repeat_cycle'] is True and r['loop_at'] == r['n_prompt'] + 4
        assert (r['batch'], r['batch_size'], r['seed']) == (j // 2, 2 if j < 2 else 1, C.CONT_SEED)   # #91: its own seed
        assert (r['card'], r['build'], r['hf_rev'], r['dataset_rev']) == ('CPU', f'{BUILD_LABEL} · CPU', HF_REV, PRIMARY[2])
        assert r['think_id'] == THINK_CLOSE and r['think_end'] == G.think_end(seq, THINK_CLOSE)


@pytest.mark.parametrize('bad,match', [
    (dict(finish_kind='stop'), "'length'"),
    (dict(n_gen=20), 'new_cap'),
    (dict(half='heldout'), 'one pool and half'),
    (dict(n_prompt=2), 'tokens'),
    (dict(hf_rev='other'), 'generated at'),
    (dict(think_id=THINK_CLOSE + 1), 'generated at'),
    (dict(id='0'), 'one each'),
    (dict(repeat_cycle=True, loop_at=5), 'loop'),                # #91: a loop row stays at the first cap
])
def test_refuses_what_it_cannot_continue(model, tmp_path, bad, match):
    good = rec('0', 0, 3, 4)
    recs = [good, rec('1', 1, 3, 4) | bad]
    with pytest.raises(ValueError, match=match):
        cont(model, tmp_path, recs, new_cap=20, tokens_of=lambda r: stored(rec(r['id'], r['rank'], 3, 4)))
    assert not (tmp_path / 'gen').exists() or not any((tmp_path / 'gen').rglob('*.c20*'))


def test_npy_is_written_before_its_json_line(model, tmp_path, monkeypatch):
    a = first(model, tmp_path, QS, cap=4)
    real, seen = G._append, []

    def spy(path, r):
        assert (tmp_path / r['tok']).exists()
        seen.append(r['id'])
        real(path, r)

    monkeypatch.setattr(G, '_append', spy)
    cont(model, tmp_path, a, new_cap=8)
    assert seen == ['0', '1', '2']


def test_seed_is_set_before_every_continuation_batch(model, tmp_path, monkeypatch):
    a = first(model, tmp_path / 'a', QS, cap=4)
    events, logs = [], []
    real_seed, real_gen = torch.manual_seed, G.batch_generate
    monkeypatch.setattr(torch, 'manual_seed', lambda s: (events.append(('seed', s)), real_seed(s))[1])
    monkeypatch.setattr(G, 'batch_generate', lambda m, p, gc: (events.append(('gen', len(p))), real_gen(m, p, gc))[1])
    c1 = cont(model, tmp_path / 'a', a, new_cap=10, batch_size=2, log=logs.append)
    assert events == [('seed', C.CONT_SEED), ('gen', 2), ('seed', C.CONT_SEED), ('gen', 1)]   # #91: not the first pass's
    assert any(f'seed={C.CONT_SEED}' in line and 'continuation batch' in line for line in logs)
    assert any("['0', '1']" in line for line in logs) and any("['2']" in line for line in logs)   # batch composition
    monkeypatch.undo()
    torch.manual_seed(123)                                     # the seed is set inside, whatever the global state was
    b = first(model, tmp_path / 'b', QS, cap=4)
    c2 = cont(model, tmp_path / 'b', b, new_cap=10, batch_size=2)
    assert toks(tmp_path / 'a', c1) == toks(tmp_path / 'b', c2)


def count_generate(monkeypatch):
    calls, real = [], G.batch_generate

    def spy(model, prompts, gc):
        calls.append(len(prompts))
        return real(model, prompts, gc)

    monkeypatch.setattr(G, 'batch_generate', spy)
    return calls


def test_resume_skips_done_ids_and_keeps_batches_fixed(model, tmp_path, monkeypatch):
    out = tmp_path / 'r'
    a = first(model, out, QS, cap=4)
    fresh = cont(model, out, a, new_cap=10, batch_size=2)
    want = toks(out, fresh)
    path = out / 'gen' / 'olympiadbench-dev.c10.jsonl'
    lines = path.read_text(encoding='utf-8').splitlines()
    path.write_text(lines[0] + '\n' + lines[2] + '\n', encoding='utf-8')       # row 1 lost: batch 0 runs again, whole
    calls = count_generate(monkeypatch)
    got = cont(model, out, a, new_cap=10, batch_size=2)
    assert calls == [2] and [r['id'] for r in got] == ['0', '1', '2']
    assert [r['id'] for r in read_jsonl(path)] == ['0', '2', '1']
    assert toks(out, got) == want
    path.write_text('\n'.join(lines[:2]) + '\n' + lines[2][:20], encoding='utf-8')   # row 2's line torn by a crash
    calls.clear()
    got = cont(model, out, a, new_cap=10, batch_size=2)
    assert calls == [1] and [r['id'] for r in read_jsonl(path)] == ['0', '1', '2'] and toks(out, got) == want
    calls.clear()
    cont(model, out, a, new_cap=10, batch_size=2)
    assert calls == [] and len(read_jsonl(path)) == 3
    with pytest.raises(ValueError, match='resume.*fresh output directory'):
        cont(model, out, a, new_cap=10, batch_size=1)


# --- the CLI ---

def cli(model, out, *args):
    logs = []

    def no_dataset(*a):
        raise AssertionError('a continuation needs no dataset')

    code = G.main(['--pool', 'olympiadbench', '--half', 'dev', '--out', str(out), '--batch-size', '2', '--card', 'CPU', *args],
                  load_model=lambda device: (model, Tok()), loader=no_dataset, log=logs.append)
    return code, logs


def test_cli_continues_the_capped_rows_and_leaves_the_originals(model, tmp_path):
    out = tmp_path / 'out'
    a = first(model, out, QS + [('3', 'stopped early')], cap=4)
    assert all(r['finish_kind'] == 'length' for r in a[1:3])
    src = out / 'gen' / 'olympiadbench-dev.jsonl'
    lines = src.read_text(encoding='utf-8').splitlines()
    lines[0] = json.dumps(json.loads(lines[0]) | {'finish_kind': 'stop'})       # a row that stopped is not continued
    src.write_text('\n'.join(lines[:3]) + '\n' + lines[3][:30], encoding='utf-8')   # a torn last line: another writer
    before = digest(out)
    code, logs = cli(model, out, '--continue-capped', '--new-cap', '9')
    assert code == 0
    after = digest(out)
    assert {k: v for k, v in after.items() if '.c9.' not in k} == before            # originals: bytes unchanged
    c = read_jsonl(out / 'gen' / 'olympiadbench-dev.c9.jsonl')
    assert [r['id'] for r in c] == ['1', '2'] and all(r['n_gen'] == 9 for r in c)
    assert [r['tok'] for r in c] == [f'gen/tok/olympiadbench-{q}.c9.npy' for q in ('1', '2')]
    assert [(r['batch'], r['batch_size']) for r in c] == [(0, 2), (0, 2)]


def test_cli_without_source_records_stops(model, tmp_path):
    with pytest.raises(SystemExit, match='no generation records'):
        cli(model, tmp_path, '--continue-capped', '--new-cap', '9')


def test_cli_refuses_a_batch_that_does_not_fit_the_card(model, tmp_path, monkeypatch):
    out = tmp_path / 'out'
    a = first(model, out, QS, cap=4)
    assert all(r['finish_kind'] == 'length' for r in a)
    lengths = [r['n_prompt'] + r['n_gen'] for r in a]
    prefill = max(lengths)
    row = prefill + 9 - min(r['n_gen'] for r in a)
    chunk = max(4_096, max(lengths) - min(lengths) + 1)
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    one = per_row(prefill, row, chunk)
    calls = count_generate(monkeypatch)
    with pytest.raises(SystemExit, match='largest batch that fits: 1'):
        cli(model, out, '--continue-capped', '--new-cap', '9', '--card-gib', repr((weights + 1.99 * one) / GIB))   # 1 fits
    assert calls == [] and not (out / 'gen' / 'olympiadbench-dev.c9.jsonl').exists()
    code, _ = cli(model, out, '--continue-capped', '--new-cap', '9', '--card-gib', repr((weights + 2.01 * one) / GIB))
    assert code == 0 and calls == [2, 1]


@pytest.mark.parametrize('args', [['--continue-capped'], ['--new-cap', '9'], ['--card-gib', '22'],
                                  ['--continue-capped', '--new-cap', '9', '--until-exercised', '4', '--census-dev', 'x']])
def test_cli_continue_flags_go_together(model, tmp_path, args):
    with pytest.raises(SystemExit) as e:
        cli(model, tmp_path, *args)
    assert e.value.code == 2


def test_cli_continues_only_capped_non_loop_rows_from_src_into_out(model, tmp_path):
    """#91: --src DIR is read (records and tokens), --out written; a loop row stays at the first cap."""
    src, out = tmp_path / 'gen-dev', tmp_path / 'cont-dev'
    a = first(model, src, QS, cap=4)
    assert all(r['finish_kind'] == 'length' for r in a)
    path = src / 'gen' / 'olympiadbench-dev.jsonl'
    lines = path.read_text(encoding='utf-8').splitlines()
    lines[0] = json.dumps(json.loads(lines[0]) | {'repeat_cycle': True, 'loop_at': a[0]['n_prompt'] + 1})
    path.write_text(''.join(line + chr(10) for line in lines), encoding='utf-8')
    before = digest(src)
    code, logs = cli(model, out, '--continue-capped', '--new-cap', '9', '--src', str(src))
    assert code == 0 and digest(src) == before                                  # the source is only read
    c = read_jsonl(out / 'gen' / 'olympiadbench-dev.c9.jsonl')
    assert [r['id'] for r in c] == ['1', '2'] and all(r['seed'] == C.CONT_SEED for r in c)
    for r, o in zip(c, a[1:], strict=True):
        assert np.load(out / r['tok']).tolist()[:o['n_prompt'] + o['n_gen']] == np.load(src / o['tok']).tolist()
    assert not (out / 'gen' / 'olympiadbench-dev.jsonl').exists()
    assert any('2 capped rows' in line for line in logs)


def test_cli_src_goes_with_continue_capped(model, tmp_path):
    with pytest.raises(SystemExit) as e:
        cli(model, tmp_path, '--src', str(tmp_path))
    assert e.value.code == 2
