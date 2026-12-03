"""Slice 3 (#51): loading, the prompt, batched generation, the records and resume. Tiny model and a fake tokenizer; no network."""
import json

import numpy as np
import pytest
import torch
from transformers import GenerationConfig

from phase1a import generate as G
from phase1a.constants import (
    BUILD_LABEL,
    HF_REV,
    PRIMARY,
    PROMPT_SUFFIX,
    REREAD,
    REREAD_MIN_PROBLEM,
    SAMPLING,
    SEED,
    SPLIT_COUNTS,
    STOP_EXIT,
    W_RECENT,
    W_RECENT_FALLBACK,
    exercised_bound,
)
from phase1a.data import half_of, hash_order
from phase1a.schema import validate_gen
from phase1a.tiny import tiny_model

EOS, PAD, THINK_CLOSE = 2, 0, 3


class FakeTokenizer:
    """The calls generate.py makes on Qwen's tokenizer; apply_chat_template returns a dict, as transformers 5 does."""
    eos_token_id, pad_token_id = EOS, PAD

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, conversation, **kw):
        self.calls.append((conversation, kw))
        text = conversation[-1]['content']
        return {'input_ids': [1] + [10 + ord(c) % 400 for c in text] + [4], 'attention_mask': [1] * (len(text) + 2)}

    def convert_tokens_to_ids(self, token):
        return {'</think>': THINK_CLOSE}[token]


@pytest.fixture(scope='module')
def model():
    return tiny_model()


def rows(n):
    return [(str(i), f'Question {i}: what is {i} + {i}?') for i in range(n)]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def run(model, out, qrows, cap=8, batch_size=2, log=lambda *_: None, **kw):
    return G.generate_rows(model, FakeTokenizer(), qrows, pool='olympiadbench', half='dev', out=out, batch_size=batch_size,
                           card='CPU', cap=cap, log=log, **kw)


# --- loading ---

def fixture_rows(pool):
    """Synthetic rows whose ids split exactly as SPLIT_COUNTS says; AIME also gets rows below REREAD_MIN_PROBLEM."""
    dev, held = SPLIT_COUNTS[pool]
    out, n, i = [], {'dev': 0, 'heldout': 0}, 0
    while n['dev'] < dev or n['heldout'] < held:
        h = half_of(i)
        if n[h] < (dev if h == 'dev' else held):
            n[h] += 1
            out.append({'id': i, 'question': f'q{i}'} if pool == 'olympiadbench'
                       else {'ID': f'{i}', 'Question': f'q{i}', 'Problem Number': REREAD_MIN_PROBLEM + i % 6})
        i += 1
    if pool == 'aime':
        out += [{'ID': f'low-{k}', 'Question': 'low', 'Problem Number': k} for k in range(1, REREAD_MIN_PROBLEM)]
    return out


@pytest.mark.parametrize('pool,spec', [('olympiadbench', PRIMARY), ('aime', REREAD)])
@pytest.mark.parametrize('half', ['dev', 'heldout'])
def test_load_pool_returns_the_half_in_hash_order(pool, spec, half):
    seen = []

    def loader(repo, split, revision):
        seen.append((repo, split, revision))
        return fixture_rows(pool)

    got = G.load_pool(pool, half, loader=loader)
    assert seen == [(spec[0], spec[1], spec[2])]
    ids = [q for q, _ in got]
    assert len(ids) == SPLIT_COUNTS[pool][half == 'heldout']
    assert ids == hash_order(ids) and all(half_of(q) == half for q in ids)
    assert all(isinstance(q, str) and text == f'q{q}' for q, text in got)
    assert not any(q.startswith('low-') for q in ids)            # AIME rows below REREAD_MIN_PROBLEM are dropped


def test_load_pool_asserts_the_split_counts():
    with pytest.raises(ValueError, match='split'):
        G.load_pool('olympiadbench', 'dev', loader=lambda *a: fixture_rows('olympiadbench')[:-1])


# --- the prompt ---

def test_prompt_is_the_chat_template_with_thinking_on():
    tok = FakeTokenizer()
    ids = G.prompt_ids(tok, 'What is 2 + 2?')
    (conv, kw), = tok.calls
    assert conv == [{'role': 'user', 'content': 'What is 2 + 2?\n\n' + PROMPT_SUFFIX}]
    assert kw == dict(add_generation_prompt=True, enable_thinking=True, tokenize=True)
    assert ids == tok.apply_chat_template(conv, **kw)['input_ids']


def test_prompt_rejects_a_closed_think_block():
    tok = FakeTokenizer()
    tok.apply_chat_template = lambda conv, **kw: {'input_ids': [1, THINK_CLOSE, 4]}
    with pytest.raises(ValueError, match='</think>'):
        G.prompt_ids(tok, 'q')


# --- pure functions on constructed outputs ---

def test_trim_and_finish_kind():
    assert G.trim([5, 6, EOS, PAD, PAD], {EOS}) == ([5, 6, EOS], 'stop')
    assert G.trim([5, 6, 7], {EOS}) == ([5, 6, 7], 'length')
    assert G.trim([5, 9, 6, EOS], {EOS, 9}) == ([5, 9], 'stop')       # the first of any EOS id
    assert G.trim([5, 6, EOS], {EOS}) == ([5, 6, EOS], 'stop')        # an EOS as the cap-th token is a natural stop
    assert G.trim([], {EOS}) == ([], 'length')


def test_think_end_is_absolute_and_first():
    seq = [1, 7, 7, 8, THINK_CLOSE, 9, THINK_CLOSE]
    assert G.think_end(seq, THINK_CLOSE) == 4
    assert G.think_end(np.array(seq, dtype=np.int32), THINK_CLOSE) == 4
    assert G.think_end([1, 7, 8], THINK_CLOSE) is None


def test_eos_ids_union_tokenizer_and_generation_config():
    class M:
        generation_config = GenerationConfig(eos_token_id=[248044, EOS])
    assert G.eos_ids(FakeTokenizer(), M()) == [EOS, 248044]


# --- the sampling header ---

def test_sampling_header_asserts_and_prints_the_preset():
    gc = G.sampling_config(cap=100)
    head = G.sampling_header(gc)
    assert gc.do_sample is True and gc.max_new_tokens == 100
    for k, v in SAMPLING.items():
        assert f'{k}={v}' in head
    assert f'seed={SEED}' in head and 'do_sample=True' in head


@pytest.mark.parametrize('field,value', [('do_sample', False), ('temperature', 1.0), ('top_k', 50), ('top_p', 1.0)])
def test_sampling_header_raises_on_a_mismatch(field, value):
    gc = G.sampling_config(cap=100)
    setattr(gc, field, value)
    with pytest.raises(AssertionError, match=field):
        G.sampling_header(gc)


# --- batched generation ---

def test_left_padded_batch_equals_unbatched_greedy(model):
    tok = FakeTokenizer()
    prompts = [G.prompt_ids(tok, q) for q in ('a', 'a much longer question than the first one', 'mid length q')]
    assert len({len(p) for p in prompts}) == 3
    greedy = GenerationConfig(do_sample=False, max_new_tokens=24, pad_token_id=PAD, eos_token_id=[EOS])
    single = [G.batch_generate(model, [p], greedy)[0] for p in prompts]
    eos = single[0][5]                                   # a token row 0 emits mid-run, so stripping is exercised
    assert eos not in single[0][:5]
    greedy.eos_token_id = [eos]
    single = [G.trim(G.batch_generate(model, [p], greedy)[0], {eos}) for p in prompts]
    batch = [G.trim(g, {eos}) for g in G.batch_generate(model, prompts, greedy)]
    assert single[0][1] == 'stop' and len(single[0][0]) == 6
    assert batch == single


def test_same_seed_gives_same_tokens(model, tmp_path):
    a = run(model, tmp_path / 'a', rows(4))
    b = run(model, tmp_path / 'b', rows(4))
    for ra, rb in zip(a, b, strict=True):
        assert np.array_equal(np.load(tmp_path / 'a' / ra['tok']), np.load(tmp_path / 'b' / rb['tok']))
    torch.manual_seed(123)                               # the seed is set inside, whatever the global state was
    c = run(model, tmp_path / 'c', rows(4))
    assert [np.load(tmp_path / 'c' / r['tok']).tolist() for r in c] == [np.load(tmp_path / 'a' / r['tok']).tolist() for r in a]


def test_every_json_line_validates_and_matches_its_tokens(model, tmp_path):
    recs = run(model, tmp_path, rows(5), cap=8)
    lines = read_jsonl(tmp_path / 'gen' / 'olympiadbench-dev.jsonl')
    assert lines == recs and [r['id'] for r in lines] == [str(i) for i in range(5)]
    for rank, r in enumerate(lines):
        validate_gen(r)
        toks = np.load(tmp_path / r['tok'])
        assert toks.dtype == np.int32 and r['tok'] == f"gen/tok/olympiadbench-{r['id']}.npy"
        assert r['n_prompt'] + r['n_gen'] == len(toks) and r['n_gen'] <= 8
        assert toks[:r['n_prompt']].tolist() == G.prompt_ids(FakeTokenizer(), rows(5)[rank][1])
        assert PAD not in toks[:r['n_prompt']].tolist()
        assert r['finish_kind'] == ('stop' if toks[-1] == EOS else 'length')
        assert r['think_end'] == G.think_end(toks, THINK_CLOSE) and r['think_id'] == THINK_CLOSE
        assert r['repeat_cycle'] is (r['loop_at'] is not None)
        assert (r['rank'], r['batch'], r['batch_size'], r['seed']) == (rank, rank // 2, 2 if rank < 4 else 1, SEED)
        assert (r['card'], r['build'], r['hf_rev']) == ('CPU', f'{BUILD_LABEL} · CPU', HF_REV)
        assert r['dataset_rev'] == PRIMARY[2]


def test_loop_at_is_absolute(model, tmp_path, monkeypatch):
    monkeypatch.setattr(G, 'first_loop', lambda gen: 3)
    r, = run(model, tmp_path, rows(1), batch_size=1)
    assert r['repeat_cycle'] is True and r['loop_at'] == r['n_prompt'] + 3


def test_npy_is_written_before_its_json_line(model, tmp_path, monkeypatch):
    real, seen = G._append, []

    def spy(path, rec):
        assert (tmp_path / rec['tok']).exists()
        seen.append(rec['id'])
        real(path, rec)

    monkeypatch.setattr(G, '_append', spy)
    run(model, tmp_path, rows(3))
    assert seen == ['0', '1', '2']


def count_generate(monkeypatch):
    calls = []
    real = G.batch_generate

    def spy(model, prompts, *a, **kw):
        calls.append(len(prompts))
        return real(model, prompts, *a, **kw)

    monkeypatch.setattr(G, 'batch_generate', spy)
    return calls


def test_resume_skips_ids_and_keeps_batches_fixed(model, tmp_path, monkeypatch):
    fresh = run(model, tmp_path / 'fresh', rows(5))
    run(model, tmp_path / 'r', rows(5), stop=lambda recs: len(recs) >= 2)       # batch 0 only
    path = tmp_path / 'r' / 'gen' / 'olympiadbench-dev.jsonl'
    lines = read_jsonl(path)
    assert [r['id'] for r in lines] == ['0', '1']
    path.write_text(json.dumps(lines[0]) + '\n', encoding='utf-8')             # as if the session died mid-batch
    calls = count_generate(monkeypatch)
    recs = run(model, tmp_path / 'r', rows(5))
    assert calls == [2, 2, 1]                                                    # batch 0 again (one row missing), 1, 2
    assert [r['id'] for r in read_jsonl(path)] == ['0', '1', '2', '3', '4']
    assert [r['id'] for r in recs] == ['0', '1', '2', '3', '4']
    for r, f in zip(recs, fresh, strict=True):
        assert np.load(tmp_path / 'r' / r['tok']).tolist() == np.load(tmp_path / 'fresh' / f['tok']).tolist()
    calls.clear()
    run(model, tmp_path / 'r', rows(5))
    assert calls == [] and len(read_jsonl(path)) == 5


def test_stop_predicate_halts_after_a_batch(model, tmp_path, monkeypatch):
    calls, seen = count_generate(monkeypatch), []

    def stop(recs):
        seen.append(len(recs))
        return len(recs) >= 3

    recs = run(model, tmp_path, rows(8), stop=stop)
    assert calls == [2, 2] and len(recs) == 4 and seen == [0, 2, 4]


def test_stop_sees_resumed_records(model, tmp_path, monkeypatch):
    run(model, tmp_path, rows(4))
    calls = count_generate(monkeypatch)
    recs = run(model, tmp_path, rows(8), stop=lambda r: len(r) >= 4)
    assert calls == [] and len(recs) == 4


def test_sampling_reaches_generate(model, tmp_path, monkeypatch):
    a = run(model, tmp_path / 'a', rows(4))
    monkeypatch.setattr(G, 'SEED', SEED + 1)
    b = run(model, tmp_path / 'b', rows(4))
    assert any(np.load(tmp_path / 'a' / x['tok']).tolist() != np.load(tmp_path / 'b' / y['tok']).tolist()
               for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize('missing', [None, 99])
def test_a_missing_think_token_raises(model, tmp_path, missing):
    tok = FakeTokenizer()
    tok.unk_token_id = 99
    tok.convert_tokens_to_ids = lambda t: missing
    with pytest.raises(ValueError, match='</think>'):
        G.generate_rows(model, tok, rows(1), pool='olympiadbench', half='dev', out=tmp_path, batch_size=1, card='CPU',
                        cap=4, log=lambda *_: None)


@pytest.mark.parametrize('over', [dict(batch_size=1), dict(batch_size=4), dict(card='L4')])
def test_resume_refuses_another_batch_size_or_card(model, tmp_path, over):
    run(model, tmp_path, rows(2))
    kw = dict(batch_size=2, card='CPU') | over
    with pytest.raises(ValueError, match='resume.*fresh output directory'):
        G.generate_rows(model, FakeTokenizer(), rows(4), pool='olympiadbench', half='dev', out=tmp_path, cap=8,
                        log=lambda *_: None, **kw)


def test_a_final_partial_batch_records_its_real_size(model, tmp_path):
    logs = []
    recs = run(model, tmp_path, rows(3), log=logs.append)
    assert [(r['batch'], r['batch_size']) for r in recs] == [(0, 2), (0, 2), (1, 1)]
    assert any('batch_size=2' in line for line in logs)                         # the nominal size stays in the header


def test_pad_and_eos_travel_inside_the_generation_config(model, tmp_path, monkeypatch):
    seen = []
    real = model.generate

    def spy(*a, **kw):
        seen.append(kw)
        return real(*a, **kw)

    monkeypatch.setattr(model, 'generate', spy)
    run(model, tmp_path, rows(1), batch_size=1)
    kw, = seen
    assert not {'pad_token_id', 'eos_token_id'} & set(kw)
    assert kw['generation_config'].pad_token_id == PAD and kw['generation_config'].eos_token_id == [EOS]


# --- a torn last line ---

def test_resume_drops_a_torn_last_line_and_regenerates_its_batch(model, tmp_path, monkeypatch):
    fresh = run(model, tmp_path / 'fresh', rows(4))
    out = tmp_path / 'r'
    run(model, out, rows(4))
    path = out / 'gen' / 'olympiadbench-dev.jsonl'
    lines = path.read_text(encoding='utf-8').splitlines()
    path.write_text('\n'.join(lines[:3]) + '\n' + lines[3][:25], encoding='utf-8')   # row 3's line torn by a crash
    np.save(out / fresh[3]['tok'], np.array([1, 2, 3], dtype=np.int32))               # and its npy stale
    calls = count_generate(monkeypatch)
    recs = run(model, out, rows(4))
    assert calls == [2]                                                               # batch 1 again
    assert [r['id'] for r in read_jsonl(path)] == ['0', '1', '2', '3'] == [r['id'] for r in recs]
    for r, f in zip(recs, fresh, strict=True):
        assert np.load(out / r['tok']).tolist() == np.load(tmp_path / 'fresh' / f['tok']).tolist()


def test_a_bad_line_before_the_last_raises(model, tmp_path):
    run(model, tmp_path, rows(2))
    path = tmp_path / 'gen' / 'olympiadbench-dev.jsonl'
    a, b = path.read_text(encoding='utf-8').splitlines()
    path.write_text(a[:10] + '\n' + b + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='line 1 does not parse'):
        run(model, tmp_path, rows(2))


# --- held-out: stop at the Nth exercised row (plan C4.5) ---

def gen_rec(**kw):
    r = dict(finish_kind='stop', repeat_cycle=False, think_end=exercised_bound(W_RECENT))
    return r | kw


def test_exercised_is_c1():
    assert G.exercised(gen_rec(), W_RECENT)
    assert not G.exercised(gen_rec(think_end=exercised_bound(W_RECENT) - 1), W_RECENT)
    assert G.exercised(gen_rec(think_end=exercised_bound(W_RECENT_FALLBACK)), W_RECENT_FALLBACK)
    assert not G.exercised(gen_rec(finish_kind='length'), W_RECENT)
    assert not G.exercised(gen_rec(repeat_cycle=True), W_RECENT)
    assert not G.exercised(gen_rec(think_end=None), W_RECENT)


def test_until_exercised_counts_exercised_records():
    stop = G.until_exercised(2, W_RECENT)
    short = gen_rec(think_end=100)
    assert not stop([gen_rec(), short, short])
    assert stop([gen_rec(), short, gen_rec()])


def write_census(path, w_recent=W_RECENT, decision='keep-1024'):
    path.write_text(json.dumps(dict(rows=[], w_recent=w_recent, decision=decision, r=0.5, r_prime=None, gate_ids=[],
                                    reason='test')), encoding='utf-8')
    return str(path)


def cli(model, tmp_path, *args, **kw):
    logs = []
    code = G.main(['--pool', 'olympiadbench', '--out', str(tmp_path / 'out'), '--batch-size', '2', '--card', 'CPU', *args],
                  load_model=lambda device: (model, FakeTokenizer()), loader=lambda *a: fixture_rows('olympiadbench'),
                  cap=4, log=logs.append, **kw)
    return code, logs, read_records(tmp_path / 'out' / 'gen' / f"olympiadbench-{args[args.index('--half') + 1]}.jsonl")


def read_records(path):
    return read_jsonl(path) if path.exists() else []


def test_cli_until_exercised_stops_after_the_batch_holding_the_nth(model, tmp_path, monkeypatch):
    seen = []

    def fake_exercised(rec, w_recent):
        seen.append(w_recent)
        return rec['rank'] in (1, 2)

    monkeypatch.setattr(G, 'exercised', fake_exercised)
    code, logs, recs = cli(model, tmp_path, '--half', 'heldout', '--until-exercised', '2',
                           '--census-dev', write_census(tmp_path / 'census.json', W_RECENT_FALLBACK, 'fallback-512'))
    assert code == 0 and [r['rank'] for r in recs] == [0, 1, 2, 3]                # the 2nd is rank 2, in batch 1
    assert set(seen) == {W_RECENT_FALLBACK}
    assert any('2 exercised' in line for line in logs)


def test_cli_half_exhausted_exits_0_and_says_so(model, tmp_path, monkeypatch):
    monkeypatch.setattr(G, 'exercised', lambda rec, w: rec['rank'] == 0)
    code, logs, recs = cli(model, tmp_path, '--half', 'heldout', '--limit', '3', '--until-exercised', '2',
                           '--census-dev', write_census(tmp_path / 'census.json'))
    assert code == 0 and len(recs) == 3
    assert any('half exhausted' in line and '1 of 2' in line for line in logs)


def test_cli_refuses_a_census_that_stopped(model, tmp_path):
    code, logs, recs = cli(model, tmp_path, '--half', 'heldout', '--until-exercised', '40',
                           '--census-dev', write_census(tmp_path / 'census.json', None, 'stop'))
    assert code == STOP_EXIT and recs == [] and any('census' in line for line in logs)


def test_cli_needs_both_until_flags(model, tmp_path):
    with pytest.raises(SystemExit) as e:
        cli(model, tmp_path, '--half', 'heldout', '--until-exercised', '40')
    assert e.value.code == 2


def test_cli_without_until_generates_the_limit(model, tmp_path):
    code, logs, recs = cli(model, tmp_path, '--half', 'dev', '--limit', '3')
    assert code == 0 and [r['rank'] for r in recs] == [0, 1, 2]
