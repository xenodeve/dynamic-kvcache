"""#108: the long-context pool (LongBench v2 at 72K / 118K prompt tokens), its census, and its generation stages."""
import re

import numpy as np
import pytest

from phase1a import longctx as LC
from phase1a.constants import LONG_BINS, LONG_PER_BIN, LONG_T_MAX, LONG_TARGETS, LONGBENCH2, SPLIT_COUNTS
from phase1a.data import half_of, hash_order

# --- the pool -----------------------------------------------------------------------------------------------------------------

# THUDM/LongBench prompts/0shot.txt at 2e00731f8d0bff23dc4325161044d0ed8af94c1e, fetched with `gh api` (#108); no trailing
# newline
OFFICIAL_0SHOT = (
    'Please read the following text and answer the question below.\n\n<text>\n$DOC$\n</text>\n\n'
    'What is the correct answer to this question: $Q$\nChoices:\n(A) $C_A$\n(B) $C_B$\n(C) $C_C$\n(D) $C_D$\n\n'
    'Format your response as follows: "The correct answer is (insert answer here)".')


def test_the_pool_is_pinned_and_its_split_counted_from_the_real_ids():
    assert LONGBENCH2 == ('zai-org/LongBench-v2', 'train', '2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9', '_id')
    assert SPLIT_COUNTS['longbench2'] == (257, 246)
    assert SPLIT_COUNTS['olympiadbench'] == (342, 332) and SPLIT_COUNTS['aime'] == (189, 185)


def test_the_targets_bins_and_cap_are_108s():
    assert LONG_TARGETS == (72_000, 118_000) and LONG_T_MAX == 131_072 and LONG_PER_BIN == 9
    assert LONG_BINS == (('context', 64_000, 96_000, False), ('decision', 120_000, 131_072, True))


def test_the_template_is_longbench_v2s_official_0_shot_verbatim():
    assert LC.TEMPLATE == OFFICIAL_0SHOT
    assert LC.TEMPLATE_SOURCE == ('https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/'
                                  'prompts/0shot.txt')


class Trap(dict):
    """A held-out row: reading anything but its id fails the test."""

    def __getitem__(self, k):
        if k != '_id':
            raise AssertionError(f'held-out content read: {k}')
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        return self[k]

    def values(self):
        raise AssertionError('held-out content read')

    def items(self):
        raise AssertionError('held-out content read')


def item(i, ctx=None, q=None):
    return {'_id': i, 'question': q or f' question {i}? ', 'choice_A': ' a ', 'choice_B': 'b', 'choice_C': 'c',
            'choice_D': ' d', 'context': ctx if ctx is not None else f'  context of {i} ' * 3, 'answer': 'A'}


def fixture_rows():
    """Rows whose ids split as SPLIT_COUNTS['longbench2']; each held-out row is a Trap."""
    dev, held = SPLIT_COUNTS['longbench2']
    out, n, i = [], {'dev': 0, 'heldout': 0}, 0
    while n['dev'] < dev or n['heldout'] < held:
        qid = f'lb{i}'
        h = half_of(qid)
        if n[h] < (dev if h == 'dev' else held):
            n[h] += 1
            out.append(item(qid) if h == 'dev' else Trap(item(qid, ctx='HELDOUT ' * 4)))
        i += 1
    return out


def test_load_dev_yields_the_dev_rows_in_hash_order_and_reads_no_held_out_content():
    seen = []

    def loader(repo, split, revision):
        seen.append((repo, split, revision))
        return fixture_rows()

    got = LC.load_dev(loader=loader)
    assert seen == [LONGBENCH2[:3]]
    ids = [q for q, _ in got]
    assert len(ids) == 257 and ids == hash_order(ids) and all(half_of(q) == 'dev' for q in ids)
    assert all(it['_id'] == q for q, it in got)


def test_load_dev_refuses_a_split_that_is_not_the_pinned_one():
    rows = fixture_rows()
    with pytest.raises(ValueError, match='split'):
        LC.load_dev(loader=lambda *a: rows[:-1])


def test_the_held_out_half_is_refused():
    with pytest.raises(ValueError, match='held-out'):
        LC.load_pool('heldout', loader=lambda *a: fixture_rows())


class Tok:
    """A character tokenizer with Qwen's added-token behaviour: <S> and <E> are special (split by split_special_tokens),
    <think> and </think> are added but not special (never split); every text it tokenizes is recorded."""
    added = {'<S>': 1, '<E>': 2, '<think>': 3, '</think>': 4}
    special = {'<S>', '<E>'}
    added_tokens_decoder = {v: k for k, v in added.items()}

    def __init__(self):
        self.texts = []

    def apply_chat_template(self, conversation, add_generation_prompt, enable_thinking, tokenize):
        assert (add_generation_prompt, enable_thinking) == (True, True)
        assert [m['role'] for m in conversation] == ['user']            # no system prompt
        text = f"<S>user\n{conversation[0]['content']}<E>\n<S>assistant\n<think>\n"
        return {'input_ids': self(text)['input_ids']} if tokenize else text

    def __call__(self, text, add_special_tokens=False, split_special_tokens=False):
        assert add_special_tokens is False
        self.texts.append(text)
        keep = [t for t in self.added if not (split_special_tokens and t in self.special)]
        ids = []
        for part in re.split('(' + '|'.join(map(re.escape, keep)) + ')', text):
            ids += [self.added[part]] if part in keep else [100 + ord(c) for c in part]
        return {'input_ids': ids}

    def convert_tokens_to_ids(self, t):
        return self.added[t]


def enc(text):
    return Tok()(text)['input_ids']


def test_the_pieces_fill_the_template_as_pred_py_does_and_concatenate_to_the_whole_prompt():
    tok, it = Tok(), item('x', ctx='  The document.  ', q=' Why? ')
    pre, ctx, post = LC.pieces(tok, it)
    assert ctx == enc('The document.')                                  # .strip(), as pred.py line 93
    content = OFFICIAL_0SHOT.replace('$DOC$', 'The document.').replace('$Q$', 'Why?').replace('$C_A$', 'a') \
        .replace('$C_B$', 'b').replace('$C_C$', 'c').replace('$C_D$', 'd')
    whole = tok.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True,
                                    enable_thinking=True, tokenize=False)
    assert pre + ctx + post == enc(whole)


def test_a_special_token_string_in_the_document_is_split_into_text():
    pre, ctx, post = LC.pieces(Tok(), item('x', ctx='a <S>b<E> c'))
    assert 1 not in ctx and 2 not in ctx and ctx == [100 + ord(c) for c in 'a <S>b<E> c']


@pytest.mark.parametrize('ctx', ['a </think> b', 'a <think> b'])
def test_a_document_holding_an_added_token_that_does_not_split_is_excluded(ctx):
    with pytest.raises(LC.Excluded, match='added token'):
        LC.pieces(Tok(), item('x', ctx=ctx))


def test_a_question_holding_think_close_is_excluded():
    with pytest.raises(LC.Excluded, match='added token'):
        LC.pieces(Tok(), item('x', q='why </think> now'))


@pytest.mark.parametrize('n,want', [(131_072, 118_000), (118_000, 118_000), (117_999, 72_000), (72_000, 72_000),
                                    (71_999, None), (10, None)])
def test_the_target_is_118k_at_or_over_118k_else_72k_at_or_over_72k_else_excluded(n, want):
    assert LC.target_of(n) == want


@pytest.mark.parametrize('target', [40, 41, 57])
def test_the_middle_cut_keeps_the_template_and_question_and_the_contexts_head_and_tail(target):
    pre, post = [1, 7, 7], [9, 9, 2, 5]
    ctx = list(range(1000, 1100))
    ids = LC.truncate(pre, ctx, post, target)
    keep = target - len(pre) - len(post)
    head = keep // 2
    tail = keep - head                                                  # pred.py's -max_len//2: the tail takes the odd one
    assert len(ids) == target
    assert ids[:len(pre)] == pre and ids[-len(post):] == post
    assert ids[len(pre):len(pre) + head] == ctx[:head]
    assert ids[len(pre) + head:-len(post)] == ctx[-tail:]
    assert tail - head == keep % 2


def test_no_cut_when_the_prompt_is_exactly_the_target_and_a_short_one_is_refused():
    pre, ctx, post = [1], [5, 6, 7], [2]
    assert LC.truncate(pre, ctx, post, 5) == [1, 5, 6, 7, 2]
    with pytest.raises(ValueError, match='shorter'):
        LC.truncate(pre, ctx, post, 6)


def test_long_prompts_assign_each_row_its_target_and_log_the_exclusions():
    rows = [('a', item('a', ctx='x' * 300)), ('b', item('b', ctx='y' * 120)), ('c', item('c', ctx='z')),
            ('d', item('d', ctx='bad </think>'))]
    pre, _, post = LC.pieces(Tok(), item('a', ctx='x'))
    fixed = len(pre) + len(post)
    targets = (fixed + 100, fixed + 250)
    logs = []
    got = list(LC.long_prompts(Tok(), rows, log=logs.append, targets=targets))
    assert [(q, t, len(ids)) for q, t, ids in got] == [('a', targets[1], targets[1]), ('b', targets[0], targets[0])]
    assert any("'c'" in m and 'shorter' in m for m in logs) and any("'d'" in m and 'added token' in m for m in logs)


def test_long_prompts_tokenize_no_held_out_row():
    tok = Tok()
    rows = LC.load_dev(loader=lambda *a: fixture_rows())
    list(LC.long_prompts(tok, rows[:5], log=lambda *_: None, targets=(10 ** 9,)))   # tokenized, then too short
    assert tok.texts and not any('HELDOUT' in t for t in tok.texts)


def test_the_setup_check_compares_the_pieces_with_the_whole_prompt_and_skips_special_token_documents():
    rows = [('s', item('s', ctx='has <S> in it')), ('a', item('a')), ('b', item('b'))]
    assert LC.check_pieces(Tok(), rows) == 2
    with pytest.raises(AssertionError, match='fewer than 2'):
        LC.check_pieces(Tok(), rows[:2])

    class Off(Tok):                                                 # a tokenizer whose pieces do not concatenate
        def apply_chat_template(self, conversation, **kw):
            out = super().apply_chat_template(conversation, **kw)
            return {'input_ids': out['input_ids'][1:]} if kw['tokenize'] else out

    with pytest.raises(AssertionError, match='a: the token pieces'):
        LC.check_pieces(Off(), rows)


def test_generate_and_census_leave_the_long_pool_to_longctx():
    from phase1a import census, generate
    with pytest.raises(ValueError, match='longctx'):
        generate.load_pool('longbench2', 'dev', loader=lambda *a: fixture_rows())
    for main in (generate.main, census.main):
        with pytest.raises(SystemExit):
            main(['--pool', 'longbench2', '--half', 'dev', '--out', 'x', '--gen', 'y', '--batch-size', '1', '--card', 'c'])



# --- the census ---------------------------------------------------------------------------------------------------------------

THINK = 7


def rec(qid, rank, target, think, *, finish='stop', loop=False, extra=10):
    """A generation record of `target` prompt tokens whose </think> is `think` tokens into the generation (None: none)."""
    te = None if think is None else target + think
    n_gen = (think or 0) + extra
    return dict(pool='longbench2', id=qid, half='dev', rank=rank, n_prompt=target, n_gen=n_gen, finish_kind=finish,
                think_end=te, repeat_cycle=loop, loop_at=None, batch=rank, batch_size=1, seed=1, card='A100', build='b',
                seconds=1.0, tok=f'gen/tok/longbench2-{qid}.npy', hf_rev='r', dataset_rev=LONGBENCH2[2],
                transformers='t', think_id=THINK)


def tokens(r):
    t = np.zeros(r['n_prompt'] + r['n_gen'], dtype=np.int32)
    if r['think_end'] is not None:
        t[r['think_end']] = THINK
    return t


@pytest.mark.parametrize('T,want', [(63_999, None), (64_000, 'context'), (95_999, 'context'), (96_000, None),
                                    (119_999, None), (120_000, 'decision'), (131_072, 'decision'), (131_073, None)])
def test_the_bin_edges(T, want):
    assert LC.long_bin(T) == want


def test_the_gate_needs_the_exercised_conditions_and_the_whole_window_in_the_generation():
    assert LC.gated(rec('a', 0, 118_000, 512))
    assert not LC.gated(rec('a', 0, 118_000, 511))                      # the window would reach into the prompt
    assert not LC.gated(rec('a', 0, 118_000, 5_000, finish='length'))
    assert not LC.gated(rec('a', 0, 118_000, 5_000, loop=True))
    assert not LC.gated(rec('a', 0, 118_000, None))


def _census(by_target):
    return LC.build_census(by_target, tokens)


def test_the_registered_rows_are_the_first_9_gated_rows_of_each_bin_in_hash_order():
    dec = [rec(f'd{i}', i, 118_000, 2_000 + i) for i in range(12)]
    dec[1] = rec('d1', 1, 118_000, 300)                                 # window in the prompt: not gated
    dec[3] = rec('d3', 3, 118_000, 1_000)                               # T 119,000: outside both bins
    dec[4] = rec('d4', 4, 118_000, 5_000, finish='length')
    ctx = [rec(f'c{i}', i, 72_000, 600 + i) for i in range(11)]
    ctx[0] = rec('c0', 0, 72_000, 24_000)                               # T 96,000: outside both bins
    cen = _census({118_000: dec, 72_000: ctx})
    want_dec = ['d0', 'd2'] + [f'd{i}' for i in range(5, 12)]
    want_ctx = [f'c{i}' for i in range(1, 10)]
    assert cen['gate_ids'] == want_dec + want_ctx
    by = {r['id']: r for r in cen['rows']}
    assert by['d1']['stratum'] != 'gate' and by['d1']['window_start'] is None
    assert by['d0']['stratum'] == 'gate' and (by['d0']['window_start'], by['d0']['window_end']) == (119_488, 120_000)
    assert cen['w_recent'] == 1024 and cen['decision'] == 'long'
    from phase1a import schema
    schema.validate_census(cen)


def test_a_row_in_the_other_targets_bin_is_not_registered():
    ctx = [rec('c0', 0, 72_000, 50_000)]                                # T 122,000: the decision bin, from the 72K target
    cen = _census({72_000: ctx, 118_000: [rec('d0', 0, 118_000, 2_500)]})
    assert cen['gate_ids'] == ['d0']


def test_a_gap_in_a_targets_hash_order_or_a_prompt_off_its_target_is_refused():
    with pytest.raises(ValueError, match='gap'):
        _census({118_000: [rec('d0', 0, 118_000, 2_000), rec('d2', 2, 118_000, 2_000)]})
    with pytest.raises(ValueError, match='target'):
        _census({118_000: [rec('d0', 0, 117_999, 2_000)]})


def test_fewer_than_9_in_a_bin_registers_what_there_is_and_says_so():
    cen = _census({118_000: [rec('d0', 0, 118_000, 2_000)], 72_000: []})
    assert cen['gate_ids'] == ['d0'] and 'decision 1 of 9' in cen['reason'] and 'context 0 of 9' in cen['reason']


# --- the generation stages (#108 part 5) --------------------------------------------------------------------------------------

class GenModel:
    class generation_config:
        eos_token_id = 2


class GenTok(Tok):
    eos_token_id, pad_token_id = 2, 0

    def convert_tokens_to_ids(self, t):
        return {'</think>': THINK}[t]


def doc_for(target):
    """A document long enough for `target` and short of the next one (the Tok is one id per character)."""
    return 'x' * (target + 500)


def fake_generate(think_of, calls):
    """A batch_generate stand-in: row with prompt length n gets `think_of[id]` tokens of thought, </think>, an answer, EOS;
    None: capped inside <think>. Records (ids by prompt, gc.max_new_tokens, gc.prefill_chunk_size)."""
    def gen(model, prompts, gc):
        calls.append((len(prompts), gc.max_new_tokens, gc.prefill_chunk_size, [len(p) for p in prompts]))
        out = []
        for p in prompts:
            k = think_of[p[-1]]                           # the row's tag: its last prompt id (see gen_env)
            fill = np.random.default_rng(p[-1]).integers(20, 60_000, size=gc.max_new_tokens if k is None else k).tolist()
            out.append(fill if k is None else fill + [THINK, 6, 2])      # random ids: no loop for first_loop to find
        return out
    return gen


def tagged(rows_spec):
    """[(id, target, think)] -> load_dev-shaped rows and {tag: think}; each row's prompt ends in a unique tag id."""
    rows, think_of = [], {}
    for qid, target, think in rows_spec:
        rows.append((qid, item(qid, ctx=doc_for(target))))
        think_of[qid] = think
    return rows, think_of


@pytest.fixture
def gen_env(monkeypatch):
    """generate.batch_generate faked; each prompt's last id is replaced by a per-row tag the fake reads its think length from."""
    from phase1a import generate
    calls, state = [], {}

    def run(rows_spec):
        rows, think_of = tagged(rows_spec)
        tags = {qid: 10_000 + j for j, (qid, _, _) in enumerate(rows_spec)}
        real = LC.long_prompts

        def long_prompts(tok, rows_, log=print, targets=LONG_TARGETS):
            for qid, t, ids in real(tok, rows_, log=log, targets=targets):
                yield qid, t, ids[:-1] + [tags[qid]]
        monkeypatch.setattr(LC, 'long_prompts', long_prompts)
        monkeypatch.setattr(generate, 'batch_generate',
                            fake_generate({tags[q]: k for q, k in think_of.items()}, calls))
        state['rows'] = rows
        return rows
    return run, calls


def test_the_pilot_generates_the_first_6_rows_at_118k_with_the_cap_to_131072_and_prints_its_summary(gen_env, tmp_path, capsys):
    run, calls = gen_env
    spec = [('a', 118_000, 3_000), ('b', 72_000, 1_000), ('c', 118_000, 200), ('d', 118_000, None),
            ('e', 118_000, 9_000), ('f', 118_000, 1_200), ('g', 118_000, 2_100), ('h', 118_000, 2_200)]
    rows = run(spec)
    recs = LC.run_pilot(GenModel(), GenTok(), rows, out=tmp_path, batch_size=6, card='A100')
    assert [r['id'] for r in recs] == ['a', 'c', 'd', 'e', 'f', 'g']                 # 6 rows of the 118K target, hash order
    assert calls == [(6, 131_072 - 118_000, LC.GEN_PREFILL_CHUNK, [118_000] * 6)]
    out = capsys.readouterr().out
    assert "a n_prompt 118000 think 3000 finish stop loop no gate yes bin decision" in out
    assert "c n_prompt 118000 think 200 finish stop loop no gate no bin -" in out      # the window reaches the prompt
    assert "d n_prompt 118000 think capped finish length loop no gate no bin -" in out
    assert "gate rate 4 / 6; think length median 2100, max 9000 (of 5 rows that closed </think>)" in out
    assert (tmp_path / 'pilot-summary.txt').read_text(encoding='utf-8').strip().splitlines()[-1] in out


def test_gen_runs_each_target_until_9_gated_rows_land_in_its_bin_with_the_cap_long_bound(gen_env, tmp_path):
    run, calls = gen_env
    dec = [(f'd{i}', 118_000, 300 if i == 1 else 2_500) for i in range(14)]          # d1 not gated
    ctx = [(f'c{i}', 72_000, 1_000) for i in range(12)]
    rows = run(dec + ctx)
    LC.run_gen(GenModel(), GenTok(), rows, out=tmp_path, batch_size=2, card='A100', cap_long=20_000)
    got = {t: [r['id'] for r in LC.read_target(tmp_path, t)] for t in LONG_TARGETS}
    assert got[118_000] == [f'd{i}' for i in range(10)]                               # 9 gated in the decision bin
    assert got[72_000] == [f'c{i}' for i in range(10)]                                # 5 batches of 2: the 9th lands in the 5th
    assert {c[1] for c in calls if c[3][0] == 118_000} == {131_072 - 118_000}         # min(CAP_LONG, 131,072 - n_prompt)
    assert {c[1] for c in calls if c[3][0] == 72_000} == {20_000}
    cen = LC.build_census({t: LC.read_target(tmp_path, t) for t in LONG_TARGETS}, lambda r: np.load(r['tok']))
    assert len(cen['gate_ids']) == 18


def test_gen_refuses_a_missing_or_empty_cap_long_before_any_model_load(tmp_path):
    loaded = []
    base = ['gen', '--model', 'm', '--out', str(tmp_path), '--card', 'A100', '--batch-size', '2']
    for extra in ([], ['--cap-long', ''], ['--cap-long', '0']):
        with pytest.raises(SystemExit) as e:
            LC.main(base + extra, load_model=lambda *a: loaded.append(1))
        assert e.value.code not in (0, None)
    assert loaded == []


def test_gen_refuses_a_batch_whose_derived_peak_does_not_fit_the_card(tmp_path):
    loaded = []
    argv = ['gen', '--model', 'm', '--out', str(tmp_path), '--card', 'A100', '--batch-size', '12', '--cap-long', '9000',
            '--card-gib', '80']
    with pytest.raises(SystemExit, match='does not fit'):
        LC.main(argv, load_model=lambda *a: loaded.append(1) or (GenModel(), GenTok()), loader=lambda *a: fixture_rows(),
                weights_bytes=lambda m: 8 * 2 ** 30)


def test_the_census_cli_writes_the_long_census(gen_env, tmp_path, capsys):
    run, _ = gen_env
    rows = run([(f'd{i}', 118_000, 2_500) for i in range(9)])
    LC.run_gen(GenModel(), GenTok(), rows, out=tmp_path / 'gen-long', batch_size=3, card='A100', cap_long=5_000)
    assert LC.main(['census', '--gen-long', str(tmp_path / 'gen-long'), '--out', str(tmp_path / 'census')]) == 0
    import json
    cen = json.loads((tmp_path / 'census' / 'longbench2-dev.json').read_text(encoding='utf-8'))
    assert cen['gate_ids'] == [f'd{i}' for i in range(9)] and cen['decision'] == 'long'
    assert 'decision 9 of 9' in capsys.readouterr().out


def test_a_target_selector_restricts_generation_to_that_target(gen_env, tmp_path):
    run, calls = gen_env
    rows = run([(f'd{i}', 118_000, 2_500) for i in range(3)] + [(f'c{i}', 72_000, 1_000) for i in range(3)])
    LC.run_gen(GenModel(), GenTok(), rows, out=tmp_path, batch_size=3, card='A100', cap_long=5_000, targets=(72_000,))
    assert [r['id'] for r in LC.read_target(tmp_path, 72_000)] == ['c0', 'c1', 'c2']
    assert LC.read_target(tmp_path, 118_000) == [] and not (tmp_path / 't118000').exists()
    assert {c[3][0] for c in calls} == {72_000}


def test_the_target_option_takes_a_long_target_only(tmp_path):
    base = ['gen', '--model', 'm', '--out', str(tmp_path), '--card', 'A100', '--batch-size', '2', '--cap-long', '9000']
    with pytest.raises(SystemExit):
        LC.main(base + ['--target', '50000'], load_model=lambda *a: pytest.fail('loaded'))
    seen = {}
    LC.main(base + ['--target', '118000'], load_model=lambda *a: (GenModel(), GenTok()), loader=lambda *a: fixture_rows(),
            run=lambda *a, **kw: seen.update(kw))
    assert seen['targets'] == (118_000,)
    LC.main(base, load_model=lambda *a: (GenModel(), GenTok()), loader=lambda *a: fixture_rows(),
            run=lambda *a, **kw: seen.update(kw))
    assert seen['targets'] == LONG_TARGETS                               # unset: both


def test_the_census_cli_reads_each_targets_stage_folder(gen_env, tmp_path):
    run, _ = gen_env
    rows = run([(f'd{i}', 118_000, 2_500) for i in range(9)] + [(f'c{i}', 72_000, 1_000) for i in range(9)])
    for t, d in ((118_000, 'gen-long-118'), (72_000, 'gen-long-72')):
        LC.run_gen(GenModel(), GenTok(), rows, out=tmp_path / d, batch_size=9, card='A100', cap_long=5_000, targets=(t,))
    assert LC.main(['census', '--gen-long', str(tmp_path / 'gen-long-118'), str(tmp_path / 'gen-long-72'), '--out',
                    str(tmp_path / 'census')]) == 0
    import json
    cen = json.loads((tmp_path / 'census' / 'longbench2-dev.json').read_text(encoding='utf-8'))
    assert cen['gate_ids'] == [f'd{i}' for i in range(9)] + [f'c{i}' for i in range(9)]


# --- #121: the held-out half, for #121's stages only ----------------------------------------------------------------------

def ids_of(half, n, prefix='h'):
    """n ids whose hash puts them in `half`, in a stable order."""
    out, i = [], 0
    while len(out) < n:
        if half_of(f'{prefix}{i}') == half:
            out.append(f'{prefix}{i}')
        i += 1
    return out


def fixture_rows_heldout():
    """fixture_rows mirrored: each development row is a Trap, so a held-out load reads no development content."""
    out = []
    for r in fixture_rows():
        qid = dict.__getitem__(r, '_id')
        out.append(Trap(item(qid, ctx='DEV ' * 4)) if half_of(qid) == 'dev' else item(qid))
    return out


def test_121_is_the_one_registration_that_opens_longbench2s_held_out_half():
    from phase1a import constants
    assert constants.LONG_HELDOUT_ISSUE == 121
    got = LC.load_pool('heldout', loader=lambda *a: fixture_rows_heldout(), heldout_issue=121)
    ids = [q for q, _ in got]
    assert len(ids) == SPLIT_COUNTS['longbench2'][1] and ids == hash_order(ids) and all(half_of(q) == 'heldout' for q in ids)
    for issue in (None, 113, 0):
        with pytest.raises(ValueError, match='held-out'):
            LC.load_pool('heldout', loader=lambda *a: fixture_rows_heldout(), heldout_issue=issue)
    with pytest.raises(ValueError, match='#121'):                      # the registration opens held-out, never dev
        LC.load_pool('dev', loader=lambda *a: fixture_rows(), heldout_issue=121)


def test_a_dev_stage_cannot_read_the_held_out_half(tmp_path):
    loaded = []
    base = ['gen', '--model', 'm', '--out', str(tmp_path), '--card', 'A100', '--batch-size', '2', '--cap-long', '9000']
    for extra in (['--half', 'heldout'], ['--half', 'heldout', '--heldout-issue', '113'], ['--heldout-issue', '121']):
        with pytest.raises(SystemExit):
            LC.main(base + extra, load_model=lambda *a: loaded.append(1))
    assert loaded == []                                                # refused before the model or the data loads
    seen = {}
    LC.main(base, load_model=lambda *a: (GenModel(), GenTok()), loader=lambda *a: fixture_rows(),
            run=lambda m, t, rows, **kw: seen.update(kw, rows=rows))
    assert seen['half'] == 'dev' and all(half_of(q) == 'dev' for q, _ in seen['rows'])     # a dev stage: dev rows only
    LC.main(base + ['--half', 'heldout', '--heldout-issue', '121'], load_model=lambda *a: (GenModel(), GenTok()),
            loader=lambda *a: fixture_rows_heldout(), run=lambda m, t, rows, **kw: seen.update(kw, rows=rows))
    assert seen['half'] == 'heldout' and all(half_of(q) == 'heldout' for q, _ in seen['rows'])


def test_held_out_generation_and_census_are_written_apart_and_a_dev_census_does_not_see_them(gen_env, tmp_path, capsys):
    run, _ = gen_env
    dec, ctx = ids_of('heldout', 9, 'hd'), ids_of('heldout', 9, 'hc')
    rows = run([(q, 118_000, 2_500) for q in dec] + [(q, 72_000, 1_000) for q in ctx])
    for t, d in ((118_000, 'gen-long-118-ho'), (72_000, 'gen-long-72-ho')):
        LC.run_gen(GenModel(), GenTok(), rows, out=tmp_path / d, batch_size=9, card='A100', cap_long=5_000, targets=(t,),
                   half='heldout')
        assert (tmp_path / d / f't{t}' / 'gen' / 'longbench2-heldout.jsonl').exists()
        assert LC.read_target(tmp_path / d, t) == [] and len(LC.read_target(tmp_path / d, t, 'heldout')) == 9
    folders = [str(tmp_path / 'gen-long-118-ho'), str(tmp_path / 'gen-long-72-ho')]
    with pytest.raises(SystemExit):                                    # a held-out census needs the registration
        LC.main(['census', '--gen-long', *folders, '--out', str(tmp_path / 'c0'), '--half', 'heldout'])
    assert LC.main(['census', '--gen-long', *folders, '--out', str(tmp_path / 'c'), '--half', 'heldout',
                    '--heldout-issue', '121']) == 0
    import json
    cen = json.loads((tmp_path / 'c' / 'longbench2-heldout.json').read_text(encoding='utf-8'))
    assert cen['gate_ids'] == dec + ctx and {r['half'] for r in cen['rows']} == {'heldout'}
    assert LC.main(['census', '--gen-long', *folders, '--out', str(tmp_path / 'd')]) == 0    # dev: sees no held-out row
    assert json.loads((tmp_path / 'd' / 'longbench2-dev.json').read_text(encoding='utf-8'))['rows'] == []


def test_generation_refuses_a_row_of_the_other_half(gen_env, tmp_path):
    run, _ = gen_env
    rows = run([(q, 118_000, 2_500) for q in ids_of('dev', 2, 'x')])
    with pytest.raises(ValueError, match='half'):
        LC.run_gen(GenModel(), GenTok(), rows, out=tmp_path, batch_size=2, card='A100', cap_long=5_000, targets=(118_000,),
                   half='heldout')
    with pytest.raises(ValueError, match='half'):
        LC.build_census({118_000: [dict(id=ids_of('dev', 1, 'y')[0], half='heldout')]}, lambda r: None, half='heldout')
