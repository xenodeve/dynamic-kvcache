"""#108: the long-context pool (LongBench v2 at 72K / 118K prompt tokens), its census, and its generation stages."""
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
        ids, i = [], 0
        while i < len(text):
            hit = next((t for t in self.added if text.startswith(t, i)
                        and not (split_special_tokens and t in self.special)), None)
            if hit:
                ids.append(self.added[hit])
                i += len(hit)
            else:
                ids.append(100 + ord(text[i]))
                i += 1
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

