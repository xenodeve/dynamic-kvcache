"""#137: RULER task accuracy with free-running decode (E1, E2, E3, A16), the rule registered on #137 (c7452164668) and its
Amendment 1 (c7452224931). CPU only: the tiny model, a word-level fake tokenizer, synthetic parquet rows; no network."""
import json
import math
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from phase1a import ablation, arms, constants, ruler
from phase1a.replay import Stop
from phase1a.tiny import tiny_model

LAY = dict(P=16, sink=16, w_recent=64, M=3)        # small, so a ~300-token tiny row has eligible pages
KS, NEW = 32, 8                                    # K and max_new at the tiny scale: K + max_new <= w_recent


class WordTok:
    """Word-level: one token per whitespace-separated word, ids from a stable
    hash into the tiny vocabulary; decode joins the words seen (an unseen id decodes to w<id>)."""

    def __init__(self):
        self.words = {}

    def _id(self, w):
        i = 1 + sum(ord(c) * (j + 1) for j, c in enumerate(w)) % 500
        self.words.setdefault(i, w)
        return i

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ms = list(re.finditer(r'\S+', text))
        ids, offs = [self._id(m.group()) for m in ms], [m.span() for m in ms]
        return dict(input_ids=ids, offset_mapping=offs) if return_offsets_mapping else dict(input_ids=ids)

    def decode(self, ids, skip_special_tokens=True):
        return ' '.join(self.words.get(int(i), f'w{int(i)}') for i in ids)

    def convert_tokens_to_ids(self, t):
        return 511


def _niah(n_words=280, key='alpha', value='1234567'):
    hay = ' '.join(f'h{i % 37}' for i in range(n_words))
    return (f'Some text {hay} One of the special magic numbers for {key} is: {value} . more {hay[:40]}\n'
            f'What is the special magic number for {key} mentioned in the provided text? The special magic number for '
            f'{key} mentioned in the provided text is')


def _vt(n_words=280):
    hay = ' '.join(f'g{i % 41}' for i in range(n_words))
    ex = 'Memorize VAR A = 1 .\n\nQuestion: Find all variables that are assigned the value 1 in the text above. Answer: A\n\n'
    return (ex + f'Memorize {hay} VAR B = 7 VAR C = VAR B\n\nQuestion: Find all variables that are assigned the value 7 in '
            'the text above. Answer: According to the chain(s) of variable assignment in the text above, 2 variables are '
            'assigned the value 7, they are:')


@pytest.fixture(scope='module')
def model():
    return tiny_model(seed=7)


def _ids(text, task='niah_single_2', k=KS):
    return ruler.encode(WordTok(), text, task, k=k)


# --- the free-running decode (arms.free_decode) ---------------------------------------------------------------------------

def test_free_running_e1_equals_greedy_generate(model):
    ids, _, n = _ids(_niah())
    pre = arms.prefill(model, ids, n - KS)
    gen, stop, _ = arms.free_decode(model, pre, ids[n - KS:], arms.ARMS['E1'], max_new=NEW, eos=(), **LAY)
    want = model.generate(input_ids=ids[None], attention_mask=torch.ones_like(ids[None]), do_sample=False,
                          max_new_tokens=NEW, pad_token_id=0, eos_token_id=None)[0, n:]
    assert stop == 'max_new' and gen == want.tolist()


@pytest.mark.parametrize('name', ['E1', 'E2', 'E3', 'A16', 'SFA16'])
def test_each_step_is_the_teacher_forced_decode_of_the_arms_own_tokens(model, name):
    # the prompt tail teacher-forced through the arm, then each generated token is the argmax after the arm's own previous
    # tokens: arms.decode over tail + gen[:-1] gives the same logits, and its argmax past the tail is gen
    ids, _, n = _ids(_niah())
    pre = arms.prefill(model, ids, n - KS)
    arm, att = ablation._arm(name)
    m = ablation.budget(name, n + NEW, LAY['w_recent'], P=LAY['P'], sink=LAY['sink'], M=LAY['M'])
    lay = {**LAY, 'M': m}
    gen, _, res = arms.free_decode(model, pre, ids[n - KS:], arm, max_new=NEW, eos=(), attention=att, **lay)
    seq = torch.cat([ids, torch.tensor(gen[:-1], dtype=ids.dtype)])
    tf = arms.decode(model, pre, seq, KS + len(gen) - 1, arm, attention=att, **lay)
    assert torch.allclose(res.logits, tf.logits, atol=1e-5)
    assert tf.logits[KS - 1:].argmax(-1).tolist() == gen


def test_free_decode_stops_at_an_eos_id(model):
    ids, _, n = _ids(_niah())
    pre = arms.prefill(model, ids, n - KS)
    gen, _, _ = arms.free_decode(model, pre, ids[n - KS:], arms.ARMS['E1'], max_new=NEW, eos=(), **LAY)
    got, stop, _ = arms.free_decode(model, pre, ids[n - KS:], arms.ARMS['E1'], max_new=NEW, eos=(gen[2],), **LAY)
    assert stop == 'eos' and got == gen[:gen.index(gen[2]) + 1]


def test_free_decode_refuses_a_window_longer_than_w_recent(model):
    ids, _, n = _ids(_niah())
    pre = arms.prefill(model, ids, n - KS)
    with pytest.raises(ValueError, match='W_recent'):
        arms.free_decode(model, pre, ids[n - KS:], arms.ARMS['E1'], max_new=LAY['w_recent'] - KS + 1, eos=(), **LAY)


# --- the rows: the question suffix, K, the score -----------------------------------------------------------------------------

def test_k_is_the_measured_longest_question_suffix():
    # measured with the Qwen3.5-4B tokenizer (rev 851bf6e) over all 500 rows of the 4 splits in both sets: niah_multikey_3's
    # uuid question, 98 tokens; the suffix starts at the last question marker (vt's first one is its one-shot example)
    assert ruler.K == 110 and ruler.K + ruler.MAX_NEW_PILOT * ruler.RERUN <= constants.W_RECENT


def test_the_suffix_starts_at_the_last_question_marker():
    t = _vt()
    b = ruler.question_start(t, 'vt')
    assert b == t.rfind('Question: Find all variables') and t.count('Question: Find all variables') == 2
    assert ruler.question_start(_niah(), 'niah_multikey_3') == _niah().rfind('What is the special magic')
    with pytest.raises(ValueError, match='marker'):
        ruler.question_start(_niah().replace('What is', 'Which is'), 'niah_single_2')
    with pytest.raises(ValueError, match='marker'):
        ruler.question_start(_niah() + '\nWhat is the special magic x', 'niah_single_2')   # two questions: refused


def test_chat_strings_are_qwen35s_non_thinking_template():
    # Qwen3.5-4B's apply_chat_template(add_generation_prompt=True, enable_thinking=False), checked against rev 851bf6e
    assert ruler.CHAT_PRE == '<|im_start|>user\n'
    assert ruler.CHAT_POST == '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


@pytest.mark.parametrize('task, make, answer', [('niah_single_2', _niah, 'The special magic number for alpha'),
                                                ('vt', _vt, 'Answer: According to the chain')])
def test_chat_puts_the_question_in_the_user_turn_and_the_answer_prefix_after_the_empty_think(task, make, answer):
    t = make()
    c = ruler.chat(t, task)
    a = t.rfind(answer)
    assert c == ruler.CHAT_PRE + t[:a].rstrip() + ruler.CHAT_POST + t[a:]


def test_encode_counts_the_suffix_tokens_and_refuses_one_longer_than_k():
    tok = WordTok()
    t = _niah()
    c = ruler.chat(t, 'niah_single_2')
    ids, k_row, n = ruler.encode(tok, t, 'niah_single_2', k=KS)
    assert n == len(ids) == len(tok(c)['input_ids'])
    assert k_row == len(tok(c[ruler.question_start(c, 'niah_single_2'):])['input_ids'])
    with pytest.raises(ValueError, match='longer than K'):
        ruler.encode(tok, t, 'niah_single_2', k=k_row - 1)


@pytest.mark.parametrize('pred, refs, want', [
    ('The number is 8290770.', ['8290770'], 1.0), ('no', ['8290770'], 0.0),
    (' SGM ljp bdm', ['SGM', 'LJP', 'BDM', 'EEA', 'NSM'], 0.6), ('A b C', ['a', 'B', 'c'], 1.0)])
def test_string_match_all(pred, refs, want):
    assert ruler.score(pred, refs) == pytest.approx(want)
    assert ruler.correct(ruler.score(pred, refs)) == (want == 1.0)     # an item is right only when every reference is found


def _parquet(tmp_path, n_rows, task='niah_single_2'):
    f = tmp_path / f'{task}.parquet'
    pq.write_table(pa.table(dict(index=list(range(n_rows)), input=[_niah(60 + i) for i in range(n_rows)],
                                 outputs=[[str(1000 + i)] for i in range(n_rows)], length=[0] * n_rows)), f)
    return f


def test_load_split_reads_the_rows_in_index_order(tmp_path):
    f = _parquet(tmp_path, 6)
    rows = ruler.load_split(65536, 'niah_single_2', path_of=lambda L, task: f)
    assert [r['index'] for r in rows] == list(range(6)) and rows[3]['outputs'] == ['1003']


def test_pilot_rows_are_400_to_403_or_the_last_four_logged():
    logged = []
    assert ruler.pilot_rows(500, log=logged.append) == (400, 401, 402, 403) and not logged
    assert ruler.pilot_rows(404, log=logged.append) == (400, 401, 402, 403) and not logged
    assert ruler.pilot_rows(403, log=logged.append) == (399, 400, 401, 402) and 'last 4' in logged[0]
    with pytest.raises(ValueError, match='overlap'):
        ruler.pilot_rows(ruler.SMOKE_ROWS[-1] + 4)             # a fallback must never reach the main or smoke rows
    assert ruler.pilot_rows(ruler.SMOKE_ROWS[-1] + 5)[0] == ruler.SMOKE_ROWS[-1] + 1


def test_the_smoke_pilot_and_main_rows_are_disjoint():
    main = set(range(ruler.MAIN_MAX_N))
    pilot, smoke = set(range(400, 500)), set(ruler.SMOKE_ROWS)
    assert not main & smoke and not main & pilot and not smoke & pilot
    assert ruler.N_MAIN == 12 and ruler.N_MAIN <= ruler.MAIN_MAX_N


def test_the_pinned_sets():
    assert set(ruler.SETS) == {65536, 131072} and ruler.TASKS == ('niah_single_2', 'niah_multikey_2', 'niah_multikey_3', 'vt')
    assert all(len(rev) == 40 for _, rev in ruler.SETS.values())
    assert set(ruler.FILE_SHA) == {(L, t) for L in ruler.SETS for t in ruler.TASKS}
    assert ruler.SET_LABEL == {65536: 'RULER-65K set (65–68K)', 131072: 'RULER-131K set (≈ 136K)'}


# --- one item -----------------------------------------------------------------------------------------------------------------

ROW = dict(index=7, input=_niah(), outputs=['1234567'])


def _item(model, tmp_path, names, *, stage='main', row=ROW, max_new=NEW, **kw):
    return ruler.run_item(model, WordTok(), row, 65536, 'niah_single_2', names, tmp_path, stage=stage, max_new=max_new,
                          eos=(), layout=LAY, k=KS, **kw)


def test_an_item_runs_every_arm_on_one_prefill_and_records_it(model, tmp_path):
    rec = _item(model, tmp_path, ruler.ARMS_137)
    assert set(rec['arms']) == set(ruler.ARMS_137) and rec['k'] == KS and rec['n_tokens'] > KS
    for a in ruler.ARMS_137:
        e = rec['arms'][a]
        assert e['n_gen'] == len(e['ids']) <= NEW and e['stop'] in ('eos', 'max_new') and e['max_new'] == NEW
        assert e['score'] == ruler.score(e['text'], ROW['outputs']) and e['correct'] == ruler.correct(e['score'])
    for cand in ruler.CANDS_137:
        assert rec['arms'][cand]['ring_misses'] >= 0                  # counted, not simulated (every unit is served)
    assert json.loads(ruler.item_path(tmp_path, 65536, 'niah_single_2', 7).read_text()) == rec


def test_an_item_is_resumed_arm_by_arm(model, tmp_path):
    first = _item(model, tmp_path, ('E1',))
    calls = []

    def spy(*a, **kw):
        calls.append(a[3])
        return arms.free_decode(*a, **kw)
    rec = _item(model, tmp_path, ('E1', 'E2'), decode=spy)
    assert len(calls) == 1 and rec['arms']['E1'] == first['arms']['E1'] and 'E2' in rec['arms']
    assert _item(model, tmp_path, ('E1', 'E2'), decode=spy) == rec and len(calls) == 1     # nothing left: no prefill either


@pytest.mark.parametrize('cand', ['A16', 'SFA16'])
@pytest.mark.parametrize('index, stage', [(400, 'main'), (499, 'main'), (7, 'pilot'), (401, 'pilot')])
def test_a16_never_runs_on_a_pilot_row_or_in_the_pilot(model, tmp_path, cand, index, stage):
    with pytest.raises(ValueError, match='A16'):
        _item(model, tmp_path, ('E1', cand), stage=stage, row={**ROW, 'index': index})


def test_long_t_max_does_not_gate_the_ruler_path(model, tmp_path, monkeypatch):
    # the RULER-131K set's rows run past LONG_T_MAX (131,072) at about 136K tokens: nothing on this path reads it
    for mod in (constants, ablation.longctx):
        monkeypatch.setattr(mod, 'LONG_T_MAX', 50)
    rec = _item(model, tmp_path, ('E1', 'A16'))
    assert rec['n_tokens'] > 50
    assert 'LONG_T_MAX' not in ruler.__loader__.get_source(ruler.__name__)


def _fake_decode(lengths):
    """A decoder that 'answers' with len(lengths[i]) tokens on call i, stopping at max_new when it runs past it."""
    calls = []

    def dec(model, pre, tail, arm, *, max_new, eos, **kw):
        n = lengths[len(calls)]
        calls.append(max_new)
        gen = [5] * min(n, max_new)
        return gen, ('max_new' if n >= max_new else 'eos'), arms.Result(logits=torch.empty(0))
    return dec, calls


def test_a_capped_pilot_answer_is_rerun_at_four_times_the_cap(model, tmp_path):
    dec, calls = _fake_decode([NEW, 3])
    rec = _item(model, tmp_path, ('E1',), stage='pilot', row={**ROW, 'index': 400}, decode=dec)
    assert calls == [NEW, ruler.RERUN * NEW]
    e = rec['arms']['E1']
    assert e['max_new'] == ruler.RERUN * NEW and e['n_gen'] == 3 and e['rerun'] and not e['capped']


class LineTok(WordTok):
    """WordTok, with id 9 decoding to a line break (a run-on answer's next line)."""

    def decode(self, ids, skip_special_tokens=True):
        return ' '.join('x\ny' if int(i) == 9 else super(LineTok, self).decode([i]) for i in ids)


def _dec(ids, stop):
    def dec(model, pre, tail, arm, *, max_new, eos, **kw):
        return list(ids), stop, arms.Result(logits=torch.empty(0))
    return dec


def test_an_answer_still_capped_at_four_times_is_scored_by_substring_never_rerun_again(model, tmp_path):
    # Amendment 2 (replacing Amendment 1's addendum): a capped answer is scored like any other, on what was generated
    dec, calls = _fake_decode([99, 99, 99])
    rec = _item(model, tmp_path, ('E1',), stage='pilot', row={**ROW, 'index': 400}, decode=dec)
    e = rec['arms']['E1']
    assert calls == [NEW, ruler.RERUN * NEW] and e['capped'] and e['n_gen'] == ruler.RERUN * NEW
    assert e['score'] == ruler.score(e['text'], ROW['outputs']) and e['correct'] == ruler.correct(e['score'])
    hit = ruler.run_item(model, WordTok(), {**ROW, 'index': 401}, 65536, 'niah_single_2', ('E1',), tmp_path, stage='pilot',
                         max_new=NEW, eos=(), layout=LAY, k=KS, decode=_dec([WordTok()._id('1234567')] + [5] * 40, 'max_new'))
    assert hit['arms']['E1']['capped'] and hit['arms']['E1']['correct']     # right, then run-on text: still right


def test_an_answers_length_is_counted_up_to_its_first_newline(model, tmp_path):
    rec = ruler.run_item(model, LineTok(), {**ROW, 'index': 400}, 65536, 'niah_single_2', ('E1',), tmp_path, stage='pilot',
                         max_new=NEW, eos=(), layout=LAY, k=KS, decode=_dec([5, 5, 9, 5, 5], 'eos'))
    assert rec['arms']['E1']['n_gen'] == 5 and rec['arms']['E1']['n_line'] == 2
    rec = ruler.run_item(model, LineTok(), {**ROW, 'index': 401}, 65536, 'niah_single_2', ('E1',), tmp_path, stage='pilot',
                         max_new=NEW, eos=(), layout=LAY, k=KS, decode=_dec([5, 5, 5], 'eos'))
    assert rec['arms']['E1']['n_line'] == 3                                  # no newline: the whole answer


@pytest.mark.parametrize('stop, word', [('eos', 'yes'), ('max_new', 'no')])
def test_the_smoke_logs_whether_e1_emitted_eos(model, tmp_path, capsys, stop, word):
    rec = _item(model, tmp_path, ('E1',), stage='smoke', row={**ROW, 'index': ruler.SMOKE_ROWS[0]}, think=77,
                decode=_dec([5, 5], stop))
    assert f'E1 emitted EOS: {word}' in capsys.readouterr().out and rec['arms']['E1']['stop'] == stop


def test_the_smoke_writes_no_score_and_refuses_a_think_opening(model, tmp_path):
    rec = _item(model, tmp_path / 's', ('E1',), stage='smoke', row={**ROW, 'index': ruler.SMOKE_ROWS[0]}, think=10**6)
    assert 'score' not in rec['arms']['E1'] and 'correct' not in rec['arms']['E1']

    def thinks(model, pre, tail, arm, *, max_new, eos, **kw):
        return [77, 5], 'eos', arms.Result(logits=torch.empty(0))
    with pytest.raises(Stop, match='think'):
        _item(model, tmp_path / 't', ('E1',), stage='smoke', row={**ROW, 'index': ruler.SMOKE_ROWS[0]}, think=77, decode=thinks)


def test_the_think_guard_reads_the_answer_not_the_prompt(model, tmp_path):
    # PR #150 NIT: CHAT_POST puts <think> in the prompt tail; only an opened <think> in what E1 generates stops the smoke
    think = WordTok()._id('<think>')
    ids, k_row, n = _ids(ROW['input'])
    assert think in ids[n - KS:].tolist()                                   # the tail decoded from holds <think>
    rec = _item(model, tmp_path, ('E1',), stage='smoke', row={**ROW, 'index': ruler.SMOKE_ROWS[0]}, think=think,
                decode=_dec([5, 5], 'eos'))
    assert rec['arms']['E1']['ids'] == [5, 5]


class ChatLongTok(WordTok):
    """Raw text and its chat form disagree on which row is longest: raw text counts 1,000 minus its words."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        enc = super().__call__(text, add_special_tokens, return_offsets_mapping)
        if ruler.CHAT_POST.strip() in text:
            return enc
        return dict(input_ids=[1] * (1000 - len(enc['input_ids'])))


def test_the_smoke_picks_and_prints_the_longest_row_by_its_chat_encoded_length(tmp_path, capsys):
    # PR #150 NIT: the row the model reads is the chat form, so the smoke's longest row is measured on it
    idx = ruler.SMOKE_ROWS[0]
    text = dict(niah_single_2=_niah(20), niah_multikey_2=_niah(50), niah_multikey_3=_niah(20), vt=_vt(20))
    rows = {t: [dict(index=idx, input=text[t], outputs=['1234567'])] for t in ruler.TASKS}
    seen = []

    def item(model, tok, row, L_, task, names, out, **kw):
        seen.append(task)
        return dict(prefill_seconds=1.0, arms={})
    ruler.run_smoke(None, ChatLongTok(), tmp_path, rows_of=lambda L_, t: rows[t], eos=(), think=None, k=ruler.K, item=item)
    n = ruler.encode(ChatLongTok(), text['niah_multikey_2'], 'niah_multikey_2', ruler.K)[2]
    assert seen == ['niah_multikey_2'] and f'niah_multikey_2 {idx}: {n:,} tokens' in capsys.readouterr().out


def test_the_readme_labels_137s_measured_ranges_raw_and_states_the_chat_overhead():
    sec = (Path(__file__).resolve().parents[2] / 'colab' / 'README.md').read_text(encoding='utf-8')
    sec = ' '.join(sec[sec.index('## #137'):].split())
    assert 'measure, as raw text (before the chat format), 64,734-68,023 tokens and 130,466-136,378 tokens' in sec
    assert 'the chat format adds about 12 tokens a row' in sec
    assert '"RULER-65K set (65–68K)"' in sec and '"RULER-131K set (≈ 136K)"' in sec


# --- the pilot, the main run, the verdict ------------------------------------------------------------------------------------

def _rec(L, task, index, slot=None, **right):
    """An item record: right {arm: bool or (bool, n_gen)}."""
    a = {}
    for arm, v in right.items():
        ok, n = v if isinstance(v, tuple) else (v, 4)
        a[arm] = dict(ids=[5] * n, text='', n_gen=n, n_line=n, stop='eos', max_new=64, score=float(ok), correct=bool(ok),
                      seconds=1.0, rerun=False, capped=False)
    return dict(set=L, task=task, index=index, slot=slot, n_tokens=65_000 if L == 65536 else 136_000, k_row=40, k=98,
                refs=['x'], arms=a)


def _pilot(e1, e2=None, e3=None, tasks=ruler.TASKS):
    """Pilot items: e1[task] = E1's right/wrong over its 8 rows (slots 0-3 at each length, the 2 lengths in turn)."""
    out = []
    for t in tasks:
        for j in range(8):
            L, slot = (65536, 131072)[j % 2], j // 2
            r = dict(E1=e1[t][j])
            if slot >= 2 or any(e1[t][i] for i in range(4)):          # past the fast cut only when it survived
                r.update(E2=(e2 or e1)[t][j], E3=(e3 or e2 or e1)[t][j])
            if slot < 2 or 'E2' in r:
                out.append(_rec(L, t, 400 + slot, slot, **r))
    return out


def test_the_fast_cut_drops_a_task_only_at_zero_of_four():
    e1 = {t: [True] * 8 for t in ruler.TASKS}
    e1['vt'] = [False] * 4 + [True] * 4                               # 0 of its 4 fast-cut rows
    e1['niah_multikey_3'] = [True] + [False] * 7                      # 1 of 4 at the cut, then 1 of 8 < 25%
    e1['niah_multikey_2'] = [True, False, False, False, True, False, False, False]   # 2 of 8: kept
    s = ruler.pilot_summary(_pilot(e1))
    assert s['kept'] == ['niah_single_2', 'niah_multikey_2']
    assert s['dropped']['vt'].startswith('fast cut') and s['dropped']['niah_multikey_3'].startswith('E1 1/8')
    assert s['fast_cut'] == {'niah_single_2': 4, 'niah_multikey_2': 1, 'niah_multikey_3': 1, 'vt': 0}


def test_r_and_gap3_count_only_the_surviving_tasks():
    e1 = {t: [True] * 8 for t in ruler.TASKS}
    e1['vt'] = [False] * 8
    e2 = {t: list(v) for t, v in e1.items()}
    e2['niah_single_2'][4:6] = [False, False]                          # 2 E1-only rights
    e2['niah_multikey_2'][7] = False
    e3 = {t: list(v) for t, v in e2.items()}
    e3['niah_single_2'][0:3] = [False, False, False]
    e3['niah_multikey_3'][6] = False
    s = ruler.pilot_summary(_pilot(e1, e2, e3))
    assert s['kept'] == ['niah_single_2', 'niah_multikey_2', 'niah_multikey_3'] and s['n_pilot'] == 24
    assert s['r'] == pytest.approx(3 / 24) and s['gap3'] == 4


def test_main_max_new_is_twice_the_longest_e1_pilot_answer_to_its_first_newline_between_64_and_256():
    # Amendment 2: min(256, max(64, 2 x E1's longest pilot answer up to its first newline)); run-on text does not count
    e1 = {t: [True] * 8 for t in ruler.TASKS}
    items = _pilot(e1)
    assert ruler.pilot_summary(items)['max_new_main'] == 64
    items[3]['arms']['E1'].update(n_gen=256, n_line=50, ids=[5] * 256)
    s = ruler.pilot_summary(items)
    assert s['e1_longest'] == 50 and s['max_new_main'] == 100
    items[5]['arms']['E1'].update(n_gen=200, n_line=200, ids=[5] * 200)
    assert ruler.pilot_summary(items)['max_new_main'] == ruler.MAIN_MAX_NEW == 256


def test_the_pilot_runs_the_fast_cut_first_and_never_a16(tmp_path):
    calls = []

    def item(model, tok, row, L, task, names, out, **kw):
        calls.append((row['index'], L, task, tuple(names), kw['stage']))
        right = task != 'vt'                                          # E1 never right on vt
        return _rec(L, task, row['index'], kw['slot'], **{a: right for a in names})
    rows = {(L, t): [dict(index=i, input='', outputs=['x']) for i in range(500)] for L in ruler.SETS for t in ruler.TASKS}
    s = ruler.run_pilot(None, None, tmp_path, rows_of=lambda L, t: rows[L, t], eos=(), item=item)
    assert all('A16' not in c[3] and c[4] == 'pilot' for c in calls)
    cut = calls[:16]
    assert [c[0] for c in cut] == [400] * 8 + [401] * 8 and all(c[3] == ('E1',) for c in cut)
    assert [(c[1], c[2]) for c in cut[:8]] == [(L, t) for L in ruler.SETS for t in ruler.TASKS]   # round-robin
    assert not any(c[2] == 'vt' for c in calls[16:]) and s['dropped']['vt'].startswith('fast cut')
    assert json.loads((tmp_path / 'pilot.json').read_text())['kept'] == s['kept'] == list(ruler.TASKS[:3])


def test_the_main_run_needs_the_frozen_pilot_and_goes_round_robin(tmp_path):
    with pytest.raises(SystemExit, match='pilot.json'):
        ruler.run_main(None, None, tmp_path / 'main', tmp_path / 'nopilot', n=2, rows_of=None, eos=())
    (tmp_path / 'p').mkdir()
    (tmp_path / 'p' / 'pilot.json').write_text(json.dumps(dict(kept=['vt', 'niah_single_2'], max_new_main=80)))
    calls = []

    def item(model, tok, row, L, task, names, out, **kw):
        calls.append((row['index'], L, task, tuple(names), kw['max_new'], kw['stage']))
        return {}
    rows = {(L, t): [dict(index=i, input='', outputs=['x']) for i in range(500)] for L in ruler.SETS for t in ruler.TASKS}
    ruler.run_main(None, None, tmp_path / 'main', tmp_path / 'p', n=2, rows_of=lambda L, t: rows[L, t], eos=(), item=item)
    assert [c[:3] for c in calls] == [(i, L, t) for i in range(2) for L in ruler.SETS for t in ('niah_single_2', 'vt')]
    assert all(c[3] == ruler.ARMS_137 and c[4] == 80 and c[5] == 'main' for c in calls)
    with pytest.raises(SystemExit, match='disjoint'):
        ruler.run_main(None, None, tmp_path / 'main', tmp_path / 'p', n=ruler.MAIN_MAX_N + 1, rows_of=None, eos=())


def test_the_main_run_stops_when_its_projection_does_not_fit():
    smoke = dict(prefill_seconds=30.0, arms={a: dict(seconds=10.0, n_steps=100) for a in ruler.ARMS_137})
    pilot = dict(kept=list(ruler.TASKS), max_new_main=64)
    m = ruler.project_minutes(smoke, pilot, n=12, k=98)
    # 96 items x (30 s + 5 arms x 0.1 s x (98 + 64) steps)
    assert m == pytest.approx(96 * (30 + len(ruler.ARMS_137) * 0.1 * 162) / 60)
    ruler.check_budget(smoke, pilot, n=12, k=98, budget_min=m + 1)
    with pytest.raises(Stop, match='projected'):
        ruler.check_budget(smoke, pilot, n=12, k=98, budget_min=m - 1)
    # Amendment 4 resume: smoke from before SFA16 was added projects SFA16 at the slowest smoked arm's rate (A16)
    pre_a4 = dict(prefill_seconds=30.0, arms=dict(E1=dict(seconds=5.0, n_steps=100), E2=dict(seconds=6.0, n_steps=100),
                                                  E3=dict(seconds=6.0, n_steps=100), A16=dict(seconds=20.0, n_steps=100)))
    assert ruler.project_minutes(pre_a4, pilot, n=12, k=98) == pytest.approx(
        96 * (30 + (0.05 + 0.06 + 0.06 + 0.20 + 0.20) * 162) / 60)


def _main(n, pat):
    """Main items over every task and both lengths: pat(i) -> {arm: right}."""
    out, i = [], 0
    for idx in range(n):
        for L in ruler.SETS:
            for t in ruler.TASKS:
                out.append(_rec(L, t, idx, **pat(i)))
                i += 1
    return out


ALL = dict(E1=True, E2=True, E3=True, A16=True, SFA16=True)


def _v(pilot_e2_wrong=0, gap3=0, main=None, n=12):
    e1 = {t: [True] * 8 for t in ruler.TASKS}
    e2 = {t: list(v) for t, v in e1.items()}
    for j in range(pilot_e2_wrong):
        e2[ruler.TASKS[j // 8]][j % 8] = False
    e3 = {t: list(v) for t, v in e2.items()}
    for j in range(gap3):
        e3[ruler.TASKS[3]][j] = False
    return ruler.verdict_137(_pilot(e1, e2, e3), main if main is not None else _main(n, lambda i: ALL), n=n)


def test_h1_passes_at_the_bound_and_fails_past_it():
    # r = 8 / 32 discordant on the pilot; N_main = 96: the bound is max(2, ceil(96 x 0.25 / 2)) = 12
    lose = lambda k: _main(12, lambda i: {**ALL, 'A16': i >= k})          # noqa: E731
    v = _v(pilot_e2_wrong=8, main=lose(12))
    assert v['r'] == pytest.approx(0.25) and v['n_main'] == 96 and v['h1']['bound'] == 12 and v['h1']['loss'] == 12
    assert v['h1']['met']
    assert not _v(pilot_e2_wrong=8, main=lose(13))['h1']['met']
    assert _v(pilot_e2_wrong=0, main=lose(2))['h1'] == dict(loss=2, bound=2, met=True)     # the floor of 2


def test_h2_needs_a_net_win_over_e3_only_when_the_pilot_separates_q8_from_q4():
    tie = _main(12, lambda i: ALL)
    v = _v(gap3=2, main=tie)
    assert v['gap3'] == 2 and v['h2']['separated'] and v['h2']['net'] == 0 and not v['h2']['met']
    v = _v(gap3=1, main=tie)
    assert not v['h2']['separated'] and v['h2']['met'] and 'did not separate q8 from q4' in '\n'.join(ruler.lines_137(v))
    win = _main(12, lambda i: {**ALL, 'E3': i != 5})
    assert _v(gap3=2, main=win)['h2'] == dict(net=1, separated=True, met=True)


def test_a_cut_main_run_reads_partial_never_a_pass():
    v = _v(main=_main(12, lambda i: ALL)[:-1])
    assert v['partial'] and v['outcome'] == 'partial' and v['h1']['met'] and v['h2']['met']


def test_the_readout_leads_with_accuracy_against_e2_and_e3_and_states_the_deviation_and_lengths():
    v = _v(main=_main(12, lambda i: {**ALL, 'A16': i % 4 != 0, 'E3': i % 2 == 0}))
    lines = ruler.lines_137(v)
    assert lines[0].startswith('accuracy') and 'A16' in lines[0] and 'E2' in lines[0] and 'E3' in lines[0]
    assert v['accuracy']['A16'] == pytest.approx(75.0) and v['accuracy']['E3'] == pytest.approx(50.0)
    text = '\n'.join(lines)
    assert ruler.DEVIATION in text
    assert 'RULER-65K set (65–68K): measured 65,000-65,000 tokens' in text
    assert 'RULER-131K set (≈ 136K): measured 136,000-136,000 tokens' in text
    assert '64K' not in text.replace('RULER-65K', '') and '128K' not in text
    assert set(v['table']) == {f'{L}/{t}' for L in ruler.SETS for t in ruler.TASKS}
    assert v['table']['65536/vt']['A16']['n'] == 12


def test_the_verdict_reads_only_main_rows_below_n():
    # PR #144 review: items left by an earlier run at a larger N are not read
    base = _v(main=_main(12, lambda i: ALL))
    stale = _main(14, lambda i: {**ALL, 'A16': False})
    v = _v(main=[r for r in stale if r['index'] < 12] + [r for r in stale if r['index'] >= 12])
    assert v['n_main'] == 96 == base['n_main'] and not v['partial']
    assert v['h1']['loss'] == sum(1 for r in stale if r['index'] < 12) and v['outcome'] == 'fail'
    assert _v(main=_main(12, lambda i: ALL) + [r for r in stale if r['index'] >= 12])['outcome'] == 'pass'


def test_the_readout_says_e1s_longest_answer_counts_dropped_tasks_rows_too():
    text = '\n'.join(ruler.lines_137(_v(main=_main(12, lambda i: ALL))))
    assert "E1's longest pilot answer" in text and 'dropped tasks' in text


def test_the_main_run_refuses_a_missing_smoke_or_pilot_with_a_clear_message(tmp_path):
    (tmp_path / 'p').mkdir()
    (tmp_path / 's').mkdir()
    with pytest.raises(SystemExit, match='smoke.json'):
        ruler.read_inputs(tmp_path / 's', tmp_path / 'p')
    (tmp_path / 's' / 'smoke.json').write_text('{}')
    with pytest.raises(SystemExit, match='pilot.json'):
        ruler.read_inputs(tmp_path / 's', tmp_path / 'p')
    (tmp_path / 'p' / 'pilot.json').write_text('{"kept": []}')
    assert ruler.read_inputs(tmp_path / 's', tmp_path / 'p') == ({}, {'kept': []})


def test_the_e1_e2_comparison_and_the_discordance_table_are_reported_not_gated():
    v = _v(main=_main(12, lambda i: {**ALL, 'E1': i != 3}))
    assert v['e1_vs_e2'] == dict(e1_only=0, e2_only=1) and len(v['discordant']) == 1
    assert v['outcome'] == 'pass'


def test_math_ceil_bound_matches_the_rule_text():
    assert ruler.h1_bound(96, 0.3) == max(2, math.ceil(96 * 0.3 / 2)) == 15


def test_sfa16_verdict_is_evaluated_independently_beside_a16():
    # Amendment 4: SFA16 gets its own H1/H2/outcome; failing SFA16 fails overall outcome even when A16 passes
    v = _v(pilot_e2_wrong=0, main=_main(12, lambda i: {**ALL, 'SFA16': i >= 3}))
    assert v['cands']['A16']['outcome'] == 'pass'
    assert v['cands']['SFA16']['h1'] == dict(loss=3, bound=2, met=False)
    assert v['cands']['SFA16']['outcome'] == 'fail'
    assert v['outcome'] == 'fail'
    text = '\n'.join(ruler.lines_137(v))
    assert 'SFA16' in text and 'H1 (SFA16,' in text and 'H1 (A16,' in text
