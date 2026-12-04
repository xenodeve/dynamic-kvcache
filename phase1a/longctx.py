"""#108: the long-context pool, LongBench v2's development half at 72K / 118K prompt tokens.

- `load_dev()`: the development rows (id, item) in hash order. The split is counted from the `_id` column alone and asserted
  against SPLIT_COUNTS; a held-out row is never read past its id, and never tokenized.
- `pieces()`: the prompt as three token pieces, (the chat template's head + the template up to the document, the document,
  the template after it + the chat template's tail). LongBench v2's official 0-shot template (TEMPLATE, verbatim) is filled
  as its pred.py fills it (.strip() on the document, the question and the choices); the chat template is generate.prompt_ids'
  (thinking on, no system prompt), with no PROMPT_SUFFIX: the template carries its own answer format.
- `truncate()`: LongBench's middle cut, in tokens, on the document only: its first and last halves are kept so that the
  prompt is exactly the target; the template and the question are never cut. The ids are the pieces concatenated, never
  decoded and re-encoded.
- `target_of()`: 118K when the uncut prompt has at least 118,000 tokens, else 72K at 72,000, else the row is not used.
"""
from phase1a import census, schema
from phase1a.constants import LONG_BINS, LONG_PER_BIN, LONG_TARGETS, LONGBENCH2, SPLIT_COUNTS, W_RECENT, WINDOW
from phase1a.data import half_of, hash_order

POOL = 'longbench2'
# THUDM/LongBench prompts/0shot.txt, copied verbatim (fetched with `gh api` at the repo's main, 2026-12-04; the file last
# changed in c5ea10bcd06285223c58dfed76bbc92d22273709); the file has no trailing newline
TEMPLATE_SOURCE = 'https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/prompts/0shot.txt'
TEMPLATE = (
    'Please read the following text and answer the question below.\n\n<text>\n$DOC$\n</text>\n\n'
    'What is the correct answer to this question: $Q$\nChoices:\n(A) $C_A$\n(B) $C_B$\n(C) $C_C$\n(D) $C_D$\n\n'
    'Format your response as follows: "The correct answer is (insert answer here)".')
DOC = '$DOC$'
FIELDS = (('$Q$', 'question'), ('$C_A$', 'choice_A'), ('$C_B$', 'choice_B'), ('$C_C$', 'choice_C'), ('$C_D$', 'choice_D'))
MARK = '\x00DKV-DOC\x00'                       # where the document goes in the rendered chat template


class Excluded(ValueError):
    """A development row the long pool cannot use (its reason is logged; deterministic, from the row alone)."""


def _hf_load(repo, split, revision):
    import datasets
    return datasets.load_dataset(repo, revision=revision, split=split)


def _ids(rows):
    """The id column alone: a datasets.Dataset by column, a list of dicts by key."""
    col = rows[LONGBENCH2[3]] if hasattr(rows, 'column_names') else [r[LONGBENCH2[3]] for r in rows]
    return [str(x) for x in col]


def load_pool(half, loader=_hf_load):
    """The development half; the held-out half is refused (#108: it is never tokenized, generated or read)."""
    if half != 'dev':
        raise ValueError(f'{POOL}: the held-out half is never read (#108); only dev')
    return load_dev(loader)


def load_dev(loader=_hf_load):
    """(id, item) of the development half in hash order. The split counts are asserted from the ids."""
    repo, split, rev, _ = LONGBENCH2
    rows = loader(repo, split, rev)
    ids = _ids(rows)
    if len(set(ids)) != len(ids):
        raise ValueError(f'{POOL}: duplicate ids')
    halves = [half_of(q) for q in ids]
    n = (halves.count('dev'), halves.count('heldout'))
    if n != SPLIT_COUNTS[POOL]:
        raise ValueError(f'{POOL}: split {n[0]}/{n[1]} is not {SPLIT_COUNTS[POOL]}')
    at = {q: i for q, h, i in zip(ids, halves, range(len(ids)), strict=True) if h == 'dev'}
    return [(q, rows[at[q]]) for q in hash_order(at)]


def _enc(tokenizer, text, split=False):
    return [int(t) for t in tokenizer(text, add_special_tokens=False, split_special_tokens=split)['input_ids']]


def pieces(tokenizer, item):
    """(pre, doc, post) token ids; pre + doc + post is the whole uncut prompt. The document is tokenized with special tokens
    split, so a special-token string in it is text; an added token that does not split (Qwen's <think>, </think>) anywhere
    in the filled template excludes the row (it would move think_end or the gate window)."""
    head, tail = TEMPLATE.split(DOC)
    for key, field in FIELDS:                                  # pred.py's order; the document is not part of `tail`
        tail = tail.replace(key, item[field].strip())
    chat = tokenizer.apply_chat_template([{'role': 'user', 'content': head + MARK + tail}], add_generation_prompt=True,
                                         enable_thinking=True, tokenize=False)
    if chat.count(MARK) != 1:
        raise ValueError('the chat template does not hold the document marker exactly once')
    c_pre, c_post = chat.split(MARK)
    pre, doc, post = _enc(tokenizer, c_pre), _enc(tokenizer, item['context'].strip(), split=True), _enc(tokenizer, c_post)
    added = set(getattr(tokenizer, 'added_tokens_decoder', {}))
    bad = sorted((set(doc) | set(_enc(tokenizer, head + tail))) & added)     # the chat template's own are not counted
    if bad:
        raise Excluded(f'an added token in the filled template (ids {bad})')
    return pre, doc, post


def target_of(n, targets=LONG_TARGETS):
    """The largest target the uncut prompt of n tokens reaches, or None."""
    return max((t for t in targets if n >= t), default=None)


def truncate(pre, doc, post, target):
    """pre + the document's first and last halves + post, exactly `target` ids. The tail takes the odd token, as pred.py's
    `input_ids[-max_len//2:]` does."""
    keep = target - len(pre) - len(post)
    if keep < 0 or keep > len(doc):
        raise ValueError(f'the prompt ({len(pre) + len(doc) + len(post)} tokens) is shorter than the target {target}'
                         if keep > len(doc) else f'the template alone exceeds the target {target}')
    head = keep // 2
    return pre + doc[:head] + doc[len(doc) - (keep - head):] + post


def check_pieces(tokenizer, rows, n=2):
    """Setup's check on the real tokenizer: for the first `n` rows whose document holds no special-token string, the pieces
    concatenate to apply_chat_template's own tokens of the whole uncut prompt (generate.prompt_ids' call). Returns n."""
    done = 0
    for qid, it in rows:
        doc = it['context'].strip()
        if _enc(tokenizer, doc, split=True) != _enc(tokenizer, doc):
            continue
        try:
            pre, ids, post = pieces(tokenizer, it)
        except Excluded:
            continue
        content = TEMPLATE.split(DOC)[1]
        for key, field in FIELDS:
            content = content.replace(key, it[field].strip())
        content = TEMPLATE.split(DOC)[0] + doc + content
        whole = tokenizer.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True,
                                              enable_thinking=True, tokenize=True)['input_ids']
        if pre + ids + post != [int(t) for t in whole]:
            raise AssertionError(f'{qid}: the token pieces do not concatenate to the tokens of the whole prompt')
        done += 1
        if done == n:
            return done
    raise AssertionError(f'fewer than {n} rows to check the token pieces on')


def long_prompts(tokenizer, rows, log=print, targets=LONG_TARGETS):
    """(id, target, ids) per usable row, in the rows' order; each unused row is logged with its reason."""
    for qid, it in rows:
        try:
            pre, doc, post = pieces(tokenizer, it)
        except Excluded as e:
            log(f'{qid!r}: excluded: {e}')
            continue
        n = len(pre) + len(doc) + len(post)
        t = target_of(n, targets)
        if t is None:
            log(f'{qid!r}: excluded: the prompt ({n} tokens) is shorter than the smallest target {min(targets)}')
            continue
        yield qid, t, truncate(pre, doc, post, t)


# --- the census (#108 part 2) -------------------------------------------------------------------------------------------------

TARGET_BIN = {72_000: 'context', 118_000: 'decision'}      # each target registers rows in its own bin only


def long_bin(T):
    """The bin of T = think_end: 'context' [64,000, 96,000), 'decision' [120,000, 131,072], else None (unused)."""
    for name, lo, hi, inclusive in LONG_BINS:
        if lo <= T and (T <= hi if inclusive else T < hi):
            return name
    return None


def gated(rec):
    """The census gate: census.exercised at W_recent 1,024, and the whole window [think_end - 512, think_end) generated."""
    return census.exercised(rec, W_RECENT) and rec['think_end'] - rec['n_prompt'] >= WINDOW


def _prefix(target, recs):
    """A target's records in hash order (rank); refuses a gap (an earlier row of the target not generated), since 'the first
    9 gated in hash order' is a registration only over a whole prefix, and a prompt that is not the target's length."""
    recs = sorted(recs, key=lambda r: r['rank'])
    ranks = [r['rank'] for r in recs]
    if ranks != list(range(len(recs))):
        raise ValueError(f'target {target}: a gap in the hash order (ranks {ranks[:12]}...); every earlier row of the target '
                         'must be generated')
    off = [r['id'] for r in recs if r['n_prompt'] != target or r['pool'] != POOL]
    if off:
        raise ValueError(f'target {target}: records whose prompt is not the target ({off[:5]})')
    return recs


def census_row(rec, tokens):
    """census.census_row at W_recent 1,024, with a row the gate refuses (its window reaches into the prompt) not a gate row."""
    row = census.census_row(rec, tokens, W_RECENT)
    if row['stratum'] == 'gate' and not gated(rec):
        row = dict(row, stratum='other', window_start=None, window_end=None, l_bin=None, ngram8_ratio=None)
    return schema.validate_census_row(row)


def build_census(by_target, tokens_of):
    """The long census over {target: records}: every record a census row; gate_ids the registered rows, per target (118K's
    decision bin first, then 72K's context bin) its first LONG_PER_BIN gated rows in hash order whose T is in its bin."""
    rows, ids, counts = [], [], []
    for target in sorted(by_target, reverse=True):
        recs = _prefix(target, by_target[target])
        rows += [census_row(r, tokens_of(r)) for r in recs]
        reg = [r['id'] for r in recs if gated(r) and long_bin(r['think_end']) == TARGET_BIN[target]][:LONG_PER_BIN]
        ids += reg
        counts.append(f'{TARGET_BIN[target]} {len(reg)} of {LONG_PER_BIN} (target {target}, {len(recs)} rows generated)')
    gate = sum(r['stratum'] == 'gate' for r in rows)
    return schema.validate_census(dict(
        rows=rows, w_recent=W_RECENT, decision='long', r=gate / len(rows) if rows else 0.0, r_prime=None, gate_ids=ids,
        reason=f"#108: registered {'; '.join(counts)}; r is the gated share of the rows generated"))
