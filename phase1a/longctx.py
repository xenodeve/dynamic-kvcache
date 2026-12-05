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

    python -m phase1a.longctx pilot --model PATH --out DIR --card C --batch-size B [--card-gib G]
    python -m phase1a.longctx gen --model PATH --out DIR --card C --batch-size B --cap-long N [--target T] [--card-gib G]
    python -m phase1a.longctx census --gen-long DIR [DIR ...] --out DIR
"""
import argparse
import statistics
import sys
from pathlib import Path

import numpy as np

from phase1a import census, generate, schema
from phase1a.constants import (
    LONG_BINS,
    LONG_HELDOUT_ISSUE,
    LONG_PER_BIN,
    LONG_PILOT,
    LONG_T_MAX,
    LONG_TARGETS,
    LONGBENCH2,
    SPLIT_COUNTS,
    W_RECENT,
    WINDOW,
)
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


def load_pool(half, loader=_hf_load, heldout_issue=None):
    """The development half; the held-out half only under #121's registration (heldout_issue == LONG_HELDOUT_ISSUE), which
    opens nothing else (#108: held-out is never tokenized, generated or read by any other stage)."""
    check_half_issue(half, heldout_issue)
    return load_half(half, loader)


def check_half_issue(half, heldout_issue):
    """#121: the held-out half needs heldout_issue == LONG_HELDOUT_ISSUE, and that registration reads held-out only."""
    if half == 'heldout' and heldout_issue != LONG_HELDOUT_ISSUE:
        raise ValueError(f'{POOL}: the held-out half is read only under #{LONG_HELDOUT_ISSUE}\'s registration (#108: never '
                         f'otherwise); got {heldout_issue}')
    if half != 'heldout' and heldout_issue is not None:
        raise ValueError(f'{POOL}: #{heldout_issue} registers the held-out half; a {half} stage does not carry it')


def load_dev(loader=_hf_load):
    """(id, item) of the development half in hash order. The split counts are asserted from the ids."""
    return load_half('dev', loader)


def load_half(half, loader=_hf_load):
    """(id, item) of one half in hash order; the other half's rows are never read past their id. The split counts are
    asserted from the ids."""
    repo, split, rev, _ = LONGBENCH2
    rows = loader(repo, split, rev)
    ids = _ids(rows)
    if len(set(ids)) != len(ids):
        raise ValueError(f'{POOL}: duplicate ids')
    halves = [half_of(q) for q in ids]
    n = (halves.count('dev'), halves.count('heldout'))
    if n != SPLIT_COUNTS[POOL]:
        raise ValueError(f'{POOL}: split {n[0]}/{n[1]} is not {SPLIT_COUNTS[POOL]}')
    at = {q: i for q, h, i in zip(ids, halves, range(len(ids)), strict=True) if h == half}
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


def _same_half(ids, half):
    """#121: a held-out stage's every id hashes to held-out (data.half_of), whatever a record or a folder says. A development
    stage's rows come from load_half('dev'), which keeps the ids that hash to dev; its records are not re-hashed here (the
    CPU fixtures name rows freely)."""
    bad = [q for q in ids if half == 'heldout' and half_of(q) != half]
    if bad:
        raise ValueError(f'{POOL}: ids of the other half in a {half} stage: {bad[:5]}')


def build_census(by_target, tokens_of, half='dev'):
    """The long census over {target: records}: every record a census row; gate_ids the registered rows, per target (118K's
    decision bin first, then 72K's context bin) its first LONG_PER_BIN gated rows in hash order whose T is in its bin.
    #121: every record of `half`, its id hashing there."""
    _same_half([r['id'] for recs in by_target.values() for r in recs], half)
    if any(r['half'] != half for recs in by_target.values() for r in recs):
        raise ValueError(f'{POOL}: a record of the other half in a {half} census')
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


# --- the generation stages (#108 part 5) --------------------------------------------------------------------------------------
# generate.batch_generate's chunked prefill for a 72K / 118K prompt: in one piece, transformers' SDPA path would build a
# B x 1 x T x T mask (13 GiB a row at 118K). 4,096 is generate.PREFILL_CHUNK, measured on the A100 by #91's cont-dev
# (batch 16, T up to 44K, peak_allocated 42.09 GiB); generate.cont_batch_fits bounds the batch at 118K (--card-gib).
GEN_PREFILL_CHUNK = 4_096


def target_dir(out, target):
    return Path(out) / f't{target}'


def read_target(out, target, half='dev'):
    """A target's generation records of `half`, each `tok` its token file's path ([] when the target has none yet)."""
    gen = target_dir(out, target) / 'gen'
    return census._located(gen, census.read_gen(gen, POOL, half)) if (gen / f'{POOL}-{half}.jsonl').exists() else []


def _generate(model, tokenizer, rows, target, *, out, batch_size, card, cap, stop=None, log=print, half='dev'):
    """generate.generate_rows on (id, ids) rows of one target and half, into OUT/t<target>, with the chunked prefill."""
    _same_half([q for q, _ in rows], half)
    return generate.generate_rows(model, tokenizer, rows, pool=POOL, half=half, out=target_dir(out, target),
                                  batch_size=batch_size, card=card, cap=cap, stop=stop, log=log, prompt_of=list,
                                  prefill_chunk=GEN_PREFILL_CHUNK)


def run_pilot(model, tokenizer, rows, *, out, batch_size, card, n=LONG_PILOT, log=print):
    """The pilot: the first n development rows in hash order whose target is 118K (rows are tokenized only until n are
    found), cap LONG_T_MAX - n_prompt; then the summary, printed and written to OUT/pilot-summary.txt."""
    target = max(LONG_TARGETS)
    picked = []
    for qid, t, ids in long_prompts(tokenizer, rows, log=log):
        if t == target:
            picked.append((qid, ids))
            if len(picked) == n:
                break
    recs = _generate(model, tokenizer, picked, target, out=out, batch_size=batch_size, card=card, cap=LONG_T_MAX - target,
                     log=log)
    lines = pilot_summary(recs)
    (Path(out) / 'pilot-summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    for line in lines:
        print(line, flush=True)
    return recs


def pilot_summary(recs):
    """Per row n_prompt, the think length (think_end - n_prompt) or capped, finish, loop, gate and bin; then the gate rate
    and the median / max think length of the rows that closed </think>."""
    lines = ['pilot (#108): the first rows of the 118K target in hash order, cap 131,072 - n_prompt']
    think = []
    for r in recs:
        k = None if r['think_end'] is None else r['think_end'] - r['n_prompt']
        if k is not None:
            think.append(k)
        b = long_bin(r['think_end']) if k is not None else None
        lines.append(f"{r['id']} n_prompt {r['n_prompt']} think {'capped' if k is None else k} finish {r['finish_kind']} "
                     f"loop {'yes' if r['repeat_cycle'] else 'no'} gate {'yes' if gated(r) else 'no'} bin {b or '-'}")
    g = sum(gated(r) for r in recs)
    in_bin = sum(gated(r) and long_bin(r['think_end']) == 'decision' for r in recs)
    lines.append(f'gated and in the decision bin: {in_bin} / {len(recs)}')
    lines.append(f'gate rate {g} / {len(recs)}; think length '
                 + (f'median {statistics.median(think):g}, max {max(think)} (of {len(think)} rows that closed </think>)'
                    if think else 'none closed </think>'))
    return lines


def run_gen(model, tokenizer, rows, *, out, batch_size, card, cap_long, targets=LONG_TARGETS, log=print, half='dev'):
    """Per target of `targets` (default both), 118K then 72K: its rows in hash order, generated in fixed batches until
    LONG_PER_BIN gated rows land in its bin or its rows run out, cap min(cap_long, LONG_T_MAX - n_prompt); resumable as
    generate_rows is. colab's gen-long-118 and gen-long-72 each run one target, in a session of its own."""
    prompts = list(long_prompts(tokenizer, rows, log=log))
    for target in sorted(targets, reverse=True):
        mine = [(q, ids) for q, t, ids in prompts if t == target]
        b = TARGET_BIN[target]

        def stop(recs, b=b):
            return sum(gated(r) and long_bin(r['think_end']) == b for r in recs) >= LONG_PER_BIN

        recs = _generate(model, tokenizer, mine, target, out=out, batch_size=batch_size, card=card,
                         cap=min(cap_long, LONG_T_MAX - target), stop=stop, log=log, half=half)
        k = sum(gated(r) and long_bin(r['think_end']) == b for r in recs)
        log(f'target {target}: {k} gated rows in the {b} bin from {len(recs)} of {len(mine)} rows'
            + ('' if k >= LONG_PER_BIN else ' (the rows ran out)'))


def _load(path, device):
    from transformers import AutoTokenizer

    from phase1a.replay import load_model
    return load_model(str(path), device), AutoTokenizer.from_pretrained(str(path))


def _positive(text):
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f'{text!r} is not a positive integer') from None
    if v <= 0:
        raise argparse.ArgumentTypeError(f'{text!r} is not a positive integer')
    return v


def _weights(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())


def _half_args(p):
    p.add_argument('--half', choices=('dev', 'heldout'), default='dev',
                   help=f'heldout: #{LONG_HELDOUT_ISSUE} only, with --heldout-issue {LONG_HELDOUT_ISSUE}; default dev')
    p.add_argument('--heldout-issue', type=int, default=None,
                   help=f'the registration that reads the held-out half (#{LONG_HELDOUT_ISSUE}); refused with --half dev')


def main(argv=None, load_model=_load, loader=_hf_load, weights_bytes=_weights, run=None):
    """pilot | gen | census; see colab/vm.sh's gen-long-pilot, gen-long-118, gen-long-72 and census-long."""
    ap = argparse.ArgumentParser(prog='python -m phase1a.longctx', description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('pilot', 'gen'):
        p = sub.add_parser(name)
        p.add_argument('--model', required=True)
        p.add_argument('--out', required=True)
        p.add_argument('--card', required=True)
        p.add_argument('--batch-size', type=_positive, required=True)
        p.add_argument('--device', default='cuda')
        p.add_argument('--card-gib', type=float, default=None, help='refuse a batch whose derived peak does not fit')
        if name == 'gen':
            p.add_argument('--cap-long', type=_positive, required=True,
                           help='required, no default: the generated-token cap of the 72K target (the pilot sets it)')
            p.add_argument('--target', type=int, choices=LONG_TARGETS, default=None,
                           help='generate this target only (one session each); default: both')
            _half_args(p)
    p = sub.add_parser('census')
    _half_args(p)
    p.add_argument('--gen-long', required=True, nargs='+',
                   help="the generation stages' folders (each t<target>/gen/longbench2-dev.jsonl); a target in one only")
    p.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    half = getattr(a, 'half', 'dev')
    try:
        check_half_issue(half, getattr(a, 'heldout_issue', None))
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if a.cmd == 'census':
        by_target = {}
        for t in LONG_TARGETS:
            found = [d for d in a.gen_long if read_target(d, t, half)]
            if len(found) > 1:
                raise SystemExit(f'target {t} is generated in more than one folder: {found}')
            by_target[t] = read_target(found[0], t, half) if found else []
        cen = build_census(by_target, lambda r: np.load(r['tok']), half)
        path = census.write_census(cen, a.out, POOL, half)
        print(f"{path}: {cen['reason']}; gate_ids {cen['gate_ids']}")
        return 0
    model, tokenizer = load_model(a.model, a.device)
    if a.card_gib is not None:
        fits = [b for b in range(1, a.batch_size + 1) if generate.cont_batch_fits(
            b, max(LONG_TARGETS), LONG_T_MAX, GEN_PREFILL_CHUNK, a.card_gib * 2 ** 30, weights_bytes(model))]
        if a.batch_size not in fits:
            raise SystemExit(f'--batch-size {a.batch_size} does not fit {a.card_gib} GiB at prefill {max(LONG_TARGETS)}, '
                             f'row {LONG_T_MAX}, chunk {GEN_PREFILL_CHUNK}; largest batch that fits: {max(fits, default=0)}')
    rows = load_pool(half, loader, getattr(a, 'heldout_issue', None))
    kw = dict(out=a.out, batch_size=a.batch_size, card=a.card)
    if a.cmd == 'pilot':
        run_pilot(model, tokenizer, rows, **kw)
    else:
        (run or run_gen)(model, tokenizer, rows, cap_long=a.cap_long,
                         targets=LONG_TARGETS if a.target is None else (a.target,), half=half, **kw)
    return 0


if __name__ == '__main__':
    sys.exit(main())
