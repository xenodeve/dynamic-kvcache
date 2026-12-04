"""Plan A, B, C2 and section I's generation calls: load a pool's half, generate each answer once, record it (slice 3, #51).

One answer = `gen/tok/<pool>-<id>.npy` (int32, prompt + generated, padding stripped), then one line in
`gen/<pool>-<half>.jsonl` (phase1a.schema.GEN). The npy is written first, so a line always means its tokens exist.
Batches are fixed slices of the hash order; the seed is set before every batch, so a rerun on the same card and batch size
reproduces them, and a resume regenerates only batches with a missing id.

    python -m phase1a.generate --pool olympiadbench --half dev --limit 100 --out OUT --batch-size N --card L4
    python -m phase1a.generate --pool olympiadbench --half heldout --until-exercised 40 --census-dev CENSUS \\
        --out OUT --batch-size N --card L4
    python -m phase1a.generate --continue-capped --new-cap N --pool olympiadbench --half dev [--src SRC] --out OUT \\
        --batch-size B --card L4

The last generates the half's capped ('length') rows that did not loop on to a raised cap (#48, #91), with CONT_SEED: new
records in `OUT/gen/<pool>-<half>.c<N>.jsonl`, tokens in `OUT/gen/tok/<pool>-<id>.c<N>.npy`; the first-pass records and npy
files under SRC (default OUT) are only read. Its batches are the capped rows in rank order, so a resume after the source
file grew (more capped rows) changes the last partial batch: the resume stops with an error and does not regroup.
`--card-gib G` refuses a batch size whose derived peak does not fit (#48 review).
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import GenerationConfig

from phase1a.census import exercised
from phase1a.constants import (
    BUILD_LABEL,
    CAP,
    CONT_SEED,
    HEAD_DIM,
    HF_REPO,
    HF_REV,
    L_FULL,
    LONGBENCH2,
    N_KV_HEADS,
    N_Q_HEADS,
    PRIMARY,
    PROMPT_SUFFIX,
    REREAD,
    REREAD_MIN_PROBLEM,
    SAMPLING,
    SEED,
    SPLIT_COUNTS,
    STOP_EXIT,
    TRANSFORMERS,
)
from phase1a.data import half_of, hash_order
from phase1a.loops import first_loop
from phase1a.replay_attn import GQA, gqa_attention_used
from phase1a.schema import HALVES, validate_census, validate_gen

POOL_SPEC = {'olympiadbench': PRIMARY, 'aime': REREAD, 'longbench2': LONGBENCH2}   # #108: longbench2 loads via longctx
QUESTION_FIELD = {'olympiadbench': 'question', 'aime': 'Question'}   # read at the repos' main, 2026-12-03
THINK_CLOSE = '</think>'
HF_SAMPLING = {k: v for k, v in SAMPLING.items() if k != 'presence_penalty'}   # HF generate has no presence_penalty
# Continuation only (#48 review, derived, not measured): a ~33K-token left-padded prefill in one piece builds a B x 1 x T x T
# mask and runs repeat_kv at full T, so it prefills in chunks of at least PREFILL_CHUNK, raised past the longest left pad.
PREFILL_CHUNK = 4_096
KV_TOKEN_BYTES = 2 * L_FULL * N_KV_HEADS * HEAD_DIM * 2   # K and V of every full-attention layer, bf16: 32 KiB per token
REPEAT_TOKEN_BYTES = 2 * N_Q_HEADS * HEAD_DIM * 2         # repeat_kv's K and V copies to every query head, bf16: 16 KiB
PREFILL_FIXED_BYTES = 2 ** 30                            # per row: the chunk's activations and the DeltaNet torch fallback


def _hf_load(repo, split, revision):
    import datasets
    return datasets.load_dataset(repo, revision=revision, split=split)


def load_pool(pool, half, loader=_hf_load):
    """(id, question) of one half, in hash order. The split counts are asserted against SPLIT_COUNTS."""
    if pool not in QUESTION_FIELD:
        raise ValueError(f'{pool}: loaded by phase1a.longctx (development rows only, #108), not load_pool')
    repo, split, rev, id_field = POOL_SPEC[pool]
    rows = list(loader(repo, split, rev))
    if pool == 'aime':
        rows = [r for r in rows if int(r['Problem Number']) >= REREAD_MIN_PROBLEM]
    questions = {str(r[id_field]): r[QUESTION_FIELD[pool]] for r in rows}
    if len(questions) != len(rows):
        raise ValueError(f'{pool}: duplicate ids')
    n = Counter(half_of(q) for q in questions)
    if (n['dev'], n['heldout']) != SPLIT_COUNTS[pool]:
        raise ValueError(f"{pool}: split {n['dev']}/{n['heldout']} is not {SPLIT_COUNTS[pool]}")
    return [(q, questions[q]) for q in hash_order(q for q in questions if half_of(q) == half)]


def think_id(tokenizer):
    t = tokenizer.convert_tokens_to_ids(THINK_CLOSE)
    if t is None or t == getattr(tokenizer, 'unk_token_id', None):
        raise ValueError(f'the tokenizer has no {THINK_CLOSE} id')
    return int(t)


def prompt_ids(tokenizer, question):
    """Plan B: the chat template, thinking on, no system prompt; the suffix after a blank line."""
    enc = tokenizer.apply_chat_template([{'role': 'user', 'content': question + '\n\n' + PROMPT_SUFFIX}],
                                        add_generation_prompt=True, enable_thinking=True, tokenize=True)
    ids = [int(t) for t in enc['input_ids']]
    if think_id(tokenizer) in ids:
        raise ValueError(f'the prompt already holds {THINK_CLOSE}: thinking is not on')
    return ids


def eos_ids(tokenizer, model):
    """The tokenizer's EOS, then the generation config's (the checkpoint has no generation_config.json)."""
    out = []
    for e in (tokenizer.eos_token_id, model.generation_config.eos_token_id):
        for t in e if isinstance(e, (list, tuple)) else [e]:
            if t is not None and int(t) not in out:
                out.append(int(t))
    if not out:
        raise ValueError('no EOS id')
    return out


def sampling_config(cap=CAP, pad=None, eos=None):
    return GenerationConfig(do_sample=True, max_new_tokens=cap, pad_token_id=pad, eos_token_id=eos, **HF_SAMPLING)


def sampling_header(gc, seed=SEED):
    """Review focus 5: generate must not silently run greedy. Asserts the effective config, returns the log header."""
    want = dict(do_sample=True, **HF_SAMPLING)
    for k, v in want.items():
        if getattr(gc, k) != v:
            raise AssertionError(f'sampling: {k}={getattr(gc, k)!r}, want {v!r}')
    if SAMPLING['presence_penalty'] != 0.0:
        raise AssertionError('presence_penalty: HF generate has none, so only 0.0 is honoured')
    shown = ' '.join(f'{k}={v}' for k, v in SAMPLING.items())
    return f'sampling: do_sample=True {shown} seed={seed} (set before every batch) max_new_tokens={gc.max_new_tokens}'


def batch_generate(model, prompts, gc):
    """Left-padded batched `generate` (pad and EOS ids from `gc`); returns each row's generated ids, right-padded after EOS.
    A chunked prefill (`gc.prefill_chunk_size`) must exceed the longest left pad, or a row's first chunk is padding only."""
    width = max(len(p) for p in prompts)
    if gc.prefill_chunk_size is not None and gc.prefill_chunk_size <= width - min(len(p) for p in prompts):
        raise ValueError(f'prefill_chunk_size {gc.prefill_chunk_size} does not exceed the longest left pad '
                         f'{width - min(len(p) for p in prompts)}')
    ids = torch.full((len(prompts), width), gc.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, width - len(p):] = torch.tensor(p)
        mask[i, width - len(p):] = 1
    with torch.no_grad(), gqa_attention_used(model):
        out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), generation_config=gc)
    return [row[width:].tolist() for row in out.cpu()]


def _repeat_rows(cache, batch):
    """Repeat a one-row cache to `batch` rows, every layer kind: full-attention K / V and the Gated DeltaNet conv and
    recurrent states (transformers' batch_repeat_interleave does not cover the linear-attention layers)."""
    def rep(x):
        if torch.is_tensor(x) and x.dim() and x.shape[0] == 1:
            return x.repeat_interleave(batch, 0)
        if isinstance(x, dict):
            return {k: rep(v) for k, v in x.items()}
        if isinstance(x, list):
            return [rep(v) for v in x]
        return x
    for layer in cache.layers:
        for name, value in vars(layer).items():
            setattr(layer, name, rep(value))


def decode_peak(model, *, batch, length, steps, device):
    """#76's smoke probe: the real memory peak of batch-`batch` decoding at context `length`. One row is prefilled to
    `length - 1` tokens, its cache repeated to `batch` rows, and `steps` single tokens are decoded under a padding mask
    (one pad position, so the masked path generation takes is the one measured), with the generation attention."""
    g = torch.Generator().manual_seed(SEED)
    vocab = model.config.vocab_size
    ids = torch.randint(1, vocab, (1, length - 1), generator=g).to(device)
    if device != 'cpu' and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), gqa_attention_used(model):
        out = model(ids, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        _repeat_rows(cache, batch)
        del out
        mask = torch.ones(batch, length - 1, dtype=torch.long, device=device)
        mask[0, 0] = 0
        if device != 'cpu' and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()                  # the decode only, not the one-row prefill
        t0 = time.time()
        for _ in range(steps):
            mask = torch.cat([mask, torch.ones(batch, 1, dtype=torch.long, device=device)], 1)
            tok = torch.randint(1, vocab, (batch, 1), generator=g).to(device)
            model(tok, past_key_values=cache, attention_mask=mask, use_cache=True, logits_to_keep=1)
        if device != 'cpu' and torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = (time.time() - t0) / max(steps, 1)
    cuda = device != 'cpu' and torch.cuda.is_available()
    return {'batch': batch, 'length': length, 'steps': steps, 'attention': GQA, 'step_s': dt,
            'peak_allocated': torch.cuda.max_memory_allocated() if cuda else 0,
            'peak_reserved': torch.cuda.max_memory_reserved() if cuda else 0}


def trim(gen, eos):
    """Cut after the first EOS id (padding may share an EOS id, so never strip by value). 'stop' iff an EOS ends it."""
    gen = [int(t) for t in gen]
    for i, t in enumerate(gen):
        if t in eos:
            return gen[:i + 1], 'stop'
    return gen, 'length'


def think_end(seq, think_id):
    """The absolute index of the first `</think>`, prompt included, or None."""
    hits = np.flatnonzero(np.asarray(seq) == think_id)
    return int(hits[0]) if hits.size else None


def read_records(path, repair=True):
    """The jsonl's records. A trailing line that does not parse (torn by a crash) is dropped from the file; its row has no
    record, so its batch is generated again and its npy overwritten. A bad line anywhere else raises. `repair=False` (a file
    another run may still be appending to) skips a torn last line and leaves the file as it is."""
    path = Path(path)
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding='utf-8').splitlines() if line]
    records = []
    for i, line in enumerate(lines, 1):
        try:
            records.append(json.loads(line))
        except ValueError:
            if i < len(lines):
                raise ValueError(f'{path}: line {i} does not parse') from None
            if repair:
                path.write_text(''.join(f'{good}\n' for good in lines[:-1]), encoding='utf-8')
    return records


def _append(path, rec):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec) + '\n')


def generate_rows(model, tokenizer, rows, *, pool, half, out, batch_size, card, cap=CAP, stop=None, log=print, prompt_of=None,
                  prefill_chunk=None):
    """Generate `rows` ((id, question) in hash order; rank = index) in fixed batches. `stop(records)` sees every record of
    the half so far, resumed ones included, before the first batch and after each; True ends the run. Returns the records.
    #108: `prompt_of(x)` gives a row's prompt ids from its second field (default prompt_ids(tokenizer, question)), and
    `prefill_chunk` sets generate's prefill_chunk_size (default None: one piece, as before)."""
    out = Path(out)
    (out / 'gen' / 'tok').mkdir(parents=True, exist_ok=True)
    jsonl = out / 'gen' / f'{pool}-{half}.jsonl'
    records = read_records(jsonl)
    done = {r['id']: r for r in records}
    fresh = f'start a fresh output directory, or resume with the card and batch size of {jsonl}'
    if any(r['card'] != card for r in records):
        raise ValueError(f'resume: {jsonl} was generated on another card; {fresh}')
    for b in range(0, len(rows), batch_size):                         # batch composition must match what was generated
        batch = rows[b:b + batch_size]
        for j, (qid, _) in enumerate(batch):
            r = done.get(qid)
            if r and (r['rank'], r['batch'], r['batch_size']) != (b + j, b // batch_size, len(batch)):
                raise ValueError(f'resume: {qid} was generated in another batch (batch size or limit changed); {fresh}')
    eos, think = eos_ids(tokenizer, model), think_id(tokenizer)
    gc = sampling_config(cap, tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos[0], eos)
    if prefill_chunk is not None:
        gc.prefill_chunk_size = prefill_chunk
    log(sampling_header(gc))
    log(f'{pool}/{half}: {len(rows)} rows, batch_size={batch_size}, {len(done)} done, eos={eos}, card={card}')
    if stop and stop(records):
        return records
    for b in range(0, len(rows), batch_size):
        batch = rows[b:b + batch_size]
        if all(q in done for q, _ in batch):
            continue
        prompts = [prompt_ids(tokenizer, text) if prompt_of is None else prompt_of(text) for _, text in batch]
        torch.manual_seed(SEED)
        t0 = time.perf_counter()
        gens = batch_generate(model, prompts, gc)
        seconds = time.perf_counter() - t0
        for j, ((qid, _), prompt, raw) in enumerate(zip(batch, prompts, gens, strict=True)):
            if qid in done:
                continue
            gen, kind = trim(raw, set(eos))
            seq = np.asarray(prompt + gen, dtype=np.int32)
            tok = f'gen/tok/{pool}-{qid}.npy'
            np.save(out / tok, seq)
            loop = first_loop(gen)
            rec = validate_gen(dict(
                pool=pool, id=qid, half=half, rank=b + j, n_prompt=len(prompt), n_gen=len(gen), finish_kind=kind,
                think_end=think_end(seq, think), repeat_cycle=loop is not None,
                loop_at=None if loop is None else len(prompt) + loop, batch=b // batch_size, batch_size=len(batch), seed=SEED,
                card=card, build=f'{BUILD_LABEL} · {card}', seconds=float(seconds), tok=tok, hf_rev=HF_REV,
                dataset_rev=POOL_SPEC[pool][2], transformers=transformers.__version__, think_id=think))
            _append(jsonl, rec)
            records.append(rec)
            done[qid] = rec
        log(f'batch {b // batch_size}: {len(batch)} rows, {seconds:.1f} s, {len(records)} records')
        if stop and stop(records):
            break
    return records


def continue_rows(model, tokenizer, records, tokens_of, *, new_cap, batch_size, out, card, log=print):
    """Generate capped ('length') records that did not loop on to `new_cap` generated tokens (#48, #91). Rows in rank
    order, fixed batches of `batch_size`; each row's full stored sequence (`tokens_of(record)`: prompt + generated) is its
    left-padded prompt in `batch_generate`, with the same sampling, max_new_tokens = new_cap - the batch's smallest n_gen,
    and CONT_SEED set before every batch. The prefill runs in chunks of max(PREFILL_CHUNK, the longest left pad + 1). Each
    row is cut to `new_cap` generated tokens before its EOS is looked for. One new record per row in
    `gen/<pool>-<half>.c<new_cap>.jsonl`, its tokens first in `gen/tok/<pool>-<id>.c<new_cap>.npy`; the input records and
    their tokens are only read. A resume regenerates only batches with a missing id. Returns the records in rank order."""
    rows = sorted(records, key=lambda r: r['rank'])
    if not rows:
        return []
    eos, think = eos_ids(tokenizer, model), think_id(tokenizer)
    for r in rows:
        if r['finish_kind'] != 'length':
            raise ValueError(f"continue: {r['id']} finished {r['finish_kind']!r}; only 'length' rows are continued")
        if r['repeat_cycle']:
            raise ValueError(f"continue: {r['id']} is a loop; it stays at the first cap (#91)")
        if r['n_gen'] >= new_cap:
            raise ValueError(f"continue: {r['id']} has {r['n_gen']} generated tokens, not fewer than new_cap {new_cap}")
        if (r['hf_rev'], r['think_id']) != (HF_REV, think):
            raise ValueError(f"continue: {r['id']} was generated at {r['hf_rev']} with </think> {r['think_id']}")
    if len({(r['pool'], r['half']) for r in rows}) > 1 or len({r['id'] for r in rows}) < len(rows):
        raise ValueError('continue: the records are not of one pool and half, one each')
    pool, half = rows[0]['pool'], rows[0]['half']
    out = Path(out)
    (out / 'gen' / 'tok').mkdir(parents=True, exist_ok=True)
    jsonl = out / 'gen' / f'{pool}-{half}.c{new_cap}.jsonl'
    done = {r['id']: r for r in read_records(jsonl)}
    batches = [rows[b:b + batch_size] for b in range(0, len(rows), batch_size)]
    fresh = f'start a fresh output directory, or resume with the card, batch size and capped rows of {jsonl}'
    if any(r['card'] != card for r in done.values()):
        raise ValueError(f'resume: {jsonl} was generated on another card; {fresh}')
    for i, batch in enumerate(batches):
        for r in batch:
            d = done.get(r['id'])
            if d and (d['rank'], d['batch'], d['batch_size']) != (r['rank'], i, len(batch)):
                raise ValueError(f"resume: {r['id']} was continued in another batch; {fresh}")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos[0]
    log(f'continue {pool}/{half}: {len(rows)} capped rows to new_cap={new_cap}, batch_size={batch_size}, {len(done)} done, '
        f'eos={eos}, card={card}')
    cuda_peak_gib()                                                   # each batch's peak is its own
    for i, batch in enumerate(batches):
        if all(r['id'] in done for r in batch):
            continue
        seqs = [[int(t) for t in tokens_of(r)] for r in batch]
        for r, seq in zip(batch, seqs, strict=True):
            if len(seq) != r['n_prompt'] + r['n_gen']:
                raise ValueError(f"continue: {r['id']} has {len(seq)} tokens, its record {r['n_prompt']} + {r['n_gen']}")
        gc = sampling_config(new_cap - min(r['n_gen'] for r in batch), pad, eos)
        gc.prefill_chunk_size = prefill_chunk([len(q) for q in seqs])
        log(f"continuation batch {i}: ids {[r['id'] for r in batch]} n_gen {[r['n_gen'] for r in batch]} "
            f'prefill_chunk_size={gc.prefill_chunk_size}; ' + sampling_header(gc, CONT_SEED))
        torch.manual_seed(CONT_SEED)
        t0 = time.perf_counter()
        news = batch_generate(model, seqs, gc)
        seconds = time.perf_counter() - t0
        for r, seq, raw in zip(batch, seqs, news, strict=True):
            if r['id'] in done:
                continue
            n = r['n_prompt']
            gen, kind = trim(seq[n:] + raw[:new_cap - r['n_gen']], set(eos))
            full = np.asarray(seq[:n] + gen, dtype=np.int32)
            tok = f"gen/tok/{pool}-{r['id']}.c{new_cap}.npy"
            np.save(out / tok, full)
            loop = first_loop(gen)
            rec = validate_gen(dict(
                pool=pool, id=r['id'], half=half, rank=r['rank'], n_prompt=n, n_gen=len(gen), finish_kind=kind,
                think_end=think_end(full, think), repeat_cycle=loop is not None, loop_at=None if loop is None else n + loop,
                batch=i, batch_size=len(batch), seed=CONT_SEED, card=card, build=f'{BUILD_LABEL} · {card}',
                seconds=float(seconds), tok=tok, hf_rev=HF_REV, dataset_rev=POOL_SPEC[pool][2],
                transformers=transformers.__version__, think_id=think))
            _append(jsonl, rec)
            done[r['id']] = rec
        peak = cuda_peak_gib()
        log(f'continuation batch {i}: {len(batch)} rows, {seconds:.1f} s, {len(done)} records'
            + ('' if peak is None else f', peak_allocated={peak:.2f} GiB'))
    return [done[r['id']] for r in rows]


def cuda_peak_gib():
    """The CUDA allocator's peak since the last reset, in GiB, then reset; None off CUDA."""
    if not torch.cuda.is_available():
        return None
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    torch.cuda.reset_peak_memory_stats()
    return peak


def prefill_chunk(lengths):
    """The continuation's prefill chunk for rows of these stored lengths: PREFILL_CHUNK, raised past the longest left pad."""
    return max(PREFILL_CHUNK, max(lengths) - min(lengths) + 1)


def cont_batch_fits(batch, prefill_tokens, row_tokens, chunk, total_bytes, weights_bytes):
    """The weights plus, per row, the full-attention KV at `row_tokens` (the padded width + max_new_tokens) and the chunked
    prefill's transient at `prefill_tokens` (repeat_kv's K and V copies to every query head, the chunk's bool mask and its
    bf16 bias) plus PREFILL_FIXED_BYTES, fit in `total_bytes`. Derived (#48 review), not measured; the prefill and decode
    peaks are summed. The Gated DeltaNet recurrent states and allocator slack are not counted. Risk not counted: if SDPA
    falls back to the math kernel for a bool mask at HEAD_DIM 256, the scores are N_Q_HEADS x chunk x T per row, several
    GiB. The first L4 continuation batch's logged peak is the measurement; lowering PREFILL_CHUNK is the lever."""
    per_row = KV_TOKEN_BYTES * row_tokens + (REPEAT_TOKEN_BYTES + 3 * chunk) * prefill_tokens + PREFILL_FIXED_BYTES
    return weights_bytes + batch * per_row <= total_bytes


def until_exercised(n, w_recent):
    """Plan C4.5: stop after the batch in which the n-th exercised row appears."""
    return lambda records: sum(exercised(r, w_recent) for r in records) >= n


def _load_model(device):
    if transformers.__version__ != TRANSFORMERS:
        raise SystemExit(f'transformers {transformers.__version__}, want {TRANSFORMERS}')
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(HF_REPO, revision=HF_REV)
    model = AutoModelForCausalLM.from_pretrained(HF_REPO, revision=HF_REV, dtype=torch.bfloat16).to(device).eval()
    return model, tokenizer


def _continue_capped(a, load_model, log):
    root = Path(a.src or a.out)                                         # the first pass's records and tokens, only read
    src = root / 'gen' / f'{a.pool}-{a.half}.jsonl'
    if not src.exists():
        raise SystemExit(f'{src}: no generation records')
    capped = [r for r in map(validate_gen, read_records(src, repair=False))
              if r['finish_kind'] == 'length' and not r['repeat_cycle']]   # #91: a loop row stays at the first cap
    log(f'{src}: {len(capped)} capped rows that did not loop')
    if capped:
        model, tokenizer = load_model(a.device)
        if a.card_gib is not None:
            lengths = [r['n_prompt'] + r['n_gen'] for r in capped]                 # bounds for every batch of these rows
            prefill = max(lengths)
            row = prefill + a.new_cap - min(r['n_gen'] for r in capped)
            chunk = prefill_chunk(lengths)
            weights = sum(p.numel() * p.element_size() for p in model.parameters())
            total = a.card_gib * 2 ** 30
            fits = [b for b in range(1, a.batch_size + 1) if cont_batch_fits(b, prefill, row, chunk, total, weights)]
            if a.batch_size not in fits:
                raise SystemExit(f'--batch-size {a.batch_size} does not fit {a.card_gib} GiB at prefill {prefill}, row {row}, '
                                 f'chunk {chunk}; largest batch that fits: {max(fits, default=0)}')
        continue_rows(model, tokenizer, capped, lambda r: np.load(root / r['tok']), new_cap=a.new_cap,
                      batch_size=a.batch_size, out=a.out, card=a.card, log=log)
    return 0


def main(argv=None, load_model=_load_model, loader=_hf_load, cap=CAP, log=print):
    """Returns the exit code: 0 when the rows (or the half) are done or the stop held, STOP_EXIT when the census stopped."""
    ap = argparse.ArgumentParser(prog='python -m phase1a.generate')
    ap.add_argument('--pool', required=True, choices=sorted(QUESTION_FIELD))      # #108's pool runs through longctx
    ap.add_argument('--half', required=True, choices=sorted(HALVES))
    ap.add_argument('--limit', type=int, default=None, help='the first N rows of the half in hash order')
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch-size', type=int, required=True)
    ap.add_argument('--card', required=True, help='the generation card, recorded in the build label')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--until-exercised', type=int, default=None, metavar='N',
                    help='stop after the batch holding the N-th exercised row (plan C4.5); needs --census-dev')
    ap.add_argument('--census-dev', default=None, metavar='PATH', help='the development census: its w_recent decides C1')
    ap.add_argument('--continue-capped', action='store_true',
                    help="generate the half's non-loop 'length' rows in SRC/gen/<pool>-<half>.jsonl on to --new-cap (#48, #91)")
    ap.add_argument('--new-cap', type=int, default=None, metavar='N', help='the raised cap, in generated tokens')
    ap.add_argument('--card-gib', type=float, default=None, metavar='G',
                    help='the card memory: refuse a --continue-capped batch size whose derived peak does not fit')
    ap.add_argument('--src', default=None, metavar='DIR',
                    help='--continue-capped: the first-pass output dir (DIR/gen/...), read only; default --out')
    a = ap.parse_args(argv)
    if (a.until_exercised is None) != (a.census_dev is None):
        ap.error('--until-exercised and --census-dev go together')
    if a.continue_capped != (a.new_cap is not None):
        ap.error('--continue-capped and --new-cap go together')
    if a.continue_capped and (a.until_exercised is not None or a.limit is not None):
        ap.error('--continue-capped takes no --limit or --until-exercised')
    if a.card_gib is not None and not a.continue_capped:
        ap.error('--card-gib goes with --continue-capped')
    if a.src is not None and not a.continue_capped:
        ap.error('--src goes with --continue-capped')
    if a.continue_capped:
        return _continue_capped(a, load_model, log)
    stop = None
    if a.until_exercised is not None:
        census = validate_census(json.loads(Path(a.census_dev).read_text(encoding='utf-8')))
        if census['w_recent'] is None:
            log(f"stop: the development census decided {census['decision']!r} ({census['reason']}); nothing generated")
            return STOP_EXIT
        stop = until_exercised(a.until_exercised, census['w_recent'])
    model, tokenizer = load_model(a.device)
    rows = load_pool(a.pool, a.half, loader=loader)[:a.limit]
    records = generate_rows(model, tokenizer, rows, pool=a.pool, half=a.half, out=a.out, batch_size=a.batch_size,
                            card=a.card, cap=cap, stop=stop, log=log)
    if stop is not None:
        n = sum(exercised(r, census['w_recent']) for r in records)
        if n >= a.until_exercised:
            log(f"done: {n} exercised at w_recent={census['w_recent']} in {len(records)} rows")
        else:
            log(f"half exhausted: {n} of {a.until_exercised} exercised at w_recent={census['w_recent']} in {len(records)} rows")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
