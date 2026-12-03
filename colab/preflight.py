"""The bundle's model side (#48): the setup assertions, the GPU smoke assertions, and generation with a short cap or the
held-out stop predicate (generate.main has neither). `python3 -m colab.preflight <command> ...` on the VM.

- assert: the split counts on the real datasets, a clean load (replay.load_model, the loader every replay uses), the
  `</think>` id, which DeltaNet kernels transformers runs, and a short greedy generate through them.
- gen: generate.generate_rows with a cap and / or C4.5's stop predicate, timing every decode step.
- tf: teacher-forced E1 (arms.prefill + arms.decode) against batched greedy `generate` on a WINDOW-token prefix.
- long: a capped trace at the largest T the run will see; the prefill's peak memory under logits_to_keep=1, the cache per
  row, and whether the batch fits the card at full length.
- smoke-census: the census logic on the smoke's generations (bundle.smoke_census).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from phase1a import arms, generate, replay
from phase1a.constants import CAP, HF_REV, SPLIT_COUNTS, TRANSFORMERS, W_RECENT, WINDOW

TF_GAP = 1.0      # tf: top-1 must agree wherever generate's own top-1 / top-2 logit gap exceeds this (a plan call: bf16
#                   kernels differ between batched generate and E1's fp32 decode, so a near tie may flip; an off-by-one,
#                   a leaked pad or a wrong cache moves top-1 on most steps, far past any near tie)


def load(path, device='cuda'):
    """replay.load_model (refuses missing / unexpected / mismatched weights), plus the class the run assumes."""
    model = replay.load_model(str(path), device)
    if type(model).__name__ != 'Qwen3_5ForCausalLM':
        raise SystemExit(f'loaded {type(model).__name__}, not Qwen3_5ForCausalLM')
    return model


def cache_bytes(obj, seen=None):
    """Every tensor reachable from a transformers cache (K/V of the full-attention layers, conv and recurrent states)."""
    seen = set() if seen is None else seen
    if torch.is_tensor(obj):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(cache_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(cache_bytes(v, seen) for v in obj)
    if hasattr(obj, 'layers'):
        return cache_bytes(list(obj.layers), seen)
    if hasattr(obj, '__dict__'):
        return cache_bytes(vars(obj), seen)
    return 0


def weight_bytes(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())


# --- timing ---------------------------------------------------------------------------------------------------------------

class TimedModel:
    """The model, with each `generate` call's decode steps timed through a streamer (generate calls `put` once for the
    prompt, then once per step). `batches` holds each call's step seconds; the first is the prefill and is not a step."""

    def __init__(self, model):
        self._model = model
        self.batches = []

    def __getattr__(self, name):
        return getattr(self._model, name)

    @property
    def step_s(self):
        return [s for b in self.batches for s in b]

    def generate(self, *args, **kw):
        from transformers.generation.streamers import BaseStreamer
        stamps = []

        class Clock(BaseStreamer):
            def put(self, value):
                stamps.append(time.perf_counter())

            def end(self):
                pass

        out = self._model.generate(*args, streamer=Clock(), **kw)
        self.batches.append(np.diff(stamps).tolist())
        return out


def fit_steps(step_s):
    """Least squares a + b k over the step index k: decode steps grow with the context they attend."""
    k = np.arange(len(step_s), dtype=np.float64)
    b, a = np.polyfit(k, np.asarray(step_s, dtype=np.float64), 1)
    if b < 0:                                        # extrapolated far past the measured steps, a negative slope under-projects
        return float(np.mean(step_s)), 0.0
    return float(a), float(b)


# --- teacher forcing against generate ------------------------------------------------------------------------------------

def compare(gen, tf, gap=TF_GAP):
    """gen, tf [steps, vocab]. Top-1 must agree wherever generate's top-1 / top-2 gap exceeds `gap`, on at least half the
    steps (else the check is vacuous); returns the agreement, the near ties, max |d logit| and mean KL(gen || tf)."""
    gen, tf = gen.float(), tf.float()
    top2 = gen.topk(2, -1).values
    checked = (top2[:, 0] - top2[:, 1]) > gap
    agree = gen.argmax(-1) == tf.argmax(-1)
    n = gen.shape[0]
    kl = (gen.log_softmax(-1).exp() * (gen.log_softmax(-1) - tf.log_softmax(-1))).sum(-1)
    res = dict(steps=n, checked=int(checked.sum()), top1_agree=int(agree.sum()), near_ties=int((~checked).sum()),
               max_abs=float((gen - tf).abs().max()), kl_mean=float(kl.mean()), gap=gap)
    if res['checked'] * 2 < n:
        raise SystemExit(f'tf: only {res["checked"]} of {n} steps have a top-1 gap over {gap}: the check is vacuous')
    bad = (checked & ~agree).nonzero().flatten().tolist()
    if bad:
        raise SystemExit(f'tf: teacher-forced top-1 differs from generate at steps {bad[:10]} '
                         f'(of {res["checked"]} with a gap over {gap}): {res}')
    return res


def tf_check(model, prompts, steps=WINDOW, pad=0, gap=TF_GAP, eos=None):
    """Batched left-padded greedy `generate` for steps + 1 tokens, then each row unbatched through the replay's own E1
    (arms.prefill to the prompt's end, arms.decode over the generated tokens): decode step i predicts generated token
    i + 1, so it is compared with generate's logits i + 1."""
    dev = model.device
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, width - len(p):] = torch.tensor(p)
        mask[i, width - len(p):] = 1
    kw = dict(do_sample=False, max_new_tokens=steps + 1, pad_token_id=pad, output_logits=True, return_dict_in_generate=True)
    if eos is not None:
        kw.update(eos_token_id=list(eos), min_new_tokens=steps + 1)
    with torch.no_grad():
        out = model.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev), **kw)
    logits = torch.stack(out.logits, 1)
    gl, tl = [], []
    for i, p in enumerate(prompts):
        toks = torch.tensor(p + out.sequences[i, width:].tolist(), device=dev)
        pre = arms.prefill(model, toks, len(p))
        tl.append(arms.decode(model, pre, toks, steps, arms.ARMS['E1']).logits)
        gl.append(logits[i, 1:steps + 1])
    return compare(torch.cat(gl), torch.cat(tl).to(logits.device), gap)


# --- the commands ---------------------------------------------------------------------------------------------------------

def _tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path))


def _check_version():
    import transformers
    if transformers.__version__ != TRANSFORMERS:
        raise SystemExit(f'transformers {transformers.__version__}, want {TRANSFORMERS}')


def cmd_assert(a):
    _check_version()
    for pool in sorted(SPLIT_COUNTS):
        n = [len(generate.load_pool(pool, half)) for half in ('dev', 'heldout')]
        print(f'split {pool}: {n[0]} / {n[1]} (want {SPLIT_COUNTS[pool]}): MATCH')     # load_pool raises otherwise
    from transformers.models.qwen3_5 import modeling_qwen3_5 as Q
    print(f'DeltaNet kernels: fast path {"ON" if Q.is_fast_path_available else "OFF (torch fallback)"}; '
          f'causal_conv1d {"yes" if Q.causal_conv1d_fn else "no"}, fla {"yes" if Q.chunk_gated_delta_rule else "no"}')
    tok = _tokenizer(a.model)
    print(f'</think> id {generate.think_id(tok)}')
    model = load(a.model)
    print(f'model: {type(model).__name__}, clean load (no missing / unexpected / mismatched key), '
          f'{weight_bytes(model) / 2**30:.2f} GiB of weights, hf_rev {HF_REV}')
    q = generate.load_pool('olympiadbench', 'dev')[0]
    p = generate.prompt_ids(tok, q[1])
    with torch.no_grad():
        out = model.generate(input_ids=torch.tensor([p], device=model.device), do_sample=False, max_new_tokens=32,
                             pad_token_id=tok.pad_token_id)
    print(f'a 32-token greedy generate through these kernels: {tok.decode(out[0, len(p):])!r}')
    return 0


def cmd_gen(a):
    from phase1a import schema
    _check_version()
    rows = generate.load_pool(a.pool, a.half)
    if a.limit:
        rows = rows[:a.limit]
    stop = None
    if a.until:
        from colab.bundle import until_gate
        stop = until_gate(schema.validate_census(json.loads(Path(a.until).read_text(encoding='utf-8'))))
    tok, model = _tokenizer(a.model), TimedModel(load(a.model))
    t0 = time.perf_counter()
    recs = generate.generate_rows(model, tok, rows, pool=a.pool, half=a.half, out=a.out, batch_size=a.batch_size,
                                  card=a.card, cap=a.cap, stop=stop)
    if model.batches and a.timing:
        last = max(model.batches, key=len)
        aa, bb = fit_steps(last[1:])
        line = (f'gen batch={a.batch_size} rows={len(recs)} steps={len(last)} seconds={time.perf_counter() - t0:.1f} '
                f'a={aa:.6g} b={bb:.6g}')
        print(line)
        with open(a.timing, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    if stop is not None:                              # the census of this half decides; below the minimum it stops
        print(f'{a.pool}-{a.half}: {len(recs)} rows; gate minimum {"reached" if stop(recs) else "NOT reached (the half ended)"}')
    return 0


def cmd_tf(a):
    tok = _tokenizer(a.model)
    model = load(a.model)
    prompts = [generate.prompt_ids(tok, q) for _, q in generate.load_pool('olympiadbench', 'dev')[:a.rows]]
    res = tf_check(model, prompts, steps=a.steps, pad=tok.pad_token_id, eos=generate.eos_ids(tok, model))
    print(f'tf: teacher-forced E1 vs batched greedy generate, {a.rows} rows x {a.steps} steps: top-1 agrees on '
          f'{res["top1_agree"]} of {res["steps"]}, every one of the {res["checked"]} with a gap over {res["gap"]}; '
          f'{res["near_ties"]} near ties; max |d logit| {res["max_abs"]:.4g}; mean KL {res["kl_mean"]:.3g}')
    return 0


def cmd_long(a):
    """The longest prompt of the primary pool plus CAP tokens: a gen record + census for the replay CLI, then the prefill
    check at that T."""
    from colab import bundle
    from phase1a import census, schema
    tok = _tokenizer(a.model)
    model = load(a.model)
    qs = [q for half in ('dev', 'heldout') for q in generate.load_pool('olympiadbench', half)]
    lens = {q: generate.prompt_ids(tok, text) for q, text in qs}
    qid = max(lens, key=lambda q: len(lens[q]))
    eos = generate.eos_ids(tok, model)
    # half 'dev' whatever the id's half: the tokens are random, and the replay is fail-closed only on development rows
    base = dict(pool='olympiadbench', id=qid, half='dev', rank=0, n_prompt=0, n_gen=0, finish_kind='length', think_end=None,
                repeat_cycle=False, loop_at=None, batch=0, batch_size=1, seed=0, card=a.card, build='smoke: synthetic',
                seconds=0.0, tok=f'gen/tok/olympiadbench-{qid}.npy', hf_rev=HF_REV, dataset_rev='smoke',
                transformers=TRANSFORMERS, think_id=0)
    rec, toks = bundle.long_record(base, lens[qid], generate.think_id(tok), eos, model.config.vocab_size)
    gen = Path(a.out) / 'gen'
    (gen / 'tok').mkdir(parents=True, exist_ok=True)
    np.save(gen / 'tok' / f'olympiadbench-{qid}.npy', toks)
    (gen / f"olympiadbench-{rec['half']}.jsonl").write_text(json.dumps(rec) + '\n', encoding='utf-8')
    row = census.census_row(rec, toks, W_RECENT)
    cen = schema.validate_census(dict(rows=[row], w_recent=W_RECENT, decision='keep-1024', r=0.0,
                                      r_prime=None, gate_ids=[], reason='smoke: one synthetic capped trace at the largest T'))
    (Path(a.out) / 'census.json').write_text(json.dumps(cen), encoding='utf-8')
    T = len(toks)
    print(f'long: {qid}, prompt {rec["n_prompt"]} + {CAP} = T {T}; window [{row["window_start"]}, {row["window_end"]})')
    # the prefill (review focus 4): a full-sequence logits tensor would be T x vocab x 2 bytes
    t = torch.from_numpy(toks.astype(np.int64)).to(model.device)
    torch.cuda.reset_peak_memory_stats()
    base_b = torch.cuda.memory_allocated()
    pre = arms.prefill(model, t, row['window_start'])
    peak = torch.cuda.max_memory_allocated() - base_b
    full = row['window_start'] * model.config.vocab_size * 2
    row_b = cache_bytes(pre.cache) * T / row['window_start']
    total = torch.cuda.get_device_properties(0).total_memory
    w = weight_bytes(model)
    fit = bundle.batch_fits(a.batch_size, total=total, weights=w, row=row_b)
    print(f'prefill {row["window_start"]} tokens: peak {peak / 2**30:.2f} GiB above the weights ({w / 2**30:.2f} GiB); '
          f'full logits would be {full / 2**30:.1f} GiB; cache per row at T {T}: {row_b / 2**30:.2f} GiB; batch '
          f'{a.batch_size} at full length on {total / 2**30:.1f} GiB: {"fits" if fit else "DOES NOT FIT"}')
    if peak >= full:
        raise SystemExit('the prefill peak reaches the full-sequence logits: logits_to_keep=1 is not in effect')
    if not fit:
        raise SystemExit(f'batch {a.batch_size} does not fit this card at full length')
    return 0


def cmd_smoke_census(a):
    from colab import bundle
    from phase1a import census
    gen = Path(a.gen)
    recs = census.read_gen(gen, a.pool, a.half)
    cen = bundle.smoke_census(recs, lambda r: np.load(gen / 'tok' / Path(r['tok']).name))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(cen), encoding='utf-8')
    for r in cen['rows']:
        print(f"smoke census {r['id']}: {r['stratum']} [{r['window_start']}, {r['window_end']}), "
              f"{bundle.eligible_pages(r['window_start'])} eligible pages, 8-gram ratio {r['ngram8_ratio']:.3f}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog='colab.preflight', description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('assert')
    p.add_argument('--model', required=True)
    p = sub.add_parser('gen')
    p.add_argument('--model', required=True)
    p.add_argument('--pool', required=True, choices=sorted(SPLIT_COUNTS))
    p.add_argument('--half', required=True, choices=('dev', 'heldout'))
    p.add_argument('--out', required=True)
    p.add_argument('--batch-size', type=int, required=True)
    p.add_argument('--card', required=True)
    p.add_argument('--cap', type=int, default=CAP)
    p.add_argument('--limit', type=int)
    p.add_argument('--until', help="the development census: generate until its W_recent's gate minimum is exercised")
    p.add_argument('--timing')
    p = sub.add_parser('tf')
    p.add_argument('--model', required=True)
    p.add_argument('--rows', type=int, default=2)
    p.add_argument('--steps', type=int, default=WINDOW)
    p = sub.add_parser('long')
    p.add_argument('--model', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--card', required=True)
    p.add_argument('--batch-size', type=int, required=True)
    p = sub.add_parser('smoke-census')
    p.add_argument('--gen', required=True)
    p.add_argument('--pool', default='olympiadbench')
    p.add_argument('--half', default='dev')
    p.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    return {'assert': cmd_assert, 'gen': cmd_gen, 'tf': cmd_tf, 'long': cmd_long, 'smoke-census': cmd_smoke_census}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
