"""The bundle's model side (#48): the setup assertions, the GPU smoke assertions, and generation with a short cap or the
held-out stop predicate (generate.main has neither). `python3 -m colab.preflight <command> ...` on the VM.

- assert: the split counts on the real datasets, a clean load (replay.load_model, the loader every replay uses), the
  `</think>` id, which DeltaNet kernels transformers runs, and a short greedy generate through them.
- gen: generate.main (the generation CLI) with a cap and a timed model, logging the decode step times.
- tf: teacher-forced E1 (arms.prefill + arms.decode) against batched greedy `generate` on a WINDOW-token prefix.
- long: a capped trace at the largest T the run will see (the longest development prompt + CONT_CAP, #91) for the replay;
  the prefill's peak memory under logits_to_keep=1, the cache per row, and whether the first pass's batch fits the card at
  its full length (prompt + CAP).
- smoke-census: the census logic on the smoke's generations, its continuation merged in (bundle.smoke_census).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from phase1a import arms, generate, longctx, replay
from phase1a.constants import CAP, CONT_CAP, HF_REV, SPLIT_COUNTS, TRANSFORMERS, W_RECENT, WINDOW
from phase1a.replay_attn import gqa_attention_used

DECODE_PEAK_STEPS = 8                                 # #76: decode steps measured at full batch near the cap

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
    with torch.no_grad(), gqa_attention_used(model):          # calibrate the attention generation uses (#76)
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
    for pool in sorted(p for p in SPLIT_COUNTS if p != longctx.POOL):
        n = [len(generate.load_pool(pool, half)) for half in ('dev', 'heldout')]
        print(f'split {pool}: {n[0]} / {n[1]} (want {SPLIT_COUNTS[pool]}): MATCH')     # load_pool raises otherwise
    if a.long:                         # #108: only the long plans download LongBench v2; its held-out half is never read
        rows = longctx.load_dev()      # raises unless the ids split as SPLIT_COUNTS says
        print(f'split {longctx.POOL}: {len(rows)} dev (want {SPLIT_COUNTS[longctx.POOL]}, counted from the ids): MATCH')
    from transformers.models.qwen3_5 import modeling_qwen3_5 as Q
    print(f'DeltaNet kernels: fast path {"ON" if Q.is_fast_path_available else "OFF (torch fallback)"}; '
          f'causal_conv1d {"yes" if Q.causal_conv1d_fn else "no"}, fla {"yes" if Q.chunk_gated_delta_rule else "no"}')
    tok = _tokenizer(a.model)
    print(f'</think> id {generate.think_id(tok)}')
    if a.long:                         # #108: the token pieces concatenate to the whole prompt's tokens on a real row
        n = longctx.check_pieces(tok, rows)
        print(f'{longctx.POOL}: the token pieces equal the whole prompt on {n} development rows: MATCH')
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


def gen(argv, *, load, loader=None, cap=CAP, timing=None, log=print):
    """generate.main itself (the CLI every generation stage runs) with `cap` and a timed model; `load(device)` gives
    (model, tokenizer). Appends `gen batch= rows= steps= seconds= a= b=` to `timing` from the longest batch's steps."""
    ap = argparse.ArgumentParser(add_help=False)
    for k in ('--out', '--pool', '--half', '--batch-size'):
        ap.add_argument(k)
    known, _ = ap.parse_known_args(argv)
    box = {}

    def load_model(device):
        model, tok = load(device)
        box['model'] = TimedModel(model)
        return box['model'], tok

    t0 = time.perf_counter()
    rc = generate.main(argv, load_model=load_model, cap=cap, log=log, **({} if loader is None else dict(loader=loader)))
    model = box.get('model')
    if timing and model is not None and model.batches:
        last = max(model.batches, key=len)
        aa, bb = fit_steps(last[1:]) if len(last) > 2 else (float(np.mean(last)), 0.0)
        rows = len(generate.read_records(Path(known.out) / 'gen' / f'{known.pool}-{known.half}.jsonl'))
        line = (f'gen batch={known.batch_size} rows={rows} steps={len(last)} seconds={time.perf_counter() - t0:.1f} '
                f'a={aa:.6g} b={bb:.6g}')
        log(line)
        with open(timing, 'a', encoding='utf-8') as f:
            print(line, file=f)
    return rc


def cmd_gen(a, rest):
    _check_version()
    return gen(rest, load=lambda device: (load(a.model, device), _tokenizer(a.model)), cap=a.cap, timing=a.timing)


def longest_dev_prompt(tokenizer, loader=None):
    """The development half's longest prompt (the smoke's synthetic trace at the largest T stays on development rows)."""
    rows = generate.load_pool('olympiadbench', 'dev', **({} if loader is None else dict(loader=loader)))
    lens = {q: generate.prompt_ids(tokenizer, text) for q, text in rows}
    qid = max(lens, key=lambda q: len(lens[q]))
    return qid, lens[qid]


def cmd_tf(a):
    tok = _tokenizer(a.model)
    model = load(a.model)
    prompts = [generate.prompt_ids(tok, q) for _, q in generate.load_pool('olympiadbench', 'dev')[:a.rows]]
    res = tf_check(model, prompts, steps=a.steps, pad=tok.pad_token_id, eos=generate.eos_ids(tok, model))
    print(f'tf: teacher-forced E1 vs batched greedy generate, {a.rows} rows x {a.steps} steps: top-1 agrees on '
          f'{res["top1_agree"]} of {res["steps"]}, every one of the {res["checked"]} with a gap over {res["gap"]}; '
          f'{res["near_ties"]} near ties; max |d logit| {res["max_abs"]:.4g}; mean KL {res["kl_mean"]:.3g}')
    return 0


def long_files(out, rec, toks):
    """The synthetic trace as the replay CLI reads it: its npy and gen record under `out/gen`, and `out/census.json` with
    its one capped row, whose `tok` is the npy's path (merged_records). Returns (row, the census path)."""
    from phase1a import census, schema
    gen = Path(out) / 'gen'
    (gen / 'tok').mkdir(parents=True, exist_ok=True)
    np.save(Path(out) / rec['tok'], toks)
    (gen / f"{rec['pool']}-{rec['half']}.jsonl").write_text(json.dumps(rec) + '\n', encoding='utf-8')
    merged, = census.merged_records([gen], rec['pool'], rec['half'])
    row = census.census_row(merged, toks, W_RECENT)
    cen = schema.validate_census(dict(rows=[row], w_recent=W_RECENT, decision='keep-1024', r=0.0, r_prime=None, gate_ids=[],
                                      reason='smoke: one synthetic capped trace at the largest T'))
    path = Path(out) / 'census.json'
    path.write_text(json.dumps(cen), encoding='utf-8')
    return row, path


def cmd_long(a):
    """The development half's longest prompt plus `--cap` tokens (CONT_CAP, #91: the largest replay T): a gen record +
    census for the replay CLI, then the prefill check at that T, and the first pass's batch at prompt + CAP."""
    from colab import bundle
    tok = _tokenizer(a.model)
    model = load(a.model)
    qid, prompt = longest_dev_prompt(tok)
    eos = generate.eos_ids(tok, model)
    base = dict(pool='olympiadbench', id=qid, half='dev', rank=0, n_prompt=0, n_gen=0, finish_kind='length', think_end=None,
                repeat_cycle=False, loop_at=None, batch=0, batch_size=1, seed=0, card=a.card, build='smoke: synthetic',
                seconds=0.0, tok=f'gen/tok/olympiadbench-{qid}.npy', hf_rev=HF_REV, dataset_rev='smoke',
                transformers=TRANSFORMERS, think_id=0)
    rec, toks = bundle.long_record(base, prompt, generate.think_id(tok), eos, model.config.vocab_size, cap=a.cap)
    row, _ = long_files(a.out, rec, toks)
    T, T1 = len(toks), len(prompt) + CAP                # the replay's largest T; the first pass's batch at its full length
    print(f'long: {qid}, prompt {rec["n_prompt"]} + {a.cap} = T {T}; window [{row["window_start"]}, {row["window_end"]})')
    # the prefill (review focus 4): a full-sequence logits tensor would be T x vocab x 2 bytes
    t = torch.from_numpy(toks.astype(np.int64)).to(model.device)
    torch.cuda.reset_peak_memory_stats()
    base_b = torch.cuda.memory_allocated()
    pre = arms.prefill(model, t, row['window_start'])
    peak = torch.cuda.max_memory_allocated() - base_b
    full = row['window_start'] * model.config.vocab_size * 2
    row_b = cache_bytes(pre.cache) * T1 / row['window_start']
    total = torch.cuda.get_device_properties(0).total_memory
    w = weight_bytes(model)
    fit = bundle.batch_fits(a.batch_size, total=total, weights=w, row=row_b)
    print(f'prefill {row["window_start"]} tokens: peak {peak / 2**30:.2f} GiB above the weights ({w / 2**30:.2f} GiB); '
          f'full logits would be {full / 2**30:.1f} GiB; cache per row at T {T1}: {row_b / 2**30:.2f} GiB; batch '
          f'{a.batch_size} at full length on {total / 2**30:.1f} GiB: {"fits" if fit else "DOES NOT FIT"}')
    if peak >= full:
        raise SystemExit('the prefill peak reaches the full-sequence logits: logits_to_keep=1 is not in effect')
    del pre
    torch.cuda.empty_cache()
    # #76: the estimate above missed the decode-time K/V copies and fragmentation; decide on the measured decode peak
    dp = generate.decode_peak(model, batch=a.batch_size, length=T1, steps=DECODE_PEAK_STEPS, device='cuda')
    ok = bundle.decode_fits(dp['peak_reserved'], total)   # fragmentation shows in gen's allocator log, which vm.sh greps
    print(f"decode at batch {a.batch_size}, T {T1} ({dp['attention']}): peak allocated {dp['peak_allocated'] / 2**30:.2f} GiB, "
          f"reserved {dp['peak_reserved'] / 2**30:.2f} GiB of {total / 2**30:.1f} GiB, {dp['step_s'] * 1e3:.1f} ms/step: "
          f"{'fits' if ok else 'DOES NOT FIT'} (estimate: {'fits' if fit else 'does not fit'})")
    if not ok:
        raise SystemExit(f'batch {a.batch_size} does not fit this card when decoding at full length (measured)')
    return 0


def cmd_smoke_census(a):
    """#91: the continuation merged in (each tok the file's path: replay loads it); with --cont, a census holding no
    continued row would leave the continuation path vacuous."""
    from colab import bundle
    from phase1a import census
    first = {r['tok'] for r in census.merged_records([a.gen], a.pool, a.half)}
    recs = census.merged_records([a.gen] + ([a.cont] if a.cont else []), a.pool, a.half, a.cont_cap)
    cen = bundle.smoke_census(recs, lambda r: np.load(r['tok']))
    if a.cont and all(r['tok'] in first for r in cen['rows']):
        raise SystemExit(f'smoke: no continued row from {a.cont} in the census; the continuation path would be vacuous')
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
    p.add_argument('--long', action='store_true', help='#108: also LongBench v2 (its dev split and token pieces)')
    p = sub.add_parser('gen', help='generate.main with a cap and a timed model; the arguments after -- go to it')
    p.add_argument('--model', required=True)
    p.add_argument('--cap', type=int, default=CAP)
    p.add_argument('--timing')
    p = sub.add_parser('tf')
    p.add_argument('--model', required=True)
    p.add_argument('--rows', type=int, default=2)
    p.add_argument('--steps', type=int, default=WINDOW)
    p = sub.add_parser('long')
    p.add_argument('--model', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--card', required=True)
    p.add_argument('--batch-size', type=int, required=True, help="the first pass's batch, checked at prompt + CAP")
    p.add_argument('--cap', type=int, default=CONT_CAP, help='the trace: the longest prompt + this many tokens (#91)')
    p = sub.add_parser('smoke-census')
    p.add_argument('--gen', required=True)
    p.add_argument('--cont', default=None, help="the smoke continuation's gen dir (#91)")
    p.add_argument('--cont-cap', type=int, default=CONT_CAP, help="the smoke continuation's own short cap")
    p.add_argument('--pool', default='olympiadbench')
    p.add_argument('--half', default='dev')
    p.add_argument('--out', required=True)
    argv = sys.argv[1:] if argv is None else list(argv)
    rest = argv[argv.index('--') + 1:] if '--' in argv else []
    a = ap.parse_args(argv[:argv.index('--')] if '--' in argv else argv)
    if a.cmd == 'gen':
        return cmd_gen(a, rest)
    return {'assert': cmd_assert, 'tf': cmd_tf, 'long': cmd_long, 'smoke-census': cmd_smoke_census}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
