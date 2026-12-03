"""Slices 5 and 6: replay each question's window through E1-E7 (plan D, E, F) and write its summary and arrays.

Per question: one dense prefill over [0, window_start), then E1 (Pass 1) and E2-E7 each decode the 512 window inputs
from a copy of that cache. Per arm and step: KL(p_E1 || p_arm) over the vocabulary and a top-1 flip flag; for E5-E7 the
S2 statistics (logit margin, p1, p1 - p2); for E6 / E7 their own selections and misses (B = M), the first step excluded
(no buffer yet; a plan call). Writes `replay/<pool>-<id>.json` (schema.validate_replay) and `.npz` as each question ends:

  kl [6, steps], top1_flip [6, steps]            E2..E7 against E1
  s2_margin / s2_p1 / s2_gap [3, steps]          E5, E6, E7 (logit_1 - logit_2, p_1, p_1 - p_2)
  selected_E6 / selected_E7 [steps, layers, M]   page ids, ascending; layers ascending
  misses_E6 / misses_E7 [steps, layers]          -1 at the first step
  rho_E5..E7 [steps, layers]                     S1 rho_coarse (max over query heads)
  token_ids [steps]                              the window's input token ids
  plus Pass 1's arrays (prefixed `p1_`, phase1a/pass1.py) when a Pass 1 logger is given.

Development is fail-closed (plan section I): a failed harness invariant writes OUT/STOP and raises `Stop`, so the
session stops with held-out unread. Invariants never compare E4-E7 KL with anything.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

from phase1a import arms, pass1, rope, schema
from phase1a.constants import SINK, STOP_EXIT, WINDOW, M, P

SPARSE = ('E5', 'E6', 'E7')
OTHERS = ('E2', 'E3', 'E4', 'E5', 'E6', 'E7')


class Stop(Exception):
    """A deliberate stop (a plan stop condition); the CLI exits constants.STOP_EXIT."""


def _kl_flip(lp_ref, logits):
    lp = torch.log_softmax(logits.double(), -1)
    kl = (lp_ref.exp() * (lp_ref - lp)).sum(-1)
    flip = lp_ref.argmax(-1) != lp.argmax(-1)
    return kl.float(), flip


def _s2(logits):
    top = torch.topk(logits.double(), 2, -1).values
    p = torch.softmax(logits.double(), -1)
    pt = torch.topk(p, 2, -1).values
    return (top[:, 0] - top[:, 1]).float(), pt[:, 0].float(), (pt[:, 0] - pt[:, 1]).float()


def _layered(d, steps, width=None, fill=-1):
    layers = sorted(d)
    if width is None:
        return np.array([[fill if x is None else x for x in d[ly]] for ly in layers], dtype=np.float32).T
    out = np.full((steps, len(layers), width), fill, dtype=np.int32)
    for j, ly in enumerate(layers):
        for i, ids in enumerate(d[ly]):
            out[i, j, :len(ids)] = ids
    return out


def _invariants(results, kl, steps, m):
    inv = {'finite': bool(all(torch.isfinite(r.logits).all() for r in results.values())),
           'kl_nonneg': bool((kl >= -1e-6).all()),
           'steps': all(r.logits.shape[0] == steps for r in results.values())}
    for name in ('E4', 'E5', 'E6', 'E7'):
        sel = results[name].selected
        inv[f'{name}_m_pages'] = bool(sel) and all(len(x) == m for s in sel.values() for x in s)
    return inv


def run_question(model, tokens, row, *, w_recent, card, commit, build, small=None, pass1=None):
    """Returns (replay summary, arrays). `small` overrides P / sink / M / steps for the CPU tests only."""
    s = {'P': P, 'sink': SINK, 'M': M, 'steps': WINDOW, **(small or {})}
    ws, steps = row['window_start'], s['steps']
    kw = dict(P=s['P'], sink=s['sink'], w_recent=s.get('w_recent', w_recent), M=s['M'])
    pre = arms.prefill(model, tokens, ws)
    logger = pass1(pre, kw) if pass1 else None
    results = {'E1': arms.decode(model, pre, tokens, steps, arms.ARMS['E1'], **kw, **({'logger': logger} if logger else {}))}
    for name in OTHERS:
        results[name] = arms.decode(model, pre, tokens, steps, arms.ARMS[name], **kw)
    lp1 = torch.log_softmax(results['E1'].logits.double(), -1)
    kl, flip = zip(*(_kl_flip(lp1, results[n].logits) for n in OTHERS), strict=True)
    kl, flip = torch.stack(kl), torch.stack(flip)
    arr = {'kl': kl.numpy(), 'top1_flip': flip.numpy(), 'token_ids': tokens[ws:ws + steps].cpu().numpy()}
    s2 = [_s2(results[n].logits) for n in SPARSE]
    for i, key in enumerate(('s2_margin', 's2_p1', 's2_gap')):
        arr[key] = torch.stack([x[i] for x in s2]).numpy()
    for n in ('E6', 'E7'):
        arr[f'selected_{n}'] = _layered(results[n].selected, steps, kw['M'])
        arr[f'misses_{n}'] = _layered(results[n].misses, steps)
    for n in SPARSE:
        arr[f'rho_{n}'] = _layered(results[n].rho, steps)
    if logger:
        arr.update({f'p1_{k}': v for k, v in logger.arrays().items()})
    misses = {n: float(arr[f'misses_{n}'][1:].mean()) for n in ('E6', 'E7')}
    summary = dict(pool=row['pool'], id=row['id'], half=row['half'], rank=row['rank'], stratum=row['stratum'],
                   window_start=ws, window_end=row['window_end'], l_bin=row['l_bin'], w_recent=w_recent,
                   kl_mean={n: float(kl[i].mean()) for i, n in enumerate(OTHERS)},
                   kl_p99={n: float(torch.quantile(kl[i].double(), 0.99)) for i, n in enumerate(OTHERS)},
                   misses_mean=misses, harness_commit=commit, build=build, card=card,
                   invariants=_invariants(results, kl, steps, kw['M']))
    return schema.validate_replay(summary), arr


def pass1_factory(model, steps=WINDOW, **extra):
    """Pass 1's logger (phase1a/pass1.py) for E1, built per question from its prefill."""
    cfg = model.config
    inv = rope.inv_freq(cfg)

    def make(pre, kw):
        return pass1.Pass1Log(pre, inv, t_end=pre.t0 + steps, n_kv=cfg.num_key_value_heads, scale=cfg.head_dim ** -0.5,
                              **kw, **extra)
    return make


def run(model, rows, tokens_of, out, *, w_recent, card, commit, build, small=None, pass1=None, fail_closed=True):
    """Replay `rows` in order, skipping questions already written; returns the ids replayed now."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    done = []
    for row in rows:
        stem = f"{row['pool']}-{row['id']}"
        if (out / f'{stem}.json').exists():
            continue
        t0 = time.time()
        summary, arr = run_question(model, tokens_of(row), row, w_recent=w_recent, card=card, commit=commit, build=build,
                                    small=small, pass1=pass1)
        np.savez_compressed(out / f'{stem}.npz', **arr)
        (out / f'{stem}.json').write_text(json.dumps(summary))
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        print(f"replay {stem} T={row['window_end']} steps={arr['kl'].shape[1]} arms=7 seconds={time.time() - t0:.1f} "
              f"peak_gb={peak:.2f}", flush=True)
        done.append(row['id'])
        bad = [k for k, v in summary['invariants'].items() if not v]
        if bad and fail_closed:
            (out / 'STOP').write_text(f'{stem}: invariants failed: {bad}\n')
            raise Stop(f'{stem}: invariants failed: {bad}')
    return done


def load_model(path, device):
    """The text model from the Qwen3.5 checkpoint, refusing any missing or unexpected weight (random weights would run)."""
    from transformers import AutoModelForCausalLM
    model, info = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, output_loading_info=True)
    bad = {k: v for k, v in info.items() if v and k in ('missing_keys', 'unexpected_keys', 'mismatched_keys')}
    if bad:
        raise SystemExit(f'model load is not clean: { {k: list(v)[:5] for k, v in bad.items()} }')
    return model.to(device).eval()


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('--model', required=True)
    a.add_argument('--gen', required=True, help='OUT/gen (the jsonl records and tok/)')
    a.add_argument('--census', required=True, help='census/<pool>-<half>.json')
    a.add_argument('--out', required=True)
    a.add_argument('--card', required=True)
    a.add_argument('--commit', required=True, help='the harness commit (recorded; slice 6 must equal slice 5)')
    a.add_argument('--strata', default='gate,capped')
    a.add_argument('--limit', type=int)
    a.add_argument('--device', default='cuda')
    args = a.parse_args(argv)
    cen = schema.validate_census(json.loads(pathlib.Path(args.census).read_text()))
    strata = set(args.strata.split(','))
    rows = [r for r in cen['rows'] if r['stratum'] in strata]
    if cen['gate_ids']:
        gate = set(cen['gate_ids'])
        rows = [r for r in rows if r['stratum'] != 'gate' or r['id'] in gate]
    rows = rows[:args.limit] if args.limit else rows
    gen = pathlib.Path(args.gen)

    def tokens_of(row):
        return torch.from_numpy(np.load(gen / 'tok' / f"{row['pool']}-{row['id']}.npy").astype(np.int64)).to(args.device)

    model = load_model(args.model, args.device)
    from phase1a.constants import BUILD_LABEL
    try:
        run(model, rows, tokens_of, args.out, w_recent=cen['w_recent'], card=args.card, commit=args.commit,
            build=f'{BUILD_LABEL} · {args.card}', pass1=pass1_factory(model),
            fail_closed=rows[0]['half'] == 'dev' if rows else True)
    except Stop as e:
        print(f'STOP: {e}', file=sys.stderr)
        raise SystemExit(STOP_EXIT) from e
    return 0


if __name__ == '__main__':
    sys.exit(main())
