"""The root-cause ablation (#99, registered on #48 in comment 7401180452): why E4 loses to E3, one change from E4 per arm.

Every arm selects by the Oracle on the current step's dense attention weights, summed over the query heads (pages.oracle):

- A1 / A2: selection over the eligible tokens (E4's eligible span, pages.layout at P) in chunks of P_sel = 1 / 16 tokens,
  M_sel = M·P / P_sel. Cold = the eligible tokens not selected, summarised per P-token page over that page's unselected
  tokens only: K = RoPE(mean pre-RoPE key, page start + P/2), V = the mean value, logit q·K·scale + ln(count); a page
  with every token selected has no row. The sums come from per-page sums precomputed once, less the selected tokens'.
- A3: E4 itself (the existing path) at M = ceil(0.20·T / P) - (sink + W_recent) // P, T the window end, at least 1.
- A4: E4's selection; every cold eligible token is attended exactly from a q4_0 shadow of the prefill's K and V (fp32,
  quant.qdq, as E3's); the sink, the selected pages and the tail from the cache. One softmax over all T positions.
- A5: E4's selection; cold eligible pages dropped: one softmax over the exact positions only.

The arms run behind arms.decode's `attention` hook; E1-E7 are untouched. `python -m phase1a.ablation --model PATH --census
CENSUS --out DIR --card C --commit SHA [--ids ...] [--limit N] [--longest]` replays the registered development gate rows at
their census windows (one prefill, E1 first as the reference, then E3, E4, A1-A5), fail-closed and resumable;
`python -m phase1a.ablation --report DIR --out REPORTDIR` writes the registered readout.
"""
import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from phase1a import arms, foveated, pages, rope, schema
from phase1a.constants import BUILD_LABEL, SINK, SPARSITY, STOP_EXIT, WINDOW, M, P
from phase1a.quant import qdq
from phase1a.replay import Stop, _kl_flip_s2, load_model, write_json_atomic
from phase1a.report import sign_test

# comment 7401180452's abl-ids, in its order: the 18 development gate rows already replayed
REGISTERED_IDS = ('2152', '2361', '2422', '2527', '2604', '2644', '2649', '2670', '2680', '2706', '2722', '2825', '2827',
                  '2846', '2854', '2892', '2893', '2979')
ORDER = schema.ABLATION_ARMS                     # E3, E4, A1-A5: after E1, one arm alive at a time
PARTITION = 'Strict Partition Invariant'         # a ValueError starting so is the invariant, not a crash


@dataclass(frozen=True)
class AblArm:
    name: str
    cold: str                    # 'subset' (A1, A2) | 'q4_0' (A4) | 'drop' (A5)
    p_sel: int | None = None     # 'subset': the selection chunk in tokens
    select: str = 'oracle'       # ArmAttention reads these three
    agg: str | None = None
    kv: str = 'bf16'


ABL = {a.name: a for a in (AblArm('A1', 'subset', 1), AblArm('A2', 'subset', 16), AblArm('A4', 'q4_0'), AblArm('A5', 'drop'))}


def a3_m(t_end, w_recent, P=P, sink=SINK):
    """A3's M: ceil(SPARSITY·T / P) - (sink + W_recent) // P, at least 1; exact rational arithmetic (no float tip-over)."""
    return max(1, math.ceil(Fraction(str(SPARSITY)) * t_end / P) - (sink + w_recent) // P)


def budget(name, t_end, w_recent, *, P=P, sink=SINK, M=M):
    """The arm's M: chunks of p_sel tokens for A1 / A2 (the same M·P tokens), A3's scaled pages, else M pages."""
    if name in ABL and ABL[name].cold == 'subset':
        return M * P // ABL[name].p_sel
    return a3_m(t_end, w_recent, P, sink) if name == 'A3' else M


def page_sums(k_pre, v, ids, P):
    """fp32 per-page sums of the pre-RoPE keys and the values [n_kv, n, D], once per question."""
    tok = pages.page_tokens(ids, P)
    return k_pre[:, tok].float().sum(2), v[:, tok].float().sum(2)


def subset_summaries(ksum, vsum, k_pre, v, ids, picked, P, inv):
    """Each page's summary over its tokens not in `picked` (absolute positions of selected eligible tokens): the page
    sums less the scatter-added selected sums, over count = P - selected. Returns (K rotated to the page's middle, V,
    count int64 [n]); a count-0 row is finite but must be masked."""
    j = torch.searchsorted(ids, picked // P)
    sk = torch.zeros_like(ksum).index_add_(1, j, k_pre[:, picked].float())
    sv = torch.zeros_like(vsum).index_add_(1, j, v[:, picked].float())
    count = P - torch.bincount(j, minlength=ids.numel())
    c = count.clamp(min=1)[:, None].to(ksum.dtype)
    return rope.rotate((ksum - sk) / c, ids * P + P // 2, inv), (vsum - sv) / c, count


def check_cover(T, exact, cold):
    """Every position in [0, T) counts exactly once: in `exact`, or in `cold` (a summary's, a shadow's or a dropped one)."""
    cover = torch.zeros(T, dtype=torch.long, device=exact.device)
    cover.index_add_(0, exact, torch.ones_like(exact))
    cover.index_add_(0, cold, torch.ones_like(cold))
    if not bool((cover == 1).all()):
        raise ValueError(f'{PARTITION}: a position in [0, T) is not counted exactly once (exact or cold)')


def attend(q, ke, ve, scale, kc=None, vc=None, bias=None):
    """One query step, GQA, fp32: one softmax over the exact rows and the extra rows (logit q·k·scale + bias)."""
    n_q, d = q.shape
    qg = q.float().reshape(ke.shape[0], n_q // ke.shape[0], d)
    logits, vals = [torch.einsum('grd,gtd->grt', qg, ke.float()) * scale], [ve.float()]
    if kc is not None:
        logits.append(torch.einsum('grd,gpd->grp', qg, kc.float()) * scale + bias)
        vals.append(vc.float())
    w = torch.softmax(torch.cat(logits, -1), -1)
    return torch.einsum('grt,gtd->grd', w, torch.cat(vals, 1)).reshape(n_q, d)


class AblationAttention(arms.ArmAttention):
    """A1, A2, A4, A5 behind the seam; the parent's precompute, `_kv` and dense path are reused unchanged."""

    def __init__(self, arm, pre, inv, **kw):
        super().__init__(arm, pre, inv, **kw)
        self.k_pre, self.v_pre, self.sums, self.q4 = pre.k_pre, pre.v, {}, {}
        if arm.cold == 'subset':
            if self.P % arm.p_sel:
                raise ValueError(f'P_sel {arm.p_sel} does not divide P {self.P}')
            self.sums = {ly: page_sums(kp, pre.v[ly], self.ids_all, self.P) for ly, kp in pre.k_pre.items()}
        elif arm.cold == 'q4_0':                 # eligible tokens are prefill tokens only: the prefix's shadow covers them
            for ly in pre.k_pre:
                k, v = pre.cache.layers[ly].keys[0], pre.cache.layers[ly].values[0]
                self.q4[ly] = (qdq(k.float(), 'q4_0'), qdq(v.float(), 'q4_0'))

    def _sparse(self, layer, q, k, v, scaling):
        T = k.shape[1]
        ids, tail = pages.layout(T, self.w, self.P, self.sink, device=k.device)
        _, w = arms._dense(q, k, v, scaling)
        w = w.reshape(q.shape[0], T)
        if self.arm.cold == 'subset':
            return self._subset(layer, q, k, v, w, ids, tail, scaling)
        sel = pages.oracle(pages.page_mass(w, ids, self.P), self.M)
        exact = pages.exact_index(T, ids, sel, tail, self.P, self.sink)
        cold = pages.page_tokens(ids[foveated.cold_mask(ids, sel)], self.P).flatten()
        if self.check:
            check_cover(T, exact, cold)          # A5: the exact set is sink + selected + tail, the rest dropped by design
        ke, ve = k.index_select(1, exact), v.index_select(1, exact)
        if self.arm.cold == 'drop':
            return attend(q, ke, ve, scaling)
        sk, sv = self.q4[layer]
        return attend(q, ke, ve, scaling, sk.index_select(1, cold), sv.index_select(1, cold),
                      torch.zeros(cold.numel(), device=k.device))

    def _subset(self, layer, q, k, v, w, ids, tail, scaling):
        T, P, ps, n = k.shape[1], self.P, self.arm.p_sel, len(ids)
        dev = k.device
        tok = pages.page_tokens(ids, P).flatten()
        chunks = pages.oracle(w[:, tok].reshape(w.shape[0], -1, ps).sum(-1), self.M)
        picked = tok[(chunks[:, None] * ps + torch.arange(ps, device=dev)).flatten()]
        exact = torch.cat([torch.arange(self.sink, device=dev), picked, torch.arange(tail, T, device=dev)])
        ksum, vsum = (s[:, :n] for s in self.sums[layer])
        ks, vs, count = subset_summaries(ksum, vsum, self.k_pre[layer], self.v_pre[layer], ids, picked, P, self.inv)
        if self.check:                           # from the exact index and the counts actually used
            hit = torch.zeros(T, dtype=torch.long, device=dev).index_add_(0, exact, torch.ones_like(exact))
            cold = tok[hit[tok] == 0]
            check_cover(T, exact, cold)
            if not torch.equal(torch.bincount(torch.searchsorted(ids, cold // P), minlength=n), count):
                raise ValueError(f'{PARTITION}: a cold summary does not count its page\'s unselected tokens')
        bias = torch.where(count > 0, count.clamp(min=1).float().log(), float('-inf'))
        return attend(q, k.index_select(1, exact), v.index_select(1, exact), scaling, ks, vs, bias)


def _arm(name):
    """(arm, attention class): A3 is E4's own arm and path at its budget."""
    if name in ABL:
        return ABL[name], AblationAttention
    return arms.ARMS['E4' if name == 'A3' else name], arms.ArmAttention


def a3_share(selected, t0, P, sink, w_recent):
    """Mean over steps of |exact positions| / T, the cache holding T = t0 + i + 1 at step i; from A3's logged selection."""
    sel = selected[min(selected)]
    shares = []
    for i, s in enumerate(sel):
        T = t0 + i + 1
        _, tail = pages.layout(T, w_recent, P, sink)
        shares.append((sink + len(s) * P + T - tail) / T)
    return sum(shares) / len(shares)


def run_question(model, tokens, row, *, w_recent, card, commit, build, small=None):
    """Returns (ablation summary, arrays). `small` overrides P / sink / M / steps / w_recent for the CPU tests only."""
    s = {'P': P, 'sink': SINK, 'M': M, 'steps': WINDOW, **(small or {})}
    ws, we, steps = row['window_start'], row['window_end'], s['steps']
    if we - ws != steps:
        raise ValueError(f'window [{ws}, {we}) is not {steps} steps')
    kw = dict(P=s['P'], sink=s['sink'], w_recent=s.get('w_recent', w_recent))
    m = {name: budget(name, we, kw['w_recent'], P=s['P'], sink=s['sink'], M=s['M']) for name in ORDER}
    pre = arms.prefill(model, tokens, ws)
    e1 = arms.decode(model, pre, tokens, steps, arms.ARMS['E1'], M=s['M'], **kw)
    lp1 = torch.log_softmax(e1.logits, -1)
    finite, n_steps = {'E1': bool(torch.isfinite(e1.logits).all())}, {'E1': e1.logits.shape[0]}
    del e1
    kl, partition, share = {}, True, math.nan
    for name in ORDER:
        arm, attention = _arm(name)
        try:
            r = arms.decode(model, pre, tokens, steps, arm, M=m[name], attention=attention, **kw)
        except ValueError as e:
            if not str(e).startswith(PARTITION):
                raise
            print(f'{name}: {e}', file=sys.stderr)
            partition = False
            break
        finite[name], n_steps[name] = bool(torch.isfinite(r.logits).all()), r.logits.shape[0]
        kl[name] = _kl_flip_s2(lp1, r.logits)[0]
        if name == 'A3':
            share = a3_share(r.selected, ws, kw['P'], kw['sink'], kw['w_recent'])
        del r
    del pre, lp1
    kl = torch.stack([kl.get(n, torch.full((steps,), math.nan)) for n in ORDER])
    summary = dict(pool=row['pool'], id=row['id'], window_start=ws, window_end=we,
                   kl_mean={n: float(kl[i].mean()) for i, n in enumerate(ORDER)},
                   kl_p99={n: float(torch.quantile(kl[i].double(), 0.99)) for i, n in enumerate(ORDER)},
                   a3_M=m['A3'], a3_share=share, harness_commit=commit, card=card, build=build,
                   invariants=dict(finite=all(finite.values()), kl_nonneg=bool((kl >= -1e-6).all()),
                                   steps=len(n_steps) == len(ORDER) + 1 and all(n == steps for n in n_steps.values()),
                                   partition=partition))
    arr = dict(kl=kl.numpy(), arms=np.array(ORDER), token_ids=tokens[ws:we].cpu().numpy())
    return schema.validate_ablation(summary), arr


def run(model, rows, tokens_of, out, *, w_recent, card, commit, build, small=None):
    """Every row in order, skipping questions already written; development only, so always fail-closed."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'STOP').exists():
        raise Stop(f"{out / 'STOP'} exists: a fail-closed stop is not resumed ({(out / 'STOP').read_text().strip()})")
    done = []
    for row in rows:
        stem = f"{row['pool']}-{row['id']}"
        if (out / f'{stem}.json').exists():
            continue
        t0 = time.time()
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        summary, arr = run_question(model, tokens_of(row), row, w_recent=w_recent, card=card, commit=commit, build=build,
                                    small=small)
        bad = [k for k, v in summary['invariants'].items() if not v]
        if bad:
            (out / 'STOP').write_text(f'{stem}: invariants failed: {bad}\n')
            raise Stop(f'{stem}: invariants failed: {bad}')
        np.savez_compressed(out / f'{stem}.npz', **arr)
        write_json_atomic(out / f'{stem}.json', summary)
        peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
        reserved = torch.cuda.max_memory_reserved() / 2**30 if cuda else 0.0
        print(f"ablation {stem} T={row['window_end']} seconds={time.time() - t0:.1f} peak_gb={peak:.2f} "
              f'reserved_gb={reserved:.2f}', flush=True)
        done.append(row['id'])
    return done


def select_rows(cen, ids, longest=False):
    """The census rows of `ids`, in that order; each must be a gate row (and in gate_ids when the census lists them).
    longest: only the row with the largest window end (the smoke's)."""
    by_id = {r['id']: r for r in cen['rows']}
    gate = set(cen['gate_ids'])
    bad = [i for i in ids if i not in by_id or by_id[i]['stratum'] != 'gate' or (gate and i not in gate)]
    if bad:
        raise SystemExit(f'not a gate row of this census: {bad}')
    rows = [by_id[i] for i in ids]
    return [max(rows, key=lambda r: r['window_end'])] if longest and rows else rows


# --- the report --------------------------------------------------------------------------------------------------------------

def build_report(rows):
    """The registered readout per arm against E3 (and E4): n, the median per-question kl_mean ratios, the paired sign test
    against E3; A3's mean exact share. Refuses an empty set, a failed invariant, a repeated id, or mixed runs."""
    if not rows:
        raise ValueError('no ablation summaries')
    for k in ('pool', 'harness_commit', 'card', 'build'):
        if len({r[k] for r in rows}) > 1:
            raise ValueError(f'the summaries mix {k}: {sorted({r[k] for r in rows})}')
    failed = [r['id'] for r in rows if not all(r['invariants'].values())]
    if failed:
        raise ValueError(f'invariants failed for {failed}')
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('a question is counted twice')
    out = {}
    for a in ORDER[1:]:
        x = [r['kl_mean'][a] for r in rows]
        out[a] = dict(n=len(rows),
                      ratio_e3_median=float(np.median([xi / r['kl_mean']['E3'] for xi, r in zip(x, rows, strict=True)])),
                      ratio_e4_median=float(np.median([xi / r['kl_mean']['E4'] for xi, r in zip(x, rows, strict=True)])),
                      sign_e3=sign_test(x, [r['kl_mean']['E3'] for r in rows]))
    return dict(n=len(rows), ids=ids, pool=rows[0]['pool'], harness_commit=rows[0]['harness_commit'], card=rows[0]['card'],
                build=rows[0]['build'], arms=out, a3_share_mean=float(np.mean([r['a3_share'] for r in rows])),
                a3_M={r['id']: r['a3_M'] for r in rows},
                note='development rows only, exploratory (#99); KL ratios are per-question kl_mean ratios, medians by '
                     'numpy.median; the sign test is report.sign_test against E3')


def write_report(src, out):
    rows = [schema.validate_ablation(json.loads(p.read_text(encoding='utf-8'))) for p in sorted(Path(src).glob('*.json'))]
    rep = build_report(rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / 'report.json', rep)
    return rep


def table(rep):
    # sign_test's `outcome` is G2's gate vocabulary; this reading is exploratory, so the table prints wins, losses and p only
    lines = [f"ablation readout (exploratory, development rows): n {rep['n']}, harness {rep['harness_commit']}, {rep['build']}",
             f"{'arm':<4} {'n':>3} {'KL/E3 med':>10} {'KL/E4 med':>10} {'wins':>5} {'losses':>6} {'p':>8}"]
    for a, r in rep['arms'].items():
        st = r['sign_e3']
        lines.append(f"{a:<4} {r['n']:>3} {r['ratio_e3_median']:>10.3f} {r['ratio_e4_median']:>10.3f} {st['wins']:>5} "
                     f"{st['losses']:>6} {st['p']:>8.4f}")
    lines.append(f"A3 mean exact share of T: {rep['a3_share_mean']:.3f}")
    return '\n'.join(lines)


# --- the command line --------------------------------------------------------------------------------------------------------

def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('--report', help='DIR of ablation summaries: write the readout (report.json) into --out, then stop')
    a.add_argument('--out', required=True)
    a.add_argument('--model')
    a.add_argument('--census', help="the development census; each row's `tok` is the file replayed")
    a.add_argument('--card')
    a.add_argument('--commit', help='the harness commit (recorded)')
    a.add_argument('--ids', nargs='+', default=list(REGISTERED_IDS), help='bare census ids; default: the 18 registered')
    a.add_argument('--limit', type=int)
    a.add_argument('--longest', action='store_true', help='only the id with the largest census window end (the smoke)')
    a.add_argument('--device', default='cuda')
    args = a.parse_args(argv)
    if not args.report and (missing := [f'--{k}' for k in ('model', 'census', 'card', 'commit') if getattr(args, k) is None]):
        a.error(f'a replay needs {missing}')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.report:
        print(table(write_report(args.report, args.out)))
        return 0
    cen = schema.validate_census(json.loads(Path(args.census).read_text(encoding='utf-8')))
    if cen['w_recent'] is None:
        raise SystemExit(f"{args.census}: no W_recent was chosen (decision {cen['decision']})")
    rows = select_rows(cen, args.ids, longest=args.longest)
    rows = rows[:args.limit] if args.limit else rows

    def tokens_of(row):                          # #91: the file the census read, a continuation's included
        return torch.from_numpy(np.load(row['tok']).astype(np.int64)).to(args.device)

    model = load_model(args.model, args.device)
    try:
        run(model, rows, tokens_of, args.out, w_recent=cen['w_recent'], card=args.card, commit=args.commit,
            build=f'{BUILD_LABEL} · {args.card}')
    except Stop as e:
        print(f'STOP: {e}', file=sys.stderr)
        raise SystemExit(STOP_EXIT) from e
    return 0


if __name__ == '__main__':
    sys.exit(main())
