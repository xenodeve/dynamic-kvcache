"""Pre-registered analysis of the paper rows, claim by claim (PROTOCOL §1 Q1-Q4, §3 A/A, §2 truncation control, §7).

Unit and test (PROTOCOL §1): KL / NLL rows are per document, so every CI is a paired percentile bootstrap over
documents (the same resampled documents for both arms of a difference); RULER rows are per sample, paired bootstrap
over samples plus an exact McNemar test on fully-correct answers. Every bootstrap is seeded from ``config.seed`` and
the comparison's label (sha256), so adding a comparison never shifts another's CI and a rerun is byte-identical.

  Q1  KL(ref || arm), ref = each length's recorded ref_arm (dense f16, or q8_0 where dense does not fit; reported
      as kl_vs): mean and p50/p90/p95/p99 of the per-token KL per document, top-1 agreement. Percentiles
      come from the ``--per-token`` dump (engine's nearest-rank rule) when every row of the arm has it; otherwise
      the engine row's p50/p90/p99 and p95 = "unavailable", never interpolated.
  Q2  paired difference SFA16 - q8_0 and SFA16 - q4_0 in nats of mean KL. "closer" when the CI upper bound < 0;
      "comparable" only when the CI upper bound <= ``margin_nats`` (pre-registered in the config from the A/A
      floor); with no margin in the config there is no "comparable" verdict.
      ``ratio_bar`` {baseline, ratio, min_n} (#114, pre-registered because the A/A floor is 0): the median over
      documents of KL(SFA16)/KL(baseline), the statistic #114 is written in, with a doc-resampling bootstrap CI;
      "within_bar" when the CI upper bound <= ratio, "outside_bar" when the lower bound > ratio, else
      "inconclusive"; n < min_n gives "insufficient_n". A zero-KL baseline
      document counts as an infinite ratio (1 when both are 0), never dropped.
      analysis.json is strict JSON: a non-finite float is written as the string "inf", "-inf" or "nan", so a numeric
      field (ci, mean, median_ratio) may hold one of those strings.
  Q3  dNLL = NLL(arm) - NLL(dense) of the true next token, and the PPL ratio exp(dNLL).
  Q4  RULER score per task and length (RULER's string match per sample), paired differences vs the reference.
      Per-arm scores and the mean over tasks use only samples OK in every ``ruler_arms`` arm (``dropped`` per arm);
      the mean over tasks uses only tasks every arm at that length was scored on (``mean_tasks_excluded``).
  A/A the dense-vs-dense arm's KL (the floor) and the SFA16 repeat (determinism). Final rows without an A/A arm
      take the floor from ``aa_floor_nats`` (pre-registered from the pilot A/A: nats >= 0, or {L: nats}); with
      neither, Q2 and the truncation control are "refused_no_aa_floor" (never a floor of 0).
  Truncation control: window - SFA16 in mean KL; when its CI lower bound is not above the margin (0 without one),
      the verdict is "tail_only": Q1-Q3 measure only the exact tail and the quality claim must rest on RULER.

Only final rows (``phase == "final"``) with status OK enter a claim; pilot rows never do. A final claim row must
record ``pin_commit`` == pin.json ``fork_commit`` and a ``fork_commit`` that names it (else refused). Rows of one model are
never pooled across GGUF, fork commit, binary or GPU (``PoolingError``). A document missing an arm is dropped from
that comparison only, and listed.

  python -m phase4.paper.analyze --rows out/final/rows.jsonl --config prereg.json --out report
  (refused, exit 4, unless every final row carries prereg_sha256 == sha256 of --config: run.py --prereg-config)
  -> report.json + report.md
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from phase4.paper import common

KL_STATS = ("kl_mean", "kl_p50", "kl_p90", "kl_p99", "top1_agree")
PCTS = {"kl_p50": 0.50, "kl_p90": 0.90, "kl_p95": 0.95, "kl_p99": 0.99}


def nearest_rank(values, q):
    """The engine's percentile (paper-eval-lib.h): sorted v[llround(q * (n - 1))]."""
    v = sorted(values)
    return v[min(int(math.floor(q * (len(v) - 1) + 0.5)), len(v) - 1)]
DEFAULTS = {"seed": 182, "n_boot": 10000, "alpha": 0.05, "reference_arm": "dense", "aa_arm": "dense_aa",
            "sfa16_arm": "sfa16", "sfa16_repeat_arm": "sfa16_rep", "baselines": ["q8_0", "q4_0"],
            "window_arm": "window", "margin_nats": None, "aa_floor_nats": None, "ruler_reference": "dense",
            "ruler_arms": ["dense", "q8_0", "q4_0", "sfa16"], "ratio_bar": None}


EXIT_PREREG = 4


class PreregError(Exception):
    """Final rows were not run under the pre-registration config given to the analysis."""


def check_prereg(rows, config_sha256):
    """Every final row must carry ``prereg_sha256`` equal to the sha256 of the --config file (run.py records it)."""
    final = [r for r in rows if r.get("phase", "final") == "final"]
    seen = collections.Counter(r.get("prereg_sha256") for r in final)
    if final and set(seen) != {config_sha256}:
        raise PreregError("prereg: --config sha256 is %s, the final rows carry %s"
                          % (config_sha256, dict(seen)))


class PoolingError(Exception):
    """Rows of one model come from more than one build (GGUF, fork commit, binary or GPU)."""


def sub_seed(seed, label):
    return int.from_bytes(hashlib.sha256(("%s|%s" % (seed, label)).encode()).digest()[:8], "little")


def bootstrap_ci(x, seed, n_boot, alpha=0.05):
    """Percentile CI of the mean of ``x`` (already paired differences when comparing two arms)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return (None, None)
    rng = np.random.Generator(np.random.PCG64(seed))
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p (binomial on the discordant pairs b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def summary(x, cfg, label):
    x = [v for v in x if v is not None]
    lo, hi = bootstrap_ci(x, sub_seed(cfg["seed"], label), cfg["n_boot"], cfg["alpha"])
    return {"mean": float(np.mean(x)) if x else None, "ci": [lo, hi], "n": len(x)}


def _build(r):
    gpu = r.get("gpu") or {}
    return (r.get("gguf_sha256"), r.get("fork_commit"), json.dumps(r.get("binary_sha256"), sort_keys=True),
            gpu.get("name") if isinstance(gpu, dict) else gpu)


def check_dense_kv(rows, aa_arm="dense_aa"):
    """dense* rows are the reference, the A/A arm and the RULER reference: per (model, L) they carry one recorded KV
    type (f16 where dense fits, q8_0 at a q8_0-reference length, matching B-M1's per-length reference), a KL row
    read against a dense* reference names that same type, and a dense* or A/A KL row runs exactly its own
    reference's KV type (with a q8_0 reference, an f16 "A/A" row is not an A/A)."""
    for r in rows:
        if r.get("kind") == "kl" and (str(r.get("arm")).startswith("dense") or r.get("arm") == aa_arm) \
                and (r.get("ctk"), r.get("ctv")) != (r.get("ref_ctk"), r.get("ref_ctv")):
            raise ValueError("model %s: dense/A-A arm %s at L=%s runs %s/%s, its reference %s runs %s/%s"
                             % (r.get("model"), r.get("arm"), r.get("L"), r.get("ctk"), r.get("ctv"),
                                r.get("ref_arm"), r.get("ref_ctk"), r.get("ref_ctv")))
    kv = collections.defaultdict(set)
    for r in rows:
        if str(r.get("arm")).startswith("dense"):
            kv[(r.get("model"), r.get("L"))].add((r.get("ctk"), r.get("ctv")))
    for r in rows:
        if r.get("kind") == "kl" and str(r.get("ref_arm")).startswith("dense"):
            kv[(r.get("model"), r.get("L"))].add((r.get("ref_ctk"), r.get("ref_ctv")))
    for (model, L), pairs in kv.items():
        if len(pairs) != 1 or None in next(iter(pairs)):
            raise ValueError("model %s, L=%s: dense arms (reference, A/A) must share one recorded ctk/ctv, got %s"
                             % (model, L, sorted(map(str, pairs))))


def check_pin(rows, pin):
    """Final claim rows come from the engine pin: ``pin_commit`` recorded as the pin and every stamp in ``fork_commit``
    naming it (rev 4's commit_matches: a short id or ``<id>-archive``; a dirty or git-less stamp never matches); a KL
    row read against a reference (every arm but the reference arm) has a ``ref_fork_commit`` that names it too."""
    for r in rows:
        if r.get("phase", "final") != "final":
            continue
        stamps = str(r.get("fork_commit") or "").split(",")
        if r.get("pin_commit") != pin or not all(common.commit_matches(c, pin) for c in stamps):
            raise ValueError("row %s: fork_commit %r / pin_commit %r is not the engine pin %s"
                             % (r.get("key") or (r.get("arm"), r.get("doc") or r.get("task"), r.get("L")),
                                r.get("fork_commit"), r.get("pin_commit"), pin))
        ref_stamps = str(r.get("ref_fork_commit") or "").split(",")
        if r.get("kind") == "kl" and r.get("arm") != r.get("ref_arm") \
                and not all(common.commit_matches(c, pin) for c in ref_stamps):   # its reference is a pin build too
            raise ValueError("row %s: read against a reference of ref_fork_commit %r, not the engine pin %s"
                             % (r.get("key") or (r.get("arm"), r.get("doc"), r.get("L")), r.get("ref_fork_commit"), pin))


def check_pooling(rows):
    builds = collections.defaultdict(set)
    for r in rows:
        builds[r.get("model")].add(_build(r))
    for model, b in builds.items():
        if len(b) > 1:
            raise PoolingError("model %s: rows from %d builds (gguf, fork, binary, gpu): %s"
                               % (model, len(b), sorted(map(str, b))))


NO_FLOOR = "refused_no_aa_floor"


def verdict_q2(ci, margin, floor):
    """§7: a difference inside the A/A floor is a tie, so "closer" needs the whole CI below -floor. With no floor
    (no A/A rows and no pre-registered ``aa_floor_nats``) there is no verdict: a missing floor is never 0."""
    hi = ci[1]
    if hi is None:
        return "no_data"
    if floor is None:
        return NO_FLOOR
    if hi < -floor:
        return "closer"
    if hi < 0:
        return "tie_within_aa_floor"
    if margin is None:
        return "no_margin_preregistered"
    return "comparable" if hi <= margin else "not_comparable"


def paired(by, a, b, docs_all, key, cfg, label):
    common_docs = sorted(set(by.get(a, {})) & set(by.get(b, {})))
    diffs = [by[a][d][key] - by[b][d][key] for d in common_docs]
    s = summary(diffs, cfg, label)
    s["dropped"] = sorted(set(docs_all) - set(common_docs))
    return s


def _floor_value(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        raise ValueError("aa_floor_nats must be a finite number >= 0 (or {L: nats}), got %r" % (v,))
    return float(v)


def preregistered_floor(cfg, L):
    """``aa_floor_nats``: one number for every length, or {L: nats}; None when absent (no floor at L)."""
    v = cfg.get("aa_floor_nats")
    if v is None:
        return None
    if isinstance(v, dict):
        vals = {str(k): _floor_value(x) for k, x in v.items()}
        return vals.get(str(L))
    return _floor_value(v)


def reference_of(rows, L):
    """The arm every KL row at this length was read against (run.py records ``ref_arm``/``ref_ctk``/``ref_ctv``):
    dense f16 normally, q8_0 where dense does not fit (PROTOCOL §5). One reference per length, or refuse."""
    refs = {(r.get("ref_arm"), r.get("ref_ctk"), r.get("ref_ctv")) for r in rows}
    if len(refs) != 1 or None in next(iter(refs)):
        raise ValueError("KL rows at L=%s: need one recorded reference (ref_arm, ref_ctk, ref_ctv), got %s"
                         % (L, sorted(map(str, refs))))
    arm, ctk, ctv = refs.pop()
    return arm, {"arm": arm, "ctk": ctk, "ctv": ctv}


def ratio_bar_of(cfg):
    """``ratio_bar`` {baseline, ratio, min_n?}: #114's bar (median per-document KL ratio vs q8_0 <= 1.5), pre-registered;
    None when absent. The baseline must be one of ``baselines`` so a typo cannot silently burn the pre-registration."""
    rb = cfg.get("ratio_bar")
    if rb is None:
        return None
    ok = isinstance(rb, dict)
    r, n = (rb.get("ratio"), rb.get("min_n", 5)) if ok else (None, None)
    if (not ok or not isinstance(cfg["baselines"], list) or rb.get("baseline") not in cfg["baselines"]
            or isinstance(r, bool)
            or not isinstance(r, (int, float)) or not math.isfinite(r) or r <= 0
            or isinstance(n, bool) or not isinstance(n, int) or n < 2):
        raise ValueError("ratio_bar must be {baseline: one of %s, ratio: number > 0, min_n: int >= 2}, got %r"
                         % (cfg["baselines"], rb))
    return rb["baseline"], float(r), n


def doc_ratio(s, b):
    """KL(sfa)/KL(base) for one document; a zero baseline counts as inf (or 1 when both are exactly 0), never dropped,
    because dropping it would flatter the arm whose KL is the numerator."""
    if b > 0:
        return s / b
    return 1.0 if s == 0 else math.inf


def ratio_bar(by, sfa, rb, ref, docs_all, cfg, L):
    """#114 as written: the median over documents of KL(sfa)/KL(base). Its CI is a doc-resampling bootstrap of the
    median (inverted-CDF quantiles, so inf ratios stay inf); "within_bar" when the CI upper bound <= ratio,
    "outside_bar" when the lower bound > ratio, else "inconclusive" (a point median under the bar is not a pass)."""
    base, ratio, min_n = rb
    out = {"baseline": base, "ratio": ratio, "min_n": min_n, "arm": sfa}
    if base == ref:   # KL here is measured against the baseline itself: the bar is undefined, not missing
        return dict(out, median_ratio=None, ci=[None, None], n=0, n_zero_baseline=0, dropped=[],
                    verdict="baseline_is_the_reference")
    ds = sorted(d for d in set(by.get(sfa, {})) & set(by.get(base, {}))
                if common.finite(by[sfa][d].get("kl_mean")) and common.finite(by[base][d].get("kl_mean")))
    x = np.array([doc_ratio(by[sfa][d]["kl_mean"], by[base][d]["kl_mean"]) for d in ds], dtype=np.float64)
    lo = hi = med = None
    if x.size:
        rng = np.random.Generator(np.random.PCG64(sub_seed(cfg["seed"], "ratio_bar|%s|%s|%s" % (L, sfa, base))))
        meds = np.median(x[rng.integers(0, x.size, size=(cfg["n_boot"], x.size))], axis=1)
        a = cfg["alpha"]
        lo, hi = (float(v) for v in np.quantile(meds, [a / 2, 1 - a / 2], method="inverted_cdf"))
        med = float(np.median(x))
    verdict = ("no_data" if hi is None else "insufficient_n" if x.size < min_n
               else "within_bar" if hi <= ratio else "outside_bar" if lo > ratio else "inconclusive")
    return dict(out, median_ratio=med, ci=[lo, hi], n=int(x.size), n_zero_baseline=sum(
        1 for d in ds if by[base][d]["kl_mean"] <= 0), dropped=sorted(set(docs_all) - set(ds)), verdict=verdict)


def analyze_kl(rows, cfg):
    out = {}
    preregistered_floor(cfg, 0)   # validate up front, even where every length has A/A rows
    rb = ratio_bar_of(cfg)
    sfa, rep, aa, win = cfg["sfa16_arm"], cfg["sfa16_repeat_arm"], cfg["aa_arm"], cfg["window_arm"]
    margin = cfg.get("margin_nats")
    for L in sorted({r["L"] for r in rows}):
        by = collections.defaultdict(dict)
        for r in rows:
            if r["L"] == L:
                by[r["arm"]][r["doc"]] = r
        ref, kl_vs = reference_of([r for r in rows if r["L"] == L], L)
        docs_all = sorted(by.get(ref, {}))
        res = {"kl_vs": kl_vs, "n_docs": len(docs_all), "q1": {}, "q2": {}, "q3": {}}
        for arm in sorted(a for a in by if a != ref):
            docs = sorted(by[arm])
            q1 = {k: summary([by[arm][d].get(k) for d in docs], cfg, "q1|%s|%s|%s" % (L, arm, k))
                  for k in ("kl_mean", "top1_agree")}
            if docs and all(by[arm][d].get("tok_kl") for d in docs):
                for k, q in PCTS.items():   # every percentile from the per-token dump, one rule
                    q1[k] = summary([nearest_rank(by[arm][d]["tok_kl"], q) for d in docs], cfg,
                                    "q1|%s|%s|%s" % (L, arm, k))
                q1["percentile_source"] = "per_token"
            else:
                for k in ("kl_p50", "kl_p90", "kl_p99"):
                    q1[k] = summary([by[arm][d].get(k) for d in docs], cfg, "q1|%s|%s|%s" % (L, arm, k))
                q1["kl_p95"] = "unavailable"
                q1["percentile_source"] = "engine_row"
            res["q1"][arm] = q1
            dn = [by[arm][d]["nll_mean"] - by[arm][d]["ref_nll_mean"] for d in sorted(by[arm])
                  if common.finite(by[arm][d].get("nll_mean")) and common.finite(by[arm][d].get("ref_nll_mean"))]
            s = summary(dn, cfg, "q3|%s|%s" % (L, arm))
            res["q3"][arm] = {"dnll": s, "ppl_ratio": {
                "mean": math.exp(s["mean"]) if s["mean"] is not None else None,
                "ci": [math.exp(v) if v is not None else None for v in s["ci"]]}}
        if aa in by:
            vals = [by[aa][d]["kl_mean"] for d in sorted(by[aa])]
            s = summary(vals, cfg, "aa|%s" % L)
            res["aa"] = {"kl_mean": s, "bit_identical": all(v == 0 for v in vals),
                         "floor": max(0.0, s["ci"][1]) if s["ci"][1] is not None else None, "max": max(vals)}
            if margin is not None and res["aa"]["floor"] is not None and margin < res["aa"]["floor"]:
                res["aa"]["warning"] = "margin_nats is below the A/A floor: a 'comparable' verdict is inside noise"
        if aa in by:
            floor, source = res["aa"]["floor"], "aa_rows"
        else:   # the pilot's A/A sets the floor (PROTOCOL §3); the final must carry it pre-registered
            floor, source = preregistered_floor(cfg, L), "config:aa_floor_nats"
        res["aa_floor"] = {"nats": floor, "source": source}
        for b in cfg["baselines"]:
            label = "%s-%s" % (sfa, b)
            if b == ref:   # e.g. 128K vs q8_0: the baseline has no KL of its own
                res["q2"][label] = {"mean": None, "ci": [None, None], "n": 0, "dropped": [],
                                    "verdict": "baseline_is_the_reference"}
                continue
            s = paired(by, sfa, b, docs_all, "kl_mean", cfg, "q2|%s|%s" % (L, label))
            s["verdict"] = verdict_q2(s["ci"], margin, floor)
            res["q2"][label] = s
        if rb is not None:
            res["ratio_bar"] = ratio_bar(by, sfa, rb, ref, docs_all, cfg, L)
        if rep in by and sfa in by:
            ds = sorted(set(by[rep]) & set(by[sfa]))
            diff = [max(abs((by[rep][d].get(k) or 0) - (by[sfa][d].get(k) or 0)) for k in ("kl_mean", "nll_mean",
                                                                                          "top1_agree")) for d in ds]
            res["sfa16_repeat"] = {"n": len(ds), "identical": all(x == 0 for x in diff),
                                   "max_abs_diff": max(diff) if diff else None}
        if win in by and sfa in by:
            s = paired(by, win, sfa, docs_all, "kl_mean", cfg, "trunc|%s" % L)
            if floor is None:
                s["verdict"] = NO_FLOOR
            else:
                m = max(margin if margin is not None else 0.0, floor)
                s["verdict"] = "history_matters" if s["ci"][0] is not None and s["ci"][0] > m else "tail_only"
            res["truncation"] = s
        out[str(L)] = res
    return out


def stratified_mean(task_scores, cfg, label):
    """Mean over tasks of the per-task mean; CI by resampling samples within each task."""
    tasks = sorted(task_scores)
    if not tasks:
        return None
    rng = np.random.Generator(np.random.PCG64(sub_seed(cfg["seed"], label)))
    boots = np.zeros(cfg["n_boot"])
    for t in tasks:
        x = np.asarray(task_scores[t], dtype=np.float64)
        boots += x[rng.integers(0, x.size, size=(cfg["n_boot"], x.size))].mean(axis=1)
    boots /= len(tasks)
    lo, hi = np.quantile(boots, [cfg["alpha"] / 2, 1 - cfg["alpha"] / 2])
    return {"mean": float(np.mean([np.mean(task_scores[t]) for t in tasks])), "ci": [float(lo), float(hi)],
            "tasks": tasks}


def analyze_ruler(rows, cfg):
    ref = cfg["ruler_reference"]
    arms = cfg["ruler_arms"]
    comparisons = [(a, ref) for a in arms if a != ref]
    sfa = cfg["sfa16_arm"]
    comparisons += [(sfa, b) for b in cfg["baselines"] if b in arms and sfa in arms]
    out = {}
    for L in sorted({r["L"] for r in rows}):
        res = {"tasks": {}, "stops": {}, "mean_over_tasks": {}}
        at_L = [r for r in rows if r["L"] == L]
        per_arm_task = collections.defaultdict(dict)
        for task in sorted({r["task"] for r in at_L}):
            ok = collections.defaultdict(dict)
            skipped = collections.Counter()
            for r in at_L:
                if r["task"] != task:
                    continue
                if r["status"] == "OK" and r.get("score") is not None:
                    ok[r["arm"]][r["index"]] = float(r["score"])
                else:
                    skipped[r["arm"]] += 1   # missing, not wrong
            # per-arm scores on the paired intersection: the samples OK in every configured arm that ran here, so
            # arms compare the same samples; a configured arm with no OK sample (dense at 128K) is named, not scored.
            missing = [a for a in arms if a not in ok]
            present = [a for a in arms if a in ok]
            both = set.intersection(*(set(ok[a]) for a in present)) if present else set()
            t = {"arms": {}, "paired": {}, "skipped": dict(skipped), "missing_arms": missing,
                 "dropped": {a: len(ok[a]) - len(both) for a in present}}
            if both:
                for a in present:
                    xs = [ok[a][i] for i in sorted(both)]
                    t["arms"][a] = summary(xs, cfg, "r|%s|%s|%s" % (L, task, a))
                    per_arm_task[a][task] = xs
            for a, b in comparisons:
                if a not in ok or b not in ok:
                    continue
                idx = sorted(set(ok[a]) & set(ok[b]))
                s = summary([ok[a][i] - ok[b][i] for i in idx], cfg, "rp|%s|%s|%s-%s" % (L, task, a, b))
                bb = sum(1 for i in idx if ok[b][i] == 1.0 and ok[a][i] != 1.0)
                cc = sum(1 for i in idx if ok[a][i] == 1.0 and ok[b][i] != 1.0)
                s.update(mcnemar_b=bb, mcnemar_c=cc, mcnemar_p=mcnemar_exact(bb, cc))
                t["paired"]["%s-%s" % (a, b)] = s
            res["tasks"][task] = t
        for a in sorted({r["arm"] for r in at_L}):
            res["stops"][a] = dict(sorted(collections.Counter(r.get("stop") for r in at_L
                                                              if r["arm"] == a and r["status"] == "OK").items()))
        # one task set for every arm at this length: the tasks each arm present here was scored on
        scored = [set(t) for t in per_arm_task.values()]
        shared = set.intersection(*scored) if scored else set()
        res["mean_tasks_excluded"] = sorted(set.union(*scored) - shared) if scored else []
        for a, tasks in sorted(per_arm_task.items()):
            res["mean_over_tasks"][a] = stratified_mean({t: tasks[t] for t in shared}, cfg, "rm|%s|%s" % (L, a))
        out[str(L)] = res
    return out


def analyze(rows, cfg, include_pilot=False, pin=None):
    cfg = dict(DEFAULTS, **cfg)
    phases = ("final", "pilot") if include_pilot else ("final",)
    use = [r for r in rows if r.get("phase", "final") in phases and r.get("status") == "OK"]
    provisional = [r for r in use if r.get("provisional")]
    use = [r for r in use if not r.get("provisional")]   # a dirty engine build cannot be traced to source
    rows = [r for r in rows if not r.get("provisional")]
    check_pin(use, common.pin_commit() if pin is None else pin)
    check_pooling(use)
    check_dense_kv(use + [r for r in rows if r.get("kind") == "ruler" and r.get("phase", "final") in phases],
                   cfg["aa_arm"])
    models = {}
    for model in sorted({r.get("model") for r in use}):
        mr = [r for r in use if r.get("model") == model]
        models[model] = {"build": dict(zip(("gguf_sha256", "fork_commit", "binary_sha256", "gpu"), _build(mr[0]), strict=False)),
                         "kl": analyze_kl([r for r in mr if r.get("kind") == "kl"], cfg),
                         "ruler": analyze_ruler([r for r in rows if r.get("kind") == "ruler"
                                                 and r.get("model") == model
                                                 and r.get("phase", "final") in phases], cfg)}
    notes = ["KL percentiles: from the per-token dump (--per-token) when every row of an arm carries it, else the "
             "engine's per-document p50/p90/p99; p95 is then 'unavailable' (never interpolated)."]
    if include_pilot:
        notes.append("PILOT ROWS INCLUDED: not a claim.")
    if provisional:
        notes.append("%d provisional rows (dirty engine build) excluded from every claim." % len(provisional))
    return {"schema": "dkv-paper-analysis/1", "config": cfg, "include_pilot": include_pilot, "models": models,
            "excluded_provisional": len(provisional), "notes": notes}


def json_safe(o):
    """Strict JSON: a non-finite float (an inf ratio bar is a normal outcome) becomes the string "inf"/"-inf"/"nan"."""
    if isinstance(o, float) and not math.isfinite(o):
        return "nan" if o != o else ("inf" if o > 0 else "-inf")
    if isinstance(o, dict):
        return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    return o


def to_json(res):
    return json.dumps(json_safe(res), indent=2, sort_keys=True, allow_nan=False) + "\n"


def _f(v, fmt="%.4g"):
    return "-" if v is None else fmt % v


def _ci(s, fmt="%.4g"):
    if not s or s.get("mean") is None:
        return "-"
    lo, hi = s["ci"]
    return (fmt + " [" + fmt + ", " + fmt + "]") % (s["mean"], lo, hi)


def markdown(res):
    out = ["# DKV paper analysis (#182)", "", "Config: `%s`" % json.dumps(res["config"], sort_keys=True), ""]
    for n in res["notes"]:
        out.append("- " + n)
    for model, m in res["models"].items():
        out += ["", "## %s" % model, "", "Build: `%s`" % json.dumps(m["build"], sort_keys=True)]
        for L, k in m["kl"].items():
            vs = k["kl_vs"]
            out += ["", "### KL vs %s (ctk %s, ctv %s), L = %s (%d documents)" % (vs["arm"], vs["ctk"], vs["ctv"], L,
                                                                              k["n_docs"]), "",
                    "| arm | KL mean | KL p50 | KL p90 | KL p95 | KL p99 | top-1 | dNLL | PPL ratio |",
                    "|---|---|---|---|---|---|---|---|---|"]
            for arm, q in k["q1"].items():
                q3 = k["q3"][arm]
                p95 = q["kl_p95"] if isinstance(q["kl_p95"], str) else _ci(q["kl_p95"])
                out.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    arm, _ci(q["kl_mean"]), _ci(q["kl_p50"]), _ci(q["kl_p90"]), p95, _ci(q["kl_p99"]),
                    _ci(q["top1_agree"]), _ci(q3["dnll"]), _ci(q3["ppl_ratio"])))
            out += ["", "| Q2 paired difference (nats) | mean [95% CI] | n | dropped | verdict |", "|---|---|---|---|---|"]
            for label, s in k["q2"].items():
                out.append("| %s | %s | %d | %s | %s |" % (label, _ci(s), s["n"], ",".join(s["dropped"]) or "-",
                                                          s["verdict"]))
            if "ratio_bar" in k:
                rb = k["ratio_bar"]
                out.append("\nRatio bar (#114): median per-document KL(%s)/KL(%s) = %s [%s, %s], bar %g, n=%d "
                           "(zero-baseline docs %d, dropped %s) -> **%s**" % (
                               rb["arm"], rb["baseline"], _f(rb["median_ratio"]), _f(rb["ci"][0]), _f(rb["ci"][1]),
                               rb["ratio"], rb["n"], rb["n_zero_baseline"], ",".join(rb["dropped"]) or "-",
                               rb["verdict"]))
            if "aa" in k:
                out.append("\nA/A floor: %s, bit-identical: %s%s" % (
                    _ci(k["aa"]["kl_mean"]), k["aa"]["bit_identical"],
                    ("; " + k["aa"]["warning"]) if k["aa"].get("warning") else ""))
            if "sfa16_repeat" in k:
                out.append("\nSFA16 repeat identical: %s (n=%d)" % (k["sfa16_repeat"]["identical"],
                                                                   k["sfa16_repeat"]["n"]))
            if "truncation" in k:
                out.append("\nTruncation control (window - SFA16): %s -> **%s**" % (
                    _ci(k["truncation"]), k["truncation"]["verdict"]))
        for L, r in m["ruler"].items():
            out += ["", "### RULER, L = %s" % L, "", "| task | arm | score [95% CI] | n | skipped | dropped (unpaired) |",
                    "|---|---|---|---|---|---|"]
            for task, t in r["tasks"].items():
                for arm, s in t["arms"].items():
                    out.append("| %s | %s | %s | %d | %d | %d |" % (task, arm, _ci(s, "%.3f"), s["n"],
                                                                    t["skipped"].get(arm, 0), t["dropped"].get(arm, 0)))
                if t["missing_arms"]:
                    out.append("| %s | no OK sample: %s | - | 0 | - | - |" % (task, ",".join(t["missing_arms"])))
            out += ["", "| task | paired | mean [95% CI] | McNemar b/c | p |", "|---|---|---|---|---|"]
            for task, t in r["tasks"].items():
                for label, s in t["paired"].items():
                    out.append("| %s | %s | %s | %d/%d | %.3g |" % (task, label, _ci(s, "%.3f"), s["mcnemar_b"],
                                                                   s["mcnemar_c"], s["mcnemar_p"]))
            for arm, s in r["mean_over_tasks"].items():
                out.append("\nMean over %d task(s), %s: %s; stops %s" % (len(s["tasks"]) if s else 0, arm,
                                                                         _ci(s, "%.3f"), r["stops"].get(arm)))
            if r["mean_tasks_excluded"]:
                out.append("\nMean over tasks excluded: %s (not scored in every arm)" % ", ".join(r["mean_tasks_excluded"]))
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", action="append", required=True)
    p.add_argument("--config", required=True, help="pre-registered analysis config (JSON)")
    p.add_argument("--out", required=True, help="output prefix: writes <out>.json and <out>.md")
    p.add_argument("--include-pilot", action="store_true", help="pilot rows too (instrument checks; never a claim)")
    a = p.parse_args(argv)
    rows = [r for path in a.rows for r in common.read_jsonl(path)]
    try:
        check_prereg(rows, common.sha256_file(a.config))
    except PreregError as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return EXIT_PREREG
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    res = analyze(rows, cfg, a.include_pilot)
    common.atomic_write_text(a.out + ".json", to_json(res))
    common.atomic_write_text(a.out + ".md", markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
