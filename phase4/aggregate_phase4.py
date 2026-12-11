#!/usr/bin/env python3
"""Aggregate the Phase 4 Colab results into one JSON + a compact markdown table.

    python phase4/aggregate_phase4.py [--runs DIR] [--backups DIR] [--pin F] [--out-json F] [--out-md F]

Sources per session: everything under the pulled run dir named in SESSION_DIR (recursively, plain files and
``*.tar.gz`` packs), the backup-pull ``latest``/``history`` dirs and ``<backups>/_tmp/<session>-*.tar.gz``.

Rev 4 (M9, S-6, §16.5):
- A *candidate* is one directory, or one directory inside one pack, holding a ``summary.json`` or
  ``run_state.json``. Every kind of result is taken from the single best candidate, so gates, counts and rows
  never come from two different runs. ``archive-*`` and ``logs`` directories are skipped.
- Candidates rank by the run's own ``updated_at``/``generated_at`` and result count, never by the local file
  mtime (that is the download time).
- ``gates-v3.json`` (a rescore of recorded rows) is used only when its ``model_id`` matches and it was made from
  the chosen state (same directory, or its ``state_file`` is that state), and never over a rev-4 state.
  ``gate_summary`` is recounted from the gates actually reported.
- Pin (review A-M3): the VM checks each row only against the commit setup_and_build.sh read from the tarball.
  Here every engine stamp the chosen run's rows name (state results, bench/ladder CSV rows, multislot rows) must
  match ``third_party/llama.cpp-dkv/pin.json`` ``fork_commit`` by the suite's own ``commit_matches`` rule.  A run
  with a stamp that does not, or with no stamp at all, or read with no readable pin, is ``not-pinned``.
- status: missing > fail-closed > not-pinned > cut > provisional > final.
"""
import argparse
import csv
import glob
import importlib.util
import json
import os
import sys
import tarfile

RUNS = r"C:\Strata-exp\phase4-runs"
BACKUPS = r"C:\Strata-exp\phase4-backups"
OUT_JSON = r"C:\Strata-exp\phase4-runs\phase4-aggregate.json"
OUT_MD = r"C:\Strata-exp\phase4-runs\phase4-aggregate.md"
HERE = os.path.dirname(os.path.abspath(__file__))
PIN = os.path.join(os.path.dirname(HERE), "third_party", "llama.cpp-dkv", "pin.json")


def _suite_module():
    # The VM check's own rule, loaded by path so the aggregator cannot drift from it.
    spec = importlib.util.spec_from_file_location("phase4_suite_rules", os.path.join(HERE, "run_vm_suite.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


commit_matches = _suite_module().commit_matches

SESSION_DIR = {
    "p4b1": "w1-b1-qwen3-14b",
    "p4b2": "w1-b2-llama31-8b",
    "p4b3": "w1-b3-gemma3-12b",
    "p4d1": "w1-d1-qwen25-7b-1m",
    "p4d3": "w2-d3-qwen35-4b",
    "p4d2": "w2-d2-qwen4-35b-a3b",
    # reruns (Wave 2/3) — suite rev 3 semantics, re-scored without new measurement
    "p4b3r": "w2-pulled/p4b3r-ext",
    "p4d1r": "w1-d1r-qwen25-7b-1m",
    "p4b1r": "w3-b1r-qwen3-14b",
    "p4b2r": "w3-b2r-pulled",
    "p4b2r2": "w3-b2r2-llama31-8b",
    # S-6: b1q was never aggregated (§12.7).  b1d is not a suite session (it runs
    # the eval tool directly and writes no summary/state), so it is not listed.
    "p4b1q": "w3-b1q-qwen3-14b",
}
MODELS = {"B1": "Qwen3-14B", "B2": "Llama-3.1-8B", "B3": "Gemma-3-12B",
          "D1": "Qwen2.5-7B-1M", "D3": "Qwen3.5-4B (YaRN 4x)", "D2": "Qwen4-35B-A3B"}
# Q6: curves-1m.csv duplicated curves-1m.json and nothing read it.
KINDS = {"summary.json": "summary", "run_state.json": "state",
         "gates-v3.json": "gates_v3",
         "bench_sweep.csv": "bench", "ladder.csv": "ladder",
         "curves-1m.json": "curves_json",
         "multislot.json": "multislot"}
FAIL_CLOSED_GATES = ("G1", "G9", "G8")
SKIP_DIRS = ("logs",)


def load_csv_text(text):
    try:
        return list(csv.DictReader(text.splitlines()))
    except Exception:
        return None


def is_result_file(base):
    return base in KINDS or (base.startswith("FAIL_CLOSED_") and base.endswith(".json"))


def decode(base, raw):
    """(kind, object) for a result file's basename and bytes."""
    text = raw.decode("utf-8", "replace")
    if base.startswith("FAIL_CLOSED_"):
        try:
            return "fail_closed", json.loads(text)
        except Exception:
            return "fail_closed", {"gate": base[len("FAIL_CLOSED_"):-len(".json")]}
    key = KINDS[base]
    if base.endswith(".json"):
        try:
            return key, json.loads(text)
        except Exception:
            return key, None
    return key, load_csv_text(text)


def _skipped(parts):
    return any(p.startswith("archive-") or p in SKIP_DIRS for p in parts)


def _norm(path):
    return os.path.normcase(os.path.abspath(str(path)))


def _add(cands, key, where, kind, obj, src):
    c = cands.setdefault(key, {"where": where, "container": key, "files": {}, "sources": {},
                               "fail_closed": []})
    if obj is None:
        return
    if kind == "fail_closed":
        c["fail_closed"].append(obj if isinstance(obj, dict) else {})
    elif kind not in c["files"]:
        c["files"][kind] = obj
        c["sources"][kind] = src


def session_roots(session, runs, backups):
    roots = []
    d = SESSION_DIR.get(session)
    if d:
        roots.append(os.path.join(runs, d))
    roots.append(os.path.join(backups, session, "latest"))
    roots.append(os.path.join(backups, session, "history"))
    return [r for r in roots if os.path.isdir(r)]


def collect(session, runs, backups):
    """Every candidate for a session: one per directory, and one per directory inside each pack."""
    cands = {}
    packs = set(glob.glob(os.path.join(backups, "_tmp", "%s-*.tar.gz" % session)))
    for root in session_roots(session, runs, backups):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not _skipped([d])]
            for name in filenames:
                path = os.path.join(dirpath, name)
                if name.endswith(".tar.gz"):
                    packs.add(path)
                elif is_result_file(name):
                    try:
                        with open(path, "rb") as f:
                            kind, obj = decode(name, f.read())
                    except OSError:
                        continue
                    _add(cands, _norm(dirpath), dirpath, kind, obj, path)
    for pack in sorted(packs):
        try:
            with tarfile.open(pack, "r:gz") as tf:
                for m in tf.getmembers():
                    parts = m.name.replace("\\", "/").split("/")
                    if not m.isfile() or _skipped(parts[:-1]) or not is_result_file(parts[-1]):
                        continue
                    kind, obj = decode(parts[-1], tf.extractfile(m).read())
                    inner = "/".join(parts[:-1])
                    _add(cands, _norm(pack) + "::" + inner, pack + "::" + inner, kind, obj,
                         pack + "::" + m.name)
        except Exception:
            continue
    return list(cands.values())


def _rank(cand):
    st = cand["files"].get("state") if isinstance(cand["files"].get("state"), dict) else {}
    sm = cand["files"].get("summary") if isinstance(cand["files"].get("summary"), dict) else {}
    when = st.get("updated_at") or sm.get("generated_at") or ""
    count = len(st.get("results") or {}) if st else int(sm.get("results_count") or 0)
    return (str(when), count)


def _gates_v3_for(chosen, cands, model_id):
    """(gates-v3 payload, None) when one belongs to the chosen state, else (None, why-not)."""
    state = chosen["files"].get("state") if isinstance(chosen["files"].get("state"), dict) else None
    found = [(c, c["files"]["gates_v3"]) for c in cands if isinstance(c["files"].get("gates_v3"), dict)]
    if not found:
        return None, None
    if state and int(state.get("gates_suite_rev") or 0) >= 4:
        return None, "gates-v3.json ignored: the state was scored by suite rev >= 4"
    state_src = chosen["sources"].get("state")
    why = None
    for c, g in found:
        if g.get("model_id") != model_id:
            why = "gates-v3.json rejected: model %s != %s" % (g.get("model_id"), model_id)
            continue
        same_dir = c["container"] == chosen["container"]
        made_from = bool(state_src and g.get("state_file") and
                         _norm(g["state_file"]) == _norm(state_src))
        if same_dir or made_from:
            return g, None
        why = "gates-v3.json rejected: made from %s, not the chosen state" % g.get("state_file")
    return None, why


def pin_commit(pin):
    """pin.json's fork_commit, or None when the pin cannot be read (then no run is pinned)."""
    try:
        with open(pin, "r", encoding="utf-8") as f:
            return json.load(f).get("fork_commit") or None
    except (OSError, ValueError, AttributeError):
        return None


def engine_stamps(files):
    """Every engine stamp the chosen run's rows name, as a sorted list."""
    rows = []
    state = files.get("state")
    if isinstance(state, dict):
        rows += [r for r in (state.get("results") or {}).values() if isinstance(r, dict)]
    for kind in ("bench", "ladder"):
        if isinstance(files.get(kind), list):
            rows += files[kind]
    multi = files.get("multislot")
    if isinstance(multi, dict):
        multi = multi.get("rows")
    if isinstance(multi, list):
        rows += multi
    stamps = set()
    for r in rows:
        if isinstance(r, dict) and r.get("engine_commit"):
            stamps.update(c.strip() for c in str(r["engine_commit"]).split(",") if c.strip())
    return sorted(stamps)


def _bench_depth(value):
    # Q6: a missing depth is unknown, not 0.
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def summarize_session(session, runs=None, backups=None, pin=None):
    runs = RUNS if runs is None else runs
    backups = BACKUPS if backups is None else backups
    want = pin_commit(PIN if pin is None else pin)
    cands = collect(session, runs, backups)
    runs_found = [c for c in cands if "summary" in c["files"] or "state" in c["files"]]
    chosen = max(runs_found, key=_rank) if runs_found else None
    files = chosen["files"] if chosen else {}
    summary = files.get("summary") if isinstance(files.get("summary"), dict) else None
    state = files.get("state") if isinstance(files.get("state"), dict) else None
    run = summary or state or {}
    model_id = (summary or {}).get("model_id") or (state or {}).get("model_id")

    gates_v3, v3_why = _gates_v3_for(chosen, cands, model_id) if chosen else (None, None)
    if gates_v3:
        gates = gates_v3.get("gates") or {}
        gates_source = "re-scored with suite rev 3 (recorded rows, no new measurement)"
    else:
        gates = (summary or {}).get("gates") or (state or {}).get("gates") or {}
        gates_source = "as recorded by the suite that ran" + ("; " + v3_why if v3_why else "")
    statuses = {g: (gates.get(g) or {}).get("status") for g in sorted(gates)}
    counts = {}
    for st in statuses.values():
        counts[st or "unknown"] = counts.get(st or "unknown", 0) + 1

    fail_closed = [f.get("gate") or "FAIL_CLOSED" for f in (chosen or {}).get("fail_closed", [])]
    for src in (summary, state):
        fc = (src or {}).get("fail_closed")
        if isinstance(fc, dict) and fc.get("gate") and fc["gate"] not in fail_closed:
            fail_closed.append(fc["gate"])

    stamps = engine_stamps(files)
    pinned = bool(want and stamps and all(commit_matches(c, want) for c in stamps))

    if not chosen:
        status = "missing"
    elif fail_closed:
        status = "fail-closed"
    elif not pinned:
        status = "not-pinned"
    elif run.get("cut"):
        status = "cut"
    elif not summary or summary.get("provisional") is not False:
        status = "provisional"
    else:
        status = "final"

    out = {
        "session": session,
        "model_id": model_id,
        "model": MODELS.get(model_id, model_id),
        "status": status,
        "cut": run.get("cut"),
        "cut_reason": run.get("cut_reason"),
        "provisional": (summary or {}).get("provisional"),
        "provisional_reason": (summary or state or {}).get("provisional_reason"),
        "suite_rev": run.get("suite_rev"),
        "pinned": pinned,
        "pin_commit": want,
        "engine_commits": stamps,
        "gates": statuses,
        "gates_source": gates_source,
        "gate_summary": counts,
        "smoke": (summary or {}).get("smoke"),
        "speed_ratios": ((summary or {}).get("bench") or {}).get("speed_ratios"),
        "needles": {"G2": (gates.get("G2") or {}).get("measurements"),
                    "G3": (gates.get("G3") or {}).get("pairs")},
        "bench_rows": [],
        "ladder_rows": files.get("ladder") if isinstance(files.get("ladder"), list) else [],
        "curves": files.get("curves_json"),
        "multislot": files.get("multislot"),
        "fail_closed": fail_closed,
        "source": chosen["where"] if chosen else None,
        "sources": {k: str(v) for k, v in ((chosen or {}).get("sources") or {}).items()},
    }
    if gates_v3:
        out["sources"]["gates_v3"] = "gates-v3.json (model %s, state %s)" % (
            gates_v3.get("model_id"), gates_v3.get("state_file"))
    for row in files.get("bench") if isinstance(files.get("bench"), list) else []:
        out["bench_rows"].append({
            "mode": row.get("mode"),
            "depth": _bench_depth(row.get("depth")),
            "pp512": row.get("pp512"),
            "tg64": row.get("tg64"),
            "peak_vram_mib": row.get("peak_vram_mib"),
            "status": row.get("status"),
        })
    out["bench_rows"].sort(key=lambda r: (r["depth"] is None, r["depth"] or 0, str(r["mode"])))
    return out


def flagged_gates(gates):
    """Gates the table shows: every fail, and a fail-closed gate that is not a pass."""
    return [k for k, v in (gates or {}).items()
            if v == "fail" or (k in FAIL_CLOSED_GATES and v != "pass")]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Aggregate the Phase 4 results.")
    p.add_argument("--runs", default=RUNS, help="pulled run dirs (default: %(default)s)")
    p.add_argument("--backups", default=BACKUPS, help="backup-pull dirs (default: %(default)s)")
    p.add_argument("--pin", default=PIN, help="pin.json whose fork_commit every row must name "
                                              "(default: %(default)s)")
    p.add_argument("--out-json", default=OUT_JSON, help="(default: %(default)s)")
    p.add_argument("--out-md", default=OUT_MD, help="(default: %(default)s)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    sessions = [summarize_session(s, runs=args.runs, backups=args.backups, pin=args.pin) for s in SESSION_DIR]
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"sessions": sessions}, f, indent=2, default=str)

    lines = ["| session | model | status | gates not passed | bench rows | ladder rows |",
             "|---|---|---|---|---|---|"]
    for s in sessions:
        flagged = ["%s=%s" % (k, s["gates"][k]) for k in flagged_gates(s["gates"])]
        lines.append("| %s | %s | %s | %s | %d | %d |" % (
            s["session"], s["model"], s["status"], " ".join(flagged) or "-",
            len(s["bench_rows"]), len(s["ladder_rows"])))
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nwrote", args.out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
