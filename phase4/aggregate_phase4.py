#!/usr/bin/env python3
"""Aggregate the Phase 4 Colab results into one JSON + a compact markdown table.

Source order per session: the pulled run dir named by the plan, then the
backup-pull history. Packs are ranked by mtime and the newest result of each
kind wins; a missing session reports "missing" instead of failing.
"""
import csv
import glob
import json
import os
import sys
import tarfile

RUNS = r"C:\Strata-exp\phase4-runs"
BACKUPS = r"C:\Strata-exp\phase4-backups"
OUT_JSON = r"C:\Strata-exp\phase4-runs\phase4-aggregate.json"
OUT_MD = r"C:\Strata-exp\phase4-runs\phase4-aggregate.md"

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
}
MODELS = {"B1": "Qwen3-14B", "B2": "Llama-3.1-8B", "B3": "Gemma-3-12B",
          "D1": "Qwen2.5-7B-1M", "D3": "Qwen3.5-4B (YaRN 4x)", "D2": "Qwen4-35B-A3B"}
KINDS = {"summary.json": "summary", "run_state.json": "state",
         "gates-v3.json": "gates_v3",
         "bench_sweep.csv": "bench", "ladder.csv": "ladder",
         "curves-1m.json": "curves_json", "curves-1m.csv": "curves_csv",
         "multislot.json": "multislot"}


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_csv_text(text):
    try:
        return list(csv.DictReader(text.splitlines()))
    except Exception:
        return None


def decode_member(name, raw):
    base = os.path.basename(name)
    key = KINDS.get(base)
    if not key:
        return None, None
    if base.endswith(".json"):
        try:
            return key, json.loads(raw.decode("utf-8", "replace"))
        except Exception:
            return key, None
    return key, load_csv_text(raw.decode("utf-8", "replace"))


def search_roots(session):
    roots = []
    d = SESSION_DIR.get(session)
    if d:
        roots += glob.glob(os.path.join(RUNS, d, "**"))
    roots += glob.glob(os.path.join(BACKUPS, session, "latest", "**"))
    roots += glob.glob(os.path.join(BACKUPS, session, "history", "**"))
    return roots


def find_session_files(session):
    found = {k: None for k in ("summary", "state", "gates_v3", "bench", "ladder",
                               "curves_json", "curves_csv", "multislot")}
    found["fail"] = []
    found["sources"] = {}

    best_mtime = {k: -1.0 for k in found if k != "fail"}

    def consider(key, obj, mtime, src):
        if obj is None:
            return
        if mtime > best_mtime[key]:
            best_mtime[key] = mtime
            found[key] = obj
            found["sources"][key] = src

    # 1) plain files
    for root in search_roots(session):
        for name, key in KINDS.items():
            for p in glob.glob(os.path.join(root, name)):
                consider(key, read_json(p) if name.endswith(".json")
                         else load_csv_text(open(p, encoding="utf-8", errors="replace").read()),
                         os.path.getmtime(p), p)
        for p in glob.glob(os.path.join(root, "FAIL_CLOSED_*.json")):
            f = read_json(p)
            if f:
                found["fail"].append(f.get("gate") or "FAIL_CLOSED")

    # 2) newest packs (pulled stage packs and backup history/_tmp)
    packs = []
    for root in search_roots(session):
        packs += [p for p in glob.glob(os.path.join(root, "*.tar.gz"))]
    packs += glob.glob(os.path.join(BACKUPS, "_tmp", "%s-*.tar.gz" % session))
    packs = sorted(set(packs), key=os.path.getmtime, reverse=True)
    for pack in packs:
        try:
            mtime = os.path.getmtime(pack)
            with tarfile.open(pack, "r:gz") as tf:
                for m in tf.getmembers():
                    key, obj = decode_member(m.name, tf.extractfile(m).read() if m.isfile() else b"")
                    if key:
                        consider(key, obj, mtime, pack + "::" + m.name)
        except Exception:
            continue

    found["sources"] = {k: str(v) for k, v in found["sources"].items()}
    return found


def summarize_session(session):
    files = find_session_files(session)
    summary = files["summary"] if isinstance(files["summary"], dict) else None
    state = files["state"] if isinstance(files["state"], dict) else None
    model_id = None
    for src in (summary, state):
        if src:
            model_id = model_id or src.get("model_id")
    gates_v3 = files["gates_v3"] if isinstance(files["gates_v3"], dict) else None
    if gates_v3:
        gates = gates_v3.get("gates") or {}
        gates_source = "re-scored with suite rev 3 (recorded rows, no new measurement)"
    else:
        gates = (summary or {}).get("gates") or (state or {}).get("gates") or {}
        gates_source = "as recorded by the suite that ran"
    final = bool(summary) and not summary.get("cut")
    if not summary and not state:
        status = "missing"
    elif summary and summary.get("cut"):
        status = "cut"
    elif summary:
        status = "final-or-partial"
    else:
        status = "running"

    bench = files["bench"] if isinstance(files["bench"], list) else []
    ladder = files["ladder"] if isinstance(files["ladder"], list) else []
    out = {
        "session": session,
        "model_id": model_id,
        "model": MODELS.get(model_id, model_id),
        "status": status,
        "cut": (summary or {}).get("cut"),
        "cut_reason": (summary or {}).get("cut_reason"),
        "gates": {g: (gates.get(g) or {}).get("status") for g in sorted(gates)},
        "gates_source": gates_source,
        "gate_summary": (summary or {}).get("gate_summary"),
        "smoke": (summary or {}).get("smoke"),
        "speed_ratios": (summary or {}).get("speed_ratios"),
        "needles": {"G2": (gates.get("G2") or {}).get("measurements"),
                    "G3": (gates.get("G3") or {}).get("pairs")},
        "bench_rows": [],
        "ladder_rows": ladder,
        "curves": files["curves_json"],
        "multislot": files["multislot"],
        "fail_closed": files["fail"],
        "sources": files["sources"],
    }
    for row in bench:
        try:
            out["bench_rows"].append({
                "mode": row.get("mode"),
                "depth": int(float(row.get("depth") or 0)),
                "pp512": row.get("pp512"),
                "tg64": row.get("tg64"),
                "peak_vram_mib": row.get("peak_vram_mib"),
                "status": row.get("status"),
            })
        except Exception:
            continue
    out["bench_rows"].sort(key=lambda r: (r["depth"], str(r["mode"])))
    return out


def main():
    sessions = [summarize_session(s) for s in SESSION_DIR]
    agg = {"sessions": sessions}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2, default=str)

    lines = ["| session | model | status | failed gates | bench rows | ladder rows |",
             "|---|---|---|---|---|---|"]
    for s in sessions:
        fails = [k for k, v in (s["gates"] or {}).items() if v == "fail"]
        lines.append("| %s | %s | %s | %s | %d | %d |" % (
            s["session"], s["model"], s["status"], " ".join(fails) or "-",
            len(s["bench_rows"]), len(s["ladder_rows"])))
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nwrote", OUT_JSON)
    return 0


if __name__ == "__main__":
    sys.exit(main())

