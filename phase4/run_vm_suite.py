#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 4 — Colab L4 (sm_89) benchmark suite.

Runs one model (B1/B2/B3/D1/D2/D3) in the pre-registered Phase 4 order:

  1. Gate G1 (graph parity, FAIL-CLOSED), G1b (dense-vs-SFA16 numerical
     delta, recorded) + G9 SWA isolation (FAIL-CLOSED)
  2. Gate G8 / C4 O(1) rollback parity (FAIL-CLOSED)
  3. Speed + peak-VRAM sweep with llama-bench
  4. Single-prefill 5-arm KV-ECC ladder + multi-needle + fixed-window PPL
  5. Stage C1 multi-slot concurrency (B models only)
  6. summary.json

Every completed sub-test is flushed to run_state.json and to the named
JSON/CSV artefacts with fsync.  A session cut by Colab's deadline (or
SIGTERM/SIGINT) therefore preserves every completed measurement and the next
invocation resumes from it.

Exit codes:
  0   complete
  3   FAIL-CLOSED: G1/G9 or G8 failed; stop the VM
  75  cut/interrupted at the deadline or by a signal (resume with the same
      command; every completed sub-test is on disk)
  1   operational error
  2   usage error

Environment variables are accepted for every CLI option; CLI wins.  The most
important ones:
  MODEL_ID, GGUF, BUILD_DIR, OUT_DIR
  SUITE_MAX_MINUTES (default 200), SUITE_DEADLINE_EPOCH
  SUITE_BENCH_REPEATS (default 1), SUITE_CMD_TIMEOUT_S (default 0 = none)

No third-party Python packages are required.
"""

import argparse
import collections
import csv
import datetime
import hashlib
import io
import json
import math
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

# =============================================================================
# Model matrix (Phase 4 plan, sections 3 and 5)
# =============================================================================

MODEL_CONFIGS = {
    "B1": {
        "name": "Qwen3-14B",
        "bench_depths": [0, 4096, 16384, 32768, 65536, 131072],
        "ladder_lengths": [16384, 65536, 131072],
        "ladder_needles": 4,
        "extra_needles": {65536: 8},
        "ppl_tokens": 4096,
        "curves": False,
        "multislot": [32768, 65536],
    },
    "B2": {
        "name": "Llama-3.1-8B-Instruct",
        "bench_depths": [0, 4096, 16384, 32768, 65536, 131072, 262144],
        "ladder_lengths": [16384, 65536, 131072, 262144],
        "ladder_needles": 4,
        "extra_needles": {},
        "ppl_tokens": 4096,
        "curves": False,
        "multislot": [32768, 65536],
    },
    "B3": {
        "name": "Gemma-3-12B-IT",
        "bench_depths": [0, 4096, 16384, 32768, 65536, 131072],
        "ladder_lengths": [16384, 65536, 131072],
        "ladder_needles": 4,
        "extra_needles": {},
        "ppl_tokens": 4096,
        "curves": False,
        "multislot": [32768, 65536],
    },
    "D1": {
        "name": "Qwen2.5-7B-Instruct-1M",
        "bench_depths": [16384, 32768, 65536, 131072, 262144, 524288, 786432, 1048576],
        "ladder_lengths": [16384, 32768, 65536, 131072, 262144, 524288, 786432, 1048576],
        "ladder_needles": 4,
        "extra_needles": {},
        "ppl_tokens": 4096,
        "curves": True,
        "multislot": [],
    },
    "D2": {
        "name": "Qwen4-35B-A3B (native 1M sparse + MoE)",
        "bench_depths": [16384, 32768, 65536, 131072, 262144, 524288, 786432, 1048576],
        "ladder_lengths": [16384, 32768, 65536, 131072, 262144, 524288, 786432, 1048576],
        "ladder_needles": 4,
        "extra_needles": {},
        "ppl_tokens": 4096,
        "curves": True,
        "multislot": [],
    },
    "D3": {
        "name": "Qwen3.5-4B (YaRN 4x -> 1M)",
        "bench_depths": [16384, 32768, 65536, 131072, 262144, 524288, 786432, 1048576],
        "ladder_lengths": [16384, 32768, 65536, 131072, 262144, 524288, 786432, 1048576],
        "ladder_needles": 4,
        "extra_needles": {},
        "ppl_tokens": 4096,
        "curves": True,
        "multislot": [],
    },
}

# The mode order is NOT part of the pre-registered protocol (plan §6: same
# depths, same llama-bench flags, only -ctk differs); it is ordered so the arm
# under test (sfa16) cannot be starved by a session cut: the dense reference
# rows are reproducible in a later session, an unrun sfa16 row is not.
BENCH_MODES = [
    {"mode": "sfa16", "kv": "f16", "sfa16": True},
    {"mode": "f16", "kv": "f16", "sfa16": False},
    {"mode": "q4_0", "kv": "q4_0", "sfa16": False},
    {"mode": "q8_0", "kv": "q8_0", "sfa16": False},
]
# Rev 4 (S-4): the KV type every measured SFA16 row uses (bench -ctk f16,
# multislot -ctk f16, the eval tool's default for the ladder).  The fail-closed
# smoke (G1/G9) and rollback (G8) runs use it too, so the gates certify the
# configuration the measurements use; f32 stays for the dense reference only.
SFA16_KV_TYPE = "f16"
EVAL_DEFAULT_KV = "f16 (eval tool default; -ctk unavailable)"
MODE_ORDER = {m["mode"]: i for i, m in enumerate(BENCH_MODES)}

SMOKE_KEYS = [
    "smoke:dense_f32",
    "smoke:dense_f16",
    "smoke:sfa16_graph_on",
    "smoke:sfa16_graph_off",
]
ROLLBACK_KEY = "rollback:2048"
FAIL_CLOSED_GATES = ("G1", "G9", "G8")
GATE_NAMES = ["G1", "G1b", "G2", "G3", "G4", "G5a", "G5b", "G6", "G7",
              "G8", "G9", "G10", "G11"]

SCHEMA = "phase4-vm-suite/1"

# Suite revision (independent of SCHEMA so a run started under an older
# revision still resumes).  rev 3 splits the old byte-parity gate:
#   G1  (hard)   SFA16 graph ON == graph OFF            — numerics of the
#                captured-graph path must equal the eager path.
#   G1b (record) dense f32-KV vs SFA16 at the smoke context.  On a build
#                where prefill takes the DKV path this is a numerical
#                delta, not an invariant: the exact sink/tail is f16 while
#                the rest of the shadow is 3-bit, so a differing SHA is
#                expected.  Its size is reported; quality is gated by
#                G5a/G5b/G7 and the G2/G3 needles, not here.
#                (Reason: ERRATA DKV-21, 2026-12-09.)
# rev 4 (2026-12-10 bug hunt): G10 counts only OK stations with a finite PPL
# (M1); a recorded fail-closed gate is honoured only when this rev evaluated it
# (M3); a missing SFA16 arm is never filled with another arm (M9); a run that
# fell back to dense is not published as SFA16 (M12).  Plans pass
# --max-minutes (M2).
SUITE_REV = 4
SMOKE_PROMPT = ("Explain in one sentence why a compressed KV cache can make "
                "a long-context decode faster than a dense f16 cache.")

# =============================================================================
# Small utilities
# =============================================================================


def sha256_file(path):
    """sha256 of a file's raw bytes (the value bundle.py's MANIFEST.json records)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _suite_sha256():
    try:
        return sha256_file(__file__)
    except OSError:
        return None


SUITE_SHA256 = _suite_sha256()


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def iso_now():
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def safe_name(key, limit=140):
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key)).strip("_")
    return (s or "item")[:limit]


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(path))
    if os.name == "posix":
        try:
            fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(jsonable(obj), indent=2,
                                       ensure_ascii=False) + "\n")


def write_csv(path, fieldnames, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore",
                       lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k: ("" if row.get(k) is None else row.get(k))
                    for k in fieldnames})
    atomic_write_text(path, buf.getvalue())


def to_number(value):
    """Convert common scalar strings to int/float/bool, else return the string."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    s = str(value).strip().strip("\"'")
    if not s:
        return s
    low = s.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    m = re.match(r"^([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*([A-Za-z%]*)$", s)
    if m:
        try:
            x = float(m.group(1))
        except ValueError:
            return s
        if x.is_integer():
            return int(x)
        return x
    return s


def num(value):
    v = to_number(value)
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return v
    return None


ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean_text(text):
    if text is None:
        return ""
    text = ANSI_RE.sub("", str(text))
    return text.replace("\r\n", "\n").replace("\r", "\n")


def sha256_text(text):
    return hashlib.sha256(clean_text(text).strip().encode("utf-8")).hexdigest()


def short_sha(sha):
    return (sha or "")[:12]


def first_char_diff(a, b):
    """Index of the first differing character, or None when identical/empty."""
    a = a or ""
    b = b or ""
    if not a or not b:
        return None
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


# =============================================================================
# Metric parsing
# =============================================================================


def norm_key(key):
    return re.sub(r"[^a-z0-9]+", "_", str(key).strip().lower()).strip("_")


def parse_kv(text):
    """Best-effort KEY=VALUE / KEY: VALUE parsing."""
    text = clean_text(text)
    kv = {}

    # Whole-line KEY = VALUE (allows spaces in the value).
    for m in re.finditer(
            r"(?m)^\s*([A-Za-z][A-Za-z0-9_.\- /]{0,60}?)\s*[=:]\s*(.+?)\s*$",
            text):
        key = norm_key(m.group(1))
        if key and len(key) <= 80:
            kv[key] = to_number(m.group(2).strip())

    # Inline KEY=VALUE (the form the eval tool is expected to print).
    for m in re.finditer(
            r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_]{1,48})=([^\s,;|]+)", text):
        key = norm_key(m.group(1))
        kv[key] = to_number(m.group(2).strip())
    return kv


def parse_json_objects(text):
    """Return every JSON value that can be decoded from text (best effort)."""
    text = clean_text(text).strip()
    if not text:
        return []
    try:
        return [json.loads(text)]
    except Exception:
        pass

    decoder = json.JSONDecoder()
    objs = []
    i = 0
    attempts = 0
    n = len(text)
    while i < n and attempts < 400:
        positions = [p for p in (text.find("{", i), text.find("[", i)) if p >= 0]
        if not positions:
            break
        j = min(positions)
        try:
            obj, end = decoder.raw_decode(text, j)
            objs.append(obj)
            i = max(end, j + 1)
        except Exception:
            i = j + 1
        attempts += 1
    return objs


def flatten_dicts(obj):
    out = []
    if isinstance(obj, dict):
        out.append(obj)
        for v in obj.values():
            out.extend(flatten_dicts(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(flatten_dicts(v))
    return out


def collect_metrics(text):
    """Merge KEY=VALUE and JSON scalars into one normalized dict."""
    metrics = parse_kv(text)
    for obj in parse_json_objects(text):
        for d in flatten_dicts(obj):
            for k, v in d.items():
                nk = norm_key(k)
                if not nk:
                    continue
                if isinstance(v, (str, int, float, bool)) or v is None:
                    metrics[nk] = to_number(v)
    return metrics


def pick(metrics, *names):
    for name in names:
        nk = norm_key(name)
        if nk in metrics and metrics[nk] not in (None, ""):
            return metrics[nk]
    return None


def pick_int(metrics, *names):
    v = pick(metrics, *names)
    x = num(v)
    return int(x) if x is not None else None


def pick_float(metrics, *names):
    v = pick(metrics, *names)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


SHA_RE = re.compile(r"\b[a-fA-F0-9]{64}\b")


def extract_sha(metrics, text):
    for key in ("sha", "sha256", "smoke_sha", "smoke_sha256", "smoke_sha_256",
                "output_sha", "text_sha", "generated_sha", "digest",
                "parity_sha"):
        v = metrics.get(norm_key(key))
        if v is None:
            continue
        m = SHA_RE.search(str(v))
        if m:
            return m.group(0).lower()
    m = re.search(r"(?i)\b(?:sha(?:256)?|digest)\b\s*[=:]\s*([a-f0-9]{64})",
                  clean_text(text))
    return m.group(1).lower() if m else None


SWA_ALIASES = ("swa_intercepts", "swa_interceptions", "swa_count",
               "swa_layer_intercepts", "swa_intercept_count",
               "swa_intercepted_layers", "dkv_swa_intercepts")
ROLLBACK_ALIASES = ("rollback_exact", "rollback_parity", "rollback_ok")
STALE_ALIASES = ("stale_ids", "stale_summary_ids", "stale_postings",
                 "stale_posting_ids", "stale_ids_after_rollback")


def truthy(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    s = str(value).strip().lower()
    return s in ("1", "true", "yes", "on", "pass", "passed", "exact", "ok")


OOM_RE = re.compile(
    r"(out of memory|out-of-memory|\boom\b|cuda error:?\s*out of memory|"
    r"failed to allocate|allocation failed|alloc failed|"
    r"insufficient (?:device )?memory|not enough memory|"
    r"std::bad_alloc|cannot allocate memory|killed process)",
    re.IGNORECASE)


def looks_like_oom(text):
    return bool(OOM_RE.search(clean_text(text)))


def classify_status(res, parsed, text=None, nonzero=None, unparsed="ERROR"):
    """The one status rule every step uses (Q1).

    spawn error -> ERROR; per-command timeout -> TIMEOUT; non-zero exit -> OOM when the output says
    so, else ``nonzero(text)`` (a step-specific refinement) or ERROR; nothing parsed -> ``unparsed``;
    otherwise OK.
    """
    text = res.combined() if text is None else text
    if res.error:
        return "ERROR"
    if res.timed_out:
        return "TIMEOUT"
    if res.rc != 0:
        if looks_like_oom(text):
            return "OOM"
        return (nonzero(text) if nonzero else None) or "ERROR"
    return "OK" if parsed else unparsed


def recall_percent(value):
    x = num(value)
    if x is None:
        return None
    if 0.0 < x <= 1.0:
        return x * 100.0
    return float(x)


# =============================================================================
# Ladder metric/arm parsing
# =============================================================================

ARM_TOKEN_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(sfa16|sparse[_-]?drop|dense|base|halo|full|s1|s2|"
    r"f16|q8_0|q4_0)(?![A-Za-z0-9_])")
KNOWN_ARMS = {"base", "s1", "s2", "halo", "full",
              "f16", "q8_0", "q4_0", "sparse_drop", "dense", "sfa16"}


def normalize_arm(value, mode="sfa16"):
    if value is None:
        return None
    s = norm_key(value)
    if not s:
        return None
    if "full" in s or "combined" in s:
        return "full"
    if "halo" in s or "guard" in s:
        return "halo"
    if re.search(r"(^|_)s1($|_)", s):
        return "s1"
    if re.search(r"(^|_)s2($|_)", s):
        return "s2"
    if "sfa16" in s or s == "base":
        return "base" if mode == "sfa16" else s
    if s == "dense":
        return mode if mode != "sfa16" else "base"
    if s in ("f16", "q8_0", "q4_0", "sparse_drop"):
        return s
    if "sparse" in s and "drop" in s:
        return "sparse_drop"
    return s[:48]


LADDER_METRIC_ALIASES = {
    "ppl": ("ppl", "perplexity", "eval_ppl", "ppl_fixed", "ppl_score",
            "fixed_window_ppl"),
    "needle_recall": ("needle_recall", "recall", "needle_accuracy",
                      "recall_pct", "needle_recall_pct"),
    "needle_recall_single": ("single_needle_recall", "needle_recall_single",
                             "recall_single", "single_recall", "single_needle"),
    "needle_recall_multi": ("multi_needle_recall", "needle_recall_multi",
                            "recall_multi", "multi_recall", "multi_needle"),
    "wsh": ("wsh", "wsh_mean", "wsh_avg", "shadow_mass_leak", "shadow_leak",
            "shadow_mass_leak_mean"),
    "trigger_rate_pct": ("trigger_rate", "trigger_rate_pct", "trigger_pct",
                         "trigger_percent", "trigger_rate_percent"),
    "extra_io_pct": ("extra_io_pct", "extra_k3_io_pct", "k3_io_extra_pct",
                     "extra_refine_io_pct", "io_overhead_pct",
                     "extra_io_percent"),
    "tok_s": ("tok_s", "decode_tok_s", "tg_tok_s", "tokens_per_second",
              "tps", "decode_tps"),
    "pp_tok_s": ("pp_tok_s", "prefill_tok_s", "pp_tokens_per_second",
                 "prefill_tps"),
}


def metrics_from_mapping(d):
    out = {}
    lower = {}
    for k, v in d.items():
        lower[norm_key(k)] = v
    for name, aliases in LADDER_METRIC_ALIASES.items():
        for a in aliases:
            if a in lower and lower[a] not in (None, ""):
                val = lower[a]
                if name in ("needle_recall", "needle_recall_single",
                            "needle_recall_multi"):
                    val = recall_percent(val)
                elif name in ("ppl", "wsh", "trigger_rate_pct", "extra_io_pct",
                              "tok_s", "pp_tok_s"):
                    val = num(val)
                out[name] = val
                break

    # dkv-phase4-eval's ladder records needle hits/total, not a recall.
    hits = num(lower.get("needle_hits"))
    total = num(lower.get("needle_total"))
    if hits is not None and total:
        pct = 100.0 * float(hits) / float(total)
        out.setdefault("needle_recall", pct)
        if float(total) > 1.0:
            out.setdefault("needle_recall_multi", pct)
        else:
            out.setdefault("needle_recall_single", pct)
        out["needle_hits"] = int(hits)
        out["needle_total"] = int(total)

    # s2_trigger_rate is a 0..1 fraction in the eval JSON.
    if "trigger_rate_pct" not in out and "s2_trigger_rate" in lower:
        r = num(lower.get("s2_trigger_rate"))
        if r is not None:
            out["trigger_rate_pct"] = (r * 100.0) if r <= 1.0 else r

    for extra in ("swa_intercepts", "peak_vram_mib", "decode_ms_tok"):
        if extra in lower and (extra not in out):
            out[extra] = num(lower.get(extra))
    return out


def find_length_in_mapping(d):
    lower = {norm_key(k): v for k, v in d.items()}
    for key in ("length", "len", "n_ctx", "ctx", "context", "seq_len",
                "target_len", "n_tokens", "l"):
        if key in lower:
            x = num(lower[key])
            if x is not None and x >= 1024:
                return int(x)
    return None


def find_arm_in_mapping(d, mode):
    lower = {norm_key(k): v for k, v in d.items()}
    for key in ("arm", "name", "variant", "config", "method", "label",
                "scheme", "kv", "kv_type", "quant", "mode"):
        if key in lower:
            arm = normalize_arm(lower[key], mode=mode)
            if arm:
                return arm
    return None


def length_from_key(key):
    s = str(key)
    m = re.search(r"(?i)(?:^|[_-])(?:L|len|length|ctx|context|seq|target)"
                  r"[_-]?(\d{4,9})(?:$|[_-])", s)
    if m:
        return int(m.group(1))
    if re.fullmatch(r"\d{4,9}", s.strip()):
        return int(s.strip())
    return None


def arm_from_key(key, mode):
    s = norm_key(key)
    if s in KNOWN_ARMS:
        return normalize_arm(s, mode=mode)
    m = ARM_TOKEN_RE.search(str(key))
    if m:
        return normalize_arm(m.group(1), mode=mode)
    return None


# Rev 4 (S-12): only a refusal to build the context/model is REFUSED.  The old
# pattern also matched "n_ctx"/"context", which every llama.cpp log prints, so
# every crash read as REFUSED.
MULTISLOT_REFUSED_RE = re.compile(
    r"failed to create context|unable to load model", re.I)

# Rev 4 (M12): the rev-3 adapter's line when it refused SFA16 and ran dense,
# e.g. "dkv SFA16 requires n_seq_max == 1 (got 4); dense fallback".  LEGACY
# ONLY: the shipping engine words it differently ("...; running dense"), so it
# is read only for records from before DKV_STATUS (no "sfa16_confirmed" key).
DENSE_FALLBACK_RE = re.compile(r"dense fallback", re.I)

# The engine's machine-readable line, one per context (seam, 2026-12-10):
#   DKV_STATUS active=<0|1> reason=<token> hist_cap=<int> n_ubatch=<int>
#              tail=<int> commit=<string>
# A value stops at a quote, comma or bracket, so a line quoted inside a JSON row
# ("dkv_status": "DKV_STATUS ... commit=abc") parses to the same commit.
DKV_STATUS_RE = re.compile(r"\bDKV_STATUS((?:[ \t]+[A-Za-z_]+=[^\s\"',{}\[\]]*)+)")
# dkv-phase4-eval's process-wide count, printed once at exit (must be 0).
DENSE_FALLBACKS_RE = re.compile(r"\bDENSE_FALLBACKS=(\d+)")
# Rev 4 (S-15): on a hybrid model the eval tool cannot remove the recurrent
# suffix and restores a full state snapshot instead.
SEQ_RM_REFUSED_RE = re.compile(r"seq_rm\([^)]*\) returned false", re.I)
DKV_ACTIVE_RE = re.compile(r"\bDKV_ACTIVE\s*=\s*(\d+)")


# Engine build stamps: text even when all digits (a short id such as 012345678).
DKV_STAMP_KEYS = ("commit", "ggml", "llama")


def parse_dkv_status(text):
    """Every DKV_STATUS line in ``text``, in order, as a dict (ints as int,
    build stamps as text)."""
    out = []
    for m in DKV_STATUS_RE.finditer(clean_text(text or "")):
        d = {}
        for tok in m.group(1).split():
            k, _, v = tok.partition("=")
            d[k] = (int(v) if k not in DKV_STAMP_KEYS and re.fullmatch(r"-?\d+", v)
                    else v)
        out.append(d)
    return out


def sfa16_confirmed(text, eval_tool=False):
    """(True, reason) only when the output proves the SFA16 path ran.

    At least one DKV_STATUS line and every line active=1.  With no line at all,
    dkv-phase4-eval's DKV_ACTIVE=1 is accepted as a secondary signal
    (``eval_tool``); anything else is not an SFA16 run.
    """
    lines = parse_dkv_status(text)
    if lines:
        for d in lines:
            if d.get("active") != 1:
                return False, str(d.get("reason") or "inactive")
        return True, "ok"
    if eval_tool:
        vals = [int(v) for v in DKV_ACTIVE_RE.findall(clean_text(text or ""))]
        if vals:
            return (True, "dkv_active") if all(v == 1 for v in vals) else (
                False, "dkv_active=0")
    return False, "no_dkv_status"


def build_check(lines, want_commit=None):
    """None when every DKV_STATUS line comes from one consistent build of the
    expected commit; else "stamp_mismatch" (binaries from different builds),
    "commit_unproven" (``want_commit`` given but no line names any commit) or
    "commit_mismatch" (not ``want_commit``)."""
    if any(d.get("stamp_mismatch") == 1 for d in lines):
        return "stamp_mismatch"
    if want_commit and not lines:
        return "commit_unproven"
    if want_commit and not all(commit_matches(d.get("commit"), want_commit) for d in lines):
        return "commit_mismatch"
    return None


def sfa16_check(status, text, eval_tool=False, want_commit=None):
    """Apply the SFA16 proof to a requested-SFA16 run: (status, record fields).

    An unconfirmed run is never an SFA16 OK: it becomes REFUSED.  A crash with
    no DKV_STATUS line keeps its OOM/ERROR (nothing says it ran dense); one
    whose line says active=0 is REFUSED, since what it measured was dense.
    """
    ok, why = sfa16_confirmed(text, eval_tool)
    explicit_dense = any(d.get("active") != 1 for d in parse_dkv_status(text))
    if not ok and (status == "OK" or explicit_dense):
        status = "REFUSED"
    fields = engine_fields(text)
    fields.update(sfa16_confirmed=ok, sfa16_reason=why,
                  fallback=None if ok or status != "REFUSED" else why)
    bad = build_check(parse_dkv_status(text), want_commit)
    # A run that failed before printing any line keeps its OOM/ERROR reading.
    if bad and not (bad == "commit_unproven" and status != "OK"):
        status, fields["dkv_check"] = "ERROR", bad
    return status, fields


def engine_fields(text):
    """DKV_STATUS lines, the engine commit(s) they name, and provisional for an
    untraceable build.

    The engine stamps ``<short>-dirty.<8 hex>`` for a build from an uncommitted
    tree (older engines printed ``<short>-dirty``) and ``<fallback>-nogit`` when
    it cannot name its source (ggml/cmake/build-stamp.cmake).  Neither row can
    be traced to source, so both are provisional.
    """
    lines = parse_dkv_status(text)
    commits = sorted({str(d["commit"]) for d in lines if d.get("commit") is not None})
    if any("-dirty" in c for c in commits):
        reason = "dirty_engine_build"
    elif any(c.endswith("-nogit") for c in commits):
        reason = "untraceable_engine_build"
    else:
        reason = None
    return {"dkv_status": lines,
            "engine_commit": ",".join(commits) or None,
            "provisional": True if reason else None,
            "provisional_reason": reason}


def read_engine_commit(build_dir):
    """The commit setup_and_build.sh wrote to <build_dir>/ENGINE_COMMIT, or None."""
    try:
        text = (Path(build_dir) / "ENGINE_COMMIT").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text if re.fullmatch(r"[0-9a-f]{40}", text) else None


def commit_matches(stamp, want):
    """True when an engine stamp names the expected commit ``want`` (full or short hex).

    A plain short id, or ``<id>-archive`` (a build from ``git archive``, no .git),
    matches when ``want`` starts with it; a dirty or git-less stamp never does.
    """
    stamp = str(stamp or "")
    if stamp.endswith("-archive"):
        stamp = stamp[:-len("-archive")]
    return (re.fullmatch(r"[0-9a-f]{7,40}", stamp) is not None
            and str(want or "").lower().startswith(stamp))


def dkv_arm_check(status, text, want_active, rows=(), want_commit=None):
    """Fail closed unless the output proves the arm ran as labelled: (status, fields).

    ``want_active`` is 1 for an SFA16 arm, 0 for a dense one.  ``dkv_check`` is
    "ok" only with at least one DKV_STATUS line (process output, or a row's own
    ``dkv_status``), every line active=<want_active>, and no dense fallback
    (each row's ``dense_fallbacks``, else the process DENSE_FALLBACKS=).  Any
    other result makes the row ERROR, except a run that already failed
    (OOM/TIMEOUT/...) with no line at all: the line is printed only once the
    context is built, so a crash before it says nothing about the arm.  That
    row keeps its status and reads "not_reached" (a real crash/OOM for S-13
    and G4-G6), unlike "no_status" (output that should have proven the arm).
    """
    lines = parse_dkv_status(text)
    for r in rows:
        if isinstance(r.get("dkv_status"), str):
            lines += parse_dkv_status(r["dkv_status"])
    counts = [r["dense_fallbacks"] for r in rows if r.get("dense_fallbacks") is not None]
    if not counts:
        counts = [int(x) for x in DENSE_FALLBACKS_RE.findall(clean_text(text or ""))]
    if any(int(c) > 0 for c in counts):
        check = "dense_fallbacks"
    elif not lines:
        check = "no_status"
    elif any(d.get("active") != want_active for d in lines):
        check = "mismatch"
    else:
        check = build_check(lines, want_commit) or "ok"
    kept = check == "no_status" and status != "OK"
    if kept:
        check = "not_reached"
    elif check != "ok":
        status = "ERROR"
    fields = engine_fields(text)
    if lines and not fields["dkv_status"]:
        fields = engine_fields("\n".join(r["dkv_status"] for r in rows
                                         if isinstance(r.get("dkv_status"), str)))
    fields["dkv_check"] = check
    if want_active == 1:
        ok = check == "ok"
        why = "ok" if ok else next(
            (str(d.get("reason") or "inactive") for d in lines if d.get("active") != 1),
            "no_dkv_status" if check in ("no_status", "not_reached") else check)
        fields.update(sfa16_confirmed=ok, sfa16_reason=why,
                      fallback=None if ok or kept else why)
    return status, fields


FAILED_CONTEXT_RE = re.compile(r"failed to create context", re.I)


def _log_matches(log, pattern):
    """True when a record's ``log`` (inline text or a readable file) matches."""
    if not log:
        return False
    if pattern.search(str(log)):
        return True
    try:
        with open(log, "r", encoding="utf-8", errors="replace") as f:
            return bool(pattern.search(f.read()))
    except OSError:
        return False


def _dense_label(rec, label="sfa16"):
    """``label`` for a confirmed/non-SFA16 record, else "sfa16->dense(<reason>)"."""
    if not _dense_fallback_seen(rec):
        return label
    if "sfa16_confirmed" in rec:
        why = rec.get("fallback") or rec.get("sfa16_reason") or "unconfirmed"
    else:
        why = "legacy_dense_fallback_text"
    return "sfa16->dense(%s)" % why


def _provisional_fields(rec):
    return {"provisional": bool(rec.get("provisional")),
            "provisional_reason": rec.get("provisional_reason")}


def _dense_fallback_seen(rec):
    """True when a requested-SFA16 record did not run SFA16.

    Rev 4 records carry the DKV_STATUS verdict; older ones fall back to the
    legacy "dense fallback" text (flag, inline text or log file).
    """
    if "sfa16_confirmed" in rec:
        return bool(rec.get("fallback"))
    if rec.get("fallback") == "dense":
        return True
    return _log_matches(rec.get("log"), DENSE_FALLBACK_RE)


def _sfa16_proven(rec):
    """A requested-SFA16 record shows DKV ran (rev 4 proof, else DKV_ACTIVE=1)."""
    if "sfa16_confirmed" in rec:
        return rec.get("sfa16_confirmed") is True
    try:
        return int(rec.get("dkv_active")) == 1
    except (TypeError, ValueError):
        return False


def _rollback_path(rb):
    """"state_restore" when the rollback run restored a snapshot, else "dkv_rollback"."""
    restored = rb.get("state_restore")
    if restored is None:
        restored = (rb.get("metrics") or {}).get("state_restore")
    refused = rb.get("seq_rm_refused")
    if refused is None:
        refused = bool(SEQ_RM_REFUSED_RE.search(rb.get("stderr_tail") or ""))
    return "state_restore" if truthy(restored) or refused else "dkv_rollback"


def _is_sfa16_kv(kv):
    """True for SFA16's measured KV type (or the eval tool's f16 default)."""
    return kv is None or kv == SFA16_KV_TYPE or kv == EVAL_DEFAULT_KV


# Q2: the one list of per-arm metric columns (ladder.csv, curves-1m.csv).
METRIC_KEYS = ("ppl", "needle_recall", "needle_recall_single",
               "needle_recall_multi", "wsh", "trigger_rate_pct", "extra_io_pct",
               "tok_s", "decode_tok_s", "peak_vram_mib", "swa_intercepts")


def _station_rows(rec):
    """One output row per arm of a ladder station; one empty row when it has none.

    An empty station keeps its process peak VRAM (both outputs, Q2).
    """
    rows = rec.get("rows") or []
    if not rows:
        empty = dict.fromkeys(METRIC_KEYS)
        empty.update(arm="base" if rec.get("mode") == "sfa16" else rec.get("mode"),
                     peak_vram_mib=rec.get("peak_vram_mib"))
        return [empty]
    out = []
    for r in rows:
        row = {k: r.get(k) for k in METRIC_KEYS}
        row["decode_tok_s"] = r.get("tok_s")
        row["arm"] = r.get("arm")
        out.append(row)
    return out


def _finite(x):
    """True for a real, finite number (not None, NaN, inf, bool or a string)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    return math.isfinite(x)


def _row_provenance(obj):
    """A dkv-phase4-eval row's own dkv_status line and dense-fallback count."""
    out = {}
    if isinstance(obj.get("dkv_status"), str):
        out["dkv_status"] = obj["dkv_status"]
    n = num(obj.get("dense_fallbacks"))
    if n is not None:
        out["dense_fallbacks"] = int(n)
    return out


def _deeper_rows(obj, inherited_length, inherited_arm, mode, default_length,
                 default_arm, out, depth=0):
    """Walk a decoded JSON value and emit one row per (length, arm) leaf."""
    if depth > 12:
        return
    if isinstance(obj, list):
        for v in obj:
            _deeper_rows(v, inherited_length, inherited_arm, mode, default_length,
                         default_arm, out, depth + 1)
        return
    if not isinstance(obj, dict):
        return

    local_length = find_length_in_mapping(obj) or inherited_length
    local_arm = find_arm_in_mapping(obj, mode) or inherited_arm
    metrics = metrics_from_mapping(obj)

    child_nodes = [v for v in obj.values() if isinstance(v, (dict, list))]
    explicit_length = find_length_in_mapping(obj) is not None
    explicit_arm = find_arm_in_mapping(obj, mode) is not None

    # Emit a row for a leaf, or for a mapping that explicitly names its arm
    # and/or length.  Aggregate parent mappings (with children) are skipped
    # unless they are explicitly labelled, so the leaves win.
    if metrics and local_length is not None and local_arm:
        if not child_nodes or explicit_arm or explicit_length:
            row = {"length": int(local_length), "arm": local_arm}
            row.update(metrics)
            row.update(_row_provenance(obj))
            row["_score"] = (2 if explicit_arm else 0) + (1 if explicit_length else 0)
            out.append(row)

    # If this mapping is itself a single aggregate leaf (no arm, no length)
    # and the caller knows both defaults, emit it.
    if metrics and not child_nodes and local_length is None and default_length \
            and default_arm and not any(k in obj for k in ("arm", "length", "len",
                                                           "ctx", "context")):
        row = {"length": int(default_length), "arm": default_arm}
        row.update(metrics)
        row["_score"] = 0
        out.append(row)

    for key, value in obj.items():
        klen = length_from_key(key)
        karm = arm_from_key(key, mode)
        _deeper_rows(value, klen or local_length, karm or local_arm, mode,
                     default_length, default_arm, out, depth + 1)


def _looks_like_log_line(line):
    low = line.strip().lower()
    if not low or low.startswith("#"):
        return True
    bad_starts = ("llama_", "ggml_", "load_", "print_info", "system_info",
                  "sampler", "generate:", "eval time", "total time",
                  "main:", "build:", "model:", "n_ctx", "n_batch", "n_threads",
                  "warning", "error:", "usage:", "argv", "cmd")
    return low.startswith(bad_starts)


def _parse_ladder_text(text, mode, default_length, default_arm):
    rows = []
    cur_length = default_length
    cur_arm = default_arm
    for raw in clean_text(text).splitlines():
        line = raw.strip()
        if _looks_like_log_line(line):
            continue
        m = re.search(r"(?i)\b(?:length|len|ctx|context|seq_len|n_ctx|L)\b"
                      r"\s*[=:]\s*(\d{4,9})", line)
        if m:
            cur_length = int(m.group(1))
        bm = re.match(r"^\[\s*(?:L|len|length|ctx|context)?\s*=?\s*"
                      r"(\d{4,9})\s*\]$", line, re.I)
        if bm:
            cur_length = int(bm.group(1))
            continue

        am = ARM_TOKEN_RE.search(line)
        arm = normalize_arm(am.group(1), mode=mode) if am else cur_arm
        kv = parse_kv(line)
        metrics = metrics_from_mapping(kv)
        nm = re.search(r"\bneedles\s*=\s*(\d+)\s*/\s*(\d+)", line, re.I)
        if nm:
            hits, total = int(nm.group(1)), int(nm.group(2))
            pct = 100.0 * hits / total if total else 0.0
            metrics.setdefault("needle_recall", pct)
            if total > 1:
                metrics.setdefault("needle_recall_multi", pct)
            else:
                metrics.setdefault("needle_recall_single", pct)
        sm = re.search(r"\bs2\s*=\s*([0-9.]+)", line, re.I)
        if sm:
            rate = float(sm.group(1))
            metrics.setdefault("trigger_rate_pct",
                               rate * 100.0 if rate <= 1.0 else rate)
        vm = re.search(r"\bvram\s*=\s*([0-9.]+)", line, re.I)
        if vm:
            metrics.setdefault("peak_vram_mib", float(vm.group(1)))
        if not metrics:
            continue
        if cur_length is None or not arm:
            continue
        row = {"length": int(cur_length), "arm": arm}
        row.update(metrics)
        fm = re.search(r"\bfallbacks=(\d+)", line) if am else None
        if fm:
            row["dense_fallbacks"] = int(fm.group(1))
        row["_score"] = 1
        rows.append(row)
    return rows


def parse_ladder_rows(text, mode, default_length, default_arm):
    """Return a de-duplicated list of per-(length, arm) rows."""
    objects = parse_json_objects(text)
    rows = []
    for obj in objects:
        _deeper_rows(obj, None, None, mode, default_length, default_arm, rows)

    if not rows:
        rows = _parse_ladder_text(text, mode, default_length, default_arm)

    # Fallback: a flat block of key=value metrics for one length/mode.
    if not rows:
        metrics = metrics_from_mapping(parse_kv(text))
        length = default_length
        if length is None:
            for k, v in parse_kv(text).items():
                if k in ("length", "len", "ctx", "context"):
                    length = int(num(v) or 0) or None
                    break
        if metrics and length and default_arm:
            row = {"length": int(length), "arm": default_arm}
            row.update(metrics)
            row["_score"] = 0
            rows.append(row)

    # Keep the most specific row for each (length, arm).
    best = {}
    for row in rows:
        length = row.get("length")
        arm = row.get("arm")
        if not length or not arm:
            continue
        key = (int(length), str(arm))
        if key not in best or row.get("_score", 0) >= best[key].get("_score", 0):
            best[key] = row
    result = []
    for row in best.values():
        row.pop("_score", None)
        result.append(row)
    result.sort(key=lambda r: (int(r["length"]), str(r["arm"])))
    return result


# =============================================================================
# VRAM monitor and command execution
# =============================================================================


def nvidia_smi_path():
    return shutil.which("nvidia-smi")


def vram_once_mib():
    exe = nvidia_smi_path()
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        m = re.search(r"\d+", out.stdout or "")
        return int(m.group(0)) if m else None
    except Exception:
        return None


class VramMonitor(threading.Thread):
    """Poll nvidia-smi every ~200 ms while a child process runs."""

    def __init__(self, interval_ms=200):
        threading.Thread.__init__(self)
        self.daemon = True
        self.interval_ms = int(interval_ms)
        self.samples = []
        self.available = bool(nvidia_smi_path())
        self._stop_event = threading.Event()

    def run(self):
        if not self.available:
            return
        exe = nvidia_smi_path()
        proc = None
        try:
            proc = subprocess.Popen(
                [exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                 "-lms", str(self.interval_ms)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                bufsize=1)
            while not self._stop_event.is_set():
                line = proc.stdout.readline()
                if not line:
                    break
                m = re.search(r"\d+", line)
                if m:
                    self.samples.append(int(m.group(0)))
        except Exception:
            pass
        finally:
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    def stop(self):
        self._stop_event.set()
        self.join(timeout=4)

    def peak(self):
        return max(self.samples) if self.samples else None


class CappedText(object):
    """A stream kept for parsing, at most ~``cap`` characters (Q5).

    Keeps the first half and the last half.  The old cap kept only the head,
    dropping the tail where final metrics and errors are, with no note.
    """

    def __init__(self, cap):
        self.half = max(1, int(cap) // 2)
        self.head = []
        self.head_len = 0
        self.tail = collections.deque()
        self.tail_len = 0
        self.truncated = False

    def add(self, line):
        if self.head_len < self.half:
            self.head.append(line)
            self.head_len += len(line)
            return
        self.tail.append(line)
        self.tail_len += len(line)
        while self.tail_len > self.half and len(self.tail) > 1:
            self.tail_len -= len(self.tail.popleft())
            self.truncated = True

    def text(self):
        mid = "\n[... output truncated for parsing; full text in the log ...]\n" \
            if self.truncated else ""
        return "".join(self.head) + mid + "".join(self.tail)


class CmdResult(object):
    def __init__(self):
        self.argv = []
        self.env_diff = {}
        self.log_path = None
        self.stdout = ""
        self.stderr = ""
        self.rc = None
        self.duration_s = None
        self.cut = False
        self.cut_reason = None
        self.timed_out = False
        self.parse_truncated = False
        self.error = None
        self.vram_peak = None
        self.vram_baseline = None

    def combined(self):
        return (self.stdout or "") + "\n" + (self.stderr or "")

    def as_dict(self):
        return {
            "argv": self.argv,
            "env": self.env_diff,
            "log": str(self.log_path) if self.log_path else None,
            "rc": self.rc,
            "duration_s": self.duration_s,
            "cut": self.cut,
            "cut_reason": self.cut_reason,
            "timed_out": self.timed_out,
            "parse_truncated": self.parse_truncated,
            "error": self.error,
            "vram_peak_mib": self.vram_peak,
            "vram_baseline_mib": self.vram_baseline,
        }


def shell_join(argv):
    try:
        return shlex.join([str(x) for x in argv])
    except AttributeError:
        return " ".join(shlex.quote(str(x)) for x in argv)


class GateFailure(Exception):
    def __init__(self, code=3, reason="fail-closed gate"):
        Exception.__init__(self, reason)
        self.code = code
        self.reason = reason


class CutInterrupt(Exception):
    def __init__(self, reason):
        Exception.__init__(self, reason)
        self.reason = reason


MAX_PARSE_CHARS = 8_000_000


class Suite(object):
    def __init__(self, args):
        self.args = args
        self.model_id = args.model_id
        self.cfg = MODEL_CONFIGS[self.model_id]
        self.gguf = (str(Path(args.gguf).expanduser().resolve())
                     if args.gguf else "")
        self.build_dir = Path(args.build_dir)
        self.engine_commit = args.engine_commit or read_engine_commit(self.build_dir)
        self.out = Path(args.out_dir)
        self.logs = self.out / "logs"
        self.state_path = self.out / "run_state.json"
        self.start_time = time.time()
        if args.deadline_epoch:
            self.deadline = float(args.deadline_epoch)
        else:
            self.deadline = self.start_time + float(args.max_minutes) * 60.0
        self._shutdown = False
        self._shutdown_reason = None
        self._log_lock = threading.Lock()
        self.bins = {"eval": None, "bench": None, "completion": None,
                     "batched": None}
        self.help = {}
        self.state = None
        self.smoke_method = None
        self.eval_ctk = False
        self.eval_ctk_flag = None
        self.eval_ctv_flag = None
        self.ladder_ppl_tokens = None
        self.exit_code = 0

    # ------------------------------------------------------------------
    # Logging and time
    # ------------------------------------------------------------------

    def want_commit(self):
        """The engine commit rows must name (--engine-commit, else the build dir's
        ENGINE_COMMIT), or None."""
        return (getattr(self, "engine_commit", None)
                or getattr(self.args, "engine_commit", None) or None)

    def log(self, message, level="INFO"):
        line = "[%s] [%s] %s" % (iso_now(), level, message)
        with self._log_lock:
            print(line, flush=True)
            try:
                self.out.mkdir(parents=True, exist_ok=True)
                with open(self.out / "suite.log", "a", encoding="utf-8") as f:
                    f.write(line + "\n")
                    f.flush()
            except Exception:
                pass

    def remaining_s(self):
        return self.deadline - time.time()

    def should_stop(self):
        return self._shutdown or time.time() >= self.deadline

    def request_shutdown(self, reason):
        if not self._shutdown:
            self._shutdown = True
            self._shutdown_reason = reason

    def stop_reason(self):
        if self._shutdown:
            return self._shutdown_reason or "signal"
        if time.time() >= self.deadline:
            return "deadline"
        return None

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    def new_state(self):
        return {
            "schema": SCHEMA,
            "suite_rev": SUITE_REV,
            "suite_sha256": SUITE_SHA256,
            "model_id": self.model_id,
            "model_name": self.cfg.get("name"),
            "gguf": self.gguf,
            "build_dir": str(self.build_dir),
            "out_dir": str(self.out),
            # the commit every row of this state was checked against (A-M2)
            "engine_commit": self.want_commit(),
            "created_at": iso_now(),
            "updated_at": iso_now(),
            "started_epoch": self.start_time,
            "deadline_epoch": self.deadline,
            "cut": False,
            "cut_reason": None,
            "error": None,
            "notes": [],
            "results": {},
            "gates": {},
        }

    def archive_previous(self):
        if not self.out.exists():
            return
        names = ["run_state.json", "bench_sweep.json", "bench_sweep.csv",
                 "ladder.json", "ladder.csv", "multislot.json",
                 "curves-1m.json", "curves-1m.csv", "summary.json",
                 "FAIL_CLOSED_G1_G9.json", "FAIL_CLOSED_G8.json",
                 "FAIL_CLOSED_EVAL_ERROR.json"]
        existing = [n for n in names if (self.out / n).exists()]
        if not existing:
            return
        stamp = utc_now().strftime("%Y%m%d-%H%M%S")
        dest = self.out / ("archive-" + stamp)
        dest.mkdir(parents=True, exist_ok=True)
        for name in existing:
            try:
                shutil.move(str(self.out / name), str(dest / name))
            except Exception:
                pass
        self.log("archived previous outputs to %s" % dest)

    def load_state(self):
        self.out.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        if self.args.fresh:
            self.archive_previous()
        if self.state_path.exists():
            try:
                with open(self.state_path, "r", encoding="utf-8") as f:
                    state = json.load(f)
            except Exception as exc:
                raise RuntimeError("cannot parse %s: %s" % (self.state_path, exc)) from exc
            if state.get("schema") != SCHEMA:
                raise RuntimeError("unexpected state schema in %s" % self.state_path)
            if state.get("model_id") != self.model_id:
                raise RuntimeError(
                    "out-dir %s belongs to model %s, not %s; use --fresh or a "
                    "new --out-dir" % (self.out, state.get("model_id"),
                                       self.model_id))
            old_gguf = state.get("gguf")
            if old_gguf and self.gguf and old_gguf != self.gguf:
                raise RuntimeError(
                    "out-dir %s belongs to GGUF %s, not %s; use --fresh or a "
                    "new --out-dir" % (self.out, old_gguf, self.gguf))
            self.check_resumed_engine_commit(state)
            self.state = state
            # A resumed session gets a fresh deadline and a fresh cut flag.
            if self.state.get("cut"):
                self.state["previous_cut"] = {
                    "reason": self.state.get("cut_reason"),
                    "at": self.state.get("updated_at"),
                }
                self.state.setdefault("notes", []).append(
                    "resumed after a previous cut: %s" %
                    (self.state.get("cut_reason") or "unknown"))
                self.state["cut"] = False
                self.state["cut_reason"] = None
            # Rev 4 (S-2): "terminal" belongs to the session that set it.
            # Kept, every summary of this session would read as final.
            self.state.pop("terminal", None)
            self.state["deadline_epoch"] = self.deadline
            self.log("resuming: %d completed sub-test(s) in %s" %
                     (len(self.state.get("results") or {}), self.state_path))
        else:
            self.state = self.new_state()
            self.log("new run state: %s" % self.state_path)
        # Rev 4 (S-10, S-7): one entry per session, never overwritten, so a
        # resume that changed --steps/--max-depth/--bench-repeats or the
        # suite file is visible.  record_provenance() adds the binaries.
        self.state.setdefault("invocations", []).append({
            "at": iso_now(), "suite_rev": SUITE_REV,
            "suite_sha256": SUITE_SHA256, "args": jsonable(vars(self.args)),
        })

    def check_resumed_engine_commit(self, state):
        """Refuse to resume rows another engine commit recorded (A-M2).

        A state with rows must name the commit they were checked against, and it
        must be this run's; a state from before rev 4 recorded none, so its rows
        were never checked.  A state with no rows takes this run's commit.
        """
        if self.args.dry_run:
            return
        want = self.want_commit()
        recorded = state.get("engine_commit")
        if not state.get("results"):
            state["engine_commit"] = want
            return
        if recorded != want:
            raise RuntimeError(
                "out-dir %s holds rows from engine commit %s, not %s%s; use --fresh "
                "or a new --out-dir" % (
                    self.out, recorded or "(not recorded)", want or "(none)",
                    "" if recorded else ": its rows were never commit-checked"))

    def record_provenance(self):
        """Hash the binaries (and the shared libraries beside them) and the GGUF.

        The GGUF is hashed once per (path, size, mtime): it is many GB.
        """
        inv = self.state.setdefault("invocations", [{}])[-1]
        bins, libs = {}, {}
        for key, path in sorted(self.bins.items()):
            if not path:
                continue
            try:
                bins[key] = {"path": str(path), "sha256": sha256_file(path)}
            except OSError as exc:
                bins[key] = {"path": str(path), "error": str(exc)}
            d = Path(path).parent
            for lib in sorted(d.glob("lib*.so*")) + sorted(d.glob("*.dll")):
                if lib.name not in libs and lib.is_file():
                    libs[lib.name] = sha256_file(lib)
        inv["binaries"] = bins
        inv["libraries"] = libs
        if self.gguf and Path(self.gguf).is_file():
            st = os.stat(self.gguf)
            ident = {"path": self.gguf, "size": st.st_size,
                     "mtime": int(st.st_mtime)}
            old = self.state.get("gguf_provenance") or {}
            if {k: old.get(k) for k in ident} != ident or not old.get("sha256"):
                self.log("hashing GGUF %s (%d bytes)" % (self.gguf, st.st_size))
                self.state["gguf_provenance"] = dict(
                    ident, sha256=sha256_file(self.gguf), at=iso_now())

    def gate_pass_recorded(self):
        # Rev 4 (M3): honour a recorded fail only when this revision's
        # evaluator produced it.  A fail from an older rev is re-evaluated by
        # the current rules instead of aborting the session.
        if self.state.get("gates_suite_rev") != SUITE_REV:
            return None
        gates = self.state.get("gates") or {}
        for name in ("G1", "G9", "G8"):
            if (gates.get(name) or {}).get("status") == "fail":
                return name
        return None

    def record(self, key, rec):
        rec = jsonable(rec)
        rec.setdefault("key", key)
        rec.setdefault("ts", iso_now())
        self.state["results"][key] = rec
        self.flush()
        self.log("%s: %s%s" % (key, rec.get("status"),
                               (" (" + str(rec.get("error"))) + ")"
                                if rec.get("error") else ""))

    # ------------------------------------------------------------------
    # Flush outputs
    # ------------------------------------------------------------------
    def flush(self):
        if not self.state:
            return
        self.state["updated_at"] = iso_now()
        self.state["deadline_epoch"] = self.deadline
        # Q3: flush() owns state["gates"]; everything else reads them from here.
        self.state["gates"] = self.evaluate_gates()
        self.state["gates_suite_rev"] = SUITE_REV
        reasons = self.provisional_reasons()
        self.state["provisional"] = bool(reasons)
        self.state["provisional_reason"] = reasons[0] if reasons else None
        atomic_write_json(self.state_path, self.state)
        try:
            self.write_result_files()
        except Exception as exc:
            self.log("warning: could not write result files: %s" % exc, "WARN")
        try:
            self.write_summary()
        except Exception as exc:
            self.log("warning: could not write summary.json: %s" % exc, "WARN")

    # ------------------------------------------------------------------
    # Process execution
    # ------------------------------------------------------------------
    def _terminate_tree(self, proc, sig=signal.SIGTERM):
        if proc.poll() is not None:
            return
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(proc.pid), sig)
            else:
                proc.terminate()
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass

    def run_cmd(self, key, argv, env, env_diff=None, use_vram=True):
        res = CmdResult()
        res.argv = [str(x) for x in argv]
        res.env_diff = env_diff or {}
        log_path = self.logs / (safe_name(key) + ".log")
        res.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        res.vram_baseline = vram_once_mib() if use_vram else None

        start = time.time()
        monitor = None
        proc = None
        q = queue.Queue()
        threads = []

        self.log("run %s: %s" % (key, shell_join(res.argv)))

        with open(log_path, "w", encoding="utf-8", buffering=1,
                  newline="\n") as logf:
            logf.write("# key: %s\n" % key)
            logf.write("# argv: %s\n" % shell_join(res.argv))
            for k in sorted(res.env_diff):
                logf.write("# env: %s=%s\n" % (k, res.env_diff[k]))
            logf.write("# started: %s\n" % iso_now())
            logf.flush()

            try:
                popen_kwargs = dict(
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    bufsize=1,
                    cwd=str(Path.cwd()),
                )
                if os.name == "posix":
                    popen_kwargs["start_new_session"] = True
                elif hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
                    popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                proc = subprocess.Popen(res.argv, **popen_kwargs)
            except Exception as exc:
                res.error = "spawn failed: %s" % exc
                logf.write("# spawn failed: %s\n" % exc)
                res.rc = 127
                res.duration_s = time.time() - start
                self._write_cmd_meta(key, res)
                return res

            def reader(stream, name):
                try:
                    for line in iter(stream.readline, ""):
                        q.put((name, line))
                except Exception:
                    pass
                finally:
                    q.put((name, None))
                    try:
                        stream.close()
                    except Exception:
                        pass

            for stream, name in ((proc.stdout, "out"), (proc.stderr, "err")):
                t = threading.Thread(target=reader, args=(stream, name))
                t.daemon = True
                t.start()
                threads.append(t)

            if use_vram:
                monitor = VramMonitor()
                monitor.start()

            out_cap = CappedText(MAX_PARSE_CHARS)
            err_cap = CappedText(MAX_PARSE_CHARS)
            out_eof = False
            err_eof = False
            cut = False
            timed_out = False
            cut_reason = None
            cut_deadline = None
            timeout_s = float(self.args.cmd_timeout_s or 0)

            while True:
                # Session deadline / signal.
                if not cut and not timed_out:
                    reason = self.stop_reason()
                    if reason:
                        cut = True
                        cut_reason = reason
                        cut_deadline = time.time() + 6.0
                        self.log("cut (%s): terminating %s" % (reason, key), "WARN")
                        self._terminate_tree(proc)
                    elif timeout_s > 0 and (time.time() - start) > timeout_s:
                        timed_out = True
                        cut_deadline = time.time() + 6.0
                        self.log("timeout: terminating %s" % key, "WARN")
                        self._terminate_tree(proc)

                try:
                    name, line = q.get(timeout=0.15)
                except queue.Empty:
                    name = line = None
                    if (out_eof and err_eof and proc.poll() is not None):
                        break
                    if cut_deadline and time.time() > cut_deadline:
                        break
                    continue

                if line is None:
                    if name == "out":
                        out_eof = True
                    else:
                        err_eof = True
                else:
                    if name == "out":
                        logf.write(line)
                        out_cap.add(line)
                    else:
                        logf.write("[stderr] " + line)
                        err_cap.add(line)
                    logf.flush()

                if out_eof and err_eof and proc.poll() is not None:
                    break
                if cut_deadline and time.time() > cut_deadline:
                    break

            # Make sure the child is gone.
            if proc.poll() is None:
                self._terminate_tree(proc)
                try:
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            try:
                res.rc = proc.wait(timeout=5)
            except Exception:
                res.rc = proc.poll()

            for t in threads:
                t.join(timeout=2)

            # Drain anything still queued.
            while True:
                try:
                    name, line = q.get_nowait()
                except queue.Empty:
                    break
                if line is None:
                    continue
                if name == "out":
                    logf.write(line)
                    out_cap.add(line)
                else:
                    logf.write("[stderr] " + line)
                    err_cap.add(line)

            if monitor is not None:
                monitor.stop()
                res.vram_peak = monitor.peak()

            res.stdout = out_cap.text()
            res.stderr = err_cap.text()
            res.parse_truncated = out_cap.truncated or err_cap.truncated
            res.duration_s = round(time.time() - start, 3)
            if timed_out:
                res.timed_out = True
                res.cut_reason = "timeout"
            if cut:
                res.cut = True
                res.cut_reason = cut_reason
            logf.write("# rc: %s\n" % res.rc)
            logf.write("# duration_s: %s\n" % res.duration_s)
            logf.write("# peak_vram_mib: %s\n" % res.vram_peak)
            logf.write("# cut: %s (%s)\n" % (res.cut, res.cut_reason))
            if res.cut or res.timed_out:
                logf.write("# status: %s\n" % ("CUT" if res.cut else "TIMEOUT"))
            logf.flush()

        self._write_cmd_meta(key, res)
        return res

    def _write_cmd_meta(self, key, res):
        try:
            atomic_write_json(self.logs / (safe_name(key) + ".meta.json"),
                              res.as_dict())
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Build discovery
    # ------------------------------------------------------------------
    def discover_bins(self):
        explicit = {
            "eval": (self.args.eval_bin, ("dkv-phase4-eval", "phase4-eval",
                                          "dkv_phase4_eval")),
            "bench": (self.args.bench_bin, ("llama-bench",)),
            "completion": (self.args.completion_bin, ("llama-completion",)),
            "batched": (self.args.batched_bin, ("llama-batched-bench",
                                                "batched-bench",
                                                "llama_batched_bench")),
        }
        if self.args.dry_run and not self.build_dir.exists():
            return
        if not self.build_dir.exists():
            self.log("build dir does not exist: %s" % self.build_dir, "WARN")
            return

        search_dirs = [self.build_dir / "bin", self.build_dir]
        for sub in ("tools", "examples"):
            p = self.build_dir / sub
            if p.exists():
                search_dirs.append(p)
        for key, (override, names) in explicit.items():
            path = None
            if override:
                if Path(override).is_file():
                    path = str(Path(override))
                else:
                    self.log("override %s not found: %s" % (key, override), "WARN")
            if not path:
                for d in search_dirs:
                    for name in names:
                        cand = d / name
                        if cand.is_file():
                            path = str(cand)
                            break
                        cand = d / (name + ".exe")
                        if cand.is_file():
                            path = str(cand)
                            break
                    if path:
                        break
            if not path:
                # bounded recursive search
                for name in names:
                    found = None
                    for root, dirs, files in os.walk(str(self.build_dir)):
                        depth = root[len(str(self.build_dir)):].count(os.sep)
                        if depth >= 3:
                            dirs[:] = []
                            continue
                        for f in files:
                            if f == name or f == name + ".exe":
                                found = os.path.join(root, f)
                                break
                        if found:
                            break
                    if found:
                        path = found
                        break
            self.bins[key] = path
        self.log("binaries: " + ", ".join(
            "%s=%s" % (k, v or "<missing>") for k, v in sorted(self.bins.items())))
        for key in ("eval", "bench", "batched"):
            self.help[key] = self.probe_help(key)
        self.eval_ctk = self.probe_eval_ctk()

    def probe_eval_ctk(self):
        """True when dkv-phase4-eval accepts -ctk/-ctv (native or patched).

        The tool's own --help is short and may not list the patched flags, so
        probe the parser cheaply: '-ctk f16 --help' exits 0 only when -ctk is
        accepted before the help flag short-circuits.
        """
        path = self.bins.get("eval")
        if not path:
            return False
        self.eval_ctk_flag = None
        self.eval_ctv_flag = None
        if self.supports("eval", "--cache-type-k"):
            self.eval_ctk_flag = "--cache-type-k"
            self.eval_ctv_flag = "--cache-type-v"
            return True
        try:
            proc = subprocess.run([path, "-ctk", "f16", "--help"],
                                  capture_output=True, text=True, timeout=20,
                                  errors="replace")
            text = ((proc.stdout or "") + "\n" + (proc.stderr or "")).lower()
            ok = (proc.returncode == 0 and "usage" in text)
            if ok:
                self.eval_ctk_flag = "-ctk"
                self.eval_ctv_flag = "-ctv"
            self.log("eval -ctk/-ctv capability: %s" % ("yes" if ok else "no"))
            return ok
        except Exception as exc:
            self.log("eval -ctk probe failed: %s" % exc, "WARN")
            return False

    def probe_help(self, key):
        path = self.bins.get(key)
        if not path:
            return ""
        try:
            proc = subprocess.run([path, "--help"], capture_output=True, text=True,
                                  timeout=25, errors="replace")
            text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        except Exception as exc:
            self.log("help probe failed for %s: %s" % (key, exc), "WARN")
            return ""
        try:
            atomic_write_text(self.logs / ("help_%s.txt" % key), text)
        except Exception:
            pass
        return text

    def supports(self, key, flag, default_if_empty=False):
        text = self.help.get(key) or ""
        if not text:
            return default_if_empty
        return re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])",
                         text) is not None

    def model_args(self, key):
        if self.supports(key, "--model") and not self.supports(key, "-m"):
            return ["--model", self.gguf]
        return ["-m", self.gguf]

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------
    def run(self):
        self.load_state()
        # A recorded fail-closed gate stops immediately, even before binaries.
        recorded = self.gate_pass_recorded()
        if recorded:
            gates = self.evaluate_gates()
            self.write_fail_closed(recorded, gates,
                                   "a previous session recorded a fail-closed gate")
            self.exit_code = 3
            return 3

        if not self.args.dry_run and (not self.gguf or
                                      not Path(self.gguf).is_file()):
            raise RuntimeError("--gguf does not exist: %r" % self.gguf)
        if not self.args.dry_run and not self.want_commit():
            raise RuntimeError(
                "no engine commit: pass --engine-commit (the pin's fork_commit) "
                "or build with setup_and_build.sh, which writes %s"
                % (self.build_dir / "ENGINE_COMMIT"))
        self.discover_bins()
        if not self.args.dry_run:
            self.record_provenance()
        self.smoke_method = ("eval" if (self.bins.get("eval") and
                                        self.supports("eval", "--mode",
                                                      default_if_empty=True))
                             else "completion")
        if self.args.dry_run:
            self.plan()
            return 0
        if not self.bins.get("eval") and not self.bins.get("completion"):
            raise RuntimeError(
                "neither dkv-phase4-eval nor llama-completion was found under %s"
                % self.build_dir)
        self.log("smoke method: %s" % self.smoke_method)

        self.note_skipped_steps()
        try:
            def _want(name):
                steps = [s.strip() for s in (self.args.steps or "").split(",")
                         if s.strip()]
                return not steps or name in steps

            if _want("smoke"):
                self.step_smoke()
            if _want("rollback"):
                self.step_rollback()
            if _want("curves") and self.cfg.get("curves"):
                # sfa16 curves first: a death by dense-mode bench cannot starve
                # the arm the run exists to measure.
                self.step_ladder(sfa16_only=True)
            if _want("bench"):
                self.step_bench()
            if _want("ladder"):
                self.step_ladder()
            if _want("multislot"):
                self.step_multislot()
        except GateFailure:
            raise
        except CutInterrupt as exc:
            self.state["cut"] = True
            self.state["cut_reason"] = exc.reason
            self.state["terminal"] = True
            self.log("CUT: %s (completed measurements are preserved)" % exc.reason,
                     "WARN")
            self.flush()
            return 75
        except KeyboardInterrupt:
            self.state["cut"] = True
            self.state["cut_reason"] = "keyboard interrupt"
            self.state["terminal"] = True
            self.flush()
            return 75

        self.state["terminal"] = True
        self.flush()
        self.print_summary()
        return 0

    # ------------------------------------------------------------------
    # Environment
    # ------------------------------------------------------------------
    def make_env(self, sfa16=False, graphs_off=False, kv_type=None):
        env = dict(os.environ)
        # Never inherit a stale DKV / graph / ECC / cache-type switch.
        for k in list(env.keys()):
            if k.startswith("LLAMA_DKV_") or k == "GGML_CUDA_DISABLE_GRAPHS" or \
                    k.startswith("LLAMA_ARG_CACHE_TYPE_"):
                env.pop(k, None)
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        diff = {}
        if sfa16:
            # A declined DKV context is a context-creation error, not a dense
            # run under an SFA16 label (engine seam, llama.cpp-dkv#1).
            for k in ("LLAMA_DKV_SFA16", "LLAMA_DKV_REQUIRE"):
                env[k] = "1"
                diff[k] = "1"
        if graphs_off:
            env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
            diff["GGML_CUDA_DISABLE_GRAPHS"] = "1"
        if kv_type:
            env["LLAMA_ARG_CACHE_TYPE_K"] = str(kv_type)
            env["LLAMA_ARG_CACHE_TYPE_V"] = str(kv_type)
            diff["LLAMA_ARG_CACHE_TYPE_K"] = str(kv_type)
            diff["LLAMA_ARG_CACHE_TYPE_V"] = str(kv_type)
        for k in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES"):
            diff[k] = env.get(k, "")
        return env, diff

    @staticmethod
    def expect_dkv_args(sfa16):
        """dkv-phase4-eval exits 1 unless its DKV_STATUS says active=<this>.

        Passed unconditionally (not gated on --help): an eval tool that cannot
        state the arm it ran must not produce rows.
        """
        return ["--expect-dkv", "1" if sfa16 else "0"]

    def common_llama_args(self, key):
        argv = []
        if self.supports(key, "-ngl", default_if_empty=True):
            argv += ["-ngl", "99"]
        if self.supports(key, "-fa", default_if_empty=True):
            argv += ["-fa", "on"]
        return argv

    # ------------------------------------------------------------------
    # Fail-closed checkpoint
    # ------------------------------------------------------------------
    def check_fail_closed(self, names, kind, what):
        """Stop unless every gate in ``names`` is "pass" (S-1).

        "unknown", "unmeasurable" and "error" stop like "fail": a fail-closed
        gate that was not shown to hold does not let the run spend CU on
        measurements.  An evaluator error writes FAIL_CLOSED_EVAL_ERROR.json
        with the exception.  The one waiver is G8 "unmeasurable" (the tool
        prints no stale-ID count) under --allow-unverified-g8; G8 keeps its
        status, and the waiver is recorded in the state.
        """
        self.flush()
        gates = self.state["gates"]
        bad = {g: gates[g].get("status") for g in names
               if gates[g].get("status") != "pass"}
        self.log("%s: %s" % (what, ", ".join(
            "%s=%s" % (g, gates[g].get("status")) for g in names)))
        if not bad:
            self.clear_fail_closed(kind)
            return gates
        if bad == {"G8": "unmeasurable"} and getattr(
                self.args, "allow_unverified_g8", False):
            self.clear_fail_closed(kind)
            if not self.state.get("g8_waiver"):
                self.state["g8_waiver"] = {
                    "flag": "--allow-unverified-g8", "at": iso_now(),
                    "detail": gates["G8"].get("detail")}
                self.state.setdefault("notes", []).append(
                    "G8 unmeasurable (no stale-ID count); continued under "
                    "--allow-unverified-g8")
                self.flush()
            self.log("G8 is unmeasurable; continuing under "
                     "--allow-unverified-g8 (G8 is not passed)", "WARN")
            return self.state["gates"]
        errors = ["%s: %s" % (g, gates[g].get("detail")) for g in bad
                  if bad[g] == "error"]
        if errors:
            kind, reason = "EVAL_ERROR", "; ".join(errors)
        else:
            reason = "%s did not pass: %s" % (what, ", ".join(
                "%s=%s (%s)" % (g, st, gates[g].get("detail"))
                for g, st in bad.items()))
        self.write_fail_closed(kind, gates, reason,
                               gate_status=next(iter(bad.values())))
        raise GateFailure(3, "%s fail-closed" % kind)

    def clear_fail_closed(self, kind):
        """A stop from an earlier session that this checkpoint now clears.

        The stop for ``kind`` (or an evaluator-error stop) no longer holds once
        the same checkpoint passes or is waived: drop state["fail_closed"] and
        rename the FAIL_CLOSED file to CLEARED_*, so neither the summary nor
        the aggregator reports the run fail-closed.  History is kept.
        """
        fc = self.state.get("fail_closed") or {}
        if fc.get("gate") not in (kind, "EVAL_ERROR"):
            return
        fc = dict(fc, cleared_at=iso_now(), cleared_by=kind)
        self.state.setdefault("fail_closed_history", []).append(fc)
        self.state["fail_closed"] = None
        path = Path(fc.get("file") or "")
        if path.name.startswith("FAIL_CLOSED_") and path.exists():
            try:
                path.replace(path.with_name("CLEARED_" + path.name))
            except OSError as exc:
                self.log("could not rename %s: %s" % (path, exc), "WARN")
        self.log("cleared the earlier %s stop (%s)" % (fc.get("gate"), kind))
        self.flush()

    # ------------------------------------------------------------------
    # Step 1: G1 + G9 smoke parity (FAIL-CLOSED)
    # ------------------------------------------------------------------
    def smoke_kv(self, case):
        return case.get("kv") or (SFA16_KV_TYPE if case.get("sfa16") else "f32")

    def recorded_kv(self, kv):
        """The KV type a run really used: the eval tool ignores it without -ctk."""
        if self.smoke_method == "eval" and not self.eval_ctk:
            return EVAL_DEFAULT_KV
        return kv

    def build_smoke_argv(self, case):
        method = self.smoke_method
        kv = self.smoke_kv(case)
        if method == "eval":
            argv = [self.bins["eval"], "--mode", "smoke"]
            argv += self.expect_dkv_args(case["sfa16"])
            argv += self.model_args("eval")
            argv += self.common_llama_args("eval")
            if self.eval_ctk:
                argv += [self.eval_ctk_flag, kv, self.eval_ctv_flag, kv]
            if self.supports("eval", "-n", default_if_empty=True):
                argv += ["-n", "64"]
            if self.supports("eval", "--temp", default_if_empty=True):
                argv += ["--temp", "0"]
            if self.supports("eval", "--seed", default_if_empty=True):
                argv += ["--seed", str(self.args.seed)]
            if self.supports("eval", "-p", default_if_empty=True):
                argv += ["-p", SMOKE_PROMPT]
            elif self.supports("eval", "--prompt", default_if_empty=True):
                argv += ["--prompt", SMOKE_PROMPT]
            return argv

        # llama-completion fallback: the prompt's own command line.
        return [
            self.bins["completion"], "-m", self.gguf, "-ngl", "99", "-fa", "on",
            "-no-cnv", "-n", "64", "--temp", "0", "--seed", str(self.args.seed),
            "-p", SMOKE_PROMPT, "-ctk", kv, "-ctv", kv,
        ]

    def step_smoke(self):
        # The dense f32 reference is the strictest (the DKV exact region is
        # f16 by design).  dense f16 is added in suite rev 3 so G1b can
        # separate "f16 tail rounding" from "3-bit shadow error": SFA16's
        # exact sink/tail is f16, so it can only be byte-equal to an f16
        # dense reference, never to f32.
        cases = [
            ("smoke:dense_f32", dict(sfa16=False, graphs_off=False, kv="f32",
                                     label="dense f32-KV")),
            ("smoke:dense_f16", dict(sfa16=False, graphs_off=False, kv="f16",
                                     label="dense f16-KV")),
            ("smoke:sfa16_graph_on", dict(sfa16=True, graphs_off=False,
                                          label="SFA16 graph ON")),
            ("smoke:sfa16_graph_off", dict(sfa16=True, graphs_off=True,
                                           label="SFA16 graph OFF")),
        ]
        for key in ("smoke:sfa16_graph_on", "smoke:sfa16_graph_off"):
            old = self.state["results"].get(key)
            if old and not _is_sfa16_kv(old.get("smoke_kv_type")):
                # S-4: an SFA16 smoke recorded at another KV type certifies
                # nothing that is measured; run it again at SFA16_KV_TYPE.
                self.state["results"].pop(key)
                self.state.setdefault("notes", []).append(
                    "%s re-run: recorded at KV %s, SFA16 is measured at %s" %
                    (key, old.get("smoke_kv_type"), SFA16_KV_TYPE))
        existing = [self.state["results"].get(k) for k in SMOKE_KEYS]
        if all(existing):
            self.check_fail_closed(("G1", "G9"), "G1_G9",
                                   "recorded smoke parity")
            self.log("G1/G9 smoke: already completed and passing; skipping")
            return

        if not self.smoke_method:
            raise RuntimeError("no smoke-capable binary (eval or completion)")

        for key, case in cases:
            if key in self.state["results"]:
                continue
            if self.should_stop():
                raise CutInterrupt("deadline before %s" % key)
            env, diff = self.make_env(sfa16=case["sfa16"],
                                      graphs_off=case["graphs_off"])
            argv = self.build_smoke_argv(case)
            res = self.run_cmd(key, argv, env, diff, use_vram=True)
            if res.cut:
                raise CutInterrupt(res.cut_reason or "signal")
            text = res.combined()
            metrics = collect_metrics(text)
            sha_tool = extract_sha(metrics, text)
            sha_stdout = sha256_text(res.stdout) if res.stdout.strip() else None
            sha = sha_tool or sha_stdout
            sha_source = "tool" if sha_tool else ("stdout_sha256"
                                                  if sha_stdout else None)
            swa = pick_int(metrics, *SWA_ALIASES)
            status = classify_status(res, bool(sha), text)
            if case["sfa16"]:
                status, proof = sfa16_check(status, text,
                                            eval_tool=self.smoke_method == "eval",
                                            want_commit=self.want_commit())
            else:
                status, proof = dkv_arm_check(status, text, 0,
                                              want_commit=self.want_commit())
            rec = {
                "step": "smoke",
                "label": case["label"],
                "status": status,
                "returncode": res.rc,
                "parse_truncated": res.parse_truncated,
                "duration_s": res.duration_s,
                "sha": sha,
                "sha_tool": sha_tool,
                "sha_stdout": sha_stdout,
                "sha_source": sha_source,
                "swa_intercepts": swa,
                "smoke_kv_type": self.recorded_kv(self.smoke_kv(case)),
                "smoke_tokens": pick_int(metrics, "smoke_tokens"),
                "smoke_text": pick(metrics, "smoke_text"),
                "decode_tok_s": pick_float(metrics, "decode_tok_s"),
                "dkv_active": pick_int(metrics, "dkv_active"),
                "dkv_wanted": pick_int(metrics, "dkv_wanted"),
                **proof,
                "peak_vram_mib": res.vram_peak,
                "baseline_vram_mib": res.vram_baseline,
                "metrics": {k: v for k, v in metrics.items()
                            if len(str(k)) < 64},
                "stdout_tail": clean_text(res.stdout)[-4000:],
                "stderr_tail": clean_text(res.stderr)[-4000:],
                "command": res.argv,
                "env": diff,
                "log": str(res.log_path) if res.log_path else None,
                "error": res.error or (
                    None if status == "OK" else
                    ("no SHA-256 was reported or derivable" if not sha else None)),
            }
            self.record(key, rec)

        self.check_fail_closed(("G1", "G9"), "G1_G9", "smoke parity")

    # ------------------------------------------------------------------
    # Step 2: G8 / C4 rollback parity (FAIL-CLOSED)
    # ------------------------------------------------------------------
    def step_rollback(self):
        old = self.state["results"].get(ROLLBACK_KEY)
        if old and not _is_sfa16_kv(old.get("rollback_kv_type")):
            self.state["results"].pop(ROLLBACK_KEY)
            self.state.setdefault("notes", []).append(
                "rollback re-run: recorded at KV %s, SFA16 is measured at %s" %
                (old.get("rollback_kv_type"), SFA16_KV_TYPE))
        if ROLLBACK_KEY in self.state["results"]:
            self.check_fail_closed(("G8",), "G8", "recorded rollback parity")
            self.log("G8 rollback: already completed; skipping")
            return

        if not self.bins.get("eval"):
            gates = self.evaluate_gates()
            gates["G8"] = {"status": "fail",
                           "detail": "dkv-phase4-eval is missing; rollback gate "
                                     "cannot run"}
            self.write_fail_closed("G8", gates,
                                   "dkv-phase4-eval is missing")
            raise GateFailure(3, "G8 fail-closed (no eval binary)")

        if self.should_stop():
            raise CutInterrupt("deadline before rollback")

        env, diff = self.make_env(sfa16=True, graphs_off=False)
        argv = [self.bins["eval"], "--mode", "rollback"]
        argv += self.expect_dkv_args(True)
        argv += self.model_args("eval")
        if self.supports("eval", "--prompt-len"):
            argv += ["--prompt-len", "2048"]
        elif self.supports("eval", "--prompt-length"):
            argv += ["--prompt-length", "2048"]
        if self.eval_ctk:
            argv += [self.eval_ctk_flag, SFA16_KV_TYPE,
                     self.eval_ctv_flag, SFA16_KV_TYPE]
        argv += self.common_llama_args("eval")

        res = self.run_cmd(ROLLBACK_KEY, argv, env, diff, use_vram=True)
        if res.cut:
            raise CutInterrupt(res.cut_reason or "signal")
        text = res.combined()
        metrics = collect_metrics(text)
        rollback = pick(metrics, *ROLLBACK_ALIASES)
        stale = pick_int(metrics, *STALE_ALIASES)
        status = classify_status(
            res, truthy(rollback) and (stale is None or stale == 0), text)
        status, proof = sfa16_check(status, text, eval_tool=True,
                                    want_commit=self.want_commit())
        rec = {
            "step": "rollback",
            "prompt_len": 2048,
            "rollback_kv_type": (SFA16_KV_TYPE if self.eval_ctk
                                 else EVAL_DEFAULT_KV),
            "state_restore": pick_int(metrics, "state_restore"),
            "seq_rm_refused": bool(SEQ_RM_REFUSED_RE.search(clean_text(text))),
            "status": status,
            "returncode": res.rc,
            "parse_truncated": res.parse_truncated,
            "duration_s": res.duration_s,
            "rollback_exact": rollback,
            "rollback_exact_bool": truthy(rollback) if rollback is not None else None,
            "rollback_tokens_match": pick_int(metrics, "rollback_tokens_match"),
            "max_logit_diff": pick_float(metrics, "max_logit_diff"),
            "stale_ids": stale,
            **proof,
            "peak_vram_mib": res.vram_peak,
            "baseline_vram_mib": res.vram_baseline,
            "metrics": {k: v for k, v in metrics.items() if len(str(k)) < 64},
            "stdout_tail": clean_text(res.stdout)[-4000:],
            "stderr_tail": clean_text(res.stderr)[-4000:],
            "command": res.argv,
            "env": diff,
            "log": str(res.log_path) if res.log_path else None,
            "error": res.error or (
                None if status == "OK" else
                ("ROLLBACK_EXACT was not 1" if not truthy(rollback) else
                 ("stale ids after rollback: %s" % stale))),
        }
        self.record(ROLLBACK_KEY, rec)

        self.check_fail_closed(("G8",), "G8", "rollback parity")

    # ------------------------------------------------------------------
    # Step 3: speed and peak-VRAM sweep
    # ------------------------------------------------------------------
    def step_bench(self):
        if not self.bins.get("bench"):
            self.state["notes"].append(
                "llama-bench is missing; Step 3 sweep skipped")
            self.flush()
            self.log("llama-bench is missing: Step 3 skipped", "WARN")
            return

        depths = list(self.cfg["bench_depths"])
        if self.args.max_depth:
            depths = [d for d in depths if d <= int(self.args.max_depth)]
        for spec in BENCH_MODES:
            mode = spec["mode"]
            for depth in depths:
                key = "bench:%s:d%d" % (mode, depth)
                if key in self.state["results"]:
                    continue
                if self.should_stop():
                    raise CutInterrupt("deadline before %s" % key)

                env, diff = self.make_env(sfa16=spec["sfa16"], graphs_off=False)
                argv = [self.bins["bench"]]
                argv += self.model_args("bench")
                if self.supports("bench", "-ngl", default_if_empty=True):
                    argv += ["-ngl", "99"]
                if self.supports("bench", "-fa", default_if_empty=True):
                    argv += ["-fa", "1"]
                if self.supports("bench", "-p", default_if_empty=True):
                    argv += ["-p", "512"]
                if self.supports("bench", "-n", default_if_empty=True):
                    argv += ["-n", "64"]
                if self.supports("bench", "-r", default_if_empty=True):
                    argv += ["-r", str(self.args.bench_repeats)]
                if depth > 0:
                    if self.supports("bench", "-d", default_if_empty=True):
                        argv += ["-d", str(depth)]
                    else:
                        rec = {
                            "step": "bench", "mode": mode, "kv_type": spec["kv"],
                            "depth": depth, "status": "ERROR",
                            "error": "llama-bench has no -d/--n-depth; cannot set "
                                     "the KV depth", "command": argv, "env": diff,
                        }
                        self.record(key, rec)
                        continue
                if spec["sfa16"]:
                    if self.supports("bench", "-ctk", default_if_empty=True) and \
                            self.supports("bench", "-ctv", default_if_empty=True):
                        argv += ["-ctk", SFA16_KV_TYPE, "-ctv", SFA16_KV_TYPE]
                else:
                    if self.supports("bench", "-ctk", default_if_empty=True) and \
                            self.supports("bench", "-ctv", default_if_empty=True):
                        argv += ["-ctk", spec["kv"], "-ctv", spec["kv"]]
                if self.supports("bench", "-o", default_if_empty=True):
                    argv += ["-o", "json"]
                elif self.supports("bench", "--output", default_if_empty=True):
                    argv += ["--output", "json"]

                res = self.run_cmd(key, argv, env, diff, use_vram=True)
                if res.cut:
                    raise CutInterrupt(res.cut_reason or "signal")
                text = res.combined()
                pp512, tg64, parsed_rows, parse_note = parse_bench_output(
                    res.stdout, res.stderr)
                # Rev 4 (S-13): the raw "failed to create context" signal is
                # stored and bench_records() decides OOM at evaluation time,
                # so the verdict does not depend on depth order or history.
                status = classify_status(
                    res, not (pp512 is None and tg64 is None), text)
                status, proof = dkv_arm_check(status, text,
                                              1 if spec["sfa16"] else 0,
                                              want_commit=self.want_commit())
                ftcc = (res.rc != 0 and pp512 is None and tg64 is None and
                        bool(FAILED_CONTEXT_RE.search(clean_text(text))))
                rec = {
                    "step": "bench",
                    "mode": mode,
                    "kv_type": spec["kv"],
                    "sfa16": spec["sfa16"],
                    "depth": depth,
                    "pp512": pp512,
                    "tg64": tg64,
                    "peak_vram_mib": res.vram_peak,
                    "baseline_vram_mib": res.vram_baseline,
                    "status": status,
                    "duration_s": res.duration_s,
                    "returncode": res.rc,
                    "parse_truncated": res.parse_truncated,
                    "failed_to_create_context": ftcc,
                    **proof,
                    "parsed_rows": parsed_rows,
                    "parse_note": parse_note,
                    "command": res.argv,
                    "env": diff,
                    "log": str(res.log_path) if res.log_path else None,
                    "error": res.error or (
                        None if status == "OK" else
                        ("no pp/tg result parsed" if status == "ERROR" and
                         pp512 is None and tg64 is None else None)),
                }
                self.record(key, rec)

    # ------------------------------------------------------------------
    # Step 4: single-prefill ladder + multi-needle + fixed-window PPL
    # ------------------------------------------------------------------
    def ladder_key(self, mode, length, needles):
        return "ladder:%s:L%d:nd%d" % (mode, length, needles)

    def bench_status(self, mode, depth):
        return (self.bench_map().get((mode, int(depth))) or {}).get("status")

    def build_ladder_argv(self, mode, lengths, needles, ppl_tokens, json_out,
                          csv_out=None):
        argv = [self.bins["eval"], "--mode", "ladder"]
        argv += self.expect_dkv_args(mode == "sfa16")
        argv += self.model_args("eval")
        argv += self.common_llama_args("eval")
        if mode != "sfa16" and self.eval_ctk:
            argv += [self.eval_ctk_flag, mode, self.eval_ctv_flag, mode]
        if self.supports("eval", "--lengths", default_if_empty=True):
            argv += ["--lengths", ",".join(str(x) for x in lengths)]
        elif self.supports("eval", "--length"):
            argv += ["--length", str(lengths[0])]
        elif not self.help.get("eval"):
            argv += ["--lengths", ",".join(str(x) for x in lengths)]
        if self.supports("eval", "--eval-ppl-tokens", default_if_empty=True):
            argv += ["--eval-ppl-tokens", str(ppl_tokens)]
        if self.supports("eval", "--needles", default_if_empty=True):
            argv += ["--needles", str(needles)]
        if self.supports("eval", "--arms"):
            argv += ["--arms", "base,s1,s2,halo,full"]
        if json_out and self.supports("eval", "--out-json"):
            argv += ["--out-json", str(json_out)]
        elif json_out and self.supports("eval", "--json-out"):
            argv += ["--json-out", str(json_out)]
        elif self.supports("eval", "--json"):
            argv += ["--json"]
        if csv_out and self.supports("eval", "--out-csv"):
            argv += ["--out-csv", str(csv_out)]
        return argv

    def ladder_can_set_lengths(self):
        if self.supports("eval", "--lengths", default_if_empty=True):
            return True, True
        if self.supports("eval", "--length"):
            return True, False
        if not self.help.get("eval"):
            return True, True
        return False, False

    def store_ladder_result(self, mode, length, needles, ppl_tokens, res,
                            rows, invocation, cut=False):
        key = self.ladder_key(mode, length, needles)
        if key in self.state["results"]:
            return
        # Rev 4 (S-3): only a station with every requested arm is complete,
        # whatever the exit code.  One process measures a whole group of
        # lengths, so a crash at the largest station must not demote the
        # complete ones before it, and the partial one must not read as OK.
        expected = ({"base", "s1", "s2", "halo", "full"}
                    if mode == "sfa16" else {mode})
        arms_missing = sorted(expected - {str(r.get("arm")) for r in rows})
        if rows and not arms_missing:
            status = "OK"
        elif cut:
            # A cut may land mid-station: leave it missing so the next session
            # replays it from the same prefill path.
            return
        else:
            # A clean exit that left arms out is PARTIAL; a crash/timeout keeps
            # its OOM/ERROR/TIMEOUT.  Neither is retried on resume (a
            # deterministic OOM would burn CU every session); --fresh retries.
            status = classify_status(res, False,
                                     unparsed="PARTIAL" if rows else "NO_DATA")
        status, proof = dkv_arm_check(status, res.combined(),
                                      1 if mode == "sfa16" else 0, rows,
                                      want_commit=self.want_commit())
        commit = proof.get("engine_commit")
        rows = [dict(r, engine_commit=(
            (parse_dkv_status(r["dkv_status"]) or [{}])[0].get("commit")
            if isinstance(r.get("dkv_status"), str) else None) or commit)
            for r in rows]
        rec = {
            "step": "ladder",
            "mode": mode,
            "length": length,
            "needles": needles,
            "ppl_tokens": ppl_tokens,
            "cache_type": (
                "sfa16" if mode == "sfa16" else
                (mode if self.eval_ctk else "f16 (eval tool default)")),
            "status": status,
            "arms_missing": arms_missing if rows else None,
            "returncode": res.rc,
            "parse_truncated": res.parse_truncated,
            "duration_s": res.duration_s,
            "rows": rows,
            "peak_vram_mib": res.vram_peak,
            "baseline_vram_mib": res.vram_baseline,
            "invocation": invocation,
            "invocation_cut": bool(cut),
            **proof,
            "command": res.argv,
            "env": res.env_diff,
            "log": str(res.log_path) if res.log_path else None,
            "error": res.error or (
                None if status == "OK" else
                ("no ladder row parsed for this length" if status == "NO_DATA"
                 else None)),
        }
        self.record(key, rec)

    def run_ladder_group(self, mode, lengths, needles):
        lengths = [int(x) for x in lengths]
        if not lengths:
            return
        if self.should_stop():
            raise CutInterrupt("deadline before ladder %s" % mode)
        if self.remaining_s() < 6 * 60:
            raise CutInterrupt("less than 6 minutes left before ladder %s" % mode)

        ppl_tokens = int(self.ladder_ppl_tokens or self.cfg["ppl_tokens"])

        invocation = "ladder_run:%s:%d-%d:nd%d:ppl%d" % (
            mode, min(lengths), max(lengths), needles, ppl_tokens)
        json_out = self.logs / (safe_name(invocation) + ".json")
        csv_out = self.logs / (safe_name(invocation) + ".csv")
        for path in (json_out, csv_out):
            try:
                if path.exists():
                    path.unlink()
            except Exception:
                pass

        argv = self.build_ladder_argv(mode, lengths, needles, ppl_tokens,
                                      json_out, csv_out)
        env, diff = self.make_env(sfa16=(mode == "sfa16"), graphs_off=False)
        res = self.run_cmd(invocation, argv, env, diff, use_vram=True)

        text = res.combined()
        if json_out.exists():
            try:
                text += "\n" + json_out.read_text(encoding="utf-8", errors="replace")
            except Exception:
                pass
        default_length = lengths[0] if len(lengths) == 1 else None
        default_arm = "base" if mode == "sfa16" else mode
        rows = parse_ladder_rows(text, mode, default_length, default_arm)

        by_length = {}
        for row in rows:
            try:
                L = int(row.get("length"))
            except Exception:
                continue
            if L in lengths:
                by_length.setdefault(L, []).append(row)

        for L in lengths:
            self.store_ladder_result(mode, L, needles, ppl_tokens, res,
                                     by_length.get(L, []), invocation,
                                     cut=res.cut)

        if res.cut:
            raise CutInterrupt(res.cut_reason or "signal")

    def step_ladder(self, sfa16_only=False):
        if not self.bins.get("eval"):
            self.state["notes"].append(
                "dkv-phase4-eval is missing; Step 4 ladder skipped")
            self.flush()
            self.log("dkv-phase4-eval is missing: Step 4 skipped", "WARN")
            return

        can_set, can_multi = self.ladder_can_set_lengths()
        if not can_set:
            msg = ("dkv-phase4-eval advertises neither --lengths nor --length; "
                   "cannot run the ladder")
            self.state["notes"].append(msg)
            self.flush()
            self.log(msg, "WARN")
            return

        target_lengths = [int(x) for x in self.cfg["ladder_lengths"]]
        needles = int(self.cfg["ladder_needles"])

        # The fixed PPL window must be identical across arms/modes so G7's
        # deltas are comparable.  Reuse an earlier session's value; otherwise
        # choose once from the remaining budget.
        existing_ppl = [int(r.get("ppl_tokens")) for r in self.ladder_records()
                        if r.get("ppl_tokens")]
        if existing_ppl:
            self.ladder_ppl_tokens = max(set(existing_ppl),
                                         key=existing_ppl.count)
        else:
            self.ladder_ppl_tokens = int(self.cfg["ppl_tokens"])
            if self.remaining_s() < 40 * 60:
                self.ladder_ppl_tokens = min(self.ladder_ppl_tokens, 1024)
        self.log("ladder PPL window: %d tokens" % self.ladder_ppl_tokens)

        # --- SFA16 5-arm ladder (base, s1, s2, halo, full) ---
        missing = [L for L in target_lengths
                   if self.ladder_key("sfa16", L, needles) not in
                   self.state["results"]]
        if missing:
            if can_multi or len(missing) == 1:
                self.run_ladder_group("sfa16", missing, needles)
            else:
                for L in missing:
                    self.run_ladder_group("sfa16", [L], needles)

        # --- extra multi-needle point (e.g. B1 / 65K / 8 needles) ---
        for length, extra_needles in sorted(self.cfg.get("extra_needles", {}).items()):
            length = int(length)
            extra_needles = int(extra_needles)
            if self.ladder_key("sfa16", length, extra_needles) in \
                    self.state["results"]:
                continue
            self.run_ladder_group("sfa16", [length], extra_needles)

        if sfa16_only:
            # Curves models (D1/D2/D3) run the sfa16 ladder stations first so a
            # session cut by the dense bench sweep still exports curves-1m.
            self.flush()
            return

        # --- dense baselines at lengths where the bench says they fit ---
        for kv in ("f16", "q8_0", "q4_0"):
            if kv != "f16" and not self.eval_ctk:
                # The eval tool constructs common_params directly; without the
                # -ctk/-ctv capability a q8_0/q4_0 run would silently measure
                # f16.  Record the gap rather than mislabel it.
                for L in target_lengths:
                    key = self.ladder_key(kv, L, needles)
                    if key in self.state["results"]:
                        continue
                    self.record(key, {
                        "step": "ladder",
                        "mode": kv,
                        "length": L,
                        "needles": needles,
                        "ppl_tokens": None,
                        "status": "SKIPPED_UNSUPPORTED",
                        "rows": [],
                        "error": "dkv-phase4-eval does not accept -ctk/-ctv; "
                                 "dense %s cannot be selected" % kv,
                    })
                continue
            missing = []
            for L in target_lengths:
                key = self.ladder_key(kv, L, needles)
                if key in self.state["results"]:
                    continue
                status = self.bench_status(kv, L)
                if status == "OOM":
                    self.record(key, {
                        "step": "ladder",
                        "mode": kv,
                        "length": L,
                        "needles": needles,
                        "ppl_tokens": None,
                        "status": "SKIPPED_DENSE_OOM",
                        "rows": [],
                        "bench_evidence": "bench:%s:d%d=OOM" % (kv, L),
                        "error": "dense %s OOMs at this depth; not run" % kv,
                    })
                    continue
                missing.append(L)
            if not missing:
                continue
            if can_multi or len(missing) == 1:
                self.run_ladder_group(kv, missing, needles)
            else:
                for L in missing:
                    self.run_ladder_group(kv, [L], needles)

    # ------------------------------------------------------------------
    # Step 5: Stage C1 multi-slot concurrency (B models)
    # ------------------------------------------------------------------
    def step_multislot(self):
        depths = [int(x) for x in self.cfg.get("multislot") or []]
        if not depths:
            return
        if not self.bins.get("batched"):
            self.state["notes"].append(
                "llama-batched-bench is missing; Step 5 multi-slot skipped")
            self.flush()
            self.log("llama-batched-bench is missing: Step 5 skipped", "WARN")
            return

        for depth in depths:
            for kv in ("q4_0", "sfa16"):
                for slots in (4, 8):
                    key = "multislot:%s:np%d:d%d" % (kv, slots, depth)
                    if key in self.state["results"]:
                        continue
                    if self.should_stop():
                        raise CutInterrupt("deadline before %s" % key)

                    env, diff = self.make_env(sfa16=(kv == "sfa16"),
                                              graphs_off=False)
                    argv = [self.bins["batched"], "-m", self.gguf]
                    if self.supports("batched", "-ngl", default_if_empty=True):
                        argv += ["-ngl", "99"]
                    if self.supports("batched", "-fa", default_if_empty=True):
                        argv += ["-fa", "on"]
                    argv += ["-c", str(int(slots) * (int(depth) + 64) + 64),
                             "-npp", str(int(depth)), "-ntg", "64",
                             "-npl", str(int(slots))]
                    if kv == "sfa16":
                        if self.supports("batched", "-ctk", default_if_empty=True) \
                                and self.supports("batched", "-ctv",
                                                  default_if_empty=True):
                            argv += ["-ctk", SFA16_KV_TYPE, "-ctv", SFA16_KV_TYPE]
                    else:
                        if self.supports("batched", "-ctk", default_if_empty=True) \
                                and self.supports("batched", "-ctv",
                                                  default_if_empty=True):
                            argv += ["-ctk", kv, "-ctv", kv]
                    if self.supports("batched", "--output-format"):
                        argv += ["--output-format", "jsonl"]

                    res = self.run_cmd(key, argv, env, diff, use_vram=True)
                    if res.cut:
                        raise CutInterrupt(res.cut_reason or "signal")
                    text = res.combined()
                    row = parse_multislot_output(res.stdout, res.stderr, slots,
                                                 depth)
                    status = classify_status(
                        res, row is not None, text, unparsed="REFUSED",
                        nonzero=lambda t: "REFUSED" if MULTISLOT_REFUSED_RE.search(
                            t) else None)
                    if kv == "sfa16":
                        status, proof = sfa16_check(status, text,
                                                    want_commit=self.want_commit())
                    else:
                        status, proof = dkv_arm_check(status, text, 0,
                                                      want_commit=self.want_commit())
                    fell_back = bool(proof.get("fallback"))
                    rec = {
                        "step": "multislot",
                        "kv_type": kv,
                        "slots": slots,
                        "depth": depth,
                        "status": status,
                        "returncode": res.rc,
                        "parse_truncated": res.parse_truncated,
                        "duration_s": res.duration_s,
                        "peak_vram_mib": res.vram_peak,
                        "baseline_vram_mib": res.vram_baseline,
                        "row": row or {},
                        "per_slot_tg": (row or {}).get("per_slot_tg"),
                        "total_tg": (row or {}).get("total_tg"),
                        "total_speed": (row or {}).get("total_speed"),
                        "command": res.argv,
                        "env": diff,
                        "log": str(res.log_path) if res.log_path else None,
                        **proof,
                        "error": res.error or (
                            None if status == "OK" else
                            ("engine fell back to dense" if fell_back else
                             "no batched-bench data row" if status == "REFUSED"
                             else None)),
                    }
                    self.record(key, rec)

    # ------------------------------------------------------------------
    # Dry run
    # ------------------------------------------------------------------
    def plan(self):
        self.log("dry-run plan for %s (%s)" % (self.model_id,
                                               self.cfg.get("name")))
        self.log("  gguf      : %s" % self.gguf)
        self.log("  build dir : %s" % self.build_dir)
        self.log("  out dir   : %s" % self.out)
        self.log("  deadline  : %s (%.1f min)" % (
            iso_now(), self.remaining_s() / 60.0))
        self.log("  bench     : %s" % ", ".join(
            "%s@%d" % (m["mode"], d) for m in BENCH_MODES
            for d in self.cfg["bench_depths"]))
        self.log("  ladder    : %s (needles=%d, ppl=%d)" % (
            ",".join(str(x) for x in self.cfg["ladder_lengths"]),
            self.cfg["ladder_needles"], self.cfg["ppl_tokens"]))
        if self.cfg.get("extra_needles"):
            self.log("  extra     : %s" % self.cfg["extra_needles"])
        if self.cfg.get("multislot"):
            self.log("  multislot : %s" % self.cfg["multislot"])
        if self.cfg.get("curves"):
            self.log("  curves    : curves-1m.csv/json")
        self.log("  smoke via : %s" % (self.smoke_method or "auto (eval/completion)"))
        if self.bins.get("eval"):
            self.log("  eval bin  : %s" % self.bins["eval"])
        if self.bins.get("bench"):
            self.log("  bench bin : %s" % self.bins["bench"])
        self.log("  dry-run: no command was executed, no file was written")

    # ------------------------------------------------------------------
    # Gate evaluation
    # ------------------------------------------------------------------
    def smoke_records(self):
        return {k: self.state["results"].get(k) for k in SMOKE_KEYS}

    def bench_records(self):
        """Bench records with the status decided now (S-13), not when recorded.

        llama-bench reports an allocation failure as "failed to create
        context".  It is an OOM when the same mode built a context at a smaller
        depth; the record keeps the raw signal and the status it was stored
        with (``status_recorded``).
        """
        recs = [r for r in self.state["results"].values()
                if r.get("step") == "bench"]
        ok_depths = {}
        for r in recs:
            if r.get("status") == "OK":
                try:
                    d = int(r.get("depth"))
                except (TypeError, ValueError):
                    continue
                m = r.get("mode")
                ok_depths[m] = min(d, ok_depths.get(m, d))
        out = []
        for r in recs:
            ftcc = r.get("failed_to_create_context")
            if ftcc is None and r.get("status") == "ERROR":
                # A record from before rev 4 has no flag: read its log.
                ftcc = _log_matches(r.get("log"), FAILED_CONTEXT_RE)
            # A row that failed the DKV arm check (LLAMA_DKV_REQUIRE=1 turns a
            # declined context into "failed to create context") is no OOM.
            if r.get("status") == "ERROR" and ftcc and \
                    r.get("dkv_check") in (None, "ok", "not_reached"):
                try:
                    prior = int(r.get("depth")) > ok_depths.get(r.get("mode"), 1 << 62)
                except (TypeError, ValueError):
                    prior = False
                if prior:
                    r = dict(r, status="OOM", status_recorded="ERROR")
            out.append(r)
        return out

    def bench_map(self):
        out = {}
        for r in self.bench_records():
            try:
                out[(r.get("mode"), int(r.get("depth")))] = r
            except Exception:
                pass
        return out

    def ladder_records(self):
        return [r for r in self.state["results"].values()
                if r.get("step") == "ladder"]

    def ladder_rows_flat(self):
        # Rev 4 (S-3): rows of a station that did not complete (PARTIAL, or
        # an OOM/ERROR/TIMEOUT with some arms parsed) feed no gate; the CSV
        # still lists them under their status.
        out = []
        for rec in self.ladder_records():
            if rec.get("status") != "OK":
                continue
            for row in rec.get("rows") or []:
                if not isinstance(row, dict):
                    continue
                rr = dict(row)
                rr["mode"] = rec.get("mode")
                rr["length"] = rec.get("length")
                rr["needles"] = rec.get("needles")
                rr["ppl_tokens"] = rec.get("ppl_tokens")
                rr["_status"] = rec.get("status")
                out.append(rr)
        return out

    def _metric_rows(self, mode, length, arm=None, needles=None):
        rows = []
        for row in self.ladder_rows_flat():
            if row.get("mode") != mode:
                continue
            if int(row.get("length") or 0) != int(length):
                continue
            if needles is not None and int(row.get("needles") or 0) != int(needles):
                continue
            if arm and str(row.get("arm")) != str(arm):
                continue
            rows.append(row)
        # Rev 4 (M9): never fill a missing SFA16 arm with another arm's rows
        # (G7 read `full` when `base` was absent).  A dense mode has one arm,
        # so its label may differ between tool versions; keep that fallback.
        if arm and not rows and mode != "sfa16":
            return self._metric_rows(mode, length, None, needles)
        if mode == "sfa16" and not arm:
            base = [r for r in rows if str(r.get("arm")) == "base"]
            if base:
                return base
        if mode != "sfa16" and not arm:
            same = [r for r in rows if str(r.get("arm")) == mode]
            if same:
                return same
        return rows

    def ppl_for(self, mode, length, arm=None, needles=None):
        if needles is None:
            needles = self.cfg.get("ladder_needles")
        for row in self._metric_rows(mode, length, arm, needles):
            if self.ladder_ppl_tokens and row.get("ppl_tokens") is not None and \
                    int(row.get("ppl_tokens")) != int(self.ladder_ppl_tokens):
                continue
            v = num(row.get("ppl"))
            if v is not None:
                return float(v)
        return None

    def recall_for(self, mode, length, kind="multi", needles=None):
        if needles is None:
            needles = self.cfg.get("ladder_needles")
        keys = {
            "single": ("needle_recall_single",),
            "multi": ("needle_recall_multi", "needle_recall"),
            "any": ("needle_recall", "needle_recall_multi",
                    "needle_recall_single"),
        }.get(kind, ("needle_recall",))
        values = []
        for row in self._metric_rows(mode, length, None, needles):
            for k in keys:
                # S-14: rows store percents already (metrics_from_mapping);
                # recall_percent() again would turn 1 % into 100 %.
                v = num(row.get(k))
                if v is not None:
                    values.append(float(v))
                    break
        return values

    def evaluate_gates(self):
        """Evaluate every gate; never raises (flush() and rescoring call it).

        Rev 4 (S-1): the fail-closed gates G1/G1b/G9/G8 are evaluated on their
        own, so an exception in another gate cannot hide them.  An exception in
        the fail-closed part is not turned into "unknown": those gates get
        status "error", which stops the run (check_fail_closed).
        """
        gates = {}
        try:
            gates.update(self._fail_closed_gates())
        except Exception as exc:
            detail = "gate evaluation error: %s: %s" % (type(exc).__name__, exc)
            for g in FAIL_CLOSED_GATES + ("G1b",):
                gates[g] = {"status": "error", "detail": detail}
        try:
            measured = dict(gates)
            self._measurement_gates(measured)
            gates = measured
        except Exception as exc:
            detail = "gate evaluation error: %s: %s" % (type(exc).__name__, exc)
            for g in GATE_NAMES:
                gates.setdefault(g, {"status": "unknown", "detail": detail})
        # Ensure every gate is present.
        for g in GATE_NAMES:
            gates.setdefault(g, {"status": "unknown", "detail": "not evaluated"})
        return gates

    def _fail_closed_gates(self):
        gates = {}
        smoke = self.smoke_records()

        # ---- G1: graph parity (hard) + G1b: dense delta (recorded) ----
        # Suite rev 3 (ERRATA DKV-21).  Before the memfix build, every DKV
        # prefill fell back to the dense path, so "dense == SFA16" compared
        # dense against dense and could not fail.  On afbd83d the DKV path
        # runs the prefill, so dense f32-KV vs SFA16 differ by construction
        # (f16 sink/tail, 3-bit shadow elsewhere).  What must hold exactly is
        # that capturing the DKV path in a CUDA graph does not change the
        # numbers: graph ON == graph OFF.
        present = [smoke.get(k) for k in SMOKE_KEYS]
        d32 = smoke.get("smoke:dense_f32")
        d16 = smoke.get("smoke:dense_f16")
        on_run = smoke.get("smoke:sfa16_graph_on")
        off_run = smoke.get("smoke:sfa16_graph_off")
        shas = dict(zip(SMOKE_KEYS, [r.get("sha") if r else None
                                     for r in present], strict=True))
        on_sha = (on_run or {}).get("sha")
        off_sha = (off_run or {}).get("sha")

        def _bad(r):
            return (r is None or r.get("status") != "OK" or not r.get("sha"))

        sfa_bad = []
        if _bad(on_run):
            sfa_bad.append("SFA16 graph ON")
        if _bad(off_run):
            sfa_bad.append("SFA16 graph OFF")

        if on_run is None or off_run is None:
            # Not run yet (e.g. a cut during smoke): unknown, not a recorded
            # fail that would abort the resume.  check_fail_closed stops on
            # anything but "pass" once smoke has run.
            gates["G1"] = {"status": "unknown",
                           "detail": "SFA16 smoke run(s) not recorded yet",
                           "shas": shas}
            gates["G1b"] = {"status": "unknown",
                            "detail": "SFA16 smoke run(s) missing"}
        elif not all(_is_sfa16_kv(r.get("smoke_kv_type"))
                     for r in (on_run, off_run)):
            gates["G1"] = {
                "status": "unknown",
                "detail": "the SFA16 smoke runs used KV %s/%s, but SFA16 is "
                          "measured at %s; G1 does not certify it (S-4)" %
                          (on_run.get("smoke_kv_type"),
                           off_run.get("smoke_kv_type"), SFA16_KV_TYPE),
                "shas": shas}
            gates["G1b"] = {"status": "unknown",
                            "detail": "SFA16 smoke KV type mismatch"}
        elif sfa_bad:
            gates["G1"] = {
                "status": "fail",
                "detail": "SFA16 smoke run(s) did not complete or produced no "
                          "SHA-256: %s" % ", ".join(sfa_bad),
                "shas": shas,
            }
            gates["G1b"] = {"status": "unknown",
                            "detail": "SFA16 smoke run(s) missing"}
        elif on_sha != off_sha:
            gates["G1"] = {
                "status": "fail",
                "detail": "graph parity broken: SFA16 graph ON=%s != graph "
                          "OFF=%s (CUDA-graph capture changed the numerics)" %
                          (short_sha(on_sha), short_sha(off_sha)),
                "shas": shas,
            }
            gates["G1b"] = {"status": "unknown",
                            "detail": "graph parity failed; delta not "
                                      "attributable"}
        else:
            sfa_text = (on_run or {}).get("smoke_text") or ""
            dense_refs = []
            for name, run in (("f32", d32), ("f16", d16)):
                if _bad(run):
                    dense_refs.append({
                        "ref": "dense_" + name,
                        "status": "unknown",
                        "detail": "reference run did not complete",
                    })
                    continue
                same = run.get("sha") == on_sha
                dense_refs.append({
                    "ref": "dense_" + name,
                    "kv_type": run.get("smoke_kv_type"),
                    "sha": run.get("sha"),
                    "sha_short": short_sha(run.get("sha")),
                    "identical": same,
                    "first_char_diff": None if same else first_char_diff(
                        run.get("smoke_text"), sfa_text),
                    "text": (run.get("smoke_text") or "")[:400] or None,
                })
            completed = [r for r in dense_refs if r.get("status") != "unknown"]
            gates["G1"] = {
                "status": "pass",
                "detail": "graph parity: SFA16 graph ON == graph OFF (%s)" %
                          short_sha(on_sha),
                "sha256": on_sha,
                "shas": shas,
            }
            # G1b: recorded numerical delta, never fail-closed.  The only
            # thing this measures is the smoke context (plain short prompt);
            # quality at the reported lengths is G5a/G5b/G7 (bench + PPL) and
            # the G2/G3 needles.  SFA16's exact region is f16, so it can be
            # byte-equal to a dense f16 reference but not to f32.
            if not completed:
                gates["G1b"] = {
                    "status": "unknown",
                    "detail": "no dense reference smoke run completed",
                    "refs": dense_refs,
                }
            else:
                all_same = all(r.get("identical") for r in completed)
                parts = []
                for r in dense_refs:
                    if r.get("status") == "unknown":
                        parts.append("%s: not run" % r["ref"])
                    elif r.get("identical"):
                        parts.append("%s: identical (%s)" %
                                     (r["ref"], r.get("sha_short")))
                    else:
                        parts.append("%s: differs (first_char_diff=%s)" %
                                     (r["ref"], r.get("first_char_diff")))
                gates["G1b"] = {
                    "status": "pass" if all_same else "differ",
                    "detail": "SFA16 %s vs dense references at the smoke "
                              "context — %s" %
                              (short_sha(on_sha), "; ".join(parts)),
                    "sha_sfa16": on_sha,
                    "smoke_tokens": (on_run or {}).get("smoke_tokens"),
                    "refs": dense_refs,
                    "sfa16_text": sfa_text[:400] or None,
                }

        # ---- G9: SWA isolation / dense untouched ---------------------
        sfa_runs = [smoke.get("smoke:sfa16_graph_on"),
                    smoke.get("smoke:sfa16_graph_off")]
        dense_run = smoke.get("smoke:dense_f32")
        if any(r is None for r in sfa_runs):
            gates["G9"] = {
                "status": "unknown",
                "detail": "SFA16 smoke runs incomplete; SWA_INTERCEPTS unknown",
            }
        elif any(r.get("swa_intercepts") is None for r in sfa_runs):
            gates["G9"] = {
                "status": "fail",
                "detail": "SFA16 smoke did not report SWA_INTERCEPTS; cannot "
                          "prove SWA isolation",
            }
        else:
            swa = [r.get("swa_intercepts") for r in sfa_runs]
            dense_swa = dense_run.get("swa_intercepts") if dense_run else None
            active = [r.get("dkv_active") for r in sfa_runs]
            dense_active = dense_run.get("dkv_active") if dense_run else None
            # Rev 4 (S-5): DKV must be shown to have run on both SFA16 runs
            # (DKV_STATUS, or DKV_ACTIVE=1 on older records); a missing signal
            # is not a pass.  The dense run must not show DKV active.
            active_bad = [r for r in sfa_runs if not _sfa16_proven(r)]
            dense_active_bad = (
                (dense_active is not None and int(dense_active) != 0) or
                any(d.get("active") == 1 for d in
                    (dense_run or {}).get("dkv_status") or []))
            if any(int(x) != 0 for x in swa) or (dense_swa is not None and
                                                 int(dense_swa) != 0):
                gates["G9"] = {
                    "status": "fail",
                    "detail": "SWA_INTERCEPTS is not 0: sfa16_on=%s sfa16_off=%s "
                              "dense=%s" % (swa[0], swa[1], dense_swa),
                    "swa_intercepts": {"sfa16_on": swa[0],
                                       "sfa16_off": swa[1],
                                       "dense": dense_swa},
                    "dkv_active": {"sfa16_on": active[0],
                                   "sfa16_off": active[1],
                                   "dense": dense_active},
                }
            elif active_bad or dense_active_bad:
                gates["G9"] = {
                    "status": "fail",
                    "detail": "DKV_ACTIVE is wrong: sfa16_on=%s sfa16_off=%s "
                              "(want 1) dense=%s (want 0)" %
                              (active[0], active[1], dense_active),
                    "swa_intercepts": {"sfa16_on": swa[0],
                                       "sfa16_off": swa[1],
                                       "dense": dense_swa},
                    "dkv_active": {"sfa16_on": active[0],
                                   "sfa16_off": active[1],
                                   "dense": dense_active},
                }
            elif gates["G1"]["status"] != "pass":
                # Only a G1 fail fails G9; a G1 that could not be judged
                # (unknown/error) leaves G9 unknown, so a rescore of an older
                # state cannot record a fail-closed fail it never measured.
                gates["G9"] = {
                    "status": ("fail" if gates["G1"]["status"] == "fail"
                               else "unknown"),
                    "detail": "SWA_INTERCEPTS is 0, but graph parity (G1) "
                              "is %s, so the DKV path is not proven to "
                              "have run" % gates["G1"]["status"],
                    "swa_intercepts": {"sfa16_on": swa[0],
                                       "sfa16_off": swa[1],
                                       "dense": dense_swa},
                }
            else:
                gates["G9"] = {
                    "status": "pass",
                    "detail": "SWA_INTERCEPTS == 0 on both SFA16 runs: the DKV "
                              "path does not intercept SWA writes (vacuous for "
                              "models without an SWA layer); DKV_ACTIVE "
                              "sfa16_on=%s sfa16_off=%s dense=%s; graph parity "
                              "holds" % (active[0], active[1], dense_active),
                    "swa_intercepts": {"sfa16_on": swa[0],
                                       "sfa16_off": swa[1],
                                       "dense": dense_swa},
                }

        # ---- G8: rollback / fork -------------------------------------
        rb = self.state["results"].get(ROLLBACK_KEY)
        skipped = self.state.get("rollback_not_requested")
        if rb is None and skipped:
            gates["G8"] = {"status": "not_run",
                           "detail": "rollback was not requested (--steps %s); "
                                     "G8 was not measured" % skipped.get("steps")}
        elif rb is None:
            gates["G8"] = {"status": "unknown",
                           "detail": "rollback run not completed"}
        elif not _is_sfa16_kv(rb.get("rollback_kv_type")):
            gates["G8"] = {"status": "unknown",
                           "detail": "the rollback ran SFA16 at KV %s, but SFA16 "
                                     "is measured at %s; G8 does not certify it "
                                     "(S-4)" % (rb.get("rollback_kv_type"),
                                                SFA16_KV_TYPE)}
        elif rb.get("status") == "OK" and rb.get("rollback_exact_bool") is True:
            stale = rb.get("stale_ids")
            if stale is None:
                # Rev 4 (S-1): the shipped eval tool prints no stale-ID count,
                # so this half cannot be measured.  Say so; never "pass".
                waiver = self.state.get("g8_waiver")
                gates["G8"] = {
                    "status": "unmeasurable",
                    "detail": "ROLLBACK_EXACT=1, but the eval tool does not "
                              "report stale IDs; the 0-stale-IDs half of the "
                              "gate cannot be measured, so G8 is not passed%s" %
                              ("" if not waiver else
                               " [run continued under %s at %s]" %
                               (waiver.get("flag"), waiver.get("at"))),
                    "rollback_exact": rb.get("rollback_exact"),
                    "stale_ids": None,
                }
            elif int(stale) == 0:
                gates["G8"] = {
                    "status": "pass",
                    "detail": "ROLLBACK_EXACT=1; stale ids=0",
                    "rollback_exact": rb.get("rollback_exact"),
                    "stale_ids": 0,
                }
            else:
                gates["G8"] = {
                    "status": "fail",
                    "detail": "ROLLBACK_EXACT=1 but %s stale IDs remain" % stale,
                    "rollback_exact": rb.get("rollback_exact"),
                    "stale_ids": stale,
                }
        else:
            gates["G8"] = {
                "status": "fail",
                "detail": "ROLLBACK_EXACT=%r; stale ids=%r; status=%s" %
                          (rb.get("rollback_exact"), rb.get("stale_ids"),
                           rb.get("status")),
                "rollback_exact": rb.get("rollback_exact"),
                "stale_ids": rb.get("stale_ids"),
            }

        # Rev 4 (S-15): say which mechanism produced ROLLBACK_EXACT.  On a
        # hybrid model the tool's seq_rm is refused and it restores a full
        # state snapshot: that is not DKV's O(1) rollback, and a reader must
        # be able to tell.  The gate is not failed for it.
        if rb is not None:
            path = _rollback_path(rb)
            gates["G8"]["path"] = path
            if path == "state_restore":
                gates["G8"]["detail"] = (
                    "[via full state restore after seq_rm was refused, not "
                    "DKV rollback] " + (gates["G8"].get("detail") or ""))

        # A fail-closed decision already written to disk is sticky, even when
        # the underlying run record is missing (e.g. the eval binary was absent)
        # — but only while the gate that produced it still means the same thing.
        # Suite rev 3 redefined G1 (byte parity -> graph parity), so a decision
        # recorded by an older revision must not re-fail the new G1/G9; the
        # recorded rows are re-scored by the current evaluator instead.
        fc = self.state.get("fail_closed") or {}
        if fc.get("gate") == "G8" and fc.get("gate_status", "fail") == "fail":
            # Only a real failure is sticky.  A stop because G8 was
            # unmeasurable (or the evaluator raised) is re-evaluated, so a
            # rerun with --allow-unverified-g8 can continue.
            if (gates.get("G8") or {}).get("status") != "fail":
                gates["G8"] = {"status": "fail",
                               "detail": fc.get("reason") or
                                         "a previous session wrote FAIL_CLOSED_G8.json"}
        elif fc.get("gate") in ("G1_G9", "G1", "G9"):
            if fc.get("suite_rev", 0) == SUITE_REV:
                reason = fc.get("reason") or "a previous session wrote FAIL_CLOSED_G1_G9.json"
                for g in ("G1", "G9"):
                    if (gates.get(g) or {}).get("status") != "fail":
                        gates[g] = {"status": "fail", "detail": reason}
            else:
                g1 = gates.get("G1") or {}
                if g1.get("status") == "pass":
                    g1["detail"] = (
                        (g1.get("detail") or "") +
                        " [a FAIL_CLOSED recorded by suite rev %s at %s was "
                        "ignored: rev %s redefines G1]" %
                        (fc.get("suite_rev", "legacy"), fc.get("at"), SUITE_REV))

        return gates

    def _measurement_gates(self, gates):
        # An SFA16 row REFUSED only because the output carried no DKV_STATUS
        # line is unproven, not measured: it is left out of G4/G5/G6 (as an
        # absent row).  An explicit engine decline (active=0) still counts.
        bench = {k: r for k, r in self.bench_map().items()
                 if not (r.get("status") == "REFUSED" and
                         r.get("sfa16_reason") == "no_dkv_status")
                 and r.get("dkv_check") != "no_status"}

        # ---- Bench-based gates ---------------------------------------
        def ok_bench(mode, depth):
            r = bench.get((mode, int(depth)))
            return r if r and r.get("status") == "OK" else None

        # G4: SFA16 peak VRAM < q4_0 (and < f16) at the same context.
        # Peaks are compared with the process baseline recorded in the same row
        # subtracted.  A SFA16 row that ran and did not finish (OOM/ERROR/TIMEOUT)
        # at a depth where a dense reference did finish is a G4 failure: the
        # design must fit wherever q4_0 (or f16) fits.  A SFA16 row that is
        # absent was not measured and is not a failure.
        def peak_of(rec):
            if not rec:
                return None
            p = num(rec.get("peak_vram_mib"))
            if p is None:
                return None
            b = num(rec.get("baseline_vram_mib")) or 0.0
            return p - b

        g4_cmp = []
        g4_skip = []
        for (mode, depth), r in sorted(bench.items(), key=lambda x: (x[0][1],
                                                                    x[0][0])):
            if mode != "q4_0":
                continue
            s = bench.get(("sfa16", depth))
            f = bench.get(("f16", depth))
            ref_ok = ((r.get("status") == "OK") or
                      (f is not None and f.get("status") == "OK"))
            if s is not None and s.get("status") != "OK":
                if ref_ok:
                    g4_cmp.append({"depth": depth, "sfa16": None,
                                   "sfa16_status": s.get("status"),
                                   "q4_0": peak_of(r) if r.get("status") == "OK"
                                           else None,
                                   "f16": peak_of(f) if (f and f.get("status")
                                                         == "OK") else None,
                                   "ok": False,
                                   "reason": "SFA16 %s at a depth where the "
                                             "dense reference fits" %
                                             s.get("status")})
                continue
            s_peak = peak_of(s)
            if s_peak is None:
                continue  # SFA16 row absent: not measured, not a failure
            q4_peak = peak_of(r) if r.get("status") == "OK" else None
            if q4_peak is not None:
                g4_cmp.append({"depth": depth, "sfa16": s_peak,
                               "q4_0": q4_peak, "ok": s_peak < q4_peak})
            f_peak = peak_of(f) if (f and f.get("status") == "OK") else None
            if f_peak is not None:
                g4_cmp.append({"depth": depth, "sfa16": s_peak,
                               "f16": f_peak, "ok": s_peak < f_peak})
            else:
                g4_skip.append({"depth": depth,
                                "reason": "f16 row not OK (%s)" %
                                          ((f or {}).get("status") or "absent")})
        if not g4_cmp:
            gates["G4"] = {"status": "unknown",
                           "detail": "no same-depth SFA16/q4_0 peak-VRAM pair",
                           "skipped": g4_skip}
        else:
            bad = [c for c in g4_cmp if not c["ok"]]
            gates["G4"] = {
                "status": "fail" if bad else "pass",
                "detail": ("SFA16 peak VRAM (minus process baseline) is below "
                           "dense q4_0/f16 at every measured pair" if not bad else
                           "%d comparison(s) failed" % len(bad)),
                "comparisons": g4_cmp,
                "skipped": g4_skip,
            }

        # G5a: decode >= dense f16 at the longest depth where f16 fits
        f16_depths = sorted(d for (m, d), r in bench.items()
                            if m == "f16" and r.get("status") == "OK")
        if not f16_depths:
            gates["G5a"] = {"status": "unknown",
                            "detail": "dense f16 never completed; no reference"}
        else:
            d = f16_depths[-1]
            f = ok_bench("f16", d)
            s = bench.get(("sfa16", d))
            ft = f.get("tg64") if f else None
            st = s.get("tg64") if (s is not None and s.get("status") == "OK") \
                else None
            if ft is None:
                gates["G5a"] = {
                    "status": "unknown",
                    "detail": "dense f16 tg64 missing at depth %d" % d,
                    "depth": d,
                }
            elif st is None and s is not None:
                gates["G5a"] = {
                    "status": "fail",
                    "detail": "depth %d: SFA16 did not complete (%s) where dense "
                              "f16 runs at %.2f tok/s" % (d, s.get("status"), ft),
                    "depth": d, "sfa16_status": s.get("status"),
                    "f16_tg64": ft,
                }
            elif st is None:
                gates["G5a"] = {
                    "status": "unknown",
                    "detail": "depth %d: the SFA16 row was never measured (%s); "
                              "cannot test SFA16 >= f16" %
                              (d, "session cut" if self.state.get("cut")
                               else "row missing"),
                    "depth": d, "f16_tg64": ft,
                }
            else:
                gates["G5a"] = {
                    "status": "pass" if st >= ft else "fail",
                    "detail": "depth %d: sfa16 tg64=%.2f vs f16=%.2f tok/s" %
                              (d, st, ft),
                    "depth": d, "sfa16_tg64": st, "f16_tg64": ft,
                    "ratio": (st / ft if ft else None),
                }

        # G5b: decode >= dense q4_0 at 131K+
        q4_depths = sorted(d for (m, d), r in bench.items()
                           if m == "q4_0" and r.get("status") == "OK" and d >= 131072)
        if not q4_depths:
            gates["G5b"] = {"status": "unknown",
                            "detail": "dense q4_0 never completed at >=131072"}
        else:
            d = q4_depths[-1]
            q = ok_bench("q4_0", d)
            s = bench.get(("sfa16", d))
            qt = q.get("tg64") if q else None
            st = s.get("tg64") if (s is not None and s.get("status") == "OK") \
                else None
            if qt is None:
                gates["G5b"] = {"status": "unknown",
                                "detail": "q4_0 tg64 missing at depth %d" % d,
                                "depth": d}
            elif st is None and s is not None:
                gates["G5b"] = {
                    "status": "fail",
                    "detail": "q4_0 completed at depth %d (%.2f tok/s) but SFA16 "
                              "%s (did not complete)" % (d, qt, s.get("status")),
                    "depth": d, "q4_0_tg64": qt,
                    "sfa16_status": s.get("status"),
                }
            elif st is None:
                gates["G5b"] = {
                    "status": "unknown",
                    "detail": "depth %d: q4_0 completed (%.2f tok/s) but the "
                              "SFA16 row was never measured (%s)" %
                              (d, qt, "session cut" if self.state.get("cut")
                               else "row missing"),
                    "depth": d, "q4_0_tg64": qt,
                }
            else:
                gates["G5b"] = {
                    "status": "pass" if st >= qt else "fail",
                    "detail": "depth %d: sfa16 tg64=%.2f vs q4_0=%.2f tok/s" %
                              (d, st, qt),
                    "depth": d, "sfa16_tg64": st, "q4_0_tg64": qt,
                    "ratio": (st / qt if qt else None),
                }

        # G6: zero OOM where dense OOMs.  The pre-registered point is a depth at
        # which BOTH dense f16 and dense q4_0 OOM.  A depth where only one of the
        # two OOMs is not that point (the other one still fits, so SFA16 must fit
        # too - that is G4/G5b's business) and is reported separately.
        oom_by_depth = {}
        for (m, d), r in bench.items():
            if m in ("f16", "q4_0") and r.get("status") == "OOM":
                oom_by_depth.setdefault(int(d), {})[m] = r
        points = sorted(d for d, mm in oom_by_depth.items()
                        if "f16" in mm and "q4_0" in mm)
        single_side = sorted(d for d, mm in oom_by_depth.items() if len(mm) == 1)
        if not points:
            gates["G6"] = {
                "status": "unknown",
                "detail": ("no depth where BOTH dense f16 and q4_0 OOM was "
                           "measured%s") %
                          ("" if not single_side else
                           " (single-side OOM at depth(s) %s)" %
                           ",".join(str(x) for x in single_side)),
                "single_side_ooms": [{"depth": d,
                                      "modes": sorted(oom_by_depth[d])}
                                     for d in single_side],
            }
        else:
            wins, failed, not_measured = [], [], []
            for d in points:
                s = bench.get(("sfa16", d))
                if s is None:
                    not_measured.append(d)
                elif s.get("status") == "OK":
                    wins.append({"depth": d, "sfa16_tg64": s.get("tg64")})
                else:
                    failed.append({"depth": d,
                                   "sfa16_status": s.get("status")})
            if failed:
                status = "fail"
                detail = ("SFA16 did not complete at dense-OOM depth(s): %s" %
                          ",".join(str(x["depth"]) for x in failed))
            elif not_measured:
                status = "unknown"
                detail = ("SFA16 row never measured at dense-OOM depth(s): %s (%s)"
                          % (",".join(str(x) for x in not_measured),
                             "session cut" if self.state.get("cut")
                             else "row missing"))
            else:
                status = "pass"
                detail = ("SFA16 completed at every dense-OOM depth (%d)" %
                          len(wins))
            gates["G6"] = {
                "status": status, "detail": detail,
                "dense_ooms": [{"depth": d, "modes": sorted(oom_by_depth[d])}
                               for d in points],
                "sfa16_wins": wins, "sfa16_failed": failed,
                "sfa16_not_measured": not_measured,
                "single_side_ooms": [{"depth": d,
                                      "modes": sorted(oom_by_depth[d])}
                                     for d in single_side],
            }

        # G2: single-needle recall
        single = []
        for rec in self.ladder_records():
            if rec.get("mode") != "sfa16" or rec.get("status") != "OK":
                continue
            vals = self.recall_for("sfa16", rec.get("length"), "single")
            if vals:
                single.append({"length": rec.get("length"),
                               "recall": min(vals), "values": vals})
        if not single:
            gates["G2"] = {"status": "unknown",
                           "detail": "no single-needle recall was reported; the "
                                     "eval tool exports only multi-needle "
                                     "hits/total (needles=4/8), so the "
                                     "pre-registered single-needle probe was "
                                     "never run"}
        else:
            bad = [x for x in single if x["recall"] < 99.999]
            gates["G2"] = {
                "status": "fail" if bad else "pass",
                "detail": ("single-needle recall is 100% at every measured "
                           "length" if not bad else
                           "%d length(s) below 100%%" % len(bad)),
                "measurements": single,
                "note": "the tool does not report the needle's depth; this "
                        "gate assumes the pre-registered >=50% depth probe",
            }

        # G3: multi-needle recall vs dense q4_0
        g3_pairs = []
        for rec in self.ladder_records():
            if rec.get("mode") != "sfa16" or rec.get("status") != "OK":
                continue
            L = rec.get("length")
            s_vals = self.recall_for("sfa16", L, "multi")
            q_vals = self.recall_for("q4_0", L, "multi")
            if s_vals and q_vals:
                g3_pairs.append({"length": L, "sfa16": min(s_vals),
                                 "q4_0": min(q_vals),
                                 "ok": min(s_vals) >= min(q_vals) - 1e-6,
                                 "basis": "aggregate hits/total only: the eval "
                                          "tool does not export a per-needle "
                                          "set, so a different-needle loss with "
                                          "equal totals cannot be detected"})
        if not g3_pairs:
            gates["G3"] = {"status": "unknown",
                           "detail": "no same-length SFA16/q4_0 multi-needle "
                                     "recall pair"}
        else:
            bad = [p for p in g3_pairs if not p["ok"]]
            gates["G3"] = {
                "status": "fail" if bad else "pass",
                "detail": ("SFA16 multi-needle recall is at least dense q4_0 "
                           "at every pair" if not bad else
                           "%d pair(s) lose vs q4_0" % len(bad)),
                "pairs": g3_pairs,
                "basis": "aggregate multi-needle recall (the tool does not "
                         "report per-needle loss as a set)",
            }

        # G7: fixed-window PPL
        g7 = []
        for rec in self.ladder_records():
            if rec.get("mode") != "sfa16" or rec.get("status") != "OK":
                continue
            L = rec.get("length")
            s = self.ppl_for("sfa16", L, "base")
            f = self.ppl_for("f16", L, "f16")
            q = self.ppl_for("q4_0", L, "q4_0")
            if s is None or f is None or q is None:
                continue
            d_s = s - f
            d_q = q - f
            g7.append({
                "length": L, "sfa16": s, "f16": f, "q4_0": q,
                "delta_sfa16_f16": d_s, "delta_q4_f16": d_q,
                "ok": (d_s <= d_q + 1e-9) and (s <= q + 1e-9),
            })
        if not g7:
            gates["G7"] = {"status": "unknown",
                           "detail": "no length has SFA16, f16 and q4_0 PPL"}
        else:
            bad = [x for x in g7 if not x["ok"]]
            gates["G7"] = {
                "status": "fail" if bad else "pass",
                "detail": ("PPL(SFA16-f16) <= PPL(q4_0-f16) and PPL(SFA16) <= "
                           "PPL(q4_0) at every measured length" if not bad else
                           "%d length(s) violate the PPL relation" % len(bad)),
                "measurements": g7,
            }

        # G10: 1M curve completeness + K2b global fallback
        if not self.cfg.get("curves"):
            gates["G10"] = {"status": "n/a",
                            "detail": "1M curves are collected on D1/D2/D3 only"}
        else:
            target = [int(x) for x in self.cfg["ladder_lengths"]]
            curves_rows, curves_info = self.curve_rows_and_info()
            complete_lengths = [int(x) for x in
                                (curves_info.get("complete_lengths") or [])]
            missing = [L for L in target if L not in complete_lengths]
            k2b = None
            for rec in self.state["results"].values():
                m = rec.get("metrics") or {}
                for k in ("k2b_global_fallback", "k2b_global", "k2b_fallback",
                          "global_fallback_verified"):
                    if k in m:
                        k2b = m[k]
                        break
                if k2b is not None:
                    break
            cut = bool(self.state.get("cut"))
            k2b_state = ("verified" if truthy(k2b) else
                         "not-verified: no harness metric emits the K2b global "
                         "fallback (A6 is covered by the local 512K/1M gate)")
            if missing:
                gates["G10"] = {
                    "status": "unknown",
                    "detail": "curves incomplete for length(s): %s (%s); k2b=%s" %
                              (",".join(str(x) for x in missing),
                               "session cut" if cut else "stations not measured",
                               k2b_state),
                    "present": sorted(complete_lengths),
                    "missing": missing,
                    "k2b_global_fallback": k2b_state,
                }
            else:
                # S-9: G10 is the curve AND the K2b global fallback.  With K2b
                # unverified the curve half alone is not a pass (as G8/G11
                # treat a half they cannot measure).
                gates["G10"] = {
                    "status": "pass" if truthy(k2b) else "unknown",
                    "detail": "all %d lengths exported with OK SFA16 base rows; "
                              "k2b=%s" % (len(target), k2b_state),
                    "present": sorted(complete_lengths),
                    "curve_complete": True,
                    "k2b_global_fallback": k2b_state,
                }

        # G11: KV-ECC attribution and efficiency
        arms = set()
        extra_io = []
        arm_res = {}
        for row in self.ladder_rows_flat():
            if row.get("mode") != "sfa16":
                continue
            arm = row.get("arm")
            if arm:
                arms.add(str(arm))
            v = num(row.get("extra_io_pct"))
            if v is not None:
                extra_io.append(float(v))
            if arm and row.get("length") is not None:
                key = (int(row.get("length")), str(arm))
                arm_res[key] = {
                    "ppl": num(row.get("ppl")),
                    "needle": num(row.get("needle_recall_multi")) or
                              num(row.get("needle_recall")),
                    "tok_s": num(row.get("tok_s")),
                }
        required = {"base", "s1", "s2", "halo", "full"}
        # S-8: all five arms must have run at each length, not as a union
        # over lengths (base+s1 at 16K and s2/halo/full at 65K passed).
        arms_at = {}
        for (L, arm) in arm_res:
            arms_at.setdefault(L, set()).add(arm)
        short = {L: sorted(required - a) for L, a in sorted(arms_at.items())
                 if not required.issubset(a)}
        deltas = []
        for (L, arm) in sorted(arm_res):
            if arm == "base":
                continue
            base = arm_res.get((L, "base"))
            if not base:
                continue
            cur = arm_res[(L, arm)]
            d = {"length": L, "arm": arm}
            if cur["ppl"] is not None and base["ppl"] is not None:
                d["delta_ppl_vs_base"] = cur["ppl"] - base["ppl"]
            if cur["needle"] is not None and base["needle"] is not None:
                d["delta_needle_pct_vs_base"] = cur["needle"] - base["needle"]
            if cur["tok_s"] is not None and base["tok_s"] is not None:
                d["delta_tok_s_vs_base"] = cur["tok_s"] - base["tok_s"]
            if len(d) > 2:
                deltas.append(d)
        if not arms:
            gates["G11"] = {"status": "unknown",
                            "detail": "no SFA16 ladder arms were reported"}
        elif short:
            gates["G11"] = {
                "status": "unknown",
                "detail": "missing SFA16 arm(s) at length(s): %s" % "; ".join(
                    "%d: %s" % (L, ",".join(m)) for L, m in short.items()),
                "arms": sorted(arms),
                "arms_missing_by_length": {str(L): m for L, m in short.items()},
            }
        elif gates["G1"]["status"] != "pass":
            gates["G11"] = {
                "status": ("fail" if gates["G1"]["status"] == "fail"
                           else "unknown"),
                "detail": "all five arms ran, but G1 on the flags-OFF path is "
                          "%s (zero-regression condition)" %
                          gates["G1"]["status"],
                "arms": sorted(arms),
            }
        elif not extra_io:
            gates["G11"] = {
                "status": "unknown",
                "detail": "all five arms ran; the isolated deltas vs base are "
                          "reported in `deltas`, but the eval tool does not "
                          "export extra refine I/O, so the <=15% efficiency "
                          "half is unverified",
                "arms": sorted(arms),
                "deltas": deltas,
                "max_extra_io_pct": None,
            }
        else:
            worst = max(extra_io)
            gates["G11"] = {
                "status": "pass" if worst <= 15.0 else "fail",
                "detail": "all five arms ran; max extra refine I/O %.2f%% "
                          "(limit 15%%)" % worst,
                "arms": sorted(arms),
                "deltas": deltas,
                "max_extra_io_pct": worst,
            }


    # ------------------------------------------------------------------
    # Output files
    # ------------------------------------------------------------------
    def bench_missing_rows(self):
        """Rows the plan asked for that this session did not measure.

        status is "cut" when the session hit its limit and "not-run" when the
        step was skipped; it is never OOM.  Report aggregation can then separate
        a missing arm from a measured failure.
        """
        depths = [int(d) for d in self.cfg.get("bench_depths") or []]
        if self.args.max_depth:
            depths = [d for d in depths if d <= int(self.args.max_depth)]
        have = {(r.get("mode"), int(r.get("depth") or 0))
                for r in self.bench_records()}
        out = []
        for spec in BENCH_MODES:
            for d in depths:
                if (spec["mode"], d) in have:
                    continue
                out.append({"model_id": self.model_id, "mode": spec["mode"],
                            "depth": d,
                            "status": "cut" if self.state.get("cut")
                                      else "not-run",
                            "baseline_vram_mib": None, "peak_vram_mib": None})
        return out

    def bench_output_rows(self):
        rows = []
        for r in sorted(self.bench_records(),
                        key=lambda x: (MODE_ORDER.get(x.get("mode"), 9),
                                       int(x.get("depth") or 0))):
            rows.append({
                "model_id": self.model_id,
                "mode": (_dense_label(r) if r.get("mode") == "sfa16"
                         else r.get("mode")),
                **_provisional_fields(r),
                "engine_commit": r.get("engine_commit"),
                "dkv_check": r.get("dkv_check"),
                "kv_type": r.get("kv_type"),
                "depth": r.get("depth"),
                "pp512": r.get("pp512"),
                "tg64": r.get("tg64"),
                "peak_vram_mib": r.get("peak_vram_mib"),
                "baseline_vram_mib": r.get("baseline_vram_mib"),
                "status": r.get("status"),
                "duration_s": r.get("duration_s"),
                "returncode": r.get("returncode"),
                "log": r.get("log"),
                "ts": r.get("ts"),
            })
        return rows

    def ladder_output_rows(self):
        rows = []
        for rec in self.ladder_records():
            base = {
                "model_id": self.model_id,
                "length": rec.get("length"),
                "needles": rec.get("needles"),
                "mode": (_dense_label(rec) if rec.get("mode") == "sfa16"
                         else rec.get("mode")),
                **_provisional_fields(rec),
                "engine_commit": rec.get("engine_commit"),
                "dkv_check": rec.get("dkv_check"),
                "ppl_tokens": rec.get("ppl_tokens"),
                "status": rec.get("status"),
                "source_key": rec.get("key"),
            }
            for r in _station_rows(rec):
                rows.append(dict(base, **r))
        rows.sort(key=lambda r: (int(r.get("length") or 0),
                                 str(r.get("mode") or ""),
                                 str(r.get("arm") or "")))
        return rows

    def multislot_output_rows(self):
        rows = []
        for rec in self.state["results"].values():
            if rec.get("step") != "multislot":
                continue
            row = rec.get("row") or {}
            fell_back = _dense_fallback_seen(rec)
            rows.append({
                "model_id": self.model_id,
                # Rev 4 (M12): a run that fell back is not an SFA16 result.
                "kv_type": (_dense_label(rec) if rec.get("kv_type") == "sfa16"
                            else rec.get("kv_type")),
                **_provisional_fields(rec),
                "slots": rec.get("slots"),
                "depth": rec.get("depth"),
                "pp": row.get("pp"),
                "pl": row.get("pl"),
                "n_kv": row.get("n_kv"),
                "speed_pp": row.get("speed_pp"),
                "speed_tg": row.get("speed_tg"),
                "per_slot_tg": rec.get("per_slot_tg"),
                "total_tg": rec.get("total_tg"),
                "total_speed": rec.get("total_speed"),
                "peak_vram_mib": rec.get("peak_vram_mib"),
                "status": "REFUSED" if fell_back else rec.get("status"),
                "duration_s": rec.get("duration_s"),
                "returncode": rec.get("returncode"),
                "log": rec.get("log"),
                "ts": rec.get("ts"),
            })
        rows.sort(key=lambda r: (int(r.get("depth") or 0), str(r.get("kv_type")),
                                 int(r.get("slots") or 0)))
        return rows

    def curve_rows_and_info(self):
        target = [int(x) for x in self.cfg["ladder_lengths"]]
        rows = []
        for rec in self.ladder_records():
            mode = rec.get("mode")
            if mode not in ("sfa16", "f16", "q8_0", "q4_0"):
                continue
            for r in _station_rows(rec):
                rows.append(dict({"model_id": self.model_id,
                                  "length": rec.get("length"), "mode": mode,
                                  "status": rec.get("status"),
                                  "source_key": rec.get("key")}, **r))
        # Make a hole visible rather than silently missing.
        have_base = {int(r.get("length")) for r in rows
                     if r.get("mode") == "sfa16" and r.get("arm") == "base"}
        for L in target:
            if L not in have_base:
                rows.append(dict({"model_id": self.model_id, "length": L,
                                  "mode": "sfa16", "arm": "base",
                                  "status": "MISSING", "source_key": None},
                                 **dict.fromkeys(METRIC_KEYS)))
        rows.sort(key=lambda r: (int(r.get("length") or 0), str(r.get("mode")),
                                 str(r.get("arm"))))
        # Rev 4 (M1): a station is complete only when it measured something.
        # OOM / ERROR / TIMEOUT stations used to count, so G10 passed on a
        # curve of failures.
        complete_lengths = sorted({int(r["length"]) for r in rows
                                   if r.get("mode") == "sfa16"
                                   and r.get("arm") == "base"
                                   and r.get("status") == "OK"
                                   and _finite(r.get("ppl"))})
        complete = all(L in complete_lengths for L in target)
        l_break = None
        l_break_reason = "no degradation measured up to %d" % max(target)
        base_rows = sorted([r for r in rows if r.get("mode") == "sfa16"
                            and r.get("arm") == "base"],
                           key=lambda r: int(r.get("length") or 0))
        first_ppl = None
        for r in base_rows:
            st = r.get("status")
            ppl = num(r.get("ppl"))
            rec = num(r.get("needle_recall_multi")) or num(r.get("needle_recall"))
            if first_ppl is None and ppl:
                first_ppl = ppl
            if st not in ("OK", "PARTIAL"):
                l_break = int(r.get("length"))
                l_break_reason = "status %s at %d" % (st, l_break)
                break
            if rec is not None and rec < 50.0:
                l_break = int(r.get("length"))
                l_break_reason = "multi-needle recall %.1f%% at %d" % (rec, l_break)
                break
            if first_ppl and ppl and ppl > 2.0 * first_ppl:
                l_break = int(r.get("length"))
                l_break_reason = "PPL %.3f is >2x the first station (%.3f)" % (
                    ppl, first_ppl)
                break
        return rows, {
            "model_id": self.model_id,
            "target_lengths": target,
            "complete_lengths": complete_lengths,
            "complete": complete,
            "l_break": l_break,
            "l_break_reason": l_break_reason,
            "rows": rows,
        }

    def write_result_files(self):
        bench_rows = self.bench_output_rows()
        atomic_write_json(self.out / "bench_sweep.json", {
            "schema": SCHEMA,
            "model_id": self.model_id,
            "generated_at": iso_now(),
            "rows": bench_rows,
        })
        write_csv(self.out / "bench_sweep.csv",
                  ["model_id", "mode", "kv_type", "depth", "pp512", "tg64",
                   "peak_vram_mib", "baseline_vram_mib", "status", "duration_s",
                   "returncode", "provisional", "provisional_reason",
                   "engine_commit", "dkv_check", "log", "ts"],
                  bench_rows)

        ladder_rows = self.ladder_output_rows()
        atomic_write_json(self.out / "ladder.json", {
            "schema": SCHEMA,
            "model_id": self.model_id,
            "generated_at": iso_now(),
            "rows": ladder_rows,
        })
        write_csv(self.out / "ladder.csv",
                  ["model_id", "length", "needles", "mode", "arm", "ppl_tokens",
                   "status", *METRIC_KEYS, "provisional", "provisional_reason",
                   "engine_commit", "dkv_check", "source_key"],
                  ladder_rows)

        multi_rows = self.multislot_output_rows()
        atomic_write_json(self.out / "multislot.json", {
            "schema": SCHEMA,
            "model_id": self.model_id,
            "generated_at": iso_now(),
            "rows": multi_rows,
        })

        if self.cfg.get("curves"):
            curves, info = self.curve_rows_and_info()
            atomic_write_json(self.out / "curves-1m.json", {
                "schema": SCHEMA,
                "generated_at": iso_now(),
                "model_id": self.model_id,
                "info": {k: v for k, v in info.items() if k != "rows"},
                "rows": curves,
            })
            write_csv(self.out / "curves-1m.csv",
                      ["model_id", "length", "mode", "arm", "status",
                       *METRIC_KEYS, "source_key"],
                      curves)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    def build_summary(self):
        # Q3: reuse the gates flush() just evaluated instead of a second pass.
        gates = (self.state.get("gates")
                 if self.state.get("gates_suite_rev") == SUITE_REV and
                 self.state.get("gates") else self.evaluate_gates())
        counts = {}
        for g in gates.values():
            st = g.get("status", "unknown")
            counts[st] = counts.get(st, 0) + 1

        smoke = {}
        for k in SMOKE_KEYS:
            r = self.state["results"].get(k)
            if r:
                smoke[k] = {
                    "status": r.get("status"), "sha": r.get("sha"),
                    "sha_source": r.get("sha_source"),
                    "swa_intercepts": r.get("swa_intercepts"),
                    "peak_vram_mib": r.get("peak_vram_mib"),
                }

        peak_rows = [{
            "mode": r.get("mode"), "depth": r.get("depth"),
            "peak_vram_mib": r.get("peak_vram_mib"), "status": r.get("status"),
        } for r in self.bench_records()]

        speed_ratios = []
        bm = self.bench_map()
        for (mode, depth), r in sorted(bm.items(), key=lambda x: x[0][1]):
            if mode != "sfa16" or r.get("status") != "OK":
                continue
            for ref in ("f16", "q4_0"):
                rr = bm.get((ref, depth))
                if not rr or rr.get("status") != "OK":
                    continue
                a = num(r.get("tg64"))
                b = num(rr.get("tg64"))
                if a and b:
                    speed_ratios.append({
                        "depth": depth, "reference": ref,
                        "sfa16_tg64": a, "reference_tg64": b,
                        "ratio": a / b,
                    })

        g7 = (gates.get("G7") or {}).get("measurements") or []
        needle = {
            "G2": (gates.get("G2") or {}).get("measurements") or [],
            "G3": (gates.get("G3") or {}).get("pairs") or [],
        }
        curves_info = None
        if self.cfg.get("curves"):
            _, info = self.curve_rows_and_info()
            curves_info = {k: v for k, v in info.items() if k != "rows"}

        summary = {
            "schema": SCHEMA,
            "model_id": self.model_id,
            "model_name": self.cfg.get("name"),
            "gguf": self.gguf,
            "build_dir": str(self.build_dir),
            "out_dir": str(self.out),
            "generated_at": iso_now(),
            "started_at": self.state.get("created_at"),
            "deadline_epoch": self.deadline,
            "remaining_s": round(self.remaining_s(), 1),
            # S-2: a cut run is incomplete too; see provisional_reasons.
            "provisional": bool(self.provisional_reasons()),
            "provisional_reason": (self.provisional_reasons() or [None])[0],
            "provisional_reasons": self.provisional_reasons(),
            "cut": bool(self.state.get("cut")),
            "cut_reason": self.state.get("cut_reason"),
            "previous_cut": self.state.get("previous_cut"),
            "error": self.state.get("error"),
            "gates": gates,
            "gate_summary": counts,
            "smoke": {"method": self.smoke_method, "runs": smoke},
            "swa_intercepts": {
                k: (v.get("swa_intercepts") if v else None)
                for k, v in smoke.items()
            },
            "bench": {"rows": len(peak_rows), "peak_vram": peak_rows,
                      "speed_ratios": speed_ratios,
                      "missing": self.bench_missing_rows()},
            "ladder": {
                "rows": len(self.ladder_output_rows()),
                "arms": sorted({str(r.get("arm"))
                                for r in self.ladder_rows_flat()
                                if r.get("mode") == "sfa16" and r.get("arm")}),
            },
            "ppl_deltas": g7,
            "needle_recall": needle,
            "curves": curves_info,
            "multislot": self.multislot_output_rows(),
            "results_count": len(self.state.get("results") or {}),
            "state_file": str(self.state_path),
            "suite_rev": SUITE_REV,
            "suite_sha256": SUITE_SHA256,
            "invocations": self.state.get("invocations") or [],
            "gguf_provenance": self.state.get("gguf_provenance"),
            "g8_waiver": self.state.get("g8_waiver"),
            "fail_closed": self.state.get("fail_closed"),
            "notes": self.state.get("notes") or [],
        }
        return summary

    def provisional_reasons(self):
        """Why this run's results are not final ([] when they are), most substantive first."""
        reasons = []
        if self.state.get("g8_waiver"):
            reasons.append("g8_unverified")
        if ((self.state.get("gates") or {}).get("G8") or {}).get("status") == "not_run":
            reasons.append("g8_not_run")
        for why in ("dirty_engine_build", "untraceable_engine_build"):
            if any(r.get("provisional_reason") == why
                   for r in (self.state.get("results") or {}).values()):
                reasons.append(why)
        if self.state.get("cut"):
            reasons.append("cut")
        if not self.state.get("terminal"):
            reasons.append("not_finished")
        return reasons

    def note_skipped_steps(self):
        """Record that this session's --steps leave out rollback, so G8 reads not_run."""
        steps = [x.strip() for x in (self.args.steps or "").split(",") if x.strip()]
        if steps and "rollback" not in steps:
            self.state["rollback_not_requested"] = {"steps": ",".join(steps),
                                                    "at": iso_now()}

    def write_summary(self):
        summary = self.build_summary()
        atomic_write_json(self.out / "summary.json", summary)
        return summary

    def print_summary(self):
        summary = self.write_summary()
        gates = summary.get("gates") or {}
        self.log("=== GATES ===")
        for g in GATE_NAMES:
            info = gates.get(g) or {}
            self.log("  %-4s %-8s %s" % (g, info.get("status"),
                                          info.get("detail", "")))
        self.log("gate summary: %s" % json.dumps(summary.get("gate_summary"),
                                                 sort_keys=True))
        if summary.get("cut"):
            self.log("run is CUT (%s): rerun the same command to resume" %
                     summary.get("cut_reason"), "WARN")

    # ------------------------------------------------------------------
    # Fail-closed artefacts
    # ------------------------------------------------------------------
    def write_fail_closed(self, kind, gates, reason, gate_status="fail"):
        name = {"G8": "FAIL_CLOSED_G8.json",
                "EVAL_ERROR": "FAIL_CLOSED_EVAL_ERROR.json"}.get(
                    kind, "FAIL_CLOSED_G1_G9.json")
        payload = {
            "schema": SCHEMA,
            "suite_rev": SUITE_REV,
            "status": "FAIL_CLOSED",
            "gate": kind,
            "gate_status": gate_status,
            "reason": reason,
            # Rev 4 (M3): every caller passes gates from this revision's
            # evaluator (a recorded fail is honoured only when this rev wrote
            # it), so the failure is this revision's.
            "source_suite_rev": SUITE_REV,
            "model_id": self.model_id,
            "model_name": self.cfg.get("name"),
            "gguf": self.gguf,
            "generated_at": iso_now(),
            "gates": {k: gates.get(k) for k in GATE_NAMES},
            "smoke_runs": {k: self.state["results"].get(k) for k in SMOKE_KEYS},
            "rollback_run": self.state["results"].get(ROLLBACK_KEY),
            "action": "exit 3; stop the VM and fix the adapter before spending "
                      "more CU",
            "state_file": str(self.state_path),
        }
        atomic_write_json(self.out / name, payload)
        self.state["gates"] = gates
        self.state["gates_suite_rev"] = SUITE_REV
        self.state["fail_closed"] = {"gate": kind, "reason": reason,
                                     "gate_status": gate_status,
                                     "suite_rev": SUITE_REV,
                                     "file": str(self.out / name),
                                     "at": iso_now()}
        self.log("FAIL-CLOSED: %s (%s)" % (kind, reason), "ERROR")
        self.log("wrote %s; exiting 3 without running further stages" %
                 (self.out / name), "ERROR")
        try:
            self.flush()
        except Exception:
            pass


# =============================================================================
# Output parsers for llama-bench and llama-batched-bench
# =============================================================================


def parse_bench_output(stdout, stderr):
    """Return (pp512, tg64, row_count, note)."""
    text = clean_text((stdout or "") + "\n" + (stderr or ""))
    candidates = []
    for obj in parse_json_objects(stdout or ""):
        if isinstance(obj, list):
            candidates.extend([d for d in obj if isinstance(d, dict)])
        elif isinstance(obj, dict):
            candidates.append(obj)

    pp_values = []
    tg_values = []
    for d in candidates:
        n_prompt = num(d.get("n_prompt"))
        n_gen = num(d.get("n_gen"))
        ts = num(d.get("avg_ts"))
        if ts is None:
            ts = num(d.get("t_s"))
        if ts is None:
            ts = num(d.get("tokens_per_second"))
        if ts is None:
            continue
        if n_prompt and n_prompt > 0:
            pp_values.append(float(ts))
        if n_gen and n_gen > 0:
            tg_values.append(float(ts))
    if pp_values or tg_values:
        return (pp_values[-1] if pp_values else None,
                tg_values[-1] if tg_values else None,
                len(candidates), "json")

    # Markdown/CSV table fallback.
    pp = tg = None
    seen = 0
    for line in text.splitlines():
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        for i, cell in enumerate(cells):
            m = re.match(r"^(pp|tg)(\d+)\b", cell, re.I)
            if not m:
                continue
            seen += 1
            speed = None
            for j in range(i + 1, min(i + 3, len(cells))):
                mm = re.search(r"[-+]?\d+(?:\.\d+)?", cells[j])
                if mm:
                    speed = float(mm.group(0))
                    break
            if speed is None:
                continue
            if m.group(1).lower() == "pp":
                pp = speed
            else:
                tg = speed
    if pp is not None or tg is not None:
        return pp, tg, seen, "table"
    return None, None, 0, "no pp/tg row parsed"


def parse_multislot_output(stdout, stderr, slots, depth):
    """Return one batched-bench data row (per-slot and total tok/s)."""
    text = clean_text((stdout or "") + "\n" + (stderr or ""))
    rows = []
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if isinstance(d, dict):
            rows.append(d)

    if not rows:
        for line in text.splitlines():
            if not line.strip().startswith("|"):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) != 10:
                continue
            try:
                row = {
                    "pp": int(cells[0]), "tg": int(cells[1]), "pl": int(cells[2]),
                    "n_kv": int(cells[3]),
                    "t_pp": float(cells[4]), "speed_pp": float(cells[5]),
                    "t_tg": float(cells[6]), "speed_tg": float(cells[7]),
                    "t": float(cells[8]), "speed": float(cells[9]),
                }
            except ValueError:
                continue
            rows.append(row)

    chosen = None
    for row in rows:
        try:
            if int(row.get("pl", -1)) == int(slots) and int(row.get("pp", -1)) == int(depth):
                chosen = row
                break
        except Exception:
            continue
    if chosen is None and rows:
        chosen = rows[-1]
    if chosen is None:
        return None

    out = dict(chosen)
    pl = num(chosen.get("pl")) or int(slots) or 1
    speed_tg = num(chosen.get("speed_tg"))
    if speed_tg is not None and pl:
        out["per_slot_tg"] = speed_tg / float(pl)
    else:
        out["per_slot_tg"] = None
    out["total_tg"] = speed_tg
    out["total_speed"] = num(chosen.get("speed"))
    return out


# =============================================================================
# CLI
# =============================================================================


def env_default(name, fallback=None):
    value = os.environ.get(name)
    return value if value not in (None, "") else fallback


def env_float(name, fallback):
    try:
        return float(env_default(name, fallback))
    except (TypeError, ValueError):
        return float(fallback)


def env_int(name, fallback):
    try:
        return int(float(env_default(name, fallback)))
    except (TypeError, ValueError):
        return int(fallback)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Phase 4 Colab L4 per-model benchmark suite.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model-id", default=env_default("MODEL_ID"),
                        help="B1|B2|B3|D1|D2|D3")
    parser.add_argument("--gguf", default=env_default("GGUF",
                                                      env_default("MODEL_PATH", "")),
                        help="path to the GGUF")
    parser.add_argument("--build-dir", default=env_default("BUILD_DIR",
                                                           "/content/build"))
    parser.add_argument("--out-dir", default=env_default("OUT_DIR"))
    parser.add_argument("--max-minutes", type=float,
                        default=env_float("SUITE_MAX_MINUTES", 200.0),
                        help="wall-clock budget for this invocation")
    parser.add_argument("--deadline-epoch", type=float,
                        default=(env_float("SUITE_DEADLINE_EPOCH", 0.0)
                                 if env_default("SUITE_DEADLINE_EPOCH") else None),
                        help="absolute Unix deadline (overrides --max-minutes)")
    parser.add_argument("--bench-repeats", type=int,
                        default=env_int("SUITE_BENCH_REPEATS", 1))
    parser.add_argument("--cmd-timeout-s", type=float,
                        default=env_float("SUITE_CMD_TIMEOUT_S", 0.0),
                        help="per-command timeout; 0 means no timeout")
    parser.add_argument("--max-depth", type=int, default=None,
                        help="debug helper: skip bench depths above this")
    parser.add_argument("--steps", default=env_default("SUITE_STEPS", ""),
                        help="debug helper: comma list of steps to run "
                             "(smoke,rollback,curves,bench,ladder,multislot); "
                             "empty = all")
    parser.add_argument("--seed", type=int,
                        default=env_int("SUITE_SEED", 1234))
    parser.add_argument("--eval-bin", default=env_default("EVAL_BIN"))
    parser.add_argument("--bench-bin", default=env_default("BENCH_BIN"))
    parser.add_argument("--completion-bin",
                        default=env_default("COMPLETION_BIN"))
    parser.add_argument("--batched-bin", default=env_default("BATCHED_BIN"))
    parser.add_argument("--engine-commit", default=env_default("ENGINE_COMMIT"),
                        help="the engine commit every DKV_STATUS line must name "
                             "(the pin's fork_commit); a row from any other "
                             "build is ERROR (dkv_check=commit_mismatch)")
    parser.add_argument("--allow-unverified-g8", action="store_true",
                        help="continue past G8 when it is unmeasurable (the "
                             "eval tool prints no stale-ID count); G8 stays "
                             "'unmeasurable' and the waiver is recorded")
    parser.add_argument("--fresh", action="store_true",
                        help="archive any previous run state and start over")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and exit without running anything")
    args = parser.parse_args(argv)

    if not args.model_id:
        parser.error("--model-id is required (B1, B2, B3, D1, D2, D3)")
    args.model_id = args.model_id.strip().upper()
    if args.model_id not in MODEL_CONFIGS:
        parser.error("unknown --model-id %r (choose from %s)" %
                     (args.model_id, ", ".join(MODEL_CONFIGS)))
    if not args.out_dir:
        args.out_dir = "/content/phase4-out/%s" % args.model_id
    if not args.dry_run and not args.gguf:
        parser.error("--gguf is required (or set GGUF)")
    if args.engine_commit and not re.fullmatch(r"[0-9a-f]{40}", args.engine_commit):
        parser.error("--engine-commit (or ENGINE_COMMIT) must be the full 40-hex "
                     "lowercase commit, got %r" % args.engine_commit)
    return args


def install_signal_handlers(suite):
    def handler(signum, frame):
        suite.request_shutdown("signal %s" % signum)

    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, handler)
        except Exception:
            pass


def main(argv=None):
    args = parse_args(argv)
    suite = Suite(args)
    install_signal_handlers(suite)
    rc = 0
    try:
        rc = suite.run()
    except GateFailure as exc:
        suite.log("FAIL-CLOSED: %s" % exc.reason, "ERROR")
        try:
            suite.flush()
        except Exception:
            pass
        rc = 3
    except CutInterrupt as exc:
        if suite.state is not None:
            suite.state["cut"] = True
            suite.state["cut_reason"] = exc.reason
        try:
            suite.flush()
        except Exception:
            pass
        rc = 75
    except KeyboardInterrupt:
        if suite.state is not None:
            suite.state["cut"] = True
            suite.state["cut_reason"] = "keyboard interrupt"
        try:
            suite.flush()
        except Exception:
            pass
        rc = 75
    except Exception as exc:
        suite.log(traceback.format_exc(), "ERROR")
        if suite.state is not None:
            suite.state["error"] = "%s: %s" % (type(exc).__name__, exc)
            try:
                suite.flush()
            except Exception:
                pass
        rc = 1

    # Always leave a summary behind, even on an early error.
    try:
        if suite.state is not None and rc != 0:
            suite.write_summary()
    except Exception:
        pass
    return rc


if __name__ == "__main__":
    sys.exit(main())
