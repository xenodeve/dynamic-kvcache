"""Paper-grade runner (#182, PROTOCOL.md §1-§7): corpus sets, RULER port, runner refusals/resume, analysis.

No GPU, no download, no model: the engine is a small Python script (``FAKE_ENGINE``) that speaks
``dkv-paper-eval``'s CLI and row format, so the runner's real subprocess, ref-file and resume paths run.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest

from phase4.paper import analyze, common, corpus, ruler, run

# the engine pin (third_party/llama.cpp-dkv/pin.json): the fake engine stamps its short id unless told otherwise
PIN = json.loads((Path(__file__).resolve().parents[2] / "third_party" / "llama.cpp-dkv" / "pin.json")
                 .read_text(encoding="utf-8"))["fork_commit"]
PIN_SHORT = PIN[:9]
# the DKV_DIAG line an SFA16 context prints at the default budget (dkv-policy.h format_diag_line; #188 sel proof)
# #227 D6: with no selection variable set the engine runs the refine-count controller at its default setting, one
# shared ring of every eligible unit, and the DKV_DIAG line says sel_mode=count and ctrl=<the setting>
CTRL_DEFAULT = "0.92,1.79,0.5717,0.9"   # an independent copy of run.CTRL_DEFAULT and the fake engine's (test oracle)
DEFAULT_DIAG = ("\nDKV_DIAG active=1 umax_fix=1 sel_units=1056 sel_mode=count ring_units=1056 prefill=refined "
                "counters=1 ecc=0 ring_shared=1 ctrl=%s commit=%s" % (CTRL_DEFAULT, PIN_SHORT))

# ---------------------------------------------------------------------------
# fake engine
# ---------------------------------------------------------------------------

FAKE_ENGINE = r'''
import json, os, sys
a = sys.argv[1:]
def opt(name, default=None):
    return a[a.index(name) + 1] if name in a else default
mode_cfg = json.loads(os.environ.get("FAKE_ENGINE_MODE", "{}"))
arm = opt("--arm")
sfa = os.environ.get("LLAMA_DKV_SFA16") == "1"
active = 1 if (sfa and not mode_cfg.get("sfa16_inactive")) or (not sfa and mode_cfg.get("baseline_active")) else 0
commit = mode_cfg.get("commit", "@PIN_SHORT@")
status = "DKV_STATUS active=%d reason=%s hist_cap=0 n_ubatch=512 tail=256 commit=%s" % (
    active, "ok" if active else "disabled", commit)
# llama.cpp-dkv diag/188-float-matmul: the knob's DKV_STATUS field (an engine without the knob prints nothing)
# dkv-adapter.cu:574-580: an active context prints hist_cap = min(its history rows (the context rounded up to 128),
# LLAMA_DKV_HIST_CAP or the default 32768); "fake_hist_cap" forces a printed value (an engine that ignored the knob)
if active:
    ctx = int(opt("-c") or max(int(x) for x in (opt("--lengths") or "0").split(",")))
    cap = int(os.environ.get("LLAMA_DKV_HIST_CAP") or 32768)
    shown = mode_cfg.get("fake_hist_cap", min(-(-ctx // 128) * 128, cap))
    status = status.replace(" hist_cap=0 ", " hist_cap=%d " % shown)
if os.environ.get("LLAMA_DKV_DIAG_FLOAT_MATMUL") == "1" and not mode_cfg.get("ignore_float_matmul"):
    status = status.replace(" commit=", " float_matmul=1 commit=")
# llama.cpp-dkv diag/188-ref-provenance (e77e1b1cd): fa_vec=1 when LLAMA_DKV_DIAG_FA_VEC=1, rows carry prefill_one,
# per-kernel FA dispatch counts and the cuBLAS compute type; the reference header stamps prefill_one=1 and
# cublas_compute=; the KV cache warns when LLAMA_ATTN_ROT_DISABLE turns the rotation off
fa_vec = os.environ.get("LLAMA_DKV_DIAG_FA_VEC") == "1" and not mode_cfg.get("ignore_fa_vec")
if fa_vec:
    status = status.replace(" commit=", " fa_vec=1 commit=")
prefill_one = "--prefill-one" in a and not mode_cfg.get("ignore_prefill_one")
cublas = os.environ.get("GGML_CUDA_CUBLAS_COMPUTE_TYPE", "").lower()
if os.environ.get("LLAMA_ATTN_ROT_DISABLE", "0") not in ("", "0") and not mode_cfg.get("ignore_rot"):
    sys.stderr.write("0.00.000.001 W llama_kv_cache: attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)\n")
mma = 0 if (fa_vec or prefill_one) else 8
if mode_cfg.get("mma_arm") == arm:
    mma = 1
fa_prefill = {"mma_f16": mma, "vec": 0 if mma == 8 else 8, "tile": 0, "other": 0}
# dkv-policy.h format_diag_line: one DKV_DIAG line per DKV context when LLAMA_DKV_DIAG=1 or a diag knob is set
diag_on = os.environ.get("LLAMA_DKV_DIAG") == "1" or any(k.startswith("LLAMA_DKV_DIAG_") for k in os.environ)
if sfa and active and diag_on and not mode_cfg.get("no_diag"):
    sel = "" if mode_cfg.get("ignore_sel") else os.environ.get("LLAMA_DKV_DIAG_SEL_UNITS", "")
    rule = "" if mode_cfg.get("ignore_sel") else os.environ.get("LLAMA_DKV_SEL_RULE", "")
    # #227 D6: the controller is the default when no selection variable is present; "off" is the old fixed K
    ctrl = "" if mode_cfg.get("ignore_sel") else os.environ.get("LLAMA_DKV_SEL_CTRL")
    if ctrl is None:
        ctrl = "" if sel or rule else "0.92,1.79,0.5717,0.9"
    elif ctrl == "off":
        ctrl = ""
    mode, units = ("all", 1056) if sel == "all" else ("count", int(sel)) if sel else ("count", 1476) if rule \
        else ("count", 1056) if ctrl else ("default", 128)
    diag = ("DKV_DIAG active=1 umax_fix=1 sel_units=%d sel_mode=%s ring_units=1056 prefill=refined counters=1 ecc=0 "
            "%s%scommit=%s" % (units, mode, "rule=%s " % rule if rule and not sel else "",
                               "ctrl=%s " % ctrl if ctrl else "", commit))
    sys.stderr.write(diag + "\n")   # the adapter's log line; main.cpp echoes it on stdout too
    print(diag)
if mode_cfg.get("no_status"):
    status = ""
else:
    sys.stderr.write(status + "\n")
print("PAPER_EVAL arm=%s mode=%s %s" % (arm, opt("--mode"), status))
with open(os.environ["FAKE_CALLS"], "a") as f:
    f.write(json.dumps({"arm": arm, "mode": opt("--mode"), "ref_write": opt("--ref-write"),
                        "ref_read": opt("--ref-read"), "window": opt("--context-window"),
                        "ref_exists": bool(opt("--ref-read")) and os.path.exists(opt("--ref-read")),
                        "ref_ctk": opt("--ref-ctk"), "ref_ctv": opt("--ref-ctv"),
                        "sfa16": sfa, "ctk": opt("-ctk"), "c": opt("-c"), "expect": opt("--expect-dkv"),
                        "require": os.environ.get("LLAMA_DKV_REQUIRE")}) + "\n")
if mode_cfg.get("crash_arm") == arm:
    sys.exit(1)
# the engine's own checks (llama.cpp-dkv#1): LLAMA_DKV_REQUIRE=1 fails a declined context, --expect-dkv a mismatch
if not mode_cfg.get("ignore_expect"):
    if sfa and not active and os.environ.get("LLAMA_DKV_REQUIRE") == "1":
        sys.stderr.write("LLAMA_DKV_REQUIRE=1: DKV was requested but this context declined it\n")
        sys.exit(1)
    if opt("--expect-dkv") is not None and int(opt("--expect-dkv")) != active:
        sys.stderr.write("--expect-dkv %s but this context is %s\n" % (opt("--expect-dkv"), status))
        sys.exit(1)
fallbacks = 1 if mode_cfg.get("fallback_arm") == arm else 0
KL = {"dense": None, "dense_aa": 0.0, "q8_0": 0.010, "q4_0": 0.050, "sfa16": 0.011, "sfa16_rep": 0.011, "window": 0.2}
out = open(opt("--out"), "w")
if opt("--mode") == "kl":
    idx = json.load(open(opt("--index")))
    assert len(idx) == 1, "runner must pass a one-entry index"
    if opt("--ref-read"):
        assert os.path.exists(opt("--ref-read")), "ref missing"
        # what dkv-paper-eval prints for --ref-read (tools/dkv-paper-eval/main.cpp): the WRITER's status line
        ref_line, ref_kv = open(opt("--ref-read")).read().split("\n")
        ref_commit = ref_line.rsplit("commit=", 1)[-1] if "commit=" in ref_line else ""
        print("REF_STATUS %s" % ref_line)
        print("REF_COMMIT writer=%s reader=%s" % (ref_commit, commit))
        print("REF_MODEL fake-model-id")
        print("REF_KV ctk=f16 ctv=f16 n_ubatch=512")
        sys.stderr.write("dkv-paper-eval: reference written by: %s\n" % ref_line)
        want = "%s %s" % (opt("--ref-ctk", "f16"), opt("--ref-ctv", "f16"))   # paper-eval-lib.h ref_compat
        if "active=0" in ref_line and ref_kv != want:
            sys.stderr.write("--ref-read refused: written with %s, the reference this run expects is %s\n"
                             % (ref_kv, want))
            sys.exit(1)
    for L in [int(x) for x in opt("--lengths").split(",")]:
        row = {"arm": arm, "dkv_active": active, "dkv_status": status, "doc": idx[0]["id"], "L": L, "S": 4,
               "argv": " ".join(sys.argv), "dense_fallbacks": fallbacks}
        if idx[0]["length"] < L:   # main.cpp: a SKIP row carries none of the scored run's fields
            row.update(status="SKIP", reason="document shorter than L")
        else:
            if not mode_cfg.get("old_engine"):
                row.update(prefill_one=prefill_one, fa_prefill=fa_prefill, cublas_compute=cublas,
                           fa_decode={"mma_f16": 0, "vec": 4, "tile": 0, "other": 0})
            if opt("--ref-write"):
                ref_status = status.replace("active=0", "active=1") if mode_cfg.get("ref_active") else status
                if prefill_one and not mode_cfg.get("old_engine"):
                    ref_status = ref_status.replace(" commit=", " prefill_one=1 commit=")
                if cublas and not mode_cfg.get("old_engine"):
                    ref_status = ref_status.replace(" commit=", " cublas_compute=%s commit=" % cublas)
                if mode_cfg.get("ref_commit"):   # a reference file left by another build
                    ref_status = ref_status.replace("commit=" + commit, "commit=" + mode_cfg["ref_commit"])
                open(opt("--ref-write"), "w").write(ref_status + "\n%s %s" % (opt("-ctk"), opt("-ctv")))
            base = 2.0 + (hash(idx[0]["id"]) % 7) / 100.0
            row.update(status="OK", nonfinite=0, nll_mean=base)
            if opt("--ref-read"):
                if not mode_cfg.get("ref_status_missing"):
                    row["ref_dkv_status"] = open(opt("--ref-read")).read().split("\n")[0]
                k = KL.get(arm, 0.0)
                if mode_cfg.get("nan_arm") == arm:
                    k = float("nan")
                row.update(kl_mean=k, kl_p50=k / 2, kl_p90=k * 2, kl_p99=k * 4, kl_max=k * 8,
                           top1_agree=1.0 - k, ref_nll_mean=base - k / 2, nll_mean=base + k / 2)
            if opt("--per-token"):
                S = 4 - (1 if mode_cfg.get("per_token_short") else 0)
                with open(opt("--per-token"), "a") as pt:
                    for i in range(S):
                        if opt("--ref-read"):
                            pt.write("0 %d %d %d 7 %.9g %.9g %d\n" % (L, i, L - 4 + i, base, k * (0.5 + i / 3.0),
                                                                     1 if i else 0))
                        else:
                            pt.write("0 %d %d %d 7 %.9g\n" % (L, i, L - 4 + i, base))
        out.write(json.dumps(row) + "\n")
    if fallbacks:
        out.close()
        sys.exit(1)   # dkv-paper-eval exits 1 after writing its rows when it counted a dense fallback
else:
    for line in open(opt("--prompts")):
        p = json.loads(line)
        n = len(p["tokens"]) + mode_cfg.get("n_prompt_shift", 0)
        out.write(json.dumps({"arm": arm, "dkv_active": active, "dkv_status": status, "id": p["id"],
                              "dense_fallbacks": fallbacks,
                              "n_prompt": n, "max_new": p["max_new"], "status": "OK",
                              "output": mode_cfg.get("answer", " 1234567."), "n_gen": 3, "stop": "eog",
                              "argv": " ".join(sys.argv)}) + "\n")
out.close()
'''


def make_engine(tmp_path, mode=None, monkeypatch=None):
    eng = tmp_path / "fake_engine.py"
    eng.write_text(FAKE_ENGINE.replace("@PIN_SHORT@", PIN_SHORT), encoding="utf-8")
    calls = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_CALLS", str(calls))
    monkeypatch.setenv("FAKE_ENGINE_MODE", json.dumps(mode or {}))
    monkeypatch.setenv("LLAMA_DKV_SFA16", "1")   # an inherited switch the runner must strip for baselines
    return [sys.executable, str(eng)], calls


def calls_of(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()] if Path(path).exists() else []


def make_docs(tmp_path, lengths=(40, 40, 10), sets=(["pilot"], ["main"], ["main"])):
    entries = [({"id": "b%d" % i, "sets": s, "title": "t", "url": "u"}, list(range(1, n + 1)))
               for i, (n, s) in enumerate(zip(lengths, sets, strict=True))]
    corpus.write_tokens(tmp_path / "tok", entries)
    return tmp_path / "tok" / "pg19.bin", tmp_path / "tok" / "pg19.json"


ARMS = [{"name": "dense", "ctk": "f16", "ctv": "f16"},
        {"name": "dense_aa", "ctk": "f16", "ctv": "f16"},
        {"name": "q8_0", "ctk": "q8_0", "ctv": "q8_0", "env": {"LLAMA_ATTN_ROT_DISABLE": "1"}},   # the plain bar
        {"name": "q4_0", "ctk": "q4_0", "ctv": "q4_0", "env": {"LLAMA_ATTN_ROT_DISABLE": "1"}},
        {"name": "sfa16", "sfa16": True},
        {"name": "window", "window": "tail"}]


FAKE_GGUF = b"GGUF-fake"


def write_corpus_manifest(tmp_path, tag="tok", gguf_bytes=FAKE_GGUF):
    """What ``corpus.prepare`` writes next to the per-tag dirs: the GGUF it tokenized for and every file's sha."""
    files = {"%s/%s" % (tag, n): common.sha256_file(tmp_path / tag / n) for n in ("pg19.bin", "pg19.json")}
    common.atomic_write_json(tmp_path / "manifest.json", {
        "schema": "dkv-paper-pg19/2", "files": files,
        "tokenization": {"tokenizers": {tag: {"gguf_sha256": hashlib.sha256(gguf_bytes).hexdigest()}}}})


def write_ruler_manifest(d, pilot=False, gguf_bytes=FAKE_GGUF):
    """What ``ruler generate`` writes next to the prompts files."""
    files = {f.name: common.sha256_file(f) for f in sorted(Path(d).glob("*.jsonl"))}
    common.atomic_write_json(Path(d) / "manifest.json", {"schema": "dkv-paper-ruler/1", "pilot": pilot,
                                                         "gguf_sha256": hashlib.sha256(gguf_bytes).hexdigest(),
                                                         "files": files})


LOCK_STUB = """
import json, os, sys
with open(os.environ["FAKE_LOCK_LOG"], "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
"""


def make_lock(tmp_path):
    """A stand-in for research.md §6's engine_lock.py: logs every acquire/release, always grants."""
    stub = tmp_path / "lock_stub.py"
    stub.write_text(LOCK_STUB, encoding="utf-8")
    os.environ["FAKE_LOCK_LOG"] = str(tmp_path / "lock.log")
    return {"python": sys.executable, "script": str(stub), "gpu": 1, "owner": "dkv-paper-test"}


def run_main(argv):
    """``run.main`` with the plan's pre-registration config on every final run (required there, finding 6)."""
    plan = argv[argv.index("--plan") + 1]
    if "--pilot" not in argv and "--prereg-config" not in argv:
        argv = argv + ["--prereg-config", str(Path(plan).parent / "prereg.json")]
    return run.main(argv)


def make_plan(tmp_path, engine, arms=ARMS, lengths=(20, 30), ruler_dir=None):
    (tmp_path / "prereg.json").write_text(json.dumps({"seed": 182, "margin_nats": 0.002}), encoding="utf-8")
    bin_, idx = make_docs(tmp_path)
    write_corpus_manifest(tmp_path)
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(FAKE_GGUF)
    plan = {"model": "m", "gguf": str(gguf), "engine": engine, "out_dir": str(tmp_path / "out"),
            "cuda_visible_devices": "1",
            "kl": {"docs": str(bin_), "index": str(idx), "lengths": list(lengths), "score": 4},
            "arms": arms, "engine_lock": make_lock(tmp_path)}
    if ruler_dir:
        write_ruler_manifest(ruler_dir)
        plan["ruler"] = {"prompts_dir": str(ruler_dir), "pilot_prompts_dir": str(ruler_dir),
                         "arms": ["dense", "q8_0", "sfa16"]}
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(plan), encoding="utf-8")
    return p


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch):
    monkeypatch.setattr(run, "gpu_query", lambda: [{"index": 0, "name": "GPU0", "driver": "1", "used_mib": 900},
                                                   {"index": 1, "name": "RTX 5060 Ti", "driver": "1", "used_mib": 300}])


# ---------------------------------------------------------------------------
# corpus
# ---------------------------------------------------------------------------

def split_counts():
    """40 books; m2's tokenizer is denser, so some books reach 128K (long_min) only in m2."""
    ids = ["pg19-%d" % i for i in range(40)]
    m1 = {b: (300 if i < 12 else 150 if i < 34 else 50) for i, b in enumerate(ids)}
    m2 = {b: (300 if i < 15 else 150 if i < 34 else 50) for i, b in enumerate(ids)}
    return ids, {"m1": m1, "m2": m2}


def test_split_pilot_never_reaches_128k_and_never_overlaps_final():
    ids, counts = split_counts()
    s = corpus.select(ids, counts, 182, n_pilot=3, n_main=20, main_min=100, long_min=250)
    assert s == corpus.select(list(reversed(ids)), counts, 182, n_pilot=3, n_main=20, main_min=100, long_min=250)
    assert len(s["pilot"]) == 3 and len(s["main"]) == 20
    for b in s["pilot"]:                                   # pilot: 64K-eligible everywhere, 128K-eligible nowhere
        assert all(c[b] >= 100 and c[b] < 250 for c in counts.values())
    assert not set(s["pilot"]) & set(s["main"])
    for tag, c in counts.items():                          # 128K: every eligible book of that tokenizer, none pilot
        assert s["long"][tag] == [b for b in s["order"] if c[b] >= 250]
        assert not set(s["long"][tag]) & set(s["pilot"])
    assert len(s["long"]["m1"]) == 12 and len(s["long"]["m2"]) == 15
    assert s["eligibility"]["m2"]["long"] == sorted(b for b in ids if counts["m2"][b] >= 250)
    assert all(counts["m1"][b] >= 100 and counts["m2"][b] >= 100 for b in s["main"])


def test_select_refuses_rather_than_relaxing_min_tokens():
    ids, counts = split_counts()
    with pytest.raises(ValueError, match="too few books"):
        corpus.select(ids, counts, 1, n_pilot=3, n_main=40, main_min=100, long_min=250)
    with pytest.raises(ValueError, match="too few books"):   # no book below 128K left for the pilot
        corpus.select(ids, {"m": {b: 300 for b in ids}}, 1, n_pilot=3, n_main=20, main_min=100, long_min=250)


def test_prepare_writes_tool_index_sets_and_manifest_hashes(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    texts = ["word " * (50 + 10 * i) for i in range(12)]
    t = pa.table({"short_book_title": ["t%d" % i for i in range(12)], "publication_date": [1900] * 12,
                  "url": ["http://www.gutenberg.org/ebooks/%d" % (100 + i) for i in range(12)], "text": texts})
    pq.write_table(t, tmp_path / "pg.parquet")

    def tok(text, add_bos=True, parse_special=True):
        assert parse_special is False and add_bos is True
        return [1] + [7] * len(text.split())

    m = corpus.prepare(tmp_path / "pg.parquet", "sha", {"m": tok}, tmp_path / "o", seed=5, n_pilot=2, n_main=3,
                       main_min=60, long_min=140)
    sets = m["sets"]
    assert not set(sets["pilot"]) & (set(sets["main"]) | set(sets["long"]["m"]))
    assert len(sets["long"]["m"]) == 3 and m["n"]["m"] == {"pilot": 2, "main": 3, "long": 3}
    idx = json.loads((tmp_path / "o" / "m" / "pg19.json").read_text())
    arr = np.fromfile(tmp_path / "o" / "m" / "pg19.bin", dtype="<i4")
    by = {e["id"]: e for e in idx}
    assert set(by) == set(sets["pilot"]) | set(sets["main"]) | set(sets["long"]["m"])
    for b in sets["long"]["m"]:
        assert "long" in by[b]["sets"]
    assert sum(e["length"] for e in idx) == arr.size and idx[1]["offset"] == idx[0]["length"]
    assert arr[idx[1]["offset"]] == 1                                    # BOS kept at each document start
    assert "paired bootstrap" in m["selection"]["long_note"]
    for rel, sha in m["files"].items():
        assert common.sha256_file(tmp_path / "o" / rel) == sha


def test_parse_ids_reads_llama_tokenize_output():
    assert common.parse_ids("load...\n[1, 2, 3]\n") == [1, 2, 3]
    assert common.parse_ids("[]\n") == []
    with pytest.raises(ValueError):
        common.parse_ids("no ids")


def test_llama_tokenize_argv_is_file_based_and_verbatim(tmp_path):
    exe = tmp_path / "llama-tokenize.exe"
    exe.write_bytes(b"")
    a = common.LlamaTokenize(exe, "m.gguf").argv("x.txt", add_bos=True, parse_special=False)
    assert "-f" in a and "--ids" in a and "--no-escape" in a and "--no-parse-special" in a and "--no-bos" not in a
    with pytest.raises(FileNotFoundError, match="llama-tokenize"):
        common.LlamaTokenize(tmp_path / "missing.exe", "m.gguf")


# ---------------------------------------------------------------------------
# RULER
# ---------------------------------------------------------------------------

def test_ruler_scorer_matches_ruler_string_match_on_known_cases():
    assert ruler.string_match_all(["The numbers are 123 and 456."], [["123", "456"]]) == 100.0
    assert ruler.string_match_all(["only 123"], [["123", "456"]]) == 50.0
    assert ruler.string_match_all(["ABC"], [["abc"]]) == 100.0                  # case-insensitive
    assert ruler.string_match_part(["Paris, France"], [["London", "Paris"]]) == 100.0
    assert ruler.string_match_part(["x", "Paris"], [["Paris"], ["Paris"]]) == 50.0
    assert ruler.postprocess_pred("  a\x00b\tc ") == "a\nb\nc"
    assert ruler.sample_score("niah_multivalue", " 1, 2 and 9", ["1", "2", "3", "4"]) == 0.5
    assert ruler.sample_score("qa_2", "it is Paris", ["paris", "rome"]) == 1.0
    assert ruler.task_score("vt", ["AAAAA BBBBB"], [["AAAAA", "BBBBB", "CCCCC", "DDDDD"]]) == 50.0


class FakeAssets(ruler.Assets):
    def __init__(self):
        super().__init__(".")
        rng = random.Random(0)
        self._cache.update({
            "nounlist.txt": ["noun%d" % i for i in range(60)],
            "adjectivelist.txt": ["adj%d" % i for i in range(40)],
            "verblist.txt": ["verb%d" % i for i in range(40)],
            "haystack": " ".join("Sentence %d is here. It goes on." % i for i in range(4000)).split(" "),
            "english": ["eng%d" % i for i in range(50000)],
            "hotpot": ruler.read_hotpotqa([{"question": "Q%d?" % q, "answer": "ans%d" % q,
                                            "context": [["T%d_%d" % (q, j), ["text %d" % rng.randint(0, 9)]]
                                                        for j in range(3)]} for q in range(80)]),
        })


def count_words(text):
    return len(text.split()) + 1   # "BOS" + whitespace words: a stand-in tokenizer


@pytest.mark.parametrize("task", ruler.PAPER_TASKS)
def test_ruler_generation_is_seeded_fits_length_and_contains_answer(task):
    assets = FakeAssets()
    L = 1500
    a = ruler.generate(task, L, 2, count_words, assets, seed=42)
    b = ruler.generate(task, L, 2, count_words, FakeAssets(), seed=42)
    c = ruler.generate(task, L, 2, count_words, FakeAssets(), seed=43)
    assert [r["prompt"] for r in a] == [r["prompt"] for r in b]
    assert [r["prompt"] for r in a] != [r["prompt"] for r in c]
    kind = ruler.SYNTHETIC[task][0]
    for r in a:
        assert r["length"] <= L and r["length"] == count_words(r["prompt"]) + r["max_new"]
        assert r["max_new"] == ruler.TASKS[kind]["tokens_to_generate"]
        assert r["prompt"].endswith(r["answer_prefix"]) and r["answer_prefix"].startswith(
            ruler.TASKS[kind]["answer_prefix"][:10])
        if kind in ("niah", "variable_tracking"):
            assert all(x in r["input"] for x in r["outputs"]), task
        if kind == "qa":   # the question's own (gold) documents are always in the context
            assert all("T%d_%d\n" % (r["question_index"], j) in r["input"] for j in range(3))


def test_ruler_niah_single_uses_singular_template_and_multivalue_keeps_plural():
    s = ruler.generate("niah_single_2", 1500, 1, count_words, FakeAssets())[0]
    assert s["input"].startswith("A special magic number is hidden") and len(s["outputs"]) == 1
    m = ruler.generate("niah_multivalue", 1500, 1, count_words, FakeAssets())[0]
    assert m["input"].startswith("Some special magic numbers are hidden") and len(m["outputs"]) == 4
    q = ruler.generate("niah_multiquery", 1500, 1, count_words, FakeAssets())[0]
    assert len(q["outputs"]) == 4 and ", and " in q["answer_prefix"]


def test_ruler_cwe_answer_is_the_most_frequent_words():
    r = ruler.generate("cwe", 3000, 1, count_words, FakeAssets())[0]
    body = r["input"].split("\n")[-2]
    words = [w for w in body.split() if not w.endswith(".")]
    top = {w for w, _ in __import__("collections").Counter(words).most_common(10)}
    assert top == set(r["outputs"])


def test_ruler_essay_overflow_is_refused_not_padded():
    assets = FakeAssets()
    assets._cache["haystack"] = assets._cache["haystack"][:300]
    with pytest.raises(ruler.EssayExhausted):
        ruler.generate("niah_single_2", 3000, 1, count_words, assets)


def test_ruler_pilot_and_final_draw_disjoint_samples():
    assert ruler.seeds_for(False, 42, 30) == (42, 0)
    seed, pre = ruler.seeds_for(True, 42, 30)
    assert seed != 42 and pre == 30
    final = ruler.generate("qa_2", 1500, 3, count_words, FakeAssets(), seed=42)
    pilot = ruler.generate("qa_2", 1500, 3, count_words, FakeAssets(), seed=seed, pre_samples=pre)
    assert {r["question_index"] for r in final}.isdisjoint({r["question_index"] for r in pilot})


def test_sentence_split():
    assert ruler.split_sentences("One. Two! three? Four.") == ["One.", "Two! three?", "Four."]


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

def rows_of(tmp_path, phase="final"):
    return common.read_jsonl(tmp_path / "out" / phase / "rows.jsonl")


def test_runner_interleaves_arms_per_document_with_one_ref_per_doc_and_length(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    assert run_main(["--plan", str(make_plan(tmp_path, engine))]) == 0
    c = calls_of(calls)
    # held-out docs b1 (40 tokens) and b2 (10 tokens); L = 20, 30; 6 arms per (doc, L)
    first = c[:6]
    assert [x["arm"] for x in first] == ["dense", "dense_aa", "q8_0", "q4_0", "sfa16", "window"]
    assert first[0]["ref_write"] and not first[0]["ref_read"]
    assert all(x["ref_read"] == first[0]["ref_write"] and x["ref_exists"] for x in first[1:])
    refs = {x["ref_write"] for x in c if x["ref_write"]}
    assert len(refs) == 4 and len({r for r in refs if "-b1-" in r}) == 2    # one ref per (doc, L)
    assert len(c) == 6 * 2 + 2                                              # b2 SKIPs at the reference only
    assert not list((tmp_path / "out").rglob("*.ref"))                      # deleted after the arms
    assert [x["sfa16"] for x in first] == [False, False, False, False, True, False]   # inherited switch stripped
    assert first[5]["window"] == "256"                                      # W = SFA16's exact tail
    rows = rows_of(tmp_path)
    ok = [r for r in rows if r["status"] == "OK"]
    assert len(ok) == 12 and {r["doc"] for r in ok} == {"b1"}
    skip = [r for r in rows if r["status"] == "SKIP"]
    assert {r["doc"] for r in skip} == {"b2"}                                # too short: SKIP, not run per arm
    r = next(x for x in ok if x["arm"] == "sfa16")
    for k in ("fork_commit", "binary_sha256", "gguf_sha256", "gpu", "gpu_used_mib", "argv", "env", "dkv_status",
              "wall_s", "sets", "phase"):
        assert k in r, k
    assert r["fork_commit"] == PIN_SHORT and r["sfa16_confirmed"] is True
    assert r["gpu"]["name"] == "RTX 5060 Ti" and r["gpu_used_mib"] == {"0": 900, "1": 300}
    assert r["env"]["LLAMA_DKV_SFA16"] == "1" and r["gguf_sha256"] == common.sha256_file(tmp_path / "m.gguf")
    assert "LLAMA_DKV_SFA16" not in next(x for x in ok if x["arm"] == "q8_0")["env"]


# A KL row the runner's own check rejects is ERROR (task B, #182) and stops the run; RULER keeps REFUSED (exit 3).
def test_runner_rejects_unconfirmed_sfa16_and_stops(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, {"sfa16_inactive": True, "ignore_expect": True}, monkeypatch)
    assert run_main(["--plan", str(make_plan(tmp_path, engine))]) == run.EXIT_ERROR
    rows = rows_of(tmp_path)
    bad = [r for r in rows if r["arm"] == "sfa16"]
    assert len(bad) == 1 and bad[0]["status"] == "ERROR" and bad[0]["sfa16_confirmed"] is False
    assert bad[0]["reason"].startswith("sfa16_not_confirmed"), bad
    assert not any(x["arm"] == "sfa16" for x in calls_of(calls)[6:])        # stopped, did not burn every document


def test_runner_rejects_baseline_that_shows_dkv_active(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, {"baseline_active": True, "ignore_expect": True}, monkeypatch)
    assert run_main(["--plan", str(make_plan(tmp_path, engine))]) == run.EXIT_ERROR
    rows = rows_of(tmp_path)
    assert rows[0]["arm"] == "dense" and rows[0]["status"] == "ERROR"
    assert rows[0]["refusal"] == rows[0]["reason"] == "baseline_dkv_active"


def test_runner_ruler_row_that_shows_the_wrong_arm_is_still_refused(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, {"baseline_active": True, "ignore_expect": True}, monkeypatch)
    write_prompts(tmp_path / "prompts")
    plan = make_plan(tmp_path, engine, ruler_dir=tmp_path / "prompts")
    assert run_main(["--plan", str(plan), "--only", "ruler"]) == run.EXIT_REFUSED
    assert rows_of(tmp_path)[0]["status"] == "REFUSED"


def test_runner_rejects_rows_without_dkv_status(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, {"no_status": True}, monkeypatch)
    assert run_main(["--plan", str(make_plan(tmp_path, engine))]) == run.EXIT_ERROR
    row = rows_of(tmp_path)[0]
    assert row["status"] == "ERROR" and row["reason"] == "no_dkv_status"


def test_runner_marks_nonfinite_metrics_as_error(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, {"nan_arm": "q4_0"}, monkeypatch)
    run_main(["--plan", str(make_plan(tmp_path, engine))])
    q4 = [r for r in rows_of(tmp_path) if r["arm"] == "q4_0"]
    assert q4 and all(r["status"] == "ERROR" and r["reason"] == "nonfinite_metric" for r in q4)


def test_runner_resume_skips_done_and_regenerates_a_lost_ref_without_a_second_dense_row(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, {"crash_arm": "q4_0"}, monkeypatch)
    plan = make_plan(tmp_path, engine)
    assert run_main(["--plan", str(plan)]) == run.EXIT_ERROR
    before = rows_of(tmp_path)
    assert [r["arm"] for r in before] == ["dense", "dense_aa", "q8_0", "q4_0"]
    assert before[-1]["status"] == "ERROR"
    assert not list((tmp_path / "out").rglob("*.ref"))
    monkeypatch.setenv("FAKE_ENGINE_MODE", "{}")
    calls.unlink()
    assert run_main(["--plan", str(plan)]) == 0
    c = calls_of(calls)
    assert c[0]["arm"] == "dense" and c[0]["ref_write"]                     # ref regenerated...
    assert [x["arm"] for x in c[1:4]] == ["q4_0", "sfa16", "window"]        # ...only pending arms re-run
    rows = rows_of(tmp_path)
    dense_rows = [r for r in rows if r["arm"] == "dense" and r["doc"] == "b1" and r["L"] == 20]
    assert len(dense_rows) == 1                                             # no second dense measurement row
    regen = common.read_jsonl(tmp_path / "out" / "final" / "ref_regen.jsonl")
    assert len(regen) == 1 and regen[0]["doc"] == "b1"
    calls.unlink()
    assert run_main(["--plan", str(plan)]) == 0 and not calls.exists()       # all done: nothing runs


def test_runner_pilot_uses_only_pilot_documents(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    assert run_main(["--plan", str(make_plan(tmp_path, engine)), "--pilot"]) == 0
    rows = rows_of(tmp_path, "pilot")
    assert rows and {r["doc"] for r in rows} == {"b0"} and all(r["phase"] == "pilot" for r in rows)
    assert not (tmp_path / "out" / "final" / "rows.jsonl").exists()


def write_prompts(d, task="niah_single_2", L=64, n=3):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / ("%s-%d.jsonl" % (task, L)), "w") as f:
        for i in range(n):
            f.write(json.dumps({"id": "%s/%d/%d" % (task, L, i), "task": task, "L": L, "index": i,
                                "tokens": [1] * 20, "n_prompt": 20, "max_new": 8,
                                "outputs": ["1234567"] if i else ["7654321"]}) + "\n")


def test_runner_ruler_scores_with_ruler_scorer_and_checks_prompt_length(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    write_prompts(tmp_path / "ruler")
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + ARMS[2:3] + ARMS[4:5], ruler_dir=tmp_path / "ruler")
    assert run_main(["--plan", str(plan), "--only", "ruler"]) == 0
    rows = [r for r in rows_of(tmp_path) if r.get("kind") == "ruler"]
    assert len(rows) == 9 and {r["arm"] for r in rows} == {"dense", "q8_0", "sfa16"}
    assert sorted(r["score"] for r in rows if r["arm"] == "sfa16") == [0.0, 1.0, 1.0]
    assert all(int(x["c"]) >= 64 for x in calls_of(calls))
    monkeypatch.setenv("FAKE_ENGINE_MODE", json.dumps({"n_prompt_shift": 1}))
    (tmp_path / "out" / "final" / "rows.jsonl").unlink()
    run_main(["--plan", str(plan), "--only", "ruler"])
    assert all(r["status"] == "ERROR" and r["reason"] == "prompt_length_mismatch" for r in rows_of(tmp_path))


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------

def test_bootstrap_is_deterministic_and_seeded():
    x = np.random.RandomState(0).normal(size=25)
    a = analyze.bootstrap_ci(x, seed=7, n_boot=2000)
    assert a == analyze.bootstrap_ci(x, seed=7, n_boot=2000)
    assert a != analyze.bootstrap_ci(x, seed=8, n_boot=2000)
    assert a[0] < x.mean() < a[1]
    assert analyze.bootstrap_ci(np.full(10, 0.25), seed=1, n_boot=500) == (0.25, 0.25)


def test_mcnemar_exact():
    assert analyze.mcnemar_exact(0, 0) == 1.0
    assert math.isclose(analyze.mcnemar_exact(0, 6), 2 * 0.5 ** 6)
    assert math.isclose(analyze.mcnemar_exact(3, 3), 1.0)


def kl_row(arm, doc, L, kl, nll=2.0, ref_nll=2.0, phase="final", commit=PIN_SHORT, top1=None):
    kv = arm if arm in ("q8_0", "q4_0") else None if arm.startswith("sfa16") else "f16"
    r = {"kind": "kl", "model": "m", "arm": arm, "doc": doc, "L": L, "status": "OK", "phase": phase, "pin_commit": PIN,
         "ref_arm": "dense", "ref_ctk": "f16", "ref_ctv": "f16", "ctk": kv, "ctv": kv,
         "nll_mean": nll, "fork_commit": commit, "gguf_sha256": "g",
         "binary_sha256": {"dkv-paper-eval.exe": "b"}, "gpu": {"name": "RTX 5060 Ti"}}
    if kl is not None:   # the dense reference row (--ref-write) has no KL fields
        r.update(ref_fork_commit=commit, kl_mean=kl, kl_p50=kl / 2, kl_p90=kl * 2, kl_p99=kl * 4, ref_nll_mean=ref_nll,
                 top1_agree=1 - kl if top1 is None else top1)
    return r


def synthetic_rows(n_docs=12, window_kl=None):
    rows = []
    for d in range(n_docs):
        doc = "d%d" % d
        q8 = 0.010 + 0.001 * d
        rows += [kl_row("dense", doc, 1024, None, nll=2.0, ref_nll=None),
                 kl_row("dense_aa", doc, 1024, 0.0),
                 kl_row("q8_0", doc, 1024, q8, nll=2.0 + q8),
                 kl_row("q4_0", doc, 1024, q8 + 0.04, nll=2.0 + q8 + 0.04),
                 kl_row("sfa16", doc, 1024, q8 + 0.001, nll=2.0 + q8 + 0.001),
                 kl_row("sfa16_rep", doc, 1024, q8 + 0.001, nll=2.0 + q8 + 0.001),
                 kl_row("window", doc, 1024, (q8 + 0.001) if window_kl is None else window_kl)]
    rows.append(kl_row("sfa16", "pilotdoc", 1024, 9.0, phase="pilot"))   # never in a final claim
    return rows


CFG = {"seed": 182, "n_boot": 2000, "reference_arm": "dense", "aa_arm": "dense_aa", "sfa16_arm": "sfa16",
       "sfa16_repeat_arm": "sfa16_rep", "baselines": ["q8_0", "q4_0"], "window_arm": "window", "margin_nats": 0.002,
       "ruler_reference": "dense", "ruler_arms": ["dense", "q8_0", "q4_0", "sfa16"]}


def test_analysis_known_answer_q1_q2_q3_and_floor():
    res = analyze.analyze(synthetic_rows(), CFG)
    m = res["models"]["m"]["kl"]["1024"]
    d8 = m["q2"]["sfa16-q8_0"]
    assert math.isclose(d8["mean"], 0.001, abs_tol=1e-12) and math.isclose(d8["ci"][1], 0.001, abs_tol=1e-12)
    assert d8["verdict"] == "comparable"                       # CI upper 0.001 <= margin 0.002
    assert m["q2"]["sfa16-q4_0"]["verdict"] == "closer"         # CI upper < 0
    assert m["q1"]["sfa16"]["kl_mean"]["mean"] == pytest.approx(0.0155 + 0.001)
    assert m["q3"]["sfa16"]["dnll"]["mean"] == pytest.approx(0.0155 + 0.001)
    assert m["aa"]["bit_identical"] is True and m["aa"]["floor"] == 0.0
    assert m["sfa16_repeat"]["identical"] is True
    assert m["n_docs"] == 12 and "pilotdoc" not in json.dumps(m)
    assert m["truncation"]["verdict"] == "tail_only"            # window == sfa16: Q1-Q3 only measure the tail


def test_analysis_without_margin_gives_no_comparable_verdict_and_window_separates():
    cfg = dict(CFG, margin_nats=None)
    m = analyze.analyze(synthetic_rows(window_kl=0.5), cfg)["models"]["m"]["kl"]["1024"]
    assert m["q2"]["sfa16-q8_0"]["verdict"] == "no_margin_preregistered"
    assert m["truncation"]["verdict"] == "history_matters"


def test_analysis_refuses_to_pool_builds():
    rows = synthetic_rows()
    rows[3]["fork_commit"] = PIN[:12] + "-archive"   # the pin, but another build of it
    with pytest.raises(analyze.PoolingError):
        analyze.analyze(rows, CFG)


def test_analysis_drops_docs_missing_an_arm_and_reports_them():
    rows = [r for r in synthetic_rows() if not (r["doc"] == "d3" and r["arm"] == "q4_0")]
    m = analyze.analyze(rows, CFG)["models"]["m"]["kl"]["1024"]
    assert m["q2"]["sfa16-q4_0"]["n"] == 11 and m["q2"]["sfa16-q4_0"]["dropped"] == ["d3"]
    assert m["q2"]["sfa16-q8_0"]["n"] == 12


def ruler_row(arm, task, L, idx, score, stop="eog", status="OK"):
    kv = arm if arm in ("q8_0", "q4_0") else None if arm.startswith("sfa16") else "f16"
    return {"kind": "ruler", "model": "m", "arm": arm, "task": task, "L": L, "index": idx, "score": score,
            "ctk": kv, "ctv": kv,
            "status": status, "stop": stop, "phase": "final", "fork_commit": PIN_SHORT, "gguf_sha256": "g", "pin_commit": PIN,
            "binary_sha256": {"dkv-paper-eval.exe": "b"}, "gpu": {"name": "RTX 5060 Ti"}}


def test_analysis_ruler_paired_per_task_and_length():
    rows = []
    for i in range(20):
        rows += [ruler_row("dense", "vt", 8192, i, 1.0), ruler_row("q8_0", "vt", 8192, i, 1.0),
                 ruler_row("q4_0", "vt", 8192, i, 1.0 if i < 10 else 0.0), ruler_row("sfa16", "vt", 8192, i, 1.0)]
    rows.append(ruler_row("sfa16", "vt", 8192, 99, None, status="SKIP"))
    r = analyze.analyze(rows, CFG)["models"]["m"]["ruler"]["8192"]
    assert r["tasks"]["vt"]["arms"]["q4_0"]["mean"] == 0.5
    d = r["tasks"]["vt"]["paired"]["q4_0-dense"]
    assert d["mean"] == -0.5 and d["ci"][1] < 0 and d["mcnemar_p"] < 0.01
    assert r["tasks"]["vt"]["paired"]["sfa16-dense"]["mean"] == 0.0
    assert r["tasks"]["vt"]["skipped"]["sfa16"] == 1 and r["stops"]["sfa16"] == {"eog": 20}
    assert r["mean_over_tasks"]["sfa16"]["mean"] == 1.0


def test_analysis_writes_markdown_and_json(tmp_path):
    rows_path = tmp_path / "rows.jsonl"
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(CFG))
    for r in synthetic_rows():
        common.append_jsonl(rows_path, dict(r, prereg_sha256=common.sha256_file(cfg)))
    assert analyze.main(["--rows", str(rows_path), "--config", str(cfg), "--out", str(tmp_path / "rep")]) == 0
    j = json.loads((tmp_path / "rep.json").read_text())
    md = (tmp_path / "rep.md").read_text(encoding="utf-8")
    assert j["config"]["margin_nats"] == 0.002 and "sfa16-q8_0" in md and "comparable" in md
    again = tmp_path / "rep2"
    analyze.main(["--rows", str(rows_path), "--config", str(cfg), "--out", str(again)])
    assert (tmp_path / "rep2.json").read_text() == (tmp_path / "rep.json").read_text()   # deterministic


def test_analysis_main_writes_strict_json_with_an_infinite_ratio_bar(tmp_path):
    rows_path, cfg = tmp_path / "rows.jsonl", tmp_path / "cfg.json"
    cfg.write_text(json.dumps(dict(CFG, ratio_bar={"baseline": "q8_0", "ratio": 1.5})))
    for r in synthetic_rows():
        if r["arm"] == "q8_0" and r["doc"] in ("d0", "d1", "d2", "d3"):
            r["kl_mean"] = 0.0                  # zero-baseline docs: the CI upper bound is inf
        common.append_jsonl(rows_path, dict(r, prereg_sha256=common.sha256_file(cfg)))
    assert analyze.main(["--rows", str(rows_path), "--config", str(cfg), "--out", str(tmp_path / "rep")]) == 0
    j = json.loads((tmp_path / "rep.json").read_text(),
                   parse_constant=lambda c: pytest.fail("non-strict JSON constant %s in analysis.json" % c))
    assert j["models"]["m"]["kl"]["1024"]["ratio_bar"]["ci"][1] == "inf"


# ---------------------------------------------------------------------------
# review fixes (second commit)
# ---------------------------------------------------------------------------

def test_runner_ruler_stops_on_engine_crash_with_stderr_in_reason(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, {"crash_arm": "q8_0"}, monkeypatch)
    write_prompts(tmp_path / "ruler")
    write_prompts(tmp_path / "ruler", task="vt")
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + ARMS[2:3] + ARMS[4:5], ruler_dir=tmp_path / "ruler")
    assert run_main(["--plan", str(plan), "--only", "ruler"]) == run.EXIT_ERROR
    assert [x["arm"] for x in calls_of(calls)] == ["dense", "q8_0"]          # stopped, no further arm or file
    err = [r for r in rows_of(tmp_path) if r["status"] == "ERROR"]
    assert err and "DKV_STATUS" in err[0]["reason"]                          # the engine's stderr tail


def test_analysis_excludes_provisional_dirty_build_rows():
    rows = synthetic_rows()
    for r in rows:
        if r["doc"] == "d0":
            r.update(provisional=True, provisional_reason="dirty_engine_build")
    res = analyze.analyze(rows, CFG)
    m = res["models"]["m"]["kl"]["1024"]
    assert m["n_docs"] == 11 and res["excluded_provisional"] == 7


def test_analysis_differences_inside_the_aa_floor_are_ties():
    rows = synthetic_rows()
    for r in rows:
        if r["arm"] == "dense_aa":
            r["kl_mean"] = 0.05   # a noisy floor, wider than SFA16 - q4_0 = -0.04
    m = analyze.analyze(rows, dict(CFG, margin_nats=0.06))["models"]["m"]["kl"]["1024"]
    assert m["q2"]["sfa16-q4_0"]["verdict"] == "tie_within_aa_floor"


# ---------------------------------------------------------------------------
# orchestrator follow-ups: 128K set, chat template, per-token percentiles
# ---------------------------------------------------------------------------

def test_runner_uses_the_long_set_above_the_threshold_and_the_main_set_below(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + ARMS[2:3], lengths=(20, 60))
    make_docs(tmp_path, lengths=(40, 40, 10, 80), sets=(["pilot"], ["main"], ["main"], ["long"]))
    write_corpus_manifest(tmp_path)
    p = json.loads(plan.read_text())
    p["kl"]["long_threshold"] = 30
    plan.write_text(json.dumps(p))
    assert run_main(["--plan", str(plan)]) == 0
    seen = {(r["doc"], r["L"]) for r in rows_of(tmp_path)}
    assert seen == {("b1", 20), ("b2", 20), ("b3", 60)}


def test_runner_per_token_dump_lands_in_the_row_and_a_short_dump_is_an_error(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + ARMS[2:3], lengths=(20,))
    p = json.loads(plan.read_text())
    p["kl"]["per_token"] = True
    plan.write_text(json.dumps(p))
    assert run_main(["--plan", str(plan)]) == 0
    q8 = next(r for r in rows_of(tmp_path) if r["arm"] == "q8_0")
    assert q8["tok_kl"] == pytest.approx([0.01 * (0.5 + i / 3.0) for i in range(4)])
    assert q8["tok_top1"] == [0, 1, 1, 1] and len(q8["tok_nll"]) == 4
    (tmp_path / "out" / "final" / "rows.jsonl").unlink()
    monkeypatch.setenv("FAKE_ENGINE_MODE", json.dumps({"per_token_short": True}))
    assert run_main(["--plan", str(plan)]) == run.EXIT_ERROR
    assert rows_of(tmp_path)[0]["reason"].startswith("per_token")


def test_analysis_percentiles_from_per_token_data_and_p95_unavailable_without_it():
    rows = synthetic_rows()
    m = analyze.analyze(rows, CFG)["models"]["m"]["kl"]["1024"]
    assert m["q1"]["sfa16"]["kl_p95"] == "unavailable"
    toks = [0.001 * i for i in range(512)]
    for r in rows:
        if r["arm"] == "sfa16":
            r["tok_kl"] = toks
    m = analyze.analyze(rows, CFG)["models"]["m"]["kl"]["1024"]
    want = sorted(toks)[int(math.floor(0.95 * 511 + 0.5))]   # the engine's nearest-rank rule
    assert m["q1"]["sfa16"]["kl_p95"]["mean"] == pytest.approx(want)
    assert m["q1"]["sfa16"]["kl_p99"]["mean"] == pytest.approx(sorted(toks)[int(math.floor(0.99 * 511 + 0.5))])
    assert analyze.nearest_rank([3.0, 1.0, 2.0], 0.5) == 2.0


QWEN_LIKE = (
    "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}"
    "{%- endif %}")
LLAMA_LIKE = ("{{- bos_token }}{%- for message in messages %}{{- '<|start_header_id|>' + message['role'] + "
              "'<|end_header_id|>\\n\\n' + message['content'] | trim + '<|eot_id|>' }}{%- endfor %}"
              "{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{%- endif %}")


def test_chat_template_renders_user_turn_generation_prompt_and_no_thinking():
    mt = ruler.chat_model_template(QWEN_LIKE, bos_token="", eos_token="<|im_end|>")
    assert mt["prefix"] == "<|im_start|>user\n" and mt["suffix"] == "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert mt["enable_thinking"] is False and len(mt["sha256"]) == 64
    r = ruler.generate("niah_single_2", 1500, 1, count_words, FakeAssets(), model_template=mt)[0]
    assert r["prompt"].startswith("<|im_start|>user\nA special magic number")
    assert "</think>\n\n The special magic number for" in r["prompt"]   # answer prefix after the empty think block


def test_chat_template_strips_bos_text_and_survives_braces():
    mt = ruler.chat_model_template(LLAMA_LIKE + "{{- '{x}' }}", bos_token="<|begin_of_text|>", eos_token="<|eot_id|>")
    assert mt["bos_stripped"] is True and not mt["prefix"].startswith("<|begin_of_text|>")
    r = ruler.generate("vt", 1500, 1, count_words, FakeAssets(), model_template=mt)[0]
    assert r["prompt"].startswith("<|start_header_id|>user") and r["prompt"].endswith("{x}" + r["answer_prefix"])


def test_margin_unset_never_yields_comparable():
    for window in (None, 0.5):
        m = analyze.analyze(synthetic_rows(window_kl=window), dict(CFG, margin_nats=None))["models"]["m"]["kl"]["1024"]
        assert all(v["verdict"] != "comparable" for v in m["q2"].values())


def test_chat_template_and_special_tokens_are_read_from_the_gguf(tmp_path):
    import gguf

    path = tmp_path / "tiny.gguf"
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_chat_template(QWEN_LIKE)
    w.add_token_list(["<s>", "<|im_end|>", "a"])
    w.add_bos_token_id(0)
    w.add_eos_token_id(1)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    meta = ruler.gguf_chat_meta(path)
    assert meta == {"chat_template": QWEN_LIKE, "bos_token": "<s>", "eos_token": "<|im_end|>"}
    mt = ruler.model_template_from_gguf(path)
    assert mt["source"] == "gguf:tokenizer.chat_template" and mt["suffix"].endswith("</think>\n\n")


def test_runner_retries_a_launch_that_never_started_and_records_it(tmp_path, monkeypatch):
    """0xC0000142 (STATUS_DLL_INIT_FAILED): the child never ran, no output. Seen under concurrent load (#182 flake)."""
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    real = run.subprocess.run
    state = {"n": 0}

    def flaky(argv, **kw):
        if argv[:len(engine)] == engine and state["n"] < 2:
            state["n"] += 1
            return run.subprocess.CompletedProcess(argv, 0xC0000142, b"", b"")
        return real(argv, **kw)

    monkeypatch.setattr(run.subprocess, "run", flaky)
    monkeypatch.setattr(run, "LAUNCH_BACKOFF_S", 0.0)
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + ARMS[2:3], lengths=(20,))
    assert run_main(["--plan", str(plan)]) == 0
    rows = rows_of(tmp_path)
    assert rows[0]["arm"] == "dense" and rows[0]["status"] == "OK" and rows[0]["launch_retries"] == 2
    assert rows[1]["launch_retries"] == 0


def test_runner_gives_up_after_bounded_launch_retries(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    real = run.subprocess.run   # only the engine never starts; the lock script still runs

    def never(argv, **kw):
        if argv[:len(engine)] == engine:
            return run.subprocess.CompletedProcess(argv, 0xC0000142, b"", b"")
        return real(argv, **kw)

    monkeypatch.setattr(run.subprocess, "run", never)
    monkeypatch.setattr(run, "LAUNCH_BACKOFF_S", 0.0)
    assert run_main(["--plan", str(make_plan(tmp_path, engine))]) == run.EXIT_ERROR
    r = rows_of(tmp_path)[0]
    assert r["status"] == "ERROR" and "STATUS_DLL_INIT_FAILED" in r["reason"] and r["launch_retries"] == run.LAUNCH_RETRIES


# Engine provenance (xenodeve/llama.cpp-dkv#1): each arm states what it expects (--expect-dkv; LLAMA_DKV_REQUIRE=1 on
# the SFA16 arm), and a KL row is ERROR unless its reference was written by a dense context (ref_dkv_status active=0),
# its own context matches the arm, and it counted no dense fallback.  The runner's REFUSED rule stays the backstop
# for an engine that does not enforce --expect-dkv (the tests above, "ignore_expect").
def test_runner_states_the_expected_arm_on_every_call(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    monkeypatch.setenv("LLAMA_DKV_REQUIRE", "1")   # inherited: the runner must strip it for baselines
    assert run_main(["--plan", str(make_plan(tmp_path, engine))]) == 0
    c = calls_of(calls)
    want = {"dense": "0", "dense_aa": "0", "q8_0": "0", "q4_0": "0", "sfa16": "1", "window": "0"}
    assert {x["arm"]: x["expect"] for x in c} == want
    assert {x["arm"]: x["require"] for x in c} == {a: ("1" if e == "1" else None) for a, e in want.items()}
    rows = rows_of(tmp_path)
    ok = [r for r in rows if r["status"] == "OK" and r["arm"] != "dense"]
    assert ok and all(r["fork_commit"] == PIN_SHORT and r["ref_fork_commit"] == PIN_SHORT for r in ok)


def test_runner_engine_enforced_mismatch_is_an_error_row_with_its_commit(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, {"sfa16_inactive": True}, monkeypatch)
    assert run_main(["--plan", str(make_plan(tmp_path, engine))]) == run.EXIT_ERROR
    bad = [r for r in rows_of(tmp_path) if r["arm"] == "sfa16"]
    assert len(bad) == 1 and bad[0]["status"] == "ERROR" and bad[0]["fork_commit"] == PIN_SHORT, bad


def test_runner_rejects_a_kl_row_with_a_dense_fallback(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, {"fallback_arm": "sfa16"}, monkeypatch)
    assert run_main(["--plan", str(make_plan(tmp_path, engine))]) == run.EXIT_ERROR
    bad = [r for r in rows_of(tmp_path) if r["arm"] == "sfa16"]
    assert len(bad) == 1 and bad[0]["status"] == "ERROR" and bad[0]["reason"].startswith("dense_fallbacks"), bad


@pytest.mark.parametrize("mode,why", [({"ref_active": True}, "ref_dkv_status"),
                                      ({"ref_status_missing": True}, "ref_dkv_status"),
                                      ({"ref_commit": "0123456789"}, "engine pin")])
def test_runner_rejects_a_kl_row_whose_reference_was_not_dense(tmp_path, monkeypatch, mode, why):
    engine, _ = make_engine(tmp_path, mode, monkeypatch)
    assert run_main(["--plan", str(make_plan(tmp_path, engine))]) == run.EXIT_ERROR
    rows = rows_of(tmp_path)
    assert rows[0]["arm"] == "dense" and rows[0]["status"] == "OK"
    assert rows[1]["arm"] == "dense_aa" and rows[1]["status"] == "ERROR" and why in rows[1]["reason"], rows[1]


# ---------------------------------------------------------------------------
# review round 3 (#182)
# ---------------------------------------------------------------------------

# Finding 1: --ref-read prints the dense WRITER's DKV_STATUS (REF_STATUS ..., "reference written by: ..."); the judge
# must read only this context's own status, or every SFA16 KL row is refused as active=0.
def test_runner_judges_only_the_runs_own_status_not_the_reference_writers(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    assert run_main(["--plan", str(make_plan(tmp_path, engine))]) == 0
    s = next(r for r in rows_of(tmp_path) if r["arm"] == "sfa16" and r["status"] == "OK")
    assert s["sfa16_confirmed"] is True
    assert all(d["active"] == 1 for d in s["dkv_status"]), s["dkv_status"]
    assert "REF_STATUS" not in s["dkv_status_text"] and "reference written by" not in s["dkv_status_text"]


# Finding 2: an arm's name is bound to its KV type; an arm named q4_0 with no ctk must not run f16.
@pytest.mark.parametrize("arm", [{"name": "q4_0"}, {"name": "q4_0", "ctk": "q4_0"},
                                 {"name": "q8_0", "ctk": "q8_0", "ctv": "f16"}, {"name": "f16", "ctk": "q8_0"},
                                 {"name": "sfa16_rep"}, {"name": "sfa16", "sfa16": True, "ctk": "q8_0"},
                                 {"name": "q4_0", "sfa16": True}])
def test_runner_refuses_an_arm_whose_name_is_not_its_kv_type(tmp_path, monkeypatch, arm):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + [arm])
    with pytest.raises(ValueError, match="arm"):
        run.Runner(plan)


def test_runner_records_the_kv_types_it_passed_on_every_row(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    assert run_main(["--plan", str(make_plan(tmp_path, engine))]) == 0
    by = {r["arm"]: r for r in rows_of(tmp_path) if r["doc"] == "b1" and r["L"] == 20}
    assert (by["q4_0"]["ctk"], by["q4_0"]["ctv"]) == ("q4_0", "q4_0")
    assert (by["dense"]["ctk"], by["dense"]["ctv"]) == ("f16", "f16")
    assert (by["sfa16"]["ctk"], by["sfa16"]["ctv"]) == (None, None)
    skip = {r["arm"]: r for r in rows_of(tmp_path) if r["status"] == "SKIP"}   # b2 is short: SKIP copies the ref row
    assert (skip["q4_0"]["ctk"], skip["sfa16"]["ctk"]) == ("q4_0", None)


# Finding 3: the corpus and the prompts are bound to the model (GGUF sha), to their files, and (RULER) to the phase.
def _edit_json(path, fn):
    j = json.loads(Path(path).read_text(encoding="utf-8"))
    fn(j)
    Path(path).write_text(json.dumps(j), encoding="utf-8")


@pytest.mark.parametrize("breakit,why", [
    (lambda j: j["tokenization"]["tokenizers"]["tok"].update(gguf_sha256="0" * 64), "gguf"),
    (lambda j: j["tokenization"].update(tokenizers={}), "gguf"),
    (lambda j: j["files"].update({"tok/pg19.bin": "0" * 64}), "pg19.bin"),
    (lambda j: j["files"].update({"tok/pg19.json": "0" * 64}), "pg19.json")])
def test_runner_refuses_a_corpus_not_built_for_this_model_or_these_files(tmp_path, monkeypatch, capsys, breakit, why):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine)
    _edit_json(tmp_path / "manifest.json", breakit)
    assert run_main(["--plan", str(plan)]) == run.EXIT_ERROR
    assert not calls_of(calls) and why in capsys.readouterr().err


@pytest.mark.parametrize("breakit,why,pilot", [
    (lambda j: j.update(gguf_sha256="0" * 64), "gguf", False),
    (lambda j: j.update(pilot=True), "pilot", False),
    (lambda j: None, "pilot", True),
    (lambda j: j["files"].update({"niah_single_2-64.jsonl": "0" * 64}), "niah_single_2-64.jsonl", False),
    (lambda j: j["files"].clear(), "niah_single_2-64.jsonl", False),
    (lambda j: j["files"].update({"vt-64.jsonl": "0" * 64}), "vt-64.jsonl", False)])   # listed, file gone
def test_runner_refuses_ruler_prompts_not_built_for_this_model_phase_or_files(tmp_path, monkeypatch, capsys, breakit,
                                                                               why, pilot):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    write_prompts(tmp_path / "ruler")
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + ARMS[2:3] + ARMS[4:5], ruler_dir=tmp_path / "ruler")
    _edit_json(tmp_path / "ruler" / "manifest.json", breakit)
    assert run_main(["--plan", str(plan), "--only", "ruler"] + (["--pilot"] if pilot else [])) == run.EXIT_ERROR
    assert not calls_of(calls) and why in capsys.readouterr().err


def test_runner_records_corpus_and_prompt_hashes_on_every_row(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    write_prompts(tmp_path / "ruler")
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + ARMS[2:3] + ARMS[4:5], ruler_dir=tmp_path / "ruler")
    assert run_main(["--plan", str(plan)]) == 0
    rows = rows_of(tmp_path)
    kl = [r for r in rows if r["kind"] == "kl"]
    ru = [r for r in rows if r["kind"] == "ruler"]
    assert kl and ru
    for r in kl:   # SKIP rows too
        assert r["corpus_manifest_sha256"] == common.sha256_file(tmp_path / "manifest.json")
        assert r["docs_sha256"] == common.sha256_file(tmp_path / "tok" / "pg19.bin")
        assert r["index_sha256"] == common.sha256_file(tmp_path / "tok" / "pg19.json")
    for r in ru:
        assert r["ruler_manifest_sha256"] == common.sha256_file(tmp_path / "ruler" / "manifest.json")
        assert r["prompts_sha256"] == common.sha256_file(tmp_path / "ruler" / "niah_single_2-64.jsonl")


# Finding 5: with no A/A rows in the final, the floor comes from the pre-registered aa_floor_nats, never a silent 0.
def test_analysis_without_aa_rows_needs_a_preregistered_floor():
    rows = [r for r in synthetic_rows() if r["arm"] != "dense_aa"]
    m = analyze.analyze(rows, CFG)["models"]["m"]["kl"]["1024"]
    assert {v["verdict"] for v in m["q2"].values()} == {"refused_no_aa_floor"}
    assert m["truncation"]["verdict"] == "refused_no_aa_floor"
    m = analyze.analyze(rows, dict(CFG, aa_floor_nats=0.0))["models"]["m"]["kl"]["1024"]
    assert m["q2"]["sfa16-q8_0"]["verdict"] == "comparable" and m["q2"]["sfa16-q4_0"]["verdict"] == "closer"
    assert m["aa_floor"] == {"nats": 0.0, "source": "config:aa_floor_nats"}
    m = analyze.analyze(rows, dict(CFG, aa_floor_nats=0.05))["models"]["m"]["kl"]["1024"]
    assert m["q2"]["sfa16-q4_0"]["verdict"] == "tie_within_aa_floor"


# Finding 6: the margin is bound to pre-registration: final rows carry the config's sha256 and analyze checks it.
def test_runner_final_needs_the_prereg_config_and_records_its_sha(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + ARMS[2:3], lengths=(20,))
    with pytest.raises(SystemExit):
        run.main(["--plan", str(plan)])
    assert not calls_of(calls)
    with pytest.raises(ValueError, match="prereg"):
        run.Runner(plan)
    assert run_main(["--plan", str(plan)]) == 0
    want = common.sha256_file(tmp_path / "prereg.json")
    assert {r["prereg_sha256"] for r in rows_of(tmp_path)} == {want}
    assert run.main(["--plan", str(plan), "--pilot"]) == 0          # the pilot is not a claim: optional there


def _analyze_files(tmp_path, rows):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(CFG))
    rows_path = tmp_path / "rows.jsonl"
    for r in rows:
        common.append_jsonl(rows_path, r)
    return ["--rows", str(rows_path), "--config", str(cfg), "--out", str(tmp_path / "rep")], cfg


@pytest.mark.parametrize("stamp", ["other", "missing", "mixed"])
def test_analysis_refuses_rows_not_run_under_this_prereg_config(tmp_path, capsys, stamp):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(CFG))
    good = common.sha256_file(cfg)
    rows = synthetic_rows()
    for i, r in enumerate(rows):
        if stamp == "other":
            r["prereg_sha256"] = "0" * 64
        elif stamp == "mixed":
            r["prereg_sha256"] = good if i % 2 else "0" * 64
        elif r["phase"] == "final" and i:
            r["prereg_sha256"] = good   # "missing": the first row has none
    argv, _ = _analyze_files(tmp_path, rows)
    assert analyze.main(argv) == analyze.EXIT_PREREG
    assert "prereg" in capsys.readouterr().err and not (tmp_path / "rep.json").exists()


# Finding 7: RULER per-arm scores and means are on the paired intersection (samples OK in every configured arm).
def test_analysis_ruler_per_arm_scores_use_the_paired_intersection():
    rows = []
    for i in range(20):
        rows += [ruler_row("dense", "vt", 8192, i, 1.0), ruler_row("q8_0", "vt", 8192, i, 1.0),
                 ruler_row("sfa16", "vt", 8192, i, 0.0 if i < 5 else 1.0),
                 ruler_row("q4_0", "vt", 8192, i, None if i < 5 else 1.0, status="ERROR" if i < 5 else "OK")]
    rows += [ruler_row("window", "vt", 8192, i, 1.0) for i in range(2)]   # not a RULER arm: must not shrink n
    r = analyze.analyze(rows, CFG)["models"]["m"]["ruler"]["8192"]
    t = r["tasks"]["vt"]
    assert t["arms"]["sfa16"]["mean"] == 1.0 and t["arms"]["sfa16"]["n"] == 15   # not 0.75 over unpaired samples
    assert t["dropped"] == {"dense": 5, "q8_0": 5, "q4_0": 0, "sfa16": 5}
    assert r["mean_over_tasks"]["sfa16"]["mean"] == 1.0
    rows = [x for x in rows if x["arm"] != "q8_0"]   # a configured arm with no row at all is named, not ignored
    t = analyze.analyze(rows, CFG)["models"]["m"]["ruler"]["8192"]["tasks"]["vt"]
    assert t["missing_arms"] == ["q8_0"] and sorted(t["arms"]) == ["dense", "q4_0", "sfa16"]


# Finding 8: the PG19 parquet is pinned by sha256 at the pinned dataset revision; a cached file that differs is refused.
def test_pg19_parquet_is_pinned_by_sha256(tmp_path, monkeypatch):
    assert corpus.PARQUET_SHA256 == "9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc"
    bad = tmp_path / corpus.DATASET_REVISION / Path(corpus.PARQUET).name
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not the PG19 parquet")
    with pytest.raises(RuntimeError, match="expected"):
        corpus.download(tmp_path)
    seen = []
    monkeypatch.setattr(common, "fetch", lambda url, dest, expect=None: seen.append(expect) or "x")
    corpus.download(tmp_path, revision="other-revision")   # another revision has no pin of ours
    assert seen == [None]


# Finding 11: the GPU lock is not optional: a plan without engine_lock {script, gpu} is refused at load.
@pytest.mark.parametrize("lock", [None, {"gpu": 1}, {"script": "x.py"}])
def test_runner_refuses_a_plan_without_the_engine_lock(tmp_path, monkeypatch, lock):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine)
    p = json.loads(plan.read_text())
    p.pop("engine_lock")
    if lock is not None:
        p["engine_lock"] = lock
    plan.write_text(json.dumps(p))
    with pytest.raises(ValueError, match="engine_lock"):
        run_main(["--plan", str(plan)])
    assert not calls_of(calls)


def test_runner_holds_the_engine_lock_around_the_run(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    assert run_main(["--plan", str(make_plan(tmp_path, engine))]) == 0
    log = [json.loads(x) for x in (tmp_path / "lock.log").read_text().splitlines()]
    assert [x[0] for x in log] == ["acquire", "release"]
    assert log[0][log[0].index("--gpu") + 1] == "1"


# B-M1: a length with no dense reference reports KL vs q8_0 (PROTOCOL §5): the runner tells the engine the
# reference's KV type, rows record the reference arm, and the analysis labels the KL "vs <ref arm>".
def test_runner_reads_a_q8_0_reference_and_records_it(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine, arms=[ARMS[2], ARMS[4]], lengths=(20,))
    assert run_main(["--plan", str(plan)]) == 0
    c = calls_of(calls)
    assert [(x["arm"], x["ref_ctk"], x["ref_ctv"]) for x in c if x["ref_read"]] == [("sfa16", "q8_0", "q8_0")]
    s = next(r for r in rows_of(tmp_path) if r["arm"] == "sfa16")
    assert s["status"] == "OK" and (s["ref_arm"], s["ref_ctk"], s["ref_ctv"]) == ("q8_0", "q8_0", "q8_0")


def test_analysis_labels_kl_by_the_reference_arm_it_was_read_against():
    rows = []
    for d in range(6):
        q = dict(ref_arm="q8_0", ref_ctk="q8_0", ref_ctv="q8_0")
        rows += [dict(kl_row("q8_0", "d%d" % d, 131072, None, ref_nll=None), **q),
                 dict(kl_row("q4_0", "d%d" % d, 131072, 0.03), **q), dict(kl_row("sfa16", "d%d" % d, 131072, 0.002), **q)]
    res = analyze.analyze(rows, dict(CFG, aa_floor_nats=0.0))
    k = res["models"]["m"]["kl"]["131072"]
    assert k["kl_vs"] == {"arm": "q8_0", "ctk": "q8_0", "ctv": "q8_0"} and k["n_docs"] == 6
    assert "q8_0" not in k["q1"] and k["q2"]["sfa16-q8_0"]["verdict"] == "baseline_is_the_reference"
    assert k["q2"]["sfa16-q4_0"]["verdict"] == "closer"
    assert "KL vs q8_0" in analyze.markdown(res)
    bad = rows + [kl_row("sfa16", "d9", 131072, 0.002)]   # a row read against another reference at the same L
    with pytest.raises(ValueError, match="ref_arm"):
        analyze.analyze(bad, CFG)


# B-M2: at a length dense does not fit (128K), the other configured arms still get per-arm scores; dense is named.
def test_analysis_ruler_scores_the_arms_that_ran_when_dense_did_not_fit():
    rows = []
    for i in range(10):
        rows += [ruler_row("q8_0", "vt", 131072, i, 1.0), ruler_row("q4_0", "vt", 131072, i, 0.0 if i < 4 else 1.0),
                 ruler_row("sfa16", "vt", 131072, i, 1.0 if i else None, status="OK" if i else "ERROR")]
    r = analyze.analyze(rows, CFG)["models"]["m"]["ruler"]["131072"]
    t = r["tasks"]["vt"]
    assert t["missing_arms"] == ["dense"] and sorted(t["arms"]) == ["q4_0", "q8_0", "sfa16"]
    assert t["arms"]["q4_0"]["n"] == 9 and t["arms"]["q4_0"]["mean"] == pytest.approx(6 / 9)   # i = 0 dropped
    assert t["dropped"] == {"q8_0": 1, "q4_0": 1, "sfa16": 0}
    assert r["mean_over_tasks"]["sfa16"]["mean"] == 1.0 and "dense" not in r["mean_over_tasks"]


# B-M3: dense* arms are the reference, the A/A arm and the RULER reference: their KV type is declared and shared.
@pytest.mark.parametrize("arm", [{"name": "dense_aa", "ctk": "q4_0", "ctv": "q4_0"}, {"name": "dense_x"},
                                 {"name": "dense_aa", "ctk": "f16"}, {"name": "dense_aa", "ctk": "f16", "ctv": "q8_0"},
                                 {"name": "dense_aa", "sfa16": True}])
def test_runner_binds_every_dense_arm_to_the_reference_kv_type(tmp_path, monkeypatch, arm):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + [arm] + ARMS[2:3])
    with pytest.raises(ValueError, match="dense"):
        run.Runner(plan, prereg_config=tmp_path / "prereg.json")


@pytest.mark.parametrize("kind", ["kl", "ruler"])
@pytest.mark.parametrize("bad", [("q4_0", "q4_0"), (None, None)])
def test_analysis_refuses_a_dense_row_whose_kv_type_is_not_the_references(kind, bad):
    if kind == "kl":
        rows = synthetic_rows()
        target = next(r for r in rows if r["arm"] == "dense_aa")
    else:
        rows = [ruler_row(a, "vt", 8192, i, 1.0) for i in range(5) for a in ("dense", "dense_x", "sfa16")]
        target = next(r for r in rows if r["arm"] == "dense_x")
    target["ctk"], target["ctv"] = bad
    with pytest.raises(ValueError, match="dense"):
        analyze.analyze(rows, CFG)


# LOW (a): the runner knows every KV-type arm name the engine knows (dkv-tool-common.h arm_is_kv_type).
@pytest.mark.parametrize("t", ["f32", "bf16", "q4_1", "q5_0", "q5_1", "iq4_nl"])
def test_runner_binds_every_engine_kv_type_name(tmp_path, monkeypatch, t):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + [{"name": t}])
    with pytest.raises(ValueError, match="arm"):
        run.Runner(plan, prereg_config=tmp_path / "prereg.json")
    rot = {"env": {"LLAMA_ATTN_ROT_DISABLE": "1"}} if t in run.QUANT_KV_TYPES else {}   # the name's rotation (#188)
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + [dict({"name": t, "ctk": t, "ctv": t}, **rot)])
    run.Runner(plan, prereg_config=tmp_path / "prereg.json")


# LOW (b): the GPU the lock holds is the GPU the engine runs on.
@pytest.mark.parametrize("cvd", ["0", None, "1,0"])
def test_runner_refuses_a_lock_on_another_gpu_than_the_run(tmp_path, monkeypatch, cvd):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine)
    p = json.loads(plan.read_text())
    p["cuda_visible_devices"] = cvd
    plan.write_text(json.dumps(p))
    with pytest.raises(ValueError, match="engine_lock"):
        run.Runner(plan, prereg_config=tmp_path / "prereg.json")


# LOW (c): a resume under another pre-registration config would mix two configs in one rows file.
def test_runner_resume_refuses_another_prereg_config(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, {"crash_arm": "q4_0"}, monkeypatch)
    plan = make_plan(tmp_path, engine)
    assert run_main(["--plan", str(plan)]) == run.EXIT_ERROR
    (tmp_path / "prereg.json").write_text(json.dumps({"seed": 182, "margin_nats": 0.5}), encoding="utf-8")
    monkeypatch.setenv("FAKE_ENGINE_MODE", "{}")
    calls.unlink()
    with pytest.raises(ValueError, match="prereg"):
        run_main(["--plan", str(plan)])
    assert not calls.exists()


# LOW (d): aa_floor_nats is a finite number >= 0, or {L: nats}; a length with no entry has no floor.
@pytest.mark.parametrize("bad", [-0.01, float("nan"), float("inf"), "0.01", True, {"1024": -1}, {"1024": None}])
def test_analysis_refuses_an_invalid_aa_floor(bad):
    rows = [r for r in synthetic_rows() if r["arm"] != "dense_aa"]
    with pytest.raises(ValueError, match="aa_floor_nats"):
        analyze.analyze(rows, dict(CFG, aa_floor_nats=bad))


def test_analysis_aa_floor_per_length():
    rows = [r for r in synthetic_rows() if r["arm"] != "dense_aa"]
    rows += [dict(r, L=2048) for r in rows if r["phase"] == "final"]
    res = analyze.analyze(rows, dict(CFG, aa_floor_nats={"1024": 0.05}))["models"]["m"]["kl"]
    assert res["1024"]["q2"]["sfa16-q4_0"]["verdict"] == "tie_within_aa_floor"
    assert res["1024"]["aa_floor"] == {"nats": 0.05, "source": "config:aa_floor_nats"}
    assert {v["verdict"] for v in res["2048"]["q2"].values()} == {"refused_no_aa_floor"}


# B-M3 follow-up: with a non-dense reference (B-M1), a dense* arm must still run the reference's KV type.
@pytest.mark.parametrize("arms", [[ARMS[2], {"name": "dense_aa", "ctk": "f16", "ctv": "f16"}],
                                  [{"name": "f16", "ctk": "f16", "ctv": "f16"},
                                   {"name": "dense_aa", "ctk": "q8_0", "ctv": "q8_0"}]])
def test_runner_binds_dense_arms_to_a_non_dense_reference(tmp_path, monkeypatch, arms):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine, arms=arms)
    with pytest.raises(ValueError, match="dense"):
        run.Runner(plan, prereg_config=tmp_path / "prereg.json")


def test_analysis_refuses_an_aa_row_not_of_its_references_kv_type():
    q = dict(ref_arm="q8_0", ref_ctk="q8_0", ref_ctv="q8_0")
    rows = [dict(kl_row("q8_0", "d%d" % d, 131072, None, ref_nll=None), **q) for d in range(4)]
    rows += [dict(kl_row("dense_aa", "d%d" % d, 131072, 0.0), **q) for d in range(4)]   # f16 A/A vs a q8_0 ref
    with pytest.raises(ValueError, match="dense"):
        analyze.analyze(rows, CFG)


# H1: rows are tied to the engine pin (pin.json fork_commit): a clean build of any other commit is not a claim row.
@pytest.mark.parametrize("stamp,ok,why", [("286a86de6", False, "commit_mismatch"), (PIN_SHORT, True, None),
                                          (PIN[:12] + "-archive", True, None),
                                          (PIN_SHORT + "-dirty.0badc0de", False, "commit_mismatch")])
def test_runner_ties_rows_to_the_engine_pin(tmp_path, monkeypatch, stamp, ok, why):
    engine, _ = make_engine(tmp_path, {"commit": stamp}, monkeypatch)
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + ARMS[2:3], lengths=(20,))
    assert run_main(["--plan", str(plan)]) == (0 if ok else run.EXIT_ERROR)
    r = rows_of(tmp_path)[0]
    assert r["pin_commit"] == PIN
    if ok:
        assert r["status"] == "OK" and r["fork_commit"] == stamp
    else:
        assert r["status"] == "ERROR" and r["reason"] == why and len(rows_of(tmp_path)) == 1   # the run stopped


@pytest.mark.parametrize("bad", ["ABC", PIN.upper(), PIN[:39], PIN + "0"])
def test_runner_engine_commit_override_must_be_40_lowercase_hex(tmp_path, monkeypatch, bad):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine)
    with pytest.raises(ValueError, match="engine.commit"):
        run.Runner(plan, prereg_config=tmp_path / "prereg.json", engine_commit=bad)


@pytest.mark.parametrize("field,value", [("fork_commit", "286a86de6"), ("fork_commit", PIN_SHORT + "-nogit"),
                                         ("pin_commit", "0" * 40), ("pin_commit", None)])
def test_analysis_refuses_final_rows_not_built_at_the_pin(field, value):
    rows = synthetic_rows()
    for r in rows:
        r[field] = value
    with pytest.raises(ValueError, match="pin"):
        analyze.analyze(rows, CFG)


# M1: mean_over_tasks compares every arm over the same tasks, and the report says how many.
def test_analysis_mean_over_tasks_uses_tasks_every_arm_scored():
    rows = []
    for i in range(6):
        rows += [ruler_row(a, "vt", 8192, i, 1.0) for a in ("dense", "q8_0", "q4_0", "sfa16")]
        rows += [ruler_row(a, "cwe", 8192, i, 0.0) for a in ("dense", "q8_0", "sfa16")]   # q4_0 never ran cwe
    res = analyze.analyze(rows, CFG)
    r = res["models"]["m"]["ruler"]["8192"]
    assert r["mean_over_tasks"]["sfa16"]["mean"] == 1.0 and r["mean_over_tasks"]["sfa16"]["tasks"] == ["vt"]
    assert {a: m["tasks"] for a, m in r["mean_over_tasks"].items()} == {a: ["vt"] for a in ("dense", "q4_0", "q8_0", "sfa16")}
    assert r["mean_tasks_excluded"] == ["cwe"]
    md = analyze.markdown(res)
    assert "Mean over 1 task(s), sfa16" in md and "excluded: cwe" in md


# L1: the dense KV type is one per (model, L): f16 dense at 1K and a q8_0 reference (and q8_0 A/A) at 128K coexist.
def test_analysis_dense_kv_type_is_checked_per_length():
    q = dict(ref_arm="q8_0", ref_ctk="q8_0", ref_ctv="q8_0")
    long = []
    for d in range(4):
        long += [dict(kl_row("q8_0", "d%d" % d, 131072, None, ref_nll=None), **q),
                 dict(kl_row("dense_aa", "d%d" % d, 131072, 0.0), ctk="q8_0", ctv="q8_0", **q),
                 dict(kl_row("sfa16", "d%d" % d, 131072, 0.002), **q)]
    res = analyze.analyze(synthetic_rows() + long, CFG)["models"]["m"]["kl"]
    assert res["1024"]["kl_vs"]["ctk"] == "f16" and res["131072"]["kl_vs"]["ctk"] == "q8_0"
    assert res["131072"]["aa"]["bit_identical"] is True
    mixed = synthetic_rows()
    next(r for r in mixed if r["arm"] == "dense")["ctk"] = "q8_0"   # one length, two dense KV types
    with pytest.raises(ValueError, match="dense"):
        analyze.analyze(mixed, CFG)


# Resume M1: rows recorded against another engine pin (or none) are not resumed: they would count as done and the run
# would finish exit 0 with rows analyze refuses (rev 4: check_resumed_engine_commit).
@pytest.mark.parametrize("old_pin", ["0" * 40, None])
def test_runner_resume_refuses_rows_of_another_engine_pin(tmp_path, monkeypatch, old_pin):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + ARMS[2:3], lengths=(20,))
    assert run_main(["--plan", str(plan)]) == 0
    path = tmp_path / "out" / "final" / "rows.jsonl"
    rows = common.read_jsonl(path)
    path.unlink()
    for r in rows:
        if old_pin is None:
            r.pop("pin_commit")
        else:
            r["pin_commit"] = old_pin
        common.append_jsonl(path, r)
    calls.unlink()
    with pytest.raises(ValueError, match="another engine pin"):
        run_main(["--plan", str(plan)])
    assert not calls.exists()


# L1: the reference a KL row was read against is also a pin build (ref_fork_commit).
@pytest.mark.parametrize("value", ["286a86de6", PIN_SHORT + "-dirty.0badc0de", None])
def test_analysis_refuses_a_kl_row_read_against_a_non_pin_reference(value):
    rows = synthetic_rows()
    r = next(x for x in rows if x["arm"] == "sfa16" and x["phase"] == "final")
    r["ref_fork_commit"] = value
    if value is None:
        del r["ref_fork_commit"]
    with pytest.raises(ValueError, match="ref_fork_commit"):
        analyze.analyze(rows, CFG)


# #182 review of #187 (Medium): on a Linux L4 the engine is shared-lib; the SFA16 adapter is in libggml-cuda.so.
def test_binary_hashes_cover_the_shared_libraries_beside_the_engine(tmp_path):
    for n in ("dkv-paper-eval", "libggml-cuda.so", "libllama.so.0", "ggml-cuda.dll", "notes.txt"):
        (tmp_path / n).write_bytes(n.encode())
    got = run.binary_hashes(tmp_path / "dkv-paper-eval")
    assert sorted(got) == ["dkv-paper-eval", "ggml-cuda.dll", "libggml-cuda.so", "libllama.so.0"]


# #182 review of #186 (L1): a reference written by another build is refused when the row is made, not only by analyze.
def test_kl_row_read_against_a_reference_from_another_build_is_an_error():
    row = {"dense_fallbacks": 0,
           "ref_dkv_status": "DKV_STATUS active=0 reason=not_wanted hist_cap=0 n_ubatch=512 tail=0 commit=0123456789"}
    assert run.kl_provenance_error(row, True, pin=PIN)
    ok = dict(row, ref_dkv_status=row["ref_dkv_status"].replace("0123456789", PIN[:9]))
    assert run.kl_provenance_error(ok, True, pin=PIN) is None


# #182 review of #186 (L2): ref_fork_commit lists distinct stamps comma-joined, as fork_commit does.
def test_check_pin_reads_every_stamp_of_ref_fork_commit():
    r = {"kind": "kl", "arm": "sfa16", "ref_arm": "dense", "pin_commit": PIN, "fork_commit": PIN[:9],
         "ref_fork_commit": "%s,%s-archive" % (PIN[:9], PIN[:12])}
    analyze.check_pin([r], PIN)
    with pytest.raises(ValueError, match="ref_fork_commit"):
        analyze.check_pin([dict(r, ref_fork_commit="%s,0123456789" % PIN[:9])], PIN)


# review of 7ef0286 (Low 2): libggml-cuda.so -> .so.0 SOVERSION links are the same file; hash it once.
def test_binary_hashes_skip_soversion_links(tmp_path):
    (tmp_path / "dkv-paper-eval").write_bytes(b"e")
    (tmp_path / "libggml-cuda.so.0.9.1").write_bytes(b"lib")
    try:
        os.symlink("libggml-cuda.so.0.9.1", tmp_path / "libggml-cuda.so.0")
    except OSError:
        pytest.skip("this OS account cannot create symlinks")
    assert sorted(run.binary_hashes(tmp_path / "dkv-paper-eval")) == ["dkv-paper-eval", "libggml-cuda.so.0.9.1"]


# #182: llama-tokenize (fork 3fabecc49, common/arg.cpp) accepts --no-parse-special but not --parse-special, which is
# registered for imatrix only; parse_special is already on by default for tokenize (arg.cpp:1407). The RULER prompts
# (templates hold special tokens) failed with "invalid argument: --parse-special".
def test_tokenize_argv_uses_only_flags_llama_tokenize_accepts():
    t = common.LlamaTokenize.__new__(common.LlamaTokenize)
    t.exe, t.gguf = "llama-tokenize", "m.gguf"
    on = t.argv("x.txt", add_bos=True, parse_special=True)
    off = t.argv("x.txt", add_bos=True, parse_special=False)
    assert "--parse-special" not in on and "--no-parse-special" not in on
    assert "--no-parse-special" in off


# #188 review: an invalid knob value (e.g. "3BIT", "3bit\r") makes the engine warn and keep its default, so an
# ablation arm would silently run the default SFA16. The runner refuses a row whose DKV_STATUS prefill=/umax_fix=
# is not what the arm's env asked for (a DIAG_ name wins, as in the engine; unset = refined / 1).
def _sfa16_text(prefill="refined", umax=1):
    return ("DKV_STATUS active=1 reason=ok hist_cap=16640 n_ubatch=512 tail=1664 prefill=%s umax_fix=%d commit=%s"
            % (prefill, umax, PIN_SHORT)) + DEFAULT_DIAG


@pytest.mark.parametrize("env,prefill,umax,ok", [
    ({}, "refined", 1, True),
    ({"LLAMA_DKV_PREFILL": "3bit", "LLAMA_DKV_UMAX_FIX": "0"}, "3bit", 0, True),
    ({"LLAMA_DKV_PREFILL": "3bit", "LLAMA_DKV_UMAX_FIX": "0"}, "refined", 1, False),   # invalid value fell back
    ({"LLAMA_DKV_PREFILL": "3bit"}, "3bit", 0, False),                                # umax unset must be 1
    ({"LLAMA_DKV_DIAG_PREFILL": "exact", "LLAMA_DKV_PREFILL": "3bit"}, "exact", 1, True),
    ({}, "3bit", 1, False),
    ({}, "refined", 0, False),
])
def test_judge_refuses_an_sfa16_row_whose_knobs_are_not_the_arms(env, prefill, umax, ok):
    arm = {"name": "sfa16", "sfa16": True, "env": env}
    status, fields = run.judge(arm, {"status": "OK", "L": 16384, "dkv_active": 1}, _sfa16_text(prefill, umax))
    if ok:
        assert status == "OK", fields
    else:
        assert status == "REFUSED" and fields["refusal"].startswith("knob_mismatch"), fields


def test_judge_refuses_a_knob_the_engine_does_not_report():
    arm = {"name": "sfa16", "sfa16": True, "env": {"LLAMA_DKV_PREFILL": "3bit"}}
    old = "DKV_STATUS active=1 reason=ok hist_cap=16640 n_ubatch=512 tail=1664 commit=%s" % PIN_SHORT
    status, fields = run.judge(arm, {"status": "OK", "L": 16384, "dkv_active": 1}, old)
    assert status == "REFUSED" and fields["refusal"] == "knob_unreported:prefill", fields
    status, _ = run.judge({"name": "sfa16", "sfa16": True, "env": {}}, {"status": "OK", "L": 16384, "dkv_active": 1},
                          old + DEFAULT_DIAG)
    assert status == "OK"                     # no knob asked for: an engine without the fields is not refused here


# #182 prereg: the A/A floor is 0, so the "comparable" bar comes from #114 as written: the median over documents of
# KL(SFA16)/KL(q8_0) <= 1.5, with a doc-resampling bootstrap CI of the median; "within_bar" only when its upper bound
# <= 1.5 and n >= min_n. A zero-KL baseline document is an infinite ratio, never dropped (PR #198 review).
RB = {"baseline": "q8_0", "ratio": 1.5}


def _rb(rows, rb=RB, **cfg):
    return analyze.analyze(rows, dict(CFG, ratio_bar=rb, **cfg))["models"]["m"]["kl"]["1024"]["ratio_bar"]


def _set_kl(rows, arm, kls):
    for r in rows:
        if r["arm"] == arm and r["phase"] == "final":
            r["kl_mean"] = kls[int(r["doc"][1:])]


def test_analysis_ratio_bar_is_the_median_per_document_ratio():
    rows = synthetic_rows()
    q8 = [0.010 + 0.001 * d for d in range(12)]
    rb = _rb(rows)
    ratios = sorted((q + 0.001) / q for q in q8)
    assert rb["median_ratio"] == pytest.approx((ratios[5] + ratios[6]) / 2)
    assert ratios[0] <= rb["ci"][0] <= rb["median_ratio"] <= rb["ci"][1] <= ratios[-1]
    assert rb["verdict"] == "within_bar" and rb["n"] == 12 and rb["n_zero_baseline"] == 0 and rb["arm"] == "sfa16"
    md = analyze.markdown(analyze.analyze(rows, dict(CFG, ratio_bar=RB)))
    assert "Ratio bar (#114): median per-document KL(sfa16)/KL(q8_0)" in md and "within_bar" in md
    assert "ratio_bar" not in analyze.analyze(synthetic_rows(), CFG)["models"]["m"]["kl"]["1024"]


def test_analysis_ratio_bar_follows_the_median_not_the_mean():
    # 10 docs at ratio 1.2 plus 2 heavy docs at ratio 4: the median passes although the mean contrast would fail
    rows = synthetic_rows()
    q8 = [0.01] * 10 + [1.0] * 2
    _set_kl(rows, "q8_0", q8)
    _set_kl(rows, "sfa16", [1.2 * q for q in q8[:10]] + [4.0 * q for q in q8[10:]])
    rb = _rb(rows)
    assert rb["median_ratio"] == pytest.approx(1.2) and rb["verdict"] == "within_bar"
    # 2 heavy docs at ratio 1 plus 10 tiny docs at ratio 2: the median fails although the mean contrast would pass
    rows = synthetic_rows()
    q8 = [1.0] * 2 + [0.001] * 10
    _set_kl(rows, "q8_0", q8)
    _set_kl(rows, "sfa16", q8[:2] + [2 * q for q in q8[2:]])
    rb = _rb(rows)
    assert rb["median_ratio"] == pytest.approx(2.0) and rb["ci"][0] > 1.5 and rb["verdict"] == "outside_bar"


def test_analysis_ratio_bar_is_inconclusive_when_the_ci_straddles_the_bar():
    # 9 docs at 1.2, 3 at 4.0: the point median (1.2) is under the bar but its CI reaches 2.6 -> not a pass
    rows = synthetic_rows()
    q8 = [0.01] * 9 + [1.0] * 3
    _set_kl(rows, "q8_0", q8)
    _set_kl(rows, "sfa16", [1.2 * q for q in q8[:9]] + [4.0 * q for q in q8[9:]])
    rb = _rb(rows)
    assert rb["median_ratio"] == pytest.approx(1.2) and rb["ci"][0] <= 1.5 < rb["ci"][1]
    assert rb["verdict"] == "inconclusive"


def test_analysis_ratio_bar_counts_a_zero_baseline_document_as_infinite():
    rows = synthetic_rows()
    q8 = [0.0] * 10 + [0.01] * 2
    _set_kl(rows, "q8_0", q8)
    _set_kl(rows, "sfa16", [0.0] + [0.001] * 9 + [0.0105] * 2)
    rb = _rb(rows)
    assert rb["n"] == 12 and rb["n_zero_baseline"] == 10
    assert rb["median_ratio"] == math.inf and rb["ci"][1] == math.inf and rb["verdict"] == "outside_bar"
    # 4 of 12 zero: the median is finite but the CI upper bound is inf (inverted-CDF quantiles, never nan)
    rows = synthetic_rows()
    _set_kl(rows, "q8_0", [0.0] * 4 + [0.01] * 8)
    _set_kl(rows, "sfa16", [0.001] * 4 + [0.0105] * 8)
    rb = _rb(rows)
    assert math.isfinite(rb["median_ratio"]) and rb["ci"][1] == math.inf and rb["verdict"] == "inconclusive"
    text = analyze.to_json(analyze.analyze(rows, dict(CFG, ratio_bar=RB)))
    json.loads(text, parse_constant=lambda c: pytest.fail("non-strict JSON constant %s" % c))
    assert '"inf"' in text


def test_analysis_ratio_bar_needs_min_n_and_drops_only_non_finite():
    rows = synthetic_rows()
    rows = [r for r in rows if not (r["arm"] == "sfa16" and r["phase"] == "final" and r["doc"] not in ("d0", "d1"))]
    rb = _rb(rows)
    assert rb["n"] == 2 and rb["verdict"] == "insufficient_n" and len(rb["dropped"]) == 10
    rows = synthetic_rows()
    _set_kl(rows, "sfa16", [float("nan")] + [0.011] * 11)
    rb = _rb(rows, dict(RB, min_n=11))
    assert rb["n"] == 11 and rb["dropped"] == ["d0"] and rb["verdict"] == "within_bar"


def test_analysis_ratio_bar_at_a_q8_0_reference_length_is_undefined_not_missing():
    rows = []
    for d in range(6):
        q = dict(ref_arm="q8_0", ref_ctk="q8_0", ref_ctv="q8_0")
        rows += [dict(kl_row("q8_0", "d%d" % d, 131072, None, ref_nll=None), **q),
                 dict(kl_row("q4_0", "d%d" % d, 131072, 0.03), **q), dict(kl_row("sfa16", "d%d" % d, 131072, 0.002), **q)]
    k = analyze.analyze(rows, dict(CFG, aa_floor_nats=0.0, ratio_bar=RB))["models"]["m"]["kl"]["131072"]
    assert k["ratio_bar"]["verdict"] == "baseline_is_the_reference" and k["ratio_bar"]["median_ratio"] is None


@pytest.mark.parametrize("bad", [{"baseline": "q8_0"}, {"baseline": "q8_0", "ratio": 0}, {"ratio": 1.5},
                                 {"baseline": "q8_0", "ratio": "1.5"}, {"baseline": "q8_0", "ratio": True},
                                 {"baseline": "q8_0", "ratio": float("inf")}, {"baseline": "q8_0", "ratio": -1},
                                 {"baseline": "q8", "ratio": 1.5}, {"baseline": "q8_0", "ratio": 1.5, "min_n": 1},
                                 {"baseline": "q8_0", "ratio": 1.5, "min_n": 2.5}, 1.5, ["q8_0", 1.5]])
def test_analysis_refuses_a_malformed_ratio_bar(bad):
    with pytest.raises(ValueError, match="ratio_bar"):
        analyze.analyze(synthetic_rows(), dict(CFG, ratio_bar=bad))


def test_ratio_bar_baseline_check_needs_a_list_of_baselines():
    with pytest.raises(ValueError, match="ratio_bar"):   # "q8" in "q8_0" would accept the typo
        analyze.ratio_bar_of({"baselines": "q8_0", "ratio_bar": {"baseline": "q8", "ratio": 1.5}})


# #182: generate mode has no --context-window path (ruler_call passes none), so a window arm in RULER would run full
# dense under the name "window". The runner refuses it, whether listed in ruler.arms or inherited from the plan's arms.
@pytest.mark.parametrize("ruler_arms", [["dense", "window"], None])
def test_runner_refuses_a_window_arm_in_ruler(tmp_path, monkeypatch, ruler_arms):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    p = make_plan(tmp_path, engine, ruler_dir=tmp_path / "ruler")
    plan = json.loads(p.read_text(encoding="utf-8"))
    if ruler_arms is None:
        plan["ruler"].pop("arms")
    else:
        plan["ruler"]["arms"] = ruler_arms
    p.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="window"):
        run.Runner(p, pilot=True)


def test_runner_refuses_a_ruler_arm_the_plan_does_not_define(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    p = make_plan(tmp_path, engine, ruler_dir=tmp_path / "ruler")
    plan = json.loads(p.read_text(encoding="utf-8"))
    plan["ruler"]["arms"] = ["dense", "sfa16_typo"]
    p.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="sfa16_typo"):
        run.Runner(p, pilot=True)


# #188 B41: LLAMA_DKV_DIAG_TAIL_KEEP / LLAMA_DKV_DIAG_SINK move the exact/base boundary. The engine prints
# tail_keep= and sink= in DKV_STATUS when either is named and keeps its default on an invalid value, so the runner
# refuses a row whose reported geometry is not the arm's, and one from an engine that does not report it.
def _geom_text(tail_keep=None, sink=None):
    g = "" if tail_keep is None else " tail_keep=%d sink=%d" % (tail_keep, sink)
    return ("DKV_STATUS active=1 reason=ok hist_cap=16640 n_ubatch=512 tail=1664 prefill=refined umax_fix=1%s commit=%s"
            % (g, PIN_SHORT)) + DEFAULT_DIAG


@pytest.mark.parametrize("env,tail_keep,sink,want", [
    ({"LLAMA_DKV_DIAG_TAIL_KEEP": "128"}, 128, 64, "OK"),
    ({"LLAMA_DKV_DIAG_TAIL_KEEP": "1024"}, 1024, 64, "OK"),
    ({"LLAMA_DKV_DIAG_SINK": "0"}, 1024, 0, "OK"),
    ({"LLAMA_DKV_DIAG_TAIL_KEEP": "128", "LLAMA_DKV_DIAG_SINK": "0"}, 128, 0, "OK"),
    ({"LLAMA_DKV_DIAG_TAIL_KEEP": "100"}, 1024, 64, "knob_mismatch:tail_keep"),   # invalid value fell back
    ({"LLAMA_DKV_DIAG_SINK": "8"}, 1024, 64, "knob_mismatch:sink"),
    ({"LLAMA_DKV_DIAG_SINK": "0"}, 1024, 64, "knob_mismatch:sink"),
    ({}, 128, 64, "knob_mismatch:tail_keep"),                                       # unset must be the default
    ({"LLAMA_DKV_DIAG_TAIL_KEEP": "128"}, None, None, "knob_unreported:tail_keep"),  # engine without the fields
    ({"LLAMA_DKV_DIAG_SINK": "0"}, None, None, "knob_unreported:sink"),
    ({}, None, None, "OK"),                                                          # stock: nothing named, no fields
    ({}, 1024, 64, "OK"),
    ({"LLAMA_DKV_DIAG_TAIL_KEEP": "128", "LLAMA_DKV_DIAG_SINK": "0"}, 128, 64, "knob_mismatch:sink"),
    ({"LLAMA_DKV_DIAG_TAIL_KEEP": "0128"}, 128, 64, "knob_mismatch:tail_keep"),     # non-canonical: fail closed
])
def test_judge_refuses_an_sfa16_row_whose_geometry_is_not_the_arms(env, tail_keep, sink, want):
    arm = {"name": "sfa16_geom", "sfa16": True, "env": env}
    status, fields = run.judge(arm, {"status": "OK", "L": 16384, "dkv_active": 1}, _geom_text(tail_keep, sink))
    if want == "OK":
        assert status == "OK", fields
    else:
        assert status == "REFUSED" and fields["refusal"].startswith(want), fields


# #188 B54: LLAMA_DKV_DIAG_FLOAT_MATMUL=1 moves the KL floor ~400x, so a row measured on the other matmul path is a
# different instrument. The engine prints float_matmul=1 in DKV_STATUS (dense contexts too) and keeps the default path
# on an invalid value; an absent field means 0. judge() refuses a row whose path is not the arm's, on every arm.
def _fm_text(active, fm):
    if active:
        head = "active=1 reason=ok hist_cap=16640 n_ubatch=512 tail=1664 prefill=refined umax_fix=1"
    else:
        head = "active=0 reason=not_wanted hist_cap=0 n_ubatch=512 tail=0 prefill=none umax_fix=0"
    return "DKV_STATUS %s%s commit=%s" % (head, " float_matmul=1" if fm else "", PIN_SHORT) + (DEFAULT_DIAG if active else "")


@pytest.mark.parametrize("sfa16", [False, True])
@pytest.mark.parametrize("env,fm,want", [
    ({}, False, "OK"),
    ({"LLAMA_DKV_DIAG_FLOAT_MATMUL": "1"}, True, "OK"),
    ({"LLAMA_DKV_DIAG_FLOAT_MATMUL": "0"}, False, "OK"),
    ({"LLAMA_DKV_DIAG_FLOAT_MATMUL": "1"}, False, "float_matmul_mismatch"),   # engine without the knob, or ignored
    ({}, True, "float_matmul_mismatch"),                                       # knob leaked in from the environment
    ({"LLAMA_DKV_DIAG_FLOAT_MATMUL": "true"}, False, "float_matmul_invalid"),  # engine warns and stays off
])
def test_judge_refuses_a_row_from_the_other_matmul_path(sfa16, env, fm, want):
    arm = {"name": "a", "sfa16": sfa16, "env": env}
    status, fields = run.judge(arm, {"status": "OK", "L": 16384, "dkv_active": int(sfa16)}, _fm_text(int(sfa16), fm))
    if want == "OK":
        assert status == "OK", fields
    else:
        assert status == "REFUSED" and fields["refusal"].startswith(want), fields


@pytest.mark.parametrize("row_fm,ref_fm,bad", [(False, False, False), (True, True, False),
                                               (True, False, True), (False, True, True)])
def test_kl_row_read_against_a_reference_from_the_other_matmul_path_is_an_error(row_fm, ref_fm, bad):
    row = {"dense_fallbacks": 0, "dkv_status": _fm_text(0, row_fm), "ref_dkv_status": _fm_text(0, ref_fm)}
    err = run.kl_provenance_error(row, True, pin=PIN)
    assert (err is not None and "float_matmul" in err) if bad else err is None, err


# Review of #188 float_matmul (code-review): a plan value given as a JSON int is the value the engine runs with
# (arm_env passes str(v)); a reference with mixed lines is refused like a row; and a plan may not mix matmul paths
# across arms at all (RULER reads no reference, so nothing would catch it at run time).
def test_judge_takes_an_int_float_matmul_value_as_its_string():
    arm = {"name": "a", "sfa16": False, "env": {"LLAMA_DKV_DIAG_FLOAT_MATMUL": 1}}
    status, fields = run.judge(arm, {"status": "OK", "L": 16384, "dkv_active": 0}, _fm_text(0, True))
    assert status == "OK", fields


def test_kl_row_read_against_a_reference_with_mixed_matmul_lines_is_an_error():
    row = {"dense_fallbacks": 0, "dkv_status": _fm_text(0, True),
           "ref_dkv_status": _fm_text(0, True) + "\n" + _fm_text(0, False)}
    err = run.kl_provenance_error(row, True, pin=PIN)
    assert err is not None and "float_matmul" in err, err


@pytest.mark.parametrize("ref_fm,other_fm,ok", [(None, None, True), ("1", "1", True), ("1", None, False),
                                               (None, "1", False), ("0", None, True), ("1", 1, True)])
def test_runner_refuses_a_plan_that_mixes_matmul_paths(tmp_path, monkeypatch, ref_fm, other_fm, ok):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    arms = [dict(a) for a in ARMS[:3]]
    for i, a in enumerate(arms):
        v = ref_fm if i == 0 else other_fm
        if v is not None:
            a["env"] = dict(a.get("env") or {}, LLAMA_DKV_DIAG_FLOAT_MATMUL=v)
    plan = make_plan(tmp_path, engine, arms=arms)
    if ok:
        run.Runner(plan, prereg_config=tmp_path / "prereg.json")
    else:
        with pytest.raises(ValueError, match="float_matmul"):
            run.Runner(plan, prereg_config=tmp_path / "prereg.json")


# Scrutinize of #200: a plan flipped to the other matmul path and resumed in the same out_dir would keep the old
# path's rows as done beside new ones (RULER has no reference to catch it); and an invalid value must be refused at
# plan load, before a GPU run, not by judge() afterwards.
def test_runner_resume_refuses_rows_from_the_other_matmul_path(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + ARMS[2:3], lengths=(20,))
    assert run_main(["--plan", str(plan)]) == 0
    p = json.loads(Path(plan).read_text(encoding="utf-8"))
    for a in p["arms"]:
        a["env"] = dict(a.get("env") or {}, LLAMA_DKV_DIAG_FLOAT_MATMUL="1")
    Path(plan).write_text(json.dumps(p), encoding="utf-8")
    calls.unlink()
    with pytest.raises(ValueError, match="other matmul path"):
        run_main(["--plan", str(plan)])
    assert not calls.exists()


@pytest.mark.parametrize("bad", ["true", True, "2", ""])
def test_runner_refuses_an_invalid_float_matmul_value_at_plan_load(tmp_path, monkeypatch, bad):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    arms = [dict(a, env=dict(a.get("env") or {}, LLAMA_DKV_DIAG_FLOAT_MATMUL=bad)) for a in ARMS[:3]]
    plan = make_plan(tmp_path, engine, arms=arms)
    with pytest.raises(ValueError, match="float_matmul"):
        run.Runner(plan, prereg_config=tmp_path / "prereg.json")


def _rewrite_rows(path, edit):
    rows = common.read_jsonl(path)
    path.unlink()
    for r in rows:
        edit(r)
        common.append_jsonl(path, r)


def test_runner_resume_on_the_same_matmul_path_with_an_added_length_still_resumes(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + ARMS[2:3], lengths=(20,))
    assert run_main(["--plan", str(plan)]) == 0
    p = json.loads(Path(plan).read_text(encoding="utf-8"))
    p["kl"]["lengths"] = [20, 30]
    Path(plan).write_text(json.dumps(p), encoding="utf-8")
    assert run_main(["--plan", str(plan)]) == 0


@pytest.mark.parametrize("edit", ["mixed", "no_text"])
def test_runner_resume_refuses_a_done_row_with_mixed_or_no_matmul_proof(tmp_path, monkeypatch, edit):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + ARMS[2:3], lengths=(20,))
    assert run_main(["--plan", str(plan)]) == 0

    def bad(r):
        if r.get("status") in run.DONE:
            t = r.get("dkv_status_text") or ""
            r["dkv_status_text"] = t + "\n" + t.replace(" commit=", " float_matmul=1 commit=") if edit == "mixed" else ""
    _rewrite_rows(tmp_path / "out" / "final" / "rows.jsonl", bad)
    calls.unlink()
    with pytest.raises(ValueError, match="other matmul path|no DKV_STATUS"):
        run_main(["--plan", str(plan)])
    assert not calls.exists()


# Scrutinize of #200 (minor): the float_matmul refusals end to end, through call -> kl_call -> judge, with an engine
# that honours the knob (the run completes on one path) and one that ignores it (the first row is refused).
def _knob_plan(tmp_path, engine):
    arms = [dict(a, env=dict(a.get("env") or {}, LLAMA_DKV_DIAG_FLOAT_MATMUL="1")) for a in ARMS[:1] + ARMS[2:3]]
    return make_plan(tmp_path, engine, arms=arms, lengths=(20,))


def test_float_matmul_plan_runs_end_to_end_on_an_engine_that_honours_it(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    assert run_main(["--plan", str(_knob_plan(tmp_path, engine))]) == 0
    rows = [r for r in common.read_jsonl(tmp_path / "out" / "final" / "rows.jsonl") if r.get("status") == "OK"]
    assert rows and all("float_matmul=1" in r["dkv_status_text"] for r in rows)


def test_float_matmul_plan_is_refused_end_to_end_on_an_engine_without_the_knob(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch, mode={"ignore_float_matmul": True})
    assert run_main(["--plan", str(_knob_plan(tmp_path, engine))]) == run.EXIT_ERROR
    rows = common.read_jsonl(tmp_path / "out" / "final" / "rows.jsonl")
    assert not any(r.get("status") == "OK" for r in rows)
    assert any("float_matmul" in str(r.get("refusal") or r.get("reason") or "") for r in rows), rows


# #188 B60-B67 (rule: no unknown variable moves a benchmark): two non-DKV switches change the numbers of a row. The
# quantized-KV rotation (upstream 744c0c731, on by default; LLAMA_ATTN_ROT_DISABLE=1 turns it off) separates the
# q8_0 and q8_0+rot rows, and GGML_CUDA_CUBLAS_COMPUTE_TYPE picks the cuBLAS matmul precision of the clean path.
# An inherited value must never reach an arm that did not ask for it, and an arm may set either one.
@pytest.mark.parametrize("name", ["LLAMA_ATTN_ROT_DISABLE", "GGML_CUDA_CUBLAS_COMPUTE_TYPE"])
def test_arm_env_strips_an_inherited_path_switch(monkeypatch, name):
    monkeypatch.setenv(name, "1")
    env, recorded = run.arm_env({"name": "q8_0", "ctk": "q8_0", "ctv": "q8_0"}, "1")
    assert name not in env and name not in recorded


@pytest.mark.parametrize("name,value", [("LLAMA_ATTN_ROT_DISABLE", "1"), ("GGML_CUDA_CUBLAS_COMPUTE_TYPE", "f32")])
def test_arm_env_passes_and_records_a_path_switch_the_arm_sets(name, value):
    env, recorded = run.arm_env({"name": "q8_0", "ctk": "q8_0", "ctv": "q8_0", "env": {name: value}}, "1")
    assert env[name] == value and recorded[name] == value


def test_arm_env_still_refuses_any_other_non_dkv_switch():
    with pytest.raises(ValueError, match="only"):
        run.arm_env({"name": "q8_0", "ctk": "q8_0", "ctv": "q8_0", "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"}}, "1")


# #188 B61-B67: an arm runs its prefill batched (default) or one token per decode ("prefill_one": true ->
# --prefill-one), and the two are different attention paths (FA kernel). The row must say it ran the arm's path;
# an engine that predates the field (no prefill_one in the row) cannot prove a prefill-one arm.
def _prefill_arm(po, sfa16=False):
    arm = {"name": "a", "sfa16": True} if sfa16 else {"name": "a", "ctk": "f16", "ctv": "f16"}
    if po is not None:
        arm["prefill_one"] = po
    return arm


@pytest.mark.parametrize("sfa16", [False, True])
@pytest.mark.parametrize("arm_po,row_po,want", [
    (True, True, "OK"), (None, False, "OK"), (False, False, "OK"), (None, "absent", "OK"),
    (True, False, "prefill_one_mismatch"), (True, "absent", "prefill_one_mismatch"),
    (None, True, "prefill_one_mismatch"), (False, True, "prefill_one_mismatch"),
])
def test_judge_refuses_a_row_whose_prefill_path_is_not_the_arms(sfa16, arm_po, row_po, want):
    row = {"status": "OK", "L": 16384, "dkv_active": int(sfa16)}
    if row_po != "absent":
        row["prefill_one"] = row_po
    status, fields = run.judge(_prefill_arm(arm_po, sfa16), row, _fm_text(int(sfa16), False))
    if want == "OK":
        assert status == "OK", fields
    else:
        assert status == "REFUSED" and fields["refusal"].startswith(want), fields


@pytest.mark.parametrize("bad", ["true", 1, "yes"])
def test_runner_refuses_a_non_boolean_prefill_one_at_plan_load(tmp_path, monkeypatch, bad):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    arms = [dict(ARMS[0], prefill_one=bad)] + ARMS[1:3]
    with pytest.raises(ValueError, match="prefill_one"):
        run.Runner(make_plan(tmp_path, engine, arms=arms), prereg_config=tmp_path / "prereg.json")


def test_prefill_one_plan_runs_end_to_end_and_passes_the_flag_to_its_arms_only(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    arms = [dict(ARMS[0], prefill_one=True), ARMS[2], dict(ARMS[2], name="q8_0_po", prefill_one=True)]
    assert run_main(["--plan", str(make_plan(tmp_path, engine, arms=arms, lengths=(20,)))]) == 0
    rows = {r["arm"]: r for r in common.read_jsonl(tmp_path / "out" / "final" / "rows.jsonl") if r["status"] == "OK"}
    assert set(rows) == {"dense", "q8_0", "q8_0_po"}
    assert rows["dense"]["prefill_one"] is True and rows["q8_0_po"]["prefill_one"] is True
    assert rows["q8_0"]["prefill_one"] is False
    assert ("--prefill-one" in rows["q8_0_po"]["argv"]) and ("--prefill-one" not in rows["q8_0"]["argv"])


def test_prefill_one_plan_is_refused_end_to_end_on_an_engine_without_the_field(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch, mode={"old_engine": True})
    arms = [dict(ARMS[0], prefill_one=True), ARMS[2]]
    assert run_main(["--plan", str(make_plan(tmp_path, engine, arms=arms, lengths=(20,)))]) == run.EXIT_ERROR
    rows = common.read_jsonl(tmp_path / "out" / "final" / "rows.jsonl")
    assert not any(r.get("status") == "OK" for r in rows)
    assert any("prefill_one" in str(r.get("reason") or "") for r in rows), rows


def test_runner_refuses_a_ruler_arm_with_prefill_one_at_plan_load(tmp_path, monkeypatch):
    # dkv-paper-eval: "--prefill-one applies to --mode kl only" (tools/dkv-paper-eval/main.cpp); refused before a GPU run
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    for po, ok in ((False, True), (True, False)):
        arms = [ARMS[0], dict(ARMS[2], prefill_one=po), ARMS[4]]
        plan = make_plan(tmp_path, engine, arms=arms, ruler_dir=tmp_path / "ruler")
        if ok:
            run.Runner(plan, prereg_config=tmp_path / "prereg.json")
        else:
            with pytest.raises(ValueError, match="prefill_one"):
                run.Runner(plan, prereg_config=tmp_path / "prereg.json")


# #188 B64-B67: the clean attention path is LLAMA_DKV_DIAG_FA_VEC=1 (DKV_STATUS fa_vec=1) with cuBLAS in f32
# (GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32, row cublas_compute); the knob alone does not prove it (an lse-carrying chunked
# prefill or an unaligned K view still takes MMA-F16), so a batched FA_VEC row must count no MMA-F16 prefill
# dispatch. The rotation of quantized KV (LLAMA_ATTN_ROT_DISABLE) shows only as the KV cache's warning.
def _path_text(active, fa_vec=False, rot_off=False):
    t = _fm_text(active, False)
    if fa_vec:
        t = t.replace(" commit=", " fa_vec=1 commit=")
    if rot_off:
        t += "\n0.03.521.279 W llama_kv_cache: attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)"
    return t


def _path_judge(env, row_extra, sfa16=False, po=None, **text):
    arm = dict(_prefill_arm(po, sfa16), env=env)
    row = dict({"status": "OK", "L": 16384, "dkv_active": int(sfa16), "prefill_one": bool(po), "cublas_compute": "",
                "fa_prefill": {"mma_f16": 8, "vec": 0, "tile": 0, "other": 0}}, **row_extra)
    return run.judge(arm, row, _path_text(int(sfa16), **text))


CLEAN_COUNTS = {"fa_prefill": {"mma_f16": 0, "vec": 8, "tile": 0, "other": 0}}


@pytest.mark.parametrize("sfa16", [False, True])
@pytest.mark.parametrize("env,row_extra,po,text,want", [
    ({}, {}, None, {}, "OK"),
    ({"LLAMA_DKV_DIAG_FA_VEC": "1"}, CLEAN_COUNTS, None, {"fa_vec": True}, "OK"),
    ({"LLAMA_DKV_DIAG_FA_VEC": "1"}, CLEAN_COUNTS, None, {}, "fa_vec_mismatch"),             # engine without the knob
    ({}, {}, None, {"fa_vec": True}, "fa_vec_mismatch"),                               # knob the arm did not ask for
    ({"LLAMA_DKV_DIAG_FA_VEC": "true"}, CLEAN_COUNTS, None, {}, "fa_vec_invalid"),
    ({"LLAMA_DKV_DIAG_FA_VEC": "1"}, {}, None, {"fa_vec": True}, "fa_path_unclean"),   # MMA-F16 ran anyway
    ({"LLAMA_DKV_DIAG_FA_VEC": "1"}, {"fa_prefill": None}, None, {"fa_vec": True}, "fa_path_unclean"),
    ({"LLAMA_DKV_DIAG_FA_VEC": "1"}, {}, True, {"fa_vec": True}, "OK"),                # prefill-one: count not proof
    ({"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}, {"cublas_compute": "f32"}, None, {}, "OK"),
    ({"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "F32"}, {"cublas_compute": "f32"}, None, {}, "OK"),   # engine lower-cases
    ({"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}, {"cublas_compute": ""}, None, {}, "cublas_mismatch"),
    ({"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}, {"cublas_compute": None}, None, {}, "cublas_mismatch"),
    ({}, {"cublas_compute": "f32"}, None, {}, "cublas_mismatch"),
    ({"LLAMA_ATTN_ROT_DISABLE": "1"}, {}, None, {"rot_off": True}, "OK"),
    ({"LLAMA_ATTN_ROT_DISABLE": "0"}, {}, None, {}, "OK"),
    ({"LLAMA_ATTN_ROT_DISABLE": "1"}, {}, None, {}, "rot_mismatch"),
    ({}, {}, None, {"rot_off": True}, "rot_mismatch"),
    ({"LLAMA_ATTN_ROT_DISABLE": "yes"}, {}, None, {}, "rot_invalid"),                # atoi("yes") = 0: stays on
])
def test_judge_refuses_a_row_whose_attention_path_is_not_the_arms(sfa16, env, row_extra, po, text, want):
    status, fields = _path_judge(env, row_extra, sfa16=sfa16, po=po, **text)
    if want == "OK":
        assert status == "OK", fields
    else:
        assert status == "REFUSED" and fields["refusal"].startswith(want), fields


def test_judge_records_whether_the_rotation_was_off():
    _, on = _path_judge({}, {})
    _, off = _path_judge({"LLAMA_ATTN_ROT_DISABLE": "1"}, {}, rot_off=True)
    assert on["attn_rot_disabled"] is False and off["attn_rot_disabled"] is True


# #188: a row read against a reference is only as clean as the reference. dkv-paper-eval stamps the reference header
# with prefill_one=1 and cublas_compute=<type> (fa_vec=1 is in the writer's DKV_STATUS); the reference must have run
# the reference arm's path.
def _ref_line(po=False, cublas="", fa_vec=False):
    t = _fm_text(0, False)
    for on, stamp in ((fa_vec, " fa_vec=1"), (po, " prefill_one=1"), (cublas, " cublas_compute=%s" % cublas)):
        if on:
            t = t.replace(" commit=", stamp + " commit=")
    return t


@pytest.mark.parametrize("ref_arm_extra,line_kw,bad", [
    ({}, {}, None),
    ({"prefill_one": True}, {"po": True}, None),
    ({"prefill_one": True}, {}, "prefill_one"),
    ({}, {"po": True}, "prefill_one"),
    ({"env": {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}}, {"cublas": "f32"}, None),
    ({"env": {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}}, {}, "cublas_compute"),
    ({}, {"cublas": "f32"}, "cublas_compute"),
    ({"env": {"LLAMA_DKV_DIAG_FA_VEC": "1"}}, {"fa_vec": True}, None),
    ({"env": {"LLAMA_DKV_DIAG_FA_VEC": "1"}}, {}, "fa_vec"),
    ({}, {"fa_vec": True}, "fa_vec"),
])
def test_kl_row_read_against_a_reference_from_another_attention_path_is_an_error(ref_arm_extra, line_kw, bad):
    ref_arm = dict({"name": "dense", "ctk": "f16", "ctv": "f16"}, **ref_arm_extra)
    row = {"dense_fallbacks": 0, "dkv_status": _fm_text(0, False), "ref_dkv_status": _ref_line(**line_kw)}
    err = run.kl_provenance_error(row, True, pin=PIN, ref_arm=ref_arm)
    assert (err is not None and bad in err) if bad else err is None, err


CLEAN_ENV = {"LLAMA_DKV_DIAG_FA_VEC": "1", "GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}   # the B67 clean path


def test_clean_path_plan_runs_end_to_end_with_a_prefill_one_reference(tmp_path, monkeypatch):
    # the B67 instrument: reference prefill-one, arms batched on FA_VEC + cuBLAS f32, q8_0 with and without rotation
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    clean = CLEAN_ENV
    arms = [dict(ARMS[0], prefill_one=True), dict(ARMS[2], env=dict(clean, LLAMA_ATTN_ROT_DISABLE="1")),
            dict(ARMS[2], name="q8_0_rot", env=dict(clean)), dict(ARMS[4], env=clean)]
    assert run_main(["--plan", str(make_plan(tmp_path, engine, arms=arms, lengths=(20,)))]) == 0
    rows = {r["arm"]: r for r in common.read_jsonl(tmp_path / "out" / "final" / "rows.jsonl") if r["status"] == "OK"}
    assert set(rows) == {"dense", "q8_0", "q8_0_rot", "sfa16"}
    assert rows["q8_0"]["attn_rot_disabled"] is True and rows["q8_0_rot"]["attn_rot_disabled"] is False
    assert all(rows[a]["cublas_compute"] == "f32" and rows[a]["fa_prefill"]["mma_f16"] == 0
               for a in ("q8_0", "q8_0_rot", "sfa16"))


def test_clean_path_plan_stops_at_a_row_that_took_mma_f16(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch, mode={"mma_arm": "sfa16"})
    clean = CLEAN_ENV
    arms = [dict(ARMS[0], prefill_one=True), dict(ARMS[4], env=clean)]
    assert run_main(["--plan", str(make_plan(tmp_path, engine, arms=arms, lengths=(20,)))]) == run.EXIT_ERROR
    rows = common.read_jsonl(tmp_path / "out" / "final" / "rows.jsonl")
    assert any("fa_path_unclean" in str(r.get("reason") or "") for r in rows), rows


def test_clean_path_plan_keeps_a_short_document_as_skip(tmp_path, monkeypatch):
    # dkv-paper-eval writes a SKIP row before any scored run: no prefill_one / fa_prefill / cublas_compute in it
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    clean = CLEAN_ENV
    arms = [dict(ARMS[0], prefill_one=True), dict(ARMS[2], env=dict(clean, LLAMA_ATTN_ROT_DISABLE="1")),
            dict(ARMS[2], name="q8_0_po", prefill_one=True)]
    assert run_main(["--plan", str(make_plan(tmp_path, engine, arms=arms, lengths=(20,)))]) == 0   # b2 has 10 tokens
    rows = common.read_jsonl(tmp_path / "out" / "final" / "rows.jsonl")
    assert {r["status"] for r in rows if r["doc"] == "b2"} == {"SKIP"}
    assert {r["status"] for r in rows if r["doc"] == "b1"} == {"OK"}


# #188: a plan whose arm is moved to another attention path and resumed in the same out_dir must not keep the old
# path's rows as done (the float_matmul resume rule, #200, for every path switch).
@pytest.mark.parametrize("flip", ["prefill_one", "fa_vec", "cublas", "rot"])
def test_runner_resume_refuses_rows_from_another_attention_path(tmp_path, monkeypatch, flip):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    clean = CLEAN_ENV
    arms = [dict(ARMS[0], prefill_one=True), dict(ARMS[2], env=dict(clean, LLAMA_ATTN_ROT_DISABLE="1"))]
    plan = make_plan(tmp_path, engine, arms=arms, lengths=(20,))
    assert run_main(["--plan", str(plan)]) == 0
    p = json.loads(Path(plan).read_text(encoding="utf-8"))
    q8 = p["arms"][1]
    if flip == "prefill_one":
        q8["prefill_one"] = True
    elif flip == "fa_vec":
        q8["env"].pop("LLAMA_DKV_DIAG_FA_VEC")
    elif flip == "cublas":
        q8["env"].pop("GGML_CUDA_CUBLAS_COMPUTE_TYPE")
    else:   # the f16 reference: the cache warns (and the row records it) whatever the KV type
        p["arms"][0]["env"] = {"LLAMA_ATTN_ROT_DISABLE": "1"}
    Path(plan).write_text(json.dumps(p), encoding="utf-8")
    calls.unlink()
    with pytest.raises(ValueError, match="another attention path"):
        run_main(["--plan", str(plan)])
    assert not calls.exists()


def test_runner_resume_on_the_same_attention_path_still_resumes(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    clean = CLEAN_ENV
    arms = [dict(ARMS[0], prefill_one=True), dict(ARMS[2], env=dict(clean, LLAMA_ATTN_ROT_DISABLE="1"))]
    plan = make_plan(tmp_path, engine, arms=arms, lengths=(20,))
    assert run_main(["--plan", str(plan)]) == 0
    calls.unlink()
    assert run_main(["--plan", str(plan)]) == 0
    assert not calls.exists()   # every row was done


@pytest.mark.parametrize("env", [{"LLAMA_DKV_DIAG_FA_VEC": "1"}, {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}])
def test_runner_refuses_a_ruler_arm_on_a_path_generate_mode_cannot_prove(tmp_path, monkeypatch, env):
    # dkv-paper-eval --mode generate rows carry no fa_prefill / cublas_compute (tools/dkv-paper-eval/main.cpp)
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    arms = [ARMS[0], dict(ARMS[2], env=dict(ARMS[2]["env"], **env)), ARMS[4]]
    plan = make_plan(tmp_path, engine, arms=arms, ruler_dir=tmp_path / "ruler")
    with pytest.raises(ValueError, match="generate mode"):
        run.Runner(plan, prereg_config=tmp_path / "prereg.json")


# Review of the attention-path refusals (code-review + scrutinize, #188): the plan values are checked before a GPU
# run, an arm's name carries its rotation (q8_0 = rotation off, the primary bar; q8_0_rot = the upstream default),
# a batched FA_VEC dense row must show the VEC kernel ran, no inherited GGML_* / LLAMA_* switch reaches an arm, and a
# row from before the rotation proof is named as such on resume.
@pytest.mark.parametrize("key,bad", [("LLAMA_DKV_DIAG_FA_VEC", "2"), ("LLAMA_DKV_DIAG_FA_VEC", True),
                                     ("LLAMA_ATTN_ROT_DISABLE", "yes"), ("GGML_CUDA_CUBLAS_COMPUTE_TYPE", "fp33"),
                                     ("GGML_CUDA_CUBLAS_COMPUTE_TYPE", "")])
def test_check_arm_refuses_a_path_switch_value_the_engine_would_ignore(key, bad):
    env = {key: bad}
    if key != "LLAMA_ATTN_ROT_DISABLE":
        env["LLAMA_ATTN_ROT_DISABLE"] = "1"
    with pytest.raises(ValueError, match=key):
        run.check_arm({"name": "q8_0", "ctk": "q8_0", "ctv": "q8_0", "env": env})


@pytest.mark.parametrize("value", ["f32", "FP32", "f16", "fp16", "bf16", "auto"])
def test_check_arm_takes_every_cublas_type_ggml_accepts(value):
    run.check_arm({"name": "dense", "ctk": "f16", "ctv": "f16", "env": {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": value}})


@pytest.mark.parametrize("name,env,ok", [
    ("q8_0", {"LLAMA_ATTN_ROT_DISABLE": "1"}, True),
    ("q8_0", {}, False),                                   # would run rotated under the plain q8_0 label
    ("q8_0", {"LLAMA_ATTN_ROT_DISABLE": "0"}, False),
    ("q8_0_rot", {}, True), ("q8_0_rot", {"LLAMA_ATTN_ROT_DISABLE": "0"}, True),
    ("q8_0_rot", {"LLAMA_ATTN_ROT_DISABLE": "1"}, False),
    ("q8_0_po", {"LLAMA_ATTN_ROT_DISABLE": "1"}, True), ("q8_0_rot_po", {}, True),
    ("q4_0", {}, False), ("q4_0", {"LLAMA_ATTN_ROT_DISABLE": "1"}, True),
    ("bf16_po", {}, True),                                 # not quantized: the rotation never applies
])
def test_check_arm_binds_a_quantized_arms_name_to_its_rotation(name, env, ok):
    t = name.split("_rot")[0].rsplit("_po", 1)[0]
    arm = {"name": name, "ctk": t, "ctv": t, "env": env}
    if ok:
        run.check_arm(arm)
    else:
        with pytest.raises(ValueError, match="rot"):
            run.check_arm(arm)


def test_judge_refuses_a_batched_fa_vec_dense_row_where_no_vec_dispatch_ran():
    # -fa off (or a build without the CUDA FA path) counts nothing at all: mma_f16 == 0 is not proof of VEC
    zero = {"fa_prefill": {"mma_f16": 0, "vec": 0, "tile": 0, "other": 0}}
    status, fields = _path_judge({"LLAMA_DKV_DIAG_FA_VEC": "1"}, zero, fa_vec=True)
    assert status == "REFUSED" and fields["refusal"].startswith("fa_path_unclean"), fields


@pytest.mark.parametrize("name", ["GGML_CUDA_FORCE_MMQ", "GGML_CUDA_FORCE_CUBLAS", "LLAMA_ARG_FLASH_ATTN",
                                  "LLAMA_ARG_N_GPU_LAYERS"])
def test_arm_env_strips_every_inherited_ggml_and_llama_switch(monkeypatch, name):
    monkeypatch.setenv(name, "1")
    env, _ = run.arm_env({"name": "dense", "ctk": "f16", "ctv": "f16"}, "1")
    assert name not in env


def test_runner_resume_names_a_row_from_before_the_rotation_proof(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = make_plan(tmp_path, engine, arms=ARMS[:1] + ARMS[2:3], lengths=(20,))
    assert run_main(["--plan", str(plan)]) == 0
    _rewrite_rows(tmp_path / "out" / "final" / "rows.jsonl", lambda r: r.pop("attn_rot_disabled", None))
    calls.unlink()
    with pytest.raises(ValueError, match="predates the rotation proof"):
        run_main(["--plan", str(plan)])
    assert not calls.exists()


# #188 advisor after B69: the selection budget is the budget run's independent variable, so an SFA16 row must prove
# it. The engine prints one DKV_DIAG line per context (LLAMA_DKV_DIAG=1 or any diag knob) with the values read back
# from the core: sel_mode=default|count|all and sel_units=K (dkv-policy.h format_diag_line); a clamped request
# carries clamp=. An SFA16 row with no DKV_DIAG line cannot prove its budget.
def _sel_text(diag):
    t = _fm_text(1, False).replace(DEFAULT_DIAG, "")
    return t + ("\n" + diag if diag else "")


DIAG = "DKV_DIAG active=1 umax_fix=1 sel_units=%s sel_mode=%s ring_units=1056 prefill=refined counters=1 ecc=0 commit=%s"
CTRL_DIAG = DIAG % (1056, "count", PIN_SHORT) + " ctrl=%s"   # #227 D6: the controller alone


@pytest.mark.parametrize("sel,diag,want", [
    (None, CTRL_DIAG % CTRL_DEFAULT, "OK"),   # #227 D6: the default
    (None, DIAG % (128, "default", PIN_SHORT), "sel_mismatch"),     # an engine before D6 ran the fixed K
    ("all", DIAG % (1056, "all", PIN_SHORT), "OK"),
    ("384", DIAG % (384, "count", PIN_SHORT), "OK"),
    (384, DIAG % (384, "count", PIN_SHORT), "OK"),
    ("384", DIAG % (128, "default", PIN_SHORT), "sel_mismatch"),     # an engine that ignored the knob
    (None, DIAG % (1056, "all", PIN_SHORT), "sel_mismatch"),         # a knob the arm did not ask for
    ("384", DIAG % (512, "count", PIN_SHORT), "sel_mismatch"),
    ("4096", DIAG % (1056, "count", PIN_SHORT) + " clamp=sel_units:4096->1056", "sel_mismatch"),
    ("all", None, "sel_unproven"),
])
def test_judge_refuses_an_sfa16_row_whose_selection_budget_is_not_the_arms(sel, diag, want):
    arm = {"name": "sfa16", "sfa16": True, "env": {} if sel is None else {"LLAMA_DKV_DIAG_SEL_UNITS": sel}}
    status, fields = run.judge(arm, {"status": "OK", "L": 16384, "dkv_active": 1}, _sel_text(diag))
    if want == "OK":
        assert status == "OK", fields
    else:
        assert status == "REFUSED" and fields["refusal"].startswith(want), fields


def test_judge_refuses_a_default_sfa16_row_that_fell_back_to_the_fixed_k():
    # #239: the default controller's ring did not fit VRAM, so the engine ran the fixed K: not a controller row
    arm = {"name": "sfa16", "sfa16": True, "env": {}}
    text = _sel_text(DIAG % (128, "default", PIN_SHORT)).replace(" commit=", " ctrl_fallback=fixed_k commit=", 1)
    assert "DKV_STATUS" in text.split("ctrl_fallback=")[0].rsplit("\n", 1)[-1]
    status, fields = run.judge(arm, {"status": "OK", "L": 16384, "dkv_active": 1}, text)
    assert status == "REFUSED" and fields["refusal"] == "ctrl_fallback:fixed_k", fields


def test_judge_records_the_sfa16_rows_budget():
    arm = {"name": "sfa16", "sfa16": True, "env": {"LLAMA_DKV_DIAG_SEL_UNITS": "384"}}
    _, fields = run.judge(arm, {"status": "OK", "L": 16384, "dkv_active": 1}, _sel_text(DIAG % (384, "count", PIN_SHORT)))
    assert fields["sel_mode"] == "count" and fields["sel_units"] == 384


def test_judge_needs_vec_dispatches_on_a_batched_fa_vec_sfa16_row_too():
    # B66/B67: batched SFA16 under FA_VEC counts its dense-dispatch prefill (vec 248 at 16385), so 0/0 is FA off
    arm = {"name": "sfa16", "sfa16": True, "env": {"LLAMA_DKV_DIAG_FA_VEC": "1"}}
    row = {"status": "OK", "L": 16384, "dkv_active": 1, "prefill_one": False, "cublas_compute": "",
           "fa_prefill": {"mma_f16": 0, "vec": 0, "tile": 0, "other": 0}}
    text = _sel_text(CTRL_DIAG % CTRL_DEFAULT).replace(" commit=", " fa_vec=1 commit=", 1)
    status, fields = run.judge(arm, row, text)
    assert status == "REFUSED" and fields["refusal"].startswith("fa_path_unclean"), fields


@pytest.mark.parametrize("bad", ["128x", "-1", "ALL", ""])
def test_check_arm_refuses_a_selection_budget_the_engine_would_ignore(bad):
    with pytest.raises(ValueError, match="SEL_UNITS"):
        run.check_arm({"name": "sfa16", "sfa16": True, "env": {"LLAMA_DKV_DIAG_SEL_UNITS": bad}})


def test_runner_sets_llama_dkv_diag_on_sfa16_arms_only():
    env, recorded = run.arm_env({"name": "sfa16", "sfa16": True}, "1")
    assert env["LLAMA_DKV_DIAG"] == "1" and recorded["LLAMA_DKV_DIAG"] == "1"
    env, _ = run.arm_env({"name": "dense", "ctk": "f16", "ctv": "f16"}, "1")
    assert "LLAMA_DKV_DIAG" not in env


@pytest.mark.parametrize("mode,want", [({}, 0), ({"ignore_sel": True}, run.EXIT_ERROR), ({"no_diag": True}, run.EXIT_ERROR)])
def test_budget_plan_end_to_end(tmp_path, monkeypatch, mode, want):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch, mode=mode)
    arms = [ARMS[0], dict(ARMS[4], name="sfa16_sel384", env={"LLAMA_DKV_DIAG_SEL_UNITS": "384"})]
    assert run_main(["--plan", str(make_plan(tmp_path, engine, arms=arms, lengths=(20,)))]) == want
    rows = [r for r in common.read_jsonl(tmp_path / "out" / "final" / "rows.jsonl") if r["arm"] == "sfa16_sel384"]
    if want == 0:
        assert rows and all(r["sel_mode"] == "count" and r["sel_units"] == 384 for r in rows if r["status"] == "OK")
    else:
        assert any("sel_" in str(r.get("reason") or "") for r in rows), rows


# Review of the selection-budget proof: a resume re-checks it like the attention path (the DKV_DIAG line is kept in
# the row), rows from before the proof are named, and the value check matches the engine's parser (ASCII digits,
# at most 2^24, "all" exactly).
def _sel_plan(tmp_path, engine, sel):
    arms = [ARMS[0], dict(ARMS[4], name="sfa16_b", env={"LLAMA_DKV_DIAG_SEL_UNITS": sel})]
    return make_plan(tmp_path, engine, arms=arms, lengths=(20,))


def test_runner_resume_refuses_an_sfa16_row_from_another_budget(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = _sel_plan(tmp_path, engine, "384")
    assert run_main(["--plan", str(plan)]) == 0
    p = json.loads(Path(plan).read_text(encoding="utf-8"))
    p["arms"][1]["env"]["LLAMA_DKV_DIAG_SEL_UNITS"] = "512"
    Path(plan).write_text(json.dumps(p), encoding="utf-8")
    calls.unlink()
    with pytest.raises(ValueError, match="sel_mismatch"):
        run_main(["--plan", str(plan)])
    assert not calls.exists()


def test_runner_resume_names_an_sfa16_row_from_before_the_budget_proof(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = _sel_plan(tmp_path, engine, "384")
    assert run_main(["--plan", str(plan)]) == 0
    _rewrite_rows(tmp_path / "out" / "final" / "rows.jsonl", lambda r: r.pop("dkv_diag_text", None))
    calls.unlink()
    with pytest.raises(ValueError, match="predates the budget proof"):
        run_main(["--plan", str(plan)])
    assert not calls.exists()


def test_runner_resume_on_the_same_budget_still_resumes(tmp_path, monkeypatch):
    engine, calls = make_engine(tmp_path, monkeypatch=monkeypatch)
    plan = _sel_plan(tmp_path, engine, "384")
    assert run_main(["--plan", str(plan)]) == 0
    calls.unlink()
    assert run_main(["--plan", str(plan)]) == 0
    assert not calls.exists()


@pytest.mark.parametrize("bad", ["\u00b3", "16777217", "+384", " 384"])
def test_check_arm_refuses_a_budget_the_engine_parser_rejects(bad):
    with pytest.raises(ValueError, match="SEL_UNITS"):
        run.check_arm({"name": "sfa16", "sfa16": True, "env": {"LLAMA_DKV_DIAG_SEL_UNITS": bad}})


@pytest.mark.parametrize("ok", ["0", "0384", "16777216", "all"])
def test_check_arm_takes_a_budget_the_engine_parser_accepts(ok):
    run.check_arm({"name": "sfa16", "sfa16": True, "env": {"LLAMA_DKV_DIAG_SEL_UNITS": ok}})


def test_judge_takes_a_zero_padded_count_as_the_engine_reads_it():
    arm = {"name": "sfa16", "sfa16": True, "env": {"LLAMA_DKV_DIAG_SEL_UNITS": "0384"}}
    status, fields = run.judge(arm, {"status": "OK", "L": 16384, "dkv_active": 1}, _sel_text(DIAG % (384, "count", PIN_SHORT)))
    assert status == "OK", fields



def _sfa16_env(**extra):
    """ARMS[:5] with ``extra`` added to every SFA16 arm's env."""
    return [dict(a, env=dict(a.get("env") or {}, **extra)) if a.get("sfa16") else a for a in ARMS[:5]]


# #188: a knob that leaves no stamp in the row would make two rows that ran differently look alike; HIST_CAP must be a
# plain positive integer (the engine's atoll keeps its default on "abc"/"0"/"-5" and reads "1e5" as a cap of 1;
# " 131072" is refused for a strict, engine-independent spelling)
@pytest.mark.parametrize("env,match", [({k: "1"}, "no row proves") for k in (
    "LLAMA_DKV_DIAG_ROT_V_UNQUANT", "LLAMA_DKV_REFINE", "LLAMA_DKV_NO_REUSE", "LLAMA_DKV_ECC_S1", "LLAMA_DKV_SFA16",
    "LLAMA_DKV_DIAG")] + [({"LLAMA_DKV_HIST_CAP": v}, "LLAMA_DKV_HIST_CAP") for v in ("abc", "0", "-5", " 131072", "1e5")])
def test_check_arm_refuses_a_knob_no_row_proves(env, match):
    with pytest.raises(ValueError, match=match):
        run.check_arm({"name": "sfa16", "sfa16": True, "env": env})

def test_runner_accepts_every_knob_a_row_proves(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    valid = {"LLAMA_DKV_HIST_CAP": "131072", "LLAMA_DKV_DIAG_SEL_UNITS": "all", "LLAMA_DKV_DIAG_PREFILL": "refined",
             "LLAMA_DKV_PREFILL": "refined", "LLAMA_DKV_DIAG_TAIL_KEEP": "1024", "LLAMA_DKV_DIAG_SINK": "64",
             "LLAMA_DKV_DIAG_FLOAT_MATMUL": "0"}   # 1 on one arm only is refused: one matmul path per plan
    # LLAMA_DKV_SEL_RULE is refused beside DIAG_SEL_UNITS, so it rides its own arm (#227)
    # LLAMA_DKV_SEL_CTRL needs a unit count beside DIAG_SEL_UNITS ("all" here), so it rides its own arm (#227 D6)
    ok = {k: valid.get(k, "1") for k in run.PROVEN_KNOBS if k not in ("LLAMA_DKV_SEL_RULE", "LLAMA_DKV_SEL_CTRL")}
    assert len(ok) == 10 and len(run.PROVEN_KNOBS) == 12
    arms = _sfa16_env(**ok) + [dict(ARMS[4], name="sfa16_rule", env=dict(ARMS[4].get("env") or {},
                                                                        LLAMA_DKV_SEL_RULE="252,0.85")),
                               dict(ARMS[4], name="sfa16_cov", env=dict(ARMS[4].get("env") or {},
                                                                       LLAMA_DKV_SEL_CTRL="0.92,0,0.5717,0.9"))]
    run.Runner(make_plan(tmp_path, engine, arms=arms), prereg_config=tmp_path / "prereg.json")


def test_clean_path_plan_proves_an_applied_hist_cap(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    arms = [dict(ARMS[0], prefill_one=True), dict(ARMS[4], env=dict(CLEAN_ENV, LLAMA_DKV_HIST_CAP="131072"))]
    assert run_main(["--plan", str(make_plan(tmp_path, engine, arms=arms, lengths=(20,)))]) == 0
    rows = [r for r in common.read_jsonl(tmp_path / "out" / "final" / "rows.jsonl") if r["arm"] == "sfa16"]
    assert any(r["status"] == "OK" for r in rows) and not any(r["status"] in ("REFUSED", "ERROR") for r in rows), rows


def test_clean_path_plan_stops_at_a_row_whose_hist_cap_the_engine_ignored(tmp_path, monkeypatch):
    # #188 B66: above the history cap the chunked prefill forces MMA-F16; the cap is half of the clean path
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch, mode={"fake_hist_cap": 4})   # below L: not applied
    arms = [dict(ARMS[0], prefill_one=True), dict(ARMS[4], env=dict(CLEAN_ENV, LLAMA_DKV_HIST_CAP="131072"))]
    assert run_main(["--plan", str(make_plan(tmp_path, engine, arms=arms, lengths=(20,)))]) == run.EXIT_ERROR
    rows = common.read_jsonl(tmp_path / "out" / "final" / "rows.jsonl")
    assert any("hist_cap_mismatch" in str(r.get("reason") or "") for r in rows), rows


@pytest.mark.parametrize("printed,L,want", [("131072", 65537, None), ("65792", 65537, None), ("16896", 16385, None),
                                            ("32768", 65537, "hist_cap_mismatch"), ("262144", 65537, "hist_cap_mismatch"),
                                            ("0", 20, "hist_cap_mismatch")])
def test_hist_cap_mismatch_reads_the_cap_the_engine_applied(printed, L, want):
    # applied: the cap itself, or below it the context's own history rows (>= L); anything else is the default
    arm = {"name": "sfa16", "sfa16": True, "env": {"LLAMA_DKV_HIST_CAP": "131072"}}
    lines = [{"active": 1, "hist_cap": int(printed)}]   # parse_dkv_status gives ints
    got = run.hist_cap_mismatch(arm, {"L": L}, lines)
    assert (got is None) if want is None else (want in (got or "")), got


@pytest.mark.parametrize("printed,L,want", [("32768", 65537, None), ("16896", 16385, None),
                                            ("131072", 65537, "hist_cap_mismatch"), (None, 16385, "hist_cap_mismatch")])
def test_hist_cap_mismatch_holds_an_arm_without_the_knob_to_the_default_cap(printed, L, want):
    # a row written under HIST_CAP=131072 must not pass as a default-cap row after the plan drops the knob (resume)
    line = {"active": 1} if printed is None else {"active": 1, "hist_cap": int(printed)}
    got = run.hist_cap_mismatch({"name": "sfa16", "sfa16": True}, {"L": L}, [{"active": 0, "hist_cap": 0}, line])
    assert (got is None) if want is None else (want in (got or "")), got


# #227 LLAMA_DKV_SEL_RULE=a,p[,lo]: the refine count follows the context. The engine's DKV_DIAG line says
# sel_mode=count (the device mode), sel_units=<the cap> and rule=<the knob as typed>; the row must prove it.
RULE_DIAG = DIAG % (1476, "count", PIN_SHORT) + " rule=%s"


@pytest.mark.parametrize("rule,line_rule,want", [
    ("252,0.85", "252,0.85", "OK"),
    ("252,0.85,64", "252,0.85,64", "OK"),
    ("252.0,0.850", "252.0,0.850", "OK"),                  # echoed as typed
    ("252.0000001,0", "252,0", "sel_mismatch"),            # review D2: %g printed these alike; K differs (253 vs 252)
    ("252,0.85", "252,0.9", "sel_mismatch"),
    ("252,0.85,64", "252,0.85", "sel_mismatch"),
])
def test_judge_proves_an_sfa16_rows_budget_rule(rule, line_rule, want):
    arm = {"name": "sfa16_rule", "sfa16": True, "env": {"LLAMA_DKV_SEL_RULE": rule}}
    status, fields = run.judge(arm, {"status": "OK", "L": 16384, "dkv_active": 1}, _sel_text(RULE_DIAG % line_rule))
    if want == "OK":
        assert status == "OK" and fields["sel_mode"] == "count" and fields["sel_rule"] == line_rule, fields
    else:
        assert status == "REFUSED" and fields["refusal"].startswith(want), fields


def test_judge_refuses_a_rule_row_that_ran_a_count_and_the_reverse():
    rule_arm = {"name": "sfa16_rule", "sfa16": True, "env": {"LLAMA_DKV_SEL_RULE": "252,0.85"}}
    status, fields = run.judge(rule_arm, {"status": "OK", "L": 16384, "dkv_active": 1},
                               _sel_text(DIAG % (1476, "count", PIN_SHORT)))
    assert status == "REFUSED" and fields["refusal"].startswith("sel_mismatch"), fields
    count_arm = {"name": "sfa16_b", "sfa16": True, "env": {"LLAMA_DKV_DIAG_SEL_UNITS": "1476"}}
    status, fields = run.judge(count_arm, {"status": "OK", "L": 16384, "dkv_active": 1},
                               _sel_text(RULE_DIAG % "252,0.85"))
    assert status == "REFUSED" and fields["refusal"].startswith("sel_mismatch"), fields


def test_judge_refuses_a_rule_whose_floor_no_head_can_hold():
    # review D3: lo above the units a head holds -> the engine runs no rule and its line says sel_mode=default
    arm = {"name": "sfa16_rule", "sfa16": True, "env": {"LLAMA_DKV_SEL_RULE": "1,0,100000"}}
    status, fields = run.judge(arm, {"status": "OK", "L": 16384, "dkv_active": 1},
                               _sel_text(DIAG % (128, "default", PIN_SHORT) + " rule=1,0,100000"))
    assert status == "REFUSED" and fields["refusal"].startswith("sel_mismatch"), fields


@pytest.mark.parametrize("bad", ["", "252", "abc,1", "-1,0.5", "0,0.5", "252,-0.1", "252,2.5", "252,0.85,-1",
                                 "252,0.85,1,2", "252,0.85x", "252,,1", "1e3,0.5", "252,0.85, 1",
                                 "2,2.0000000000000001", "1,0.12345678901234",   # review D1: mantissa > 2^40
                                 "0." + "0" * 309 + "1,1"])   # the engine's 10^frac overflows to inf -> a = 0
def test_check_arm_refuses_a_rule_the_engine_parser_rejects(bad):
    with pytest.raises(ValueError, match=r"SEL_RULE=.* is not a,p\[,lo\]"):
        run.check_arm({"name": "sfa16", "sfa16": True, "env": {"LLAMA_DKV_SEL_RULE": bad}})


# #227 D6 LLAMA_DKV_SEL_CTRL=tau,gamma,m0,alpha: the refine-count controller. It is the engine default when no selection
# variable is present (CTRL_DEFAULT); "off" restores the fixed K (sel_mode=default, no ctrl=). The DKV_DIAG line
# echoes the setting as ctrl=<as typed>; the row must prove it.
@pytest.mark.parametrize("env,diag,want", [
    ({}, CTRL_DIAG % CTRL_DEFAULT, "OK"),
    ({}, CTRL_DIAG % "0.92,0,0.5717,0.9", "sel_mismatch"),
    ({}, DIAG % (1056, "count", PIN_SHORT), "sel_mismatch"),                          # a count, not the controller
    ({"LLAMA_DKV_SEL_CTRL": "off"}, DIAG % (128, "default", PIN_SHORT), "OK"),
    ({"LLAMA_DKV_SEL_CTRL": "off"}, CTRL_DIAG % CTRL_DEFAULT, "sel_mismatch"),
    ({"LLAMA_DKV_SEL_CTRL": "0.92,0,0.5717,0.9"}, CTRL_DIAG % "0.92,0,0.5717,0.9", "OK"),
    ({"LLAMA_DKV_SEL_CTRL": "0.92,0,0.5717,0.9"}, DIAG % (128, "default", PIN_SHORT), "sel_mismatch"),   # ignored
    ({"LLAMA_DKV_SEL_CTRL": "0.92,0,0.5717,0.9", "LLAMA_DKV_DIAG_SEL_UNITS": "1728"},
     DIAG % (1728, "count", PIN_SHORT) + " ctrl=0.92,0,0.5717,0.9", "OK"),            # D1: the controller in a set ring
    ({"LLAMA_DKV_DIAG_SEL_UNITS": "384"}, DIAG % (384, "count", PIN_SHORT), "OK"),    # a count: no default controller
    ({"LLAMA_DKV_DIAG_SEL_UNITS": "384"}, DIAG % (384, "count", PIN_SHORT) + " ctrl=" + CTRL_DEFAULT, "sel_mismatch"),
    ({"LLAMA_DKV_SEL_RULE": "252,0.85"}, RULE_DIAG % "252,0.85", "OK"),               # a rule: no default controller
])
def test_judge_proves_an_sfa16_rows_refine_controller(env, diag, want):
    arm = {"name": "sfa16", "sfa16": True, "env": env}
    run.check_arm(arm)
    status, fields = run.judge(arm, {"status": "OK", "L": 16384, "dkv_active": 1}, _sel_text(diag))
    if want == "OK":
        assert status == "OK", fields
    else:
        assert status == "REFUSED" and fields["refusal"].startswith(want), fields


def test_judge_records_the_sfa16_rows_controller_setting():
    _, fields = run.judge({"name": "sfa16", "sfa16": True}, {"status": "OK", "L": 16384, "dkv_active": 1},
                          _sel_text(CTRL_DIAG % CTRL_DEFAULT))
    assert fields["sel_ctrl"] == CTRL_DEFAULT and fields["sel_mode"] == "count", fields


@pytest.mark.parametrize("bad", ["", "OFF", "0.92", "0.92,1.79,0.5717", "0.92,1.79,0.5717,0.9,1", "a,b,c,d",
                                 "0.92,1.79,0.5717,0.9 ", "1e-1,1,1,1",
                                 # dkv-policy.h ranges: tau (0,1], gamma [0,4], m0 (0,1], alpha [0,1); alone tau < 1
                                 "1,1.79,0.5717,0.9", "0,1.79,0.5717,0.9", "0.92,4.5,0.5717,0.9", "0.92,1.79,0,0.9",
                                 "0.92,1.79,1.5,0.9", "0.92,1.79,0.5717,1", "0.92,1.79,0.5717,0.12345678901234"])
def test_check_arm_refuses_a_controller_setting_the_engine_parser_rejects(bad):
    with pytest.raises(ValueError, match="SEL_CTRL="):
        run.check_arm({"name": "sfa16", "sfa16": True, "env": {"LLAMA_DKV_SEL_CTRL": bad}})


@pytest.mark.parametrize("units,ok", [("1728", True), ("all", False), ("0", False)])
def test_check_arm_takes_tau_1_and_needs_a_unit_count_beside_sel_units(units, ok):
    # D1 diagnostic path: under a SEL_UNITS ring tau may be 1; the engine needs a positive count there, not "all"
    arm = {"name": "sfa16", "sfa16": True, "env": {"LLAMA_DKV_SEL_CTRL": "1,1.79,0.5717,0.9",
                                                    "LLAMA_DKV_DIAG_SEL_UNITS": units}}
    if ok:
        run.check_arm(arm)
    else:
        with pytest.raises(ValueError, match="SEL_CTRL"):
            run.check_arm(arm)


def test_check_arm_refuses_the_controller_beside_a_rule():
    with pytest.raises(ValueError, match="SEL_CTRL.* beside "):
        run.check_arm({"name": "sfa16", "sfa16": True,
                       "env": {"LLAMA_DKV_SEL_CTRL": CTRL_DEFAULT, "LLAMA_DKV_SEL_RULE": "252,0.85"}})


def test_check_arm_refuses_a_rule_beside_a_count():
    with pytest.raises(ValueError, match="SEL_RULE.* beside "):
        run.check_arm({"name": "sfa16", "sfa16": True,
                       "env": {"LLAMA_DKV_SEL_RULE": "252,0.85", "LLAMA_DKV_DIAG_SEL_UNITS": "384"}})


@pytest.mark.parametrize("ok", ["252,0.85", "300,0,64", "1,2", ".5,0.85", "252,0",
                                "1,0.1234567890123"])
def test_check_arm_takes_a_rule_the_engine_parser_accepts(ok):
    run.check_arm({"name": "sfa16", "sfa16": True, "env": {"LLAMA_DKV_SEL_RULE": ok}})


def test_budget_rule_plan_end_to_end(tmp_path, monkeypatch):
    engine, _ = make_engine(tmp_path, monkeypatch=monkeypatch)
    arms = [ARMS[0], dict(ARMS[4], name="sfa16_rule", env={"LLAMA_DKV_SEL_RULE": "252,0.85"})]
    assert run_main(["--plan", str(make_plan(tmp_path, engine, arms=arms, lengths=(20,)))]) == 0
    rows = [r for r in common.read_jsonl(tmp_path / "out" / "final" / "rows.jsonl") if r["arm"] == "sfa16_rule"]
    assert rows and all(r["sel_mode"] == "count" and r["sel_rule"] == "252,0.85" for r in rows if r["status"] == "OK")
