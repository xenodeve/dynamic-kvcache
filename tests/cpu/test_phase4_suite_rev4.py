"""Phase 4 suite rev 4: must-fail tests for the measurement-stack bugs of the 2026-12-10 hunt.

Each test pins the behaviour the fix must produce; against the rev 3 import (#180) every one is red.
The suite is imported from ``phase4/run_vm_suite.py`` and driven on CPU with synthetic run states, the
way ``rescore_phase4.py`` drives it. Ported from the hunt's ``n4/test_gates.py``.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import tarfile
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PHASE4 = ROOT / "phase4"
# The engine commit the aggregator expects (pin.json fork_commit), as a row stamps it.
PIN_COMMIT = json.loads((ROOT / "third_party" / "llama.cpp-dkv" / "pin.json").read_text(encoding="utf-8"))["fork_commit"]
PINNED = PIN_COMMIT[:9]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load("phase4_run_vm_suite", PHASE4 / "run_vm_suite.py")


def make_state(**extra):
    state = {"schema": M.SCHEMA, "suite_rev": M.SUITE_REV, "cut": False, "cut_reason": None,
             "notes": [], "results": {}, "gates": {}}
    state.update(extra)
    return state


def make_suite(model_id: str, state: dict, out: Path):
    """A Suite with the attributes ``__init__`` would set, without touching a GPU or a binary."""
    obj = M.Suite.__new__(M.Suite)
    obj.model_id = model_id
    obj.cfg = M.MODEL_CONFIGS[model_id]
    obj.state = state
    obj.out = out
    out.mkdir(parents=True, exist_ok=True)
    obj.logs = out / "logs"
    obj.state_path = out / "run_state.json"
    obj.build_dir = Path("X:/unused")
    obj.gguf = state.get("gguf") or "X:/unused.gguf"
    obj.ladder_ppl_tokens = None
    obj.args = types.SimpleNamespace(seed=1, bench_repeats=1, max_depth=None, eval_bin=None, bench_bin=None,
                                     completion_bin=None, batched_bin=None, steps="", fresh=False,
                                     cmd_timeout_s=0.0, dry_run=False, allow_unverified_g8=False)
    obj.start_time = time.time()
    obj.deadline = obj.start_time + 3600.0
    obj._log_lock = threading.Lock()
    obj._shutdown = False
    obj._shutdown_reason = None
    obj.exit_code = 0
    obj.smoke_method = None
    obj.help = {}
    obj.bins = {"eval": None, "bench": None, "completion": None, "batched": None, "server": None}
    obj.eval_ctk = False
    obj.eval_ctk_flag = None
    obj.eval_ctv_flag = None
    return obj


def make_res(rc=0, stdout="", stderr="", error=None, timed_out=False, cut=False):
    res = M.CmdResult()
    res.rc, res.stdout, res.stderr, res.error, res.timed_out, res.cut = rc, stdout, stderr, error, timed_out, cut
    res.argv = ["x"]
    return res


def smoke_rec(sha="a" * 64, active=1, swa=0, status="OK", kv=None):
    return {"step": "smoke", "status": status, "sha": sha, "swa_intercepts": swa, "dkv_active": active,
            "smoke_kv_type": kv, "smoke_text": "t", "engine_commit": PINNED}


def passing_smoke(state):
    for k in M.SMOKE_KEYS:
        dense = k.startswith("smoke:dense")
        state["results"][k] = smoke_rec(active=0 if dense else 1,
                                        kv=("f32" if k.endswith("f32") else M.SFA16_KV_TYPE)
                                        if hasattr(M, "SFA16_KV_TYPE") else None)
    return state


# M1: G10 ("1M curve complete") must not pass on stations that failed.
@pytest.mark.parametrize("status", ["OOM", "ERROR", "TIMEOUT"])
def test_m1_g10_does_not_count_failed_stations(tmp_path, status):
    lengths = [int(x) for x in M.MODEL_CONFIGS["D3"]["ladder_lengths"]]
    state = make_state()
    for L in lengths:
        key = "ladder:sfa16:%d" % L
        state["results"][key] = {"step": "ladder", "mode": "sfa16", "length": L, "status": status, "rows": [],
                                 "key": key, "needles": 4, "ppl_tokens": 4096, "peak_vram_mib": None}
    s = make_suite("D3", state, tmp_path)
    g10 = s.evaluate_gates()["G10"]
    assert "gate evaluation error" not in (g10.get("detail") or "")
    assert g10.get("status") != "pass", g10
    complete = s.curve_rows_and_info()[1].get("complete_lengths") or []
    assert complete == [], complete


# M2: every plan must hand the suite its own deadline, shorter than the stage budget.
def test_m2_every_plan_passes_the_suite_its_budget():
    plans = sorted((PHASE4 / "plans").glob("plan-*.json"))
    assert plans
    missing = []
    for p in plans:
        data = json.loads(p.read_text(encoding="utf-8"))
        # plan-w3-b1d (dense control) runs llama-bench directly and has no suite stage.
        suite = [st for st in data.get("stages") or [] if "run_vm_suite.py" in (st.get("cmd") or "")]
        for st in suite:
            if "--max-minutes" not in st["cmd"]:
                missing.append(p.name)
                continue
            mm = float(st["cmd"].split("--max-minutes", 1)[1].split()[0])
            assert mm < float(st["budget_min"]), (p.name, mm, st["budget_min"])
    assert missing == [], missing


# M3: a FAIL_CLOSED recorded by an older suite revision must not abort this one or be re-stamped as current.
def test_m3_stale_fail_closed_is_not_honoured(tmp_path):
    assert M.SUITE_REV > 2
    state = make_state(suite_rev=2)
    state["gates"] = {"G1": {"status": "fail", "detail": "SHA-256 differs (rev 2 rule)"},
                      "G9": {"status": "pass"}, "G8": {"status": "pass"}}
    s = make_suite("B1", state, tmp_path)
    assert s.gate_pass_recorded() is None


def test_m3_a_fail_from_this_rev_is_honoured_and_named(tmp_path):
    state = make_state(suite_rev=2, gates_suite_rev=M.SUITE_REV)
    state["gates"] = {"G1": {"status": "fail", "detail": "graph on != graph off"}}
    s = make_suite("B1", state, tmp_path)
    assert s.gate_pass_recorded() == "G1"
    s.write_fail_closed("G1", state["gates"], "a previous session recorded a fail-closed gate")
    payload = json.loads((tmp_path / "FAIL_CLOSED_G1_G9.json").read_text(encoding="utf-8"))
    assert payload.get("source_suite_rev") == M.SUITE_REV, payload


# M9: a missing arm must not be filled with another arm's numbers.
def test_m9_metric_rows_never_substitutes_another_arm(tmp_path):
    L = int(M.MODEL_CONFIGS["D3"]["ladder_lengths"][0])
    key = "ladder:sfa16:%d" % L
    state = make_state()
    state["results"][key] = {"step": "ladder", "mode": "sfa16", "length": L, "status": "OK",
                             "rows": [{"arm": "full", "ppl": 4.0, "needle_recall_multi": 99.0},
                                      {"arm": "s1", "ppl": 4.1, "needle_recall_multi": 98.0}],
                             "key": key, "needles": 4, "ppl_tokens": 4096, "peak_vram_mib": None}
    s = make_suite("D3", state, tmp_path)
    assert s._metric_rows("sfa16", L, arm="base") == []


# M12: a run whose log says the engine fell back to dense must not be published as an SFA16 row.
def test_m12_dense_fallback_is_not_labelled_sfa16(tmp_path):
    key = "multislot:sfa16:np4:d32768"
    state = make_state()
    state["results"][key] = {"step": "multislot", "kv_type": "sfa16", "slots": 4, "depth": 32768,
                             "status": "OK", "returncode": 0, "row": {"pp": 32768, "pl": 64},
                             "per_slot_tg": 20.0, "total_tg": 80.0,
                             "log": "dkv SFA16 requires n_seq_max == 1 (got 4); dense fallback"}
    s = make_suite("B1", state, tmp_path)
    rows = s.multislot_output_rows()
    assert len(rows) == 1
    assert rows[0].get("kv_type") != "sfa16", rows[0]


# The plans upload from C:/Strata-exp/phase4-bundle/. That folder must be packed from this repo, or a re-run
# silently ships the rev 3 suite (advisor, 2026-12-10).
def test_bundle_pack_copies_the_repo_suite_and_records_hashes(tmp_path):
    import hashlib

    B = _load("phase4_bundle", PHASE4 / "bundle.py")
    tgz = tmp_path / "src.tar.gz"
    tgz.write_bytes(b"engine source")
    out = tmp_path / "bundle"
    B.pack(out, engine_tarball=tgz)
    for name in ("run_vm_suite.py", "setup_and_build.sh"):
        assert (out / name).read_bytes() == (PHASE4 / name).read_bytes(), name
    assert (out / "llamacpp-dkv-src.tar.gz").read_bytes() == b"engine source"
    digest = hashlib.sha256(b"engine source").hexdigest()
    assert (out / "llamacpp-dkv-src.sha256").read_text(encoding="utf-8").split()[0] == digest
    manifest = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["suite_rev"] == M.SUITE_REV
    assert manifest["files"]["llamacpp-dkv-src.tar.gz"] == digest
    # Reviewer gap: a tarball handed in by path is not the pin, and the manifest must say so.
    assert manifest["pinned"] is False and manifest["fork_commit"] is None, manifest


def _git(cwd, *args):
    import subprocess
    return subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout.strip()


def _tiny_fork(tmp_path):
    repo = tmp_path / "fork"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "dkv.cpp").write_bytes(b"int dkv = 1;\n")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "pin")
    commit = _git(repo, "rev-parse", "HEAD")
    (repo / "dkv.cpp").write_bytes(b"int dkv = 2;\n")  # a later, unpinned edit
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "later")
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps({"fork_commit": commit}), encoding="utf-8")
    return repo, commit, pin


def test_bundle_pack_builds_the_engine_tarball_from_the_pin(tmp_path):
    import tarfile
    B = _load("phase4_bundle", PHASE4 / "bundle.py")
    repo, commit, pin = _tiny_fork(tmp_path)
    out = tmp_path / "bundle"
    manifest = B.pack(out, fork=repo, pin_path=pin)
    assert manifest["pinned"] is True and manifest["fork_commit"] == commit, manifest
    with tarfile.open(out / "llamacpp-dkv-src.tar.gz") as tf:
        names = tf.getnames()
        member = [n for n in names if n.endswith("dkv.cpp")][0]
        assert tf.extractfile(member).read() == b"int dkv = 1;\n"  # the pinned commit, not HEAD


def test_bundle_pack_refuses_a_fork_without_the_pinned_commit(tmp_path):
    B = _load("phase4_bundle", PHASE4 / "bundle.py")
    repo, _commit, pin = _tiny_fork(tmp_path)
    pin.write_text(json.dumps({"fork_commit": "0" * 40}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="pinned commit"):
        B.pack(tmp_path / "bundle", fork=repo, pin_path=pin)


def test_every_plan_uploads_only_files_the_bundle_packs():
    B = _load("phase4_bundle", PHASE4 / "bundle.py")
    for p in sorted((PHASE4 / "plans").glob("plan-*.json")):
        for local, _remote in json.loads(p.read_text(encoding="utf-8"))["uploads"]:
            assert local.startswith(B.DEFAULT_OUT + "/"), (p.name, local)
            assert local.rsplit("/", 1)[1] in B.PACKED, (p.name, local)


# Q1: one status rule for every step.  The table pins the rule the five steps shared in rev 3.
@pytest.mark.parametrize("kw,parsed,extra,want", [
    (dict(error="spawn failed"), True, {}, "ERROR"),
    (dict(timed_out=True, rc=-15), True, {}, "TIMEOUT"),
    (dict(rc=1, stderr="CUDA error: out of memory"), False, {}, "OOM"),
    (dict(rc=1, stderr="Segmentation fault"), False, {}, "ERROR"),
    (dict(rc=1, stderr="x"), False, {"nonzero": lambda t: "REFUSED"}, "REFUSED"),
    (dict(rc=0), False, {}, "ERROR"),
    (dict(rc=0), False, {"unparsed": "NO_DATA"}, "NO_DATA"),
    (dict(rc=0), True, {}, "OK"),
])
def test_q1_one_status_classifier(kw, parsed, extra, want):
    assert M.classify_status(make_res(**kw), parsed, **extra) == want


FIVE = ("base", "s1", "s2", "halo", "full")


def ladder_text(length, arms):
    return "".join("ARM=%s L=%d ppl=1.06 needles=4/4\n" % (a, length) for a in arms)


# S-3: a crashed station with missing arms is not OK, and its rows feed no gate.
def test_s3_partial_station_after_crash_not_ok(tmp_path):
    s = make_suite("B2", make_state(), tmp_path)
    res = make_res(rc=1, stdout=ladder_text(131072, ("base", "s1")), stderr="CUDA error: out of memory")
    rows = M.parse_ladder_rows(res.combined(), "sfa16", None, "base")
    s.store_ladder_result("sfa16", 131072, 4, 4096, res, rows, "inv", cut=False)
    rec = s.state["results"].get("ladder:sfa16:L131072:nd4")
    assert rec is not None and rec["status"] != "OK", rec
    assert rec.get("arms_missing") == ["full", "halo", "s2"], rec
    assert s.ppl_for("sfa16", 131072, arm="base", needles=4) is None


def test_s3_group_crash_keeps_the_complete_stations(tmp_path):
    s = make_suite("B2", make_state(), tmp_path)
    res = make_res(rc=1, stdout=ladder_text(16384, FIVE) + ladder_text(65536, ("base",)),
                   stderr=ST1 + "DKV_ACTIVE=1\nCUDA error: out of memory")
    rows = M.parse_ladder_rows(res.combined(), "sfa16", None, "base")
    for L in (16384, 65536):
        s.store_ladder_result("sfa16", L, 4, 4096, res, [r for r in rows if r["length"] == L], "inv")
    assert s.state["results"]["ladder:sfa16:L16384:nd4"]["status"] == "OK"
    assert s.state["results"]["ladder:sfa16:L65536:nd4"]["status"] == "OOM"


def test_s3_timeout_with_missing_arms_not_ok(tmp_path):
    s = make_suite("B2", make_state(), tmp_path)
    res = make_res(rc=-15, timed_out=True, stdout=ladder_text(131072, ("base", "s1")))
    rows = M.parse_ladder_rows(res.combined(), "sfa16", None, "base")
    s.store_ladder_result("sfa16", 131072, 4, 4096, res, rows, "inv")
    assert s.state["results"]["ladder:sfa16:L131072:nd4"]["status"] == "TIMEOUT"


def test_s3_clean_exit_with_missing_arms_is_partial(tmp_path):
    s = make_suite("B2", make_state(), tmp_path)
    res = make_res(rc=0, stdout=ladder_text(131072, ("base", "s1")))
    rows = M.parse_ladder_rows(res.combined(), "sfa16", None, "base")
    s.store_ladder_result("sfa16", 131072, 4, 4096, res, rows, "inv")
    assert s.state["results"]["ladder:sfa16:L131072:nd4"]["status"] == "PARTIAL"


# S-12: a crash whose log mentions n_ctx (every llama.cpp log does) is an ERROR, not a REFUSED.
def test_s12_multislot_crash_is_error_not_refused(tmp_path):
    s = make_suite("B1", make_state(), tmp_path)
    s.bins["batched"] = "batched"
    s.help["batched"] = "-ngl -fa -ctk -ctv"
    s.run_cmd = lambda key, argv, env, diff, use_vram=True: make_res(
        rc=139, stderr="llama_context: n_ctx = 131328\nSegmentation fault\n")
    s.step_multislot()
    recs = [r for r in s.state["results"].values() if r.get("step") == "multislot"]
    assert recs and {r["status"] for r in recs} == {"ERROR"}, {r["status"] for r in recs}


def test_s12_context_refusal_stays_refused(tmp_path):
    s = make_suite("B1", make_state(), tmp_path)
    s.bins["batched"] = "batched"
    s.run_cmd = lambda key, argv, env, diff, use_vram=True: make_res(
        rc=1, stderr="llama_init_from_model: failed to create context\n")
    s.step_multislot()
    recs = [r for r in s.state["results"].values() if r.get("step") == "multislot"]
    assert {r["status"] for r in recs} == {"REFUSED"}


# S-13: "failed to create context" after the same mode fit a smaller depth is a dense OOM, decided at
# evaluation time from the raw signal, whatever order the rows were recorded in.
def _bench(mode, depth, status, ftcc=False, tg=20.0):
    return {"step": "bench", "mode": mode, "depth": depth, "status": status,
            "tg64": tg if status == "OK" else None, "pp512": None,
            "failed_to_create_context": ftcc}


def test_s13_failed_context_after_prior_ok_counts_as_dense_oom(tmp_path):
    state = make_state()
    r = state["results"]
    for m in ("f16", "q4_0"):
        r["bench:%s:d262144" % m] = _bench(m, 262144, "OK")
        r["bench:%s:d524288" % m] = _bench(m, 524288, "ERROR", ftcc=True)
    r["bench:sfa16:d524288"] = _bench("sfa16", 524288, "OK")
    s = make_suite("D1", state, tmp_path)
    g6 = s.evaluate_gates()["G6"]
    assert g6["status"] == "pass", g6
    assert s.bench_map()[("f16", 524288)]["status"] == "OOM"


def test_s13_failed_context_with_no_prior_ok_stays_error(tmp_path):
    state = make_state()
    state["results"]["bench:f16:d524288"] = _bench("f16", 524288, "ERROR", ftcc=True)
    s = make_suite("D1", state, tmp_path)
    assert s.bench_map()[("f16", 524288)]["status"] == "ERROR"


# S-1: G1/G9/G8 are fail-closed: only "pass" lets the run go on.
def _rollback_rec(stale=None, **extra):
    rec = {"step": "rollback", "status": "OK", "rollback_exact": 1, "rollback_exact_bool": True,
           "stale_ids": stale, "metrics": {}}
    rec.update(extra)
    return rec


def test_s1_g8_unmeasurable_must_stop(tmp_path):
    state = make_state()
    state["results"][M.ROLLBACK_KEY] = _rollback_rec()
    s = make_suite("B2", state, tmp_path)
    with pytest.raises(M.GateFailure):
        s.step_rollback()
    assert s.state["gates"]["G8"]["status"] == "unmeasurable"
    assert (tmp_path / "FAIL_CLOSED_G8.json").exists()


def test_s1_allow_unverified_g8_continues_without_claiming_a_pass(tmp_path):
    state = make_state()
    state["results"][M.ROLLBACK_KEY] = _rollback_rec()
    s = make_suite("B2", state, tmp_path)
    s.args.allow_unverified_g8 = True
    s.step_rollback()
    g8 = s.state["gates"]["G8"]
    assert g8["status"] == "unmeasurable", g8
    assert "allow-unverified-g8" in g8["detail"]
    assert s.state["g8_waiver"]["flag"] == "--allow-unverified-g8"


def test_s1_a_stopped_session_resumes_with_the_flag(tmp_path):
    state = passing_smoke(make_state())
    state["results"][M.ROLLBACK_KEY] = _rollback_rec()
    s = make_suite("B2", state, tmp_path)
    with pytest.raises(M.GateFailure):
        s.step_rollback()
    assert s.gate_pass_recorded() is None
    s.args.allow_unverified_g8 = True
    s.step_rollback()
    assert s.state["gates"]["G8"]["status"] == "unmeasurable"


def test_s1_the_flag_does_not_waive_a_failed_rollback(tmp_path):
    state = make_state()
    state["results"][M.ROLLBACK_KEY] = _rollback_rec(status="ERROR", rollback_exact=0, rollback_exact_bool=False)
    s = make_suite("B2", state, tmp_path)
    s.args.allow_unverified_g8 = True
    with pytest.raises(M.GateFailure):
        s.step_rollback()


def test_s1_evaluator_exception_must_not_launder_g1(tmp_path, monkeypatch):
    state = passing_smoke(make_state())
    state["results"]["smoke:sfa16_graph_off"]["sha"] = "b" * 64
    s = make_suite("B2", state, tmp_path)

    def boom():
        raise TypeError("'>=' not supported")
    monkeypatch.setattr(s, "bench_map", boom)
    assert s.evaluate_gates()["G1"]["status"] == "fail"
    with pytest.raises(M.GateFailure):
        s.step_smoke()


def test_s1_evaluator_exception_in_a_fail_closed_gate_stops_and_says_why(tmp_path, monkeypatch):
    state = passing_smoke(make_state())
    s = make_suite("B2", state, tmp_path)

    def boom():
        raise KeyError("sha")
    monkeypatch.setattr(s, "smoke_records", boom)
    with pytest.raises(M.GateFailure):
        s.step_smoke()
    payload = json.loads((tmp_path / "FAIL_CLOSED_EVAL_ERROR.json").read_text(encoding="utf-8"))
    assert "gate evaluation error" in payload["reason"], payload


# M3 guard (reviewer): dropping the early abort for an older-rev fail must not let a real failure through.
# Mutation-checked (2026-12-10): it goes red when gate_pass_recorded() honours a stale rev's fail ('G1' is not
# None), when check_fail_closed() lets a G1/G9 failure through (DID NOT RAISE GateFailure), and when
# write_fail_closed() writes no file (FileNotFoundError on FAIL_CLOSED_G1_G9.json).
def test_m3_an_older_rev_fail_that_still_fails_ends_fail_closed(tmp_path):
    state = passing_smoke(make_state(suite_rev=2))
    state["results"]["smoke:sfa16_graph_off"]["sha"] = "b" * 64
    state["gates"] = {"G1": {"status": "fail", "detail": "rev 2 rule"}}
    s = make_suite("B1", state, tmp_path)
    assert s.gate_pass_recorded() is None
    with pytest.raises(M.GateFailure):
        s.step_smoke()
    payload = json.loads((tmp_path / "FAIL_CLOSED_G1_G9.json").read_text(encoding="utf-8"))
    assert payload["source_suite_rev"] == M.SUITE_REV


# Found while fixing S-1: a session cut during smoke (SFA16 runs not yet recorded) flushed G1 = "fail", and the
# resume then aborted with exit 3 at the top of run().  A run that has not happened is "unknown", not "fail".
def test_s1_smoke_not_yet_run_is_not_a_recorded_fail(tmp_path):
    state = make_state()
    state["results"]["smoke:dense_f32"] = smoke_rec(active=0, kv="f32")
    s = make_suite("B2", state, tmp_path)
    s.flush()
    assert s.state["gates"]["G1"]["status"] == "unknown"
    assert s.gate_pass_recorded() is None


# Seam (orchestrator, 2026-12-10): the engine prints one machine-readable line per context,
#   DKV_STATUS active=<0|1> reason=<token> hist_cap=<int> n_ubatch=<int> tail=<int> commit=<string>
# A run is SFA16 only if at least one line is present and every line says active=1.  Every fixture is real
# captured output (excerpts kept small):
#   head_completion_two_contexts.err, smoke_*_f07290a66.txt, g12_ladder.out, q35_rollback.out - fork f07290a66
#     (C:/Strata-exp/batchA-gpu-1210-2340, C:/Strata-exp/headcheck);
#   i10_*, i11_*, i6_*, smoke_sfa16_dirty.err - build 4d5252a7a, dirty (that engine printed "-dirty"; the stamp
#     is rewritten to the pinned engine's "-dirty.<8 hex>", ggml/cmake/build-stamp.cmake); i2_* - b8190549d;
#   legacy_rev3_* - rev-3 suite logs from phase4-runs (no DKV_STATUS line; the "dense fallback" text).
FIX = Path(__file__).resolve().parent / "fixtures" / "phase4"


def fixture(name):
    return (FIX / name).read_text(encoding="utf-8")


def test_parse_dkv_status_reads_every_line():
    lines = M.parse_dkv_status(fixture("i10_ok_then_no_flash_attn.err"))
    assert [(x["active"], x["reason"]) for x in lines] == [(1, "ok"), (0, "no_flash_attn")]
    assert lines[0]["hist_cap"] == 2048 and lines[0]["n_ubatch"] == 512 and lines[0]["tail"] == 1664
    assert lines[0]["commit"] == "4d5252a7a-dirty.5e0c41b7"
    assert len(M.parse_dkv_status(fixture("head_completion_two_contexts.err"))) == 2


@pytest.mark.parametrize("name,eval_tool,want", [
    ("head_completion_two_contexts.err", False, (True, "ok")),
    ("smoke_sfa16_f07290a66.txt", True, (True, "ok")),
    ("g12_ladder.out", True, (True, "ok")),
    ("q35_rollback.out", True, (True, "ok")),
    ("smoke_dense_f07290a66.txt", False, (False, "not_wanted")),
    ("i10_ok_then_no_flash_attn.err", False, (False, "no_flash_attn")),
    ("i11_placement.err", False, (False, "placement")),
    ("i6_ubatch_align.err", False, (False, "ubatch_align")),
    ("i2_ok_then_n_seq_max.err", False, (False, "n_seq_max")),
    ("legacy_rev3_bench_sfa16_no_dkv_status.log", False, (False, "no_dkv_status")),
])
def test_sfa16_confirmed(name, eval_tool, want):
    assert M.sfa16_confirmed(fixture(name), eval_tool=eval_tool) == want


def test_any_snake_case_reason_is_not_confirmed():
    for reason in ("auto_min_ctx", "fa_resolved_off", "compute_capability", "hist_cap", "some_future_reason"):
        line = "DKV_STATUS active=0 reason=%s hist_cap=0 n_ubatch=512 tail=0 commit=f07290a66\n" % reason
        assert M.sfa16_confirmed(line) == (False, reason)


def test_sfa16_confirmed_accepts_dkv_active_from_the_eval_tool_only():
    assert M.sfa16_confirmed("DKV_ACTIVE=1\n", eval_tool=True) == (True, "dkv_active")
    assert M.sfa16_confirmed("DKV_ACTIVE=1\n", eval_tool=False)[0] is False
    assert M.sfa16_confirmed("DKV_ACTIVE=0\n", eval_tool=True)[0] is False


# llama-batched-bench's data row (the stderr around it is real captured output).
BATCHED_ROW = ('{"pp": 32768, "tg": 64, "pl": 4, "n_kv": 131328, "t_pp": 90.65, "speed_pp": 1445.86, '
               '"t_tg": 4.95, "speed_tg": 51.74, "t": 95.6, "speed": 1373.71}\n')


def _multislot(tmp_path, stderr, rc=0):
    s = make_suite("B1", make_state(), tmp_path)
    s.bins["batched"] = "batched"
    s.cfg = dict(s.cfg, multislot=[32768])
    s.run_cmd = lambda key, argv, env, diff, use_vram=True: make_res(rc=rc, stdout=BATCHED_ROW, stderr=stderr)
    s.step_multislot()
    return s, s.state["results"]["multislot:sfa16:np4:d32768"]


def _sfa_row(s):
    return [r for r in s.multislot_output_rows() if r["slots"] == 4 and not r["kv_type"].startswith("q4_0")][0]


# M12 under the new engine (any per-context decline, here n_seq_max after an ok context).
def test_m12_multislot_running_dense_is_refused_and_names_the_reason(tmp_path):
    s, rec = _multislot(tmp_path, fixture("i2_ok_then_n_seq_max.err"))
    assert rec["status"] == "REFUSED" and rec["sfa16_reason"] == "n_seq_max", rec
    assert _sfa_row(s)["kv_type"] == "sfa16->dense(n_seq_max)"


def test_m12_multislot_without_dkv_status_is_not_sfa16(tmp_path):
    s, rec = _multislot(tmp_path, "llama_context: n_ctx = 131328\n")
    assert rec["status"] == "REFUSED", rec
    assert _sfa_row(s)["kv_type"] == "sfa16->dense(no_dkv_status)"


def test_m12_multislot_confirmed_is_sfa16_ok(tmp_path):
    s, rec = _multislot(tmp_path, fixture("head_completion_two_contexts.err"))
    assert rec["status"] == "OK", rec
    row = _sfa_row(s)
    assert row["kv_type"] == "sfa16" and not row.get("provisional")


def test_m12_legacy_record_still_uses_the_text_fallback(tmp_path):
    state = make_state()
    state["results"]["multislot:sfa16:np4:d32768"] = {
        "step": "multislot", "kv_type": "sfa16", "slots": 4, "depth": 32768, "status": "OK",
        "log": fixture("legacy_rev3_multislot_dense_fallback.log")}
    rows = make_suite("B1", state, tmp_path).multislot_output_rows()
    assert rows[0]["kv_type"] == "sfa16->dense(legacy_dense_fallback_text)"


# A row from a dirty engine build cannot be published as final.
def test_dirty_engine_commit_makes_the_row_provisional(tmp_path):
    s, rec = _multislot(tmp_path, fixture("smoke_sfa16_dirty.err"))
    assert rec["status"] == "OK" and rec["engine_commit"] == "4d5252a7a-dirty.5e0c41b7"
    row = _sfa_row(s)
    assert row["provisional"] is True and row["provisional_reason"] == "dirty_engine_build", row
    summ = s.build_summary()
    assert summ["provisional"] is True and "dirty_engine_build" in summ["provisional_reasons"], summ


def test_ladder_sfa16_station_from_a_dense_run_is_error(tmp_path):
    s = make_suite("B2", make_state(), tmp_path)
    s.bins["eval"] = "eval"
    s.ladder_ppl_tokens = 4096
    s.run_cmd = lambda key, argv, env, diff, use_vram=True: make_res(
        stdout=ladder_text(16384, FIVE), stderr=fixture("i11_placement.err"))
    s.run_ladder_group("sfa16", [16384], 4)
    rec = s.state["results"]["ladder:sfa16:L16384:nd4"]
    assert rec["status"] == "ERROR" and rec["sfa16_reason"] == "placement", rec
    assert {r["mode"] for r in s.ladder_output_rows()} == {"sfa16->dense(placement)"}


def test_ladder_from_the_real_eval_tool_is_confirmed(tmp_path):
    s = make_suite("B3", make_state(), tmp_path)
    s.bins["eval"] = "eval"
    s.ladder_ppl_tokens = 4096
    s.run_cmd = lambda key, argv, env, diff, use_vram=True: make_res(stdout=fixture("g12_ladder.out"))
    s.run_ladder_group("sfa16", [16384], 4)
    rec = s.state["results"]["ladder:sfa16:L16384:nd4"]
    assert rec["sfa16_confirmed"] is True and rec["engine_commit"] == "f07290a66", rec


# S-5: G9 must not pass when nothing shows DKV ran on the SFA16 smoke runs.
def test_s5_g9_requires_dkv_active_on_sfa16(tmp_path):
    state = passing_smoke(make_state())
    for k in M.SMOKE_KEYS:
        state["results"][k]["dkv_active"] = None
    assert make_suite("B2", state, tmp_path).evaluate_gates()["G9"]["status"] != "pass"


def test_s5_smoke_run_without_dkv_evidence_is_refused(tmp_path):
    s = make_suite("B2", make_state(), tmp_path)
    s.bins["eval"] = "eval"
    s.smoke_method = "eval"
    s.run_cmd = lambda key, argv, env, diff, use_vram=True: make_res(
        stdout="SMOKE_SHA256=%s\nSWA_INTERCEPTS=0\n" % ("a" * 64))
    with pytest.raises(M.GateFailure):
        s.step_smoke()
    assert s.state["results"]["smoke:sfa16_graph_on"]["status"] == "REFUSED"
    # rev4 review #14: a dense smoke row with no DKV_STATUS line proves nothing either
    assert s.state["results"]["smoke:dense_f32"]["status"] == "ERROR"
    assert s.state["results"]["smoke:dense_f32"]["dkv_check"] == "no_status"


# S-4: the fail-closed gates must certify SFA16 at the KV type the measured SFA16 rows use (f16).
def _eval_suite(tmp_path, state=None):
    s = make_suite("B2", state or make_state(), tmp_path)
    s.bins["eval"] = "eval"
    s.smoke_method = "eval"
    s.help["eval"] = "--mode --cache-type-k -n --temp --seed -p --prompt-len"
    s.eval_ctk = True
    s.eval_ctk_flag, s.eval_ctv_flag = "--cache-type-k", "--cache-type-v"
    return s


def _kv_of(argv):
    return argv[argv.index("--cache-type-k") + 1]


def test_s4_sfa16_smoke_uses_measured_kv_type(tmp_path):
    s = _eval_suite(tmp_path)
    assert _kv_of(s.build_smoke_argv(dict(sfa16=True, graphs_off=False, label="SFA16 graph ON"))) == "f16"
    assert _kv_of(s.build_smoke_argv(dict(sfa16=False, graphs_off=False, kv="f32", label="dense"))) == "f32"


def test_s4_rollback_uses_measured_kv_type(tmp_path):
    s = _eval_suite(tmp_path)
    seen = {}

    def run(key, argv, env, diff, use_vram=True):
        seen["argv"] = argv
        return make_res(stdout="ROLLBACK_EXACT=1\nSTALE_IDS=0\nDKV_ACTIVE=1\n")
    s.run_cmd = run
    s.step_rollback()
    assert _kv_of(seen["argv"]) == "f16"
    assert s.state["results"][M.ROLLBACK_KEY]["rollback_kv_type"] == "f16"


def test_s4_g1_does_not_certify_a_recorded_f32_sfa16_smoke(tmp_path):
    state = passing_smoke(make_state())
    for k in ("smoke:sfa16_graph_on", "smoke:sfa16_graph_off"):
        state["results"][k]["smoke_kv_type"] = "f32"
    g1 = make_suite("B2", state, tmp_path).evaluate_gates()["G1"]
    assert g1["status"] != "pass" and "f32" in g1["detail"], g1


# S-15: G8 must say which path restored the state, so a full state restore is not read as DKV rollback.
def test_s15_g8_names_the_state_restore_path(tmp_path):
    state = passing_smoke(make_state())
    state["results"][M.ROLLBACK_KEY] = _rollback_rec(
        stale=0, rollback_kv_type="f16", metrics={"state_restore": 1, "recurrent_state_bytes": 52691548},
        stderr_tail="dkv-phase4-eval: seq_rm(0,2048,-1) returned false (recurrent suffix rollback)\n")
    g8 = make_suite("D3", state, tmp_path).evaluate_gates()["G8"]
    assert g8["status"] == "pass"
    assert g8["path"] == "state_restore" and "state restore" in g8["detail"], g8


def test_s15_g8_names_the_dkv_rollback_path(tmp_path):
    state = passing_smoke(make_state())
    state["results"][M.ROLLBACK_KEY] = _rollback_rec(stale=0, rollback_kv_type="f16")
    g8 = make_suite("B2", state, tmp_path).evaluate_gates()["G8"]
    assert g8["status"] == "pass" and g8["path"] == "dkv_rollback", g8


# S-2: a resumed session is provisional until it finishes, and a cut run is never final.
def test_s2_resumed_state_is_provisional(tmp_path):
    state = make_state(model_id="B2", cut=True, cut_reason="signal 15", terminal=True)
    s = make_suite("B2", state, tmp_path)
    s.state_path.write_text(json.dumps(state), encoding="utf-8")
    s.state = None
    s.load_state()
    assert s.build_summary()["provisional"] is True


def test_s2_a_cut_run_is_provisional(tmp_path):
    s = make_suite("B2", make_state(model_id="B2", cut=True, cut_reason="deadline", terminal=True), tmp_path)
    assert s.build_summary()["provisional"] is True


# S-10: every session's invocation arguments are kept.
def test_s10_invocation_arguments_are_recorded(tmp_path):
    s = make_suite("B2", make_state(), tmp_path)
    s.state = None
    s.args.steps = "smoke,ladder"
    s.load_state()
    summ = s.build_summary()
    assert summ["invocations"][-1]["args"]["steps"] == "smoke,ladder", summ.get("invocations")


# S-7: the suite records a hash of itself and of the binaries and GGUF it ran.
def test_s7_state_records_suite_hash(tmp_path):
    import hashlib
    st = make_suite("B2", make_state(), tmp_path).new_state()
    assert st["suite_sha256"] == hashlib.sha256((PHASE4 / "run_vm_suite.py").read_bytes()).hexdigest()


def test_s7_binaries_and_gguf_are_hashed_once(tmp_path):
    import hashlib
    eval_bin = tmp_path / "bin" / "dkv-phase4-eval"
    eval_bin.parent.mkdir()
    eval_bin.write_bytes(b"elf")
    (eval_bin.parent / "libllama.so").write_bytes(b"lib")
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    s = make_suite("B2", make_state(), tmp_path / "out")
    s.state = None
    s.load_state()
    s.bins["eval"] = str(eval_bin)
    s.gguf = str(gguf)
    s.record_provenance()
    inv = s.state["invocations"][-1]
    assert inv["binaries"]["eval"]["sha256"] == hashlib.sha256(b"elf").hexdigest()
    assert inv["libraries"]["libllama.so"] == hashlib.sha256(b"lib").hexdigest()
    assert s.state["gguf_provenance"]["sha256"] == hashlib.sha256(b"GGUF").hexdigest()
    s.state["gguf_provenance"]["sha256"] = "cached"
    s.record_provenance()
    assert s.state["gguf_provenance"]["sha256"] == "cached"
    assert s.build_summary()["gguf_provenance"]["sha256"] == "cached"


def _station(state, length, arms, ppl=4.0, needles=4, extra_io=None):
    key = "ladder:sfa16:L%d:nd%d" % (length, needles)
    rows = []
    for a in arms:
        r = {"arm": a, "ppl": ppl, "needle_recall_multi": 100.0}
        if extra_io is not None:
            r["extra_io_pct"] = extra_io
        rows.append(r)
    state["results"][key] = {"step": "ladder", "mode": "sfa16", "length": length, "needles": needles,
                             "status": "OK", "rows": rows, "key": key, "ppl_tokens": 4096}


# S-8: G11's "all five arms ran" must hold at each length, not as a union over lengths.
def test_s8_g11_needs_all_arms_at_each_length(tmp_path):
    state = passing_smoke(make_state())
    _station(state, 16384, ("base", "s1"), extra_io=1.0)
    _station(state, 65536, ("s2", "halo", "full"), extra_io=1.0)
    g11 = make_suite("B2", state, tmp_path).evaluate_gates()["G11"]
    assert g11["status"] != "pass", g11


def test_s8_g11_passes_when_every_length_has_five_arms(tmp_path):
    state = passing_smoke(make_state())
    _station(state, 16384, FIVE, extra_io=1.0)
    _station(state, 65536, FIVE, extra_io=1.0)
    assert make_suite("B2", state, tmp_path).evaluate_gates()["G11"]["status"] == "pass"


# S-9: G10 is "curve complete + K2b global fallback"; with K2b unverified it is not a plain pass.
def test_s9_g10_not_plain_pass_without_k2b(tmp_path):
    state = make_state()
    for L in M.MODEL_CONFIGS["D3"]["ladder_lengths"]:
        _station(state, int(L), FIVE)
    g10 = make_suite("D3", state, tmp_path).evaluate_gates()["G10"]
    assert g10["status"] != "pass", g10
    assert g10.get("curve_complete") is True, g10


# S-14: a stored recall is already a percent; reading it must not multiply it by 100 again.
def test_s14_recall_is_not_renormalised(tmp_path):
    state = make_state()
    _station(state, 16384, FIVE)
    for r in state["results"]["ladder:sfa16:L16384:nd4"]["rows"]:
        r["needle_recall_multi"] = 1.0  # 1 %
    s = make_suite("B2", state, tmp_path)
    assert s.recall_for("sfa16", 16384, "multi") == [1.0]


# S-11: a plan stage must not hide a failed command behind ';' (its rc would be the last command's).
def test_s11_no_plan_stage_chains_commands_with_semicolons():
    bad = []
    for p in sorted((PHASE4 / "plans").glob("plan-*.json")):
        for st in json.loads(p.read_text(encoding="utf-8")).get("stages") or []:
            cmd = st.get("cmd") or ""
            if " ; " in cmd and "set -e" not in cmd:
                bad.append((p.name, st.get("name")))
    assert bad == [], bad


# ---------------------------------------------------------------------------------------------------------------
# Aggregator (M9 aggregate half, §16.5, S-6, Q6).  Every test passes tmp paths: the defaults point at the real
# C:\Strata-exp\phase4-runs, which is audit evidence.
A = _load("phase4_aggregate", PHASE4 / "aggregate_phase4.py")


def make_pack(path: Path, members: dict, mtime: float | None = None):
    import io
    import os
    import tarfile
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        for name, obj in members.items():
            data = (obj if isinstance(obj, str) else json.dumps(obj)).encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def _agg(tmp_path, monkeypatch, session="p4x", sdir="w9-x"):
    runs, backups = tmp_path / "runs", tmp_path / "backups"
    monkeypatch.setitem(A.SESSION_DIR, session, sdir)
    return runs / sdir, runs, backups


def _summ(**kw):
    d = {"model_id": "B1", "cut": False, "provisional": False, "gates": {"G1": {"status": "pass"}}}
    d.update(kw)
    return d


def _state(*stamps, **kw):
    """A run state whose rows name ``stamps`` (default: the pinned engine)."""
    d = {"model_id": "B1", "results": {"r%d" % i: {"engine_commit": c}
                                       for i, c in enumerate(stamps or (PINNED,))}}
    d.update(kw)
    return d


def test_s6_aggregator_reads_the_session_dir_pack(tmp_path, monkeypatch):
    sess, runs, backups = _agg(tmp_path, monkeypatch)
    make_pack(sess / "suite.tar.gz", {"suite_out/summary.json": _summ(), "suite_out/run_state.json": _state()})
    out = A.summarize_session("p4x", runs=str(runs), backups=str(backups))
    assert out["status"] == "final", out
    assert "suite.tar.gz" in out["sources"]["summary"]


def test_s6_speed_ratios_come_from_the_bench_block(tmp_path, monkeypatch):
    sess, runs, backups = _agg(tmp_path, monkeypatch)
    make_pack(sess / "suite.tar.gz", {"suite_out/summary.json": _summ(
        bench={"speed_ratios": [{"depth": 0, "reference": "f16", "ratio": 0.9}]})})
    out = A.summarize_session("p4x", runs=str(runs), backups=str(backups))
    assert out["speed_ratios"] == [{"depth": 0, "reference": "f16", "ratio": 0.9}]


def test_s6_packs_rank_by_the_run_not_the_download_time(tmp_path, monkeypatch):
    sess, runs, backups = _agg(tmp_path, monkeypatch)
    newer_run = {"suite_out/run_state.json": {"model_id": "B1", "updated_at": "2026-12-09T08:00:00Z",
                                              "results": {"a": {}, "b": {}}},
                 "suite_out/summary.json": _summ(results_count=2)}
    older_run = {"suite_out/run_state.json": {"model_id": "B1", "updated_at": "2026-12-09T04:00:00Z",
                                              "results": {"a": {}}},
                 "suite_out/summary.json": _summ(results_count=1)}
    make_pack(sess / "a.tar.gz", newer_run, mtime=1_000_000)
    make_pack(sess / "b.tar.gz", older_run, mtime=2_000_000)  # pulled later
    out = A.summarize_session("p4x", runs=str(runs), backups=str(backups))
    assert out["sources"]["state"].split("::")[0].endswith("a.tar.gz"), out["sources"]


def test_m9_fail_closed_in_a_pack_is_its_own_status(tmp_path, monkeypatch):
    sess, runs, backups = _agg(tmp_path, monkeypatch)
    make_pack(sess / "suite.tar.gz", {"suite_out/summary.json": _summ(),
                                      "suite_out/FAIL_CLOSED_G8.json": {"gate": "G8", "suite_rev": 4}})
    out = A.summarize_session("p4x", runs=str(runs), backups=str(backups))
    assert out["status"] == "fail-closed" and out["fail_closed"] == ["G8"], out


def test_m9_provisional_is_reported_as_such(tmp_path, monkeypatch):
    sess, runs, backups = _agg(tmp_path, monkeypatch)
    make_pack(sess / "suite.tar.gz", {"suite_out/summary.json": _summ(provisional=True),
                                      "suite_out/run_state.json": _state()})
    out = A.summarize_session("p4x", runs=str(runs), backups=str(backups))
    assert out["status"] == "provisional", out


def _rev3_dir(sess, gates_v3):
    d = sess / "suite_out"
    d.mkdir(parents=True)
    (d / "run_state.json").write_text(json.dumps({"model_id": "B1", "updated_at": "x", "results": {}}))
    (d / "summary.json").write_text(json.dumps(_summ(
        gates={"G1": {"status": "fail"}, "G9": {"status": "fail"}}, gate_summary={"fail": 2})))
    (d / "gates-v3.json").write_text(json.dumps(gates_v3))
    return d


def test_m9_gates_v3_of_another_model_is_rejected(tmp_path, monkeypatch):
    sess, runs, backups = _agg(tmp_path, monkeypatch)
    _rev3_dir(sess, {"model_id": "B3", "gates": {"G1": {"status": "pass"}}})
    out = A.summarize_session("p4x", runs=str(runs), backups=str(backups))
    assert out["gates"]["G1"] == "fail" and "rejected" in out["gates_source"], out


def test_m9_gates_v3_of_another_state_is_rejected(tmp_path, monkeypatch):
    sess, runs, backups = _agg(tmp_path, monkeypatch)
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "gates-v3.json").write_text(json.dumps({"model_id": "B1", "state_file": "C:/other/run_state.json",
                                                     "gates": {"G1": {"status": "pass"}}}))
    monkeypatch.setitem(A.SESSION_DIR, "p4x", "w9-x")
    d = _rev3_dir(sess, {"model_id": "B1", "state_file": str(tmp_path / "nope" / "run_state.json"),
                         "gates": {"G1": {"status": "pass"}}})
    (d / "gates-v3.json").unlink()
    (sess / "gates-v3.json").write_text((other / "gates-v3.json").read_text())
    out = A.summarize_session("p4x", runs=str(runs), backups=str(backups))
    assert out["gates"]["G1"] == "fail", out


def test_m9_matching_gates_v3_is_used_with_its_own_counts(tmp_path, monkeypatch):
    sess, runs, backups = _agg(tmp_path, monkeypatch)
    d = sess / "suite_out"
    _rev3_dir(sess, {"model_id": "B1", "state_file": str(d / "run_state.json"),
                     "gates": {"G1": {"status": "pass"}, "G9": {"status": "pass"}}})
    out = A.summarize_session("p4x", runs=str(runs), backups=str(backups))
    assert out["gates"] == {"G1": "pass", "G9": "pass"}
    assert out["gate_summary"] == {"pass": 2}, out  # never the summary's {"fail": 2} beside it (§16.5)


def test_m9_gates_v3_never_overrides_a_rev4_state(tmp_path, monkeypatch):
    sess, runs, backups = _agg(tmp_path, monkeypatch)
    d = _rev3_dir(sess, {"model_id": "B1", "gates": {"G1": {"status": "pass"}}})
    st = json.loads((d / "run_state.json").read_text())
    st["gates_suite_rev"] = 4
    (d / "run_state.json").write_text(json.dumps(st))
    out = A.summarize_session("p4x", runs=str(runs), backups=str(backups))
    assert out["gates"]["G1"] == "fail", out


def test_aggregator_skips_archived_outputs(tmp_path, monkeypatch):
    sess, runs, backups = _agg(tmp_path, monkeypatch)
    make_pack(sess / "suite.tar.gz", {
        "suite_out/summary.json": _summ(provisional=True, generated_at="2026-12-09T01:00:00Z"),
        "suite_out/archive-20261210-000000/summary.json": _summ(generated_at="2026-12-10T00:00:00Z")})
    out = A.summarize_session("p4x", runs=str(runs), backups=str(backups))
    assert "archive-" not in out["sources"]["summary"], out["sources"]


def test_q6_missing_bench_depth_is_not_zero(tmp_path, monkeypatch):
    sess, runs, backups = _agg(tmp_path, monkeypatch)
    make_pack(sess / "suite.tar.gz", {"suite_out/summary.json": _summ(),
                                      "suite_out/bench_sweep.csv": "mode,depth,tg64,status\nf16,,30,OK\n"})
    out = A.summarize_session("p4x", runs=str(runs), backups=str(backups))
    assert out["bench_rows"][0]["depth"] is None


def test_aggregator_paths_come_from_the_command_line(tmp_path, monkeypatch):
    sess, runs, backups = _agg(tmp_path, monkeypatch)
    make_pack(sess / "suite.tar.gz", {"suite_out/summary.json": _summ(
        gates={"G1": {"status": "pass"}, "G8": {"status": "unmeasurable"}}),
        "suite_out/run_state.json": _state()})
    monkeypatch.setattr(A, "SESSION_DIR", {"p4x": "w9-x"})
    oj, om = tmp_path / "agg.json", tmp_path / "agg.md"
    assert A.main(["--runs", str(runs), "--backups", str(backups), "--out-json", str(oj), "--out-md", str(om)]) == 0
    assert json.loads(oj.read_text(encoding="utf-8"))["sessions"][0]["status"] == "final"
    assert "G8" in om.read_text(encoding="utf-8")  # a non-pass fail-closed gate is shown


# Q2: one metric-key list and one row builder for the ladder and curve rows (they had drifted: MISSING curve
# rows had no peak_vram_mib/swa_intercepts key, empty ladder rows dropped the station's peak).
def test_q2_ladder_and_curve_rows_share_one_shape(tmp_path):
    state = make_state()
    _station(state, 16384, FIVE)
    state["results"]["ladder:sfa16:L65536:nd4"] = {
        "step": "ladder", "mode": "sfa16", "length": 65536, "needles": 4, "status": "OOM", "rows": [],
        "key": "ladder:sfa16:L65536:nd4", "ppl_tokens": 4096, "peak_vram_mib": 20000}
    s = make_suite("D3", state, tmp_path)
    curve, _ = s.curve_rows_and_info()
    ladder = s.ladder_output_rows()
    for row in curve + ladder:
        assert set(M.METRIC_KEYS) <= set(row), row
    oom_l = [r for r in ladder if r["length"] == 65536][0]
    oom_c = [r for r in curve if r["length"] == 65536][0]
    assert oom_l["peak_vram_mib"] == oom_c["peak_vram_mib"] == 20000


# Q5: the parse cap kept the head of stdout/stderr and dropped the tail, where the final metrics and errors are,
# without a note.  Keep head and tail, and say it was truncated.
def test_q5_capped_capture_keeps_the_tail_and_says_so():
    cap = M.CappedText(100)
    for i in range(50):
        cap.add("line %02d\n" % i)
    cap.add("ROLLBACK_EXACT=1\n")
    text = cap.text()
    assert cap.truncated is True
    assert text.startswith("line 00") and text.rstrip().endswith("ROLLBACK_EXACT=1")
    assert len(text) < 200


def test_q5_small_capture_is_untouched():
    cap = M.CappedText(100)
    cap.add("a\n")
    cap.add("b\n")
    assert cap.text() == "a\nb\n" and cap.truncated is False


def test_q5_run_cmd_still_captures_a_real_process(tmp_path):
    import os
    import sys
    s = make_suite("B2", make_state(), tmp_path)
    res = s.run_cmd("probe", [sys.executable, "-c", "import sys; print('OUT'); print('ERR', file=sys.stderr)"],
                    dict(os.environ), {}, use_vram=False)
    assert res.rc == 0 and res.stdout.strip() == "OUT" and res.stderr.strip() == "ERR"
    assert res.parse_truncated is False


# Advisor review: a stop that a later session clears (G8 unmeasurable + flag, an evaluator error) must not leave
# the run reported fail-closed forever.
def test_a_cleared_fail_closed_stop_is_not_reported_fail_closed(tmp_path, monkeypatch):
    state = passing_smoke(make_state(model_id="B2"))
    state["results"][M.ROLLBACK_KEY] = _rollback_rec(rollback_kv_type="f16")
    s = make_suite("B2", state, tmp_path / "runs" / "w9-x" / "suite_out")
    with pytest.raises(M.GateFailure):
        s.step_rollback()
    s.args.allow_unverified_g8 = True
    s.step_rollback()
    s.state["terminal"] = True
    s.flush()
    assert s.state.get("fail_closed") is None
    assert not list(s.out.glob("FAIL_CLOSED_*.json"))
    monkeypatch.setitem(A.SESSION_DIR, "p4x", "w9-x")
    out = A.summarize_session("p4x", runs=str(tmp_path / "runs"), backups=str(tmp_path / "none"))
    # Not fail-closed; provisional because the run continued under the G8 waiver.
    assert out["status"] == "provisional" and out["provisional_reason"] == "g8_unverified", out
    assert out["gates"]["G8"] == "unmeasurable"


# Advisor review: G1 "unknown" (e.g. a rev-3 f32 SFA16 smoke rescored under S-4) must not become a G9/G11 fail,
# which flush() would record and the next session would honour as a fail-closed abort.
def test_g1_unknown_does_not_fail_g9_or_g11(tmp_path):
    state = passing_smoke(make_state())
    for k in ("smoke:sfa16_graph_on", "smoke:sfa16_graph_off"):
        state["results"][k]["smoke_kv_type"] = "f32"
    _station(state, 16384, FIVE, extra_io=1.0)
    s = make_suite("B2", state, tmp_path)
    s.flush()
    g = s.state["gates"]
    assert g["G1"]["status"] == "unknown"
    assert g["G9"]["status"] == "unknown" and g["G11"]["status"] == "unknown", (g["G9"], g["G11"])
    assert s.gate_pass_recorded() is None


# Advisor review: an SFA16 bench row REFUSED only because the binary printed no DKV_STATUS line is unproven, not
# a design failure: G6 must not fail on it.  An explicit engine decline (active=0) still counts against SFA16.
@pytest.mark.parametrize("reason,want", [("no_dkv_status", "unknown"), ("scratch_alloc", "fail")])
def test_unproven_sfa16_bench_row_is_not_measured(tmp_path, reason, want):
    state = make_state()
    r = state["results"]
    for m in ("f16", "q4_0"):
        r["bench:%s:d524288" % m] = _bench(m, 524288, "OOM")
    r["bench:sfa16:d524288"] = dict(_bench("sfa16", 524288, "REFUSED"), sfa16_confirmed=False,
                                    sfa16_reason=reason, fallback=reason)
    assert make_suite("D1", state, tmp_path).evaluate_gates()["G6"]["status"] == want


# A run that continued under --allow-unverified-g8 is not final: state, summary and aggregate say why.
def test_g8_waiver_makes_the_run_provisional_everywhere(tmp_path, monkeypatch):
    state = passing_smoke(make_state(model_id="B2"))
    state["results"][M.ROLLBACK_KEY] = _rollback_rec(rollback_kv_type="f16")
    s = make_suite("B2", state, tmp_path / "runs" / "w9-x" / "suite_out")
    s.args.allow_unverified_g8 = True
    s.step_rollback()
    s.state["terminal"] = True
    s.flush()
    assert s.state["provisional"] is True and s.state["provisional_reason"] == "g8_unverified"
    summ = json.loads((s.out / "summary.json").read_text(encoding="utf-8"))
    assert summ["provisional"] is True and summ["provisional_reason"] == "g8_unverified", summ
    monkeypatch.setitem(A.SESSION_DIR, "p4x", "w9-x")
    out = A.summarize_session("p4x", runs=str(tmp_path / "runs"), backups=str(tmp_path / "none"))
    assert out["status"] == "provisional" and out["provisional_reason"] == "g8_unverified", out


# A plan whose --steps leave out rollback (b1q: smoke,ladder) records G8 as not_run, and the run is provisional.
def test_steps_without_rollback_record_g8_not_run(tmp_path):
    s = make_suite("B1", passing_smoke(make_state(model_id="B1")), tmp_path)
    s.args.steps = "smoke,ladder"
    s.note_skipped_steps()
    s.state["terminal"] = True
    s.flush()
    g8 = s.state["gates"]["G8"]
    assert g8["status"] == "not_run" and "smoke,ladder" in g8["detail"], g8
    summ = s.build_summary()
    assert summ["provisional"] is True and summ["provisional_reason"] == "g8_not_run", summ


# Engine provenance (xenodeve/llama.cpp-dkv#1, head 341adb009): LLAMA_DKV_REQUIRE=1 makes a declined DKV context
# fatal; --expect-dkv 0|1 makes dkv-phase4-eval exit 1 on a mismatch; every context prints one DKV_STATUS line and
# the eval tool writes dense_fallbacks (must be 0) and dkv_status into each row.  The suite fails closed on its own
# side too: a bench or ladder row whose DKV_STATUS does not match its arm, that has no DKV_STATUS line, or that
# counted a dense fallback is ERROR, never kept.  The status lines below are SYNTHETIC (the real engine's format,
# tests/test-dkv-paper-eval.cpp in the fork), not captured output.
ST1 = "DKV_STATUS active=1 reason=ok hist_cap=17152 n_ubatch=512 tail=1664 commit=341adb009\n"
ST0 = "DKV_STATUS active=0 reason=not_wanted hist_cap=0 n_ubatch=512 tail=0 commit=341adb009\n"
BENCH_OUT = '[{"n_prompt": 512, "n_gen": 0, "avg_ts": 900.0}, {"n_prompt": 0, "n_gen": 64, "avg_ts": 30.0}]'


def test_make_env_requires_dkv_on_the_dkv_arm_only(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_DKV_REQUIRE", "1")
    s = make_suite("B2", make_state(), tmp_path)
    env, diff = s.make_env(sfa16=True)
    assert env["LLAMA_DKV_REQUIRE"] == "1" and diff["LLAMA_DKV_REQUIRE"] == "1"
    env, diff = s.make_env(sfa16=False)
    assert "LLAMA_DKV_REQUIRE" not in env and "LLAMA_DKV_REQUIRE" not in diff


def _after(argv, flag):
    return argv[argv.index(flag) + 1]


def test_every_eval_invocation_states_the_arm_it_expects(tmp_path):
    s = _eval_suite(tmp_path)
    assert _after(s.build_ladder_argv("sfa16", [16384], 4, 4096, None), "--expect-dkv") == "1"
    assert _after(s.build_ladder_argv("q4_0", [16384], 4, 4096, None), "--expect-dkv") == "0"
    assert _after(s.build_smoke_argv({"sfa16": True, "graphs_off": False}), "--expect-dkv") == "1"
    assert _after(s.build_smoke_argv({"sfa16": False, "graphs_off": False, "kv": "f32"}), "--expect-dkv") == "0"
    seen = []
    s.run_cmd = lambda key, argv, env, diff, use_vram=True: seen.append((argv, env)) or make_res(
        stdout="ROLLBACK_EXACT=1\nSTALE_IDS=0\n", stderr=ST1)
    s.step_rollback()
    argv, env = seen[0]
    assert _after(argv, "--expect-dkv") == "1" and env["LLAMA_DKV_REQUIRE"] == "1"


def _bench_suite(tmp_path, stderr_for, rc_for=lambda key: 0, depths=(0,)):
    s = make_suite("B2", make_state(), tmp_path)
    s.bins["bench"] = "bench"
    s.cfg = dict(s.cfg, bench_depths=list(depths))
    s.run_cmd = lambda key, argv, env, diff, use_vram=True: make_res(
        rc=rc_for(key), stdout=BENCH_OUT if rc_for(key) == 0 else "", stderr=stderr_for(key))
    s.step_bench()
    return s, s.state["results"]


@pytest.mark.parametrize("dense_err,check", [("", "no_status"), (ST1, "mismatch")])
def test_bench_dense_row_that_is_not_proven_dense_is_error(tmp_path, dense_err, check):
    s, r = _bench_suite(tmp_path, lambda key: ST1 if "sfa16" in key else dense_err)
    assert r["bench:sfa16:d0"]["status"] == "OK" and r["bench:sfa16:d0"]["dkv_check"] == "ok"
    rec = r["bench:f16:d0"]
    assert rec["status"] == "ERROR" and rec["dkv_check"] == check, rec


def test_bench_rows_carry_the_status_and_commit(tmp_path):
    s, r = _bench_suite(tmp_path, lambda key: ST1 if "sfa16" in key else ST0)
    for key in ("bench:sfa16:d0", "bench:f16:d0"):
        assert r[key]["status"] == "OK" and r[key]["engine_commit"] == "341adb009", r[key]
        assert r[key]["dkv_status"][0]["commit"] == "341adb009"
    row = [x for x in s.bench_output_rows() if x["mode"] == "f16"][0]
    assert row["engine_commit"] == "341adb009" and row["dkv_check"] == "ok", row


def test_bench_sfa16_unconfirmed_is_error(tmp_path):
    s, r = _bench_suite(tmp_path, lambda key: fixture("i6_ubatch_align.err") if "sfa16" in key else ST0)
    rec = r["bench:sfa16:d0"]
    assert rec["status"] == "ERROR" and rec["dkv_check"] == "mismatch" and rec["sfa16_reason"] == "ubatch_align"
    assert "sfa16->dense(ubatch_align)" in {x["mode"] for x in s.bench_output_rows()}


# Under LLAMA_DKV_REQUIRE=1 a declined SFA16 context dies at creation ("failed to create context"); after a smaller
# depth fit, S-13 would read that as an SFA16 OOM.  It is a mislabelled arm, not a capacity limit.
def test_bench_sfa16_declined_under_require_is_not_an_oom(tmp_path):
    decline = ST0.replace("not_wanted", "scratch_alloc") + "main: error: failed to create context with model 'm'\n"
    s, r = _bench_suite(tmp_path, lambda key: (decline if key.endswith("d4096") else ST1) if "sfa16" in key else ST0,
                        rc_for=lambda key: 1 if key == "bench:sfa16:d4096" else 0, depths=(0, 4096))
    rec = s.bench_map()[("sfa16", 4096)]
    assert rec["status"] == "ERROR" and rec["dkv_check"] == "mismatch", rec


def _ladder_suite(tmp_path, stdout, stderr="", rc=0, mode="sfa16"):
    s = make_suite("B2", make_state(), tmp_path)
    s.bins["eval"] = "eval"
    s.ladder_ppl_tokens = 4096
    s.run_cmd = lambda key, argv, env, diff, use_vram=True: make_res(rc=rc, stdout=stdout, stderr=stderr)
    s.run_ladder_group(mode, [16384], 4)
    return s, s.state["results"][s.ladder_key(mode, 16384, 4)]


def test_ladder_station_with_a_dense_fallback_is_error(tmp_path):
    text = "".join("ARM=%s L=16384 ppl=1.06 needles=4/4 fallbacks=2\n" % a for a in FIVE)
    s, rec = _ladder_suite(tmp_path, text + "DENSE_FALLBACKS=2\n", stderr=ST1, rc=1)
    assert rec["status"] == "ERROR" and rec["dkv_check"] == "dense_fallbacks", rec


def test_ladder_dense_station_from_a_dkv_context_is_error(tmp_path):
    s, rec = _ladder_suite(tmp_path, "ARM=q4_0 L=16384 ppl=1.06 needles=4/4\n", stderr=ST1, mode="q4_0")
    assert rec["status"] == "ERROR" and rec["dkv_check"] == "mismatch", rec


def test_ladder_station_without_dkv_status_is_error(tmp_path):
    s, rec = _ladder_suite(tmp_path, ladder_text(16384, FIVE) + "DKV_ACTIVE=1\n")
    assert rec["status"] == "ERROR" and rec["dkv_check"] == "no_status", rec


# The eval tool's JSON rows carry their own dkv_status and dense_fallbacks; each ladder row keeps them, and the
# commit, so a row read alone still says which build measured it.
def test_ladder_rows_carry_the_status_fallbacks_and_commit(tmp_path):
    rows = [{"arm": a, "L": 16384, "status": "OK", "ppl": 1.06, "needle_hits": 4, "needle_total": 4,
             "dense_fallbacks": 0, "dkv_status": ST1.strip()} for a in FIVE]
    s, rec = _ladder_suite(tmp_path, json.dumps(rows) + "\n", stderr=ST1)
    assert rec["status"] == "OK" and rec["dkv_check"] == "ok" and rec["engine_commit"] == "341adb009", rec
    for row in rec["rows"]:
        assert row["dense_fallbacks"] == 0 and row["engine_commit"] == "341adb009", row
    out = s.ladder_output_rows()
    assert {r["engine_commit"] for r in out} == {"341adb009"} and {r["dkv_check"] for r in out} == {"ok"}


def test_ladder_json_row_with_a_dense_fallback_is_error(tmp_path):
    rows = [{"arm": a, "L": 16384, "status": "OK", "ppl": 1.06, "needle_hits": 4, "needle_total": 4,
             "dense_fallbacks": 1 if a == "halo" else 0, "dkv_status": ST1.strip()} for a in FIVE]
    s, rec = _ladder_suite(tmp_path, json.dumps(rows) + "\n", stderr=ST1, rc=1)
    assert rec["status"] == "ERROR" and rec["dkv_check"] == "dense_fallbacks", rec


# A dirty engine build keeps the existing rule: the row stands, provisional.
def test_dirty_commit_on_a_bench_row_is_provisional_not_error(tmp_path):
    dirty = ST1.replace("341adb009", "341adb009-dirty.1234abcd")
    s, r = _bench_suite(tmp_path, lambda key: dirty if "sfa16" in key else ST0)
    rec = r["bench:sfa16:d0"]
    assert rec["status"] == "OK" and rec["provisional"] is True and rec["engine_commit"] == "341adb009-dirty.1234abcd"


# Review B-H1: the engine stamps "<short9>-dirty.<8 hex>" for a dirty tree and "<fallback>-nogit" when it cannot
# name its source (ggml/cmake/build-stamp.cmake).  Either row is provisional, and so is the run's summary.
@pytest.mark.parametrize("stamp,reason", [
    ("341adb009-dirty.1234abcd", "dirty_engine_build"),
    ("341adb009-dirty.1234abcd stamp_mismatch=1 ggml=341adb009-dirty.1234abcd llama=341adb009-dirty.1234abcd",
     "dirty_engine_build"),
    ("unknown-nogit", "untraceable_engine_build"),
    ("341adb009abc-nogit", "untraceable_engine_build"),
    ("341adb009", None), ("341adb009abc-archive", None)])
def test_engine_fields_marks_every_untraceable_stamp_provisional(stamp, reason):
    f = M.engine_fields(ST1.replace("341adb009", stamp))
    assert f["provisional"] is (True if reason else None) and f["provisional_reason"] == reason, f


def test_nogit_engine_build_makes_the_run_provisional(tmp_path):
    nogit = ST1.replace("341adb009", "unknown-nogit")
    s, r = _bench_suite(tmp_path, lambda key: nogit if "sfa16" in key else ST0)
    assert r["bench:sfa16:d0"]["provisional_reason"] == "untraceable_engine_build", r["bench:sfa16:d0"]
    summ = s.build_summary()
    assert summ["provisional"] is True and "untraceable_engine_build" in summ["provisional_reasons"], summ


# A run that dies before its context exists prints no DKV_STATUS line: that is a real crash/OOM, not an unproven
# arm.  It keeps its own dkv_check ("not_reached"), so S-13's OOM reading and the G4 failure still apply to it.
@pytest.mark.parametrize("mode", ["f16", "sfa16"])
def test_bench_crash_before_any_context_keeps_its_oom_reading(tmp_path, mode):
    crash = "main: error: failed to create context with model 'm'\n"
    s, r = _bench_suite(tmp_path, lambda key: crash if key == "bench:%s:d4096" % mode else
                        (ST1 if "sfa16" in key else ST0),
                        rc_for=lambda key: 1 if key == "bench:%s:d4096" % mode else 0, depths=(0, 4096))
    assert r["bench:%s:d4096" % mode]["dkv_check"] == "not_reached"
    assert s.bench_map()[(mode, 4096)]["status"] == "OOM"
    if mode == "sfa16":
        g4 = s.evaluate_gates()["G4"]
        assert g4["status"] == "fail", g4


# llama-bench and llama-completion only print stamp_mismatch=1 (binaries from different builds) and exit 0; the
# suite must refuse such a row itself (llama.cpp-dkv#1 round 3, M2).
@pytest.mark.parametrize("want", [0, 1])
def test_arm_check_refuses_a_stamp_mismatch(want):
    line = (ST1 if want else ST0).strip() + " stamp_mismatch=1 ggml=341adb009 llama=0ld000000\n"
    status, f = M.dkv_arm_check("OK", line, want)
    assert status == "ERROR" and f["dkv_check"] == "stamp_mismatch", f


# With the expected engine commit given (--engine-commit, the pin's fork_commit), a row from any other build is
# ERROR; an "-archive" stamp (a git-archive build, no .git) matches its commit, a dirty or git-less stamp never does.
@pytest.mark.parametrize("stamp,ok", [
    ("341adb009", True), ("341adb009abc-archive", True), ("341adb009-dirty.1234abcd", False),
    ("unknown-nogit", False), ("0ld000000", False), ("341a", False)])
def test_arm_check_refuses_a_row_from_another_engine_commit(stamp, ok):
    want = "341adb009abc" + "0" * 28
    status, f = M.dkv_arm_check("OK", ST1.replace("341adb009", stamp), 1, want_commit=want)
    assert (status, f["dkv_check"]) == (("OK", "ok") if ok else ("ERROR", "commit_mismatch")), f


def test_arm_check_without_an_expected_commit_does_not_check_it():
    status, f = M.dkv_arm_check("OK", ST1.replace("341adb009", "0ld000000"), 1)
    assert status == "OK" and f["dkv_check"] == "ok", f


def test_bench_passes_the_expected_commit(tmp_path):
    s = make_suite("B2", make_state(), tmp_path)
    s.args.engine_commit = "0" * 40
    s.bins["bench"] = "bench"
    s.cfg = dict(s.cfg, bench_depths=[0])
    s.run_cmd = lambda key, argv, env, diff, use_vram=True: make_res(stdout=BENCH_OUT, stderr=ST1 if "sfa16" in key else ST0)
    s.step_bench()
    assert s.state["results"]["bench:f16:d0"]["dkv_check"] == "commit_mismatch"


def test_ladder_passes_the_expected_commit(tmp_path):
    s = make_suite("B2", make_state(), tmp_path)
    s.args.engine_commit = "0" * 40
    s.bins["eval"] = "eval"
    s.ladder_ppl_tokens = 4096
    s.run_cmd = lambda key, argv, env, diff, use_vram=True: make_res(stdout=ladder_text(16384, FIVE), stderr=ST1)
    s.run_ladder_group("sfa16", [16384], 4)
    assert s.state["results"][s.ladder_key("sfa16", 16384, 4)]["dkv_check"] == "commit_mismatch"


# Review of rev4 (#14): multislot's dense arm took only engine_fields, so a q4_0 row from a DKV-active context, or
# from a build with a stamp mismatch, stayed OK; and neither arm checked --engine-commit.
@pytest.mark.parametrize("err,check", [
    (ST1, "mismatch"), ("", "no_status"),
    (ST0.strip() + " stamp_mismatch=1 ggml=341adb009 llama=0ld000000\n", "stamp_mismatch")])
def test_multislot_dense_arm_must_prove_it_ran_dense(tmp_path, err, check):
    s, _ = _multislot(tmp_path, err)
    rec = s.state["results"]["multislot:q4_0:np4:d32768"]
    assert rec["status"] == "ERROR" and rec["dkv_check"] == check, rec


def test_multislot_rows_from_another_engine_commit_are_error(tmp_path):
    s = make_suite("B1", make_state(), tmp_path)
    s.args.engine_commit = "0" * 40
    s.bins["batched"] = "batched"
    s.cfg = dict(s.cfg, multislot=[32768])
    s.run_cmd = lambda key, argv, env, diff, use_vram=True: make_res(
        stdout=BATCHED_ROW, stderr=ST1 if "sfa16" in key else ST0)
    s.step_multislot()
    for kv in ("q4_0", "sfa16"):
        rec = s.state["results"]["multislot:%s:np4:d32768" % kv]
        assert rec["status"] == "ERROR" and rec["dkv_check"] == "commit_mismatch", rec


# Review A-M1: the rollback (G8) row passed no expected commit, so a rollback from another engine build stood.
def test_rollback_checks_the_expected_commit(tmp_path):
    s = _eval_suite(tmp_path)
    s.args.engine_commit = "0" * 40
    s.run_cmd = lambda key, argv, env, diff, use_vram=True: make_res(
        stdout="ROLLBACK_EXACT=1\nSTALE_IDS=0\nDKV_ACTIVE=1\n", stderr=ST1)
    try:
        s.step_rollback()
    except M.GateFailure:
        pass  # an ERROR rollback row fails G8 closed
    rec = s.state["results"][M.ROLLBACK_KEY]
    assert rec["status"] == "ERROR" and rec["dkv_check"] == "commit_mismatch", rec


def test_sfa16_check_refuses_a_stamp_mismatch():
    status, f = M.sfa16_check("OK", ST1.strip() + " stamp_mismatch=1 ggml=a llama=b\n")
    assert status == "ERROR" and f["dkv_check"] == "stamp_mismatch", f


# The engine commit check is mandatory on a real run: --engine-commit, else <build-dir>/ENGINE_COMMIT, which
# setup_and_build.sh writes from the tarball's git-archive commit id.
def _real_suite(tmp_path, *extra):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"x")
    (tmp_path / "build").mkdir(exist_ok=True)
    args = M.parse_args(["--model-id", "B2", "--gguf", str(gguf), "--build-dir", str(tmp_path / "build"),
                         "--out-dir", str(tmp_path / "out"), *extra])
    return M.Suite(args)


def test_engine_commit_is_read_from_the_build_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("ENGINE_COMMIT", raising=False)
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "ENGINE_COMMIT").write_text("a" * 40 + "\n", encoding="utf-8")
    assert _real_suite(tmp_path).want_commit() == "a" * 40
    assert _real_suite(tmp_path, "--engine-commit", "b" * 40).want_commit() == "b" * 40


def test_a_real_run_without_an_engine_commit_refuses(tmp_path, monkeypatch):
    monkeypatch.delenv("ENGINE_COMMIT", raising=False)
    s = _real_suite(tmp_path)
    with pytest.raises(RuntimeError, match="engine commit"):
        s.run()


# Review A-M2: a resumed out-dir kept rows that another engine commit recorded.  The state names the commit its
# rows were checked against; a resume under another commit, or of rows never commit-checked, is refused.
def _resume(tmp_path, recorded, want, results=None, *extra):
    s = _real_suite(tmp_path, "--engine-commit", want, *extra)
    state = make_state(model_id="B2", gguf=s.gguf, results=results if results is not None else {"a": {}})
    if recorded is not None:
        state["engine_commit"] = recorded
    s.out.mkdir(parents=True, exist_ok=True)
    s.state_path.write_text(json.dumps(state), encoding="utf-8")
    s.load_state()
    return s


@pytest.mark.parametrize("recorded", ["a" * 40, None])
def test_resume_refuses_rows_of_another_engine_commit(tmp_path, monkeypatch, recorded):
    monkeypatch.delenv("ENGINE_COMMIT", raising=False)
    with pytest.raises(RuntimeError, match="--fresh"):
        _resume(tmp_path, recorded, "b" * 40)


def test_resume_of_the_same_engine_commit_continues(tmp_path, monkeypatch):
    monkeypatch.delenv("ENGINE_COMMIT", raising=False)
    s = _resume(tmp_path, "b" * 40, "b" * 40)
    assert s.state["results"] == {"a": {}} and s.state["engine_commit"] == "b" * 40


def test_resume_with_fresh_starts_over_under_the_new_commit(tmp_path, monkeypatch):
    monkeypatch.delenv("ENGINE_COMMIT", raising=False)
    s = _resume(tmp_path, "a" * 40, "b" * 40, None, "--fresh")
    assert s.state["results"] == {} and s.state["engine_commit"] == "b" * 40


def test_a_state_without_rows_takes_the_current_engine_commit(tmp_path, monkeypatch):
    # an early error (no GGUF, no commit) flushes a state with no rows; it must not block the next real run
    monkeypatch.delenv("ENGINE_COMMIT", raising=False)
    s = _resume(tmp_path, None, "b" * 40, {})
    assert s.state["engine_commit"] == "b" * 40


# setup_and_build.sh reads the commit from the tarball bundle.py makes (git archive of the pin's fork_commit) and
# passes it as -DGGML_SOURCE_COMMIT, so an L4 build stamps <12 hex>-archive instead of unknown-nogit.
def _bash():
    """A POSIX bash with git: Git for Windows' own on Windows (bare "bash" there may be WSL's), else PATH's."""
    import os
    import shutil
    git = shutil.which("git")
    if os.name == "nt":
        cand = [Path(git).resolve().parents[i] / "bin" / "bash.exe" for i in (1, 2)] if git else []
        found = [c for c in cand if c.is_file()]
        return str(found[0]) if found else None
    return shutil.which("bash") if git else None


def _tarball_commit(tgz):
    bash = _bash()
    if not bash:
        pytest.skip("no bash with git")
    script = (PHASE4 / "setup_and_build.sh").as_posix()
    # setup_and_build.sh runs under "set -euo pipefail"; so does the function here.
    snippet = 'set -euo pipefail; eval "$(sed -n \'/^tarball_commit() {/,/^}/p\' "$1")"; tarball_commit "$2"'
    return subprocess.run([bash, "-c", snippet, "x", script, Path(tgz).as_posix()],
                          capture_output=True, text=True)


def test_setup_reads_the_commit_of_a_git_archive(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(repo)]
    subprocess.run(git + ["init", "-q"], check=True)
    (repo / "f.txt").write_text("x", encoding="utf-8")
    subprocess.run(git + ["add", "f.txt"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "c"], check=True)
    sha = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    tgz = tmp_path / "a.tar.gz"
    subprocess.run(git + ["archive", "--format=tar.gz", "-o", str(tgz), sha], check=True)
    res = _tarball_commit(tgz)
    assert res.returncode == 0 and res.stdout.strip() == sha, res
    plain = tmp_path / "plain.tar.gz"
    with tarfile.open(plain, "w:gz") as t:
        t.add(repo / "f.txt", arcname="f.txt")
    res = _tarball_commit(plain)
    assert res.returncode != 0 and res.stdout.strip() == "", res


# Review A-H1: git get-tar-commit-id reads only the tar header and exits, so gzip gets SIGPIPE on any archive larger
# than the pipe buffer and, under pipefail, the real 38 MB engine tarball named no commit.  4 MB of random bytes
# (incompressible) overflows the pipe.
def test_setup_reads_the_commit_of_a_large_git_archive(tmp_path):
    import os
    repo = tmp_path / "r"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(repo)]
    subprocess.run(git + ["init", "-q"], check=True)
    (repo / "big.bin").write_bytes(os.urandom(4 * 1024 * 1024))
    subprocess.run(git + ["add", "big.bin"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "c"], check=True)
    sha = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    tgz = tmp_path / "a.tar.gz"
    subprocess.run(git + ["archive", "--format=tar.gz", "-o", str(tgz), sha], check=True)
    assert tgz.stat().st_size > 1024 * 1024
    res = _tarball_commit(tgz)
    assert res.returncode == 0 and res.stdout.strip() == sha, res


def test_setup_passes_the_commit_to_the_build_and_the_suite():
    text = (PHASE4 / "setup_and_build.sh").read_text(encoding="utf-8")
    assert '-DGGML_SOURCE_COMMIT="$SRC_COMMIT"' in text
    assert '"$BUILD/ENGINE_COMMIT"' in text
    assert "MANIFEST_SOURCE_COMMIT" in text


# Engine review round 4 (M-a): an "-archive" stamp says the build is exactly the archived commit, so setup must not
# edit the extracted source; an engine whose eval tool lacks -ctk/-ctv stops the setup instead of being patched.
def test_setup_never_patches_the_extracted_engine_source():
    text = (PHASE4 / "setup_and_build.sh").read_text(encoding="utf-8")
    assert "patching dkv-phase4-eval" not in text
    assert "text.replace(anchor" not in text
    assert 'die "the pinned dkv-phase4-eval does not accept -ctk/-ctv' in text


# Review A-M3: the VM proves only that the rows match the tarball's commit.  On this PC the aggregator checks every
# row against pin.json's fork_commit (commit_matches' rule); a run that does not match, or names no commit, is
# "not-pinned", never final.
def _pin_case(tmp_path, monkeypatch, members, pin=None):
    sess, runs, backups = _agg(tmp_path, monkeypatch)
    make_pack(sess / "suite.tar.gz", {"suite_out/summary.json": _summ(), **members})
    return A.summarize_session("p4x", runs=str(runs), backups=str(backups), pin=pin)


@pytest.mark.parametrize("stamps,pinned", [
    ((PINNED,), True), ((PIN_COMMIT[:12] + "-archive", PINNED + "," + PINNED), True),
    (("0ld000000",), False), ((PINNED, "0ld000000"), False), ((PINNED + "-dirty.1234abcd",), False),
    (("unknown-nogit",), False)])
def test_aggregate_checks_every_row_against_the_pin(tmp_path, monkeypatch, stamps, pinned):
    out = _pin_case(tmp_path, monkeypatch, {"suite_out/run_state.json": _state(*stamps)})
    assert out["pinned"] is pinned and out["status"] == ("final" if pinned else "not-pinned"), out
    assert out["pin_commit"] == PIN_COMMIT


def test_aggregate_run_naming_no_engine_commit_is_not_pinned(tmp_path, monkeypatch):
    out = _pin_case(tmp_path, monkeypatch, {"suite_out/run_state.json": {"model_id": "B1", "results": {"a": {}}}})
    assert out["pinned"] is False and out["status"] == "not-pinned", out


def test_aggregate_checks_the_csv_and_multislot_rows_too(tmp_path, monkeypatch):
    bench = "mode,depth,status,engine_commit\nsfa16,0,OK,0ld000000\n"
    out = _pin_case(tmp_path, monkeypatch, {"suite_out/run_state.json": _state(),
                                            "suite_out/bench_sweep.csv": bench})
    assert out["status"] == "not-pinned" and "0ld000000" in out["engine_commits"], out
    multi = {"rows": [{"kv_type": "sfa16", "engine_commit": "0ld000000"}]}
    out = _pin_case(tmp_path / "m", monkeypatch, {"suite_out/run_state.json": _state(),
                                                  "suite_out/multislot.json": multi})
    assert out["status"] == "not-pinned", out


def test_aggregate_without_a_readable_pin_is_not_pinned(tmp_path, monkeypatch):
    out = _pin_case(tmp_path, monkeypatch, {"suite_out/run_state.json": _state()}, pin=str(tmp_path / "no.json"))
    assert out["pinned"] is False and out["status"] == "not-pinned", out


@pytest.mark.parametrize("stamp", ["341adb009", "341adb009abc-archive", "341adb009-dirty.1234abcd",
                                   "unknown-nogit", "0ld000000", "341a", ""])
def test_aggregate_uses_the_suite_commit_rule(stamp):
    want = "341adb009abc" + "0" * 28
    assert A.commit_matches(stamp, want) == M.commit_matches(stamp, want)


# Review LOW: the expected commit is exactly 40 lowercase hex; no DKV_STATUS line proves no commit; a stamp is text.
@pytest.mark.parametrize("bad", ["3fabecc49", "A" * 40, "g" * 40, "a" * 41, " " + "a" * 40])
def test_engine_commit_must_be_a_full_lowercase_sha(tmp_path, monkeypatch, bad):
    monkeypatch.delenv("ENGINE_COMMIT", raising=False)
    with pytest.raises(SystemExit):
        M.parse_args(["--model-id", "B2", "--gguf", "m.gguf", "--engine-commit", bad])
    monkeypatch.setenv("ENGINE_COMMIT", bad)
    with pytest.raises(SystemExit):
        M.parse_args(["--model-id", "B2", "--gguf", "m.gguf"])


def test_engine_commit_full_sha_and_empty_env_are_accepted(monkeypatch):
    monkeypatch.setenv("ENGINE_COMMIT", "")
    assert M.parse_args(["--model-id", "B2", "--gguf", "m.gguf"]).engine_commit is None
    monkeypatch.setenv("ENGINE_COMMIT", "a" * 40)
    assert M.parse_args(["--model-id", "B2", "--gguf", "m.gguf"]).engine_commit == "a" * 40


def test_build_check_without_a_status_line_cannot_prove_the_commit():
    assert M.build_check([], "a" * 40) == "commit_unproven"
    assert M.build_check([]) is None


def test_eval_tool_fallback_needs_a_status_line_once_a_commit_is_expected():
    status, f = M.sfa16_check("OK", "DKV_ACTIVE=1\n", eval_tool=True, want_commit="a" * 40)
    assert status == "ERROR" and f["dkv_check"] == "commit_unproven", f
    status, f = M.sfa16_check("OK", "DKV_ACTIVE=1\n", eval_tool=True)
    assert status == "OK" and f["sfa16_confirmed"] is True and "dkv_check" not in f, f


@pytest.mark.parametrize("status", ["OOM", "ERROR", "TIMEOUT"])
def test_a_crash_before_any_status_line_keeps_its_reading(status):
    got, f = M.sfa16_check(status, "CUDA error: out of memory\n", eval_tool=True, want_commit="a" * 40)
    assert got == status and "dkv_check" not in f, f


@pytest.mark.parametrize("stamp", ["012345678", "123456789"])
def test_an_all_digit_commit_stays_text(stamp):
    line = ST1.replace("341adb009", stamp)
    assert M.parse_dkv_status(line)[0]["commit"] == stamp
    status, f = M.dkv_arm_check("OK", line, 1, want_commit=stamp + "a" * 31)
    assert status == "OK" and f["dkv_check"] == "ok" and f["engine_commit"] == stamp, f


# #182: the 14B/12B paper rows run on an L4, so the VM build needs the paper instrument and the tokenizer the corpus
# and RULER prompts were made with, both required (a missing one stops the setup) and both in the build manifest.
def test_setup_builds_and_records_the_paper_tools():
    text = (PHASE4 / "setup_and_build.sh").read_text(encoding="utf-8")
    assert "for t in llama-bench llama-completion dkv-phase4-eval dkv-paper-eval llama-tokenize; do" in text
    assert 'PAPER_EVAL_BIN=$(find_bin dkv-paper-eval) || die' in text
    assert 'TOKENIZE_BIN=$(find_bin llama-tokenize) || die' in text
    assert '"dkv-paper-eval":' in text and '"llama-tokenize":' in text
    # a build manifest from before the paper tools must not be reused (it would skip building them)
    assert 'for need in ("dkv-paper-eval", "llama-tokenize"):' in text


def _manifest_ok(out, sha):
    bash = _bash()
    if not bash:
        pytest.skip("no bash with git")
    script = (PHASE4 / "setup_and_build.sh").as_posix()
    snippet = ('set -euo pipefail; eval "$(sed -n \'/^manifest_ok() {/,/^}/p\' "$1")"; OUT="$2"; ACTUAL_SHA="$3"; '
               'if manifest_ok; then echo REUSE; else echo REBUILD; fi')
    return subprocess.run([bash, "-c", snippet, "x", script, Path(out).as_posix(), sha],
                          capture_output=True, text=True)


# #182 review L3: run the real manifest_ok; a manifest from before the paper tools makes the setup rebuild.
def test_setup_rebuilds_from_a_manifest_without_the_paper_tools(tmp_path):
    import json
    bins = {}
    for name in ("llama-bench", "llama-completion", "dkv-phase4-eval", "dkv-paper-eval", "llama-tokenize"):
        p = tmp_path / name
        p.write_bytes(b"x")
        bins[name] = {"path": p.as_posix(), "sha256": "0" * 64}
    m = {"source": {"sha256": "ab" * 32, "fork_commit": "c" * 40},
         "build": {"eval_cache_type_patch": {"state": "native"}}, "binaries": bins}
    (tmp_path / "build_manifest.json").write_text(json.dumps(m), encoding="utf-8")
    r = _manifest_ok(tmp_path, "ab" * 32)
    assert r.stdout.strip() == "REUSE", r.stderr
    for gone in ("dkv-paper-eval", "llama-tokenize"):
        old = dict(m, binaries={k: v for k, v in bins.items() if k != gone})
        (tmp_path / "build_manifest.json").write_text(json.dumps(old), encoding="utf-8")
        assert _manifest_ok(tmp_path, "ab" * 32).stdout.strip() == "REBUILD", gone


# #182 review L1: "export X=$(cmd)" hides cmd's failure from set -e; a hash must be a plain assignment first.
def test_setup_never_hides_a_failed_command_behind_export():
    import re
    text = (PHASE4 / "setup_and_build.sh").read_text(encoding="utf-8")
    assert not re.findall(r"^\s*export\s+\w+=\$\(", text, re.M)
