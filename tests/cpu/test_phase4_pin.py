"""#180: the Phase 4 suite is versioned here and the DKV engine is pinned by a patch.

A clone of this repo alone must rebuild the engine source that produced the Phase 4 numbers:
upstream llama.cpp at ``pin.json["upstream_commit"]`` plus ``pin.json["patch"]`` equals fork commit
``pin.json["fork_commit"]``. These tests guard the pin's internal consistency; the apply-and-compare
check needs the upstream tree and is recorded in the PR instead.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIN_DIR = ROOT / "third_party" / "llama.cpp-dkv"
PLANS = ROOT / "phase4" / "plans"
SHA = re.compile(r"^[0-9a-f]{40}$")


def _pin() -> dict:
    return json.loads((PIN_DIR / "pin.json").read_text(encoding="utf-8"))


def test_pin_names_full_commits_and_the_fork():
    pin = _pin()
    assert SHA.match(pin["upstream_commit"])
    assert SHA.match(pin["fork_commit"])
    assert pin["fork_repo"] == "xenodeve/llama.cpp-dkv"


def test_patch_hash_matches_pin():
    pin = _pin()
    data = (PIN_DIR / pin["patch"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == pin["patch_sha256"]


def test_readme_states_the_pinned_commits():
    pin = _pin()
    readme = (PIN_DIR / "README.md").read_text(encoding="utf-8")
    assert pin["fork_commit"] in readme
    assert pin["upstream_commit"] in readme
    for key in ("fork_branch", "source_tarball_sha256", "tree_after_apply"):
        assert pin[key] in readme, key
    assert "cannot reproduce" in readme


def test_every_plan_parses_and_uploads_the_suite_and_the_pinned_source():
    # 13 = the rev 3 plans imported in #180; a new plan is a deliberate change to this count.
    plans = sorted(PLANS.glob("plan-*.json"))
    assert len(plans) == 13, [p.name for p in plans]
    for p in plans:
        text = p.read_text(encoding="utf-8")
        json.loads(text)
        assert "run_vm_suite.py" in text, p.name
        assert "llamacpp-dkv-src.tar.gz" in text, p.name


def test_phase4_readme_gives_rerun_steps():
    readme = (ROOT / "phase4" / "README.md").read_text(encoding="utf-8")
    assert "## Re-run" in readme
    assert "aggregate_phase4.py" in readme


def test_pin_is_the_reviewed_engine_with_build_provenance():
    # #182: Phase 4 rev 4 runs need the engine that stamps every DKV_STATUS line with its commit
    # (llama.cpp-dkv#1, -DGGML_SOURCE_COMMIT); the rev 3 pin predates it and stays as history.
    pin = _pin()
    assert pin["fork_branch"] == "main"
    assert pin["patch"].startswith("phase4-rev4")
    assert (PIN_DIR / "phase4-rev3.patch").is_file()
    readme = (PIN_DIR / "README.md").read_text(encoding="utf-8")
    assert "## Pin: Phase 4 rev 4" in readme and "## History: Phase 4 rev 3" in readme


def test_pin_is_the_188_engine_with_diag_provenance():
    # #188: fork main fast-forwarded to aee8db5b9: e1e3b7690 plus diagnostic knobs (all off by default), FA dispatch
    # counts and reference provenance stamps. Default identity with e1e3b7690 is measured (B71) and aee8db5b9 equals
    # the measured e77e1b1cd build byte-for-byte (B73). e1e3b7690 and 3fabecc49 stay rebuildable as history.
    pin = _pin()
    assert (PIN_DIR / "phase4-rev4-188b.patch").is_file()   # #227 moved the pin on; 188b stays as history
    assert (PIN_DIR / "phase4-rev4.patch").is_file() and (PIN_DIR / "phase4-rev4-188.patch").is_file()
    readme = (PIN_DIR / "README.md").read_text(encoding="utf-8")
    assert "## History: Phase 4 rev 4, first engine (3fabecc49)" in readme
    assert "## History: Phase 4 rev 4, engine update #188 (e1e3b7690)" in readme
    for sha in ("3fabecc49cc9d4ad95ad60d9f97c62fc0901cf63", "e1e3b769009f6471b89004b466db533c7d9208a5"):
        assert sha in readme, sha
    rebuild = readme.split("## Rebuild", 1)[1].split("```", 2)[1]   # the commands someone copies
    assert "git checkout %s" % pin["fork_commit"] in rebuild and pin["patch"] in rebuild, rebuild
    for knob in ("LLAMA_DKV_PREFILL", "LLAMA_DKV_UMAX_FIX", "LLAMA_DKV_DIAG_FA_VEC", "LLAMA_DKV_DIAG_FLOAT_MATMUL",
                 "LLAMA_DKV_DIAG_ROT_V_UNQUANT", "fa_prefill"):
        assert knob in readme, knob


def test_phase4_readme_says_which_check_proves_the_pin():
    # #182 review A-M3: the VM matches rows to the tarball's commit; only the aggregator matches them to the pin.
    text = " ".join((ROOT / "phase4" / "README.md").read_text(encoding="utf-8").split())
    assert "the commit it read from the tarball" in text
    assert "`aggregate_phase4.py` checks every row against `pin.json` `fork_commit`" in text
    assert "`not-pinned`" in text


def test_222_227_pin_stays_as_history():
    # #222 + #227: a12c169a1 (prefill buffers freed on decode, LLAMA_DKV_SEL_RULE) was the pin until the controller
    # (#227 D1-D4) moved it on; its patch stays rebuildable.
    assert (PIN_DIR / "phase4-rev4-227.patch").is_file()
    readme = (PIN_DIR / "README.md").read_text(encoding="utf-8")
    assert "## History: Phase 4 rev 4, prefill buffers freed on decode (#222) and the per-step refine count (#227)" in readme
    assert "a12c169a12c80c724640e610f9d55535dad6a3e3" in readme
    for knob in ("LLAMA_DKV_DIAG_HOLD_PREFILL", "LLAMA_DKV_SEL_RULE", "HIST_CAP"):
        assert knob in readme, knob


def test_227_controller_knob_pin_stays_as_history():
    # #227 D1-D4: 8b8e81079 (controller as an opt-in knob, shared ring) was the pin until D6 made the controller the
    # default; its patch stays rebuildable.
    assert (PIN_DIR / "phase4-rev4-227d.patch").is_file()
    readme = (PIN_DIR / "README.md").read_text(encoding="utf-8")
    assert "## History: Phase 4 rev 4, realtime refine-count controller as a knob (#227 D1-D4)" in readme
    assert "8b8e8107965d5f61ca075a9a85e393c5a63f6a78" in readme
    for knob in ("LLAMA_DKV_DIAG_RING_SHARED", "ring_copies", "LLAMA_DKV_DIAG_COV_CURVE"):
        assert knob in readme, knob


def test_227_controller_default_pin_stays_as_history():
    # #227 D6: 04a141260 made the controller the default; #239 replaced it as the pin. Its patch stays rebuildable.
    assert (PIN_DIR / "phase4-rev4-227e.patch").is_file()
    readme = (PIN_DIR / "README.md").read_text(encoding="utf-8")
    assert "## History: Phase 4 rev 4, the refine-count controller is the default (#227 D6)" in readme
    for text in ("04a14126008a716c34140bca816cfe9c2e30aea5", "LLAMA_DKV_SEL_CTRL=off", "0.92,1.79,0.5717,0.9"):
        assert text in readme, text


def test_239_controller_fallback_pin_stays_as_history():
    # #239: 7594a4469 added the default controller's fixed-K fallback; #241 replaced it as the pin. Its patch stays rebuildable.
    assert (PIN_DIR / "phase4-rev4-239.patch").is_file()
    readme = (PIN_DIR / "README.md").read_text(encoding="utf-8")
    assert "## History: Phase 4 rev 4, the default controller falls back to the fixed K (#239)" in readme
    for text in ("7594a44692e319c96384f64278c2edea0db09715", "ctrl_fallback=fixed_k", "ctrl_alloc",
                 "LLAMA_DKV_TEST_CTRL_INIT_ENOMEM"):
        assert text in readme, text


def test_241_k2b_sort_pin_stays_as_history():
    # #241: de73dd632 made K2b sort once under the controller; the refine cache replaced it as the pin. Its patch stays
    # rebuildable.
    assert (PIN_DIR / "phase4-rev4-241.patch").is_file()
    readme = (PIN_DIR / "README.md").read_text(encoding="utf-8")
    assert "## History: Phase 4 rev 4, K2b sorts once under the controller (#241)" in readme
    for text in ("de73dd632a2f9d53e31420c2a8f21cf29b625754", "72.34", "ctrl_sort", "PREREG-K2B"):
        assert text in readme, text


def test_pin_is_the_241_refine_cache_engine():
    # #241: fork main = merge of fork PR #12. An opt-in unit-keyed refine cache (LLAMA_DKV_REFINE_CACHE); unset is the
    # old path. PREREG-C241 C1-C4 passed; re-gated on 6d7964860, whose tree 99323ca9 is also f01b0f059's and this merge's.
    pin = _pin()
    assert pin["fork_commit"] == "ba903a7d1159ed9e8d81555f3270d86aad79c244"
    assert pin["patch"] == "phase4-rev4-241-cache.patch"
    assert pin["tree_after_apply"] == "99323ca97a3a3551a252b7506ce7f13b1c45a150"
    readme = (PIN_DIR / "README.md").read_text(encoding="utf-8")
    assert "## Pin: Phase 4 rev 4, opt-in refine cache (#241)" in readme
    for text in ("LLAMA_DKV_REFINE_CACHE", "LLAMA_DKV_TEST_CACHE_ENOMEM", "PREREG-C241", "47.36", "0.660"):
        assert text in readme, text
