"""Paper-grade runner: drives ``dkv-paper-eval`` one process per arm, interleaved per document (PROTOCOL §2).

KL rows (``--only kl``): for each document of the chosen set and each length L, the reference arm (the plan's first:
dense, or q8_0 at a length dense does not fit, PROTOCOL §5) runs first with ``--ref-write`` (fp32 full-vocab
log-softmax of the S scored positions), then every other arm with ``--ref-read`` (and ``--ref-ctk/--ref-ctv`` = the
reference arm's KV type, which the engine checks against the writer) on the same file, in plan order; KL rows record
``ref_arm``/``ref_ctk``/``ref_ctv``. The ref file (one per (doc, L), one-entry index) is deleted after
that group's arms. A window arm (``"window": W`` or ``"tail"``) is the truncation control: dense KV,
``--context-window W``; ``"tail"`` takes W from SFA16's ``DKV_STATUS tail=`` in this run.

RULER rows (``--only ruler``): for each prompts file ``<task>-<L>.jsonl`` written by ``phase4.paper.ruler``, each
RULER arm runs ``--mode generate`` over the pending prompts (token ids, so the measured length is what runs), and
every answer is scored with RULER's string match.

Every row records: fork commit (DKV_STATUS), sha256 of the binary and the DLLs beside it, GGUF sha256, GPU name +
driver + used MiB of every card (nvidia-smi, before the call), CUDA_VISIBLE_DEVICES, argv, the LLAMA_DKV_* env, the
DKV_STATUS lines, wall time. Refusals (rev 4's proof, imported): an SFA16 arm that is not ``sfa16_confirmed`` and a
baseline arm with any DKV_STATUS active=1 are REFUSED, a row with no DKV_STATUS line is REFUSED (it names no build),
an SFA16 row whose DKV_STATUS prefill=/umax_fix= (and tail_keep=/sink= when the arm names one) is not what the
arm's env asked for is REFUSED (#188, knob_mismatch), any row whose DKV_STATUS float_matmul= is not the arm's
LLAMA_DKV_DIAG_FLOAT_MATMUL is REFUSED (#188 B54, float_matmul_mismatch), and so is any row that did not run the
arm's attention path (#188 B61-B67; the refusal names the rule): the row's prefill_one is not the arm's "prefill_one"
(prefill_one_mismatch), DKV_STATUS fa_vec= is not the arm's LLAMA_DKV_DIAG_FA_VEC (fa_vec_mismatch), a batched
FA_VEC row counted an MMA-F16 prefill dispatch (fa_path_unclean), the row's cublas_compute is not the arm's
GGML_CUDA_CUBLAS_COMPUTE_TYPE (cublas_mismatch), or the KV cache's rotation-off warning does not match the arm's
LLAMA_ATTN_ROT_DISABLE (rot_mismatch). An SFA16 row must carry a DKV_DIAG line (the runner sets LLAMA_DKV_DIAG=1)
whose sel_mode / sel_units, read back from the core, are the arm's LLAMA_DKV_DIAG_SEL_UNITS (sel_mismatch,
sel_unproven), and one whose DKV_STATUS names ctrl_fallback= (#239: the default controller's ring did not fit VRAM, so
the engine ran the fixed K) is REFUSED as ctrl_fallback; rows record sel_mode and sel_units.
A quantized arm's name carries its rotation (check_arm): q8_0 / q8_0_* run
LLAMA_ATTN_ROT_DISABLE=1 (the plain bar), q8_0_rot / q8_0_rot_* the upstream default (744c0c731). A SKIP row is judged on
its DKV_STATUS and the warning only (the engine writes it before any scored run),
and the run stops at the first refusal instead of burning every document (a KL refusal is an ERROR row, exit 1;
a RULER one stays REFUSED, exit 3). That is the backstop: every call
passes ``--expect-dkv 0|1`` and the SFA16 arm runs with ``LLAMA_DKV_REQUIRE=1``, so the engine (llama.cpp-dkv#1) exits
1 on a mismatch and the row is ERROR. A KL row is also ERROR when it counted a dense fallback (``dense_fallbacks`` > 0
or absent) or, read against a reference, when ``ref_dkv_status`` is not a dense (active=0) writer or names another
matmul path (float_matmul=) or, against the reference arm, another prefill_one / fa_vec / cublas_compute stamp in
the reference header; rows carry
``fork_commit`` and, for ``--ref-read`` rows, ``ref_fork_commit``.

A length dense does not fit (PROTOCOL §5, e.g. 8B at 128K on 16 GB) is its own plan whose first arm is
``{"name": "q8_0", "ctk": "q8_0", "ctv": "q8_0"}``: KL there is "vs q8_0" (rows record ``ref_arm``/``ref_ctk``/
``ref_ctv``; analyze reports ``kl_vs`` per length), q8_0 has no KL of its own (Q2 SFA16 - q8_0 reads
"baseline_is_the_reference"), and any dense* arm in that plan, including its A/A arm, must run q8_0 too. Give it its
own ``out_dir`` and lengths. analyze takes the reference and the dense KV type per (model, L), so these rows may sit
beside the f16-reference lengths of the same model, but one model's rows must still come from one build (GGUF,
fork, binary, GPU): rows run on another GPU (an L4) are analysed in their own ``--rows`` call.

Pin: every row records ``pin_commit`` (third_party/llama.cpp-dkv/pin.json ``fork_commit``, or --engine-commit, 40
hex); a row whose DKV_STATUS stamps are not one clean build of it (rev 4's build_check: commit_mismatch,
stamp_mismatch; a row with no line is refused first as no_dkv_status) stops the run: a KL row is ERROR (exit 1), a
RULER row stays REFUSED (exit 3). A dirty or git-less stamp never matches.

Bindings (checked before each half's first call, KL then RULER; ERROR on a mismatch): the PG19 manifest must
name the plan's GGUF sha256 for the docs' tag and the docs + index files by sha256; the RULER manifest must name
the GGUF, ``pilot`` equal to --pilot, and exactly the prompts files in the directory, by sha256. Rows carry those
shas.

Resume: rows are append-only JSONL with fsync; a key whose row is OK or SKIP is done and never re-run. A group whose
reference row is done but whose ref file is gone regenerates the ref (logged in ``ref_regen.jsonl``) without a second
reference row. A done row that no longer matches its arm's path (the float_matmul and path_mismatch rules against the
plan as it is now) stops the resume: use a new out_dir.

  python -m phase4.paper.run --plan plan.json (--prereg-config prereg.json | --pilot) [--only kl|ruler]

Plan (JSON): model, gguf, engine (argv prefix, e.g. ["C:/.../dkv-paper-eval.exe"]), out_dir, cuda_visible_devices,
common_args (e.g. ["-ngl", "99"]), timeout_s, kl {docs, index, lengths, score}, arms [{name, ctk, ctv, sfa16, window,
prefill_one, env}] (env: LLAMA_DKV_* plus the path switches LLAMA_ATTN_ROT_DISABLE / GGML_CUDA_CUBLAS_COMPUTE_TYPE;
no LLAMA_* / GGML_* switch is inherited; prefill_one, FA_VEC and the cuBLAS type: KL arms only) (a KV-type name, one of
KV_TYPES or <type>_..., must equal its ctk and ctv; SFA16 arms say "sfa16": true),
ruler {prompts_dir, pilot_prompts_dir, arms, ctx_margin}, engine_lock {python, script, gpu, owner} (required:
research.md §6's engine_lock.py, acquired with --gpu for the run; there is no dry-run mode, so every run holds it).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from phase4.paper import common, ruler

EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 3
DONE = ("OK", "SKIP")
KL_METRICS = ("kl_mean", "kl_p50", "kl_p90", "kl_p99", "top1_agree", "nll_mean", "ref_nll_mean")
RUNNER_SHA256 = common.sha256_file(__file__)
# A child that never started: Windows STATUS_DLL_INIT_FAILED, no output at all. Seen when several pytest / engine
# processes start at once on this PC (#182 flake, 2026-12-11); the process ran nothing, so a bounded relaunch is safe.
NEVER_STARTED = 0xC0000142
LAUNCH_RETRIES = 3
LAUNCH_BACKOFF_S = 2.0
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)   # research.md §6: no window on the developer's display
safe_name = common.SUITE.safe_name


class Refused(Exception):
    pass


# the engine's own list (tools/dkv-common/dkv-tool-common.h arm_is_kv_type): an arm named one of these runs that type
KV_TYPES = ("f16", "bf16", "f32", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl")


def kv_types(arm):
    """(ctk, ctv) passed to the engine; (None, None) for an SFA16 arm, whose K/V are the DKV state, not -ctk/-ctv."""
    if arm.get("sfa16"):
        return None, None
    ctk = arm.get("ctk", "f16")
    return ctk, arm.get("ctv", ctk)


SWITCH_VALUES = ("0", "1")   # LLAMA_DKV_DIAG_FLOAT_MATMUL / _FA_VEC, LLAMA_ATTN_ROT_DISABLE: the engine ignores the rest
# ggml-cuda.cu (ggml_cuda_mul_mat_cublas): every other value warns and runs the default GEMM, so it proves nothing
CUBLAS_TYPES = ("f32", "fp32", "f16", "fp16", "bf16", "auto")
# the KV types the KV cache rotates (src/llama-kv-cache.cpp: ggml_is_quantized); the name says which bar the row is
QUANT_KV_TYPES = tuple(t for t in KV_TYPES if t not in ("f16", "bf16", "f32"))


def arm_switch(arm, key, absent="0"):
    """The arm's env value for ``key`` as the engine receives it (arm_env passes str(v)); ``absent`` when unset."""
    return str((arm.get("env") or {}).get(key, absent))


def check_arm(arm):
    """An arm's name is bound to what it runs: a name that is a KV type (or ``<type>_...``) must carry exactly that
    ``ctk`` and ``ctv``; an SFA16 arm says ``"sfa16": true`` and passes no -ctk/-ctv; a name with ``sfa16`` in it
    is not run as a dense arm."""
    name = arm["name"]
    if arm.get("sfa16") not in (None, False, True):
        raise ValueError("arm %s: sfa16 must be true or false, got %r" % (name, arm.get("sfa16")))
    if "prefill_one" in arm and type(arm["prefill_one"]) is not bool:
        raise ValueError("arm %s: prefill_one must be true or false, got %r" % (name, arm["prefill_one"]))
    for key in ("LLAMA_DKV_DIAG_FA_VEC", "LLAMA_ATTN_ROT_DISABLE"):   # refused before a GPU run, not after (#188)
        if arm_switch(arm, key) not in SWITCH_VALUES:
            raise ValueError("arm %s: %s=%r is not 0 or 1" % (name, key, arm_switch(arm, key)))
    if arm_sel(arm)[0] == "invalid":   # the engine warns and keeps the default budget
        raise ValueError("arm %s: LLAMA_DKV_DIAG_SEL_UNITS=%r is not all or a unit count" % (name, arm_sel(arm)[1]))
    env = arm.get("env") or {}
    if "LLAMA_DKV_SEL_RULE" in env:   # #227: the engine warns and refuses the rule in both cases
        if "LLAMA_DKV_DIAG_SEL_UNITS" in env:
            raise ValueError("arm %s: LLAMA_DKV_SEL_RULE is refused beside LLAMA_DKV_DIAG_SEL_UNITS" % name)
        if arm_rule(arm) is None:
            raise ValueError("arm %s: LLAMA_DKV_SEL_RULE=%r is not a,p[,lo] (a > 0, 0 <= p <= 2, plain decimals)"
                             % (name, env["LLAMA_DKV_SEL_RULE"]))
    v = arm_switch(arm, "LLAMA_DKV_SEL_CTRL", "off")
    if v != "off":   # #227 D6: the engine warns and runs the fixed K on any setting it refuses; refuse it before a run
        if "LLAMA_DKV_SEL_RULE" in env:
            raise ValueError("arm %s: LLAMA_DKV_SEL_CTRL is refused beside LLAMA_DKV_SEL_RULE" % name)
        mode, units = arm_sel(arm) if "LLAMA_DKV_DIAG_SEL_UNITS" in env else (None, None)
        if parse_sel_ctrl(v, units if mode == "count" else None if mode is None else -1) is None:
            raise ValueError("arm %s: LLAMA_DKV_SEL_CTRL=%r is not off or tau,gamma,m0,alpha in the engine's ranges "
                             "(alone tau < 1; beside DIAG_SEL_UNITS a positive count)" % (name, v))
    for k in env:   # #188: a knob without a stamp in the row would let two rows that ran differently look alike
        if k.startswith("LLAMA_DKV_") and k not in PROVEN_KNOBS:
            raise ValueError("arm %s: %s is a DKV knob no row proves (allowed: %s)"
                             % (name, k, ", ".join(sorted(PROVEN_KNOBS))))
    if "LLAMA_DKV_HIST_CAP" in env and not re.fullmatch(r"[1-9][0-9]*", arm_switch(arm, "LLAMA_DKV_HIST_CAP")):
        raise ValueError("arm %s: LLAMA_DKV_HIST_CAP=%r is not a positive integer (the engine's atoll would keep "
                         "its default or read a prefix)" % (name, env["LLAMA_DKV_HIST_CAP"]))
    if "GGML_CUDA_CUBLAS_COMPUTE_TYPE" in env and arm_switch(arm, "GGML_CUDA_CUBLAS_COMPUTE_TYPE").lower() not in CUBLAS_TYPES:
        raise ValueError("arm %s: GGML_CUDA_CUBLAS_COMPUTE_TYPE=%r is not one of %s (ggml runs the default GEMM)"
                         % (name, env["GGML_CUDA_CUBLAS_COMPUTE_TYPE"], "/".join(CUBLAS_TYPES)))
    for t in QUANT_KV_TYPES:   # q8_0 is rotation off (the plain bar), q8_0_rot the upstream default (744c0c731)
        if name == t or name.startswith(t + "_"):
            want = "0" if "rot" in name[len(t):].split("_") else "1"
            if arm_switch(arm, "LLAMA_ATTN_ROT_DISABLE") != want:
                raise ValueError("arm %s: a %s arm %s the KV rotation, so LLAMA_ATTN_ROT_DISABLE must be %s"
                                 % (name, t, "keeps" if want == "0" else "turns off", want))
    for t in KV_TYPES:
        if name == t or name.startswith(t + "_"):
            if arm.get("sfa16") or arm.get("ctk") != t or arm.get("ctv") != t:
                raise ValueError("arm %s: a %s arm runs ctk/ctv %s and no SFA16, got %r/%r sfa16=%r"
                                 % (name, t, t, arm.get("ctk"), arm.get("ctv"), arm.get("sfa16")))
    if name.startswith("dense"):   # the reference, the A/A arm, the RULER reference: their KV type is declared
        if arm.get("sfa16") or not arm.get("ctk") or arm.get("ctk") != arm.get("ctv"):
            raise ValueError("arm %s: a dense arm declares ctk == ctv and no SFA16, got %r/%r sfa16=%r"
                             % (name, arm.get("ctk"), arm.get("ctv"), arm.get("sfa16")))
    if arm.get("sfa16"):
        if "ctk" in arm or "ctv" in arm or arm.get("window"):
            raise ValueError("arm %s: an SFA16 arm takes no ctk/ctv/window" % name)
    elif "sfa16" in name.lower():
        raise ValueError("arm %s: named sfa16 but not \"sfa16\": true" % name)


def gpu_query():
    """Every card: index, name, driver, used MiB (nvidia-smi, PCI bus order); None without nvidia-smi."""
    exe = common.SUITE.nvidia_smi_path()
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=index,name,driver_version,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout
    except Exception:
        return None
    cards = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 4 and parts[0].isdigit():
            cards.append({"index": int(parts[0]), "name": parts[1], "driver": parts[2],
                          "used_mib": int(parts[3]) if parts[3].isdigit() else None})
    return cards


def binary_hashes(exe):
    """sha256 of the engine and every shared library beside it (the SFA16 adapter lives in ggml-cuda.dll on Windows,
    libggml-cuda.so on a Linux L4)."""
    exe = Path(exe)
    if not exe.exists() or exe.suffix == ".py":
        return {exe.name: common.sha256_file(exe)} if exe.exists() else {}
    out = {exe.name: common.sha256_file(exe)}
    libs = {p for pat in ("*.dll", "*.so", "*.so.*") for p in exe.parent.glob(pat)
            if p.is_file() and not p.is_symlink()}   # a SOVERSION alias is the same file, hashed once
    for p in sorted(libs):
        out[p.name] = common.sha256_file(p)
    return out


def cached_sha256(path, cache_path):
    """GGUF sha256, cached by (path, size, mtime) so a multi-GB file is hashed once."""
    st = os.stat(path)
    key = "%s|%d|%d" % (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    cache = json.loads(Path(cache_path).read_text(encoding="utf-8")) if Path(cache_path).exists() else {}
    if key not in cache:
        cache[key] = common.sha256_file(path)
        common.atomic_write_json(cache_path, cache)
    return cache[key]


# Non-DKV switches that change a row's numbers (#188): the quantized-KV rotation (upstream 744c0c731, default on) and
# the cuBLAS compute type of the clean attention path. Never inherited; an arm may set them.
PATH_SWITCHES = ("LLAMA_ATTN_ROT_DISABLE", "GGML_CUDA_CUBLAS_COMPUTE_TYPE")


def arm_env(arm, cuda_visible_devices):
    """Process env: every inherited LLAMA_* / GGML_* switch stripped (#188: no unknown variable may move a row), then the
    arm's own; returns (env, recorded)."""
    env = {k: v for k, v in os.environ.items() if not (k.startswith("LLAMA_") or k.startswith("GGML_"))}
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    if arm.get("sfa16"):
        # a declined DKV context is a context-creation error, not a dense row under an SFA16 label
        env["LLAMA_DKV_SFA16"] = "1"
        env["LLAMA_DKV_REQUIRE"] = "1"
        env["LLAMA_DKV_DIAG"] = "1"   # the DKV_DIAG line proves the selection budget (sel_mismatch, #188)
    for k, v in (arm.get("env") or {}).items():
        if not (k.startswith("LLAMA_DKV_") or k in PATH_SWITCHES):
            raise ValueError("arm %s: only LLAMA_DKV_* env and %s are allowed, got %s"
                             % (arm["name"], "/".join(PATH_SWITCHES), k))
        env[k] = str(v)
    recorded = {k: v for k, v in env.items() if k.startswith("LLAMA_DKV_") or k.startswith("CUDA_") or k in PATH_SWITCHES}
    return env, recorded


def own_output(text):
    """The run's own output: ``--ref-read`` also prints the reference WRITER's DKV_STATUS (``REF_STATUS ...`` on stdout,
    ``dkv-paper-eval: reference written by: ...`` on stderr, tools/dkv-paper-eval/main.cpp), which is a dense line by
    construction and must never be judged as this context's status."""
    return "\n".join(x for x in (text or "").splitlines()
                     if not x.lstrip().startswith("REF_") and "reference written by:" not in x)


# #188: the SFA16 knobs DKV_STATUS reports (prefill/umax_fix always; tail_keep/sink only when either is named), the
# env names that set them and the engine default when neither is set. Values compare as strings, so a non-canonical
# value ("0128") is refused even though the engine reads it as 128: fail closed, write plan values canonically.
# The runner wants the DIAG_ value whenever the arm sets one; the engine takes it only when valid, so a
# malformed DIAG_ value is refused here even if a valid production value is in force (fail closed).
SFA16_KNOBS = (("prefill", ("LLAMA_DKV_DIAG_PREFILL", "LLAMA_DKV_PREFILL"), "refined"),
               ("umax_fix", ("LLAMA_DKV_DIAG_UMAX_FIX", "LLAMA_DKV_UMAX_FIX"), "1"),
               # B41 geometry: the engine prints these only when either knob is named (llama.cpp-dkv 1477ae2f6)
               ("tail_keep", ("LLAMA_DKV_DIAG_TAIL_KEEP",), "1024"),
               ("sink", ("LLAMA_DKV_DIAG_SINK",), "64"))
# The LLAMA_DKV_* knobs an arm may set: each leaves a stamp a row is judged on (SFA16_KNOBS: knob_mismatch; FA_VEC:
# fa_vec_mismatch + the FA dispatch counts; FLOAT_MATMUL: float_matmul; SEL_UNITS: the DKV_DIAG line; HIST_CAP:
# DKV_STATUS hist_cap, hist_cap_mismatch; SEL_RULE: the DKV_DIAG line's rule=, #227; SEL_CTRL: its ctrl=, #227 D6). Any other
# (ROT_V_UNQUANT, REFINE, ECC_*, NO_REUSE, ...) changes a run without a trace, so it is refused (#188).
PROVEN_KNOBS = frozenset([n for _, names, _ in SFA16_KNOBS for n in names]
                         + ["LLAMA_DKV_DIAG_FA_VEC", "LLAMA_DKV_DIAG_FLOAT_MATMUL", "LLAMA_DKV_DIAG_SEL_UNITS",
                            "LLAMA_DKV_HIST_CAP", "LLAMA_DKV_SEL_RULE", "LLAMA_DKV_SEL_CTRL"])


def knob_mismatch(arm, lines):
    """None when every DKV_STATUS line reports the knob values the arm's env asked for. The engine warns and keeps
    its default on an invalid value ("3BIT", "3bit\\r"), so without this an ablation arm could run the default SFA16.
    A line without the field is accepted only when the arm sets no name for that knob."""
    env = arm.get("env") or {}
    for key, names, default in SFA16_KNOBS:
        asked = [n for n in names if n in env]
        want = env[asked[0]] if asked else default
        for d in lines:
            if key not in d:
                if asked:
                    return "knob_unreported:" + key
                continue
            if str(d[key]) != str(want):
                return "knob_mismatch:%s=%s!=%s" % (key, d[key], want)
    return None


def stamp_of(lines, key, absent="0"):
    """A DKV_STATUS field's value when every line agrees, else "mixed"; ``absent`` when no line carries it (an engine
    or run without the knob prints no field)."""
    got = {str(d.get(key, absent)) for d in lines} or {absent}
    return got.pop() if len(got) == 1 else "mixed"


def float_matmul_of(lines):
    """The matmul path DKV_STATUS reports: "0" or "1" when every line agrees (an engine that predates the knob, or a
    run without it, prints no field: "0"), else "mixed"."""
    return stamp_of(lines, "float_matmul")


def arm_float_matmul(arm):
    """The arm's LLAMA_DKV_DIAG_FLOAT_MATMUL as the engine receives it (arm_env passes str(v)); unset is "0"."""
    return arm_switch(arm, "LLAMA_DKV_DIAG_FLOAT_MATMUL")


def float_matmul_mismatch(arm, lines):
    """None when the rows' matmul path is the arm's (#188 B54: LLAMA_DKV_DIAG_FLOAT_MATMUL=1 lowers the KL floor
    ~400x, so the two paths are different instruments). The engine keeps the default path on an invalid value."""
    want = arm_float_matmul(arm)
    if want not in SWITCH_VALUES:
        return "float_matmul_invalid:%r" % want
    got = float_matmul_of(lines)
    return None if got == want else "float_matmul_mismatch:%s!=%s" % (got, want)


def prefill_one_mismatch(arm, row):
    """None when the row ran the arm's prefill path (#188 B61-B67: batched and one-token-per-decode prefill take
    different FlashAttention kernels). A prefill-one arm needs the row to say so; an engine without the field cannot."""
    want = arm.get("prefill_one") is True
    got = row.get("prefill_one")
    return None if (got is True) == want else "prefill_one_mismatch:%s!=%s" % (got, want)


def fa_vec_mismatch(arm, lines):
    """None when DKV_STATUS fa_vec= is the arm's LLAMA_DKV_DIAG_FA_VEC (#188 B64: the knob moves the prefill off the
    MMA-F16 FlashAttention kernel). The engine warns and keeps the default dispatch on an invalid value."""
    want = arm_switch(arm, "LLAMA_DKV_DIAG_FA_VEC")
    if want not in SWITCH_VALUES:
        return "fa_vec_invalid:%s" % want
    got = stamp_of(lines, "fa_vec")
    return None if got == want else "fa_vec_mismatch:%s!=%s" % (got, want)


def fa_path_unclean(arm, row):
    """A batched FA_VEC arm must count no MMA-F16 prefill dispatch (#188 B66: an lse-carrying chunked prefill or a K
    view that is not a multiple of 256 still takes it under the knob), and every one must count VEC dispatches
    (all zero is FlashAttention off, not VEC). That holds for SFA16 too: its batched prefill materializes the history
    and returns to the dense dispatch, which counts (B66/B67: vec 248 at 16385). A prefill-one row runs no batched
    prefill and its 0 is not proof (graph replay), so it is not judged here."""
    if arm_switch(arm, "LLAMA_DKV_DIAG_FA_VEC") != "1" or arm.get("prefill_one"):
        return None
    fa = row.get("fa_prefill") if isinstance(row.get("fa_prefill"), dict) else {}
    mma, vec = fa.get("mma_f16"), fa.get("vec")
    if mma != 0 or not (isinstance(vec, int) and vec > 0):
        return "fa_path_unclean:mma_f16=%s,vec=%s" % (mma, vec)
    return None


def cublas_mismatch(arm, row):
    """None when the row's cuBLAS compute type (the engine lower-cases GGML_CUDA_CUBLAS_COMPUTE_TYPE; "" unset) is the
    arm's (#188 B63: the GEMM precision moves KL). An engine without the field cannot prove an arm that sets it; the
    value itself is checked at plan load (CUBLAS_TYPES), since the engine echoes even one ggml ignores."""
    want = arm_switch(arm, "GGML_CUDA_CUBLAS_COMPUTE_TYPE", "").lower()
    got = row.get("cublas_compute", "" if not want else None)
    return None if got == want else "cublas_mismatch:%s!=%s" % (got, want)


ROT_WARNING = "attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)"   # src/llama-kv-cache.cpp


def rot_mismatch(arm, rot_disabled):
    """None when the quantized-KV rotation was off exactly when the arm's LLAMA_ATTN_ROT_DISABLE asks (#188, upstream
    744c0c731: the KV cache reads it with atoi and warns when it turns the rotation off; that warning is the only
    proof, and it shows the env took effect, not that a rotation ran: the cache rotates quantized types only)."""
    want = arm_switch(arm, "LLAMA_ATTN_ROT_DISABLE")
    if want not in SWITCH_VALUES:
        return "rot_invalid:%s" % want
    return None if rot_disabled == (want == "1") else "rot_mismatch:%s!=%s" % (int(bool(rot_disabled)), want)


def diag_lines(text):
    """Every DKV_DIAG line (one per DKV context; dkv-policy.h format_diag_line) as a dict; DKV_DIAG_STATS is not one."""
    out = []
    for line in (text or "").splitlines():
        i = line.find("DKV_DIAG active=")
        if i >= 0:
            out.append(dict(tok.partition("=")[::2] for tok in line[i + len("DKV_DIAG "):].split()))
    return out


DECIMAL = r"(?:[0-9]+|[0-9]*\.[0-9]+)"


def _engine_decimal(x):
    """dkv-policy.h parse_decimal: the mantissa may not pass 2^40 before a digit is added; None when it refuses."""
    if not re.fullmatch(DECIMAL, x):
        return None
    m = 0
    for c in x.replace(".", ""):
        if m > 1 << 40:
            return None
        m = m * 10 + int(c)
    d = 1.0
    for _ in range(len(x.partition(".")[2])):   # the engine's d *= 10.0 loop: inf past 10^308, so a 0 value
        d *= 10.0
    return m / d


def parse_sel_rule(v):
    """LLAMA_DKV_SEL_RULE=a,p[,lo] as dkv-policy.h parses it (#227); the knob as typed (the DKV_DIAG line echoes it
    verbatim) or None when the engine would warn and refuse it."""
    parts = v.split(",")
    if len(parts) not in (2, 3):
        return None
    a, p = _engine_decimal(parts[0]), _engine_decimal(parts[1])
    if a is None or p is None or not (a > 0 and 0 <= p <= 2):
        return None
    if len(parts) == 3 and not (re.fullmatch(r"[0-9]+", parts[2]) and int(parts[2]) <= 1 << 24):
        return None
    return v


def arm_rule(arm):
    """The DKV_DIAG rule= value the arm's LLAMA_DKV_SEL_RULE must produce (#227), None when unset or refused."""
    env = arm.get("env") or {}
    if "LLAMA_DKV_SEL_RULE" not in env or "LLAMA_DKV_DIAG_SEL_UNITS" in env:
        return None
    return parse_sel_rule(arm_switch(arm, "LLAMA_DKV_SEL_RULE"))


# #227 D6: the refine-count controller's default setting (fork dkv-policy.h CTRL_DEFAULT_TEXT), in force when an SFA16
# arm sets none of LLAMA_DKV_SEL_CTRL / LLAMA_DKV_SEL_RULE / LLAMA_DKV_DIAG_SEL_UNITS; LLAMA_DKV_SEL_CTRL=off is the
# fixed K. The engine reads presence, not the parse, so a malformed selection variable never turns the default on.
CTRL_DEFAULT = "0.92,1.79,0.5717,0.9"


def parse_sel_ctrl(v, sel_units=None):
    """LLAMA_DKV_SEL_CTRL=tau,gamma,m0,alpha as dkv-policy.h parses it (#227 D6); the setting as typed (the DKV_DIAG
    line echoes it verbatim) or None when the engine would warn and run the fixed K. ``sel_units``: the arm's
    LLAMA_DKV_DIAG_SEL_UNITS count; alone (None) tau must be below 1, beside a ring a positive count is needed."""
    f = [_engine_decimal(x) for x in v.split(",")]
    if len(f) != 4 or None in f:
        return None
    tau, gamma, m0, alpha = f
    ring = tau < 1 if sel_units is None else isinstance(sel_units, int) and sel_units > 0
    return v if 0 < tau <= 1 and 0 <= gamma <= 4 and 0 < m0 <= 1 and 0 <= alpha < 1 and ring else None


def arm_ctrl(arm):
    """The DKV_DIAG ctrl= value the arm must produce (#227 D6; echoed as typed), None when the controller is off."""
    env = arm.get("env") or {}
    if "LLAMA_DKV_SEL_CTRL" in env:
        v = arm_switch(arm, "LLAMA_DKV_SEL_CTRL")
        return None if v == "off" else v
    if "LLAMA_DKV_SEL_RULE" in env or "LLAMA_DKV_DIAG_SEL_UNITS" in env:
        return None
    return CTRL_DEFAULT


def arm_sel(arm):
    """(sel_mode, sel_units or None) the arm's selection variables ask for: none set is the refine-count controller
    (#227 D6, a count; its K is recorded, not checked; arm_ctrl is checked), LLAMA_DKV_SEL_CTRL=off the fixed K
    (sel_mode=default), "all" every eligible unit, N a count of N units; a rule runs as a count whose K follows the
    context (#227: its cap is recorded, not checked; arm_rule is checked)."""
    if arm_rule(arm):
        return "count", None
    if "LLAMA_DKV_DIAG_SEL_UNITS" not in (arm.get("env") or {}):
        return ("count", None) if arm_ctrl(arm) else ("default", None)   # #227 D6: the controller alone is a count
    v = arm_switch(arm, "LLAMA_DKV_DIAG_SEL_UNITS")
    if v == "all":
        return "all", None
    # dkv-policy.h diag_env: "all" exactly or ASCII digits up to 2^24; anything else warns and keeps the default
    return ("count", int(v)) if re.fullmatch(r"[0-9]+", v) and int(v) <= 1 << 24 else ("invalid", v)


def sel_mismatch(arm, text):
    """None when an SFA16 row's DKV_DIAG line (values read back from the core) is the arm's selection budget (#188:
    the budget is the budget run's independent variable; the engine warns and keeps the default on an invalid value,
    and clamps a count above the ring). No line, mixed lines or a clamp cannot prove it."""
    mode, units = arm_sel(arm)
    lines = [d for d in diag_lines(text) if d.get("active") == "1"]
    if not lines:
        return "sel_unproven:no DKV_DIAG line"
    got = {(d.get("sel_mode"), d.get("sel_units"), d.get("clamp"), d.get("rule"), d.get("ctrl")) for d in lines}
    if len(got) != 1:
        return "sel_mismatch:mixed %s" % sorted(map(str, got))
    g_mode, g_units, clamp, g_rule, g_ctrl = got.pop()
    want_rule, want_ctrl = arm_rule(arm), arm_ctrl(arm)
    if clamp or g_mode != mode or (units is not None and g_units != str(units)) or g_rule != want_rule \
            or g_ctrl != want_ctrl:
        return "sel_mismatch:%s/%s%s rule=%s ctrl=%s!=%s/%s rule=%s ctrl=%s" % (
            g_mode, g_units, " clamp" if clamp else "", g_rule, g_ctrl, mode, units, want_rule, want_ctrl)
    return None


DEFAULT_HIST_CAP = 32768


def hist_cap_mismatch(arm, row, lines):
    """None when every active DKV_STATUS line shows the history cap the arm asks for (LLAMA_DKV_HIST_CAP, unset: the
    engine's default 32768, dkv-adapter.cu:96). The engine prints min(its history rows, the cap): the cap itself, or
    below it the context's rows, which hold all ``L`` tokens. An ignored knob (the default below L), a value above the
    cap (a row written under another plan, on resume), or no field cannot prove it."""
    cap, n = int(arm_switch(arm, "LLAMA_DKV_HIST_CAP", DEFAULT_HIST_CAP)), row.get("L")
    for d in lines:
        if d.get("active") != 1:
            continue
        got = int(d.get("hist_cap", -1))
        if got > cap or (got < cap and (n is None or got < n)):
            return "hist_cap_mismatch:%s!=%s" % (d.get("hist_cap"), cap)
    return None


def path_mismatch(arm, row, lines, rot_disabled):
    """Why the row did not run the arm's attention path (#188), or None. Used on a fresh row and on a resumed one.
    A SKIP row (dkv-paper-eval writes it before any scored run) carries no prefill_one / fa_prefill / cublas_compute,
    so only its process-level proof (DKV_STATUS, the rotation warning) is judged."""
    scored = row.get("status") != "SKIP"
    return (float_matmul_mismatch(arm, lines) or fa_vec_mismatch(arm, lines) or rot_mismatch(arm, rot_disabled)
            or hist_cap_mismatch(arm, row, lines)
            or (scored and (prefill_one_mismatch(arm, row) or fa_path_unclean(arm, row) or cublas_mismatch(arm, row)))
            or None)


def judge(arm, row, text, pin=None):
    """Apply the refusal rules to one engine row; returns (status, extra fields). ``pin``: every DKV_STATUS line must
    come from one clean build of the pinned commit (rev 4's build_check: commit_mismatch / stamp_mismatch). Its third
    result, commit_unproven (no line at all), cannot come back here: a row with no line is already refused as
    no_dkv_status above it; the call is kept whole so build_check stays the one rule."""
    full = own_output(text) + "\n" + (row.get("dkv_status") or "")
    lines = common.parse_dkv_status(full)
    fields = common.engine_fields(full)
    fields["fork_commit"] = fields.get("engine_commit")
    if not lines:
        return "REFUSED", dict(fields, refusal="no_dkv_status")
    fields["attn_rot_disabled"] = ROT_WARNING in full
    bad = common.build_check(lines, pin) or path_mismatch(arm, row, lines, fields["attn_rot_disabled"])
    if bad:
        return "REFUSED", dict(fields, refusal=bad)
    if arm.get("sfa16"):
        ok, why = common.sfa16_confirmed(full)
        if not ok or row.get("dkv_active") != 1:
            return "REFUSED", dict(fields, sfa16_confirmed=False, refusal="sfa16_not_confirmed:" + why)
        fields["sfa16_confirmed"] = True
        # #239: the default controller's ring did not fit VRAM and the engine ran the fixed K instead
        fell_back = next((d["ctrl_fallback"] for d in lines if d.get("ctrl_fallback")), None)
        bad = ("ctrl_fallback:%s" % fell_back if fell_back else None) or knob_mismatch(arm, lines) \
            or sel_mismatch(arm, full)
        if bad:
            return "REFUSED", dict(fields, refusal=bad)
        d = [x for x in diag_lines(full) if x.get("active") == "1"][0]
        fields.update(sel_mode=d.get("sel_mode"), sel_units=int(d["sel_units"]) if d.get("sel_units", "").isdigit()
                      else d.get("sel_units"))
        if d.get("rule"):
            fields["sel_rule"] = d["rule"]
        if d.get("ctrl"):
            fields["sel_ctrl"] = d["ctrl"]
    elif any(d.get("active") == 1 for d in lines) or row.get("dkv_active") == 1:
        return "REFUSED", dict(fields, refusal="baseline_dkv_active")
    return row.get("status") or "ERROR", fields


def ref_path_mismatch(ref_arm, lines):
    """Why a reference header (dkv-paper-eval stamps prefill_one=1 and cublas_compute=<type>; fa_vec=1 is the
    writer's DKV_STATUS) is not the reference arm's attention path (#188 B61-B67), or None. The header carries no
    rotation stamp; the reference arm's own row is judged for it (rot_mismatch) when it is written."""
    want = (("prefill_one", "1" if ref_arm.get("prefill_one") else "0", stamp_of(lines, "prefill_one")),
            ("fa_vec", arm_switch(ref_arm, "LLAMA_DKV_DIAG_FA_VEC"), stamp_of(lines, "fa_vec")),
            ("cublas_compute", arm_switch(ref_arm, "GGML_CUDA_CUBLAS_COMPUTE_TYPE", "").lower(),
             stamp_of(lines, "cublas_compute", "")))
    for key, w, got in want:
        if got != w:
            return "reference written with %s=%s, the reference arm %s runs %s" % (key, got, ref_arm["name"], w)
    return None


def kl_provenance_error(row, ref_read, pin=None, ref_arm=None):
    """Why a KL engine row must not be kept, or None: a dense fallback, or (``ref_read``) a reference that was not
    written by a dense context (``ref_dkv_status`` must say active=0) or, with ``pin``, not by one clean build of it."""
    n = row.get("dense_fallbacks")
    if n is None or not isinstance(n, int) or n > 0:
        return "dense_fallbacks=%s" % n
    if ref_read:
        lines = common.parse_dkv_status(row.get("ref_dkv_status") or "")
        if not lines or any(d.get("active") != 0 for d in lines):
            return "ref_dkv_status is not a dense reference: %r" % row.get("ref_dkv_status")
        if pin:
            bad = common.build_check(lines, pin)
            if bad:
                return "reference not built at the engine pin (%s): %r" % (bad, row.get("ref_dkv_status"))
        ref_fm = float_matmul_of(lines)
        row_fm = float_matmul_of(common.parse_dkv_status(row.get("dkv_status") or ""))
        if ref_fm != row_fm or "mixed" in (ref_fm, row_fm):
            return "reference written with float_matmul=%s, row has float_matmul=%s" % (ref_fm, row_fm)
        if ref_arm is not None:
            return ref_path_mismatch(ref_arm, lines)
    return None


def commit_of(text):
    return common.engine_fields(text or "").get("engine_commit")


def read_per_token(path, L, S):
    """``--per-token`` lines "doc_index L i pos token nll [kl top1_match]" -> row fields, or an ERROR reason."""
    lines = [x.split() for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()] \
        if Path(path).exists() else []
    lines = [x for x in lines if len(x) >= 6 and int(x[1]) == L]
    if len(lines) != S or [int(x[2]) for x in lines] != list(range(S)):
        return {"status": "ERROR", "reason": "per_token: %d lines for L=%d, expected %d" % (len(lines), L, S)}
    out = {"tok_nll": [float(x[5]) for x in lines]}
    if all(len(x) >= 8 for x in lines):
        out["tok_kl"] = [float(x[6]) for x in lines]
        out["tok_top1"] = [int(x[7]) for x in lines]
    if not all(common.finite(v) for v in out["tok_nll"] + out.get("tok_kl", [])):
        return {"status": "ERROR", "reason": "per_token: nonfinite value"}
    return out


def status_tail(text):
    for d in common.parse_dkv_status(text or ""):
        if d.get("active") == 1 and isinstance(d.get("tail"), int):
            return d["tail"]
    return None


class Runner:
    def __init__(self, plan_path, pilot=False, prereg_config=None, engine_commit=None):
        self.plan_path = Path(plan_path)
        self.pin = common.check_commit(engine_commit, "--engine-commit") if engine_commit is not None \
            else common.pin_commit()
        self.plan = json.loads(self.plan_path.read_text(encoding="utf-8"))
        self.pilot = pilot
        self.phase = "pilot" if pilot else "final"
        self.out = Path(self.plan["out_dir"]) / self.phase
        self.work = self.out / "work"
        self.logs = self.out / "logs"
        for d in (self.out, self.work, self.logs):
            d.mkdir(parents=True, exist_ok=True)
        self.rows_path = self.out / "rows.jsonl"
        for a in self.plan["arms"]:
            check_arm(a)
        ref_kv = kv_types(self.plan["arms"][0])
        for a in self.plan["arms"]:
            if a["name"].startswith("dense") and (a["ctk"], a["ctv"]) != ref_kv:
                raise ValueError("dense arm %s runs %s/%s, the reference arm %s runs %s/%s: dense arms (reference, A/A) "
                                 "share the reference's KV type" % ((a["name"], a["ctk"], a["ctv"],
                                                                     self.plan["arms"][0]["name"]) + ref_kv))
        lk = self.plan.get("engine_lock")
        if not isinstance(lk, dict) or not lk.get("script") or lk.get("gpu") is None:
            raise ValueError("the plan needs engine_lock {script, gpu} (research.md §6): every run holds the GPU lock")
        if str(self.plan.get("cuda_visible_devices")) != str(lk["gpu"]):
            raise ValueError("engine_lock gpu %r is not the run's cuda_visible_devices %r: the lock must hold the GPU "
                             "the engine runs on" % (lk["gpu"], self.plan.get("cuda_visible_devices")))
        if not pilot and not prereg_config:
            raise ValueError("a final run needs --prereg-config: the analysis config whose margin it is run under")
        self.arms = {a["name"]: a for a in self.plan["arms"]}
        ref_fm = arm_float_matmul(self.plan["arms"][0])
        for a in self.plan["arms"]:   # RULER reads no reference: only this rule keeps one plan on one instrument
            fm = arm_float_matmul(a)
            if fm not in SWITCH_VALUES:
                raise ValueError("arm %s: LLAMA_DKV_DIAG_FLOAT_MATMUL=%r is not 0 or 1 (float_matmul)" % (a["name"], fm))
            if fm != ref_fm:
                raise ValueError("arm %s runs LLAMA_DKV_DIAG_FLOAT_MATMUL=%s, the reference arm %s runs %s: every arm "
                                 "of a plan takes one matmul path (float_matmul, #188 B54)"
                                 % (a["name"], fm, self.plan["arms"][0]["name"], ref_fm))
        self.ref_arm = self.plan["arms"][0]["name"]
        ref = self.arms[self.ref_arm]
        if ref.get("sfa16") or ref.get("window"):
            raise ValueError("the plan's first arm is the dense reference")
        rc = self.plan.get("ruler")
        for a in (rc.get("arms", list(self.arms)) if rc else []):
            if a not in self.arms:
                raise ValueError("ruler arm %s is not one of the plan's arms" % a)
            if self.arms[a].get("window"):   # generate mode has no --context-window path: it would run full dense
                raise ValueError("ruler arm %s is a window arm; RULER has no truncation path" % a)
            if self.arms[a].get("prefill_one"):   # the engine: "--prefill-one applies to --mode kl only"
                raise ValueError("ruler arm %s is a prefill_one arm; --prefill-one applies to --mode kl only" % a)
            arm = self.arms[a]
            if arm_switch(arm, "LLAMA_DKV_DIAG_FA_VEC") != "0" or arm_switch(arm, "GGML_CUDA_CUBLAS_COMPUTE_TYPE", ""):
                # generate-mode rows carry no fa_prefill / cublas_compute, so judge() could not prove the path
                raise ValueError("ruler arm %s sets LLAMA_DKV_DIAG_FA_VEC or GGML_CUDA_CUBLAS_COMPUTE_TYPE; generate mode "
                                 "records neither, so the path is unprovable" % a)
        self.engine = list(self.plan["engine"])
        self.done = {}
        self.tail = None
        prereg_sha = common.sha256_file(prereg_config) if prereg_config else None
        old_rows = common.read_jsonl(self.rows_path)
        seen = {r.get("prereg_sha256") for r in old_rows}
        if old_rows and seen != {prereg_sha}:   # one rows file, one pre-registration
            raise ValueError("resume under another prereg config: %s holds prereg_sha256 %s, this run's is %s"
                             % (self.rows_path, sorted(map(str, seen)), prereg_sha))
        pins = {r.get("pin_commit") for r in old_rows}
        if old_rows and pins != {self.pin}:   # one rows file, one engine (rev 4: check_resumed_engine_commit)
            raise ValueError("resume against another engine pin: %s holds rows of pin_commit %s, this run's is %s%s; "
                             "use a new out_dir" % (self.rows_path, sorted(map(str, pins)), self.pin,
                                                    "" if None not in pins else " (rows with no pin_commit were never "
                                                    "pin-checked)"))
        for r in old_rows:
            if r.get("status") in DONE:
                # a plan flipped to the other matmul path must not keep the old path's rows as done (#188, #200)
                lines = common.parse_dkv_status(r.get("dkv_status_text") or "")
                if not lines:   # judge() never keeps such a row: it was edited or written elsewhere
                    raise ValueError("resume: %s holds done row %s with no DKV_STATUS line; use a new out_dir"
                                     % (self.rows_path, r.get("key")))
                if float_matmul_of(lines) != ref_fm:
                    raise ValueError("resume on the other matmul path: %s holds row %s with float_matmul=%s, this "
                                     "plan runs %s; use a new out_dir"
                                     % (self.rows_path, r.get("key"), float_matmul_of(lines), ref_fm))
                arm = self.arms.get(r.get("arm"))
                if arm and not r.get("not_run") and "attn_rot_disabled" not in r:
                    raise ValueError("resume: %s holds row %s that predates the rotation proof (no attn_rot_disabled); "
                                     "use a new out_dir" % (self.rows_path, r.get("key")))
                # a not_run row (reference SKIP) ran no process: it carries the reference row's status, not its own
                bad = arm and not r.get("not_run") and path_mismatch(arm, r, lines, r.get("attn_rot_disabled"))
                if not bad and arm and arm.get("sfa16") and not r.get("not_run"):   # the budget proof (#188)
                    if "dkv_diag_text" not in r:
                        raise ValueError("resume: %s holds SFA16 row %s that predates the budget proof (no "
                                         "dkv_diag_text); use a new out_dir" % (self.rows_path, r.get("key")))
                    bad = sel_mismatch(arm, r["dkv_diag_text"])
                if bad:   # the same rule judge() applied when the row was written, against the plan as it is now
                    raise ValueError("resume on another attention path: %s holds row %s that does not match arm %s "
                                     "now (%s); use a new out_dir" % (self.rows_path, r.get("key"), arm["name"], bad))
                self.done[r["key"]] = r
                if self.arms.get(r.get("arm"), {}).get("sfa16"):
                    self.tail = status_tail(r.get("dkv_status_text")) or self.tail
        self.prov = {
            "model": self.plan["model"], "phase": self.phase, "plan_sha256": common.sha256_file(self.plan_path),
            "runner_sha256": RUNNER_SHA256, "binary_sha256": binary_hashes(self.engine[-1]),
            "gguf": self.plan["gguf"], "gguf_sha256": cached_sha256(self.plan["gguf"], self.out.parent / "sha-cache.json"),
            "cuda_visible_devices": self.plan.get("cuda_visible_devices"),
            "prereg_config": str(prereg_config) if prereg_config else None,
            "prereg_sha256": prereg_sha, "pin_commit": self.pin,
        }

    # -- bindings: the corpus and the prompts belong to this GGUF, these files and (RULER) this phase ------------
    def bind_corpus(self):
        """PG19 ``manifest.json`` (``corpus.prepare``; default ``<docs>/../../manifest.json``, tag = the docs' dir):
        it must name this GGUF for the tag and the plan's docs + index files by sha256. The pilot/final split is
        the index's ``sets``, so the index sha binds the phase too (the corpus manifest has no ``pilot`` flag)."""
        kl = self.plan["kl"]
        docs, index = Path(kl["docs"]), Path(kl["index"])
        mpath = Path(kl.get("manifest") or docs.parent.parent / "manifest.json")
        tag = kl.get("tag") or docs.parent.name
        if not mpath.exists():
            raise RuntimeError("corpus manifest %s not found" % mpath)
        m = json.loads(mpath.read_text(encoding="utf-8"))
        want = ((m.get("tokenization") or {}).get("tokenizers") or {}).get(tag, {}).get("gguf_sha256")
        if want != self.prov["gguf_sha256"]:
            raise RuntimeError("corpus %s tag %s was tokenized for gguf_sha256 %s, the plan's GGUF is %s"
                               % (mpath, tag, want, self.prov["gguf_sha256"]))
        got = {}
        for name, path in (("pg19.bin", docs), ("pg19.json", index)):
            got[name] = common.sha256_file(path)
            if (m.get("files") or {}).get("%s/%s" % (tag, name)) != got[name]:
                raise RuntimeError("corpus %s: %s sha256 %s is not the manifest's %s/%s"
                                   % (mpath, path, got[name], tag, name))
        self.prov.update(corpus_manifest_sha256=common.sha256_file(mpath), corpus_tag=tag,
                         docs_sha256=got["pg19.bin"], index_sha256=got["pg19.json"])

    def bind_ruler(self, pdir):
        """RULER ``<prompts_dir>/manifest.json`` (``ruler generate``): this GGUF, this phase (``pilot``), and every
        prompts file listed with its sha256; returns {file name: sha256}."""
        mpath = Path(pdir) / "manifest.json"
        if not mpath.exists():
            raise RuntimeError("RULER manifest %s not found" % mpath)
        m = json.loads(mpath.read_text(encoding="utf-8"))
        if m.get("gguf_sha256") != self.prov["gguf_sha256"]:
            raise RuntimeError("RULER prompts %s were built for gguf_sha256 %s, the plan's GGUF is %s"
                               % (pdir, m.get("gguf_sha256"), self.prov["gguf_sha256"]))
        if m.get("pilot") is not self.pilot:
            raise RuntimeError("RULER prompts %s: manifest pilot=%r but this run is --pilot=%r"
                               % (pdir, m.get("pilot"), self.pilot))
        shas = {}
        for f in sorted(Path(pdir).glob("*.jsonl")):
            shas[f.name] = common.sha256_file(f)
            if (m.get("files") or {}).get(f.name) != shas[f.name]:
                raise RuntimeError("RULER prompts %s: %s is not in the manifest with sha256 %s"
                                   % (pdir, f.name, shas[f.name]))
        gone = sorted(set(m.get("files") or {}) - set(shas))
        if gone:   # a deleted prompts file would silently shrink the RULER run
            raise RuntimeError("RULER prompts %s: manifest lists %s, not in the directory" % (pdir, ", ".join(gone)))
        self.prov["ruler_manifest_sha256"] = common.sha256_file(mpath)
        return shas

    def gpu_fields(self):
        cards = gpu_query()
        if not cards:
            return {"gpu": None, "gpu_used_mib": None}
        want = str(self.plan.get("cuda_visible_devices") or "0").split(",")[0]
        sel = next((c for c in cards if str(c["index"]) == want), None)
        return {"gpu": sel, "gpu_used_mib": {str(c["index"]): c["used_mib"] for c in cards}}

    def call(self, arm, args, log_name):
        env, recorded = arm_env(arm, self.plan.get("cuda_visible_devices"))
        argv = self.engine + ["-m", self.plan["gguf"], "--arm", arm["name"]] + list(self.plan.get("common_args", [])) + args
        ctk, ctv = kv_types(arm)
        if ctk is not None:
            argv += ["-ctk", ctk, "-ctv", ctv]
        if arm.get("prefill_one"):
            argv += ["--prefill-one"]
        argv += ["--expect-dkv", "1" if arm.get("sfa16") else "0"]   # the engine exits 1 on a mismatch
        gpu = self.gpu_fields()
        retries = 0
        while True:
            t0, started = time.time(), common.iso_now()
            res = subprocess.run(argv, env=env, capture_output=True, timeout=self.plan.get("timeout_s"),
                                 creationflags=NO_WINDOW)
            wall = time.time() - t0
            never = (res.returncode & 0xFFFFFFFF) == NEVER_STARTED and not res.stdout and not res.stderr
            if not never or retries >= LAUNCH_RETRIES:
                break
            retries += 1
            print("relaunch %d/%d after STATUS_DLL_INIT_FAILED: %s" % (retries, LAUNCH_RETRIES, log_name), file=sys.stderr)
            time.sleep(LAUNCH_BACKOFF_S * retries)
        text = res.stdout.decode("utf-8", "replace") + "\n" + res.stderr.decode("utf-8", "replace")
        (self.logs / (safe_name(log_name) + ".log")).write_text(text, encoding="utf-8")   # raw, REF_* lines kept
        text = own_output(text)
        tail = res.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        if never:
            tail = ["STATUS_DLL_INIT_FAILED (0xC0000142): the process never started, %d relaunches" % retries]
        meta = dict(self.prov, **gpu, ctk=ctk, ctv=ctv, launch_retries=retries, stderr_tail=" | ".join(tail), argv=argv,
                    argv_str=common.shell_join(argv), env=recorded, started=started, wall_s=round(wall, 3),
                    returncode=res.returncode,
                    dkv_status=common.parse_dkv_status(text), fork_commit=commit_of(text),
                    dkv_status_text="\n".join(x for x in text.splitlines() if "DKV_STATUS" in x),
                    dkv_diag_text="\n".join(dict.fromkeys(x.strip() for x in text.splitlines() if "DKV_DIAG active=" in x)))
        return res.returncode, text, meta

    def emit(self, row):
        common.append_jsonl(self.rows_path, row)
        if row["status"] in DONE:
            self.done[row["key"]] = row
        if row["status"] == "REFUSED":
            raise Refused("%s: %s" % (row["key"], row.get("refusal")))

    def _engine_row(self, base, arm, eng, text):
        status, fields = judge(arm, dict(eng, L=base["L"]), text, self.pin)   # hist_cap: the length
        row = dict(base, **{k: v for k, v in eng.items() if k not in ("argv", "dkv_status", "arm", "id")})
        row.update(fields, status=status, engine_argv=eng.get("argv"), engine_dkv_status=eng.get("dkv_status"))
        return row

    # -- KL ---------------------------------------------------------------
    def kl_docs(self):
        return json.loads(Path(self.plan["kl"]["index"]).read_text(encoding="utf-8"))

    def wanted(self, d, L):
        """Pilot docs in the pilot; final: the 128K set above ``long_threshold``, the 20-book main set below."""
        sets = d.get("sets") or [d.get("set")]
        if self.pilot:
            return "pilot" in sets
        return ("long" if L > int(self.plan["kl"].get("long_threshold", 65536)) else "main") in sets

    def kl_key(self, doc, L, arm):
        return "kl|%s|%s|%d|%s" % (self.plan["model"], doc, L, arm)

    def run_kl(self):
        self.bind_corpus()
        for d in self.kl_docs():
            for L in self.plan["kl"]["lengths"]:
                if not self.wanted(d, L):
                    continue
                pending = [a for a in self.arms if self.kl_key(d["id"], L, a) not in self.done]
                if pending:
                    self.kl_group(d, L, pending)

    def kl_group(self, d, L, pending):
        kl = self.plan["kl"]
        one = self.work / ("index-%s.json" % safe_name(d["id"]))
        common.atomic_write_json(one, [{"id": d["id"], "offset": d["offset"], "length": d["length"]}])
        ref = self.work / ("%s-%s-%d.ref" % (safe_name(self.plan["model"]), safe_name(d["id"]), L))
        base = ["--mode", "kl", "--docs", kl["docs"], "--index", str(one), "--lengths", str(L),
                "--score", str(kl.get("score", 512))]
        try:
            if self.ref_arm in pending:
                ref_row = self.kl_call(self.ref_arm, d, L, base + ["--ref-write", str(ref)])
                pending = pending[1:]
            else:
                ref_row = self.done[self.kl_key(d["id"], L, self.ref_arm)]
            if ref_row["status"] == "SKIP":
                for a in pending:   # nothing to score: the others are SKIP too, without a process each
                    ctk, ctv = kv_types(self.arms[a])
                    self.emit(dict(ref_row, arm=a, key=self.kl_key(d["id"], L, a), not_run=True, ctk=ctk, ctv=ctv,
                                   reason="reference SKIP: %s" % ref_row.get("reason")))
                return
            if ref_row["status"] != "OK":
                raise RuntimeError("reference %s: %s" % (ref_row["key"], ref_row.get("reason")))
            if pending and not ref.exists():
                regen = self.kl_call(self.ref_arm, d, L, base + ["--ref-write", str(ref)], record=False)
                common.append_jsonl(self.out / "ref_regen.jsonl", regen)
                if regen["status"] != "OK":
                    raise RuntimeError("ref regeneration failed for %s L=%d" % (d["id"], L))
            rk, rv = kv_types(self.arms[self.ref_arm])
            for a in pending:
                arm = self.arms[a]
                extra = ["--ref-read", str(ref), "--ref-ctk", rk, "--ref-ctv", rv]   # the engine checks the writer's
                if arm.get("window"):
                    w = self.tail if arm["window"] == "tail" else int(arm["window"])
                    if w is None:
                        raise RuntimeError("window arm 'tail' needs a confirmed SFA16 row earlier in the plan")
                    extra += ["--context-window", str(w)]
                row = self.kl_call(a, d, L, base + extra)
                if row["status"] not in DONE:
                    raise RuntimeError("%s: %s" % (row["key"], row.get("reason")))
        finally:
            if ref.exists():
                ref.unlink()

    def kl_call(self, a, d, L, args, record=True):
        arm = self.arms[a]
        out = self.work / ("out-%s.jsonl" % safe_name(a))
        if out.exists():
            out.unlink()
        pt = self.work / ("pt-%s.txt" % safe_name(a))
        if pt.exists():
            pt.unlink()
        if self.plan["kl"].get("per_token"):
            args = args + ["--per-token", str(pt)]
        rc, text, meta = self.call(arm, args + ["--out", str(out)], "kl-%s-%d-%s" % (d["id"], L, a))
        rows = common.read_jsonl(out)
        rk, rv = kv_types(self.arms[self.ref_arm])
        base = dict(meta, kind="kl", key=self.kl_key(d["id"], L, a), arm=a, doc=d["id"], L=L,
                    sets=d.get("sets") or [d.get("set")], ref_arm=self.ref_arm, ref_ctk=rk, ref_ctv=rv)
        ref_read = "--ref-read" in args
        bad = kl_provenance_error(rows[0], ref_read, self.pin, self.arms[self.ref_arm]) if len(rows) == 1 else None
        if ref_read and len(rows) == 1:
            base["ref_fork_commit"] = commit_of(rows[0].get("ref_dkv_status"))
        if bad:   # checked before rc: the engine writes its rows, then exits 1 on a dense fallback
            row = dict(base, status="ERROR", reason=bad, dense_fallbacks=rows[0].get("dense_fallbacks"),
                       ref_dkv_status=rows[0].get("ref_dkv_status"))
        elif rc != 0 or len(rows) != 1:
            why = "engine rc=%d, %d rows: %s" % (rc, len(rows), meta["stderr_tail"])
            row = dict(base, status="ERROR", reason=why)
        else:
            row = self._engine_row(base, arm, rows[0], text)
            if row["status"] == "REFUSED":   # a KL row that is not its arm is ERROR (#182); RULER keeps REFUSED
                row.update(status="ERROR", reason=row.get("refusal"))
            if row["status"] == "OK" and any(k in rows[0] and not common.finite(rows[0][k]) for k in KL_METRICS):
                row.update(status="ERROR", reason="nonfinite_metric")
            if row["status"] == "OK" and self.plan["kl"].get("per_token"):
                row.update(read_per_token(pt, L, int(self.plan["kl"].get("score", 512))))
            if row["status"] == "OK" and arm.get("sfa16"):
                self.tail = status_tail(meta["dkv_status_text"]) or self.tail
        if record:
            self.emit(row)
        return row

    # -- RULER ------------------------------------------------------------
    def run_ruler(self):
        rc = self.plan.get("ruler")
        if not rc:
            return
        pdir = Path(rc["pilot_prompts_dir"] if self.pilot else rc["prompts_dir"])
        shas = self.bind_ruler(pdir)
        for f in sorted(pdir.glob("*.jsonl")):
            samples = common.read_jsonl(f)
            for a in rc.get("arms", list(self.arms)):
                todo = [s for s in samples if self.ruler_key(s, a) not in self.done]
                if todo:
                    self.ruler_call(a, todo, rc, shas[f.name])

    def ruler_key(self, s, a):
        return "ruler|%s|%s|%d|%d|%s" % (self.plan["model"], s["task"], s["L"], s["index"], a)

    def ruler_call(self, a, samples, rc, prompts_sha256):
        arm = self.arms[a]
        L = max(s["L"] for s in samples)
        prompts = self.work / ("prompts-%s.jsonl" % safe_name(a))
        with open(prompts, "w", encoding="utf-8", newline="\n") as f:
            for s in samples:
                f.write(json.dumps({"id": s["id"], "tokens": s["tokens"], "max_new": s["max_new"]}) + "\n")
        out = self.work / ("gen-%s.jsonl" % safe_name(a))
        if out.exists():
            out.unlink()
        ctx = L + int(rc.get("ctx_margin", 64))
        code, text, meta = self.call(arm, ["--mode", "generate", "--prompts", str(prompts), "-c", str(ctx),
                                           "--out", str(out)], "ruler-%s-%d-%s" % (samples[0]["task"], L, a))
        got = {str(r.get("id")): r for r in common.read_jsonl(out)}
        for s in samples:
            base = dict(meta, kind="ruler", key=self.ruler_key(s, a), arm=a, task=s["task"], L=s["L"],
                        index=s["index"], sample_id=s["id"], set=self.phase, outputs=s["outputs"],
                        n_prompt_expected=s["n_prompt"], prompts_sha256=prompts_sha256)
            eng = got.get(str(s["id"]))
            if code != 0 or eng is None:
                self.emit(dict(base, status="ERROR", reason="engine rc=%d, no row: %s" % (code, meta["stderr_tail"])))
                continue
            row = self._engine_row(base, arm, eng, text)
            if row["status"] == "OK":
                if eng.get("n_prompt") != s["n_prompt"]:
                    row.update(status="ERROR", reason="prompt_length_mismatch")
                else:
                    row["score"] = ruler.sample_score(s["task"], eng.get("output") or "", s["outputs"])
            self.emit(row)
        if code != 0:
            raise RuntimeError("engine rc=%d on %s %s: %s" % (code, a, samples[0]["id"], meta["stderr_tail"]))

    # -- lock -------------------------------------------------------------
    def lock(self, action):
        lk = self.plan["engine_lock"]
        argv = [lk.get("python", sys.executable), lk["script"], action, "--owner", lk.get("owner", "dkv-paper"),
                "--gpu", str(lk["gpu"])]
        if action == "acquire":
            argv += ["--pid", str(os.getpid()), "--need-bytes-of", self.plan["gguf"]]
        res = subprocess.run(argv, capture_output=True, text=True)
        if res.returncode != 0 and action == "acquire":
            raise RuntimeError("engine lock not acquired: " + (res.stderr or res.stdout)[-300:])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", required=True)
    p.add_argument("--pilot", action="store_true", help="pilot documents / prompts; rows go to <out>/pilot/")
    p.add_argument("--only", choices=("kl", "ruler"))
    p.add_argument("--prereg-config", help="pre-registered analysis config (JSON); its sha256 goes on every row. "
                   "Required for a final run; analyze refuses rows run under another config")
    p.add_argument("--engine-commit", help="40-hex commit the engine must be built from (default: "
                   "third_party/llama.cpp-dkv/pin.json fork_commit)")
    a = p.parse_args(argv)
    if not a.pilot and not a.prereg_config:
        p.error("a final run needs --prereg-config")
    r = Runner(a.plan, a.pilot, a.prereg_config, a.engine_commit)
    r.lock("acquire")
    try:
        if a.only in (None, "kl"):
            r.run_kl()
        if a.only in (None, "ruler"):
            r.run_ruler()
    except Refused as e:
        print("REFUSED, run stopped: %s" % e, file=sys.stderr)
        return EXIT_REFUSED
    except RuntimeError as e:
        print("ERROR, run stopped: %s" % e, file=sys.stderr)
        return EXIT_ERROR
    finally:
        r.lock("release")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
