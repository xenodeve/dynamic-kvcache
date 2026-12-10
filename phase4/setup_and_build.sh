#!/usr/bin/env bash
# =============================================================================
# Phase 4 — Colab L4 (sm_89) setup and one-shot build
# =============================================================================
# Runs on a Linux Colab NVIDIA L4 VM.  It is deliberately fail-closed:
#   * the card must be an L4 with at least 22,000 MiB of VRAM;
#   * the source tarball must match its .sha256;
#   * llama-bench, llama-completion and dkv-phase4-eval must build;
#   * llama-server / llama-batched-bench are optional (their target names
#     differ between llama.cpp revisions and the suite degrades gracefully);
#   * HF_REPO and HF_FILE must name the GGUF to download (unless
#     SKIP_MODEL_DOWNLOAD=1).
#
# Environment knobs (all optional):
#   OUT=/content/phase4-out          where build_manifest.json is written
#   HF_REPO=...  HF_FILE=...         GGUF repo id and file name
#   HF_REVISION=...                  optional revision
#   SKIP_MODEL_DOWNLOAD=1            build only
#   FORCE_REBUILD=1                  ignore an existing matching manifest
#   BUILD_JOBS=N                     ninja -j (default: nproc)
#
# Exit codes: 0 success, 1 failure.  Every failure prints the reason and line.
# =============================================================================

set -euo pipefail

trap 'rc=$?; echo "ERROR: setup_and_build.sh failed at line $LINENO (exit $rc): $BASH_COMMAND" >&2; exit $rc' ERR

# ---------------------------------------------------------------------------
# Paths and simple helpers
# ---------------------------------------------------------------------------
ROOT=${ROOT:-/content}
SRC_TGZ=${SRC_TGZ:-$ROOT/llamacpp-dkv-src.tar.gz}
SRC_SHA=${SRC_SHA:-$ROOT/llamacpp-dkv-src.sha256}
SRC=${SRC:-$ROOT/llamacpp-dkv}
BUILD=${BUILD:-$ROOT/build}
MODELS_DIR=${MODELS_DIR:-$ROOT/models}
OUT=${OUT:-$ROOT/phase4-out}
JOBS=${BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}

log()  { printf '[setup] %s\n' "$*"; }
warn() { printf '[setup][WARN] %s\n' "$*" >&2; }
die()  { printf '[setup][FAIL] %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

run_quiet() {   # run_quiet LOG CMD...
  local logf=$1; shift
  if ! "$@" >"$logf" 2>&1; then
    warn "command failed: $*"
    tail -n 40 "$logf" >&2 || true
    return 1
  fi
}

mkdir -p "$OUT" "$MODELS_DIR"
PATCH_JSON=${PATCH_JSON:-$OUT/eval_cache_type_patch.json}

log "host: $(hostname 2>/dev/null || echo unknown)"
log "date: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"

# ---------------------------------------------------------------------------
# 1. Print the machine
# ---------------------------------------------------------------------------
log "--- nvidia-smi (name, total VRAM MiB, driver) ---"
if ! have nvidia-smi; then
  die "nvidia-smi not found: this is not a GPU VM"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version \
  --format=csv,noheader | tee "$OUT/nvidia-smi.txt"
GPU_LINE=$(sed -n '1p' "$OUT/nvidia-smi.txt")

log "--- nvcc --version ---"
if have nvcc; then
  nvcc --version | sed -n '1,5p' | tee "$OUT/nvcc.txt"
elif [ -x /usr/local/cuda/bin/nvcc ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
  nvcc --version | sed -n '1,5p' | tee "$OUT/nvcc.txt"
else
  warn "nvcc not found on PATH or /usr/local/cuda/bin; cmake CUDA will likely fail"
  echo "nvcc: MISSING" | tee "$OUT/nvcc.txt"
fi

log "--- lscpu (first 20 lines) ---"
lscpu 2>/dev/null | sed -n '1,20p' | tee "$OUT/lscpu.txt" || true

log "--- free -h ---"
free -h | tee "$OUT/free.txt" || true

log "--- df -h /content ---"
df -h "$ROOT" | tee "$OUT/df.txt" || true

log "--- cmake ---"
if have cmake; then
  cmake --version | sed -n '1p' | tee "$OUT/cmake.txt"
else
  warn "cmake missing; installing it"
  if have apt-get; then
    run_quiet "$OUT/apt-cmake.log" apt-get update -qq || true
    run_quiet "$OUT/apt-cmake.log" apt-get install -y -qq cmake || die "could not install cmake"
  else
    die "cmake is missing and apt-get is unavailable"
  fi
fi

# ---------------------------------------------------------------------------
# 2. Verify the GPU: L4 and >= 22,000 MiB (fail-closed)
# ---------------------------------------------------------------------------
GPU_NAME=$(printf '%s\n' "$GPU_LINE" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$1); print $1}')
VRAM_MIB=$(printf '%s\n' "$GPU_LINE" | awk -F',' '{gsub(/[^0-9]/,"",$2); print $2}')
DRIVER=$(printf '%s\n' "$GPU_LINE" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$3); print $3}')
[ -n "$VRAM_MIB" ] || VRAM_MIB=0

log "GPU: name='$GPU_NAME' vram=${VRAM_MIB} MiB driver='$DRIVER'"

if ! printf '%s' "$GPU_NAME" | grep -qiE '(^|[^[:alnum:]])L4([^[:alnum:]]|$)'; then
  die "GPU is not an NVIDIA L4 (got '$GPU_NAME'); refusing to build/run on another card"
fi
if [ "$VRAM_MIB" -lt 22000 ]; then
  die "GPU VRAM ${VRAM_MIB} MiB is below the required 22,000 MiB"
fi
log "GPU check: PASS (L4, ${VRAM_MIB} MiB >= 22,000 MiB)"

# ---------------------------------------------------------------------------
# 3. Install minimal dependencies quietly (only what is missing)
# ---------------------------------------------------------------------------
if ! have ninja; then
  log "installing ninja-build"
  if have apt-get; then
    run_quiet "$OUT/apt-ninja.log" apt-get update -qq || true
    run_quiet "$OUT/apt-ninja.log" apt-get install -y -qq ninja-build || die "could not install ninja-build"
  else
    die "ninja is missing and apt-get is unavailable"
  fi
else
  log "ninja: $(ninja --version)"
fi
have ninja || die "ninja is still missing"

if ! python3 -c 'import huggingface_hub' >/dev/null 2>&1; then
  log "installing huggingface_hub"
  run_quiet "$OUT/pip-hf.log" python3 -m pip install -q huggingface_hub || die "could not install huggingface_hub"
fi
if ! python3 -c 'import hf_transfer' >/dev/null 2>&1; then
  log "installing hf_transfer"
  run_quiet "$OUT/pip-hf.log" python3 -m pip install -q hf_transfer || die "could not install hf_transfer"
fi
log "python packages: $(python3 -c 'import huggingface_hub, hf_transfer; print("huggingface_hub", huggingface_hub.__version__, "hf_transfer ok")')"

# ---------------------------------------------------------------------------
# 4. Verify the source tarball SHA-256 (fail-closed)
# ---------------------------------------------------------------------------
[ -f "$SRC_TGZ" ] || die "source tarball missing: $SRC_TGZ"
[ -f "$SRC_SHA" ] || die "source checksum file missing: $SRC_SHA"

EXPECTED_SHA=$(tr -d '\r' < "$SRC_SHA" | grep -oiE '[0-9a-f]{64}' | sed -n '1p' || true)
[ -n "$EXPECTED_SHA" ] || die "no SHA-256 hex digest found in $SRC_SHA"
ACTUAL_SHA=$(sha256sum "$SRC_TGZ" | awk '{print $1}')

if [ "$EXPECTED_SHA" != "$ACTUAL_SHA" ]; then
  printf 'MISMATCH: expected %s\n          actual   %s\n' "$EXPECTED_SHA" "$ACTUAL_SHA" >&2
  die "source tarball SHA-256 mismatch"
fi
log "source SHA-256: MATCH ($ACTUAL_SHA)"
printf '%s\n' "$ACTUAL_SHA" > "$OUT/source.sha256"

# The engine commit: bundle.py builds the tarball by `git archive` of the pin's
# fork_commit, which stores the commit id in the tar's pax header.  The build
# stamps it (<12 hex>-archive) instead of unknown-nogit, and the suite refuses
# any row whose DKV_STATUS names another commit.
tarball_commit() {
  local c
  c=$(gzip -dc "$1" | git get-tar-commit-id 2>/dev/null) || return 1
  printf '%s' "$c" | grep -qxE '[0-9a-f]{40}' || return 1
  printf '%s\n' "$c"
}
command -v git >/dev/null 2>&1 || die "git is required to read the engine commit from $SRC_TGZ"
SRC_COMMIT=$(tarball_commit "$SRC_TGZ") || die "$SRC_TGZ names no commit (not a git archive of a commit): the build could not be traced to the pin"
log "engine commit (from the tarball): $SRC_COMMIT"

# ---------------------------------------------------------------------------
# 5. Reuse a matching build, or extract + configure + build ONCE
# ---------------------------------------------------------------------------
manifest_ok() {
  [ -f "$OUT/build_manifest.json" ] || return 1
  python3 - "$OUT/build_manifest.json" "$ACTUAL_SHA" <<'PY'
import json, os, sys
path, sha = sys.argv[1], sys.argv[2]
try:
    m = json.load(open(path, "r", encoding="utf-8"))
except Exception:
    sys.exit(1)
if (m.get("source") or {}).get("sha256") != sha:
    sys.exit(1)
if not (m.get("source") or {}).get("fork_commit"):
    # built before the engine commit was stamped (-DGGML_SOURCE_COMMIT)
    sys.exit(1)
patch_state = ((m.get("build") or {}).get("eval_cache_type_patch") or {}).get("state")
if patch_state not in ("native", "patched", "no", "missing"):
    # A previous build may predate the eval -ctk/-ctv capability check.
    sys.exit(1)
for name, info in (m.get("binaries") or {}).items():
    p = (info or {}).get("path")
    if not p or not os.path.isfile(p):
        sys.exit(1)
sys.exit(0)
PY
}

if [ "${FORCE_REBUILD:-0}" != "1" ] && manifest_ok; then
  log "build manifest matches this source and all required binaries exist: reusing $BUILD"
  SKIPPED_BUILD=1
else
  SKIPPED_BUILD=0
  log "extracting $SRC_TGZ -> $SRC"
  rm -rf "$SRC" "$BUILD"
  mkdir -p "$SRC"

  # A tarball may or may not have a single top-level directory.
  TAR_LIST="$OUT/tar-list.txt"
  tar -tzf "$SRC_TGZ" > "$TAR_LIST"
  TOP_COUNT=$(awk -F'/' '{print $1}' "$TAR_LIST" | sort -u | wc -l | tr -d ' ')
  HAS_SLASH=$(awk -F'/' 'NF>1 {found=1; exit} END {print found+0}' "$TAR_LIST")
  STRIP=0
  if [ "$TOP_COUNT" = "1" ] && [ "$HAS_SLASH" = "1" ]; then
    STRIP=1
  fi
  tar -xzf "$SRC_TGZ" -C "$SRC" --strip-components="$STRIP"

  # Normalise: CMakeLists.txt must be directly in $SRC.
  if [ ! -f "$SRC/CMakeLists.txt" ]; then
    CAND=$(find "$SRC" -maxdepth 3 -name CMakeLists.txt -printf '%h\n' 2>/dev/null | sed -n '1p')
    [ -n "$CAND" ] || die "no CMakeLists.txt found after extracting $SRC_TGZ"
    TMPUP=$(mktemp -d)
    cp -a "$CAND/." "$TMPUP/"
    rm -rf "$SRC"
    mkdir -p "$SRC"
    cp -a "$TMPUP/." "$SRC/"
    rm -rf "$TMPUP"
  fi
  [ -f "$SRC/CMakeLists.txt" ] || die "$SRC/CMakeLists.txt is still missing after extraction"

  # -------------------------------------------------------------------------
  # 5b. dkv-phase4-eval: make the dense baseline cache type selectable.
  #
  # The Phase 4 suite asks for dense f16 / q8_0 / q4_0 baselines and a dense
  # f32-KV smoke reference.  The eval tool constructs common_params directly,
  # so it does not honour LLAMA_ARG_CACHE_TYPE_* and (in some tarballs) has no
  # -ctk/-ctv arguments.  If the tarball does not already accept them, add a
  # minimal, transparent CLI mapping.  The patch is recorded in the build
  # manifest; it changes no engine code and no defaults.
  # -------------------------------------------------------------------------
  PATCH_JSON="$OUT/eval_cache_type_patch.json"
  EVAL_MAIN="$SRC/tools/dkv-phase4-eval/main.cpp"
  rm -f "$PATCH_JSON"
  if [ ! -f "$EVAL_MAIN" ]; then
    warn "tools/dkv-phase4-eval/main.cpp not found; dense q8_0/q4_0 baselines will be skipped"
    python3 - "$PATCH_JSON" <<'PY'
import json, sys
json.dump({"state": "missing", "file": None}, open(sys.argv[1], "w"), indent=2)
PY
  elif grep -q -- '--cache-type-k' "$EVAL_MAIN" || grep -q -- '-ctk' "$EVAL_MAIN"; then
    log "dkv-phase4-eval already accepts -ctk/-ctv"
    python3 - "$PATCH_JSON" "$EVAL_MAIN" <<'PY'
import hashlib, json, sys
path, src = sys.argv[1], sys.argv[2]
data = open(src, "rb").read()
json.dump({"state": "native", "file": src,
           "sha256": hashlib.sha256(data).hexdigest()},
          open(path, "w"), indent=2)
PY
  else
    log "patching dkv-phase4-eval to accept -ctk/-ctv (dense baselines)"
    if python3 - "$EVAL_MAIN" "$PATCH_JSON" <<'PY'
import hashlib, json, os, shutil, sys

src, out = sys.argv[1], sys.argv[2]
text = open(src, "r", encoding="utf-8").read()
if "--cache-type-k" in text or "-ctk" in text or "cache_type_k" in text:
    json.dump({"state": "native", "file": src,
               "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()},
              open(out, "w"), indent=2)
    sys.exit(0)

anchor_struct = "    std::string out_csv;\n};"
anchor_parse = '        else if (a == "--out-csv") o.out_csv = need("--out-csv");'
anchor_params = "    params.n_gpu_layers = o.ngl;"

for name, anchor in (("struct", anchor_struct), ("parse", anchor_parse),
                     ("params", anchor_params)):
    if text.count(anchor) != 1:
        print("patch anchor %s not found exactly once" % name, file=sys.stderr)
        sys.exit(1)

text = text.replace(anchor_struct,
    "    std::string out_csv;\n"
    "    std::string ctk;\n"
    "    std::string ctv;\n};", 1)
text = text.replace(anchor_parse,
    anchor_parse + "\n"
    '        else if (a == "-ctk" || a == "--cache-type-k") o.ctk = need("-ctk");\n'
    '        else if (a == "-ctv" || a == "--cache-type-v") o.ctv = need("-ctv");', 1)
text = text.replace(anchor_params,
    anchor_params + "\n"
    "    auto cache_type_from_name = [](const std::string & s) -> ggml_type {\n"
    '        if (s == "f32")  return GGML_TYPE_F32;\n'
    '        if (s == "f16")  return GGML_TYPE_F16;\n'
    '        if (s == "bf16") return GGML_TYPE_BF16;\n'
    '        if (s == "q8_0") return GGML_TYPE_Q8_0;\n'
    '        if (s == "q4_0") return GGML_TYPE_Q4_0;\n'
    '        fail("unsupported cache type: " + s);\n'
    '        return GGML_TYPE_F16;\n'
    "    };\n"
    "    if (!o.ctk.empty()) params.cache_type_k = cache_type_from_name(o.ctk);\n"
    "    if (!o.ctv.empty()) params.cache_type_v = cache_type_from_name(o.ctv);", 1)

backup = src + ".pre-ctk-patch"
if not os.path.exists(backup):
    shutil.copy2(src, backup)
with open(src, "w", encoding="utf-8", newline="\n") as f:
    f.write(text)
    f.flush()
    os.fsync(f.fileno())
json.dump({"state": "patched", "file": src, "backup": backup,
           "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()},
          open(out, "w"), indent=2)
print("patched", src)
PY
    then
      log "dkv-phase4-eval cache-type patch: applied"
    else
      warn "could not patch dkv-phase4-eval; dense q8_0/q4_0 baselines will be skipped"
      python3 - "$PATCH_JSON" "$EVAL_MAIN" <<'PY'
import json, sys
json.dump({"state": "no", "file": sys.argv[2]},
          open(sys.argv[1], "w"), indent=2)
PY
    fi
  fi

  log "configuring (one cmake configure, sm_89)"
  CMAKE_ARGS=(
    -S "$SRC"
    -B "$BUILD"
    -G Ninja
    -DGGML_CUDA=ON
    -DCMAKE_CUDA_ARCHITECTURES=89
    -DCMAKE_BUILD_TYPE=Release
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_SERVER=ON
    -DGGML_SOURCE_COMMIT="$SRC_COMMIT"
  )
  printf '%s\n' "cmake ${CMAKE_ARGS[*]}" > "$OUT/cmake_configure.cmd"
  if ! cmake "${CMAKE_ARGS[@]}" 2>&1 | tee "$OUT/cmake_configure.log"; then
    die "cmake configure failed (see $OUT/cmake_configure.log)"
  fi

  # Discover targets.  Ninja's target list is the most reliable.
  NINJA_TARGETS="$OUT/ninja_targets.txt"
  if ! ninja -C "$BUILD" -t targets all > "$NINJA_TARGETS" 2>/dev/null; then
    cmake --build "$BUILD" --target help > "$NINJA_TARGETS" 2>/dev/null || true
  fi
  awk -F: '{gsub(/^[ \t]+|[ \t]+$/,"",$1); print $1}' "$NINJA_TARGETS" | sort -u > "$OUT/target_names.txt"

  has_target() { grep -qxF "$1" "$OUT/target_names.txt"; }
  first_target() {   # first_target CAND...
    local t
    for t in "$@"; do
      if has_target "$t"; then printf '%s\n' "$t"; return 0; fi
    done
    return 1
  }

  REQ_TARGETS=()
  for t in llama-bench llama-completion dkv-phase4-eval; do
    if has_target "$t"; then
      REQ_TARGETS+=("$t")
    else
      warn "required target '$t' is not in the build graph"
      warn "available targets mentioning llama/bench/dkv:"
      grep -iE 'llama|bench|dkv|phase4' "$OUT/target_names.txt" | sed -n '1,80p' >&2 || true
      die "required build target '$t' is missing"
    fi
  done

  OPT_TARGETS=()
  if t=$(first_target llama-server server); then
    OPT_TARGETS+=("$t")
  else
    warn "no llama-server/server target found; Stage C server path will be unavailable"
  fi
  if t=$(first_target llama-batched-bench batched-bench llama_batched_bench); then
    OPT_TARGETS+=("$t")
  else
    warn "no llama-batched-bench/batched-bench target found; multi-slot will be skipped"
  fi

  log "building required targets: ${REQ_TARGETS[*]} (-j $JOBS)"
  printf '%s\n' "cmake --build $BUILD --target ${REQ_TARGETS[*]} -j $JOBS" > "$OUT/build.cmd"
  if ! cmake --build "$BUILD" --target "${REQ_TARGETS[@]}" -j "$JOBS" 2>&1 | tee "$OUT/build.log"; then
    die "build of the required targets failed (see $OUT/build.log)"
  fi
  # Optional tools: a broken optional target must not invalidate the required
  # build.  The suite degrades gracefully when one is missing.
  for t in "${OPT_TARGETS[@]}"; do
    log "building optional target: $t"
    if ! cmake --build "$BUILD" --target "$t" -j "$JOBS" 2>&1 | tee -a "$OUT/build.log" >/dev/null; then
      warn "optional target '$t' failed to build; the suite will skip its stage"
    fi
  done
  log "build finished"
fi

# ---------------------------------------------------------------------------
# 6. Locate binaries and write the build manifest
# ---------------------------------------------------------------------------
find_bin() {   # find_bin NAME [EXTRA_NAME...]
  local name="$1"; shift
  local p
  for p in "$BUILD/bin/$name" "$BUILD/$name"; do
    [ -f "$p" ] && { printf '%s\n' "$p"; return 0; }
  done
  p=$(find "$BUILD" -maxdepth 4 -type f -name "$name" 2>/dev/null | sed -n '1p')
  [ -n "$p" ] && { printf '%s\n' "$p"; return 0; }
  local alt
  for alt in "$@"; do
    p=$(find "$BUILD" -maxdepth 4 -type f -name "$alt" 2>/dev/null | sed -n '1p')
    [ -n "$p" ] && { printf '%s\n' "$p"; return 0; }
  done
  return 1
}

BENCH_BIN=$(find_bin llama-bench) || die "llama-bench binary not found under $BUILD"
COMPLETION_BIN=$(find_bin llama-completion) || die "llama-completion binary not found under $BUILD"
EVAL_BIN=$(find_bin dkv-phase4-eval phase4-eval dkv_phase4_eval) || die "dkv-phase4-eval binary not found under $BUILD"
SERVER_BIN=$(find_bin llama-server server llama_server || true)
BATCHED_BIN=$(find_bin llama-batched-bench batched-bench llama_batched_bench || true)

log "binaries:"
log "  llama-bench        = $BENCH_BIN"
log "  llama-completion   = $COMPLETION_BIN"
log "  dkv-phase4-eval    = $EVAL_BIN"
log "  llama-server       = ${SERVER_BIN:-<missing>}"
log "  llama-batched-bench= ${BATCHED_BIN:-<missing>}"

BENCH_SHA=$(sha256sum "$BENCH_BIN" | awk '{print $1}')
COMPLETION_SHA=$(sha256sum "$COMPLETION_BIN" | awk '{print $1}')
EVAL_SHA=$(sha256sum "$EVAL_BIN" | awk '{print $1}')
SERVER_SHA=""
BATCHED_SHA=""
if [ -n "$SERVER_BIN" ]; then
  SERVER_SHA=$(sha256sum "$SERVER_BIN" | awk '{print $1}')
fi
if [ -n "$BATCHED_BIN" ]; then
  BATCHED_SHA=$(sha256sum "$BATCHED_BIN" | awk '{print $1}')
fi

export MANIFEST_OUT="$OUT/build_manifest.json"
export MANIFEST_GPU_NAME="$GPU_NAME"
export MANIFEST_VRAM_MIB="$VRAM_MIB"
export MANIFEST_DRIVER="$DRIVER"
export MANIFEST_SOURCE_SHA="$ACTUAL_SHA"
export MANIFEST_SOURCE_COMMIT="$SRC_COMMIT"
# run_vm_suite.py reads this when --engine-commit is not given
printf '%s\n' "$SRC_COMMIT" > "$BUILD/ENGINE_COMMIT"
export MANIFEST_SOURCE_TGZ="$SRC_TGZ"
export MANIFEST_SRC="$SRC"
export MANIFEST_BUILD="$BUILD"
export MANIFEST_BENCH="$BENCH_BIN"
export MANIFEST_COMPLETION="$COMPLETION_BIN"
export MANIFEST_EVAL="$EVAL_BIN"
export MANIFEST_SERVER="${SERVER_BIN:-}"
export MANIFEST_BATCHED="${BATCHED_BIN:-}"
export MANIFEST_BENCH_SHA="$BENCH_SHA"
export MANIFEST_COMPLETION_SHA="$COMPLETION_SHA"
export MANIFEST_EVAL_SHA="$EVAL_SHA"
export MANIFEST_SERVER_SHA="$SERVER_SHA"
export MANIFEST_BATCHED_SHA="$BATCHED_SHA"
export MANIFEST_SKIPPED_BUILD="$SKIPPED_BUILD"
export MANIFEST_PATCH_JSON="$PATCH_JSON"
export MANIFEST_SKIP_MODEL_DOWNLOAD="${SKIP_MODEL_DOWNLOAD:-0}"

python3 - <<'PY'
import datetime, json, os, platform

def env(name):
    return os.environ.get(name, "")

old = {}
try:
    old = json.load(open(env("MANIFEST_OUT"), "r", encoding="utf-8"))
except Exception:
    old = {}

patch = {}
patch_path = env("MANIFEST_PATCH_JSON")
if patch_path and os.path.isfile(patch_path):
    try:
        patch = json.load(open(patch_path, "r", encoding="utf-8"))
    except Exception:
        patch = {}
if not patch:
    # Reusing a manifest: carry its recorded patch state forward.
    patch = ((old.get("build") or {}).get("eval_cache_type_patch") or {})

binaries = {
    "llama-bench":         {"path": env("MANIFEST_BENCH"),      "sha256": env("MANIFEST_BENCH_SHA")},
    "llama-completion":    {"path": env("MANIFEST_COMPLETION"), "sha256": env("MANIFEST_COMPLETION_SHA")},
    "dkv-phase4-eval":     {"path": env("MANIFEST_EVAL"),       "sha256": env("MANIFEST_EVAL_SHA")},
}
if env("MANIFEST_SERVER"):
    binaries["llama-server"] = {"path": env("MANIFEST_SERVER"), "sha256": env("MANIFEST_SERVER_SHA")}
if env("MANIFEST_BATCHED"):
    binaries["llama-batched-bench"] = {"path": env("MANIFEST_BATCHED"), "sha256": env("MANIFEST_BATCHED_SHA")}

manifest = {
    "schema": "phase4-build-manifest/1",
    "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "host": {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    },
    "gpu": {
        "name": env("MANIFEST_GPU_NAME"),
        "memory_total_mib": int(env("MANIFEST_VRAM_MIB") or 0),
        "driver_version": env("MANIFEST_DRIVER"),
        "target_arch": "sm_89",
    },
    "source": {
        "tarball": env("MANIFEST_SOURCE_TGZ"),
        "sha256": env("MANIFEST_SOURCE_SHA"),
        "fork_commit": env("MANIFEST_SOURCE_COMMIT"),
        "extracted_to": env("MANIFEST_SRC"),
    },
    "build": {
        "dir": env("MANIFEST_BUILD"),
        "generator": "Ninja",
        "cuda": True,
        "cuda_architectures": "89",
        "build_type": "Release",
        "skipped_because_manifest_matched": env("MANIFEST_SKIPPED_BUILD") == "1",
        "eval_cache_type_patch": patch,
    },
    "binaries": binaries,
}

if env("MANIFEST_SKIP_MODEL_DOWNLOAD") == "1" and (old.get("model") or None):
    # A build-only rerun must not erase the earlier model provenance.
    manifest["model"] = old["model"]

tmp = env("MANIFEST_OUT") + ".tmp"
with open(tmp, "w", encoding="utf-8", newline="\n") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)
    f.write("\n")
    f.flush()
    os.fsync(f.fileno())
os.replace(tmp, env("MANIFEST_OUT"))
print("wrote", env("MANIFEST_OUT"))
PY

log "build manifest: $OUT/build_manifest.json"

# ---------------------------------------------------------------------------
# 7. Download the GGUF named by HF_REPO / HF_FILE into /content/models
# ---------------------------------------------------------------------------
if [ "${SKIP_MODEL_DOWNLOAD:-0}" = "1" ]; then
  warn "SKIP_MODEL_DOWNLOAD=1: no model downloaded"
else
  [ -n "${HF_REPO:-}" ] || die "HF_REPO is required (e.g. bartowski/Qwen2.5-7B-Instruct-1M-GGUF)"
  [ -n "${HF_FILE:-}" ] || die "HF_FILE is required (e.g. model.gguf)"

  HF_REVISION=${HF_REVISION:-}
  log "downloading GGUF: repo='$HF_REPO' file='$HF_FILE' revision='${HF_REVISION:-default}' -> $MODELS_DIR"

  MODEL_PATH=$(HF_HUB_ENABLE_HF_TRANSFER=1 python3 -c \
    'import os, sys; from huggingface_hub import hf_hub_download; \
p = hf_hub_download(repo_id=sys.argv[1], filename=sys.argv[2], revision=(sys.argv[3] or None), local_dir=sys.argv[4]); \
print(p)' "$HF_REPO" "$HF_FILE" "$HF_REVISION" "$MODELS_DIR" 2>&1 | tee "$OUT/model_download.log" | tail -n 1 || true)

  # The last line is the path; tolerate a huggingface_hub warning on the line before.
  if [ ! -f "$MODEL_PATH" ]; then
    MODEL_PATH=$(grep -aE '/.*\.gguf$' "$OUT/model_download.log" | tail -n 1 || true)
  fi
  [ -n "$MODEL_PATH" ] && [ -f "$MODEL_PATH" ] || die "model download did not produce a GGUF file (see $OUT/model_download.log)"

  MODEL_SIZE=$(stat -c '%s' "$MODEL_PATH" 2>/dev/null || echo 0)
  [ "$MODEL_SIZE" -gt 1000000 ] || die "downloaded model is suspiciously small ($MODEL_SIZE bytes): $MODEL_PATH"

  printf '%s\n' "$MODEL_PATH" > "$OUT/model_path.txt"
  printf '%s\n' "HF_REPO=$HF_REPO" "HF_FILE=$HF_FILE" "HF_REVISION=$HF_REVISION" > "$OUT/model_env.txt"
  log "model: $MODEL_PATH ($MODEL_SIZE bytes)"

  # Add model provenance to the manifest without rewriting the binary hashes.
  python3 - "$OUT/build_manifest.json" "$MODEL_PATH" "$HF_REPO" "$HF_FILE" "${HF_REVISION:-}" "$MODEL_SIZE" <<'PY'
import json, os, sys
path, model_path, repo, filename, revision, size = sys.argv[1:7]
with open(path, "r", encoding="utf-8") as f:
    m = json.load(f)
m["model"] = {
    "repo": repo,
    "file": filename,
    "revision": revision or None,
    "path": model_path,
    "size_bytes": int(size),
}
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8", newline="\n") as f:
    json.dump(m, f, indent=2, ensure_ascii=False)
    f.write("\n")
    f.flush()
    os.fsync(f.fileno())
os.replace(tmp, path)
PY
fi

# ---------------------------------------------------------------------------
# 8. Final summary
# ---------------------------------------------------------------------------
log "======================================================================"
log "SETUP OK"
log "  GPU        : $GPU_NAME (${VRAM_MIB} MiB, driver $DRIVER)"
log "  source SHA : $ACTUAL_SHA"
log "  build dir  : $BUILD"
log "  manifest   : $OUT/build_manifest.json"
log "  bench      : $BENCH_BIN"
log "  completion : $COMPLETION_BIN"
log "  eval       : $EVAL_BIN"
[ -n "$BATCHED_BIN" ] && log "  batched    : $BATCHED_BIN" || log "  batched    : <missing>"
if [ "${SKIP_MODEL_DOWNLOAD:-0}" != "1" ]; then
  log "  model      : $MODEL_PATH"
fi
log "Next:"
log "  python3 run_vm_suite.py --model-id B1 --gguf ${MODEL_PATH:-<path>} --build-dir $BUILD --out-dir $OUT/B1"
log "======================================================================"
