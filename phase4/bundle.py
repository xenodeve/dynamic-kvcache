"""Pack the Phase 4 upload folder from this repo.

Every ``phase4/plans/plan-*.json`` uploads from ``C:/Strata-exp/phase4-bundle/``. Packing that folder from the
repo is what guarantees a re-run ships the suite in ``phase4/`` and not an older copy left on disk (#180).

    python phase4/bundle.py pack --fork <clone of xenodeve/llama.cpp-dkv> [--out C:/Strata-exp/phase4-bundle]

The engine tarball is built here, by ``git archive`` of the ``fork_commit`` named in
``third_party/llama.cpp-dkv/pin.json``, so the upload is the pinned engine and nothing else. ``--engine-tarball``
still takes a ready tarball, and the manifest then says ``"pinned": false``. ``MANIFEST.json`` records the sha256
of every packed file, the suite revision and the fork commit, so a pulled run can be traced back to what was
uploaded.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = HERE.parent / "third_party" / "llama.cpp-dkv" / "pin.json"
DEFAULT_OUT = "C:/Strata-exp/phase4-bundle"
SUITE_FILES = ("run_vm_suite.py", "setup_and_build.sh")
TARBALL = "llamacpp-dkv-src.tar.gz"
CHECKSUM = "llamacpp-dkv-src.sha256"
PACKED = (*SUITE_FILES, TARBALL, CHECKSUM)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _suite_rev() -> int:
    spec = importlib.util.spec_from_file_location("phase4_suite_for_bundle", HERE / "run_vm_suite.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return int(mod.SUITE_REV)


def _git(fork: Path, *args: str) -> subprocess.CompletedProcess:
    # core.autocrlf=false: git archive applies eol conversion, and the pin is LF.
    return subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(fork), *args],
                          capture_output=True, text=True)


def archive_pinned(fork: Path, dest: Path, pin_path: Path = PIN) -> str:
    """Write ``git archive`` of the pin's fork_commit to ``dest``; return the commit."""
    commit = json.loads(Path(pin_path).read_text(encoding="utf-8"))["fork_commit"]
    if _git(fork, "cat-file", "-e", commit + "^{commit}").returncode != 0:
        raise RuntimeError("the fork clone %s does not hold the pinned commit %s; fetch it first"
                           % (fork, commit))
    res = _git(fork, "archive", "--format=tar.gz", "-o", str(Path(dest).resolve()), commit)
    if res.returncode != 0:
        raise RuntimeError("git archive of %s failed: %s" % (commit, res.stderr.strip()))
    return commit


def pack(out: Path, fork: Path | None = None, engine_tarball: Path | None = None,
         pin_path: Path = PIN) -> dict:
    if (fork is None) == (engine_tarball is None):
        raise ValueError("give exactly one of fork (build from the pin) or engine_tarball (unpinned)")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in SUITE_FILES:
        shutil.copyfile(HERE / name, out / name)
    if fork is not None:
        commit = archive_pinned(Path(fork), out / TARBALL, pin_path)
        source = "git archive %s of %s" % (commit, fork)
    else:
        commit = None
        shutil.copyfile(engine_tarball, out / TARBALL)
        source = str(engine_tarball)
    digest = _sha256(out / TARBALL)
    (out / CHECKSUM).write_text("%s  %s\n" % (digest, TARBALL), encoding="utf-8", newline="\n")
    manifest = {
        "suite_rev": _suite_rev(),
        "pinned": commit is not None,
        "fork_commit": commit,
        "engine_tarball_source": source,
        "files": {name: _sha256(out / name) for name in PACKED},
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="copy the suite and the pinned engine tarball into the upload folder")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--fork", type=Path, help="a clone of the engine fork holding pin.json's fork_commit")
    src.add_argument("--engine-tarball", type=Path,
                     help="a ready tarball instead; recorded as unpinned (\"pinned\": false)")
    p.add_argument("--out", default=DEFAULT_OUT, type=Path)
    args = ap.parse_args(argv)
    print(json.dumps(pack(args.out, fork=args.fork, engine_tarball=args.engine_tarball), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
