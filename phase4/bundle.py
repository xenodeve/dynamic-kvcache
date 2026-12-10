"""Pack the Phase 4 upload folder from this repo.

Every ``phase4/plans/plan-*.json`` uploads from ``C:/Strata-exp/phase4-bundle/``. Packing that folder from the
repo is what guarantees a re-run ships the suite in ``phase4/`` and not an older copy left on disk (#180).

    python phase4/bundle.py pack --engine-tarball <llamacpp-dkv-src.tar.gz> [--out C:/Strata-exp/phase4-bundle]

Build the engine tarball from the pin first (``phase4/README.md``, Re-run step 1). ``MANIFEST.json`` records the
sha256 of every packed file and the suite revision, so a pulled run can be traced back to what was uploaded.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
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


def pack(out: Path, engine_tarball: Path) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in SUITE_FILES:
        shutil.copyfile(HERE / name, out / name)
    shutil.copyfile(engine_tarball, out / TARBALL)
    digest = _sha256(out / TARBALL)
    (out / CHECKSUM).write_text("%s  %s\n" % (digest, TARBALL), encoding="utf-8", newline="\n")
    manifest = {
        "suite_rev": _suite_rev(),
        "engine_tarball_source": str(engine_tarball),
        "files": {name: _sha256(out / name) for name in PACKED},
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="copy the suite and the engine tarball into the upload folder")
    p.add_argument("--engine-tarball", required=True, type=Path)
    p.add_argument("--out", default=DEFAULT_OUT, type=Path)
    args = ap.parse_args(argv)
    print(json.dumps(pack(args.out, args.engine_tarball), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
