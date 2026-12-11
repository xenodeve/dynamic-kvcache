"""Shared plumbing for the paper runner: the rev-4 suite helpers, hashing, JSONL, the GGUF tokenizer.

The DKV_STATUS parsing, the SFA16 proof and the finite check are rev 4's (``phase4/run_vm_suite.py``), imported, not
copied, so a fix there reaches the paper rows too (PROTOCOL §2: "no second harness").
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SUITE_PATH = ROOT / "phase4" / "run_vm_suite.py"


def _load_suite():
    name = "phase4_run_vm_suite"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SUITE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


SUITE = _load_suite()
parse_dkv_status = SUITE.parse_dkv_status
sfa16_confirmed = SUITE.sfa16_confirmed
engine_fields = SUITE.engine_fields
build_check = SUITE.build_check
commit_matches = SUITE.commit_matches
finite = SUITE._finite
sha256_file = SUITE.sha256_file
sha256_text = SUITE.sha256_text
shell_join = SUITE.shell_join
iso_now = SUITE.iso_now
atomic_write_json = SUITE.atomic_write_json
atomic_write_text = SUITE.atomic_write_text
jsonable = SUITE.jsonable

USER_AGENT = "python-urllib"
PIN_PATH = ROOT / "third_party" / "llama.cpp-dkv" / "pin.json"


def check_commit(c, what="engine commit"):
    if not isinstance(c, str) or not re.fullmatch(r"[0-9a-f]{40}", c):
        raise ValueError("%s must be 40 lowercase hex, got %r" % (what, c))
    return c


def pin_commit(path=PIN_PATH):
    """The engine pin every claim row must come from: ``fork_commit`` of third_party/llama.cpp-dkv/pin.json."""
    return check_commit(json.loads(Path(path).read_text(encoding="utf-8")).get("fork_commit"), "pin.json fork_commit")


def append_jsonl(path, row):
    """Append one row and fsync, so a cut run keeps every finished row (append-only, resume-safe)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(jsonable(row), ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    """Rows of a JSONL file; a torn last line (a cut write) is ignored, any other bad line is an error."""
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise
    return out


def fetch(url, dest, expect_sha256=None, timeout=120):
    """Download ``url`` to ``dest`` once (cached), verify sha256 when known; returns the file's sha256."""
    dest = Path(dest)
    if dest.exists():
        got = sha256_file(dest)
        if expect_sha256 and got != expect_sha256:
            raise RuntimeError("cached %s has sha256 %s, expected %s" % (dest, got, expect_sha256))
        return got
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    got = sha256_file(tmp)
    if expect_sha256 and got != expect_sha256:
        tmp.unlink()
        raise RuntimeError("%s has sha256 %s, expected %s" % (url, got, expect_sha256))
    os.replace(tmp, dest)
    return got


class LlamaTokenize:
    """The GGUF's own tokenizer, through the engine's ``llama-tokenize`` (target ``llama-tokenize``, tools/tokenize).

    The text goes through a UTF-8 file (``-f``) with ``--no-escape``, so the bytes are tokenized verbatim (no stdin or
    ``-p`` quoting on Windows, no escape rewriting of literal backslashes). ``add_bos`` follows the model, as the
    engine's prefill does; ``parse_special`` is on for prompts (templates hold special tokens) and off for corpus text.
    """

    def __init__(self, exe, gguf):
        self.exe = str(exe)
        self.gguf = str(gguf)
        if not Path(self.exe).exists():
            raise FileNotFoundError(
                "llama-tokenize not found at %s: build the fork's target `llama-tokenize` "
                "(cmake --build <build> --target llama-tokenize)" % self.exe)

    def argv(self, path, add_bos=True, parse_special=True):
        a = [self.exe, "-m", self.gguf, "-f", str(path), "--ids", "--log-disable", "--no-escape"]
        if not add_bos:
            a.append("--no-bos")
        if not parse_special:   # on is llama-tokenize's default (arg.cpp:1407); it has no --parse-special flag
            a.append("--no-parse-special")
        return a

    def __call__(self, text, add_bos=True, parse_special=True):
        fd, path = tempfile.mkstemp(suffix=".txt")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(text.encode("utf-8"))
            res = subprocess.run(self.argv(path, add_bos, parse_special), capture_output=True, timeout=600)
        finally:
            os.unlink(path)
        if res.returncode != 0:
            raise RuntimeError("llama-tokenize failed (%d): %s" % (res.returncode, res.stderr.decode("utf-8", "replace")[-500:]))
        return parse_ids(res.stdout.decode("utf-8", "replace"))


def parse_ids(stdout):
    """The id list ``llama-tokenize --ids`` prints, e.g. ``[1, 2, 3]`` (the last such line)."""
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            body = s[1:-1].strip()
            return [int(x) for x in body.split(",")] if body else []
    raise ValueError("no id list in llama-tokenize output")
