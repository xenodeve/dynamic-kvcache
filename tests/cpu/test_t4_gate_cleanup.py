"""t4-gate removes its verify worktree on every exit, and sweeps the ones a killed gate left (#237).

Each gate run checks the PR head out under `mktemp -d` and builds a ~0.9 GB `.venv` there. A gate
killed before its cleanup line (the harness's hook timeout) left 29 of them, ~26 GB, in %TEMP%.
"""

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HOOK = ROOT / ".claude" / "hooks" / "t4-gate"
BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(
    not BASH or not shutil.which("git") or not shutil.which("perl"), reason="needs bash, git and perl"
)


def sh(cmd, cwd, env=None, check=True):
    return subprocess.run([BASH, "-c", cmd], cwd=cwd, env=env, capture_output=True, text=True, check=check)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / ".claude").mkdir(parents=True)
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "gh").write_text(
        '#!/bin/sh\ncase "$*" in\n  *"pr view"*) git rev-parse HEAD ;;\n  *"pr diff"*) echo README.md ;;\nesac\n',
        newline="\n",
    )
    os.chmod(fake / "gh", 0o755)
    env = dict(os.environ, TMPDIR=sh(f"cygpath -u '{tmp}' 2>/dev/null || echo '{tmp}'", tmp_path).stdout.strip())
    env["PATH"] = sh(f"cygpath -u '{fake}' 2>/dev/null || echo '{fake}'", tmp_path).stdout.strip() + os.pathsep + env["PATH"]
    sh("git init -q . && git config user.email t@t && git config user.name t", r)
    return r, tmp, env


def set_verify(r, verify):
    (r / ".claude" / "t4.json").write_text('{"t4": true, "verify": "%s", "autoMerge": true}\n' % verify)
    sh("git add -A && git commit -qm c --allow-empty", r)


def gate(r, env):
    payload = '{"tool_name":"Bash","tool_input":{"command":"gh pr merge 5 --merge"}}'
    return subprocess.run([BASH, str(HOOK)], cwd=r, env=env, input=payload, capture_output=True, text=True)


def leftovers(r, tmp):
    wts = [ln for ln in sh("git worktree list --porcelain", r).stdout.splitlines() if ln.startswith("worktree ")]
    return wts[1:], sorted(p.name for p in tmp.iterdir())


@pytest.mark.parametrize("verify,denied", [("true", False), ("false", True)])
def test_worktree_removed_after_pass_and_fail(repo, verify, denied):
    r, tmp, env = repo
    set_verify(r, verify)
    out = gate(r, env)
    assert ('"deny"' in out.stdout) is denied, out.stdout + out.stderr
    assert leftovers(r, tmp) == ([], []), "the gate left its worktree or its mktemp dir behind"


def test_worktree_removed_after_config_mismatch_deny(repo):
    r, tmp, env = repo
    set_verify(r, "true")
    (r / ".claude" / "t4.json").write_text('{"t4": true, "verify": "echo local", "autoMerge": true}\n')
    out = gate(r, env)
    assert "differs from this repo" in out.stdout
    assert leftovers(r, tmp) == ([], [])


def fake_leak(r, tmp, name, pid=None, age_s=0):
    parent = tmp / name
    parent.mkdir()
    sh(f"git worktree add -q --detach '{parent / 't4-verify'}' HEAD", r)
    if pid is not None:
        (parent / "t4-gate.pid").write_text(f"{pid}\n")
    if age_s:
        t = time.time() - age_s
        for p in (parent, parent / "t4-verify", parent / "t4-gate.pid"):
            if p.exists():
                os.utime(p, (t, t))
    return parent


def test_next_gate_sweeps_dead_gates_but_not_a_live_one(repo):
    r, tmp, env = repo
    set_verify(r, "true")
    dead_pid = sh("echo $$", r).stdout.strip()  # that shell has exited
    live = subprocess.Popen([BASH, "-c", "echo $$; exec sleep 120"], stdout=subprocess.PIPE, text=True)
    try:
        live_pid = live.stdout.readline().strip()
        fake_leak(r, tmp, "tmp.deadpid0001", pid=dead_pid)
        fake_leak(r, tmp, "tmp.unmarked01", age_s=3 * 3600)  # no marker: never the sweep's to judge
        fake_leak(r, tmp, "tmp.livegate001", pid=live_pid)
        # a dead marker OUTSIDE the mktemp base (a user's own worktree that happens to match the shape)
        elsewhere = tmp.parent / "work"
        elsewhere.mkdir()
        fake_leak(r, elsewhere, "tmp.users0001", pid=dead_pid)
        out = gate(r, env)
        assert '"deny"' not in out.stdout, out.stdout + out.stderr
        wts, dirs = leftovers(r, tmp)
        assert dirs == ["tmp.livegate001", "tmp.unmarked01"]
        assert (elsewhere / "tmp.users0001" / "t4-verify").is_dir()
        assert sorted(Path(w.split(" ", 1)[1]).parent.name for w in wts) == ["tmp.livegate001", "tmp.unmarked01", "tmp.users0001"]
    finally:
        live.kill()
