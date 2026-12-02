# Survey manifest — provenance cache

So a later scan does **not** re-read sources that haven't changed. Before re-reading a file,
compare `git log -1 --format=%H -- <path>` with `last_commit` below: equal ⇒ skip; changed ⇒ read
only `git diff <last_commit>..HEAD -- <path>`.

## Fragment index

| Fragment | Scope | Status |
|---|---|---|
| this file | root docs read at bootstrap; mip-research rules read for #11 | LIVING |

### README.md
- **last_commit:** 9dd0ca3073d515930f5b5b5d3fe0f5c1e7900e89
- **lines_covered:** 1-36 (full)
- **read_date:** 2026-12-02
- **findings:** mip-research requirements at lines 12-15; premises in doubt at line 17; prior-art reading rule at line 7. All carried into `docs/OPEN-WORK-LEDGER.md` Tracks 1-2.

### docs/master-plan.md
- **last_commit:** 9dd0ca3073d515930f5b5b5d3fe0f5c1e7900e89
- **lines_covered:** 1-139 (full)
- **read_date:** 2026-12-02
- **findings:** tiers §2 table (lines 37-41); dual-axis selection + GQA contract lines 56-73; two-path transfer lines 77-81; "measured" Qwen3.5-4B figures §3 (lines 85-93); validation gates §6 (lines 121-128). Glossary in `UBIQUITOUS_LANGUAGE.md` is drawn from these.

### xenodeve/mip-research `AGENTS.md`, `CLAUDE.md`, `docs/review-gate.md`, `docs/ERRATA.md` (head), `docs/INDEX.md` "Model builds", `scripts/pc/engine_lock.py` (head)
- **last_commit:** 93a5170ed23664a62697cd674c23ab59ca32e095 (repo HEAD, branch `cuda-mathbackend`; these files clean, `.claude/` untracked)
- **lines_covered:** `AGENTS.md` 1-603 (full); `CLAUDE.md` 1-30; `review-gate.md` 59-64; `ERRATA.md` 1-34; `INDEX.md` 47-66; `engine_lock.py` 1-35
- **read_date:** 2026-12-02
- **findings:** adopted / adapted / not adopted per section in `docs/agents/research.md` §11 and PR for #11. The shared lock is `scripts/pc/engine_lock.py` (default `C:/Users/xenod/mip-work/engine.lock`, per card with `--gpu N`).
