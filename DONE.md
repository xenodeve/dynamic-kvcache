# DONE — Agent Session Log

> Newest entry on top. One dated `##` heading per shipped unit so an agent can jump to one.
> When this crosses ~a few hundred lines or a phase closes, move older entries to
> `DONE-archive-<period>.md` and leave a redirect line here.

---

## Research rules adopted from mip-research (2026-12-02), branch `docs/11-research-rules`

**Goal:** the developer asked for every development and research rule from mip-research that DKV needs or can use.

**Shipped:** `docs/agents/research.md` (11 sections, source `93a5170`), `docs/ERRATA.md`, a `CLAUDE.md` pointer, a survey-manifest entry, a ledger row for the parked merge-rule decision.

**Validation:** `sh scripts/check-docs.sh` → ok; `engine_lock.py status --gpu 1` and `tools/igc/answer_check.py` exist as cited (run / listed).

**Decided in the same PR:** the merge rule left open here was decided by the developer (2026-12-02): merge once the
`t4-dev-workflow` is complete; `.claude/t4.json` `"autoMerge": true`, and its ledger row was closed (`docs/agents/research.md` §11).

---

## ADR 0001: engine and model (2026-12-02), branch `docs/9-adr-0001-engine`

**Goal:** record the developer's choice of Strata-xeno + Qwen3.5-4B NVFP4 (single GPU), which RFC §1 left open.

**Shipped:** `docs/adr/0001-engine-strata-xeno-qwen35-4b.md`, its index row, the `CONTEXT.md` scope line (EN/TH), ledger Track 3b (P1-P3).

**Validation:** facts cited from xenodeve/Strata-xeno#297 comments and `include/strata/kernels/kv_stream.hpp` (read, not run); `sh scripts/check-docs.sh` → ok.

---

## Tracker and triage-label conventions (2026-12-02, /setup-matt-pocock-skills + /code-review), branch `chore/7-tracker-conventions`

**Goal:** close the bootstrap follow-up: the engineering skills read `docs/agents/issue-tracker.md` and `triage-labels.md`, which `CLAUDE.md` already pointed at.

**Shipped:** `docs/agents/issue-tracker.md` (GitHub seed + pointer to the bilingual rule + close-with-reason), `docs/agents/triage-labels.md` (five roles + T4 groups), `CLAUDE.md` `## Agent skills` block; ledger row removed.

**Validation:** `sh scripts/check-docs.sh` → ok; every label in `triage-labels.md` found in `gh label list`. code-review (Standards + Spec) ran; findings fixed or skipped with reasons in the PR.

---

## T4 operating layer bootstrapped, Active tier (2026-12-02, /using-t4 + t4-project-bootstrap)

**Goal:** give this RFC-stage repo the T4 agent-primary operating layer before any code, so the
first Phase -1 work starts with memory, tracker rules and gates in place.

**Shipped:**
- `CLAUDE.md` — operating manual; `using-t4` as standing default; bootstrap decisions recorded.
- `.claude/` — `t4.json` marker (`verify` = `sh scripts/check-docs.sh`), `settings.json` hook wiring, `hooks/` (all upstream scripts + `using-t4.snapshot.md`).
- `.githooks/` — pre-push guards; `.gitattributes` pins LF for them (`core.autocrlf=true` here).
- `.github/workflows/t4-verify.yml` (`docs`, `guards` jobs), `.github/dependabot.yml` (actions only).
- `scripts/check-docs.sh` — relative-link, placeholder and hook-wiring check.
- `CONTEXT.md`, `UBIQUITOUS_LANGUAGE.md`, `PRODUCT.md` — bilingual, drawn from the RFC + README only.
- `docs/OPEN-WORK-LEDGER.md` (seeded from `README.md` lines 7, 12-15, 17), `Obsidian-dynamic-kvcache/` vault, `docs/agents/{workflow,domain}.md`, `docs/adr/README.md`, `docs/reports/*`, `docs/research/README.md`, `docs/superpowers/{plans,specs}/README.md`.
- Default branch renamed `master` → `main` on GitHub.

**Validation:** `sh scripts/check-docs.sh` → `check-docs: ok`; each of its three checks shown red on
a dirty probe (broken link, an unfilled org/repo placeholder, a removed hook) and green after. `t4-gate` fed through
`run-hook.cmd`: `gh pr create` with no issue → deny; with `Closes #1` → no output; `git reset --hard`
→ deny; `git status` → no output. **CI did not run:** GitHub Actions is blocked by an account
billing lock ("the job was not started because your account is locked due to a billing issue"), so
the ruleset requires no checks and restoring them is #3.

**Next:** developer runs `/setup-matt-pocock-skills` for `docs/agents/{issue-tracker,triage-labels}.md` (ledger Track 4).

---
