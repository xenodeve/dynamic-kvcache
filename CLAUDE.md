# CLAUDE.md — Dynamic KVCache (DKV)

Operating manual for the coding agent, which is this repo's primary developer.

## North star

DKV is a **proposed** KV cache architecture (RFC v3.0, `docs/master-plan.md`): full KV for every page, moved across
three tiers; the core chooses pages by Axis 1, and Axis 2 and the rest are candidates that need evidence first. The engine
exists: Phase 0–3 kernels run in standalone `dkv_core/` and in `llama.cpp` (fork `xenodeve/llama.cpp-dkv`, pinned in
`third_party/llama.cpp-dkv/`), but its kernel numerics are not independently verified (`docs/ERRATA.md` DKV-25).
- **The design point is SFA16 (#147):** a 3-bit KVarN shadow of every token in VRAM, a nested `+4`-bit refinement in
  pinned host RAM (no SSD), and a Delta-Page Ring Buffer at C = 64. KV VRAM max 0.2456 and `mem_total` (VRAM + RAM, scale
  metadata included) 0.492 are **computed** from bit widths, not measured, for #147's layout; the engine does not run that layout,
  and its own allocations (Qwen3.5-4B) compute above q4_0's 0.28125 at every length to 128K; peak VRAM measured on the pin (RTX 5060 Ti, F16 weights, clean path, 64K and 128K) matches that accounting to within 6–8 MiB once llama's compute buffer is held equal (`docs/ERRATA.md` DKV-34). #147 re-read the 18 held-out rows #121 had
  already read, and its run is archive-only, so its confirmation is weak (DKV-26). On the engine's clean path (diagnostic,
  4B F16 weights) the design point is 2.18× plain q8_0 at 16K and 4.93× at 64K
  (per-doc geometric mean on PG-19, not the #114 statistic): it fails the KL reading there (DKV-33).
- **History: A16 (#121, 2026-12-06).** Phase -1A (offline trace replay) passed on held-out with A16, the earlier
  design-selection result: median KL **1.064× plain q8_0 (E2)**, the convention papers use, and 1.126× E2S (q8_0 with
  sink and tail bf16). Lead with the common convention, then the stricter bar: `docs/measurement-strictness.md`.
  `vram_frac` 0.244 is computed. Its q8_0 copy sat on NVMe; counted on the bar's VRAM + RAM tier (copy in RAM) A16 is
  ≈ 0.77 and fails the third clause, and the 0.25 once quoted for it counts the NVMe tier, which the bar text does not
  state. Phase 0 replay (#126, #127): A16's NVMe p95 is 9.54 ms per token with an 80-Page Hot RAM cache, against an
  assumed 12.2 ms step.
- The closest prior art is StrataFlux (arXiv 2611.08363); #132 measured its configuration as the baseline to beat.
- **Phase 4's rev-3 rows are history only.** Suite rev 4 and the engine fixes are in progress, and paper-grade numbers
  come only from the #182 re-measure. Phase 4 PPL is a repetition-window score: it detects damage, it does not rank
  quality.

Every Phase -1A quality number is bf16 HF, not NVFP4.

Every number in the RFC is a target or a premise until a record measures it. Never repeat an RFC
figure as a measured fact; `README.md` names two premises that are already in doubt.

**The worth-it bar (developer, 2026-12-05, #114).** A design is worth building only when it has all three: KL close to
dense q8_0 (median per-question KL ratio vs E2 ≤ 1.5, not merely better than q4); VRAM below q4 (`vram_frac` < 0.28125; a target, not a gate, since 2026-12-16: see below);
and total memory (VRAM + RAM, `mem_total`) about q8_0 dense or less (≤ 0.60, E2 is 0.53). A full q8_0 copy in RAM beside a
sub-q4 VRAM shadow (A12, `mem_total` ≈ 0.80) fails the third. Report `mem_total` and KL vs E2 for every arm; prefer designs
that remove redundancy (#113 Amendment 1, A20). Because DKV pays more total memory than dense KV, push KL as low as the
design allows: among arms that meet the bar, the lowest KL wins (#116). The Phase -1A harness gates the third clause
on the NVMe tier (`mem_total_nvme`, `phase1a/ablation.py:233`) while this text states VRAM + RAM; which tier rules
is an open developer decision.
**Amended (developer, 2026-12-16, #114, #220):** the VRAM clause is a target, not a gate: q4_0's KV VRAM (0.28125) is the
budget to match or go below, and the objective is the lowest KL vs q8_0 inside that budget. The **steady-state** definition
(decode, prefill-only buffers freed) is the one held to the budget; the prefill peak (max-over-run) and the format
(bit-width) figure are reported as rows. The `mem_total` and KL clauses are unchanged: the agent's stated working default,
to which the developer answered "เอาตามนั้น" ("go with that"); no separate ruling on #114.
**Rule (developer, 2026-12-16, #114 comment 7755908470):** "ตั้งเป็นกฎไว้ซะว่างบ refine ต้องสัมพันธ์กับ context ส่วนเป้าหมาย VRAM
เป็นเรื่องรอง" (translated: "make it a rule that the refine budget is tied to context; the VRAM target is secondary"). The
refine budget is a share of the context's units, not the count that fits q4_0's VRAM; VRAM is reported and minimised
(#222), and does not set the budget. This supersedes the "lowest KL inside that budget" clause above; #220's steady-state
definition stays the one VRAM is reported under, against q4_0's 0.28125 as the target.

DKV is an **engine feature**, not a MIP module. MIP (`xenodeve/mip-research`) is a user of the engine.

## Repo layout

```
README.md                 bilingual summary + the notes carried from mip-research
AGENTS.md                 operating rules for Antigravity + OpenCode subagent workers
docs/master-plan.md       the architecture master plan / RFC (Thai, source of the design)
CONTEXT.md                system context (bilingual)
UBIQUITOUS_LANGUAGE.md    canonical glossary (bilingual)
PRODUCT.md                product brief: who it is for, what success means (bilingual)
docs/OPEN-WORK-LEDGER.md  everything still open, tracked and untracked
docs/ERRATA.md            claims withdrawn, corrected, unconfirmed or superseded
docs/benchmarks.md        every Phase -1A measurement and the state of each arm (dev readings only)
DONE.md                   ship log, newest on top
Obsidian-dynamic-kvcache/ team memory vault; Home.md is the index
docs/agents/              workflow, tracker, label, domain-doc and research rules
docs/adr/                 architecture decision records
docs/reports/             post-mortems, impact register, bug catalog, survey manifest
docs/superpowers/         design specs and implementation plans
scripts/check-docs.sh     the docs gate (local verify + CI `docs` job)
phase1a/                  the Phase -1A trace-replay harness (Python 3.12, uv; plan in docs/superpowers/plans/)
tests/cpu/                its CPU tests (tiny random-weight Qwen3.5; no GPU, no download)
phase4/                   the Phase 4 Colab L4 suite (rev 3 imported verbatim, #180), plans in phase4/plans/
third_party/llama.cpp-dkv/ the DKV engine pin: fork xenodeve/llama.cpp-dkv, pin.json, patch vs upstream (#180)
pyproject.toml, uv.lock   the harness's dependencies
.claude/                  T4 hooks (t4.json marker, settings.json, hooks/)
.githooks/                pre-push guards (enable per clone, below)
```

## Commands

| What | Command |
|---|---|
| Fast verify (same as `.claude/t4.json` `"verify"`) | `sh scripts/check-docs.sh && uv run ruff check phase0 phase1a phase4 tests && uv run pytest -q tests/cpu` |
| Docs only (CI `docs`) | `sh scripts/check-docs.sh` |
| Lint (CI `test`) | `uv run ruff check phase0 phase1a phase4 tests` |
| CPU tests (CI `test`) | `uv run pytest -q tests/cpu` |
| Enable the pre-push guards in this clone | `git config core.hooksPath .githooks` |
| Read an issue | `gh issue view <n> --comments` |

The Phase -1A harness (`phase1a/`, #50) is Python 3.12 managed by `uv` (`pyproject.toml`, `uv.lock`). There is no
build step. A new check goes into `.github/workflows/t4-verify.yml` and `.claude/t4.json` `"verify"` together.

## Session start — read in this order, stop when you have enough

1. `Obsidian-dynamic-kvcache/Home.md` — skim; open only the notes the task touches.
2. `docs/OPEN-WORK-LEDGER.md` — open work. 🔴 rows are MD-only and do not show in `gh issue list`.
3. The GitHub issue you are picking up (`gh issue view <n> --comments`).
4. `DONE.md`, `docs/reports/survey-manifest/` — only when the task needs history or prior scans.

## Research rules

**How DKV is researched, measured and reported, and how this PC's GPUs are shared with MIP:**
`docs/agents/research.md` (adapted from mip-research). Before any GPU use: the shared `engine.lock`, `nvidia-smi`
and `tasklist` (§6). Before any live run: the nine-item test report (§5). Every result carries its build label (§7).
Every Colab session follows `docs/agents/colab.md` (MIP's Colab rules copied verbatim, plus DKV's: race every account, #80).
Delete data that is no longer needed periodically, and at once under 40 GB free (`docs/agents/research.md` §6, #95).
Stop a plan at once when it clearly will not meet its goal, then fix the root cause; never run on to the end (§10, #97).
No unknown variable may move a benchmark (developer, 2026-12-11, #188): a surprising number is diagnosed until every
factor is proven by a one-variable-at-a-time experiment, each run recorded (ledger + issue); never move a margin or bar
to absorb an unexplained effect, and no final run while one is open (`AGENTS.md` §5).

## Routing — `using-t4` is the standing default

**Invoke `using-t4` and route through it before acting, and re-route at every phase boundary.**
A check at task start does not discharge a later trigger:

- after writing code → `simplify`
- before merge → `code-review` + `scrutinize`
- touched auth / secrets / a trust boundary → `security-review`
- done → `verify`
- writing anything the developer reads → `t4-bro`
- a bug, error or failing check → `debug-mantra` before any fix

`karpathy-guidelines` is loaded once per session. A parent skill (`t4-dev-workflow`) does not
discharge its leaves (`tdd`, `verify`, …).

## Delegation — `clink-subagents` is the default

The orchestrator's context window is the scarce resource, so mechanical, self-contained, verifiable
work is delegated to Codex / Gemini through `clink-subagents` by default. Two rules never relax:

1. **Verify everything a subagent returns.** A report is a hypothesis until checked.
2. **Never delegate the final verification**, a security-boundary change, an architecture/seam
   decision, or bilingual issue/PR authoring.

**`clink-masteragent`: not wired** — asked at bootstrap (2026-12-02) and declined by the developer.

**Antigravity + OpenCode subagent workers** (model lock, worktree/branch hygiene, GPU
safety): see `AGENTS.md` at the repo root — the permanent operating rule for the
orchestrator and every worker it spawns.

## Tracker and language

- **PRD → issues → PR.** Never a PR without a referenced issue (the `t4-gate` hook denies it).
- **Issue / PRD / PR bodies are bilingual**: English, then a full Thai mirror of the same depth.
  Identifiers stay English. Titles are English, conventional-commit style.
- **Governance docs** (`CONTEXT.md`, `UBIQUITOUS_LANGUAGE.md`, `PRODUCT.md`) use
  `<!-- lang:en -->` / `<!-- lang:th -->` blocks, full mirror.
- **Chat and reports to the developer are Thai.** Code, commit messages and comments are English.
- Glossary terms in `UBIQUITOUS_LANGUAGE.md` are used exactly; an "alias to avoid" is a defect.
- Conventions: `docs/agents/workflow.md`, `docs/agents/issue-tracker.md`,
  `docs/agents/triage-labels.md`, `docs/agents/domain.md`, `docs/agents/research.md`.

## What is enforced, and where

- **Claude hooks** (`.claude/`): session-start injects `using-t4`; a per-turn reminder; `t4-gate`
  denies `gh pr create` with no issue, dangerous git (`reset --hard`, force-push, `clean -f`,
  `branch -D`), and runs `"verify"` before `gh pr merge`.
- **Pre-push guards** (`.githooks/`): issue reference, tree budget, `T4-Gates:` trailer.
  Opt-in per clone; the same scripts run in CI.
- **CI + ruleset** on `main`: PR-only, no force-push or deletion. The `docs` and `guards` workflow
  exists but **cannot run**: GitHub Actions is blocked by a billing lock on the account (found
  2026-12-02). So the ruleset does **not** require checks (a check that never reports would block
  every merge), and **a merged PR here means "the author ran `verify`", not "CI passed"**.
  Compensations: `pre-push` also runs `scripts/check-docs.sh` (a local deviation from the upstream
  guard); verify once from a clean `git worktree` checkout before merge; `code-review` and
  `scrutinize` on the final diff are mandatory. None of this binds a human merging on the web.
  Restoring required checks: #3 (ledger Track 4).

Every push needs a `T4-Gates:` trailer stating each judgment gate as `ran` / `not-run` / `n-a`.
A `not-run` still needs a checkable reason written where the work is reported.

## Decided at bootstrap (2026-12-02) — so an absence is not mistaken for an omission

- **Tier:** Active.
- **Default branch** renamed `master` → `main` so the guards' `origin/main` base is correct.
- **Companion ecosystems** (superpowers, matt pocock, 9arm): all present on the developer's machine.
- **CI:** docs-only (`docs`, `guards`). No lint/typecheck/test/build jobs — there is no code.
- **Not installed, no source for them yet:** `DESIGN.md` (no UI), Component labels (no code areas),
  CodeQL (no code to scan), npm/pip Dependabot (no manifest), a dev-notification script.
- **Merging** (developer, 2026-12-02): the agent merges a PR itself once the `t4-dev-workflow` is complete;
  `.claude/t4.json` `"autoMerge": true`. A PR touching `.claude/`, `.githooks/`, `.github/workflows/` or `docs/adr/`
  asks too unless `"autoMergeEnforcementPaths": true`, which is set (developer, 2026-12-02, #15: no confirmation
  prompt); `verify` always runs before a merge. `docs/agents/research.md` §11.
- **Package manager:** `uv` with Python 3.12 for the Phase -1A harness (decided when it was scaffolded, #50, as the issue
  and the plan's slice 2 name it). Bun stays the T4 default for any JS.

## Agent skills

### Issue tracker

GitHub Issues on `xenodeve/dynamic-kvcache`, via `gh`. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default triage roles plus the T4 Type / Severity / Lifecycle groups. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `CONTEXT.md` + `UBIQUITOUS_LANGUAGE.md` + `docs/adr/`. See `docs/agents/domain.md`.

### LANTA

Any work on LANTA loads the `lanta` skill first and follows all of it; DKV's additions (write scope, machine label and identity
check, records, and agent-written code only after it passed every test step, as the developer ruled 2026-12-15) are in `AGENTS.md` §6.
Measurement runs go to LANTA and development stays on the PC; when the developer is not there to type the Authenticator
code, work switches to the PC instead of waiting (developer, 2026-12-16, #220; `AGENTS.md` §6 item 5).

## Session end

Report each skill rule that did not hold this session as a `skill-feedback` issue on
`xenodeve/xeno-skills` (search `--state all`, comment on an existing issue rather than opening a
second, always pass `--repo xenodeve/xeno-skills`). Rules: `t4-agent-memory`.
Reaching `/handoff` does not discharge this.
