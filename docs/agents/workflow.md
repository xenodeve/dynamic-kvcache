# Agent Workflow

How agents plan and implement in this repo, and which skills to invoke automatically.

## Development workflow

When planning or implementing a feature, follow this order:

1. **`/grill-me`** — stress-test the concept first (interview-style)
2. **`/grill-with-docs`** — challenge the plan against existing ADRs in `docs/adr/` and the RFC
3. **Survey the change sites** — enumerate every place the change touches, before the plan exists
4. **`/to-prd`** — create a PRD from the grilled plan (one PRD per epic), carrying the survey as its change inventory
5. **`/to-issues`** — break the PRD into GitHub issues on `xenodeve/dynamic-kvcache` with triage labels (one issue per deliverable)
6. **`/tdd`** — implement test-first, then make the tests pass

Hard ordering: **PRD → issues → PR**. Never open a PR without a referenced issue.

`/grill-me`, `/grill-with-docs`, `/to-prd` and `/to-issues` are user-invocation-only: the agent
cannot call them. Ask the developer to run the command; do not improvise its output.

## Auto-triggered skills

| Trigger | Skill | Condition |
|---|---|---|
| Bug / error / stack trace | `/debug-mantra` | Start a debug session every time |
| After fixing a bug | `/post-mortem` | Record root cause + fix + validation |
| After writing or changing code | `/simplify` | Before committing — check over-engineering |
| Before merge / ship | `/code-review` + `/scrutinize` | Correctness + outsider perspective |
| Touching a security boundary | `/security-review` | Every time code crosses auth/secret/token |
| After implementation | `/verify` | Confirm the change works |

## Verification mandate

Run `sh scripts/check-docs.sh` before every merge (the `t4-gate` hook runs it before `gh pr merge`).
There is no code yet. When Phase -1 code lands, its test command joins this script's caller list
(`.claude/t4.json` `"verify"`, `.github/workflows/t4-verify.yml`, the ruleset) in the same PR.

A claim about the KV cache's behavior (reuse rate, fetch count, VRAM, recall) needs a measured
record in `docs/reports/`. An RFC figure is not evidence.
