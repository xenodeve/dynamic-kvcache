# Architecture Decision Records

Each ADR captures one significant, hard-to-reverse decision: its context, what was chosen, the
alternatives rejected, and the consequences. They document decisions **already in the codebase**
(unless marked *pending*), so a new maintainer — human or agent — can recover the *why* without
re-deriving it. A decision that overturns an earlier one marks the old ADR **Superseded**.

The design decisions so far live in `docs/master-plan.md`; an RFC choice becomes an ADR when Phase -1 (or later)
confirms it and code encodes it, or when the developer decides it ahead of code (marked *impl pending*).

| # | Title | Area | Status |
|---|-------|------|--------|
| [0001](0001-engine-strata-xeno-qwen35-4b.md) | Develop DKV on Strata-xeno with Qwen3.5-4B NVFP4, single GPU | Engine | Superseded for the primary engine/build by [0003](0003-primary-prototype-engine-llamacpp.md) (2026-12-08); still the secondary verification target (P1-P3 hold at the pin since 2026-12-03; P1 on positions 8,192-16,383; P3 dense-4B re-run at the pin pending) |
| [0002](0002-phase-1a-bf16-traces-and-evidence-order.md) | Phase -1A runs on HF bf16 traces; other Phase -1 items wait for a measured gap | Research plan | Accepted — **impl pending** (Phase -1A PRD) |
| [0003](0003-primary-prototype-engine-llamacpp.md) | Primary prototype engine moves to llama.cpp; dkv_core stays engine-agnostic | Engine | Accepted (2026-12-08) — Phase 0/1 measured; integration in working trees |
| [0004](0004-quality-first-latency-and-dispatch.md) | Quality first: dispatch by measured crossover; adaptive Top-K rejected; only numerics-neutral latency work | Engine — SFA16 activation policy | Accepted (2026-12-09) — dispatch + VRAM refine store **implemented**, default-off (`c1870cd`); adaptive Top-K rejected; **Amendment 1 (2026-12-10): dispatch crossover unconfirmed, no default threshold** |

## Conventions

- Filename: `NNNN-kebab-title.md`, zero-padded. **Numbers must be unique** across *all* branches.
- Body: title line, a status/context bullet block, then `## Context`, `## Decision`,
  `## Alternatives considered`, `## Consequences`.
- Ground every claim in the code as it is **now**; cite `file:line`.
