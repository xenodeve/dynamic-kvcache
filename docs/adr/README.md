# Architecture Decision Records

Each ADR captures one significant, hard-to-reverse decision: its context, what was chosen, the
alternatives rejected, and the consequences. They document decisions **already in the codebase**
(unless marked *pending*), so a new maintainer — human or agent — can recover the *why* without
re-deriving it. A decision that overturns an earlier one marks the old ADR **Superseded**.

No ADRs yet. The design decisions so far live in `docs/rfc-v2.2.md`; an RFC choice becomes an ADR
when Phase -1 (or later) confirms it and code encodes it.

| # | Title | Area | Status |
|---|-------|------|--------|

## Conventions

- Filename: `NNNN-kebab-title.md`, zero-padded. **Numbers must be unique** across *all* branches.
- Body: title line, a status/context bullet block, then `## Context`, `## Decision`,
  `## Alternatives considered`, `## Consequences`.
- Ground every claim in the code as it is **now**; cite `file:line`.
