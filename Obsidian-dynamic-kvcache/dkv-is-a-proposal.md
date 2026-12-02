---
name: dkv-is-a-proposal
description: nothing is built or measured; RFC figures are targets or premises, never results
type: project
---

As of 2026-12-02 DKV is an RFC only (v2.9 — Lean Production Core + KV-ECC & Auto I-Frame Sweep since 2026-12-02, `docs/master-plan.md`; pruned items in `docs/ERRATA.md`). No code, no trace, no benchmark.
Two RFC figures were in doubt: "21.5 KB/token measured" is corrected to 17.4 KB/token computed from `config.json`, and "np 13 = 73 GB" is restated as a per-slot formula (`docs/ERRATA.md` DKV-07, #41, 2026-12-03).

**Why:** the RFC's Thai prose states several numbers as "วัดได้จริง" (measured). Repeating one as
fact in an issue, ADR or gate launders a premise into a result.
**How to apply:** cite an RFC number as "RFC figure" until a record in `docs/reports/` measures it;
check `docs/OPEN-WORK-LEDGER.md` Track 2 before using any of them. See [[mip-research]].
