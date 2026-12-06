---
name: dkv-is-a-proposal
description: no engine is built; Phase -1A replay passed on held-out (#121); RFC figures are targets or premises, never results
type: project
---

DKV's architecture is an RFC (v3.0, `docs/master-plan.md`; pruned items in `docs/ERRATA.md`). **No engine or CUDA kernel is built** (2026-12-06).

What is measured, all in `docs/benchmarks.md`:
- Phase -1A, the offline trace replay on `Qwen/Qwen3.5-4B` bf16 under HF, **passed on held-out on 2026-12-06 (#121)**. The design is A16: median KL 1.064× plain `q8_0` and 1.126× E2S; VRAM 0.244 and `mem_total` 0.25, both computed.
- Phase 0 replay I/O (#126, #127) on an SN850X: A16's NVMe p95 is 9.54 ms per token with an 80-Page Hot RAM cache, against an assumed 12.2 ms step.

Not measured: tokens/s, task accuracy with free-running decode (#137), the NVFP4 W4A8 build.

Two RFC figures were in doubt: "21.5 KB/token measured" is corrected to 17.4 KB/token computed from `config.json`, and "np 13 = 73 GB" is restated as a per-slot formula (`docs/ERRATA.md` DKV-07, #41, 2026-12-03).

**Why:** the RFC's Thai prose states several numbers as "วัดได้จริง" (measured). Repeating one as
fact in an issue, ADR or gate launders a premise into a result.
**How to apply:** cite an RFC number as "RFC figure" until a record measures it; quote a measured number
from `docs/benchmarks.md` with its build label (bf16 HF replay, not NVFP4). See [[mip-research]], [[common-convention-first]].
