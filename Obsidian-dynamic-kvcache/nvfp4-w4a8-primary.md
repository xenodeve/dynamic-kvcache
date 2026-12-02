---
name: nvfp4-w4a8-primary
description: DKV's primary build is Qwen3.5-4B NVFP4 as W4A8 (q8_1 activations), like MIP's PC layer; Q8_0 runs are debugging aids
type: project
---

The decision itself is ADR 0001, Decision 2 (developer, 2026-12-02). This note keeps only what an agent acts on.

**Why:** the option the developer chose was described as matching MIP's numerics, so DKV results can be read beside
MIP's PC-layer results (as their own environment, never pooled), with a ready oracle, and running the same on both cards.
**How to apply:** a DKV result that decides something is measured on the NVFP4 W4A8 build and carries its build label
(`docs/agents/research.md` §7 once merged); a Q8_0 run is a debugging aid. ADR 0001; Strata-xeno#347.
See [[dkv-is-a-proposal]], [[gpu-shared-with-mip]].
