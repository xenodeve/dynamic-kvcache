---
name: gpu-shared-with-mip
description: MIP work runs in parallel on the developer's PC; check the GPU is free before any GPU use
type: feedback
---

The developer's PC also runs MIP (`xenodeve/mip-research`) work in parallel (stated 2026-12-02). Before any GPU use —
Phase -1 traces, Strata runs, benchmarks — check the GPU is free:
`nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`. If another process holds it, do not
start; report and wait, or ask the developer.

**Why:** two jobs on one card corrupt both sides' measurements, and DKV's gates are measurement gates.
**How to apply:** state the check and its result in the report of every GPU run. See [[mip-research]].
