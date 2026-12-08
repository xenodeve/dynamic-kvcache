# docs/superpowers/plans — index & status

Implementation plans. Status: `LIVING` · `SNAPSHOT` · `ARCHIVED` · `TEMPLATE` · `REALIZED` (the work landed).
Each plan has a tracking issue; record its number here so the index resolves both ways.

| File | Status | Tracking issue | What it planned |
|------|--------|----------------|-----------------|
| [2026-12-03-phase-1a-trace-replay.md](2026-12-03-phase-1a-trace-replay.md) | LIVING | #48 | Phase -1A offline trace replay: OlympiadBench on bf16, seven arms (E1 plus six), the miss and fidelity gates, routing to Phase -1B; closes #45 |
| [2026-12-08-phase4-cross-arch-colab-l4.md](2026-12-08-phase4-cross-arch-colab-l4.md) | LIVING | #168 | Phase 4 cross-architecture adapter generalization (`head_dim` 128/256, GQA 1-8, SWA+Global hybrids, logit softcap) verified locally at 0 CU, then one Colab L4 session for the 4-model matrix (Qwen3-14B, Llama-3.1-8B, Gemma-3-12B, Qwen3-32B), multi-slot, multi-needle/PPL, PCIe roofline & rollback/fork |
