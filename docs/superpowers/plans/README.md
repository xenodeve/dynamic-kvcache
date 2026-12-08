# docs/superpowers/plans — index & status

Implementation plans. Status: `LIVING` · `SNAPSHOT` · `ARCHIVED` · `TEMPLATE` · `REALIZED` (the work landed).
Each plan has a tracking issue; record its number here so the index resolves both ways.

| File | Status | Tracking issue | What it planned |
|------|--------|----------------|-----------------|
| [2026-12-03-phase-1a-trace-replay.md](2026-12-03-phase-1a-trace-replay.md) | LIVING | #48 | Phase -1A offline trace replay: OlympiadBench on bf16, seven arms (E1 plus six), the miss and fidelity gates, routing to Phase -1B; closes #45 |
| [2026-12-08-phase4-cross-arch-colab-l4.md](2026-12-08-phase4-cross-arch-colab-l4.md) | LIVING | #168 | Phase 4 cross-architecture adapter generalization (`head_dim` 128/256, GQA 1-8, SWA+Global hybrids, logit softcap) verified locally at 0 CU, then one Colab L4 session for the 3-model matrix (Qwen3-14B, Llama-3.1-8B, Gemma-3-12B; Qwen3-32B deferred to Phase 4b), multi-slot, multi-needle/PPL, 32-40 layer PCIe roofline & rollback/fork; Stage D then finds the 1M breaking-point curve across three 1M regimes — native 1M full-attention `Qwen2.5-7B-Instruct-1M`, native 1M sparse-attention + MoE `Qwen4-35B-A3B`, and YaRN 262K-1M `Qwen3.5-4B` hybrid (after the `K2b` above-262K global-fallback prerequisite and a `qwen4_moe` engine check); Stage A adds **A8** KV-ECC runtime hooks (`S1` / `S2` / `Guard-Halo` / burst `sel=128..512`) with zero format change and zero extra VRAM (one binary, all arms, bit-identical when the flags are unset), and Stage D runs a **5-arm KV-ECC ablation ladder** (`Base`, `+S1`, `+S2`, `+Guard`, `+Full ECC`) per 1M model across 16K..1M (`#133`), gated at **G11** |
