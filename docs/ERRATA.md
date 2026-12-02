# Errata: claims that were withdrawn, corrected, unconfirmed or superseded

Issues, comments and old reports are the history of this work and are not rewritten. Where a claim there was later
withdrawn, corrected, never confirmed, or replaced by a decision, it is listed here with the current reading and where that
comes from. **Before quoting a number or decision from an issue, check this page.** Every issue listed here carries a banner
at the top of its body that points to its row, and the label `has-errata` (`docs/agents/research.md` §9).

Status words:
- **withdrawn**: shown wrong or retracted; do not use.
- **corrected**: replaced by another number; use the current value.
- **unconfirmed**: a measured number that does not carry the claim made of it (one unpaired run, different exes, a
  development set); quote it only with its caveat.
- **superseded**: a plan, rule or decision replaced by a later one.

| Row | Where | The claim | Status | Current reading | Source |
|---|---|---|---|---|---|
| **DKV-01** | #21, PR #22 (RFC v2.5) | **Foveated Variance Correction (`K_var`)** included as a Phase -1 ablation arm (`q·k̄ + ½ Σ q² σ² + ln P`) | **superseded** | **Pruned from RFC v2.8 Lean Core.** `K_var` carries six unresolved math issues (pre-RoPE vs post-RoPE frame, 2×2 RoPE pair covariance, `1/√d` logit scaling, diagonal cross-channel drop, unbounded clamp, and `Top-p` interaction — formerly tracked in ledger Track 3). Replaced at the root by **Hybrid RoPE-Invariant Bound + Exact Rotation Slack + Channel DC-Centering**. | #27 (RFC v2.8, 2026-12-02) |
| **DKV-02** | #21, PR #22 (RFC v2.5) | **Adaptive Mass-Threshold Selection (`Top-p Pages`)**, **Sub-Page Summary (`P_summary = 32`)**, and **Importance-Weighted `V_mean`** as Phase -1 ablation arms | **superseded** | **Pruned from RFC v2.8 Lean Core.** Variable per-step/per-layer page counts break fixed-shape **captured CUDA Graphs** in `Strata-xeno` (`kv_stream.hpp:10`), and sub-page summary variants add kernel/memory complexity before Phase -1 proves a gap. Replaced by **Fixed 2-Level Budget** (fixed `Top-M` normal + fixed `+M` CPU Burst = `2M` on **Uncertainty-Gated Burst** when `logit_1 - logit_2 < δ`), keeping 100% CUDA Graph compatibility. | #27 (RFC v2.8, 2026-12-02) |
| **DKV-03** | #17, PR #18 (RFC v2.3) | **Signal A (Mid-DeltaNet Proxy Query $\hat{Q}_t^{(\ell)}$)** as primary speculative prefetch and **Signal C** for VRAM speculative prefetch | **superseded** | **Removed from v1 Core (Signal A deferred to optional Phase 1.5; Signal C retained only for Phase 2 Tier 2 NVMe → Tier 1 RAM Async Pre-staging).** Signal A was introduced in v2.3 when every miss triggered blocking PCIe DMA; with **CPU-First on Miss + Hit-Rate-Gated Async Promotion** (v2.4), misses no longer stall the GPU, making proxy-query projection across 2 DeltaNet layers redundant in v1 (revisit only if Phase 1 measures CPU-miss saturation). v1 Speculative Prefetch relies on **Signal B (Token-ID N-gram Pin)** + **Hit-Rate-Gated Async Promotion**. | #27 (RFC v2.8, 2026-12-02) |
| **DKV-04** | #17, PR #18 (RFC v2.3) & #25, PR #26 (RFC v2.7) | Phase -1 Offline Trace Replay dumps **`Q` and `K` tensors only** | **corrected** | **Corrected to `Q, K, V` + reference attention outputs/logits** (or online hook replay in HF `transformers`). Dumping `Q` and `K` alone cannot measure Foveated `V_mean` output error, `ΔPPL`, or **Uncertainty-Gated Burst** (`logit_1 - logit_2 < δ`). | #27 (RFC v2.8, 2026-12-02) |
