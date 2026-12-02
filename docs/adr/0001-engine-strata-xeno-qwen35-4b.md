# ADR 0001 — Develop DKV on Strata-xeno with Qwen3.5-4B NVFP4, single GPU

- **Status:** Accepted (2026-12-02) — impl pending; Phase 0/1 gated on P1-P3 below (ledger Track 3b)
- **Area:** Engine
- **Related:** `docs/rfc-v2.2.md` §1 (engine left open); xenodeve/Strata-xeno#297 (Qwen3.5-4B port); xenodeve/Strata-xeno#298 (NVFP4 on Strata-xeno, 35B)

## Context

RFC v2.2 §1 places DKV in the inference engine, "`llama.cpp` patch หรือ `Strata-xeno`", and sizes everything on
Qwen3.5-4B (8 full-attention + 24 Gated DeltaNet layers, RFC §7 ref 6). The developer wants to measure DKV's effect
on **one GPU**, and develops Strata-xeno already, so every layer of the engine is under our control.

Facts read on 2026-12-02 (no code was run for this ADR):

- Strata-xeno runs Qwen3.5-4B as architecture `qwen35dense` on branch `xeno/mip-sandbox` (#297, stage 3 = `46209ef5`).
  Measured there on an RTX 5060 Ti alone, Q8_0 weights: decode 81.4-81.6 tok/s after a 2K prompt (82.4-82.5 after a
  short one), prompt 2,283.6-2,320.6 tok/s at 2K and 3,388.4-3,405.3 at 8K.
- #297's stage-3 comment lists **"Not wired yet: KV streaming"** for the 4B.
- The KV streaming that does exist is for the QSA layers of the Flash-Next architecture
  (xenodeve/Strata-xeno `include/strata/kernels/kv_stream.hpp:1-6`): authoritative K/V in pinned host memory, VRAM as
  a pool of page slots behind a residency page table, missed blocks copied over PCIe before attention, CLOCK eviction.
  Its page is **4 cells = one indexer block**, not DKV's 64-token **Page**. It is a mechanism of the same shape as
  DKV's **Tier 0** / **Tier 1** split and **Demand Fetch**, not an implementation of them.
- #297's HF gate shows a **long-prompt drift**: at 2,048 positions, KL mean 0.103-0.125 against HF bf16 on stage 3
  (0.239-0.256 on stage 2); short prompts are within quantisation noise. Localisation is in progress. mip-research
  `docs/ERRATA.md` rows XS-37 and XS-38 correct earlier claims in #297, XS-39 marks one unconfirmed, XS-40 one superseded.
- #297 is Q8_0. No NVFP4 build of Qwen3.5-4B exists on Strata-xeno; NVFP4 work there targets the 35B (#298).

## Decision

1. **Engine:** Strata-xeno. DKV's tiering reuses the `kv_stream` design (host copy, residency map, demand copy),
   adapted to dense full-attention layers and 64-token **Pages**.
2. **Model:** Qwen3.5-4B, NVFP4 weights, on a single GPU.
3. **Phase -1 stays engine-free:** offline Q/K trace replay in Hugging Face `transformers`, as RFC §6 states.
4. **Preconditions before Phase 0 or Phase 1 runs on Strata:**
   - **P1 — dense parity at length.** The `qwen35dense` **Full Dense KV** path matches HF within quantisation noise
     at the lengths DKV's gates use (> 8K tokens), because every Phase 0 gate is relative to **Full Dense KV**.
   - **P2 — NVFP4 4B build.** Qwen3.5-4B runs on Strata-xeno with NVFP4 weights, with its own parity record.
   - **P3 — KV streaming for `qwen35dense`.** Host-copy K/V with demand copy works on the 4B's full-attention layers.

## Alternatives considered

- **llama.cpp patch.** Runs Qwen3.5-4B today, and mip-research's PC layer serves with `llama-server -kvu`
  (`README.md:17`), so MIP could use results directly. Rejected: the tiering would be written into a large general KV
  cache we do not control, while Strata already has a host-copy / page-slot / demand-copy design to adapt.
- **vLLM.** Paged KV is native. Not chosen: the developer chose Strata-xeno because we control the whole engine.
  (Agent's note, not the developer's stated reason: vLLM is Linux-first while development is on Windows.)

## Consequences

- **Positive:** the tiering design starts from an existing mechanism in an engine we own; every phase is planned
  for one GPU.
- **Negative / limits:** DKV's Phase 0/1 is blocked until P1-P3 hold. Results on Strata are not a `llama-server`
  result for MIP (the README's parity/build-label requirement still applies). RFC §3's figures are stated for
  `q8_0` / FP16 KV and must be re-derived for the KV format actually used with NVFP4 weights.
- **Open (not decided here):** which weights the Phase -1 Q/K traces come from (HF bf16 vs the NVFP4 checkpoint).
- **Reopen if:** P1 cannot be met on Strata, or the long-prompt drift turns out to come from the attention path
  DKV would replace.
