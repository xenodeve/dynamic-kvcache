# ADR 0001 — Develop DKV on Strata-xeno with Qwen3.5-4B NVFP4, single GPU

- **Status:** **Superseded for the primary engine/build** by [ADR 0003](0003-primary-prototype-engine-llamacpp.md) (2026-12-08); Strata-xeno remains the secondary verification target. Originally accepted (2026-12-02) — impl pending; Phase 0/1 gated on P1-P3 below (ledger Track 3b). **2026-12-03:** P1-P3 hold at the pin `dkv/p23-integration` `7a6400b01` (#347 c7361464639): P1 as HF fp32 parity on positions 8,192-16,383, both prompt paths, closed by its registered successor P1′ under a pooled rule after the first run failed by one row (Strata-xeno#297 c7364140238, rule c7363204562); P3 dense-4B gate re-run at the pin: met on a Colab L4, streamed equal to resident on both prompt paths (Strata-xeno#346 c7365153758)
- **Area:** Engine
- **Related:** `docs/master-plan.md` §1 (engine left open); xenodeve/Strata-xeno#297 (Qwen3.5-4B port); xenodeve/Strata-xeno#298 (NVFP4 on Strata-xeno, 35B)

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
- MIP's PC layer runs the AxionML NVFP4 4B on llama.cpp `1deefcca3` built for sm_89 only, so NVFP4 multiplies with
  q8_1 activations (W4A8) on both cards; a build with sm_120 runs W4A4 on the 5060 Ti (mip-research `AGENTS.md:438-444`,
  `C:/Users/xenod/mip-work/build-w4a8.cmd:2-3`).

## Decision

1. **Engine:** Strata-xeno. DKV's tiering reuses the `kv_stream` design (host copy, residency map, demand copy),
   adapted to dense full-attention layers and 64-token **Pages**. Since RFC v2.4 (developer, 2026-12-02) it also
   applies the patterns of Strata-xeno's `ExpertCache` (`include/strata/core/expert_cache.hpp`): the residency table
   (`slot_of` → slot or `kNotResident`, l.38/141), per-layer slot admission (`R4.2g`, l.154), async `fill_slot` and
   `verify_slot` (l.182/187), CPU execution on a miss, and an empirical policy sweep. `src/kernels/cpu/` has no
   attention kernel today (expert and IQ kernels only), so **CPU Partial Attention** is new code.
2. **Model:** Qwen3.5-4B, NVFP4 weights, on a single GPU. NVFP4 is the primary build, run as **W4A8** like MIP's PC
   layer: NVFP4 weights multiplied with q8_1 activations, with llama.cpp `1deefcca3` built for sm_89 only as the parity
   oracle on the same GGUF (developer, 2026-12-02; W4A4 FP4 on the RTX 5060 Ti was not chosen). It follows that a Q8_0
   run is a debugging aid, not a DKV result.
3. **Phase -1 stays engine-free:** offline Q/K trace replay in Hugging Face `transformers`, as RFC §6 states.
4. **Preconditions before Phase 0 or Phase 1 runs on Strata:**
   - **P1 — dense parity at length.** The `qwen35dense` **Full Dense KV** path matches HF within quantisation noise
     at the lengths DKV's gates use (> 8K tokens), because every Phase 0 gate is relative to **Full Dense KV**.
   - **P2 — NVFP4 W4A8 4B build** (xenodeve/Strata-xeno#347). Qwen3.5-4B runs on Strata-xeno with NVFP4 weights and
     q8_1 activations, at parity with the llama.cpp sm_89 oracle.
   - **P3 — KV streaming for `qwen35dense`** (xenodeve/Strata-xeno#346). Host-copy K/V with demand copy works on the
     4B's full-attention layers.

## Alternatives considered

- **llama.cpp patch.** Runs Qwen3.5-4B today, and mip-research's PC layer serves with `llama-server -kvu`
  (`README.md:17`), so MIP could use results directly. Rejected: the tiering would be written into a large general KV
  cache we do not control, while Strata already has a host-copy / page-slot / demand-copy design to adapt.
- **vLLM.** Paged KV is native. Not chosen: the developer chose Strata-xeno because we control the whole engine.
  (Agent's note, not the developer's stated reason: vLLM is Linux-first while development is on Windows.)

## Consequences

- **Positive:** the tiering design starts from an existing mechanism in an engine we own; every phase is planned
  for one GPU.
- **Negative / limits:** DKV's Phase 0/1 is blocked until P1-P3 hold (they hold at the pin since 2026-12-03; see Status). Results on Strata are not a `llama-server`
  result for MIP (the README's parity/build-label requirement still applies). RFC §3's figures are stated for
  `q8_0` / FP16 KV and must be re-derived for the KV format actually used with NVFP4 weights.
- **Open when written (not decided here):** which weights the Phase -1 Q/K traces come from (HF bf16 vs the NVFP4
  checkpoint). Since decided in ADR 0002 (2026-12-03): HF bf16 for Phase -1A.
- **Reopen if:** P1 cannot be met on Strata, or the long-prompt drift turns out to come from the attention path
  DKV would replace.
