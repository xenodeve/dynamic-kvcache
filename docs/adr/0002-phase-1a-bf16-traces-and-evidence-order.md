# ADR 0002 — Phase -1A runs on HF bf16 traces; other Phase -1 items wait for a measured gap

- **Status:** Accepted (2026-12-03) — **impl pending** (no trace exists yet; the Phase -1A PRD is `docs/superpowers/plans/2026-12-03-phase-1a-trace-replay.md`, #48)
- **Area:** Research plan (Phase -1)
- **Who decided:** the maintainer agent with its advisor model, under the developer's standing delegation of
  decisions, which reached it through the maintainer session. The external agent on #41 relayed a developer approval
  of the two points
  ([#41 comment 7358836896](https://github.com/xenodeve/dynamic-kvcache/issues/41#issuecomment-7358836896), "Relay of
  Developer Go-Ahead for Steps 0–3"), which also kept the NVFP4 confirmation slice as a planned step and the deferral as
  ERRATA rows; this ADR departs from both (Decision 1, Alternatives). Both reached the maintainer by relay; neither is
  the developer's own words on the tracker.
- **Related:** ADR 0001 (its open item, `0001-engine-strata-xeno-qwen35-4b.md:68`, is resolved here); #41 (Turns 1-5);
  `docs/OPEN-WORK-LEDGER.md` Tracks 3 and 3b; `docs/agents/research.md` §2, §7

- **Amended 2026-12-03 (#48):** the Phase -1A list in Decision 2 is superseded by the plan doc
  `docs/superpowers/plans/2026-12-03-phase-1a-trace-replay.md`, converged on #41 (Turns 6-9). The decision itself stands. The
  plan adds the Foveated Summary in the sparse arms, the `P` diagnostics, the bound-tightness log, a 512-step window, a
  64-token sink and the OlympiadBench pool; the list lives there only.
- **Amended 2026-12-03 (#48, after #57):** the engine-state sentences in Decision 1 and in the alternatives now point
  at the pinned build `7a6400b01`, which carries P2 and P3 (ledger Track 3b).

## Context

- ADR 0001 left open "which weights the Phase -1 Q/K traces come from (HF bf16 vs the NVFP4 checkpoint)"
  (`0001-engine-strata-xeno-qwen35-4b.md:68`) and put Phase -1 in Hugging Face `transformers` (`:44`, Decision 3).
  Its engine is Strata-xeno (`:34`, Decision 1). Its primary build is NVFP4 weights with q8_1 activations (W4A8), with
  llama.cpp `1deefcca3` built for sm_89 as the parity oracle (`:40`, Decision 2). Every Phase 0 and Phase 1 run is on
  Strata after P1-P3 (`:45`, Decision 4).
- The NVFP4 checkpoint is `AxionML/Qwen3.5-4B-NVFP4`. Its `hf_quant_config.json` names ModelOpt `NVFP4` with
  `kv_cache_quant_algo: null`, and excludes `lm_head`, the `linear_attn.conv1d` layers, the vision tower and the MTP
  layer. Its README says NVFP4 is applied "to the weights and activations of linear operators within transformer
  blocks", gives the format as "NVFP4 (MLP-only, MSE calibration)", says "The KV-cache is not quantized", and shows
  deployment with SGLang `--quantization modelopt_fp4`. **Not reconciled:** "MLP-only" against an exclude list that
  does not exclude the attention projections. **Not checked:** whether `transformers` loads this checkpoint, and
  whether `transformers` has any q8_1-activation path (none is known to the maintainer).
- `docs/agents/research.md` §7 (`:129`) names "4B bf16 · HF transformers · 5060 Ti (Phase -1 traces)" as a build label. The vault
  note `Obsidian-dynamic-kvcache/nvfp4-w4a8-primary.md` says "a DKV result that decides something is measured on the NVFP4 W4A8 build".

## Decision

1. **Phase -1A traces come from `Qwen/Qwen3.5-4B` in bf16 under HF `transformers`**, labelled
   `4B bf16 · HF transformers · <card>`. Sparse and dense are compared on the same weights, so the test reads the
   premise (how attention mass falls across pages) without a quantisation change in between.
   - **What a pass licenses:** writing the Phase 0 PRD and the DKV design on the measured premise, with transfer to the
     W4A8 build named as a risk. Phase 0 itself runs on the W4A8 build (ADR 0001 Decision 4), so the transfer is
     tested there by construction.
   - **What a fail licenses:** stopping the design as specified. A premise that fails on the cleaner bf16 oracle is not
     expected to pass on a quantised build.
   - **An earlier check on W4A8 is optional, not a condition:** a Phase -1A slice on Strata's NVFP4 W4A8 build, on the
     pinned engine build (`dkv/p23-integration` `7a6400b01`, Strata-xeno#347 c7361464639) and if
     Strata can dump Q/K/V (unchecked). It has its own ledger row (Track 3b). This departs from
     #41 Turn 3 §7 step 2, which planned the slice: it depends on engine work nobody has checked, and Phase 0 tests
     the transfer anyway.
2. **The order of evidence.** Phase -1A contains only this list (agreed on #41, Turn 3 Amendment C, with the Turn 5
   additions); every other item in RFC §6 Phase -1 is a **Phase -1B** arm that runs only where Phase -1A measures the
   gap it targets (`research.md` §2):
   - the Oracle Top-M control, and Axis 1 alone at the full `M` (no Axis 2, no 75/25 split), each measured as Mass
     Recall (per-head min and p10) and Temporal Page Reuse, as curves over `M`;
   - a buffer of `B = M` holding the previous step's selection, no promotion policy (the promotion policy is a
     Phase -1B arm); miss and reuse are then one quantity, gated once, at an `M` the PRD sources;
   - the miss gate as a formula with every input named and labelled "assumed" until Phase 1 measures it
     (`misses/step/layer ≤ BW · T_budget / (np · L_full · page_bytes)`), evaluated at one target configuration the
     PRD fixes; Phase -1A itself reports misses per sequence as a curve over `M`;
   - fidelity as logit KL against dense bf16, gated against dense Q4-class KV in the same run, with dense `q8_0`-KV
     reported as the target line, as mean and p99 per question;
   - the sparsity guard `W_recent + M·P ≤ 0.20·L` (source: the 80-95% KV-VRAM reduction target, `README.md:3`,
     `PRODUCT.md`) and the share of steps that exercise it;
   - the question split fixed before reading; **KV-ECC** S1 (`ρ_coarse`) and S2 logged as signals; `P` = 64 (the RFC default, still
     unsourced: #45); extraction after QK-Norm and before RoPE, with the 64 rotary / 192 unrotated split
     (`partial_rotary_factor` 0.25 in `Qwen/Qwen3.5-4B` `config.json`);
   - the ids of missed Oracle pages persisted per step and layer;
   - the KV precision of DKV's arm (sparse bf16 against sparse `q8_0`) and `W_recent`, decided in the PRD.

   Proposals made on #41 after convergence (a per-page bound-tightness log, selection at `P` ∈ {16, 32} from the same
   dump) are PRD input, not part of this list. Items outside RFC §6 Phase -1 that the deferral list on #41 named (the
   softcap and YaRN adapters) wait for a model in hand that needs them (`research.md` §2). This orders the work; it
   removes nothing. The RFC keeps its text, and no ERRATA row is written (see Alternatives).
   The PRD, not this ADR, turns RFC §6 into the -1A and -1B experiments.

## Alternatives considered

- **Trace the NVFP4 checkpoint in HF.** Rejected: its recipe (NVFP4 weights and activations, unquantised KV) is
  neither the primary W4A8 build nor bf16, so it would be a third build, and no `transformers` path is documented.
- **Trace on Strata's NVFP4 W4A8 build now.** Not possible: no Q/K/V dump from Strata exists. (When this ADR was
  written, P2 and P3 were also unmerged; since 2026-12-03 they are carried in the pinned build `7a6400b01`, ledger
  Track 3b.)
- **Record the deferral as ERRATA rows, as DKV-01..03 did** (the form #41 Turn 3 §7 named). Rejected: DKV-01..03 pruned
  the RFC text in the same change. A `superseded` row beside RFC text that still specifies the mechanism would make the
  two documents disagree. If Phase -1B shows a mechanism has no reach, its text is pruned and its row written then.

## Consequences

- **Positive:** Phase -1A can start without the engine, on the cleanest oracle, and its result carries its own label.
- **Negative / limits:** a Phase -1A pass is a premise result for bf16 only; W4A8 transfer stays a named risk until
  Phase 0 (or the optional slice) measures it.
- **Reopen if:**
  - a `transformers` path is found that reproduces the W4A8 numerics, so a second arm in the same harness can test the
    transfer early; or
  - the optional W4A8 slice, once it runs, shows page selection departing from bf16 by more than a bound the PRD fixes
    before data; or
  - Phase -1A cannot be read without a Phase -1B mechanism.
