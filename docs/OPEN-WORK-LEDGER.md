# Open Work Ledger — consolidated single source (2026-12-03)

> **Why this file exists:** open work lives in GitHub issues, the RFC and the README. Agents read
> issues but miss MD-only items. This ledger consolidates **everything still open** — GitHub-tracked
> **and** MD-only — into one place. **Read it at session start (linked from `CLAUDE.md`).** When you
> finish an item, update its row here AND its GitHub issue; when you discover new work, add a row
> here and (for anything non-trivial) file an issue so it doesn't vanish into MD again.

**Legend:** ✅ done, pending merge · 🟢 buildable now · 🟡 gated (needs merge / resource /
decision) · 🔴 **UNTRACKED** (MD-only, no GitHub issue — highest miss-risk)

---

## Track 1 — Requirements carried from mip-research

| Item | Status | Gate | Next action |
|---|---|---|---|
| KV rollback to an earlier position (MIP steps back before a guessed name and forks) — design specified in RFC v2.7/v2.9 as **Epoch-Stamped Rollback** + Hybrid **Recurrent-State Checkpoint** (`S_t` snapshot for DeltaNet/Mamba; No-op on Pure Transformer), awaiting implementation & Phase 0 exactness gate | 🟡 | Phase 0 impl & parity test | `README.md:12`; RFC v2.7/v2.9 §2, §6 Phase 0 → implement and verify `O(1)` rollback + Hybrid `S_t` checkpoint parity (rollback & Patrol Scrubbing) |
| Parity gate against Full Dense KV, or a separate build label for results on DKV (DKV is lossy) | 🟢 | — | #43 |
| Gates by paired sign test (lead ≥ 2, one-sided p < 0.05) with a stop rule, not `right->wrong = 0` alone | 🟢 | — | #44; `README.md:14`; RFC §6 Phase 0 gate (line 173 since v2.5) still says `right→wrong = 0` "or a non-regression threshold", with no test named |
| A source for every active constant (P = 64, 75/25 split, ≤ 8 pages, ≥ 85% reuse, ΔPPL 0.05; from RFC v2.3: `~40-90 MB/batch step`, ~200-300 ms/step fallback cost; from RFC v2.4: PCIe ~24-26 GB/s vs DDR5 ~60-90 GB/s, `Q` and `(O, m, l)` ~4-8 KB, 2.5-3.5×, 0.1-0.5 ms wake latency, the `k` and `-np` grids; note: v2.3 proxy-query ≥ 85-90% and v2.5 `ε`/`K_var`/`P_summary=32` figures were superseded in v2.8 — see `docs/ERRATA.md` `DKV-01`..`DKV-03`), fixed before data; also the RFC §3 Tier 0 totals left to recompute after `DKV-07` | ✅ | — | #45, closed by the Phase -1A plan's constants table (`docs/superpowers/plans/2026-12-03-phase-1a-trace-replay.md` §H) |

## Track 2 — Premises to check before they are repeated

| Item | Status | Gate | Next action |
|---|---|---|---|
| "np 13 = 73 GB" assumes a window per slot; the mip-research PC layer runs `-kvu` (one shared KV pool) | ✅ | — | Restated in RFC §3 (#41 Step 0): 13 × 4.56 GB = 59.3 GB with a window per slot; under `-kvu`, total cached tokens × 17.4 KB. `docs/ERRATA.md` DKV-07 |
| "21.5 KB/token measured" has no record | ✅ | — | Closed by derivation (#41 Step 0): 8 full-attention layers × 2 × 4 KV heads × `head_dim` 256 = 16,384 values/token → 17.4 KB/token at `q8_0`, 32.8 KB at FP16 (`Qwen/Qwen3.5-4B` `config.json`). `docs/ERRATA.md` DKV-07. Still open: RFC §3 Tier 0 totals (needs the Key Summary size), carried by the Track 1 constants row |
| Prior art (Quest, ShadowKV, InfiniGen, ArkVale; plus v2.7–v2.9 candidates: StreamingLLM, Sun et al. Massive Activations, PyramidKV, DuoAttention, Ada-KV, RazorAttention, EliteKV, TidalDecode, R-KV, Vegas, SSV) to be read before detailed citation | 🟢 | — | #46; `README.md:9`, RFC v2.9 §7 → read primary papers; record findings in `docs/research/` |

## Track 3 — Phase -1 (offline Q/K/V trace replay)

| Item | Status | Gate | Next action |
|---|---|---|---|
| RFC v2.4: promotion policy (LFU-decay / windowed hit rate / LRU) and `θ_promote` sweep on the Phase -1 traces. **No cutoff is fixed in advance.** | 🟡 | Phase -1 traces exist | RFC v2.8 §6 → part of the Phase -1 PRD |
| RFC v2.8 **Strict Partition Invariant**: specified in `docs/master-plan.md` §2 Layer 3 (every Page in exactly one set `{GPU-exact, CPU-exact, DMA-exact, Coarse}`, atomic residency snapshot on `Q` issue, Foveated Summary masked for GPU-exact, DMA-exact, and CPU-exact). Needs unit/kernel enforcement in Phase 1. | 🟡 | Phase 1 kernel design & parity test | RFC v2.8 §2 Layer 3 → enforce in Phase 1 kernel & test |
| RFC v2.4: CPU-vs-PCIe crossover microbenchmark `T_cpu_partial(k, np)` vs `T_pcie_dma(k, np)`, `k ∈ {1, 2, 4, 8, 16, 32}`, `-np ∈ {1, 4, 8, 13}`, before any heuristic is locked. **No cutoff is fixed in advance.** | 🔴 | a CPU attention kernel (none in Strata-xeno's `src/kernels/cpu/` today) | RFC v2.8 §6 Phase 1 → file an issue when Phase 1 is planned |
| RFC v2.8: **Fixed `+M` CPU Burst** p95/p99 tail latency in Phase 1 under **Captured CUDA Graph** (replaces dynamic `Top-p`/`M_max` superseded in `docs/ERRATA.md` `DKV-02`; `K_var` and its 6 open math questions closed as superseded in `DKV-01`; `Signal A` deferred to optional Phase 1.5 in `DKV-03`). Also open here (#41): the scheduling of a **KV-ECC** S2 fix, which is seen after `lm_head` and needs downstream recompute — arms re-forward / last block / next step, unranked (`DKV-08`). That recompute needs the Gated DeltaNet state from before the step, about 50.3 MB (48 MiB) fp32 per slot on Qwen3.5-4B (derived: 24 layers × 32 heads × 128² × 4 B), which the **Recurrent-State Checkpoint** does not cover per step (a per-step copy or a double buffer, unspecified; #41 Turn 10 F2). A per-layer S1 with an in-layer burst (a "layer-local finisher") is one candidate here, not on `main`. | 🔴 | a CPU attention kernel (as the crossover row) | RFC v2.8 §6 Phase 1 → with the crossover microbenchmark issue |
| Phase -1A trace replay (HF `transformers` bf16, OlympiadBench reasoning traces; plan `docs/superpowers/plans/2026-12-03-phase-1a-trace-replay.md`, converged on #41 without `/grill-me` at the developer's instruction) | 🟡 | #45 closed by the plan PR; slices are sub-issues of #48 | #48 |
| RFC v2.6–v2.8: **Session Map Snapshot** schema, `N`-token cold-start measurement window & pre-warm sizing in Phase 2, **Tier 2 NVMe → Tier 1 RAM Async Pre-staging & Split Cold-Miss Policy** (`k_prestage` and needle-spike threshold), plus opt-in **Attention Hot-Page Map** export interface. **No `N`, `k_prestage`, spike threshold, or pre-warm size is fixed before Phase 2 data.** | 🔴 | before Phase 2 design | RFC v2.8 §2, §6 Phase 2 → file an issue when Phase 2 is planned |
| RFC v2.7–v2.9: Phase -1 / Phase 0 / Phase 1 empirical sweeps for Lean Core + KV-ECC, Auto I-Frame, Precision Refinements & Training-Free Dense-Model Hardening — (1) **Unified Page-Size (`P ∈ {16, 32, 64}` at equal active VRAM tokens)**, **Per-Channel / Group-Wise INT8 Scale**, & **Hybrid RoPE-Invariant Bound + Exact Rotation Slack** crossover & false-positive rate vs Post-RoPE `K_min/K_max`; (2) **Floor-Clamped Value-Norm-Aware Scoring** (`+ γ ln max(v_max/v̄, v_floor)`) & **Mid-Context Massive-Key Sink Pinning** (`κ`, verifying zero Softmax denominator collapse); (3) **Pyramid Per-Layer Budget + Dense-Layer Floor / Layer-0 Exemption** (from Per-Layer Mass Recall) & **Retrieval-Head Calibration** / **Per-KV-Head Page** ablation vs Zero-Setup Uniform Default (Per-Head min/p10 Mass Recall) and **15-Second Auto-Profile** (`<model>.dkv-profile.json`); (4) **Norm-Preserving / Calibrated `K_mean`** (`ln(P) + c_ℓ`, `+ ln P` outside softcap) ablation for `Z_coarse` / `KV-ECC S1 (ρ_coarse)` sensitivity; (5) **KV-ECC** dual-syndrome sweep (`τ_coarse` for S1 `ρ_coarse`; S2 `Δ_logit` vs scale-invariant `p_1` / `p_1 - p_2`, 1–2 hop cap), **Boundary Halo** (`h_halo`), and **Protected System Prompt Pin + Decaying Multi-Turn Goal Pin** (turn window & decay on anaphoric follow-ups); (6) **Auto I-Frame Dynamic Superblock (`K_sb, V_sb, b_sb`)** (`S_dense` trigger, `N_sb` superblock count, `τ_drift` Query-Drift Guard, I-Frame lag 4/8/16 steps, Full vs `LOD 3` Mipmap, Multi-Slot round-robin DDR5 contention); (7) **KV-ECC Patrol Scrubbing** — Turn-Boundary Clean KV Refresh & **Periodic Intra-Turn Scrubbing** (`W_scrub` in 8K–32K+ `<think>`) multi-turn/intra-turn drift, overhead, and Hybrid **Recurrent-State Checkpoint** `S_t` parity in Phase 0; (8) **Adapter Hook Parity** (Post-QK-Norm / Pre-RoPE extraction, Logit Softcap outside `tanh`, YaRN `mscale` in GPU & CPU Partial Attention); (9) **MTP (`n_q > 1`) Overlap-Aware Union** `M_union` & acceptance rate; (10) **Token-ID Direct Async N-gram Index** prefill throughput check. **No threshold or parameter (`P`, `γ`, `v_floor`, `κ`, `c_ℓ`, `W_scrub`, Multi-Turn decay, Pyramid/Dense-Layer ratios, `τ_coarse`, `δ`, `τ_p1`, `S_dense`, `N_sb`, `τ_drift`, `h_halo`, `LOD 3`) is fixed before measurement.** **Order (ADR 0002, Decision 2):** Phase -1A runs only the list in that ADR; every Phase -1 item above that is not on the list is a Phase -1B arm that runs only where Phase -1A measures its gap. | 🟡 | Phase -1 traces / Phase 0–1 | RFC v2.9 §2, §4, §6 → part of Phase -1 PRD & Phase 0–1 calibration |
| RFC v2.9 **I-Frame Overlap Invariant**: resolved in spec (`docs/master-plan.md` §2 item 4) via untouched-superblock disjoint partition (untouched superblocks use Dynamic `(K_sb, V_sb, b_sb)`; any superblock containing a Foreground page uses `Foreground Exact + per-page Foveated` for its remaining cold pages) and live-`Q_t` scoring (`b_sb` exact calibration). Needs kernel enforcement & parity test in Phase 1. | 🟡 | Phase 1 kernel design & parity test | RFC v2.9 §2 → enforce in Phase 1 kernel & test |
| Phase -1B logs (#41): per-group `Score_group/√d` bounds against the true missed mass (the upper-bound detector #41 Turn 3 withdrew from the spec), the S2 scheduling arms, the true Dynamic Superblock KL and value error against `‖Δq̃‖` and `x`, Axis 2 and the 75/25 split. **No threshold is fixed before measurement.** | 🔴 | Phase -1A shows the gap each one targets (ADR 0002) | file an issue when the Phase -1B plan is written |
| Idea (#41 addendum): **Unified KV Page Map** — a page-link graph from rare n-grams and co-activation, clustered superblocks, a positional KV-BVH. Not in Step 0 or Phase -1A. | 🔴 | a reach share computed offline from Phase -1A's persisted missed-Oracle page ids (`research.md` §1, §2) | file an issue if Phase -1A's log shows reach |
| Idea (#41 Turn 10): **finer granularity** (per-KV-head pages, token slots). Not in Phase -1A or v1. | 🔴 | the Oracle gap between All-KV-Head Layer Pages and per-KV-head pages / `P` = 1 at 8,192 slots per layer (Phase -1A plan §F); DDR5 small-gather throughput unmeasured (Phase 1) | file an issue if the gap is material |
| Idea (#41 Turn 10): **progressive base layer** (low-rank or 2-3 bit K for every token, exact Top-K over it). Not in Phase -1A or v1. | 🔴 | the gap between E6 and **Full Dense KV** at `q8_0` (E2) in Phase -1A; a per-step scan of about 268 MB per slot in VRAM at 262K ("LR32 INT8", derived), about 3.5 GB per step at `-np` 13, to fit the step budget; overlap with ShadowKV unread (#46) | file an issue if the E6-E2 gap is material and the scan fits |
| Idea (#41 Turn 10): **LSM macro-block compaction** (key-clustered pages). Not in Phase -1A or v1. | 🔴 | the bound-tightness log against page position span (Phase -1A plan §F): clustering far-apart positions widens rotation slack on the 64 rotary dims | file an issue if tightness says it helps |
| Idea (#41 Turn 10): **S3-FIFO admission** for promotion (one knob: the small-queue fraction). Not in Phase -1A or v1. | 🔴 | an offline simulation over Phase -1A's persisted selected page ids, if G1 routes to the promotion row | part of the Phase -1B promotion arm |

## Track 3b — Engine preconditions (ADR 0001)

| Item | Status | Gate | Next action |
|---|---|---|---|
| P1: `qwen35dense` dense parity with HF at > 8K tokens (long-prompt drift, KL mean 0.103-0.125 at 2,048) | 🟡 | Strata-xeno#297 | Against HF: no drift to 4,096 (#297 c7341290177). Above 8K, only against the llama.cpp W4A8 oracle: flat to 16K (#347 c7360987768, with the correction c7361082590). **HF above 8K not run** (the last row below): ADR 0001's P1 is not met yet |
| P2: Qwen3.5-4B NVFP4 **W4A8** build on Strata-xeno, parity with llama.cpp sm_89 (developer, 2026-12-02) | ✅ | Strata-xeno#347 | Done 2026-12-03. Items 1, 2, 3 and 5 met; item 4 failed as posted; its registered successor passed by its point rule at 2K (1.26) and 16K (1.19), with 95% intervals 0.84-1.90 and 0.92-1.55 (#347 c7360987768, c7361082590). Status table in #347's banner |
| P3: KV streaming wired for `qwen35dense` full-attention layers (#297: "Not wired yet") | ✅ | Strata-xeno#346 | Done 2026-12-03. Bitwise equal to the resident path; integration gate passed on NVFP4 (#346 c7345999079); Flash-Next token-level equal at 23,999 tokens (#346 c7353053799) |
| Strata-xeno#348: `--gpu-only-experts` test mode, so that Flash-Next decode repeats itself | ✅ | Strata-xeno#348 | Done 2026-12-03. Repeatability at token level on two Colab L4s; correctness at token level only (logits row below). c7353049592, c7353108996 |
| **DKV engine baseline (pin):** Strata-xeno `dkv/p23-integration` `7a6400b013edc2d4eb72aa37947a5ae483ee1dbe` (P1+P2+P3+#348); byte-equal to the P2 gate build on both prompt paths | ✅ | Strata-xeno#347 c7361464639 | Measure DKV against this build; re-pin on any change to the branch |
| Port qwen35dense + DKV onto Strata-xeno `main` (the pin is 285 commits ahead of Strata `main`, about 260 of them not DKV work (compare API, 2026-12-03), and `main` has no qwen35dense) | 🔴 | when DKV needs to ship in the served engine, or MIP needs the 4B on Strata `main` | file an issue on Strata-xeno at that point |
| #348 correctness at logits level (teacher-forced; the CLI `--spec` path writes no per-position numbers) | 🔴 | when a DKV result depends on Flash-Next logits | a serve-mode `STRATA_LOGPOS` run or a dump in the spec path |
| Flash-Next KV miss count with `--kv-resident` (generate mode prints none) | 🔴 | before any DKV Flash-Next claim on streamed KV | add the counter, then rerun Strata-xeno#346's long stage |
| Q8-vs-HF teacher-forced run above 8K on qwen35dense: **not run**. Engine vs llama.cpp W4A8 is flat to 16K; llama.cpp **bf16** vs HF is shown only at 2,048 (median 1.6e-5, #297 c7334584286) | 🔴 | this is what P1 still needs | a RAM-sized HF oracle at ≥ 16K (Colab) |
| Phase -1 trace weights: HF bf16 vs the NVFP4 checkpoint | ✅ | — | Decided: HF bf16 for Phase -1A (`docs/adr/0002-phase-1a-bf16-traces-and-evidence-order.md`) |
| Optional earlier check of the Phase -1A premise on the NVFP4 W4A8 build: the same questions on Strata-xeno, reporting the overlap of selected pages with bf16, never pooled (ADR 0002, Decision 1) | 🔴 | the pin `7a6400b01`, and a Q/K/V dump from Strata (not checked to exist) | file an issue when the gate opens |

## Track 4 — Bootstrap follow-ups

| Item | Status | Gate | Next action |
|---|---|---|---|
| Enable pre-push guards in each clone | 🟡 | per clone | `git config core.hooksPath .githooks` |
| Restore CI: Actions blocked by an account billing lock; ruleset requires no checks meanwhile | 🟡 | developer fixes billing | #3 → re-run `T4 verify`, add `docs` + `guards` as required checks, drop the `pre-push` check-docs line, set CLAUDE.md back |

---

## Management Plan — phased execution order

**Phase 0 — tracking hygiene.** Done 2026-12-03: the 🔴 rows in Tracks 1–2 have issues (#43, #44, #45, #46), and Track 2's two premise rows closed by derivation (`docs/ERRATA.md` DKV-07).
**Phase 1 — fix the premises and constants** (Track 1 last row, Track 2) — Phase -1 cannot set a gate on an unsourced number.
**Phase 2 — Phase -1 PRD and build.**

**Gating summary:** the constants-and-premises pass is the multiplier: every later gate is stated in those numbers.
