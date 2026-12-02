# Open Work Ledger — consolidated single source (2026-12-02)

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
| KV rollback to an earlier position (MIP steps back before a guessed name and forks) — design specified in RFC v2.7 as **Epoch-Stamped Rollback**, awaiting implementation & Phase 0 exactness gate | 🟡 | Phase 0 impl & parity test | `README.md:12`; RFC v2.7 §2, §6 Phase 0 → implement and verify `O(1)` rollback parity |
| Parity gate against Full Dense KV, or a separate build label for results on DKV (DKV is lossy) | 🔴 | — | `README.md:13` → file an issue |
| Gates by paired sign test (lead ≥ 2, one-sided p < 0.05) with a stop rule, not `right->wrong = 0` alone | 🔴 | — | `README.md:14`; RFC §6 Phase 0 gate (line 173 since v2.5) still says `right→wrong = 0` "or a non-regression threshold", with no test named → file an issue |
| A source for every constant (P = 64, 75/25 split, ≤ 8 pages, ≥ 85% reuse, ΔPPL 0.05; from RFC v2.3: proxy-query hit rate ≥ 85-90 %, `~40-90 MB/batch step`, the ~200-300 ms/step fallback cost; from RFC v2.4: PCIe ~24-26 GB/s vs DDR5 ~60-90 GB/s, `Q` and `(O, m, l)` ~4-8 KB, 2.5-3.5×, 0.1-0.5 ms wake latency, the `k` and `-np` grids; from RFC v2.5: the `ε` grid `{0.005, 0.01, 0.02, 0.05}`, `K_var` ≈ +45 MB, `P_summary = 32` ≈ +90 MB), fixed before data | 🔴 | before Phase -1 data | `README.md:15`; RFC v2.3 §2, §6 → file an issue |

## Track 2 — Premises to check before they are repeated

| Item | Status | Gate | Next action |
|---|---|---|---|
| "np 13 = 73 GB" assumes a window per slot; the mip-research PC layer runs `-kvu` (one shared KV pool) | 🔴 | — | `README.md:17`; RFC §3 table row 2 → recompute or relabel |
| "21.5 KB/token measured" has no record | 🔴 | — | `README.md:17`; RFC §1, §3 → measure, or relabel as an estimate |
| Prior art (Quest, ShadowKV, InfiniGen, ArkVale; plus v2.7 candidates: DuoAttention, Ada-KV, RazorAttention, EliteKV, TidalDecode, R-KV, Vegas, SSV) to be read before detailed citation | 🔴 | — | `README.md:7`, RFC v2.7 §7 → read primary papers; record findings in `docs/research/` |

## Track 3 — Phase -1 (offline Q/K trace replay)

| Item | Status | Gate | Next action |
|---|---|---|---|
| RFC v2.4: promotion policy (LFU-decay / windowed hit rate / LRU) and `θ_promote` sweep on the Phase -1 traces. **No cutoff is fixed in advance.** | 🟡 | Phase -1 traces exist | RFC v2.4 §6 → part of the Phase -1 PRD |
| RFC v2.4 open design question: the Foveated Double-Count Guard is sufficient only if each Page is in exactly one set per step and layer (GPU-exact, CPU-exact, DMA-exact, coarse). Residency must be snapshotted when `Q` is issued, so an async promotion or late prefetch landing mid-step cannot count a Page twice; exact-on-GPU Pages need their summary excluded too. Found by review of #19. | 🔴 | before the Phase 1 kernel design | state the partition invariant in the RFC with the developer |
| RFC v2.4: CPU-vs-PCIe crossover microbenchmark `T_cpu_partial(k, np)` vs `T_pcie_dma(k, np)`, `k ∈ {1, 2, 4, 8, 16, 32}`, `-np ∈ {1, 4, 8, 13}`, before any heuristic is locked. **No cutoff is fixed in advance.** | 🔴 | a CPU attention kernel (none in Strata-xeno's `src/kernels/cpu/` today) | RFC v2.4 §6 Phase 1 → file an issue when Phase 1 is planned |
| RFC v2.5: Phase -1 ablation arms: **Foveated Variance Correction** (`K_var`, with its clamp), **Adaptive Mass-Threshold Selection** (`ε` sweep vs fixed `Top-M`), and summary refinement (importance-weighted `V_mean`, `P_summary = 32`). **No `ε`, clamp or `P_summary` is fixed before data.** | 🟡 | Phase -1 traces exist | RFC v2.5 §2 layer 2, §6 → part of the Phase -1 PRD |
| RFC v2.5: **CPU Burst** p95/p99 tail latency at `M_max` in Phase 1, which sets `M_max`. **No `M_max` is fixed in advance.** | 🔴 | a CPU attention kernel (as the crossover row) | RFC v2.5 §6 Phase 1 → with the crossover microbenchmark issue |
| RFC v2.5 open design question: `K_var` is the variance of the **pre-RoPE** keys, while the summary is rotated at `pos_mid`. The spread the RoPE rotation itself adds across a page's 64 positions is not in `σ²`, so the correction may undercount it on high-frequency dimensions. Review of #21 found more, all still open: (1) `q` is post-RoPE while `σ²` is pre-RoPE and per-dimension, so `q` must be rotated back by `pos_mid`, and RoPE pairs need a 2×2 covariance; (2) the `1/√d` logit scale is not stated (with it, the variance term carries `1/d`); (3) the diagonal drops cross-channel covariance; (4) `½Σq²σ²` is unbounded while the true value is at most the page's max logit, so the clamp could use the `K_min/K_max` bound; (5) `Top-p` ranks by the Axis 1 score but stops on `logit_cold` mass, the two orders can differ, `ε` is a fraction of a denominator that is itself an estimate, and how the residual mass combines across GQA heads is unstated; (6) arms 8 and 9 interact: `Top-p` stops on `logit_cold` mass, which `K_var` changes, so the arms tested apart cannot show whether the combination wins (found by `scrutinize` on #21). | 🔴 | before the `K_var` and `Top-p` ablations are coded | decide with the developer in the Phase -1 PRD; Phase -1 may add a post-rotation variance arm |
| Phase -1 trace replay (HF `transformers`, MATH-500 / DeepMind, thinking > 8K tokens) | 🟡 | Tracks 1–2 constants fixed first | `docs/rfc-v2.2.md` §6 → `/grill-me` → PRD → issues |
| RFC v2.6–v2.7: **Session Map Snapshot** schema, `N`-token cold-start measurement window & pre-warm sizing in Phase 2, **Tier 2 NVMe → Tier 1 RAM Async Pre-staging & Split Cold-Miss Policy** (`k_prestage` and needle-spike threshold), plus opt-in **Attention Hot-Page Map** export interface. **No `N`, `k_prestage`, spike threshold, or pre-warm size is fixed before Phase 2 data.** | 🔴 | before Phase 2 design | RFC v2.7 §2, §6 Phase 2 → file an issue when Phase 2 is planned |
| RFC v2.7: Phase -1 / Phase 1 empirical sweeps for the `/scrutinize` structural fixes — (1) **Hybrid RoPE-Invariant Bound** frequency split + false-positive rate vs Post-RoPE `K_min/K_max` (and whether `K_var` can be dropped); (2) **Retrieval-Head Calibration** cutoff & **Per-KV-Head Page** ablation (Per-Head min/p10 Mass Recall); (3) **Uncertainty-Gated Burst** logit-margin `δ` sweep; (4) **MTP (`n_q > 1`) Overlap-Aware Union** `M_union` & acceptance rate; (5) **Token-ID Direct Async N-gram Index** prefill throughput check. **No threshold is fixed before measurement.** | 🟡 | Phase -1 traces / Phase 1 microbenchmark | RFC v2.7 §2, §6 → part of Phase -1 PRD & Phase 1 calibration |

## Track 3b — Engine preconditions (ADR 0001)

| Item | Status | Gate | Next action |
|---|---|---|---|
| P1: `qwen35dense` dense parity with HF at > 8K tokens (long-prompt drift, KL mean 0.103-0.125 at 2,048) | 🟡 | xenodeve/Strata-xeno#297 localisation | blocks DKV Phase 0/1 on Strata; track in #297 |
| P2: Qwen3.5-4B NVFP4 **W4A8** build on Strata-xeno, parity with llama.cpp sm_89 (developer, 2026-12-02) | 🟡 | after P1 | xenodeve/Strata-xeno#347 |
| P3: KV streaming wired for `qwen35dense` full-attention layers (#297: "Not wired yet") | 🟡 | after P1 | xenodeve/Strata-xeno#346 |
| Phase -1 trace weights: HF bf16 vs the NVFP4 checkpoint | 🔴 | decision | decide in the Phase -1 PRD |

## Track 4 — Bootstrap follow-ups

| Item | Status | Gate | Next action |
|---|---|---|---|
| Enable pre-push guards in each clone | 🟡 | per clone | `git config core.hooksPath .githooks` |
| Restore CI: Actions blocked by an account billing lock; ruleset requires no checks meanwhile | 🟡 | developer fixes billing | #3 → re-run `T4 verify`, add `docs` + `guards` as required checks, drop the `pre-push` check-docs line, set CLAUDE.md back |

---

## Management Plan — phased execution order

**Phase 0 — tracking hygiene.** File issues for the 🔴 rows in Tracks 1–2.
**Phase 1 — fix the premises and constants** (Track 1 last row, Track 2) — Phase -1 cannot set a gate on an unsourced number.
**Phase 2 — Phase -1 PRD and build.**

**Gating summary:** the constants-and-premises pass is the multiplier: every later gate is stated in those numbers.
