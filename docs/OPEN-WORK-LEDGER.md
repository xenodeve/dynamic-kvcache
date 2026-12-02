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
| KV rollback to an earlier position (MIP steps back before a guessed name and forks) — absent from the RFC | 🔴 | design decision | `README.md:12` → file an issue; decide whether it belongs in the next RFC version |
| Parity gate against Full Dense KV, or a separate build label for results on DKV (DKV is lossy) | 🔴 | — | `README.md:13` → file an issue |
| Gates by paired sign test (lead ≥ 2, one-sided p < 0.05) with a stop rule, not `right->wrong = 0` alone | 🔴 | — | `README.md:14`; RFC §6 Phase 0 gate (line 159 since v2.4) still says `right→wrong = 0` "or a non-regression threshold", with no test named → file an issue |
| A source for every constant (P = 64, 75/25 split, ≤ 8 pages, ≥ 85% reuse, ΔPPL 0.05; from RFC v2.3: proxy-query hit rate ≥ 85-90 %, `~40-90 MB/batch step`, the ~200-300 ms/step fallback cost; from RFC v2.4: PCIe ~24-26 GB/s vs DDR5 ~60-90 GB/s, `Q` and `(O, m, l)` ~4-8 KB, 2.5-3.5×, 0.1-0.5 ms wake latency, the `k` and `-np` grids), fixed before data | 🔴 | before Phase -1 data | `README.md:15`; RFC v2.3 §2, §6 → file an issue |

## Track 2 — Premises to check before they are repeated

| Item | Status | Gate | Next action |
|---|---|---|---|
| "np 13 = 73 GB" assumes a window per slot; the mip-research PC layer runs `-kvu` (one shared KV pool) | 🔴 | — | `README.md:17`; RFC §3 table row 2 → recompute or relabel |
| "21.5 KB/token measured" has no record | 🔴 | — | `README.md:17`; RFC §1, §3 → measure, or relabel as an estimate |
| Prior art (Quest, ShadowKV, InfiniGen, ArkVale) to be read before it is described | 🔴 | — | `README.md:7` → read each paper; record findings in `docs/research/` |

## Track 3 — Phase -1 (offline Q/K trace replay)

| Item | Status | Gate | Next action |
|---|---|---|---|
| RFC v2.4: promotion policy (LFU-decay / windowed hit rate / LRU) and `θ_promote` sweep on the Phase -1 traces. **No cutoff is fixed in advance.** | 🟡 | Phase -1 traces exist | RFC v2.4 §6 → part of the Phase -1 PRD |
| RFC v2.4 open design question: the Foveated Double-Count Guard is sufficient only if each Page is in exactly one set per step and layer (GPU-exact, CPU-exact, DMA-exact, coarse). Residency must be snapshotted when `Q` is issued, so an async promotion or late prefetch landing mid-step cannot count a Page twice; exact-on-GPU Pages need their summary excluded too. Found by review of #19. | 🔴 | before the Phase 1 kernel design | state the partition invariant in the RFC with the developer |
| RFC v2.4: CPU-vs-PCIe crossover microbenchmark `T_cpu_partial(k, np)` vs `T_pcie_dma(k, np)`, `k ∈ {1, 2, 4, 8, 16, 32}`, `-np ∈ {1, 4, 8, 13}`, before any heuristic is locked. **No cutoff is fixed in advance.** | 🔴 | a CPU attention kernel (none in Strata-xeno's `src/kernels/cpu/` today) | RFC v2.4 §6 Phase 1 → file an issue when Phase 1 is planned |
| Phase -1 trace replay (HF `transformers`, MATH-500 / DeepMind, thinking > 8K tokens) | 🟡 | Tracks 1–2 constants fixed first | `docs/rfc-v2.2.md` §6 → `/grill-me` → PRD → issues |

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
