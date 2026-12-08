# DKV-MFA v2.2 — Map-Guided Active Attention & Bounded-Drift Background Refresh — Plan

<!-- lang:en -->

**Date:** 2026-12-09
**Tracking issue:** [#174](https://github.com/xenodeve/dynamic-kvcache/issues/174)
**Status:** `LIVING` (Frozen pre-MFA-0 research plan, ready after Phase 4 traces)
**Branch:** `docs/dkv-mfa-v2-2-plan`
**Cross-references:** [#168](https://github.com/xenodeve/dynamic-kvcache/issues/168) (Phase 4), [#133](https://github.com/xenodeve/dynamic-kvcache/issues/133) (KV-ECC), [`2026-12-08-phase4-cross-arch-colab-l4.md`](2026-12-08-phase4-cross-arch-colab-l4.md)
**Working name:** DKV-MFA v2.2 (Map-Guided Active Attention with Bounded-Drift Background Refresh)
**Related components:** `SFA16` (`dkv_core`), `KV-ECC` (`S1`/`S2`/`Guard`), Tier 2 NVMe Pre-staging
**Target regime:** Long-context decode (`262K–1M+`) and Tier 2 NVMe / 40–64 layer workloads

## 1. Executive summary & evolution from v1 to v2.2

In v1, DKV-MFA was framed as within-step block reordering while still reading and computing 100% of KVCache on every decode step. Against `SFA16` Phase 3 hardware measurements (`RTX 4070 SUPER`, 8 layers @ `131K`), that v1 framing hits two hard physical limits:

1. **Reordering `K2` hurts DRAM bandwidth:** Phase 3 `K2` already streams coalesced unit-major tiles at `454–540 GB/s` (84% of DRAM roofline) in `5.50–5.88 ms`, with no separate discovery stall. Reordering reads inside `K2` breaks sequential coalescing while still doing the same total bytes and MMAs.
2. **RAM `K3` has almost no latency left to hide on 8 layers:** `K3` zero-copy PCIe gather is already `0.13 ms/tok` (`< 2%` of `6.58–7.02 ms` total) because the Delta-Page Ring Buffer already sustains a `90.7%` hit rate.

**The v2.2 core idea:** keep **100% KVCache representation in softmax** (never zeroing out background tokens like Pure Sparse), **without re-scanning the entire `T`-token 3-bit shadow on every decode step**, and **guard the cached background with a mathematically sound worst-case logit perturbation bound ($\epsilon_{\max}$)** validated by strict step-distance falsification gates (`MFA-0`).

DKV-MFA v2.2 splits decode into two paths coordinated by a lightweight GPU-resident **Realtime Attention Map**:

- **Fast Path (normal decode steps when query perturbation is bounded):** Consult the Map for the frozen **Active Set** (exact sink/tail + Map-predicted hot units + recent ring hits), compute fresh exact/7-bit Attention on the Active Set with $q_t$, and combine it via online-softmax LSE with the **cached Background Shadow Accumulator** `(m_bg, l_bg, O_bg)` from the last Full Refresh. **Full `K2` scan is skipped on this step.**
- **Full Refresh Path (amortized every `K_max` steps, or immediately on perturbation/ECC trigger):** Run the unmodified sequential coalesced `K2` scan over all `T` tokens, refresh `(m_bg, l_bg, O_bg)` and $K_{\max}$, and update the Realtime Map from observed attention mass.
- **Orthogonal Track (Tier 2 NVMe / 40–64 layer `K3` overlap):** Reuse the Map to trigger **async NVMe → RAM pre-staging** (`io_uring` / `IORING`) in parallel with `K2`, hiding `50–150 µs` SSD miss latency where `K3` actually becomes a bottleneck.

**Projected impact (hypothesis, not yet benchmarked):** At `512K–1M` tokens—where `K2` scales linearly (`~21 ms` @ `262K`, projected `~46 ms` @ `1M` on 8 layers, and `4×–5×` higher on 32–40 layer models)—if `MFA-0`/`MFA-1` confirm that `K = 4..8` steps of background reuse preserve quality, amortized `K2` decode cost could drop by **~3×–6×** while keeping full-context background representation in softmax.

## 2. Problem framing: breaking the `O(T)` `K2` wall at 512K–1M without becoming Sparse

`SFA16` Phase 3 strictly dominates dense `f16` / `q8_0` / `q4_0` at `131K–262K` on `llama.cpp`, and beats Pure Sparse Top-128 by `7.3×–31.9×` on diffuse/over-budget attention. However, `K2` remains `O(T)` per token:

| Context `L` | 8-layer `K2` (4070S) | `K3` (RAM) | `K4` (Merge) | Dominant bottleneck |
|---|---:|---:|---:|---|
| `131K` | `5.50–5.88 ms` | `0.13 ms` | `0.89 ms` | `K2` (~84% of core) |
| `262K` | `~11–20 ms` | `0.12 ms` | `1.03 ms` | `K2` (~90%+ of core) |
| `512K–1M` (projected) | `~23–46+ ms` (8L) | `0.13 ms` (RAM) / `5–20 ms` (NVMe) | `~1.0 ms` | `K2` compute + NVMe `K3` |

The central empirical question of DKV-MFA v2.2 is:

> **How many decode steps (`Δstep = 1, 2, 4, 8`) can DKV safely reuse a cached Background Shadow Accumulator before query perturbation degrades attention quality and forces a full `K2` refresh?**

## 3. Mathematical formulation: LSE merge vs. stale background approximation

A strict distinction must be maintained in both design and evaluation:

1. **LSE Merge Correctness (algebraic):** Given two disjoint partitions (`Active` and `Background = All \ Active`), combining `(m_act, l_act, O_act)` and `(m_bg, l_bg, O_bg)` via online-softmax rescaling is **algebraically exact when both partitions are evaluated with the same query $q_t$**:
   - $m_{\text{new}} = \max(m_{\text{act}}, m_{\text{bg}})$
   - $l_{\text{new}} = l_{\text{act}} e^{m_{\text{act}} - m_{\text{new}}} + l_{\text{bg}} e^{m_{\text{bg}} - m_{\text{new}}}$
   - $O_{\text{new}} = \frac{l_{\text{act}} e^{m_{\text{act}} - m_{\text{new}}} O_{\text{act}} + l_{\text{bg}} e^{m_{\text{bg}} - m_{\text{new}}} O_{\text{bg}}}{l_{\text{new}}}$
2. **Stale Background Approximation (numerical):** On a Fast Path step, `Active` is evaluated with the **current query $q_t$**, whereas `Background` `(m_bg, l_bg, O_bg)` was evaluated with the **reference query $q_{\text{ref}}$** from the last Refresh Path. This is explicitly a **bounded approximation**, not exact identity.

### Why cosine similarity alone is insufficient

Checking only $\cos(q_t, q_{\text{ref}}) \ge \tau$ is mathematically unsafe for two reasons:

- **Norm / scale blindness:** Even when $\cos(q_t, q_{\text{ref}}) = 1.0$, a change in $\|q_t\|_2$ vs $\|q_{\text{ref}}\|_2$ shifts every logit scale and $m_{\text{bg}}$, distorting the exponential mixing weight $e^{m_{\text{bg}} - m_{\text{new}}}$ between Active and Background.
- **Near-tie diffuse sensitivity:** When many background blocks carry closely spaced logits, a small perturbation in $q_t - q_{\text{ref}}$ can substantially redistribute softmax weight across background regions.

### Worst-case logit perturbation gate ($\epsilon_{\max}$) & its exact scope

During each Refresh Path, `K2` records a single scalar per KV head strictly over the background partition (which naturally excludes Sink/Anchor outliers already placed in `Active`):

$$K_{\max} = \max_{i \in \text{bg}} \|k_i\|_2$$

On every Fast Path step, the GPU computes in $O(D)$ time (0 D2H sync) the **Cauchy–Schwarz worst-case logit perturbation bound**:

$$\epsilon_{\max}(t) = \frac{\|q_t - q_{\text{ref}}\|_2 \cdot K_{\max}}{\sqrt{d}}$$

- **What $\epsilon_{\max}$ guarantees:** By Cauchy–Schwarz, every individual background logit $s_i = q \cdot k_i / \sqrt{d}$ satisfies $|\Delta s_i| \le \epsilon_{\max}(t)$, capturing **both directional rotation and norm scaling** of $q_t$.
- **What $\epsilon_{\max}$ does NOT guarantee by itself:** It bounds logit shift, **not** directly final attention output error (`rel L2 < 2%` or `cos > 0.95`) in near-tie diffuse distributions. Output accuracy under a given $\tau_{\epsilon}$ must be empirically verified in `MFA-0` / `MFA-1`.
- **$K_{\max}$ outlier policy:** On models without QK-Norm (e.g. `Llama-3.1-8B`), residual key-norm outliers in `Background` can inflate $K_{\max}$ and trigger overly frequent refreshes. `MFA-0` records `max`, `P99`, and `P99.9` key norms to diagnose conservatism, while the safety gate keeps `max` (never silently substituting a percentile that breaks the worst-case property).

## 4. Intended execution model

### Path A — Fast Path (Map-Guided Active + Cached Background)

Runs when **all** primary safety gates hold:
1. Worst-case logit perturbation is bounded: $\epsilon_{\max}(t) \le \tau_{\epsilon}$ (calibrated in `MFA-0`/`MFA-1`).
2. Steps since last Refresh Path `< K_max` (e.g. `K_max ∈ {2, 4, 8}`).
3. Previous-step secondary safety net (`KV-ECC S2` logit margin `p1 - p2 >= delta`) did not fire.

Execution steps:
1. **Map lookup (GPU-resident):** Read the head's frozen Active Unit list (`sel_active`, e.g. `128–256` units from the last Refresh + newly appended tail tokens).
2. **Active Attention (fresh with $q_t$):** Run `K3` (zero-copy `+4-bit` gather for any miss) and `K4` over `bf16` sink/tail + 7-bit Active units → produces exact `(m_act, l_act, O_act)`.
3. **LSE Merge:** Combine `(m_act, l_act, O_act)` with cached `(m_bg, l_bg, O_bg)` using the online-softmax formula in §3.
4. **No full `K2` scan:** Total KV work on this step is `O(sel_active + tail)` = **`O(1)` in context length `L`**.

**`KV-ECC S1/S2` boundary during Fast Path:** Because `K2b` is skipped on Fast Path steps, `S1` (`wsh`) does **not** update until the next Refresh Path. `S2` (output margin `p1 - p2`) still runs every step, but can miss confident hallucinations caused by an abrupt topic shift or needle relocation into the stale Background. Therefore, **$\epsilon_{\max}(t)$ + conservative `K_max` are the primary Fast-Path guards**, while `S2` serves only as a secondary fallback.

### Path B — Full Refresh Path (Amortized or Perturbation-Triggered)

Runs when **any** refresh condition triggers:
- Step counter reaches `K_max`, OR
- Perturbation bound $\epsilon_{\max}(t) > \tau_{\epsilon}$, OR
- Secondary safety net (`KV-ECC S2` margin `p1 - p2 < delta`) fired on step $t-1$, OR
- A 128-token encode boundary or `dkv_rollback` just occurred.

Execution steps:
1. Run the **unmodified Phase 3 sequential coalesced `K2`** scan over all `T` tokens (`454–540 GB/s` DRAM path).
2. Partition the output strictly into:
   - **Active Set** (`top_sel` units, refined to 7-bit via `K3`/`K4`), and
   - **Background Shadow Accumulator** `(m_bg, l_bg, O_bg)` covering **strictly `All \ Active`** (zero overlap, zero double-counting), plus $K_{\max} = \max_{i \in \text{bg}} \|k_i\|_2$.
3. Store `q_ref = q_t`, `K_max`, and `(m_bg, l_bg, O_bg)` in per-head device state.
4. Update the **Realtime Attention Map** asynchronously from `K2b`'s observed per-unit shadow mass.

### Path C — Tier 2 NVMe & 40–64 Layer Async Pre-staging (Orthogonal Add-on)

When KV overflows to Tier 2 NVMe (Phase 4b / `512K–1M+` / multi-slot) or Stage C3 shows `K3 > 1.5 ms` on 40–64 layer models:
- Consult the Map's **co-access / cross-layer transition table** at the start of layer $l$ (or step $t$) to issue async `io_uring` / Windows `IORING` reads from NVMe → Pinned RAM for predicted miss units of layer $l+1$ / step $t+1$.
- Runs concurrently with `K2` compute without modifying `K2`'s sequential VRAM tile layout.

## 5. Realtime Attention Map data model (GPU-resident, bounded)

Keep the Map small enough to live in VRAM alongside `dkv_dev_meta` with **0 D2H sync** on the hot path:

```cpp
struct DkvMapHeadState {
    // Reference query & key-norm bound at last full K2 refresh (for O(D) epsilon_max gate)
    half     q_ref[DKV_HEAD_DIM];
    float    bg_k_norm_max;             // max ||k_i||_2 over Background (All \ Active)
    uint32_t last_refresh_step;

    // Cached Background Shadow Accumulator (strictly All \ Active)
    float    m_bg;
    float    l_bg;
    float    O_bg[DKV_HEAD_DIM];

    // Bounded Active Unit Set frozen at last Refresh (reuses ring_units <= 512)
    uint32_t active_count;              // <= 512
    uint32_t active_unit_ids[512];
    float    active_ema_score[512];     // decayed attention mass (for NVMe pre-staging / analytics)
};
```

**Memory footprint:** Per KV head, `DkvMapHeadState` is `< 6 KB` (`~24 KB/layer` for 4 KV heads, `< 1 MB` even for 40 layers).
**Optional Co-Access Table (for Tier 2 NVMe only):** Kept in host RAM at coarse block granularity (e.g. 128-token super-blocks) and updated asynchronously off the critical path.

## 6. Correctness invariants & non-goals

### Hard invariants

1. **No double-counting between Active and Background:** On a Fast Path step, the Active Set evaluated freshly by `K4` **must match the exact unit set excluded from `(m_bg, l_bg, O_bg)`** during the last Refresh Path (plus newly appended tokens in the exact tail). If a new unit needs promotion mid-interval, force a Refresh Path rather than adding it on top of stale `O_bg`.
2. **Exact fallback:** Setting `K_max = 1` (or `tau_epsilon = 0.0`) runs the Refresh Path every step and must be **bit-identical** to Phase 3 `SFA16`.
3. **No hidden Sparse Drop:** Every non-active unit remains represented inside `(m_bg, l_bg, O_bg)` — diffuse mass is never zeroed out.
4. **CUDA Graph compatibility (0 D2H sync):** Either:
   - Maintain **two captured graphs** (`Graph_Fast` and `Graph_Refresh`) selected by a lightweight step counter / device-flagged trigger, OR
   - Gate `K2` execution inside a single graph via CUDA conditional graph nodes (`cudaGraphConditionalHandle`, CUDA 12.4+ on `sm_89`/`sm_120`).
5. **Exact `O(1)` rollback:** `dkv_rollback` invalidates `last_refresh_step` so the next decode step forces a clean Refresh Path (`max abs diff = 0.000e+00`).

### Explicit non-goals

- Reordering VRAM reads inside `K2` (breaks sequential coalesced `540 GB/s` streaming).
- Interrupting Phase 4 Stage A–D to implement DKV-MFA before real `131K–1M` traces are collected.
- Permanently pruning or evicting KVCache blocks based on Map absence.

## 7. Phased experimental plan (evidence-first)

### MFA-0: Offline Perturbation, Background Stability & Outlier Study (0 kernel changes)

Before writing any CUDA code, instrument `Qwen3.5-4B`, `Llama-3.1-8B` (no QK-Norm outlier test), `Qwen3-14B`, and `Qwen2.5-7B-1M` using Phase 4 traces. Record **every metric below broken down by `Δstep ∈ {1, 2, 4, 8, 16}` AND by workload class** (Peaked Needle, Multi-Needle, Flat-Diffuse / RULER CWE, Abrupt Topic-Shift / Needle Relocation) — **never dataset-wide averages alone**:

| Metric | Exact question answered |
|---|---|
| `ε_max` distribution (`p50 / p90 / p99`) | Is the bound tight enough to allow high Fast-Path utilization? |
| `K_max` outlier sensitivity (`max` vs `P99` vs `P99.9` key norm; `%` of bg near `ε_max`) | Do a few background key outliers make `ε_max` overly conservative (especially without QK-Norm)? |
| Background softmax mass error (`Δw_bg`) | How much does the Active vs. Background softmax mass split shift under stale `(m_bg, l_bg)`? |
| Background output error (`rel L2`, `cos`, `max abs`) | How fast does stale `O_bg(q_ref)` diverge from true `O_bg(q_t)` as `Δstep` grows? |
| Pre-LSE vs. Post-LSE error decomposition | Is final output error caused by stale Background, or by Active / quantization / merge? |
| Active / Background contribution ratio | Which partition dominates error on each workload class? |
| Refresh interval survival (`steps`) & Jaccard Top-128 overlap | How many consecutive decode steps can each workload safely stay on Fast Path? |
| Activation crossover (`L_mfa_on` / `K2_ms_threshold`) | At what `L` does net amortized MFA speedup exceed `≥ 15–20%` per architecture, and where must MFA stay strictly OFF? |

**Activation crossover deliverable (`L_mfa_on` / `K2_ms_threshold`):** Derive the auto-enable threshold directly from Phase 4 Stage B (`8L` Gemma-3 Global, `32L` Llama-3.1-8B, `40L` Qwen3-14B) and Stage D (`16K..1M` `curves-1m.csv`) measured `K2_ms(L)` versus `K3+K4_ms` slopes. Because `K2` cost scales with `n_full_attn_layers × L` and GPU DRAM bandwidth — not a single hardcoded token length like `131K` — calibrate so MFA turns ON only when net amortized speedup exceeds `≥ 15–20%` (e.g. ~`131K–262K` on 8-layer hybrids vs ~`32K–65K` on 32–40 layer pure transformers on L4), and stays strictly **OFF** (`0` overhead, exact `SFA16`) below the crossover so short contexts never regress.

**Strict Go / No-Go Stop Rule for MFA-0:** If Background Accumulator output error already breaks tolerance at `Δstep = 1..2` on core reasoning workloads, **do NOT attempt to patch around it by loosening thresholds**. Conclude that accumulator reuse has a natural ceiling on those workloads, halt Fast-Path `K2` skipping, and restrict DKV-MFA strictly to **MFA-3 (Tier 2 NVMe Async Pre-staging)**.

### MFA-1: Offline Replay Quality Gate by Step Distance & Workload (`phase1a` harness)

Simulate Fast Path + $\epsilon_{\max}$-Gated Refresh on the held-out suite (`LongBench v2`, `RULER` up to `136K`, `multi-needle300`, `flat-diffuse`, `RULER CWE`, and adversarial topic-shift / needle-relocation prompts):

- Sweep `K_max ∈ {2, 4, 8}` and $\tau_{\epsilon}$ thresholds calibrated from MFA-0.
- Report a **step-distance breakdown table** (`Δstep = 1, 2, 4, 8`) per workload class showing `ΔKL`, `Top-1 flip`, `needle recall`, `bg_output_relL2`, and `fast_path_ratio_%`.
- **Pass criteria:**
  - `LongBench v2` Median KL stays `≤ 1.10×` of `q8_0` (strictly better than `q4_0`).
  - `RULER` free-running accuracy stays `≥ 99%` (`0` needle collapse, including topic-shift / needle-relocation probes).
  - `flat-diffuse` / `RULER CWE` cosine stays `≥ 0.95` (strictly dominates Pure Sparse).
  - Measured `fast_path_ratio ≥ 60%` (otherwise amortized speedup is too small to justify added kernel complexity).

### MFA-2: `dkv_core` Prototype & Long-Context Speedup Benchmark

Implement `DkvMapHeadState`, partitioned `(m_bg, l_bg, O_bg)` + $K_{\max}$ output in `K2`, $\epsilon_{\max}$ check, and Fast-Path LSE merge in `K4` inside `dkv_core`. Benchmark on `llama.cpp` at `L ∈ {131K, 262K, 512K, 1M}`:

| Variant | Description |
|---|---|
| A | `SFA16` Phase 3 baseline (`K_max = 1`, full `K2` every step) |
| B | `SFA16 + MFA` Fixed-`K` amortization (`K = 4`, no perturbation gate) |
| C | `SFA16 + MFA` $\epsilon_{\max}$-gated (`K_max = 8`, $\tau_{\epsilon}$ from MFA-1) |
| D | `SFA16 + MFA + KV-ECC` ($\epsilon_{\max}$ gate + `S2` safety net + `Guard`) |

**Target:** Cut amortized `K2` latency at `262K–1M` by **≥ 2.5×** with `≤ 2%` quality delta vs Variant A and zero regression on adversarial topic-shift / needle-relocation prompts.

### MFA-3: Tier 2 NVMe Async Pre-staging (Triggered when Tier 2 NVMe lands)

Add host-side co-access / cross-layer Map to pre-stage `+4-bit` refine blocks from NVMe → Pinned RAM via `io_uring` / Windows `IORING` ahead of `K3`. Measure NVMe miss stall reduction (`ms/tok`) and wasted prefetch ratio.

## 8. Key risks & mitigations

| Risk | Why it matters | Mitigation |
|---|---|---|
| Stale Background diverges despite small `ε_max` | Near-tie diffuse logits can shift softmax distribution under small logit changes | Measure Background mass & output error directly per `Δstep = 1, 2, 4, 8` (pre/post LSE) in MFA-0; hard stop rule if `Δstep = 1..2` fails |
| `K_max` dominated by key-norm outliers | Few large-norm keys (especially without QK-Norm) force overly frequent refreshes | Compute `K_max` strictly over `All \ Active` (excludes Sink outliers); log `max / P99 / P99.9` in MFA-0 without weakening safety gate |
| Frozen Active Set misses needle relocation | Attention shifts to a cold block mid-interval while `S1` is paused on Fast Path | Primary `ε_max` gate + conservative `K_max` + `S2` fallback; explicit needle-relocation & topic-shift test suite in MFA-0/MFA-1 |
| Softmax double-counting | Overlapping Active & Background units corrupt attention weights | Strict partition `All \ Active` at Refresh; force Refresh if Active Set changes mid-interval |
| Per-head divergence in CUDA Graph | Different heads wanting Refresh vs Fast Path breaks uniform graph | Start with layer/step-level gate (`refresh all heads if any head exceeds tau_epsilon`), or CUDA 12.4 conditional graph nodes |
| Overhead exceeds savings at short `L` | At `L ≤ 65K`, `K2` is already `< 6 ms` | Data-driven crossover calibrated from Phase 4 Stage B+D (`K2_ms(L)` / `n_full_attn_layers × L`); auto-enable MFA only above the measured `≥ 15–20%` net-speedup crossover and keep MFA strictly OFF below it (zero short-context slowdown) |

## 9. Sequencing relative to Phase 4

Do **not** interrupt Phase 4 Stage A–D to implement DKV-MFA. Run **MFA-0** as a zero-risk offline analysis pass **using the real traces and `curves-1m` outputs collected in Phase 4**, then gate MFA-1/MFA-2 strictly on the measured `Δstep = 1, 2, 4, 8` Background Error curves and gate MFA-3 on Stage C3 (`K3` @ 32–40 layers) + Tier 2 NVMe. Phase 4 Stage B + D latency curves also lock the exact per-architecture MFA activation crossover (`L_mfa_on` / `K2_ms_threshold`) before any `MFA-2` kernel work begins.

---

# แผน DKV-MFA v2.2 — Map-Guided Active Attention & Bounded-Drift Background Refresh

<!-- lang:th -->

**วันที่:** 2026-12-09
**Tracking issue:** [#174](https://github.com/xenodeve/dynamic-kvcache/issues/174)
**สถานะ:** `LIVING` (แผนวิจัย pre-MFA-0 ที่ freeze ไว้ พร้อมเริ่มหลังได้ traces ของ Phase 4)
**branch:** `docs/dkv-mfa-v2-2-plan`
**เอกสารอ้างอิง:** [#168](https://github.com/xenodeve/dynamic-kvcache/issues/168) (Phase 4), [#133](https://github.com/xenodeve/dynamic-kvcache/issues/133) (KV-ECC), [`2026-12-08-phase4-cross-arch-colab-l4.md`](2026-12-08-phase4-cross-arch-colab-l4.md)
**ชื่อที่ใช้ทำงาน:** DKV-MFA v2.2 (Map-Guided Active Attention with Bounded-Drift Background Refresh)
**องค์ประกอบที่เกี่ยวข้อง:** `SFA16` (`dkv_core`), `KV-ECC` (`S1`/`S2`/`Guard`), Tier 2 NVMe Pre-staging
**ระบอบเป้าหมาย:** Long-context decode (`262K–1M+`) และงาน Tier 2 NVMe / 40–64 ชั้น

## 1. บทสรุปผู้บริหาร & การพัฒนาจาก v1 สู่ v2.2

ใน v1 นั้น DKV-MFA ถูกวางกรอบเป็นการเรียงบล็อกใหม่ภายในก้าวเดียว (within-step block reordering) ขณะที่ยังคงอ่านและคำนวณ KVCache ครบ 100% ทุก decode step เทียบกับการวัดฮาร์ดแวร์ Phase 3 ของ `SFA16` (`RTX 4070 SUPER`, 8 ชั้น @ `131K`) กรอบแบบ v1 นั้นชนกับขีดจำกัดทางกายภาพที่แข็งสองข้อ:

1. **การเรียง `K2` ใหม่ทำให้ DRAM bandwidth เสียหาย:** `K2` ใน Phase 3 สตรีมหน่วยแบบ unit-major ที่ coalesced แล้วด้วย `454–540 GB/s` (84% ของ DRAM roofline) ใน `5.50–5.88 ms` โดยไม่มี discovery stall แยก การเรียงลำดับการอ่านภายใน `K2` ใหม่จะทำให้ sequential coalescing แตกออก ทั้งที่ยังต้องอ่านจำนวนไบต์และทำ MMA เท่าเดิม
2. **RAM `K3` แทบไม่เหลือ latency ให้ซ่อนบน 8 ชั้น:** การ gather แบบ zero-copy ผ่าน PCIe ของ `K3` อยู่ที่ `0.13 ms/tok` แล้ว (`< 2%` ของ `6.58–7.02 ms` ทั้งหมด) เพราะ Delta-Page Ring Buffer รักษา hit rate ที่ `90.7%` ได้อยู่แล้ว

**แกนความคิดของ v2.2:** เก็บ **KVCache representation ครบ 100% ไว้ใน softmax** (ไม่ทำให้ token พื้นหลังเป็นศูนย์เหมือน Pure Sparse) **โดยไม่ต้องสแกน shadow 3-bit ของทั้ง `T` token ใหม่ทุก decode step** และ **ป้องกัน background ที่ cache ไว้ด้วยขอบเขตการรบกวน logit กรณีเลวร้ายที่สุดเชิงคณิตศาสตร์ ($\epsilon_{\max}$)** ที่ผ่านการตรวจสอบด้วย gate หักล้างแบบ step-distance ที่เข้มงวด (`MFA-0`)

DKV-MFA v2.2 แยก decode ออกเป็นสองเส้นทางที่ประสานกันด้วย **Realtime Attention Map** ขนาดเบาที่อาศัยอยู่บน GPU:

- **Fast Path (decode step ปกติเมื่อการรบกวนของ query อยู่ในขอบเขต):** อ่าน Map เพื่อเอา **Active Set** ที่ freeze ไว้ (sink/tail แบบ exact + hot units ที่ Map ทำนาย + ring hits ล่าสุด) คำนวณ Attention แบบ exact/7-bit ใหม่บน Active Set ด้วย $q_t$ แล้วรวมเข้ากับ **Background Shadow Accumulator ที่ cache ไว้** `(m_bg, l_bg, O_bg)` จาก Full Refresh ครั้งล่าสุดผ่าน online-softmax LSE **ข้ามการสแกน `K2` เต็มรูปแบบใน step นี้**
- **Full Refresh Path (amortize ทุก `K_max` step หรือทันทีเมื่อเกิด perturbation/ECC trigger):** รันการสแกน `K2` แบบ sequential coalesced ที่ไม่ดัดแปลง เดิม ๆ ครอบทุก `T` token รีเฟรช `(m_bg, l_bg, O_bg)` และ $K_{\max}$ แล้วอัปเดต Realtime Map จาก attention mass ที่สังเกตได้
- **แทร็กตั้งฉาก (Tier 2 NVMe / การซ้อนทับ `K3` บน 40–64 ชั้น):** ใช้ Map ใหม่เพื่อกระตุ้น **async NVMe → RAM pre-staging** (`io_uring` / `IORING`) ขนานกับ `K2` ซ่อน latency ของ SSD miss ที่ `50–150 µs` ในจุดที่ `K3` กลายเป็นคอขวดจริง

**ผลกระทบที่คาดการณ์ (สมมติฐาน ยังไม่ได้ benchmark):** ที่ `512K–1M` token ซึ่ง `K2` scale เชิงเส้น (`~21 ms` @ `262K`, คาดการณ์ `~46 ms` @ `1M` บน 8 ชั้น และสูงกว่า `4×–5×` บนโมเดล 32–40 ชั้น) หาก `MFA-0`/`MFA-1` ยืนยันว่า Background reuse `K = 4..8` step รักษาคุณภาพไว้ได้ ต้นทุน `K2` decode แบบ amortize อาจลดลง **~3×–6×** ขณะที่ยังเก็บ background representation ของ context เต็มไว้ใน softmax

## 2. การวางกรอบปัญหา: ทำลายกำแพง `K2` แบบ `O(T)` ที่ 512K–1M โดยไม่กลายเป็น Sparse

`SFA16` Phase 3 ชนะ dense `f16` / `q8_0` / `q4_0` อย่างชัดเจนที่ `131K–262K` บน `llama.cpp` และชนะ Pure Sparse Top-128 ด้วย `7.3×–31.9×` บน attention แบบ diffuse/เกิน budget อย่างไรก็ตาม `K2` ยังคงเป็น `O(T)` ต่อ token:

| Context `L` | `K2` 8 ชั้น (4070S) | `K3` (RAM) | `K4` (Merge) | คอขวดหลัก |
|---|---:|---:|---:|---|
| `131K` | `5.50–5.88 ms` | `0.13 ms` | `0.89 ms` | `K2` (~84% ของ core) |
| `262K` | `~11–20 ms` | `0.12 ms` | `1.03 ms` | `K2` (~90%+ ของ core) |
| `512K–1M` (คาดการณ์) | `~23–46+ ms` (8L) | `0.13 ms` (RAM) / `5–20 ms` (NVMe) | `~1.0 ms` | `K2` compute + NVMe `K3` |

คำถามเชิงประจักษ์ศูนย์กลางของ DKV-MFA v2.2 คือ:

> **DKV สามารถใช้ Background Shadow Accumulator ที่ cache ไว้ซ้ำได้อย่างปลอดภัยกี่ decode step (`Δstep = 1, 2, 4, 8`) ก่อนที่การรบกวนของ query จะทำให้คุณภาพ attention เสียหายและบังคับให้ต้อง refresh `K2` เต็มรูปแบบ?**

## 3. การกำหนดเชิงคณิตศาสตร์: LSE merge เทียบกับการประมาณ Background ที่ค้าง (stale)

ต้องรักษาความแตกต่างที่เข้มงวดไว้ทั้งในการออกแบบและการประเมิน:

1. **ความถูกต้องของ LSE Merge (เชิงพีชคณิต):** เมื่อกำหนดสองพาร์ทิชันที่ไม่ทับกัน (`Active` และ `Background = All \ Active`) การรวม `(m_act, l_act, O_act)` กับ `(m_bg, l_bg, O_bg)` ผ่านการ rescale แบบ online-softmax นั้น **ถูกต้องเชิงพีชคณิตเมื่อทั้งสองพาร์ทิชันถูกประเมินด้วย query เดียวกัน $q_t$**:
   - $m_{\text{new}} = \max(m_{\text{act}}, m_{\text{bg}})$
   - $l_{\text{new}} = l_{\text{act}} e^{m_{\text{act}} - m_{\text{new}}} + l_{\text{bg}} e^{m_{\text{bg}} - m_{\text{new}}}$
   - $O_{\text{new}} = \frac{l_{\text{act}} e^{m_{\text{act}} - m_{\text{new}}} O_{\text{act}} + l_{\text{bg}} e^{m_{\text{bg}} - m_{\text{new}}} O_{\text{bg}}}{l_{\text{new}}}$
2. **การประมาณ Background ที่ค้าง (เชิงตัวเลข):** ใน Fast Path step หนึ่ง `Active` ถูกประเมินด้วย **query ปัจจุบัน $q_t$** ขณะที่ `Background` `(m_bg, l_bg, O_bg)` ถูกประเมินด้วย **reference query $q_{\text{ref}}$** จาก Refresh Path ครั้งล่าสุด นี่คือ **การประมาณที่มีขอบเขต** อย่างชัดเจน ไม่ใช่ identity ที่แม่นตรง

### ทำไม cosine similarity เพียงอย่างเดียวจึงไม่พอ

การตรวจเพียง $\cos(q_t, q_{\text{ref}}) \ge \tau$ ไม่ปลอดภัยเชิงคณิตศาสตร์ด้วยสองเหตุผล:

- **ตาบอดต่อ norm / scale:** แม้เมื่อ $\cos(q_t, q_{\text{ref}}) = 1.0$ การเปลี่ยน $\|q_t\|_2$ เทียบกับ $\|q_{\text{ref}}\|_2$ จะเลื่อน scale ของทุก logit และ $m_{\text{bg}}$ ทำให้ weight การผสมแบบ exponential $e^{m_{\text{bg}} - m_{\text{new}}}$ ระหว่าง Active กับ Background บิดเบี้ยว
- **ความไวของ near-tie แบบ diffuse:** เมื่อหลายบล็อกพื้นหลังมี logit ที่ใกล้กันมาก การรบกวนเล็กน้อยใน $q_t - q_{\text{ref}}$ สามารถกระจาย weight ของ softmax ไปยังพื้นที่ background ใหม่ได้อย่างมีนัยสำคัญ

### Gate การรบกวน logit กรณีเลวร้ายที่สุด ($\epsilon_{\max}$) & ขอบเขตที่แน่นอนของมัน

ระหว่างแต่ละ Refresh Path `K2` บันทึก scalar หนึ่งค่าต่อ KV head เฉพาะบนพาร์ทิชัน background (ซึ่งตัด outlier ของ Sink/Anchor ที่อยู่ใน `Active` แล้วโดยธรรมชาติ):

$$K_{\max} = \max_{i \in \text{bg}} \|k_i\|_2$$

ในทุก Fast Path step GPU คำนวณในเวลา $O(D)$ (0 D2H sync) ตาม **ขอบเขตการรบกวน logit กรณีเลวร้ายที่สุดแบบ Cauchy–Schwarz**:

$$\epsilon_{\max}(t) = \frac{\|q_t - q_{\text{ref}}\|_2 \cdot K_{\max}}{\sqrt{d}}$$

- **สิ่งที่ $\epsilon_{\max}$ รับประกัน:** ตาม Cauchy–Schwarz ทุก logit พื้นหลังเดี่ยว $s_i = q \cdot k_i / \sqrt{d}$ เป็นไปตาม $|\Delta s_i| \le \epsilon_{\max}(t)$ ซึ่งครอบคลุม **ทั้งการหมุนเชิงทิศทางและการ scale ของ norm** ของ $q_t$
- **สิ่งที่ $\epsilon_{\max}$ ไม่ได้รับประกันด้วยตัวมันเอง:** มันจำกัดการเลื่อนของ logit **ไม่ใช่** ความคลาดเคลื่อนของ attention output สุดท้ายโดยตรง (`rel L2 < 2%` หรือ `cos > 0.95`) ในกรณีกระจายแบบ near-tie diffuse ความแม่นของ output ภายใต้ $\tau_{\epsilon}$ ที่กำหนดต้องตรวจสอบเชิงประจักษ์ใน `MFA-0` / `MFA-1`
- **นโยบาย outlier ของ $K_{\max}$:** บนโมเดลที่ไม่มี QK-Norm (เช่น `Llama-3.1-8B`) outlier ของ key norm ที่หลงเหลือใน `Background` สามารถทำให้ $K_{\max}$ พองขึ้นและกระตุ้นการ refresh บ่อยเกินไป `MFA-0` บันทึก key norm ที่ `max`, `P99` และ `P99.9` เพื่อวินิจฉัยความอนุรักษ์นิยม ขณะที่ safety gate ยังคงใช้ `max` (ไม่แทนที่ด้วย percentile ที่ทำให้คุณสมบัติกรณีเลวร้ายที่สุดเสียไปอย่างเงียบ ๆ)

## 4. โมเดลการทำงานที่ตั้งใจ

### Path A — Fast Path (Map-Guided Active + Cached Background)

ทำงานเมื่อ safety gate หลัก **ทั้งหมด** เป็นจริง:
1. การรบกวน logit กรณีเลวร้ายที่สุดอยู่ในขอบเขต: $\epsilon_{\max}(t) \le \tau_{\epsilon}$ (calibrate ใน `MFA-0`/`MFA-1`)
2. จำนวน step ตั้งแต่ Refresh Path ล่าสุด `< K_max` (เช่น `K_max ∈ {2, 4, 8}`)
3. safety net รองของ step ก่อนหน้า (`KV-ECC S2` logit margin `p1 - p2 >= delta`) ไม่ทำงาน

ขั้นตอนการทำงาน:
1. **Map lookup (อาศัยบน GPU):** อ่านรายการ Active Unit ที่ freeze ไว้ของ head (`sel_active` เช่น `128–256` unit จาก Refresh ล่าสุด + tail token ที่ต่อท้ายใหม่)
2. **Active Attention (ใหม่ด้วย $q_t$):** รัน `K3` (zero-copy gather `+4-bit` สำหรับกรณี miss) และ `K4` บน sink/tail `bf16` + Active unit แบบ 7-bit → ได้ `(m_act, l_act, O_act)` แบบ exact
3. **LSE Merge:** รวม `(m_act, l_act, O_act)` กับ `(m_bg, l_bg, O_bg)` ที่ cache ไว้ โดยใช้สูตร online-softmax ใน §3
4. **ไม่มีการสแกน `K2` เต็ม:** งาน KV ทั้งหมดใน step นี้คือ `O(sel_active + tail)` = **`O(1)` เมื่อเทียบกับความยาว context `L`**

**ขอบเขตของ `KV-ECC S1/S2` ระหว่าง Fast Path:** เพราะ `K2b` ถูกข้ามใน Fast Path step `S1` (`wsh`) จึง**ไม่** อัปเดตจนถึง Refresh Path ถัดไป `S2` (output margin `p1 - p2`) ยังรันทุก step แต่สามารถพลาด hallucination ที่มั่นใจสูงซึ่งเกิดจากการเปลี่ยนหัวข้อกะทันหันหรือการย้าย needle เข้าไปใน Background ที่ค้างได้ ดังนั้น **$\epsilon_{\max}(t)$ + `K_max` แบบอนุรักษ์นิยมคือ guard หลักของ Fast Path** ขณะที่ `S2` ทำหน้าที่เป็น fallback รองเท่านั้น

### Path B — Full Refresh Path (แบบ amortize หรือถูกกระตุ้นด้วย perturbation)

ทำงานเมื่อเงื่อนไขการ refresh **ข้อใดข้อหนึ่ง** เป็นจริง:
- ตัวนับ step ถึง `K_max` หรือ
- ขอบเขต perturbation $\epsilon_{\max}(t) > \tau_{\epsilon}$ หรือ
- safety net รอง (`KV-ECC S2` margin `p1 - p2 < delta`) ทำงานใน step $t-1$ หรือ
- เพิ่งเกิด 128-token encode boundary หรือ `dkv_rollback`

ขั้นตอนการทำงาน:
1. รันการสแกน **`K2` แบบ sequential coalesced ของ Phase 3 ที่ไม่ดัดแปลง** ครอบทุก `T` token (เส้นทาง DRAM `454–540 GB/s`)
2. แบ่งผลลัพธ์อย่างเข้มงวดเป็น:
   - **Active Set** (`top_sel` unit, ปรับเป็น 7-bit ผ่าน `K3`/`K4`) และ
   - **Background Shadow Accumulator** `(m_bg, l_bg, O_bg)` ที่ครอบ **เฉพาะ `All \ Active` อย่างเข้มงวด** (ไม่ทับซ้อน ไม่นับซ้ำ) บวก $K_{\max} = \max_{i \in \text{bg}} \|k_i\|_2$
3. เก็บ `q_ref = q_t`, `K_max` และ `(m_bg, l_bg, O_bg)` ไว้ใน per-head device state
4. อัปเดต **Realtime Attention Map** แบบ asynchronous จาก per-unit shadow mass ที่ `K2b` สังเกตได้

### Path C — Tier 2 NVMe & Async Pre-staging บน 40–64 ชั้น (ส่วนเสริมตั้งฉาก)

เมื่อ KV ล้นไปยัง Tier 2 NVMe (Phase 4b / `512K–1M+` / multi-slot) หรือ Stage C3 แสดง `K3 > 1.5 ms` บนโมเดล 40–64 ชั้น:
- อ่าน **ตาราง co-access / cross-layer transition** ของ Map ที่จุดเริ่มต้นของ layer $l$ (หรือ step $t$) เพื่อออกคำสั่ง async `io_uring` / Windows `IORING` อ่านจาก NVMe → Pinned RAM สำหรับ miss unit ที่ทำนายไว้ของ layer $l+1$ / step $t+1$
- รันพร้อมกันกับ compute ของ `K2` โดยไม่ดัดแปลง layout ของ VRAM tile แบบ sequential ของ `K2`

## 5. โมเดลข้อมูล Realtime Attention Map (อาศัยบน GPU, มีขอบเขต)

เก็บ Map ให้เล็กพอที่จะอยู่ใน VRAM ควบคู่กับ `dkv_dev_meta` ด้วย **0 D2H sync** บน hot path:

```cpp
struct DkvMapHeadState {
    // Reference query & key-norm bound at last full K2 refresh (for O(D) epsilon_max gate)
    half     q_ref[DKV_HEAD_DIM];
    float    bg_k_norm_max;             // max ||k_i||_2 over Background (All \ Active)
    uint32_t last_refresh_step;

    // Cached Background Shadow Accumulator (strictly All \ Active)
    float    m_bg;
    float    l_bg;
    float    O_bg[DKV_HEAD_DIM];

    // Bounded Active Unit Set frozen at last Refresh (reuses ring_units <= 512)
    uint32_t active_count;              // <= 512
    uint32_t active_unit_ids[512];
    float    active_ema_score[512];     // decayed attention mass (for NVMe pre-staging / analytics)
};
```

**ขนาดหน่วยความจำ:** ต่อ KV head `DkvMapHeadState` มีขนาด `< 6 KB` (`~24 KB/layer` สำหรับ 4 KV head, `< 1 MB` แม้ที่ 40 ชั้น)
**Co-Access Table แบบเลือกเปิดได้ (เฉพาะ Tier 2 NVMe):** เก็บใน host RAM ที่ granularity แบบบล็อกหยาบ (เช่น super-block 128 token) และอัปเดตแบบ asynchronous นอก critical path

## 6. ข้อกำหนดคงที่ด้านความถูกต้อง & สิ่งที่ไม่ใช่เป้าหมาย

### Hard invariants

1. **ไม่มีการนับซ้ำระหว่าง Active กับ Background:** ใน Fast Path step หนึ่ง Active Set ที่ `K4` ประเมินใหม่ **ต้องตรงกับชุด unit ที่ถูกตัดออกจาก `(m_bg, l_bg, O_bg)` อย่างแม่นตรง** ระหว่าง Refresh Path ล่าสุด (บวก token ที่ต่อท้ายใหม่ใน exact tail) หาก unit ใหม่ต้องถูกยกสถานะกลางช่วง ให้บังคับ Refresh Path แทนที่จะเพิ่มมันบน `O_bg` ที่ค้าง
2. **Exact fallback:** การตั้ง `K_max = 1` (หรือ `tau_epsilon = 0.0`) ทำให้ Refresh Path รันทุก step และต้อง **bit-identical** กับ `SFA16` ของ Phase 3
3. **ไม่มี Sparse Drop แอบแฝง:** ทุก unit ที่ไม่ active ยังคงถูกแทนอยู่ใน `(m_bg, l_bg, O_bg)` — diffuse mass ไม่เคยถูกทำให้เป็นศูนย์
4. **ความเข้ากันได้กับ CUDA Graph (0 D2H sync):** ทำอย่างใดอย่างหนึ่ง:
   - เก็บ **graph ที่ capture ไว้สองตัว** (`Graph_Fast` และ `Graph_Refresh`) เลือกด้วย step counter เบา ๆ / trigger ที่ flag ฝั่ง device หรือ
   - gate การทำงานของ `K2` ภายใน graph เดียวผ่าน CUDA conditional graph node (`cudaGraphConditionalHandle`, CUDA 12.4+ บน `sm_89`/`sm_120`)
5. **Rollback แบบ `O(1)` ที่แม่นตรง:** `dkv_rollback` ทำให้ `last_refresh_step` เป็นโมฆะ เพื่อให้ decode step ถัดไปบังคับ Refresh Path ที่สะอาด (`max abs diff = 0.000e+00`)

### สิ่งที่ไม่ใช่เป้าหมายอย่างชัดเจน

- การเรียงลำดับการอ่าน VRAM ภายใน `K2` ใหม่ (ทำให้ streaming แบบ sequential coalesced `540 GB/s` แตก)
- การขัดจังหวะ Phase 4 Stage A–D เพื่อทำ DKV-MFA ก่อนที่จะเก็บ traces `131K–1M` จริง
- การตัดหรือ evict บล็อก KVCache อย่างถาวรโดยอิงจากการไม่มีอยู่ใน Map

## 7. แผนการทดลองแบบแบ่งระยะ (เน้นหลักฐานก่อน)

### MFA-0: การศึกษา Offline เรื่อง Perturbation, ความเสถียรของ Background & Outlier (ไม่แก้ kernel)

ก่อนเขียน CUDA code ใด ๆ ให้ instrument `Qwen3.5-4B`, `Llama-3.1-8B` (ทดสอบ outlier แบบไม่มี QK-Norm), `Qwen3-14B` และ `Qwen2.5-7B-1M` โดยใช้ traces ของ Phase 4 บันทึก **ทุก metric ด้านล่างโดยแยกตาม `Δstep ∈ {1, 2, 4, 8, 16}` และตาม workload class** (Peaked Needle, Multi-Needle, Flat-Diffuse / RULER CWE, Abrupt Topic-Shift / Needle Relocation) — **ห้ามใช้ค่าเฉลี่ยระดับ dataset เดี่ยว ๆ**:

| Metric | คำถามที่ตอบได้ตรง ๆ |
|---|---|
| การกระจายของ `ε_max` (`p50 / p90 / p99`) | ขอบเขตแน่นพอจะให้ Fast-Path utilization สูงได้หรือไม่? |
| ความไวต่อ outlier ของ `K_max` (key norm `max` vs `P99` vs `P99.9`; `%` ของ bg ใกล้ `ε_max`) | key outlier พื้นหลังไม่กี่ตัวทำให้ `ε_max` อนุรักษ์นิยมเกินไปหรือไม่ (โดยเฉพาะเมื่อไม่มี QK-Norm)? |
| ความคลาดเคลื่อน softmax mass ของ Background (`Δw_bg`) | การแบ่ง softmax mass ระหว่าง Active กับ Background เปลี่ยนไปเท่าใดภายใต้ `(m_bg, l_bg)` ที่ค้าง? |
| ความคลาดเคลื่อน output ของ Background (`rel L2`, `cos`, `max abs`) | `O_bg(q_ref)` ที่ค้างเบี่ยงจาก `O_bg(q_t)` จริงเร็วแค่ไหนเมื่อ `Δstep` เพิ่มขึ้น? |
| การแยกย่อย error Pre-LSE vs Post-LSE | error ของ output สุดท้ายเกิดจาก Background ที่ค้าง หรือจาก Active / quantization / merge? |
| อัตราส่วนการมีส่วนร่วม Active / Background | พาร์ทิชันใดครอง error บนแต่ละ workload class? |
| การรอดของช่วง Refresh (`steps`) & Jaccard overlap ของ Top-128 | แต่ละ workload อยู่บน Fast Path ได้อย่างปลอดภัยกี่ decode step ติดกัน? |
| crossover ที่เปิดใช้งาน (`L_mfa_on` / `K2_ms_threshold`) | ที่ `L` ใดที่ net amortized speedup ของ MFA เกิน `≥ 15–20%` ต่อสถาปัตยกรรม และต้องคง MFA ไว้ OFF อย่างเข้มงวดที่ใด? |

**Deliverable การ crossover ที่เปิดใช้งาน (`L_mfa_on` / `K2_ms_threshold`):** หา threshold เปิดอัตโนมัติโดยตรงจาก Phase 4 Stage B (`8L` Gemma-3 Global, `32L` Llama-3.1-8B, `40L` Qwen3-14B) และ Stage D (`16K..1M` `curves-1m.csv`) ที่วัด slope ของ `K2_ms(L)` เทียบกับ `K3+K4_ms` เพราะต้นทุน `K2` scale ตาม `n_full_attn_layers × L` และ GPU DRAM bandwidth ไม่ใช่ token length ตายตัวค่าเดียวอย่าง `131K` ให้ calibrate เพื่อเปิด MFA เฉพาะเมื่อ net amortized speedup เกิน `≥ 15–20%` (เช่น ~`131K–262K` บน hybrid 8 ชั้น เทียบกับ ~`32K–65K` บน pure transformer 32–40 ชั้นบน L4) และคงสถานะ **OFF** อย่างเข้มงวด (`0` overhead, `SFA16` แบบ exact) ต่ำกว่า crossover เพื่อให้ context สั้นไม่ถดถอย

**Stop Rule แบบ Go / No-Go ที่เข้มงวดสำหรับ MFA-0:** หากความคลาดเคลื่อน output ของ Background Accumulator หลุด tolerance แล้วที่ `Δstep = 1..2` บน core reasoning workload **ห้ามพยายาม patch ด้วยการผ่อน threshold** ให้สรุปว่า accumulator reuse มีเพดานตามธรรมชาติบน workload เหล่านั้น หยุดการข้าม `K2` ของ Fast Path และจำกัด DKV-MFA ไว้ที่ **MFA-3 (Tier 2 NVMe Async Pre-staging)** เท่านั้น

### MFA-1: Quality Gate แบบ Offline Replay ตาม Step Distance & Workload (harness `phase1a`)

จำลอง Fast Path + Refresh ที่ gate ด้วย $\epsilon_{\max}$ บน held-out suite (`LongBench v2`, `RULER` สูงถึง `136K`, `multi-needle300`, `flat-diffuse`, `RULER CWE` และ prompt แบบ adversarial topic-shift / needle-relocation):

- กวาด `K_max ∈ {2, 4, 8}` และ threshold $\tau_{\epsilon}$ ที่ calibrate จาก MFA-0
- รายงาน **ตารางแยกย่อยตาม step-distance** (`Δstep = 1, 2, 4, 8`) ต่อ workload class แสดง `ΔKL`, `Top-1 flip`, `needle recall`, `bg_output_relL2` และ `fast_path_ratio_%`
- **เกณฑ์ผ่าน:**
  - `LongBench v2` Median KL ยังคง `≤ 1.10×` ของ `q8_0` (ดีกว่า `q4_0` อย่างชัดเจน)
  - ความแม่น free-running ของ `RULER` ยังคง `≥ 99%` (`0` needle collapse รวมถึง probe topic-shift / needle-relocation)
  - cosine ของ `flat-diffuse` / `RULER CWE` ยังคง `≥ 0.95` (ชนะ Pure Sparse อย่างชัดเจน)
  - `fast_path_ratio` ที่วัดได้ `≥ 60%` (มิฉะนั้น speedup แบบ amortize น้อยเกินไปที่จะคุ้มกับความซับซ้อนของ kernel ที่เพิ่ม)

### MFA-2: Prototype ใน `dkv_core` & Benchmark speedup บน long-context

Implement `DkvMapHeadState`, output แบบแบ่งพาร์ทิชัน `(m_bg, l_bg, O_bg)` + $K_{\max}$ ใน `K2`, การตรวจ $\epsilon_{\max}$ และ Fast-Path LSE merge ใน `K4` ภายใน `dkv_core` Benchmark บน `llama.cpp` ที่ `L ∈ {131K, 262K, 512K, 1M}`:

| Variant | คำอธิบาย |
|---|---|
| A | baseline `SFA16` Phase 3 (`K_max = 1`, `K2` เต็มทุก step) |
| B | `SFA16 + MFA` amortize แบบ Fixed-`K` (`K = 4`, ไม่มี perturbation gate) |
| C | `SFA16 + MFA` ที่ gate ด้วย $\epsilon_{\max}$ (`K_max = 8`, $\tau_{\epsilon}$ จาก MFA-1) |
| D | `SFA16 + MFA + KV-ECC` (gate $\epsilon_{\max}$ + safety net `S2` + `Guard`) |

**เป้าหมาย:** ลด latency ของ `K2` แบบ amortize ที่ `262K–1M` ลง **≥ 2.5×** โดย delta คุณภาพ `≤ 2%` เทียบ Variant A และไม่ถดถอยบน prompt แบบ adversarial topic-shift / needle-relocation

### MFA-3: Tier 2 NVMe Async Pre-staging (กระตุ้นเมื่อ Tier 2 NVMe พร้อม)

เพิ่ม Map แบบ co-access / cross-layer ฝั่ง host เพื่อ pre-stage บล็อก refine `+4-bit` จาก NVMe → Pinned RAM ผ่าน `io_uring` / Windows `IORING` ล่วงหน้าก่อน `K3` วัดการลดลงของ NVMe miss stall (`ms/tok`) และอัตรา prefetch ที่เสียเปล่า

## 8. ความเสี่ยงหลัก & การบรรเทา

| ความเสี่ยง | เหตุที่สำคัญ | การบรรเทา |
|---|---|---|
| Background ที่ค้างเบี่ยงเบนแม้ `ε_max` เล็ก | logit แบบ near-tie diffuse สามารถเลื่อนการกระจาย softmax ภายใต้การเปลี่ยน logit เล็กน้อย | วัด Background mass & output error โดยตรงต่อ `Δstep = 1, 2, 4, 8` (pre/post LSE) ใน MFA-0; hard stop rule หาก `Δstep = 1..2` ล้มเหลว |
| `K_max` ถูกครองด้วย key-norm outlier | key ที่ norm ใหญ่ไม่กี่ตัว (โดยเฉพาะเมื่อไม่มี QK-Norm) บังคับ refresh บ่อยเกินไป | คำนวณ `K_max` เฉพาะบน `All \ Active` (ตัด Sink outlier); log `max / P99 / P99.9` ใน MFA-0 โดยไม่ทำให้ safety gate อ่อนลง |
| Active Set ที่ freeze ไว้พลาด needle relocation | attention ย้ายไปยังบล็อกเย็นกลางช่วง ขณะที่ `S1` ถูกหยุดบน Fast Path | gate หลัก `ε_max` + `K_max` แบบอนุรักษ์นิยม + fallback `S2`; ชุดทดสอบ needle-relocation & topic-shift ชัดเจนใน MFA-0/MFA-1 |
| การนับซ้ำใน softmax | unit ของ Active & Background ที่ทับซ้อนทำให้ weight attention เสีย | แบ่งพาร์ทิชัน `All \ Active` อย่างเข้มงวดตอน Refresh; บังคับ Refresh หาก Active Set เปลี่ยนกลางช่วง |
| ความแตกต่างราย head ใน CUDA Graph | head ต่าง ๆ ที่อยากได้ Refresh กับ Fast Path ต่างกันทำให้ graph ที่ uniform แตก | เริ่มด้วย gate ระดับ layer/step (`refresh ทุก head หาก head ใดเกิน tau_epsilon`) หรือ CUDA 12.4 conditional graph node |
| Overhead เกินผลประหยัดที่ `L` สั้น | ที่ `L ≤ 65K`, `K2` อยู่ที่ `< 6 ms` แล้ว | crossover ที่ขับด้วยข้อมูล calibrate จาก Phase 4 Stage B+D (`K2_ms(L)` / `n_full_attn_layers × L`); เปิด MFA อัตโนมัติเฉพาะเหนือ crossover ของ net-speedup `≥ 15–20%` ที่วัดได้ และคง MFA ไว้ OFF อย่างเข้มงวดต่ำกว่านั้น (ไม่มีการช้าลงที่ short context) |

## 9. ลำดับเทียบกับ Phase 4

**ห้าม** ขัดจังหวะ Phase 4 Stage A–D เพื่อทำ DKV-MFA ให้รัน **MFA-0** เป็น pass การวิเคราะห์ offline ที่เสี่ยงศูนย์ **โดยใช้ traces จริงและ output `curves-1m` ที่เก็บใน Phase 4** แล้ว gate MFA-1/MFA-2 อย่างเข้มงวดบนเส้นโค้ง Background Error ที่วัดได้จาก `Δstep = 1, 2, 4, 8` และ gate MFA-3 บน Stage C3 (`K3` @ 32–40 ชั้น) + Tier 2 NVMe เส้นโค้ง latency ของ Phase 4 Stage B + D ยังล็อก crossover การเปิดใช้งาน MFA (`L_mfa_on` / `K2_ms_threshold`) ต่อสถาปัตยกรรมอย่างแม่นตรงก่อนที่งาน kernel ของ `MFA-2` จะเริ่มขึ้น
