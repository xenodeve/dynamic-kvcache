# Phase 4 — Cross-Architecture Adapter Generalization & Colab L4 Multi-Family Benchmark — Plan

<!-- lang:en -->

**Date:** 2026-12-08
**Tracking issue:** [#168](https://github.com/xenodeve/dynamic-kvcache/issues/168)
**Status:** `LIVING`
**Branch:** `docs/phase4-cross-arch-l4-plan`
**Predecessors:** Phase 0/1/2/3 engine work (PRs #160, #162, #164, #165), `SFA16` held-out confirmation (#147), ADR 0003 (primary prototype engine = `llama.cpp`; [`../../adr/0003-primary-prototype-engine-llamacpp.md`](../../adr/0003-primary-prototype-engine-llamacpp.md)).

**Hardware target:** **Colab NVIDIA L4 (24 GB VRAM, `sm_89` Ada, ~53 GB System RAM)**, account **`colab-b`**
(balance **107.43 CU**; the four accounts `a/b/c/d` hold **238.64 CU** in total, about **115-130 L4 hours** at the
measured ~2.0 CU/hr). This plan follows [`../../agents/colab.md`](../../agents/colab.md) §1.1 (simulate first, one packed
session, stop the VM when the last stage ends) and §1.3 (what this PC can run is run here first). **Every kernel and adapter
change is built and verified on the local RTX 4070 SUPER (`sm_89`, 12 GB) at 0 CU before any VM opens.** Colab carries only
the live multi-model measurements the PC cannot run.

**Goal:** prove `SFA16` generalizes from one point in model space (`Qwen3.5-4B`, `D=256`, `GQA=4`, 8 full-attention layers)
to the four attention families that matter for adoption — larger GQA, `D=128`, no QK-Norm, SWA+Global hybrids, logit softcap,
and 40-64 full-attention layers — and measure both the accuracy and the 24 GB-VRAM value proposition on a Colab L4 in **one**
session.

**Architecture of the work:**
1. **Stage A (0 CU):** generalize `dkv_core/` and the `llama.cpp` adapter on the PC; pass `SELFTEST` and `STRESS` across all
   target geometries.
2. **Stage B (one L4 session):** the 4-model cross-architecture matrix, smallest model first.
3. **Stage C (same session, or Phase 4b):** multi-slot, multi-needle plus long-context PPL, the 40-64 layer PCIe roofline,
   and real-model rollback/fork.
4. **Phase 4b (optional):** MoE and native-sparse/MXFP4 stretch models.

---

## 0. Scope and non-goals

**In scope**
- `head_dim ∈ {128, 256}` and GQA `G = n_q / n_kv ∈ {1..8}` in `dkv_core/`.
- Optional attention logit softcapping, `cap * tanhf(s / cap)`.
- Interception of **only** Global Full-Attention layers on SWA+Global hybrids; SWA layers stay on the native `llama.cpp` ring.
- Four-model matrix on one L4, plus the Stage C tests.
- Pre-registered pass gates and a hard CU stop rule.

**Out of scope for this plan**
- NVMe Tier 2 / 512K-1M+ overflow, 4-bit aligned format, and state restore (separate Phase 4 slices).
- MoE and native-sparse/MXFP4 are named only as Phase 4b stretch, not as a gate.
- Any pooling of results across cards or accounts. The 4070 SUPER and the L4 are different cards with different labels
  even though both are `sm_89` (`docs/agents/colab.md` §1.10, §1.13).

**Label discipline.** Every number carries its label: `model · GGUF quant · D / G · softcap · card · build`. The L4
results are `… · L4 24 GB sm_89 · <build>` and are never compared as if they were 4070 SUPER runs.

---

## 1. Hardware and compute-unit budget

| Item | Value | Source |
|---|---|---|
| Local card (Stage A) | RTX 4070 SUPER, `sm_89`, 12 GB | this PC |
| Colab card (Stage B/C) | NVIDIA L4, 24 GB, `sm_89`, ~53 GB system RAM | `docs/agents/colab.md` |
| Account | `colab-b` (nobody else's results are read) | `docs/agents/colab.md` §1.13 |
| Balance | **107.43 CU** on `colab-b`; **238.64 CU** total across `a/b/c/d` (~115-130 L4 h) | developer, 2026-12-08 |
| L4 rate | ~**2.0 CU/hr** (estimate; the live rate is read from `colab usage` before the VM opens) | `docs/agents/colab.md` §1.9 |
| Session estimate | **~2.5-3.0 h** wall, **~5-6 CU**; **hard cap 7 CU** | this plan |

**Pre-session rule (colab.md §1.16).** Read the balance and tell the developer before opening the VM. Dry-run every stage
command on the PC. Open **one** VM, build once, reuse the binaries, pull results as each stage ends, and **stop the VM
immediately after the last stage** (colab.md §1.1). An idle VM burns units no test gets.

---

## 2. Stage A — Local PC prerequisite (0 CU, RTX 4070 SUPER `sm_89`)

Stage A is a hard prerequisite. No VM opens until every item below passes locally.

### A1. `dkv_core/`: template `head_dim ∈ {128, 256}`
- Make the head dimension a compile-time template parameter, keeping the Tensor-Core
  `mma.sync.aligned.m16n8k16` path optimal on both sizes.
- **16 MMAs on `D=128`** versus **32 MMAs on `D=256`** per unit; both are `sm_89`.
- The existing `D=256` `Qwen3.5-4B` path must stay byte-identical to Phases 1-3 when the template is instantiated at 256.

### A2. `dkv_core/`: generalize the GQA ratio `G = n_q / n_kv ∈ {1..8}`
- Support `G=2` (Gemma-3-12B), `G=4` (Llama-3.1-8B, Qwen3.5-4B), `G=5` (Qwen3-14B), and `G=8` (Qwen3-32B).
- The MMA result has 8 columns: **use residual columns 4-7 for `G` at most 4**, and add the **split/packed pass for
  `G=5..8`** (keys reused across more query heads without a second materialisation of the K tile).
- `G=1` (MHA) is the degenerate case; `G=8` is the worst case for the packed pass.

### A3. `dkv_core/`: optional Logit Softcapping
- Add an opt-in `f_logit_softcap` path computing **`cap * tanhf(s / cap)`** on the attention scores, with `cap=0` (or
  unset) meaning the current exact path and **no added cost**.
- Keep the exact ordering: softcap is applied to the same raw score the dense path uses; the coarse-summary `+ ln(P)` term
  stays outside `tanh` where the design requires it (`docs/ERRATA.md` DKV-06).
- **Evidence note (carried into this plan).** `docs/ERRATA.md` DKV-06 records that **Gemma-3 has no attention softcap**; it
  replaced Gemma-2's soft-capping with QK-Norm (arXiv 2503.19786 §2). The softcap plumbing is still required (Gemma-2 and
  future softcap models), and it is exercised in Stage A by the synthetic `(D=256, G=2, softcap=50.0)` geometry. On the
  Gemma-3-12B run the adapter must pass whatever `f_logit_softcap` the model metadata actually reports (expected `0`), and
  the report states the value it read rather than assuming 50.0.

### A4. `llama.cpp` adapter: `dkv-adapter.cu` + `llama-graph.cpp`
- Remove the hardcoded guard `n_kv=4 / n_q=16 / D=256`.
- **Intercept only Global Full-Attention layers on SWA+Global hybrids.** SWA layers stay on native `llama.cpp` ring
  attention and must show **zero** DKV interceptions (counted, asserted in the report).
- Pass `f_logit_softcap` through to `dkv_core`; pass the real `n_kv`, `n_q`, and `head_dim` per layer.
- When `LLAMA_DKV_SFA16` is unset, the dense modes must be untouched: the Phase 3 regression smoke must remain
  **bit-identical** to dense f32-KV.

### A5. Local gate before Colab (all must pass)
| Geometry | `D` | `G` | `softcap` | Gate |
|---|---|---|---|---|
| Llama-3.1 / Qwen3.5 | 128 | 4 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |
| Qwen3-14B | 128 | 5 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |
| Qwen3-32B | 128 | 8 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |
| synthetic softcap | 256 | 2 | 50.0 | `SELFTEST: PASS`, `STRESS: PASS` |
| Gemma-style | 256 | 4 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |

Also required: the Qwen3.5-4B regression smoke is byte-identical to Phase 3, and the SWA-counter check is 0. If any row
fails, fix locally and re-run; **no Colab VM opens on a failed local gate.**

---

## 3. Stage B — 4-model cross-architecture matrix (ONE Colab L4 24 GB session, ~4-6 CU)

**Execution order = cheapest and most likely to stop the rest first:** Llama-3.1-8B → Qwen3-14B → Gemma-3-12B → Qwen3-32B.
If the largest model cannot fit, the three smaller results still stand. Build the `sm_89` binary once and reuse it.

| # | Model | GGUF `Q4_K_M` | Layers | `D` | `n_kv` | `n_q` | `G` | Norms / layout | Why it is in the matrix |
|---|---|---|---|---|---|---|---|---|---|
| B1 | **Qwen3-14B** | ~9 GiB | 40 Full-Attn | 128 | 8 | 40 | 5 | QK-Norm | `5x` heavier KV than Qwen3.5-4B; `f16` KV 20 GiB OOMs at 131K, `q4_0` 5.6 GiB, `SFA16` ~4.3 GiB |
| B2 | **Llama-3.1-8B-Instruct** | ~4.9 GiB | 32 Full-Attn | 128 | 8 | 32 | 4 | **no QK-Norm** | classic massive-outlier family: tests KVarN rotation **without** QK-Norm |
| B3 | **Gemma-3-12B-IT** | ~7.3 GiB | 40 SWA (1024) + 8 Global | 256 | 8 | 16 | 2 | QK-Norm (+ softcap plumbing, see A3) | **Sparse/SWA-trained vs Full-Attention**: measures whether SWA models concentrate attention differently (`wsh`, ring-hit rate, recall, PPL) |
| B4 | **Qwen3-32B** | ~19.8 GiB | 64 Full-Attn | 128 | 8 | 64 | 8 | QK-Norm | **killer use case on 24 GB**: ~4 GiB left where both `f16` (16 GiB) and `q4_0` (4.5 GiB) OOM at 65K while `SFA16` (~3.4 GiB) fits; stresses 64-layer PCIe miss traffic (~10-16 MB/tok, 8x Qwen3.5-4B) |

### Per-model measurements (pre-registered, same session)
1. VRAM peak and KV breakdown at 4K / 16K / 32K / 65K, and at 131K where the model fits.
2. Decode tok/s and prefill tok/s for `SFA16` vs dense `f16` / `q8_0` / `q4_0` at the same context.
3. Byte-identical smoke: `Graph ON == Graph OFF == dense f32-KV`.
4. Single needle at ≥50% depth, plus one multi-needle set (see C2).
5. Long-context PPL for the four KV modes.
6. Long-context needle/PPL at the **longest context that fits all four modes**, then at the longest context that fits
   `SFA16` (the OOM-where-dense-OOMs row).

### B3's comparison (the scientific core)
Gemma-3-12B is the only matrix model trained with mixed SWA+Global attention. The run compares:
- `wsh` (attention-mass concentration) on Global layers, Global-layer ring-hit rate, and recall on the same probes used
  for the Full-Attention models;
- long-context PPL and multi-needle recall under `SFA16` vs dense `q4_0` / `f16`;
- the report answers directly: **do SWA-trained models show different attention concentration under `SFA16` than
  Full-Attention models?** If yes, the adapter's per-architecture defaults must reflect it; if no, the same defaults carry.

---

## 4. Stage C — additional high-value tests (same L4 session, or Phase 4b)

### C1. Multi-slot concurrency (`-np 4..8`) on the 24 GB L4
Measure how many concurrent long-context slots fit and sustain decode on the L4, and prove the claim that `SFA16` serves
**2x-4x more concurrent long-context slots per GPU** than dense KV. This is the MIP capacity argument, not a single-slot
speed claim. Record per-slot tok/s, total tok/s, VRAM, and where the server refuses to start (that refusal is a finding).

### C2. Multi-needle (4-8 simultaneous needles) + long-context PPL
Compare `f16 / q8_0 / q4_0 / SFA16` across:
- Sparse/SWA: **Gemma-3-12B**;
- Full-Attention: **Qwen3-14B** and **Llama-3.1-8B**.
Use 4-8 needles placed at distinct depths; report per-needle recall, the count of needles lost that dense `q4_0` keeps, and
PPL at identical context and prompt.

### C3. 40-64 layer PCIe zero-copy gather roofline
Measure K3 miss latency at **40 full-attention layers (Qwen3-14B, Gemma-3 Global set)** and **64 layers (Qwen3-32B)**.
Record MB/tok and ms/tok attributable to the zero-copy gather. **Decision output:** whether CPU Partial Attention fallback
is needed on 40-64 layer models, or whether PCIe still has headroom.

### C4. Real-model multi-turn `O(1)` rollback / fork consistency
On a real model, run **append → rollback → fork** across turn boundaries and verify:
- **0 stale summary/posting IDs** after rollback;
- exact parity of the forked continuation against the dense reference (max abs diff target `0.000e+00` as in Phase 3);
- no recurrent-state drift on the hybrid models.

### C5. Phase 4b optional stretch (not a gate)
- **MoE:** `Qwen3-30B-A3B` — VRAM pressure for hot experts, does `SFA16` leave room for expert routing on 24 GB?
- **Native-sparse / MXFP4:** `GPT-OSS-20B` and `Mistral-Small-24B` — does the adapter's rotation and precision logic hold
  on a native-sparse or MXFP4 checkpoint?

---

## 5. Pre-registered pass gates

These are fixed before the run. The report states pass/fail per gate, per model, with its label.

| # | Gate | Pass condition |
|---|---|---|
| G1 | Smoke parity | `Graph ON == Graph OFF == dense f32-KV`, byte-identical (SHA-256) per model |
| G2 | Single-needle recall | **100%** at ≥50% depth on every model/context that fits |
| G3 | Multi-needle recall | No needle lost that dense `q4_0` keeps; per-needle recall reported |
| G4 | VRAM | `SFA16` peak **< dense `q4_0`** at the same context (and always `< f16`) |
| G5 | Decode speed | `SFA16` tok/s **≥ dense `q4_0`** and **≥ dense `f16`** at the longest context both fit |
| G6 | Zero OOM where dense OOMs | Completes at the context where `f16` and `q4_0` OOM (Qwen3-32B @65K; Qwen3-14B `f16` @131K) |
| G7 | Long-context PPL | `ΔPPL(SFA16 − f16) ≤ ΔPPL(q4_0 − f16)` **and** `PPL(SFA16) ≤ PPL(q4_0)` at each context |
| G8 | Rollback / fork | max abs diff `0.000e+00`; **0 stale IDs** |
| G9 | SWA isolation | 0 SWA-layer interceptions on Gemma-3; dense modes untouched when `LLAMA_DKV_SFA16` is unset |

A gate that fails is reported as failed, with the model and context. No gate is moved after seeing data. If any of G1, G8,
or G9 fails, the run stops and the result goes back to Stage A — the later models are not measured on a broken adapter.

---

## 6. CU budget and stop rules

| Stage | Estimated wall | Estimated CU |
|---|---|---|
| VM start + `sm_89` build + model downloads | ~0.5 h | ~1.0 CU |
| B1 Llama-3.1-8B | ~0.3 h | ~0.6 CU |
| B2 Qwen3-14B | ~0.4 h | ~0.8 CU |
| B3 Gemma-3-12B | ~0.4 h | ~0.8 CU |
| B4 Qwen3-32B | ~0.6 h | ~1.2 CU |
| C1-C4 (same session) | ~0.6-1.0 h | ~1.2-2.0 CU |
| **Total** | **~2.5-3.0 h** | **~5-6 CU** |

- **Hard cap: 7 CU or 3.5 h**, whichever comes first. The driver's own deadline is
  `min(max_minutes, max_cu / live_rate)` less a margin (colab.md §1.6).
- **Hard stop rule:** stop the VM **immediately** after the last stage, pull every report/log first, and record the final
  balance. An idle VM burns units no test gets.
- Only **107.43 CU** on `colab-b` is available to this plan; the other accounts are not touched. If a stage would exceed
  the cap, cut at the last completed stage and report what was measured.
- The rate is read from `colab usage` while the VM is active, not assumed at 2.0 CU/hr; the report records the measured
  rate and the actual units.

---

## 7. Deliverables

1. **Report** at `docs/reports/2026-12-08-phase4-cross-arch-colab-l4.md` (written after the run; the path is named here,
   not linked, because it does not exist yet). Parts: header/labels, Stage A gate table, per-model tables, Stage C,
   pass/fail per gate, CU actuals, honest limits.
2. **Ledger:** the Phase 4 row in [`docs/OPEN-WORK-LEDGER.md`](../../OPEN-WORK-LEDGER.md) moves from 🟢 plan to measured.
3. **Synced docs** after measurement: `README.md`, `CONTEXT.md`, `PRODUCT.md`, `docs/benchmarks.md`, and
   `docs/dynamic-precision-attention.md`, in the same PR as the report.
4. **Raw artifacts:** per-model `llama-bench` logs, needle/PPL JSON, VRAM logs, and the PCIe roofline CSV, pulled before
   the VM stops.

---

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| L4 24 GB cannot fit Qwen3-32B + KV | Stage order puts it last; earlier results stand; `SFA16` target ~3.4 GiB KV @65K leaves ~4 GiB |
| L4 decode is bandwidth-bound and slower than the 4070 SUPER | Different card label, never pooled; the claim is VRAM fit and per-card parity, not the 4070 SUPER's tok/s |
| Gemma-3 SWA interception touches a local layer | G9 counter + smoke; SWA layers remain on native ring |
| Logit-softcap assumption is wrong for Gemma-3 | A3 evidence note; report the metadata value actually read (expected 0) |
| A dense mode regresses when the adapter is active | G9 byte-identical dense-mode smoke when `LLAMA_DKV_SFA16` is unset |
| CU overrun | 7 CU / 3.5 h hard cap, live rate, stop at last completed stage |
| Adapter works on synthetic geometry but not a real model | Stage A gate uses the real GGUF paths where possible, and Stage B starts with the smallest real model |

---

## 9. Definition of done

- Stage A: all five geometries pass `SELFTEST` + `STRESS` locally at 0 CU, plus the byte-identical regression and the
  0-SWA-interception check.
- Stage B: the four-model matrix runs in **one** L4 session, results pulled, VM stopped, gates G1-G9 reported per model.
- Stage C: C1-C4 measured or explicitly deferred with a reason; C5 named as Phase 4b.
- Report, ledger, and synced docs merged with labels and CU actuals.
- The final balance on `colab-b` is recorded, and no VM is left running.

---

# แผน Phase 4 — ขยาย Adapter ข้ามสถาปัตยกรรม & Benchmark หลายตระกูลบน Colab L4

<!-- lang:th -->

**วันที่:** 2026-12-08
**Tracking issue:** [#168](https://github.com/xenodeve/dynamic-kvcache/issues/168)
**สถานะ:** `LIVING`
**branch:** `docs/phase4-cross-arch-l4-plan`
**งานก่อนหน้า:** engine Phase 0/1/2/3 (PR #160, #162, #164, #165), การยืนยัน `SFA16` บนชุด held-out (#147), ADR 0003
(engine หลักสำหรับ prototype = `llama.cpp`; [`../../adr/0003-primary-prototype-engine-llamacpp.md`](../../adr/0003-primary-prototype-engine-llamacpp.md))

**ฮาร์ดแวร์เป้าหมาย:** **Colab NVIDIA L4 (24 GB VRAM, `sm_89` Ada, System RAM ~53 GB)** บัญชี **`colab-b`**
(ยอดคงเหลือ **107.43 CU**; ทั้งสี่บัญชี `a/b/c/d` รวม **238.64 CU** ประมาณ **115-130 ชั่วโมง L4** ที่อัตราวัดได้ ~2.0 CU/ชม.)
แผนนี้ทำตาม [`../../agents/colab.md`](../../agents/colab.md) §1.1 (จำลองก่อน, ใช้ session เดียวแบบอัดแน่น, หยุด VM เมื่อสเตจ
สุดท้ายจบ) และ §1.3 (งานที่เครื่องนี้ทำได้ ให้ทำที่นี่ก่อน) **การแก้ kernel และ adapter ทุกจุดต้อง build และ verify บน
RTX 4070 SUPER (`sm_89`, 12 GB) ในเครื่องก่อน ที่ 0 CU** Colab รับเฉพาะการวัดหลายโมเดลแบบ live ที่เครื่องนี้ทำไม่ได้

**เป้าหมาย:** พิสูจน์ว่า `SFA16` ขยายจากจุดเดียวใน model space (`Qwen3.5-4B`, `D=256`, `GQA=4`, 8 ชั้น full-attention)
ไปยังสี่ตระกูล attention ที่สำคัญต่อการนำไปใช้ — GQA ใหญ่ขึ้น, `D=128`, ไม่มี QK-Norm, hybrid SWA+Global, logit softcap
และ 40-64 ชั้น full-attention — พร้อมวัดทั้งความแม่นยำและคุณค่าของ VRAM 24 GB บน Colab L4 ใน **session เดียว**

**โครงสร้างงาน:**
1. **Stage A (0 CU):** ขยาย `dkv_core/` และ adapter ของ `llama.cpp` บนเครื่อง PC; ผ่าน `SELFTEST` และ `STRESS` ทุก geometry
2. **Stage B (L4 session เดียว):** ชุดทดสอบ 4 โมเดลข้ามสถาปัตยกรรม โดยเริ่มจากโมเดลเล็กสุด
3. **Stage C (session เดียวกัน หรือ Phase 4b):** multi-slot, multi-needle + long-context PPL, PCIe roofline 40-64 ชั้น
   และ rollback/fork บนโมเดลจริง
4. **Phase 4b (ทางเลือก):** โมเดล MoE และ native-sparse/MXFP4 แบบ stretch

---

## 0. ขอบเขต และสิ่งที่ไม่ทำ

**อยู่ในขอบเขต**
- `head_dim ∈ {128, 256}` และ GQA `G = n_q / n_kv ∈ {1..8}` ใน `dkv_core/`
- Logit softcapping แบบเลือกเปิดได้ `cap * tanhf(s / cap)`
- ดักเฉพาะชั้น Global Full-Attention ใน hybrid SWA+Global; ชั้น SWA ปล่อยให้ `llama.cpp` ring ทำงานตามเดิม
- ชุดทดสอบ 4 โมเดลบน L4 หนึ่ง session พร้อมการทดสอบ Stage C
- ด่านผ่าน (pass gate) ที่ลงทะเบียนล่วงหน้า และกฎหยุด CU แบบแข็ง

**ไม่อยู่ในขอบเขตของแผนนี้**
- NVMe Tier 2 / 512K-1M+ overflow, รูปแบบ 4-bit aligned และ state restore (แยกเป็น slice ของ Phase 4)
- MoE และ native-sparse/MXFP4 เป็นเพียง stretch ของ Phase 4b ไม่ใช่ gate
- ห้ามรวมผลข้ามการ์ดหรือข้ามบัญชี การ์ด 4070 SUPER กับ L4 เป็นคนละการ์ด คนละ label แม้ทั้งคู่จะเป็น `sm_89`
  (`docs/agents/colab.md` §1.10, §1.13)

**วินัยของ label** ทุกตัวเลขต้องมี label: `โมเดล · GGUF quant · D / G · softcap · การ์ด · build` ผลจาก L4 คือ
`… · L4 24 GB sm_89 · <build>` และห้ามนำไปเทียบเหมือนเป็นผลของ 4070 SUPER

---

## 1. ฮาร์ดแวร์และงบประมาณ compute unit

| รายการ | ค่า | ที่มา |
|---|---|---|
| การ์ดในเครื่อง (Stage A) | RTX 4070 SUPER, `sm_89`, 12 GB | เครื่องนี้ |
| การ์ด Colab (Stage B/C) | NVIDIA L4, 24 GB, `sm_89`, system RAM ~53 GB | `docs/agents/colab.md` |
| บัญชี | `colab-b` (ไม่อ่านผลของบัญชีอื่น) | `docs/agents/colab.md` §1.13 |
| ยอดคงเหลือ | **107.43 CU** บน `colab-b`; รวม **238.64 CU** ทั้ง `a/b/c/d` (~115-130 ชม. L4) | developer, 2026-12-08 |
| อัตรา L4 | ~**2.0 CU/ชม.** (ประมาณ; อัตราจริงอ่านจาก `colab usage` ก่อนเปิด VM) | `docs/agents/colab.md` §1.9 |
| ประมาณการ session | **~2.5-3.0 ชม.** เวลาจริง, **~5-6 CU**; **เพดานแข็ง 7 CU** | แผนนี้ |

**กฎก่อนเปิด session (colab.md §1.16)** อ่านยอดคงเหลือและแจ้ง developer ก่อนเปิด VM, dry-run ทุกคำสั่งของทุกสเตจบน PC,
เปิด VM **ครั้งเดียว**, build ครั้งเดียวแล้วใช้ binary ซ้ำ, ดึงผลเมื่อจบแต่ละสเตจ และ **หยุด VM ทันทีเมื่อสเตจสุดท้ายจบ**
(colab.md §1.1) VM ที่ว่างเปล่าเผา CU ที่ไม่มี test ไหนได้ประโยชน์

---

## 2. Stage A — ข้อกำหนดเบื้องต้นบนเครื่อง PC (0 CU, RTX 4070 SUPER `sm_89`)

Stage A เป็นข้อกำหนดแข็ง ห้ามเปิด VM จนกว่าทุกข้อจะผ่านในเครื่อง

### A1. `dkv_core/`: template `head_dim ∈ {128, 256}`
- ทำให้ head dimension เป็น template parameter ตั้งแต่ compile-time โดยคงเส้นทาง Tensor-Core
  `mma.sync.aligned.m16n8k16` ให้เหมาะที่สุดทั้งสองขนาด
- **16 MMA บน `D=128`** เทียบกับ **32 MMA บน `D=256`** ต่อ unit; ทั้งคู่เป็น `sm_89`
- เส้นทาง `D=256` ของ `Qwen3.5-4B` ต้องยัง byte-identical กับ Phase 1-3 เมื่อ instantiate template ที่ 256

### A2. `dkv_core/`: ขยาย GQA ratio `G = n_q / n_kv ∈ {1..8}`
- รองรับ `G=2` (Gemma-3-12B), `G=4` (Llama-3.1-8B, Qwen3.5-4B), `G=5` (Qwen3-14B) และ `G=8` (Qwen3-32B)
- ผลของ MMA มี 8 คอลัมน์: **ใช้ residual columns 4-7 เมื่อ `G` ไม่เกิน 4** และเพิ่ม **split/packed pass สำหรับ `G=5..8`**
  (ใช้ K ซ้ำข้าม query head มากขึ้นโดยไม่ต้อง materialise K tile ใหม่)
- `G=1` (MHA) เป็นกรณี degenerate; `G=8` เป็นกรณีแย่สุดของ packed pass

### A3. `dkv_core/`: Logit Softcapping แบบเลือกเปิดได้
- เพิ่มเส้นทาง `f_logit_softcap` แบบ opt-in คำนวณ **`cap * tanhf(s / cap)`** บน attention score โดย `cap=0` (หรือไม่ตั้ง)
  หมายถึงใช้เส้นทาง exact เดิมและ **ไม่มีค่าใช้จ่ายเพิ่ม**
- คงลำดับ exact: softcap ใช้กับ raw score ตัวเดียวกับที่ dense path ใช้; พจน์ `+ ln(P)` ของ coarse summary ยังอยู่นอก `tanh`
  ตามที่ design กำหนด (`docs/ERRATA.md` DKV-06)
- **หมายเหตุเชิงหลักฐาน (นำเข้าแผนนี้).** `docs/ERRATA.md` DKV-06 บันทึกว่า **Gemma-3 ไม่มี attention softcap**;
  มันแทน soft-capping ของ Gemma-2 ด้วย QK-Norm (arXiv 2503.19786 §2) แต่ยังต้องมี softcap plumbing เพราะรองรับ Gemma-2
  และโมเดล softcap ในอนาคต และมันถูกทดสอบใน Stage A ด้วย geometry สังเคราะห์ `(D=256, G=2, softcap=50.0)`
  ส่วนการรัน Gemma-3-12B adapter ต้องส่งค่าที่ metadata ของโมเดลรายงานจริง (คาดว่า `0`) และรายงานต้องระบุค่าที่อ่านได้
  ไม่ใช่สมมติเป็น 50.0

### A4. adapter ของ `llama.cpp`: `dkv-adapter.cu` + `llama-graph.cpp`
- ลบ guard ที่ hardcode `n_kv=4 / n_q=16 / D=256`
- **ดักเฉพาะชั้น Global Full-Attention ใน hybrid SWA+Global** ชั้น SWA อยู่ใน native `llama.cpp` ring ตามเดิม และต้องมี
  **ศูนย์** การดักของ DKV (นับและ assert ในรายงาน)
- ส่ง `f_logit_softcap` ต่อไปยัง `dkv_core`; ส่ง `n_kv`, `n_q` และ `head_dim` จริงต่อชั้น
- เมื่อไม่ตั้ง `LLAMA_DKV_SFA16` โหมด dense ต้องไม่ถูกแตะ: smoke regression ของ Phase 3 ต้องยัง **bit-identical** กับ dense f32-KV

### A5. ด่านในเครื่องก่อน Colab (ต้องผ่านทุกข้อ)
| Geometry | `D` | `G` | `softcap` | ด่าน |
|---|---|---|---|---|
| Llama-3.1 / Qwen3.5 | 128 | 4 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |
| Qwen3-14B | 128 | 5 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |
| Qwen3-32B | 128 | 8 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |
| softcap สังเคราะห์ | 256 | 2 | 50.0 | `SELFTEST: PASS`, `STRESS: PASS` |
| สไตล์ Gemma | 256 | 4 | 0 | `SELFTEST: PASS`, `STRESS: PASS` |

ต้องเพิ่มอีก: smoke regression ของ Qwen3.5-4B ต้อง byte-identical กับ Phase 3 และตัวนับ SWA ต้องเป็น 0 ถ้าแถวไหนไม่ผ่าน
ให้แก้ในเครื่องแล้วรันใหม่; **ห้ามเปิด VM Colab เมื่อด่านในเครื่องยังไม่ผ่าน**

---

## 3. Stage B — ชุดทดสอบ 4 โมเดลข้ามสถาปัตยกรรม (Colab L4 24 GB หนึ่ง session, ~4-6 CU)

**ลำดับการรัน = ถูกสุดและหยุดส่วนที่เหลือได้ก่อน:** Llama-3.1-8B → Qwen3-14B → Gemma-3-12B → Qwen3-32B
ถ้าโมเดลใหญ่สุดใส่ไม่ได้ ผลของสามโมเดลเล็กยังใช้ได้ Build binary `sm_89` ครั้งเดียวแล้วใช้ซ้ำ

| # | โมเดล | GGUF `Q4_K_M` | ชั้น | `D` | `n_kv` | `n_q` | `G` | Norms / layout | เหตุผลที่อยู่ในชุด |
|---|---|---|---|---|---|---|---|---|---|
| B1 | **Qwen3-14B** | ~9 GiB | 40 Full-Attn | 128 | 8 | 40 | 5 | QK-Norm | KV หนักกว่า Qwen3.5-4B `5x`; `f16` KV 20 GiB OOM ที่ 131K, `q4_0` 5.6 GiB, `SFA16` ~4.3 GiB |
| B2 | **Llama-3.1-8B-Instruct** | ~4.9 GiB | 32 Full-Attn | 128 | 8 | 32 | 4 | **ไม่มี QK-Norm** | ตระกูล massive-outlier คลาสสิก: ทดสอบ KVarN rotation **โดยไม่มี** QK-Norm |
| B3 | **Gemma-3-12B-IT** | ~7.3 GiB | 40 SWA (1024) + 8 Global | 256 | 8 | 16 | 2 | QK-Norm (+ softcap plumbing, ดู A3) | **Sparse/SWA-trained vs Full-Attention**: วัดว่าโมเดล SWA กระจุก attention ต่างออกไปหรือไม่ (`wsh`, ring-hit rate, recall, PPL) |
| B4 | **Qwen3-32B** | ~19.8 GiB | 64 Full-Attn | 128 | 8 | 64 | 8 | QK-Norm | **killer use case บน 24 GB**: เหลือ ~4 GiB โดยทั้ง `f16` (16 GiB) และ `q4_0` (4.5 GiB) OOM ที่ 65K แต่ `SFA16` (~3.4 GiB) ใส่ได้; ทดสอบ miss traffic PCIe 64 ชั้น (~10-16 MB/tok, 8x ของ Qwen3.5-4B) |

### การวัดต่อโมเดล (ลงทะเบียนล่วงหน้า, session เดียวกัน)
1. VRAM peak และ KV breakdown ที่ 4K / 16K / 32K / 65K และที่ 131K ในกรณีที่โมเดลใส่ได้
2. Decode tok/s และ prefill tok/s ของ `SFA16` เทียบ dense `f16` / `q8_0` / `q4_0` ที่ context เดียวกัน
3. Smoke แบบ byte-identical: `Graph ON == Graph OFF == dense f32-KV`
4. Single needle ที่ความลึก ≥50% พร้อมชุด multi-needle (ดู C2)
5. Long-context PPL ของทั้งสี่โหมด KV
6. Needle/PPL ที่ **context ยาวสุดที่ทั้งสี่โหมดใส่ได้** แล้วจึงวัดที่ context ยาวสุดที่ `SFA16` ใส่ได้ (แถว OOM-where-dense-OOMs)

### การเปรียบเทียบของ B3 (แกนวิทยาศาสตร์)
Gemma-3-12B เป็นโมเดลเดียวในชุดที่ฝึกด้วย mixed SWA+Global attention การรันจะเทียบ:
- `wsh` (การกระจุกของ attention mass) บนชั้น Global, ring-hit rate ของชั้น Global และ recall บน probe ชุดเดียวกับโมเดล
  Full-Attention
- long-context PPL และ multi-needle recall ภายใต้ `SFA16` เทียบ dense `q4_0` / `f16`
- รายงานต้องตอบตรง ๆ ว่า **โมเดลที่ฝึกแบบ SWA แสดงการกระจุกของ attention ภายใต้ `SFA16` ต่างจากโมเดล Full-Attention
  หรือไม่?** ถ้าต่าง ค่า default ต่อสถาปัตยกรรมของ adapter ต้องสะท้อนความต่างนั้น; ถ้าไม่ต่าง ค่า default เดียวกันใช้ได้

---

## 4. Stage C — การทดสอบเพิ่มเติมที่มีคุณค่าสูง (session เดียวกัน หรือ Phase 4b)

### C1. Multi-slot concurrency (`-np 4..8`) บน L4 24 GB
วัดว่ามีกี่ slot ที่ context ยาวพร้อมกันและ decode ได้ต่อเนื่องบน L4 และพิสูจน์ข้ออ้างว่า `SFA16` ให้
**slot long-context พร้อมกันมากกว่า dense KV 2x-4x ต่อ GPU** นี่คือข้อโต้แย้งเรื่อง capacity ของ MIP ไม่ใช่ข้ออ้าง
ความเร็ว single-slot บันทึก tok/s ต่อ slot, tok/s รวม, VRAM และจุดที่ server เริ่มไม่ยอมสตาร์ท (การปฏิเสธนั้นคือ finding)

### C2. Multi-needle (4-8 เข็มพร้อมกัน) + long-context PPL
เทียบ `f16 / q8_0 / q4_0 / SFA16` ข้าม:
- Sparse/SWA: **Gemma-3-12B**
- Full-Attention: **Qwen3-14B** และ **Llama-3.1-8B**
ใช้ 4-8 เข็มที่ความลึกต่างกัน; รายงาน recall ต่อเข็ม, จำนวนเข็มที่หายแต่ dense `q4_0` ยังเก็บได้ และ PPL ที่ context
กับ prompt เดียวกัน

### C3. PCIe zero-copy gather roofline 40-64 ชั้น
วัด K3 miss latency ที่ **40 ชั้น full-attention (Qwen3-14B, ชุด Global ของ Gemma-3)** และ **64 ชั้น (Qwen3-32B)**
บันทึก MB/tok และ ms/tok ที่เกิดจาก zero-copy gather **ผลลัพธ์เพื่อตัดสินใจ:** ต้องมี CPU Partial Attention fallback
บนโมเดล 40-64 ชั้นหรือไม่ หรือ PCIe ยังมี headroom

### C4. ความสอดคล้องของ `O(1)` rollback / fork บนโมเดลจริง
บนโมเดลจริง รัน **append → rollback → fork** ข้ามเทิร์น และตรวจ:
- **0 stale summary/posting IDs** หลัง rollback
- fork ที่ต่อออกมาตรงกับ dense reference ทุกประการ (เป้า max abs diff `0.000e+00` เหมือน Phase 3)
- ไม่มี recurrent-state drift บนโมเดล hybrid

### C5. Phase 4b stretch (ทางเลือก, ไม่ใช่ gate)
- **MoE:** `Qwen3-30B-A3B` — แรงกดดัน VRAM จาก hot experts, `SFA16` เหลือที่ให้ expert routing บน 24 GB หรือไม่?
- **Native-sparse / MXFP4:** `GPT-OSS-20B` และ `Mistral-Small-24B` — ตรรกะ rotation และ precision ของ adapter ยังใช้ได้
  กับ checkpoint native-sparse หรือ MXFP4 หรือไม่?

---

## 5. ด่านผ่านที่ลงทะเบียนล่วงหน้า

ค่าต่อไปนี้ถูกกำหนดก่อนรัน รายงานต้องระบุ pass/fail ต่อ gate ต่อโมเดล พร้อม label

| # | ด่าน | เงื่อนไขผ่าน |
|---|---|---|
| G1 | Smoke parity | `Graph ON == Graph OFF == dense f32-KV` byte-identical (SHA-256) ต่อโมเดล |
| G2 | Single-needle recall | **100%** ที่ความลึก ≥50% ทุกโมเดล/context ที่ใส่ได้ |
| G3 | Multi-needle recall | ไม่มีเข็มที่หายซึ่ง dense `q4_0` ยังเก็บได้; รายงาน recall ต่อเข็ม |
| G4 | VRAM | `SFA16` peak **< dense `q4_0`** ที่ context เดียวกัน (และน้อยกว่า `f16` เสมอ) |
| G5 | Decode speed | `SFA16` tok/s **≥ dense `q4_0`** และ **≥ dense `f16`** ที่ context ยาวสุดที่ทั้งคู่ใส่ได้ |
| G6 | Zero OOM where dense OOMs | รันจบที่ context ที่ `f16` และ `q4_0` OOM (Qwen3-32B @65K; Qwen3-14B `f16` @131K) |
| G7 | Long-context PPL | `ΔPPL(SFA16 − f16) ≤ ΔPPL(q4_0 − f16)` **และ** `PPL(SFA16) ≤ PPL(q4_0)` ทุก context |
| G8 | Rollback / fork | max abs diff `0.000e+00`; **0 stale IDs** |
| G9 | SWA isolation | 0 การดักชั้น SWA บน Gemma-3; โหมด dense ไม่ถูกแตะเมื่อไม่ตั้ง `LLAMA_DKV_SFA16` |

gate ใดล้มเหลวให้รายงานว่าล้มเหลว พร้อมโมเดลและ context ห้ามเลื่อน gate หลังเห็นข้อมูล ถ้า G1, G8 หรือ G9 ตัวใดตัวหนึ่ง
ล้มเหลว ให้หยุดการรันและส่งผลกลับไป Stage A — ห้ามวัดโมเดลถัดไปบน adapter ที่พัง

---

## 6. งบ CU และกฎการหยุด

| สเตจ | เวลาจริงประมาณ | CU ประมาณ |
|---|---|---|
| เปิด VM + build `sm_89` + ดาวน์โหลดโมเดล | ~0.5 ชม. | ~1.0 CU |
| B1 Llama-3.1-8B | ~0.3 ชม. | ~0.6 CU |
| B2 Qwen3-14B | ~0.4 ชม. | ~0.8 CU |
| B3 Gemma-3-12B | ~0.4 ชม. | ~0.8 CU |
| B4 Qwen3-32B | ~0.6 ชม. | ~1.2 CU |
| C1-C4 (session เดียวกัน) | ~0.6-1.0 ชม. | ~1.2-2.0 CU |
| **รวม** | **~2.5-3.0 ชม.** | **~5-6 CU** |

- **เพดานแข็ง: 7 CU หรือ 3.5 ชม.** แล้วแต่ค่าใดถึงก่อน deadline ของ driver คือ
  `min(max_minutes, max_cu / rate ที่วัดได้)` ลบ margin (colab.md §1.6)
- **กฎหยุดแข็ง:** หยุด VM **ทันที** หลังสเตจสุดท้าย ดึง report/log ให้ครบก่อน แล้วบันทึกยอดคงเหลือสุดท้าย
  VM ที่ว่างเปล่าเผา CU ที่ไม่มี test ไหนได้ประโยชน์
- แผนนี้ใช้ได้เฉพาะ **107.43 CU** บน `colab-b`; ไม่แตะบัญชีอื่น ถ้าสเตจใดจะเกินเพดาน ให้ตัดที่สเตจที่เสร็จล่าสุด
  และรายงานสิ่งที่วัดได้
- อัตราคิด CU อ่านจาก `colab usage` ขณะ VM ทำงาน ไม่ใช่สมมติ 2.0 CU/ชม.; รายงานต้องบันทึกอัตราที่วัดได้และ CU จริง

---

## 7. สิ่งที่ส่งมอบ

1. **รายงาน** ที่ `docs/reports/2026-12-08-phase4-cross-arch-colab-l4.md` (เขียนหลังรัน; ระบุ path ไว้ตรงนี้ ไม่ได้ link
   เพราะยังไม่มีไฟล์) ประกอบด้วย: header/label, ตาราง gate ของ Stage A, ตารางต่อโมเดล, Stage C, pass/fail ต่อ gate,
   CU จริง และข้อจำกัดตามตรง
2. **Ledger:** แถว Phase 4 ใน [`docs/OPEN-WORK-LEDGER.md`](../../OPEN-WORK-LEDGER.md) เปลี่ยนจาก 🟢 แผน เป็น วัดแล้ว
3. **Docs ที่ sync หลังวัด:** `README.md`, `CONTEXT.md`, `PRODUCT.md`, `docs/benchmarks.md` และ
   `docs/dynamic-precision-attention.md` ใน PR เดียวกับรายงาน
4. **Artifact ดิบ:** log `llama-bench` ต่อโมเดล, JSON ของ needle/PPL, log VRAM และ CSV ของ PCIe roofline ดึงออกมาก่อน
   VM หยุด

---

## 8. ความเสี่ยงและการรับมือ

| ความเสี่ยง | การรับมือ |
|---|---|
| L4 24 GB ใส่ Qwen3-32B + KV ไม่ได้ | จัดลำดับไว้ท้ายสุด; ผลก่อนหน้ายังใช้ได้; เป้า `SFA16` ~3.4 GiB KV @65K เหลือ ~4 GiB |
| L4 decode ติด bandwidth และช้ากว่า 4070 SUPER | คนละ label ห้ามรวม; ข้ออ้างคือ VRAM ที่ใส่ได้และ parity ต่อการ์ด ไม่ใช่ tok/s ของ 4070 SUPER |
| การดัก SWA ของ Gemma-3 ไปโดน layer local | ตัวนับ G9 + smoke; ชั้น SWA อยู่บน native ring |
| สมมติฐาน logit softcap ของ Gemma-3 ผิด | หมายเหตุหลักฐาน A3; รายงานค่าที่อ่านจาก metadata จริง (คาดว่า 0) |
| โหมด dense ถอยหลังเมื่อ adapter ทำงาน | smoke byte-identical ของ dense mode เมื่อไม่ตั้ง `LLAMA_DKV_SFA16` (G9) |
| ใช้ CU เกิน | เพดานแข็ง 7 CU / 3.5 ชม., อัตราจริง, หยุดที่สเตจที่เสร็จล่าสุด |
| Adapter ผ่าน geometry สังเคราะห์แต่ไม่ผ่านโมเดลจริง | ด่าน Stage A ใช้ path GGUF จริงเท่าที่ทำได้ และ Stage B เริ่มจากโมเดลจริงที่เล็กสุด |

---

## 9. นิยามของ "เสร็จ"

- Stage A: ทั้งห้า geometry ผ่าน `SELFTEST` + `STRESS` ในเครื่องที่ 0 CU พร้อม regression byte-identical และการตรวจ
  0 การดัก SWA
- Stage B: ชุด 4 โมเดลรันใน L4 **session เดียว**, ดึงผลแล้ว, หยุด VM แล้ว, รายงาน gate G1-G9 ต่อโมเดล
- Stage C: C1-C4 วัดครบหรือเลื่อนออกอย่างชัดเจนพร้อมเหตุผล; C5 ระบุเป็น Phase 4b
- รายงาน, ledger และ docs ที่ sync ถูก merge พร้อม label และ CU จริง
- บันทึกยอดคงเหลือสุดท้ายบน `colab-b` และไม่มี VM ถูกทิ้งไว้ให้ทำงาน
