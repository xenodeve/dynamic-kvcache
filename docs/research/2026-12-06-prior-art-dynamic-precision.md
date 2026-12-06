# Prior Art & DKV Relationship Map: Dynamic Precision Attention (2026-12-06; expanded 2026-12-07)

<!-- lang:en -->

**Status:** SNAPSHOT (updated after `#132` and `#147`). Consolidates the 2026-12-06 ~80-method prior-art sweep (`#119`) and the RFC v3.0 reference list (`docs/master-plan.md` §7), mapping every related paper/family directly to how **DKV (`SFA16`)** builds on, improves, diverges from, or pruned it.

> **Citation discipline:** Only papers marked `PDF` / `HTML` were read in their method text during the 2026-12-06 sweep; entries marked `title/abstract` or `unverified (#46)` are listed for completeness and must be read in full before detailed technical citation.

---

## 1. Exact Pattern Matches — Dynamic Precision Attention

All four methods below share the full pattern: every token is attended in one softmax; a low-bit copy stays resident in VRAM; each decode step upgrades the query's top tokens from a lower tier (or deeper bit-planes).

| Method | Date | Core mechanism | How DKV (`SFA16`) relates to it | Read |
| :--- | :---: | :--- | :--- | :---: |
| **StrataFlux** ([arXiv:2611.08363](https://arxiv.org/abs/2611.08363)) | 2026-11 | Current-query selection on resident 2–3-bit KVarN keys (max over GQA heads, top 1/128 groups/KV head); nested `+4/+4` refinement from RAM or SSD; late miss stays low-bit while background read fills cache; joint 2-bit Weight + KV. | **Closest prior art.** DKV adopts the nested `+4`-bit RAM refinement and KVarN base (`SFA16`), but: (1) StrataFlux's 2/2 (`SF22`) failed our `q8_0` KL gate (`2.33 > 1.5` in `#132`), while DKV's `SFA16` (KVarN 3/3 + 16-token units + ring `C=64`) passed held-out at `KL/E2 = 1.016`, `VRAM = 24.56%`, `VRAM+RAM = 49.20%` (`#147`); (2) DKV avoids late-miss KL loss (`+13%` in `#131`) via in-step zero-copy GPU gather (`0.39 ms` on PCIe 4.0 x4 PCH); (3) DKV stays KV-only (weight quantization is outside DKV's scope). | PDF |
| **SpeCache** ([arXiv:2503.16163](https://arxiv.org/abs/2503.16163), ICML'25) | 2025-03 | 1–2-bit KIVI resident in VRAM + full 16-bit KV copy in CPU RAM; swaps top-64 tokens to FP16 in one softmax using a speculative next token 1 step ahead. | **Same attention pattern**, but SpeCache keeps a full 16-bit copy in RAM (total memory `> 100%` of bf16). DKV `SFA16` stores only nested `+4` bits in RAM (`VRAM + RAM = 49.20%`, smaller than dense `q8_0`) and uses the exact current query rather than a speculative token. | PDF |
| **ReadKV** ([arXiv:2610.11245](https://arxiv.org/abs/2610.11245)) | 2026-10 | Current-query adaptive bit-depth per key channel and value token over progressive nested bit-planes in VRAM; tiering only speculated. | **Same progressive bit-plane idea**, but ReadKV operates strictly inside VRAM. DKV splits the bit-planes across VRAM (3-bit) and Host RAM (`+4` bit) with measured PCIe fetch latency (`0.39 ms` on x4 PCH). | HTML (partial) |
| **QAQ** ([arXiv:2403.04643](https://arxiv.org/abs/2403.04643)) | 2024-03 | Quality-adaptive K/V bit allocation using max of last 5 attention scores; re-quantises from an unquantised CPU copy (no transfer measured). | **Early precursor** to dynamic K/V precision, but uses lagged 5-step history (not current query), keeps an unquantised CPU copy (`> 100%` total memory), and does not measure host-to-GPU transfer. | PDF |

---

## 2. Quantization Foundations (Directly Inside or Benchmarked by DKV)

| Method | Core mechanism | How DKV (`SFA16`) relates to it | Read |
| :--- | :--- | :--- | :---: |
| **KVarN** (Huawei-CSL, vLLM/SGLang backend) | Hadamard rotation + dual-scaling variance normalization for low-bit KV quantization. | **Directly adopted as `SFA16`'s base quantizer** (3-bit KVarN shadow in VRAM + nested `+4`-bit refinement in RAM = 7-bit effective, matching `q8_0` KL on 75–130K traces in `#132`/`#147`). | method / code |
| **KIVI** | Asymmetric 2-bit per-channel K + per-token V quantization with a small recent FP16 buffer. | **Tested and superseded in DKV.** KIVI-style `kivi2` / `k3v3` shadows powered DKV's earlier `A9–A16R` arms (`#103–#147`); `SFA16` (KVarN 3/3 + nested `+4`) beat `A16R` (`k3v3` + 5-bit residual) on all three `#147` tie-break criteria (`mem_total`, raw refine IO, VRAM). | method |
| **`llama.cpp` `q8_0` / `q4_0`** | Block-32 uniform KV quantization (`8.5` bits/val for `q8_0`, `4.5` bits/val for `q4_0`). | **Primary reference baselines (`E2` / `E3`)** across all DKV gates: `SFA16` matches `q8_0` KL (`1.016×`) at lower VRAM than `q4_0` (`24.56% < 28.125%`) and lower total memory than `q8_0` (`49.20% < 53.125%`). | code |

---

## 3. Sparse Paging, Offload & Prefetch Systems (RFC Heritage & Phase 0/2)

All methods in this group **drop non-selected tokens (sparse attention)** at decode time, even when they offload or prefetch from RAM.

| Method | Core mechanism | How DKV (`SFA16` / RFC v3.0) relates to it | Read |
| :--- | :--- | :--- | :---: |
| **Quest** ([arXiv:2406.10774](https://arxiv.org/abs/2406.10774)) | Query-aware min/max page bounding-box scoring (`K_min`/`K_max`) to select top-`M` pages. | **Origin of DKV's RFC Axis 1 bounding-box design (`E5–E7`).** Phase -1A (`#48`/`#99`) proved dropping unselected pages (even with Foveated Summary) loses to `q4_0`; DKV therefore shifted from sparse Quest-style paging to Dynamic Precision Attention (`A16`/`SFA16`). | method |
| **ShadowKV** ([arXiv:2410.21465](https://arxiv.org/abs/2410.21465)) | Low-rank SVD K cache on GPU + offloaded V cache in CPU RAM; sparse top-k attention. | **Inspired DKV's tiered VRAM-shadow + RAM-refine split**, but ShadowKV is sparse at attention time and offloads full V. DKV attends 100% of tokens via 3-bit K/V shadow and fetches only `+4`-bit refinement for misses. | method |
| **InfiniGen** ([arXiv:2406.19707](https://arxiv.org/abs/2406.19707)) | Stores 16-bit KV in CPU RAM and speculatively prefetches important tokens across layers. | **Related offload/prefetch line**, but keeps full 16-bit KV in RAM and drops unselected tokens. DKV eliminates the 16-bit copy (`49.20%` total memory) and fetches misses in-step via zero-copy gather (`0.39 ms`). | method |
| **ArkVale** ([NeurIPS'24](https://openreview.net/pdf?id=4oAt5L4lYe)) | Recallable paged KV eviction with bounding-volume selection so evicted pages can be recalled. | **Shared principle ("never permanently delete KV")**, reflected in DKV's Delta-Page Ring Buffer and `O(1)` Epoch-Stamped Rollback; unlike ArkVale, DKV keeps a 3-bit shadow of every token in VRAM. | method |
| **SlackTier** ([arXiv:2611.13413](https://arxiv.org/html/2611.13413v1)) | Per-layer prefetch deadline and exposure modeling for NVMe KV offloading. | **Phase 2 reference** for scheduling NVMe prefetch when RAM overflows (multi-slot / 512K+); not needed in Phase 1 because `SFA16`'s `+4`-bit refine store fits in RAM. | method |
| **Other sparse offload / token-block selection:** `OmniKV`, `PQCache`, `InfLLM`, `FreeKV`, `CLO`, `TailorKV`, `YAKV`, `AsyncTLS`, `ScoutAttention`, `DualDecoder`, `SparseServe`, `HCAttention`, `Fathom`, `FlashOffloading` | Various sparse top-k token/block selection and CPU-GPU offload/prefetch strategies. | **Divergent family (sparse):** all omit unselected tokens from softmax, whereas DKV keeps every token visible through its 3-bit resident shadow. | survey (2026-12-06) |

---

## 4. SSD / Flash Tier & Active Lookup Systems (Phase 2 Tier 3 Reference)

| Method | Core mechanism | How DKV relates to it | Read |
| :--- | :--- | :--- | :---: |
| **`KVSwap`, `LeoAM`, `SolidAttention`, `KVDrive`, `Janus`, `SPLASH`** | Offload KV caches to NVMe SSD / flash tiers with sparse selection or paging. | **Phase 2 Tier 3 reference.** DKV measured NVMe read latency (`#126`/`#127` on WD_BLACK SN850X: p50 `4.69 ms`, p95 `9.54–28.2 ms`) and proved Phase 1 `SFA16` does **not** need SSD (`VRAM + RAM = 49.20%`). SSD remains a Phase 2 overflow/paused-session tier. | survey (2026-12-06) |
| **Qwen3.8-Flash-Next Engram / PLE on NVMe** (external benchmark relayed in `#41`) | High-QD (`io_uring`, QD=512) NVMe lookup table for `t = 0` token-ID N-gram embeddings with minimal decode slowdown. | **Phase 2 inspiration** (logged in `docs/OPEN-WORK-LEDGER.md`): informs high-QD Direct-I/O (`io_uring` / Windows `IORING`) and write-once sequential flush for paused/overflow tiers, while confirming per-step scans must stay in VRAM/RAM, never SSD. | unverified (`#46`) |

---

## 5. Summary-Rest & Sampling-Rest Approximations (Tested & Pruned in Phase -1A)

| Family & Methods | Core mechanism | How DKV relates to it | Read |
| :--- | :--- | :--- | :---: |
| **Summary-rest:** `i-clustered attention (2020)`, `MRA`, `SparQ`, `RetroInfer`, `Multipole Attention`, `CompKV`, `PQ-HSA`, `RefineKV` | Attend exact top-k tokens and approximate all remaining tokens with cluster/page summaries (centroids). | **Tested and pruned in DKV.** DKV's early Phase -1A arms (`E4–E7` with Foveated Summary `(K_mean, V_mean)`) tested this exact idea and **lost to dense `q4_0`** (`#48`/`#99`). Replacing coarse summaries with a per-token 3-bit shadow (`A16`/`SFA16`) is what closed the gap to `q8_0`. | survey (2026-12-06) |
| **Sampling-rest:** `HyperAttention`, `MagicPIG`, `vAttention`, `VerKV`, `SANTA` | Estimate the attention contribution of unselected tokens via importance/LSH sampling. | **Alternative to resident shadow**; not adopted because sampling adds variance and hardware irregularity compared to DKV's deterministic 3-bit KVarN shadow. | survey (2026-12-06) |

---

## 6. Static / Periodic Mixed-Precision & Dynamic-in-VRAM-Only

| Family & Methods | Core mechanism | How DKV relates to it | Read |
| :--- | :--- | :--- | :---: |
| **Static per-token mixed-precision:** `MiKV` (2024-02), `KVQuant`, `IntactKV`, `SKVQ`, `GEAR`, `Cocktail`, `HyQuant`, `SemKV`, `BreadthKV`, `Don't Waste Bits` | Keep every token at low-bit, but fix each token's precision permanently at prefill or insertion time. | **Cannot adapt to sudden query/topic shifts.** Once a token is demoted at prefill/insertion, a later query cannot upgrade it. DKV re-selects which tokens get 7-bit precision **every decode step** from the current query. | survey (2026-12-06) |
| **Periodic mixed-precision:** `ZipCache`, `MixKVQ`, `QEvict` | Re-allocate token precision periodically rather than on every decode step. | **Lags behind per-step query shifts**; DKV selects every step directly from the resident 3-bit shadow. | survey (2026-12-06) |
| **Dynamic in VRAM only:** `AlignedKV` (2024-09), `ReadKV` (2026-10) | Truncate/adapt bit reads per query, but keep the full high-precision copy resident in VRAM. | **Saves memory bandwidth, not VRAM capacity.** DKV's primary goal is freeing VRAM for model weights (`24.56%` VRAM), so the `+4`-bit refinement lives in Host RAM, not VRAM. | survey (2026-12-06) |

---

## 7. Attention Sinks, Head/Layer Budgets & Optional RFC Candidates

| Family & Methods | Core mechanism | How DKV relates to it | Read |
| :--- | :--- | :--- | :---: |
| **StreamingLLM** & **Massive Activations in LLMs** (Sun et al.) | Attention sinks (initial tokens) and mid-context massive-`K` outlier tokens anchor the Softmax denominator. | **Directly adopted:** DKV pins the first `64` sink tokens in `bf16` in VRAM; `Mid-Context Massive-Key Sink Pinning` remains an evidence-gated RFC v3.0 `[C]` candidate. | unverified (`#46`) |
| **PyramidKV**, **DuoAttention**, **Ada-KV**, **RazorAttention** | Per-layer pyramid budgets and per-KV-head / retrieval-head specialization. | **Per-KV-head granularity adopted** in `A16`/`SFA16` (16-token units per KV head, 128 units/head); `Pyramid Per-Layer Budget` stays an evidence-gated `[C]` candidate. | unverified (`#46`) |
| **EliteKV**, **TidalDecode**, **R-KV**, **Vegas**, **SSV** | RoPE frequency selection, periodic cache correction, reasoning-aware allocation, verification-guided sparse reuse. | **RFC v2.7–v3.0 `[C]` candidates** (not in Phase -1A core; require measured gaps and full reading under `#46` before adoption). | unverified (`#46`) |

---

## 8. Where DKV (`SFA16`) Stands & Explicit Trade-offs / Scope Boundaries (2026-12-07)

### Proven strengths (`#132`, `#147`)
1. **Held-out Pareto point (`#147`, 18 rows, `75–130K`, `Qwen3.5-4B` hybrid):** `SFA16` achieved **`KL / E2 = 1.016`** (`q8_0`-grade), **`KL / E3 = 0.126`** (`18/18` wins vs `q4_0`), **`VRAM max = 24.56%`** (incl. scale metadata, strictly below `q4_0`'s `28.125%`), and **`VRAM + RAM = 49.20%`** (below `q8_0`'s `53.125%`, `0%` SSD).
2. **In-step zero-copy RAM fetch (`#132` speed microbenchmark):** **`0.391 ms` (p50) / `0.473 ms` (p99)** for ~486 scattered unit misses (`1.99 MB/token`) on an **RTX 5060 Ti over chipset-routed PCIe 4.0 x4 (ASUS TUF GAMING B760M-PLUS WIFI, B760 PCH, `7.0 GB/s` contiguous H2D)** — avoiding StrataFlux's late-miss KL penalty (`+13%` in `#131`) without needing PCIe x16 or SSD.

### Explicit trade-offs & scope boundaries
1. **VRAM vs StrataFlux `SF22`/`SF33` (deliberate, high-value trade-off):** `SF22` (`~15.0%`) and `SF33` (`~21.2%` before metadata) use less VRAM than `SFA16` (`24.56%` incl. metadata, `W_recent = 1,024`, ring `C = 64`). Spending ~3–9% extra VRAM buys `q8_0`-grade KL (`1.016` vs `SF22`'s `2.33`) and keeps miss traffic low enough for in-step RAM fetch (`0.39 ms`), while remaining strictly below `q4_0` (`28.125%`) on every row.
2. **Two-pass vs one-pass (`q4_0` / `KIVI`) (deliberate, high-value trade-off):** `SFA16` runs two stages per step (3-bit score → `+4`-bit refine on ~2% of tokens) to buy ~8× lower KL than `q4_0` at lower VRAM, with total VRAM bytes read across both passes still under half of dense `q8_0` *(end-to-end `tok/s` remains to be measured in `Strata-xeno`)*.
3. **KV-only scope vs StrataFlux's joint Weight+KV quantization (outside DKV's R&D scope):** Weight quantization is explicitly outside DKV's scope so DKV composes cleanly with any host-engine weight format (e.g., NVFP4 W4A8 in `Strata-xeno`).

<!-- lang:end -->

---

<!-- lang:th -->

## ภาษาไทย — แผนที่งานวิจัยที่เกี่ยวข้องทั้งหมดและความเชื่อมโยงกับ DKV (`SFA16`)

**สถานะ:** SNAPSHOT (อัปเดตหลัง `#132` และ `#147`, 2026-12-07) รวมผลการค้นงานก่อนหน้า ~80 งาน (`#119`) และรายการอ้างอิงทั้งหมดใน RFC v3.0 (`docs/master-plan.md` §7) พร้อมระบุให้ชัดว่าแต่ละกลุ่ม/แต่ละงาน **เกี่ยวข้องกับ DKV อย่างไร** (ต่อยอด, ชนะ, แตกต่าง, หรือทดสอบแล้วตัดออก)

### 1. 4 งานที่ตรงรูปแบบ Dynamic Precision Attention 100%

| งานวิจัย | ปี | แกนหลักของวิธี | ความเกี่ยวข้องกับ DKV (`SFA16`) |
| :--- | :---: | :--- | :--- |
| **StrataFlux** ([arXiv:2611.08363](https://arxiv.org/abs/2611.08363)) | 2026-11 | เลือกด้วย query ปัจจุบันบน KVarN 2–3 bit + ดึง nested `+4/+4` bit จาก RAM/SSD + ยอม late miss + ทำ 2-bit Weight ร่วมกับ KV | **ใกล้ DKV ที่สุด** DKV รับแนวคิด KVarN + nested `+4` bit ใน RAM มาใช้ใน `SFA16` แต่: (1) config 2/2 (`SF22`) ตกเกณฑ์ `q8_0` KL (`2.33 > 1.5`) ส่วน `SFA16` ผ่าน held-out ที่ **`KL/E2 = 1.016`**, **`VRAM = 24.56%`**, **`VRAM+RAM = 49.20%`**; (2) DKV ดึง miss **ทันใน step เดียว** (`0.39 ms` บน PCIe 4.0 x4 ผ่าน Chipset) ไม่ยอมเสีย KL `+13%` จาก late miss; (3) DKV ทำเฉพาะ KV (ไม่ทำ Weight) |
| **SpeCache** ([arXiv:2503.16163](https://arxiv.org/abs/2503.16163), ICML'25) | 2025-03 | KIVI 1–2 bit ใน VRAM + เก็บ FP16 เต็มใน CPU RAM + สลับ top-64 ด้วย speculative next token | รูปแบบ attention เดียวกัน แต่ SpeCache กิน memory รวม `> 100%` เพราะเก็บ FP16 เต็มใน RAM ส่วน `SFA16` เก็บเฉพาะ `+4` bit ใน RAM (รวม **`49.20%`**) และเลือกด้วย query ปัจจุบันตรงๆ |
| **ReadKV** ([arXiv:2610.11245](https://arxiv.org/abs/2610.11245)) | 2026-10 | ปรับความลึกบิตแบบ nested ตาม query ปัจจุบัน เฉพาะใน VRAM | แนวคิด bit-plane แบบเดียวกัน แต่ ReadKV ยังไม่ได้แยก tier ลง RAM/SSD จริง ส่วน DKV แยก VRAM (3-bit) + RAM (`+4` bit) พร้อมวัด PCIe จริงแล้ว |
| **QAQ** ([arXiv:2403.04643](https://arxiv.org/abs/2403.04643)) | 2024-03 | ปรับบิต K/V ตามค่า max ย้อนหลัง 5 step จากสำเนาไม่บีบอัดใน CPU | ต้นทางยุคแรกของ dynamic precision แต่ใช้ประวัติย้อนหลัง 5 step (ไม่ทัน query ปัจจุบัน), memory รวม `> 100%` และไม่ได้วัด transfer |

### 2. งานฐานด้าน Quantization (ใช้จริงหรือเป็น Baseline ใน DKV)

| งานวิจัย | แกนหลัก | ความเกี่ยวข้องกับ DKV (`SFA16`) |
| :--- | :--- | :--- |
| **KVarN** (Huawei-CSL) | Hadamard rotation + variance normalization สำหรับ KV บิตต่ำ | **ถูกนำมาใช้เป็นฐานของ `SFA16` โดยตรง** (3-bit ใน VRAM + nested `+4` bit ใน RAM = 7-bit เต็มที่ชน `q8_0`) |
| **KIVI** | 2-bit asymmetric per-channel K + per-token V | **ทดสอบแล้วและถูกแทนที่:** ใช้เป็นฐานของ `A9–A16R` แต่ใน `#147` ตัว `SFA16` (KVarN) ชนะ `A16R` ครบทั้ง 3 เกณฑ์ (`mem_total`, raw IO, VRAM) |
| **`llama.cpp` `q8_0` / `q4_0`** | Block-32 uniform KV quant (`8.5` / `4.5` bit) | **Baseline หลัก (`E2` / `E3`):** `SFA16` ได้ KL เท่า `q8_0` (`1.016×`), แม่นกว่า `q4_0` ~8 เท่า (`18/18` แถว), VRAM ต่ำกว่า `q4_0` และ memory รวมต่ำกว่า `q8_0` |

### 3. งานสาย Sparse Paging, Offload & Prefetch (มรดก RFC และ Phase 0/2)

| งานวิจัย | แกนหลัก | ความเกี่ยวข้องกับ DKV |
| :--- | :--- | :--- |
| **Quest** ([arXiv:2406.10774](https://arxiv.org/abs/2406.10774)) | ใช้ `K_min`/`K_max` เลือก top-`M` page แบบ sparse | **ต้นทางของ Axis 1 ใน RFC (`E5–E7`):** Phase -1A พิสูจน์ว่าการตัดหน้าที่ไม่เลือกทิ้งแพ้ `q4_0` จึงเปลี่ยนมาใช้ Dynamic Precision Attention (`SFA16`) แทน |
| **ShadowKV** ([arXiv:2410.21465](https://arxiv.org/abs/2410.21465)) | เก็บ Low-rank SVD K บน GPU + offload V ไว้ RAM (sparse) | **แรงบันดาลใจของการแยก shadow บน GPU + refine บน RAM** แต่ DKV attend ครบ 100% ของ token และดึงแค่ `+4` bit ไม่ใช่ V เต็ม |
| **InfiniGen** ([arXiv:2406.19707](https://arxiv.org/abs/2406.19707)) | เก็บ KV 16-bit ใน RAM + speculative prefetch ข้ามชั้น (sparse) | สาย offload/prefetch ที่ใกล้เคียง แต่กิน RAM 16-bit เต็มและตัด token ที่ไม่เลือกทิ้ง |
| **ArkVale** ([NeurIPS'24](https://openreview.net/pdf?id=4oAt5L4lYe)) | Eviction แบบเรียกคืนหน้าได้ (recallable paging) | **หลักการเดียวกัน ("ไม่ลบ KV ทิ้งถาวร")** สะท้อนใน Delta-Page Ring Buffer และ Epoch-Stamped Rollback ของ DKV |
| **SlackTier** ([arXiv:2611.13413](https://arxiv.org/html/2611.13413v1)) | โมเดล prefetch deadline สำหรับ NVMe offload | **อ้างอิงสำหรับ Phase 2** เมื่อ RAM ล้น (multi-slot / 512K+) ไม่จำเป็นใน Phase 1 |
| **สาย Sparse Offload/Selection อื่นๆ:** `OmniKV`, `PQCache`, `InfLLM`, `FreeKV`, `CLO`, `TailorKV`, `YAKV`, `AsyncTLS`, `ScoutAttention`, `DualDecoder`, `SparseServe`, `HCAttention`, `Fathom`, `FlashOffloading` | คัดเลือก token/block แบบ sparse และย้ายข้าม CPU-GPU | **คนละแนวทาง (Sparse):** ตัด token นอก top-k ทิ้งเป็นศูนย์ ขณะที่ DKV เก็บทุก token ไว้ผ่าน shadow 3-bit |

### 4. งานสาย SSD / Flash Tier และ Active Lookup (อ้างอิง Phase 2)

| งานวิจัย | แกนหลัก | ความเกี่ยวข้องกับ DKV |
| :--- | :--- | :--- |
| `KVSwap`, `LeoAM`, `SolidAttention`, `KVDrive`, `Janus`, `SPLASH` | เก็บและดึง KV จาก NVMe SSD / Flash | **อ้างอิง Phase 2 Tier 3:** DKV วัด NVMe latency จริงแล้ว (`#126`/`#127`) และพบว่า Phase 1 `SFA16` **ไม่ต้องใช้ SSD** (`VRAM + RAM = 49.20%`) จึงเก็บ SSD ไว้เป็นชั้น overflow / paused session ใน Phase 2 |
| **Qwen3.8-Flash-Next Engram / PLE บน NVMe** *(relayed `#41`, ยังไม่อ่านเต็ม `#46`)* | ใช้ `io_uring` QD=512 อ่านตาราง N-gram embedding จาก NVMe ระหว่าง decode | **แรงบันดาลใจ Phase 2:** ยืนยันแนวทาง high-QD Direct-I/O (`io_uring` / Windows `IORING`) สำหรับชั้นข้อมูลเย็น/paused (แต่ยืนยันว่างานสแกนทุก step ต้องอยู่ใน VRAM/RAM เท่านั้น) |

### 5. งานสาย Summary-Rest และ Sampling-Rest (ทดสอบแล้วและตัดออก)

| กลุ่มและรายชื่อ | แกนหลัก | ความเกี่ยวข้องกับ DKV |
| :--- | :--- | :--- |
| **Summary-rest:** `i-clustered (2020)`, `MRA`, `SparQ`, `RetroInfer`, `Multipole Attention`, `CompKV`, `PQ-HSA`, `RefineKV` | แทน token ที่ไม่ได้เลือกด้วยค่าเฉลี่ย/centroid ของกลุ่ม | **ทดสอบแล้วและตัดทิ้ง:** แขน `E4–E7` (Foveated Summary) ของ DKV ทดลองแนวนี้แล้ว **แพ้ `q4_0`** (`#48`/`#99`) การเปลี่ยนมาใช้ shadow 3-bit ราย token คือจุดที่ทำให้ชน `q8_0` ได้ |
| **Sampling-rest:** `HyperAttention`, `MagicPIG`, `vAttention`, `VerKV`, `SANTA` | สุ่มตัวอย่างส่วนที่เหลือเพื่อประมาณค่า attention | ทางเลือกแทน shadow แต่มีความแปรปรวนและคุม memory pattern ยากกว่า shadow 3-bit แบบ deterministic ของ DKV |

### 6. งานสาย Static / Periodic Mixed-Precision และ Dynamic-in-VRAM-Only

| กลุ่มและรายชื่อ | แกนหลัก | ความเกี่ยวข้องกับ DKV |
| :--- | :--- | :--- |
| **Static mixed-precision:** `MiKV`, `KVQuant`, `IntactKV`, `SKVQ`, `GEAR`, `Cocktail`, `HyQuant`, `SemKV`, `BreadthKV`, `Don't Waste Bits` | ล็อกบิตของแต่ละ token ตายตัวตั้งแต่ตอน prefill/insertion | **ปรับตามการเปลี่ยนหัวข้อไม่ได้:** ถ้า token ถูกลดบิตไปแล้ว query ใหม่จะดึงความละเอียดคืนไม่ได้ ต่างจาก DKV ที่เลือกใหม่ทุก step |
| **Periodic:** `ZipCache`, `MixKVQ`, `QEvict` | ปรับบิตเป็นรอบๆ ไม่ใช่ทุก step | ช้ากว่าการเปลี่ยนโฟกัสของ query ราย step ใน DKV |
| **Dynamic ใน VRAM ล้วน:** `AlignedKV`, `ReadKV` | อ่านบิตแบบปรับได้ตาม query แต่เก็บฉบับเต็มไว้ใน VRAM | ประหยัดแค่ bandwidth **ไม่ช่วยลด VRAM** ต่างจากเป้าหลักของ DKV ที่ลด VRAM เหลือ `24.56%` เพื่อคืนที่ให้ Weight |

### 7. Attention Sinks, การจัดสรรระดับ Head/Layer และผู้สมัครใน RFC (`[C]`)

| กลุ่มและรายชื่อ | แกนหลัก | ความเกี่ยวข้องกับ DKV |
| :--- | :--- | :--- |
| **StreamingLLM** & **Massive Activations** (Sun et al.) | Attention sinks และ mid-context massive-`K` tokens | **นำมาใช้จริง:** pin `sink = 64` ใน `bf16`; ส่วน `Mid-Context Massive-Key Sink Pinning` เก็บเป็นผู้สมัคร `[C]` |
| **PyramidKV**, **DuoAttention**, **Ada-KV**, **RazorAttention** | จัดสรรงบราย layer แบบพีระมิด และแยกราย KV head | **นำความละเอียดราย KV head มาใช้จริง** ใน `A16`/`SFA16` (128 unit ต่อ KV head); `Pyramid Per-Layer Budget` เป็นผู้สมัคร `[C]` |
| **EliteKV**, **TidalDecode**, **R-KV**, **Vegas**, **SSV** | RoPE frequency selection, cache correction, reasoning/speculative reuse | **ผู้สมัคร RFC v3.0 `[C]`** (ยังไม่เข้าแกนและต้องอ่านฉบับเต็มใน `#46` ก่อนอ้างอิงละเอียด) |

### 8. Trade-off และขอบเขต R&D ที่บันทึกไว้ชัดเจน (2026-12-07)
1. **VRAM เทียบ `StrataFlux SF22/SF33` (Trade-off ที่คุ้มมาก):** `SFA16` (`24.56%`) ใช้ VRAM มากกว่า ~3–9% เพื่อแลกคุณภาพระดับ `q8_0` (`KL/E2 = 1.016` เทียบ `SF22` ที่ `2.33`) และดึง miss จาก RAM ทันใน step เดียว (`0.39 ms` แม้บน **RTX 5060 Ti · PCIe 4.0 x4 ผ่าน B760 Chipset · ASUS TUF GAMING B760M-PLUS WIFI**) โดย VRAM ยังต่ำกว่า `q4_0` (`28.125%`) ทุกแถว
2. **Two-pass เทียบ One-pass (`q4_0`/`KIVI`) (Trade-off ที่คุ้มมาก):** ทำ 2 ขั้นเพื่อแลก KL ต่ำกว่า `q4_0` ~8 เท่าบน VRAM ที่เล็กกว่า โดย byte รวมที่อ่านจาก VRAM ทั้งสองรอบยังน้อยกว่า `q8_0` เกินครึ่ง *(ความเร็ว `tok/s` จริงรอวัดใน `Strata-xeno`)*
3. **ทำเฉพาะ KV ไม่ทำ Weight Quantization (อยู่นอกขอบเขต R&D ของ DKV):** แยกชั้นชัดเจนเพื่อให้ DKV ประกอบเข้ากับ weight format ใดก็ได้ของ engine เจ้าของ (เช่น NVFP4 W4A8 ใน `Strata-xeno`)

<!-- lang:end -->
