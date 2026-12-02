# Dynamic KVCache (DKV): Dual-Axis Tiered Paging Architecture (v2.9 — Locked for Phase -1)

> เดิมชื่อ: Hybrid Dual-Axis Tiered KV Cache: Near-Lossless Memory Compression & Long-Context Recall Architecture (v2.2)

> **สถานะเอกสาร:** Architecture RFC v2.9 (**Lean Production Core + KV-ECC & Auto I-Frame Sweep — Locked for Phase -1**, 2026-12-02, #31): ยุบการคุมความคลาดเคลื่อนระหว่างเทิร์นและข้ามเทิร์นเป็นกรอบโหมดเดียวชื่อ **KV-ECC** (อ้างอิงหลักการ ECC RAM SECDED + Patrol Scrubbing: ตรวจ Dual Syndrome ฟรีด้วย **S1 Coarse-Mass Leak $\rho_{\text{coarse}}$** + **S2 Logit Margin $\Delta_{\text{logit}}$** → Inline `+M` CPU Auto-Correct ก่อนปล่อย token ผิด → Turn-Boundary Patrol Scrubbing) และเพิ่ม **Auto I-Frame Async Background Sweep** (+ ทางเลือก **KV-Mipmap `LOD 3`** ใน Tier 1 RAM) สำหรับแก้ทาง **Dense Global Synthesis** โดยไม่ทำให้ GPU stall และไม่กิน VRAM เพิ่ม พร้อมระบุ Short-Context Bypass — ไม่ล็อกค่า threshold ใด (`τ_coarse`, `δ`, `S_dense`, `LOD 3`) ก่อนวัดจริง  
> **v2.8:** Lean Production Core (#27/#28: ตัด `K_var`, Dynamic `Top-p`, `P_summary = 32`, Importance-Weighted `V_mean`, และ `Signal A` ใน v1 ออก พร้อมบันทึกใน [`docs/ERRATA.md`](ERRATA.md) `DKV-01`..`DKV-04`; เพิ่ม Turn-Boundary Clean KV Refresh, Boundary Halo, Fixed 2-Level Budget, Exact Rotation Slack, Strict Partition Invariant)  
> **v2.7:** Scrutinize Structural Fixes (#25/#26: MTP `n_q > 1` Overlap-Aware Union, Hybrid RoPE-Invariant Bound, Retrieval-Head Calibration, `O(1)` Epoch-Stamped Rollback, Uncertainty-Gated Burst, NVMe Pre-staging + Split Cold-Miss Policy, Token-ID Direct Async N-gram Index)  
> **v2.6:** Session Map Snapshot & Pre-warm + Optional Attention Hot-Page Map Export (#23/#24)  
> **v2.5:** High-Precision Approximation Candidates (#21/#22 — `K_var`, `Top-p Pages`, `P_summary = 32`, Importance-Weighted `V_mean` ถูก **superseded** ใน v2.8 ดู [`docs/ERRATA.md`](ERRATA.md) `DKV-01`..`DKV-02`)  
> **v2.4:** Hybrid GPU-CPU Split Execution — CPU-First on Miss + Online Softmax Merge + Hit-Rate-Gated Async Promotion (#19/#20)  
> **v2.3:** Foveated `(K_mean, V_mean)` + Advance Prefetch Signals (#17/#18 — Signal A ถูก **superseded/deferred** และ Phase -1 trace contract ถูก **corrected** ใน v2.8 ดู [`docs/ERRATA.md`](ERRATA.md) `DKV-03`..`DKV-04`)  
> **v2.2:** Locked baseline spec (Chunked Dense Prefill, GQA scoring contract, Phase -1 > 8K rule)  
> **เป้าหมายหลัก:** ลดการใช้ VRAM ของ KV Cache ลง 80–95% โดยรักษาความแม่นยำใกล้เคียง Full KV (Near-Lossless) ผ่านการจัดเก็บแบบ **3-Tier Hierarchy (VRAM Hot Ring – Host RAM Warm Pool – NVMe SSD Cold Store)** ผสานระบบเลือกหน้า KV แบบ **Dual-Axis (GPU Hybrid RoPE-Invariant Bound + CPU Token-ID Direct N-gram Index)** สำหรับงาน **High-Concurrency / Multi-Slot Serving**, **Extended Context (262K–1M+)** และ **Pure Transformers ขนาดกลาง–ใหญ่ (14B–32B+)**

---

## 1. ขอบเขตฝั่ง Inference Engine, แรงจูงใจหลัก, จุดคุ้มทุนจริง และ Prior Art

### แรงจูงใจหลัก: สงวน VRAM ไว้ให้ Weight/Expert และหลุดพ้นจาก KV แบบ Q4
- **VRAM เป็นทรัพยากรที่มีค่าและต้นทุนสูงบนเครื่องผู้ใช้งานทั่วไป:** ควรสงวนไว้ใช้กับส่วนที่จำเป็นต้องอยู่ใน VRAM จริงๆ ได้แก่ **Model Weights** และ **Hot Experts** — โดยเฉพาะอย่างยิ่งใน **Dense Model** (เช่น 14B–32B+) ที่การ offload weight ไปยัง RAM แทบไม่สามารถใช้งานจริงได้ ทำให้หลังโหลด weight แล้วเหลือ VRAM ให้ KV Cache น้อยมากจนเปิด Native Context ไม่ได้
- **ใช้ประโยชน์จากชั้นหน่วยความจำที่มักถูกปล่อยว่าง:** แทนที่จะยัด KV ทั้งหมดลง VRAM แล้วบังคับบีบเป็น Q4 หรือต่ำกว่า DKV กระจาย KV ความละเอียดเต็ม (`q8_0` หรือ FP16/BF16) ไปยัง **Host RAM (DDR5)** และ **NVMe SSD** ที่ inference engine ทั่วไปไม่ค่อยได้ใช้ประโยชน์เต็มที่
- **เป้าหมายเทียบกับ KV Q4 ปกติ:** ทำให้เครื่องที่เดิมต้องทนใช้ **KV แบบ Q4 หรือต่ำกว่า** สามารถขยับขึ้นมาใช้ KV ระดับ **`q8_0` หรือ FP16/BF16** ได้เลย โดย **กิน VRAM น้อยกว่า Q4 KV ปกติ** (ลดลง 80–95% เทียบ Full KV) และตั้งเป้าคุณภาพใกล้เคียง **Full `q8_0` / FP16 / BF16** แบบ Near-Lossless *(ทั้งหมดเป็นเป้าหมายของข้อเสนอ ยังต้องพิสูจน์ใน Phase -1 ถึง Phase 2)*

### ขอบเขตความรับผิดชอบ (Engine Feature vs MIP Protocol)
- **เป็นฟีเจอร์ระดับ Inference Engine (`llama.cpp` patch หรือ `Strata-xeno`):** ทำงานในชั้นเดียวกับ KV quantization, attention kernel และ PCIe DMA ring manager
- **ไม่ใช่ MIP module และไม่ขัด `AGENTS.md`:** ไม่ส่ง hidden state ของโมเดลออกไปยัง MIP Protocol และไม่ผ่าน token channel ของ MIP (ใน v2.8 Lean Core ไม่อ่าน residual hidden state เลยเพราะ **Signal A** ถูกเลื่อนไปเป็น optional Phase 1.5 ดู [`docs/ERRATA.md`](ERRATA.md) `DKV-03`) — ตัว **MIP เป็นผู้รับผลประโยชน์ (Beneficiary)** ในแง่ที่ได้จำนวน concurrent slots มากขึ้นและบริบทยาวขึ้นต่อการ์ดจอ 1 ใบ

### คอขวดจริงของ KV Cache และจุดที่ระบบนี้โชว์พลังชัดที่สุด
1. **บนโมเดล Hybrid ขนาดเล็กอย่าง [Qwen3.5-4B](https://github.com/codespaceDrifter/qwen3.5_interp/blob/main/qwen_architecture.md)** (8 ชั้น Full Attention): จากการวัดจริง KV Cache กินเพียง **~21.5 KB/token ที่ `q8_0`** (หรือ **~32–40 KB/token ที่ FP16** → 262K tokens = ~5.6–10.5 GB) ซึ่ง 1 session เดี่ยวยังพอใส่ในการ์ดจอ 16 GB ได้ **จุดคุ้มทุนหลักบน 4B จึงอยู่ที่ High-Concurrency / Multi-Slot (`-np 13`, หลาย session พร้อมกันกิน 70–130+ GB)** และ **บริบทขยาย 512K–1M+**
2. **บน Pure Transformer ขนาดกลาง–ใหญ่ (14B–32B+, 40–64 ชั้น Full Attention):** KV Cache 1 session เดี่ยวที่ 32K–64K ก็ล้น VRAM 16 GB แล้ว ระบบนี้จึงปลดล็อกได้ตั้งแต่ single-session

### ตำแหน่งเมื่อเทียบกับงานวิจัยที่มีอยู่ (Honest Prior Art)
แนวคิดนี้ยืนอยู่บนรากฐานของ [Quest (arXiv:2406.10774)](https://arxiv.org/abs/2406.10774) (`K_min/K_max` bounding box), [ShadowKV (arXiv:2410.21465)](https://arxiv.org/abs/2410.21465) (offloaded value + summary keys), [InfiniGen (arXiv:2406.19707)](https://arxiv.org/abs/2406.19707) (speculative KV prefetching) และ [ArkVale (NeurIPS 2024)](https://openreview.net/pdf?id=4oAt5L4lYe) (recallable KV pages) โดยต่อยอดใน 3 จุดหลัก:
1. **Dual-Axis Page Selection:** เสริม **Query-Persistent + Sliding-Window N-gram Pinning** เข้ากับ `K_min/K_max` เพื่อกันพลาด single-token needle
2. **Explicit Two-Path Transfer (Speculative Prefetch vs Demand Fetch):** แยกชัดเจนระหว่างหน้าที่คาดการณ์และ prefetch ล่วงหน้าได้ กับหน้าที่เพิ่งรู้หลังคำนวณ $Q_t^{(\ell)}$ ซึ่งต้องดึงแบบ blocking ภายใต้ hard budget (v2.2–v2.3; ตั้งแต่ v2.4 หน้าที่ miss ให้ CPU คำนวณในที่ หรือดึงแบบ blocking ตามจุดตัดที่วัดได้ ดูชั้นที่ 3)
3. **Hybrid-Aware Prefetch Window:** ใช้ช่วงเวลาคำนวณของ 3 ชั้น Gated DeltaNet ที่คั่นระหว่าง Full Attention ใน Qwen3.5-4B เป็นหน้าต่างสำหรับ **Speculative Prefetch**

### สิ่งที่ระบบนี้ "ไม่" เคลม (Explicit Limitations)
- **ไม่เป็น Per-Token Exact 100% บนงาน Dense Global Synthesis:** งานที่ต้องอ่านและเฉลี่ยความสำคัญเท่าๆ กันทุกบรรทัดทั้ง 200K tokens ทุก token decode ไม่ใช่จุดแข็งของ Sparse Page Recall โดยธรรมชาติ — ตั้งแต่ v2.3 หน้าเย็นยังคงมีส่วนร่วมผ่าน **Foveated `(K_mean, V_mean)`** และตั้งแต่ **v2.9** เมื่อ **KV-ECC** ตรวจพบว่า $\rho_{\text{coarse}}$ สูงต่อเนื่อง ระบบจะเปิด **Auto I-Frame Async Background Sweep** ให้ CPU กวาด Full Exact KV (หรือ **KV-Mipmap `LOD 3`**) ใน Host RAM ขนานเบื้องหลังเพื่ออัปเดตฉากหลังโดยไม่ทำให้ GPU stall ซึ่งลดช่องว่างของ Dense Global Synthesis ลงมาก **แต่ฉากหลัง I-Frame ยังมี lag ระดับหลาย token** จึงไม่เคลมว่าเป็น per-token exact full-KV streaming 100%
- **ไม่ใช้ Synchronous Streaming Full-KV Fallback จาก Host RAM ทุก Token (Explicit Non-Goal):** การรออ่าน Full KV ทั้งก้อนแบบ blocking ทุก 1 token ช้าเกินไปสำหรับ real-time decode (~80–300+ ms/step)
- **ไม่ยุ่งกับชั้น Recurrent / Linear State:** บนโมเดล Hybrid จัดการเฉพาะชั้น Full Attention ที่มี KV Cache เท่านั้น
- **Short-Context Bypass (v2.9):** เมื่อความยาวบริบทปัจจุบันยังพออยู่ใน `Sink + Recent Window` หรือพอใส่ VRAM ได้เต็ม Engine จะ bypass DKV ไปใช้ Full Dense KV บน VRAM โดยตรง (0% overhead)

---

## 2. โครงสร้างสถาปัตยกรรม 3-Tier Dual-Axis KV Cache

### ชั้นที่ 1: 3-Tier Memory Hierarchy (VRAM – Host RAM – NVMe SSD)
แบ่งข้อมูลออกเป็น **KV Pages ขนาดคงที่** (`P = 64 tokens/page`) โดยไม่เคยลบ KV ต้นฉบับทิ้งถาวร:

| ระดับชั้น | สิ่งที่เก็บอยู่จริง | ความละเอียด | หน้าที่เชิงระบบ |
| :--- | :--- | :--- | :--- |
| **Tier 0: VRAM (Hot)** | 1. `System Sink + Recent Window` (2K–4K tokens)<br>2. **Key Summary** (`K_min`/`K_max` หรือ **Hybrid RoPE-Invariant Bound** ของ v2.7/v2.8) ของทุกหน้าในบริบท<br>3. **Delta-Page Ring Buffer** (Active Recalled Pages เช่น 32–64 หน้าต่อชั้น, ขนาดคงที่เพื่อรองรับ CUDA Graph)<br>4. **Foveated Summary (`K_mean`, `V_mean`)** หน้าละ 1 คู่ ของทุกหน้าในบริบท (v2.3) *(หมายเหตุ v2.8: `K_var` และ `P_summary = 32` ถูกตัดออก ดู [`docs/ERRATA.md`](ERRATA.md) `DKV-01`..`DKV-02`)* | 1. FP16/BF16 หรือ `q8_0`<br>2. INT8 + per-pair `r_max` (เล็กกว่า Full K 32–64 เท่า)<br>3. FP16/BF16 หรือ `q8_0`<br>4. `1/P` ของ KV เต็ม (≈ +0.09 GB ที่ 262K บน Qwen3.5-4B `q8_0`; ค่าคำนวณ ยังไม่ได้วัด) | คำนวณ Attention แบบ Exact บนหน้าที่ถูกเลือก โดยใช้ VRAM รวมเพียง ~5–15% ของ KV เต็ม |
| **Tier 1: Host RAM (Warm)** | **Full-Precision KV Pages** ของ active sessions + **In-RAM N-gram Inverted Index** + *(optional v2.9)* **KV-Mipmap `LOD 3`** (`P = 8` สำหรับ Auto I-Frame Sweep บน 32B+/Multi-Slot) | FP16/BF16 หรือ `q8_0` (`LOD 3` = +12.5% RAM) | รับภาระส่ง **Delta Pages** ข้าม PCIe, เป็นที่ที่ CPU คำนวณ Partial Attention บนหน้าที่ miss (v2.4) และกวาด **Auto I-Frame Background Sweep** แบบ async (v2.9) |
| **Tier 2: NVMe SSD (Cold)** | Cold KV Pages ของบริบทยาวมาก, High-Concurrency Slots, Paused Session Snapshots และ **Session Map Snapshot** (v2.6) | Page-Aligned Binary + Metadata | เก็บ KV เต็มแบบถาวรต่อ session ภายใต้เพดานพื้นที่ที่ผู้ใช้กำหนด (`max_kv_ssd_gb`) พร้อมแผนที่สำหรับ Pre-warm ตอน resume |

---

### ขั้นตอน Prefill & Streaming Offload (ก่อนเริ่ม Decode)
เนื่องจาก Prefill ของ chunk ใหม่จำเป็นต้องทำ **Dense Attention** ย้อนกลับไปหาทุกหน้าก่อนหน้า (ต่างจาก Decode ที่ใช้ Sparse Subset ได้) ระบบจึงใช้ **Chunked Dense Prefill with Streaming Offload**:
1. แบ่ง prompt ยาวออกเป็น prefill chunks (เช่น 2K–4K tokens/chunk) เพื่อคุม peak activation VRAM
2. แต่ละ chunk คำนวณ Dense Attention ข้ามหน้า KV ก่อนหน้าทั้งหมด (หาก prompt ยาวเกิน VRAM ให้ stream หน้าเก่าจาก Host RAM/SSD เข้ามาทีละชุดระหว่างคำนวณ chunk นั้น — ซึ่งใช้กับ Phase 2 Session Resume และ Pure Transformer ที่มี prompt ยาวตั้งแต่ต้น)
3. ทันทีที่หน้าขนาด 64 tokens สร้างเสร็จ:
   - คำนวณ **Key Summary** (`K_min`/`K_max` หรือแขน **Hybrid RoPE-Invariant Bound** ของ v2.7) และ **Foveated Summary** เก็บลง Tier 0
   - **Token-ID Direct Async N-gram Indexing (v2.7):** ส่ง `uint32_t token_id` ของแต่ละ chunk ลง lock-free ring queue ให้ background CPU thread ทำ 2-gram / 3-gram hashing บน token ID ตรงๆ (**ห้าม detokenize เป็น string**) ร่วมกับตาราง static subword-rarity IDF เพื่อไม่ให้ CPU indexing ดึง GPU prefill ช้าลง (พร้อมบันทึก **Turn-Persistent Query Pin** สำหรับ User Prompt ล่าสุด)
   - **Async Flush** หน้าเก่าที่พ้น `System Sink + Recent Window` ลง Host RAM (Tier 1) / SSD (Tier 2) ก่อนเข้าสู่เฟส Decode

---

### ชั้นที่ 2: Dual-Axis Page Selection & GQA Granularity Contract

#### สัญญาความละเอียดระดับ GQA (GQA Page Granularity)
ในโมเดลที่ใช้ Grouped-Query Attention (เช่น Qwen3.5-4B ที่หลาย Query Heads แชร์ KV Head ร่วมกัน):
- **Scoring Granularity (ภายใน GQA Group):** คำนวณ `Score_bbox` ต่อ Query Head เทียบกับ `K_min/K_max` ของ KV Head ในกลุ่มเดียวกัน แล้วใช้ `max` ภายในกลุ่มเพื่อไม่ให้สัญญาณจาก head เดียวถูกเฉลี่ยกลบ:
  $$\text{Score}_{\text{group}}(Q_t^{(\ell, g)}, p) = \max_{h \in g} \sum_{d} \max\!\big(Q_{t,d}^{(\ell, h)} \cdot K_{\min, \ell, g, p, d},\; Q_{t,d}^{(\ell, h)} \cdot K_{\max, \ell, g, p, d}\big)$$
- **Cross-Group Aggregation (รวมเป็นคะแนนเดียวต่อ All-KV-Head Page):**
  - **Default:** รวมข้าม GQA groups ด้วย **`sum`** ($\text{Score}_{\text{page}}(\ell, p) = \sum_g \text{Score}_{\text{group}}$) เพื่อจับหน้าที่หลายกลุ่มให้ความสำคัญร่วมกัน
  - **Ablation Arm (Phase -1 / Phase 0):** เทียบกับ **`max`** ข้าม GQA groups ($\max_g \text{Score}_{\text{group}}$) เพื่อวัดว่าแบบใดปกป้อง single-head needle ในงาน reasoning ยาวได้ดีกว่า
- **Storage & DMA Granularity (Default v1):** ใช้ **All-KV-Head Layer Page** (1 หน้า = 64 tokens × ทุก KV head ของชั้น `ℓ` = **~172 KB/page/layer ที่ `q8_0`** หรือ **~288 KB/page/layer ที่ `FP16`**) โดยเลือก `Top-M` แบบ **Per-Layer Selection** (ค่าเริ่มต้น)

#### การเลือกหน้าแบบ Dual-Axis
1. **Axis 1 — GPU Key Bounding-Box Scoring (Per-Layer):** คัด Top-$M_{\text{sem}}$ (75% ของโควตา `M`) จาก $\text{Score}_{\text{page}}(\ell, p)$
2. **Axis 2 — CPU N-gram Inverted Index (Two-Window Pinning + Boundary Halo):**
   - **Turn-Persistent Query Pin:** สกัด rare/high-IDF N-grams จาก **User Query ล่าสุด** ตอน Prefill แล้ว pin หน้าที่ match ค้างไว้ตลอดเทิร์น
   - **Sliding `<think>` / Output Window Pin:** สแกนหน้าต่างเลื่อน (64–128 tokens ล่าสุดใน `<think>` และคำตอบ) เพื่อ pin เอนทิตีหรือตัวเลขค่ากลางที่เพิ่งโผล่ระหว่าง reasoning
   - **Boundary Halo (`+1` Adjacent Page Pin, v2.8):** เมื่อ n-gram ที่ match พาดคร่อมขอบหน้า 64 tokens (`63 | 64`) หรืออยู่ห่างขอบหน้าภายในระยะ `h_halo` tokens (เช่น sweep `4` ใน Phase -1 ไม่ล็อกล่วงหน้า) ให้ pin ทั้งสองหน้าติดกัน `(p, p+1)` เพื่อปิดปัญหา page-boundary phase sensitivity
   - จำกัดโควตาไม่เกิน **25% ของ `M`** จัดอันดับด้วย `IDF × Score_page`
3. **Zero-RoPE-Shift Exactness:** ทุกหน้าที่ดึงกลับคือ KV Page ต้นฉบับจาก trajectory เดิม จึงมีตำแหน่ง RoPE และ causal context ตรง 100% โดยไม่ต้อง recompute

#### Foveated Coarse-to-Fine Global Overview (`K_mean / V_mean`) — v2.3
- **แนวคิด:** แทนที่จะตัด Cold Pages อีก ~95% ทิ้งเป็นน้ำหนัก `0` ใน Attention ให้เก็บเวกเตอร์สรุป **`(K_mean, V_mean)`** หน้าละ 1 ตัวไว้ใน VRAM ตลอดเวลา เพื่อให้โมเดลเห็น "ภาพรวมหยาบ ๆ ของทั้ง 262K tokens" ทุก step (**Coarse Overview**) ขณะที่ Top-M Active Pages + N-gram Pinned Pages คำนวณด้วย **Exact 64-token KV** (**Fine Exact View**)
- **Self-Zooming ระหว่าง `<think>`:** โมเดลอ่านภาพรวมทั้งเอกสารจาก `(K_mean, V_mean)` แล้วเมื่อเริ่มเอ่ยถึงหัวข้อ/ตัวแปรเฉพาะจุดใน `<think>` ตัว `Q_t` + **Window Pin** จะ promote หน้านั้นขึ้นมาเป็น Exact 64-token KV อัตโนมัติ พอใช้งานเสร็จก็ยุบกลับเป็น `(K_mean, V_mean)`
- **ข้อกำหนดคณิตศาสตร์บังคับ (ห้ามทำ Post-RoPE Mean ตรง ๆ):**
  1. **Pre-RoPE Mean + Mid-Page RoPE:** คำนวณ `K_mean` จาก **Pre-RoPE Key** ของทั้ง `P = 64` tokens ในหน้า แล้วค่อยหมุนด้วยตำแหน่งกลางหน้า (`pos_mid = page_start + P/2`) เพื่อป้องกัน RoPE high-frequency rotation cancellation ที่ทำให้ `||K_mean||` หดตัว
  2. **Log-Count Softmax Weighting:** ใน logit ของหน้าเย็น (`Q · K_mean`) ต้องบวก **`+ ln(P)`** (สำหรับ `P = 64` คือ `+ ln(64) ≈ +4.16`) เพื่อให้ 1 summary vector มีน้ำหนักใน Softmax เทียบเท่ากับ `P` tokens จริง
- **ต้นทุน VRAM (ตัวเลขใน RFC, Qwen3.5-4B `q8_0`, 262K = 4,096 หน้า):** `(K_mean, V_mean)` = `1/64` ของ `5.6 GB` ≈ **`+0.09 GB` (~90 MB)** รวม VRAM Tier 0 ต่อ 1 session × 262K จาก `~0.35 GB` เป็น **`~0.44 GB`** โดยไม่เพิ่ม PCIe transfer เลย
- **Explicit Non-Goal:** ไม่ใช้ Streaming Online-Softmax Full-KV Fallback จาก Host RAM ใน v2.3 (ช้าเกินไป ~200–300 ms/step สำหรับ real-time decode)

#### Lean Production Core สำหรับชั้นที่ 2 (v2.8 — Locked for Phase -1)
> **รายการที่ตัดออกจาก v2.5 (ดูเหตุผลฉบับเต็มใน [`docs/ERRATA.md`](ERRATA.md) `DKV-01`–`DKV-02`):** ตัด **`K_var`** (ปมคณิตศาสตร์ 6 ข้อ), **Dynamic `Top-p Pages`** (จำนวนหน้าไม่คงที่ทำให้ Captured CUDA Graph ใน `Strata-xeno` พัง), **`P_summary = 32`**, และ **Importance-Weighted `V_mean`** ออก เพื่อลดความซับซ้อนของ kernel ลง >50% โดยคง **Explicit Non-Goal** เดิมคือไม่ทำ Exact 100% Full-KV Streaming จาก Host RAM

1. **Hybrid RoPE-Invariant Bound + Exact Rotation Slack + Channel DC-Centering (แก้ความหลวมของ Post-RoPE `K_min/K_max`, แนวทาง `EliteKV` + `ShadowKV`):**
   - แยกมิติของ `head_dim` ตามความถี่ RoPE (โดยแต่ละคู่ $j$ มีมุมหมุนสูงสุดจาก `pos_mid` คือ $\alpha_j = \tfrac{P}{2}\theta_j = 32\theta_j$):
     - **มิติ RoPE ความถี่ต่ำ (Semantic ระยะไกล):** เก็บ **`[K_min, K_max]` ใน Pre-RoPE Frame** หมุน Query $q_t$ ย้อนด้วย $R_{t - pos_{\text{mid}}}$ และบวกพจน์ **Exact Rotation Slack** เพื่อให้เป็น Exact Upper Bound 100% ครบทุกมิติ:
       $$q_{\text{mid}} \cdot (R_{\Delta\phi} k) \;\le\; \sum_{d \in \text{pair}} \max(q_d K_{\min, d}, q_d K_{\max, d}) \;+\; 2\sin\!\left(\tfrac{\alpha_j}{2}\right)\|q_{\text{pair}}\|_2\,r_{p, j}$$
     - **มิติ RoPE ความถี่สูง (หมุนหลายรอบใน 64 tokens):** แทนที่จะเก็บ `(min_x, max_x, min_y, max_y)` 4 ค่าต่อคู่ RoPE ให้เก็บ **Max Radial Norm** 1 ค่าต่อคู่ RoPE:
       $$r_{p, j} = \max_{i \in p}\sqrt{k_{i, 2j}^2 + k_{i, 2j+1}^2}$$
       แล้วให้คะแนนด้วย $\|q_{\text{pair}}\|_2 \cdot r_{p, j}$ ซึ่งเป็น **Exact Cauchy-Schwarz Upper Bound** ที่ไม่ขึ้นกับมุม RoPE แน่นกว่า axis-aligned box และเล็กกว่าส่วนนี้ 4×
     - **เกณฑ์จุดแบ่ง Low/High-Freq เชิงคณิตศาสตร์:** ปัดคู่ $j$ ไปฝั่งความถี่สูงเมื่อ $\alpha_j$ ใหญ่จน `Pre-RoPE Box + Rotation Slack` หลวมกว่า `Pure Radial Norm` (ยืนยันจุดตัดจริงใน Phase -1)
   - **Channel DC-Centering:** ลบค่าเฉลี่ยคงที่ของ outlier channel ในแต่ละ head ออกจาก Key ก่อนสร้าง INT8 summary (ไม่เปลี่ยนลำดับคะแนนระหว่างหน้าแต่เพิ่มความละเอียด INT8)
2. **Offline Retrieval-Head Calibration + Per-KV-Head Budget (ปกป้อง Specialized Retrieval Heads, แนวทาง `DuoAttention` + `Ada-KV` + `RazorAttention`):**
   - ทำ calibration แบบ Zero-Training ครั้งเดียวต่อโมเดลเพื่อแยก KV-head groups ออกเป็น **Retrieval Groups** (ดึงข้อมูลระยะไกล) กับ **Streaming Groups** (ดูเฉพาะ Sink+Recent + Foveated Summary)
   - โอนโควตา **Delta-Page Ring Buffer** และ `Top-M` ไปให้ Retrieval Groups แยกอิสระต่อกลุ่ม เพื่อไม่ให้ Streaming Heads มากลบ Retrieval Head ผ่าน `sum`/`max`
   - เพิ่มแขน ablation **Per-KV-Head Page Storage** (เก็บ/ย้ายเฉพาะ Retrieval KV-head แทน All-KV-Head Layer Page) ใน Phase -1
3. **KV-ECC: Unified Single-Mode Auto Error-Correcting KV Cache (v2.9 — อ้างอิงหลักการ ECC RAM SECDED + Patrol Scrubbing, ยุบรวม Uncertainty-Gated Burst และ Turn-Boundary Clean KV Refresh เข้าโหมดเดียว):**
   - **Inline Dual Syndrome Check (~0 ns, 0 VRAM เพิ่ม — รันอัตโนมัติทุก token ก่อนปล่อยคำตอบ):**
     - **S1 — Coarse-Mass Leak Ratio ($\rho_{\text{coarse}}$):** วัดสัดส่วนน้ำหนัก Softmax ที่รั่วไปอยู่หน้าเบลอ Foveated (คำนวณฟรีจาก $Z_{\text{exact}}, Z_{\text{coarse}}$ ที่มีอยู่แล้วใน Online Softmax Merge) เพื่อดักกรณี **โมเดลมั่นใจในคำตอบที่ผิด (high logit margin แต่พลาดหน้าสำคัญ)**:
       $$\rho_{\text{coarse}} = \max_{\ell \in \text{FullAttn}} \frac{Z_{\text{coarse}}^{(\ell)}}{Z_{\text{exact}}^{(\ell)} + Z_{\text{coarse}}^{(\ell)}}$$
     - **S2 — Logit Margin ($\Delta_{\text{logit}}$):** `logit_1 - logit_2` เพื่อดักจุดเลี้ยวที่โมเดลลังเลระหว่าง reasoning
   - **Stage 1 — Inline Auto-Correct (SECDED, Fixed 2-Level Budget รองรับ CUDA Graph 100%):**
     - **Syndrome = Clean (เป้าหมาย: ส่วนใหญ่ของ steps):** ปล่อย token ออกทันทีด้วย **`Top-M` คงที่** (0% overhead)
     - **Syndrome Triggers ($\rho_{\text{coarse}} > \tau_{\text{coarse}} \;\lor\; \Delta_{\text{logit}} < \delta$) *ก่อน* ปล่อย token:** ยิง **Fixed `+M` CPU Burst** (ส่งหน้าอันดับถัดไปอีก `+M` หน้าคงที่เข้า CPU Partial Attention โดยไม่เปลี่ยนขนาด VRAM Ring Buffer หรือรูปร่าง GPU CUDA Graph) แล้วคำนวณ logit ใหม่ทันที *(หาก $\rho_{\text{coarse}}$ ยังเกิน $\tau_{\text{coarse}}$ สามารถวนแก้ได้สูงสุด 2 hops เพื่อคุม worst-case latency และ promote หน้าใหม่ที่พบเข้า Ring Buffer)* — ปิดจุดอ่อนเรื่องการแก้ token ที่จะผิด **ภายในเทิร์นปัจจุบันก่อนหลุดออกไป** ค่า $\tau_{\text{coarse}}$ และ $\delta$ sweep ใน Phase -1/0 ไม่ล็อกล่วงหน้า
   - **Stage 2 — Patrol Scrubbing (`Turn-Boundary Clean KV Refresh`, ปิด KV-state pollution ข้ามเทิร์นเป็น 0% สำหรับลำดับ token ที่ commit แล้ว):**
     - เมื่อจบแต่ละเทิร์น (ระหว่างผู้ใช้กำลังอ่านคำตอบ หรือรวมเข้ากับรอบ prefill ถัดไปในกรณี agent loop) ให้ **ทิ้ง decode-time hidden states และ decode-time KV ของ `pos >= turn_gen_start` ทั้งหมด** แล้วรัน **Layer-0-to-Layer-L Chunked Dense Prefill ใหม่จาก raw `token_ids`** ของเทิร์นนั้นเทียบกับ Exact Dense Prefix (`0 .. turn_gen_start - 1`) โดยอุปนัย KV ที่เขียนทับลง Tier 1/2 จึงเป็น **Exact Dense-Prefill KV 100% สำหรับลำดับ token ที่ commit แล้ว** (ไม่มี hidden-state pollution ข้ามเทิร์น; ความถูกต้องของ token ภายในเทิร์นเป็นหน้าที่ของ Stage 1) พร้อมอัปเดต Key/Foveated Summary ของหน้าเหล่านั้น *(สำหรับ `<think>` ยาวมาก สามารถทำ chunk scrub เป็นระยะเมื่อหน้าหลุด Recent Window ได้)*
4. **Auto I-Frame Async Background Sweep (`Dynamic Superblock (K_sb, V_sb, b_sb)`) + Optional KV-Mipmap (`LOD 3`) สำหรับ Dense Global Synthesis (v2.9 — อ้างอิง H.264 I-Frame + Unreal Lumen Dynamic Light Probes + 3D Texture Mipmaps):**
   - **Auto-Trigger (โหมดเดียว ไม่ต้องให้ผู้ใช้สลับ):** เมื่อ **KV-ECC** พบว่า $\rho_{\text{coarse}} > \tau_{\text{coarse}}$ ต่อเนื่องกัน `S_dense` steps (บ่งชี้ว่าโมเดลกำลังอ่านบริบทกว้างแบบ Dense Global Synthesis ไม่ใช่ spike ครั้งเดียว) ระบบจะเปิด Background Sweep อัตโนมัติ (`S_dense` วัดใน Phase -1/0 ไม่ล็อกล่วงหน้า)
   - **ทำไมไม่ใช้ Frozen `(O_bg, m_bg, l_bg)` จาก Query เก่า:** ค่า `(O_bg, m_bg, l_bg) = f(Q_{t_0}, K, V)` ผูกติดกับมุม RoPE และสเกล max logit ของ Query เก่า $Q_{t_0}$ การนำไปรวมตรงๆ กับ $Q_t$ ใน Online Softmax Merge อาจทำให้สเกลผสมเพี้ยน
   - **Execution (Query-Exact Live Scoring บน GPU, 0 ms GPU Stall, ~1–2 MB VRAM):**
     - **CPU Background Sweep (DDR5 Async):** แบ่งบริบทออกเป็น `N_sb` **Superblocks** (เช่น 64–128 superblocks; sweep ใน Phase -1) ขณะกวาดอ่านหน้าเย็นใน Tier 1 Host RAM แบบ async ด้วย $Q_{t_0}$ (ความละเอียดเต็ม `q8_0`/FP16 หรือทางเลือก **KV-Mipmap `LOD 3`** `P = 8` ที่เล็กกว่า 8× สำหรับ 32B+ / Multi-Slot) CPU สกัด **Attention-Weighted Superblock Probes `(K_sb, V_sb, b_sb)`** โดยใช้ค่าน้ำหนักจริง $w_i \propto e^{Q_{t_0}\cdot K_i}$ ในแต่ละ superblock:
       $$V_{sb} = \sum_{i \in sb} w_i V_i, \quad K_{sb} = R_{\bar{pos}_{sb}}\!\left(\sum_{i \in sb} w_i K_i^{\text{pre}}\right), \quad b_{sb} = \ln\!\left(\sum_{i \in sb} e^{Q_{t_0}\cdot K_i}\right) - Q_{t_0}\cdot K_{sb}$$
       *(ที่ $Q_t = Q_{t_0}$ ผล Softmax ตรงกับ Full Dense 100.000% และเมื่อ $Q_t$ ขยับเป็น $Q_{t_0} + \Delta Q$ ตัว $e^{Q_t\cdot K_{sb} + b_{sb}}$ จะปรับน้ำหนักตาม Query จริงอย่างราบรื่น)*
     - **GPU Foreground + Live Scoring:** ทุก step GPU คำนวณ Softmax ด้วย **Live Exact Query $Q_t$** บน `[Foreground Exact Pages, Dynamic (K_sb, V_sb, b_sb)]` (รองรับ CUDA Graph 100%) พร้อม **Query-Drift Guard** (`cos(Q_t, Q_{t_0}) < τ_drift` → สลับกลับไปใช้ static Foveated Summary ทันทีใน 0 ns ระหว่างรอ CPU กวาดรอบใหม่; `τ_drift` sweep ใน Phase -1 ไม่ล็อกล่วงหน้า)
   - **Exact Disjoint Superblock Partition (ปิด I-Frame Overlap Invariant 100%) & Multi-Slot Queueing:** Superblock ใดที่ **ไม่มีหน้าอยู่ใน Foreground** ใช้ Dynamic `(K_sb, V_sb, b_sb)` ของ superblock นั้น; Superblock ใดที่ **มีหน้าถูกดึงขึ้น Foreground** สลับกลับไปใช้ `Foreground Exact + Per-Page Foveated` สำหรับหน้าที่เหลือใน superblock นั้น (แยก partition ขาด 100% ไม่มีวันนับหน้าซ้ำ) และในโหมด **Multi-Slot (`-np 8..13`)** จำกัดคิว I-Frame Sweep แบบ **Round-Robin ทีละ 1 slot** เพื่อไม่ให้แย่ง DDR5 bandwidth กับ CPU Partial Attention ของ slot อื่น

---

### ชั้นที่ 3: Hybrid GPU-CPU Split Execution (Speculative Prefetch + CPU-First on Miss + Hit-Rate-Gated Promotion) — v2.4
> **ทำไมเปลี่ยนจาก Two-Path Transfer ของ v2.3:** ในโหมด Multi-Slot (`-np 8` ถึง `-np 13`) หากหลาย slot miss พร้อมกันใน batch step เดียว Blocking Demand Fetch จะส่ง DMA ราว 40–90 MB/batch step จนชนเพดาน PCIe และหน้าที่ดึงแบบ one-off ทั้งกิน bandwidth และไล่หน้าที่ใช้บ่อยออกจาก Ring Buffer (thrashing) ขณะที่ Host RAM (DDR5 dual-channel ~60–90 GB/s เทียบ PCIe Gen4 ~24–26 GB/s) มี bandwidth สูงกว่า 2.5–3.5 เท่า และ attention แยกส่วนแล้วรวมกลับแบบ exact ได้ด้วย Online Softmax Merge โดยข้าม PCIe แค่ `Q` (~4–8 KB) กับ `(O, m, l)` (~4–8 KB) แทน KV Page หน้าละ ~172 KB *(ตัวเลข bandwidth และขนาดทั้งหมดในย่อหน้านี้มาจาก Update Brief ยังไม่ได้วัดบนเครื่องเป้าหมาย)*

เพราะ $Q_t^{(\ell)}$ ใน Axis 1 เกิดขึ้นหลังชั้นก่อนหน้าคำนวณเสร็จ **หน้าที่เพิ่งเปลี่ยนใหม่จาก $Q_t^{(\ell)}$ จึง prefetch ล่วงหน้าก่อนถึงชั้น `ℓ` ไม่ได้** ระบบจึงแยกเป็น 2 เส้นทาง (ตั้งแต่ v2.4 เส้นทางที่ 2 อาจไม่โอนหน้าข้าม PCIe เลย) (วัด exposure ตามโมเดลของ [SlackTier (arXiv:2611.13413)](https://arxiv.org/html/2611.13413v1)):

1. **Path 1 — Speculative Async Prefetch (Lean v2.8 — ซ่อนในหน้าต่าง 3 ชั้น DeltaNet):** โอนล่วงหน้าแบบ non-blocking สำหรับหน้าที่รู้ก่อนถึงชั้น `ℓ` ได้แก่:
   - **Signal B (Primary ใน v2.8) — Early Token & Optional MTP-Ahead N-gram Pin:** ต้น step (ก่อน Layer 0) ใช้ `token_t` ที่เพิ่งเลือกยิง CPU N-gram Pin สั่ง prefetch ทันทีก่อนเริ่ม forward pass (และใช้ draft tokens จาก MTP head ได้เป็น ablation arm) ร่วมกับ **Hit-Rate-Gated Async Promotion** จาก step ก่อนหน้า
   - *(Superseded/Deferred ใน v2.8 ดู [`docs/ERRATA.md`](ERRATA.md) `DKV-03`: **Signal A — Mid-DeltaNet Proxy Query $\hat{Q}_t^{(\ell)}$** ถอดออกจาก v1 Core ไปเป็น optional Phase 1.5 เพราะตั้งแต่มี CPU-First on Miss หน้า miss ไม่ block GPU แล้ว; **Signal C — `Q · K_mean` Lookahead** ถอดออกจาก VRAM prefetch แต่คงไว้ใช้สำหรับ **Tier 2 NVMe → Tier 1 RAM Async Pre-staging** ใน Phase 2)*
2. **Path 2 — Miss: CPU Partial Attention หรือ Blocking Demand Fetch ตามจุดตัดที่วัดได้ (v2.4):** เมื่อคำนวณ $Q_t^{(\ell)}$ เสร็จแล้วพบหน้าที่ถูกเลือกแต่ไม่อยู่ใน VRAM Ring Buffer และไม่ได้ถูก speculative prefetch ไว้ (Miss ซึ่งยังอยู่ใน Tier 1 Host RAM) ระบบเลือกระหว่างสองทางตาม **Adaptive Execution Cutoff** ด้านล่าง:
   - **CPU-First on Miss (Zero-Stall Parallel Path):** GPU คำนวณ Exact Attention บน Resident Pages (Sink+Recent + Delta-Page Ring Buffer) ได้ `(O_gpu, m_gpu, l_gpu)` ตามปกติ ขณะเดียวกัน GPU ส่ง $Q_t^{(\ell)}$ ไปยัง CPU worker pool และ **CPU คำนวณ Exact Partial Attention บน Missed Pages ตรงใน Host RAM แบบขนาน** ได้ `(O_cpu, m_cpu, l_cpu)` แล้วส่งกลับ GPU เพื่อรวมด้วย **Online Softmax Merge** (Log-Sum-Exp combine)
   - **Blocking Demand Fetch:** โอนแบบ **blocking DMA ภายใต้ hard cap (`≤ 8 หน้า/step/layer`)** (2–5 หน้า × 172 KB ≈ 0.34–0.86 MB ใช้เวลา ~0.02–0.05 ms/ชั้น บน PCIe Gen4 x16) ตั้งแต่ v2.4 เป็นทางเลือกที่เทียบกับ CPU path ตามจุดตัดที่วัดได้ ไม่ใช่ทางเดียวเมื่อ miss
   - **ข้อกำหนดความถูกต้องบังคับ (Strict Partition Invariant & Foveated Double-Count Guard):** ในแต่ละ `(step, layer)` ทุก Page ต้องอยู่ในชุดใดชุดหนึ่ง **เพียงชุดเดียว** จาก `{GPU-exact, CPU-exact, DMA-exact, Coarse}` โดย **snapshot residency map แบบ atomic ทันทีที่ออก $Q_t^{(\ell)}$** (เพื่อไม่ให้ async promotion หรือ late prefetch ที่มาถึงกลาง step ทำให้นับหน้าซ้ำ) และ **ทุกหน้าที่คำนวณแบบ Exact ทั้งฝั่ง GPU-exact, DMA-exact และ CPU-exact ต้อง mask `(K_mean, V_mean)` ของหน้านั้นทิ้งฝั่ง GPU** ก่อนทำ Online Softmax Merge เพื่อป้องกันการนับน้ำหนักซ้ำ (double counting)

#### Hit-Rate-Gated Async Promotion (v2.4, แนวทาง `ExpertCache` ของ Strata-xeno)
- **Per-Layer Slot Budget (`R4.2g`):** แยกโควตา VRAM Ring Buffer อิสระต่อชั้น Full Attention (ห้ามใช้ global counter รวมทุกชั้น)
- **Windowed Hit-Rate Tracking:** บันทึกอัตราการถูกเลือก (hit count / hit rate ในหน้าต่าง `W` steps หรือ LFU-decay) ต่อ `(layer, page_id)`
- **Promotion Rule:** หน้าที่ miss แบบครั้งคราว (hit rate ต่ำกว่าจุดตัด `θ_promote`) ให้ CPU คำนวณต่อไป ไม่ย้ายขึ้น VRAM เพื่อกัน thrashing และประหยัด PCIe เฉพาะหน้าที่ hit rate ในช่วงเวลาหนึ่งสูงเกิน `θ_promote` (หรือถูก **Signal B** / MTP verify ป้อนกลับมาว่าต้องใช้ต่อเนื่อง) จึงเข้าคิว **Async PCIe Promotion** ขึ้น VRAM Ring Buffer โดยซ่อนเวลาโอนใน 3 ชั้น Gated DeltaNet
- **Adaptive Execution Cutoff (CPU Compute vs PCIe DMA):** จุดตัดระหว่าง "ให้ CPU คำนวณขนาน" กับ "ย้ายผ่าน PCIe DMA" ขึ้นกับจำนวนหน้า miss `k` และจำนวน concurrent slots `-np` **ไม่ล็อกค่าตายตัวใน RFC** แต่กำหนดจากผลวัดจริงบนเครื่องเป้าหมาย (Phase 1 microbenchmark) เช่นเดียวกับ `θ_promote`, `W` และนโยบาย (Phase -1 sweep)

#### ข้อกำหนดด้านวิศวกรรม (v2.4)
- **CPU Thread Dispatch:** ช่วง active decode ใช้ **lock-free spin-wait / busy-polling** ห้ามใช้ OS sleep/condvar ปกติที่มี wake latency 0.1–0.5 ms *(ตัวเลขจาก Update Brief)*
- **CPU-GPU Numerical Parity:** CPU SIMD kernel (`AVX2`/`AVX-512`) ต้องรองรับ KV format เดียวกับ GPU (`q8_0` / FP16) และต้องผ่าน unit test parity เทียบกับ GPU Exact Attention ก่อนเข้า Phase 1
- **Reuse จาก Strata-xeno:** Residency Table (`slot_of` → slot / `kNotResident`), per-layer slot allocation (`R4.2g`), async `fill_slot`, `verify_slot` (`include/strata/core/expert_cache.hpp`) และโครงสร้าง CPU worker pool / SIMD ใน `src/kernels/cpu/` ร่วมกับ `kv_stream.hpp` (ADR 0001) — ตอนนี้ `src/kernels/cpu/` ยังไม่มี kernel attention CPU Partial Attention จึงเป็นโค้ดใหม่

#### MTP / Speculative Decoding (`n_q > 1`) & `O(1)` Epoch-Stamped KV Rollback (v2.7)
- **MTP / Speculative Decoding (`n_q > 1`) — Overlap-Aware Union Selection + Verification-Guided Reuse (แนวทาง `SSV` + `Vegas`):**
  - **Draft Phase:** Draft tokens อ่านเฉพาะ Sink+Recent + VRAM Ring Buffer + Foveated Summary (**Zero Miss, Zero PCIe, Zero CPU**)
  - **Verify Phase (`n_q > 1` parallel queries):** แทนที่จะแยก Top-M อิสระต่อ draft token (ซึ่งทำให้หน้า miss บานเป็น `n_q×`) ให้รวมเป็น **Overlap-Aware Union Page Set** เดียว (ภายใต้เพดาน `M_union` ที่วัดใน Phase 1) แล้วรัน **Batched CPU Partial Attention** บนหน้าที่ miss ซึ่งอ่าน KV จาก Host RAM ครั้งเดียวแต่คูณกับทั้ง `n_q` queries พร้อมกัน (ช่วย amortize DDR5 bandwidth ต่อ token) จากนั้นนำผล attention จริงของรอบ Verify ป้อนกลับเข้า **Hit-Rate-Gated Promotion** เพื่ออัปเดต Ring Buffer ให้รอบ Draft ถัดไป
- **`O(1)` Epoch-Stamped KV Rollback & Forking (ปิดข้อกำหนด MIP และ Rejected Drafts):**
  - **Valid-Page Horizon:** เมื่อย้อนตำแหน่งจาก `T → T'` ไม่ต้องลบข้อมูลใน Tier 0 Summaries หรือ Tier 2 NVMe แค่เลื่อนตัวชี้ `n_valid_pages = floor(T' / 64)` (`O(1)`) ส่วนหน้าขอบที่ขาดครึ่ง (`p_edge`) อยู่ใน Recent Window (Tier 0) เสมอ แค่ปรับความยาว valid ของ Recent Window
  - **Epoch-Stamped Append-Only N-gram Postings:** เก็บอาเรย์ generation ต่อหน้า `page_gen[page_id]` (1 `uint32_t` ต่อหน้า) และให้ posting list ของ Tier 1 N-gram Index เก็บคู่ `(page_id, gen)` โดย `gen = page_gen[page_id]` ณ เวลาที่เขียนหน้า; ตอน rollback แค่ตั้ง `n_valid_pages = floor(T' / 64)` (`O(1)` — หน้า prefix `0 .. n_valid_pages - 1` ยังคง `page_gen` เดิมไว้ครบไม่หาย) เมื่อ fork เขียนหน้าใหม่ที่ตำแหน่ง `page_id` เดิมจึงเพิ่ม `page_gen[page_id] += 1` (`O(1)`) แล้วกรอง `page_id < n_valid_pages && gen == page_gen[page_id]` ตอน lookup พร้อม lazy trim และ invalidate slots ใน Ring Buffer ที่ `page_id >= n_valid_pages`
  - **Rejected Speculative Drafts:** Draft tokens ที่ยังไม่ผ่าน verify อยู่ใน scratch buffer ของ Recent Window เท่านั้น ยังไม่ flush เข้า Summary / N-gram Index / Tier 1 / Tier 2 → การทิ้ง rejected drafts มีต้นทุนเป็น `O(1)` (ไม่ต้องย้อน metadata)

#### Session Map Snapshot, Pre-warm, NVMe Pre-staging & Optional Attention Hot-Page Map Export (v2.6–v2.7)
- **Session Map Snapshot & Pre-warm (Phase 2 — Engine-Internal):** หลังจบแต่ละเทิร์นหรือเมื่อ pause/swap session ลง Tier 2 NVMe ให้บันทึก **Session Map Snapshot** คู่กับไฟล์ KV ได้แก่ (1) **Hot-Page Residency Map** และสถานะ windowed hit-rate ต่อชั้น (2) **Key Summary** (`K_min`/`K_max` หรือ **Hybrid RoPE-Invariant Bound**), (3) **Foveated Summary (`K_mean`/`V_mean`)**, และ (4) **N-gram Inverted Index** ของ session นั้น
  - **ตอน Resume:** โหลด summary กลับ Tier 0 และ N-gram index กลับ Tier 1 โดยไม่ต้องคำนวณใหม่ จากนั้นสั่ง **Pre-warm** ดึงเฉพาะ Hot Pages ชุดล่าสุดจาก NVMe/RAM ขึ้น **Delta-Page Ring Buffer** ก่อนเจน token แรก เพื่อลด cold-start miss (แนวคิดการจำ placement ข้ามรอบแบบเดียวกับ `--expert-profile-save` ของ Strata-xeno)
- **Tier 2 NVMe → Tier 1 RAM Async Pre-staging & Split Cold-Miss Policy (v2.7 — Phase 2):**
  - **Async Pre-staging:** หน้าใน Tier 2 NVMe ที่คะแนน `Q · K_mean` (Signal C) หรือ Key Summary เริ่มไต่ขึ้นติดอันดับรองลงมา (Top-`k_prestage` เหนือเกณฑ์ที่วัดใน Phase 2) ให้สั่ง **Async Read จาก NVMe ขึ้นมาพักรอใน Tier 1 Host RAM ล่วงหน้า**
  - **Split Cold-Miss Policy (กรณีหน้าใน NVMe ถูกเลือกกระทันหันโดยไม่ได้ pre-stage ไว้):** แยกปฏิบัติตามประเภทสัญญาณ (1) **Axis 1 Semantic Cold Miss ทั่วไป** → ไม่ block GPU ใช้ **Foveated Summary แทน 1 step** พร้อมสั่ง Async NVMe → RAM Read สำหรับ step `t+1`; (2) **Axis 2 N-gram Pin หรือ High-Spike Outlier Miss** (คะแนนพุ่งโดดจากหน้าอื่น = ดึง needle/ตัวเลขเฉพาะ) → ใช้ **Synchronous NVMe Read** เพื่อปกป้อง Needle Recall (เกณฑ์ spike วัดใน Phase 2 ไม่ล็อกล่วงหน้า)
- **Optional Attention Hot-Page Map Export (Opt-in Engine Telemetry):** เนื่องจาก DKV เป็นงานวิจัย Inference Engine อิสระ (ไม่ผูกติดเฉพาะ MIP) จึงเปิดทางเลือกแบบ **opt-in** ให้ client หรือ coding agent ภายนอกดึง **Attention Hot-Page Map** (รายการหน้า/ช่วง token ที่ attention ให้น้ำหนักสูงสุดในเทิร์นล่าสุด) ออกมาเป็น metadata เพื่อนำไปสร้างบริบทต่อท้าย prompt รอบถัดไปได้เอง
  - **ข้อบังคับความปลอดภัยของ Prefix Cache & ขอบเขต MIP:** หาก client นำผลจาก map ไปเติมใน prompt **ต้องต่อท้ายสุด (append-only)** เท่านั้นเพื่อไม่ให้ prefix KV cache พัง และกลไกนี้ปิดเป็นค่าเริ่มต้น (opt-in) ไม่เคยแทรกหรือส่งข้อมูลเข้า token channel ของ MIP

---

## 3. การคำนวณฟิสิกส์จริงบน Qwen3.5-4B (ค่าที่วัดได้จริงบนเครื่อง)

อ้างอิงค่า KV จริงของ [Qwen3.5-4B](https://github.com/codespaceDrifter/qwen3.5_interp/blob/main/qwen_architecture.md) (8 ชั้น Full Attention: **~21.5 KB/token ที่ `q8_0`** หรือ **~36 KB/token ที่ FP16**, `P = 64 tokens/page`, All-KV-Head Layer Page = **~172 KB/page/layer ที่ `q8_0`**):

| กรณีใช้งาน (Qwen3.5-4B, `q8_0` KV) | Full Dense KV ใน VRAM | Tiered Dual-Axis KV (เสนอใหม่) | ฟิสิกส์ PCIe Transfer (Per-Layer Delta) |
| :--- | :--- | :--- | :--- |
| **1 Session × 262K tokens** | ~5.6 GB *(พอใส่ใน 16 GB ได้)* | **~0.44 GB** (Sink/Recent 4K + Summary + Ring 64 หน้า + `K_mean/V_mean` ~0.09 GB; ค่าคำนวณของ v2.3 ยังไม่ได้วัด) | ~2–5 Delta Pages/step/layer ≈ **~3–7 MB/step รวม 8 ชั้น (~0.15–0.3 ms บน PCIe Gen4 x16)** |
| **Multi-Slot (`-np 13`) × 262K tokens** | **~73.2 GB** *(ล้น VRAM ขาด)* | **~5.7 GB VRAM** (ค่าคำนวณของ v2.3 รวม `K_mean/V_mean` ยังไม่ได้วัด) + Host RAM/SSD Pool | Speculative Prefetch ซ่อนใน DeltaNet + miss เสิร์ฟด้วย CPU Partial Attention หรือ Demand Fetch (cap ≤ 8 หน้า/ชั้น) ตามจุดตัดที่วัดได้ (v2.4) |
| **Pure Transformer 32B (1 Session × 128K FP16)** | **~32–40 GB** *(ล้นการ์ดจอ 16 GB)* | **~2.5–3.5 GB VRAM** (ยังไม่รวม `K_mean/V_mean` ของ v2.3 ซึ่งตามสัดส่วน `1/64` จะเพิ่มราว 0.5–0.63 GB เป็นค่าคำนวณ ยังไม่ได้วัด) + Host RAM/SSD Pool | Cross-layer speculative prefetch + CPU Partial Attention หรือ Demand Fetch cap ตามจุดตัด (v2.4) |

---

## 4. ความเข้ากันได้ข้ามสถาปัตยกรรมโมเดล (Cross-Architecture Portability)

| สถาปัตยกรรมโมเดล | รูปแบบ Page Serialization | กลยุทธ์ Speculative Prefetch | ระดับความคุ้มค่า |
| :--- | :--- | :--- | :--- |
| **Hybrid Linear + Full Attn** *(Qwen3.5-4B, Jamba, Nemotron-H)* | All-KV-Head Page เฉพาะชั้น Full Attention (20–25% ของโมเดล) | ใช้ 3 ชั้น Linear/DeltaNet ที่คั่นเป็นหน้าต่าง Speculative Prefetch ฟรี | **คุ้มที่สุดในโหมด Multi-Slot / 512K+** |
| **Pure Transformer (GQA / MHA)** *(Llama, Qwen3, Mistral, Gemma)* | All-KV-Head Page ทุกชั้นที่เป็น Global Attention (ข้ามชั้น SWA) | Cross-Layer Proxy Prefetch (`ℓ` คาดการณ์ให้ `ℓ+1` แบบ InfiniGen) | **คุ้มทันทีตั้งแต่ Single-Session 32K–64K+** |
| **MLA (Multi-Head Latent Attn)** *(DeepSeek-V3 / V4)* | **Compressed Latent Vector ($c_t^{KV}$)** + Decoupled RoPE Key | Cross-Layer Proxy Prefetch | **เบาและเร็วที่สุด** (ขนาด Page เล็กกว่า GQA 5–10 เท่า) |
| **Pure SSM / RNN** *(Mamba ล้วน, RWKV ล้วน)* | ไม่มี KV Cache | ไม่ต้องใช้ | ใช้ External Micro-RAG (DKS) แทน |

---

## 5. แผนป้องกันข้อโต้แย้งหลัก 8 ข้อ (Adversarial Defense Matrix)

| # | ข้อโต้แย้งที่คาดว่าจะถูกโจมตี | Root Cause | กลไกป้องกันและคำตอบเชิงระบบ |
| :--- | :--- | :--- | :--- |
| **1** | *"หน้า Delta ใหม่จาก $Q_t^{(\ell)}$ prefetch ล่วงหน้าไม่ได้"* | $Q_t^{(\ell)}$ เกิดหลังชั้นก่อนหน้าจบ | แยกชัดเจนเป็น **2 เส้นทาง:** Speculative Prefetch (N-gram + proxy/step ก่อนหน้า ซ่อนใน 3 ชั้น DeltaNet) และ Path 2 สำหรับหน้าที่คาดพลาด ซึ่งตั้งแต่ v2.4 ไม่ต้อง block GPU: **CPU Partial Attention** คำนวณหน้าที่ miss ขนานกับ GPU แล้วรวมด้วย Online Softmax Merge (ข้าม PCIe แค่ `Q` และ `(O, m, l)`) ส่วน Blocking Demand Fetch (cap ≤ 8 หน้า/ชั้น) เป็นทางเลือกตามจุดตัดที่วัดได้ และ Hit-Rate-Gated Promotion กันหน้าที่ใช้ครั้งเดียวไม่ให้ไล่หน้าที่ใช้บ่อยออกจาก Ring Buffer |
| **2** | *"NVMe SSD ช้าเกินกว่าจะอ่าน KV Pages ทุก token decode"* | NVMe Gen4 (~6–7 GB/s) รับ random read ทุก step ไม่ไหว | **ไม่ได้อ่าน NVMe ตรงทุก token:** ใช้ **Host RAM เป็น Warm Tier** รับส่ง Delta Pages ผ่าน PCIe (หรือให้ CPU คำนวณหน้าที่ miss ในที่ ตั้งแต่ v2.4) และใช้ NVMe SSD เป็น Cold Tier สำหรับหน้าเย็น/Paused Session เท่านั้น |
| **3** | *"N-gram Pinning ดูแค่ token ล่าสุดจะพลาดคำถาม NIAH"* | คีย์เวิร์ดมักอยู่ใน User Prompt แต่ตอนตอบ token ล่าสุดเป็นคำทั่วไป | ใช้ **Two-Window Pinning:** Turn-Persistent Query Pin ค้างคีย์จาก User Prompt ตลอดเทิร์น + Sliding `<think>`/Output Window Pin (64–128 tokens) จำกัดโควตา ≤ 25% ของ Top-M |
| **4** | *"Sparse KV อาจทำลายงาน Long Reasoning โดยที่ `ΔPPL` ไม่ขยับ หรือโมเดลมั่นใจผิดๆ ในเทิร์นปัจจุบัน"* | พลาดหน้าสำคัญ (confident-wrong omission) หรือ error สะสมแบบ autoregressive ข้ามเทิร์น | ใช้ **KV-ECC (v2.9):** ตรวจ Dual Syndrome ฟรีทุก step (**S1 `ρ_coarse`** จับกรณีมั่นใจผิดๆ + **S2 `Δ_logit`** จับจุดลังเล) → Inline `+M` CPU Auto-Correct *ก่อน* ปล่อย token + **Patrol Scrubbing** (Turn-Boundary Clean KV Refresh) ล้าง pollution ข้ามเทิร์นเป็น 0% และวัด `right→wrong` บน `MATH-500` / `DeepMind` |
| **5** | *"การดึงบางหน้ากลับมาจะทำให้ RoPE หรือ Causal Mask เพี้ยนไหม?"* | ความเข้าใจผิดว่าเป็นการประกอบบริบทใหม่ | **ไม่เพี้ยน:** ทุกหน้าเก็บค่า KV และมุม RoPE ตามตำแหน่งจริงใน trajectory เดิม Attention kernel แค่คำนวณ `Q_t · K_p^T` บน subset ของหน้าเดิม |
| **6** | *"จะเกิดอะไรขึ้นถ้าเจอโจทย์ที่ต้องสรุปเอกสารทั้ง 200K tokens พร้อมกัน?"* | Sparse selection ไม่ได้เห็นทุกหน้าพร้อมกันใน step เดียว | ตั้งแต่ v2.3 หน้าเย็นทุกหน้ายังเห็นเป็นภาพรวมหยาบผ่าน **Foveated `(K_mean, V_mean)`** และตั้งแต่ **v2.9** เมื่อ **KV-ECC** จับได้ว่า $\rho_{\text{coarse}}$ สูงต่อเนื่อง ระบบจะเปิด **Auto I-Frame Async Background Sweep** ให้ CPU กวาด Full Exact KV (หรือ `LOD 3` Mipmap) ใน Host RAM ขนานเบื้องหลังโดย GPU ไม่ stall *(ยังมี I-Frame lag ระดับหลาย token ตามที่ระบุใน Explicit Limitations)* |
| **7** | *"MTP / Speculative Decoding (`n_q > 1`) จะทำให้หน้า miss บานเป็น `n_q×` ไหม?"* *(v2.7)* | `n_q` draft queries เลือก Top-M ต่างกันในรอบ verify | Draft phase ใช้เฉพาะ VRAM Ring Buffer + Foveated (zero miss); Verify phase ใช้ **Overlap-Aware Union Selection** + **Batched CPU Partial Attention** (อ่าน Host RAM ครั้งเดียวใช้ได้ทั้ง `n_q` queries) |
| **8** | *"การย้อน KV (KV Rollback / Forking / Rejected Drafts) ต้องตามลบ 4 โครงสร้างหรือไม่?"* *(v2.7)* | Summary, N-gram Index, Ring Buffer และ NVMe อาจค้างข้อมูลเก่า | ใช้ **`O(1)` Epoch-Stamped Rollback:** เลื่อน `n_valid_pages`, ใช้ `page_gen[page_id]` ต่อหน้า (เพิ่มเมื่อเขียนหน้าใหม่หลัง fork) กรอง N-gram postings แบบ `O(1)` + lazy trim โดยไม่กระทบ prefix เดิม, หน้าขอบอยู่ใน Recent Window เสมอ และ rejected drafts อยู่ใน scratch buffer จึง rollback เป็น `O(1)` |

---

## 6. แผนการทดสอบแบบล้มล้างสมมติฐานได้ (Falsifiable Validation Gates)

> **v2.4:** ตัวชี้วัดและเกณฑ์ที่เขียนว่า "Demand Fetch" (Count, ≤ 5 หน้า, Stall Time) หมายถึงจำนวน **miss** ทั้งหมด ไม่ว่าจะเสิร์ฟด้วย CPU Partial Attention หรือ Demand Fetch โดยรายงานแยกสองทางด้วย

| เฟส | การทดสอบ, แหล่งข้อมูล และแขนเปรียบเทียบ | ตัวชี้วัดหลัก (Metrics) | เกณฑ์ผ่านขั้นต่ำ (Pass Gate) |
| :--- | :--- | :--- | :--- |
| **Phase -1: Offline Q/K/V Trace-Replay** *(ทำก่อนเขียน CUDA Kernel — Lean Core v2.9)* | **แหล่ง Trace:** Dump เทนเซอร์ **`Q`, `K`, `V` ของ 8 ชั้น Full Attention พร้อม reference attention outputs / logits** ใหม่ 1 รอบด้วย **Hugging Face `transformers`** (หรือรัน online hook replay ใน `transformers` เพื่อลดพื้นที่เก็บ `V`; ดู `ERRATA.md` `DKV-04`; งานวิจัย engine แยกจาก MIP)<br>**ชุดข้อมูล:** คัดเฉพาะ trajectory ของ **`MATH-500` / `DeepMind` ที่มีความยาว thinking > 8K tokens** และโจทย์ภาพรวมเอกสาร / Dense Global Synthesis<br>**หมายเหตุ v2.8–v2.9:** แขน `K_var`, `Top-p Pages`, `P_summary = 32`, Importance-Weighted `V_mean` และ Signal A ถูกตัดออกจาก Phase -1 Core (ดู [`docs/ERRATA.md`](ERRATA.md) `DKV-01`–`DKV-03`) | 1. Temporal Page Reuse Rate (%) ระหว่าง step $t-1 \to t$<br>2. Speculative Prefetch Hit Rate (%) (Signal B + Promotion)<br>3. Miss Count ต่อ step/layer<br>4. Attention Mass Recall (%) เทียบ Full Dense **(รวม Per-Head min/p10 across heads)**<br>5. **Foveated Ablation (v2.3/v2.8):** `+ K_mean/V_mean` vs Sparse-Only วัด `ΔPPL` และโจทย์ภาพรวมเอกสาร พร้อมเทียบ **Pre-RoPE `pos_mid` + `ln(P)`** กับ Post-RoPE mean<br>6. **Promotion Policy & `θ_promote` Sweep (v2.4):** เทียบ LFU-decay vs windowed hit-rate vs LRU และค่า `θ_promote` วัด VRAM Ring Buffer Hit Rate, CPU miss load และ Async Promotion traffic<br>7. **Hybrid RoPE-Invariant Bound + Exact Rotation Slack Ablation (v2.7/v2.8):** เทียบ Post-RoPE `K_min/K_max` กับ Pre-RoPE low-freq `[K_min, K_max]` + Rotation Slack + high-freq Max Radial Norm `r_max` + Channel DC-Centering — วัด False-Positive Rate, Mass Recall และยืนยันจุดแบ่งความถี่ RoPE<br>8. **Retrieval-Head Calibration & Per-KV-Head Ablation (v2.7):** All-KV-Head `sum`/`max` vs Retrieval-Head Per-KV-Head Budget/Storage — วัด Per-Head min/p10 Mass Recall และขนาด VRAM/DMA<br>9. **KV-ECC Dual-Syndrome Sweep (`τ_coarse`, `δ`, `h_halo`, v2.9):** sweep ค่า `τ_coarse` (S1 `ρ_coarse`) และ `δ` (S2 `Δ_logit`) วัดสัดส่วน step ที่ trigger Inline `+M` Auto-Correct (1–2 hops), อัตราจับกรณี *confidently-wrong* และผลของ **Boundary Halo**<br>10. **Auto I-Frame Dynamic Superblock (`K_sb, V_sb, b_sb`) & `LOD 3` Mipmap Ablation (v2.9):** จำลอง I-Frame background lag (เช่น 4, 8, 16 steps), sweep จำนวน superblocks `N_sb` และ Query-Drift Guard `τ_drift` พร้อมเทียบ Full Exact vs `LOD 3` (`P = 8`) บนโจทย์ Dense Global Synthesis วัด `ΔPPL` และ output cosine/KL เทียบ Full Dense | 1. Temporal Page Reuse ≥ 85%<br>2. Miss เฉลี่ย ≤ 5 หน้า/step/layer<br>3. ยืนยัน `Hybrid RoPE-Invariant Bound + Exact Rotation Slack` และจุดแบ่งความถี่ RoPE จากผลวัด<br>4. ยืนยัน `Retrieval-Head Per-KV-Head Budget` (หรือ `sum` vs `max`) ก่อนเขียน CUDA kernel<br>5. ยืนยันสูตร Pre-RoPE `pos_mid` + `ln(P)` จาก Foveated Ablation<br>6. เลือก promotion policy, `θ_promote`, `τ_coarse`, `δ`, `S_dense`, `h_halo`, `N_sb`, `τ_drift` และ `LOD 3` จากผล sweep ไม่ล็อกล่วงหน้า (v2.9) |
| **Phase 0: Quality, Needle & Long Reasoning** | เทียบ 5 แขนบน **RULER / Multi-Query NIAH** (32K–262K), **Multi-Turn Chat**, **Dense Global Synthesis** **และชุด Long Reasoning (`MATH-500`, `DeepMind` ชุดเดียวกับ `stack`):**<br>1. **Full Dense KV (`q8_0`/FP16)** (Control)<br>2. **Uniform INT4 KV** (Baseline)<br>3. **Quest-Only** (ไม่มี N-gram Pin)<br>4. **DKV Lean Core (v2.9: Hybrid Bound + Boundary Halo + KV-ECC + Auto I-Frame Sweep)**<br>5. **DKV without KV-ECC Patrol Scrubbing / Auto I-Frame** *(Ablation วัด multi-turn KV pollution และ Dense Global Synthesis)* | 1. `ΔPPL` เทียบ Full KV<br>2. Single-Token/ID Needle Recall (%) (รวม boundary-split needles)<br>3. **`right→wrong` บน `MATH-500` / `DeepMind`** (paired sign test, ดู `README.md`)<br>4. VRAM Peak (GB)<br>5. **Rollback Exactness (v2.7):** ย้อน `T → T'` แล้ว fork ต่อ เทียบ Full Dense KV<br>6. **Multi-Turn Pollution Drift & Dense Global Synthesis (v2.8–v2.9):** `ΔPPL` / recall หลัง 5–10 เทิร์น และคะแนนสรุปเอกสารทั้งเล่ม (มี vs ไม่มี KV-ECC Scrubbing & Auto I-Frame) | 1. `ΔPPL ≤ 0.05` เทียบ Full KV<br>2. Needle Recall ≥ 99% ของ Full KV และชนะ Quest-Only<br>3. **`right→wrong` บนชุด Reasoning = 0 (หรือผ่านเกณฑ์ non-regression / paired sign test)**<br>4. ลด VRAM ลง ≥ 80%<br>5. `O(1)` Epoch-Stamped Rollback ไม่เหลือ stale summary/posting หลังย้อนตำแหน่ง<br>6. KV-ECC Patrol Scrubbing ปิด multi-turn drift และ Auto I-Frame Sweep ชนะ Foveated-only บน Dense Global Synthesis (v2.9) |
| **Phase 1: Multi-Slot Concurrency & Throughput** | วัด Decode Throughput (tok/s) และ PCIe/DDR5 Contention บน Multi-Slot (`-np 8` ถึง `-np 13`) ที่บริบท 64K–262K ภายใต้ **Captured CUDA Graph** ของ `Strata-xeno` | 1. Ring Buffer Hit Rate (%)<br>2. Miss Stall Time (ms/step)<br>3. Decode tok/s เทียบ Full Dense VRAM baseline (และ short-context bypass)<br>4. **Per-Batch PCIe Stall Exposure (v2.3):** กราฟ Per-Batch PCIe Stall Time (ms/batch step) เทียบจำนวน `-np`<br>5. **CPU-vs-PCIe Crossover Microbenchmark (v2.4, ทำก่อนล็อก heuristic):** วัด wall-clock จริงของ `T_cpu_partial(k, np)` เทียบ `T_pcie_dma(k, np)` ที่ `k ∈ {1, 2, 4, 8, 16, 32}` และ `-np ∈ {1, 4, 8, 13}`<br>6. **เทียบ 2 แขน (v2.4):** (1) Blocking Demand Fetch กับ (2) CPU-First on Miss + Hit-Rate-Gated Promotion วัด Per-Batch Stall Time และ Decode tok/s<br>7. **KV-ECC Inline Auto-Correct Tail Latency (v2.9):** p95 / p99 เมื่อ `+M` CPU Burst ทำงาน (1–2 hops) โดยคงรูป GPU CUDA Graph คงที่<br>8. **MTP / Speculative Verify (`n_q > 1`) & Prefill Async Indexing (v2.7):** วัดขนาด Overlap-Aware Union, acceptance rate, Batched CPU Partial Attention throughput และตรวจว่า Token-ID Direct Async N-gram Index ไม่เพิ่ม TTFT<br>9. **Auto I-Frame Async Sweep & Patrol Scrubbing Cost (v2.9):** วัด DDR5 contention ต่อ CPU Miss ระหว่าง I-Frame Sweep (1 slot และ Multi-Slot round-robin) และเวลา Turn-Boundary Scrubbing | 1. Ring Buffer Hit Rate ≥ 85%<br>2. Decode Throughput คงไว้ได้ ≥ 90% ของ baseline (และคง CUDA Graph capture ได้ 100%)<br>3. ตั้งจุดตัด CPU vs PCIe จาก Crossover Curve ที่วัดได้ (v2.4) ไม่ล็อกล่วงหน้า<br>4. KV-ECC Inline Auto-Correct p95/p99 และ Auto I-Frame Async Sweep (Round-Robin) ไม่ทำให้ GPU stall หรือดึง Multi-Slot decode สะดุด (หาก CPU miss ล้นจริงจึงเปิด Signal A เป็น Phase 1.5 ดู `ERRATA.md` `DKV-03`)<br>5. MTP (`n_q > 1`) คง acceptance rate และไม่ติด union-miss blowup (ตั้ง `M_union` จากผลวัด); Prefill async N-gram indexing ไม่เพิ่ม TTFT อย่างมีนัยสำคัญ |
| **Phase 2: Cold SSD Tier & Session Swap** | บังคับย้าย Cold Pages ลง NVMe SSD และทดสอบสลับ Session ไปมาภายใต้เพดาน `max_kv_ssd_gb` (รวม Chunked Dense Prefill ตอน resume) พร้อมเทียบ Resume ที่มี **Pre-warm จาก Session Map Snapshot (v2.6)** กับไม่มี Pre-warm และทดสอบ **NVMe → RAM Async Pre-staging + Split Cold-Miss Policy (v2.7)** | 1. Cold Page Promotion Latency<br>2. Session Resume TTFT เทียบ Re-Prefill ใหม่ทั้งหมด<br>3. **Cold-Start Miss Rate หลัง Resume (v2.6):** อัตรา miss ในช่วง `N` tokens แรกหลัง resume (มี Pre-warm vs ไม่มี Pre-warm) และเวลาโหลด summary/index โดยไม่สร้างใหม่<br>4. **NVMe Pre-staging Hit Rate & Split Cold-Miss Latency/Recall (v2.7):** อัตราหน้าที่ถูก pre-stage จาก NVMe → RAM ทันก่อนใช้จริง และเทียบ 1-step Foveated fallback vs sync NVMe read บน Needle/Latency | 1. Session Resume เร็วกว่าการ Re-Prefill ใหม่ ≥ 5 เท่า และไม่เกินเพดาน `max_kv_ssd_gb`<br>2. Pre-warm จาก Session Map Snapshot ลด cold-start miss หลัง resume ได้จริง (ตั้งหน้าต่าง `N` และขนาด pre-warm จากผลวัด Phase 2 ไม่ล็อกล่วงหน้า)<br>3. Optional Attention Hot-Page Map Export (หากเปิดใช้) เป็น opt-in และไม่ทำให้ prefix KV cache พัง<br>4. ตั้ง `k_prestage` และเกณฑ์ spike ของ Split Cold-Miss Policy จากผลวัด Phase 2 ไม่ล็อกล่วงหน้า (v2.7) |

---

## 7. เอกสารอ้างอิงทางเทคนิค (References)

1. **Query-Aware Page Bounding-Box Sparsity:** [Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference (arXiv:2406.10774)](https://arxiv.org/abs/2406.10774)
2. **Low-Rank Key + Offloaded Value KV System:** [ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference (arXiv:2410.21465)](https://arxiv.org/abs/2410.21465)
3. **Speculative KV Prefetching from Host RAM:** [InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management (arXiv:2406.19707)](https://arxiv.org/abs/2406.19707)
4. **Recallable Paged KV Eviction (Bounding-Volume):** [ArkVale: Efficient Generative LLM Inference with Recallable Key-Value Eviction (NeurIPS 2024 / OpenReview)](https://openreview.net/pdf?id=4oAt5L4lYe)
5. **Per-Layer Prefetch Deadline & Exposure Modeling:** [SlackTier: NVMe Offloading & Prefetch Window Study (arXiv:2611.13413)](https://arxiv.org/html/2611.13413v1)
6. **Target Hybrid Architecture (8 Full Attn + 24 Gated DeltaNet):** [Qwen3.5-4B Architecture Notes](https://github.com/codespaceDrifter/qwen3.5_interp/blob/main/qwen_architecture.md)
7. **Additional Prior Art Referenced in v2.7 (to be read and recorded in `docs/research/` before detailed citation):** DuoAttention, Ada-KV, RazorAttention (Retrieval vs Streaming heads & per-KV-head budget); EliteKV (RoPE frequency selection); TidalDecode & R-KV (cache correction & reasoning-aware allocation); Vegas & SSV (verification-guided sparse reuse & overlap-aware speculative verification).
