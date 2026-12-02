# Dynamic KVCache (DKV): Dual-Axis Tiered Paging Architecture (v2.7)

> เดิมชื่อ: Hybrid Dual-Axis Tiered KV Cache: Near-Lossless Memory Compression & Long-Context Recall Architecture (v2.2)

> **สถานะเอกสาร:** Architecture RFC v2.7 (2026-12-02: **Scrutinize Structural Fixes** — ปิดจุดอ่อนทั้ง 7 ข้อเทียบกับ Full Dense KV จากการตรวจ `/scrutinize`: (1) **Overlap-Aware Union Selection + Verification-Guided Reuse** สำหรับ MTP/Speculative Decoding `n_q > 1`, (2) **Hybrid RoPE-Invariant Bound** + Channel DC-Centering แก้ bounding-box หลวม, (3) **Retrieval-Head Calibration + Per-KV-Head Budget** ปกป้อง Specialized Retrieval Heads, (4) **Tier 2 NVMe → Tier 1 RAM Async Pre-staging + Split Cold-Miss Policy**, (5) **`O(1)` Epoch-Stamped Rollback** ปิดข้อกำหนด KV Rollback ของ MIP และ rejected drafts, (6) **Uncertainty-Gated Burst** ลด error compounding ใน `<think>`, และ (7) **Token-ID Direct Async N-gram Index** กันคอขวด prefill — ไม่ล็อกค่า threshold ใดก่อนวัดจริงใน Phase -1 / Phase 1 / Phase 2)  
> **v2.6:** Architecture RFC v2.6 (2026-12-02: เพิ่ม **Session Map Snapshot & Pre-warm** สำหรับ Phase 2 เพื่อบันทึกแผนที่ KV หลังจบเทิร์น/เมื่อ pause แล้ว pre-warm เฉพาะหน้า Hot ขึ้น Delta-Page Ring Buffer ทันทีตอน resume โดยไม่ต้องสร้าง summary/index ใหม่ และ **Optional Attention Hot-Page Map Export** แบบ opt-in สำหรับ client/agent ภายนอก นอก MIP token channel — ค่า `N` ของหน้าต่าง cold-start และเกณฑ์ pre-warm ไม่ล็อกล่วงหน้า ต้องวัดใน Phase 2)  
> **v2.5:** Architecture RFC v2.5 (2026-12-02 ตาม Update Brief v2.4 → v2.5 ของผู้พัฒนา: **High-Precision Approximation Upgrades** — **Foveated Variance Correction (`K_var`)**, **Adaptive Mass-Threshold Selection (`Top-p Pages`) + CPU Burst** และ **Summary Refinement Ablation** ทุกกลไกเป็น **แขน ablation ใน Phase -1** ที่ต้องวัดเทียบกับ v2.4 ก่อนล็อกเข้าสเปก kernel ห้ามฮาร์ดโค้ดค่าคงที่ที่ยังไม่ได้วัด)  
> **v2.4:** Architecture RFC v2.4 (2026-12-02 ตาม Update Brief v2.3 → v2.4 ของผู้พัฒนา: ปรับชั้นที่ 3 เป็น **Hybrid GPU-CPU Split Execution** — **CPU-First on Miss** (CPU Partial Attention + Online Softmax Merge + Foveated Double-Count Guard), **Hit-Rate-Gated Async Promotion** แบบ per-layer slot budget และ **Empirical CPU-vs-PCIe Cutoff** ที่ไม่ล็อกค่าไว้ใน RFC พร้อม gate ใหม่ใน Phase -1 และ Phase 1 ยังไม่มีตัวเลขที่วัดจริง ค่า cutoff และ threshold ทุกตัวต้องได้จาก Phase -1 และ Phase 1 microbenchmark เท่านั้น)  
> **v2.3:** Architecture RFC v2.3 (2026-12-02 ตาม Update Brief ของผู้พัฒนา ซึ่งเขียนไว้เป็น "v2.1 → v2.2" และนำมาลงบน v2.2 ของ repo นี้: เพิ่ม **Foveated Coarse-to-Fine Global Overview (`K_mean / V_mean`)**, **Engine-Internal Advance Prefetch Signals (Signal A / B / C)** และเกณฑ์วัดใหม่ใน Phase -1 และ Phase 1)  
> **v2.2:** Architecture RFC v2.2 (Locked for Phase -1 — ปิดครบทุกช่องว่างระดับสเปก: เพิ่ม Chunked Prefill & Offload Pipeline, ล็อกสูตรรวมคะแนนข้าม GQA Groups, และระบุแหล่ง Q/K Trace + เงื่อนไขความยาว > 8K tokens สำหรับ Phase -1)  
> **เป้าหมายหลัก:** ลดการใช้ VRAM ของ KV Cache ลง 80–95% โดยรักษาความแม่นยำใกล้เคียง Full KV (Near-Lossless) ผ่านการจัดเก็บแบบ **3-Tier Hierarchy (VRAM Hot Ring – Host RAM Warm Pool – NVMe SSD Cold Store)** ผสานระบบเลือกหน้า KV แบบ **Dual-Axis (GPU Key Bounding Box + CPU N-gram Inverted Index)** สำหรับงาน **High-Concurrency / Multi-Slot Serving**, **Extended Context (262K–1M+)** และ **Pure Transformers ขนาดกลาง–ใหญ่ (14B–32B+)**

---

## 1. ขอบเขตฝั่ง Inference Engine, จุดคุ้มทุนจริง และ Prior Art

### ขอบเขตความรับผิดชอบ (Engine Feature vs MIP Protocol)
- **เป็นฟีเจอร์ระดับ Inference Engine (`llama.cpp` patch หรือ `Strata-xeno`):** ทำงานในชั้นเดียวกับ KV quantization, attention kernel และ PCIe DMA ring manager
- **ไม่ใช่ MIP module และไม่ขัด `AGENTS.md`:** ไม่ส่ง hidden state ของโมเดลออกไปยัง MIP Protocol และไม่ผ่าน token channel ของ MIP (ภายใน engine มีเพียง **Signal A** ที่อ่าน residual hidden state ชั่วคราว $h_{\text{mid}}$ เพื่อทำ KV Prefetch & Attention Scheduling ของ engine เอง เป็นกลไก Engine-Internal เท่านั้น) — ตัว **MIP เป็นผู้รับผลประโยชน์ (Beneficiary)** ในแง่ที่ได้จำนวน concurrent slots มากขึ้นและบริบทยาวขึ้นต่อการ์ดจอ 1 ใบ

### คอขวดจริงของ KV Cache และจุดที่ระบบนี้โชว์พลังชัดที่สุด
1. **บนโมเดล Hybrid ขนาดเล็กอย่าง [Qwen3.5-4B](https://github.com/codespaceDrifter/qwen3.5_interp/blob/main/qwen_architecture.md)** (8 ชั้น Full Attention): จากการวัดจริง KV Cache กินเพียง **~21.5 KB/token ที่ `q8_0`** (หรือ **~32–40 KB/token ที่ FP16** → 262K tokens = ~5.6–10.5 GB) ซึ่ง 1 session เดี่ยวยังพอใส่ในการ์ดจอ 16 GB ได้ **จุดคุ้มทุนหลักบน 4B จึงอยู่ที่ High-Concurrency / Multi-Slot (`-np 13`, หลาย session พร้อมกันกิน 70–130+ GB)** และ **บริบทขยาย 512K–1M+**
2. **บน Pure Transformer ขนาดกลาง–ใหญ่ (14B–32B+, 40–64 ชั้น Full Attention):** KV Cache 1 session เดี่ยวที่ 32K–64K ก็ล้น VRAM 16 GB แล้ว ระบบนี้จึงปลดล็อกได้ตั้งแต่ single-session

### ตำแหน่งเมื่อเทียบกับงานวิจัยที่มีอยู่ (Honest Prior Art)
แนวคิดนี้ยืนอยู่บนรากฐานของ [Quest (arXiv:2406.10774)](https://arxiv.org/abs/2406.10774) (`K_min/K_max` bounding box), [ShadowKV (arXiv:2410.21465)](https://arxiv.org/abs/2410.21465) (offloaded value + summary keys), [InfiniGen (arXiv:2406.19707)](https://arxiv.org/abs/2406.19707) (speculative KV prefetching) และ [ArkVale (NeurIPS 2024)](https://openreview.net/pdf?id=4oAt5L4lYe) (recallable KV pages) โดยต่อยอดใน 3 จุดหลัก:
1. **Dual-Axis Page Selection:** เสริม **Query-Persistent + Sliding-Window N-gram Pinning** เข้ากับ `K_min/K_max` เพื่อกันพลาด single-token needle
2. **Explicit Two-Path Transfer (Speculative Prefetch vs Demand Fetch):** แยกชัดเจนระหว่างหน้าที่คาดการณ์และ prefetch ล่วงหน้าได้ กับหน้าที่เพิ่งรู้หลังคำนวณ $Q_t^{(\ell)}$ ซึ่งต้องดึงแบบ blocking ภายใต้ hard budget (v2.2–v2.3; ตั้งแต่ v2.4 หน้าที่ miss ให้ CPU คำนวณในที่ หรือดึงแบบ blocking ตามจุดตัดที่วัดได้ ดูชั้นที่ 3)
3. **Hybrid-Aware Prefetch Window:** ใช้ช่วงเวลาคำนวณของ 3 ชั้น Gated DeltaNet ที่คั่นระหว่าง Full Attention ใน Qwen3.5-4B เป็นหน้าต่างสำหรับ **Speculative Prefetch**

### สิ่งที่ระบบนี้ "ไม่" เคลม (Explicit Limitations)
- **ไม่เป็น Lossless 100% บนงาน Dense Global Synthesis:** งานที่ต้องอ่านและเฉลี่ยความสำคัญเท่าๆ กันทุกบรรทัดทั้ง 200K tokens ไม่ใช่จุดแข็งของ Sparse Page Recall ระบบนี้เน้น Near-Lossless บนงาน **Fact/Needle Recall, Multi-Hop QA, Long Reasoning และ Codebase Tracking** ตั้งแต่ v2.3 หน้าเย็นไม่ถูกตัดเป็นน้ำหนัก `0` อีกต่อไป แต่ยังเห็นเป็นภาพรวมหยาบผ่าน **Foveated `(K_mean, V_mean)`** (ชั้นที่ 2) จึงลดข้อจำกัดด้านภาพรวมเอกสาร แต่ยังไม่ครอบคลุมงานสรุปรายละเอียดระดับทุกประโยค
- **ไม่ใช้ Streaming Online-Softmax Full-KV Fallback จาก Host RAM ใน v2.3 (Explicit Non-Goal):** ช้าเกินไปสำหรับ real-time decode (~200–300 ms/step)
- **ไม่ยุ่งกับชั้น Recurrent / Linear State:** บนโมเดล Hybrid จัดการเฉพาะชั้น Full Attention ที่มี KV Cache เท่านั้น

---

## 2. โครงสร้างสถาปัตยกรรม 3-Tier Dual-Axis KV Cache

### ชั้นที่ 1: 3-Tier Memory Hierarchy (VRAM – Host RAM – NVMe SSD)
แบ่งข้อมูลออกเป็น **KV Pages ขนาดคงที่** (`P = 64 tokens/page`) โดยไม่เคยลบ KV ต้นฉบับทิ้งถาวร:

| ระดับชั้น | สิ่งที่เก็บอยู่จริง | ความละเอียด | หน้าที่เชิงระบบ |
| :--- | :--- | :--- | :--- |
| **Tier 0: VRAM (Hot)** | 1. `System Sink + Recent Window` (2K–4K tokens)<br>2. **Page Key-Summary (`K_min`, `K_max`)** ของทุกหน้าในบริบท<br>3. **Delta-Page Ring Buffer** (Active Recalled Pages เช่น 32–64 หน้าต่อชั้น)<br>4. **Foveated Summary (`K_mean`, `V_mean`)** หน้าละ 1 คู่ ของทุกหน้าในบริบท (v2.3)<br>5. *(ตัวเลือก ablation ของ v2.5)* `K_var` ต่อหน้า และ/หรือ summary ทุก 32 tokens (`P_summary = 32`) | 1. FP16/BF16 หรือ `q8_0`<br>2. INT8 (เล็กกว่า Full K 32–64 เท่า)<br>3. FP16/BF16 หรือ `q8_0`<br>4. `1/P` ของ KV เต็ม (≈ +0.09 GB ที่ 262K บน Qwen3.5-4B `q8_0`)<br>5. `K_var` ≈ +0.045 GB; `P_summary = 32` ≈ +0.09 GB (ค่าคำนวณ ยังไม่ได้วัด) | คำนวณ Attention แบบ Exact บนหน้าที่ถูกเลือก โดยใช้ VRAM รวมเพียง ~5–15% ของ KV เต็ม |
| **Tier 1: Host RAM (Warm)** | **Full-Precision KV Pages** ของ active sessions + **In-RAM N-gram Inverted Index** | FP16/BF16 หรือ `q8_0` | รับภาระส่ง **Delta Pages** ข้าม PCIe เข้า VRAM ระหว่าง decode เพื่อไม่ให้เกิด NVMe stall และตั้งแต่ v2.4 เป็นที่ที่ CPU คำนวณ Partial Attention บนหน้าที่ miss |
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
2. **Axis 2 — CPU N-gram Inverted Index (Two-Window Pinning):**
   - **Turn-Persistent Query Pin:** สกัด rare/high-IDF N-grams จาก **User Query ล่าสุด** ตอน Prefill แล้ว pin หน้าที่ match ค้างไว้ตลอดเทิร์น
   - **Sliding `<think>` / Output Window Pin:** สแกนหน้าต่างเลื่อน (64–128 tokens ล่าสุดใน `<think>` และคำตอบ) เพื่อ pin เอนทิตีหรือตัวเลขค่ากลางที่เพิ่งโผล่ระหว่าง reasoning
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

#### High-Precision Approximation Candidates (v2.5) — แขน ablation ใน Phase -1 ยังไม่ใช่สเปก
> **ทำไม (สมมติฐานจาก Update Brief ยังไม่ได้วัด):** Update Brief ระบุว่าความคลาดเคลื่อนที่เหลือของ v2.4 เทียบกับ Full Dense KV มาจาก 2 แหล่งหลัก (ทิศทางของ Jensen gap ถูกต้องทางคณิตศาสตร์ ส่วนสัดส่วนของแต่ละแหล่งยังไม่ได้วัด): (1) **Jensen gap ใน Foveated Overview** — เพราะ $e^x$ นูน การประมาณ $\ln \sum_{i=1}^{P} e^{q \cdot k_i} \approx q \cdot \bar{k}_p + \ln P$ จึงให้น้ำหนักหน้าที่ key กระจายมาก (high-variance page) ต่ำกว่าจริง และ `V_mean` แบบเฉลี่ยเท่ากันอาจเบลอเมื่อหน้าเดียวมีหลายหัวข้อปนกัน (2) **`Top-M` ตายตัว** (เช่น 64 หน้า/step) ซึ่งเกินพอใน step ง่าย แต่ไม่พอใน step ยาก (Multi-Hop, จุดเลี้ยวของ reasoning, คำถามภาพรวมหลายบท) กลไกทั้งสามด้านล่างเป็น **candidate ที่รอผล Phase -1** เท่านั้น
- **Foveated Variance Correction (`K_var`, Second-Order / Log-Normal):** เก็บ diagonal variance ของ Pre-RoPE Key ต่อหน้า $\sigma^2_{p,d} = \mathrm{Var}_{i \in p}(K_{i,d})$ ใน Tier 0 (ขนาด `1/P` ของ K ≈ +45 MB ที่ 262K บน Qwen3.5-4B `q8_0`; ค่าคำนวณ) แล้วใช้ logit ของหน้าเย็นเป็น
  $$\text{logit}_{\text{cold}}(q, p) = q \cdot \bar{k}_p + \tfrac{1}{2}\sum_d q_d^2 \sigma^2_{p,d} + \ln P$$
  เพื่อปิด Jensen gap โดยไม่เพิ่ม PCIe transfer **ต้องทดสอบความเสถียรเชิงตัวเลขและการ clamp ของพจน์ $\tfrac{1}{2}\sum_d q_d^2 \sigma^2_{p,d}$ ใน Phase -1** เพื่อกัน logit พุ่งเกินจริงในหน้าที่มี outlier channel ค่า clamp ไม่ล็อกล่วงหน้า
- **Adaptive Mass-Threshold Selection (`Top-p Pages`) + CPU Burst:** แทนโควตา `Top-M` ตายตัว ให้เลือกหน้าตามคะแนนลงมาจนกว่า **Residual Cold Mass** $\sum_{p \notin S} e^{\text{logit}_{\text{cold}}(q, p)}$ ต่ำกว่า $\epsilon$ ของตัวหาร softmax ทั้งหมด ภายใต้เพดาน `M_max` เพื่อคุม worst-case latency
  - step ที่โฟกัสแคบ → ใช้หน้าน้อยกว่า `M` เดิม
  - step ยากที่ต้องการหน้ามากกว่าโควตา VRAM Ring Buffer → หน้าส่วนเกินส่งให้ **CPU Burst** (CPU Partial Attention ของ v2.4 เฉพาะ step นั้น) แล้วรวมด้วย Online Softmax Merge **โดยไม่ขยาย VRAM Ring Buffer** Foveated Double-Count Guard ใช้กับหน้าเหล่านี้ด้วย
  - **ค่าที่ต้องวัดก่อนล็อก:** $\epsilon$ (sweep `{0.005, 0.01, 0.02, 0.05}`) และ `M_max` (จาก CPU latency budget ใน Phase 1)
- **Foveated Summary Refinement (Phase -1 ablation เท่านั้น):** (1) **Importance-Weighted `V_mean`** ถ่วงน้ำหนักตอน Prefill ด้วย key norm หรือ prefill attention mass แทน uniform average (2) **Sub-Page Summary (`P_summary = 32` vs `64`)** summary ทุก 32 tokens ขณะที่หน่วยย้าย/DMA ยังเป็น Page 64 tokens (VRAM summary ~90 MB → ~180 MB ที่ 262K บน 4B; ค่าคำนวณ) ไม่เป็น default จนกว่าจะเห็นผลวัด
- **ขอบเขตระหว่างที่ยังเป็น candidate:** ข้อความอื่นในเอกสารที่อ้าง `Top-M` ตายตัว (Fine Exact View ของ Foveated, Signal C, ตัวชี้วัด Proxy Query "Top-64 หน้าจริง") ยังเป็นสเปกของ v2.4 ถ้า Adaptive Mass-Threshold Selection ชนะใน Phase -1 ต้องนิยามสิ่งเหล่านั้นใหม่ แขน `P_summary = 32` ใช้ `+ ln(32)` แทน `+ ln(64)` และถ้าใช้คู่กับ `K_var` ต้นทุน `K_var` จะเป็นราว +90 MB แทน +45 MB (ค่าคำนวณ)
- **Explicit Non-Goal (ยืนยันใน v2.5):** Exact 100% Full-KV Streaming จาก Host RAM ยังไม่ทำ เพราะชนเพดาน bandwidth ของ DDR5/PCIe (เหตุผลจาก Update Brief ยังไม่ได้วัดบนเครื่องเป้าหมาย) เป้าหมายของ v2.5 คือเข้าใกล้ Full KV ที่สุดภายใต้ต้นทุน VRAM และ latency ที่คุมได้

#### Scrutinize Structural Fixes สำหรับชั้นที่ 2 (v2.7 — แขน ablation ใน Phase -1)
1. **Hybrid RoPE-Invariant Bound + Channel DC-Centering (แก้ความหลวมของ Post-RoPE `K_min/K_max`, แนวทาง `EliteKV` + `ShadowKV`):**
   - แยกมิติของ `head_dim` ตามความถี่ RoPE (จุดแบ่งความถี่ทดสอบใน Phase -1 ไม่ล็อกล่วงหน้า):
     - **มิติ RoPE ความถี่ต่ำ (Semantic ระยะไกล):** เก็บ **`[K_min, K_max]` ใน Pre-RoPE Frame** แล้วหมุน Query $q_t$ ย้อนด้วย $R_{t - pos_{\text{mid}}}$ เพื่อตัดการแกว่งของ RoPE ออกจาก bounding box
     - **มิติ RoPE ความถี่สูง (หมุนหลายรอบใน 64 tokens):** แทนที่จะเก็บ `(min_x, max_x, min_y, max_y)` 4 ค่าต่อคู่ RoPE ให้เก็บ **Max Radial Norm** 1 ค่าต่อคู่ RoPE:
       $$r_{p, j} = \max_{i \in p}\sqrt{k_{i, 2j}^2 + k_{i, 2j+1}^2}$$
       แล้วให้คะแนนด้วย $\|q_{\text{pair}}\|_2 \cdot r_{p, j}$ ซึ่งเป็น **Exact Cauchy-Schwarz Upper Bound** ที่ไม่ขึ้นกับมุม RoPE แน่นกว่า axis-aligned box และเล็กกว่าส่วนนี้ 4×
   - **Channel DC-Centering:** ลบค่าเฉลี่ยคงที่ของ outlier channel ในแต่ละ head ออกจาก Key ก่อนสร้าง INT8 summary (ไม่เปลี่ยนลำดับคะแนนระหว่างหน้าแต่เพิ่มความละเอียด INT8)
   - *ความสัมพันธ์กับ `K_var` (v2.5):* หากแขนนี้ชนะและลด false-positive ได้เพียงพอใน Phase -1 สามารถตัด `K_var` ออกจากสเปกเพื่อลดความซับซ้อนได้
2. **Offline Retrieval-Head Calibration + Per-KV-Head Budget (ปกป้อง Specialized Retrieval Heads, แนวทาง `DuoAttention` + `Ada-KV` + `RazorAttention`):**
   - ทำ calibration แบบ Zero-Training ครั้งเดียวต่อโมเดลเพื่อแยก KV-head groups ออกเป็น **Retrieval Groups** (ดึงข้อมูลระยะไกล) กับ **Streaming Groups** (ดูเฉพาะ Sink+Recent + Foveated Summary)
   - โอนโควตา **Delta-Page Ring Buffer** และ `Top-M` ไปให้ Retrieval Groups แยกอิสระต่อกลุ่ม เพื่อไม่ให้ Streaming Heads มากลบ Retrieval Head ผ่าน `sum`/`max`
   - เพิ่มแขน ablation **Per-KV-Head Page Storage** (เก็บ/ย้ายเฉพาะ Retrieval KV-head แทน All-KV-Head Layer Page) ใน Phase -1
3. **Uncertainty-Gated Burst (ลด Autoregressive Error Compounding ใน `<think>`, แนวทาง `R-KV` + `TidalDecode`):**
   - ตรวจ **Logit Margin** (`logit_1 - logit_2`) ของ token ที่กำลังจะออก (ไม่ต้องคำนวณเพิ่ม): เฉพาะ step ที่โมเดลลังเล (`margin < δ`) ให้เปิด **CPU Burst** ขยายจำนวนหน้า Exact กวาดกว้างขึ้นแล้ว re-verify logit เฉพาะ step นั้น ค่า `δ` sweep ใน Phase -1 / Phase 0 ไม่ล็อกล่วงหน้า

---

### ชั้นที่ 3: Hybrid GPU-CPU Split Execution (Speculative Prefetch + CPU-First on Miss + Hit-Rate-Gated Promotion) — v2.4
> **ทำไมเปลี่ยนจาก Two-Path Transfer ของ v2.3:** ในโหมด Multi-Slot (`-np 8` ถึง `-np 13`) หากหลาย slot miss พร้อมกันใน batch step เดียว Blocking Demand Fetch จะส่ง DMA ราว 40–90 MB/batch step จนชนเพดาน PCIe และหน้าที่ดึงแบบ one-off ทั้งกิน bandwidth และไล่หน้าที่ใช้บ่อยออกจาก Ring Buffer (thrashing) ขณะที่ Host RAM (DDR5 dual-channel ~60–90 GB/s เทียบ PCIe Gen4 ~24–26 GB/s) มี bandwidth สูงกว่า 2.5–3.5 เท่า และ attention แยกส่วนแล้วรวมกลับแบบ exact ได้ด้วย Online Softmax Merge โดยข้าม PCIe แค่ `Q` (~4–8 KB) กับ `(O, m, l)` (~4–8 KB) แทน KV Page หน้าละ ~172 KB *(ตัวเลข bandwidth และขนาดทั้งหมดในย่อหน้านี้มาจาก Update Brief ยังไม่ได้วัดบนเครื่องเป้าหมาย)*

เพราะ $Q_t^{(\ell)}$ ใน Axis 1 เกิดขึ้นหลังชั้นก่อนหน้าคำนวณเสร็จ **หน้าที่เพิ่งเปลี่ยนใหม่จาก $Q_t^{(\ell)}$ จึง prefetch ล่วงหน้าก่อนถึงชั้น `ℓ` ไม่ได้** ระบบจึงแยกเป็น 2 เส้นทาง (ตั้งแต่ v2.4 เส้นทางที่ 2 อาจไม่โอนหน้าข้าม PCIe เลย) (วัด exposure ตามโมเดลของ [SlackTier (arXiv:2611.13413)](https://arxiv.org/html/2611.13413v1)):

1. **Path 1 — Speculative Async Prefetch (ซ่อนในหน้าต่าง 3 ชั้น DeltaNet ได้จริง):** โอนล่วงหน้าแบบ non-blocking สำหรับหน้าที่รู้หรือคาดการณ์ได้ก่อนถึงชั้น `ℓ` ได้แก่ (a) หน้าจาก **Axis 2 (CPU N-gram Pin)** และ (b) หน้าที่คาดการณ์จาก **step ก่อนหน้า** หรือ **proxy query จาก hidden state ชั้นก่อนหน้า** (แนวทาง [InfiniGen (arXiv:2406.19707)](https://arxiv.org/abs/2406.19707)) แหล่งสัญญาณล่วงหน้า 3 ระดับ (v2.3; ทุกตัวเป็น Zero-Training, Zero Second Model):
   - **Signal A (Primary) — Mid-DeltaNet Proxy Query ($\hat{Q}_t^{(\ell)}$):** หลังจบ Gated DeltaNet ชั้นที่ 1 (เหลืออีก **2 ชั้น DeltaNet** ให้ซ่อนเวลา PCIe DMA) นำ residual hidden state ชั่วคราว $h_{\text{mid}}$ คูณ $W_Q^{(\ell)}$ แบบย่อ (แนวทาง InfiniGen) เพื่อสร้าง Proxy Query $\hat{Q}_t^{(\ell)}$ มาสแกน `K_min/K_max` แล้วสั่ง Async PCIe DMA ดึง **Delta Pages** มารอก่อนถึงชั้น Full Attention `ℓ`
   - **Signal B — Early Token & Optional MTP-Ahead N-gram Pin:** ต้น step (ก่อน Layer 0) ใช้ `token_t` ที่เพิ่งเลือกยิง CPU N-gram Pin สั่ง prefetch ทันทีก่อนเริ่ม forward pass และ (Optional, รุ่นที่มี MTP Head เช่น Qwen3.5-4B) ทดลองใช้ draft tokens (`t+1, t+2`) จาก MTP head ยิง N-gram Pin ล่วงหน้าข้าม 1–2 decode steps (เก็บเป็น ablation arm แยก)
   - **Signal C — Coarse-to-Fine Cross-Layer Lookahead:** หน้าเย็นที่คะแนน `Q · K_mean` พุ่งสูงขึ้นในชั้น Full Attention `ℓ - 1` (แม้ยังไม่ติด Top-M ของชั้นนั้น) ให้เข้าคิว Speculative Prefetch ล่วงหน้าสำหรับชั้น `ℓ` หรือ step `t+1`
2. **Path 2 — Miss: CPU Partial Attention หรือ Blocking Demand Fetch ตามจุดตัดที่วัดได้ (v2.4):** เมื่อคำนวณ $Q_t^{(\ell)}$ เสร็จแล้วพบหน้าที่ถูกเลือกแต่ไม่อยู่ใน VRAM Ring Buffer และไม่ได้ถูก speculative prefetch ไว้ (Miss ซึ่งยังอยู่ใน Tier 1 Host RAM) ระบบเลือกระหว่างสองทางตาม **Adaptive Execution Cutoff** ด้านล่าง:
   - **CPU-First on Miss (Zero-Stall Parallel Path):** GPU คำนวณ Exact Attention บน Resident Pages (Sink+Recent + Delta-Page Ring Buffer) ได้ `(O_gpu, m_gpu, l_gpu)` ตามปกติ ขณะเดียวกัน GPU ส่ง $Q_t^{(\ell)}$ ไปยัง CPU worker pool และ **CPU คำนวณ Exact Partial Attention บน Missed Pages ตรงใน Host RAM แบบขนาน** ได้ `(O_cpu, m_cpu, l_cpu)` แล้วส่งกลับ GPU เพื่อรวมด้วย **Online Softmax Merge** (Log-Sum-Exp combine)
   - **Blocking Demand Fetch:** โอนแบบ **blocking DMA ภายใต้ hard cap (`≤ 8 หน้า/step/layer`)** (2–5 หน้า × 172 KB ≈ 0.34–0.86 MB ใช้เวลา ~0.02–0.05 ms/ชั้น บน PCIe Gen4 x16) ตั้งแต่ v2.4 เป็นทางเลือกที่เทียบกับ CPU path ตามจุดตัดที่วัดได้ ไม่ใช่ทางเดียวเมื่อ miss
   - **ข้อกำหนดความถูกต้องบังคับ (Foveated Double-Count Guard):** หน้าเย็นใดที่ถูกส่งไปคำนวณแบบ Exact บน CPU ใน step นั้น **ต้อง mask `(K_mean, V_mean)` ของหน้านั้นทิ้งฝั่ง GPU** ก่อนทำ Online Softmax Merge เพื่อป้องกันการนับน้ำหนักซ้ำ (double counting)

#### Hit-Rate-Gated Async Promotion (v2.4, แนวทาง `ExpertCache` ของ Strata-xeno)
- **Per-Layer Slot Budget (`R4.2g`):** แยกโควตา VRAM Ring Buffer อิสระต่อชั้น Full Attention (ห้ามใช้ global counter รวมทุกชั้น)
- **Windowed Hit-Rate Tracking:** บันทึกอัตราการถูกเลือก (hit count / hit rate ในหน้าต่าง `W` steps หรือ LFU-decay) ต่อ `(layer, page_id)`
- **Promotion Rule:** หน้าที่ miss แบบครั้งคราว (hit rate ต่ำกว่าจุดตัด `θ_promote`) ให้ CPU คำนวณต่อไป ไม่ย้ายขึ้น VRAM เพื่อกัน thrashing และประหยัด PCIe เฉพาะหน้าที่ hit rate ในช่วงเวลาหนึ่งสูงเกิน `θ_promote` (หรือถูก Signal A/B/C คาดการณ์ว่าต้องใช้ต่อเนื่อง) จึงเข้าคิว **Async PCIe Promotion** ขึ้น VRAM Ring Buffer โดยซ่อนเวลาโอนใน 3 ชั้น Gated DeltaNet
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
- **Session Map Snapshot & Pre-warm (Phase 2 — Engine-Internal):** หลังจบแต่ละเทิร์นหรือเมื่อ pause/swap session ลง Tier 2 NVMe ให้บันทึก **Session Map Snapshot** คู่กับไฟล์ KV ได้แก่ (1) **Hot-Page Residency Map** และสถานะ windowed hit-rate ต่อชั้น (2) **Key Summary (`K_min`/`K_max` หรือ Hybrid RoPE-Invariant Bound)**, (3) **Foveated Summary (`K_mean`/`V_mean` และ `K_var` หากผ่าน Phase -1)**, และ (4) **N-gram Inverted Index** ของ session นั้น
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
| **4** | *"Sparse KV อาจทำลายงาน Long Reasoning โดยที่ `ΔPPL` ไม่ขยับ"* | พลาดหน้าเดียวที่เก็บค่ากลาง (intermediate value ที่ MIP steer เข้าไป) ทำให้คำตอบสุดท้ายผิด หรือ error สะสมแบบ autoregressive | บังคับเพิ่มแขนวัด **`right→wrong` บน `MATH-500` และ `DeepMind`** (ชุดเดียวกับ `stack`) ใน Phase 0 พร้อมแขน **Uncertainty-Gated Burst (v2.7)** ที่ขยายหน้า Exact เฉพาะ step ที่ logit margin ต่ำ (`< δ`) |
| **5** | *"การดึงบางหน้ากลับมาจะทำให้ RoPE หรือ Causal Mask เพี้ยนไหม?"* | ความเข้าใจผิดว่าเป็นการประกอบบริบทใหม่ | **ไม่เพี้ยน:** ทุกหน้าเก็บค่า KV และมุม RoPE ตามตำแหน่งจริงใน trajectory เดิม Attention kernel แค่คำนวณ `Q_t · K_p^T` บน subset ของหน้าเดิม |
| **6** | *"จะเกิดอะไรขึ้นถ้าเจอโจทย์ที่ต้องสรุปเอกสารทั้ง 200K tokens พร้อมกัน?"* | Sparse selection ไม่ได้เห็นทุกหน้าพร้อมกันใน step เดียว | ตั้งแต่ v2.3 หน้าเย็นทุกหน้ายังเห็นเป็นภาพรวมหยาบผ่าน **Foveated `(K_mean, V_mean)`** (Pre-RoPE `pos_mid` + `ln(P)`) ไม่ได้ถูกตัดเป็นศูนย์ ส่วนงานสรุปรายละเอียดระดับทุกประโยคยังเป็นข้อจำกัดตรงไปตรงมาใน Explicit Limitations และควรใช้ Map-Reduce / Chunked Aggregation แทน |
| **7** | *"MTP / Speculative Decoding (`n_q > 1`) จะทำให้หน้า miss บานเป็น `n_q×` ไหม?"* *(v2.7)* | `n_q` draft queries เลือก Top-M ต่างกันในรอบ verify | Draft phase ใช้เฉพาะ VRAM Ring Buffer + Foveated (zero miss); Verify phase ใช้ **Overlap-Aware Union Selection** + **Batched CPU Partial Attention** (อ่าน Host RAM ครั้งเดียวใช้ได้ทั้ง `n_q` queries) |
| **8** | *"การย้อน KV (KV Rollback / Forking / Rejected Drafts) ต้องตามลบ 4 โครงสร้างหรือไม่?"* *(v2.7)* | Summary, N-gram Index, Ring Buffer และ NVMe อาจค้างข้อมูลเก่า | ใช้ **`O(1)` Epoch-Stamped Rollback:** เลื่อน `n_valid_pages`, ใช้ `page_gen[page_id]` ต่อหน้า (เพิ่มเมื่อเขียนหน้าใหม่หลัง fork) กรอง N-gram postings แบบ `O(1)` + lazy trim โดยไม่กระทบ prefix เดิม, หน้าขอบอยู่ใน Recent Window เสมอ และ rejected drafts อยู่ใน scratch buffer จึง rollback เป็น `O(1)` |

---

## 6. แผนการทดสอบแบบล้มล้างสมมติฐานได้ (Falsifiable Validation Gates)

> **v2.4:** ตัวชี้วัดและเกณฑ์ที่เขียนว่า "Demand Fetch" (Count, ≤ 5 หน้า, Stall Time) หมายถึงจำนวน **miss** ทั้งหมด ไม่ว่าจะเสิร์ฟด้วย CPU Partial Attention หรือ Demand Fetch โดยรายงานแยกสองทางด้วย

| เฟส | การทดสอบ, แหล่งข้อมูล และแขนเปรียบเทียบ | ตัวชี้วัดหลัก (Metrics) | เกณฑ์ผ่านขั้นต่ำ (Pass Gate) |
| :--- | :--- | :--- | :--- |
| **Phase -1: Offline Q/K Trace-Replay** *(ทำก่อนเขียน CUDA Kernel)* | **แหล่ง Trace:** Dump เทนเซอร์ `Q` และ `K` ของ 8 ชั้น Full Attention ใหม่ 1 รอบด้วย **Hugging Face `transformers`** (งานวิจัย engine แยกจาก MIP; ไม่ใช้ `tokprob`/`signals.jsonl` เพราะไม่มี Q/K)<br>**ชุดข้อมูล:** คัดเฉพาะ trajectory ของ **`MATH-500` / `DeepMind` ที่มีความยาว thinking > 8K tokens** (ต่ำกว่า 8K ถูก Sink+Recent ครอบหมด)<br>**ทดสอบ:** Axis 1 (`sum` vs `max` ข้าม GQA groups) + Axis 2 (Two-Window N-gram Pin) | 1. Temporal Page Reuse Rate (%) ระหว่าง step $t-1 \to t$<br>2. Speculative Prefetch Hit Rate (%)<br>3. Demand Fetch Count ต่อ step/layer<br>4. Attention Mass Recall (%) เทียบ Full Dense **(เพิ่ม Per-Head min/p10 across heads ใน v2.7)**<br>5. **Proxy Query Hit Rate (v2.3):** ความแม่นยำของ $\hat{Q}_t^{(\ell)}$ หลัง DeltaNet ชั้นที่ 1 vs ชั้นที่ 2 ในการทำนาย Top-64 หน้าจริงของชั้น `ℓ`<br>6. **Foveated Ablation (v2.3):** `+ K_mean/V_mean` vs Sparse-Only วัด `ΔPPL` และคะแนนบนโจทย์ภาพรวมเอกสาร (Global Overview / Multi-Section QA) พร้อมเทียบ **Pre-RoPE `pos_mid` + `ln(P)`** กับ Post-RoPE mean<br>7. **Promotion Policy & `θ_promote` Sweep (v2.4):** ใช้ Q/K trace เดิมเทียบ LFU-decay vs windowed hit-rate vs LRU และค่า `θ_promote` วัด (a) VRAM Ring Buffer Hit Rate (%) (b) จำนวนหน้าที่ต้องคำนวณบน CPU ต่อ step/layer (c) ปริมาณ Async Promotion traffic เทียบกับการ promote ทุก miss<br>*(แขน 8–10 ของ v2.5 ใช้ trace `MATH-500` / `DeepMind` > 8K tokens เดิม **และโจทย์ภาพรวมเอกสาร** แบบเดียวกับแขน 6)*<br>8. **Foveated Second-Order Ablation (v2.5):** `K_mean + ln(P)` (v2.3) vs `K_mean + K_var + ln(P)` (v2.5) วัด `ΔPPL`, Attention Mass Error (KL/L1 เทียบ Full Dense) และตรวจ logit overflow/outlier<br>9. **Adaptive Mass-Threshold Sweep (v2.5):** Fixed `Top-M` vs Adaptive `ε ∈ {0.005, 0.01, 0.02, 0.05}` วัด (a) จำนวนหน้าเฉลี่ยและ p95/p99 ต่อ step (b) Attention Mass Recall (%) (c) `right→wrong` / `ΔPPL`<br>10. **Summary Refinement Ablation (v2.5):** Uniform `V_mean` (`P = 64`) vs Importance-Weighted `V_mean` vs Sub-Page Summary (`P_summary = 32`)<br>11. **Hybrid RoPE-Invariant Bound Ablation (v2.7):** Post-RoPE `K_min/K_max` vs Pre-RoPE low-freq `[K_min, K_max]` + high-freq Max Radial Norm `r_max` + Channel DC-Centering — วัด False-Positive Rate และ Mass Recall (และตัดสินว่ายังต้องใช้ `K_var` หรือไม่)<br>12. **Retrieval-Head Calibration & Per-KV-Head Ablation (v2.7):** All-KV-Head `sum`/`max` vs Retrieval-Head Per-KV-Head Budget/Storage — วัด Per-Head min/p10 Mass Recall และขนาด VRAM/DMA<br>13. **Uncertainty-Gated Burst Sweep (v2.7):** sweep ค่า logit margin `δ` วัดสัดส่วน step ที่ trigger burst เทียบกับการลด error ในจุดลังเล | 1. Temporal Page Reuse ≥ 85%<br>2. Demand Fetch เฉลี่ย ≤ 5 หน้า/step/layer<br>3. ยืนยัน `sum` vs `max` ข้าม GQA groups หรือ Retrieval-Head Per-KV-Head Budget ก่อนลงมือเขียน CUDA kernel<br>4. Proxy Query Hit Rate ≥ 85–90% (กด Blocking Demand Fetch เฉลี่ยให้ต่ำที่สุด; ค่าตั้งต้นจาก Update Brief ยังไม่มีที่มา ดู `docs/OPEN-WORK-LEDGER.md`)<br>5. ยืนยันสูตร Pre-RoPE `pos_mid` + `ln(P)` จาก Foveated Ablation<br>6. เลือก promotion policy และ `θ_promote` จากผล sweep (v2.4) ไม่ล็อกล่วงหน้า<br>7. รับ `K_var` เข้าสเปกเฉพาะเมื่อชนะ v2.3 ใน Second-Order Ablation (และยังจำเป็นหลังแขน 11) และตั้งค่า clamp จากผลวัด (v2.5/v2.7)<br>8. เลือก `ε` จาก sweep (v2.5) ไม่ล็อกล่วงหน้า<br>9. คงไว้เฉพาะแขน summary ที่ชนะอย่างมีนัยสำคัญและคุ้มค่า VRAM (v2.5)<br>10. เลือก Hybrid RoPE-Invariant Bound (และจุดแบ่งความถี่ RoPE), การแยก Retrieval-Head และค่า `δ` จากผลวัด Phase -1 เท่านั้น ไม่ล็อกล่วงหน้า (v2.7) |
| **Phase 0: Quality, Needle & Long Reasoning** | เทียบ 5 แขนบน **RULER / Multi-Query NIAH** (32K–262K) **และชุด Long Reasoning (`MATH-500`, `DeepMind` ชุดเดียวกับ `stack`):**<br>1. **Full Dense KV (`q8_0`/FP16)** (Control)<br>2. **Uniform INT4 KV** (Baseline)<br>3. **Quest-Only** (ไม่มี N-gram Pin)<br>4. **Dual-Axis Tiered KV (Per-Layer — Default)**<br>5. **Dual-Axis Tiered KV (Shared-Layer — Ablation)**<br>*(v2.7: เพิ่มแขนทดสอบ Uncertainty-Gated Burst บน Long Reasoning และ unit test parity ของ `O(1)` Epoch-Stamped Rollback)* | 1. `ΔPPL` เทียบ Full KV<br>2. Single-Token/ID Needle Recall (%)<br>3. **`right→wrong` บน `MATH-500` / `DeepMind`** (paired sign test, ดู `README.md`)<br>4. VRAM Peak (GB)<br>5. **Rollback Exactness (v2.7):** ย้อน `T → T'` แล้ว fork ต่อ เทียบ Full Dense KV | 1. `ΔPPL ≤ 0.05` เทียบ Full KV<br>2. Needle Recall ≥ 99% ของ Full KV และชนะ Quest-Only<br>3. **`right→wrong` บนชุด Reasoning = 0 (หรือผ่านเกณฑ์ non-regression)**<br>4. ลด VRAM ลง ≥ 80%<br>5. `O(1)` Epoch-Stamped Rollback ไม่เหลือ stale summary/posting หลังย้อนตำแหน่ง (v2.7) |
| **Phase 1: Multi-Slot Concurrency & Throughput** | วัด Decode Throughput (tok/s) และ PCIe Stall Exposure (ตามโมเดล SlackTier) บน Multi-Slot (`-np 8` ถึง `-np 13`) ที่บริบท 64K–262K | 1. Ring Buffer Hit Rate (%)<br>2. Demand Fetch Stall Time (ms/step)<br>3. Decode tok/s เทียบ VRAM-resident baseline<br>4. **Per-Batch PCIe Stall Exposure (v2.3):** กราฟ Per-Batch PCIe Stall Time (ms/batch step) เทียบกับจำนวน `-np` เพราะหลาย slot อาจ miss พร้อมกันใน batch step เดียว (DMA คูณตามจำนวน slot ที่ miss, `~40–90 MB/batch step` เป็นค่าประมาณจาก Update Brief ยังไม่มีที่มา) พร้อมผลของ `Demand Fetch Hard Cap` ระดับ batch<br>5. **CPU-vs-PCIe Crossover Microbenchmark (v2.4, ทำก่อนล็อก heuristic):** วัด wall-clock จริงบนเครื่องเป้าหมายของ `T_cpu_partial(k, np)` (ส่ง `Q` + spin-wait dispatch + CPU SIMD partial attention บน `k` หน้า + ส่ง `(O, m, l)` กลับ + GPU Online Softmax Merge) เทียบ `T_pcie_dma(k, np)` (PCIe DMA `k` หน้า + GPU attention) ที่ `k ∈ {1, 2, 4, 8, 16, 32}` และ `-np ∈ {1, 4, 8, 13}` เพื่อหา Crossover Curve จริงสำหรับตั้งจุดตัด<br>6. **เทียบ 2 แขน (v2.4):** (1) Speculative Prefetch + Blocking Demand Fetch (v2.3) กับ (2) Speculative Prefetch + CPU Parallel Attention on Miss + Hit-Rate-Gated Promotion (v2.4) วัด Per-Batch Stall Time (ms/batch step) และ Decode tok/s<br>7. **CPU Burst Tail Latency (v2.5):** p95 / p99 เมื่อ Adaptive `Top-p Pages` ขยายจำนวนหน้าขึ้นชนเพดาน `M_max`<br>8. **MTP / Speculative Verify (`n_q > 1`) & Prefill Async Indexing (v2.7):** วัดขนาด Overlap-Aware Union, acceptance rate, Batched CPU Partial Attention throughput และตรวจว่า Token-ID Direct Async N-gram Index ไม่ดึง GPU prefill ช้าลง | 1. Ring Buffer Hit Rate ≥ 85%<br>2. Decode Throughput คงไว้ได้ ≥ 90% ของ baseline<br>3. ตั้งจุดตัด CPU vs PCIe จาก Crossover Curve ที่วัดได้ (v2.4) ไม่ล็อกล่วงหน้า<br>4. ตั้ง `M_max` จาก CPU Burst p95/p99 ที่วัดได้บนเครื่องจริง ไม่ให้ tail latency ทำ decode สะดุด (v2.5)<br>5. MTP (`n_q > 1`) คง acceptance rate และไม่ติด union-miss blowup (ตั้ง `M_union` จากผลวัด); Prefill async N-gram indexing ไม่เพิ่ม TTFT อย่างมีนัยสำคัญ (v2.7) |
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
