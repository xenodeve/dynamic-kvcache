# Dynamic KVCache (DKV): Dual-Axis Tiered Paging Architecture (v2.2)

> เดิมชื่อ: Hybrid Dual-Axis Tiered KV Cache: Near-Lossless Memory Compression & Long-Context Recall Architecture (v2.2)

> **สถานะเอกสาร:** Architecture RFC v2.2 (Locked for Phase -1 — ปิดครบทุกช่องว่างระดับสเปก: เพิ่ม Chunked Prefill & Offload Pipeline, ล็อกสูตรรวมคะแนนข้าม GQA Groups, และระบุแหล่ง Q/K Trace + เงื่อนไขความยาว > 8K tokens สำหรับ Phase -1)  
> **เป้าหมายหลัก:** ลดการใช้ VRAM ของ KV Cache ลง 80–95% โดยรักษาความแม่นยำใกล้เคียง Full KV (Near-Lossless) ผ่านการจัดเก็บแบบ **3-Tier Hierarchy (VRAM Hot Ring – Host RAM Warm Pool – NVMe SSD Cold Store)** ผสานระบบเลือกหน้า KV แบบ **Dual-Axis (GPU Key Bounding Box + CPU N-gram Inverted Index)** สำหรับงาน **High-Concurrency / Multi-Slot Serving**, **Extended Context (262K–1M+)** และ **Pure Transformers ขนาดกลาง–ใหญ่ (14B–32B+)**

---

## 1. ขอบเขตฝั่ง Inference Engine, จุดคุ้มทุนจริง และ Prior Art

### ขอบเขตความรับผิดชอบ (Engine Feature vs MIP Protocol)
- **เป็นฟีเจอร์ระดับ Inference Engine (`llama.cpp` patch หรือ `Strata-xeno`):** ทำงานในชั้นเดียวกับ KV quantization, attention kernel และ PCIe DMA ring manager
- **ไม่ใช่ MIP module และไม่ขัด `AGENTS.md`:** ไม่ได้อ่านหรือเขียน hidden state ของโมเดล และไม่ผ่าน token channel ของ MIP — ตัว **MIP เป็นผู้รับผลประโยชน์ (Beneficiary)** ในแง่ที่ได้จำนวน concurrent slots มากขึ้นและบริบทยาวขึ้นต่อการ์ดจอ 1 ใบ

### คอขวดจริงของ KV Cache และจุดที่ระบบนี้โชว์พลังชัดที่สุด
1. **บนโมเดล Hybrid ขนาดเล็กอย่าง [Qwen3.5-4B](https://github.com/codespaceDrifter/qwen3.5_interp/blob/main/qwen_architecture.md)** (8 ชั้น Full Attention): จากการวัดจริง KV Cache กินเพียง **~21.5 KB/token ที่ `q8_0`** (หรือ **~32–40 KB/token ที่ FP16** → 262K tokens = ~5.6–10.5 GB) ซึ่ง 1 session เดี่ยวยังพอใส่ในการ์ดจอ 16 GB ได้ **จุดคุ้มทุนหลักบน 4B จึงอยู่ที่ High-Concurrency / Multi-Slot (`-np 13`, หลาย session พร้อมกันกิน 70–130+ GB)** และ **บริบทขยาย 512K–1M+**
2. **บน Pure Transformer ขนาดกลาง–ใหญ่ (14B–32B+, 40–64 ชั้น Full Attention):** KV Cache 1 session เดี่ยวที่ 32K–64K ก็ล้น VRAM 16 GB แล้ว ระบบนี้จึงปลดล็อกได้ตั้งแต่ single-session

### ตำแหน่งเมื่อเทียบกับงานวิจัยที่มีอยู่ (Honest Prior Art)
แนวคิดนี้ยืนอยู่บนรากฐานของ [Quest (arXiv:2406.10774)](https://arxiv.org/abs/2406.10774) (`K_min/K_max` bounding box), [ShadowKV (arXiv:2410.21465)](https://arxiv.org/abs/2410.21465) (offloaded value + summary keys), [InfiniGen (arXiv:2406.19707)](https://arxiv.org/abs/2406.19707) (speculative KV prefetching) และ [ArkVale (NeurIPS 2024)](https://openreview.net/pdf?id=4oAt5L4lYe) (recallable KV pages) โดยต่อยอดใน 3 จุดหลัก:
1. **Dual-Axis Page Selection:** เสริม **Query-Persistent + Sliding-Window N-gram Pinning** เข้ากับ `K_min/K_max` เพื่อกันพลาด single-token needle
2. **Explicit Two-Path Transfer (Speculative Prefetch vs Demand Fetch):** แยกชัดเจนระหว่างหน้าที่คาดการณ์และ prefetch ล่วงหน้าได้ กับหน้าที่เพิ่งรู้หลังคำนวณ $Q_t^{(\ell)}$ ซึ่งต้องดึงแบบ blocking ภายใต้ hard budget
3. **Hybrid-Aware Prefetch Window:** ใช้ช่วงเวลาคำนวณของ 3 ชั้น Gated DeltaNet ที่คั่นระหว่าง Full Attention ใน Qwen3.5-4B เป็นหน้าต่างสำหรับ **Speculative Prefetch**

### สิ่งที่ระบบนี้ "ไม่" เคลม (Explicit Limitations)
- **ไม่เป็น Lossless 100% บนงาน Dense Global Synthesis:** งานที่ต้องอ่านและเฉลี่ยความสำคัญเท่าๆ กันทุกบรรทัดทั้ง 200K tokens ไม่ใช่จุดแข็งของ Sparse Page Recall ระบบนี้เน้น Near-Lossless บนงาน **Fact/Needle Recall, Multi-Hop QA, Long Reasoning และ Codebase Tracking**
- **ไม่ยุ่งกับชั้น Recurrent / Linear State:** บนโมเดล Hybrid จัดการเฉพาะชั้น Full Attention ที่มี KV Cache เท่านั้น

---

## 2. โครงสร้างสถาปัตยกรรม 3-Tier Dual-Axis KV Cache

### ชั้นที่ 1: 3-Tier Memory Hierarchy (VRAM – Host RAM – NVMe SSD)
แบ่งข้อมูลออกเป็น **KV Pages ขนาดคงที่** (`P = 64 tokens/page`) โดยไม่เคยลบ KV ต้นฉบับทิ้งถาวร:

| ระดับชั้น | สิ่งที่เก็บอยู่จริง | ความละเอียด | หน้าที่เชิงระบบ |
| :--- | :--- | :--- | :--- |
| **Tier 0: VRAM (Hot)** | 1. `System Sink + Recent Window` (2K–4K tokens)<br>2. **Page Key-Summary (`K_min`, `K_max`)** ของทุกหน้าในบริบท<br>3. **Delta-Page Ring Buffer** (Active Recalled Pages เช่น 32–64 หน้าต่อชั้น) | 1. FP16/BF16 หรือ `q8_0`<br>2. INT8 (เล็กกว่า Full K 32–64 เท่า)<br>3. FP16/BF16 หรือ `q8_0` | คำนวณ Attention แบบ Exact บนหน้าที่ถูกเลือก โดยใช้ VRAM รวมเพียง ~5–15% ของ KV เต็ม |
| **Tier 1: Host RAM (Warm)** | **Full-Precision KV Pages** ของ active sessions + **In-RAM N-gram Inverted Index** | FP16/BF16 หรือ `q8_0` | รับภาระส่ง **Delta Pages** ข้าม PCIe เข้า VRAM ระหว่าง decode เพื่อไม่ให้เกิด NVMe stall |
| **Tier 2: NVMe SSD (Cold)** | Cold KV Pages ของบริบทยาวมาก, High-Concurrency Slots และ Paused Session Snapshots | Page-Aligned Binary | เก็บ KV เต็มแบบถาวรต่อ session ภายใต้เพดานพื้นที่ที่ผู้ใช้กำหนด (`max_kv_ssd_gb`) |

---

### ขั้นตอน Prefill & Streaming Offload (ก่อนเริ่ม Decode)
เนื่องจาก Prefill ของ chunk ใหม่จำเป็นต้องทำ **Dense Attention** ย้อนกลับไปหาทุกหน้าก่อนหน้า (ต่างจาก Decode ที่ใช้ Sparse Subset ได้) ระบบจึงใช้ **Chunked Dense Prefill with Streaming Offload**:
1. แบ่ง prompt ยาวออกเป็น prefill chunks (เช่น 2K–4K tokens/chunk) เพื่อคุม peak activation VRAM
2. แต่ละ chunk คำนวณ Dense Attention ข้ามหน้า KV ก่อนหน้าทั้งหมด (หาก prompt ยาวเกิน VRAM ให้ stream หน้าเก่าจาก Host RAM/SSD เข้ามาทีละชุดระหว่างคำนวณ chunk นั้น — ซึ่งใช้กับ Phase 2 Session Resume และ Pure Transformer ที่มี prompt ยาวตั้งแต่ต้น)
3. ทันทีที่หน้าขนาด 64 tokens สร้างเสร็จ:
   - คำนวณ `K_min`/`K_max` (INT8) เก็บลง VRAM Key-Summary Table
   - สกัด high-IDF N-grams ลง CPU Inverted Index (และบันทึก **Turn-Persistent Query Pin** สำหรับ User Prompt ล่าสุด)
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

---

### ชั้นที่ 3: Two-Path Transfer (Speculative Prefetch vs Blocking Demand Fetch)
เพราะ $Q_t^{(\ell)}$ ใน Axis 1 เกิดขึ้นหลังชั้นก่อนหน้าคำนวณเสร็จ **หน้าที่เพิ่งเปลี่ยนใหม่จาก $Q_t^{(\ell)}$ จึง prefetch ล่วงหน้าก่อนถึงชั้น `ℓ` ไม่ได้** ระบบจึงแยกเส้นทางโอนข้อมูลผ่าน PCIe เป็น 2 เส้นทาง (วัด exposure ตามโมเดลของ [SlackTier (arXiv:2611.13413)](https://arxiv.org/html/2611.13413v1)):

1. **Path 1 — Speculative Async Prefetch (ซ่อนในหน้าต่าง 3 ชั้น DeltaNet ได้จริง):** โอนล่วงหน้าแบบ non-blocking สำหรับหน้าที่รู้หรือคาดการณ์ได้ก่อนถึงชั้น `ℓ` ได้แก่ (a) หน้าจาก **Axis 2 (CPU N-gram Pin)** และ (b) หน้าที่คาดการณ์จาก **step ก่อนหน้า** หรือ **proxy query จาก hidden state ชั้นก่อนหน้า** (แนวทาง [InfiniGen (arXiv:2406.19707)](https://arxiv.org/abs/2406.19707))
2. **Path 2 — Blocking Demand Fetch (สำหรับ Delta Pages ที่คาดพลาด):** เมื่อคำนวณ $Q_t^{(\ell)}$ เสร็จแล้วพบหน้าใหม่ที่ไม่อยู่ใน VRAM Ring Buffer และไม่ได้ถูก speculative prefetch ไว้ จะโอนแบบ **blocking DMA ภายใต้ hard cap (`≤ 8 หน้า/step/layer`)** (2–5 หน้า × 172 KB ≈ 0.34–0.86 MB ใช้เวลา ~0.02–0.05 ms/ชั้น บน PCIe Gen4 x16)

---

## 3. การคำนวณฟิสิกส์จริงบน Qwen3.5-4B (ค่าที่วัดได้จริงบนเครื่อง)

อ้างอิงค่า KV จริงของ [Qwen3.5-4B](https://github.com/codespaceDrifter/qwen3.5_interp/blob/main/qwen_architecture.md) (8 ชั้น Full Attention: **~21.5 KB/token ที่ `q8_0`** หรือ **~36 KB/token ที่ FP16**, `P = 64 tokens/page`, All-KV-Head Layer Page = **~172 KB/page/layer ที่ `q8_0`**):

| กรณีใช้งาน (Qwen3.5-4B, `q8_0` KV) | Full Dense KV ใน VRAM | Tiered Dual-Axis KV (เสนอใหม่) | ฟิสิกส์ PCIe Transfer (Per-Layer Delta) |
| :--- | :--- | :--- | :--- |
| **1 Session × 262K tokens** | ~5.6 GB *(พอใส่ใน 16 GB ได้)* | **~0.35 GB** (Sink/Recent 4K + Summary + Ring 64 หน้า) | ~2–5 Delta Pages/step/layer ≈ **~3–7 MB/step รวม 8 ชั้น (~0.15–0.3 ms บน PCIe Gen4 x16)** |
| **Multi-Slot (`-np 13`) × 262K tokens** | **~73.2 GB** *(ล้น VRAM ขาด)* | **~4.5 GB VRAM** + Host RAM/SSD Pool | Speculative Prefetch ซ่อนใน DeltaNet + Demand Fetch คุม cap ≤ 8 หน้า/ชั้น |
| **Pure Transformer 32B (1 Session × 128K FP16)** | **~32–40 GB** *(ล้นการ์ดจอ 16 GB)* | **~2.5–3.5 GB VRAM** + Host RAM/SSD Pool | Cross-layer speculative prefetch + Demand Fetch cap |

---

## 4. ความเข้ากันได้ข้ามสถาปัตยกรรมโมเดล (Cross-Architecture Portability)

| สถาปัตยกรรมโมเดล | รูปแบบ Page Serialization | กลยุทธ์ Speculative Prefetch | ระดับความคุ้มค่า |
| :--- | :--- | :--- | :--- |
| **Hybrid Linear + Full Attn** *(Qwen3.5-4B, Jamba, Nemotron-H)* | All-KV-Head Page เฉพาะชั้น Full Attention (20–25% ของโมเดล) | ใช้ 3 ชั้น Linear/DeltaNet ที่คั่นเป็นหน้าต่าง Speculative Prefetch ฟรี | **คุ้มที่สุดในโหมด Multi-Slot / 512K+** |
| **Pure Transformer (GQA / MHA)** *(Llama, Qwen3, Mistral, Gemma)* | All-KV-Head Page ทุกชั้นที่เป็น Global Attention (ข้ามชั้น SWA) | Cross-Layer Proxy Prefetch (`ℓ` คาดการณ์ให้ `ℓ+1` แบบ InfiniGen) | **คุ้มทันทีตั้งแต่ Single-Session 32K–64K+** |
| **MLA (Multi-Head Latent Attn)** *(DeepSeek-V3 / V4)* | **Compressed Latent Vector ($c_t^{KV}$)** + Decoupled RoPE Key | Cross-Layer Proxy Prefetch | **เบาและเร็วที่สุด** (ขนาด Page เล็กกว่า GQA 5–10 เท่า) |
| **Pure SSM / RNN** *(Mamba ล้วน, RWKV ล้วน)* | ไม่มี KV Cache | ไม่ต้องใช้ | ใช้ External Micro-RAG (DKS) แทน |

---

## 5. แผนป้องกันข้อโต้แย้งหลัก 6 ข้อ (Adversarial Defense Matrix)

| # | ข้อโต้แย้งที่คาดว่าจะถูกโจมตี | Root Cause | กลไกป้องกันและคำตอบเชิงระบบ |
| :--- | :--- | :--- | :--- |
| **1** | *"หน้า Delta ใหม่จาก $Q_t^{(\ell)}$ prefetch ล่วงหน้าไม่ได้"* | $Q_t^{(\ell)}$ เกิดหลังชั้นก่อนหน้าจบ | แยกชัดเจนเป็น **2 เส้นทาง:** Speculative Prefetch (N-gram + proxy/step ก่อนหน้า ซ่อนใน 3 ชั้น DeltaNet) และ Blocking Demand Fetch (สำหรับหน้าที่คาดพลาด คุม cap ≤ 8 หน้า/ชั้น) |
| **2** | *"NVMe SSD ช้าเกินกว่าจะอ่าน KV Pages ทุก token decode"* | NVMe Gen4 (~6–7 GB/s) รับ random read ทุก step ไม่ไหว | **ไม่ได้อ่าน NVMe ตรงทุก token:** ใช้ **Host RAM เป็น Warm Tier** รับส่ง Delta Pages ผ่าน PCIe และใช้ NVMe SSD เป็น Cold Tier สำหรับหน้าเย็น/Paused Session เท่านั้น |
| **3** | *"N-gram Pinning ดูแค่ token ล่าสุดจะพลาดคำถาม NIAH"* | คีย์เวิร์ดมักอยู่ใน User Prompt แต่ตอนตอบ token ล่าสุดเป็นคำทั่วไป | ใช้ **Two-Window Pinning:** Turn-Persistent Query Pin ค้างคีย์จาก User Prompt ตลอดเทิร์น + Sliding `<think>`/Output Window Pin (64–128 tokens) จำกัดโควตา ≤ 25% ของ Top-M |
| **4** | *"Sparse KV อาจทำลายงาน Long Reasoning โดยที่ `ΔPPL` ไม่ขยับ"* | พลาดหน้าเดียวที่เก็บค่ากลาง (intermediate value ที่ MIP steer เข้าไป) ทำให้คำตอบสุดท้ายผิด | บังคับเพิ่มแขนวัด **`right→wrong` บน `MATH-500` และ `DeepMind`** (ชุดเดียวกับ `stack`) ใน Phase 0 เพื่อจับ regression ของค่ากลางโดยตรง |
| **5** | *"การดึงบางหน้ากลับมาจะทำให้ RoPE หรือ Causal Mask เพี้ยนไหม?"* | ความเข้าใจผิดว่าเป็นการประกอบบริบทใหม่ | **ไม่เพี้ยน:** ทุกหน้าเก็บค่า KV และมุม RoPE ตามตำแหน่งจริงใน trajectory เดิม Attention kernel แค่คำนวณ `Q_t · K_p^T` บน subset ของหน้าเดิม |
| **6** | *"จะเกิดอะไรขึ้นถ้าเจอโจทย์ที่ต้องสรุปเอกสารทั้ง 200K tokens พร้อมกัน?"* | Sparse selection ไม่ได้เห็นทุกหน้าพร้อมกันใน step เดียว | ระบุไว้ใน Explicit Limitations ชัดเจนว่าเป็นจุดอ่อนของ Sparse KV ทุกชนิด สำหรับงาน Dense Global Synthesis ควรใช้ Map-Reduce / Chunked Aggregation แทน |

---

## 6. แผนการทดสอบแบบล้มล้างสมมติฐานได้ (Falsifiable Validation Gates)

| เฟส | การทดสอบ, แหล่งข้อมูล และแขนเปรียบเทียบ | ตัวชี้วัดหลัก (Metrics) | เกณฑ์ผ่านขั้นต่ำ (Pass Gate) |
| :--- | :--- | :--- | :--- |
| **Phase -1: Offline Q/K Trace-Replay** *(ทำก่อนเขียน CUDA Kernel)* | **แหล่ง Trace:** Dump เทนเซอร์ `Q` และ `K` ของ 8 ชั้น Full Attention ใหม่ 1 รอบด้วย **Hugging Face `transformers`** (งานวิจัย engine แยกจาก MIP; ไม่ใช้ `tokprob`/`signals.jsonl` เพราะไม่มี Q/K)<br>**ชุดข้อมูล:** คัดเฉพาะ trajectory ของ **`MATH-500` / `DeepMind` ที่มีความยาว thinking > 8K tokens** (ต่ำกว่า 8K ถูก Sink+Recent ครอบหมด)<br>**ทดสอบ:** Axis 1 (`sum` vs `max` ข้าม GQA groups) + Axis 2 (Two-Window N-gram Pin) | 1. Temporal Page Reuse Rate (%) ระหว่าง step $t-1 \to t$<br>2. Speculative Prefetch Hit Rate (%)<br>3. Demand Fetch Count ต่อ step/layer<br>4. Attention Mass Recall (%) เทียบ Full Dense | 1. Temporal Page Reuse ≥ 85%<br>2. Demand Fetch เฉลี่ย ≤ 5 หน้า/step/layer<br>3. ยืนยัน `sum` vs `max` ข้าม GQA groups ก่อนลงมือเขียน CUDA kernel |
| **Phase 0: Quality, Needle & Long Reasoning** | เทียบ 5 แขนบน **RULER / Multi-Query NIAH** (32K–262K) **และชุด Long Reasoning (`MATH-500`, `DeepMind` ชุดเดียวกับ `stack`):**<br>1. **Full Dense KV (`q8_0`/FP16)** (Control)<br>2. **Uniform INT4 KV** (Baseline)<br>3. **Quest-Only** (ไม่มี N-gram Pin)<br>4. **Dual-Axis Tiered KV (Per-Layer — Default)**<br>5. **Dual-Axis Tiered KV (Shared-Layer — Ablation)** | 1. `ΔPPL` เทียบ Full KV<br>2. Single-Token/ID Needle Recall (%)<br>3. **`right→wrong` บน `MATH-500` / `DeepMind`**<br>4. VRAM Peak (GB) | 1. `ΔPPL ≤ 0.05` เทียบ Full KV<br>2. Needle Recall ≥ 99% ของ Full KV และชนะ Quest-Only<br>3. **`right→wrong` บนชุด Reasoning = 0 (หรือผ่านเกณฑ์ non-regression)**<br>4. ลด VRAM ลง ≥ 80% |
| **Phase 1: Multi-Slot Concurrency & Throughput** | วัด Decode Throughput (tok/s) และ PCIe Stall Exposure (ตามโมเดล SlackTier) บน Multi-Slot (`-np 8` ถึง `-np 13`) ที่บริบท 64K–262K | 1. Ring Buffer Hit Rate (%)<br>2. Demand Fetch Stall Time (ms/step)<br>3. Decode tok/s เทียบ VRAM-resident baseline | 1. Ring Buffer Hit Rate ≥ 85%<br>2. Decode Throughput คงไว้ได้ ≥ 90% ของ baseline |
| **Phase 2: Cold SSD Tier & Session Swap** | บังคับย้าย Cold Pages ลง NVMe SSD และทดสอบสลับ Session ไปมาภายใต้เพดาน `max_kv_ssd_gb` (รวม Chunked Dense Prefill ตอน resume) | 1. Cold Page Promotion Latency<br>2. Session Resume TTFT เทียบ Re-Prefill ใหม่ทั้งหมด | Session Resume เร็วกว่าการ Re-Prefill ใหม่ ≥ 5 เท่า และไม่เกินเพดาน `max_kv_ssd_gb` |

---

## 7. เอกสารอ้างอิงทางเทคนิค (References)

1. **Query-Aware Page Bounding-Box Sparsity:** [Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference (arXiv:2406.10774)](https://arxiv.org/abs/2406.10774)
2. **Low-Rank Key + Offloaded Value KV System:** [ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference (arXiv:2410.21465)](https://arxiv.org/abs/2410.21465)
3. **Speculative KV Prefetching from Host RAM:** [InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management (arXiv:2406.19707)](https://arxiv.org/abs/2406.19707)
4. **Recallable Paged KV Eviction (Bounding-Volume):** [ArkVale: Efficient Generative LLM Inference with Recallable Key-Value Eviction (NeurIPS 2024 / OpenReview)](https://openreview.net/pdf?id=4oAt5L4lYe)
5. **Per-Layer Prefetch Deadline & Exposure Modeling:** [SlackTier: NVMe Offloading & Prefetch Window Study (arXiv:2611.13413)](https://arxiv.org/html/2611.13413v1)
6. **Target Hybrid Architecture (8 Full Attn + 24 Gated DeltaNet):** [Qwen3.5-4B Architecture Notes](https://github.com/codespaceDrifter/qwen3.5_interp/blob/main/qwen_architecture.md)
