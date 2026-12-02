<!-- lang:en -->
# Ubiquitous Language

Canonical term glossary for Dynamic KVCache (DKV). When a term appears in **bold**, use it exactly
as written — in code identifiers, PR descriptions, issue titles, and conversation. Sources: `docs/rfc-v2.2.md` (RFC v2.6) for
every definition, `README.md` for the flagged doubts. These describe the **proposed** design; nothing is built.

## Memory

| Term | Definition | Aliases to avoid |
|------|-----------|-----------------|
| **Page** | A fixed block of `P = 64` tokens of KV. The unit that is scored, moved and recalled. The original KV is never deleted. | block, chunk (a prefill chunk of **Chunked Dense Prefill** is something else) |
| **All-KV-Head Layer Page** | The default storage and transfer granularity: one **Page** × every KV head of one layer. | head page |
| **Tier 0 (VRAM, Hot)** | Holds the **Sink + Recent Window**, the **Key Summary** and the **Foveated Summary** of every page, and the **Delta-Page Ring Buffer**. | GPU cache |
| **Tier 1 (Host RAM, Warm)** | Full-precision pages of active sessions plus the **N-gram Inverted Index**; feeds **Delta Pages** to VRAM over PCIe during decode. | CPU cache, swap |
| **Tier 2 (NVMe, Cold)** | Cold pages, high-concurrency slots and paused-session snapshots, under the `max_kv_ssd_gb` ceiling. Never read on every decode step. | disk cache |
| **Sink + Recent Window** | The system-sink tokens plus the most recent 2K–4K tokens, always resident in VRAM. | context window |
| **Key Summary** | Per page, per layer: `K_min` / `K_max` (INT8), the bounding box used by **Axis 1**. | page summary, centroid |
| **Delta Page** | A page selected this step that is not already in the **Delta-Page Ring Buffer**. | miss page |
| **Delta-Page Ring Buffer** | VRAM slots for recalled pages (e.g. 32–64 per layer). | page cache |
| **Foveated Summary** | One `(K_mean, V_mean)` per page, always in **Tier 0**: `K_mean` is the mean of the page's pre-RoPE keys rotated at the page's middle position, and its logit gets `+ ln(P)`. Gives attention a coarse view of every page it does not read exactly (RFC v2.3). | page centroid, summary token |

## Selection

| Term | Definition | Aliases to avoid |
|------|-----------|-----------------|
| **Dual-Axis Page Selection** | Choosing pages by **Axis 1** (≈75% of quota `M`) plus **Axis 2** (≤25% of `M`). | hybrid retrieval |
| **Axis 1 (Key Bounding-Box Scoring)** | GPU scoring of the current query against each page's **Key Summary**, per layer, Top-`M_sem`. After Quest. | semantic axis |
| **Axis 2 (N-gram Inverted Index)** | CPU index of rare/high-IDF n-grams that pins pages via a **Query Pin** and a **Window Pin**, ranked by `IDF × Score_page`. | keyword search, RAG |
| **Query Pin** | Turn-persistent: pages matching rare n-grams of the latest user query, pinned for the whole turn. | prompt pin |
| **Window Pin** | Sliding: pages matching entities/numbers from the last 64–128 tokens of `<think>` and the output. | recency pin |
| **GQA Group Score** | `max` over the query heads in one GQA group; groups are then combined by `sum` (default) or `max` (ablation arm). | head score |
| **Zero-RoPE-Shift Exactness** | A recalled page is the original KV from the same trajectory, so RoPE positions and causal context are unchanged; no recompute. | lossless (DKV is **lossy** overall) |

## Transfer

| Term | Definition | Aliases to avoid |
|------|-----------|-----------------|
| **Speculative Prefetch** | Path 1: non-blocking transfer of pages known or predicted before layer `ℓ` runs (Axis 2 pins, previous-step or proxy-query predictions). | prefetch (alone) |
| **Demand Fetch** | Path 2 option: blocking DMA of pages found only after `Q_t^(ℓ)` is computed, under a hard cap of ≤ 8 pages / step / layer. Since RFC v2.4 the alternative to **CPU Partial Attention** for a miss, chosen by a measured cutoff, not the only path. | sync fetch, page fault |
| **CPU Partial Attention** | Exact attention over the missed Pages, computed by the CPU in Host RAM in parallel with the GPU's resident Pages; returns `(O, m, l)`. Only `Q` and `(O, m, l)` cross PCIe (RFC v2.4). | CPU fallback, CPU offload |
| **Online Softmax Merge** | The exact log-sum-exp combine of partial attention results `(O, m, l)` from the GPU and the CPU. A Page computed on the CPU has its **Foveated Summary** masked on the GPU first, so it is not counted twice (RFC v2.4). | softmax merge, LSE merge |
| **Hit-Rate-Gated Promotion** | Async copy of a Page into its layer's **Delta-Page Ring Buffer** slots only when its windowed hit rate passes `θ_promote` (or the prefetch signals predict continued use); one-off misses stay on **CPU Partial Attention**. Per-layer slot budgets, after Strata-xeno's `ExpertCache` (RFC v2.4). | page promotion, caching |
| **Foveated Variance Correction** | `K_var`: the per-page diagonal variance of the pre-RoPE keys, kept in **Tier 0**, adding `½ Σ_d q_d² σ²_{p,d}` to a cold page's logit (a second-order, log-normal correction of the Jensen gap in the **Foveated Summary**). A Phase -1 ablation candidate; its clamp is not fixed (RFC v2.5). | variance term, second-order summary |
| **Adaptive Mass-Threshold Selection** | `Top-p Pages`: pages are added in score order until the residual cold mass is below `ε` of the softmax denominator, at most `M_max`, instead of a fixed `Top-M`. A Phase -1 ablation candidate; `ε` and `M_max` are measured, not fixed (RFC v2.5). | dynamic top-k, adaptive top-k |
| **CPU Burst** | **CPU Partial Attention** for the pages an **Adaptive Mass-Threshold Selection** step selects beyond the **Delta-Page Ring Buffer** quota, for that step only, merged by **Online Softmax Merge**; the Ring Buffer does not grow. Its p95/p99 latency sets `M_max` (RFC v2.5). | overflow pages, spill |
| **Proxy Query** | Signal A of **Speculative Prefetch**: a query for attention layer `ℓ` predicted from the residual after the first DeltaNet layer before it, used to scan the **Key Summary** early. Engine-internal; never sent to MIP (RFC v2.3). | early query, predicted Q |
| **Chunked Dense Prefill** | Prefill in 2K–4K-token chunks with dense attention over all earlier pages, streaming finished pages out to Tier 1/2. | streaming prefill |
| **Session Map Snapshot** | Per-session metadata saved beside the **Tier 2** NVMe snapshot after a turn or on pause (hot-page residency map, windowed hit-rate state, **Key Summary**, **Foveated Summary**, **N-gram Inverted Index**), reloaded on resume to pre-warm the **Delta-Page Ring Buffer** without rebuilding summaries or indexes (RFC v2.6). | cache dump, checkpoint map |
| **Attention Hot-Page Map** | Optional, opt-in engine telemetry listing the highest-weight **Pages** / token ranges from the last decode turn for external clients or agents (append-only if fed back to a prompt, so prefix KV stays intact; never injected into MIP's token channel) (RFC v2.6). | attention dump, hidden-state export |

## Validation

| Term | Definition | Aliases to avoid |
|------|-----------|-----------------|
| **Phase -1** | Offline Q/K trace replay (Hugging Face `transformers`, MATH-500 / DeepMind trajectories with thinking > 8K tokens), before any CUDA kernel. | prototype, PoC |
| **Full Dense KV** | The control arm: every page in VRAM, no selection. | baseline (the RFC's baseline arm is Uniform INT4 KV) |
| **Temporal Page Reuse** | Share of pages selected at step `t` that were also selected at `t-1`. Phase -1 gate: ≥ 85%. | hit rate (that is the **Delta-Page Ring Buffer** hit rate) |
| **right→wrong** | Answers correct under **Full Dense KV** and wrong under DKV, on MATH-500 / DeepMind. | regression count |

## Relationships

- A **Page** has one **Key Summary** per layer, held in **Tier 0**. Its full KV is never deleted: it is held in **Tier 1** or **Tier 2**, and a recalled copy sits in the **Delta-Page Ring Buffer**.
- **Axis 2** pins feed **Speculative Prefetch**; **Axis 1** misses become **Delta Pages** fetched by **Demand Fetch**.

## Flagged ambiguities

- **"lossless" vs "near-lossless"**: DKV claims near-lossless on fact/needle recall, multi-hop QA and long reasoning only. It is lossy on dense global synthesis. Only **Zero-RoPE-Shift Exactness** is exact.
- **"measured" figures in the RFC**: "~21.5 KB/token measured" has no record yet (`README.md`). Say "RFC figure", not "measured".
<!-- lang:end -->

<!-- lang:th -->
# Ubiquitous Language — คำศัพท์มาตรฐาน

คลังคำศัพท์หลักของ Dynamic KVCache (DKV) คำที่เป็น**ตัวหนา**ให้ใช้ตามที่เขียนไว้ทุกตัวอักษร ทั้งในชื่อในโค้ด คำอธิบาย PR ชื่อ issue และการคุยกัน ที่มาของทุกนิยามคือ `docs/rfc-v2.2.md` (RFC v2.6) ส่วนข้อสงสัยที่ระบุไว้มาจาก `README.md` ทั้งหมดนี้อธิบายการออกแบบที่**เสนอไว้** ยังไม่มีอะไรสร้างจริง

## หน่วยความจำ

| คำ | นิยาม | คำที่ไม่ควรใช้ |
|------|-----------|-----------------|
| **Page** | บล็อก KV ขนาดคงที่ `P = 64` tokens เป็นหน่วยที่ถูกให้คะแนน ย้าย และดึงกลับ KV ต้นฉบับไม่ถูกลบทิ้ง | block, chunk (prefill chunk ของ **Chunked Dense Prefill** เป็นคนละอย่าง) |
| **All-KV-Head Layer Page** | หน่วยเก็บและโอนข้อมูลค่าเริ่มต้น: หนึ่ง **Page** × ทุก KV head ของหนึ่งชั้น | head page |
| **Tier 0 (VRAM, Hot)** | เก็บ **Sink + Recent Window**, **Key Summary** และ **Foveated Summary** ของทุกหน้า และ **Delta-Page Ring Buffer** | GPU cache |
| **Tier 1 (Host RAM, Warm)** | หน้าความละเอียดเต็มของ session ที่ใช้งานอยู่ และ **N-gram Inverted Index** ส่ง **Delta Pages** เข้า VRAM ผ่าน PCIe ระหว่าง decode | CPU cache, swap |
| **Tier 2 (NVMe, Cold)** | หน้าเย็น, slot ของงาน concurrency สูง และ snapshot ของ session ที่หยุดไว้ ภายใต้เพดาน `max_kv_ssd_gb` ไม่ถูกอ่านทุก step ของ decode | disk cache |
| **Sink + Recent Window** | token sink ของระบบ กับ 2K–4K tokens ล่าสุด อยู่ใน VRAM ตลอด | context window |
| **Key Summary** | ต่อหน้า ต่อชั้น: `K_min` / `K_max` (INT8) คือ bounding box ที่ **Axis 1** ใช้ | page summary, centroid |
| **Delta Page** | หน้าที่ถูกเลือกใน step นี้ แต่ยังไม่อยู่ใน **Delta-Page Ring Buffer** | miss page |
| **Delta-Page Ring Buffer** | ช่องใน VRAM สำหรับหน้าที่ดึงกลับมา (เช่น 32–64 หน้าต่อชั้น) | page cache |
| **Foveated Summary** | `(K_mean, V_mean)` หน้าละหนึ่งชุด อยู่ใน **Tier 0** ตลอด `K_mean` คือค่าเฉลี่ยของ key ก่อน RoPE ในหน้า แล้วหมุนที่ตำแหน่งกลางหน้า และ logit ของมันบวก `+ ln(P)` ทำให้ attention เห็นภาพรวมหยาบของทุกหน้าที่ไม่ได้อ่านแบบละเอียด (RFC v2.3) | page centroid, summary token |

## การเลือกหน้า

| คำ | นิยาม | คำที่ไม่ควรใช้ |
|------|-----------|-----------------|
| **Dual-Axis Page Selection** | เลือกหน้าด้วย **Axis 1** (ราว 75% ของโควตา `M`) บวก **Axis 2** (ไม่เกิน 25% ของ `M`) | hybrid retrieval |
| **Axis 1 (Key Bounding-Box Scoring)** | ให้คะแนนบน GPU ระหว่าง query ปัจจุบันกับ **Key Summary** ของแต่ละหน้า ต่อชั้น เอา Top-`M_sem` ต่อยอดจาก Quest | semantic axis |
| **Axis 2 (N-gram Inverted Index)** | index บน CPU ของ n-gram ที่หายาก/IDF สูง ใช้ pin หน้าผ่าน **Query Pin** และ **Window Pin** จัดอันดับด้วย `IDF × Score_page` | keyword search, RAG |
| **Query Pin** | ค้างตลอดเทิร์น: หน้าที่ match n-gram หายากของคำถามล่าสุดของผู้ใช้ pin ไว้ทั้งเทิร์น | prompt pin |
| **Window Pin** | เลื่อนตาม: หน้าที่ match เอนทิตีหรือตัวเลขจาก 64–128 tokens ล่าสุดของ `<think>` และคำตอบ | recency pin |
| **GQA Group Score** | `max` ข้าม query heads ในกลุ่ม GQA เดียวกัน แล้วรวมข้ามกลุ่มด้วย `sum` (ค่าเริ่มต้น) หรือ `max` (แขนทดลองเทียบ) | head score |
| **Zero-RoPE-Shift Exactness** | หน้าที่ดึงกลับคือ KV ต้นฉบับจาก trajectory เดิม ตำแหน่ง RoPE และ causal context จึงไม่เปลี่ยน ไม่ต้องคำนวณใหม่ | lossless (โดยรวม DKV เป็นแบบ **lossy**) |

## การโอนข้อมูล

| คำ | นิยาม | คำที่ไม่ควรใช้ |
|------|-----------|-----------------|
| **Speculative Prefetch** | เส้นทาง 1: โอนแบบไม่ block สำหรับหน้าที่รู้หรือคาดได้ก่อนชั้น `ℓ` ทำงาน (pin จาก Axis 2, การคาดจาก step ก่อนหรือจาก proxy query) | prefetch (คำเดียว) |
| **Demand Fetch** | ทางเลือกในเส้นทาง 2: DMA แบบ block สำหรับหน้าที่เพิ่งรู้หลังคำนวณ `Q_t^(ℓ)` เสร็จ ภายใต้เพดาน ≤ 8 หน้า / step / ชั้น ตั้งแต่ RFC v2.4 เป็นทางเลือกเทียบกับ **CPU Partial Attention** เมื่อเกิด miss โดยเลือกตามจุดตัดที่วัดได้ ไม่ใช่ทางเดียว | sync fetch, page fault |
| **CPU Partial Attention** | attention แบบ exact บน Pages ที่ miss คำนวณโดย CPU ใน Host RAM ขนานกับที่ GPU คำนวณ Pages ที่อยู่ใน VRAM ได้ผลเป็น `(O, m, l)` ข้าม PCIe แค่ `Q` และ `(O, m, l)` (RFC v2.4) | CPU fallback, CPU offload |
| **Online Softmax Merge** | การรวมผล partial attention `(O, m, l)` ของ GPU กับ CPU แบบ log-sum-exp ที่ได้ค่าตรงเป๊ะ หน้าที่ CPU คำนวณต้อง mask **Foveated Summary** ของมันฝั่ง GPU ก่อน เพื่อไม่ให้นับซ้ำ (RFC v2.4) | softmax merge, LSE merge |
| **Hit-Rate-Gated Promotion** | การคัดลอก Page แบบ async เข้า slot ของ **Delta-Page Ring Buffer** ของชั้นนั้น เฉพาะเมื่อ hit rate ตามช่วงเวลาเกิน `θ_promote` (หรือสัญญาณ prefetch คาดว่าจะใช้ต่อ) ส่วนหน้าที่ miss ครั้งคราวคงอยู่กับ **CPU Partial Attention** มีโควตา slot ต่อชั้น ตามแนว `ExpertCache` ของ Strata-xeno (RFC v2.4) | page promotion, caching |
| **Foveated Variance Correction** | `K_var`: variance แบบ diagonal ของ key ก่อน RoPE ต่อหน้า เก็บใน **Tier 0** และบวก `½ Σ_d q_d² σ²_{p,d}` เข้า logit ของหน้าเย็น (การแก้อันดับสองแบบ log-normal สำหรับช่องว่างของอสมการ Jensen ใน **Foveated Summary**) เป็นตัวเลือกของ ablation ใน Phase -1 ยังไม่กำหนดค่า clamp (RFC v2.5) | variance term, second-order summary |
| **Adaptive Mass-Threshold Selection** | `Top-p Pages`: เพิ่มหน้าตามลำดับคะแนนจนมวลที่เหลือของหน้าเย็นต่ำกว่า `ε` ของตัวหารของ softmax ไม่เกิน `M_max` แทน `Top-M` แบบตายตัว เป็นตัวเลือกของ ablation ใน Phase -1 ค่า `ε` และ `M_max` ได้จากการวัด ไม่ได้กำหนดไว้ก่อน (RFC v2.5) | dynamic top-k, adaptive top-k |
| **CPU Burst** | **CPU Partial Attention** สำหรับหน้าที่ **Adaptive Mass-Threshold Selection** เลือกเกินโควตาของ **Delta-Page Ring Buffer** เฉพาะ step นั้น แล้วรวมด้วย **Online Softmax Merge** โดยไม่ขยาย Ring Buffer ค่า latency p95/p99 ของมันเป็นตัวตั้ง `M_max` (RFC v2.5) | overflow pages, spill |
| **Proxy Query** | Signal A ของ **Speculative Prefetch**: query ของชั้น attention `ℓ` ที่ทำนายจาก residual หลัง DeltaNet ชั้นแรกก่อนหน้านั้น ใช้สแกน **Key Summary** ล่วงหน้า ใช้ภายใน engine เท่านั้น ไม่ส่งไปยัง MIP (RFC v2.3) | early query, predicted Q |
| **Chunked Dense Prefill** | prefill ทีละ chunk 2K–4K tokens ด้วย dense attention ข้ามทุกหน้าก่อนหน้า แล้วทยอยส่งหน้าที่เสร็จลง Tier 1/2 | streaming prefill |
| **Session Map Snapshot** | metadata ต่อ session ที่บันทึกคู่กับ snapshot บน **Tier 2** NVMe หลังจบเทิร์นหรือเมื่อ pause (hot-page residency map, สถานะ windowed hit-rate, **Key Summary**, **Foveated Summary**, **N-gram Inverted Index**) เพื่อโหลดกลับตอน resume และ pre-warm **Delta-Page Ring Buffer** โดยไม่ต้องสร้าง summary หรือ index ใหม่ (RFC v2.6) | cache dump, checkpoint map |
| **Attention Hot-Page Map** | telemetry แบบ opt-in จาก engine ที่ระบุ **Pages** / ช่วง token ที่ attention ให้น้ำหนักสูงสุดในเทิร์นล่าสุด สำหรับ client หรือ agent ภายนอก (หากนำไปเติมใน prompt ต้องต่อท้ายแบบ append-only เพื่อไม่ให้ prefix KV พัง และไม่เคยแทรกเข้า token channel ของ MIP) (RFC v2.6) | attention dump, hidden-state export |

## การตรวจสอบ

| คำ | นิยาม | คำที่ไม่ควรใช้ |
|------|-----------|-----------------|
| **Phase -1** | replay trace ของ Q/K แบบ offline (Hugging Face `transformers`, trajectory ของ MATH-500 / DeepMind ที่ thinking ยาวเกิน 8K tokens) ก่อนเขียน CUDA kernel ใด ๆ | prototype, PoC |
| **Full Dense KV** | แขนควบคุม: ทุกหน้าอยู่ใน VRAM ไม่มีการเลือก | baseline (แขน baseline ของ RFC คือ Uniform INT4 KV) |
| **Temporal Page Reuse** | สัดส่วนหน้าที่ถูกเลือกใน step `t` ที่ถูกเลือกใน `t-1` ด้วย เกณฑ์ผ่าน Phase -1: ≥ 85% | hit rate (นั่นคือ hit rate ของ **Delta-Page Ring Buffer**) |
| **right→wrong** | คำตอบที่ถูกภายใต้ **Full Dense KV** แต่ผิดภายใต้ DKV บน MATH-500 / DeepMind | regression count |

## ความสัมพันธ์

- **Page** หนึ่งมี **Key Summary** หนึ่งชุดต่อชั้น เก็บอยู่ใน **Tier 0** ส่วน KV เต็มของมันไม่ถูกลบ เก็บอยู่ใน **Tier 1** หรือ **Tier 2** และสำเนาที่ถูกดึงกลับอยู่ใน **Delta-Page Ring Buffer**
- pin จาก **Axis 2** ป้อนให้ **Speculative Prefetch** ส่วนหน้าที่ **Axis 1** คาดพลาดกลายเป็น **Delta Pages** ที่ดึงด้วย **Demand Fetch**

## จุดที่กำกวม

- **"lossless" กับ "near-lossless"**: DKV อ้างว่าแทบไม่เสียความแม่นยำเฉพาะงานดึงข้อเท็จจริง/needle, multi-hop QA และการคิดยาว ส่วนงานสรุปทั้งเอกสารแบบ dense ยังเสียอยู่ มีแค่ **Zero-RoPE-Shift Exactness** ที่ตรงเป๊ะ
- **ตัวเลข "วัดได้จริง" ใน RFC**: "~21.5 KB/token ที่วัดได้" ยังไม่มี record (`README.md`) ให้เรียกว่า "ตัวเลขใน RFC" ไม่ใช่ "วัดแล้ว"
<!-- lang:end -->
