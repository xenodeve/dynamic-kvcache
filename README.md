# Dynamic KVCache (DKV)

**A proposed KV cache architecture for consumer PCs, where VRAM is too scarce for long-context KV.** VRAM should go to model **weights** (and hot experts), above all on **Dense models**, where offloading weights is impractical. DKV keeps a small low-bit working set in VRAM and moves high-precision KV to tiers that inference engines rarely use for KV: Host RAM and NVMe SSD.

**Goal (developer, 2026-12-05):**
- quality near dense `q8_0`: median KL ratio vs dense `q8_0` ≤ 1.5, as low as the design allows;
- VRAM below dense Q4 KV;
- total memory (VRAM + RAM) ≤ 0.60 of BF16 KV. SSD is storage, not memory;
- speed near Q4 KV, on the NVFP4 W4A8 build.

## The attention pattern: Dynamic Precision Attention

DKV attends **every token**, like full attention, but the precision of each token's K/V **changes with the query**.

- A low-bit **shadow** of every token stays in VRAM.
- At each step, the tokens this query weights most are swapped to a **`q8_0`** copy fetched from RAM or NVMe.
- One softmax then runs over all of them.

**The formula is unchanged; the pattern is neither full attention (one precision for every token) nor sparse attention (only some tokens seen).** DKV did not invent it. **DKV is an engine implementation of Dynamic Precision Attention for consumer PCs and hybrid models, building on SpeCache (2025) and StrataFlux (2026)**; the matches and near-misses are in the [prior-art search](docs/research/2026-12-06-prior-art-dynamic-precision.md). What it is, why it works, how a step runs and what is DKV's own: **[Dynamic Precision Attention](docs/dynamic-precision-attention.md)**.

## Status (2026-12-06)

- **Phase -1A (offline trace replay) passed on held-out** (#121; 18 rows at T 64–131K; Qwen3.5-4B in bf16 HF, not NVFP4). The design is **A16**:
  - a 3.5-bit shadow in VRAM;
  - per-KV-head 16-token refine units from a `q8_0` copy on NVMe;
  - a Delta-Page Ring Buffer at C = 64.

  | | median KL ratio vs `q8_0` (E2S), measured | VRAM, computed | VRAM + RAM, computed |
  |---|---|---|---|
  | dense `q8_0` (E2S) | 1.000 | 0.536 | 0.536 |
  | dense `q4_0` (E3S) | 3.443 | 0.288 | 0.288 |
  | **DKV (A16)** | **1.126** | **0.244** | **0.253** |

  All Phase -1A readings: [`docs/benchmarks.md`](docs/benchmarks.md). A16 was chosen as #121's secondary hypothesis on development rows already seen, then confirmed on held-out.
- **Phase 0 (the engine) has started; no speed number exists yet.**
  - Measured so far: NVMe read latency for the refine reads on a WD SN850X ([#126](https://github.com/xenodeve/dynamic-kvcache/issues/126)). For A16, with an 80-Page ring, held-out selections and the best queue depth, it is p50 4.69 ms and p95 28.2 ms per token. Waiting on NVMe at every miss would therefore be too slow.
  - Open: the Hot/Warm RAM cache and prefetch study (#127), the predictor study, then the dense Q4/Q8 tok/s baseline on NVFP4 and the kernels.
- **The RFC** ([`docs/master-plan.md`](docs/master-plan.md), v3.0) is the wider proposal.
  - The adapter contract, Axis 2 (the N-gram index), KV-ECC and the rest are candidates that need evidence first.
  - Pruned mechanisms are in [`docs/ERRATA.md`](docs/ERRATA.md).
  - The Phase -1A arms that dropped unselected Pages (E4–E7, with the Foveated Summary) lost to dense Q4 and were cut.
- **What it is not:** not a MIP module. It is an engine feature (attention kernel, KV memory, PCIe and NVMe transfer), developed apart from [mip-research](https://github.com/xenodeve/mip-research). MIP benefits from it as a user of the engine.
- **Prior art it builds on:** SpeCache and StrataFlux (the same attention pattern), then Quest, ShadowKV, InfiniGen and ArkVale. All are in the [prior-art search](docs/research/2026-12-06-prior-art-dynamic-precision.md).

## Notes carried from mip-research (2026-12-02)

What MIP needs from DKV before any MIP result runs on it:
1. KV rollback to an earlier position (MIP steps back before a guessed name and forks continuations); design added in RFC v2.7 (**Epoch-Stamped Rollback**), awaiting implementation and Phase 0 parity test.
2. A parity gate against full KV, or a labelled new environment: DKV is lossy by its own statement, so a result on it carries its own build label and is never pooled.
3. Gates by paired sign test (lead >= 2, one-sided p < 0.05) with a stop rule (more right answers lost than fixed), not `right->wrong = 0` alone.
4. A source for every constant (P = 64, the 75/25 split, <= 8 pages per step and layer, >= 85 % reuse, delta-PPL 0.05), fixed before data.

Premises to check before they are repeated: "np 13 = 73 GB" assumes a window per slot, while the mip-research PC layer runs `-kvu` (one KV pool for every slot); "21.5 KB/token measured" had no record; it is corrected to 17.4 KB/token at `q8_0`, computed from `config.json`, and "np 13 = 73 GB" becomes 13 × 4.56 GB = 59.3 GB with a window per slot (`docs/ERRATA.md` DKV-07).

---

## ภาษาไทย

**ข้อเสนอสถาปัตยกรรม KV cache สำหรับเครื่องผู้ใช้ทั่วไป ที่ VRAM ไม่พอสำหรับ KV ของ context ยาว** VRAM ควรเก็บไว้ให้ **weight** ของโมเดล (และ hot expert) โดยเฉพาะบน **Dense model** ที่การ offload weight แทบใช้งานจริงไม่ได้ DKV เก็บชุดข้อมูลบิตต่ำขนาดเล็กไว้ใน VRAM แล้วย้าย KV ความแม่นสูงไปไว้ใน tier ที่ inference engine ไม่ค่อยใช้เก็บ KV คือ Host RAM และ NVMe SSD

**เป้าหมาย (ผู้พัฒนา, 2026-12-05):**
- คุณภาพใกล้ dense `q8_0`: median KL ratio เทียบ dense `q8_0` ≤ 1.5 และต่ำที่สุดเท่าที่ design ทำได้
- VRAM ต่ำกว่า dense Q4 KV
- หน่วยความจำรวม (VRAM + RAM) ≤ 0.60 ของ BF16 KV (SSD เป็น storage ไม่นับเป็น memory)
- ความเร็วใกล้ Q4 KV บน build NVFP4 W4A8

## รูปแบบ attention: Dynamic Precision Attention

DKV attend **ทุก token** เหมือน full attention แต่ความแม่นของ K/V แต่ละ token **เปลี่ยนตาม query**
- ใน VRAM มี **shadow** บิตต่ำของทุก token
- ทุก step token ที่ query นี้ให้น้ำหนักมากที่สุดจะถูกสลับไปใช้สำเนา **`q8_0`** ที่ดึงมาจาก RAM หรือ NVMe
- จากนั้น softmax ครั้งเดียวบนทุก token

**สูตรเหมือนเดิม แต่รูปแบบไม่ใช่ทั้ง full attention (ทุก token ความแม่นเดียวกัน) และ sparse attention (เห็นแค่บาง token)** DKV ไม่ได้คิดรูปแบบนี้ **DKV คือการนำ Dynamic Precision Attention มาทำเป็น engine สำหรับเครื่องผู้ใช้ทั่วไปและโมเดล hybrid โดยต่อยอดจาก SpeCache (2025) และ StrataFlux (2026)** งานที่ตรงและเกือบตรงอยู่ใน[ผลค้นงานก่อนหน้า](docs/research/2026-12-06-prior-art-dynamic-precision.md) อ่านว่าคืออะไร ทำไมได้ผล หนึ่ง step ทำงานยังไง และอะไรเป็นของ DKV เอง: **[Dynamic Precision Attention](docs/dynamic-precision-attention.md)**

## สถานะ (2026-12-06)

- **Phase -1A (replay trace แบบ offline) ผ่านบน held-out แล้ว** (#121; 18 แถวที่ T 64–131K; Qwen3.5-4B แบบ bf16 HF ยังไม่ใช่ NVFP4) design คือ **A16**:
  - shadow 3.5 bit ใน VRAM
  - unit สำหรับ refine ขนาด 16 token ต่อ KV head ดึงจากสำเนา `q8_0` บน NVMe
  - Delta-Page Ring Buffer ที่ C = 64

  | | median KL ratio เทียบ `q8_0` (E2S) วัดจริง | VRAM คำนวณ | VRAM + RAM คำนวณ |
  |---|---|---|---|
  | dense `q8_0` (E2S) | 1.000 | 0.536 | 0.536 |
  | dense `q4_0` (E3S) | 3.443 | 0.288 | 0.288 |
  | **DKV (A16)** | **1.126** | **0.244** | **0.253** |

  ผลทั้งหมดของ Phase -1A อยู่ที่ [`docs/benchmarks.md`](docs/benchmarks.md) A16 ถูกเลือกเป็นสมมติฐานรองของ #121 บนแถว development ที่เคยเห็นแล้ว จากนั้นยืนยันบน held-out
- **Phase 0 (ตัว engine) เริ่มแล้ว แต่ยังไม่มีตัวเลขความเร็ว**
  - วัดไปแล้ว: latency ของการอ่าน NVMe สำหรับ refine บน WD SN850X ([#126](https://github.com/xenodeve/dynamic-kvcache/issues/126)) ของ A16 ที่ ring 80 Page, selection จาก held-out และ queue depth ที่ดีที่สุด ได้ p50 4.69 ms และ p95 28.2 ms ต่อ token ถ้ารอ NVMe ทุกครั้งที่ miss จะช้าเกินไป
  - ยังเปิดอยู่: งานศึกษา Hot/Warm RAM cache และ prefetch (#127) งานศึกษา predictor จากนั้นเป็น baseline tok/s ของ dense Q4/Q8 บน NVFP4 และ kernel
- **RFC** ([`docs/master-plan.md`](docs/master-plan.md), v3.0) คือข้อเสนอฉบับกว้าง
  - adapter contract, Axis 2 (N-gram index), KV-ECC และกลไกอื่นยังเป็นผู้สมัครที่ต้องมีหลักฐานก่อน
  - กลไกที่ตัดออกแล้วอยู่ใน [`docs/ERRATA.md`](docs/ERRATA.md)
  - arm ของ Phase -1A ที่ทิ้ง Page ที่ไม่ถูกเลือก (E4–E7 ที่ใช้ Foveated Summary) แพ้ dense Q4 และถูกตัดไปแล้ว
- **สิ่งที่ไม่ใช่:** ไม่ใช่ module ของ MIP เป็นฟีเจอร์ของ engine (attention kernel, หน่วยความจำ KV, การโอนข้อมูลผ่าน PCIe และ NVMe) พัฒนาแยกจาก [mip-research](https://github.com/xenodeve/mip-research) MIP ได้ประโยชน์ในฐานะผู้ใช้ engine
- **งานก่อนหน้าที่ต่อยอด:** SpeCache และ StrataFlux (รูปแบบ attention เดียวกัน) ตามด้วย Quest, ShadowKV, InfiniGen และ ArkVale ทั้งหมดอยู่ใน[ผลค้นงานก่อนหน้า](docs/research/2026-12-06-prior-art-dynamic-precision.md)

## สิ่งที่ MIP ต้องการจาก DKV (จาก mip-research, 2026-12-02)

1. ย้อน KV กลับไปตำแหน่งก่อนหน้าได้ (MIP ถอยกลับก่อนชื่อที่เดาและ fork ต่อ) RFC v2.7 เพิ่มแบบ **Epoch-Stamped Rollback** แล้ว รอสร้างและทดสอบ parity ใน Phase 0
2. gate parity เทียบ KV เต็ม หรือติด label เป็นสภาพแวดล้อมใหม่ เพราะ DKV เป็นแบบ lossy ตามที่ RFC บอกเอง ผลบนมันจึงไม่รวมกับผลอื่น
3. gate ด้วย sign test แบบจับคู่ (นำ >= 2, p ข้างเดียว < 0.05) พร้อมกฎหยุด (เสียคำตอบถูกมากกว่าที่แก้ได้) ไม่ใช่ `right->wrong = 0` อย่างเดียว
4. ที่มาของค่าคงที่ทุกตัว (P = 64, 75/25, <= 8 หน้าต่อ step ต่อชั้น, reuse >= 85%, delta-PPL 0.05) ตั้งก่อนเห็นข้อมูล

ต้องตรวจก่อนอ้าง: "np 13 = 73 GB" สมมติ window ต่อ slot แต่ PC layer ของ mip-research ใช้ `-kvu` (KV pool เดียวทุก slot) และ "21.5 KB/token ที่วัดได้" ไม่มี record จึงแก้เป็น 17.4 KB/token ที่ `q8_0` ซึ่งคำนวณจาก `config.json` และ "np 13 = 73 GB" กลายเป็น 13 × 4.56 GB = 59.3 GB ถ้าคิด window ต่อ slot (`docs/ERRATA.md` DKV-07)
