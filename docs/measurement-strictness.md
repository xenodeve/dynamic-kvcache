# How strict DKV's measurements are, compared with common practice

**Why this page exists.** DKV's numbers are read against a stricter standard than most KV-cache papers on several axes. Read raw, they look worse than they are next to published results. On one axis our setup is more lenient instead. This page lists every axis with:
- what DKV measures;
- what papers usually measure;
- the size of the difference, where known;
- a number in the common convention.

Each number carries its register: **measured**, **derived** (arithmetic on measured numbers) or **hypothesis**.

**Policy.** Registered gates stay as they were; a gate is never relaxed after the fact. From #131 on, each readout also reports the standard-convention numbers below, and the dense baselines E2 and E3 run on the same rows. That replaces the cross-row derivations in the table.

## Where DKV is stricter

| # | Axis | DKV | Common practice | Size of the difference | A16 in the common convention |
|---|---|---|---|---|---|
| 1 | The q4 comparator | **E3S**: q4_0 with the sink (64) and tail (1,024) kept bf16 | plain q4_0 KV, as in llama.cpp `-ctk q4_0` (our **E3**) | E3/E3S median **3.10**, E3S wins 13 / 13 (measured, #105, T 19–37K) | A16 / plain q4_0 ≈ **0.10**, about 10× lower KL (derived: 0.384 × 0.826 / 3.10, across different row sets) |
| 2 | The q8 reference | **E2S**: q8_0 with sink and tail bf16 | plain q8_0 (our **E2**) | E2S/E2 **0.962** (measured, #121) | A16 / plain q8_0 ≈ **1.08** held-out (derived: 1.126 × 0.962); **1.045** on dev (measured, #113) |
| 3 | The quality metric | KL(bf16 ‖ arm) over the **full vocabulary in fp64**, per step, mean per question | task accuracy (RULER, LongBench, MATH, AIME), perplexity, or KL over a truncated vocabulary (StrataFlux: top 1,024 plus an "other" bucket) | Not quantified. Full-vocabulary KL moves on changes that never flip the chosen token; task scores often show no loss, or a gain, where KL is non-zero (StrataFlux Table A21 has quantised rows above BF16 on MATH500). | The top-1 flip rate is already computed per step (`replay._kl_flip_s2`) and is reported from #131 on. Task accuracy needs the engine (free-running decode). |
| 4 | The pass rule | paired sign test on **every** row, median ratio, registered before the run, held-out confirmation, E1b noise floor fail-closed | the mean over a benchmark, usually no held-out split | Stricter on reliability, not on level | – |
| 5 | VRAM accounting | resident bits / (16 · T), **including** the bf16 sink and tail, the ring buffer and the scales; the q4 line (0.28125) is plain q4_0 **without** a bf16 tail | KV bytes on the GPU, often without the fp16 windows or metadata | A16's 1,088 bf16 tokens and its ring are inside 0.2440 (computed, #121) | KV in VRAM **4.1× smaller than bf16** and 1.15× smaller than plain q4_0 (computed) |
| 6 | Total memory | `mem_total` counts **RAM too** (bar ≤ 0.60) | GPU memory only ("unchanged GPU memory", StrataFlux; "half the GPU memory", their Table A33) | Most systems that offload to RAM report no RAM figure | A16 on the NVMe tier: 0.2525 total (computed, #121) |
| 7 | The model | Qwen3.5-4B hybrid: all long-range attention passes through 8 full-attention layers | 7B–70B dense models | Hypothesis: a small model with few full-attention layers is more sensitive to KV error. Not measured here. | – |
| 8 | Where in the context | the last 512 decode steps of the model's own generation at T 64–131K (LongBench v2 contexts, #108, #121) | RULER retrieval, or PG-19 scored on the last 256 tokens | Similar depth; the task type differs | – |

## Where DKV is more lenient (counted against us, to keep the picture honest)

| # | Axis | DKV | Common practice | Effect |
|---|---|---|---|---|
| L1 | Teacher forcing | each arm replays the **bf16 trace's own tokens**, so no error compounds through later steps | free-running decode, scored on the final answer | **Can understate the loss.** SparseRepairer (2611.38285) reports that most damage at hard steps comes from KV written during earlier approximate steps, which a teacher-forced replay does not see. It needs a free-running test (#133 and the engine). |
| L2 | Speed | `T_STEP` 12.2 ms is **assumed** (ADR 0001); no DKV kernel is timed | measured tok/s | No speed claim can be made yet |
| L3 | Weights | traces in **bf16** | the product target is NVFP4 W4A8 | Weight error is not in these numbers |
| L4 | Design selection | A16 was chosen on dev rows that had already been seen; held-out was read once | – | One held-out reading only; the reserve rows stay unseen for confirmation |

## Where DKV stands in the common convention

These are derived numbers, to be replaced by same-row measurements from #131 on:
- **Quality:** about 10× lower KL than plain q4_0 KV, and about 1.05–1.08× the KL of plain q8_0 KV.
- **Memory:** KV in VRAM below plain q4_0, with total memory of about 0.25 of bf16 on the NVMe tier.
- **Not yet known:** task accuracy, free-running drift, and speed.

---

## ภาษาไทย

# การวัดของ DKV เข้มกว่าที่ใช้กันทั่วไปตรงไหนบ้าง

**ทำไมต้องมีหน้านี้:** ตัวเลขของ DKV ถูกวัดด้วยมาตรฐานที่เข้มกว่า paper KV-cache ส่วนใหญ่หลายด้าน ถ้าดูตัวเลขดิบเทียบกับผลที่ตีพิมพ์ จะดูแย่กว่าความจริง แต่มีบางด้านที่ setup ของเราผ่อนกว่า หน้านี้ไล่ทุกด้าน โดยบอกว่า:
- เราวัดอะไร
- paper ทั่วไปวัดอะไร
- ต่างกันมากแค่ไหน เท่าที่รู้
- ถ้าวัดตามแบบที่ใช้กันทั่วไปจะได้เท่าไร

ทุกตัวเลขระบุสถานะไว้ว่าเป็น **วัดจริง**, **คำนวณต่อ** (คำนวณจากตัวเลขที่วัดจริง) หรือ **สมมุติฐาน**

**นโยบาย:** gate ที่ลงทะเบียนไว้แล้วคงไว้เหมือนเดิม ไม่ผ่อนเกณฑ์ย้อนหลัง ตั้งแต่ #131 เป็นต้นไป ทุก readout จะรายงานตัวเลขแบบที่ใช้กันทั่วไปด้วย และรัน baseline dense E2 กับ E3 บนแถวเดียวกัน เพื่อแทนตัวเลขที่ตอนนี้ต้องคำนวณข้ามชุดแถว

## ด้านที่ DKV เข้มกว่า

| # | ด้าน | DKV | ที่ใช้กันทั่วไป | ต่างกันแค่ไหน | A16 ตามแบบที่ใช้ทั่วไป |
|---|---|---|---|---|---|
| 1 | q4 ที่ใช้เทียบ | **E3S**: q4_0 ที่เก็บ sink (64) และ tail (1,024) เป็น bf16 | q4_0 ล้วน แบบ llama.cpp `-ctk q4_0` (ของเราคือ **E3**) | E3/E3S median **3.10** และ E3S ชนะ 13/13 (วัดจริง, #105, T 19–37K) | A16 / q4_0 ล้วน ≈ **0.10** คือ KL ต่ำกว่าราว 10 เท่า (คำนวณต่อ: 0.384 × 0.826 / 3.10 ข้ามชุดแถว) |
| 2 | q8 ที่ใช้อ้างอิง | **E2S**: q8_0 ที่เก็บ sink และ tail เป็น bf16 | q8_0 ล้วน (ของเราคือ **E2**) | E2S/E2 **0.962** (วัดจริง, #121) | A16 / q8_0 ล้วน ≈ **1.08** บน held-out (คำนวณต่อ: 1.126 × 0.962) และ **1.045** บน dev (วัดจริง, #113) |
| 3 | ตัววัดคุณภาพ | KL(bf16 ‖ arm) บน **vocab ทั้งหมดใน fp64** ทุก step แล้วเฉลี่ยต่อคำถาม | ความแม่นของงาน (RULER, LongBench, MATH, AIME), perplexity หรือ KL บน vocab ที่ตัดแล้ว (StrataFlux: top 1,024 + bucket "other") | ยังไม่ได้วัดขนาด KL บน vocab เต็มขยับแม้ token ที่เลือกไม่เปลี่ยน ส่วนคะแนนงานมักไม่ตก หรือสูงขึ้นด้วยซ้ำ ในจุดที่ KL ไม่เป็นศูนย์ (StrataFlux Table A21 มีแถว quantized ที่ MATH500 สูงกว่า BF16) | อัตราที่ top-1 เปลี่ยนคำนวณไว้ทุก step อยู่แล้ว (`replay._kl_flip_s2`) จะรายงานตั้งแต่ #131 ส่วนความแม่นของงานต้องรอ engine เพราะต้อง decode เอง |
| 4 | กฎตัดสิน | sign test แบบจับคู่ต้องผ่าน **ทุกแถว**, ใช้ median ratio, ลงทะเบียนก่อนรัน, ยืนยันบน held-out และใช้ noise floor E1b แบบ fail-closed | ค่าเฉลี่ยบน benchmark มักไม่มี held-out | เข้มกว่าด้านความน่าเชื่อถือ ไม่ได้ทำให้ระดับตัวเลขแย่ลง | – |
| 5 | การนับ VRAM | bit ที่อยู่ใน VRAM / (16 · T) **รวม** sink และ tail bf16, ring buffer และ scale ส่วนเส้น q4 (0.28125) เป็น q4_0 ล้วน **ไม่มี** tail bf16 | นับ byte ของ KV บน GPU มักไม่รวมหน้าต่าง fp16 หรือ metadata | token bf16 1,088 ตัวและ ring ของ A16 อยู่ในตัวเลข 0.2440 แล้ว (คำนวณ, #121) | KV ใน VRAM **เล็กกว่า bf16 4.1 เท่า** และเล็กกว่า q4_0 ล้วน 1.15 เท่า (คำนวณ) |
| 6 | memory รวม | `mem_total` **นับ RAM ด้วย** (เกณฑ์ ≤ 0.60) | นับแค่ memory บน GPU ("unchanged GPU memory" ของ StrataFlux และ "half the GPU memory" ใน Table A33 ของเขา) | ระบบส่วนใหญ่ที่ offload ไป RAM ไม่รายงานตัวเลข RAM | A16 บน NVMe tier: รวม 0.2525 (คำนวณ, #121) |
| 7 | โมเดล | Qwen3.5-4B hybrid ที่ attention ระยะไกลทั้งหมดผ่าน full-attention เพียง 8 ชั้น | โมเดล dense 7B–70B | สมมุติฐาน: โมเดลเล็กที่มี full-attention น้อยชั้นน่าจะไวต่อ error ของ KV มากกว่า ยังไม่ได้วัด | – |
| 8 | ตำแหน่งใน context | 512 step สุดท้ายที่โมเดล generate เองที่ T 64–131K (context จาก LongBench v2, #108, #121) | RULER แบบค้นหา หรือ PG-19 ที่ให้คะแนน 256 token สุดท้าย | ความลึกใกล้กัน แต่ประเภทงานต่างกัน | – |

## ด้านที่ DKV ผ่อนกว่า (นับไว้ด้วยเพื่อให้ภาพตรงความจริง)

| # | ด้าน | DKV | ที่ใช้กันทั่วไป | ผล |
|---|---|---|---|---|
| L1 | Teacher forcing | ทุก arm replay **token ของ trace bf16** จึงไม่มี error สะสมไปยัง step ต่อๆ ไป | decode เอง แล้วให้คะแนนที่คำตอบสุดท้าย | **อาจทำให้ความเสียหายดูน้อยกว่าจริง** SparseRepairer (2611.38285) รายงานว่าความเสียหายส่วนใหญ่ที่ step ยากมาจาก KV ที่เขียนไว้ระหว่าง step ประมาณก่อนหน้า ซึ่ง replay แบบ teacher-forced มองไม่เห็น ต้องทดสอบแบบ decode เอง (#133 และ engine) |
| L2 | ความเร็ว | `T_STEP` 12.2 ms เป็น **ค่าสมมุติ** (ADR 0001) ยังไม่ได้จับเวลา kernel ของ DKV | วัด tok/s จริง | ยังอ้างเรื่องความเร็วไม่ได้ |
| L3 | Weight | trace เป็น **bf16** | เป้าของ product คือ NVFP4 W4A8 | ตัวเลขนี้ยังไม่รวม error ของ weight |
| L4 | การเลือก design | A16 ถูกเลือกบน dev rows ที่เคยดูแล้ว และอ่าน held-out ครั้งเดียว | – | มีผล held-out เพียงรอบเดียว แถวสำรองยังไม่ถูกแตะ เก็บไว้ยืนยัน |

## DKV อยู่ตรงไหนเมื่อวัดตามแบบที่ใช้ทั่วไป

ตัวเลขต่อไปนี้เป็นค่าคำนวณต่อ จะแทนด้วยผลวัดบนแถวเดียวกันตั้งแต่ #131:
- **คุณภาพ:** KL ต่ำกว่า q4_0 ล้วนราว 10 เท่า และสูงกว่า q8_0 ล้วนราว 1.05–1.08 เท่า
- **memory:** KV ใน VRAM ต่ำกว่า q4_0 ล้วน และ memory รวมราว 0.25 ของ bf16 บน NVMe tier
- **ยังไม่รู้:** ความแม่นของงาน, drift เมื่อ decode เอง และความเร็ว
