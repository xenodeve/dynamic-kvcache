# How strict DKV's measurements are, compared with common practice

**Why this page exists.** DKV's numbers are read against a stricter standard than most KV-cache papers on several axes. Read raw, they look worse than they are next to published results. On one axis our setup is more lenient instead. This page lists every axis with:
- what DKV measures;
- what papers usually measure;
- the size of the difference, where known;
- a number in the common convention.

Each number carries its register: **measured**, **derived** (arithmetic on measured numbers) or **hypothesis**.

**Policy (developer, 2026-12-06): compare in the common convention first.** From #131 on, the **primary** comparison of every readout uses the conventions papers use:
- plain q4_0 (E3) and plain q8_0 (E2) run on the same rows;
- KL against bf16 (ours is over the full vocabulary, stricter than the truncated KL some papers use) and the top-1 flip rate;
- KV VRAM as a fraction of bf16, in DKV's inclusive accounting (bf16 windows, ring and scales counted), against plain q4_0 at 0.28125;
- later, task accuracy with free-running decode.

The stricter comparators (E3S, E2S) become **secondary**. They are reported after the primary numbers, as the "harder bar".

**The primary bar is easier, and that is stated, not hidden.** E3 is about 3× easier to beat than E3S (#105), and E2 is easier than E2S (0.962). A gate that moves to E3 or E2 is **re-registered with its own threshold**, checked so that it does not land on a value already known. For example, A16 is already 1.045 against E2 on dev. A threshold is never carried over unchanged.

**Total memory is not demoted.** `mem_total` ≤ 0.60 with RAM counted stays the developer's target and gate. VRAM-only is reported beside it for comparison with papers that count only GPU memory.

Rules for runs that have not started are amended before they run. A gate is never relaxed after its data has been seen, so past readings keep their registered verdicts.

## Where DKV is stricter

| # | Axis | DKV | Common practice | Size of the difference | A16 in the common convention |
|---|---|---|---|---|---|
| 1 | The q4 comparator | **E3S**: q4_0 with the sink (64) and tail (1,024) kept bf16 | plain q4_0 KV, as in llama.cpp `-ctk q4_0` (our **E3**) | E3/E3S median **3.10**, E3S wins 13 / 13 (measured, #105, T 19–37K) | Same rows, measured: A16's median KL is **about 2.9× lower than E3S** (held-out, #121: 3.35e-4 vs 9.65e-4). Against plain q4_0 the gap is likely larger, but **hypothesis only**: chaining the 3.10 from T 19–37K onto 64–131K rows assumes the bf16 tail's effect does not change with T, and medians of ratios do not multiply. E3 on the same rows (#131) settles it. |
| 2 | The q8 reference | **E2S**: q8_0 with sink and tail bf16 | plain q8_0 (our **E2**) | E2S/E2 **0.962** (measured, #121) | A16 / plain q8_0: **1.064** on held-out (measured, #121) and **1.045** on dev (measured, #113) |
| 3 | The quality metric | KL(bf16 ‖ arm) over the **full vocabulary in fp64**, per step, mean per question | task accuracy (RULER, LongBench, MATH, AIME), perplexity, or KL over a truncated vocabulary (StrataFlux: top 1,024 plus an "other" bucket) | Not quantified. Full-vocabulary KL moves on changes that never flip the chosen token; task scores often show no loss, or a gain, where KL is non-zero (StrataFlux Table A21 has quantised rows above BF16 on MATH500). | The top-1 flip rate is already computed per step (`replay._kl_flip_s2`) and is reported from #131 on. Task accuracy needs the engine (free-running decode). |
| 4 | The pass rule | paired sign test counted over every row (adoption at ≥ 13 of 18 wins), median ratio, registered before the run, held-out confirmation, E1b noise floor fail-closed | the mean over a benchmark, usually no held-out split | Stricter on reliability, not on level | – |
| 5 | VRAM accounting | resident bits / (16 · T), **including** the bf16 sink and tail, the ring buffer and the scales; the q4 line (0.28125) is plain q4_0 **without** a bf16 tail | KV bytes on the GPU; whether fp16 windows and metadata are counted varies by paper (hypothesis: often not) | A16's 1,088 bf16 tokens and its ring are inside 0.2440 (computed, #121) | KV in VRAM **4.1× smaller than bf16** and 1.15× smaller than plain q4_0 (computed) |
| 6 | Total memory | `mem_total` counts **RAM too** (bar ≤ 0.60) | GPU memory only (StrataFlux's abstract: "unchanged GPU memory" and about half the GPU memory of vLLM; their Table A33 counts stored weights and KV in GB) | Hypothesis: most systems that offload to RAM report no RAM figure | A16 on the NVMe tier: 0.2525 total (computed, #121) |
| 7 | The model | Qwen3.5-4B hybrid: all long-range attention passes through 8 full-attention layers | mostly 7B–70B models, mostly dense; StrataFlux also has one hybrid (Qwen3.5-9B, up to 32K) | Hypothesis: a small model with few full-attention layers is more sensitive to KV error. Not measured here. | – |
| 8 | Where in the context | the last 512 decode steps of the model's own generation at T 64–131K (LongBench v2 contexts, #108, #121) | RULER retrieval, or PG-19 scored on the last 256 tokens | Similar depth; the task type differs | – |

## Where DKV is more lenient (counted against us, to keep the picture honest)

| # | Axis | DKV | Common practice | Effect |
|---|---|---|---|---|
| L1 | Teacher forcing | each arm replays the **bf16 trace's own token ids**. Its own written KV does compound: each arm decodes on its own cache copy, so the K/V and DeltaNet state of every window step come from that arm's hidden states (`phase1a/arms.py:228-246`). What cannot compound is a wrong token, because the next input is always the trace's | KL and perplexity in papers are teacher-forced too (StrataFlux scores PG-19 "with teacher forcing"), so this is lenient **only against task-accuracy results**, which decode freely | **Can understate the loss against task accuracy.** The replay sees written-KV damage, the effect SparseRepairer (2611.38285) reports, **only for the 512 window tokens**: the prefix, including the model's own earlier reasoning (thousands to tens of thousands of tokens), is written by the exact bf16 prefill, so damage accumulated over a long approximate generation is still not seen. It does not see **token divergence**: one wrong token changes everything after it. That needs free-running decode, which #137 adds (corrected 2026-12-06, `ERRATA.md` DKV-13). |
| L2 | Speed | `T_STEP` 12.2 ms is **assumed** (ADR 0001); no DKV kernel is timed | measured tok/s | No speed claim can be made yet |
| L3 | Weights | traces in **bf16** | the product target is NVFP4 W4A8 | Weight error is not in these numbers |
| L5 | Numerics | the replay's attention runs in **fp32** on fake-quantised K/V (`phase1a/ablation.py` `mix`, `mv`) | real kernels read fp16/bf16 inputs and round the softmax weights to half precision before P·V (accumulation is usually fp32) | Kernel rounding error is not in these numbers; L3 covers weights only |
| L6 | Coverage | one model, one prompt source (LongBench v2 contexts), 15–18 rows per reading | several benchmarks and models | A coverage limit, not a level bias |
| L4 | Design selection | A16 was chosen on dev rows that had already been seen; held-out was read once | – | One held-out reading only; the reserve rows stay unseen for confirmation |

## Where DKV stands in the common convention

Measured unless marked; the hypotheses are replaced by same-row measurements from #131 on:
- **Quality:** median KL about 2.9× lower than the strong q4 (E3S, measured on the same held-out rows), likely more against plain q4_0 (hypothesis, until #131 runs E3), and **1.045–1.064× the KL of plain q8_0** (measured, dev and held-out).
- **Memory:** KV in VRAM below plain q4_0, with total memory of about 0.25 of bf16 on the NVMe tier (computed from bit widths, #121; no engine has measured it).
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

**นโยบาย (ผู้พัฒนา, 2026-12-06): เทียบแบบที่ใช้กันทั่วไปก่อน** ตั้งแต่ #131 เป็นต้นไป การเปรียบเทียบ**หลัก**ของทุก readout ใช้แบบเดียวกับที่ paper ใช้:
- q4_0 ล้วน (E3) และ q8_0 ล้วน (E2) รันบนแถวเดียวกัน
- KL เทียบ bf16 (ของเราคิดบน vocab ทั้งหมด ซึ่งเข้มกว่า KL แบบตัด vocab ที่บาง paper ใช้) และอัตราที่ top-1 เปลี่ยน
- VRAM ของ KV เป็นสัดส่วนของ bf16 ตามวิธีนับแบบรวมของ DKV (นับหน้าต่าง bf16, ring และ scale) เทียบกับ q4_0 ล้วนที่ 0.28125
- ภายหลังเพิ่มความแม่นของงานแบบ decode เอง

ตัวเทียบที่เข้มกว่า (E3S, E2S) เป็นตัว**รอง** รายงานต่อจากตัวหลักในฐานะ "เกณฑ์ที่ยากกว่า"

**เกณฑ์หลักง่ายกว่า และต้องบอกไว้ตรงๆ ไม่ซ่อน** E3 ชนะง่ายกว่า E3S ราว 3 เท่า (#105) และ E2 ง่ายกว่า E2S (0.962) gate ที่ย้ายไปเทียบ E3 หรือ E2 ต้อง**ลงทะเบียนใหม่พร้อม threshold ของตัวเอง** และตรวจว่าไม่ได้ตั้งไว้ตรงกับค่าที่รู้อยู่แล้ว เช่น A16 เทียบ E2 บน dev ได้ 1.045 อยู่แล้ว ห้ามยก threshold เดิมมาใช้โดยไม่เปลี่ยน

**memory รวมไม่ถูกลดเป็นตัวรอง** `mem_total` ≤ 0.60 ที่นับ RAM ยังเป็นเป้าและ gate ของผู้พัฒนา ส่วน VRAM อย่างเดียวรายงานคู่กันไว้เทียบกับ paper ที่นับแค่ memory บน GPU

กฎของรอบที่ยังไม่ได้รันจะแก้ก่อนรัน gate จะไม่ถูกผ่อนหลังจากเห็นข้อมูลแล้ว ดังนั้นผลในอดีตคง verdict ตามที่ลงทะเบียนไว้

## ด้านที่ DKV เข้มกว่า

| # | ด้าน | DKV | ที่ใช้กันทั่วไป | ต่างกันแค่ไหน | A16 ตามแบบที่ใช้ทั่วไป |
|---|---|---|---|---|---|
| 1 | q4 ที่ใช้เทียบ | **E3S**: q4_0 ที่เก็บ sink (64) และ tail (1,024) เป็น bf16 | q4_0 ล้วน แบบ llama.cpp `-ctk q4_0` (ของเราคือ **E3**) | E3/E3S median **3.10** และ E3S ชนะ 13/13 (วัดจริง, #105, T 19–37K) | บนแถวเดียวกัน (วัดจริง): median KL ของ A16 **ต่ำกว่า E3S ราว 2.9 เท่า** (held-out, #121: 3.35e-4 เทียบ 9.65e-4) เทียบกับ q4_0 ล้วนน่าจะห่างกว่านี้ แต่**เป็นแค่สมมุติฐาน** เพราะการเอา 3.10 จาก T 19–37K มาต่อกับแถว 64–131K ต้องสมมุติว่าผลของ tail bf16 ไม่เปลี่ยนตาม T และ median ของอัตราส่วนคูณต่อกันไม่ได้ E3 บนแถวเดียวกัน (#131) จะตัดสิน |
| 2 | q8 ที่ใช้อ้างอิง | **E2S**: q8_0 ที่เก็บ sink และ tail เป็น bf16 | q8_0 ล้วน (ของเราคือ **E2**) | E2S/E2 **0.962** (วัดจริง, #121) | A16 / q8_0 ล้วน: **1.064** บน held-out (วัดจริง, #121) และ **1.045** บน dev (วัดจริง, #113) |
| 3 | ตัววัดคุณภาพ | KL(bf16 ‖ arm) บน **vocab ทั้งหมดใน fp64** ทุก step แล้วเฉลี่ยต่อคำถาม | ความแม่นของงาน (RULER, LongBench, MATH, AIME), perplexity หรือ KL บน vocab ที่ตัดแล้ว (StrataFlux: top 1,024 + bucket "other") | ยังไม่ได้วัดขนาด KL บน vocab เต็มขยับแม้ token ที่เลือกไม่เปลี่ยน ส่วนคะแนนงานมักไม่ตก หรือสูงขึ้นด้วยซ้ำ ในจุดที่ KL ไม่เป็นศูนย์ (StrataFlux Table A21 มีแถว quantized ที่ MATH500 สูงกว่า BF16) | อัตราที่ top-1 เปลี่ยนคำนวณไว้ทุก step อยู่แล้ว (`replay._kl_flip_s2`) จะรายงานตั้งแต่ #131 ส่วนความแม่นของงานต้องรอ engine เพราะต้อง decode เอง |
| 4 | กฎตัดสิน | sign test แบบจับคู่นับครบทุกแถว (ผ่านเมื่อชนะ ≥ 13 จาก 18), ใช้ median ratio, ลงทะเบียนก่อนรัน, ยืนยันบน held-out และใช้ noise floor E1b แบบ fail-closed | ค่าเฉลี่ยบน benchmark มักไม่มี held-out | เข้มกว่าด้านความน่าเชื่อถือ ไม่ได้ทำให้ระดับตัวเลขแย่ลง | – |
| 5 | การนับ VRAM | bit ที่อยู่ใน VRAM / (16 · T) **รวม** sink และ tail bf16, ring buffer และ scale ส่วนเส้น q4 (0.28125) เป็น q4_0 ล้วน **ไม่มี** tail bf16 | นับ byte ของ KV บน GPU ส่วนการนับหน้าต่าง fp16 และ metadata ต่างกันไปแต่ละ paper (สมมุติฐาน: มักไม่นับ) | token bf16 1,088 ตัวและ ring ของ A16 อยู่ในตัวเลข 0.2440 แล้ว (คำนวณ, #121) | KV ใน VRAM **เล็กกว่า bf16 4.1 เท่า** และเล็กกว่า q4_0 ล้วน 1.15 เท่า (คำนวณ) |
| 6 | memory รวม | `mem_total` **นับ RAM ด้วย** (เกณฑ์ ≤ 0.60) | นับแค่ memory บน GPU (abstract ของ StrataFlux: "unchanged GPU memory" และใช้ GPU memory ราวครึ่งหนึ่งของ vLLM ส่วน Table A33 นับ weight และ KV ที่เก็บไว้เป็น GB) | สมมุติฐาน: ระบบส่วนใหญ่ที่ offload ไป RAM ไม่รายงานตัวเลข RAM | A16 บน NVMe tier: รวม 0.2525 (คำนวณ, #121) |
| 7 | โมเดล | Qwen3.5-4B hybrid ที่ attention ระยะไกลทั้งหมดผ่าน full-attention เพียง 8 ชั้น | ส่วนใหญ่เป็นโมเดล 7B–70B และส่วนใหญ่เป็น dense โดย StrataFlux มี hybrid หนึ่งตัว (Qwen3.5-9B ถึง 32K) | สมมุติฐาน: โมเดลเล็กที่มี full-attention น้อยชั้นน่าจะไวต่อ error ของ KV มากกว่า ยังไม่ได้วัด | – |
| 8 | ตำแหน่งใน context | 512 step สุดท้ายที่โมเดล generate เองที่ T 64–131K (context จาก LongBench v2, #108, #121) | RULER แบบค้นหา หรือ PG-19 ที่ให้คะแนน 256 token สุดท้าย | ความลึกใกล้กัน แต่ประเภทงานต่างกัน | – |

## ด้านที่ DKV ผ่อนกว่า (นับไว้ด้วยเพื่อให้ภาพตรงความจริง)

| # | ด้าน | DKV | ที่ใช้กันทั่วไป | ผล |
|---|---|---|---|---|
| L1 | Teacher forcing | ทุก arm replay **token id ของ trace bf16** แต่ KV ที่ arm เขียนเองสะสม error ได้ เพราะแต่ละ arm decode บนสำเนา cache ของตัวเอง K/V และ state ของ DeltaNet ในทุก step ของ window จึงมาจาก hidden state ของ arm นั้น (`phase1a/arms.py:228-246`) สิ่งที่สะสมไม่ได้คือ token ที่ผิด เพราะ input ถัดไปเป็นของ trace เสมอ | KL และ perplexity ใน paper ก็ teacher-forced เหมือนกัน (StrataFlux ให้คะแนน PG-19 "with teacher forcing") ข้อนี้จึงผ่อนกว่า**เฉพาะเมื่อเทียบกับผลแบบความแม่นของงาน** ซึ่ง decode เอง | **อาจทำให้ความเสียหายดูน้อยกว่าจริงเมื่อเทียบกับความแม่นของงาน** replay เห็นความเสียหายจาก KV ที่เขียนไว้ ซึ่งเป็นผลที่ SparseRepairer (2611.38285) รายงาน **เฉพาะ 512 token ใน window เท่านั้น** ส่วน prefix ทั้งหมด รวมถึงเหตุผลที่โมเดลสร้างเองก่อนหน้า (หลายพันถึงหลายหมื่น token) เขียนจาก prefill แบบ bf16 ที่ exact ความเสียหายที่สะสมตลอดการ generate ยาวแบบประมาณค่าจึงยังมองไม่เห็น แต่ไม่เห็น **token ที่แยกทาง** คือ token ผิดหนึ่งตัวเปลี่ยนทุกอย่างหลังจากนั้น ส่วนนี้ต้องใช้การ decode เอง ซึ่ง #137 เพิ่มเข้ามา (แก้ไข 2026-12-06, `ERRATA.md` DKV-13) |
| L2 | ความเร็ว | `T_STEP` 12.2 ms เป็น **ค่าสมมุติ** (ADR 0001) ยังไม่ได้จับเวลา kernel ของ DKV | วัด tok/s จริง | ยังอ้างเรื่องความเร็วไม่ได้ |
| L3 | Weight | trace เป็น **bf16** | เป้าของ product คือ NVFP4 W4A8 | ตัวเลขนี้ยังไม่รวม error ของ weight |
| L5 | ความละเอียดตัวเลข | attention ใน replay คำนวณด้วย **fp32** บน K/V ที่จำลองการ quantize (`phase1a/ablation.py` `mix`, `mv`) | kernel จริงรับ input เป็น fp16/bf16 และปัด softmax weight เป็น half ก่อนคูณ P·V (ส่วนการสะสมค่ามักเป็น fp32) | error จากการปัดเศษของ kernel ไม่อยู่ในตัวเลขนี้ ส่วน L3 ครอบแค่ weight |
| L6 | ความกว้างของการทดสอบ | โมเดลเดียว prompt แหล่งเดียว (context จาก LongBench v2) 15–18 แถวต่อรอบ | หลาย benchmark และหลายโมเดล | เป็นข้อจำกัดด้าน coverage ไม่ได้ทำให้ระดับตัวเลขเอียง |
| L4 | การเลือก design | A16 ถูกเลือกบน dev rows ที่เคยดูแล้ว และอ่าน held-out ครั้งเดียว | – | มีผล held-out เพียงรอบเดียว แถวสำรองยังไม่ถูกแตะ เก็บไว้ยืนยัน |

## DKV อยู่ตรงไหนเมื่อวัดตามแบบที่ใช้ทั่วไป

ตัวเลขต่อไปนี้วัดจริง ยกเว้นที่ระบุไว้ ส่วนที่เป็นสมมุติฐานจะแทนด้วยผลวัดบนแถวเดียวกันตั้งแต่ #131:
- **คุณภาพ:** median KL ต่ำกว่า q4 แบบแข็ง (E3S) ราว 2.9 เท่า (วัดจริงบน held-out แถวเดียวกัน) เทียบกับ q4_0 ล้วนน่าจะห่างกว่านี้ (สมมุติฐาน รอ #131 รัน E3) และ **KL เป็น 1.045–1.064 เท่าของ q8_0 ล้วน** (วัดจริง บน dev และ held-out)
- **memory:** KV ใน VRAM ต่ำกว่า q4_0 ล้วน และ memory รวมราว 0.25 ของ bf16 บน NVMe tier (คำนวณจาก bit width, #121 ยังไม่มี engine วัดจริง)
- **ยังไม่รู้:** ความแม่นของงาน, drift เมื่อ decode เอง และความเร็ว
