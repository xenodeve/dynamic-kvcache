# Phase -1A: pre-run report (nine items)

<!-- lang:en -->

**Status:** draft. It goes to the advisor and #48 before the first session (`research.md` §5). Nothing below is measured
yet. Every number marked *unmeasured* is replaced by the smoke stage's measurement, which is written to `timing.txt`, and
the budget stage prints it.
Plan: [2026-12-03-phase-1a-trace-replay.md](../superpowers/plans/2026-12-03-phase-1a-trace-replay.md). Bundle:
[colab/README.md](../../colab/README.md).

**1. Rows × seeds × arms.**
- **Generation:** one sample per question (seed `20261203`, set again before every batch).
  - The first 100 development rows of OlympiadBench.
  - Held-out rows in hash order until 40 are exercised. That is at most 332, and `⌈40 / r⌉` when the development rate is
    r.
  - Only if the report routes to row 6: the same for the AIME held-out half, at most 185 rows.
- **Replay:** 7 forwards over a 512-step window per question.
  - E1, the reference with Pass 1's logs, plus E2-E7.
  - Development: every exercised question, plus 2 capped questions.
  - Held-out: the 40-question gate set, plus every capped question in its hash-order prefix.
- **Smoke:**
  - one batch of 8 development rows at a 4,096-token cap;
  - two of their windows through the 7 arms;
  - one synthetic trace at the largest T (prompt + 32,768 random tokens) through the 7 arms;
  - 2 rows × 512 greedy steps of teacher-forced E1 against `generate`.

**2. Sets.**
- `math-ai/olympiadbench` `test` @ `4faaf1e6`, 674 rows. The split is 342 development / 332 held-out, asserted at setup.
- The re-read pool: `di-zhang-fdu/AIME_1983_2024` @ `3e2cc863`, rows with `Problem Number ≥ 10`. The split is 189 / 185.

**3. Difficulty.** Olympiad-level competition math: text-only, English, open-ended. AIME problems 10-15 for the re-read.
No answer is scored.

**4. Kind.** An offline trace replay: sampled generation, then teacher-forced replay of the stored tokens. Arm against
arm, on the same question, the same card and the same commit. It is not an accuracy run and not an engine run.

**5. Expected minutes and how they were estimated.** The arithmetic is in the README's budget table. Every input is
*unmeasured*:
- 30 ms per decode step at batch 8 (#41 Turn 6's figure), with growth per step of context from the L4's spec-sheet
  bandwidth;
- 60 ms per replayed arm step (assumed);
- the exercised and capped rates of 0.30 are placeholders.

At those figures and 2.73 CU/h, the run without the re-read is about 1,196 minutes (19.9 h) and 54 CU. It is about 1,948
minutes and 89 CU at the C4 floor r = 0.12. A re-read adds about 701 minutes and 32 CU. **It does not fit one 12-hour L4
session.** Whether an A100 fits one session is not measured. The committed plan runs on about three L4 sessions, with
`FIT=stage` and resume from the pulled packs: about 1,316 minutes and 60 CU. Choosing between that and a single A100
session is the maintainer's decision. The unit balance is checked before launch.
The smoke measures the generation step time (fitted a + b·step) and the replay seconds at two values of T. The growth term
b is fitted on the smoke's 4,096 steps and **extrapolated to 32,768**, eight times past what it measured; a negative fit is
clamped to 0. Each long stage projects itself from those numbers before it starts. Each long stage's `budget_min` is the
unmeasured projection × 1.25: gen-dev 394, gen-heldout 514, replay-dev 144, replay-heldout 362. The re-read's is capped at
690, the session less its margin, so that one is the session length, not an estimate.

**The smoke run (`research.md` §4) is automated in the session.** It is the first stage after setup, on 8 real
development rows, and it stops the session at the first path that fails. The operator reads, in the pulled
`smoke.tar.gz`: `timing.txt`, `long.log` (prefill peak, cache per row, whether the batch fits), `tf.log`, the replay lines
with their peak memory and invariants, and then `budget/budget.log`.
- **The teacher-forcing tolerance:** top-1 must agree at every step where `generate`'s own top-1 / top-2 logit gap is
  over 1.0.
- **The vacuity check:** at least half the steps must have a gap over 1.0, or the check is vacuous and fails.

Both are plan calls with no source.

**6. Cards.** One Colab **L4** (24 GB, sm_89), picked by the cost rule: 2.73 CU/h (DKV's own P1/P2 driver logs) against the A100-40GB's
8.16 (mip-research, another build). Everything runs on it, one GPU job at a time: generation at batch 8, then the
census on the CPU, then the replay, one question and one arm at a time. On Colab there is no shared engine lock
(`research.md` §6 covers this PC's two cards). The VM's card runs nothing else. **This departs from the plan's "the
replay stays on the 5060 Ti":** generation and replay share the L4, and the card is in the build label. The plan line is
amended in the bundle PR (the maintainer's commit).

**Amended (#91, advisor, 2026-12-04):**
- **Generation moves to a Colab A100 80 GB** at batch 40, with both halves in one session (`colab/plan-a100.json`). The plan's preflight refuses a card under 70,000 MiB.
- **The replay stays on an L4** (`colab/plan-l4.json`), resuming from the A100's packs. Records keep their generation card, and the replay summaries carry the L4.
- **Capped rows that are not loops are continued to `CONT_CAP` = 44,032** generated tokens before each census. The continuation has its own seed, `CONT_SEED`, and runs at `CONT_BATCH` 16 on the A100 and 3 on the L4.
- **Why 44,032 (derived):** it is the L4 replay limit with a 10% margin, T 45,481, less the longest prompt, 1,327. A separate L4 smoke session (`colab/plan-l4-smoke.json`) runs before any A100 time and replays at T 45,327, the longest olympiadbench prompt; its peak must stay under 0.9 × 22.03 GiB.
- **Budgets:** the earlier 2.73 CU/h arithmetic above stands for the L4 stages only. The per-stage `budget_min` of both plans is derived in `colab/README.md`. The A100 80 GB runs at 13.1 CU/h, measured (run-a801a's driver: 15.83 CU/h with the L4's 2.73 also running). The A100 session is expected at about 567 min, 124 CU, with `cont-*` at their ceiling; at the genuine capped share it is about 520 min, 114 CU. `max_cu` 135 binds at 618 min.
- **The L4 smoke's pass rule** at T 45,327: allocated ≤ 19.83 GiB, reserved ≤ 21.0 GiB, and the nvidia-smi peak over that replay ≤ 22,528 MiB. Any one over stops the run before the A100, and `CONT_CAP` is re-derived; with generation's ~1.6 GiB reserved gap, the reserved rule binds first, at 41,984. Each census logs how many continued rows still hit `CONT_CAP`.

**7. Engine and build.**
- **Build label:** `4B bf16 · HF transformers · L4`. It is never pooled with the 5060 Ti or any other card.
- **Weights:** `Qwen/Qwen3.5-4B` @ `851bf6e8`, bf16. The sha256 of every downloaded file is written to `setup/model.sha`.
- **Software:** `transformers` 5.14.1 and the VM's own CUDA torch, whose version is checked unchanged after pip.
- **Optional kernels:** `flash-linear-attention` with `fla-core`, if they install; `causal-conv1d` is not built (#78), so the DeltaNet fast path is off (the torch fallback, fixed for the run). A resumed session
  must load the same ones as gen-dev did. `setup/assert.log` records
  whether the DeltaNet fast path is ON or OFF, and that is part of the environment.
- **Harness:** the commit in `MANIFEST.json`, checked file by file on the VM. Slice 6 and the re-read refuse any commit
  other than the one slice 5 recorded.
- There is no engine exe. Phase -1A does not use Strata.

**8. What is tested, why, and what each result means.** Plan G, on the held-out gate set only.
- **G2 (premise):** E4 (Oracle, `M` = 32, Foveated) against E3 (dense `q4_0`), by a paired sign test on per-question mean
  KL to E1.
- **G3 (fidelity):** E6 (Axis 1 `sum`, `q8_0`) and E7 (Axis 1 `max`, `q8_0`) against E3.
- **G1:** the median of E6's own misses per step per layer ≤ 5.05 (E7's when E7 carries the route).
- **Each result:**
  - pass: the arm leads by at least 2 with one-sided p < 0.05;
  - stop: E3 leads;
  - inconclusive: anything else, read once more on the re-read pool, where a second inconclusive is not passed. **An
    unread re-read counts as not passed:** when the AIME half ends below 40 exercised, there is no replay, and the report
    turns the main reading's inconclusive gates into not passed.
  The routing table in plan G maps the outcomes to the Phase 0 PRD, a Phase -1B arm, or the design's stop.
- **Why:** ~~this is the smallest offline test that can falsify DKV's premise (ADR 0002).~~ Withdrawn (#84): an exploratory
  development reading (`dev-read`, E4 against E3, not a gate) now runs before held-out is bought and can stop the run;
  the held-out gates remain the decisive test.
- Slice 5 runs every arm on development questions first and fails closed on any harness invariant, with held-out unread.
  No gate is read on development; the exploratory `dev-read` (#84) is not a gate.
- Every number carries its build label, its stratum and its count of distinct questions.

**9. Every flag of every arm.**

| Arm | Selection | Cold pages | KV | What it does |
|---|---|---|---|---|
| E1 | dense | — | bf16 | the reference logits; Pass 1 logs selection metrics online (plan F) |
| E2 | dense | — | `q8_0` | the prefix KV quantised once at the window start, each new K/V as appended; recurrent state as computed |
| E3 | dense | — | `q4_0` | as E2 at `q4_0`: the comparator |
| E4 | Oracle, top 32 pages by true mass | Foveated Summary | bf16 | the best selection, no quantisation (G2) |
| E5 | Axis 1 box bound, `sum` over groups | Foveated Summary | bf16 | sparsity and selector error without quantisation |
| E6 | Axis 1, `sum` | Foveated Summary | `q8_0` | the KV DKV ships (G3, G1) |
| E7 | Axis 1, `max` | Foveated Summary | `q8_0` | the second pre-registered selector (G3) |

Common to every arm:
- sink 64 tokens and recent window 1,024 tokens, both exact (512 once, if C4 falls back);
- `P` = 64, `B = M` = 32;
- every sparse arm is sparse in all 8 full-attention layers at once;
- the boxes and summaries come from the bf16 prefill's pre-RoPE keys.

Generation:
- `do_sample=True`, temperature 0.6, top-p 0.95, top-k 20, min-p 0, presence penalty 0, repetition penalty 1.0;
- cap 32,768 new tokens;
- the chat template with thinking on, plus the boxed-answer suffix;
- batches left-padded at batch size 8.

<!-- lang:th -->

**สถานะ:** ฉบับร่าง จะส่งให้ advisor และลงใน #48 ก่อนเปิด session แรก (`research.md` §5) ตัวเลขทุกตัวข้างล่างยังไม่ได้วัด ตัวที่เขียนว่า *ยังไม่วัด* จะถูกแทนด้วยค่าที่ stage smoke วัดได้ ค่านั้นเขียนลง `timing.txt` และ stage budget พิมพ์ออกมา
แผน: [2026-12-03-phase-1a-trace-replay.md](../superpowers/plans/2026-12-03-phase-1a-trace-replay.md) ตัว bundle: [colab/README.md](../../colab/README.md)

**1. จำนวนแถว × seed × arm**
- **Generation:** โจทย์ละหนึ่งคำตอบ (seed `20261203` ตั้งใหม่ก่อนทุก batch)
  - development 100 แถวแรกของ OlympiadBench
  - แถว held-out ตามลำดับ hash จนได้ 40 ข้อที่ exercised ซึ่งไม่เกิน 332 แถว และเท่ากับ `⌈40 / r⌉` เมื่อ rate ฝั่ง development คือ r
  - เฉพาะเมื่อ report ส่งไปแถว 6: ทำแบบเดียวกันกับครึ่ง held-out ของ AIME ไม่เกิน 185 แถว
- **Replay:** โจทย์ละ 7 forward บน window 512 step
  - E1 เป็นตัวอ้างอิงและบันทึก log ของ Pass 1 แล้วตามด้วย E2-E7
  - development: ทุกข้อที่ exercised บวกข้อ capped อีก 2 ข้อ
  - held-out: gate set 40 ข้อ บวกข้อ capped ทุกข้อใน prefix ตามลำดับ hash
- **Smoke:**
  - development หนึ่ง batch 8 แถว cap 4,096 token
  - window สองอันจากแถวเหล่านั้นผ่านครบ 7 arm
  - trace สังเคราะห์หนึ่งเส้นที่ T ใหญ่สุด (prompt + token สุ่ม 32,768) ผ่านครบ 7 arm
  - E1 แบบ teacher-forced เทียบกับ `generate` 2 แถว × 512 step แบบ greedy

**2. ชุดข้อมูล**
- `math-ai/olympiadbench` `test` @ `4faaf1e6` 674 แถว แบ่งเป็น development 342 / held-out 332 และ assert ตอน setup
- ชุดอ่านซ้ำ: `di-zhang-fdu/AIME_1983_2024` @ `3e2cc863` เฉพาะแถวที่ `Problem Number ≥ 10` แบ่ง 189 / 185

**3. ความยาก** คณิตแข่งขันระดับโอลิมปิก มีแต่ข้อความ ภาษาอังกฤษ คำตอบปลายเปิด ชุดอ่านซ้ำคือ AIME ข้อ 10-15 ไม่มีการตรวจคำตอบ

**4. ชนิดของการทดสอบ** replay trace แบบ offline: generate แบบ sample ก่อน แล้ว replay token ที่เก็บไว้แบบ teacher-forced เทียบ arm กับ arm บนโจทย์เดียวกัน การ์ดเดียวกัน commit เดียวกัน ไม่ใช่การวัดความแม่น และไม่ใช่การรัน engine

**5. เวลาที่คาด และคาดอย่างไร** วิธีคำนวณอยู่ในตารางงบใน README ทุกตัวเลขที่ใช้ *ยังไม่วัด*:
- 30 ms ต่อ decode step ที่ batch 8 (ตัวเลขจาก #41 Turn 6) บวกส่วนที่โตตาม context แต่ละ step ซึ่งคิดจาก bandwidth ตาม spec ของ L4
- 60 ms ต่อ step ของแต่ละ arm ตอน replay (สมมุติ)
- rate ของข้อ exercised และข้อ capped ที่ 0.30 เป็นค่าใส่ไว้เฉยๆ ไม่ใช่ค่าประมาณ

ที่ตัวเลขเหล่านี้และอัตรา 2.73 CU/ชม. งานทั้งหมดไม่นับการอ่านซ้ำราว 1,196 นาที (19.9 ชม.) 54 CU ถ้า r อยู่ที่พื้นของ C4 คือ 0.12 จะราว 1,948 นาที 89 CU การอ่านซ้ำเพิ่มอีกราว 701 นาที 32 CU **ไม่พอใน L4 session เดียวที่ยาว 12 ชั่วโมง** ส่วน A100 จะพอใน session เดียวหรือไม่ยังไม่ได้วัด แผนที่ commit ไว้รันราวสาม session ของ L4 ด้วย `FIT=stage` และ resume จาก pack ที่ดึงกลับมา รวมราว 1,316 นาที 60 CU จะเลือกแบบนี้หรือ A100 session เดียวเป็นการตัดสินใจของ maintainer และต้องตรวจยอด unit ก่อนเปิด
smoke วัดเวลาต่อ step ของ generation (fit เป็น a + b·step) และวินาทีของ replay ที่ T สองค่า ค่า b fit จาก 4,096 step ของ smoke แล้ว**ลากต่อไปถึง 32,768** ซึ่งไกลกว่าช่วงที่วัดแปดเท่า ถ้า fit ได้ค่าติดลบจะปัดเป็น 0 stage ยาวทุก stage ประมาณเวลาของตัวเองจากค่านี้ก่อนเริ่ม `budget_min` ของ stage ยาวแต่ละ stage เท่ากับค่าประมาณที่ยังไม่วัด × 1.25: gen-dev 394, gen-heldout 514, replay-dev 144, replay-heldout 362 ส่วนของการอ่านซ้ำถูกตัดไว้ที่ 690 คือความยาว session หักระยะเผื่อ ค่านั้นจึงเป็นความยาว session ไม่ใช่ค่าประมาณ

**smoke run (`research.md` §4) ทำอัตโนมัติใน session** เป็น stage แรกหลัง setup ใช้ development จริง 8 แถว และหยุด session ทันทีที่เส้นทางใดไม่ผ่าน ผู้ดูแลอ่านใน `smoke.tar.gz` ที่ดึงกลับมา: `timing.txt`, `long.log` (peak ของ prefill, cache ต่อแถว, batch พอหรือไม่), `tf.log`, บรรทัดของ replay พร้อม peak memory และ invariant แล้วจึง `budget/budget.log`
- **เกณฑ์ของ teacher forcing:** top-1 ต้องตรงกันทุก step ที่ช่องห่างระหว่าง logit อันดับ 1 กับ 2 ของ `generate` เองเกิน 1.0
- **การตรวจว่าไม่กลวง:** อย่างน้อยครึ่งหนึ่งของ step ต้องมีช่องห่างเกิน 1.0 ไม่อย่างนั้นถือว่าการตรวจกลวงและไม่ผ่าน

ทั้งสองข้อเป็นการตัดสินใจของแผนที่ไม่มีแหล่งอ้างอิง

**6. การ์ด** Colab **L4** หนึ่งใบ (24 GB, sm_89) เลือกตามกฎค่าใช้จ่าย: 2.73 CU/ชม. (จาก driver log ของ P1/P2 ของ DKV เอง) เทียบกับ 8.16 ของ A100-40GB (วัดใน mip-research บน build อื่น) ทุกอย่างรันบนการ์ดนี้ ทีละงาน GPU: generation ที่ batch 8 แล้ว census บน CPU แล้ว replay ทีละโจทย์ทีละ arm บน Colab ไม่มี engine lock ร่วม (`research.md` §6 ใช้กับการ์ดสองใบของเครื่องนี้) การ์ดของ VM ไม่ได้รันอย่างอื่น **ข้อนี้ต่างจากแผนที่ว่า "replay อยู่บน 5060 Ti":** generation กับ replay ใช้ L4 ร่วมกัน และชื่อการ์ดอยู่ใน build label ส่วนบรรทัดนั้นของแผนแก้ใน PR ของ bundle (commit ของ maintainer)

**แก้ไข (#91, advisor, 2026-12-04):**
- **ย้ายการ generate ไปที่ Colab A100 80 GB** ที่ batch 40 ทั้งสองครึ่งใน session เดียว (`colab/plan-a100.json`) preflight ของแผนนี้ปฏิเสธการ์ดที่หน่วยความจำต่ำกว่า 70,000 MiB
- **replay ยังอยู่บน L4** (`colab/plan-l4.json`) โดย resume จาก pack ของ A100 record เก็บการ์ดที่ใช้ generate ไว้ ส่วนสรุปผล replay เก็บว่าเป็น L4
- **แถวที่ติดเพดานและไม่วนถูกสร้างต่อจนถึง `CONT_CAP` = 44,032** token ก่อน census ของแต่ละครึ่ง การสร้างต่อใช้ seed ของตัวเอง (`CONT_SEED`) ที่ `CONT_BATCH` 16 บน A100 และ 3 บน L4
- **ทำไมเป็น 44,032 (คำนวณ):** คือขีดจำกัด replay ของ L4 ที่เผื่อ margin 10% (T 45,481) ลบ prompt ที่ยาวที่สุด (1,327) session smoke บน L4 แยกต่างหาก (`colab/plan-l4-smoke.json`) รันก่อนใช้เวลา A100 ใดๆ และ replay ที่ T 45,327 (prompt ที่ยาวที่สุดของ olympiadbench) โดย peak ต้องไม่เกิน 0.9 × 22.03 GiB
- **งบเวลา:** ตัวเลขที่อัตรา 2.73 CU/ชม. ข้างบนยังใช้ได้เฉพาะ stage บน L4 ส่วน `budget_min` รายตัวของทั้งสองแผนคำนวณไว้ใน `colab/README.md` A100 80 GB ใช้ 13.1 CU/ชม. ซึ่งเป็นค่าที่วัดได้ (driver ของ run-a801a อ่านได้ 15.83 CU/ชม. ขณะที่ L4 ซึ่งใช้ 2.73 ก็รันอยู่ด้วย) session ของ A100 คาดว่าใช้ราว 567 นาที 124 CU เมื่อคิด `cont-*` ที่เพดาน ถ้าคิดที่สัดส่วนแถวติดเพดานจริงจะราว 520 นาที 114 CU และ `max_cu` 135 จะตัดที่ 618 นาที
- **เกณฑ์ผ่านของ smoke บน L4** ที่ T 45,327: allocated ≤ 19.83 GiB, reserved ≤ 21.0 GiB และ peak ของ nvidia-smi ระหว่าง replay นั้น ≤ 22,528 MiB ถ้าข้อใดเกินจะหยุดก่อนใช้ A100 และคำนวณ `CONT_CAP` ใหม่ ถ้า reserved สูงกว่า allocated ราว 1.6 GiB เหมือนตอน generate เกณฑ์ reserved จะเป็นตัวจำกัดก่อน ที่ 41,984 census ของแต่ละครึ่งจะ log จำนวนแถวที่สร้างต่อแล้วยังชน `CONT_CAP`

**7. Engine และ build**
- **Build label:** `4B bf16 · HF transformers · L4` ไม่รวมกับ 5060 Ti หรือการ์ดอื่นเด็ดขาด
- **Weights:** `Qwen/Qwen3.5-4B` @ `851bf6e8` แบบ bf16 sha256 ของทุกไฟล์ที่ดาวน์โหลดบันทึกใน `setup/model.sha`
- **Software:** `transformers` 5.14.1 กับ CUDA torch ของ VM เอง ซึ่งตรวจว่าเวอร์ชันไม่เปลี่ยนหลัง pip
- **Kernel เสริม:** `flash-linear-attention` กับ `fla-core` ถ้าติดตั้งได้ ส่วน `causal-conv1d` ไม่ได้ build (#78) fast path ของ DeltaNet จึงปิด (torch fallback ตายตัวตลอดการรัน) session ที่ resume ต้องโหลดชุดเดียวกับที่ gen-dev ใช้ `setup/assert.log` บันทึกว่า fast path ของ DeltaNet เปิด (ON) หรือปิด (OFF) และนับเป็นส่วนหนึ่งของ environment
- **Harness:** commit ใน `MANIFEST.json` ตรวจทีละไฟล์บน VM slice 6 และการอ่านซ้ำไม่ยอมรันบน commit อื่นนอกจากที่ slice 5 บันทึกไว้
- ไม่มี exe ของ engine เพราะ Phase -1A ไม่ใช้ Strata

**8. ทดสอบอะไร ทำไม และผลแต่ละแบบหมายความว่าอะไร** ตาม plan G บน gate set ของ held-out เท่านั้น
- **G2 (premise):** E4 (Oracle, `M` = 32, Foveated) เทียบกับ E3 (dense `q4_0`) ด้วย paired sign test บน KL เฉลี่ยต่อโจทย์เทียบกับ E1
- **G3 (fidelity):** E6 (Axis 1 `sum`, `q8_0`) และ E7 (Axis 1 `max`, `q8_0`) เทียบกับ E3
- **G1:** median ของ miss ของ E6 เองต่อ step ต่อ layer ต้อง ≤ 5.05 (ใช้ของ E7 เมื่อ E7 เป็นตัวพาเส้นทาง)
- **ผลแต่ละแบบ:**
  - ผ่าน: arm นำอย่างน้อย 2 และ one-sided p < 0.05
  - หยุด: E3 นำ
  - ยังสรุปไม่ได้: กรณีอื่นทั้งหมด อ่านอีกครั้งบนชุดอ่านซ้ำ ถ้ายังสรุปไม่ได้เป็นครั้งที่สองถือว่าไม่ผ่าน **การอ่านซ้ำที่อ่านไม่ได้ถือว่าไม่ผ่าน:** ถ้าครึ่ง AIME หมดโดยมีข้อ exercised ไม่ถึง 40 ข้อ จะไม่มี replay และ report จะเปลี่ยน gate ที่ยังสรุปไม่ได้ของการอ่านหลักเป็นไม่ผ่าน

  ตารางเส้นทางใน plan G บอกว่าผลแต่ละแบบไปทางไหน: PRD ของ Phase 0, arm ของ Phase -1B หรือหยุดการออกแบบ
- **ทำไม:** ~~เป็นการทดสอบ offline ที่เล็กที่สุดที่ล้ม premise ของ DKV ได้ (ADR 0002)~~ ถอนแล้ว (#84): การอ่านเชิงสำรวจฝั่ง
  development (`dev-read`, E4 เทียบ E3, ไม่ใช่ gate) รันก่อนซื้อ held-out และหยุดการรันได้ ส่วน gate บน held-out ยังเป็นการทดสอบที่ชี้ขาด
- slice 5 รันทุก arm บนโจทย์ development ก่อน และหยุดทันทีถ้า invariant ของ harness ข้อไหนไม่ผ่าน โดยยังไม่ได้อ่าน held-out ไม่มีการอ่าน gate บน development
- ทุกตัวเลขมี build label, stratum และจำนวนโจทย์ที่ไม่ซ้ำกันติดไปด้วย

**9. ทุก flag ของทุก arm**

| Arm | การเลือก | หน้าที่ไม่ได้เลือก (cold page) | KV | ทำอะไร |
|---|---|---|---|---|
| E1 | dense | — | bf16 | logits อ้างอิง และ Pass 1 บันทึก selection metric ขณะรัน (plan F) |
| E2 | dense | — | `q8_0` | quantise KV ของ prefix ครั้งเดียวที่ต้น window และ K/V ใหม่ทุกตัวตอนต่อเข้าไป ส่วน recurrent state ใช้ตามที่คำนวณได้ |
| E3 | dense | — | `q4_0` | เหมือน E2 แต่ `q4_0` เป็นตัวเปรียบเทียบ |
| E4 | Oracle เลือก 32 หน้าตาม mass จริง | Foveated Summary | bf16 | การเลือกที่ดีที่สุดโดยไม่มี quantisation (G2) |
| E5 | box bound ของ Axis 1 แบบ `sum` ข้าม group | Foveated Summary | bf16 | วัดผลของ sparsity และความผิดพลาดของ selector โดยไม่มี quantisation |
| E6 | Axis 1 แบบ `sum` | Foveated Summary | `q8_0` | KV แบบที่ DKV จะใช้จริง (G3, G1) |
| E7 | Axis 1 แบบ `max` | Foveated Summary | `q8_0` | selector ตัวที่สองที่ลงทะเบียนไว้ล่วงหน้า (G3) |

ใช้ร่วมกันทุก arm:
- sink 64 token และ recent window 1,024 token เป็นค่า exact ทั้งคู่ (ใช้ 512 ครั้งเดียวถ้า C4 fall back)
- `P` = 64, `B = M` = 32
- arm แบบ sparse ทุกตัว sparse ทั้ง 8 full-attention layer พร้อมกัน
- box และ summary มาจาก key ก่อน RoPE ของ prefill แบบ bf16

Generation:
- `do_sample=True`, temperature 0.6, top-p 0.95, top-k 20, min-p 0, presence penalty 0, repetition penalty 1.0
- cap 32,768 token ใหม่
- chat template เปิด thinking พร้อม suffix ให้ตอบใน boxed
- batch เติม pad ด้านซ้าย ขนาด batch 8
