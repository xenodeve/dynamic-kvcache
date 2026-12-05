# Dynamic Precision Attention

<!-- lang:en -->

**Dynamic Precision Attention** is the attention pattern DKV uses. Every token is attended, as in full attention,
but each token's K/V reaches the attention formula at a precision chosen by the current query. Tokens that matter
to this query are read at high precision. The rest are read from a low-bit copy that never leaves VRAM.

**The formula stays the same; the pattern differs from full and sparse attention.** Attention is still
`softmax(QKᵀ/√d)·V` over every token, one softmax over the whole context. What changes is *which version* of each
K/V row goes into that formula. That choice is remade at every decode step, for every layer and every KV head.

**DKV did not invent the pattern.** SpeCache (2025, below) already attends a 1–2-bit copy of every token, with the
top-k tokens swapped to 16-bit. "Dynamic Precision Attention" is DKV's name for the family. DKV's own choices are
listed under [Related work](#related-work).

## Three attention patterns

| Pattern | Tokens attended | Precision of K/V | What is lost |
|---|---|---|---|
| Full attention (dense KV at bf16, q8_0 or q4_0) | every token | the same for every token | memory (bf16, q8_0) or quality everywhere (q4_0) |
| Sparse attention (Quest, eviction, top-k) | only the selected tokens | the same | everything outside the selection is invisible |
| **Dynamic Precision Attention (DKV, SpeCache)** | **every token** | **varies per token, chosen by the query** | only fine detail on tokens this query barely uses |

Sparse attention decides *whether* a token is seen. Dynamic Precision Attention decides *how sharply* it is seen.
It keeps every token, so DKV is not a sparse method and is not called sparse attention (#119). "Sparse attention"
stays a correct name for the methods in the second row.

## How one decode step works

The steps below describe arm A16 on Qwen3.5-4B ([`benchmarks.md`](benchmarks.md), #121). That model has 8
full-attention layers, 4 KV heads and head_dim 256.
- A16 was chosen as #121's secondary hypothesis (S1), on development rows already seen.
- It was then confirmed on 18 held-out rows. #121's primary arm was A12.

1. **Resident in VRAM for every token: a low-bit shadow.**
   - K: 3 bits per channel, with an fp16 scale and minimum per (channel, Page).
   - V: 3 bits in groups of 64 consecutive values, which is 4 groups per token at head_dim 256.
   - The shadow costs 3.5 bits per value including the scales.
2. **Kept exact: the sink and the tail.** The first 64 tokens and the most recent 1,024 stay in bf16.
3. **Score.** The current query attends over the whole context. The sink and the tail come in at bf16, every other
   token through its shadow. That gives the attention mass of every token without reading anything outside VRAM.
   It is a full dense attention pass, so a step runs two attention passes: this one and step 6.
4. **Select.** The top *units* by that mass are chosen: 128 per KV head, 512 per layer.
   - A unit is 16 consecutive tokens of one KV head.
   - 512 units are the same bytes as 32 Pages of 64 tokens across the 4 heads.
5. **Refine.** The selected units are swapped from the shadow to their **q8_0** copy.
   - The q8_0 copy lives in a lower tier: Host RAM, or NVMe.
   - Units already in the **Delta-Page Ring Buffer** in VRAM (1,024 units) are served from there.
   - Only the misses are read from the lower tier.
6. **Attend.** There is one dense softmax over all T tokens:
   - the sink and the tail at bf16;
   - the selected units at q8_0;
   - every other token from the shadow.

Nothing is dropped at any step. A token that the selection misses is still attended through its shadow. It costs
some precision, never the token itself.

## Why it works

- **Attention is concentrated.** In one decode step a small share of tokens carries most of the attention mass. A
  quantisation error on those tokens moves the output; the same error on a token with near-zero weight barely
  does. So precision is spent where the weight is.
- **The shadow is good enough to rank, not good enough to answer from.** Ranking only needs the order of the mass
  roughly right. Answering from low-bit KV everywhere is what dense q4 KV does, and that is where its KL comes from.
- **Every token stays visible.** The cut arms E4–E7 replaced the unselected Pages with a coarse summary, and A5
  dropped them. Both lost to dense q4 (#48, #99). Keeping a shadow of every token is what lets DKV come close to
  q8 rather than merely beat q4.
- **The query changes; the shadow does not.** Selection is remade every step from the shadow already in VRAM, so a
  change of topic costs refine reads, not a rebuild.

## What is measured, and what is not

Measured on 18 held-out rows at T 64–131K (#121, Phase -1A offline replay, bf16 HF, Qwen3.5-4B):

| | median KL ratio vs a fair q8_0 (E2S), measured | VRAM (fraction of bf16 KV), computed | VRAM + RAM, refine copy on NVMe, computed |
|---|---|---|---|
| q8_0 dense (E2S) | 1.000 | 0.5356 | 0.5356 |
| q4_0 dense (E3S) | 3.443 | 0.2880 | 0.2880 |
| **DKV, A16** | **1.126** | **0.2440** | **0.2525** |

- **Quality:** near q8_0, at less VRAM than q4_0. The memory fractions are computed from bit widths. The engine has
  not measured them yet.
- **Speed:** **not measured.**
  - Phase 0 has so far measured only NVMe read latency on logged selections (#126).
  - The Hot/Warm RAM cache study (#127) is still open.
  - Next come the dense q4/q8 tok/s baseline on NVFP4, the speed bar and the kernels.
- **Known costs against q4:**
  - Two attention passes per step (score, then attend), where dense q4 runs one.
  - The refine read on a miss. If the engine waits for NVMe on every miss, a decode step is slower than q4.
  - Mitigations under study:
    - prefetch the units a token is predicted to need;
    - serve a late miss from the shadow for one step and refine it in time for the next.

## Related work

- **Quest** selects Pages by query-aware bounds and attends only the selected ones, so it is sparse.
- **ShadowKV** keeps a low-rank K in VRAM and fetches the selected V. It is also sparse at attention time.
- **SpeCache** ([arXiv 2503.16163](https://arxiv.org/abs/2503.16163)) uses the same pattern.
  - It keeps a 1–2-bit copy of K and V in VRAM and the 16-bit KV in CPU RAM.
  - It attends all tokens with the top-k swapped to 16-bit (its Eq. 1).
  - It chooses the top-k per token, from a speculative next token's scores, so the fetch can be issued a step early.

DKV's own choices within the family:
- a 3.5-bit shadow, which the q8-level quality above rests on;
- a q8_0 refine rather than 16-bit, so the copy outside VRAM is half the size;
- per-KV-head 16-token units as the fetch grain;
- NVMe as the refine tier, with SSD not counted as memory;
- a Delta-Page Ring Buffer in VRAM.

These differences are design choices, not a new pattern.

Terms (Page, Delta-Page Ring Buffer, Tier) are defined in [`UBIQUITOUS_LANGUAGE.md`](../UBIQUITOUS_LANGUAGE.md).

<!-- lang:th -->

## ภาษาไทย

**Dynamic Precision Attention** คือรูปแบบ attention ที่ DKV ใช้ ทุก token ถูก attend เหมือน full attention แต่ K/V
ของแต่ละ token เข้าสูตร attention ด้วยความแม่นที่ query ของ token ปัจจุบันเป็นตัวเลือก token ที่สำคัญกับ query นี้ถูกอ่าน
แบบความแม่นสูง ส่วนที่เหลืออ่านจากสำเนาบิตต่ำที่อยู่ใน VRAM ตลอด

**สูตรเหมือนเดิม แต่รูปแบบต่างจาก full และ sparse attention** attention ยังเป็น `softmax(QKᵀ/√d)·V` บนทุก token
และใช้ softmax เดียวทั้ง context สิ่งที่เปลี่ยนคือ K/V แต่ละแถว*ใช้ฉบับไหน*เข้าสูตร การเลือกนี้ทำใหม่ทุก step ของ decode
ทุกชั้น และทุก KV head

**DKV ไม่ได้เป็นผู้คิดรูปแบบนี้คนแรก** SpeCache (2025, ดูด้านล่าง) attend สำเนา 1–2 bit ของทุก token อยู่แล้ว โดยสลับ
token ที่อยู่ใน top-k เป็น 16 bit "Dynamic Precision Attention" คือชื่อที่ DKV ใช้เรียกตระกูลนี้ ส่วนสิ่งที่ DKV เลือกเอง
อยู่ใน [งานที่เกี่ยวข้อง](#งานที่เกี่ยวข้อง)

## รูปแบบ attention สามแบบ

| รูปแบบ | token ที่ถูก attend | ความแม่นของ K/V | สิ่งที่เสีย |
|---|---|---|---|
| Full attention (dense KV ที่ bf16, q8_0 หรือ q4_0) | ทุก token | เท่ากันทุก token | memory (bf16, q8_0) หรือคุณภาพทั้งหมด (q4_0) |
| Sparse attention (Quest, eviction, top-k) | เฉพาะ token ที่เลือก | เท่ากัน | ทุกอย่างนอกที่เลือกมองไม่เห็นเลย |
| **Dynamic Precision Attention (DKV, SpeCache)** | **ทุก token** | **ต่างกันตาม token และ query เป็นตัวเลือก** | แค่รายละเอียดของ token ที่ query นี้แทบไม่ใช้ |

Sparse attention ตัดสินว่าจะ*เห็นหรือไม่เห็น* token ส่วน Dynamic Precision Attention ตัดสินว่าจะ*เห็นชัดแค่ไหน* token
ยังอยู่ครบทุกตัว DKV จึงไม่ใช่วิธีแบบ sparse และไม่เรียกว่า sparse attention (#119) ส่วนคำว่า "sparse attention"
ยังใช้เรียกวิธีในแถวที่สองได้ถูกต้อง

## ใน decode หนึ่ง step ทำงานยังไง

ขั้นตอนด้านล่างเป็นของ arm A16 บน Qwen3.5-4B ([`benchmarks.md`](benchmarks.md), #121) โมเดลนี้มี full attention
8 ชั้น KV head 4 ตัว และ head_dim 256
- A16 ถูกเลือกเป็นสมมติฐานรอง (S1) ของ #121 บนแถว development ที่เคยเห็นแล้ว
- จากนั้นยืนยันบนแถว held-out 18 แถว ส่วน arm หลักของ #121 คือ A12

1. **อยู่ใน VRAM สำหรับทุก token: shadow บิตต่ำ**
   - K: 3 bit ต่อ channel มี scale และค่าต่ำสุดแบบ fp16 ต่อ (channel, Page)
   - V: 3 bit ในกลุ่มละ 64 ค่าที่เรียงติดกัน คือ 4 กลุ่มต่อ token ที่ head_dim 256
   - รวม scale แล้ว shadow ใช้ 3.5 bit ต่อค่า
2. **เก็บแบบ exact: sink และ tail** 64 token แรกและ 1,024 token ล่าสุดอยู่ที่ bf16
3. **ให้คะแนน** query ปัจจุบัน attend ทั้ง context โดย sink และ tail เข้าที่ bf16 ส่วน token อื่นเข้าผ่าน shadow ได้
   attention mass ของทุก token โดยไม่ต้องอ่านอะไรนอก VRAM ขั้นนี้เป็น dense attention เต็มหนึ่งรอบ หนึ่ง step จึงมี
   attention สองรอบ คือรอบนี้กับขั้นที่ 6
4. **เลือก** เลือก *unit* ที่ mass สูงสุด 128 unit ต่อ KV head หรือ 512 unit ต่อชั้น
   - หนึ่ง unit คือ 16 token ติดกันของ KV head เดียว
   - 512 unit มีขนาด byte เท่ากับ 32 Page ขนาด 64 token ของทั้ง 4 head
5. **Refine** unit ที่ถูกเลือกถูกสลับจาก shadow ไปใช้สำเนา **q8_0**
   - สำเนา q8_0 อยู่ใน tier ที่ต่ำกว่า คือ Host RAM หรือ NVMe
   - unit ที่อยู่ใน **Delta-Page Ring Buffer** ใน VRAM อยู่แล้ว (1,024 unit) ใช้จากตรงนั้นได้เลย
   - อ่านจาก tier ที่ต่ำกว่าเฉพาะส่วนที่ miss
6. **Attend** softmax แบบ dense ครั้งเดียวบนทั้ง T token:
   - sink และ tail ที่ bf16
   - unit ที่ถูกเลือกที่ q8_0
   - token อื่นทั้งหมดจาก shadow

ไม่มี token ไหนถูกทิ้งในทุกขั้น token ที่การเลือกพลาดไปก็ยังถูก attend ผ่าน shadow เสียแค่ความแม่นบางส่วน ไม่เสีย token

## ทำไมถึงได้ผล

- **attention กระจุกตัว** ใน decode หนึ่ง step token ส่วนน้อยถือ attention mass ส่วนใหญ่ ความคลาดจากการ quantise บน
  token เหล่านั้นเปลี่ยนผลลัพธ์ แต่ความคลาดเท่ากันบน token ที่น้ำหนักแทบเป็นศูนย์แทบไม่มีผล ความแม่นจึงถูกใช้ตรงที่มีน้ำหนัก
- **shadow แม่นพอสำหรับจัดอันดับ แต่ไม่พอสำหรับใช้ตอบ** การจัดอันดับต้องการแค่ลำดับของ mass ที่ถูกคร่าวๆ ส่วนการตอบ
  จาก KV บิตต่ำทั้งหมดคือสิ่งที่ dense KV แบบ q4 ทำ และเป็นที่มาของ KL ที่สูงของมัน
- **ทุก token ยังมองเห็น** arm ที่ถูกตัดไปแล้ว E4–E7 แทน Page ที่ไม่ถูกเลือกด้วย summary แบบหยาบ และ A5 ทิ้ง Page
  เหล่านั้นไปเลย ทั้งสองแบบแพ้ dense q4 (#48, #99) การเก็บ shadow ของทุก token คือสิ่งที่ทำให้ DKV เข้าใกล้ q8
  ไม่ใช่แค่ชนะ q4
- **query เปลี่ยน แต่ shadow ไม่เปลี่ยน** การเลือกทำใหม่ทุก step จาก shadow ที่อยู่ใน VRAM อยู่แล้ว การเปลี่ยนเรื่องจึงมีต้นทุน
  แค่การอ่าน refine ไม่ต้องสร้างอะไรใหม่

## อะไรวัดแล้ว อะไรยังไม่ได้วัด

วัดบนแถว held-out 18 แถว ที่ T 64–131K (#121, Phase -1A replay แบบ offline, bf16 HF, Qwen3.5-4B):

| | median KL ratio เทียบ q8_0 แบบยุติธรรม (E2S) วัดจริง | VRAM (สัดส่วนของ bf16 KV) คำนวณจาก bit width | VRAM + RAM เมื่อสำเนา refine อยู่บน NVMe คำนวณ |
|---|---|---|---|
| q8_0 dense (E2S) | 1.000 | 0.5356 | 0.5356 |
| q4_0 dense (E3S) | 3.443 | 0.2880 | 0.2880 |
| **DKV, A16** | **1.126** | **0.2440** | **0.2525** |

- **คุณภาพ:** ใกล้ q8_0 โดยใช้ VRAM น้อยกว่า q4_0 สัดส่วน memory คำนวณจาก bit width ยังไม่ได้วัดบน engine จริง
- **ความเร็ว:** **ยังไม่ได้วัด**
  - Phase 0 วัดไปแล้วแค่ latency ของการอ่าน NVMe จาก selection ที่บันทึกไว้ (#126)
  - งานศึกษา Hot/Warm RAM cache (#127) ยังเปิดอยู่
  - ขั้นต่อไปคือ baseline tok/s ของ dense q4/q8 บน NVFP4 ตามด้วยเกณฑ์ความเร็วและ kernel
- **ต้นทุนที่รู้แล้วเมื่อเทียบกับ q4:**
  - attention สองรอบต่อ step (ให้คะแนน แล้วจึง attend) ขณะที่ dense q4 มีรอบเดียว
  - การอ่าน refine ตอน miss ถ้า engine ต้องรอ NVMe ทุกครั้งที่ miss decode หนึ่ง step จะช้ากว่า q4
  - ทางแก้ที่กำลังศึกษา:
    - prefetch unit ที่ทำนายว่า token จะต้องใช้
    - ใช้ shadow แทน miss ที่มาช้าไปหนึ่ง step แล้ว refine ให้ทัน step ถัดไป

## งานที่เกี่ยวข้อง

- **Quest** เลือก Page ด้วย bound ที่รู้ query แล้ว attend เฉพาะ Page ที่เลือก จึงเป็น sparse
- **ShadowKV** เก็บ K แบบ low-rank ใน VRAM แล้วดึง V ที่เลือก ตอน attend ก็เป็น sparse เช่นกัน
- **SpeCache** ([arXiv 2503.16163](https://arxiv.org/abs/2503.16163)) ใช้รูปแบบเดียวกัน
  - เก็บสำเนา K และ V แบบ 1–2 bit ใน VRAM และเก็บ KV 16 bit ไว้ใน CPU RAM
  - attend ทุก token โดยสลับ top-k เป็น 16 bit (สมการที่ 1 ของ paper)
  - เลือก top-k ทีละ token จากคะแนนของ speculative token ถัดไป เพื่อสั่งดึงข้อมูลล่วงหน้าได้หนึ่ง step

สิ่งที่ DKV เลือกเองในตระกูลนี้:
- shadow 3.5 bit ซึ่งเป็นฐานของคุณภาพระดับ q8 ด้านบน
- refine เป็น q8_0 ไม่ใช่ 16 bit สำเนานอก VRAM จึงมีขนาดครึ่งเดียว
- ใช้ unit 16 token ต่อ KV head เป็นหน่วยในการดึง
- ใช้ NVMe เป็น tier ของ refine โดยไม่นับ SSD เป็น memory
- มี Delta-Page Ring Buffer ใน VRAM

ความต่างเหล่านี้เป็นการเลือก design ไม่ใช่รูปแบบใหม่

ศัพท์ (Page, Delta-Page Ring Buffer, Tier) นิยามไว้ใน [`UBIQUITOUS_LANGUAGE.md`](../UBIQUITOUS_LANGUAGE.md)
