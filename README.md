# Dynamic KVCache (DKV): Dual-Axis Tiered Paging Architecture

**A proposed new KV cache architecture.** DKV keeps the full KV of every page and moves pages across three tiers (VRAM hot ring, host-RAM warm pool, NVMe cold store), choosing at each decode step which pages attention reads by two axes: a GPU key bounding box per page (`K_min`/`K_max`) and a CPU n-gram inverted index pinned to the user's query and the recent thinking. Aim: 80-95 % less KV VRAM, near-lossless on fact and needle recall, multi-hop QA and long reasoning; more slots and longer context per card.

- **Status:** a proposal (RFC v2.2, [`docs/rfc-v2.2.md`](docs/rfc-v2.2.md)); nothing built or measured. The first stage is Phase -1, an offline Q/K trace replay, before any CUDA kernel.
- **What it is not:** not a MIP module. It is an engine feature (attention kernel, KV memory, PCIe transfer), developed apart from [mip-research](https://github.com/xenodeve/mip-research); MIP benefits from it as a user of the engine.
- **Prior art it builds on:** Quest, ShadowKV, InfiniGen, ArkVale (links in the RFC; each to be read before it is described).

## Notes carried from mip-research (2026-12-02)

What MIP needs from DKV before any MIP result runs on it:
1. KV rollback to an earlier position (MIP steps back before a guessed name and forks continuations); the RFC has none yet.
2. A parity gate against full KV, or a labelled new environment: DKV is lossy by its own statement, so a result on it carries its own build label and is never pooled.
3. Gates by paired sign test (lead >= 2, one-sided p < 0.05) with a stop rule (more right answers lost than fixed), not `right->wrong = 0` alone.
4. A source for every constant (P = 64, the 75/25 split, <= 8 pages per step and layer, >= 85 % reuse, delta-PPL 0.05), fixed before data.

Premises to check before they are repeated: "np 13 = 73 GB" assumes a window per slot, while the mip-research PC layer runs `-kvu` (one KV pool for every slot); "21.5 KB/token measured" has no record yet.

Update brief (developer, 2026-12-02, recorded in mip-research `docs/plans/2026-12-02-dks-dkv-update-brief.md`): the stack is named MIP Hub + DKS + DKV; DKV stays an engine track (llama.cpp / Strata-xeno), apart from the MIP protocol, and starts at Phase -1 (offline Q/K trace replay through HF `transformers` on MATH-500 / DeepMind trajectories with thinking > 8K tokens: temporal page reuse, speculative prefetch hit rate, demand fetches, GQA aggregation `sum` against `max`) before any CUDA kernel. Two premises of that phase: (1) the brief's checklist says DKV touches no hidden state, but Phase -1 dumps `Q`, an activation that is not KV state; that is fine for this engine track and stays out of MIP (MIP's rule: nothing reads or writes the model's hidden state); (2) the dump runs the model through `transformers` on a GPU (or a heavy CPU job) on the developer's PC, so it needs the developer's yes and a report like mip-research's nine items; MATH L5 is never opened there.

---

## ภาษาไทย

**ข้อเสนอสถาปัตยกรรม KV cache แบบใหม่** DKV เก็บ KV เต็มของทุกหน้าไว้ และย้ายหน้าไปมาระหว่างสามชั้น (VRAM hot ring, host RAM warm pool, NVMe cold store) ในแต่ละ step ของการ decode จะเลือกว่า attention อ่านหน้าไหนด้วยสองแกน คือ bounding box ของ key ต่อหน้าบน GPU (`K_min`/`K_max`) และ n-gram inverted index บน CPU ที่ pin ตามคำถามของผู้ใช้และการคิดล่าสุด เป้าหมาย: ลด VRAM ของ KV ลง 80-95% โดยแทบไม่เสียความแม่นยำในงานดึงข้อเท็จจริง, needle, multi-hop QA และการคิดยาว ได้ slot มากขึ้นและ context ยาวขึ้นต่อการ์ด

- **สถานะ:** เป็นข้อเสนอ (RFC v2.2, [`docs/rfc-v2.2.md`](docs/rfc-v2.2.md)) ยังไม่ได้สร้างหรือวัดอะไร ขั้นแรกคือ Phase -1 replay trace ของ Q/K แบบ offline ก่อนเขียน CUDA kernel
- **สิ่งที่ไม่ใช่:** ไม่ใช่ module ของ MIP เป็นฟีเจอร์ของ engine (attention kernel, หน่วยความจำ KV, การโอนข้าม PCIe) พัฒนาแยกจาก mip-research โดย MIP ได้ประโยชน์ในฐานะผู้ใช้ engine
- **งานก่อนหน้าที่ต่อยอด:** Quest, ShadowKV, InfiniGen, ArkVale (ลิงก์อยู่ใน RFC ต้องอ่านก่อนอ้าง)

## สิ่งที่ MIP ต้องการจาก DKV (จาก mip-research, 2026-12-02)

1. ย้อน KV กลับไปตำแหน่งก่อนหน้าได้ (MIP ถอยกลับก่อนชื่อที่เดาและ fork ต่อ) RFC ยังไม่มี
2. gate parity เทียบ KV เต็ม หรือติด label เป็นสภาพแวดล้อมใหม่ เพราะ DKV เป็นแบบ lossy ตามที่ RFC บอกเอง ผลบนมันจึงไม่รวมกับผลอื่น
3. gate ด้วย sign test แบบจับคู่ (นำ >= 2, p ข้างเดียว < 0.05) พร้อมกฎหยุด (เสียคำตอบถูกมากกว่าที่แก้ได้) ไม่ใช่ `right->wrong = 0` อย่างเดียว
4. ที่มาของค่าคงที่ทุกตัว (P = 64, 75/25, <= 8 หน้าต่อ step ต่อชั้น, reuse >= 85%, delta-PPL 0.05) ตั้งก่อนเห็นข้อมูล

ต้องตรวจก่อนอ้าง: "np 13 = 73 GB" สมมติ window ต่อ slot แต่ PC layer ของ mip-research ใช้ `-kvu` (KV pool เดียวทุก slot) และ "21.5 KB/token ที่วัดได้" ยังไม่มี record

brief อัปเดต (ผู้พัฒนา 2026-12-02 บันทึกใน mip-research `docs/plans/2026-12-02-dks-dkv-update-brief.md`): ชื่อ stack คือ MIP Hub + DKS + DKV; DKV ยังเป็นงานฝั่ง engine (llama.cpp / Strata-xeno) แยกจาก protocol ของ MIP เริ่มที่ Phase -1 (replay trace Q/K แบบ offline ผ่าน HF `transformers` บน trajectory ของ MATH-500 / DeepMind ที่คิดยาวเกิน 8K token: temporal page reuse, speculative prefetch hit rate, demand fetch, การรวม GQA แบบ `sum` เทียบ `max`) ก่อนเขียน CUDA kernel ใดๆ สมมติฐานสองข้อของ phase นี้: (1) checklist ของ brief บอกว่า DKV ไม่แตะ hidden state แต่ Phase -1 dump `Q` ซึ่งเป็น activation ไม่ใช่ KV state สำหรับงานฝั่ง engine นี้ทำได้ แต่ต้องอยู่นอก MIP (กฎของ MIP: ไม่อ่านไม่เขียน hidden state ของ model); (2) การ dump รัน model ผ่าน `transformers` บน GPU (หรืองาน CPU หนัก) บนเครื่องของผู้พัฒนา จึงต้องรอผู้พัฒนาอนุมัติ และรายงานแบบ 9 ข้อของ mip-research; ไม่เปิด MATH L5
