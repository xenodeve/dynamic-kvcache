# Dynamic KVCache (DKV): Dual-Axis Tiered Paging Architecture

**A proposed new KV cache architecture.** DKV keeps the full KV of every page and moves pages across three tiers (VRAM hot ring, host-RAM warm pool, NVMe cold store), choosing at each decode step which pages attention reads by two axes: a GPU key bounding box per page (`K_min`/`K_max`) and a CPU n-gram inverted index pinned to the user's query and the recent thinking. Pages it does not read exactly still count: each keeps one `(K_mean, V_mean)` summary in VRAM, so attention always sees a coarse view of the whole context, and pages are fetched ahead of need from signals inside the engine (a proxy query after the first DeltaNet layer, the token just chosen, and the summaries' scores in the previous layer). A selected page that is not in VRAM is either computed by the CPU in place, in parallel with the GPU, and merged exactly by online softmax, or fetched over PCIe, by a cutoff measured on the machine; only pages with a high recent hit rate are promoted into VRAM. Aim: 80-95 % less KV VRAM, near-lossless on fact and needle recall, multi-hop QA and long reasoning; more slots and longer context per card.

- **Status:** a proposal (RFC v2.7, [`docs/rfc-v2.2.md`](docs/rfc-v2.2.md)); nothing built or measured. The first stage is Phase -1, an offline Q/K trace replay, before any CUDA kernel.
- **What it is not:** not a MIP module. It is an engine feature (attention kernel, KV memory, PCIe transfer), developed apart from [mip-research](https://github.com/xenodeve/mip-research); MIP benefits from it as a user of the engine.
- **Prior art it builds on:** Quest, ShadowKV, InfiniGen, ArkVale (plus v2.7 candidates in RFC §7; each to be read before detailed citation).

## Notes carried from mip-research (2026-12-02)

What MIP needs from DKV before any MIP result runs on it:
1. KV rollback to an earlier position (MIP steps back before a guessed name and forks continuations); design added in RFC v2.7 (**Epoch-Stamped Rollback**), awaiting implementation and Phase 0 parity test.
2. A parity gate against full KV, or a labelled new environment: DKV is lossy by its own statement, so a result on it carries its own build label and is never pooled.
3. Gates by paired sign test (lead >= 2, one-sided p < 0.05) with a stop rule (more right answers lost than fixed), not `right->wrong = 0` alone.
4. A source for every constant (P = 64, the 75/25 split, <= 8 pages per step and layer, >= 85 % reuse, delta-PPL 0.05), fixed before data.

Premises to check before they are repeated: "np 13 = 73 GB" assumes a window per slot, while the mip-research PC layer runs `-kvu` (one KV pool for every slot); "21.5 KB/token measured" has no record yet.

---

## ภาษาไทย

**ข้อเสนอสถาปัตยกรรม KV cache แบบใหม่** DKV เก็บ KV เต็มของทุกหน้าไว้ และย้ายหน้าไปมาระหว่างสามชั้น (VRAM hot ring, host RAM warm pool, NVMe cold store) ในแต่ละ step ของการ decode จะเลือกว่า attention อ่านหน้าไหนด้วยสองแกน คือ bounding box ของ key ต่อหน้าบน GPU (`K_min`/`K_max`) และ n-gram inverted index บน CPU ที่ pin ตามคำถามของผู้ใช้และการคิดล่าสุด หน้าที่ไม่ได้อ่านแบบละเอียดก็ยังมีผล: แต่ละหน้าเก็บสรุป `(K_mean, V_mean)` หนึ่งชุดไว้ใน VRAM ทำให้ attention เห็นภาพรวมหยาบของ context ทั้งหมดเสมอ และหน้าต่าง ๆ ถูกดึงมาก่อนจะต้องใช้ จากสัญญาณภายใน engine (proxy query หลัง DeltaNet ชั้นแรก, token ที่เพิ่งเลือก และคะแนนของสรุปในชั้นก่อนหน้า) หน้าที่ถูกเลือกแต่ไม่อยู่ใน VRAM จะให้ CPU คำนวณในที่ที่มันอยู่ ขนานไปกับ GPU แล้วรวมผลแบบ exact ด้วย online softmax หรือดึงผ่าน PCIe ตามจุดตัดที่วัดได้บนเครื่อง และเฉพาะหน้าที่ถูกใช้บ่อยช่วงหลังเท่านั้นที่ถูกย้ายขึ้น VRAM เป้าหมาย: ลด VRAM ของ KV ลง 80-95% โดยแทบไม่เสียความแม่นยำในงานดึงข้อเท็จจริง, needle, multi-hop QA และการคิดยาว ได้ slot มากขึ้นและ context ยาวขึ้นต่อการ์ด

- **สถานะ:** เป็นข้อเสนอ (RFC v2.7, [`docs/rfc-v2.2.md`](docs/rfc-v2.2.md)) ยังไม่ได้สร้างหรือวัดอะไร ขั้นแรกคือ Phase -1 replay trace ของ Q/K แบบ offline ก่อนเขียน CUDA kernel
- **สิ่งที่ไม่ใช่:** ไม่ใช่ module ของ MIP เป็นฟีเจอร์ของ engine (attention kernel, หน่วยความจำ KV, การโอนข้าม PCIe) พัฒนาแยกจาก mip-research โดย MIP ได้ประโยชน์ในฐานะผู้ใช้ engine
- **งานก่อนหน้าที่ต่อยอด:** Quest, ShadowKV, InfiniGen, ArkVale (และตัวเลือกของ v2.7 ใน RFC §7 ต้องอ่านก่อนอ้างรายละเอียด)

## สิ่งที่ MIP ต้องการจาก DKV (จาก mip-research, 2026-12-02)

1. ย้อน KV กลับไปตำแหน่งก่อนหน้าได้ (MIP ถอยกลับก่อนชื่อที่เดาและ fork ต่อ) RFC v2.7 เพิ่มแบบ **Epoch-Stamped Rollback** แล้ว รอสร้างและทดสอบ parity ใน Phase 0
2. gate parity เทียบ KV เต็ม หรือติด label เป็นสภาพแวดล้อมใหม่ เพราะ DKV เป็นแบบ lossy ตามที่ RFC บอกเอง ผลบนมันจึงไม่รวมกับผลอื่น
3. gate ด้วย sign test แบบจับคู่ (นำ >= 2, p ข้างเดียว < 0.05) พร้อมกฎหยุด (เสียคำตอบถูกมากกว่าที่แก้ได้) ไม่ใช่ `right->wrong = 0` อย่างเดียว
4. ที่มาของค่าคงที่ทุกตัว (P = 64, 75/25, <= 8 หน้าต่อ step ต่อชั้น, reuse >= 85%, delta-PPL 0.05) ตั้งก่อนเห็นข้อมูล

ต้องตรวจก่อนอ้าง: "np 13 = 73 GB" สมมติ window ต่อ slot แต่ PC layer ของ mip-research ใช้ `-kvu` (KV pool เดียวทุก slot) และ "21.5 KB/token ที่วัดได้" ยังไม่มี record
