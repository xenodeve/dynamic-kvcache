# Dynamic KVCache (DKV): Dual-Axis Tiered Paging Architecture

**A proposed new KV cache architecture to solve VRAM scarcity on consumer PCs.** VRAM is scarce and expensive and should be reserved for what truly needs it — model **weights** and **hot experts**, especially on **Dense models** where weight offloading is impractical for real-time use and leaves minimal VRAM for KV cache. DKV spreads full-precision KV (`q8_0` or FP16/BF16) across memory tiers that standard inference engines rarely utilize for KV (Host RAM / DDR5 bandwidth and NVMe SSD), keeping only a small working set in VRAM. **Target:** free users forced onto Q4 (or lower) KV quantization so they can step up to `q8_0` or FP16/BF16 KV while consuming **less VRAM than normal Q4 KV** (80–95% less than Full KV), aiming for near-lossless quality close to Full `q8_0`/FP16/BF16 KV on fact/needle recall, multi-hop QA, and long reasoning, with more slots and longer context per card.

How it works: at each decode step DKV chooses which pages attention reads by two axes — a GPU **Hybrid RoPE-Invariant Bound** per page (with exact rotation slack) and an async CPU **Token-ID Direct N-gram Index** pinned to the user's query and recent thinking (with **Boundary Halo**). Pages it does not read exactly still count via one `(K_mean, V_mean)` **Foveated Summary** in VRAM, under a **Strict Partition Invariant**. A selected page not in VRAM is served in place by **CPU Partial Attention** in parallel with the GPU (merged exactly by **Online Softmax Merge**) or fetched over PCIe by a measured cutoff, with **Hit-Rate-Gated Promotion** and `O(1)` **Epoch-Stamped Rollback**. A single-mode **KV-ECC** loop (modeled on ECC RAM) checks **Coarse-Mass Leak Ratio (`ρ_coarse`)** and logit margin (`Δ_logit`) inline every step — triggering a CUDA-Graph-safe **Fixed `+M` CPU Burst** *before* emitting a faulty token, running **Turn-Boundary Clean KV Refresh** as patrol scrubbing, and auto-engaging **Auto I-Frame Async Background Sweep** (Full KV or `LOD 3` Mipmap in Host RAM, 0 ms GPU stall) during Dense Global Synthesis.

- **Status:** a proposal (RFC v2.9 — Lean Production Core + KV-ECC & Auto I-Frame Sweep, locked for Phase -1, [`docs/master-plan.md`](docs/master-plan.md); pruned mechanisms in [`docs/ERRATA.md`](docs/ERRATA.md)); nothing built or measured. The first stage is Phase -1, an offline Q/K/V trace replay, before any CUDA kernel.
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

**ข้อเสนอสถาปัตยกรรม KV cache แบบใหม่เพื่อแก้ปัญหาความไม่เพียงพอของ VRAM บนเครื่องผู้ใช้งานทั่วไป** เพราะ VRAM เป็นทรัพยากรที่มีค่าและต้นทุนสูง จึงควรสงวนไว้ใช้งานกับส่วนที่จำเป็นจริงๆ เช่น **Weight** และ **Hot Expert** โดยเฉพาะกับ **Dense Model** ที่การ offload weight แทบใช้งานจริงไม่ได้ ทำให้เหลือ VRAM ให้ KV Cache น้อยมาก DKV กระจาย KV ความละเอียดเต็ม (`q8_0` หรือ FP16/BF16) ไปยังชั้นหน่วยความจำหลายระดับที่ inference engine ทั่วไปไม่ค่อยนำมาใช้ประโยชน์เต็มที่ (Host RAM / DDR5 bandwidth และ NVMe SSD) โดยคงไว้ใน VRAM แค่ working set ขนาดเล็ก **เป้าหมาย:** ทำให้เครื่องที่เดิมต้องทนใช้ KV แบบ Q4 หรือต่ำกว่า สามารถขยับขึ้นมาใช้ KV ระดับ `q8_0` หรือ FP16/BF16 ได้เลย โดย **กิน VRAM น้อยกว่า Q4 KV ปกติ** (ลดลง 80–95% เทียบ Full KV) และตั้งเป้าคุณภาพใกล้เคียง Full `q8_0`/FP16/BF16 แบบ Near-Lossless ในงานดึงข้อเท็จจริง, needle, multi-hop QA และการคิดยาว พร้อมได้ slot มากขึ้นและ context ยาวขึ้นต่อการ์ด

กลไกการทำงาน: ในแต่ละ step ของการ decode จะเลือกว่า attention อ่านหน้าไหนด้วยสองแกน คือ **Hybrid RoPE-Invariant Bound** ต่อหน้าบน GPU (พร้อม exact rotation slack) และ **Token-ID Direct N-gram Index** แบบ async บน CPU ที่ pin ตามคำถามของผู้ใช้และการคิดล่าสุด (พร้อม **Boundary Halo**) หน้าที่ไม่ได้อ่านแบบละเอียดก็ยังมีผลผ่าน **Foveated Summary** `(K_mean, V_mean)` หนึ่งชุดใน VRAM ภายใต้ **Strict Partition Invariant** หน้าที่ถูกเลือกแต่ไม่อยู่ใน VRAM จะให้ **CPU Partial Attention** คำนวณในที่ที่มันอยู่ขนานกับ GPU (รวมผลแบบ exact ด้วย **Online Softmax Merge**) หรือดึงผ่าน PCIe ตามจุดตัดที่วัดได้บนเครื่อง ร่วมกับ **Hit-Rate-Gated Promotion** และ **Epoch-Stamped Rollback** แบบ `O(1)` โดยมีกรอบ **KV-ECC** โหมดเดียว (แนวคิด ECC RAM) ตรวจ **Coarse-Mass Leak Ratio (`ρ_coarse`)** และ logit margin (`Δ_logit`) ฟรีทุก step — ยิง **Fixed `+M` CPU Burst** (รองรับ CUDA Graph) แก้ *ก่อน* ปล่อย token ผิด, ทำ **Turn-Boundary Clean KV Refresh** เป็น patrol scrubbing, และเปิด **Auto I-Frame Async Background Sweep** (กวาด Full KV หรือ `LOD 3` Mipmap ใน Host RAM โดย 0 ms GPU stall) อัตโนมัติเมื่อเจองาน Dense Global Synthesis

- **สถานะ:** เป็นข้อเสนอ (RFC v2.9 — Lean Production Core + KV-ECC & Auto I-Frame Sweep, ล็อกสำหรับ Phase -1, [`docs/master-plan.md`](docs/master-plan.md); รายการที่ตัดออกอยู่ใน [`docs/ERRATA.md`](docs/ERRATA.md)) ยังไม่ได้สร้างหรือวัดอะไร ขั้นแรกคือ Phase -1 replay trace ของ Q/K/V แบบ offline ก่อนเขียน CUDA kernel
- **สิ่งที่ไม่ใช่:** ไม่ใช่ module ของ MIP เป็นฟีเจอร์ของ engine (attention kernel, หน่วยความจำ KV, การโอนข้าม PCIe) พัฒนาแยกจาก mip-research โดย MIP ได้ประโยชน์ในฐานะผู้ใช้ engine
- **งานก่อนหน้าที่ต่อยอด:** Quest, ShadowKV, InfiniGen, ArkVale (และตัวเลือกของ v2.7 ใน RFC §7 ต้องอ่านก่อนอ้างรายละเอียด)

## สิ่งที่ MIP ต้องการจาก DKV (จาก mip-research, 2026-12-02)

1. ย้อน KV กลับไปตำแหน่งก่อนหน้าได้ (MIP ถอยกลับก่อนชื่อที่เดาและ fork ต่อ) RFC v2.7 เพิ่มแบบ **Epoch-Stamped Rollback** แล้ว รอสร้างและทดสอบ parity ใน Phase 0
2. gate parity เทียบ KV เต็ม หรือติด label เป็นสภาพแวดล้อมใหม่ เพราะ DKV เป็นแบบ lossy ตามที่ RFC บอกเอง ผลบนมันจึงไม่รวมกับผลอื่น
3. gate ด้วย sign test แบบจับคู่ (นำ >= 2, p ข้างเดียว < 0.05) พร้อมกฎหยุด (เสียคำตอบถูกมากกว่าที่แก้ได้) ไม่ใช่ `right->wrong = 0` อย่างเดียว
4. ที่มาของค่าคงที่ทุกตัว (P = 64, 75/25, <= 8 หน้าต่อ step ต่อชั้น, reuse >= 85%, delta-PPL 0.05) ตั้งก่อนเห็นข้อมูล

ต้องตรวจก่อนอ้าง: "np 13 = 73 GB" สมมติ window ต่อ slot แต่ PC layer ของ mip-research ใช้ `-kvu` (KV pool เดียวทุก slot) และ "21.5 KB/token ที่วัดได้" ยังไม่มี record
