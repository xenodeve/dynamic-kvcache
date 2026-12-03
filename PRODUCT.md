# Product

<!-- lang:en -->
> Product brief: who DKV is for and what it must achieve. There is no `DESIGN.md` — DKV has no
> user interface. The technical design lives in `docs/master-plan.md`.

## Users

**Primary:** an inference engine serving long-context, multi-slot workloads on a single 16 GB-class GPU, and the people running it. **Secondary:** MIP (`xenodeve/mip-research`), which uses
the engine and needs more slots and longer context per card — and which has stated requirements of
its own (`README.md`).

## Product Purpose

Address VRAM scarcity on consumer PCs by reserving costly VRAM for model **weights** and **hot experts** — especially on **Dense models**, where weight offloading is impractical — while distributing full-precision KV (`q8_0` or FP16/BF16) across underutilized host memory tiers (Host RAM + NVMe SSD). **Target:** let systems previously forced onto Q4 (or lower) KV step up to `q8_0`/FP16/BF16 KV while using **less VRAM than Q4 KV** (cutting KV-cache VRAM by 80–95% vs Full KV) and staying near-lossless (close to Full `q8_0`/FP16/BF16) on fact/needle recall, multi-hop QA, long reasoning and codebase tracking. **Succeeds when** the RFC's validation gates pass on measured data, starting with Phase -1A (gates in `docs/superpowers/plans/2026-12-03-phase-1a-trace-replay.md`) — and not before. These are targets from the RFC, not results.

## Non-goals

**Per-token exact 100% dense global synthesis** — a task that weighs every line of a 200K-token document equally on every single token is a natural weakness of sparse KV. Since RFC v2.3 every page contributes a coarse summary (`K_mean`, `V_mean`), and since RFC v2.9 **Auto I-Frame Async Background Sweep** (auto-triggered by **KV-ECC** when `ρ_coarse` stays high; a v3.0 candidate, not in the core) sweeps all cold pages asynchronously in Host RAM (full precision or `LOD 3` Mipmap), designed not to stall the GPU (unmeasured) — narrowing the gap substantially, though background I-Frames still carry multi-token lag. **Blocking per-token exact full-KV streaming from Host RAM** — not attempted. **Recurrent / linear state** — on hybrid models DKV touches only the full-attention layers. **A MIP module** — DKV never reads or writes model hidden state in v2.9 Lean Core (Signal A deferred to optional Phase 1.5; see `docs/ERRATA.md` `DKV-03`) and never passes through MIP's token channel.

## Principles

1. **Measure before claiming** — every figure is an RFC target or premise until a record exists.
2. **Never delete the original KV** — pages move between tiers; recall is exact.
3. **Falsifiable gates, fixed before data** — each phase has a pass gate stated in advance.
4. **Hide what can be hidden, compute the rest in place** — Speculative Prefetch, then CPU Partial Attention or a
   capped Demand Fetch by a measured cutoff (RFC v2.4).
5. **Offline replay before kernels** — Phase -1 decides the design before CUDA is written.
<!-- lang:end -->

<!-- lang:th -->
> สรุปตัวผลิตภัณฑ์: DKV ทำเพื่อใคร และต้องทำได้แค่ไหน ไม่มี `DESIGN.md` เพราะ DKV ไม่มีหน้าจอให้ผู้ใช้
> การออกแบบเชิงเทคนิคอยู่ใน `docs/master-plan.md`

## ผู้ใช้

**หลัก:** inference engine ที่ให้บริการงาน context ยาวหลาย slot บนการ์ดจอระดับ 16 GB ใบเดียว และคนที่รัน engine นั้น **รอง:** MIP (`xenodeve/mip-research`) ซึ่งใช้ engine และต้องการ slot มากขึ้นกับ context ยาวขึ้นต่อการ์ด และมีข้อกำหนดของตัวเองที่ระบุไว้แล้ว (`README.md`)

## เป้าหมายของผลิตภัณฑ์

แก้ปัญหาความไม่เพียงพอของ VRAM บนเครื่องผู้ใช้งานทั่วไป โดยสงวน VRAM ที่มีค่าและต้นทุนสูงไว้ใช้กับ **Weight** และ **Hot Expert** — โดยเฉพาะบน **Dense Model** ที่การ offload weight แทบใช้งานจริงไม่ได้ — แล้วกระจาย KV ความละเอียดเต็ม (`q8_0` หรือ FP16/BF16) ไปยังชั้นหน่วยความจำที่ inference engine ทั่วไปยังไม่ค่อยได้ใช้ประโยชน์เต็มที่ (Host RAM + NVMe SSD) **เป้าหมาย:** ทำให้เครื่องที่เดิมต้องทนใช้ KV แบบ Q4 หรือต่ำกว่า สามารถขยับมาใช้ `q8_0`/FP16/BF16 ได้เลย โดย **กิน VRAM น้อยกว่า KV แบบ Q4** (ลด VRAM ของ KV ลง 80–95% เทียบ Full KV) และรักษาคุณภาพใกล้เคียง Full `q8_0`/FP16/BF16 แบบ Near-Lossless ในงานดึงข้อเท็จจริง/needle, multi-hop QA, การคิดยาว และการตามโค้ดทั้ง codebase **ถือว่าสำเร็จเมื่อ** gate การตรวจสอบใน RFC ผ่านด้วยข้อมูลที่วัดจริง เริ่มจาก Phase -1A (gate อยู่ใน `docs/superpowers/plans/2026-12-03-phase-1a-trace-replay.md`) และไม่ถือว่าสำเร็จก่อนหน้านั้น ตัวเลขเหล่านี้เป็นเป้าจาก RFC ไม่ใช่ผลลัพธ์

## สิ่งที่ไม่ทำ

**สรุปทั้งเอกสารแบบ per-token exact 100%** งานที่ต้องให้น้ำหนักทุกบรรทัดของเอกสาร 200K tokens เท่า ๆ กันในทุก token เป็นข้อจำกัดตามธรรมชาติของ sparse KV ตั้งแต่ RFC v2.3 ทุกหน้ามีสรุปแบบหยาบ (`K_mean`, `V_mean`) และตั้งแต่ RFC v2.9 **Auto I-Frame Async Background Sweep** (เปิดอัตโนมัติโดย **KV-ECC** เมื่อ `ρ_coarse` สูงต่อเนื่อง; เป็นผู้สมัครใน v3.0 ไม่ได้อยู่ในแกน) กวาดหน้าเย็นทั้งหมดใน Host RAM แบบ async (ความละเอียดเต็มหรือ `LOD 3` Mipmap) โดยออกแบบให้ไม่ขวาง GPU (ยังไม่ได้วัด) ช่วยลดช่องว่างลงมาก แต่ฉากหลัง I-Frame ยังมี lag ระดับหลาย token **การ stream KV เต็มแบบ blocking ทุก token จาก Host RAM** ไม่ทำ **state แบบ recurrent / linear** บนโมเดล hybrid DKV ยุ่งเฉพาะชั้น full attention **module ของ MIP** DKV ไม่อ่านหรือเขียน hidden state ของโมเดลใน v2.9 Lean Core (Signal A ถูกเลื่อนเป็น optional Phase 1.5; ดู `docs/ERRATA.md` `DKV-03`) และไม่ผ่าน token channel ของ MIP

## หลักการ

1. **วัดก่อนอ้าง** ตัวเลขทุกตัวเป็นเป้าหรือสมมติฐานจาก RFC จนกว่าจะมี record
2. **ไม่ลบ KV ต้นฉบับ** หน้าแค่ย้ายระหว่างชั้นหน่วยความจำ การดึงกลับจึงตรงเป๊ะ
3. **gate ที่ล้มได้ และตั้งไว้ก่อนเห็นข้อมูล** ทุกเฟสมีเกณฑ์ผ่านที่ระบุไว้ล่วงหน้า
4. **ซ่อนส่วนที่ซ่อนได้ ที่เหลือคำนวณในที่ที่มันอยู่** Speculative Prefetch แล้วตามด้วย CPU Partial Attention หรือ Demand Fetch ที่มีเพดาน ตามจุดตัดที่วัดได้ (RFC v2.4)
5. **replay แบบ offline ก่อนเขียน kernel** Phase -1 ตัดสินการออกแบบก่อนเขียน CUDA
<!-- lang:end -->
