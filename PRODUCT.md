# Product

<!-- lang:en -->
> Product brief: who DKV is for and what it must achieve. There is no `DESIGN.md` — DKV has no
> user interface. The technical design lives in `docs/rfc-v2.2.md`.

## Users

**Primary:** an inference engine serving long-context, multi-slot workloads on a single 16 GB-class GPU, and the people running it. **Secondary:** MIP (`xenodeve/mip-research`), which uses
the engine and needs more slots and longer context per card — and which has stated requirements of
its own (`README.md`).

## Product Purpose

Cut KV-cache VRAM by 80–95% while staying near-lossless on fact/needle recall, multi-hop QA, long
reasoning and codebase tracking. **Succeeds when** the RFC's validation gates pass on measured data,
starting with Phase -1 (Temporal Page Reuse ≥ 85%, mean Demand Fetch ≤ 5 pages / step / layer) —
and not before. These are targets from the RFC, not results.

## Non-goals

**Lossless dense global synthesis** — a task that weighs every line of a 200K-token document equally
is a stated weakness of all sparse KV. Since RFC v2.3 every page still contributes a coarse summary
(`K_mean`, `V_mean`), which narrows the gap for whole-document overview, but sentence-level detail across
the whole document still calls for map-reduce. **Exact full-KV streaming from Host RAM** — not attempted
(RFC v2.5). **Recurrent / linear state** — on hybrid
models DKV touches only the full-attention layers. **A MIP module** — DKV never reads or writes model hidden state in v2.8 Lean Core (Signal A deferred to optional Phase 1.5; see `docs/ERRATA.md` `DKV-03`) and never passes through MIP's token channel.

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
> การออกแบบเชิงเทคนิคอยู่ใน `docs/rfc-v2.2.md`

## ผู้ใช้

**หลัก:** inference engine ที่ให้บริการงาน context ยาวหลาย slot บนการ์ดจอระดับ 16 GB ใบเดียว และคนที่รัน engine นั้น **รอง:** MIP (`xenodeve/mip-research`) ซึ่งใช้ engine และต้องการ slot มากขึ้นกับ context ยาวขึ้นต่อการ์ด และมีข้อกำหนดของตัวเองที่ระบุไว้แล้ว (`README.md`)

## เป้าหมายของผลิตภัณฑ์

ลด VRAM ของ KV cache ลง 80–95% โดยแทบไม่เสียความแม่นยำในงานดึงข้อเท็จจริง/needle, multi-hop QA, การคิดยาว และการตามโค้ดทั้ง codebase **ถือว่าสำเร็จเมื่อ** gate การตรวจสอบใน RFC ผ่านด้วยข้อมูลที่วัดจริง เริ่มจาก Phase -1 (Temporal Page Reuse ≥ 85%, Demand Fetch เฉลี่ย ≤ 5 หน้า / step / ชั้น) และไม่ถือว่าสำเร็จก่อนหน้านั้น ตัวเลขเหล่านี้เป็นเป้าจาก RFC ไม่ใช่ผลลัพธ์

## สิ่งที่ไม่ทำ

**สรุปทั้งเอกสารแบบ dense โดยไม่เสียเลย** งานที่ต้องให้น้ำหนักทุกบรรทัดของเอกสาร 200K tokens เท่า ๆ กัน เป็นจุดอ่อนที่ระบุไว้ของ sparse KV ทุกแบบ ตั้งแต่ RFC v2.3 ทุกหน้ายังมีสรุปแบบหยาบ (`K_mean`, `V_mean`) ทำให้ช่องว่างเรื่องภาพรวมทั้งเอกสารแคบลง แต่รายละเอียดระดับประโยคทั่วทั้งเอกสารยังต้องใช้ map-reduce **การ stream KV เต็มแบบ exact จาก Host RAM** ไม่ทำ (RFC v2.5) **state แบบ recurrent / linear** บนโมเดล hybrid DKV ยุ่งเฉพาะชั้น full attention **module ของ MIP** DKV ไม่อ่านหรือเขียน hidden state ของโมเดลใน v2.8 Lean Core (Signal A ถูกเลื่อนเป็น optional Phase 1.5; ดู `docs/ERRATA.md` `DKV-03`) และไม่ผ่าน token channel ของ MIP

## หลักการ

1. **วัดก่อนอ้าง** ตัวเลขทุกตัวเป็นเป้าหรือสมมติฐานจาก RFC จนกว่าจะมี record
2. **ไม่ลบ KV ต้นฉบับ** หน้าแค่ย้ายระหว่างชั้นหน่วยความจำ การดึงกลับจึงตรงเป๊ะ
3. **gate ที่ล้มได้ และตั้งไว้ก่อนเห็นข้อมูล** ทุกเฟสมีเกณฑ์ผ่านที่ระบุไว้ล่วงหน้า
4. **ซ่อนส่วนที่ซ่อนได้ ที่เหลือคำนวณในที่ที่มันอยู่** Speculative Prefetch แล้วตามด้วย CPU Partial Attention หรือ Demand Fetch ที่มีเพดาน ตามจุดตัดที่วัดได้ (RFC v2.4)
5. **replay แบบ offline ก่อนเขียน kernel** Phase -1 ตัดสินการออกแบบก่อนเขียน CUDA
<!-- lang:end -->
