# Product

<!-- lang:en -->
> Product brief: who DKV is for and what it must achieve. There is no `DESIGN.md` — DKV has no
> user interface. Active architecture: `CONTEXT.md` & `docs/dynamic-precision-attention.md`;
> historical RFC v3.0: `docs/master-plan.md`.

## Users

**Primary:** an inference engine serving long-context, multi-slot workloads on a single consumer GPU (16–24 GB VRAM), and the people running it. **Secondary:** MIP (`xenodeve/mip-research`), which uses the engine and needs more slots and longer context per card — and which has stated requirements of its own (`README.md`).

## Product Purpose

Address VRAM scarcity on consumer PCs by reserving costly VRAM for model **weights** and **hot experts** — especially on **Dense models**, where weight offloading is impractical — while splitting a **7-bit nested KVarN** KV representation across VRAM (`3-bit` base) and Host RAM (`+4-bit` refinement, `0%` SSD in Phase 1; NVMe reserved for Phase 2 overflow/paused sessions).

**Worth-it bar (developer, 2026-12-05):**
- quality near dense `q8_0`: median KL ratio vs plain dense `q8_0` ≤ 1.5, as low as the design allows;
- KV VRAM strictly below dense `q4_0` (`< 0.28125` of `bf16`);
- total KV memory (VRAM + Host RAM) ≤ 0.60 of `bf16` (dense `q8_0` is `0.531`);
- decode speed near native `q4`/`q8` on the NVFP4 W4A8 engine build.

**Status (2026-12-07):**
- **Phase -1A quality & memory gates PASSED on held-out (`#121`, `#132`, `#147`, `#137`):** confirmed design **`SFA16`** achieved median KL **`1.016×` plain `q8_0`** (`0.126×` plain `q4_0`, `18/18` wins vs `q4_0`), **`100.0%` (`96/96`)** on RULER free-running decode at `65–136K`, KV VRAM max **`0.2456`** (incl. metadata, strictly below `q4_0`), and **VRAM + RAM max `0.4920`** (below `q8_0`, `0%` SSD).
- **RAM miss-fetch microbenchmark (`#132`):** **`0.391 ms` (p50) / `0.473 ms` (p99)** on RTX 5060 Ti over chipset-routed PCIe 4.0 x4 (ASUS TUF GAMING B760M-PLUS WIFI, `7.0 GB/s` contiguous H2D).
- **Phase 0 next:** prove end-to-end `tok/s` and NVFP4 parity in `Strata-xeno`.

## Non-goals

- **Weight quantization** — explicitly outside DKV's R&D scope; DKV composes with whatever weight format the host engine uses (e.g., NVFP4 W4A8).
- **Blocking per-token exact full-KV streaming from Host RAM** — not attempted.
- **Recurrent / linear state compression** — on hybrid models DKV touches only the full-attention layers (plus an optional rollback checkpoint hook).
- **A MIP module** — DKV never reads or writes model hidden state and never passes through MIP's token channel.

## Principles

1. **Measure before claiming** — every figure is an RFC target or premise until a record exists.
2. **Never delete or drop tokens** — every token stays visible via its 3-bit resident shadow; hot units refine to 7-bit in-step.
3. **Falsifiable gates, fixed before data** — every phase has a pre-registered pass gate and held-out confirmation.
4. **Offline replay before kernels** — Phase -1A locked `SFA16` before writing CUDA kernels in `Strata-xeno`.
<!-- lang:end -->

<!-- lang:th -->
> สรุปตัวผลิตภัณฑ์: DKV ทำเพื่อใคร และต้องทำได้แค่ไหน ไม่มี `DESIGN.md` เพราะ DKV ไม่มีหน้าจอให้ผู้ใช้
> สถาปัตยกรรมปัจจุบัน: `CONTEXT.md` และ `docs/dynamic-precision-attention.md`; RFC v3.0 เดิม: `docs/master-plan.md`

## ผู้ใช้

**หลัก:** inference engine ที่ให้บริการงาน context ยาวหลาย slot บนการ์ดจอเครื่องบ้านระดับ 16–24 GB ใบเดียว และคนที่รัน engine นั้น **รอง:** MIP (`xenodeve/mip-research`) ซึ่งใช้ engine และต้องการ slot มากขึ้นกับ context ยาวขึ้นต่อการ์ด

## เป้าหมายของผลิตภัณฑ์

แก้ปัญหาความไม่เพียงพอของ VRAM บนเครื่องผู้ใช้งานทั่วไป โดยสงวน VRAM ไว้ให้ **Weight** และ **Hot Expert** — โดยเฉพาะบน **Dense Model** ที่ offload weight แทบใช้งานจริงไม่ได้ — แล้วผ่า **7-bit nested KVarN** ข้ามชั้นระหว่าง VRAM (`3-bit` ฐาน) กับ Host RAM (`+4-bit` ส่วนเติม, ใช้ SSD `0%` ใน Phase 1; เก็บ NVMe ไว้เป็น Phase 2 overflow/paused session)

**เกณฑ์ความคุ้ม (ผู้พัฒนา, 2026-12-05):**
- คุณภาพใกล้ `q8_0` ล้วน: median KL ratio เทียบ `q8_0` ล้วน ≤ 1.5 และต่ำที่สุดเท่าที่ทำได้
- KV VRAM ต่ำกว่า `q4_0` ล้วนทุกแถว (`< 0.28125` ของ `bf16`)
- หน่วยความจำ KV รวม (VRAM + Host RAM) ≤ 0.60 ของ `bf16` (`q8_0` ล้วนคือ `0.531`)
- ความเร็ว decode ใกล้เคียง `q4`/`q8` บน build NVFP4 W4A8

**สถานะ (2026-12-07):**
- **ผ่านเกณฑ์คุณภาพและหน่วยความจำ Phase -1A บนชุด held-out ครบแล้ว (`#121`, `#132`, `#147`, `#137`):** จุดออกแบบ **`SFA16`** ทำ median KL **`1.016×` ของ `q8_0` ล้วน** (`0.126×` ของ `q4_0`, ชนะ 18/18 แถว), ได้ **`100.0%` (`96/96`)** บน RULER free-running ที่ `65–136K`, KV VRAM max **`0.2456`** (รวม metadata, ต่ำกว่า `q4_0`) และ **VRAM + RAM max `0.4920`** (ต่ำกว่า `q8_0`, ไม่ใช้ SSD)
- **Microbenchmark การดึง miss จาก RAM (`#132`):** **`0.391 ms` (p50) / `0.473 ms` (p99)** บน RTX 5060 Ti ช่อง PCIe 4.0 x4 ผ่าน B760 Chipset (ASUS TUF GAMING B760M-PLUS WIFI, เพดาน `7.0 GB/s`)
- **Phase 0 ถัดไป:** พิสูจน์ `tok/s` จริงและ parity บน NVFP4 ใน `Strata-xeno`

## สิ่งที่ไม่ทำ

- **Weight quantization** — อยู่นอกขอบเขต R&D ของ DKV เพื่อให้ประกอบกับ weight format ใดก็ได้ของ engine เจ้าของ (เช่น NVFP4 W4A8)
- **การ stream KV เต็มแบบ blocking ทุก token จาก Host RAM** — ไม่ทำ
- **บีบอัด state แบบ recurrent / linear** — บนโมเดล hybrid ยุ่งเฉพาะชั้น full attention (และ hook checkpoint สำหรับ rollback)
- **module ของ MIP** — ไม่อ่านหรือเขียน hidden state และไม่ผ่าน token channel ของ MIP

## หลักการ

1. **วัดก่อนอ้าง** — ตัวเลขทุกตัวเป็นเป้าหรือสมมติฐานจนกว่าจะมี record จริง
2. **ไม่ลบทิ้งหรือตัด token เป็นศูนย์** — ทุก token ยังมองเห็นผ่าน shadow 3-bit และตัวสำคัญถูกอัปเกรดเป็น 7-bit ทันใน step เดียว
3. **gate ที่ล้มได้ และตั้งไว้ก่อนเห็นข้อมูล** — ทุกเฟสมีเกณฑ์ผ่านที่ลงทะเบียนล่วงหน้าและยืนยันบน held-out
4. **replay แบบ offline ก่อนเขียน kernel** — Phase -1A ล็อกจุดออกแบบ `SFA16` ให้ชัดก่อนเขียน CUDA kernel ใน `Strata-xeno`
<!-- lang:end -->
