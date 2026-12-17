# Product

<!-- lang:en -->
> Product brief: who DKV is for and what it must achieve. There is no `DESIGN.md` — DKV has no
> user interface. Active architecture: `CONTEXT.md` & `docs/dynamic-precision-attention.md`;
> historical RFC v3.0: `docs/master-plan.md`.

## Users

**Primary:** an inference engine serving long-context, multi-slot workloads on a single consumer GPU (16–24 GB VRAM), and the people running it. **Secondary:** MIP (`xenodeve/mip-research`), which uses the engine and needs more slots and longer context per card — and which has stated requirements of its own (`README.md`).

**Scope: consumer PCs and local AI, by design (developer, 2026-12-17, #231).** DKV is researched specifically for consumer PCs and local AI, not for datacenter serving. Its developers are part of the local AI community and built it around that community's main pain point: resources, VRAM above all, are far more limited than in a datacenter. DKV aims to free VRAM for the weights and other uses, or to give a user who can only afford `q4_0`-sized KV much better KV quality at about the same VRAM. **The design target is a system with a dedicated GPU**: separate VRAM, with system RAM reached over PCIe. That is the largest part of the local AI community; most users do not run unified memory or specialised hardware (RTX Spark, DGX Spark, Apple Mac machines), and those are not the design target. Research that targets consumer PCs is much rarer than datacenter work, because local AI earns less money and so gets less attention; DKV is aimed at that gap (paper framing: [`docs/research/paper-motivation.md`](docs/research/paper-motivation.md)).

## Product Purpose

Address VRAM scarcity on consumer PCs by reserving costly VRAM for model **weights** and **hot experts** — especially on **Dense models**, where weight offloading is impractical — while splitting a **7-bit nested KVarN** KV representation across VRAM (`3-bit` base) and Host RAM (`+4-bit` refinement, `0%` SSD in Phase 1; NVMe reserved for Phase 2 overflow/paused sessions).

**Worth-it bar (developer, 2026-12-05):**
- quality near dense `q8_0`: median KL ratio vs plain dense `q8_0` ≤ 1.5, as low as the design allows;
- KV VRAM strictly below dense `q4_0` (`< 0.28125` of `bf16`);
- total KV memory (VRAM + Host RAM) ≤ 0.60 of `bf16` (dense `q8_0` is `0.531`);
- decode speed near native `q4`/`q8` on the NVFP4 W4A8 engine build.

**Status (2026-12-08):**
- **Phase -1A quality & memory gates PASSED on held-out (`#121`, `#132`, `#147`, `#137`):** confirmed design **`SFA16`** achieved median KL **`1.016×` plain `q8_0`** (`0.126×` plain `q4_0`, `18/18` wins vs `q4_0`), **`100.0%` (`96/96`)** on RULER free-running decode at `65–136K`, KV VRAM max **`0.2456`** (incl. metadata, strictly below `q4_0`), and **VRAM + RAM max `0.4920`** (below `q8_0`, `0%` SSD).
  - Its memory figures are #147's layout. The engine as built (Qwen3.5-4B, `aee8db5b9`) computes above `q4_0`'s VRAM at every length to 128K when every allocation it makes is counted (`docs/ERRATA.md` DKV-34).
  - This is the offline replay. On the engine the design point has not been shown to reproduce it: a diagnostic clean-path run (4B F16 weights, 12 PG-19 books) puts it at 2.18× [1.67, 2.83] plain `q8_0` at 16K and 4.93× [3.87, 6.26] at 64K (per-doc geometric mean on PG-19, not the #114 median per question; `docs/ERRATA.md` DKV-33).
- **Phase 0–3 engine & Roofline kernels BUILT and VERIFIED (PR `#165`, 2026-12-08; ADR 0003 primary engine = `llama.cpp`, `Qwen3.5-4B` Q4_K_M, `-ngl 99 -fa 1`):**
  - `dkv_core` @ 131K: Tensor-Core MMA K2 **`5.50–5.88 ms`**, 8-layer decode **`6.58–7.02 ms`** (up to **`707×`** vs naive `4,658 ms`), `0` spills (`sm_89` + `sm_120`), `O(1)` Epoch-Stamped Rollback **`0.000e+00`**, `SELFTEST/STRESS: PASS`.
  - **RTX 5060 Ti 16GB (0 MiB idle):** `@131K` **`51.28 tok/s`** (beats `f16` `49.4` & `q4_0` `50.8`), Peak VRAM **`4,790 MiB`** (below `q4_0` `4,922`); `@262K` **`38.64 tok/s`** (beats `f16` +22%, `q4_0` +14%, `q8_0` +9.5%), `pp512 = 942.5` (beats `q8_0` & `q4_0`), Peak VRAM **`5,640 MiB`** (**`1.05 GiB` below `q4_0`, `6.0 GiB` below `f16`**). These Phase 3 peaks (both GPUs) are production-path peak VRAM from an uncommitted build (`feat/dkv-sfa16`, `llama-bench`), not allocation figures; how they relate to the engine's allocations is in `docs/ERRATA.md` DKV-34.
  - **RTX 4070 SUPER 12GB:** `@131K` **`54.75 tok/s`** (beats `f16` `53.1`), Peak VRAM **`6,755 MiB`** (`4,895 MiB` attributable, below `q4_0` `6,996`).
  - **Correctness:** smoke & 220-tok cross-encode byte-identical (Graph ON == OFF == dense `f32`-KV); **24K (`ZX-4471`) + 65K (`QK-8829`) + 131K (`MV-3194`) Needles: 3/3 PASS**.
- **Phase 4 next:** multi-slot concurrency (`-np 8..13`), Pure Transformers (14B–32B+), NVMe Tier 2 / 512K–1M+, state restore, and optional `#146` length diagnostics.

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

**ขอบเขต: ทำมาเพื่อ Consumer PC และ Local AI โดยเฉพาะ (นักพัฒนา, 2026-12-17, #231)** DKV วิจัยมาเพื่อเครื่องผู้ใช้งานทั่วไปและ Local AI โดยเฉพาะ ไม่ได้ทำเพื่อการให้บริการใน Data Center ผู้พัฒนาเป็นคนในวงการ Local AI และออกแบบโดยเน้น Pain Point หลักของวงการนี้ คือทรัพยากร โดยเฉพาะ VRAM มีจำกัดกว่า Data Center มาก DKV จึงตั้งใจคืน VRAM ให้ weight และงานอื่น หรือให้คนที่ใช้ KV ได้แค่ขนาด `q4_0` ได้คุณภาพ KV ดีขึ้นมากที่ VRAM ใกล้เดิม **เป้าหมายการออกแบบคือระบบที่ใช้ Dedicated GPU** คือ VRAM แยก และเข้าถึง RAM ของระบบผ่าน PCIe ซึ่งเป็นส่วนที่ใหญ่ที่สุดของวงการ Local AI คนส่วนใหญ่ไม่ได้ใช้ Unified Memory หรือ Hardware เฉพาะทาง (RTX Spark, DGX Spark, เครื่อง Mac ต่าง ๆ) และเครื่องเหล่านั้นไม่ใช่เป้าหมายการออกแบบ งานวิจัยที่เน้น Consumer PC มีน้อยกว่างาน Data Center มาก เพราะ Local AI สร้างรายได้น้อยกว่าจึงได้รับความสนใจน้อยกว่า DKV ตั้งใจเติมช่องว่างนั้น (กรอบสำหรับ paper: [`docs/research/paper-motivation.md`](docs/research/paper-motivation.md))

## เป้าหมายของผลิตภัณฑ์

แก้ปัญหาความไม่เพียงพอของ VRAM บนเครื่องผู้ใช้งานทั่วไป โดยสงวน VRAM ไว้ให้ **Weight** และ **Hot Expert** — โดยเฉพาะบน **Dense Model** ที่ offload weight แทบใช้งานจริงไม่ได้ — แล้วผ่า **7-bit nested KVarN** ข้ามชั้นระหว่าง VRAM (`3-bit` ฐาน) กับ Host RAM (`+4-bit` ส่วนเติม, ใช้ SSD `0%` ใน Phase 1; เก็บ NVMe ไว้เป็น Phase 2 overflow/paused session)

**เกณฑ์ความคุ้ม (ผู้พัฒนา, 2026-12-05):**
- คุณภาพใกล้ `q8_0` ล้วน: median KL ratio เทียบ `q8_0` ล้วน ≤ 1.5 และต่ำที่สุดเท่าที่ทำได้
- KV VRAM ต่ำกว่า `q4_0` ล้วนทุกแถว (`< 0.28125` ของ `bf16`)
- หน่วยความจำ KV รวม (VRAM + Host RAM) ≤ 0.60 ของ `bf16` (`q8_0` ล้วนคือ `0.531`)
- ความเร็ว decode ใกล้เคียง `q4`/`q8` บน build NVFP4 W4A8

**สถานะ (2026-12-08):**
- **ผ่านเกณฑ์คุณภาพและหน่วยความจำ Phase -1A บนชุด held-out ครบแล้ว (`#121`, `#132`, `#147`, `#137`):** จุดออกแบบ **`SFA16`** ทำ median KL **`1.016×` ของ `q8_0` ล้วน** (`0.126×` ของ `q4_0`, ชนะ 18/18 แถว), ได้ **`100.0%` (`96/96`)** บน RULER free-running ที่ `65–136K`, KV VRAM max **`0.2456`** (รวม metadata, ต่ำกว่า `q4_0`) และ **VRAM + RAM max `0.4920`** (ต่ำกว่า `q8_0`, ไม่ใช้ SSD)
  - ค่าหน่วยความจำนี้เป็นของ layout ใน #147 เมื่อนับทุก allocation ที่ engine จอง engine ที่สร้างอยู่ตอนนี้ (Qwen3.5-4B, `aee8db5b9`)คำนวณได้ VRAM สูงกว่า `q4_0` ทุกความยาวจนถึง 128K (`docs/ERRATA.md` DKV-34)
  - ผลนี้มาจาก replay แบบออฟไลน์ บน engine ยังไม่มีหลักฐานว่าจุดออกแบบให้ผลนี้ซ้ำได้: รอบวินิจฉัยบนเส้นทาง clean (4B น้ำหนัก F16, หนังสือ PG-19 12 เล่ม) วัดได้ 2.18× [1.67, 2.83] ของ `q8_0` ล้วนที่ 16K และ 4.93× [3.87, 6.26] ที่ 64K (เป็นค่าเฉลี่ยเรขาคณิตรายเล่มบน PG-19 ไม่ใช่ค่ามัธยฐานรายคำถามตาม #114; `docs/ERRATA.md` DKV-33)
- **สร้างและยืนยัน Engine + Roofline Kernel Phase 0–3 ครบแล้ว (PR `#165`, 2026-12-08; ADR 0003 engine หลัก = `llama.cpp`, `Qwen3.5-4B` Q4_K_M, `-ngl 99 -fa 1`):**
  - `dkv_core` @ 131K: Tensor-Core MMA K2 **`5.50–5.88 ms`**, decode 8 ชั้น **`6.58–7.02 ms`** (เร็วกว่า naive `4,658 ms` สูงสุด **`707×`**), `0` spills (`sm_89` + `sm_120`), `O(1)` Epoch-Stamped Rollback **`0.000e+00`**, `SELFTEST/STRESS: PASS`
  - **RTX 5060 Ti 16GB (0 MiB idle):** `@131K` **`51.28 tok/s`** (แซง `f16` `49.4` และ `q4_0` `50.8`), Peak VRAM **`4,790 MiB`** (ต่ำกว่า `q4_0` `4,922`); `@262K` **`38.64 tok/s`** (แซง `f16` +22%, `q4_0` +14%, `q8_0` +9.5%), `pp512 = 942.5` (แซง `q8_0` และ `q4_0`), Peak VRAM **`5,640 MiB`** (**ต่ำกว่า `q4_0` `1.05 GiB`, ต่ำกว่า `f16` `6.0 GiB`**) peak ของ Phase 3 เหล่านี้ (ทั้งสอง GPU) เป็น peak VRAM บน production path จาก build ที่ไม่ได้ commit (`feat/dkv-sfa16`, `llama-bench`) ไม่ใช่ค่าตาม allocation ความสัมพันธ์กับ allocation ของ engine อยู่ใน `docs/ERRATA.md` DKV-34
  - **RTX 4070 SUPER 12GB:** `@131K` **`54.75 tok/s`** (แซง `f16` `53.1`), Peak VRAM **`6,755 MiB`** (`4,895 MiB` ล้วน ต่ำกว่า `q4_0` `6,996`)
  - **ความถูกต้อง:** smoke และ 220-tok ข้ามขอบเขต encode byte-identical (Graph ON == OFF == dense `f32`-KV); **Needle 24K (`ZX-4471`) + 65K (`QK-8829`) + 131K (`MV-3194`): ผ่าน 3/3**
- **Phase 4 ถัดไป:** multi-slot concurrency (`-np 8..13`), Pure Transformer (14B–32B+), NVMe Tier 2 / 512K–1M+, state restore และ `#146` length diagnostics (ทางเลือก)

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
