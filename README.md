# Dynamic KVCache (DKV): Dynamic Precision Attention Engine for Consumer PCs

> **Supported by [ThaiSC, the NSTDA Supercomputer Center](https://thaisc.io/)** (สวทช.) on the **LANTA supercomputer**, POC R&D project **pc701123 (MIPDKV)**, 2026-12-14 to 2027-02-11 ([Acknowledgements](#acknowledgements)).

**A KV cache architecture to solve VRAM scarcity on consumer PCs.** VRAM is scarce and should be reserved for model **weights** (and hot experts) — especially on **Dense models**, where weight offloading is impractical. Instead of forcing long-context KV onto lossy Q4 quantization or keeping a duplicate full-precision copy in RAM/SSD, DKV's confirmed design (**`SFA16`**) splits a **7-bit nested KVarN representation** across VRAM (`3-bit` resident shadow for every token + `bf16` sink/tail + `C=64` ring cache) and pinned Host RAM (`+4-bit` refinement only, `0%` SSD in Phase 1). **Target:** `q8_0`-grade quality at **less VRAM than `q4_0`** and **less total memory (VRAM + RAM) than dense `q8_0`**, with speed near native `q4`/`q8` on consumer PCIe.

How it works ([`docs/dynamic-precision-attention.md`](docs/dynamic-precision-attention.md)): on every decode step, the current query scores all `T` tokens in VRAM using the `bf16` sink/tail + 3-bit KVarN shadow, selects the top 128 16-token units per KV head, fetches only ring-cache misses' nested `+4`-bit refinement from pinned Host RAM via a zero-copy GPU gather kernel (in-step, `0.391 ms` p50 on PCIe 4.0 x4 PCH), and runs one dense softmax over all `T` tokens (`bf16` sink/tail + 7-bit refined selected units + 3-bit shadow for the rest). Nothing is evicted or dropped. Wider RFC v3.0 mechanisms (Axis 2 N-gram index, KV-ECC, Phase 2 NVMe overflow tier, `O(1)` Epoch-Stamped Rollback) remain documented in [`docs/master-plan.md`](docs/master-plan.md) as Phase 0–2 engine mechanics or evidence-gated candidates.

- **Status (2026-12-08):** **Phase 0–3 engine & CUDA kernels are BUILT and VERIFIED on dual GPUs** (RTX 4070 SUPER 12GB + RTX 5060 Ti 16GB) in `llama.cpp` (`-ngl 99 -fa 1`) + standalone `dkv_core/` (PR `#165`, 2026-12-08). Phase -1A offline replay & free-running validation **passed on held-out** (`#121`, `#132`, `#147`, `#137`) with **`SFA16`** confirmed as the design point. Next: **Phase 4 scale-up** (multi-slot `-np 8..13`, Pure Transformers 14B–32B+, NVMe Tier 2 / 512K–1M+, state restore) and optional `#146` 256K+ length diagnostics.
- **Measured so far** ([`docs/benchmarks.md`](docs/benchmarks.md)). Every quality number is on `Qwen/Qwen3.5-4B` in `bf16` under HF `transformers`; none is from the NVFP4 build yet.
  - **Confirmed held-out design point — `SFA16` (#147, 18 LongBench v2 held-out rows, `75–130K`):** 3-bit KVarN shadow in VRAM + nested `+4`-bit refine in pinned Host RAM (`0%` SSD) + Delta-Page Ring Buffer (`C = 64`).
    - The confirmation is weak: #147 re-read the 18 rows #121 had already read, and the run is archive-only (`docs/ERRATA.md` DKV-26). Paper-grade numbers come from the #182 re-measure.
    - On the engine the design point has not been shown to reproduce this: a diagnostic clean-path run (4B F16 weights, 12 PG-19 books) puts it at 2.18× [1.67, 2.83] plain `q8_0` at 16K and 4.93× [3.87, 6.26] at 64K (per-doc geometric mean on PG-19, not the #114 median per question; `docs/ERRATA.md` DKV-33).
  - **Quality (#147 held-out, n = 18):** median KL against `bf16` is **`1.016×` plain `q8_0` (`E2`)**, **`0.126×` plain `q4_0` (`E3`)** (~8× lower KL, `18/18` wins vs `q4_0`), top-1 flip `0.0049` (equal to `q8_0`), and `1.086×` `E2S`. Strictness axes: [`docs/measurement-strictness.md`](docs/measurement-strictness.md).
  - **Free-running task accuracy (#137, 96 RULER items at `65–68K` and `≈ 136K`):** **`SFA16` `100.0%` (`96/96`)** and **`A16` `100.0%` (`96/96`)** — `0` discordant items vs `E1`/`E2`/`E3` (`100.0%`, ceiling no-regression pass; `H1: loss = 0 <= 2`, `H2: net = 0 >= 0`).
  - **Memory (#147, computed from bit widths incl. fp16 scale metadata):** KV VRAM max **`0.2456`** of `bf16` (strictly below `q4_0`'s `0.28125` on every row), and **VRAM + RAM max `0.4920`** (below `q8_0`'s `0.53125`, `0%` SSD — no NVMe needed in Phase 1).
    - This is #147's layout (ring C = 64). The engine does not run it: its ring is twice that, and its exact tail, staging and prefill history add more; counting every allocation it makes (Qwen3.5-4B, engine `aee8db5b9`, computed) it comes to 0.384 / 0.462 of bf16 VRAM at 64K and 0.296 / 0.413 at 128K (default history cap / the cap the #188 rows used), above `q4_0`'s 0.28125 (`docs/ERRATA.md` DKV-34).
  - **RAM miss-fetch latency (local CUDA microbenchmark, #132):** measured on an **RTX 5060 Ti over chipset-routed PCIe 4.0 x4 (ASUS TUF GAMING B760M-PLUS WIFI, B760 PCH / DMI — not direct CPU x16; contiguous H2D `7.0 GB/s`)**, uniform random unit IDs at `T = 131,072`: **`SFA16` zero-copy GPU gather (~486 unit misses, `1.99 MB/token`) takes `0.391 ms` (p50) / `0.473 ms` (p99)** (~3–4% of a 12.2 ms step), enabling in-step RAM fetch without NVMe or late-miss KL loss.
  - **Measured Engine Results (Phase 3 Roofline, 2026-12-08, PR `#165`):**
    - **`dkv_core` @ 131K:** Tensor-Core MMA K2 **`5.50–5.88 ms`**, 8-layer decode **`6.58–7.02 ms`** (up to **707×** vs naive 4,658 ms), **0 spills** (`sm_89` + `sm_120`), **O(1) Epoch-Stamped Rollback `0.000e+00`**, SELFTEST/STRESS **PASS**.
    - **`llama.cpp` (Qwen3.5-4B-Q4_K_M, 32K-chunked FP16 prefill + Exact CUDA Graph ON):**
      - **RTX 5060 Ti 16GB (0 MiB idle):** @131K **`51.28 tok/s`** (beats f16 49.4 & q4_0 50.8), Peak VRAM **`4,790 MiB`** (below q4_0 4,922); @262K **`38.64 tok/s`** (beats f16 +22%, q4_0 +14%, q8_0 +9.5%), pp512 = 942.5 (beats q8_0 & q4_0), Peak VRAM **`5,640 MiB`** (1.05 GiB below q4_0 6,714, 6.0 GiB below f16 11,774).
      - **RTX 4070 SUPER 12GB:** @131K **`54.75 tok/s`** (beats f16 53.1), Peak VRAM **`6,755 MiB`** (4,895 MiB attributable, below q4_0 6,996).
    - **Correctness:** smoke & 220-tok cross-encode **byte-identical** (Graph ON == OFF == dense f32-KV); 24K (ZX-4471) + 65K (QK-8829) + 131K (MV-3194) Needles: **3/3 PASS**.
  - **Not measured yet:** Phase 4 scale-up — multi-slot `-np 8..13`, Pure Transformers (14B–32B+), NVMe Tier 2 / 512K–1M+, state restore; ultra-long 256K+ behavior (`#146`); and the NVFP4 build.
- **Active queue:** **Phase 4 scale-up** — multi-slot `-np 8..13`, Pure Transformers 14B–32B+, NVMe Tier 2 / 512K–1M+, state restore; `#146` (length diagnostics, optional); `#133` (KV-ECC re-scoped, optional).
- **What it is not:** not a MIP module. It is an engine feature (attention kernel, KV memory, PCIe transfer), developed apart from [mip-research](https://github.com/xenodeve/mip-research); MIP benefits from it as a user of the engine.
- **Prior art:** DKV uses **Dynamic Precision Attention** — not invented by DKV; QAQ (2024), SpeCache (2025), ReadKV (2026) and **StrataFlux** (arXiv 2611.08363, 2026-11) share the same pattern. Full ~80-method survey, `#132`/`#147` comparison, and explicit trade-offs/scope boundaries: [`docs/research/2026-12-06-prior-art-dynamic-precision.md`](docs/research/2026-12-06-prior-art-dynamic-precision.md).

## Notes carried from mip-research (2026-12-02)

What MIP needs from DKV before any MIP result runs on it:
1. KV rollback to an earlier position (MIP steps back before a guessed name and forks continuations); design added in RFC v2.7 (**Epoch-Stamped Rollback**), awaiting implementation and Phase 0 parity test.
2. A parity gate against full KV, or a labelled new environment: DKV is lossy by its own statement, so a result on it carries its own build label and is never pooled.
3. Gates by paired sign test (lead >= 2, one-sided p < 0.05) with a stop rule (more right answers lost than fixed), not `right->wrong = 0` alone.
4. A source for every constant (P = 64, the 75/25 split, <= 8 pages per step and layer, >= 85 % reuse, delta-PPL 0.05), fixed before data.

Premises to check before they are repeated: "np 13 = 73 GB" assumes a window per slot, while the mip-research PC layer runs `-kvu` (one KV pool for every slot); "21.5 KB/token measured" had no record; it is corrected to 17.4 KB/token at `q8_0`, computed from `config.json`, and "np 13 = 73 GB" becomes 13 × 4.56 GB = 59.3 GB with a window per slot (`docs/ERRATA.md` DKV-07).

## Acknowledgements

This project is supported by **ThaiSC, the NSTDA Supercomputer Center** (National Science and Technology Development Agency, Thailand), which provides computing resources on the **LANTA supercomputer** under the POC R&D project **pc701123 (MIPDKV)**, "POC-High-Efficiency LLM Inference Architecture with Mid-Stream Token Intervention and Dynamic Tiered KV-Cache" (2026-12-14 to 2027-02-11). Results recorded before 2026-12-14 were run on local GPUs and Google Colab, not on LANTA. The research rules require every result to name its build, machine included (`docs/agents/research.md` §7).

---

## ภาษาไทย

> **ได้รับการสนับสนุนจาก [ThaiSC ศูนย์ทรัพยากรคอมพิวเตอร์เพื่อการคำนวณขั้นสูง สวทช.](https://thaisc.io/)** บน**ซูเปอร์คอมพิวเตอร์ LANTA** โครงการ POC R&D รหัส **pc701123 (MIPDKV)** ระยะเวลา 2026-12-14 ถึง 2027-02-11 ([กิตติกรรมประกาศ](#กิตติกรรมประกาศ))

**สถาปัตยกรรม KV cache เพื่อแก้ปัญหา VRAM ไม่พอบนเครื่องผู้ใช้งานทั่วไป** โดยสงวน VRAM ไว้ให้ **Model Weights** (และ hot experts) — โดยเฉพาะบน **Dense Model** ที่ offload weight ไม่ได้จริง แทนที่จะบังคับบีบ KV เป็น Q4 หรือเก็บสำเนาเต็มซ้ำใน RAM/SSD จุดออกแบบที่ยืนยันแล้วของ DKV (**`SFA16`**) ผ่า **7-bit nested KVarN** ข้ามชั้นระหว่าง VRAM (`3-bit` shadow ทุก token + `bf16` sink/tail + ring cache `C=64`) กับ pinned Host RAM (`+4-bit` ส่วนเติมอย่างเดียว, ใช้ SSD `0%` ใน Phase 1) **เป้าหมาย:** คุณภาพระดับ `q8_0` โดย **กิน VRAM น้อยกว่า `q4_0`** และ **กิน VRAM + RAM รวมน้อยกว่า `q8_0` ล้วน** ด้วยความเร็วใกล้เคียง native `q4`/`q8` บน PCIe เครื่องบ้าน

กลไกการทำงาน ([`docs/dynamic-precision-attention.md`](docs/dynamic-precision-attention.md)): ทุก step ของ decode ตัว query ปัจจุบันให้คะแนนทั้ง `T` token ใน VRAM จาก `bf16` sink/tail + 3-bit KVarN shadow, เลือก top 128 unit (16 token ต่อ KV head), ดึงเฉพาะส่วนเติม `+4` bit ของ unit ที่ miss จาก pinned RAM ด้วย zero-copy GPU gather kernel (ดึงทันใน step เดียว `0.391 ms` p50 บน PCIe 4.0 x4 ผ่าน Chipset) แล้วทำ dense softmax เดียวบนทั้ง `T` token ไม่มี token ไหนถูกลบทิ้ง ส่วนกลไกกว้างกว่าใน RFC v3.0 (Axis 2, KV-ECC, Phase 2 NVMe overflow tier, `O(1)` Epoch-Stamped Rollback) ยังเก็บไว้ใน [`docs/master-plan.md`](docs/master-plan.md) ในฐานะกลไก Phase 0–2 หรือผู้สมัครที่รอหลักฐาน

- **สถานะ (2026-12-08):** **engine และ CUDA kernel ของ Phase 0–3 สร้างเสร็จและยืนยันแล้วบน dual GPU** (RTX 4070 SUPER 12GB + RTX 5060 Ti 16GB) ทั้งใน `llama.cpp` (`-ngl 99 -fa 1`) และ `dkv_core/` แบบ standalone (PR `#165`, 2026-12-08) การทดสอบ Phase -1A ทั้ง teacher-forced และ free-running **ผ่านบนชุด held-out ครบแล้ว** (`#121`, `#132`, `#147`, `#137`) โดยยืนยัน **`SFA16`** เป็นจุดออกแบบ ขั้นต่อไปคือ **Phase 4 scale-up** (multi-slot `-np 8..13`, Pure Transformers 14B–32B+, NVMe Tier 2 / 512K–1M+, state restore) และ `#146` length diagnostics (256K+, optional)
- **ผลที่วัดแล้ว** ([`docs/benchmarks.md`](docs/benchmarks.md)) ตัวเลขคุณภาพทุกตัววัดบน `Qwen/Qwen3.5-4B` แบบ `bf16` ผ่าน HF `transformers` ยังไม่ได้วัดบน build NVFP4
  - **จุดออกแบบที่ยืนยันบน held-out — `SFA16` (#147, 18 แถว LongBench v2 held-out, `75–130K`):** shadow KVarN 3-bit ใน VRAM + บิตส่วนเติม nested `+4` bit ใน pinned Host RAM (`0%` SSD) + Delta-Page Ring Buffer (`C = 64`)
    - การยืนยันนี้ยังอ่อน: #147 อ่าน 18 แถวเดิมที่ #121 อ่านไปแล้วซ้ำอีกรอบ และ run นี้มีอยู่แค่ใน archive (`docs/ERRATA.md` DKV-26) ตัวเลขระดับ paper จะมาจากการวัดใหม่ใน #182
    - บน engine ยังไม่มีหลักฐานว่าจุดออกแบบให้ผลแบบนี้ซ้ำได้: รอบวินิจฉัยบนเส้นทาง clean (4B น้ำหนัก F16, หนังสือ PG-19 12 เล่ม) วัดได้ 2.18× [1.67, 2.83] ของ `q8_0` ล้วนที่ 16K และ 4.93× [3.87, 6.26] ที่ 64K (เป็นค่าเฉลี่ยเรขาคณิตรายเล่มบน PG-19 ไม่ใช่ค่ามัธยฐานรายคำถามตาม #114; `docs/ERRATA.md` DKV-33)
  - **คุณภาพ (#147 held-out, n = 18):** median KL เทียบ `bf16` เป็น **`1.016×` ของ `q8_0` ล้วน (`E2`)**, **`0.126×` ของ `q4_0` ล้วน (`E3`)** (แม่นกว่า ~8 เท่า, ชนะ 18/18 แถว), top-1 flip `0.0049` (เท่า `q8_0` เป๊ะ) และ `1.086×` ของ `E2S`
  - **ความแม่นยำงานแบบ free-running (#137, 96 ข้อ RULER ที่ `65–68K` และ `≈ 136K`):** **`SFA16` `100.0%` (`96/96`)** และ **`A16` `100.0%` (`96/96`)** — 0 ข้อที่ตอบต่างจาก `E1`/`E2`/`E3` (`100.0%`, ผ่านเกณฑ์ไม่แย่ลง; `H1: loss = 0 <= 2`, `H2: net = 0 >= 0`)
  - **หน่วยความจำ (#147 คำนวณจาก bit width รวม fp16 scale metadata):** KV VRAM max **`0.2456`** ของ `bf16` (ต่ำกว่า `q4_0` ที่ `0.28125` ทุกแถว) และ **VRAM + RAM max `0.4920`** (ต่ำกว่า `q8_0` ที่ `0.53125`, ใช้ SSD `0%` — ไม่ต้องพึ่ง NVMe ใน Phase 1)
    - ค่านี้เป็นของ layout ใน #147 (ring C = 64) แต่ engine ไม่ได้รัน layout นี้ ring ของ engine ใหญ่เป็นสองเท่า และยังมี exact tail, staging กับ prefill history เพิ่มเข้ามา เมื่อนับทุก allocation ที่ engine จอง (Qwen3.5-4B, engine `aee8db5b9`, ค่าคำนวณ) จะได้ VRAM 0.384 / 0.462 ของ bf16 ที่ 64K และ 0.296 / 0.413 ที่ 128K (history cap ค่า default / ค่าที่ใช้ในแถวของ #188) ซึ่งสูงกว่า 0.28125 ของ `q4_0` (`docs/ERRATA.md` DKV-34)
  - **ความเร็วการดึง miss จาก RAM (CUDA microbenchmark เครื่องจริง, #132):** วัดบน **RTX 5060 Ti ช่อง PCIe 4.0 x4 ผ่าน B760 Chipset (เมนบอร์ด ASUS TUF GAMING B760M-PLUS WIFI, ไม่ได้ต่อตรงเข้า CPU x16; เพดาน contiguous H2D `7.0 GB/s`)** สุ่ม unit id แบบ uniform random ที่ `T = 131,072`: **`SFA16` zero-copy GPU gather (~486 miss, `1.99 MB/token`) ใช้ `0.391 ms` (p50) / `0.473 ms` (p99)** (ราว 3–4% ของ step 12.2 ms) ดึงทันภายใน step เดียวได้จริง
  - **ผลวัดจาก engine จริง (Phase 3 Roofline, 2026-12-08, PR `#165`):**
    - **`dkv_core` @ 131K:** K2 แบบ Tensor-Core MMA **`5.50–5.88 ms`**, decode 8 ชั้น **`6.58–7.02 ms`** (เร็วกว่า naive 4,658 ms **ถึง 707×**), **0 spill** (`sm_89` + `sm_120`), **O(1) Epoch-Stamped Rollback `0.000e+00`**, SELFTEST/STRESS **PASS**
    - **`llama.cpp` (Qwen3.5-4B-Q4_K_M, prefill FP16 แบบ 32K-chunk + CUDA Graph exact เปิด ON):**
      - **RTX 5060 Ti 16GB (idle 0 MiB):** @131K **`51.28 tok/s`** (ชนะ f16 49.4 และ q4_0 50.8), Peak VRAM **`4,790 MiB`** (ต่ำกว่า q4_0 ที่ 4,922); @262K **`38.64 tok/s`** (ชนะ f16 +22%, q4_0 +14%, q8_0 +9.5%), pp512 = 942.5 (ชนะ q8_0 และ q4_0), Peak VRAM **`5,640 MiB`** (ต่ำกว่า q4_0 6,714 อยู่ 1.05 GiB, ต่ำกว่า f16 11,774 อยู่ 6.0 GiB)
      - **RTX 4070 SUPER 12GB:** @131K **`54.75 tok/s`** (ชนะ f16 ที่ 53.1), Peak VRAM **`6,755 MiB`** (attribut ได้ 4,895 MiB, ต่ำกว่า q4_0 ที่ 6,996)
    - **ความถูกต้อง:** smoke และ 220-token cross-encode **byte-identical** (Graph ON == OFF == dense f32-KV); Needle 24K (ZX-4471) + 65K (QK-8829) + 131K (MV-3194): **ผ่าน 3/3**
  - **ยังไม่ได้วัด:** Phase 4 scale-up — multi-slot `-np 8..13`, โมเดล Pure Transformer (14B–32B+), NVMe Tier 2 / 512K–1M+, state restore; ความยาว 256K+ (`#146`); และ build NVFP4
- **คิวงานปัจจุบัน:** **Phase 4 scale-up** — multi-slot `-np 8..13`, Pure Transformers 14B–32B+, NVMe Tier 2 / 512K–1M+, state restore; `#146` (length diagnostics, optional); `#133` (KV-ECC re-scoped, optional)
- **สิ่งที่ไม่ใช่:** ไม่ใช่ module ของ MIP เป็นฟีเจอร์ของ engine (attention kernel, หน่วยความจำ KV, การโอนข้าม PCIe) พัฒนาแยกจาก mip-research โดย MIP ได้ประโยชน์ในฐานะผู้ใช้ engine
- **งานก่อนหน้า:** DKV ใช้รูปแบบ **Dynamic Precision Attention** (ไม่ได้คิดรูปแบบนี้เป็นคนแรก; QAQ 2024, SpeCache 2025, ReadKV 2026 และ **StrataFlux** arXiv 2611.08363 ใช้รูปแบบเดียวกัน) รายงานสำรวจ ~80 งาน, ผลเทียบ `#132`/`#147` และ Trade-off/ขอบเขต R&D อยู่ใน [`docs/research/2026-12-06-prior-art-dynamic-precision.md`](docs/research/2026-12-06-prior-art-dynamic-precision.md)

## สิ่งที่ MIP ต้องการจาก DKV (จาก mip-research, 2026-12-02)

1. ย้อน KV กลับไปตำแหน่งก่อนหน้าได้ (MIP ถอยกลับก่อนชื่อที่เดาและ fork ต่อ) RFC v2.7 เพิ่มแบบ **Epoch-Stamped Rollback** แล้ว รอสร้างและทดสอบ parity ใน Phase 0
2. gate parity เทียบ KV เต็ม หรือติด label เป็นสภาพแวดล้อมใหม่ เพราะ DKV เป็นแบบ lossy ตามที่ RFC บอกเอง ผลบนมันจึงไม่รวมกับผลอื่น
3. gate ด้วย sign test แบบจับคู่ (นำ >= 2, p ข้างเดียว < 0.05) พร้อมกฎหยุด (เสียคำตอบถูกมากกว่าที่แก้ได้) ไม่ใช่ `right->wrong = 0` อย่างเดียว
4. ที่มาของค่าคงที่ทุกตัว (P = 64, 75/25, <= 8 หน้าต่อ step ต่อชั้น, reuse >= 85%, delta-PPL 0.05) ตั้งก่อนเห็นข้อมูล

ต้องตรวจก่อนอ้าง: "np 13 = 73 GB" สมมติ window ต่อ slot แต่ PC layer ของ mip-research ใช้ `-kvu` (KV pool เดียวทุก slot) และ "21.5 KB/token ที่วัดได้" ไม่มี record จึงแก้เป็น 17.4 KB/token ที่ `q8_0` ซึ่งคำนวณจาก `config.json` และ "np 13 = 73 GB" กลายเป็น 13 × 4.56 GB = 59.3 GB ถ้าคิด window ต่อ slot (`docs/ERRATA.md` DKV-07)

## กิตติกรรมประกาศ

โครงการนี้ได้รับการสนับสนุนจาก **ThaiSC ศูนย์ทรัพยากรคอมพิวเตอร์เพื่อการคำนวณขั้นสูง** (NSTDA Supercomputer Center) สำนักงานพัฒนาวิทยาศาสตร์และเทคโนโลยีแห่งชาติ (สวทช.) ซึ่งสนับสนุนทรัพยากรการคำนวณบน**ซูเปอร์คอมพิวเตอร์ LANTA** ภายใต้โครงการ POC R&D รหัส **pc701123 (MIPDKV)** "POC-High-Efficiency LLM Inference Architecture with Mid-Stream Token Intervention and Dynamic Tiered KV-Cache" (2026-12-14 ถึง 2027-02-11) ผลที่บันทึกก่อนวันที่ 2026-12-14 รันบน GPU ในเครื่องและ Google Colab ไม่ได้รันบน LANTA และกฎการวิจัยกำหนดให้ทุกผลระบุ build รวมถึงเครื่องที่ใช้รัน (`docs/agents/research.md` §7)
