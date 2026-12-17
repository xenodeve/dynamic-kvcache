<!-- lang:en -->
# Dynamic KVCache (DKV) System Context

## Language

> **Canonical glossary = `UBIQUITOUS_LANGUAGE.md`** (root). The terms below are a local
> quick-reference for this document; if they ever disagree, `UBIQUITOUS_LANGUAGE.md` wins.

**Dynamic Precision Attention**:
Every token is attended in one softmax (`softmax(QKᵀ/√d)·V`), but each token's K/V precision varies per query — a 3-bit KVarN shadow in VRAM for every token, nested `+4`-bit refined (7-bit effective) for the query's top units, and `bf16` for sink + recent tail. Neither full nor sparse attention (`docs/dynamic-precision-attention.md`).
_Avoid_: sparse attention or selective attention (as a name for DKV), DPA

**Refine Unit (`SFA16`)**:
16 consecutive tokens of one KV head (`4,096 B` for nested `+4`-bit K+V). Each decode step selects the top 128 units per KV head (`2,048` refined tokens/head); the **Delta-Page Ring Buffer** in VRAM holds `C = 64` page-equivalents (`1,024` units).

---

## Active Architecture (`SFA16`) — 2026-12-08

**Status:** Phase -1A held-out confirmation (`#121`, `#132`, `#147`) and free-running RULER (`#137`, `96/96`) **passed** on `Qwen3.5-4B bf16` (`HF transformers`). **Phase 3 Roofline verified (PR `#165`, 2026-12-08):** Tensor-Core MMA K2 **5.50–5.88 ms**, 32K-chunked FP16 prefill + Exact CUDA Graph **ON by default**, dual-GPU (RTX 4070 SUPER `sm_89` + RTX 5060 Ti `sm_120`) **beats q4_0 on speed & VRAM at 131K/262K** (5060 Ti: 51.28 tok/s @131K, 38.64 @262K, Peak VRAM 4,790–5,640 MiB; 4070 SUPER: 54.75 tok/s @131K), **O(1) Epoch-Stamped Rollback implemented & verified `0.000e+00`**, and 24K/65K/131K needles **3/3 PASS**. Phase 0/1 engine E2E now runs on **`llama.cpp`** (primary) and `Strata-xeno` (secondary); local CUDA zero-copy gather microbenchmark (`#132`) is measured on RTX 5060 Ti (PCIe 4.0 x4 PCH). **Engine (2026-12-08, ADR 0003):** primary prototype & benchmark engine is **`llama.cpp`** (`agentionai/llama.cpp` @ `dc255f2`, `Qwen3.5-4B` Q4_K_M, `-fa 1`); `dkv_core/` stays engine-agnostic and **`Strata-xeno`** (NVFP4 W4A8) is the secondary verification target. Historical RFC v3.0 (pre-`SFA16` sparse/Foveated design) is preserved in `docs/master-plan.md`.

### Scope

An inference-engine feature (initial build target: `Strata-xeno` with `Qwen3.5-4B` NVFP4 W4A8 on one consumer GPU, ADR 0001), in the same layer as KV quantization, the attention kernel, and the PCIe DMA / zero-copy gather path. It does not read or write model hidden state and does not pass through MIP's token channel (on Hybrid models it invokes only the optional **Recurrent-State Checkpoint** hook at rollback/fork points; No-op on Pure Transformers). Weight quantization is explicitly outside DKV's scope. MIP is a beneficiary: more concurrent slots and longer context per card.

**Design target (developer, 2026-12-17, #231):** consumer PCs and local AI with a dedicated GPU (separate VRAM, system RAM over PCIe), the largest part of the local AI community; unified-memory and specialised hardware (RTX Spark, DGX Spark, Apple Mac machines) are not the target. Rationale and paper framing: `PRODUCT.md`, `docs/research/paper-motivation.md`.

### Active Data Flow (`SFA16`)

```
prefill  ─► Chunked Dense Prefill ─► per 128-token tile (post-QK-Norm / post-RoPE):
              Hadamard rotation + dual-scaling variance normalization (KVarN)
              3-bit base codes + fp16 scales  ─► Tier 0 (VRAM) resident shadow (all tokens)
              4-bit nested refinement codes   ─► Tier 1 (Pinned Host RAM) refine store (4.0 bits/val, 0% SSD in Phase 1)
              first 64 sink + recent tail     ─► Tier 0 (VRAM) in bf16 (tail 1,024 in replay; 128–256 in engine)
decode   ─► per step, per Full-Attention layer ℓ:
              1. Score:  Q_t^(ℓ) attends over all T tokens using Tier 0 bf16 sink/tail + 3-bit KVarN shadow
              2. Select: top 128 units per KV head (16 tokens/unit) by attention mass
              3. Refine: units in Tier 0 Delta-Page Ring Buffer (C = 64 = 1,024 units) served from VRAM;
                         ring misses (~486 units/token, 1.99 MB/token) fetched in-step from Tier 1 pinned RAM
                         via zero-copy GPU gather kernel (0.391 ms p50 / 0.473 ms p99 on PCIe 4.0 x4 PCH)
              4. Attend: one dense softmax over all T tokens (bf16 sink/tail + 7-bit refined units + 3-bit rest)
rollback ─► Epoch-Stamped Rollback (O(1)): trim valid token length, invalidate ring entries above T',
              restore Hybrid Recurrent-State Checkpoint S_{T'} (No-op on Pure Transformer)
phase 2  ─► Tier 2 NVMe (overflow / paused sessions / 512K+ / multi-slot): move 4-bit refine store to NVMe
              behind RAM cache via high-QD Direct-I/O (io_uring / Windows IORING); CPU Partial Attention
              available as PCIe fallback for 32B+ Pure Transformers if miss traffic saturates PCIe
```

### Truth Hierarchy (`SFA16`)

```
Tier 0  VRAM (24.56% of bf16)     — bf16 sink+tail, 3-bit KVarN shadow (+ fp16 scales), Delta-Page Ring Buffer (C=64)
Tier 1  Host RAM (24.64% of bf16) — 4-bit nested refinement store (pinned, zero-copy readable by GPU); total 49.20%
Tier 2  NVMe (0% in Phase 1)      — Phase 2 overflow / paused sessions / multi-slot capacity only
```

### Constraints Carried from `mip-research` (`README.md`)

KV rollback to an earlier position is required by MIP (**Epoch-Stamped Rollback**, awaiting Phase 0 implementation); results on DKV need a parity gate or their own build label; gates use a paired sign test with a stop rule; every active constant has a pre-registered source. Tracked in `docs/OPEN-WORK-LEDGER.md`.
<!-- lang:end -->

<!-- lang:th -->
# Dynamic KVCache (DKV) System Context — ภาษาไทย

## ภาษา

> **คลังคำศัพท์หลัก = `UBIQUITOUS_LANGUAGE.md`** (ที่ root) คำด้านล่างเป็นตัวอ้างอิงเร็วสำหรับเอกสารนี้
> ถ้าขัดกันเมื่อไร ให้ยึด `UBIQUITOUS_LANGUAGE.md`

**Dynamic Precision Attention**:
ทุก token ถูก attend ใน softmax เดียว (`softmax(QKᵀ/√d)·V`) แต่ความแม่นของ K/V แต่ละ token เปลี่ยนตาม query ปัจจุบัน — shadow KVarN 3-bit ใน VRAM สำหรับทุก token, nested `+4` bit (รวม 7-bit) สำหรับ unit สำคัญที่ query เลือก และ `bf16` สำหรับ sink กับ tail ไม่ใช่ทั้ง full และ sparse attention (`docs/dynamic-precision-attention.md`)
_ไม่ควรใช้_: sparse attention หรือ selective attention (เมื่อเรียก DKV), DPA

**Refine Unit (`SFA16`)**:
16 token ติดกันของ KV head เดียว (`4,096 B` สำหรับ nested `+4` bit K+V) ทุก step เลือก 128 unit ต่อ KV head (`2,048` token/head) และ **Delta-Page Ring Buffer** ใน VRAM เก็บ `C = 64` page-equivalents (`1,024` unit)

---

## สถาปัตยกรรมที่ใช้งานจริง (`SFA16`) — 2026-12-08

**สถานะ:** การยืนยัน Phase -1A บนชุด held-out (`#121`, `#132`, `#147`) และ free-running RULER (`#137`, `96/96`) **ผ่านหมดแล้ว** บน `Qwen3.5-4B bf16` (`HF transformers`) **Phase 3 Roofline ยืนยันแล้ว (PR `#165`, 2026-12-08):** K2 แบบ Tensor-Core MMA **5.50–5.88 ms**, prefill FP16 แบบ 32K-chunk + CUDA Graph exact **เปิด default-ON**, dual-GPU (RTX 4070 SUPER `sm_89` + RTX 5060 Ti `sm_120`) **ชนะ q4_0 ทั้งความเร็วและ VRAM ที่ 131K/262K** (5060 Ti: 51.28 tok/s @131K, 38.64 @262K, Peak VRAM 4,790–5,640 MiB; 4070 SUPER: 54.75 tok/s @131K), **O(1) Epoch-Stamped Rollback สร้างเสร็จและยืนยันแล้ว `0.000e+00`** และ Needle 24K/65K/131K **ผ่าน 3/3** E2E engine Phase 0/1 รันบน **`llama.cpp`** (primary) และ `Strata-xeno` (secondary) แล้ว; วัด microbenchmark zero-copy gather (`#132`) บน RTX 5060 Ti (PCIe 4.0 x4 ผ่าน Chipset) แล้ว **Engine (2026-12-08, ADR 0003):** engine หลักสำหรับ prototype & benchmark คือ **`llama.cpp`** (`agentionai/llama.cpp` @ `dc255f2`, `Qwen3.5-4B` Q4_K_M, `-fa 1`); `dkv_core/` ยัง engine-agnostic และ **`Strata-xeno`** (NVFP4 W4A8) เป็นเป้าหมายตรวจสอบรอง ส่วน RFC v3.0 เดิม (ยุค sparse/Foveated) เก็บไว้เป็นประวัติใน `docs/master-plan.md`

### ขอบเขต

ฟีเจอร์ระดับ inference engine (เป้าหมายแรก: `Strata-xeno` ด้วย `Qwen3.5-4B` NVFP4 W4A8 บนการ์ดจอเครื่องบ้านใบเดียว, ADR 0001) อยู่ชั้นเดียวกับ KV quantization, attention kernel และเส้นทาง PCIe DMA / zero-copy gather ไม่อ่านหรือเขียน hidden state ของโมเดล และไม่ผ่าน token channel ของ MIP (บนโมเดล Hybrid เรียกใช้เฉพาะ hook **Recurrent-State Checkpoint** ณ จุด rollback/fork; No-op บน Pure Transformer) การ quantize Weight อยู่นอกขอบเขตของ DKV โดย MIP เป็นผู้รับผลประโยชน์ด้าน slot และความยาว context

**เป้าหมายการออกแบบ (นักพัฒนา, 2026-12-17, #231):** Consumer PC และ Local AI ที่ใช้ Dedicated GPU (VRAM แยก, RAM ของระบบผ่าน PCIe) ซึ่งเป็นส่วนที่ใหญ่ที่สุดของวงการ Local AI ส่วนเครื่อง Unified Memory และ Hardware เฉพาะทาง (RTX Spark, DGX Spark, เครื่อง Mac ต่าง ๆ) ไม่ใช่เป้าหมาย เหตุผลและกรอบสำหรับ paper: `PRODUCT.md`, `docs/research/paper-motivation.md`

### การไหลของข้อมูล (`SFA16`)

```
prefill  ─► Chunked Dense Prefill ─► ทุก tile 128 token (หลัง QK-Norm / หลัง RoPE):
              Hadamard rotation + dual-scaling variance normalization (KVarN)
              บิตฐาน 3-bit + fp16 scales      ─► Tier 0 (VRAM) shadow ของทุก token
              บิตส่วนเติม nested 4-bit         ─► Tier 1 (Pinned Host RAM) refine store (4.0 bit/ค่า, SSD 0% ใน Phase 1)
              64 sink แรก + tail ล่าสุด        ─► Tier 0 (VRAM) ใน bf16 (tail 1,024 ใน replay; 128–256 ใน engine)
decode   ─► ทุก step, ทุกชั้น Full Attention ℓ:
              1. Score:  Q_t^(ℓ) ให้คะแนนทั้ง T token จาก bf16 sink/tail + 3-bit KVarN shadow ใน Tier 0
              2. Select: เลือก top 128 unit ต่อ KV head (16 token/unit) ตาม attention mass
              3. Refine: unit ที่อยู่ใน Delta-Page Ring Buffer (C = 64 = 1,024 unit) ใช้จาก VRAM ทันที;
                         miss (~486 unit/token, 1.99 MB/token) ดึงทันใน step เดียวจาก Tier 1 pinned RAM
                         ด้วย zero-copy GPU gather kernel (0.391 ms p50 / 0.473 ms p99 บน PCIe 4.0 x4 PCH)
              4. Attend: dense softmax เดียวบนทั้ง T token (bf16 sink/tail + 7-bit ที่เลือก + 3-bit ที่เหลือ)
rollback ─► Epoch-Stamped Rollback (O(1)): ตัดความยาว token, ล้าง ring entry ที่เกิน T',
              กู้คืน Hybrid Recurrent-State Checkpoint S_{T'} (No-op บน Pure Transformer)
phase 2  ─► Tier 2 NVMe (overflow / paused session / 512K+ / multi-slot): ย้าย refine store 4-bit ลง NVMe
              หลัง RAM cache ด้วย high-QD Direct-I/O (io_uring / Windows IORING); CPU Partial Attention
              เป็นทางเลือกสำรองสำหรับ Pure Transformer 32B+ หาก miss traffic ล้น PCIe
```

### ลำดับชั้นหน่วยความจำ (`SFA16`)

```
Tier 0  VRAM (24.56% ของ bf16)     — bf16 sink+tail, 3-bit KVarN shadow (+ fp16 scales), Delta-Page Ring Buffer (C=64)
Tier 1  Host RAM (24.64% ของ bf16) — 4-bit nested refinement store (pinned, GPU อ่านแบบ zero-copy); รวม 49.20%
Tier 2  NVMe (0% ใน Phase 1)       — Phase 2 overflow / paused session / multi-slot เท่านั้น
```

### ข้อจำกัดที่มาจาก `mip-research` (`README.md`)

MIP ต้องย้อน KV กลับไปตำแหน่งก่อนหน้าได้ (**Epoch-Stamped Rollback**, รอสร้างใน Phase 0) ผลที่รันบน DKV ต้องผ่าน gate parity หรือติด label build ของตัวเอง gate ใช้ sign test แบบจับคู่พร้อมกฎหยุด และค่าคงที่ทุกตัวมีที่มาที่ลงทะเบียนล่วงหน้า ติดตามใน `docs/OPEN-WORK-LEDGER.md`
<!-- lang:end -->
