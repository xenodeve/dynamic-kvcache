# ADR 0003 — Primary prototype engine moves to llama.cpp; dkv_core stays engine-agnostic

<!-- lang:en -->

- **Status:** Accepted (2026-12-08) — **impl in the working trees, not committed**; Phase 0 and Phase 1 E2E are measured and reported (`docs/reports/2026-12-08-phase0-dkv-core-strata-4070s.md`, `docs/reports/2026-12-08-phase1-llamacpp-sfa16-4070s.md`)
- **Area:** Engine
- **Supersedes:** ADR 0001's **primary** engine/build choice (its Decision 1 and Decision 2). ADR 0001's P1-P3 evidence gates still apply to Strata-xeno, now the **secondary verification target**
- **Related:** ADR 0001, ADR 0002; `docs/reports/2026-12-08-phase0-dkv-core-strata-4070s.md`; `docs/reports/2026-12-08-phase1-llamacpp-sfa16-4070s.md`

## Context

ADR 0001 chose Strata-xeno as the engine and Qwen3.5-4B NVFP4 W4A8 as the primary build, because every layer of the
engine was under our control. That choice left one cost visible: the dense baselines it compares against are not the
ones the rest of the field uses.

- In Strata-xeno `7a6400b01`, `src/prefill/dense_prefill.cpp:413-455` enables `gemm_attn` (Tensor-Core cuBLAS FP16
  GEMM prefill) only for `--kv fp16` (and, now, `--kv sfa16`); `--kv int8` and `--kv q4_0` fall back to the
  non-Tensor-Core `qsa_decode_attn_batch` decode-kernel loop. A prefill lead against int8/q4_0 is therefore real
  against that build, but it is **not** an apples-to-apples Tensor-Core comparison.
- llama.cpp serves these same cache types on the stock FA path: `f16`, `q8_0` and `q4_0` all use Tensor-Core FA
  prefill and CUDA Graph decode, with no custom-engine fallback in the way.
- The dkv_core now exists as engine-free kernels. Phase 1 copied `dkv_core.h`, `dkv_internal.h` and `dkv_kernels.cu`
  **byte-identical** (SHA-256 verified) from `dkv_core/` into `agentionai/llama.cpp` `dc255f2`, built clean, and ran
  E2E on Qwen3.5-4B Q4_K_M (`ggml-org/Qwen3.5-4B-GGUF`) with `-ngl 99 -fa 1` on one RTX 4070 SUPER (`sm_89`,
  GPU 0 only). No kernel code was edited for the port.
- Phase 0 already measured the same dkv_core on Strata-xeno (`7a6400b01`, Qwen3.5-4B NVFP4): the 8-layer decode step
  is 331× faster than the naive reference (14.07 ms/tok at 131K) and O(1) rollback is exact (max abs diff 0.000e+00).

## Decision

1. **Primary prototype & benchmark engine: llama.cpp.** The fork is `agentionai/llama.cpp` @ `dc255f2` (branch
   `feat/dkv-sfa16`), on **Qwen3.5-4B Q4_K_M** from `ggml-org/Qwen3.5-4B-GGUF`, harness `-ngl 99 -fa 1`, GPU 0 only.
2. **`dkv_core/` stays 100% engine-agnostic.** One set of kernel files is the source of truth on both engines, kept
   byte-identical; an engine integration is adapter code, never a kernel fork.
3. **Strata-xeno is the secondary verification target.** It keeps its own build (`7a6400b01`, Qwen3.5-4B NVFP4 W4A8)
   and ADR 0001's P1-P3 gates. It verifies that the same core holds on a second engine; it does not set the primary
   numbers.
4. **Primary results carry this build label.** A DKV result that decides something is measured on the llama.cpp
   `dc255f2` · Q4_K_M · `-fa 1` build, or carries its own label.

## Alternatives considered

- **Keep Strata-xeno as primary.** Rejected: its int8/q4_0 prefill does not take the Tensor-Core GEMM path
  (`dense_prefill.cpp:413-455`), so dense comparisons are not the industry-standard FA baselines, and the engine is
  bespoke where reproducibility matters.
- **llama.cpp as verification only, Strata primary.** Rejected: the primary results are exactly the ones that should
  sit on community-standard baselines and public build artifacts.
- **vLLM.** Still not chosen for the same reason as ADR 0001: Linux-first while development is on Windows, and it
  does not let the dkv_core plug into a controlled attention path as directly.

## Consequences

- **Positive:** SFA16 is now measured against standard FA baselines (`f16`/`q8_0`/`q4_0`; Tensor-Core prefill, CUDA
  Graph decode), the byte-identical port proves the core is engine-free, and the fork/build/GGUF are public and
  reproducible. Phase 1: SFA16 decode is ~86% of dense f16 at 131K (45.5 vs 53.1 tok/s) and saves ~2.1 GiB VRAM
  versus dense f16.
- **Negative / limits:** Phase 1 runs launch-per-call with **CUDA Graph OFF** in SFA16 mode, one sequence with
  contiguous appends only, no state restore, and SFA16 prefill is the slowest arm (`K1` tile encode +
  `dkv_dequant_history_f16`). The primary weights are Q4_K_M, not NVFP4, so these are not the W4A8 target. The
  integration lives in the working tree, uncommitted.
- **Open when written:** the ~2.6 ms/token CUDA-Graph-OFF overhead and the K2 roofline are the two clearest remaining
  Phase-1 costs.
- **Reopen if:** Strata-xeno gains a fair Tensor-Core prefill path for int8/q4_0 (weakening the baseline argument), or
  llama.cpp cannot reproduce a baseline, or the dkv_core needs engine-specific code.

<!-- lang:end -->

<!-- lang:th -->
# ADR 0003 — ย้าย engine หลักสำหรับ prototype และ benchmark ไปที่ llama.cpp (dkv_core ยัง engine-agnostic)

- **สถานะ:** Accepted (2026-12-08) — **implementation อยู่ใน working tree ยังไม่ commit**; Phase 0 และ Phase 1 E2E
  วัดและรายงานแล้ว (`docs/reports/2026-12-08-phase0-dkv-core-strata-4070s.md`,
  `docs/reports/2026-12-08-phase1-llamacpp-sfa16-4070s.md`)
- **หมวด:** Engine
- **แทนที่:** ตัวเลือก engine/build **หลัก** ของ ADR 0001 (Decision 1 และ Decision 2) ส่วน gate P1-P3 ของ ADR 0001
  ยังใช้กับ Strata-xeno ซึ่งปัจจุบันเป็น **เป้าหมายตรวจสอบรอง**
- **เกี่ยวข้อง:** ADR 0001, ADR 0002; รายงาน Phase 0; รายงาน Phase 1

## บริบท

ADR 0001 เลือก Strata-xeno เป็น engine และ Qwen3.5-4B NVFP4 W4A8 เป็น build หลัก เพราะทุกชั้นของ engine อยู่ในการ
ควบคุมของเรา ตัวเลือกนั้นเหลือต้นทุนที่มองเห็นได้อย่างหนึ่ง: dense baseline ที่เอามาเทียบไม่ใช่ตัวที่คนอื่นในวงการใช้

- ใน Strata-xeno `7a6400b01` ไฟล์ `src/prefill/dense_prefill.cpp:413-455` เปิด `gemm_attn` (Tensor-Core cuBLAS
  FP16 GEMM prefill) เฉพาะ `--kv fp16` (และตอนนี้ `--kv sfa16`); ส่วน `--kv int8` และ `--kv q4_0` ตกไปใช้
  `qsa_decode_attn_batch` ที่ไม่ใช่ Tensor-Core ดังนั้นการนำ prefill เทียบ int8/q4_0 เป็นของจริงกับ build นั้น
  **แต่ไม่ใช่** การเทียบ Tensor-Core ต่อ Tensor-Core แบบเท่าเทียม
- llama.cpp ให้ cache type เดียวกันบนเส้นทาง FA มาตรฐาน: `f16`, `q8_0` และ `q4_0` ใช้ Tensor-Core FA prefill
  และ CUDA Graph decode ทั้งหมด ไม่มี fallback ของ engine เฉพาะทางมาขวาง
- ตอนนี้ dkv_core เป็น kernel ที่ไม่ผูกกับ engine แล้ว Phase 1 คัดลอก `dkv_core.h`, `dkv_internal.h` และ
  `dkv_kernels.cu` **byte-identical** (ตรวจ SHA-256) จาก `dkv_core/` เข้า `agentionai/llama.cpp` `dc255f2`
  build สะอาด และรัน E2E บน Qwen3.5-4B Q4_K_M (`ggml-org/Qwen3.5-4B-GGUF`) ด้วย `-ngl 99 -fa 1` บน RTX 4070
  SUPER ใบเดียว (`sm_89`, ใช้ GPU 0 เท่านั้น) ไม่มีการแก้โค้ด kernel เพื่อพอร์ต
- Phase 0 วัด dkv_core ตัวเดียวกันบน Strata-xeno (`7a6400b01`, Qwen3.5-4B NVFP4) ไปแล้ว: decode step 8 layer เร็ว
  กว่า reference แบบ naive 331× (14.07 ms/tok ที่ 131K) และ O(1) rollback ตรงเป๊ะ (max abs diff 0.000e+00)

## การตัดสินใจ

1. **Engine หลักสำหรับ prototype & benchmark: llama.cpp** fork คือ `agentionai/llama.cpp` @ `dc255f2` (branch
   `feat/dkv-sfa16`) บน **Qwen3.5-4B Q4_K_M** จาก `ggml-org/Qwen3.5-4B-GGUF` harness `-ngl 99 -fa 1` ใช้ GPU 0 เท่านั้น
2. **`dkv_core/` ยัง engine-agnostic 100%** ไฟล์ kernel ชุดเดียวเป็น source of truth บนทั้งสอง engine และคง
   byte-identical; integration ฝั่ง engine เป็นโค้ด adapter ไม่ใช่การ fork kernel
3. **Strata-xeno เป็นเป้าหมายตรวจสอบรอง** เก็บ build ของตัวเอง (`7a6400b01`, Qwen3.5-4B NVFP4 W4A8) และ gate
   P1-P3 ของ ADR 0001 ไว้ ใช้ยืนยันว่า core เดียวกันยังถูกบน engine ที่สอง แต่ไม่ได้เป็นตัวกำหนดตัวเลขหลัก
4. **ผลลัพธ์หลักติด label ของ build นี้** ผล DKV ที่ใช้ตัดสินใจต้องวัดบน build llama.cpp `dc255f2` · Q4_K_M ·
   `-fa 1` หรือติด label ของตัวเอง

## ทางเลือกที่พิจารณา

- **คง Strata-xeno เป็น engine หลัก** ปฏิเสธ: prefill ของ int8/q4_0 ไม่ได้เดินบน Tensor-Core GEMM path
  (`dense_prefill.cpp:413-455`) การเทียบ dense จึงไม่ใช่ FA baseline มาตรฐานของวงการ และ engine เป็นแบบเฉพาะทาง
  ในจุดที่ความสามารถทำซ้ำ (reproducibility) สำคัญ
- **ให้ llama.cpp เป็นแค่ตัวตรวจสอบ แล้ว Strata เป็นหลัก** ปฏิเสธ: ผลลัพธ์หลักคือผลที่ควรอยู่บน baseline มาตรฐาน
  ชุมชนและ artifact build สาธารณะมากที่สุด
- **vLLM** ยังไม่เลือกด้วยเหตุผลเดียวกับ ADR 0001: เป็น Linux-first ขณะที่พัฒนาบน Windows และไม่ได้เปิดให้ dkv_core
  เสียบเข้า attention path ที่ควบคุมได้ตรงเท่า

## ผลที่ตามมา

- **ด้านบวก:** SFA16 ถูกวัดเทียบ FA baseline มาตรฐาน (`f16`/`q8_0`/`q4_0`; Tensor-Core prefill, CUDA Graph decode)
  การพอร์ตแบบ byte-identical พิสูจน์ว่า core ไม่ผูกกับ engine และ fork/build/GGUF เป็นสาธารณะและทำซ้ำได้ Phase 1:
  decode ของ SFA16 อยู่ที่ ~86% ของ dense f16 ที่ 131K (45.5 เทียบ 53.1 tok/s) และประหยัด VRAM ~2.1 GiB เทียบ dense f16
- **ด้านลบ / ข้อจำกัด:** Phase 1 รันแบบ launch-per-call และ **ปิด CUDA Graph** ในโหมด SFA16, single sequence ที่
  append ต่อเนื่องเท่านั้น, ไม่รองรับ state restore และ prefill ของ SFA16 ช้าสุด (`K1` tile encode +
  `dkv_dequant_history_f16`) น้ำหนักหลักเป็น Q4_K_M ไม่ใช่ NVFP4 จึงยังไม่ใช่เป้าหมาย W4A8 และ integration อยู่ใน
  working tree ยังไม่ commit
- **เปิดไว้ตอนเขียน:** overhead ปิด CUDA Graph ~2.6 ms/token และ K2 roofline คือต้นทุน Phase 1 ที่ชัดที่สุดสองก้อน
  ที่ยังเหลือ
- **เปิดใหม่ถ้า:** Strata-xeno ได้ prefill path แบบ Tensor-Core ที่เท่าเทียมสำหรับ int8/q4_0 (ทำให้เหตุผลเรื่อง
  baseline อ่อนลง), llama.cpp ทำซ้ำ baseline ไม่ได้, หรือ dkv_core ต้องมีโค้ดเฉพาะ engine

<!-- lang:end -->
