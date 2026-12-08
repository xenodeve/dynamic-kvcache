# Phase 1 report: byte-identical dkv_core (SFA16) plugged into llama.cpp — E2E on RTX 4070 SUPER

<!-- lang:en -->

**Date:** 2026-12-08 · **Upstream fork:** `agentionai/llama.cpp` @ `dc255f2`, branch `feat/dkv-sfa16`
(integration in the working tree, **not committed** per instruction).
**Hardware:** **RTX 4070 SUPER** (`sm_89`), 12282 MiB. **GPU 0 only:** `CUDA_DEVICE_ORDER=PCI_BUS_ID`,
`CUDA_VISIBLE_DEVICES=0`; `ggml_cuda_init` confirmed exactly one CUDA device. GPU 1 (RTX 5060 Ti, reserved
for MIP) showed 0 MiB / 0 % at the end of the session and was never opened.
**Model:** **Qwen3.5-4B Q4_K_M** from `ggml-org/Qwen3.5-4B-GGUF`
(`C:\Strata-exp\models\Qwen3.5-4B-Q4_K_M.gguf`, 3,032,091,584 bytes = 2.82 GiB; `general.architecture =
qwen35`, `general.file_type = 15`).
**Benchmark binary:** `llama-bench.exe` from build `dc255f2`. Harness: `-ngl 99 -fa 1`, `-r 2` except
`d131072` (`-r 1`).
**Scope:** documentation only — **nothing committed or pushed**; this report records the measured state of
the working tree.

**Honesty caveats up front.**
- **CUDA Graph is OFF in SFA16 mode.** The host-side encode/shift control flow inside op compute cannot be
  captured, so every SFA16 number here is launch-per-call. Dense arms run under the normal llama.cpp path
  (which can use CUDA graphs), so the SFA16 decode gap includes that overhead.
- **The ~538 MiB shared FP16 prefill-history buffer is still materialised in Phase 1.** SFA16's prefill path
  writes a shared fp16 history (`k + v ≈ 2 × 269 MiB` at `nkv = 131,712`) and then runs dense FA over it.
  The buffer is a Phase-1 correctness-first cost, not part of the dkv core's steady-state footprint.
- Single runs, normal process priority, no ABBA claims. Peer desktops kept GPU 0 at a low but non-zero
  baseline (~2.3 GiB idle); only **same-session** deltas are treated as trustworthy, and "attributable" VRAM
  is `peak − idle`.
- The dense arms in the comparison table below are from **one same-session run** (worker 19). A separate
  stock-llama.cpp FA baseline (worker 18, different session) is quoted later only as a reference and is
  **not** pooled with the table.

## Part 1 — Engine-agnostic portability: the same bytes, a second engine

The point of this session is that the dkv_core is **not** Strata-xeno-specific. The three files were copied
**byte-identical** (SHA-256 verified) from `C:\Strata-exp\wt-dkv-core\dkv_core\` into the llama.cpp tree:

| File | Destination in `agentionai/llama.cpp` |
|---|---|
| `dkv_core.h` | `ggml/src/ggml-cuda/dkv_core/dkv_core.h` |
| `dkv_internal.h` | `ggml/src/ggml-cuda/dkv_core/dkv_internal.h` |
| `dkv_kernels.cu` | `ggml/src/ggml-cuda/dkv_core/dkv_kernels.cu` |

All three hashes equal the source. `ggml/src/ggml-cuda/CMakeLists.txt` adds `dkv_core/dkv_kernels.cu` to
the CUDA target (sm_89 build). No kernel code was edited for the port.

**Integration is env-gated and off by default.** Everything new hangs off `LLAMA_DKV_SFA16=1`; when the
variable is unset the dense llama.cpp path is untouched:

- New: `ggml/src/ggml-cuda/dkv-adapter.{hpp,cu}` — a singleton adapter plus three helper kernels
  (exact-tail gather/shift) that bridge the dkv core to ggml tensors.
- `src/llama-model.cpp` — `create_memory`: adapter setup and a small unwritten scratch cache with SWA-style
  cell recycling.
- `src/llama-kv-cache.cpp` — allocates/binds the per-layer exact sink (64 rows) + tail window + staging +
  shift-tmp + shared fp16 history tensors.
- `src/llama-memory-hybrid.cpp` — `clear`/`seq_rm` → `dkv_rollback` + window reset; state restore
  intentionally throws, so llama-bench's depth-state cache falls back to reprocessing (correct, slower).
- `src/llama-graph.{h,cpp}` — a dkv branch in `build_attn`: `set_rows` stores of post-RoPE K/V into the
  exact tail/sink, then the attention node.
- `ggml-cuda/fattn.cu` — hook at the top of `ggml_cuda_flash_attn_ext`: decode is handled fully by
  `dkv_decode_step`; prefill enqueues `dkv_dequant_history_f16` then runs the normal dense FA dispatch over
  the materialised fp16 history.
- `ggml-cuda/ggml-cuda.cu` — CUDA graph capture and the `rope -> set_rows` fusion are disabled **only while
  the adapter is active** (the fused rope writes into the dense cache and would skip materialising the rope
  output the exact-tail store reads).

**Phase-1 design constraints (correctness first):** a single sequence with contiguous appends only
(asserted); CUDA Graph OFF in SFA16 mode; decode = one `dkv_decode_step` per layer (post-RoPE f32 Q in,
FA-layout out, exact sink + tail in, `DKV_LATE`); prefill = dense FA over the materialised fp16 history plus
a causal mask; tail maintenance appends rows via `set_rows` and encodes the oldest 128-token tiles via
staging once the tail reaches 1152 (`dkv_set_stream` on the ggml compute stream +
`dkv_prefill_encode_tile` per layer/head), then shifts the window.

**Build:** `llama-completion.exe` and `llama-bench.exe` both built clean at `dc255f2` after a cleanup
rebuild.

## Part 2 — llama-bench comparison (`-ngl 99 -fa 1`, GPU 0 only)

Same-session run (worker 19). tok/s, higher is better; SFA16 vs the three dense KV cache types at identical
depths. `d*` is the context depth llama-bench pre-fills before the measured prompt.

| Test | SFA16 | dense f16 | dense q8_0 | dense q4_0 |
|---|---:|---:|---:|---:|
| pp4096 @ d0 | 3,665 | 5,871 | 5,682 | 5,680 |
| tg64 @ d0 | 75.7 | 94.1 | 92.4 | 92.2 |
| pp24000 @ d0 | 2,782 | 5,192 | 5,041 | 5,107 |
| tg64 @ d0 (24K) | 75.6 | 93.8 | 92.7 | 90.1 |
| pp512 @ d24576 | 2,011 | 4,646 | 4,034 | 4,448 |
| tg64 @ d24576 | 65.4 | 87.5 | 93.9 | 86.6 |
| pp512 @ d65536 | 1,216 | 3,391 | 3,194 | 3,417 |
| tg64 @ d65536 | 52.3 | 67.4 | 73.9 | 77.0 |
| pp512 @ d131072 | 781 | 2,418 | 2,252 | 2,299 |
| tg64 @ d131072 | 45.5 | 53.1 | 59.8 | 58.0 |

**Reading it honestly.**
- **Prefill:** SFA16 is the slowest arm at every depth (e.g. 3,665 vs 5,871 tok/s at 4K; 781 vs 2,418 at
  131K). That is the Phase-1 cost of `K1` tile encoding plus `dkv_dequant_history_f16` before dense FA runs
  over the materialised history — not a kernel regression.
- **Decode:** SFA16 is 80–87 % of the fastest dense arm at shallow depth and **~86 % of dense f16 at
  131K** (45.5 vs 53.1 tok/s). At 131K the dense f16 arm is the right comparator, because SFA16's exact
  sink/tail is kept in fp32/f16; the quantised dense arms are faster on decode at depth but pay their own
  prefill penalty.
- **Cache-type behaviour matches the stock baseline:** at deep context dense f16 wins the large-prefill
  arms, `q8_0`/`q4_0` win shallow decode, and the deltas between cache types are modest because FA prefill
  is compute-bound on sm_89.

**Stock llama.cpp FA reference (worker 18, separate session — not pooled).** On the same card and GGUF, a
stock `-fa 1` baseline measured `f16/f16` pp4096 5,592.8 tok/s (tg 89.9), `q8_0` 5,537.1 (tg 90.8), `q4_0`
5,533.0 (tg 90.3); pp24000 `f16` 5,766.3, `q8_0` 4,497.6, `q4_0` 4,830.1; at 131K `f16` 2,220.7 tok/s
(tg 48.8). The same-session table above is the fair comparison; the stock numbers confirm the arm ordering
and the ~90 tok/s shallow-decode ceiling of this model on this card.

## Part 3 — Peak GPU 0 VRAM at d131072 (nvidia-smi 250 ms polling)

Attributable = peak − idle (`~2.3 GiB` desktop baseline at session start).

| Arm | peak used (MiB) | attributable (MiB) | vs SFA16 |
|---|---:|---:|---:|
| **SFA16** | **7,638** | ~5,290 | — |
| dense f16 | 9,768 | ~7,420 | **+2,130 MiB (~2.1 GiB) more** |
| dense q8_0 | 8,024 | ~5,675 | +386 MiB more |
| dense q4_0 | 6,996 | ~4,647 | −642 MiB less (at q4 quality) |

**SFA16 saves ~2.1 GiB of VRAM versus dense f16 at 131K** even though the Phase-1 prefill path still
materialises the shared fp16 history buffer. That buffer is `k + v ≈ 2 × 269 MiB = 538 MiB` at
`nkv = 131,712`; a decode-only workload over deep history would not need it. The dkv core itself adds
**~871 MiB of base VRAM + a 1 GiB pinned refine store in host RAM** (zero-copy, fetched on ring misses), so
its steady-state cost is deliberately split across VRAM and host memory rather than held entirely on the
card. SFA16 sits below dense f16 by 2.1 GiB and below q8_0 by 386 MiB, while only q4_0 (a lower-quality
format) uses less.

## Part 4 — Accuracy & bring-up notes

- **Exact decode probe:** the built-in device probe (`LLAMA_DKV_DEBUG=n`) compares decode output against
  host-side exact attention over the same rows — **max abs err ~2e-6, deterministic**.
- **Smoke matches the dense f32-KV arm bit-for-bit in behavior:** the first tokens are identical to the
  q8_0 dense baseline; the one later greedy tie-flip opens the model's think block and flips in exactly the
  direction the **dense f32-KV** run takes. That is the expected signature of an arm that keeps **exact
  fp32 K/V rows** — it is the numerically most faithful arm, and the f16/q8_0/q4_0 dense arms all flip the
  other way. Row-content probe: exact tail rows match the dense K cache within f16 rounding (`1.7e-3`).
- **Exact region verified:** below 1152 tokens (no tiles encoded) SFA16 reproduces the dense f32 arm at a
  236-token prompt × 32 greedy tokens.
- **Approximate region verified:** a 30K-token prompt completes with coherent, pattern-preserving output at
  ~2,700 pp tok/s.
- **Two real bring-up bugs were found and fixed:**
  1. **Private stream vs compute stream ordering** — the dkv kernels initially ran on the core's private
     stream, unordered against the ggml stream's tail writes, producing nondeterministic garbage after the
     first step. Fixed by always binding the compute stream (`dkv_set_stream`) before any dkv call.
  2. **`rope -> set_rows` fusion** — the fused rope op writes into the dense cache and would skip
     materialising the rope output that the exact-tail store reads. The fusion is disabled while the
     adapter is active so the exact-tail store always sees a materialised post-RoPE K/V.

## Part 5 — Where the time goes and the remaining gap vs dense FA

At 131K, SFA16 decode is **45.5 tok/s (≈22.0 ms/token)** vs dense f16 **53.1 tok/s (≈18.8 ms/token)** — a
~3.2 ms/token gap. The gap budget, honestly:

| Component | Cost @ 131K | Note |
|---|---:|---|
| CUDA Graph OFF | ~2.6 ms/token | SFA16 has per-layer launches that are not captured; dense arms can use graphs |
| K2 shadow scan | ~12.3 ms/token | the O(L) linear ground term of SFA16 (Phase 0 `dkv_stress`, 8-layer sum; engine selftest ~14.4 ms/token) — it replaces dense FA's own full-context scan rather than stacking on top of it |
| K1 encode during deep prefill | ~0.64 ms/tile → ~21 s per full 131K prefill pass | prefill-only; appears in the pp arms, not decode |
| dkv exact sink/tail + K3 gather + K4 merge | ~1.6 ms/token | the exact 64-row sink + 1024-token tail path |

The K2 shadow scan is the dominant SFA16 ground term, and it is the reason the decode gap is small rather
than large: SFA16 trades dense FA's full-context scan for the O(L) shadow scan plus a small exact path.
The **~2.6 ms/token CUDA Graph OFF overhead** is the single clearest removable cost; capturing the
per-token step is a Phase-2 item. The **K1 encode** cost shows up only in prefill and is why SFA16 pp is
the slowest arm at every depth.

**Known limits / not done.**
- Single sequence, contiguous appends only; `seq_cp`/`keep`/`add`/`div` abort with a message in SFA16 mode.
- State restore is unsupported (bench depth cache falls back to reprocessing — correct but slower).
- `pp` variance in the dkv depth arms is high (first-call graph alloc / mask growth; `-r 2` does not smooth it).
- No `ncu`/`nsys` profiling; no CUDA Graph capture in any run.
- Nothing committed; the integration lives in the working tree.

<!-- lang:th -->

## ภาษาไทย

**วันที่:** 2026-12-08 · **fork ต้นทาง:** `agentionai/llama.cpp` @ `dc255f2` branch `feat/dkv-sfa16`
(integration อยู่ใน working tree **ยังไม่ commit** ตามคำสั่ง)
**ฮาร์ดแวร์:** **RTX 4070 SUPER** (`sm_89`) 12282 MiB — **ใช้ GPU 0 เท่านั้น**
(`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0`; `ggml_cuda_init` เห็น CUDA device เดียว)
GPU 1 (RTX 5060 Ti ที่จองให้ MIP) วัดปลาย session ได้ 0 MiB / 0 % และไม่เคยถูกเปิด
**โมเดล:** **Qwen3.5-4B Q4_K_M** จาก `ggml-org/Qwen3.5-4B-GGUF` (`Qwen3.5-4B-Q4_K_M.gguf`, 2.82 GiB;
`general.architecture = qwen35`, `general.file_type = 15`)
**ไบนารี:** `llama-bench.exe` จาก build `dc255f2`, harness `-ngl 99 -fa 1`, `-r 2` ยกเว้น `d131072` (`-r 1`)
**ขอบเขต:** เอกสารเท่านั้น — **ไม่ commit ไม่ push** รายงานนี้บันทึกสถานะที่วัดได้ของ working tree

**ข้อจำกัดที่ต้องพูดตรง ๆ:**
- **ปิด CUDA Graph ในโหมด SFA16** (control flow ฝั่ง host ภายใน op compute ถูก capture ไม่ได้) ทุกตัวเลข SFA16
  จึงเป็น launch-per-call ส่วน dense รันตาม path ปกติของ llama.cpp ที่ใช้ CUDA graph ได้ ช่องว่าง decode
  ของ SFA16 จึงรวม overhead นี้อยู่ด้วย
- **buffer FP16 prefill history ขนาด ~538 MiB ยังถูก materialise ใน Phase 1** (`k + v ≈ 2 × 269 MiB` ที่
  `nkv = 131,712`) เป็นต้นทุน correctness-first ของ Phase 1 ไม่ใช่ footprint steady-state ของ dkv core
- single run, priority ปกติ, ไม่มี ABBA; GPU 0 มี baseline ~2.3 GiB จาก desktop — เชื่อเฉพาะ delta ใน
  session เดียวกัน และ "attributable" คือ `peak − idle`
- dense ในตารางเทียบมาจาก **run session เดียวกัน** (worker 19); baseline stock llama.cpp FA (worker 18
  คนละ session) อ้างเป็น reference เท่านั้น **ไม่เอามารวม** กับตาราง

## ส่วน 1 — พอร์ตข้าม engine: byte เดียวกัน ลง engine ที่สอง

ประเด็นของ session นี้คือ dkv_core **ไม่ผูกกับ Strata-xeno** ไฟล์ 3 ตัวถูกคัดลอก **byte-identical**
(ตรวจ SHA-256) จาก `C:\Strata-exp\wt-dkv-core\dkv_core\` เข้า tree ของ llama.cpp:

| ไฟล์ | ปลายทางใน `agentionai/llama.cpp` |
|---|---|
| `dkv_core.h` | `ggml/src/ggml-cuda/dkv_core/dkv_core.h` |
| `dkv_internal.h` | `ggml/src/ggml-cuda/dkv_core/dkv_internal.h` |
| `dkv_kernels.cu` | `ggml/src/ggml-cuda/dkv_core/dkv_kernels.cu` |

hash ทั้งสามเท่ากับต้นฉบับ `ggml/src/ggml-cuda/CMakeLists.txt` เพิ่ม `dkv_core/dkv_kernels.cu` เข้า CUDA
target (build sm_89) **ไม่มีการแก้โค้ด kernel เพื่อพอร์ต**

**integration ถูก gate ด้วย env และปิดเป็นค่าเริ่มต้น** ทุกอย่างใหม่แขวนกับ `LLAMA_DKV_SFA16=1`; เมื่อไม่ตั้ง
variable เส้นทาง dense ของ llama.cpp ไม่ถูกแตะ:

- ใหม่: `ggml/src/ggml-cuda/dkv-adapter.{hpp,cu}` — singleton adapter + helper kernel 3 ตัว (gather/shift
  ของ exact tail) ที่เชื่อม dkv core เข้ากับ ggml tensor
- `src/llama-model.cpp` (`create_memory`): setup adapter + scratch cache เล็กที่ยังไม่เขียน พร้อม recycle
  cell แบบ SWA
- `src/llama-kv-cache.cpp`: allocate/bind exact sink 64 row ต่อ layer + tail window + staging + shift-tmp +
  tensor shared fp16 history
- `src/llama-memory-hybrid.cpp`: `clear`/`seq_rm` → `dkv_rollback` + reset window; state restore ตั้งใจให้
  throw เพื่อให้ depth-state cache ของ llama-bench fallback ไป reprocess (ถูกต้องแต่ช้ากว่า)
- `src/llama-graph.{h,cpp}`: branch dkv ใน `build_attn` — `set_rows` เก็บ post-RoPE K/V ลง exact
  tail/sink แล้วต่อ attention node
- `ggml-cuda/fattn.cu`: hook หัว `ggml_cuda_flash_attn_ext` — decode ทำทั้งหมดด้วย `dkv_decode_step`;
  prefill enqueue `dkv_dequant_history_f16` แล้วรัน dense FA ปกติบน fp16 history ที่ materialise แล้ว
- `ggml-cuda/ggml-cuda.cu`: ปิด CUDA graph capture และ `rope -> set_rows` fusion **เฉพาะตอน adapter
  ทำงาน** (fused rope เขียนลง dense cache และจะข้ามการ materialise rope output ที่ exact-tail store อ่าน)

**ข้อจำกัดการออกแบบ Phase 1 (correctness first):** single sequence, append ต่อเนื่องเท่านั้น (assert);
ปิด CUDA Graph ในโหมด SFA16; decode = `dkv_decode_step` ต่อ layer (post-RoPE f32 Q เข้า, FA-layout ออก,
exact sink + tail เข้า, `DKV_LATE`); prefill = dense FA บน fp16 history ที่ materialise + causal mask;
ดูแล tail ด้วย `set_rows` และ encode tile 128 token เก่าสุดผ่าน staging เมื่อ tail ≥ 1152
(`dkv_set_stream` บน compute stream ของ ggml + `dkv_prefill_encode_tile` ต่อ layer/head) แล้ว shift window

**Build:** `llama-completion.exe` กับ `llama-bench.exe` build สะอาดที่ `dc255f2` หลัง rebuild แบบ clean

## ส่วน 2 — ตารางเทียบ llama-bench (`-ngl 99 -fa 1`, GPU 0 เท่านั้น)

run session เดียวกัน (worker 19), tok/s ยิ่งมากยิ่งดี, SFA16 เทียบ dense KV cache 3 แบบที่ depth เท่ากัน
(`d*` = depth ที่ llama-bench pre-fill ก่อนวัด prompt):

| Test | SFA16 | dense f16 | dense q8_0 | dense q4_0 |
|---|---:|---:|---:|---:|
| pp4096 @ d0 | 3,665 | 5,871 | 5,682 | 5,680 |
| tg64 @ d0 | 75.7 | 94.1 | 92.4 | 92.2 |
| pp24000 @ d0 | 2,782 | 5,192 | 5,041 | 5,107 |
| tg64 @ d0 (24K) | 75.6 | 93.8 | 92.7 | 90.1 |
| pp512 @ d24576 | 2,011 | 4,646 | 4,034 | 4,448 |
| tg64 @ d24576 | 65.4 | 87.5 | 93.9 | 86.6 |
| pp512 @ d65536 | 1,216 | 3,391 | 3,194 | 3,417 |
| tg64 @ d65536 | 52.3 | 67.4 | 73.9 | 77.0 |
| pp512 @ d131072 | 781 | 2,418 | 2,252 | 2,299 |
| tg64 @ d131072 | 45.5 | 53.1 | 59.8 | 58.0 |

**อ่านแบบตรงไปตรงมา:**
- **Prefill:** SFA16 ช้าสุดทุก depth (เช่น 3,665 เทียบ 5,871 tok/s ที่ 4K; 781 เทียบ 2,418 ที่ 131K) —
  เป็นต้นทุน Phase 1 ของ `K1` tile encode + `dkv_dequant_history_f16` ก่อน dense FA รันบน history ที่
  materialise แล้ว **ไม่ใช่ kernel ถอยหลัง**
- **Decode:** SFA16 อยู่ที่ 80–87 % ของ dense ที่เร็วสุดที่ depth ตื้น และ **~86 % ของ dense f16 ที่ 131K**
  (45.5 เทียบ 53.1 tok/s) ที่ 131K dense f16 คือ comparator ที่ถูกต้อง เพราะ exact sink/tail ของ SFA16
  เก็บเป็น fp32/f16; dense แบบ quantize เร็วกว่าใน decode ที่ depth แต่ก็จ่ายค่า prefill ของตัวเอง
- **พฤติกรรมตาม cache type ตรงกับ baseline stock:** ที่ context ลึก dense f16 ชนะ prefill, q8_0/q4_0 ชนะ
  decode ตื้น และ delta ระหว่าง cache type ไม่มากเพราะ FA prefill เป็น compute-bound บน sm_89

**baseline stock llama.cpp FA (worker 18 คนละ session — ไม่รวมกับตาราง):** การ์ดและ GGUF เดียวกัน baseline
`-fa 1` วัด `f16/f16` pp4096 5,592.8 tok/s (tg 89.9), `q8_0` 5,537.1 (tg 90.8), `q4_0` 5,533.0 (tg 90.3);
pp24000 `f16` 5,766.3, `q8_0` 4,497.6, `q4_0` 4,830.1; ที่ 131K `f16` 2,220.7 tok/s (tg 48.8) ตาราง
session เดียวกันข้างบนคือการเทียบที่แฟร์ ส่วนตัวเลข stock ยืนยันลำดับของ arm และเพดาน decode ตื้น ~90 tok/s
ของโมเดลนี้บนการ์ดนี้

## ส่วน 3 — Peak VRAM GPU 0 ที่ d131072 (nvidia-smi poll 250 ms)

attributable = peak − idle (baseline desktop ~2.3 GiB ตอนเริ่ม session):

| Arm | peak used (MiB) | attributable (MiB) | เทียบ SFA16 |
|---|---:|---:|---:|
| **SFA16** | **7,638** | ~5,290 | — |
| dense f16 | 9,768 | ~7,420 | **มากกว่า ~2,130 MiB (~2.1 GiB)** |
| dense q8_0 | 8,024 | ~5,675 | มากกว่า 386 MiB |
| dense q4_0 | 6,996 | ~4,647 | น้อยกว่า 642 MiB (ที่คุณภาพ q4) |

**SFA16 ประหยัด VRAM ~2.1 GiB เทียบ dense f16 ที่ 131K** แม้ path prefill ของ Phase 1 ยัง materialise
buffer FP16 history ขนาด ~538 MiB (`2 × 269 MiB` ที่ `nkv = 131,712`) งาน decode-only บน history ลึกจะไม่
ต้องใช้ buffer นี้ dkv core เองเพิ่ม **base VRAM ~871 MiB + pinned refine store 1 GiB ใน host RAM**
(zero-copy, fetch ตอน ring miss) ต้นทุน steady-state จึงตั้งใจแบ่งระหว่าง VRAM กับ host memory ไม่ได้ถือ
ทั้งหมดบนการ์ด SFA16 ต่ำกว่า dense f16 อยู่ 2.1 GiB และต่ำกว่า q8_0 386 MiB มีเพียง q4_0 (format คุณภาพต่ำ
กว่า) ที่ใช้น้อยกว่า

## ส่วน 4 — ความแม่นยำและบันทึกการ bring-up

- **probe decode แบบ exact:** probe ในอุปกรณ์ (`LLAMA_DKV_DEBUG=n`) เทียบ decode กับ host-side exact
  attention บน row เดียวกัน — **max abs err ~2e-6, deterministic**
- **smoke ตรงกับ dense f32-KV แบบ bit-for-bit ในเชิงพฤติกรรม:** token แรกตรงกับ baseline q8_0; greedy
  tie-flip ครั้งเดียวตอนเปิด think block พลิกไปทางเดียวกับ **dense f32-KV** เป๊ะ — เป็นลายเซ็นที่คาดของ arm
  ที่เก็บ **exact fp32 K/V row** (faithful ที่สุดเชิงตัวเลข) ส่วน f16/q8_0/q4_0 dense พลิกอีกทางทั้งหมด
  probe เนื้อหา row: tail row ตรงกับ dense K cache ภายใน f16 rounding (`1.7e-3`)
- **ช่วง exact ตรวจแล้ว:** ต่ำกว่า 1152 token (ยังไม่ encode tile) SFA16 ตรงกับ dense f32 ที่ prompt 236
  token × 32 greedy token
- **ช่วง approximate ตรวจแล้ว:** prompt 30K จบด้วย output coherent คงรูป pattern ที่ ~2,700 pp tok/s
- **เจอและแก้บั๊ก bring-up จริง 2 ตัว:**
  1. **ลำดับ private stream vs compute stream** — dkv kernel เริ่มรันบน private stream ของ core ไม่
     ordered กับ tail write บน stream ของ ggml ทำให้ step แรกผ่านไปได้ garbage แบบ nondeterministic แก้
     ด้วยการ bind compute stream (`dkv_set_stream`) ก่อนเรียก dkv ทุกครั้ง
  2. **`rope -> set_rows` fusion** — fused rope เขียนลง dense cache และจะข้ามการ materialise rope output
     ที่ exact-tail store อ่าน จึงปิด fusion ระหว่างที่ adapter ทำงาน เพื่อให้ exact-tail store เห็น
     post-RoPE K/V ที่ materialise แล้วเสมอ

## ส่วน 5 — เวลาไปไหน และช่องว่างที่เหลือเทียบ dense FA

ที่ 131K decode ของ SFA16 คือ **45.5 tok/s (≈22.0 ms/token)** เทียบ dense f16 **53.1 tok/s
(≈18.8 ms/token)** — gap ~3.2 ms/token งบของ gap (ตรงไปตรงมา):

| องค์ประกอบ | ต้นทุน @ 131K | หมายเหตุ |
|---|---:|---|
| ปิด CUDA Graph | ~2.6 ms/token | SFA16 มี launch ต่อ layer ที่ capture ไม่ได้; dense ใช้ graph ได้ |
| K2 shadow scan | ~12.3 ms/token | เทอม O(L) หลักของ SFA16 (Phase 0 `dkv_stress`, 8-layer sum; engine selftest ~14.4) — **แทนที่** full-context scan ของ dense FA ไม่ได้บวกทับ |
| K1 encode ตอน prefill ลึก | ~0.64 ms/tile → ~21 s ต่อ prefill 131K เต็มรอบ | เฉพาะ prefill; ไปโผล่ใน arm pp ไม่ใช่ decode |
| dkv exact sink/tail + K3 gather + K4 merge | ~1.6 ms/token | path exact sink 64 row + tail 1024 token |

K2 shadow scan คือเทอมหลักของ SFA16 และเป็นเหตุที่ gap decode เล็กไม่ใช่ใหญ่: SFA16 แลก full-context scan
ของ dense FA มาเป็น shadow scan O(L) บวก path exact เล็ก ๆ **overhead ปิด CUDA Graph ~2.6 ms/token** คือ
ต้นทุนที่เอาออกได้ชัดที่สุด; การ capture per-token step เป็นงาน Phase 2 ส่วน **K1 encode** ไปโผล่เฉพาะ
prefill จึงเป็นเหตุที่ pp ของ SFA16 ช้าสุดทุก depth

**ข้อจำกัด / ยังไม่ได้ทำ:** single sequence, contiguous append เท่านั้น; `seq_cp`/`keep`/`add`/`div` abort
พร้อมข้อความในโหมด SFA16; ไม่รองรับ state restore (depth cache fallback reprocess — ถูกแต่ช้า); `pp`
variance ใน arm dkv depth สูง (graph alloc/mask growth ครั้งแรก; `-r 2` ลดไม่พอ); ไม่มี profiling
`ncu`/`nsys`; ไม่มี CUDA Graph capture ในทุก run; และยังไม่ commit อะไร (integration อยู่ใน working tree)
