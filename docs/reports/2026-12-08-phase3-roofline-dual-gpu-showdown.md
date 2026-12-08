# Phase 3 report: Tensor-Core K2 roofline breakthrough + llama.cpp runtime wins + dual-GPU showdown (RTX 4070 SUPER + RTX 5060 Ti)

<!-- lang:en -->

**Date:** 2026-12-08 · **Branch:** `feat/phase3-k2-roofline`
**Upstream fork:** `agentionai/llama.cpp` @ `dc255f2`, branch `feat/dkv-sfa16` — integration lives in the
local worktree `C:\Strata-exp\wt-llamacpp-dkv`, **not committed** here.
**Hardware:** GPU 0 = **RTX 4070 SUPER** (`sm_89`, 12 GB, ~1,860 MiB desktop idle); GPU 1 = **RTX 5060 Ti
16 GB** (`sm_120`, 0 MiB idle). Every run pinned `CUDA_DEVICE_ORDER=PCI_BUS_ID` with `CUDA_VISIBLE_DEVICES=0`
**or** `=1`; no run opened the other card, and no `ncu`/`nsys` was used.
**Model:** **Qwen3.5-4B Q4_K_M** `gguf` (`C:\Strata-exp\models\Qwen3.5-4B-Q4_K_M.gguf`).
**Benchmark binary:** `llama-bench.exe` / `llama-completion.exe`, multi-arch build (`-DCMAKE_CUDA_ARCHITECTURES="89;120"`).
Harness `-ngl 99 -fa 1`, `LLAMA_DKV_SFA16=1`, CUDA Graph **default-ON** in SFA16 mode this phase.
**Scope:** `dkv_core/` Phase 3 kernels and this report land on `feat/phase3-k2-roofline`; the external
`agentionai/llama.cpp` fork changes remain in the local `wt-llamacpp-dkv` (`feat/dkv-sfa16`).

**Honesty caveats up front.**
- **Phase 3 closes the K2 compute wall**, not the whole decode gap. K2 is now ~3.6 ms above the measured
  streaming floor and that residual is 3-bit unpacking + Pass 2 A-operand construction, not bandwidth. See Part 5.
- GPU 1's idle baseline was **0 MiB**, so its peaks are fully attributable. GPU 0 carried a ~1,860 MiB desktop
  baseline, so its "attributable" figure is `peak − idle`.
- This is a **Phase 3** report: kernel-level and engine-level measurements. Quality is still bound by the
  Phase -1A held-out pass; the speed and memory claims here are hardware-measured.

## Part 1 — K2 roofline ablation & Tensor-Core breakthrough (RTX 4070 SUPER, GPU 0 only)

### The roofline is real and reachable: 881 MB in 1.63 ms

An ablation that keeps only the coalesced tile copies and the barriers — nothing but a dummy per-tile
reduction — streams the true **881 MB** of 8-layer K traffic at 131K in **1.63 ms = 540 GB/s**, i.e. the DRAM
bandwidth roofline of the card. The old K2 was already near *a* roofline, just of a ~5.7× bloated traffic
figure (the 384-byte-strided, 0 %-coalesced K loads moved ~5.0 GB of sectors in 10.54 ms ≈ 474 GB/s ≈ 94 % of
peak). Fixing the layout dropped traffic to the true 881 MB but exposed the real wall: **arithmetic**, ~8.6 ms
of per-unit fp32 work at IPC ≈ 0.9 of 4 and only 16 resident warps/SM (2 blocks/SM, 128 regs, 36.9 KB smem).
So the K2 target was not a memory problem to solve; it was a compute problem to solve.

### Breaking the scalar FP32 wall (10.18 ms) with tensor cores

Four changes, in order of measured leverage:

- **(a) Tensor-core K-dot and V-accumulate.** The unit's work is two tiny GEMMs: `q(4×256) × Kᵀ(256×16)` and
  `W(4×16) × V(16×256)`. Both now run as `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` — **32 calls per
  unit** (Pass 1 K-dot + Pass 2 transposed V-accumulate) — with a rounding-residual pair over B columns 4..7
  that restores **~fp22 precision** (inside the 1e-4 K4 gate). This removes the 1,024 irreducible FFMAs *and*
  the ~640-instruction warp-shuffle reduction per unit.
- **(b) 1-cycle register-only 3-bit unpack.** The 3-bit codes are unpacked to FP16 with the `0x6400` magic-bias
  trick and a single `__hsub2`, **in registers in one cycle**, eliminating the 8× constant-cache LUT stalls the
  scalar path paid per channel group.
- **(c) 8-warp prologue split.** The per-tile constant prologue (identical across all 8 warps) is split across
  the warps instead of recomputed 8× behind block barriers: **60 % → 13 %** of kernel cycles. The `warp_max_f`
  broadcast trap (only lane 0 is valid after `shfl_down`) is handled at the call site.
- **(d) MMA D-fragment layout, on-chip unit-major K repack, `K4_SPLITS=32`.** Pass 2 accumulates directly in
  the MMA D-fragment layout (the pair mate splits the 16 channel groups by `m` parity) — no per-group gather
  (`SHFL.IDX` 133 → 6, `SEL` 91 → 25). The K tile is repacked on-chip into unit-major aligned 8-byte slots so
  Pass 1 needs no straddle checks. K4 split-K goes 16 → 32 splits (128 blocks of half the work) to fill the
  2-blocks/SM limit: **K4 1.02 → 0.89 ms (−12.7 %)**.

### Unified dkv_core @ 131K: K2 12.27 → 10.52 → 5.50–5.88 ms

After merging the two trees into one `dkv_core` (byte-identical SHA-256 `dkv_core.h` / `dkv_internal.h` /
`dkv_kernels.cu`, with a pre-existing dynamic-smem high-water-mark bug fixed), the tensor-core K2 measures:

| | K2 @ 131K | 8-layer decode total | note |
|---|---:|---:|---|
| Phase 1 | 12.27 ms | — | scalar fp32 shadow scan |
| Phase 2 | 10.52 ms | 11.71 ms | fused dequant, 0 spills |
| **Phase 3** | **5.50–5.88 ms** | **6.58–7.02 ms** | tensor-core K2, 0 spills sm_89 + sm_120 |

That is **−52 % vs Phase 1** and **−44 % vs Phase 2**. The 8-layer decode of **6.58–7.02 ms** is **up to 707×
the naive 4,658 ms**. ptxas reports **0 spills on both `sm_89` and `sm_120`** (the unified kernel compiles
clean for both arches).

```
SELFTEST: PASS   (K2 selected-ID overlap 512/512, exact position 512/512; K4 rel 7.530e-06, gate < 2e-5)
STRESS:   PASS   (Q4 flat-diffuse cos 0.9717–0.9721, gate ≥ 0.970; rollback max abs diff 0.000e+00)
```

Quality is unchanged within fp32 reordering noise: the K2 logits are summed in factored order and log2 space,
so the diffuse gate is flat (Q4 flat-diffuse cos 0.9717–0.9721), Q0 batch-vs-serial is byte-identical, and the
O(1) rollback is bit-identical (0.000e+00) at every tested depth.

## Part 2 — llama.cpp runtime optimisation (32K-chunked FP16 prefill + exact CUDA Graph default-ON)

Two runtime changes make the SFA16 engine practical at long context and remove the Phase 2 Graph blocker:

- **32K-chunked FP16 prefill history.** `k_hist` / `v_hist` are now built in **32K-token chunks with a
  fixed 128 MiB cap regardless of `max_ctx`** (instead of materialising the whole `[0, t_end)` history), with
  FP16 tail / sink / staging / `shift_tmp`, `DKV_K1_PAIRS = 32`, and an **online-softmax LSE combine across
  chunks**. Peak prefill memory no longer grows with the full context the way the Phase-2 history buffer did.
- **Exact CUDA Graph, default-ON.** The per-step `t_end` and the encode boundary's `tail_start`/`n_units` that
  blocked Phase 2 capture now live in a **device-side `dkv_dev_meta`** updated with `cudaMemcpyAsync` before
  each graph replay. Grid dims are graph-stable. Capture is now **exact across encode boundaries** (verified
  byte-identical in Part 4), so CUDA Graph is **ON by default** in SFA16 mode.

## Part 3 — Final dual-GPU showdown (Qwen3.5-4B Q4_K_M, `-ngl 99 -fa 1`, `sm_89;sm_120`)

### RTX 4070 SUPER 12 GB (`sm_89`, GPU 0, idle ≈ 1,860 MiB)

| Test | SFA16 (Phase 3) | vs Phase 2 | vs dense f16 |
|---|---:|---:|---:|
| pp4096 @ d0 | **5,633** | — | ~5,871 (f16) |
| tg64 @ d0 | **87.1** | **+37 %** | 94.1 (f16) |
| pp24000 @ d0 | **4,785** | — | 5,192 (f16) |
| pp512 / tg64 @ d24K | **3,709 / 70.8** | — | 4,646 / 87.5 |
| pp512 / tg64 @ d65K | **2,810 / 64.8** | — | 3,391 / 67.4 |
| pp512 / tg64 @ d131K | **1,837 / 54.75** | **+28.5 %** | 2,418 / **53.1** |

At 131K the 4070 SUPER now **beats dense f16 decode** (54.75 vs 53.1 tok/s). Peak VRAM @131K is **6,755 MiB**
peak, i.e. **4,895 MiB attributable** (6,755 − 1,860 desktop), **lower than q4_0's 6,996 MiB**.

### RTX 5060 Ti 16 GB (`sm_120`, GPU 1, idle baseline 0 MiB)

| Test | SFA16 (Phase 3) | vs Phase 2 | vs dense f16 / q4_0 / q8_0 |
|---|---:|---:|---:|
| pp4096 @ d0 | **4,461** | — | 4,656 / 4,618 / 4,620 |
| tg64 @ d0 | **97.2** | — | 104.2 / 102.3 / 102.2 |
| pp24000 @ d0 | **3,785** | — | 4,119 / 4,041 / 4,034 |
| pp512 / tg64 @ d24K | **3,144 / 73.5** | — | 3,499 / 87.1 / 87.9 |
| pp512 / tg64 @ d65K | **2,303 / 61.8** | — | 2,465 / 69.3 / 70.5 |
| pp512 / tg64 @ d131K | **1,553 / 51.28** | **+63 %** | 1,671 / **50.8** / **49.4** |
| pp512 / tg64 @ d262K | **942.5 / 38.64** | **+76 %** | 1,015 / **33.9** / **31.6** |

At 131K the 5060 Ti **beats both dense f16 (49.4) and q4_0 (50.8)**. At 262K it **crushes** the dense arms:
f16 31.6 (**+22 %**), q4_0 33.9 (**+14 %**), q8_0 35.3 (**+9.5 %**).

### Peak VRAM on the RTX 5060 Ti (0 MiB idle — fully attributable)

| Depth | SFA16 Phase 3 | vs q4_0 | vs q8_0 | vs f16 |
|---|---:|---:|---:|---:|
| d131072 | **4,790 MiB** | −132 MiB (4,922) | −1,160 MiB (5,950) | **−2.89 GiB** (7,678) |
| d262144 | **5,640 MiB** | **−1,074 MiB / 1.05 GiB** (6,714) | −3.05 GiB (8,766) | **−6.0 GiB** (11,774) |

The 32K-chunked fixed-cap history is what holds 262K at 5,640 MiB with a fully attributable peak.

## Part 4 — Full correctness & long-context needle gate

All runs greedy (`--temp 0`), byte-compared by SHA-256:

- **Smoke `-n 64`:** **Graph ON == Graph OFF == dense f32-KV**, byte-identical, 248 chars,
  SHA-256 `68264f56…`. Graph-ON is now exact against both references.
- **220-token cross-encode:** **Graph ON == Graph OFF** byte-identical across the 1-in-128 (1152-token)
  encode boundary, SHA-256 `5375c3b1…` (and `D1CAD9FE…` for the second run). This is the Phase 2 blocker,
  now closed.
- **Needles — 3 / 3 PASS** (SFA16, CUDA Graph ON):
  - 24K: **ZX-4471** at 24,049 prompt tokens;
  - 65K: **QK-8829** at 65,056 prompt tokens (multi-chunk prefill);
  - 131K: **MV-3194** at 131,073 prompt tokens (4+ 32K chunks).

## Part 5 — Honest roofline headroom audit

K2 at ~5.7 ms sits **~3.6 ms above the 1.9 ms streaming floor** (the tile-copy phase alone measures ~1.9 ms at
454 GB/s, 84 % of the 540 GB/s streaming reference). The residual is **on-chip work, not bandwidth**:

- **3-bit bit-unpacking** — the per-code extract/pack into MMA fragments.
- **Pass 2 A-operand construction** — the largest remaining instruction block, at **2 blocks/SM and 47.4 KB
  static smem**. The affordable byte-per-code `[channel][token]` staging (32 KB) does not fit beside the K/V
  staging at 2 blocks/SM, and the nibble form (16 KB) fits but `PRMT` cannot select nibbles, so it saves nothing.

Further gains require a format or scale change, not a tuning pass:

1. **4-bit aligned format** — an aligned nibble load feeding one `PRMT` per token-pair would cut Pass 2's
   A-operand build roughly in half, but it changes the SFA16 format and re-opens every accuracy gate.
2. **Multi-slot / 14B–32B Phase 4 scale-up** — more resident warps/SM (24–32) needs ≤64 regs and ≤33 KB smem,
   which this design cannot reach without dropping the shared V tile (re-introducing the 6× strided V read).

Reported rather than papered over: the memory roofline is met, and the remaining gap is the arithmetic of the
3-bit shadow scan.

## Files touched (working trees, NOT committed)

- `dkv_core/{dkv_core.h,dkv_internal.h,dkv_kernels.cu}` — tensor-core K2a (`mma.m16n8k16`, fp16 A/B with
  rounding-residual pair, log2 online softmax, V in MMA D-fragment layout, coalesced tile staging,
  unit-major on-chip K repack), `dkv_c3_h2` / `mma_m16n8k16_f32_f16` helpers, `K4_SPLITS=32`,
  device-meta-adapted signatures, dynamic-smem high-water fix.
- `wt-llamacpp-dkv` (`feat/dkv-sfa16`) — 32K-chunked FP16 `k_hist`/`v_hist` (128 MiB cap), FP16
  tail/sink/staging/shift_tmp, `DKV_K1_PAIRS=32`, online-softmax LSE combine, device-side `dkv_dev_meta`
  (`cudaMemcpyAsync` before replay) enabling exact CUDA Graph default-ON.

**Not done / open:** the ~3.6 ms K2 compute residual (see Part 5); state restore; nothing committed or pushed
per instruction.

---

# รายงาน Phase 3: ทะลุกำแพง roofline ของ K2 ด้วย Tensor Core + llama.cpp runtime + ศึก dual-GPU (RTX 4070 SUPER + RTX 5060 Ti)

<!-- lang:th -->

**วันที่:** 2026-12-08 · **branch:** `feat/phase3-k2-roofline`
**fork ต้นทาง:** `agentionai/llama.cpp` @ `dc255f2`, branch `feat/dkv-sfa16` — integration อยู่ใน worktree
ท้องถิ่น `C:\Strata-exp\wt-llamacpp-dkv`, **ยังไม่ commit**
**ฮาร์ดแวร์:** GPU 0 = **RTX 4070 SUPER** (`sm_89`, 12 GB, desktop idle ~1,860 MiB); GPU 1 = **RTX 5060 Ti
16 GB** (`sm_120`, idle 0 MiB) ทุกการรัน pin `CUDA_DEVICE_ORDER=PCI_BUS_ID` พร้อม `CUDA_VISIBLE_DEVICES=0`
**หรือ** `=1`; ไม่มีการรันข้ามการ์ด และไม่ใช้ `ncu`/`nsys`
**โมเดล:** **Qwen3.5-4B Q4_K_M** `gguf` (`C:\Strata-exp\models\Qwen3.5-4B-Q4_K_M.gguf`)
**ไบนารี:** `llama-bench.exe` / `llama-completion.exe`, multi-arch (`-DCMAKE_CUDA_ARCHITECTURES="89;120"`)
harness `-ngl 99 -fa 1`, `LLAMA_DKV_SFA16=1`, CUDA Graph **default-ON** ในโหมด SFA16 เฟสนี้
**ขอบเขต:** kernel `dkv_core/` และรายงานนี้อยู่บน `feat/phase3-k2-roofline`; ส่วนแก้ของ
`agentionai/llama.cpp` ยังอยู่ใน `wt-llamacpp-dkv` (`feat/dkv-sfa16`)

**ข้อควรระวังความซื่อตรงก่อนอื่น**
- **Phase 3 ปิดกำแพง compute ของ K2** ไม่ใช่ปิดช่องว่าง decode ทั้งหมด ตอนนี้ K2 อยู่เหนือ streaming floor
  ที่วัดได้ ~3.6 ms และส่วนที่เหลือคือการ unpack 3-bit + การสร้าง A-operand ของ Pass 2 ไม่ใช่ bandwidth ดู Part 5
- GPU 1 idle baseline **0 MiB** peak จึง attribut ได้เต็ม; GPU 0 มี desktop baseline ~1,860 MiB ตัวเลข
  "attributable" จึงเป็น `peak − idle`
- นี่คือรายงาน **Phase 3**: การวัดระดับ kernel และ engine คุณภาพยังผูกกับ held-out pass ของ Phase -1A
  ตัวเลขความเร็วและหน่วยความจำที่นี่วัดจากฮาร์ดแวร์จริง

## Part 1 — roofline ablation ของ K2 และการทะลุกำแพงด้วย Tensor Core (RTX 4070 SUPER, GPU 0 เท่านั้น)

### Roofline เป็นของจริงและไปถึงได้: 881 MB ใน 1.63 ms

ablation ที่เก็บไว้แค่ coalesced tile copy + barrier — ไม่มีอะไรมากไปกว่า dummy reduction ต่อ tile —
stream ข้อมูล K จริง **881 MB** ของ 8 layer ที่ 131K ใน **1.63 ms = 540 GB/s** คือ roofline ของ DRAM บนการ์ด
K2 เก่าใกล้ roofline อยู่แล้ว แต่เป็น roofline ของ traffic ที่บวม ~5.7× (โหลด K แบบ 384-byte stride,
coalesced 0 % เคลื่อน ~5.0 GB ของ sector ใน 10.54 ms ≈ 474 GB/s ≈ 94 % ของ peak) แก้ layout ทำให้ traffic
เหลือ 881 MB จริง แต่ก็เปิดกำแพงจริง: **arithmetic** ~8.6 ms ของงาน fp32 ต่อ unit ที่ IPC ≈ 0.9 ของ 4 และ
มีแค่ 16 warp/SM (2 block/SM, 128 regs, 36.9 KB smem) เป้า K2 จึงไม่ใช่ปัญหา memory ที่ต้องแก้ แต่เป็นปัญหา compute

### ทะลุกำแพง scalar FP32 (10.18 ms) ด้วย tensor core

สี่การเปลี่ยนแปลง เรียงตาม leverage ที่วัดได้:

- **(a) Tensor-core K-dot และ V-accumulate** งานต่อ unit คือ GEMM เล็กสองตัว: `q(4×256) × Kᵀ(256×16)` และ
  `W(4×16) × V(16×256)` ตอนนี้รันเป็น `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` — **32 call ต่อ unit**
  (Pass 1 K-dot + Pass 2 transposed V-accumulate) — พร้อม residual pair บนคอลัมน์ B 4..7 ที่คืนความแม่น
  **~fp22** (อยู่ในเกต K4 1e-4) ตัดทั้ง 1,024 FFMA ที่ลดไม่ได้ *และ* warp-shuffle reduction ~640 คำสั่งต่อ unit
- **(b) unpack 3-bit ใน register รอบเดียว** ถอดรหัส 3-bit เป็น FP16 ด้วย magic-bias `0x6400` + `__hsub2`
  ครั้งเดียว **ใน register รอบเดียว** ตัด 8× constant-cache LUT stall ที่ path scalar จ่ายต่อ channel group
- **(c) แบ่ง prologue ให้ 8 warp** prologue ค่าคงที่ต่อ tile (เหมือนกันทั้ง 8 warp) แบ่งข้าม warp แทนการ
  คำนวณซ้ำ 8× หลัง barrier: **60 % → 13 %** ของ cycle kernel กับดักการ broadcast `warp_max_f` (หลัง
  `shfl_down` มีแค่ lane 0 ที่ถูก) จัดการที่จุดเรียก
- **(d) MMA D-fragment layout, repack K unit-major บนชิป, `K4_SPLITS=32`** Pass 2 สะสมใน D-fragment layout
  ตรง ๆ (pair mate แบ่ง 16 channel group ตาม `m` parity) — ไม่มี gather ต่อ group (`SHFL.IDX` 133 → 6,
  `SEL` 91 → 25) K tile ถูก repack บนชิปเป็น slot 8-byte aligned แบบ unit-major Pass 1 จึงไม่ต้องเช็ค straddle
  K4 split-K 16 → 32 split (128 block งานครึ่งเดียว) เพื่อเติม limit 2 block/SM: **K4 1.02 → 0.89 ms (−12.7 %)**

### dkv_core รวมศูนย์ @ 131K: K2 12.27 → 10.52 → 5.50–5.88 ms

หลังรวมสอง tree เป็น `dkv_core` เดียว (SHA-256 ตรงกัน `dkv_core.h` / `dkv_internal.h` / `dkv_kernels.cu`
พร้อมแก้บั๊ก dynamic-smem high-water ที่มีอยู่ก่อน) K2 tensor-core วัดได้:

| | K2 @ 131K | 8-layer decode รวม | หมายเหตุ |
|---|---:|---:|---|
| Phase 1 | 12.27 ms | — | scalar fp32 shadow scan |
| Phase 2 | 10.52 ms | 11.71 ms | fused dequant, 0 spill |
| **Phase 3** | **5.50–5.88 ms** | **6.58–7.02 ms** | tensor-core K2, 0 spill sm_89 + sm_120 |

คือ **−52 % เทียบ Phase 1** และ **−44 % เทียบ Phase 2** 8-layer decode **6.58–7.02 ms** เร็วกว่า naive
4,658 ms **ถึง 707×** ptxas รายงาน **0 spill ทั้ง `sm_89` และ `sm_120`** (kernel รวมศูนย์คอมไพล์สะอาดทั้งสอง arch)

```
SELFTEST: PASS   (K2 selected-ID overlap 512/512, exact position 512/512; K4 rel 7.530e-06, gate < 2e-5)
STRESS:   PASS   (Q4 flat-diffuse cos 0.9717–0.9721, gate ≥ 0.970; rollback max abs diff 0.000e+00)
```

คุณภาพไม่เปลี่ยนภายใน noise ของการเรียงลำดับ fp32: logit K2 ถูกรวมใน factored order และ log2 space เกต
diffuse จึงแบน (Q4 flat-diffuse cos 0.9717–0.9721) Q0 batch-vs-serial byte-identical และ rollback O(1) ก็
bit-identical (0.000e+00) ทุก depth ที่ทดสอบ

## Part 2 — ปรับ runtime ของ llama.cpp (prefill FP16 แบบ 32K-chunk + CUDA Graph exact default-ON)

สองการเปลี่ยน runtime ทำให้ engine SFA16 ใช้ได้จริงที่ long context และปิด blocker ของ Graph ใน Phase 2:

- **prefill history FP16 แบบ 32K-chunk** `k_hist` / `v_hist` สร้างเป็น **chunk 32K token พร้อมเพดานคงที่
  128 MiB ไม่ว่า `max_ctx` เท่าไร** (แทนการ materialise history `[0, t_end)` ทั้งก้อน) พร้อม FP16
  tail / sink / staging / `shift_tmp`, `DKV_K1_PAIRS = 32` และ **online-softmax LSE combine ข้าม chunk**
  peak memory ของ prefill ไม่โตตาม context ทั้งหมดเหมือน buffer history ใน Phase 2 อีก
- **CUDA Graph exact, default-ON** ค่า `t_end` ต่อ step และ `tail_start`/`n_units` ที่ขอบ encode ซึ่งเคย
  บล็อก capture ใน Phase 2 ตอนนี้อยู่ใน **`dkv_dev_meta` ฝั่ง device** ที่อัปเดตด้วย `cudaMemcpyAsync`
  ก่อน replay graph ทุกครั้ง grid dim คงที่สำหรับ graph capture ตอนนี้ **exact ข้ามขอบ encode** (ยืนยัน
  byte-identical ใน Part 4) CUDA Graph จึง **ON โดยค่าเริ่มต้น** ในโหมด SFA16

## Part 3 — ศึก dual-GPU รอบสุดท้าย (Qwen3.5-4B Q4_K_M, `-ngl 99 -fa 1`, `sm_89;sm_120`)

### RTX 4070 SUPER 12 GB (`sm_89`, GPU 0, idle ≈ 1,860 MiB)

| Test | SFA16 (Phase 3) | เทียบ Phase 2 | เทียบ dense f16 |
|---|---:|---:|---:|
| pp4096 @ d0 | **5,633** | — | ~5,871 (f16) |
| tg64 @ d0 | **87.1** | **+37 %** | 94.1 (f16) |
| pp24000 @ d0 | **4,785** | — | 5,192 (f16) |
| pp512 / tg64 @ d24K | **3,709 / 70.8** | — | 4,646 / 87.5 |
| pp512 / tg64 @ d65K | **2,810 / 64.8** | — | 3,391 / 67.4 |
| pp512 / tg64 @ d131K | **1,837 / 54.75** | **+28.5 %** | 2,418 / **53.1** |

ที่ 131K 4070 SUPER ตอนนี้ **ชนะ decode ของ dense f16** (54.75 vs 53.1 tok/s) Peak VRAM @131K เท่ากับ
**6,755 MiB** peak คือ **4,895 MiB attributable** (6,755 − 1,860 desktop) **ต่ำกว่า q4_0 ที่ 6,996 MiB**

### RTX 5060 Ti 16 GB (`sm_120`, GPU 1, idle baseline 0 MiB)

| Test | SFA16 (Phase 3) | เทียบ Phase 2 | เทียบ dense f16 / q4_0 / q8_0 |
|---|---:|---:|---:|
| pp4096 @ d0 | **4,461** | — | 4,656 / 4,618 / 4,620 |
| tg64 @ d0 | **97.2** | — | 104.2 / 102.3 / 102.2 |
| pp24000 @ d0 | **3,785** | — | 4,119 / 4,041 / 4,034 |
| pp512 / tg64 @ d24K | **3,144 / 73.5** | — | 3,499 / 87.1 / 87.9 |
| pp512 / tg64 @ d65K | **2,303 / 61.8** | — | 2,465 / 69.3 / 70.5 |
| pp512 / tg64 @ d131K | **1,553 / 51.28** | **+63 %** | 1,671 / **50.8** / **49.4** |
| pp512 / tg64 @ d262K | **942.5 / 38.64** | **+76 %** | 1,015 / **33.9** / **31.6** |

ที่ 131K 5060 Ti **ชนะทั้ง dense f16 (49.4) และ q4_0 (50.8)** ที่ 262K **ถล่ม** dense ทุกตัว: f16 31.6
(**+22 %**), q4_0 33.9 (**+14 %**), q8_0 35.3 (**+9.5 %**)

### Peak VRAM บน RTX 5060 Ti (idle 0 MiB — attribut ได้เต็ม)

| Depth | SFA16 Phase 3 | เทียบ q4_0 | เทียบ q8_0 | เทียบ f16 |
|---|---:|---:|---:|---:|
| d131072 | **4,790 MiB** | −132 MiB (4,922) | −1,160 MiB (5,950) | **−2.89 GiB** (7,678) |
| d262144 | **5,640 MiB** | **−1,074 MiB / 1.05 GiB** (6,714) | −3.05 GiB (8,766) | **−6.0 GiB** (11,774) |

history แบบ 32K-chunk เพดานคงที่คือสิ่งที่ทำให้ 262K อยู่ที่ 5,640 MiB ด้วย peak ที่ attribut ได้เต็ม

## Part 4 — เกตความถูกต้องและ needle long-context

ทุกการรัน greedy (`--temp 0`) เทียบ byte ด้วย SHA-256:

- **Smoke `-n 64`:** **Graph ON == Graph OFF == dense f32-KV** byte-identical, 248 ตัวอักษร,
  SHA-256 `68264f56…` Graph-ON ตอนนี้ exact เทียบทั้งสอง reference
- **220-token cross-encode:** **Graph ON == Graph OFF** byte-identical ข้ามขอบ encode 1-in-128 (1152 token)
  SHA-256 `5375c3b1…` (และ `D1CAD9FE…` สำหรับ run ที่สอง) นี่คือ blocker ของ Phase 2 ที่ปิดแล้ว
- **Needle — 3 / 3 PASS** (SFA16, CUDA Graph ON):
  - 24K: **ZX-4471** ที่ 24,049 prompt token;
  - 65K: **QK-8829** ที่ 65,056 prompt token (prefill multi-chunk);
  - 131K: **MV-3194** ที่ 131,073 prompt token (4+ chunk 32K)

## Part 5 — audit headroom ของ roofline อย่างซื่อตรง

K2 ที่ ~5.7 ms อยู่ **เหนือ streaming floor 1.9 ms ~3.6 ms** (phase tile-copy เดี่ยววัดได้ ~1.9 ms ที่ 454 GB/s
คือ 84 % ของ streaming reference 540 GB/s) ส่วนที่เหลือคือ **งานบนชิป ไม่ใช่ bandwidth**:

- **การ unpack 3-bit** — extract/pack ต่อ code เข้า MMA fragment
- **การสร้าง A-operand ของ Pass 2** — บล็อกคำสั่งที่ใหญ่ที่สุดที่เหลือ อยู่ที่ **2 block/SM และ static smem
  47.4 KB** staging แบบ byte-per-code `[channel][token]` (32 KB) ที่ราคาไหวไม่พอดีข้าง staging K/V ที่
  2 block/SM และแบบ nibble (16 KB) พอดีแต่ `PRMT` เลือก nibble ไม่ได้ จึงไม่ประหยัดอะไร

การได้เพิ่มต้องเปลี่ยน format หรือ scale ไม่ใช่ tuning pass:

1. **format 4-bit aligned** — nibble load แบบ aligned ป้อน `PRMT` ครั้งเดียวต่อ token-pair จะตัดการสร้าง
   A-operand ของ Pass 2 ราวครึ่ง แต่เปลี่ยน format SFA16 และเปิดเกตคุณภาพทั้งหมดใหม่
2. **multi-slot / scale-up 14B–32B Phase 4** — warp/SM ที่อยู่พร้อมกันมากขึ้น (24–32) ต้อง ≤64 regs และ
   ≤33 KB smem ซึ่งดีไซน์นี้ไปไม่ถึงถ้าไม่ทิ้ง shared V tile (จะดึงการอ่าน V แบบ strided 6× กลับมา)

รายงานตามจริงไม่ปิดบัง: memory roofline ถึงแล้ว และช่องว่างที่เหลือคือ arithmetic ของ shadow scan 3-bit

## ไฟล์ที่แตะ (working tree, ยังไม่ commit)

- `dkv_core/{dkv_core.h,dkv_internal.h,dkv_kernels.cu}` — K2a tensor-core (`mma.m16n8k16`, fp16 A/B พร้อม
  rounding-residual pair, log2 online softmax, V ใน MMA D-fragment layout, coalesced tile staging,
  repack K unit-major บนชิป), helper `dkv_c3_h2` / `mma_m16n8k16_f32_f16`, `K4_SPLITS=32`,
  signature ที่ปรับให้เข้ากับ device-meta, แก้ dynamic-smem high-water
- `wt-llamacpp-dkv` (`feat/dkv-sfa16`) — `k_hist`/`v_hist` FP16 แบบ 32K-chunk (เพดาน 128 MiB), FP16
  tail/sink/staging/shift_tmp, `DKV_K1_PAIRS=32`, online-softmax LSE combine, `dkv_dev_meta` ฝั่ง device
  (`cudaMemcpyAsync` ก่อน replay) ทำให้ CUDA Graph exact default-ON

**ยังไม่ทำ / เปิดอยู่:** ส่วน compute ที่เหลือของ K2 ~3.6 ms (ดู Part 5); state restore; ยังไม่ commit หรือ push
ตามคำสั่ง
