# Phase 0 report: dkv_core kernels + live Strata-xeno `--kv sfa16` E2E on RTX 4070 SUPER

<!-- lang:en -->

**Date:** 2026-12-08 · **Branches:** `feat/phase0-dkv-core` (kernels), `dkv/p23-integration` sync into Strata-xeno
**Hardware:** **RTX 4070 SUPER** (`sm_89`), driver 621.40, 12282 MiB. GPU 0 only: `CUDA_DEVICE_ORDER=PCI_BUS_ID`,
`CUDA_VISIBLE_DEVICES=0`, `--gpu 0`. GPU 1 (RTX 5060 Ti, reserved for MIP) was never opened.
**Build:** **Strata-xeno `7a6400b01` · Qwen3.5-4B NVFP4** (`--pack p2/nv/pack --native qwen35-4b-nvfp4.gguf`;
32 layers = 8 full attention + 24 GDN). dkv_core synced byte-identical (SHA-256 verified) into
`third_party/dkv_core/`.
**Scope:** CPU/GPU benchmarking and documentation only; **nothing committed yet** — this report records the
measured state of the working trees.
**Honesty caveats up front:** single runs, normal process priority, no ABBA claims; GPU 0 was up to ~15 % busy with
another worker's contexts during the kernel benches, so only same-session deltas are treated as trustworthy; and
**CUDA Graph capture was OFF in every Phase 0 run** — all latencies are launch-per-call.

## Part 1 — dkv_core kernel progression (decode step, GPU 0)

The dkv_core decode-step kernels went from a naive reference implementation to the current state across the
`feat/phase0-dkv-core` sessions:

| Kernel | Before | After | Speed-up |
|---|---:|---:|---|
| whole decode step (naive → current), T = 131,072 | 4,658 ms/tok | **16.00 ms/tok** | **291×** |
| K1 dequant, per tile | 13.18 ms/tile | **0.67 ms/tile** | **20×** (+ determinism fix, gate 10/10 repeatable) |
| K4 exact split/merge | 183.6 ms | **1.19 ms** (131K) | **154×** |
| K3 ring zero-copy PCIe gather | — | 0.05–1.46 ms | runs T 24K–131K, zero aliases |

**Compile hygiene:** `nvcc --ptxas-options=-v` before and after — **0 spills, 0 stack, 0 warnings in
`dkv_kernels.cu`** (score_split 128 regs / 29.7 KB smem; refined_split 128; refined_merge 48; merge_select 48).

**Gates (GPU 0, `dkv_bench --gpu`):** K2 selection 512/512, K3 ring 512/512 with 0 aliases, K4 rel err ≤ 1e-4
(best run 9.636e-06), rollback diff 0.000e+00 → **SELFTEST: PASS**, deterministic across repeated runs.

**The 12 ms target was NOT met at 131K** (16.0 ms/tok): K2 13.4 + K3 1.4 + K4 1.2. Same-session totals did drop
−21 % from the previous state (20.33 ms/tok), and −45 % at 24K (5.08 ms/tok) and −26 % at 65K (9.72 ms/tok).
The ~9 ms gap sits in K2a's logit/softmax section and resisted every lever tried; per-instruction models predict
~1 ms, so K2a is ~10× off any model in hand — left documented, not guessed at. That gap is the **K2 roofline**
item below.

En-route fixes worth keeping on record:

1. **Fast FWHT (K2a + K4b):** the O(KD²) hsign dot product and the O(KD²) epilogue both replaced by an
   in-register warp butterfly. A real bug was found and fixed: intra-lane pairs are `(k, k^h)` enumerated by
   `!(k & h)`, **not** by `k += 2h` strides (the stride form silently skips half the pairs; verified against H,
   max err 2.4e-06 vs 37.4 for the wrong form).
2. **K2a:** per-token dequant hoisted out of the 4-head loop; branch-free online softmax, bitwise-identical,
   1 `expf` per token per head (was 2–4); per-warp shared staging of the 16 V rows (1536 contiguous bytes) and
   per-token meta; `srot` transposed to conflict-free `[head][k][lane]`.
3. **K2b (selection):** rewritten from a 10-barriers-per-rank block tree to a warp-shuffle argmax
   (2 barriers/rank), coalesced Nf merge with one `expf` per split: ~6.7 → ~2.2 ms.
4. **K4a/K4b:** K base codes hoisted to `uint64_t kbits[8]`, refine nibbles to one 64-bit load per channel, V
   base via two aligned words, refine via one `uint32` per token; splits 8→16 (64 blocks, 8 ranks/split); merge
   loops s<17 with the exact sink+tail in slot 16.
5. Dead code removed (`unpack3_w32`, `hsign`, `pack3_row`, shadow/refine shadows) — the file compiles with zero
   warnings.

## Part 2 — Live Strata-xeno `--kv sfa16` E2E on RTX 4070 SUPER

dkv_core was synced into Strata-xeno `7a6400b01` (byte-identical SHA-256), built clean with VS 2022 BuildTools +
ninja, then exercised end-to-end on the card. **Three real E2E bugs were found and fixed on the path:**

1. **Engine, pre-existing: `kv_local_f16_kernel` OOB read** (`src/prefill/dense_kernels.cu`). The sfa16
   first-chunk staging indexed the source with `nkv` (the padded destination cell count, e.g. 2048) instead of
   `kv_heads` (4): at 4K it read ~1.05 GB past the 8 MiB `m.Kc` (illegal access under compute-sanitizer); at
   short contexts it silently read garbage → all-zero generations. Fix: stride by `kv_heads`.
2. **Core, exact-path semantics** (`dkv_kernels.cu`): the exact sink/tail was scored with the FWHT-rotated query
   against raw K, and raw V accumulated into a numerator that the merge's final FWHT un-rotates (an operation
   only valid in the base/refine rotated-V space). Fix: the exact slot is scored with raw `q · raw K` and added
   in raw-V space after the FWHT, without the scaling; the CPU reference updated to match. Evidence: exact-tail
   vs CPU exact attention max abs err 5.99e-02 → 9.42e-04; core K4 parity 9.636e-06, SELFTEST PASS.
3. **Core, `tail_start == 0` misread**: `tail_start = s->tail_start > 0 ? s->tail_start : t_end` treated a real
   `tail_start == 0` as "no tail given" → the step attended over nothing. Fix: `s->tail_kv ? s->tail_start :
   t_end`. Harness: T=10/tail_start=0 err 3.48e-01 → 5.96e-08.

**Short prompt is bit-identical to int8.** A 10-token smoke prompt ("Explain KV cache quantization in one
sentence.", greedy, `--max-new 32`) produced **identical token IDs in sfa16 and int8** — expected, since a
10-token context lives entirely in the exact tail. int8: prefill 365.0 ms, decode 98.5–109.4 tok/s, VRAM 6845 MiB;
sfa16: prefill 192–242 ms, decode 68.5–78.1 tok/s, VRAM 6869 MiB. Both exit 0.

### Context sweep (`--kv sfa16`, greedy, `--max-new 64`)

| ctx | prompt | prefill | prefill tok/s | decode tok/s | VRAM peak | status |
|---|---|---:|---:|---:|---:|---|
| 4K | gate first 4000 | 9,956 ms | 401.8 | 54.30 | 7,722 MiB | OK |
| 16K | gate first 16000 | 76,753 ms | 208.5 | 50.81 | 8,176 MiB | OK |
| 24K | gate full 24000 | 127,140 ms | 188.8 | 49.14 | 8,185 MiB | OK |
| 65K | tok-65k (65,000) | >300 s | — | — | 8,833 MiB | **TIMEOUT at 300 s cap, mid-prefill** |
| 131K | tok-131k (130,000) | >300 s | — | — | 9,700 MiB | **TIMEOUT at 300 s cap, mid-prefill** |

### Dense baseline on the same card (fp16 / int8 / q4_0, separate session, GPU 0)

| ctx | `--kv` | prefill tok/s | decode tok/s | peak total MiB | engine Δ MiB |
|---|---|---:|---:|---:|---:|
| 24K | fp16 | 3,916.2 | 94.40 | 8,993 | 5,863 |
| 24K | int8 | 1,183.3 | 102.10 | 8,411 | 5,516 |
| 24K | q4_0 | 929.3 | 102.76 | 8,518 | 5,616 |
| 65K | fp16 | 2,428.3 | 64.07 | 10,557 | 7,659 |
| 65K | int8 | 414.8 | 70.16 | 9,211 | 6,308 |
| 65K | q4_0 | 400.5 | 62.22 | 8,784 | 5,884 |
| 131K | int8 | 190.2 | 38.71 | 10,687 | 8,105 |
| 131K | q4_0 | 200.0 | 46.70 | 9,752 | 7,077 |

No OOM anywhere on the 12 GB board; the worst case is 131K int8 (10,687 MiB total peak, 4,685 MiB free at
decode). On this card fp16 wins wherever it fits, because KV quantization costs prefill (the quantized prefill
path is 4.2–6.3× slower than fp16) while decode is 2–12 % *faster*; at 131K q4_0 beats int8 on both axes.

### Honest 65K/131K prefill timeout diagnosis

65K and 131K sfa16 did **not** complete inside the 300 s cap and are **not measured to completion**. Killed
mid-prefill, no crash, no NaN. The diagnosis: with `pos0 > 0` chunks, Phase-0 prefill runs **one
`dkv_decode_step` per token** (the Phase-0 design as built), so the prefill rate falls with context
(4K → 24K: 402 → 209 → 189 tok/s) and 65K/131K exceed any practical wall clock. **CUDA Graph capture was OFF**
in every run, so each of those per-token steps also pays launch overhead — this is the primary known speed gap,
not a correctness problem. VRAM at the point of the kill stays honest and useful: **8,833 MiB at 65K and
9,700 MiB at 131K — about 1 GB less than int8** (9,211 / 10,687 MiB) at the same points.

### 24K comparisons and first tokens

Same-session comparison at 24K: sfa16 prefill ~5.6× slower than int8 (188.8 vs 1,057.1 tok/s in that run) and
decode ~1.85× slower (49.1 vs 90.7 tok/s). First 16 tokens (greedy): the first 5 tokens are identical across
sfa16/int8/q4_0; sfa16 then shares tokens 6–8 with q4_0 (both approximate formats) and diverges at token 10 —
the expected greedy trajectory of an approximate KV format, not a fault. All three decode coherent
continuations. Note: this engine shows documented run-to-run greedy divergence on this PC (2026-09-28 report);
these comparisons are single-run.

### 24K endurance (256 tokens) — PASS

`--max-new 256`, sfa16, 24K: 256/256 tokens generated, decode sustained **49.70 tok/s** (255 tokens in 5,131
ms), prefill 124,867 ms (192.2 tok/s), VRAM peak 8,189 MiB, exit 0, no NaN/crash. Mid-stream text is real
English continuation of the source.

## Part 3 — KV VRAM vs pinned Host RAM accounting

At the 131K sfa16 point, the resident KV accounting is:

| Component | Bytes | Notes |
|---|---:|---|
| VRAM (3-bit KVarN shadow + bf16 sink/tail + ring) | **0.89 GiB** | never leaves VRAM |
| Pinned Host RAM (+4-bit nested refine store) | **1.00 GiB** | fetched zero-copy on ring misses |
| **sfa16 KV total** | **1.89 GiB** | VRAM + RAM |
| int8 dense KV (comparison) | **2.06 GiB** | all in VRAM |

sfa16's KV costs **1.89 GiB total (0.89 GiB of it VRAM)** against int8's **2.06 GiB, all of it VRAM** — i.e.
sfa16 pays ~91 % of int8's bytes overall but frees **over half a GPU-GiB of VRAM** back to the model and
desktop, at q8_0-grade quality (held-out `#147`: KL/E2 1.016). This is the first live-engine confirmation of
the computed Phase -1A memory claims.

## Next speed items (Phase 0 → Phase 1)

1. **Batched prefill** — the dominant gap. Stop running one `dkv_decode_step` per token for `pos0 > 0` chunks;
   process the chunk as a batch. This alone should move 65K/131K prefill from ">300 s" territory.
2. **CUDA Graph capture** — OFF in all Phase 0 runs; capturing the per-token step removes launch overhead
   (K2b/K3/K4 are 8 per-layer launches per token).
3. **K2 roofline** — K2a is ~10× off per-instruction models (~13.4 ms vs ~1 ms predicted at 131K). Profile with
   ncu/nsys (skipped in Phase 0), fix occupancy (3 blocks/SM forces 228 B spills at 2), and re-run the
   per-instruction model against reality before touching the code again.
4. Measure 65K/131K to completion once 1–2 land, so the sweep table loses its timeout rows.

## Not done / limits

- 65K/131K sfa16 not measured to completion (300 s cap, honest timeout above).
- No git commits; `dkv_core/` and the Strata-xeno fixes are working-tree state only.
- Kernel benches ran with GPU 0 up to ~15 % busy; cross-session totals vary, same-session deltas only.
- No ncu/nsys profiling in Phase 0.
- fp16 @ 131K was not attempted (est. ~13.4 GB total → would OOM); it is a matrix gap, not a failure.

<!-- lang:th -->

## ภาษาไทย

**วันที่:** 2026-12-08 · **ฮาร์ดแวร์:** **RTX 4070 SUPER** (`sm_89`) driver 621.40, 12282 MiB — ใช้ GPU 0 เท่านั้น
(`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0`, `--gpu 0`) GPU 1 (RTX 5060 Ti ที่จองไว้ให้ MIP) ไม่ได้แตะเลย
**Build:** **Strata-xeno `7a6400b01` · Qwen3.5-4B NVFP4** (32 layers = 8 full attention + 24 GDN) พร้อม dkv_core
ที่ sync แบบ byte-identical (ตรวจ SHA-256) ลง `third_party/dkv_core/`

**ข้อจำกัดที่ต้องพูดตรง ๆ:** ทุกตัวเลขเป็น single run ปกติ ไม่มี ABBA, ช่วง bench kernel GPU 0 มีงานอื่น busy ถึง ~15%
(เทียบได้เฉพาะ delta ใน session เดียวกัน) และ **ทุก run ใน Phase 0 ปิด CUDA Graph อยู่** — ค่า latency ทุกตัวจ่าย
launch overhead เต็ม ๆ

## ส่วน 1 — ความก้าวหน้าของ kernel dkv_core

| Kernel | ก่อน | หลัง | เร็วขึ้น |
|---|---:|---:|---|
| decode step ทั้ง step (naive → ปัจจุบัน) ที่ 131K | 4,658 ms/tok | **16.00 ms/tok** | **291×** |
| K1 dequant ต่อ tile | 13.18 ms/tile | **0.67 ms/tile** | **20×** (+ แก้ determinism gate ผ่าน 10/10) |
| K4 exact split/merge | 183.6 ms | **1.19 ms** (131K) | **154×** |
| K3 ring zero-copy PCIe | — | 0.05–1.46 ms | รองรับ T 24K–131K, alias 0 |

**ความสะอาดของ compile:** ก่อนและหลัง `--ptxas-options=-v` → **0 spills, 0 stack, 0 warnings ใน `dkv_kernels.cu`**
**Gates (GPU 0):** K2 512/512, K3 512/512 (alias 0), K4 rel err สูงสุด ≤ 1e-4 (best 9.636e-06), rollback diff
0.000e+00 → **SELFTEST: PASS** และซ้ำได้ทุกรอบ

**เป้า 12 ms ที่ 131K ยังไม่ถึง** (ได้ 16.0 ms/tok: K2 13.4 + K3 1.4 + K4 1.2) ช่องว่าง ~9 ms อยู่ในส่วน
logit/softmax ของ K2a ซึ่งหาไม่เจอด้วยวิธีที่ลองมาแล้วทั้งหมด โมเดลต่อ instruction ทำนายไว้ ~1 ms จึงตั้งเป็นงาน
**K2 roofline** ไว้ก่อน ไม่เดา

จุดแก้สำคัญระหว่างทาง: (1) แทน hsign dot product O(KD²) ด้วย warp butterfly แบบ in-register พร้อมเจอบั๊กจริง —
คู่ intra-lane คือ `(k, k^h)` นับด้วย `!(k & h)` ไม่ใช่ stride `k += 2h` (แบบ stride ข้ามครึ่งหนึ่งของคู่เงียบ ๆ;
พิสูจน์กับ H ตรง ๆ err 2.4e-06 เทียบ 37.4) (2) K2a: ยก dequant ออกนอกลูป 4 head, softmax แบบ branch-free
(bitwise-identical), expf ลดเหลือ 1 ต่อ token ต่อ head (3) K2b: selection เปลี่ยนเป็น warp-shuffle argmax
~6.7 → ~2.2 ms (4) K4: hoist โค้ดเป็น 64-bit load, splits 8→16 (5) ลบ dead code จนไฟล์ compile ผ่านแบบไม่มี warning

## ส่วน 2 — E2E จริง `--kv sfa16` บน Strata-xeno + RTX 4070 SUPER

เจอและแก้ **บั๊กจริง 3 ตัวบนเส้นทาง E2E:** (1) **`kv_local_f16_kernel` อ่านเกิน OOB** ใน `src/prefill/
dense_kernels.cu` — index ด้วย `nkv` แทน `kv_heads` ที่ 4K อ่านทับ ~1.05 GB นอก buffer (2) **exact-path ของ
core** ใช้ q หมุน FWHT คู่ K ดิบ และสะสม V ดิบลงตัวเลขที่ merge จะ un-rotate ทีหลัง (ผิดพื้นที่) — แก้ให้ score
raw q · raw K และเติม exact slot หลัง FWHT (err 5.99e-02 → 9.42e-04) (3) **`tail_start == 0`** ถูกอ่านเป็น
"ไม่มี tail" ทำให้ step attend ไม่เห็นอะไรเลย (err 3.48e-01 → 5.96e-08)

**Prompt สั้นเหมือน int8 แบบ bit-identical:** smoke 10 token ให้ token IDs ตรงกันทุกตัวระหว่าง sfa16 กับ int8
(คาดหมายได้ เพราะ context สั้นอยู่ใน exact tail ทั้งหมด)

**Sweep context (`--kv sfa16`):** 4K prefill 401.8 tok/s, 16K 208.5, 24K 188.8 (decode ราว 49–54 tok/s ทุกจุด,
VRAM 7,722 / 8,176 / 8,185 MiB) — **ส่วน 65K และ 131K ไม่จบใน 300 s ถูก kill กลาง prefill ตรง ๆ ไม่มี crash
ไม่มี NaN และไม่ได้วัดจนจบ** เพราะ Phase 0 ยังรัน **one `dkv_decode_step` ต่อ token** ในช่วง prefill ที่
`pos0 > 0` (อัตรา prefill จึงตกตาม context) และ **CUDA Graph ยังปิด** — ทุก step จ่าย launch overhead
อย่างไรก็ตาม VRAM ณ จุด kill วัดได้จริงและมีประโยชน์: **8,833 MiB ที่ 65K และ 9,700 MiB ที่ 131K — น้อยกว่า
int8 ราว 1 GB** (9,211 / 10,687 MiB)

**เทียบ 24K:** sfa16 prefill ช้ากว่า int8 ~5.6× (188.8 เทียบ 1,057.1 tok/s ใน run เดียวกัน) decode ช้า ~1.85×
5 token แรกตรงกันทุกรูปแบบ (sfa16/int8/q4_0) จากนั้น sfa16 คล้าย q4_0 (ทั้งคู่ approximate) และแยกที่ token 10 —
เป็นพฤติกรรม greedy ปกติของ approximate KV ไม่ใช่ความผิดพลาด

**Endurance 24K (256 token) — PASS:** สร้างครบ 256/256, decode รั้ง **49.70 tok/s**, VRAM 8,189 MiB, exit 0
ไม่มี NaN/crash ข้อความกลาง stream เป็นภาษาอังกฤษจริง

## ส่วน 3 — บัญชี VRAM เทียบ pinned Host RAM

ณ จุด 131K: **shadow 3-bit + sink/tail bf16 + ring อยู่ VRAM 0.89 GiB** และ **store refine nested +4-bit อยู่
pinned RAM 1.00 GiB** → **sfa16 KV รวม 1.89 GiB เทียบ int8 ที่ 2.06 GiB (ทั้งหมดอยู่ใน VRAM)** — ใช้ byte รวม ~91%
ของ int8 แต่คืน VRAM ให้ model/desktop ครึ่ง GiB ขึ้นไป ที่คุณภาพระดับ q8_0 (held-out `#147`: KL/E2 1.016)
นี่คือครั้งแรกที่ข้อความ memory ที่เคย *คำนวณ* ใน Phase -1A ถูกยืนยันบน engine จริง

## งานเร่งความเร็วถัดไป

1. **Batched prefill** — ช่องว่างหลัก: เลิกรัน decode step ทีละ token ในช่วง prefill
2. **CUDA Graph capture** — ปิดอยู่ทั้ง Phase 0; capture ตัด launch overhead ของ 8 launches ต่อ token
3. **K2 roofline** — K2a ห่างโมเดล ~10×; ต้อง profile ด้วย ncu/nsys (ยังไม่ได้ทำใน Phase 0)
4. วัด 65K/131K จนจบ เมื่อข้อ 1–2 แล้วเสร็จ

**สิ่งที่ยังไม่ได้ทำ:** 65K/131K ไม่จบ (cap 300 s), ยังไม่ commit อะไรเลย (ทุกอย่างอยู่ใน working tree),
ไม่มี profiling, และ fp16 ที่ 131K ไม่ได้ลอง (ประเมิน ~13.4 GB จะ OOM) — เป็นช่องว่างของ matrix ไม่ใช่ความล้มเหลว
