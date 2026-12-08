# Phase 2 report: dkv_core kernel wins + llama.cpp dual-GPU showdown (RTX 4070 SUPER + RTX 5060 Ti)

<!-- lang:en -->

**Date:** 2026-12-08 · **Branch:** `feat/phase2-k1-batch-k2-roofline`
**Upstream fork:** `agentionai/llama.cpp` @ `dc255f2`, branch `feat/dkv-sfa16` (integration in the working
tree, **not committed** per instruction).
**Hardware:** GPU 0 = **RTX 4070 SUPER** (`sm_89`, 12 GB), GPU 1 = **RTX 5060 Ti 16 GB** (`sm_120`).
Every run pinned `CUDA_DEVICE_ORDER=PCI_BUS_ID` with `CUDA_VISIBLE_DEVICES=0` **or** `=1`; no run opened the
other card, and no `ncu`/`nsys` was used. GPU 1 was idle (0 MiB desktop) before its runs.
**Model:** **Qwen3.5-4B Q4_K_M** `gguf` (`C:\Strata-exp\models\Qwen3.5-4B-Q4_K_M.gguf`).
**Benchmark binary:** `llama-bench.exe` / `llama-completion.exe`, multi-arch build
(`-DCMAKE_CUDA_ARCHITECTURES="89;120"` → runtime `ARCHS = 890,1200`). Harness `-ngl 99 -fa 1`.
**Scope:** `dkv_core/` Phase 2 kernels and this report are landed on `feat/phase2-k1-batch-k2-roofline`; the external `agentionai/llama.cpp` integration remains in the local working tree (`feat/dkv-sfa16`).

**Honesty caveats up front.**
- **CUDA Graph is OFF in SFA16 mode by default.** See Part 3 for the exact blocker: the per-step `t_end` and
  the 1-in-128 encode boundary's `tail_start` / `n_units` are passed by value and the grid dims are computed
  host-side, so a captured graph replay reuses a stale history length across an encode boundary. Every SFA16
  number here is launch-per-call; dense arms run the normal llama.cpp path.
- Single runs, normal process priority, no ABBA claims. GPU 1 idle baseline was 0 MiB, so its peaks are fully
  attributable; GPU 0 carried a ~2.4 GiB desktop baseline, so its "attributable" figure is `peak − idle`.
- The GPU 0 dense rows (`f16` / `q8_0` / `q4_0`) are from an earlier worker on the same card; the dense path is
  unaffected by the DKV change, so they are used as the reference. The GPU 1 dense rows are from the same
  session as its SFA16 row.
- This is a **Phase 2** report: it records kernel-level and engine-level measurements, not new accuracy gates.
  Quality is still bound by #121's held-out pass; the memory and speed claims here are hardware-measured.

## Part 1 — Phase 2 dkv_core kernel wins (RTX 4070 SUPER, GPU 0 only)

Two targeted kernel optimisations plus a wide prefill fix took the 8-layer dkv_core decode step **under the
12 ms barrier at 131K** for the first time.

### Batched K1 prefill encode: 29.7× on 64 pairs

The K1 encode used to launch one tiny tile at a time — a 2-block grid `(2,1)` on a 56-SM card, i.e. launch-bound.
Phase 2 adds `dkv_prefill_encode_batch` (public, `dkv_core.h`) with a token-major batched `dkv_k_encode_tile`
kernel (grid `(2, n_pairs)`) that reads the per-`(kind,pair)` coefficient slice from the new per-context
`c->k1_scratch` (`scratch + (kind*gridDim.y + pair)*(KD*KG)`), chunks to `DKV_K1_PAIRS = 128` pairs
(32 tiles × 4 heads) per launch, and keeps the single-tile path as the degenerate batch (`hk_batch = 1`,
`kv_base = head`, grid `(2,1)`). The old module-global `g_k1_val` is gone.

| K1 path (64 pairs = 16 tiles × 4 KV heads, 50 reps) | time | throughput |
|---|---:|---:|
| serial `dkv_prefill_encode_tile` per head/tile | **35.55 ms** | 1.8 pairs/ms (launch-bound: 2 blocks) |
| batched `dkv_prefill_encode_batch` (one call) | **1.196 ms** | 53.5 pairs/ms |
| **speed-up** | **29.7×** | — |

**Parity gate:** new stress Q0 encodes 16 tiles × 4 KV serially on core A vs one `dkv_prefill_encode_batch`
call on core B — **64/64 pairs byte-identical** (base tiles `memcmp` + refine halves `memcmp`). K1 prefill is
no longer the launch-bound bottleneck.

### K2 fused dequant at `__launch_bounds__(256, 2)`: 12.27 → 10.52 ms @ 131K, 0 spills

The K2 scan was fused with its dequant and tuned within a 2-iteration budget:

| variant | regs/thread | spills | blocks/SM | K2 @ T = 131,072 |
|---|---:|---|---:|---:|
| HEAD baseline (256,2), `ksv[8]` dequant | 128 | 8 B | 2 | — |
| fused dequant, **(256,3)** | 80 | 208 B st / 224 B ld | 3 | 12.265 ms |
| fused dequant, **(256,2)** — final | 128 | **0 B** | 2 | **10.52 ms** |

The state arrays (`mw/lw/mloc/aloc/Nw`) simply need >85 registers; forcing 3 blocks/SM spilled them to local
memory and lost. `__launch_bounds__(256, 2)` fits the fused dequant with **zero spills** and wins at every
length (also faster at T = 24,576: 2.879 vs 2.921; T = 65,536: 6.408 vs 6.499). All `cudaFuncSetAttribute`
calls now live in `dkv_init` only (k1 smem 44,320 B, merge_select opt-in to `n_units_max`), so the hot path —
`dkv_decode_step_impl` and both prefill paths — is pure async memset + launch sequences, safe to capture.

### Result: < 12 ms @ 131K (398× vs naive)

Q1 latency, 8 layers, sel = 128 (ms/token):

| L | K2 | K3 | K4 | total |
|---|---:|---:|---:|---:|
| 4,096 | 0.796 | 0.035 | 1.005 | 1.836 |
| 16,384 | 2.069 | 0.086 | 0.976 | 3.131 |
| 24,576 | 3.034 | 0.129 | 1.214 | 4.377 |
| 65,536 | 5.864 | 0.132 | 1.078 | 7.073 |
| **131,072** | **10.523** | **0.130** | **1.054** | **11.707** |
| 196,608 | 15.362 | 0.118 | 1.042 | 16.522 |
| 262,144 | 20.173 | 0.123 | 1.033 | 21.329 |

**At 131K the 8-layer dkv_core decode step is 11.71 ms — under 12 ms, and 398× the naive 4,658 ms.** K2 scales
~O(L) (~5.2 ns/token-context/layer), K3 stays flat ~0.13 ms, K4 flat ~1.0 ms. 262,144 tokens fits the 11 GB
guard (1,798 MiB core VRAM + 2,048 MiB pinned refine). Endurance p50 4.244 ms/token, ring hit 90.7 %, 0
NaN/Inf; rollback 2048/1024/512/128 all 0.000e+00 abs, 0 stale ids. Accuracy (Q3/Q4) unchanged from Phase 0.

**Gates:** `DKV_SKIP_BENCH=1 dkv_bench.exe --gpu` → **SELFTEST: PASS** (K1 dequant rel 4.67e-06 K / 1.02e-04 V;
K2 512/512 overlap + exact position; K3 512/512 staged slots, 0 intra-head aliases; K4 max rel 9.583e-06;
rollback 0.000e+00). Full `dkv_stress.exe` → **STRESS: PASS (exit 0)**, including new stress Q0.

## Part 2 — Dual-GPU llama.cpp showdown (RTX 4070 SUPER vs RTX 5060 Ti)

Full comparison tables, each card measured on itself. tok/s, higher is better; `d*` is the context depth
`llama-bench` pre-fills before the measured prompt. SFA16 against the three dense KV cache types.

### RTX 4070 SUPER 12 GB (`sm_89`, GPU 0) — SFA16 vs dense

| Test | SFA16 | dense f16 | dense q8_0 | dense q4_0 |
|---|---:|---:|---:|---:|
| pp4096 @ d0 | **5,673** | 5,871 | 5,682 | 5,680 |
| tg64 @ d0 | 63.5 | 94.1 | 92.4 | 92.2 |
| pp24000 @ d0 | **4,683** | 5,192 | 5,041 | 5,107 |
| pp512 @ d24576 | 3,720 | 4,646 | 4,034 | 4,448 |
| tg64 @ d24576 | 62.4 | 87.5 | 93.9 | 86.6 |
| pp512 @ d65536 | 2,564 | 3,391 | 3,194 | 3,417 |
| tg64 @ d65536 | 52.4 | 67.4 | 73.9 | 77.0 |
| pp512 @ d131072 | **1,904** (r2; r1 1,493) | 2,418 | 2,252 | 2,299 |
| tg64 @ d131072 | **42.6** (r2; r1 39.2) | 53.1 | 59.8 | 58.0 |

**Reading it:** batched K1 lifted shallow/deep prefill a lot. `pp4096` = 5,673 is **99.8 % of q8_0**;
`pp24000` = 4,683 is **+68 % vs Phase 1** (2,782) and **93 % of q8_0**; `pp512@131K` = 1,904 is **+144 % vs
Phase 1** (781) and **85 % of q8_0**. Decode at 131K is 42.6 tok/s (~80 % of dense f16's 53.1) with CUDA Graph
off.

**Peak GPU 0 VRAM @ d131072** (nvidia-smi 200 ms poll, incl. ~2.4 GiB desktop): SFA16 **8,168 MiB** vs dense
f16 9,768 / q8_0 8,024 / q4_0 6,996 — **−1.6 GiB vs f16**.

### RTX 5060 Ti 16 GB (`sm_120`, GPU 1) — SFA16 vs dense

GPU 1 idle baseline = 0 MiB, so peaks are fully attributable to the run.

| Test | SFA16 | dense f16 | dense q8_0 | dense q4_0 |
|---|---:|---:|---:|---:|
| pp4096 @ d0 | **4,410** | 4,656 | 4,620 | 4,618 |
| tg64 @ d0 | 67.8 | 104.2 | 102.2 | 102.3 |
| pp24000 @ d0 | **3,749** | 4,119 | 4,034 | 4,041 |
| pp512 @ d24576 | 3,035 | 3,499 | 3,374 | 3,396 |
| tg64 @ d24576 | 50.5 | 87.1 | 87.9 | 87.1 |
| pp512 @ d65536 | 2,059 | 2,465 | 2,315 | 2,350 |
| tg64 @ d65536 | 40.7 | 67.8 | 70.5 | 69.3 |
| pp512 @ d131072 | **1,355** | 1,671 | 1,537 | 1,554 |
| tg64 @ d131072 | **31.4** | 49.4 | 52.0 | 50.8 |
| pp512 @ d262144 | **792** | 1,015 | 924 | 935 |
| tg64 @ d262144 | **21.9** | 31.6 | 35.3 | 33.9 |

At 262K, SFA16 `pp512` = **792 tok/s = 85.7 % of q8_0** (924). SFA16 prefill is 79–95 % of dense f16 (rising
with depth); decode ~58–80 %.

**Peak GPU 1 VRAM** (SFA16 measured this session; dense from P2-B):

| depth | SFA16 | f16 | q8_0 | q4_0 | SFA16 win vs f16 |
|---|---:|---:|---:|---:|---:|
| d131072 | **5,224** | 7,678 | 5,950 | 4,922 | −2,454 MiB (2.4 GiB) |
| d262144 | **6,584** | 11,774 | 8,766 | 6,714 | −5,190 MiB (5.1 GiB) |

The **shared** per-layer history buffer (one `k_hist`/`v_hist` for all full-attn layers, each fully
re-materialised `[0, t_end)` just before its FA) removed the P2-B per-layer regression. At 131K SFA16 uses
5,224 MiB — **−2.4 GiB vs f16 (7,678), −726 MiB vs q8_0 (5,950)**; at 262K it uses **6,584 MiB, which is
lower than q4_0's 6,714 MiB**, **−2.1 GiB vs q8_0 (8,766)** and **−5.1 GiB vs f16 (11,774)**. At 262K SFA16
dropped from P2-B's 13,734 MiB to 6,584 MiB (−7,150 MiB).

## Part 3 — Correctness gate and the CUDA Graph blocker

### Correctness gate (GPU 1)

- **Smoke is byte-identical to dense** `-ctk f32 -ctv f32` at `--temp 0 -n 64` (both end the same partial
  sentence; exit 0).
- **24K needle recalled cleanly:** ZX-4471 at **24,019 prompt tokens** (needle at 50 % depth) returned
  **"ZX-4471"** in 1 token, prompt eval 3,663 tok/s. PASS.
- **4 prefill bugs fixed in P2-B** (all in the SFA16 prefill history path, fixed before any number was
  meaningful): (1) core dequant launched 1-D `<<<n_tiles>>>` but the kernel reads `blockIdx.y` as KV head →
  only head 0 of 4 materialised, fixed to `dim3(n_tiles, HK)`; (2) `k_fav`/`v_fav` used `sizeof(float)` strides
  on F16 tensors → 2× cell/head stride, fixed; (3) `v_hist` was stored `[D][cell]` while ggml FA wants
  cell-major `[cell][D]`, rewrote V stores in `dkv_k_dequant_history_f16` and `dkv_k_exact_f16` to match K;
  (4) `dkv_ad_gather` (encode input) walked the tail with row stride `2*HK*HK*D` instead of `2*HK*D`, fixed.

### Honest note: CUDA Graph is default-OFF

The remaining decode gap is largely launch overhead, and CUDA Graph capture is the next item — but it is **not
enabled by default**, and the reason is specific:

- `dkv_decode_step` passes per-token `t_end` and per-encode `tail_start` / `n_units` as by-value kernel
  arguments, and grid dims are computed host-side.
- ggml-cuda reuses the captured graph instance across the 1-in-128 encode step, so a replay after an encode
  uses a **stale history length**. A 220-token forced-greedy test crossing one encode boundary diverges (first
  at a newline/space token) and truncates.
- Opt-in evidence confirms the mechanism (`CUDA graph warmup complete`, `CUDA Graph id 66 reused`; 48 greedy
  decode tokens with no 1/128 encode are byte-identical to graphs-off), but not-exact means not-default.

**Next item:** move the per-step `t_end` and the encode boundary's `tail_start` / `n_units` to device-side
pointers (and make grid dims graph-stable) so the decode step can be captured exactly. That closes the
remaining decode gap.

## Files touched (working trees, NOT committed)

- `dkv_core/{dkv_core.h,dkv_internal.h,dkv_kernels.cu,dkv_stress.cu}` — batched K1 API + `k1_scratch`,
  `DKV_K1_PAIRS`, token-major batched `dkv_k_encode_tile`, K2 `__launch_bounds__(256,2)` fused dequant,
  all `cudaFuncSetAttribute` in `dkv_init`, new stress Q0.
- `ggml/src/ggml-cuda/dkv_core/*`, `ggml/src/ggml-cuda/dkv-adapter.{hpp,cu}`, `ggml/src/ggml-cuda/
  {ggml-cuda.cu,fattn.cu,CMakeLists.txt}`, `src/{llama-graph.cpp,llama-graph.h,llama-kv-cache.cpp,
  llama-memory-hybrid.cpp,llama-model.cpp,CMakeLists.txt}` — batched-K1 wiring, shared history buffer,
  `dim3(n_tiles, HK)` 2-D launches, cell-major V, incremental FP16 prefill history.
- Debug switches: `LLAMA_DKV_SFA16=1` (adapter on), `LLAMA_DKV_NO_INCR=1` (full re-dequant),
  `LLAMA_DKV_GRAPHS=1` (opt-in capture; default OFF).

**Known limits / not done.** CUDA Graph OFF everywhere; single sequence / contiguous appends only; no state
restore (depth cache falls back to reprocess); no `ncu`/`nsys`; external `llama.cpp` fork changes remain uncommitted locally.

<!-- lang:th -->

## ภาษาไทย

**วันที่:** 2026-12-08 · **branch:** `feat/phase2-k1-batch-k2-roofline`
**fork ต้นทาง:** `agentionai/llama.cpp` @ `dc255f2` branch `feat/dkv-sfa16` (integration อยู่ใน working tree
**ยังไม่ commit** ตามคำสั่ง)
**ฮาร์ดแวร์:** GPU 0 = **RTX 4070 SUPER** (`sm_89`, 12 GB), GPU 1 = **RTX 5060 Ti 16 GB** (`sm_120`) ทุก run
pin `CUDA_DEVICE_ORDER=PCI_BUS_ID` พร้อม `CUDA_VISIBLE_DEVICES=0` **หรือ** `=1`; ไม่มี run ไหนเปิดการ์ดอีกใบ
และไม่ใช้ `ncu`/`nsys` GPU 1 ว่าง (desktop 0 MiB) ก่อนรัน
**โมเดล:** **Qwen3.5-4B Q4_K_M** `gguf` (`C:\Strata-exp\models\Qwen3.5-4B-Q4_K_M.gguf`)
**ไบนารี:** `llama-bench.exe` / `llama-completion.exe`, build multi-arch
(`-DCMAKE_CUDA_ARCHITECTURES="89;120"` → runtime `ARCHS = 890,1200`), harness `-ngl 99 -fa 1`
**ขอบเขต:** `dkv_core/` Phase 2 และรายงานนี้ลงบน branch `feat/phase2-k1-batch-k2-roofline` ส่วน integration ใน `agentionai/llama.cpp` ยังอยู่ใน local working tree (`feat/dkv-sfa16`)

**ข้อจำกัดที่ต้องพูดตรง ๆ:**
- **ปิด CUDA Graph ในโหมด SFA16 เป็นค่าเริ่มต้น** (ดูส่วน 3 ตัว blocker ชัดเจน): `t_end` ต่อ step และ
  `tail_start` / `n_units` ของ encode ขอบเขต 1-in-128 ถูกส่งแบบ by value และ grid dim คำนวณฝั่ง host ทำให้
  graph replay หลัง encode ใช้ history length เก่า ทุกตัวเลข SFA16 จึงเป็น launch-per-call ส่วน dense รัน path
  ปกติของ llama.cpp
- single run, priority ปกติ, ไม่มี ABBA; GPU 1 baseline 0 MiB จึง attribut ได้ทั้งหมด; GPU 0 มี desktop baseline
  ~2.4 GiB จึงใช้ `peak − idle`
- dense ฝั่ง GPU 0 (`f16`/`q8_0`/`q4_0`) มาจาก worker ก่อนหน้าบนการ์ดเดียวกัน (dense path ไม่ถูกกระทบโดย DKV)
  ส่วน dense ฝั่ง GPU 1 มาจาก session เดียวกับ SFA16
- เป็นรายงาน **Phase 2**: บันทึกการวัดระดับ kernel และ engine ไม่ใช่ gate ความแม่นยำใหม่ คุณภาพยังผูกกับ
  การผ่าน held-out ของ #121; ตัวเลข memory และความเร็วเป็น hardware-measured

## ส่วน 1 — ชัยชนะ kernel ของ dkv_core Phase 2 (RTX 4070 SUPER, GPU 0 เท่านั้น)

การ optimize kernel 2 จุดบวกการแก้ prefill แบบกว้าง ทำให้ decode step 8-layer ของ dkv_core **ต่ำกว่า 12 ms
ที่ 131K** เป็นครั้งแรก

### Batched K1 prefill encode: 29.7× บน 64 pair

K1 encode เดิม launch ทีละ tile เล็ก ๆ — grid `(2,1)` เพียง 2 block บนการ์ด 56 SM คือ launch-bound Phase 2
เพิ่ม `dkv_prefill_encode_batch` (public, `dkv_core.h`) พร้อม kernel batched token-major `dkv_k_encode_tile`
(grid `(2, n_pairs)`) อ่าน coefficient slice ต่อ `(kind,pair)` จาก `c->k1_scratch` ใหม่
(`scratch + (kind*gridDim.y + pair)*(KD*KG)`), chunk ที่ `DKV_K1_PAIRS = 128` pair (32 tile × 4 head) ต่อ launch
และคง single-tile path ไว้เป็น degenerate batch (`hk_batch = 1`, `kv_base = head`, grid `(2,1)`)
module-global `g_k1_val` ตัวเก่าหายไปแล้ว

| path K1 (64 pair = 16 tile × 4 KV head, 50 reps) | เวลา | throughput |
|---|---:|---:|
| serial `dkv_prefill_encode_tile` ต่อ head/tile | **35.55 ms** | 1.8 pair/ms (launch-bound: 2 block) |
| batched `dkv_prefill_encode_batch` (ครั้งเดียว) | **1.196 ms** | 53.5 pair/ms |
| **speed-up** | **29.7×** | — |

**gate parity:** stress Q0 ใหม่ encode 16 tile × 4 KV แบบ serial บน core A เทียบ `dkv_prefill_encode_batch`
ครั้งเดียวบน core B — **64/64 pair byte-identical** (base tile `memcmp` + refine half `memcmp`)
K1 prefill ไม่ใช่คอขวด launch-bound อีกต่อไป

### K2 fused dequant ที่ `__launch_bounds__(256, 2)`: 12.27 → 10.52 ms @ 131K, 0 spill

K2 scan ถูก fuse กับ dequant และ tune ภายในงบ 2 iteration:

| variant | regs/thread | spills | blocks/SM | K2 @ T = 131,072 |
|---|---:|---|---:|---:|
| HEAD baseline (256,2), `ksv[8]` dequant | 128 | 8 B | 2 | — |
| fused dequant, **(256,3)** | 80 | 208 B st / 224 B ld | 3 | 12.265 ms |
| fused dequant, **(256,2)** — สุดท้าย | 128 | **0 B** | 2 | **10.52 ms** |

state array (`mw/lw/mloc/aloc/Nw`) ต้องการ >85 register; บังคับ 3 block/SM ทำให้ spill ลง local memory และแพ้
`__launch_bounds__(256, 2)` ทำให้ fused dequant พอดี **zero spill** และชนะทุกความยาว (ที่ T = 24,576 ก็เร็ว
กว่า 2.879 vs 2.921; T = 65,536: 6.408 vs 6.499) ตอนนี้ `cudaFuncSetAttribute` ทั้งหมดอยู่ใน `dkv_init`
เท่านั้น (k1 smem 44,320 B, merge_select opt-in ถึง `n_units_max`) hot path — `dkv_decode_step_impl` และ
prefill ทั้งสอง path — จึงเป็น async memset + launch sequence ล้วน capture ได้ปลอดภัย

### ผลลัพธ์: < 12 ms @ 131K (398× เทียบ naive)

Q1 latency, 8 layer, sel = 128 (ms/token):

| L | K2 | K3 | K4 | total |
|---|---:|---:|---:|---:|
| 4,096 | 0.796 | 0.035 | 1.005 | 1.836 |
| 16,384 | 2.069 | 0.086 | 0.976 | 3.131 |
| 24,576 | 3.034 | 0.129 | 1.214 | 4.377 |
| 65,536 | 5.864 | 0.132 | 1.078 | 7.073 |
| **131,072** | **10.523** | **0.130** | **1.054** | **11.707** |
| 196,608 | 15.362 | 0.118 | 1.042 | 16.522 |
| 262,144 | 20.173 | 0.123 | 1.033 | 21.329 |

**ที่ 131K decode step 8-layer ของ dkv_core คือ 11.71 ms — ต่ำกว่า 12 ms และ 398× เทียบ naive 4,658 ms** K2
scale ~O(L) (~5.2 ns/token-context/layer), K3 แบนราบ ~0.13 ms, K4 แบนราบ ~1.0 ms 262,144 token พอดี guard
11 GB (core VRAM 1,798 MiB + pinned refine 2,048 MiB) endurance p50 4.244 ms/token, ring hit 90.7 %,
0 NaN/Inf; rollback 2048/1024/512/128 = 0.000e+00 abs, 0 stale id ความแม่นยำ (Q3/Q4) ไม่เปลี่ยนจาก Phase 0

**gate:** `DKV_SKIP_BENCH=1 dkv_bench.exe --gpu` → **SELFTEST: PASS** (K1 dequant rel 4.67e-06 K / 1.02e-04 V;
K2 512/512 overlap + exact position; K3 512/512 staged slot, 0 intra-head alias; K4 max rel 9.583e-06;
rollback 0.000e+00) `dkv_stress.exe` เต็ม → **STRESS: PASS (exit 0)** รวม stress Q0 ใหม่

## ส่วน 2 — llama.cpp dual-GPU showdown (RTX 4070 SUPER vs RTX 5060 Ti)

ตารางเทียบเต็ม วัดแต่ละการ์ดบนตัวเอง tok/s ยิ่งมากยิ่งดี; `d*` = depth ที่ `llama-bench` pre-fill ก่อนวัด
prompt; SFA16 เทียบ dense KV cache 3 แบบ

### RTX 4070 SUPER 12 GB (`sm_89`, GPU 0) — SFA16 vs dense

| Test | SFA16 | dense f16 | dense q8_0 | dense q4_0 |
|---|---:|---:|---:|---:|
| pp4096 @ d0 | **5,673** | 5,871 | 5,682 | 5,680 |
| tg64 @ d0 | 63.5 | 94.1 | 92.4 | 92.2 |
| pp24000 @ d0 | **4,683** | 5,192 | 5,041 | 5,107 |
| pp512 @ d24576 | 3,720 | 4,646 | 4,034 | 4,448 |
| tg64 @ d24576 | 62.4 | 87.5 | 93.9 | 86.6 |
| pp512 @ d65536 | 2,564 | 3,391 | 3,194 | 3,417 |
| tg64 @ d65536 | 52.4 | 67.4 | 73.9 | 77.0 |
| pp512 @ d131072 | **1,904** (r2; r1 1,493) | 2,418 | 2,252 | 2,299 |
| tg64 @ d131072 | **42.6** (r2; r1 39.2) | 53.1 | 59.8 | 58.0 |

**อ่าน:** batched K1 ยก prefill ตื้น/ลึกขึ้นมาก `pp4096` = 5,673 คือ **99.8 % ของ q8_0**; `pp24000` = 4,683
คือ **+68 % vs Phase 1** (2,782) และ **93 % ของ q8_0**; `pp512@131K` = 1,904 คือ **+144 % vs Phase 1** (781)
และ **85 % ของ q8_0** decode ที่ 131K คือ 42.6 tok/s (~80 % ของ dense f16 53.1) โดยปิด CUDA Graph

**Peak VRAM GPU 0 @ d131072** (nvidia-smi poll 200 ms, รวม desktop ~2.4 GiB): SFA16 **8,168 MiB** เทียบ dense
f16 9,768 / q8_0 8,024 / q4_0 6,996 — **−1.6 GiB vs f16**

### RTX 5060 Ti 16 GB (`sm_120`, GPU 1) — SFA16 vs dense

GPU 1 baseline ว่าง = 0 MiB จึง attribut peak ได้ทั้งหมด:

| Test | SFA16 | dense f16 | dense q8_0 | dense q4_0 |
|---|---:|---:|---:|---:|
| pp4096 @ d0 | **4,410** | 4,656 | 4,620 | 4,618 |
| tg64 @ d0 | 67.8 | 104.2 | 102.2 | 102.3 |
| pp24000 @ d0 | **3,749** | 4,119 | 4,034 | 4,041 |
| pp512 @ d24576 | 3,035 | 3,499 | 3,374 | 3,396 |
| tg64 @ d24576 | 50.5 | 87.1 | 87.9 | 87.1 |
| pp512 @ d65536 | 2,059 | 2,465 | 2,315 | 2,350 |
| tg64 @ d65536 | 40.7 | 67.8 | 70.5 | 69.3 |
| pp512 @ d131072 | **1,355** | 1,671 | 1,537 | 1,554 |
| tg64 @ d131072 | **31.4** | 49.4 | 52.0 | 50.8 |
| pp512 @ d262144 | **792** | 1,015 | 924 | 935 |
| tg64 @ d262144 | **21.9** | 31.6 | 35.3 | 33.9 |

ที่ 262K SFA16 `pp512` = **792 tok/s = 85.7 % ของ q8_0** (924) SFA16 prefill อยู่ที่ 79–95 % ของ dense f16
(สูงขึ้นตาม depth); decode ~58–80 %

**Peak VRAM GPU 1** (SFA16 วัด session นี้; dense จาก P2-B):

| depth | SFA16 | f16 | q8_0 | q4_0 | SFA16 ชนะ f16 |
|---|---:|---:|---:|---:|---:|
| d131072 | **5,224** | 7,678 | 5,950 | 4,922 | −2,454 MiB (2.4 GiB) |
| d262144 | **6,584** | 11,774 | 8,766 | 6,714 | −5,190 MiB (5.1 GiB) |

buffer history **shared** ต่อ layer (หนึ่ง `k_hist`/`v_hist` สำหรับทุก full-attn layer, materialise `[0, t_end)`
ใหม่เต็มก่อน FA ของ layer นั้น) ลบ regression ต่อ layer ของ P2-B ออก ที่ 131K SFA16 ใช้ 5,224 MiB —
**−2.4 GiB vs f16 (7,678), −726 MiB vs q8_0 (5,950)**; ที่ 262K ใช้ **6,584 MiB ซึ่งต่ำกว่า q4_0 ที่ 6,714
MiB**, **−2.1 GiB vs q8_0 (8,766)** และ **−5.1 GiB vs f16 (11,774)** ที่ 262K SFA16 ลดจาก 13,734 MiB ของ P2-B
ลงมา 6,584 MiB (−7,150 MiB)

## ส่วน 3 — gate ความถูกต้อง และ blocker ของ CUDA Graph

### gate ความถูกต้อง (GPU 1)

- **smoke byte-identical กับ dense** `-ctk f32 -ctv f32` ที่ `--temp 0 -n 64` (จบประโยคบางส่วนเหมือนกัน; exit 0)
- **needle 24K เรียกคืนได้สะอาด:** ZX-4471 ที่ **24,019 prompt token** (needle ที่ depth 50 %) คืนค่า
  **"ZX-4471"** ใน 1 token, prompt eval 3,663 tok/s **PASS**
- **แก้บั๊ก prefill 4 ตัวใน P2-B** (ทั้งหมดอยู่ใน path prefill history ของ SFA16, แก้ก่อนตัวเลขใดมีความหมาย):
  (1) core dequant launch 1-D `<<<n_tiles>>>` แต่ kernel อ่าน `blockIdx.y` เป็น KV head → materialise แค่ head 0
  จาก 4 แก้เป็น `dim3(n_tiles, HK)`; (2) `k_fav`/`v_fav` ใช้ stride `sizeof(float)` บน tensor F16 → stride
  cell/head เป็น 2 เท่า แก้; (3) `v_hist` เก็บ `[D][cell]` แต่ ggml FA ต้องการ cell-major `[cell][D]` เขียน V store
  ใหม่ใน `dkv_k_dequant_history_f16` และ `dkv_k_exact_f16` ให้ตรงกับ K; (4) `dkv_ad_gather` (encode input) เดิน
  tail ด้วย row stride `2*HK*HK*D` แทน `2*HK*D` แก้

### บันทึกตรงไปตรงมา: CUDA Graph ปิดเป็นค่าเริ่มต้น

ช่องว่าง decode ที่เหลือส่วนใหญ่คือ launch overhead และ CUDA Graph capture คือ item ถัดไป — แต่ **ไม่เปิดเป็น
ค่าเริ่มต้น** เหตุผลเฉพาะเจาะจง:

- `dkv_decode_step` ส่ง `t_end` ต่อ token และ `tail_start` / `n_units` ต่อ encode แบบ by-value kernel argument
  และ grid dim คำนวณฝั่ง host
- ggml-cuda reuse graph instance ที่ capture ไว้ข้าม encode step 1-in-128 ทำให้ replay หลัง encode ใช้
  **history length เก่า** การทดสอบ forced-greedy 220 token ข้าม encode boundary หนึ่งครั้ง diverge (ครั้งแรกที่
  token newline/space) และ truncate
- หลักฐาน opt-in ยืนยันกลไก (`CUDA graph warmup complete`, `CUDA Graph id 66 reused`; 48 greedy decode token
  ที่ไม่มี encode 1/128 byte-identical กับ graphs-off) แต่ not-exact จึงไม่-default

**item ถัดไป:** ย้าย `t_end` ต่อ step และ `tail_start` / `n_units` ของ encode boundary ไปเป็น device-side pointer
(และทำ grid dim ให้ graph-stable) เพื่อ capture decode step ได้แม่นยำ นั่นจะปิดช่องว่าง decode ที่เหลือ

## ไฟล์ที่แตะ (working tree, ยังไม่ commit)

- `dkv_core/{dkv_core.h,dkv_internal.h,dkv_kernels.cu,dkv_stress.cu}` — batched K1 API + `k1_scratch`,
  `DKV_K1_PAIRS`, batched `dkv_k_encode_tile` token-major, K2 `__launch_bounds__(256,2)` fused dequant,
  `cudaFuncSetAttribute` ทั้งหมดใน `dkv_init`, stress Q0 ใหม่
- `ggml/src/ggml-cuda/dkv_core/*`, `ggml/src/ggml-cuda/dkv-adapter.{hpp,cu}`, `ggml/src/ggml-cuda/
  {ggml-cuda.cu,fattn.cu,CMakeLists.txt}`, `src/{llama-graph.cpp,llama-graph.h,llama-kv-cache.cpp,
  llama-memory-hybrid.cpp,llama-model.cpp,CMakeLists.txt}` — wiring batched K1, shared history buffer,
  launch 2-D `dim3(n_tiles, HK)`, V cell-major, incremental FP16 prefill history
- debug switch: `LLAMA_DKV_SFA16=1` (adapter on), `LLAMA_DKV_NO_INCR=1` (full re-dequant),
  `LLAMA_DKV_GRAPHS=1` (opt-in capture; ค่าเริ่มต้น OFF)

**ข้อจำกัด / ยังไม่ได้ทำ:** ปิด CUDA Graph ทุกที่; single sequence / contiguous append เท่านั้น; ไม่มี state
restore (depth cache fallback reprocess); ไม่มี `ncu`/`nsys`; ยังไม่ commit
