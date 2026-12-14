# Dynamic Precision Attention

<!-- lang:en -->

**Dynamic Precision Attention** is the attention pattern DKV uses. Every token is attended, as in full attention,
but each token's K/V reaches the attention formula at a precision chosen by the current query. Tokens that matter
to this query are read at high precision (7-bit nested KVarN). The rest are read from a 3-bit shadow that never
leaves VRAM.

**The formula stays the same; the pattern differs from full and sparse attention.** Attention is still
`softmax(QKᵀ/√d)·V` over every token, one softmax over the whole context. What changes is *which precision* of each
K/V row goes into that formula. That choice is remade at every decode step, for every layer and every KV head.

**DKV did not invent the pattern.** QAQ (2024), SpeCache (2025), ReadKV and StrataFlux (2026) already use it; StrataFlux
is the closest to DKV ([prior-art search](research/2026-12-06-prior-art-dynamic-precision.md)). "Dynamic Precision
Attention" is DKV's name for the family (alongside "Full Attention" and "Sparse Attention"), not a claim of invention.
DKV is an engine implementation of this family for consumer PCs and hybrid models, building on SpeCache and StrataFlux.

## Three attention patterns

| Pattern | Tokens attended | Precision of K/V | What is lost |
|---|---|---|---|
| Full attention (dense KV at bf16, q8_0 or q4_0) | every token | the same for every token | memory (bf16, q8_0) or quality everywhere (q4_0) |
| Sparse attention (Quest, eviction, top-k) | only the selected tokens | the same | everything outside the selection is invisible |
| **Dynamic Precision Attention (SpeCache, StrataFlux, DKV)** | **every token** | **varies per token, chosen by the query** | only fine detail on tokens this query barely uses |

Sparse attention decides *whether* a token is seen. Dynamic Precision Attention decides *how sharply* it is seen.
It keeps every token, so DKV is not a sparse method and is not called sparse attention (#119).

## How one decode step works (`SFA16`, confirmed held-out design point, #147)

The steps below describe **`SFA16`** on `Qwen3.5-4B` (8 full-attention layers, 4 KV heads, `head_dim = 256`), confirmed on
18 held-out rows (`75–130K`, `#147`):

1. **Resident in VRAM for every token: a 3-bit KVarN shadow** (Hadamard rotation + variance normalization, 3 bits per value
   for K and V + ~0.28 bits fp16 scale metadata).
2. **Kept exact in VRAM: the sink and the tail.** The first 64 tokens and the most recent 1,024 stay in `bf16` (in the
   production engine, the recent tail can be tightened to 128–256 tokens).
3. **Score.** The current query attends over the whole context using the resident `bf16` sink/tail + 3-bit shadow. This
   yields every token's attention mass without leaving VRAM.
4. **Select.** The top **128 units per KV head** (512 per layer) are chosen by attention mass, where each unit is **16
   consecutive tokens of one KV head** (2,048 refined tokens per KV head).
5. **Refine (nested `+4` bits from RAM, zero SSD).** Instead of storing a duplicate 16-bit or `q8_0` copy, Host RAM stores
   only the **4-bit nested refinement** (`4.0` bits/value, splitting each 3-bit bin into 16 sub-bins → **7-bit effective**
   when combined with the resident 3-bit base).
   - Units already in the **Delta-Page Ring Buffer** in VRAM (`C = 64` page-equivalents = 1,024 units) are served from VRAM.
   - Only ring misses (~486 units/token, `1.99 MB/token`) are fetched from pinned Host RAM via a zero-copy GPU gather kernel.
6. **Attend.** One dense softmax runs over all `T` tokens: `bf16` sink/tail, 7-bit refined selected units, and 3-bit shadow
   for every other token.

Nothing is dropped at any step, and **no SSD is required in Phase 1**: total VRAM + RAM is **`49.20%`** of `bf16` KV
(smaller than dense `q8_0`'s `53.12%`).

## What is measured, and what is not (2026-12-08)

**Quality & memory** — measured on 18 held-out rows at `T = 75–130K` (`#147`, harness `621fd40`, `Qwen3.5-4B bf16 · HF transformers · A100`):

| Arm | median KL / `q8_0` (`E2`) | median KL / `q4_0` (`E3`) | top-1 flip | VRAM max (incl. meta) | VRAM + RAM max (incl. meta) | SSD |
|---|---|---|---|---|---|---|
| `E2` (dense `q8_0`) | `1.000` | `0.122` | `0.0049` | `0.5312` | `0.5312` | `0` |
| `E3` (dense `q4_0`) | `8.178` | `1.000` | `0.0176` | `0.2812` | `0.2812` | `0` |
| `A16` (3-bit + `q8_0` refine) | `1.064` | `0.127` | `0.0059` | `0.2591` | `0.7826` | `0` |
| `A16R` (3-bit + 5-bit res) | `1.087` | `0.127` | `0.0049` | `0.2471` | `0.5551` | `0` |
| **`SFA16` (3-bit KVarN + `+4` nested)** | **`1.016`** | **`0.126`** | **`0.0049`** | **`0.2456`** | **`0.4920`** | **`0`** |

The `SFA16` memory figures are #147's layout (ring C = 64). The engine does not run it; its own allocations compute above `q4_0`'s VRAM at every length to 128K (`docs/ERRATA.md` DKV-34).

**RAM miss-fetch latency (local microbenchmark, `#132`):**
- Measured on **RTX 5060 Ti** installed in a **chipset-routed PCIe 4.0 x4 slot (ASUS TUF GAMING B760M-PLUS WIFI, B760 PCH / DMI — not direct CPU x16; contiguous H2D ceiling `7.0 GB/s`)**, uniform random unit IDs at `T = 131,072`:
  - **`SFA16` zero-copy GPU gather (~486 unit misses, `1.99 MB/token`):** **`0.391 ms` (p50) / `0.473 ms` (p99)** (8 per-layer launches: `0.430 / 0.502 ms`) — ~3–4% of a 12.2 ms decode step even over a constrained PCH x4 link.
- **Free-running task accuracy (`#137`, 96 RULER items at `65–68K` and `≈ 136K`, harness `f3aef4b`, A100):** **`SFA16` `100.0%` (`96/96`)** and **`A16` `100.0%` (`96/96`)** — `0` discordant items vs `E1`/`E2`/`E3` (`100.0%`, ceiling no-regression pass; `H1: loss = 0 <= 2`, `H2: net = 0 >= 0`).
- **End-to-end dual-GPU engine results (Phase 3 Roofline, PR `#165`, 2026-12-08, `llama.cpp -ngl 99 -fa 1`, `Qwen3.5-4B` Q4_K_M):**
  - `dkv_core` @ 131K: Tensor-Core MMA K2 **`5.50–5.88 ms`**, 8-layer decode **`6.58–7.02 ms`** (`707×` vs naive), `0` spills (`sm_89` + `sm_120`), `O(1)` rollback **`0.000e+00`**.
  - **RTX 5060 Ti 16GB (0 MiB idle):** `@131K` **`51.28 tok/s`** / Peak VRAM **`4,790 MiB`** (beats both `f16` `49.4` and `q4_0` `50.8` / `4,922 MiB`); `@262K` **`38.64 tok/s`** (`+22%` vs `f16`, `+14%` vs `q4_0`, `+9.5%` vs `q8_0`) / `pp512 = 942.5` / Peak VRAM **`5,640 MiB`** (`1.05 GiB` below `q4_0`, `6.0 GiB` below `f16`). These are production-path peaks, which include runtime temporaries: at 128K dense `q4_0`'s FlashAttention path holds 184 MiB more than with the VEC kernel, and DKV's full-attention layers do not use it. The pin reproduces the sign (Qwen3.5-4B F16 weights, `aee8db5b9`, 128K: SFA16 126 MiB below `q4_0`), while the KV state the engine allocates is above `q4_0` (`docs/ERRATA.md` DKV-34).
  - **RTX 4070 SUPER 12GB:** `@131K` **`54.75 tok/s`** (beats `f16` `53.1`) / Peak VRAM **`6,755 MiB`** (`4,895 MiB` attributable, below `q4_0` `6,996`).
  - **Correctness:** smoke & 220-tok cross-encode byte-identical (Graph ON == OFF == dense `f32`-KV); 24K/65K/131K needles **3/3 PASS**. Full report: [`docs/reports/2026-12-08-phase3-roofline-dual-gpu-showdown.md`](reports/2026-12-08-phase3-roofline-dual-gpu-showdown.md).
- **Not yet measured (Phase 4):**
  - Ultra-long context behavior at 256K+ (`#146`);
  - Multi-slot concurrency (`-np 8..13`), Pure Transformer models (14B–32B+), state restore, and Phase 4 NVMe tiering for 512K–1M+ overflow.

## Trade-offs & scope boundaries vs prior art

1. **VRAM vs StrataFlux `SF22`/`SF33` (deliberate, high-value trade-off):** `SF22` (`~15.0%` VRAM) and `SF33` (`~21.2%` before metadata) sit below `SFA16` (`24.56%` incl. metadata, `W_recent = 1,024`, ring `C = 64`). Spending that ~3–9% extra VRAM is a worthwhile trade-off: it holds `q8_0`-grade KL (`1.016` vs `SF22`'s `2.33`, which failed our gate in `#132`) and keeps miss traffic low enough for in-step RAM fetch (`0.39 ms`), while staying strictly below `q4_0` (`28.125%`) on every row.
2. **Two-pass vs one-pass (`q4_0` / `KIVI`) (deliberate, high-value trade-off):** `SFA16` scores with the 3-bit shadow and then refines the selected ~2% of tokens, whereas dense `q4_0`/`KIVI` runs one pass. This trade-off buys ~8× lower KL than `q4_0` at lower VRAM, while total VRAM bytes read across both passes stay under half of dense `q8_0` — and in Phase 3 (`llama.cpp`, Tensor-Core MMA K2 + Exact CUDA Graph ON) it already beats `q4_0` end-to-end at 131K–262K (`51.28` / `38.64 tok/s` on RTX 5060 Ti).
3. **KV-only scope vs StrataFlux's joint Weight+KV quantization (outside DKV's R&D scope):** Weight quantization is explicitly outside DKV's scope. DKV is a KV-cache layer designed to compose with whatever weight format the host engine uses (e.g., NVFP4 W4A8 in `Strata-xeno`).

## Related work

See the full ~80-method survey in [`docs/research/2026-12-06-prior-art-dynamic-precision.md`](research/2026-12-06-prior-art-dynamic-precision.md). Terms are defined in [`UBIQUITOUS_LANGUAGE.md`](../UBIQUITOUS_LANGUAGE.md).

<!-- lang:th -->

## ภาษาไทย

**Dynamic Precision Attention** คือรูปแบบ attention ที่ DKV ใช้ ทุก token ถูก attend เหมือน full attention แต่ K/V
ของแต่ละ token เข้าสูตรด้วยความแม่นที่ query ปัจจุบันเลือก token ที่สำคัญถูกอ่านที่ความแม่นสูง (7-bit nested KVarN)
ส่วนที่เหลืออ่านจาก shadow 3-bit ที่อยู่ใน VRAM ตลอด

**สูตรเหมือนเดิม แต่รูปแบบต่างจาก full และ sparse attention** — `softmax(QKᵀ/√d)·V` บนทุก token ใน softmax เดียว
**DKV ไม่ได้คิดรูปแบบนี้เป็นคนแรก** QAQ (2024), SpeCache (2025), ReadKV และ StrataFlux (2026) ใช้รูปแบบเดียวกัน
คำว่า "Dynamic Precision Attention" ใช้เป็นชื่อตระกูล/หมวดหมู่ (เทียบเคียง Full Attention และ Sparse Attention)
ดูรายละเอียดทั้งหมดใน [ผลค้นงานก่อนหน้า](research/2026-12-06-prior-art-dynamic-precision.md)

## หนึ่ง step ของ decode (`SFA16`, จุดออกแบบที่ยืนยันบน held-out แล้ว, `#147`)

1. **อยู่ใน VRAM ตลอด:** shadow **KVarN 3-bit** ของทุก token (+ ~0.28 bit fp16 scale metadata) พร้อม `sink` 64 token และ `tail` 1,024 token ใน `bf16` *(ใน engine จริงบีบ tail ลงเหลือ 128–256 token ได้)*
2. **ให้คะแนน (Score):** query ปัจจุบันคำนวณ attention mass บนทุก token จาก `bf16` sink/tail + 3-bit shadow ใน VRAM
3. **เลือก (Select):** เลือก **128 unit ต่อ KV head** (unit ละ 16 token = 2,048 token ต่อ KV head)
4. **เติมความละเอียด (Refine จาก RAM, ไม่ใช้ SSD):** RAM เก็บเฉพาะ **บิตส่วนเติม `+4 bit`** (`4.0` bit/ค่า) ไม่ได้เก็บ Full KV ซ้ำ เมื่อรวมกับ 3-bit ฐานจะได้ **7-bit เต็ม**
   - unit ที่อยู่ใน **Delta-Page Ring Buffer** (`C = 64` = 1,024 unit) ใช้จาก VRAM ทันที
   - เฉพาะ miss (~486 unit/token, `1.99 MB/token`) ถูกดึงจาก pinned RAM ด้วย zero-copy GPU gather kernel
5. **Attend:** softmax เดียวบนทุก token (`bf16` sink/tail + 7-bit ที่เลือก + 3-bit ที่เหลือ)

**ผลวัดจริง (`#147` held-out 18 แถว, `75–130K`):** `SFA16` ได้ **`KL/E2 = 1.016`** (ระดับ `q8_0`), **`KL/E3 = 0.126`** (แม่นกว่า `q4_0` ~8 เท่า, ชนะ 18/18 แถว), **`VRAM max = 24.56%`** (รวม metadata, ต่ำกว่า `q4_0` ทุกแถว), **`VRAM + RAM = 49.20%`** (ต่ำกว่า `q8_0`, ไม่ใช้ SSD) และ **`#137` RULER free-running (`65–136K`, 96 ข้อ):** `SFA16` และ `A16` ได้ **`100.0%` (`96/96`)** เท่า `E1`/`E2`/`E3` (`0` ข้อที่ตอบผิดเพิ่ม)

**ผลวัดความเร็วการดึง miss (`#132`, เครื่องจริง):** วัดบน **RTX 5060 Ti ช่อง PCIe 4.0 x4 ผ่าน B760 Chipset (เมนบอร์ด ASUS TUF GAMING B760M-PLUS WIFI, เพดาน contiguous H2D `7.0 GB/s`)** แบบสุ่ม uniform random เต็ม 131K: **`SFA16` ใช้ `0.391 ms` (p50) / `0.473 ms` (p99)** หรือราว 3–4% ของ step 12.2 ms

**ผลวัด Engine จริง (Phase 3 Roofline, PR `#165`, 2026-12-08, `llama.cpp -ngl 99 -fa 1`, `Qwen3.5-4B` Q4_K_M):** `dkv_core` @ 131K ใช้ Tensor-Core MMA K2 **`5.50–5.88 ms`** (รวม 8 ชั้น **`6.58–7.02 ms`**, เร็วกว่า naive `707×`, `0` spills); บน **RTX 5060 Ti 16GB** ทำ **`51.28 tok/s`** / VRAM **`4,790 MiB`** @ 131K และ **`38.64 tok/s`** (+22% vs `f16`, +14% vs `q4_0`) / VRAM **`5,640 MiB`** (`1.05 GiB` ต่ำกว่า `q4_0`) @ 262K; บน **RTX 4070 SUPER 12GB** ทำ **`54.75 tok/s`** / VRAM **`6,755 MiB`** @ 131K; ผ่าน smoke byte-identical + Needle 24K/65K/131K ครบ 3/3 ตัวเลขเหล่านี้เป็น peak บน production path ซึ่งรวมหน่วยความจำชั่วคราวตอนรัน ที่ 128K FlashAttention ของ `q4_0` แบบ dense จองมากกว่าตอนใช้ kernel VEC อยู่ 184 MiB ส่วนชั้น full-attention ของ DKV ไม่ได้ใช้ FlashAttention ตัวนี้ pin วัดซ้ำได้ทิศเดียวกัน (Qwen3.5-4B น้ำหนัก F16, `aee8db5b9`, 128K: SFA16 ต่ำกว่า `q4_0` 126 MiB) แต่ KV state ที่ engine จองไว้สูงกว่า `q4_0` (`docs/ERRATA.md` DKV-34)

## Trade-off และขอบเขตเทียบกับงานก่อนหน้า

1. **VRAM เทียบ `StrataFlux SF22/SF33` (Trade-off ที่คุ้มมาก):** `SFA16` (`24.56%`) กิน VRAM มากกว่า `SF22` (`~15%`) / `SF33` (`~21.2%`) ราว 3–9% เพื่อแลกกับความแม่นยำระดับ `q8_0` (`1.016` เทียบ `2.33` ของ `SF22`) และดึง miss จาก RAM ทันใน step เดียว โดยที่ VRAM ยังต่ำกว่า `q4_0` (`28.125%`) ทุกแถว
2. **Two-pass เทียบ One-pass (`q4_0`/`KIVI`) (Trade-off ที่คุ้มมาก):** ทำ 2 ขั้นเพื่อแลกความแม่นยำเหนือ `q4_0` ~8 เท่าบน VRAM ที่เล็กกว่า โดย byte รวมที่อ่านจาก VRAM ทั้งสองรอบยังน้อยกว่า `q8_0` เกินครึ่ง — และใน Phase 3 (`llama.cpp`, Tensor-Core MMA K2 + Exact CUDA Graph ON) ทำความเร็วจริงแซง `q4_0` ที่ 131K–262K แล้ว (`51.28` / `38.64 tok/s` บน RTX 5060 Ti)
3. **ทำเฉพาะ KV ไม่ทำ Weight Quantization (นอกขอบเขต R&D ของ DKV):** ออกแบบให้ทำงานร่วมกับ weight format ใดก็ได้ของ engine เจ้าของ (เช่น NVFP4 W4A8 ใน `Strata-xeno`)
