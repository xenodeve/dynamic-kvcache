# Prior art: Dynamic Precision Attention (2026-12-06; updated 2026-12-07 with #132/#147)

**Status:** SNAPSHOT. Searched 2026-12-06 from three angles, about 80 methods, each read in its method text unless marked.
1. Mixed-precision KV by importance.
2. Tiered KV offload with a resident low-bit copy.
3. Exact top-k plus an approximate rest.

**Why:** DKV had been written up as a new attention pattern (#119, PR #129). An earlier prior-art pass (2026-12-02 brief; README "Prior art") listed Quest, ShadowKV, InfiniGen and ArkVale. That pass did not search for this pattern, and missed every match below.

**The pattern.** Every token is attended in one softmax. A low-bit copy of every token stays resident. Each decode step, a higher-precision version is swapped in for the tokens the current query weights most, fetched from a lower memory tier.

## Methods that match the full pattern

| Method | Date | Selection signal | What is fetched, from where | Total memory vs dense | Read |
|---|---|---|---|---|---|
| QAQ ([2403.04643](https://arxiv.org/abs/2403.04643)) | 2024-03 | max of the last 5 attention scores, every step (not the current query) | re-quantised from an unquantised CPU copy; described, no transfer measured | larger | PDF |
| SpeCache ([2503.16163](https://arxiv.org/abs/2503.16163), ICML'25) | 2025-03 | a speculative next token, one step ahead | FP16 entries from CPU RAM; 1–2-bit KIVI resident; top-64 tokens | larger: full 16-bit copy in RAM | PDF |
| ReadKV ([2610.11245](https://arxiv.org/abs/2610.11245)) | 2026-10 | the current query: depth per key channel, then per value token | deeper bit-planes of one nested code; no tier, tiering only speculated | – | HTML, partial |
| **StrataFlux** ([2611.08363](https://arxiv.org/abs/2611.08363)) | 2026-11 | **the current query** on the resident keys, max over GQA heads, top 1/128 of groups per KV head | **nested refinement bits** (+4/+4) from host RAM, or **SSD behind a RAM cache**; a miss stays low-bit while a background read fills the cache | **smaller**: no 16-bit copy anywhere | PDF, by two agents |

**StrataFlux is the closest to DKV.** It reports Qwen3-8B AIME 11.0% → 47.1% at unchanged GPU memory (2-bit W + KV), and RULER-128k 78.1 vs BF16 77.9. Its Fig. 2 has nested refinement below both sparse attention and a SpeCache-style FP16 swap in KL. Its related work names SpeCache as the only prior instance.

## Near-misses (the property each lacks)

- **Rest approximated by summaries, not a per-token low-bit copy:**
  - i-clustered attention (2020): the oldest variant found;
  - MRA, SparQ, RetroInfer, Multipole Attention, CompKV, PQ-HSA, RefineKV.
- **Rest estimated by sampling:** HyperAttention, MagicPIG, vAttention, VerKV, SANTA.
- **Per-token low-bit, but precision fixed at prefill or insertion:** MiKV (2024-02), KVQuant, IntactKV, SKVQ, GEAR, Cocktail, HyQuant, SemKV, BreadthKV, Don't Waste Bits.
- **Periodic, not per query:** ZipCache, MixKVQ, QEvict.
- **Dynamic per query, but nothing below VRAM:** AlignedKV (2024-09; truncates reads of a resident FP16 copy), ReadKV.
- **Non-selected tokens dropped (sparse), even with tiering:**
  - offload or prefetch: ShadowKV, InfiniGen, Quest, ArkVale, OmniKV, PQCache, InfLLM, FreeKV, CLO, TailorKV (offloaded layers);
  - token or block selection: YAKV, AsyncTLS, ScoutAttention, DualDecoder, SparseServe, HCAttention, Fathom, FlashOffloading;
  - SSD or flash tiers: KVSwap (disk), LeoAM, SolidAttention (SSD), KVDrive (SSD), Janus (SSD), SPLASH.

## Where DKV (`SFA16`) stands after #132 and #147 (2026-12-07)

1. **Head-to-head vs StrataFlux (`#132`, `#147`):** On our long-trace KL bar, StrataFlux's 2/2 config (`SF22`) missed the `q8_0`-grade gate (`KL / E2 = 2.33 > 1.5`). DKV's picked design point **`SFA16`** (KVarN 3/3 + 16-token per-KV-head units + Delta-Page Ring Buffer `C = 64` in VRAM + nested `+4`-bit refine in RAM) was confirmed on 18 held-out rows (`75–130K`, `#147`) at **`KL / E2 = 1.016`**, **`KL / E3 = 0.126`** (`18/18` wins vs `q4_0`), **`VRAM max = 24.56%`** (incl. scale metadata, strictly below `q4_0`'s `28.125%`), and **`VRAM + RAM = 49.20%`** (below `q8_0`'s `53.125%`, `0%` SSD).
2. **In-step zero-copy RAM fetch (`#132` speed microbenchmark):** Rather than accepting a 1-step late miss (`+13%` KL in `#131`), a zero-copy GPU gather fetches `SFA16`'s ~486 unit misses (`1.99 MB/token`) from pinned RAM in **`0.391 ms` (p50) / `0.473 ms` (p99)** — measured on an **RTX 5060 Ti over chipset-routed PCIe 4.0 x4 (ASUS TUF GAMING B760M-PLUS WIFI, B760 PCH, `7.0 GB/s` contiguous H2D)**, not direct CPU x16.
3. **Hybrid model & consumer-PC target:** Measured on `Qwen3.5-4B` (24 Gated DeltaNet + 8 full-attention layers) and targeting a consumer-PC engine (`Strata-xeno`, NVFP4 W4A8, Epoch-Stamped Rollback for MIP).

## Explicit trade-offs & scope boundaries vs prior art

1. **VRAM vs StrataFlux `SF22`/`SF33` (deliberate, high-value trade-off):** `SF22` (`~15.0%` VRAM) and `SF33` (`~21.2%` VRAM before metadata) use less VRAM than `SFA16` (`24.56%` incl. metadata, `W_recent = 1,024`, ring `C = 64`). Spending that ~3–9% extra VRAM is a deliberate trade-off: it buys `q8_0`-grade KL (`1.016` vs `SF22`'s `2.33`) and keeps miss traffic low enough for in-step RAM fetch (`0.39 ms`), while remaining strictly below `q4_0` (`28.125%`) on every row.
2. **Two-pass vs one-pass (`q4_0` / `KIVI`) (deliberate trade-off):** `SFA16` runs two stages per decode step (3-bit score, then `+4`-bit refined attend on the selected ~2% of tokens) where dense `q4_0`/`KIVI` runs one. This trade-off buys ~8× lower KL than `q4_0` at lower VRAM, while total VRAM bytes read across both passes stay under half of dense `q8_0` (end-to-end `tok/s` remains to be measured in the engine).
3. **KV-only scope vs StrataFlux's joint Weight+KV quantization (out of R&D scope):** Weight quantization is explicitly outside DKV's R&D scope. DKV is a KV-cache layer designed to compose cleanly with any host-engine weight format (e.g., NVFP4 W4A8 in `Strata-xeno`).

Not found does not mean absent. The 2026-12-06 searches covered Semantic Scholar citation lists of SpeCache (18 citing papers) and MiKV (129), StrataFlux's related work, and keyword sweeps until new hits stopped appearing.

---

## ภาษาไทย (สรุป)

**สถานะ:** SNAPSHOT ค้นเมื่อ 2026-12-06 จากสามมุม ได้ราว 80 งาน และอัปเดตผลเทียบหลังจบ `#132` / `#147` (2026-12-07)

**ผลค้น:** รูปแบบ attention ที่ทุก token อยู่ใน softmax เดียว, มีสำเนาบิตต่ำของทุก token อยู่ใน VRAM และเลือกดึงข้อมูลแม่นกว่าจาก tier ล่างใหม่ทุก step **ไม่ใช่ของใหม่** มีงานที่ตรงรูปแบบนี้แล้วสี่งาน:
- **QAQ** (2024)
- **SpeCache** (2025, ICML'25)
- **ReadKV** (2026-10)
- **StrataFlux** (2026-11) งานนี้ใกล้ DKV ที่สุด (เลือกด้วย query ปัจจุบัน, ใช้ KVarN + ดึง nested `+4/+4` bit จาก RAM/SSD, memory รวมน้อยกว่า dense)

**สถานะของ DKV (`SFA16`) หลัง `#132` และ `#147`:**
- **เทียบตัวต่อตัวกับ StrataFlux:** config 2/2 (`SF22`) ตกเกณฑ์ `q8_0` KL (`2.33 > 1.5`) ส่วนสูตรผสมของ DKV (**`SFA16`**: KVarN 3/3 + unit 16 token ต่อ KV head + Delta-Page Ring Buffer `C=64` ใน VRAM + nested `+4` bit ใน RAM) ผ่าน held-out 18 แถว (`75–130K`) ที่ **`KL/E2 = 1.016`**, **`VRAM = 24.56%`** (รวม metadata, ต่ำกว่า `q4_0` ทุกแถว), **`VRAM + RAM = 49.20%`** (ต่ำกว่า `q8_0`, ไม่ใช้ SSD)
- **ดึง miss ทันใน step เดียว (ไม่ต้องยอม late miss):** zero-copy GPU gather ดึง miss ~1.99 MB/token จาก RAM ได้ใน **`0.391 ms` (p50) / `0.473 ms` (p99)** แม้รันบน **RTX 5060 Ti ช่อง PCIe 4.0 x4 ผ่าน B760 Chipset (ASUS TUF GAMING B760M-PLUS WIFI, เพดาน 7.0 GB/s)**

**Trade-off และขอบเขตเทียบกับงานก่อนหน้า (บันทึกไว้ชัดเจน):**
1. **VRAM เทียบ `StrataFlux SF22/SF33` (Trade-off ที่คุ้มมาก):** `SFA16` ใช้ VRAM (`24.56%`) มากกว่า `SF22` (`~15%`) / `SF33` (`~21.2%`) ราว 3–9% แต่แลกมาด้วยคุณภาพระดับ `q8_0` (`KL/E2 = 1.016` เทียบ `2.33`) และลด miss จนดึงจาก RAM ทันใน step เดียว ขณะที่ VRAM ยังต่ำกว่า `q4_0` (`28.125%`) ทุกแถว
2. **Two-pass เทียบ One-pass (`q4_0` / `KIVI`) (Trade-off ที่คุ้มมาก):** ทำ 2 ขั้น (score 3-bit → refine `+4` bit เฉพาะ ~2% ที่เลือก) เพื่อแลกความแม่นยำเหนือ `q4_0` ~8 เท่าบน VRAM ที่เล็กกว่า โดย byte รวมที่อ่านจาก VRAM ทั้งสองรอบยังน้อยกว่า `q8_0` เกินครึ่ง *(ความเร็ว `tok/s` จริงรอวัดใน engine)*
3. **ทำเฉพาะ KV ไม่ทำ Weight Quantization (อยู่นอกขอบเขต R&D ของ DKV):** ต่างจาก StrataFlux ที่ทำ 2-bit Weight + KV ร่วมกัน DKV โฟกัสเฉพาะชั้น KV Cache เพื่อให้ประกอบเข้ากับ weight quantization ใดก็ได้ของ engine เจ้าของ (เช่น NVFP4 W4A8 ใน `Strata-xeno`)
