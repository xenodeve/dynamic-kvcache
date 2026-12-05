# Prior art: Dynamic Precision Attention (2026-12-06)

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

## What is left for DKV (as of this search)

1. **Measured on a hybrid model.** Qwen3.5-4B (Gated DeltaNet plus 8 full-attention layers), at 64–131K, by KL against a fair q8_0 (#121). No method above reports a hybrid model.
2. **A Delta-Page Ring Buffer in VRAM**, with per-KV-head 16-token units as the fetch grain.
3. **The target is a consumer-PC engine on NVFP4 W4A8**, with SSD not counted as memory.
4. **The refine format is a full q8_0 copy.** StrataFlux's nested refinement bits are the same idea as DKV's A20 residual, and are likely better.

Not found does not mean absent. The searches were:
- Semantic Scholar citation lists of SpeCache (18 citing papers) and MiKV (129);
- StrataFlux's related work;
- keyword sweeps until new hits stopped appearing.

The Semantic Scholar lists are incomplete, and OpenAlex rate-limited the search. The full agent tables are kept in the session record; the matches above were read in their own text.

---

## ภาษาไทย (สรุป)

**สถานะ:** SNAPSHOT ค้นเมื่อ 2026-12-06 จากสามมุม ได้ราว 80 งาน

**ผลค้น:** รูปแบบ attention ที่ทุก token อยู่ใน softmax เดียว, มีสำเนาบิตต่ำของทุก token อยู่ใน VRAM และเลือกดึงข้อมูลแม่นกว่าจาก tier ล่างใหม่ทุก step **ไม่ใช่ของใหม่** มีงานที่ตรงรูปแบบนี้แล้วสี่งาน:
- **QAQ** (2024)
- **SpeCache** (2025)
- **ReadKV** (2026-10)
- **StrataFlux** (2026-11) งานนี้ใกล้ DKV ที่สุด:
  - เลือกด้วย query ปัจจุบัน
  - ดึงแค่ bit ส่วนเติมจาก RAM หรือ SSD
  - ถ้า miss ใช้ค่าบิตต่ำไปก่อน
  - memory รวมน้อยกว่า dense

**สิ่งที่ยังเป็นของ DKV:**
- วัดบนโมเดล hybrid ด้วย KL เทียบ q8 ที่ 64–131K
- ring buffer ใน VRAM ที่ใช้ unit 16 token ต่อ head
- เป้าเป็น engine สำหรับเครื่องผู้ใช้ทั่วไปบน NVFP4

ส่วน refine แบบ q8_0 เต็ม น่าจะสู้ refine แบบเติม bit ของ StrataFlux ไม่ได้ วิธีของเขาคือแนวเดียวกับ A20 ของเรา

**ทำไมพลาด:** รอบค้นงานก่อนหน้าเมื่อ 2026-12-02 ไม่ได้ค้นหารูปแบบนี้โดยตรง
