# Paper motivation: framing (developer, 2026-12-17, #231)

Status: LIVING. How the paper's introduction states why DKV exists. The repo docs (`README.md`, `PRODUCT.md`) keep
the community and personal reasons; the paper states the same scope as a research gap with numbers.

## The framing the developer agreed to ("เอาตามนั้น", 2026-12-17)

1. **Target system.** Consumer PCs running local AI on a **dedicated GPU**: separate VRAM, system RAM over PCIe. This
   is the largest part of the local AI community. Unified-memory and specialised machines (RTX Spark, DGX Spark,
   Apple Mac machines) are out of the design target.
2. **The gap, stated as research.** Most KV-cache compression and offloading work is designed and measured on
   datacenter GPUs (A100/H100 with large HBM). Consumer GPUs with 8-16 GB of VRAM, where the KV cache competes with
   the weights for the same memory, are under-studied. (To be backed by the prior-art survey,
   [`2026-12-06-prior-art-dynamic-precision.md`](2026-12-06-prior-art-dynamic-precision.md): count the hardware each
   method reports on before this sentence goes into the paper.)
3. **The concrete problem.** A user on such a card either quantizes KV to `q4_0` and loses quality, or shortens the
   context. DKV's aim: `q8_0`-grade KV quality at about `q4_0`'s VRAM, or the same quality with VRAM freed for the
   weights.
4. **Not in the paper:** the business reason (local AI earns less, so it gets less attention) and "we are part of the
   community". Both stay in the README.

## Numbers for the introduction

**Computed** (not measured) KV cache size at 128K context (131,072 tokens), Llama-3.1-8B: 32 layers, 8 KV heads,
head dim 128 (`config.json` of `unsloth/Llama-3.1-8B-Instruct`, read 2026-12-17). Per token, K + V in f16 =
2 x 32 x 8 x 128 x 2 B = 128 KiB.

| KV type | bits per value | KV at 128K |
|---|---|---|
| f16 | 16 | 16.0 GiB |
| `q8_0` | 8.5 | 8.5 GiB |
| `q4_0` | 4.5 | 4.5 GiB |

So at 128K the f16 KV cache alone is larger than a 16 GB card, and `q8_0` KV plus 4-bit weights of the same model
do not fit an 8 or 12 GB card. Qwen3-8B (36 layers, 8 KV heads, head dim 128, `Qwen/Qwen3-8B` `config.json`, read
2026-12-17) is 12.5% larger (144 KiB per token).

**Size of the community (verified 2026-12-17 via the GitHub API):** `ggml-org/llama.cpp` 139,481 stars;
`ollama/ollama` 190,438 stars. Stars are a proxy for interest, not a user count; say so in the paper.

**Not yet verified (do not cite until checked):** the share of consumer GPUs by VRAM size (e.g. the Steam Hardware
Survey), and the 4-bit weight size of Llama-3.1-8B used above in prose (Q4_K_M GGUF file size).

---

## สรุปภาษาไทย

# แรงจูงใจใน paper: กรอบการเล่า (นักพัฒนา, 2026-12-17, #231)

สถานะ: LIVING บอกว่าบทนำของ paper จะเล่าเหตุผลที่ DKV มีอยู่อย่างไร เอกสารใน repo (`README.md`, `PRODUCT.md`) เก็บเหตุผล
เชิงชุมชนและเหตุผลส่วนตัวไว้ ส่วน paper เล่าขอบเขตเดียวกันในรูปช่องว่างของงานวิจัยพร้อมตัวเลข

## กรอบที่นักพัฒนาตกลง ("เอาตามนั้น", 2026-12-17)

1. **ระบบเป้าหมาย** Consumer PC ที่รัน Local AI บน **Dedicated GPU**: VRAM แยก และ RAM ของระบบผ่าน PCIe ซึ่งเป็นส่วนที่ใหญ่
   ที่สุดของวงการ Local AI เครื่อง Unified Memory และเครื่องเฉพาะทาง (RTX Spark, DGX Spark, เครื่อง Mac ต่าง ๆ) อยู่นอก
   เป้าหมายการออกแบบ
2. **ช่องว่าง เล่าแบบงานวิจัย** งานบีบอัดและ offload KV cache ส่วนใหญ่ออกแบบและวัดบน GPU ของ Data Center (A100/H100 ที่มี HBM
   มาก) ส่วน GPU ผู้บริโภคขนาด 8-16 GB ที่ KV cache ต้องแย่ง VRAM กับ weight ยังมีคนศึกษาน้อย (ต้องยืนยันด้วยการสำรวจ
   prior art, [`2026-12-06-prior-art-dynamic-precision.md`](2026-12-06-prior-art-dynamic-precision.md): นับว่าแต่ละวิธีรายงาน
   บน hardware อะไร ก่อนใส่ประโยคนี้ใน paper)
3. **ปัญหาที่จับต้องได้** ผู้ใช้การ์ดแบบนี้ต้องเลือกระหว่าง quantize KV เป็น `q4_0` แล้วเสียคุณภาพ หรือลดความยาว context
   เป้าหมายของ DKV: คุณภาพ KV ระดับ `q8_0` ที่ VRAM ประมาณ `q4_0` หรือคุณภาพเท่าเดิมแต่คืน VRAM ให้ weight
4. **ไม่ใส่ใน paper:** เหตุผลเชิงธุรกิจ (Local AI สร้างรายได้น้อยจึงได้รับความสนใจน้อย) และ "เราเป็นคนในวงการ" ทั้งสองข้อ
   อยู่ใน README

## ตัวเลขสำหรับบทนำ

ขนาด KV cache ที่ context 128K (131,072 token) ของ Llama-3.1-8B เป็นค่า **คำนวณ** (ไม่ได้วัด): 32 layer, 8 KV head,
head dim 128 (`config.json` ของ `unsloth/Llama-3.1-8B-Instruct`, อ่าน 2026-12-17) ต่อ token, K + V แบบ f16 =
2 x 32 x 8 x 128 x 2 B = 128 KiB

| ชนิด KV | bit ต่อค่า | KV ที่ 128K |
|---|---|---|
| f16 | 16 | 16.0 GiB |
| `q8_0` | 8.5 | 8.5 GiB |
| `q4_0` | 4.5 | 4.5 GiB |

ดังนั้นที่ 128K KV cache แบบ f16 อย่างเดียวก็ใหญ่กว่าการ์ด 16 GB แล้ว และ KV แบบ `q8_0` รวมกับ weight 4-bit ของโมเดลเดียวกัน
ใส่การ์ด 8 หรือ 12 GB ไม่ได้ Qwen3-8B (36 layer, 8 KV head, head dim 128, `config.json` ของ `Qwen/Qwen3-8B`, อ่าน
2026-12-17) ใหญ่กว่า 12.5% (144 KiB ต่อ token)

**ขนาดของชุมชน (ยืนยัน 2026-12-17 ผ่าน GitHub API):** `ggml-org/llama.cpp` 139,481 ดาว; `ollama/ollama` 190,438 ดาว
จำนวนดาวเป็นตัวแทนความสนใจ ไม่ใช่จำนวนผู้ใช้ ต้องเขียนแบบนี้ใน paper

**ยังไม่ได้ยืนยัน (ห้ามอ้างจนกว่าจะตรวจ):** สัดส่วน GPU ผู้บริโภคแยกตามขนาด VRAM (เช่น Steam Hardware Survey) และขนาด
weight 4-bit ของ Llama-3.1-8B ที่อ้างในข้อความข้างบน (ขนาดไฟล์ GGUF Q4_K_M)
