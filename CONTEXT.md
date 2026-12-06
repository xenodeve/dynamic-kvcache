<!-- lang:en -->
# Dynamic KVCache (DKV) System Context

## Language

> **Canonical glossary = `UBIQUITOUS_LANGUAGE.md`** (root). The terms below are a local
> quick-reference for this document; if they ever disagree, `UBIQUITOUS_LANGUAGE.md` wins.

**Page**:
A fixed block of 64 tokens of KV, stored and moved per layer across all KV heads (an
**All-KV-Head Layer Page**). The unit DKV scores, moves between tiers, and recalls. Not authoritative for anything about MIP's own state.
_Avoid_: block, chunk

**Demand Fetch**:
The blocking transfer of a page that **Axis 1** selected only after the layer's query existed, capped
at ≤ 8 pages / step / layer. Since RFC v2.4 it is one of two ways to serve such a miss: the other is **CPU Partial
Attention**, and a measured cutoff decides between them. **Speculative Prefetch** is the part DKV can hide.
_Avoid_: page fault, sync fetch

### Example dialogue

> **Dev A:** "We prefetch every page attention needs during the DeltaNet layers, right?"
> **Dev B:** "Only the ones known before layer ℓ — Axis 2 pins and predictions. Pages Axis 1 finds from `Q_t^(ℓ)` itself are a Demand Fetch, blocking, under the cap."

---

## Architecture as proposed — 2026-12-03

**Status: proposal.** Source: `docs/master-plan.md`. No engine is built, and nothing below is measured on one. The offline trace replay of Phase -1A passed on held-out (#121, 2026-12-06): the A16 design, a 3.5-bit VRAM shadow with 16-token refine units read from a `q8_0` copy on NVMe, has median KL 1.064× plain `q8_0` at 0.244 of bf16 VRAM (computed). Results are in `docs/benchmarks.md`.

### Scope

An inference-engine feature built around a **Model-Agnostic Adapter Contract** (Universal Core + 4 thin adapters auto-configured from GGUF/`config.json` + Zero-Setup uniform default; initial build target: `Strata-xeno` with Qwen3.5-4B NVFP4 on one GPU, ADR 0001), in the same layer as KV
quantization, the attention kernel and the PCIe DMA ring. It does not read or write model hidden
state and does not pass through MIP's token channel (on Hybrid models it invokes only the optional **Recurrent-State Checkpoint** hook at turn boundaries and rollback/fork points; No-op on Pure Transformers). MIP is a beneficiary: more concurrent slots and
longer context per card.

### Data flow

```
prefill  ─► Chunked Dense Prefill ─► per finished Page (P = 64 default; Phase -1 sweeps P ∈ {16, 32, 64}):
              Hybrid RoPE-Invariant Bound + Exact Rotation Slack (Post-QK-Norm / Pre-RoPE, Per-Channel INT8 Scale) + scalar v_max → Tier 0 Key Summary
              post-QK-Norm / pre-RoPE mean, rotated at mid-page (+ ln P outside softcap; Phase -1 Norm-Preserving / c_ℓ ablation) → Tier 0 Foveated Summary (K_mean, V_mean)
              detect Mid-Context Massive-Key Sinks (||K_i|| > κ · median) → pin in Tier 0 alongside System Sink
              Token-ID Direct N-gram Index (async CPU thread) → Tier 1 N-gram Inverted Index (+ Protected System Prompt Pin + Decaying Multi-Turn Goal Pin + Boundary Halo)
              page beyond Protected System Prompt + Sink + Mid-Context Sinks + Recent → async flush to Tier 1 / Tier 2; Hybrid models save Recurrent-State Checkpoint S_{turn_gen_start}
decode   ─► per step, per Full-Attention layer ℓ (MTP verify n_q > 1: Overlap-Aware Union Selection; CUDA-Graph-safe):
              Speculative Prefetch (hidden in DeltaNet layers) from Signal B (Token-ID N-gram Pin) + Hit-Rate-Gated Promotion
                (Signal A Proxy Query deferred to optional Phase 1.5; Signal C used for Phase 2 NVMe → RAM Pre-staging — see ERRATA DKV-03)
              Q_t^(ℓ) ─► atomic residency snapshot (Strict Partition Invariant) ─► Axis 1 vs Key Summary + Floor-Clamped Value-Norm-Aware (+ γ ln max(v_max/v̄, v_floor)) ─► Fixed Top-M (Zero-Setup uniform default, or Auto-Profile Pyramid Per-Layer Budget + Dense-Layer Floor / Retrieval-Head Per-KV-Head Budget)
              selected ∉ Delta-Page Ring Buffer (Tier 1 miss), by a measured cutoff:
                CPU Partial Attention (matching GPU softcap / YaRN mscale) on missed Pages (batched across n_q for MTP), in parallel with GPU ─► (O, m, l)
                  or Demand Fetch (≤ 8 pages); un-prestaged Tier 2 NVMe miss → Split Cold-Miss Policy
              Online Softmax Merge of GPU and CPU parts (Strict Partition Invariant: Foveated Summary masked for ALL exact Pages)
              KV-ECC Inline Check (v2.9, ~0 ns; v3.0 candidate): S1 ρ_coarse > τ_coarse OR S2 (Δ_logit < δ OR p_1 < τ_p1) ─► Fixed +M CPU Burst (≤ 2 hops) before emitting token (no correctness guarantee)
                sustained ρ_coarse > τ_coarse (S_dense steps) ─► Auto I-Frame Async Background Sweep (v3.0 candidate) on CPU DDR5 → Dynamic Superblock Probes (K_sb, V_sb, b_sb) scored live with Q_t (Query-Drift Guard cos < τ_drift; disjoint untouched superblocks; GPU stall unmeasured; round-robin in Multi-Slot)
              Hit-Rate-Gated Promotion: Page above θ_promote (or Signal B / MTP verify / KV-ECC hit) → async copy into its layer's slots
              exact attention over Protected System Prompt + Sink + Mid-Context Sinks + Recent + selected Pages; coarse attention over Foveated Summary (+ ln P / c_ℓ outside softcap) or Dynamic Superblock (K_sb, V_sb, b_sb)
turn-end ─► KV-ECC Patrol Scrubbing / Turn-Boundary Clean KV Refresh & Periodic Intra-Turn Scrubbing (every W_scrub tokens in long <think>, v2.8–v2.9; in v3.0 the intra-turn scrubbing is a candidate, the turn-boundary refresh is not): discard decode hidden states/KV for pos >= turn_gen_start (or last_scrub) → restore Hybrid Recurrent-State Checkpoint S (No-op on Pure Transformer) → Layer-0-to-L Chunked Dense Prefill from raw token_ids → overwrite Tier 1/2 with bit-exact Dense-Prefill KV
rollback ─► Epoch-Stamped Rollback (O(1), v2.7/v2.9): set n_valid_pages, bump page_gen[p] on fork overwrite (lazy trim), trim Recent Window, restore Hybrid Recurrent-State Checkpoint S_{T'} (No-op on Pure Transformer)
resume   ─► Session Map Snapshot (Tier 2, v2.6) ─► reload Tier 0 summaries + Tier 1 index ─► pre-warm hot Pages into Delta-Page Ring Buffer
              (optional opt-in: export Attention Hot-Page Map for external clients; never MIP's token channel)
```

### Truth hierarchy

```
Tier 2  NVMe        — durable full KV + Session Map Snapshot per session, under max_kv_ssd_gb
Tier 1  Host RAM    — full KV of active sessions; the source Delta Pages are copied from
Tier 0  VRAM        — Sink+Recent, Key Summaries, Delta-Page Ring Buffer copies of recalled Pages
```

### Constraints carried from mip-research (`README.md`)

KV rollback to an earlier position is required by MIP (design added in RFC v2.7 as **Epoch-Stamped Rollback**, awaiting implementation); results on DKV need a
parity gate or their own build label; gates use a paired sign test with a stop rule; every RFC
constant needs a source fixed before data. Tracked in `docs/OPEN-WORK-LEDGER.md`.
<!-- lang:end -->

<!-- lang:th -->
# Dynamic KVCache (DKV) System Context — ภาษาไทย

## ภาษา

> **คลังคำศัพท์หลัก = `UBIQUITOUS_LANGUAGE.md`** (ที่ root) คำด้านล่างเป็นตัวอ้างอิงเร็วสำหรับเอกสารนี้
> ถ้าขัดกันเมื่อไร ให้ยึด `UBIQUITOUS_LANGUAGE.md`

**Page**:
บล็อก KV ขนาดคงที่ 64 tokens เก็บและย้ายทีละชั้นครบทุก KV head (**All-KV-Head Layer Page**) เป็นหน่วยที่ DKV ให้คะแนน ย้ายระหว่างชั้นหน่วยความจำ และดึงกลับ ไม่ใช่แหล่งความจริงของสถานะใด ๆ ฝั่ง MIP
_ไม่ควรใช้_: block, chunk

**Demand Fetch**:
การโอนแบบ block ของหน้าที่ **Axis 1** เพิ่งเลือกได้หลังจาก query ของชั้นนั้นเกิดขึ้นแล้ว จำกัดไม่เกิน 8 หน้า / step / ชั้น ตั้งแต่ RFC v2.4 เป็นหนึ่งในสองวิธีรับมือกับ miss แบบนี้ อีกวิธีคือ **CPU Partial Attention** และจุดตัดที่วัดได้เป็นตัวเลือก ส่วนที่ DKV ซ่อนได้คือ **Speculative Prefetch**
_ไม่ควรใช้_: page fault, sync fetch

### ตัวอย่างบทสนทนา

> **Dev A:** "เรา prefetch ทุกหน้าที่ attention ต้องใช้ระหว่างชั้น DeltaNet ใช่ไหม"
> **Dev B:** "เฉพาะหน้าที่รู้ก่อนถึงชั้น ℓ คือ pin จาก Axis 2 กับหน้าที่คาดไว้ ส่วนหน้าที่ Axis 1 เจอจาก `Q_t^(ℓ)` เองเป็น Demand Fetch แบบ block ภายใต้เพดาน"

---

## สถาปัตยกรรมตามข้อเสนอ — 2026-12-03

**สถานะ: เป็นข้อเสนอ** ที่มา: `docs/master-plan.md` ยังไม่ได้สร้าง engine และยังไม่มีอะไรด้านล่างที่วัดบน engine การ replay trace แบบ offline ของ Phase -1A ผ่านบน held-out แล้ว (#121, 2026-12-06): ดีไซน์ A16 ซึ่งเก็บ shadow 3.5 bit ใน VRAM และอ่าน unit ละ 16 token จากสำเนา `q8_0` บน NVMe มี median KL เป็น 1.064 เท่าของ `q8_0` ล้วน ที่ VRAM 0.244 ของ bf16 (ค่าคำนวณ) ผลอยู่ใน `docs/benchmarks.md`

### ขอบเขต

เป็นฟีเจอร์ของ inference engine ที่ออกแบบด้วย **Model-Agnostic Adapter Contract** (Universal Core + 4 Thin Adapters อ่านค่าอัตโนมัติจาก GGUF/`config.json` + Zero-Setup uniform default; เป้าหมายการสร้างแรกคือ `Strata-xeno` ด้วย Qwen3.5-4B NVFP4 บนการ์ดใบเดียวตาม ADR 0001) อยู่ชั้นเดียวกับ KV quantization, attention kernel และ PCIe DMA ring ไม่อ่านหรือเขียน hidden state ของโมเดล และไม่ผ่าน token channel ของ MIP (บนโมเดล Hybrid เรียกใช้เฉพาะ optional hook **Recurrent-State Checkpoint** ณ ขอบเทิร์นและจุด rollback/fork; No-op บน Pure Transformer) ฝั่ง MIP ได้ประโยชน์คือ slot พร้อมกันมากขึ้นและ context ยาวขึ้นต่อการ์ด

### การไหลของข้อมูล

```
prefill  ─► Chunked Dense Prefill ─► ทุก Page ที่เสร็จ (P = 64 ค่าเริ่มต้น; Phase -1 sweep P ∈ {16, 32, 64}):
              Hybrid RoPE-Invariant Bound + Exact Rotation Slack (หลัง QK-Norm / ก่อน RoPE, Per-Channel INT8 Scale) + สเกลาร์ v_max → Key Summary ใน Tier 0
              ค่าเฉลี่ยหลัง QK-Norm / ก่อน RoPE หมุนที่กลางหน้า (+ ln P นอก softcap; แขน Phase -1 Norm-Preserving / c_ℓ) → Foveated Summary ใน Tier 0 (K_mean, V_mean)
              ตรวจจับ Mid-Context Massive-Key Sinks (||K_i|| > κ · median) → pin ลง Tier 0 คู่กับ System Sink
              Token-ID Direct N-gram Index (async CPU thread) → N-gram Inverted Index ใน Tier 1 (+ Protected System Prompt Pin + Decaying Multi-Turn Goal Pin + Boundary Halo)
              หน้าที่พ้น Protected System Prompt + Sink + Mid-Context Sinks + Recent → flush แบบ async ลง Tier 1 / Tier 2; โมเดล Hybrid บันทึก Recurrent-State Checkpoint S_{turn_gen_start}
decode   ─► ทุก step, ทุกชั้น Full Attention ℓ (MTP verify n_q > 1: Overlap-Aware Union Selection; รองรับ CUDA Graph):
              Speculative Prefetch (ซ่อนในชั้น DeltaNet) จาก Signal B (Token-ID N-gram Pin) + Hit-Rate-Gated Promotion
                (Signal A Proxy Query เลื่อนเป็น optional Phase 1.5; Signal C ใช้เฉพาะ Phase 2 NVMe → RAM Pre-staging — ดู ERRATA DKV-03)
              Q_t^(ℓ) ─► atomic residency snapshot (Strict Partition Invariant) ─► Axis 1 เทียบ Key Summary + Floor-Clamped Value-Norm-Aware (+ γ ln max(v_max/v̄, v_floor)) ─► Fixed Top-M (Zero-Setup uniform default หรือ Auto-Profile Pyramid Per-Layer Budget + Dense-Layer Floor / Retrieval-Head Per-KV-Head Budget)
              หน้าที่เลือกแต่ไม่อยู่ใน Delta-Page Ring Buffer (miss ใน Tier 1) ตามจุดตัดที่วัดได้:
                CPU Partial Attention (สูตร softcap / YaRN mscale ตรง GPU) บนหน้าที่ miss (batched ข้าม n_q สำหรับ MTP) ขนานกับ GPU ─► (O, m, l)
                  หรือ Demand Fetch (≤ 8 หน้า); miss ถึง Tier 2 NVMe ที่ไม่ได้ pre-stage → Split Cold-Miss Policy
              Online Softmax Merge ส่วน GPU กับ CPU (Strict Partition Invariant: mask Foveated Summary ของทุกหน้าแบบ Exact)
              KV-ECC Inline Check (v2.9, ~0 ns; ผู้สมัครใน v3.0): S1 ρ_coarse > τ_coarse หรือ S2 (Δ_logit < δ หรือ p_1 < τ_p1) ─► Fixed +M CPU Burst (≤ 2 hops) ก่อนปล่อย token (ไม่รับประกันว่าถูก)
                หาก ρ_coarse > τ_coarse ต่อเนื่อง (S_dense steps) ─► Auto I-Frame Async Background Sweep (ผู้สมัครใน v3.0) บน CPU DDR5 → Dynamic Superblock Probes (K_sb, V_sb, b_sb) คำนวณ Softmax จริงด้วย live Q_t (Query-Drift Guard cos < τ_drift; partition ขาดบน untouched superblocks; GPU stall ยังไม่ได้วัด; round-robin ใน Multi-Slot)
              Hit-Rate-Gated Promotion: หน้าที่เกิน θ_promote (หรือ Signal B / MTP verify / KV-ECC hit) → คัดลอกแบบ async เข้า slot ของชั้นนั้น
              attention แบบ exact บน Protected System Prompt + Sink + Mid-Context Sinks + Recent + Pages ที่เลือก; attention แบบหยาบบน Foveated Summary (+ ln P / c_ℓ นอก softcap) หรือ Dynamic Superblock (K_sb, V_sb, b_sb)
turn-end ─► KV-ECC Patrol Scrubbing / Turn-Boundary Clean KV Refresh & Periodic Intra-Turn Scrubbing (ทุก W_scrub tokens ใน <think> ยาว, v2.8–v2.9; ใน v3.0 การ scrub ภายในเทิร์นเป็นผู้สมัคร ส่วนการ refresh ตอนจบเทิร์นไม่ใช่): ทิ้ง decode hidden states/KV ของ pos >= turn_gen_start (หรือ last_scrub) → กู้คืน Hybrid Recurrent-State Checkpoint S (No-op บน Pure Transformer) → รัน Layer-0-to-L Chunked Dense Prefill ใหม่จาก raw token_ids → เขียนทับ Tier 1/2 ด้วย Exact Dense-Prefill KV
rollback ─► Epoch-Stamped Rollback (O(1), v2.7/v2.9): ตั้ง n_valid_pages, เพิ่ม page_gen[p] เมื่อ fork เขียนทับ (lazy trim), ตัดความยาว Recent Window, กู้คืน Hybrid Recurrent-State Checkpoint S_{T'} (No-op บน Pure Transformer)
resume   ─► Session Map Snapshot (Tier 2, v2.6) ─► โหลด summary กลับ Tier 0 + index กลับ Tier 1 ─► pre-warm หน้า hot เข้า Delta-Page Ring Buffer
              (ตัวเลือก opt-in: export Attention Hot-Page Map ให้ client ภายนอก ไม่ผ่าน token channel ของ MIP)
```

### ลำดับความจริงของข้อมูล

```
Tier 2  NVMe        — KV เต็มแบบถาวร + Session Map Snapshot ต่อ session ภายใต้ max_kv_ssd_gb
Tier 1  Host RAM    — KV เต็มของ session ที่ใช้งานอยู่ เป็นต้นทางที่ Delta Pages ถูกคัดลอกไป
Tier 0  VRAM        — Sink+Recent, Key Summary, สำเนาของ Pages ที่ดึงกลับมาใน Delta-Page Ring Buffer
```

### ข้อจำกัดที่มาจาก mip-research (`README.md`)

MIP ต้องย้อน KV กลับไปตำแหน่งก่อนหน้าได้ (RFC v2.7 เพิ่มแบบ **Epoch-Stamped Rollback** แล้ว รอสร้างจริง) ผลที่รันบน DKV ต้องผ่าน gate parity หรือติด label build ของตัวเอง gate ต้องใช้ sign test แบบจับคู่พร้อมกฎหยุด และค่าคงที่ทุกตัวใน RFC ต้องมีที่มาที่ตั้งไว้ก่อนเห็นข้อมูล ติดตามอยู่ใน `docs/OPEN-WORK-LEDGER.md`
<!-- lang:end -->
