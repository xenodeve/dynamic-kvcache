<!-- lang:en -->
# Ubiquitous Language

Canonical term glossary for Dynamic KVCache (DKV). When a term appears in **bold**, use it exactly
as written — in code identifiers, PR descriptions, issue titles, and conversation. Sources: `docs/master-plan.md` (RFC v2.9 — Lean Production Core + KV-ECC & Auto I-Frame Sweep) for
every definition, `docs/ERRATA.md` for superseded terms, `README.md` for the flagged doubts. These describe the **proposed** design; nothing is built.

## Memory

| Term | Definition | Aliases to avoid |
|------|-----------|-----------------|
| **Page** | A fixed block of `P = 64` tokens of KV. The unit that is scored, moved and recalled. The original KV is never deleted. | block, chunk (a prefill chunk of **Chunked Dense Prefill** is something else) |
| **All-KV-Head Layer Page** | The default storage and transfer granularity: one **Page** × every KV head of one layer. | head page |
| **Tier 0 (VRAM, Hot)** | Holds the **Sink + Recent Window**, the **Key Summary** and the **Foveated Summary** of every page, and the **Delta-Page Ring Buffer**. | GPU cache |
| **Tier 1 (Host RAM, Warm)** | Full-precision pages of active sessions plus the **N-gram Inverted Index**; feeds **Delta Pages** to VRAM over PCIe during decode. | CPU cache, swap |
| **Tier 2 (NVMe, Cold)** | Cold pages, high-concurrency slots and paused-session snapshots, under the `max_kv_ssd_gb` ceiling. Never read on every decode step. | disk cache |
| **Sink + Recent Window** | The system-sink tokens plus the most recent 2K–4K tokens, always resident in VRAM. | context window |
| **Key Summary** | Per page, per layer: `K_min` / `K_max` (INT8), the bounding box used by **Axis 1**. | page summary, centroid |
| **Delta Page** | A page selected this step that is not already in the **Delta-Page Ring Buffer**. | miss page |
| **Delta-Page Ring Buffer** | VRAM slots for recalled pages (e.g. 32–64 per layer). | page cache |
| **Foveated Summary** | One `(K_mean, V_mean)` per page, always in **Tier 0**: `K_mean` is the mean of the page's pre-RoPE keys rotated at the page's middle position, and its logit gets `+ ln(P)`. Gives attention a coarse view of every page it does not read exactly (RFC v2.3). | page centroid, summary token |

## Selection

| Term | Definition | Aliases to avoid |
|------|-----------|-----------------|
| **Dual-Axis Page Selection** | Choosing pages by **Axis 1** (≈75% of quota `M`) plus **Axis 2** (≤25% of `M`). | hybrid retrieval |
| **Axis 1 (Key Bounding-Box Scoring)** | GPU scoring of the current query against each page's **Key Summary**, per layer, Top-`M_sem`. After Quest. | semantic axis |
| **Axis 2 (N-gram Inverted Index)** | CPU index of rare/high-IDF n-grams that pins pages via a **Query Pin** and a **Window Pin**, ranked by `IDF × Score_page`. | keyword search, RAG |
| **Query Pin** | Turn-persistent: pages matching rare n-grams of the latest user query, pinned for the whole turn. | prompt pin |
| **Window Pin** | Sliding: pages matching entities/numbers from the last 64–128 tokens of `<think>` and the output. | recency pin |
| **GQA Group Score** | `max` over the query heads in one GQA group; groups are then combined by `sum` (default) or `max` (ablation arm). | head score |
| **Zero-RoPE-Shift Exactness** | A recalled page is the original KV from the same trajectory, so RoPE positions and causal context are unchanged; no recompute. | lossless (DKV is **lossy** overall) |

## Transfer

| Term | Definition | Aliases to avoid |
|------|-----------|-----------------|
| **Speculative Prefetch** | Path 1: non-blocking transfer of pages known or predicted before layer `ℓ` runs (Axis 2 pins, previous-step or proxy-query predictions). | prefetch (alone) |
| **Demand Fetch** | Path 2 option: blocking DMA of pages found only after `Q_t^(ℓ)` is computed, under a hard cap of ≤ 8 pages / step / layer. Since RFC v2.4 the alternative to **CPU Partial Attention** for a miss, chosen by a measured cutoff, not the only path. | sync fetch, page fault |
| **CPU Partial Attention** | Exact attention over the missed Pages, computed by the CPU in Host RAM in parallel with the GPU's resident Pages; returns `(O, m, l)`. Only `Q` and `(O, m, l)` cross PCIe (RFC v2.4). | CPU fallback, CPU offload |
| **Online Softmax Merge** | The exact log-sum-exp combine of partial attention results `(O, m, l)` from the GPU and the CPU, governed by the **Strict Partition Invariant** (RFC v2.4/v2.8). | softmax merge, LSE merge |
| **Strict Partition Invariant** | Per `(step, layer)`, every **Page** belongs to **exactly one** of `{GPU-exact, CPU-exact, DMA-exact, Coarse}`, snapshotted atomically when `Q` is issued; all exact sets (GPU, DMA, and CPU) mask their **Foveated Summary** before merge so no Page is double-counted (RFC v2.8). | double-count guard (alone) |
| **Hit-Rate-Gated Promotion** | Async copy of a Page into its layer's **Delta-Page Ring Buffer** slots only when its windowed hit rate passes `θ_promote` (or Signal B / MTP verify predicts continued use); one-off misses stay on **CPU Partial Attention**. Per-layer slot budgets, after Strata-xeno's `ExpertCache` (RFC v2.4/v2.8). | page promotion, caching |
| **Foveated Variance Correction** | *(Superseded in RFC v2.8 — see `docs/ERRATA.md` `DKV-01`.)* Former `K_var` second-order candidate, pruned due to six open math issues and superseded by **Hybrid RoPE-Invariant Bound**. | variance term, second-order summary |
| **Adaptive Mass-Threshold Selection** | *(Superseded in RFC v2.8 — see `docs/ERRATA.md` `DKV-02`.)* Former variable-size `Top-p Pages` candidate, pruned because dynamic page counts break captured CUDA Graphs in `Strata-xeno`; replaced by **Fixed 2-Level Budget**. | dynamic top-k, adaptive top-k |
| **Fixed 2-Level Budget** | CUDA-Graph-safe selection quota: fixed `Top-M` on normal steps, plus a fixed `+M` **CPU Burst** (`2M` total, GPU CUDA Graph shape unchanged) when **Uncertainty-Gated Burst** triggers (`logit_1 - logit_2 < δ`) (RFC v2.8). | adaptive top-k, dynamic budget |
| **CPU Burst** | **CPU Partial Attention** for the extra fixed `+M` **Pages** selected on an **Uncertainty-Gated Burst** step beyond the **Delta-Page Ring Buffer** quota, merged by **Online Softmax Merge**; the Ring Buffer and CUDA Graph shapes do not change (RFC v2.5/v2.8). | overflow pages, spill |
| **Proxy Query** | *(Superseded from v1 Core in RFC v2.8 — deferred to optional Phase 1.5; see `docs/ERRATA.md` `DKV-03`.)* Former Signal A of **Speculative Prefetch**; redundant in v1 once **CPU Partial Attention** serves misses without blocking the GPU. | early query, predicted Q |
| **Chunked Dense Prefill** | Prefill in 2K–4K-token chunks with dense attention over all earlier pages, streaming finished pages out to Tier 1/2. | streaming prefill |
| **Turn-Boundary Clean KV Refresh** | **KV-ECC** Stage 2 (Patrol Scrubbing): at turn end (or fused with next prefill), discards decode-time hidden states and KV for `pos >= turn_gen_start` and runs a fresh Layer-0-to-Layer-L **Chunked Dense Prefill** from raw `token_ids` against the exact Dense prefix (`0 .. turn_gen_start - 1`), writing bit-exact Dense-Prefill KV for the committed token sequence into Tier 1/2 (zero KV-state pollution across turns) (RFC v2.8–v2.9). | full re-prefill, cache rebuild |
| **Boundary Halo** | `+1` adjacent-page pinning for **Axis 2**: when a matched n-gram spans a 64-token page edge or lies within `h_halo` tokens of a boundary (`h_halo` swept in Phase -1, not fixed beforehand), both `(p, p+1)` are pinned to eliminate fixed-boundary phase sensitivity (RFC v2.8). | overlap page, sliding page |
| **Session Map Snapshot** | Per-session metadata saved beside the **Tier 2** NVMe snapshot after a turn or on pause (hot-page residency map, windowed hit-rate state, **Key Summary**, **Foveated Summary**, **N-gram Inverted Index**), reloaded on resume to pre-warm the **Delta-Page Ring Buffer** without rebuilding summaries or indexes (RFC v2.6). | cache dump, checkpoint map |
| **Attention Hot-Page Map** | Optional, opt-in engine telemetry listing the highest-weight **Pages** / token ranges from the last decode turn for external clients or agents (append-only if fed back to a prompt, so prefix KV stays intact; never injected into MIP's token channel) (RFC v2.6). | attention dump, hidden-state export |
| **Hybrid RoPE-Invariant Bound** | **Key Summary** splitting RoPE channels into low-frequency Pre-RoPE `[K_min, K_max]` (query rotated back by `pos_mid`, plus **Exact Rotation Slack** $+2\sin(\tfrac{\alpha_j}{2})\|q_{\text{pair}}\|_2 r_{p,j}$) and high-frequency per-pair **Max Radial Norm** `r_max` (exact Cauchy-Schwarz upper bound), plus channel DC-centering before INT8 quantization (RFC v2.7/v2.8). | RoPE box, radial key |
| **Retrieval-Head Calibration** | Zero-training offline pass classifying KV-head groups into Retrieval vs Streaming groups so **Delta-Page Ring Buffer** and `Top-M` quotas protect specialized retrieval heads; paired with a **Per-KV-Head Page** ablation in Phase -1 (RFC v2.7). | head pruning, head weighting |
| **Uncertainty-Gated Burst** | Triggering a **CPU Burst** expansion only on high-uncertainty decode steps where Top-1 vs Top-2 logit margin `< δ` to curb autoregressive error compounding in long reasoning; `δ` is swept in Phase -1/0, not fixed beforehand (RFC v2.7). | entropy burst, confidence gate |
| **Overlap-Aware Union Selection** | Speculative verification (`n_q > 1`) strategy combining draft queries into one bounded union page set (`M_union`) served by batched **CPU Partial Attention** (amortizing Host RAM reads across `n_q` queries) and feeding verified attention back to **Hit-Rate-Gated Promotion** (RFC v2.7). | multi-query top-k, draft union |
| **Epoch-Stamped Rollback** | `O(1)` KV rollback from `T → T'` via valid-page horizon (`n_valid_pages`), Recent-Window boundary trimming, per-page generation counter `page_gen[page_id]` (incremented on fork overwrite) with `(page_id, gen)` append-only N-gram postings filtered on lookup (`page_id < n_valid_pages && gen == page_gen[page_id]`) + lazy trim, and a Recent-Window scratch buffer for uncommitted drafts (RFC v2.7). | cache rewind, metadata delete |
| **NVMe Pre-staging & Split Cold-Miss Policy** | Async read of rising cold **Pages** from **Tier 2** NVMe into **Tier 1** Host RAM (`k_prestage`); for an un-prestaged NVMe miss, Axis 1 semantic misses use a 1-step **Foveated Summary** fallback + async load while Axis 2 N-gram Pin or high-spike misses use a sync NVMe read (RFC v2.7). | SSD prefetch, cold fallback |
| **Token-ID Direct N-gram Index** | Computing 2-gram/3-gram hashes directly on `uint32_t token_id` (no detokenization) with precomputed subword-rarity IDF on a lock-free async CPU thread during **Chunked Dense Prefill** (RFC v2.7). | text n-gram, sync indexing |
| **KV-ECC** | Unified single-mode auto error-correcting KV loop modeled after ECC RAM (SECDED + Patrol Scrubbing): checks **Coarse-Mass Leak Ratio** (`S1: ρ_coarse`) and logit margin (`S2: Δ_logit`) every step → triggers inline **Fixed `+M` CPU Burst** (up to 2 hops) *before* token emission when either fires → runs **Turn-Boundary Clean KV Refresh** as background patrol scrubbing (RFC v2.9). | error recovery mode, fallback mode |
| **Coarse-Mass Leak Ratio** | `ρ_coarse = max_ℓ Z_coarse^(ℓ) / (Z_exact^(ℓ) + Z_coarse^(ℓ))`, computed at ~0 ns from **Online Softmax Merge** denominators; **KV-ECC** Syndrome S1 detecting *confidently-wrong* omissions where attention weight leaks into blurry **Foveated Summary** pages even at high logit margin (`τ_coarse` swept in Phase -1, not fixed beforehand) (RFC v2.9). | coarse ratio, foveated weight |
| **Auto I-Frame Async Background Sweep** | Dense Global Synthesis mitigation inspired by H.264 I-Frame + 3D dynamic light probes: when **KV-ECC** detects sustained `ρ_coarse > τ_coarse` (`S_dense` steps), CPU asynchronously sweeps cold pages in **Tier 1** Host RAM (full precision or **KV-Mipmap `LOD 3`**) to extract attention-weighted **Dynamic Superblock Probes `(K_sb, V_sb, b_sb)`** (`b_sb = ln Σ e^{Q_{t0}·K_i} - Q_{t0}·K_sb`, exact at `Q_t = Q_{t0}`), scored on GPU with live exact `Q_t` (0 ms GPU stall, Query-Drift Guard `cos(Q_t, Q_{t0}) < τ_drift`, exact disjoint partition on untouched superblocks, round-robin 1 slot under Multi-Slot) (RFC v2.9). | background full KV, dense mode |
| **KV-Mipmap (`LOD 3`)** | Optional `P = 8` token summary pyramid in **Tier 1** Host RAM (+12.5% RAM, 0 VRAM), 8× smaller than full KV, enabling faster **Auto I-Frame Async Background Sweep** on 32B+ models or Multi-Slot workloads (RFC v2.9). | RAM summary, low-res KV |

## Validation

| Term | Definition | Aliases to avoid |
|------|-----------|-----------------|
| **Phase -1** | Offline Q/K/V trace replay with reference outputs/logits (Hugging Face `transformers`, MATH-500 / DeepMind trajectories with thinking > 8K tokens; see `docs/ERRATA.md` `DKV-04`), before any CUDA kernel. | prototype, PoC |
| **Full Dense KV** | The control arm: every page in VRAM, no selection. | baseline (the RFC's baseline arm is Uniform INT4 KV) |
| **Temporal Page Reuse** | Share of pages selected at step `t` that were also selected at `t-1`. Phase -1 gate: ≥ 85%. | hit rate (that is the **Delta-Page Ring Buffer** hit rate) |
| **right→wrong** | Answers correct under **Full Dense KV** and wrong under DKV, on MATH-500 / DeepMind. | regression count |

## Relationships

- A **Page** has one **Key Summary** per layer, held in **Tier 0**. Its full KV is never deleted: it is held in **Tier 1** or **Tier 2**, and a recalled copy sits in the **Delta-Page Ring Buffer**.
- **Axis 2** pins feed **Speculative Prefetch**; **Axis 1** misses become **Delta Pages** fetched by **Demand Fetch**.

## Flagged ambiguities

- **"lossless" vs "near-lossless"**: DKV claims near-lossless on fact/needle recall, multi-hop QA and long reasoning only. It is lossy on dense global synthesis. Only **Zero-RoPE-Shift Exactness** is exact.
- **"measured" figures in the RFC**: "~21.5 KB/token measured" has no record yet (`README.md`). Say "RFC figure", not "measured".
<!-- lang:end -->

<!-- lang:th -->
# Ubiquitous Language — คำศัพท์มาตรฐาน

คลังคำศัพท์หลักของ Dynamic KVCache (DKV) คำที่เป็น**ตัวหนา**ให้ใช้ตามที่เขียนไว้ทุกตัวอักษร ทั้งในชื่อในโค้ด คำอธิบาย PR ชื่อ issue และการคุยกัน ที่มาของทุกนิยามคือ `docs/master-plan.md` (RFC v2.9 — Lean Production Core + KV-ECC & Auto I-Frame Sweep) รายการที่ถูก superseded อยู่ใน `docs/ERRATA.md` ส่วนข้อสงสัยที่ระบุไว้มาจาก `README.md` ทั้งหมดนี้อธิบายการออกแบบที่**เสนอไว้** ยังไม่มีอะไรสร้างจริง

## หน่วยความจำ

| คำ | นิยาม | คำที่ไม่ควรใช้ |
|------|-----------|-----------------|
| **Page** | บล็อก KV ขนาดคงที่ `P = 64` tokens เป็นหน่วยที่ถูกให้คะแนน ย้าย และดึงกลับ KV ต้นฉบับไม่ถูกลบทิ้ง | block, chunk (prefill chunk ของ **Chunked Dense Prefill** เป็นคนละอย่าง) |
| **All-KV-Head Layer Page** | หน่วยเก็บและโอนข้อมูลค่าเริ่มต้น: หนึ่ง **Page** × ทุก KV head ของหนึ่งชั้น | head page |
| **Tier 0 (VRAM, Hot)** | เก็บ **Sink + Recent Window**, **Key Summary** และ **Foveated Summary** ของทุกหน้า และ **Delta-Page Ring Buffer** | GPU cache |
| **Tier 1 (Host RAM, Warm)** | หน้าความละเอียดเต็มของ session ที่ใช้งานอยู่ และ **N-gram Inverted Index** ส่ง **Delta Pages** เข้า VRAM ผ่าน PCIe ระหว่าง decode | CPU cache, swap |
| **Tier 2 (NVMe, Cold)** | หน้าเย็น, slot ของงาน concurrency สูง และ snapshot ของ session ที่หยุดไว้ ภายใต้เพดาน `max_kv_ssd_gb` ไม่ถูกอ่านทุก step ของ decode | disk cache |
| **Sink + Recent Window** | token sink ของระบบ กับ 2K–4K tokens ล่าสุด อยู่ใน VRAM ตลอด | context window |
| **Key Summary** | ต่อหน้า ต่อชั้น: `K_min` / `K_max` (INT8) คือ bounding box ที่ **Axis 1** ใช้ | page summary, centroid |
| **Delta Page** | หน้าที่ถูกเลือกใน step นี้ แต่ยังไม่อยู่ใน **Delta-Page Ring Buffer** | miss page |
| **Delta-Page Ring Buffer** | ช่องใน VRAM สำหรับหน้าที่ดึงกลับมา (เช่น 32–64 หน้าต่อชั้น) | page cache |
| **Foveated Summary** | `(K_mean, V_mean)` หน้าละหนึ่งชุด อยู่ใน **Tier 0** ตลอด `K_mean` คือค่าเฉลี่ยของ key ก่อน RoPE ในหน้า แล้วหมุนที่ตำแหน่งกลางหน้า และ logit ของมันบวก `+ ln(P)` ทำให้ attention เห็นภาพรวมหยาบของทุกหน้าที่ไม่ได้อ่านแบบละเอียด (RFC v2.3) | page centroid, summary token |

## การเลือกหน้า

| คำ | นิยาม | คำที่ไม่ควรใช้ |
|------|-----------|-----------------|
| **Dual-Axis Page Selection** | เลือกหน้าด้วย **Axis 1** (ราว 75% ของโควตา `M`) บวก **Axis 2** (ไม่เกิน 25% ของ `M`) | hybrid retrieval |
| **Axis 1 (Key Bounding-Box Scoring)** | ให้คะแนนบน GPU ระหว่าง query ปัจจุบันกับ **Key Summary** ของแต่ละหน้า ต่อชั้น เอา Top-`M_sem` ต่อยอดจาก Quest | semantic axis |
| **Axis 2 (N-gram Inverted Index)** | index บน CPU ของ n-gram ที่หายาก/IDF สูง ใช้ pin หน้าผ่าน **Query Pin** และ **Window Pin** จัดอันดับด้วย `IDF × Score_page` | keyword search, RAG |
| **Query Pin** | ค้างตลอดเทิร์น: หน้าที่ match n-gram หายากของคำถามล่าสุดของผู้ใช้ pin ไว้ทั้งเทิร์น | prompt pin |
| **Window Pin** | เลื่อนตาม: หน้าที่ match เอนทิตีหรือตัวเลขจาก 64–128 tokens ล่าสุดของ `<think>` และคำตอบ | recency pin |
| **GQA Group Score** | `max` ข้าม query heads ในกลุ่ม GQA เดียวกัน แล้วรวมข้ามกลุ่มด้วย `sum` (ค่าเริ่มต้น) หรือ `max` (แขนทดลองเทียบ) | head score |
| **Zero-RoPE-Shift Exactness** | หน้าที่ดึงกลับคือ KV ต้นฉบับจาก trajectory เดิม ตำแหน่ง RoPE และ causal context จึงไม่เปลี่ยน ไม่ต้องคำนวณใหม่ | lossless (โดยรวม DKV เป็นแบบ **lossy**) |

## การโอนข้อมูล

| คำ | นิยาม | คำที่ไม่ควรใช้ |
|------|-----------|-----------------|
| **Speculative Prefetch** | เส้นทาง 1: โอนแบบไม่ block สำหรับหน้าที่รู้หรือคาดได้ก่อนชั้น `ℓ` ทำงาน (pin จาก Axis 2, การคาดจาก step ก่อนหรือจาก proxy query) | prefetch (คำเดียว) |
| **Demand Fetch** | ทางเลือกในเส้นทาง 2: DMA แบบ block สำหรับหน้าที่เพิ่งรู้หลังคำนวณ `Q_t^(ℓ)` เสร็จ ภายใต้เพดาน ≤ 8 หน้า / step / ชั้น ตั้งแต่ RFC v2.4 เป็นทางเลือกเทียบกับ **CPU Partial Attention** เมื่อเกิด miss โดยเลือกตามจุดตัดที่วัดได้ ไม่ใช่ทางเดียว | sync fetch, page fault |
| **CPU Partial Attention** | attention แบบ exact บน Pages ที่ miss คำนวณโดย CPU ใน Host RAM ขนานกับที่ GPU คำนวณ Pages ที่อยู่ใน VRAM ได้ผลเป็น `(O, m, l)` ข้าม PCIe แค่ `Q` และ `(O, m, l)` (RFC v2.4) | CPU fallback, CPU offload |
| **Online Softmax Merge** | การรวมผล partial attention `(O, m, l)` ของ GPU กับ CPU แบบ log-sum-exp ที่ได้ค่าตรงเป๊ะ ภายใต้ **Strict Partition Invariant** (RFC v2.4/v2.8) | softmax merge, LSE merge |
| **Strict Partition Invariant** | ต่อ `(step, layer)` ทุก **Page** อยู่ได้**เพียงชุดเดียว**จาก `{GPU-exact, CPU-exact, DMA-exact, Coarse}` โดย snapshot residency แบบ atomic ตอนออก `Q` และทุกชุด exact (ทั้ง GPU, DMA และ CPU) ต้อง mask **Foveated Summary** ของตัวเองทิ้งก่อนรวม เพื่อไม่ให้นับซ้ำ (RFC v2.8) | double-count guard (คำเดียว) |
| **Hit-Rate-Gated Promotion** | การคัดลอก Page แบบ async เข้า slot ของ **Delta-Page Ring Buffer** ของชั้นนั้น เฉพาะเมื่อ hit rate ตามช่วงเวลาเกิน `θ_promote` (หรือ Signal B / MTP verify คาดว่าจะใช้ต่อ) ส่วนหน้าที่ miss ครั้งคราวคงอยู่กับ **CPU Partial Attention** มีโควตา slot ต่อชั้น ตามแนว `ExpertCache` ของ Strata-xeno (RFC v2.4/v2.8) | page promotion, caching |
| **Foveated Variance Correction** | *(ถูก superseded ใน RFC v2.8 — ดู `docs/ERRATA.md` `DKV-01`)* ตัวเลือก `K_var` เดิม ตัดออกเพราะมีปมคณิตศาสตร์ค้าง 6 ข้อ และแทนที่ด้วย **Hybrid RoPE-Invariant Bound** | variance term, second-order summary |
| **Adaptive Mass-Threshold Selection** | *(ถูก superseded ใน RFC v2.8 — ดู `docs/ERRATA.md` `DKV-02`)* ตัวเลือก `Top-p Pages` แบบจำนวนหน้าไม่คงที่ ตัดออกเพราะทำให้ Captured CUDA Graph ใน `Strata-xeno` พัง แทนที่ด้วย **Fixed 2-Level Budget** | dynamic top-k, adaptive top-k |
| **Fixed 2-Level Budget** | โควตาการเลือกหน้าที่รองรับ CUDA Graph 100%: ใช้ `Top-M` คงที่ใน step ปกติ และเพิ่ม `+M` คงที่เข้า **CPU Burst** (รวม `2M` โดยไม่เปลี่ยนรูปร่าง GPU CUDA Graph) เมื่อ **Uncertainty-Gated Burst** ทำงาน (`logit_1 - logit_2 < δ`) (RFC v2.8) | adaptive top-k, dynamic budget |
| **CPU Burst** | **CPU Partial Attention** สำหรับ `+M` **Pages** คงที่ที่เลือกเพิ่มใน step ของ **Uncertainty-Gated Burst** เกินโควตา **Delta-Page Ring Buffer** แล้วรวมด้วย **Online Softmax Merge** โดยไม่เปลี่ยนขนาด Ring Buffer หรือ CUDA Graph (RFC v2.5/v2.8) | overflow pages, spill |
| **Proxy Query** | *(ถูก superseded จาก v1 Core ใน RFC v2.8 — เลื่อนเป็น optional Phase 1.5; ดู `docs/ERRATA.md` `DKV-03`)* อดีต Signal A ของ **Speculative Prefetch** ซึ่งซ้ำซ้อนใน v1 เมื่อ **CPU Partial Attention** เสิร์ฟ miss โดยไม่ block GPU แล้ว | early query, predicted Q |
| **Chunked Dense Prefill** | prefill ทีละ chunk 2K–4K tokens ด้วย dense attention ข้ามทุกหน้าก่อนหน้า แล้วทยอยส่งหน้าที่เสร็จลง Tier 1/2 | streaming prefill |
| **Turn-Boundary Clean KV Refresh** | **KV-ECC** Stage 2 (Patrol Scrubbing): เมื่อจบเทิร์น (หรือรวมกับ prefill ถัดไป) ทิ้ง decode-time hidden states และ KV ของ `pos >= turn_gen_start` แล้วรัน **Chunked Dense Prefill** ใหม่ตั้งแต่ Layer 0 ถึง Layer L จาก raw `token_ids` เทียบกับ Exact Dense Prefix (`0 .. turn_gen_start - 1`) ได้ Exact Dense-Prefill KV 100% สำหรับลำดับ token ที่ commit แล้วลง Tier 1/2 (ไม่มี KV-state pollution ข้ามเทิร์น) (RFC v2.8–v2.9) | full re-prefill, cache rebuild |
| **Boundary Halo** | การ pin หน้าติดกัน `+1` สำหรับ **Axis 2**: เมื่อ n-gram ที่ match พาดขอบหน้า 64 tokens หรือห่างขอบภายในระยะ `h_halo` tokens (`h_halo` sweep ใน Phase -1 ไม่ล็อกล่วงหน้า) ให้ pin ทั้ง `(p, p+1)` คู่กัน เพื่อปิดปัญหา phase sensitivity ตรงขอบหน้า (RFC v2.8) | overlap page, sliding page |
| **Session Map Snapshot** | metadata ต่อ session ที่บันทึกคู่กับ snapshot บน **Tier 2** NVMe หลังจบเทิร์นหรือเมื่อ pause (hot-page residency map, สถานะ windowed hit-rate, **Key Summary**, **Foveated Summary**, **N-gram Inverted Index**) เพื่อโหลดกลับตอน resume และ pre-warm **Delta-Page Ring Buffer** โดยไม่ต้องสร้าง summary หรือ index ใหม่ (RFC v2.6) | cache dump, checkpoint map |
| **Attention Hot-Page Map** | telemetry แบบ opt-in จาก engine ที่ระบุ **Pages** / ช่วง token ที่ attention ให้น้ำหนักสูงสุดในเทิร์นล่าสุด สำหรับ client หรือ agent ภายนอก (หากนำไปเติมใน prompt ต้องต่อท้ายแบบ append-only เพื่อไม่ให้ prefix KV พัง และไม่เคยแทรกเข้า token channel ของ MIP) (RFC v2.6) | attention dump, hidden-state export |
| **Hybrid RoPE-Invariant Bound** | **Key Summary** ที่แยกมิติ RoPE เป็นความถี่ต่ำแบบ Pre-RoPE `[K_min, K_max]` (หมุน query กลับด้วย `pos_mid` บวก **Exact Rotation Slack** $+2\sin(\tfrac{\alpha_j}{2})\|q_{\text{pair}}\|_2 r_{p,j}$) และความถี่สูงแบบ **Max Radial Norm** `r_max` ต่อคู่ RoPE (exact Cauchy-Schwarz upper bound) บวก channel DC-centering ก่อน INT8 (RFC v2.7/v2.8) | RoPE box, radial key |
| **Retrieval-Head Calibration** | การปรับเทียบแบบ Zero-Training ครั้งเดียวเพื่อแยกกลุ่ม KV-head เป็น Retrieval vs Streaming เพื่อโอนโควตา **Delta-Page Ring Buffer** และ `Top-M` ไปปกป้อง retrieval heads พร้อมแขน ablation แบบ **Per-KV-Head Page** ใน Phase -1 (RFC v2.7) | head pruning, head weighting |
| **Uncertainty-Gated Burst** | การเปิด **CPU Burst** เฉพาะ decode step ที่โมเดลลังเล (`logit_1 - logit_2 < δ`) เพื่อลด error compounding ในการคิดยาว โดย sweep ค่า `δ` ใน Phase -1/0 ไม่ล็อกล่วงหน้า (RFC v2.7) | entropy burst, confidence gate |
| **Overlap-Aware Union Selection** | กลยุทธ์สำหรับ speculative verification (`n_q > 1`) ที่รวม draft queries เป็นชุดหน้า union เดียวภายใต้เพดาน `M_union` เสิร์ฟด้วย **CPU Partial Attention** แบบ batched (แชร์การอ่าน Host RAM ข้าม `n_q` queries) และป้อนผลกลับเข้า **Hit-Rate-Gated Promotion** (RFC v2.7) | multi-query top-k, draft union |
| **Epoch-Stamped Rollback** | การย้อน KV แบบ `O(1)` จาก `T → T'` ด้วย valid-page horizon (`n_valid_pages`), การตัดหน้าขอบใน Recent Window, ตัวนับ generation ต่อหน้า `page_gen[page_id]` (เพิ่มเมื่อ fork เขียนทับ) คู่กับ posting list แบบ `(page_id, gen)` ที่กรองตอน lookup (`page_id < n_valid_pages && gen == page_gen[page_id]`) + lazy trim และ scratch buffer ใน Recent Window สำหรับ draft ที่ยังไม่ถูก accept (RFC v2.7) | cache rewind, metadata delete |
| **NVMe Pre-staging & Split Cold-Miss Policy** | การสั่งอ่าน **Pages** หน้าเย็นที่คะแนนเริ่มไต่ขึ้นแบบ async จาก **Tier 2** NVMe มารอใน **Tier 1** Host RAM (`k_prestage`) และเมื่อเกิด miss ถึง NVMe โดยไม่ได้ pre-stage ไว้ Axis 1 semantic miss ใช้ **Foveated Summary** แทน 1 step + async read ส่วน Axis 2 N-gram Pin หรือ high-spike miss ใช้ sync NVMe read (RFC v2.7) | SSD prefetch, cold fallback |
| **Token-ID Direct N-gram Index** | การคำนวณ 2-gram/3-gram hash บน `uint32_t token_id` ตรงๆ (ไม่ detokenize) ร่วมกับ static subword-rarity IDF บน background CPU thread แบบ lock-free async ระหว่าง **Chunked Dense Prefill** (RFC v2.7) | text n-gram, sync indexing |
| **KV-ECC** | กรอบตรวจและแก้ error แบบอัตโนมัติในโหมดเดียวตามแนวคิด ECC RAM (SECDED + Patrol Scrubbing): ตรวจ **Coarse-Mass Leak Ratio** (`S1: ρ_coarse`) และ logit margin (`S2: Δ_logit`) ทุก step → ยิง **Fixed `+M` CPU Burst** แบบ inline (สูงสุด 2 hops) *ก่อน* ปล่อย token เมื่อสัญญาณใดติด → ทำ **Turn-Boundary Clean KV Refresh** เป็น patrol scrubbing พื้นหลัง (RFC v2.9) | error recovery mode, fallback mode |
| **Coarse-Mass Leak Ratio** | `ρ_coarse = max_ℓ Z_coarse^(ℓ) / (Z_exact^(ℓ) + Z_coarse^(ℓ))` คำนวณฟรี (~0 ns) จากตัวหารของ **Online Softmax Merge** เป็น Syndrome S1 ของ **KV-ECC** เพื่อจับกรณี *มั่นใจในคำตอบที่ผิด* เมื่อน้ำหนัก attention รั่วไปกองที่หน้า **Foveated Summary** แม้ logit margin สูง (`τ_coarse` sweep ใน Phase -1 ไม่ล็อกล่วงหน้า) (RFC v2.9) | coarse ratio, foveated weight |
| **Auto I-Frame Async Background Sweep** | กลไกแก้ทาง Dense Global Synthesis ตามแนวคิด H.264 I-Frame + 3D Dynamic Light Probes: เมื่อ **KV-ECC** พบ `ρ_coarse > τ_coarse` ต่อเนื่อง (`S_dense` steps) CPU กวาดหน้าเย็นใน **Tier 1** Host RAM แบบ async (ความละเอียดเต็มหรือ **KV-Mipmap `LOD 3`**) สกัด **Dynamic Superblock Probes `(K_sb, V_sb, b_sb)`** (`b_sb = ln Σ e^{Q_{t0}·K_i} - Q_{t0}·K_sb`, ตรงเป๊ะที่ `Q_t = Q_{t0}`) ให้ GPU คำนวณ Softmax ด้วย live exact `Q_t` (0 ms GPU stall, Query-Drift Guard `cos(Q_t, Q_{t0}) < τ_drift`, partition ขาด 100% บน untouched superblocks, คิว round-robin ทีละ 1 slot ใน Multi-Slot) (RFC v2.9) | background full KV, dense mode |
| **KV-Mipmap (`LOD 3`)** | ทางเลือกเก็บ summary ระดับ `P = 8` tokens ใน **Tier 1** Host RAM (+12.5% RAM, 0 VRAM) ที่เล็กกว่า KV เต็ม 8× เพื่อเร่งความเร็ว **Auto I-Frame Async Background Sweep** บนโมเดล 32B+ หรือ Multi-Slot (RFC v2.9) | RAM summary, low-res KV |

## การตรวจสอบ

| คำ | นิยาม | คำที่ไม่ควรใช้ |
|------|-----------|-----------------|
| **Phase -1** | replay trace ของ Q/K/V พร้อม reference outputs/logits แบบ offline (Hugging Face `transformers`, trajectory ของ MATH-500 / DeepMind ที่ thinking ยาวเกิน 8K tokens; ดู `docs/ERRATA.md` `DKV-04`) ก่อนเขียน CUDA kernel ใด ๆ | prototype, PoC |
| **Full Dense KV** | แขนควบคุม: ทุกหน้าอยู่ใน VRAM ไม่มีการเลือก | baseline (แขน baseline ของ RFC คือ Uniform INT4 KV) |
| **Temporal Page Reuse** | สัดส่วนหน้าที่ถูกเลือกใน step `t` ที่ถูกเลือกใน `t-1` ด้วย เกณฑ์ผ่าน Phase -1: ≥ 85% | hit rate (นั่นคือ hit rate ของ **Delta-Page Ring Buffer**) |
| **right→wrong** | คำตอบที่ถูกภายใต้ **Full Dense KV** แต่ผิดภายใต้ DKV บน MATH-500 / DeepMind | regression count |

## ความสัมพันธ์

- **Page** หนึ่งมี **Key Summary** หนึ่งชุดต่อชั้น เก็บอยู่ใน **Tier 0** ส่วน KV เต็มของมันไม่ถูกลบ เก็บอยู่ใน **Tier 1** หรือ **Tier 2** และสำเนาที่ถูกดึงกลับอยู่ใน **Delta-Page Ring Buffer**
- pin จาก **Axis 2** ป้อนให้ **Speculative Prefetch** ส่วนหน้าที่ **Axis 1** คาดพลาดกลายเป็น **Delta Pages** ที่ดึงด้วย **Demand Fetch**

## จุดที่กำกวม

- **"lossless" กับ "near-lossless"**: DKV อ้างว่าแทบไม่เสียความแม่นยำเฉพาะงานดึงข้อเท็จจริง/needle, multi-hop QA และการคิดยาว ส่วนงานสรุปทั้งเอกสารแบบ dense ยังเสียอยู่ มีแค่ **Zero-RoPE-Shift Exactness** ที่ตรงเป๊ะ
- **ตัวเลข "วัดได้จริง" ใน RFC**: "~21.5 KB/token ที่วัดได้" ยังไม่มี record (`README.md`) ให้เรียกว่า "ตัวเลขใน RFC" ไม่ใช่ "วัดแล้ว"
<!-- lang:end -->
