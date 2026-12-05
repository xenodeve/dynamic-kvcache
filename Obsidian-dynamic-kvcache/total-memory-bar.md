---
name: total-memory-bar
description: a DKV design is worth it only with KL near q8 (E2), VRAM below q4, and VRAM+RAM about q8 or less
type: feedback
---

**Rule.** Judge every DKV design on three numbers together:
- KL vs dense q8_0 (E2): median ratio ≤ 1.5;
- `vram_frac` < 0.28125 (q4);
- `mem_total` = VRAM + RAM fractions of bf16 ≤ 0.60 (E2 is 0.53).

Beating q4 on KL alone is not the goal.

**Why.** The developer, 2026-12-05: A12 keeps a full q8_0 copy in RAM beside a 3.5-bit VRAM shadow (`mem_total` ≈ 0.80, more than q8_0 dense), for quality the developer put at roughly Q5-Q6 (measured: ≈ 0.55× q4's KL; never compared with E2). "อยากดัน KL ให้น้อยที่สุดเพื่อให้มันใช้งานได้จริงและคุ้มค่ากับ Memory รวม".

**How to apply.**
- Report `mem_total` and KL vs E2 for every arm.
- Remove redundancy before adding precision: a residual in RAM instead of a full copy (#113 Amendment 1, A20, `mem_total` ≈ 0.58).
- A design goes to plan G and held-out only after some arm meets the bar.
- Registered on #113 (comment 7425541644) and #114.

**KL as low as possible (#116).**
- Among arms that meet the bar, the lowest KL wins.
- A12's gap to q8 is the shadow error on Pages it did not refine. It is closed by better selection, a better shadow or a larger M (`docs/benchmarks.md`).

**Outcome (#121, held-out, 2026-12-06).** The bar is met with the refine copy on NVMe, where SSD is not memory:
- A12: KL/E2 1.338, `mem_total` 0.248.
- The design, A16 (C = 64): KL 1.126× E2S, `mem_total` 0.2525.

With the copy in RAM, no arm meets the bar.

Related: [[dkv-is-a-proposal]].
