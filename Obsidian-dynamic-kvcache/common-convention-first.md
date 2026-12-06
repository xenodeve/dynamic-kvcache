---
name: common-convention-first
description: report DKV against plain q8_0/q4_0 (E2/E3), KL vs bf16 and KV VRAM first; E2S/E3S is the stricter secondary bar; mem_total stays a gate
type: feedback
---

**Rule.** Every readout and every new issue's rule leads with the convention papers use:
- plain `q8_0` (E2) and plain `q4_0` (E3) on the same rows;
- full-vocabulary KL against bf16 and the top-1 flip rate;
- KV VRAM; later, task accuracy with free-running decode (#137).

E2S and E3S, which keep the sink and tail in bf16, follow as the stricter secondary bar.

**`mem_total` is not demoted.** VRAM + RAM ≤ 0.60 of bf16 stays the developer's gate ([[total-memory-bar]]).

**Moving a threshold from E2S to E2** needs a fresh registration with its own value, made before the run, and a check that it does not land on a known number. A16 is already 1.045× E2 on dev, so a bar of 1.05 discriminates nothing. Never relax a gate after its data is seen.

**Why:** the developer, 2026-12-06: DKV looked worse than published work because the q4 comparator alone (E3S) is 3.10× stricter than plain `q4_0` (#105). The record of every stricter and more lenient axis is `docs/measurement-strictness.md` (#135).
