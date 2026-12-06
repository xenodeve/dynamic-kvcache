# dynamic-kvcache — Team Memory (Map of Content)

> Read this index first each session; open only the linked notes the current task touches.
> One note = one memory. Unresolved `[[links]]` = memories worth writing.

## feedback — how agents should work here
- [[common-convention-first]] — report KL vs plain q8_0/q4_0 (E2/E3) first, the stricter E2S/E3S bar second; `mem_total` stays a gate
- [[total-memory-bar]] — a design is worth it only with KL near q8 (E2), VRAM < q4 and VRAM+RAM ≤ ~q8; A12's full q8 RAM copy fails
- [[gpu-shared-with-mip]] — MIP runs in parallel on the PC; check `nvidia-smi` before any GPU use

## project — ongoing goals / constraints not derivable from the code
- [[nvfp4-w4a8-primary]] — the primary build is Qwen3.5-4B NVFP4 W4A8, like MIP's PC layer
- [[dkv-is-a-proposal]] — no engine is built; Phase -1A replay passed on held-out (#121); RFC figures are targets or premises, never results

## reference — pointers to external resources
- [benchmarks](../docs/benchmarks.md) — every Phase -1A measurement and arm status, #121's held-out pass, and the Phase 0 replay I/O (#126, #127)
- [[mip-research]] — the downstream user of the engine; its requirements on DKV live in README.md

## user — who the developer is

## concept — topic hubs
