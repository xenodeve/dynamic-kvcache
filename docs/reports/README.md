# docs/reports — index & status

Post-mortems, the system-impact register, the bug-case catalog and measurement records.
Status: `LIVING` = keep current · `SNAPSHOT` = point-in-time (don't edit, add new) ·
`ARCHIVED` = superseded · `TEMPLATE`.

> **Start here:** [`../OPEN-WORK-LEDGER.md`](../OPEN-WORK-LEDGER.md) for what is still open.

| File | Status | What it is |
|------|--------|-----------|
| [`system-impact-report.md`](system-impact-report.md) | LIVING | Register of system-affecting changes + tech debt |
| [`bug-case-catalog.md`](bug-case-catalog.md) | LIVING | Notable bugs: symptom → root cause → fix → lesson |
| [`survey-manifest/`](survey-manifest/README.md) | LIVING | What prior scans read, at which commit |
| [`2026-12-08-phase0-dkv-core-strata-4070s.md`](2026-12-08-phase0-dkv-core-strata-4070s.md) | SNAPSHOT | Phase 0 report: dkv_core kernels + live Strata-xeno `--kv sfa16` E2E on RTX 4070 SUPER |
| [`2026-12-08-phase1-llamacpp-sfa16-4070s.md`](2026-12-08-phase1-llamacpp-sfa16-4070s.md) | SNAPSHOT | Phase 1 report: byte-identical dkv_core (SFA16) plugged into llama.cpp — E2E on RTX 4070 SUPER |
| [`2026-12-08-phase2-llamacpp-dual-gpu-showdown.md`](2026-12-08-phase2-llamacpp-dual-gpu-showdown.md) | SNAPSHOT | Phase 2 report: dkv_core kernel wins + llama.cpp dual-GPU showdown (RTX 4070 SUPER + RTX 5060 Ti) |
| [`2026-12-08-phase3-roofline-dual-gpu-showdown.md`](2026-12-08-phase3-roofline-dual-gpu-showdown.md) | SNAPSHOT | Phase 3 report: Tensor-Core K2 roofline breakthrough + llama.cpp runtime wins + dual-GPU showdown (RTX 4070 SUPER + RTX 5060 Ti) |
