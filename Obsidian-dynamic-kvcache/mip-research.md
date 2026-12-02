---
name: mip-research
description: the downstream user of the engine; its requirements on DKV live in README.md
type: reference
---

`xenodeve/mip-research` — MIP uses the inference engine DKV patches; DKV is not a MIP module.
Its four requirements (KV rollback, parity gate or build label, paired sign-test gates, sourced
constants) are in `README.md` "Notes carried from mip-research" and tracked in
`docs/OPEN-WORK-LEDGER.md` Track 1. Its PC layer runs `-kvu` (one KV pool for all slots), which
changes the RFC's multi-slot memory math. See [[dkv-is-a-proposal]].
