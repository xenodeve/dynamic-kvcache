# Phase 4: the Colab L4 suite (rev 3)

These are the scripts and plans that produced every Phase 4 number (#173, #177, #178). They were imported
byte-for-byte on 2026-12-10 (#180), and the import commit lists the sha256 of each file. Rev 4 (the five suite fixes from the
2026-12-10 bug hunt) lands as a diff on top of this import.

| file | what it does |
|---|---|
| `setup_and_build.sh` | on the VM: check the L4, verify the source tarball's sha256, build `llama-bench`, `llama-completion`, `dkv-phase4-eval`, download the GGUF |
| `run_vm_suite.py` | on the VM: one model's gates (G1, G9, G8), speed and VRAM sweep, KV-ECC ladder, needles, PPL and C1 concurrency, resumable |
| `aggregate_phase4.py` | on this PC: merge the pulled run directories into `phase4-aggregate.{json,md}` |
| `plans/plan-w*.json` | one Colab driver plan per run (wave 1-3), in the mip-research driver format that [`colab/`](../colab/README.md) uses |

## Engine

The suite builds the engine from `llamacpp-dkv-src.tar.gz`. That tarball is pinned in
[`third_party/llama.cpp-dkv/`](../third_party/llama.cpp-dkv/README.md) as fork commit `phase4-rev3-source`. To
rebuild it, check out that commit and pack it as `llamacpp-dkv-src.tar.gz` with its `.sha256`. The tarball itself is not
committed (38 MB).

## Known rev 3 defects (fixed in rev 4, not here)

The plans and `aggregate_phase4.py` hard-code `C:/Strata-exp/...` paths. The gate and aggregation defects M1, M2, M3,
M9 and M12 are listed in the 2026-12-10 bug hunt report. Read Phase 4's PPL column as a repetition-window PPL, not as
language quality.
