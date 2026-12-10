# Phase 4: the Colab L4 suite (rev 3)

These are the scripts and plans that produced every Phase 4 number (#173, #177, #178). They were imported
byte-for-byte on 2026-12-10 (#180), and the import commit lists the sha256 of each file. Rev 4 (the five suite fixes from the
2026-12-10 bug hunt) lands as a diff on top of this import.

| file | what it does |
|---|---|
| `setup_and_build.sh` | on the VM: check the L4, verify the source tarball's sha256, build `llama-bench`, `llama-completion`, `dkv-phase4-eval`, download the GGUF |
| `run_vm_suite.py` | on the VM: one model's gates (G1, G9, G8), speed and VRAM sweep, KV-ECC ladder, needles, PPL and C1 concurrency, resumable |
| `bundle.py` | on this PC: pack `C:/Strata-exp/phase4-bundle/` (the plans' upload folder) from this repo, with a hash manifest |
| `aggregate_phase4.py` | on this PC: merge the pulled run directories into `phase4-aggregate.{json,md}` |
| `plans/plan-w*.json` | one Colab driver plan per run (wave 1-3), in the mip-research driver format that [`colab/`](../colab/README.md) uses |

## Engine

The suite builds the engine from `llamacpp-dkv-src.tar.gz`, and the source it ran is pinned in
[`third_party/llama.cpp-dkv/`](../third_party/llama.cpp-dkv/README.md) as fork commit `phase4-rev3-source`. A
tarball re-packed from that commit has the same files but a new sha256: the original was packed with CRLF line
endings, so its hash `c0b45a97...` cannot be regenerated. The pin README says how the two were proved equal. The tarball
itself is not committed (38 MB).

## Re-run

1. Have a clone of the fork that holds the pinned commit (`third_party/llama.cpp-dkv/pin.json` `fork_commit`).
2. Pack the upload folder from this repo: `python phase4/bundle.py pack --fork <fork clone>`. It builds
   `llamacpp-dkv-src.tar.gz` itself by `git archive` of the pinned commit (with `core.autocrlf=false`), writes its
   `.sha256`, and copies the suite. Every plan uploads from `C:/Strata-exp/phase4-bundle/`, and packing it from the
   repo is what stops a re-run from shipping an older suite or engine. `MANIFEST.json` records the sha256 of each
   packed file, the suite revision and `fork_commit`. `--engine-tarball <file>` still takes a ready tarball, and
   the manifest then records `"pinned": false`.
3. Run the plan with mip-research's driver, with `USERPROFILE` set to a Colab account folder, as
   [`colab/`](../colab/README.md) does: `python D:/Github/mip-research/scripts/colab/session_driver.py
   phase4/plans/plan-w1-b2-llama31-8b.json`. It runs the `setup` stage, then the `suite` stage, and pulls
   `suite_out`. Stop the VM by hand afterwards and confirm `Active assignments = 0`, because the driver has failed
   to stop VMs in the past.
4. Merge the pulled run directories: `python phase4/aggregate_phase4.py`. By default it reads
   `C:/Strata-exp/phase4-runs` and `C:/Strata-exp/phase4-backups` and writes `phase4-aggregate.{json,md}` into the
   runs folder; `--runs`, `--backups`, `--out-json` and `--out-md` override each.

Rev 3 is kept as it ran. Its known defects are tracked in the open-work ledger and fixed in rev 4.
