# Phase 4: the Colab L4 suite (rev 4)

These are the scripts and plans that produced every Phase 4 number (#173, #177, #178). They were imported
byte-for-byte on 2026-12-10 (#180), and the import commit lists the sha256 of each file. Rev 4 (the five suite fixes from the
2026-12-10 bug hunt) lands as a diff on top of this import.

| file | what it does |
|---|---|
| `setup_and_build.sh` | on the VM: check the L4, verify the source tarball's sha256, build `llama-bench`, `llama-completion`, `dkv-phase4-eval`, and the paper tools `dkv-paper-eval` and `llama-tokenize`, download the GGUF |
| `run_vm_suite.py` | on the VM: one model's gates (G1, G9, G8), speed and VRAM sweep, KV-ECC ladder, needles, PPL and C1 concurrency, resumable |
| `bundle.py` | on this PC: pack `C:/Strata-exp/phase4-bundle/` (the plans' upload folder) from this repo, with a hash manifest |
| `aggregate_phase4.py` | on this PC: merge the pulled run directories into `phase4-aggregate.{json,md}` |
| `plans/plan-w*.json` | one Colab driver plan per run (wave 1-3), in the mip-research driver format that [`colab/`](../colab/README.md) uses |

## Engine

The suite builds the engine from `llamacpp-dkv-src.tar.gz`, a `git archive` of the fork commit pinned in
[`third_party/llama.cpp-dkv/`](../third_party/llama.cpp-dkv/README.md) (rev 4: fork `main` @ `ba903a7d1`, #182 #222 #227 #239 #241; the refine-count controller is the SFA16 default since `04a141260`, `LLAMA_DKV_SEL_CTRL=off` gives the old fixed K, and since `7594a4469` a default context whose controller ring does not fit VRAM runs the fixed K with DKV_STATUS `ctrl_fallback=fixed_k`; since `ba903a7d1` `LLAMA_DKV_REFINE_CACHE` is an opt-in refine cache (unset is the old path); `de73dd632` is history too; the earlier rev 4 engines `04a141260`, `8b8e81079`, `a12c169a1`, `aee8db5b9`, `e1e3b7690` and `3fabecc49` are history).
`setup_and_build.sh` reads that commit from the tarball and stamps the build with it, and `run_vm_suite.py` refuses
any row whose `DKV_STATUS` names a commit other than the commit it read from the tarball. That proves the rows match
the tarball, not that the tarball is the pin: `aggregate_phase4.py` checks every row against `pin.json` `fork_commit`
on this PC, and a run with any other commit, or with none, is `not-pinned`, never final. The rev 3 L4 Wave 2/3 rows were built from a tarball with CRLF line
endings whose hash `c0b45a97...` cannot be regenerated; the pin README says how it was proved equal to
`phase4-rev3-source`. Wave 1 built from a different tarball (`29bfb335...`; an earlier, superseded `p4b1` build used
`2fed9f2e...`) and is unpinned ([`docs/ERRATA.md`](../docs/ERRATA.md) DKV-28). No tarball is committed (38 MB).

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
   `C:/Strata-exp/phase4-runs` and `C:/Strata-exp/phase4-backups`, checks the rows against
   `third_party/llama.cpp-dkv/pin.json`, and writes `phase4-aggregate.{json,md}` into the runs folder; `--runs`,
   `--backups`, `--pin`, `--out-json` and `--out-md` override each.

Rev 3 is kept as it ran. Its known defects are tracked in the open-work ledger and fixed in rev 4.
