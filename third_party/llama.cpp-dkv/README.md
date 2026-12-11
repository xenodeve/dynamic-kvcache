# llama.cpp-dkv: the DKV engine pin

The DKV engine code lives in its own fork, **`xenodeve/llama.cpp-dkv`** (private). Engine changes are reviewed there.
This directory pins the exact engine source that a result in this repo was measured with, so a clone of this repo
alone can rebuild it. The layout follows mip-research's `third_party/llama.cpp/`. Each engine gets its own fork and
its own directory here (#180).

## Pin: Phase 4 rev 4 (#182, the engine for the re-measure)

| field | value |
|---|---|
| upstream | `agentionai/llama.cpp` @ `dc255f2a4b6e4211b555b0c05260b2523281f314` |
| fork | `xenodeve/llama.cpp-dkv` branch `main` @ `3fabecc49cc9d4ad95ad60d9f97c62fc0901cf63` (squash merge of fork PR #1) |
| patch | `phase4-rev4.patch` (upstream → fork commit, `git diff --binary --full-index`; sha256 in [`pin.json`](pin.json)) |
| tree after apply | `55dbe8e532cc3103880dfdb3f94c620e3b793922`, equal to the fork commit's tree (checked 2026-12-11) |
| suite tarball | `git archive --format=tar.gz` of the fork commit (what `phase4/bundle.py` packs), sha256 `5dc6a083c1af28b6b9656eaf1db62de0fc2cfb94f633efe6c7be677e6bce946e` with git 2.54.0.windows.1 |

The tarball's gzip bytes depend on the git version that packed it, so another git can give another sha256 for the
same files. What the L4 build trusts is the commit inside the tarball: `setup_and_build.sh` reads it with
`git get-tar-commit-id` and builds with `-DGGML_SOURCE_COMMIT`, so every `DKV_STATUS` line names
`3fabecc49cc9-archive`. On the VM, `run_vm_suite.py` refuses a row whose commit is not the tarball's
(`ENGINE_COMMIT`); on this PC, `aggregate_phase4.py` checks every row against this pin and marks any other run
`not-pinned`.

This engine carries the DKV-24 multi-chunk prefill fix (`a626cbb`, #179), a per-cache shift guard, the rewind rule,
`tools/dkv-paper-eval` and the build stamp. Fork PR #1 lists the four review rounds and the evidence: smoke SHAs
dense = SFA16 on Llama-3.1-8B, Gemma-12B and Qwen3.5-4B, and `check_dkv24` GREEN.

## History: Phase 4 rev 3 (the source of the L4 Wave 2/3 numbers only, #173 #177 #178)

The rev 3 pin is the source of the Colab L4 **Wave 2 and Wave 3** runs only (`p4b3r`, `p4d3`, `p4b1q`, `p4b1r`, `p4b2r`,
`p4b1d`, `p4b2r2` and `p4d2` record tarball `c0b45a97…` in their `setup.log`). It is **not** the source of every Phase 4 number: Wave 1
(`p4b1`, `p4b2`, `p4b3`, `p4d1`) built from tarball `29bfb335…` (an earlier, superseded `p4b1` build used `2fed9f2e…`), reconciled to no commit, so its
numbers are unpinned; and the local RTX 5060 Ti rows are build `201a347`. See
[`docs/ERRATA.md`](../../docs/ERRATA.md) DKV-28.

| field | value |
|---|---|
| upstream | `agentionai/llama.cpp` @ `dc255f2a4b6e4211b555b0c05260b2523281f314` (the fork's `main` until #182) |
| fork | `xenodeve/llama.cpp-dkv` branch `phase4-rev3-source` @ `4069ba2a899f3ff9e11192152fa2c77a2c4fe373` |
| patch | `phase4-rev3.patch` (upstream → fork commit; sha256 in [`pin.json`](pin.json)) |
| tree after apply | `4c332ff35a9f4aaaac95dfabe2ae71f66629db13`, equal to the fork commit's tree (checked 2026-12-10) |
| suite tarball | `llamacpp-dkv-src.tar.gz`, sha256 `c0b45a97c469bc0f4c4383fd3de19bbf4eb5973083aecca632c9abc754d96970` |

**Provenance gap, found 2026-12-10.** The tarball the Wave 2/3 runs built from matched no commit. It was engine commit
`4954c77` plus uncommitted edits in six files: `dkv_kernels.cu`, `llama-graph.cpp`, `llama-kv-cache.cpp`,
`llama-kv-cache.h`, `llama-model.cpp` and `tools/dkv-phase4-eval/main.cpp`. It was packed with CRLF line endings.
`phase4-rev3-source` is that commit plus those edits with the CRs stripped. Every tarball file, with its CRs
stripped, equals the branch tree, and neither side has a file the other lacks. A tarball re-packed from the branch
therefore holds the same source, but it cannot reproduce the sha256 `c0b45a97...`, because that hash covers the CRLF bytes.
The hash identifies the upload the runs used; equality with the pin rests on the file-by-file comparison.

To rebuild rev 3: check out `4069ba2a899f3ff9e11192152fa2c77a2c4fe373`, or apply `phase4-rev3.patch` to the
upstream commit as below. The patch file is kept for that reason.

## Rebuild

```sh
git clone https://github.com/xenodeve/llama.cpp-dkv && cd llama.cpp-dkv
git checkout 3fabecc49cc9d4ad95ad60d9f97c62fc0901cf63
# or, from the upstream base and this repo alone:
git -c core.autocrlf=false checkout dc255f2a4b6e4211b555b0c05260b2523281f314
git -c core.autocrlf=false apply <this repo>/third_party/llama.cpp-dkv/phase4-rev4.patch
```

On Windows, check out with `core.autocrlf=false`. The patch is LF, and a CRLF checkout rejects every hunk. To run
on a Colab L4, follow [`phase4/README.md`](../../phase4/README.md).
