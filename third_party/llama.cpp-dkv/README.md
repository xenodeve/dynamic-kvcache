# llama.cpp-dkv: the DKV engine pin

The DKV engine code lives in its own fork, **`xenodeve/llama.cpp-dkv`** (private). Engine changes are reviewed there.
This directory pins the exact engine source that a result in this repo was measured with, so a clone of this repo
alone can rebuild it. The layout follows mip-research's `third_party/llama.cpp/`. Each engine gets its own fork and
its own directory here (#180).

## Pin: Phase 4 rev 3 (the source of the L4 Wave 2/3 numbers only, #173 #177 #178)

This pin is the source of the Colab L4 **Wave 2 and Wave 3** runs only (`p4b3r`, `p4d3`, `p4b1q`, `p4b1r`, `p4b2r`,
`p4b1d`, `p4b2r2` and `p4d2` record tarball `c0b45a97…` in their `setup.log`). It is **not** the source of every Phase 4 number: Wave 1
(`p4b1`, `p4b2`, `p4b3`, `p4d1`) built from tarball `29bfb335…` (an earlier, superseded `p4b1` build used `2fed9f2e…`), reconciled to no commit, so its
numbers are unpinned; and the local RTX 5060 Ti rows are build `201a347`. See
[`docs/ERRATA.md`](../../docs/ERRATA.md) DKV-28.

| field | value |
|---|---|
| upstream | `agentionai/llama.cpp` @ `dc255f2a4b6e4211b555b0c05260b2523281f314` (also the fork's `main`) |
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

## Rebuild

```sh
git clone https://github.com/xenodeve/llama.cpp-dkv && cd llama.cpp-dkv
git checkout 4069ba2a899f3ff9e11192152fa2c77a2c4fe373
# or, from the upstream base and this repo alone:
git -c core.autocrlf=false checkout dc255f2a4b6e4211b555b0c05260b2523281f314
git -c core.autocrlf=false apply <this repo>/third_party/llama.cpp-dkv/phase4-rev3.patch
```

On Windows, check out with `core.autocrlf=false`. The patch is LF, and a CRLF checkout rejects every hunk. To run
on a Colab L4, follow [`phase4/README.md`](../../phase4/README.md).

## Not pinned yet

`fix/dkv24-chunk-prefill` @ `a626cbb` (the DKV-24 fix, #179) and the shift guard `dkv24-shiftfix-verified` @
`0348624` are in the fork but not merged. When they land, the pin moves in its own PR and every result row names the
pin it was measured with (M10).
