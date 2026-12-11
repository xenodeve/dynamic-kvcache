# Paper corpus record (#182)

`pg19-tok/` holds the exact `manifest.json` and per-model `pg19.json` index files written by
`python -m phase4.paper.corpus prepare` (seed 182, 3 pilot / 20 main / 18 long books). The paper runner binds every KL
row to these files by sha256, so they are committed byte-for-byte (`-text` in `.gitattributes`). The token data
(`pg19.bin`, ~25 MB per model) stays in `C:/Strata-exp/paper-data/pg19-tok/` and is not regenerable cheaply: the 14B
GGUF it was tokenized with was deleted after tokenizing (re-download: unsloth/Qwen3-14B-GGUF @ a04a82c, sha256
5eaa0870…). Do not delete that directory in disk cleanups.

GGUF sources, by sha256 in the manifest:

| tag | source |
|---|---|
| llama31_8b | bartowski/Meta-Llama-3.1-8B-Instruct-GGUF @ bf5b95e (sha 7b064f58…) |
| qwen35_4b | **ggml-org/Qwen3.5-4B-GGUF @ 8d43d97** (sha 217002fa…), not the unsloth file the rev 3 Colab plans name |
| qwen3_14b | unsloth/Qwen3-14B-GGUF @ a04a82c (sha 5eaa0870…) |
| gemma3_12b | unsloth/gemma-3-12b-it-GGUF @ d15e4c7 (sha 15b8fd9d…) |
