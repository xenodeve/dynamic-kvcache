"""#182: the committed PG19 corpus record (phase4/paper/data/pg19-tok) is the one the paper rows bind to."""
import hashlib
import json
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "phase4" / "paper" / "data" / "pg19-tok"
TAGS = ("gemma3_12b", "llama31_8b", "qwen35_4b", "qwen3_14b")


def test_committed_index_files_are_the_manifest_ones():
    m = json.loads((D / "manifest.json").read_text(encoding="utf-8"))
    for tag in TAGS:
        sha = hashlib.sha256((D / tag / "pg19.json").read_bytes()).hexdigest()
        assert m["files"]["%s/pg19.json" % tag] == sha, tag


def test_manifest_pins_source_and_every_tokenizer_gguf():
    m = json.loads((D / "manifest.json").read_text(encoding="utf-8"))
    assert m["source"]["sha256"].startswith("9aae5ddf")
    toks = m["tokenization"]["tokenizers"]
    assert sorted(toks) == sorted(TAGS)
    assert all(len(t["gguf_sha256"]) == 64 for t in toks.values())
