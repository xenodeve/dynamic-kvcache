"""PG19 test-split corpus for the paper KL rows (PROTOCOL §1 Q1-Q3, §4).

Source: the HF dataset ``emozilla/pg19-test`` (the 100 PG19 test books, one parquet), fetched over HTTPS at a pinned
dataset commit into a local cache (default ``C:/Strata-exp/paper-data/pg19``). Read with pyarrow, which the pinned
``datasets`` dependency already brings.

Pilot / held-out (never overlap, independent of any tokenizer):
  1. book ids are sorted, then permuted with ``random.Random(seed)``;
  2. the first ``pilot_pool`` ids of the permutation are the pilot pool, the rest the held-out pool;
  3. within each pool, in permutation order, a book is eligible when it has at least ``min_tokens`` tokens in EVERY
     tokenizer given; the first ``n_pilot`` / ``n_heldout`` eligible books are taken.
  Pool membership depends only on the seed, so adding a model can shrink a set but never move a book across sets.
  Too few eligible books is an error, never a silently relaxed rule.

Output, per model tag: ``<out>/<tag>/pg19.bin`` (int32 token ids, BOS included when the model adds one: the eval tool
prefills tokens[0:L) verbatim) and ``pg19.json`` (the tool's index format, ``{"id","offset","length"}`` in tokens, plus
``set``, ``title``, ``url``). ``<out>/manifest.json`` records the source, seed, pools, sets, token counts and the sha256
of every file. Text is tokenized with ``--no-parse-special`` (book text never holds control tokens).

  python -m phase4.paper.corpus prepare --gguf TAG=path.gguf [--gguf ...] --tokenizer llama-tokenize.exe \
      --out C:/Strata-exp/paper-data/pg19-tok --seed 182 --n-pilot 3 --n-heldout 20 --min-tokens 131072
  python -m phase4.paper.corpus stats   # char counts only (no tokenizer): how many books can plausibly reach 128K
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

from phase4.paper import common

DATASET = "emozilla/pg19-test"
DATASET_REVISION = "c5e39bf32e33f9111323aa68d7d9000d22722035"   # HF dataset commit, resolved 2026-12-11
PARQUET = "data/test-00000-of-00001-29a571947c0b5ccc.parquet"
DEFAULT_CACHE = Path("C:/Strata-exp/paper-data/pg19")


def parquet_url(revision=DATASET_REVISION):
    return "https://huggingface.co/datasets/%s/resolve/%s/%s" % (DATASET, revision, PARQUET)


def download(cache=DEFAULT_CACHE, revision=DATASET_REVISION, expect_sha256=None):
    dest = Path(cache) / revision / Path(PARQUET).name
    sha = common.fetch(parquet_url(revision), dest, expect_sha256)
    return dest, sha


def book_id(url, row):
    m = re.search(r"(\d+)\D*$", url or "")
    return "pg19-%s" % m.group(1) if m else "pg19-row%03d" % row


def load_books(parquet_path):
    import pyarrow.parquet as pq  # a dependency of the pinned `datasets`

    t = pq.read_table(str(parquet_path)).to_pylist()
    books = []
    for i, r in enumerate(t):
        books.append({"id": book_id(r.get("url"), i), "title": r.get("short_book_title"),
                      "url": r.get("url"), "publication_date": r.get("publication_date"), "text": r["text"]})
    ids = [b["id"] for b in books]
    if len(set(ids)) != len(ids):
        raise ValueError("PG19 book ids are not unique")
    return books


def pools(book_ids, seed, pilot_pool):
    """(pilot pool, held-out pool), each in permutation order; depends on the seed and the id set only."""
    perm = sorted(book_ids)
    random.Random(seed).shuffle(perm)
    return perm[:pilot_pool], perm[pilot_pool:]


def select(book_ids, token_counts, seed, n_pilot, n_heldout, min_tokens, pilot_pool):
    """Pick the pilot and held-out sets. ``token_counts``: {tag: {book_id: n_tokens}}; eligible = >= min_tokens in all."""
    ppool, hpool = pools(book_ids, seed, pilot_pool)

    def eligible(b):
        return all(counts.get(b, 0) >= min_tokens for counts in token_counts.values())

    pilot = [b for b in ppool if eligible(b)][:n_pilot]
    held = [b for b in hpool if eligible(b)][:n_heldout]
    if len(pilot) < n_pilot or len(held) < n_heldout:
        raise ValueError("too few books with >= %d tokens in every tokenizer: pilot %d/%d, held-out %d/%d"
                         % (min_tokens, len(pilot), n_pilot, len(held), n_heldout))
    assert not set(pilot) & set(held)
    return {"pilot": pilot, "heldout": held, "pilot_pool": ppool, "heldout_pool": hpool}


def write_tokens(out_dir, entries):
    """``entries``: [(meta dict with id/set/title/url, token list)] -> pg19.bin + pg19.json in the tool's index format."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index, off = [], 0
    with open(out_dir / "pg19.bin", "wb") as f:
        for meta, toks in entries:
            arr = np.asarray(toks, dtype="<i4")
            f.write(arr.tobytes())
            index.append(dict(meta, offset=off, length=int(arr.size)))
            off += int(arr.size)
    common.atomic_write_json(out_dir / "pg19.json", index)
    return index


def prepare(parquet_path, parquet_sha, tokenizers, out, seed, n_pilot, n_heldout, min_tokens, pilot_pool,
            tokenizer_meta=None):
    """Tokenize every book with every tokenizer, select the sets, write per-tag files and the manifest.

    ``tokenizers``: {tag: callable(text, add_bos, parse_special) -> ids}.
    """
    out = Path(out)
    books = load_books(parquet_path)
    by_id = {b["id"]: b for b in books}
    toks = {tag: {} for tag in tokenizers}
    for tag, tok in tokenizers.items():
        for b in books:
            toks[tag][b["id"]] = np.asarray(tok(b["text"], add_bos=True, parse_special=False), dtype="<i4")
    counts = {tag: {k: len(v) for k, v in d.items()} for tag, d in toks.items()}
    sets = select(list(by_id), counts, seed, n_pilot, n_heldout, min_tokens, pilot_pool)
    files = {}
    for tag in tokenizers:
        entries = []
        for set_name in ("pilot", "heldout"):
            for bid in sets[set_name]:
                b = by_id[bid]
                entries.append(({"id": bid, "set": set_name, "title": b["title"], "url": b["url"],
                                 "text_sha256": common.sha256_text(b["text"])}, toks[tag][bid]))
        write_tokens(out / tag, entries)
        for name in ("pg19.bin", "pg19.json"):
            files["%s/%s" % (tag, name)] = common.sha256_file(out / tag / name)
    manifest = {
        "schema": "dkv-paper-pg19/1", "created": common.iso_now(),
        "source": {"dataset": DATASET, "revision": DATASET_REVISION, "file": PARQUET, "url": parquet_url(),
                   "sha256": parquet_sha, "n_books": len(books)},
        "selection": {"seed": seed, "pilot_pool": pilot_pool, "n_pilot": n_pilot, "n_heldout": n_heldout,
                      "min_tokens": min_tokens, "rule": "sorted ids, Random(seed).shuffle, first pilot_pool = pilot "
                      "pool; first eligible (>= min_tokens in every tokenizer) in permutation order"},
        "sets": {"pilot": sets["pilot"], "heldout": sets["heldout"]},
        "pools": {"pilot": sets["pilot_pool"], "heldout": sets["heldout_pool"]},
        "token_counts": counts,
        "tokenization": {"add_bos": "model default", "parse_special": False, "tokenizers": tokenizer_meta or {}},
        "files": files,
    }
    common.atomic_write_json(out / "manifest.json", manifest)
    return manifest


def stats(parquet_path, chars_threshold):
    books = load_books(parquet_path)
    n = sorted((len(b["text"]) for b in books), reverse=True)
    return {"n_books": len(n), "chars_ge_threshold": sum(x >= chars_threshold for x in n),
            "chars_threshold": chars_threshold, "largest": n[:5], "median": n[len(n) // 2]}


def _gguf_args(values):
    out = {}
    for v in values:
        tag, _, path = v.partition("=")
        if not path:
            raise SystemExit("--gguf needs TAG=path")
        out[tag] = path
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats")
    s.add_argument("--cache", default=str(DEFAULT_CACHE))
    s.add_argument("--chars", type=int, default=600_000, help="~131072 tokens at ~4.5 chars/token (English BPE)")
    q = sub.add_parser("prepare")
    q.add_argument("--cache", default=str(DEFAULT_CACHE))
    q.add_argument("--gguf", action="append", required=True, help="TAG=path.gguf (repeat per model)")
    q.add_argument("--tokenizer", required=True, help="llama-tokenize executable from the pinned fork build")
    q.add_argument("--out", required=True)
    q.add_argument("--seed", type=int, default=182)
    q.add_argument("--n-pilot", type=int, default=3)
    q.add_argument("--n-heldout", type=int, default=20)
    q.add_argument("--pilot-pool", type=int, default=20)
    q.add_argument("--min-tokens", type=int, default=131072)
    a = p.parse_args(argv)
    parquet, sha = download(a.cache)
    if a.cmd == "stats":
        print(json.dumps(stats(parquet, a.chars), indent=2))
        return 0
    ggufs = _gguf_args(a.gguf)
    toks = {tag: common.LlamaTokenize(a.tokenizer, g) for tag, g in ggufs.items()}
    meta = {tag: {"gguf": g, "gguf_sha256": common.sha256_file(g), "tokenizer": a.tokenizer,
                  "tokenizer_sha256": common.sha256_file(a.tokenizer)} for tag, g in ggufs.items()}
    m = prepare(parquet, sha, toks, a.out, a.seed, a.n_pilot, a.n_heldout, a.min_tokens, a.pilot_pool, meta)
    print(json.dumps(m["sets"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
