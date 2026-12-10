"""PG19 test-split corpus for the paper KL rows (PROTOCOL §1 Q1-Q3, §4).

Source: the HF dataset ``emozilla/pg19-test`` (the 100 PG19 test books, one parquet), fetched over HTTPS at a pinned
dataset commit into a local cache (default ``C:/Strata-exp/paper-data/pg19``). Read with pyarrow, which the pinned
``datasets`` dependency already brings.

Sets (deterministic: book ids sorted, then ``random.Random(seed).shuffle``; eligibility is counted per tokenizer and
differs per model, so it is recorded per tokenizer):
  main_min = 64K + S + margin, long_min = 128K + S + margin (S = 512 scored positions, margin 256 by default).
  - pilot: the first n_pilot books (permutation order) with >= main_min tokens in every tokenizer and < long_min in
    every tokenizer. A pilot book therefore never belongs to any model's 128K set, which stays unread until the final.
  - main: the 16K/32K/64K final rows: the first n_main (20) books with >= main_min in every tokenizer, pilot excluded.
  - long[tag]: the 128K final rows: EVERY book with >= long_min in that tokenizer, pilot excluded. Its n is reported
    separately (16-25 expected on PG19 test, from character counts): enough for a paired bootstrap over documents.
  Too few books is an error, never a silently relaxed bar. The split depends on the tokenizer list (recorded).

Output, per model tag: ``<out>/<tag>/pg19.bin`` (int32 token ids, BOS included when the model adds one: the eval tool
prefills tokens[0:L) verbatim) and ``pg19.json`` (the tool's index format, ``{"id","offset","length"}`` in tokens, plus
``sets``, ``title``, ``url``). ``<out>/manifest.json`` records the source, seed, order, sets, per-tokenizer eligibility,
token counts, n per set and the sha256
of every file. Text is tokenized with ``--no-parse-special`` (book text never holds control tokens).

  python -m phase4.paper.corpus prepare --gguf TAG=path.gguf [--gguf ...] --tokenizer llama-tokenize.exe \
      --out C:/Strata-exp/paper-data/pg19-tok --seed 182 --n-pilot 3 --n-main 20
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
# sha256 of PARQUET at DATASET_REVISION: hashed from the local cache 2026-12-11 and equal to HF's X-Linked-ETag (LFS
# oid) for that URL; size 24874679 bytes. A cached or downloaded file that differs is refused.
PARQUET_SHA256 = "9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc"
DEFAULT_CACHE = Path("C:/Strata-exp/paper-data/pg19")


def parquet_url(revision=DATASET_REVISION):
    return "https://huggingface.co/datasets/%s/resolve/%s/%s" % (DATASET, revision, PARQUET)


def download(cache=DEFAULT_CACHE, revision=DATASET_REVISION, expect_sha256=None):
    """The parquet at ``revision``; at the pinned revision its sha256 must be PARQUET_SHA256."""
    if expect_sha256 is None and revision == DATASET_REVISION:
        expect_sha256 = PARQUET_SHA256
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


LONG_NOTE = ("the 128K row uses every book of this tokenizer with >= long_min tokens that is not a pilot book; its n "
             "(16-25 expected on PG19 test) is reported separately and is enough for a paired bootstrap (percentile CI) "
             "over documents, with a wider CI than the 20-book rows")


def permutation(book_ids, seed):
    perm = sorted(book_ids)
    random.Random(seed).shuffle(perm)
    return perm


def select(book_ids, token_counts, seed, n_pilot, n_main, main_min, long_min):
    """Split the books (``token_counts``: {tag: {book_id: n_tokens}}; eligibility differs per tokenizer).

    - pilot: the first ``n_pilot`` books (seeded permutation order) with >= main_min tokens in every tokenizer and
      < long_min in every tokenizer, so a pilot never reads a book of any model's 128K set;
    - main (16K/32K/64K final rows): the first ``n_main`` books with >= main_min in every tokenizer, pilot excluded;
    - long[tag] (128K final rows): every book with >= long_min in that tokenizer, pilot excluded.
    """
    order = permutation(book_ids, seed)
    tags = sorted(token_counts)
    elig = {t: {"main": sorted(b for b in order if token_counts[t].get(b, 0) >= main_min),
                "long": sorted(b for b in order if token_counts[t].get(b, 0) >= long_min)} for t in tags}
    main_all = [b for b in order if all(token_counts[t].get(b, 0) >= main_min for t in tags)]
    pilot = [b for b in main_all if all(token_counts[t].get(b, 0) < long_min for t in tags)][:n_pilot]
    main = [b for b in main_all if b not in pilot][:n_main]
    if len(pilot) < n_pilot or len(main) < n_main:
        raise ValueError("too few books: pilot %d/%d (>= %d in all, < %d in all tokenizers), main %d/%d (>= %d in all)"
                         % (len(pilot), n_pilot, main_min, long_min, len(main), n_main, main_min))
    long = {t: [b for b in order if token_counts[t].get(b, 0) >= long_min and b not in pilot] for t in tags}
    return {"pilot": pilot, "main": main, "long": long, "order": order, "eligibility": elig}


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


def prepare(parquet_path, parquet_sha, tokenizers, out, seed, n_pilot, n_main, main_min, long_min,
            tokenizer_meta=None):
    """Tokenize every book with every tokenizer, split the sets, write per-tag files and the manifest.

    ``tokenizers``: {tag: callable(text, add_bos, parse_special) -> ids}. Each tag's index holds its pilot, main and
    long books once, with ``sets`` naming every set the book is in.
    """
    out = Path(out)
    books = load_books(parquet_path)
    by_id = {b["id"]: b for b in books}
    toks = {tag: {} for tag in tokenizers}
    for tag, tok in tokenizers.items():
        for b in books:
            toks[tag][b["id"]] = np.asarray(tok(b["text"], add_bos=True, parse_special=False), dtype="<i4")
    counts = {tag: {k: int(v.size) for k, v in d.items()} for tag, d in toks.items()}
    sets = select(list(by_id), counts, seed, n_pilot, n_main, main_min, long_min)
    files, n = {}, {}
    for tag in tokenizers:
        member = {}
        for name, ids in (("pilot", sets["pilot"]), ("main", sets["main"]), ("long", sets["long"][tag])):
            for bid in ids:
                member.setdefault(bid, []).append(name)
        entries = []
        for bid in [b for b in sets["order"] if b in member]:
            b = by_id[bid]
            entries.append(({"id": bid, "sets": member[bid], "title": b["title"], "url": b["url"],
                             "text_sha256": common.sha256_text(b["text"])}, toks[tag][bid]))
        write_tokens(out / tag, entries)
        n[tag] = {"pilot": len(sets["pilot"]), "main": len(sets["main"]), "long": len(sets["long"][tag])}
        for name in ("pg19.bin", "pg19.json"):
            files["%s/%s" % (tag, name)] = common.sha256_file(out / tag / name)
    manifest = {
        "schema": "dkv-paper-pg19/2", "created": common.iso_now(),
        "source": {"dataset": DATASET, "revision": DATASET_REVISION, "file": PARQUET, "url": parquet_url(),
                   "sha256": parquet_sha, "n_books": len(books)},
        "selection": {"seed": seed, "n_pilot": n_pilot, "n_main": n_main, "main_min": main_min, "long_min": long_min,
                      "rule": "sorted ids, Random(seed).shuffle; pilot = first with >= main_min in all and < long_min "
                      "in all tokenizers; main = first n_main with >= main_min in all, pilot excluded; long[tag] = "
                      "all with >= long_min in tag, pilot excluded", "long_note": LONG_NOTE,
                      "tokenizers": sorted(tokenizers)},
        "sets": {"pilot": sets["pilot"], "main": sets["main"], "long": sets["long"]},
        "n": n, "order": sets["order"], "eligibility": sets["eligibility"], "token_counts": counts,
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
    q.add_argument("--n-main", type=int, default=20, help="final books for the 16K/32K/64K rows")
    q.add_argument("--score", type=int, default=512, help="S, scored positions per (doc, L)")
    q.add_argument("--margin", type=int, default=256, help="tokens beyond L + S a book must hold")
    q.add_argument("--main-length", type=int, default=65536)
    q.add_argument("--long-length", type=int, default=131072)
    a = p.parse_args(argv)
    parquet, sha = download(a.cache)
    if a.cmd == "stats":
        print(json.dumps(stats(parquet, a.chars), indent=2))
        return 0
    ggufs = _gguf_args(a.gguf)
    toks = {tag: common.LlamaTokenize(a.tokenizer, g) for tag, g in ggufs.items()}
    meta = {tag: {"gguf": g, "gguf_sha256": common.sha256_file(g), "tokenizer": a.tokenizer,
                  "tokenizer_sha256": common.sha256_file(a.tokenizer)} for tag, g in ggufs.items()}
    m = prepare(parquet, sha, toks, a.out, a.seed, a.n_pilot, a.n_main, a.main_length + a.score + a.margin,
                a.long_length + a.score + a.margin, meta)
    print(json.dumps(m["sets"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
