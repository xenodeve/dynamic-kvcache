# Ported from NVIDIA RULER (https://github.com/NVIDIA/RULER, commit db43f92ff634bbce1c33d1fb15858aec4bba509a):
#   scripts/data/synthetic/{niah,variable_tracking,common_words_extraction,freq_words_extraction,qa,constants}.py,
#   scripts/data/{prepare,template}.py, scripts/synthetic.yaml, scripts/eval/{evaluate.py,synthetic/constants.py}.
# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
# the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
# an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
# Modified for DKV (#182): stdlib + numpy only; see DEVIATIONS below.
"""RULER prompt generation and scoring for the paper's Q4 rows (PROTOCOL §1, §2 generate mode, §4).

The generators follow RULER's call order on the same RNG streams (``random.seed`` / ``np.random.seed`` become one
``random.Random(seed)`` and one ``np.random.RandomState(seed)`` per run, which draw the identical sequences), the same
binary search for the haystack size, the same templates and answer prefixes, and the same ``prepare.py`` seed rule
(``seed + chunk_idx``, qa ``pre_samples``). Length is counted in the model's own tokenizer (the GGUF, via
``llama-tokenize``), BOS included, with special tokens parsed, exactly as the eval tool's generate mode will prefill.

DEVIATIONS (each recorded in the manifest):
  D1 sentence split: RULER uses nltk ``sent_tokenize`` (Punkt) for the essay haystack; nltk is not a dependency, so
     ``split_sentences`` (a regex on . ! ? + whitespace) is used. It moves needle insertion boundaries only; the RNG
     draws are unchanged (they do not depend on the sentence count).
  D2 essay haystack: RULER's PaulGrahamEssays.json = 49 essays from gkamradt/LLMTest_NeedleInAHaystack (sorted by
     file name) + 169 scraped from paulgraham.com (html2text). Only the first part is reproducible without bs4 /
     html2text, so it is fetched at a pinned commit. RULER reads the haystack as a prefix (``haystack[:n]``), so any
     sample that uses no more words than the first part has the identical haystack text; a sample that would need
     more is REFUSED (``EssayExhausted``), never padded.
  D3 word lists: wonderwords' noun/adjective/verb lists at the pinned tag v3.0.1 (RULER's requirements leave
     wonderwords unpinned; v3.0.1 is the current PyPI release); english_words.json via RULER's LFS object.
  D4 zeta: ``scipy.special.zeta(2.0)`` = pi^2/6 (bitwise the same double); other alpha values are refused.
  D5 RULER's bare ``except`` retry loop can spin forever when the smallest haystack still overflows; here it raises.
  D6 tokens are counted with BOS (RULER's HF counter has none): the prompt is at most one token shorter than RULER's.

  python -m phase4.paper.ruler fetch-assets --assets C:/Strata-exp/paper-data/ruler-assets
  python -m phase4.paper.ruler generate --assets ... --gguf m.gguf --tokenizer llama-tokenize.exe --out DIR \
      --lengths 8192,16384 --num-samples 30 [--pilot] [--model-template chat|base|'<template.py string>']

Model template: by default each model's own chat template from its GGUF (instruct models), one user turn, no system
prompt, generation prompt appended, thinking disabled (Qwen3/Qwen3.5 get their empty think block); the rendered
prefix/suffix and their sha256 go to the manifest. ``base`` (RULER's plain ``{task_template}``) stays available.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import string
import sys
import uuid
from pathlib import Path

import numpy as np

from phase4.paper import common

RULER_COMMIT = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
ESSAY_COMMIT = "021385d68d3202e37893e9d3cd29011c569abe30"   # gkamradt/LLMTest_NeedleInAHaystack main, 2026-12-11
WONDERWORDS_TAG = "v3.0.1"
HOTPOT_URL = ("https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/"
              "hotpot_dev_distractor_v1.json")   # RULER download_qa_dataset.sh's pinned mirror
ENGLISH_WORDS_URL = ("https://media.githubusercontent.com/media/NVIDIA/RULER/%s/scripts/data/synthetic/json/"
                     "english_words.json" % RULER_COMMIT)
ENGLISH_WORDS_SHA256 = "affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca"   # the LFS pointer's oid
ESSAY_URLS = ("https://raw.githubusercontent.com/NVIDIA/RULER/%s/scripts/data/synthetic/json/PaulGrahamEssays_URLs.txt"
              % RULER_COMMIT)

# scripts/data/synthetic/constants.py
TASKS = {
    "niah": {
        "tokens_to_generate": 128,
        "template": "Some special magic {type_needle_v} are hidden within the following text. Make sure to memorize it. I will quiz you about the {type_needle_v} afterwards.\n{context}\nWhat are all the special magic {type_needle_v} for {query} mentioned in the provided text?",  # noqa: E501
        "answer_prefix": " The special magic {type_needle_v} for {query} mentioned in the provided text are",
    },
    "variable_tracking": {
        "tokens_to_generate": 30,
        "template": "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n{context}\nQuestion: Find all variables that are assigned the value {query} in the text above.",  # noqa: E501
        "answer_prefix": " Answer: According to the chain(s) of variable assignment in the text above, {num_v} variables are assigned the value {query}, they are: ",  # noqa: E501
    },
    "common_words_extraction": {
        "tokens_to_generate": 120,
        "template": "Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often.\n{context}\nQuestion: What are the 10 most common words in the above list?",  # noqa: E501
        "answer_prefix": " Answer: The top 10 words that appear most often in the list are:",
    },
    "freq_words_extraction": {
        "tokens_to_generate": 50,
        "template": "Read the following coded text and track the frequency of each coded word. Find the three most frequently appeared coded words. {context}\nQuestion: Do not provide any explanation. Please ignore the dots '....'. What are the three most frequently appeared words in the above coded text?",  # noqa: E501
        "answer_prefix": " Answer: According to the coded text above, the three most frequently appeared words are:",
    },
    "qa": {
        "tokens_to_generate": 32,
        "template": "Answer the question based on the given documents. Only give me the answer and do not output any other words.\n\nThe following are given documents.\n\n{context}\n\nAnswer the question based on the given documents. Only give me the answer and do not output any other words.\n\nQuestion: {query}",  # noqa: E501
        "answer_prefix": " Answer:",
    },
}

# scripts/synthetic.yaml, the eight paper tasks (PROTOCOL §4)
SYNTHETIC = {
    "niah_single_2": ("niah", dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers",
                                   num_needle_k=1, num_needle_v=1, num_needle_q=1)),
    "niah_multikey_2": ("niah", dict(type_haystack="needle", type_needle_k="words", type_needle_v="numbers",
                                     num_needle_k=1, num_needle_v=1, num_needle_q=1)),
    "niah_multivalue": ("niah", dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers",
                                     num_needle_k=1, num_needle_v=4, num_needle_q=1)),
    "niah_multiquery": ("niah", dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers",
                                     num_needle_k=1, num_needle_v=1, num_needle_q=4)),
    "vt": ("variable_tracking", dict(type_haystack="noise", num_chains=1, num_hops=4)),
    "cwe": ("common_words_extraction", dict(freq_cw=30, freq_ucw=3, num_cw=10)),
    "fwe": ("freq_words_extraction", dict(alpha=2.0)),
    "qa_2": ("qa", dict(dataset="hotpotqa")),
}
PAPER_TASKS = list(SYNTHETIC)
NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."


class EssayExhausted(RuntimeError):
    """The sample needs more essay words than the reproducible part of RULER's haystack holds (D2)."""


# ---------------------------------------------------------------------------
# scoring (scripts/eval/evaluate.py, scripts/eval/synthetic/constants.py)
# ---------------------------------------------------------------------------

def postprocess_pred(predict_str):
    predict_str = predict_str.strip()
    predict_str = re.sub(r"[\x00-\x1f]", "\n", predict_str).strip()
    return predict_str


def string_match_part(preds, refs):
    score = sum([max([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) for pred, ref in zip(preds, refs, strict=False)]) \
        / len(preds) * 100
    return round(score, 2)


def string_match_all(preds, refs):
    score = sum([sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) / len(ref)
                 for pred, ref in zip(preds, refs, strict=False)]) / len(preds) * 100
    return round(score, 2)


METRIC = {"niah": "all", "variable_tracking": "all", "common_words_extraction": "all",
          "freq_words_extraction": "all", "qa": "part"}


def sample_score(task, pred, refs):
    """One sample's term of RULER's metric, in [0, 1] (the per-sample unit the paired bootstrap resamples)."""
    pred = postprocess_pred(pred).lower()
    hits = [1.0 if r.lower() in pred else 0.0 for r in refs]
    return max(hits) if METRIC[SYNTHETIC[task][0]] == "part" else sum(hits) / len(hits)


def task_score(task, preds, refs):
    fn = string_match_part if METRIC[SYNTHETIC[task][0]] == "part" else string_match_all
    return fn([postprocess_pred(p) for p in preds], refs)


# ---------------------------------------------------------------------------
# assets
# ---------------------------------------------------------------------------

class Assets:
    """The data RULER's generators read, from a local cache directory (never committed)."""

    def __init__(self, root):
        self.root = Path(root)
        self._cache = {}

    def _get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def wordlist(self, name):
        def load():
            with open(self.root / "wonderwords" / name, encoding="utf-8") as f:
                return [w.rstrip() for w in f.readlines()]
        return self._get(name, load)

    def essay_text(self):
        def load():
            files = sorted((self.root / "essays").glob("*.txt"))
            if not files:
                raise FileNotFoundError("no essays under %s (run fetch-assets)" % (self.root / "essays"))
            return "".join(p.read_text(encoding="utf-8") for p in files)
        return self._get("essay", load)

    def essay_haystack(self):
        return self._get("haystack", lambda: re.sub(r"\s+", " ", self.essay_text()).split(" "))

    def english_words(self):
        def load():
            with open(self.root / "english_words.json", encoding="utf-8") as f:
                return list(json.load(f).values())
        return self._get("english", load)

    def hotpotqa(self):
        def load():
            with open(self.root / "hotpotqa.json", encoding="utf-8") as f:
                data = json.load(f)
            return read_hotpotqa(data)
        return self._get("hotpot", load)


def read_hotpotqa(data):
    total_docs = [f"{t}\n{''.join(p)}" for d in data for t, p in d["context"]]
    total_docs = sorted(list(set(total_docs)))
    total_docs_dict = {c: idx for idx, c in enumerate(total_docs)}
    total_qas = []
    for d in data:
        total_qas.append({
            "query": d["question"],
            "outputs": [d["answer"]],
            "context": [total_docs_dict[f"{t}\n{''.join(p)}"] for t, p in d["context"]],
        })
    return total_qas, total_docs


def fetch_assets(root):
    """Download every asset once (one at a time) and return {relative path: sha256}."""
    root = Path(root)
    got = {}
    for name in ("nounlist.txt", "adjectivelist.txt", "verblist.txt"):
        url = ("https://raw.githubusercontent.com/mrmaxguns/wonderwordsmodule/%s/wonderwords/assets/%s"
               % (WONDERWORDS_TAG, name))
        got["wonderwords/" + name] = common.fetch(url, root / "wonderwords" / name)
    got["english_words.json"] = common.fetch(ENGLISH_WORDS_URL, root / "english_words.json", ENGLISH_WORDS_SHA256)
    got["PaulGrahamEssays_URLs.txt"] = common.fetch(ESSAY_URLS, root / "PaulGrahamEssays_URLs.txt")
    for line in (root / "PaulGrahamEssays_URLs.txt").read_text(encoding="utf-8").splitlines():
        url = line.strip()
        if not url or ".html" in url:
            continue   # D2: the scraped half is not reproduced
        name = url.split("/")[-1]
        raw = ("https://raw.githubusercontent.com/gkamradt/LLMTest_NeedleInAHaystack/%s/needlehaystack/"
               "PaulGrahamEssays/%s" % (ESSAY_COMMIT, name))
        got["essays/" + name] = common.fetch(raw, root / "essays" / name)
    got["hotpotqa.json"] = common.fetch(HOTPOT_URL, root / "hotpotqa.json")
    common.atomic_write_json(root / "assets-manifest.json", {
        "ruler_commit": RULER_COMMIT, "essay_commit": ESSAY_COMMIT, "wonderwords": WONDERWORDS_TAG,
        "hotpot_url": HOTPOT_URL, "files": got})
    return got


# ---------------------------------------------------------------------------
# generators
# ---------------------------------------------------------------------------

def split_sentences(text):
    """D1: stand-in for nltk sent_tokenize: split after . ! ? (+ closing quotes/brackets) followed by whitespace."""
    out, start = [], 0
    for m in re.finditer(r"[.!?][\"')\]]*\s+", text):
        nxt = text[m.end():m.end() + 1]
        if nxt and not nxt.islower():
            out.append(text[start:m.end()].strip())
            start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


DEPTHS = list(np.round(np.linspace(0, 100, num=40, endpoint=True)).astype(int))


SENTINEL = "\x00RULER_TASK_TEMPLATE\x00"


def _esc(text):
    return text.replace("{", "{{").replace("}", "}}")


def build_template(task_kind, model_template):
    """RULER prepare.py: model template around the task template, then the answer prefix.

    ``model_template``: a template.py string with ``{task_template}`` (``base`` = ``"{task_template}"``), or a rendered
    chat template ``{"prefix", "suffix"}`` (braces in it are escaped for the generators' ``str.format``).
    """
    task, prefix = TASKS[task_kind]["template"], TASKS[task_kind]["answer_prefix"]
    if isinstance(model_template, dict):
        return _esc(model_template["prefix"]) + task + _esc(model_template["suffix"]) + prefix
    return model_template.format(task_template=task) + prefix


def chat_model_template(chat_template, bos_token="", eos_token="", enable_thinking=False):
    """Render the model's own chat template (Jinja, as HF does) around one user turn, generation prompt appended,
    no system prompt, thinking disabled (``enable_thinking=False``: Qwen3/Qwen3.5 emit an empty think block).

    The BOS text is stripped from the front when the template prints it: the tokenizer adds BOS itself.
    """
    import jinja2  # a dependency of the pinned transformers
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals.update(raise_exception=raise_exception, strftime_now=lambda f: "")
    rendered = env.from_string(chat_template).render(
        messages=[{"role": "user", "content": SENTINEL}], add_generation_prompt=True,
        enable_thinking=enable_thinking, bos_token=bos_token, eos_token=eos_token)
    if rendered.count(SENTINEL) != 1:
        raise ValueError("chat template did not place the user turn exactly once")
    stripped = bool(bos_token) and rendered.startswith(bos_token)
    if stripped:
        rendered = rendered[len(bos_token):]
    prefix, suffix = rendered.split(SENTINEL)
    return {"prefix": prefix, "suffix": suffix, "enable_thinking": enable_thinking, "bos_stripped": stripped,
            "sha256": common.sha256_text(rendered), "template_sha256": common.sha256_text(chat_template)}


def gguf_chat_meta(path):
    """The GGUF's ``tokenizer.chat_template`` and its BOS / EOS token texts (gguf-py, a dev dependency)."""
    from gguf import GGUFReader

    r = GGUFReader(str(path))

    def field_str(f, i=0):
        return bytes(f.parts[f.data[i]]).decode("utf-8")

    def field_int(key):
        f = r.fields.get(key)
        return None if f is None else int(f.parts[f.data[0]][0])

    tmpl = r.fields.get("tokenizer.chat_template")
    toks = r.fields.get("tokenizer.ggml.tokens")
    bos, eos = field_int("tokenizer.ggml.bos_token_id"), field_int("tokenizer.ggml.eos_token_id")
    return {"chat_template": field_str(tmpl) if tmpl is not None else None,
            "bos_token": field_str(toks, bos) if toks is not None and bos is not None else "",
            "eos_token": field_str(toks, eos) if toks is not None and eos is not None else ""}


def model_template_from_gguf(path, enable_thinking=False):
    meta = gguf_chat_meta(path)
    if not meta["chat_template"]:
        raise ValueError("%s has no tokenizer.chat_template; pass --model-template base" % path)
    mt = chat_model_template(meta["chat_template"], meta["bos_token"], meta["eos_token"], enable_thinking)
    mt["source"] = "gguf:tokenizer.chat_template"
    return mt


def _split_prefix(task_kind, input_text):
    i = input_text.rfind(TASKS[task_kind]["answer_prefix"][:10])
    return input_text[:i], input_text[i:]


def _retry(gen, count, used, incremental, max_seq_length, extra=0):
    """RULER's ``while True: try ... except: used -= incremental`` loop, minus the infinite spin (D5)."""
    while True:
        out = gen(used)
        length = count(out[0]) + extra
        if length <= max_seq_length:
            return out, length, used
        if used > incremental:
            used -= incremental
        else:
            raise RuntimeError("smallest haystack (%d) still gives %d > %d tokens" % (used, length, max_seq_length))


def _search(gen, count, lower, upper, max_seq_length, extra):
    best = None
    while lower <= upper:
        mid = (lower + upper) // 2
        text = gen(mid)[0]
        if count(text) + extra <= max_seq_length:
            best, lower = mid, mid + 1
        else:
            upper = mid - 1
    return best


class _Niah:
    def __init__(self, a, assets, seed, template, args_max):
        self.a = dict(a)
        self.a["num_needle_k"] = max(self.a["num_needle_k"], self.a["num_needle_q"])
        self.seed, self.template, self.args_max = seed, template, args_max
        self.rng = random.Random(seed)
        self.needle = "One of the special magic {type_needle_v} for {key} is: {value}."
        if self.a["type_haystack"] == "essay":
            self.haystack = assets.essay_haystack()
        elif self.a["type_haystack"] == "noise":
            self.haystack = NOISE
        else:
            self.haystack = self.needle
        self.assets = assets
        self._words = None

    def words(self):
        if self._words is None:
            nouns, adjs = self.assets.wordlist("nounlist.txt"), self.assets.wordlist("adjectivelist.txt")
            self._words = sorted(list(set([f"{adj}-{noun}" for adj in adjs for noun in nouns])))
        return self._words

    def rand(self, kind):
        if kind == "numbers":
            return str(self.rng.randint(10 ** 6, 10 ** 7 - 1))
        if kind == "words":
            return self.rng.choice(self.words())
        if kind == "uuids":
            return str(uuid.UUID(int=self.rng.getrandbits(128), version=4))
        raise NotImplementedError(kind)

    def gen(self, num_haystack):
        a, rng = self.a, self.rng
        keys, values, needles = [], [], []
        for _ in range(a["num_needle_k"]):
            keys.append(self.rand(a["type_needle_k"]))
            value = []
            for _ in range(a["num_needle_v"]):
                value.append(self.rand(a["type_needle_v"]))
                needles.append(self.needle.format(type_needle_v=a["type_needle_v"], key=keys[-1], value=value[-1]))
            values.append(value)
        random.Random(self.seed).shuffle(needles)
        if a["type_haystack"] == "essay":
            hay = self.haystack
            if num_haystack <= len(hay):
                text = " ".join(hay[:num_haystack])
            else:
                repeats = (num_haystack + len(hay) - 1) // len(hay)
                text = " ".join((hay * repeats)[:num_haystack])
            sents = split_sentences(text.strip())
            pos = [0] + sorted([int(len(sents) * (depth / 100)) for depth in rng.sample(DEPTHS, len(needles))]) \
                + [len(sents)]
            parts = []
            for i in range(1, len(pos)):
                parts.append(" ".join(sents[pos[i - 1]:pos[i]]))
                if i - 1 < len(needles):
                    parts.append(needles[i - 1])
            context = " ".join(parts)
        else:
            if a["type_haystack"] == "noise":
                sentences = [self.haystack] * num_haystack
            else:
                sentences = [self.haystack.format(type_needle_v=a["type_needle_v"], key=self.rand(a["type_needle_k"]),
                                                  value=self.rand(a["type_needle_v"])) for _ in range(num_haystack)]
            indexes = sorted(rng.sample(range(num_haystack), len(needles)), reverse=True)
            for index, element in zip(indexes, needles, strict=False):
                sentences.insert(index, element)
            context = "\n".join(sentences)
        indices = rng.sample(range(a["num_needle_k"]), a["num_needle_q"])
        queries = [keys[i] for i in indices]
        answers = [x for i in indices for x in values[i]]
        query = ", ".join(queries[:-1]) + ", and " + queries[-1] if len(queries) > 1 else queries[0]
        template, tnv = self.template, a["type_needle_v"]
        if a["num_needle_q"] * a["num_needle_v"] == 1:
            template = template.replace("Some", "A").replace("are all", "is").replace("are", "is") \
                .replace("answers", "answer")
            tnv = tnv[:-1]
        return template.format(type_needle_v=tnv, context=context, query=query), answers

    def samples(self, num_samples, max_seq_length, count, pre_samples=0):
        ttg = TASKS["niah"]["tokens_to_generate"]
        th = self.a["type_haystack"]
        incremental = {"essay": 500, "noise": 25, "needle": 25}[th]
        if th != "essay" and self.args_max < 4096:
            incremental = 5
        tph = count(self.gen(incremental)[0]) / incremental
        upper = max(int((max_seq_length / tph) * 3), incremental * 2)
        n = _search(self.gen, count, incremental, upper, max_seq_length, ttg) or incremental
        out = []
        for index in range(num_samples):
            (text, answer), length, used = _retry(self.gen, count, n, incremental, max_seq_length, ttg)
            if th == "essay" and used > len(self.haystack):
                raise EssayExhausted("needs %d essay words, the reproducible haystack has %d" % (used, len(self.haystack)))
            inp, prefix = _split_prefix("niah", text)
            out.append({"index": index, "input": inp, "outputs": answer, "length": length, "answer_prefix": prefix,
                        "haystack_units": used})
        return out


class _VT:
    def __init__(self, a, assets, seed, template, args_max):
        self.a, self.template, self.args_max = a, template, args_max
        self.rng = random.Random(seed)
        self.np = np.random.RandomState(seed)
        if a["type_haystack"] != "noise":
            raise NotImplementedError("vt: only the paper's noise haystack is ported")

    def chains(self, num_chains, num_hops, is_icl):
        rng = self.rng
        k = 5 if not is_icl else 3
        num_hops = num_hops if not is_icl else min(10, num_hops)
        vars_all = ["".join(rng.choices(string.ascii_uppercase, k=k)).upper() for _ in range((num_hops + 1) * num_chains)]
        while len(set(vars_all)) < num_chains * (num_hops + 1):
            vars_all.append("".join(rng.choices(string.ascii_uppercase, k=k)).upper())
        vars_ret, chains_ret = [], []
        for i in range(0, len(vars_all), num_hops + 1):
            this_vars = vars_all[i:i + num_hops + 1]
            vars_ret.append(this_vars)
            if is_icl:
                this_chain = [f"VAR {this_vars[0]} = 12345"]
            else:
                this_chain = [f"VAR {this_vars[0]} = {str(self.np.randint(10000, 99999))}"]
            for j in range(num_hops):
                this_chain.append(f"VAR {this_vars[j + 1]} = VAR {this_vars[j]} ")
            chains_ret.append(this_chain)
        return vars_ret, chains_ret

    def gen(self, num_noises, is_icl):
        nc, nh = self.a["num_chains"], self.a["num_hops"]
        vars_, chains = self.chains(nc, nh, is_icl)
        value = chains[0][0].split("=")[-1].strip()
        sentences = [NOISE] * num_noises
        for chain in chains:
            positions = list(sorted(self.rng.sample(range(len(sentences)), len(chain))))
            for insert_pi, j in zip(positions, range(len(chain)), strict=False):
                sentences.insert(insert_pi + j, chain[j])
        context = "\n".join(sentences).replace(". \n", ".\n")
        template = self.template
        full = TASKS["variable_tracking"]["template"] + TASKS["variable_tracking"]["answer_prefix"]
        if is_icl and template != full:
            template = full
        return template.format(context=context, query=value, num_v=nh + 1), vars_[0]

    def randomize_icl(self, icl_example):
        icl_tgt = icl_example.strip().split()[-self.a["num_hops"] - 1:]
        for item in icl_tgt:
            new_item = "".join(self.rng.choices(string.ascii_uppercase, k=len(item))).upper()
            icl_example = icl_example.replace(item, new_item)
        return icl_example.replace("12345", str(self.np.randint(10000, 99999)))

    def _run(self, num_samples, max_seq_length, count, icl_example=None, final=False):
        ttg = TASKS["variable_tracking"]["tokens_to_generate"] if icl_example is not None else 0
        add_fewshot = True
        if icl_example:
            incremental = 10
            if self.args_max < 4096:
                incremental = 5
        else:
            incremental = 5
        example_tokens = 0
        if add_fewshot and icl_example is not None:
            icl_example = icl_example["input"] + " " + " ".join(icl_example["outputs"]) + "\n"
            example_tokens = count(icl_example)
        is_icl = add_fewshot and icl_example is None

        def gen(n):
            return self.gen(n, is_icl)

        tph = count(gen(incremental)[0]) / incremental
        upper = max(int((max_seq_length / tph) * 3), incremental * 2)
        n = _search(gen, count, incremental, upper, max_seq_length, example_tokens + ttg) or incremental
        out = []
        for index in range(num_samples):
            used = n
            while True:
                text, answer = gen(used)
                if add_fewshot and icl_example is not None:
                    cutoff = text.index(TASKS["variable_tracking"]["template"][:20])
                    text = text[:cutoff] + self.randomize_icl(icl_example) + "\n" + text[cutoff:]
                length = count(text) + ttg
                if length <= max_seq_length:
                    break
                if used > incremental:
                    used -= incremental
                else:
                    raise RuntimeError("vt: smallest haystack overflows")
            if final:
                inp, prefix = _split_prefix("variable_tracking", text)
                out.append({"index": index, "input": inp, "outputs": answer, "length": length,
                            "answer_prefix": prefix, "haystack_units": used})
            else:
                out.append({"index": index, "input": text, "outputs": answer, "length": length})
        return out

    def samples(self, num_samples, max_seq_length, count, pre_samples=0):
        icl = self._run(1, 500, count)[0]
        return self._run(num_samples, max_seq_length, count, icl_example=icl, final=True)


class _CWE:
    def __init__(self, a, assets, seed, template, args_max):
        self.a, self.template, self.args_max, self.seed = a, template, args_max, seed
        self.rng = random.Random(seed)
        words = assets.wordlist("nounlist.txt") + assets.wordlist("adjectivelist.txt") + assets.wordlist("verblist.txt")
        words = sorted(list(set(words)))
        random.Random(seed).shuffle(words)
        self.words = words
        self.assets = assets

    def example(self, num_words, common_repeats=30, uncommon_repeats=3, common_nums=10):
        if num_words <= len(self.words):
            full = self.rng.sample(self.words, num_words)
        else:
            full = self.rng.sample(self.assets.english_words(), num_words)
        common, uncommon = full[:common_nums], full[common_nums:]
        word_list = common * int(common_repeats) + uncommon * int(uncommon_repeats)
        random.Random(self.seed).shuffle(word_list)
        return " ".join([f"{i + 1}. {w}" for i, w in enumerate(word_list)]), common

    def gen(self, num_words):
        a, shots = self.a, []
        if self.args_max < 4096:
            shots.append(self.example(20, 3, 1, a["num_cw"]))
            context, answer = self.example(num_words, 6, 1, a["num_cw"])
        else:
            shots.append(self.example(40, 10, 3, a["num_cw"]))
            context, answer = self.example(num_words, a["freq_cw"], a["freq_ucw"], a["num_cw"])
        for n in range(len(shots)):
            shots[n] = self.template.format(num_cw=a["num_cw"], context=shots[n][0], query="") + " " + \
                " ".join([f"{i + 1}. {w}" for i, w in enumerate(shots[n][1])])
        few = "\n".join(shots)
        return few + "\n" + self.template.format(num_cw=a["num_cw"], context=context, query=""), answer

    def samples(self, num_samples, max_seq_length, count, pre_samples=0):
        ttg, incremental = TASKS["common_words_extraction"]["tokens_to_generate"], 10
        tpw = count(self.gen(4096)[0]) / 4096
        upper = max(int(max_seq_length // tpw) * 2, incremental * 2)
        n = _search(self.gen, count, incremental, upper, max_seq_length, ttg) or incremental
        out = []
        for index in range(num_samples):
            (text, answer), length, used = _retry(self.gen, count, n, incremental, max_seq_length, ttg)
            inp, prefix = _split_prefix("common_words_extraction", text)
            out.append({"index": index, "input": inp, "outputs": answer, "length": length, "answer_prefix": prefix,
                        "haystack_units": used})
        return out


class _FWE:
    def __init__(self, a, assets, seed, template, args_max):
        if a["alpha"] != 2.0:
            raise NotImplementedError("fwe: only alpha=2.0 (zeta = pi^2/6) is ported (D4)")
        self.a, self.template, self.seed = a, template, seed
        self.rng = random.Random(seed)
        self.zeta = math.pi ** 2 / 6

    def gen(self, max_len, count, num_words=-1, coded_wordlen=6, vocab_size=2000, incremental=10, alpha=2.0):
        rng = self.rng
        vocab = ["".join(rng.choices(string.ascii_lowercase, k=coded_wordlen)) for _ in range(vocab_size)]
        while len(set(vocab)) < vocab_size:
            vocab.append("".join(rng.choices(string.ascii_lowercase, k=coded_wordlen)))
        vocab = sorted(list(set(vocab)))
        random.Random(self.seed).shuffle(vocab)
        vocab[0] = "..."

        def gen_text(nw):
            k = np.arange(1, len(vocab) + 1)
            cnt = nw * (k ** -alpha) / self.zeta
            sampled = [[w] * zi for w, zi in zip(vocab, cnt.astype(int), strict=False)]
            sampled = [x for wl in sampled for x in wl]
            random.Random(self.seed).shuffle(sampled)
            return self.template.format(context=" ".join(sampled), query=""), vocab[1:4]

        if num_words > 0:
            text, answer = gen_text(num_words)
            while count(text) > max_len:
                num_words -= incremental
                text, answer = gen_text(num_words)
        else:
            num_words = max_len // coded_wordlen
            text, answer = gen_text(num_words)
            while count(text) < max_len:
                num_words += incremental
                text, answer = gen_text(num_words)
            num_words -= incremental
        text, answer = gen_text(num_words)
        return text, answer, num_words

    def samples(self, num_samples, max_seq_length, count, pre_samples=0):
        ttg = TASKS["freq_words_extraction"]["tokens_to_generate"]
        max_seq_length -= ttg
        vocab_size = max_seq_length // 50
        kw = dict(coded_wordlen=6, vocab_size=vocab_size, incremental=max_seq_length // 32, alpha=self.a["alpha"])
        _, _, nwords = self.gen(max_seq_length, count, **kw)
        out = []
        for index in range(num_samples):
            text, answer, _ = self.gen(max_seq_length, count, num_words=nwords, **kw)
            length = count(text) + ttg
            inp, prefix = _split_prefix("freq_words_extraction", text)
            out.append({"index": index, "input": inp, "outputs": answer, "length": length, "answer_prefix": prefix,
                        "haystack_units": nwords})
        return out


class _QA:
    def __init__(self, a, assets, seed, template, args_max):
        if a["dataset"] != "hotpotqa":
            raise NotImplementedError("qa: only hotpotqa (qa_2) is ported")
        self.template, self.seed = template, seed
        self.rng = random.Random(seed)
        self.qas, self.docs = assets.hotpotqa()

    def gen(self, index, num_docs):
        q = self.qas[index]
        curr_docs, curr_more = q["context"], q.get("more_context", [])
        if num_docs < len(self.docs):
            if (num_docs - len(curr_docs)) > len(curr_more):
                skip = set(curr_docs + curr_more)
                addition = [i for i in range(len(self.docs)) if i not in skip]
                all_docs = curr_docs + curr_more + self.rng.sample(
                    addition, max(0, num_docs - len(curr_docs) - len(curr_more)))
            else:
                all_docs = curr_docs + self.rng.sample(curr_more, num_docs - len(curr_docs))
            all_docs = [self.docs[i] for i in all_docs]
        else:
            repeats = (num_docs + len(self.docs) - 1) // len(self.docs)
            all_docs = (self.docs * repeats)[:num_docs]
        random.Random(self.seed).shuffle(all_docs)
        context = "\n\n".join([f"Document {i + 1}:\n{d}" for i, d in enumerate(all_docs)])
        return self.template.format(context=context, query=q["query"]), q["outputs"]

    def samples(self, num_samples, max_seq_length, count, pre_samples=0):
        ttg, incremental = TASKS["qa"]["tokens_to_generate"], 10
        tpd = count(self.gen(0, incremental)[0]) / incremental
        upper = max(int((max_seq_length / tpd) * 3), incremental * 2)
        n = _search(lambda m: self.gen(0, m), count, incremental, upper, max_seq_length, ttg) or incremental
        out = []
        for index in range(num_samples):
            (text, answer), length, used = _retry(lambda m, i=index: self.gen(i + pre_samples, m), count, n,
                                                  incremental, max_seq_length, ttg)
            inp, prefix = _split_prefix("qa", text)
            out.append({"index": index, "input": inp, "outputs": answer, "length": length, "answer_prefix": prefix,
                        "haystack_units": used, "question_index": index + pre_samples})
        return out


GENERATORS = {"niah": _Niah, "variable_tracking": _VT, "common_words_extraction": _CWE,
              "freq_words_extraction": _FWE, "qa": _QA}


def generate(task, max_seq_length, num_samples, count, assets, seed=42, model_template="{task_template}",
             pre_samples=0):
    """RULER samples for one task at one length; ``count(text)`` = tokens in the model's tokenizer.

    Each sample carries ``prompt`` (= input + answer_prefix, what RULER sends) and ``max_new`` (the task's
    tokens_to_generate).
    """
    kind, a = SYNTHETIC[task]
    template = build_template(kind, model_template)
    g = GENERATORS[kind](a, assets, seed, template, max_seq_length)
    rows = g.samples(num_samples, max_seq_length, count, pre_samples)
    for r in rows:
        r.update(task=task, L=max_seq_length, seed=seed, prompt=r["input"] + r["answer_prefix"],
                 max_new=TASKS[kind]["tokens_to_generate"], id="%s/%d/%d" % (task, max_seq_length, r["index"]))
    return rows


def seeds_for(pilot, base_seed, num_final):
    """(seed, pre_samples): pilot draws from another seed, and its qa questions start after the final ones."""
    return (base_seed + 1000, num_final) if pilot else (base_seed, 0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch-assets")
    f.add_argument("--assets", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--assets", required=True)
    g.add_argument("--gguf", required=True)
    g.add_argument("--tokenizer", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--lengths", required=True)
    g.add_argument("--tasks", default=",".join(PAPER_TASKS))
    g.add_argument("--num-samples", type=int, default=30)
    g.add_argument("--num-final", type=int, default=30, help="final sample count (pilot qa questions start after it)")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--model-template", default="chat",
                   help="chat (the GGUF's own template, thinking off; default), base, or a template.py string")
    a = p.parse_args(argv)
    if a.cmd == "fetch-assets":
        print(json.dumps(fetch_assets(a.assets), indent=2))
        return 0
    assets = Assets(a.assets)
    tok = common.LlamaTokenize(a.tokenizer, a.gguf)
    cache = {}

    def ids(text):
        if text not in cache:
            cache.clear()
            cache[text] = tok(text, add_bos=True, parse_special=True)
        return cache[text]

    out = Path(a.out)
    seed, pre = seeds_for(a.pilot, a.seed, a.num_final)
    if a.model_template == "chat":
        mt = model_template_from_gguf(a.gguf)
    elif a.model_template == "base":
        mt = "{task_template}"
    else:
        mt = a.model_template
    files = {}
    for task in a.tasks.split(","):
        for L in [int(x) for x in a.lengths.split(",")]:
            rows = generate(task, L, a.num_samples, lambda t: len(ids(t)), assets, seed, mt, pre)
            path = out / ("%s-%d.jsonl" % (task, L))
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                for r in rows:
                    r["tokens"] = ids(r["prompt"])
                    r["n_prompt"] = len(r["tokens"])
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            files[path.name] = common.sha256_file(path)
    common.atomic_write_json(out / "manifest.json", {
        "schema": "dkv-paper-ruler/1", "created": common.iso_now(), "ruler_commit": RULER_COMMIT,
        "tasks": a.tasks.split(","), "lengths": a.lengths, "num_samples": a.num_samples, "seed": seed,
        "pre_samples": pre, "pilot": a.pilot, "model_template": mt,
        "gguf": a.gguf, "gguf_sha256": common.sha256_file(a.gguf), "tokenizer_sha256": common.sha256_file(a.tokenizer),
        "length_unit": "tokens of input+answer_prefix in the GGUF tokenizer, BOS included, + max_new",
        "deviations": ["D1 regex sentence split", "D2 essay haystack = gkamradt part only, overflow refused",
                       "D3 wonderwords " + WONDERWORDS_TAG, "D4 zeta(2)=pi^2/6", "D5 retry raises", "D6 BOS counted"],
        "assets": json.loads((Path(a.assets) / "assets-manifest.json").read_text(encoding="utf-8")),
        "files": files})
    return 0


if __name__ == "__main__":
    sys.exit(main())
