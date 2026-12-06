"""#137: RULER task accuracy with free-running decode, E1 (bf16), E2 (plain q8_0), E3 (plain q4_0), A16 (#121) and SFA16 (#147).

The rule is registered on #137 (c7452164668) with Amendments 1-4, before any main row ran:

- data: lighteval's RULER sets tokenised for Qwen3 (`SETS`, pinned), in Qwen3.5's non-thinking chat format (`chat`); four splits
  (`TASKS`). Measured with the Qwen3.5 tokenizer they are 65-68K and about 136K tokens: the readout names them by
  `SET_LABEL`, never 64K / 128K. The long pool's T cap (constants) does not gate this path.
- one item: prefill [0, L - K) once (bf16, exact), then per arm a free-running decode (arms.free_decode): the last K prompt
  tokens teacher-forced through the arm, then greedy on the arm's own tokens to an EOS id or max_new. K (98) is the longest
  question suffix of the four splits, measured over all their rows; a longer one is refused.
- the pilot (rows 400-403, E1 / E2 / E3 only): E1 first on 2 rows per task per length; a task with E1 right on 0 of those
  4 is dropped (the fast cut), else it runs the full pilot and is dropped when E1 is right on fewer than 25% of its 8. The
  pilot fixes r, gap3 (surviving tasks only) and the main run's max_new (Amendment 2: min(256, max(64, 2 x E1's longest
  pilot answer up to its first newline))); a pilot answer that hits its cap is re-run once at 4x. A capped answer is scored
  by substring like any other (Amendment 2: RULER scores by substring, so a right answer with run-on text stays right).
- the main run (rows 0..N-1, all four arms, round-robin over length x task), then verdict_137: H1 (loss vs E2 <=
  max(2, ceil(N_main r / 2))) and H2 (net win over E3 > 0 when gap3 >= 2, else >= 0).
- an item is right (✓) when every reference is in the answer (string_match_all = 1, Amendment 2); accuracy is the mean
  string_match_all x 100, RULER's own number.
- the smoke uses rows 300-303 (Amendment 2: neither pilot nor main, no score written; main N <= 300) and logs whether E1
  emits EOS; the main run stops before any row when the smoke's seconds project it past --budget-min (Amendment 2's
  190, set to 180 in PR #144's review so the plan keeps a 10 min margin).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from phase1a import ablation, arms, cache_sim
from phase1a.constants import BUILD_LABEL, SINK, STOP_EXIT, W_RECENT, M, P
from phase1a.replay import Stop, load_model, write_json_atomic

SETS = {65536: ('lighteval/RULER-65536-Qwen-3', 'd03368e6a46a8947e8bab720ed49223b26c288ce'),
        131072: ('lighteval/RULER-131072-Qwen-3', '8fcfee3bd95baa1b6bb03bd2e58d3a6b239c8055')}
SET_LABEL = {65536: 'RULER-65K set (65–68K)', 131072: 'RULER-131K set (≈ 136K)'}
TASKS = ('niah_single_2', 'niah_multikey_2', 'niah_multikey_3', 'vt')
FILE_SHA = {   # the LFS sha256 of each parquet at the pinned revision (HfApi.dataset_info, files_metadata)
    (65536, 'niah_single_2'): '562038b8fefed83c5e3b379cd588d74bcdb7c364d2cae4ab01adaf3732c3b461',
    (65536, 'niah_multikey_2'): 'e5126f1036fae04259fc129d5bf64c0dc43fc4ea9b4936426bb49ba67513b266',
    (65536, 'niah_multikey_3'): '37062c1ad9bece28824a26cf0a729606333154346a58411021a4515c32971553',
    (65536, 'vt'): '64973103f61b05ea4a0979a48bba7846ca2b1d5bab45c954a76daf1b7b7bfbc2',
    (131072, 'niah_single_2'): '950286be99bcc9706c46a3ae5b0b83cdcddc900dca5df00c0e6e4372dfc759fa',
    (131072, 'niah_multikey_2'): '8f8f7422087a7ebb9ca09e6da0de506e60796e31742423c1bd535f0aacc75c2d',
    (131072, 'niah_multikey_3'): '56a0c73aca8207c0df9aebb11d8aa51cdc64372b4a16ad3bd73be80090d25f98',
    (131072, 'vt'): '7b248b6f23482658a1509f1f1ec3f322464ac8ad3d013666bc7ce2e564ae6cec'}
# the question suffix starts at the last marker (vt carries a one-shot example with its own question first), right after a
# newline; measured with the Qwen3.5-4B tokenizer (rev 851bf6e) over all 500 rows of each split in both sets: the suffix
# is 28-42 tokens (niah_single_2, niah_multikey_2), 72-98 (niah_multikey_3, its uuid key twice), 55 (vt)
MARK = {'niah_single_2': 'What is the special magic', 'niah_multikey_2': 'What is the special magic',
        'niah_multikey_3': 'What is the special magic', 'vt': 'Question: Find all variables'}
MARK_COUNT = {'vt': 2}
# Amendment 3: RULER's own chat format. The question goes in the user turn; the answer prefix after an empty think block, as
# Qwen3.5's apply_chat_template(add_generation_prompt=True, enable_thinking=False) writes it (rev 851bf6e)
ANSWER = {'niah_single_2': 'The special magic', 'niah_multikey_2': 'The special magic', 'niah_multikey_3': 'The special magic',
          'vt': 'Answer: According to the chain'}
CHAT_PRE = '<|im_start|>user\n'
CHAT_POST = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
K = 110                                        # Amendment 3: 98 measured raw + the 9-token CHAT_POST, +3 margin
MAX_NEW_PILOT = 64
RERUN = 4                                      # Amendment 1: a capped pilot answer is re-run once at 4x its cap
MAIN_MIN_NEW, MAIN_MAX_NEW = 64, 256          # Amendment 2: the main run's max_new lies in [64, 256]
ARMS_137 = ('E1', 'E2', 'E3', 'A16', 'SFA16')  # Amendment 4: #147 picked SFA16, added beside A16 before any main row
CANDS_137 = ('A16', 'SFA16')                   # DKV arms: never run on the pilot or on pilot rows
PILOT_ARMS = ('E1', 'E2', 'E3')                # DKV arms never run on the pilot
PILOT_ROWS, MIN_ROWS = (400, 401, 402, 403), 404
FAST_CUT_SLOTS = (0, 1)                        # E1 first on the first 2 pilot rows per task per length
PILOT_INDEX = range(400, 500)                  # the pilot's index range: A16 is refused on any of these rows
SMOKE_ROWS = (300, 301, 302, 303)              # Amendment 2: the smoke's rows, disjoint from the pilot and main (0..N-1)
MAIN_MAX_N = SMOKE_ROWS[0]
N_MAIN = 12
DROP_BELOW = 0.25
RING_C_137 = 64                                # #121's A16 ring; misses counted from the selection log, not simulated
LAYOUT = dict(P=P, sink=SINK, w_recent=W_RECENT, M=M)
STAGES = ('smoke', 'pilot', 'main')
DEVIATION = ('every arm\'s haystack hidden states come from the exact bf16 prefill; each arm still quantises the '
             'haystack\'s KV when it reads it (the usual convention in KV-quant papers: lenient for every arm, most for E3, '
             'so it works against "A16 above E3"); only the last K prompt tokens and the answer run through the arm')


# --- the rows ---------------------------------------------------------------------------------------------------------------

def parquet_name(task):
    return f'data/{task}-00000-of-00001.parquet'


def hf_path(L, task):
    """The pinned parquet from the HF cache (setup fetched it; later stages are offline)."""
    from huggingface_hub import hf_hub_download
    repo, rev = SETS[L]
    return hf_hub_download(repo, parquet_name(task), repo_type='dataset', revision=rev)


def fetch(path_of=hf_path, log=print):
    """Setup (online): every set x task parquet at its pinned revision, its sha256 checked, MATCH / MISMATCH printed."""
    from colab.bundle import sha256
    bad = []
    for L in SETS:
        for task in TASKS:
            got = sha256(path_of(L, task))
            ok = got == FILE_SHA[L, task]
            log(f"{'MATCH' if ok else 'MISMATCH'} {SETS[L][0]}@{SETS[L][1][:8]} {parquet_name(task)} {got}")
            bad += [] if ok else [(L, task)]
    if bad:
        raise SystemExit(f'RULER parquets differ from the pinned sha256: {bad}')


def load_split(L, task, path_of=hf_path):
    """[{index, input, outputs}] in index order; the index column is the row's position."""
    import pyarrow.parquet as pq
    rows = pq.read_table(path_of(L, task), columns=['index', 'input', 'outputs']).to_pylist()
    rows.sort(key=lambda r: r['index'])
    if [r['index'] for r in rows] != list(range(len(rows))):
        raise ValueError(f'{SETS[L][0]} {task}: the index column is not 0..{len(rows) - 1}')
    return rows


def pilot_rows(n_rows, log=print):
    """Amendment 1: rows 400-403 when the split has at least 404 rows, else its last 4 (logged)."""
    if n_rows >= MIN_ROWS:
        return PILOT_ROWS
    rows = tuple(range(n_rows - 4, n_rows))
    if rows[0] <= SMOKE_ROWS[-1]:
        raise ValueError(f'a split of {n_rows} rows: its last 4 {rows} would overlap the main rows (0..{MAIN_MAX_N - 1}) or '
                         f'the smoke rows {SMOKE_ROWS}')
    log(f'the split has {n_rows} rows (< {MIN_ROWS}): its pilot takes the last 4, {rows} (record it on #137)')
    return rows


def question_start(text, task):
    """The character offset of the question: the last marker, which must follow a newline; a row with another count of
    markers is refused."""
    mark, want = MARK[task], MARK_COUNT.get(task, 1)
    if text.count(mark) != want:
        raise ValueError(f'{task}: {text.count(mark)} question markers {mark!r}, want {want}')
    b = text.rfind(mark)
    if b < 1 or text[b - 1] != '\n':
        raise ValueError(f'{task}: the last question marker does not follow a newline')
    return b


def chat(text, task):
    """Amendment 3: the row in Qwen3.5's non-thinking chat format, RULER's split. The user turn holds the text up to the
    answer prefix (the last ANSWER marker, after the question); the assistant turn opens with an empty think block, then
    the answer prefix the model completes."""
    a = text.rfind(ANSWER[task])
    if a <= question_start(text, task):
        raise ValueError(f'{task}: no answer prefix {ANSWER[task]!r} after the question')
    return CHAT_PRE + text[:a].rstrip() + CHAT_POST + text[a:]


def encode(tokenizer, text, task, k=K):
    """(token ids [n] int64, the suffix's token count, n): the row in chat(), no other special tokens. The suffix is every
    token whose offset starts at or after question_start, CHAT_POST and the answer prefix included; one longer than k is
    refused."""
    text = chat(text, task)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    b = question_start(text, task)
    k_row = sum(1 for s, _ in enc['offset_mapping'] if s >= b)
    if k_row > k:
        raise ValueError(f'{task}: the question suffix is {k_row} tokens, longer than K = {k}')
    ids = torch.tensor(enc['input_ids'], dtype=torch.int64)
    return ids, k_row, len(ids)


def score(pred, refs):
    """RULER's string_match_all: the fraction of references found in the answer, case-insensitive."""
    p = pred.lower()
    return sum(1.0 for r in refs if r.lower() in p) / len(refs)


def correct(s):
    """An item is right (✓) when every reference is found."""
    return s == 1.0


# --- one item ---------------------------------------------------------------------------------------------------------------

def line_tokens(tokenizer, gen):
    """Amendment 2: an answer's length up to its first newline: the tokens before the first one whose text holds a line
    break (the whole answer when none does)."""
    for i, t in enumerate(gen):
        if '\n' in tokenizer.decode([t], skip_special_tokens=True):
            return i
    return len(gen)


def item_path(out, L, task, index):
    return Path(out) / 'items' / f'{L}-{task}-{index:03d}.json'


def _ring_misses(name, selected, m):
    """A DKV arm's ring misses, counted (not simulated: every selected unit is served): mean LRU misses per (step >= 1, layer)
    cell at #121/#147's C = 64 (ring_units: 1,024 units), from the int64 selection log (keys reach past int16 at 136K)."""
    lys = sorted(selected)
    sel = np.array([selected[ly] for ly in lys], dtype=np.int64).reshape(len(lys), -1, m).transpose(1, 0, 2)
    cells = cache_sim.lru_misses(sel, ablation.ring_units(name, c=RING_C_137))[1:].ravel()
    return float(cells.mean()) if cells.size else 0.0


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time()


def run_item(model, tokenizer, row, L, task, names, out, *, stage, max_new, eos, layout=LAYOUT, k=K, slot=None,
             think=None, decode=arms.free_decode, commit=None, card=None):
    """One RULER row: the arms in `names` not yet in its record, on one prefill, written as each finishes. A16 is refused in
    the pilot and on any pilot row. The pilot re-runs a capped answer once at RERUN x (a still-capped one is scored and
    flagged `capped`, and scored by substring like any other, Amendment 2); the smoke writes no score, logs whether E1
    emitted EOS and stops when E1 opens <think>."""
    if stage not in STAGES:
        raise ValueError(f'stage {stage!r}: want one of {STAGES}')
    if any(a in CANDS_137 for a in names) and (stage == 'pilot' or row['index'] in PILOT_INDEX):
        raise ValueError(f"DKV arms ({', '.join(CANDS_137)}) never run on the pilot: stage {stage}, row {row['index']}")
    path = item_path(out, L, task, row['index'])
    rec = json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    todo = [a for a in names if rec is None or a not in rec['arms']]
    if not todo:
        return rec
    ids, k_row, n = encode(tokenizer, row['input'], task, k)
    dev = next(model.parameters()).device
    ids = ids.to(dev)
    if rec is None:
        rec = dict(set=L, task=task, index=row['index'], stage=stage, slot=slot, n_tokens=n, k_row=k_row, k=k,
                   refs=list(row['outputs']), arms={}, harness_commit=commit, card=card,
                   build=f'{BUILD_LABEL} · {card}' if card else None)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = _sync()
    pre = arms.prefill(model, ids, n - k)
    rec['prefill_seconds'] = round(_sync() - t, 3)
    w = layout['w_recent']
    for name in todo:
        arm, att = ablation._arm(name)
        if att is ablation.AblationAttention:
            att = ablation._NoLog133
        m = ablation.budget(name, n + max_new * (RERUN if stage == 'pilot' else 1), w, P=layout['P'], sink=layout['sink'],
                            M=layout['M'])
        lay = dict(P=layout['P'], sink=layout['sink'], w_recent=w, M=m)
        cap, rerun = max_new, False
        while True:
            t = _sync()
            gen, stop, res = decode(model, pre, ids[n - k:], arm, max_new=cap, eos=eos, attention=att, **lay)
            sec = _sync() - t
            if stop == 'max_new' and stage == 'pilot' and not rerun:
                cap, rerun = cap * RERUN, True
                continue
            break
        e = dict(ids=[int(x) for x in gen], text=tokenizer.decode(gen, skip_special_tokens=True), n_gen=len(gen),
                 n_line=line_tokens(tokenizer, gen), stop=stop, max_new=cap, rerun=rerun, capped=stop == 'max_new',
                 seconds=round(sec, 3), n_steps=k + len(gen) - 1)
        if stage == 'smoke':
            if name == 'E1' and think is not None and int(think) in e['ids']:
                raise Stop(f'E1 opened <think> (id {think}) on the smoke row: the prompt is answered in thinking mode')
            if name == 'E1':                    # Amendment 2: the prompt may not end in EOS
                print(f"smoke: E1 emitted EOS: {'yes' if stop == 'eos' else 'no'} ({e['n_gen']} tokens, first newline after "
                      f"{e['n_line']})", flush=True)
            del e['text']
        else:                                   # Amendment 2: a capped answer is scored by substring like any other
            e['score'] = score(e['text'], rec['refs'])
            e['correct'] = correct(e['score'])
        if name in CANDS_137 and res.selected:
            e['ring_misses'] = _ring_misses(name, res.selected, m)
        rec['arms'][name] = e
        del res
        write_json_atomic(path, rec)
        print(f"  {L} {task} {row['index']} {name}: {e['n_gen']} tokens ({stop}) seconds={sec:.1f}", flush=True)
    del pre
    return rec


# --- the stages -------------------------------------------------------------------------------------------------------------

def _peak():
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


def run_smoke(model, tokenizer, out, *, rows_of, eos, think, layout=LAYOUT, k=K, item=run_item, prefill_check=None,
              commit=None, card=None):
    """The longest of SMOKE_ROWS x TASKS in the largest set by its chat-encoded length (encode, what the model reads), first:
    the prefill check (optional), then every arm, its seconds and the peak; E1 must not open <think>. Writes smoke.json (the
    main run's projection reads it)."""
    L = max(SETS)
    cands = [(encode(tokenizer, r['input'], task, k)[2], task, r)
             for task in TASKS for r in rows_of(L, task) if r['index'] in SMOKE_ROWS]
    n, task, row = max(cands, key=lambda c: c[0])
    print(f"smoke: the longest smoke row (chat-encoded), {SETS[L][0]} {task} {row['index']}: {n:,} tokens", flush=True)
    if prefill_check:
        ids, _, _ = encode(tokenizer, row['input'], task, k)
        ablation.prefill_check(model, ids.to(next(model.parameters()).device), prefill_check, out)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rec = item(model, tokenizer, row, L, task, ARMS_137, out, stage='smoke', max_new=MAX_NEW_PILOT, eos=eos, layout=layout,
               k=k, think=think, commit=commit, card=card)
    rec['peak_gb'] = round(_peak(), 2)
    write_json_atomic(Path(out) / 'smoke.json', rec)
    print(f"smoke: {n:,} tokens; prefill seconds={rec['prefill_seconds']:.1f}; "
          + '; '.join(f"{a} seconds={e['seconds']:.1f} ({e['n_steps']} steps)" for a, e in rec['arms'].items())
          + f"; peak_gb={rec['peak_gb']:.2f}", flush=True)
    return rec


def fast_cut(items, tasks=TASKS):
    """{task: E1's right answers on its fast-cut rows (the first 2 pilot rows at each length, 4 per task)}."""
    return {t: sum(r['arms']['E1']['correct'] for r in items if r['task'] == t and r['slot'] in FAST_CUT_SLOTS)
            for t in tasks}


def pilot_summary(items, tasks=TASKS):
    """The pilot's frozen output: the fast cut (E1 right on its 4 fast-cut rows), the drops, r and gap3 over the surviving
    tasks' items, E1's longest answer and the main run's max_new."""
    by = {t: [r for r in items if r['task'] == t] for t in tasks}
    fast = fast_cut(items, tasks)
    dropped, kept = {}, []
    for t in tasks:
        e1 = [r['arms']['E1']['correct'] for r in by[t]]
        if fast[t] == 0:
            dropped[t] = f'fast cut: E1 0/{sum(r["slot"] in FAST_CUT_SLOTS for r in by[t])}'
        elif sum(e1) < DROP_BELOW * len(e1):
            dropped[t] = f'E1 {sum(e1)}/{len(e1)} < {DROP_BELOW:.0%}'
        else:
            kept.append(t)
    sel = [r for r in items if r['task'] in kept]
    c = [{a: r['arms'][a]['correct'] for a in PILOT_ARMS} for r in sel]
    r_ = sum(x['E1'] != x['E2'] for x in c) / len(c) if c else math.nan
    gap3 = sum(x['E2'] and not x['E3'] for x in c) - sum(x['E3'] and not x['E2'] for x in c)
    longest = max((r['arms']['E1']['n_line'] for r in items), default=0)      # Amendment 2: to the first newline
    capped = sorted({f"{r['set']}/{r['task']}/{r['index']}/{a}" for r in items for a, e in r['arms'].items() if e['capped']})
    return dict(fast_cut=fast, dropped=dropped, kept=kept, n_pilot=len(c), r=r_, gap3=gap3, e1_longest=longest,
                max_new_main=min(MAIN_MAX_NEW, max(MAIN_MIN_NEW, 2 * longest)), capped=capped)


def run_pilot(model, tokenizer, out, *, rows_of, eos, layout=LAYOUT, k=K, item=run_item, commit=None, card=None):
    """The pilot: E1 on the fast-cut rows (round-robin over length x task), the fast cut, then E1 / E2 / E3 on every pilot
    row of the surviving tasks; writes pilot.json (the frozen output the main run reads)."""
    rows = {(L, t): rows_of(L, t) for L in SETS for t in TASKS}
    prow = {key: pilot_rows(len(v)) for key, v in rows.items()}
    got = {}

    def go(slot, L, t, names):
        row = rows[L, t][prow[L, t][slot]]
        got[L, t, slot] = item(model, tokenizer, row, L, t, names, out, stage='pilot', max_new=MAX_NEW_PILOT, eos=eos,
                               layout=layout, k=k, slot=slot, commit=commit, card=card)
    for slot in FAST_CUT_SLOTS:
        for L in SETS:
            for t in TASKS:
                go(slot, L, t, ('E1',))
    cut = fast_cut(list(got.values()))
    alive = [t for t in TASKS if cut[t] > 0]
    for t in TASKS:
        if t not in alive:
            print(f'pilot: {t} dropped at the fast cut (E1 0/4)', flush=True)
    for slot in range(len(PILOT_ROWS)):
        for L in SETS:
            for t in alive:
                go(slot, L, t, PILOT_ARMS)
    s = pilot_summary(list(got.values()))
    s['rows'] = {f'{L}/{t}': list(v) for (L, t), v in prow.items()}
    write_json_atomic(Path(out) / 'pilot.json', s)
    print(f"pilot: kept {s['kept']}, dropped {s['dropped']}; r {s['r']:.4f} over {s['n_pilot']} items, gap3 {s['gap3']}; "
          f"E1's longest answer to its first newline {s['e1_longest']} tokens, main max_new {s['max_new_main']}", flush=True)
    return s


def read_inputs(smoke_dir, pilot_dir):
    """The main run's inputs, (smoke.json, pilot.json), each refused with a clear message when missing (a resumed session
    whose packs did not restore)."""
    f = Path(smoke_dir) / 'smoke.json'
    if not f.exists():
        raise SystemExit(f'{f} is missing: the main run projects its time from the smoke (ruler-137-smoke\'s pack)')
    return json.loads(f.read_text(encoding='utf-8')), _read_pilot(pilot_dir)


def _read_pilot(pilot_dir):
    f = Path(pilot_dir) / 'pilot.json'
    if not f.exists():
        raise SystemExit(f'{f} is missing: the main run reads the frozen pilot (its kept tasks and max_new)')
    return json.loads(f.read_text(encoding='utf-8'))


def run_main(model, tokenizer, out, pilot_dir, *, n, rows_of, eos, layout=LAYOUT, k=K, item=run_item, commit=None, card=None):
    """The main run: rows 0..n-1 of the pilot's kept tasks, every arm, round-robin over (row, length, task), resumable
    (item by item, arm by arm)."""
    if not 0 < n <= MAIN_MAX_N:
        raise SystemExit(f'N = {n}: the main rows 0..N-1 must stay disjoint from the smoke rows {SMOKE_ROWS} (N <= {MAIN_MAX_N})')
    pilot = _read_pilot(pilot_dir)
    kept = [t for t in TASKS if t in pilot['kept']]
    rows = {(L, t): rows_of(L, t) for L in SETS for t in kept}
    for i in range(n):
        for L in SETS:
            for t in kept:
                item(model, tokenizer, rows[L, t][i], L, t, ARMS_137, out, stage='main', max_new=pilot['max_new_main'],
                     eos=eos, layout=layout, k=k, commit=commit, card=card)


def project_minutes(smoke, pilot, n, k=K, arms_137=ARMS_137):
    """The main run's minutes from the smoke's measured seconds (the longest row, every arm): per item the prefill plus
    each arm's seconds per step x (K + max_new) steps, times n x kept tasks x lengths. An arm added after the smoke
    (Amendment 4: SFA16 on run-q1372b's smoke) is projected at the slowest smoked arm's per-step rate."""
    s_arms = smoke['arms']
    fallback = max(s_arms.values(), key=lambda e: e['seconds'] / e['n_steps']) if s_arms else None
    per = smoke['prefill_seconds'] + sum(
        (s_arms[a] if a in s_arms else fallback)['seconds']
        / (s_arms[a] if a in s_arms else fallback)['n_steps']
        * (k + pilot['max_new_main'])
        for a in arms_137)
    return n * len(pilot['kept']) * len(SETS) * per / 60


def check_budget(smoke, pilot, n, k=K, budget_min=None):
    m = project_minutes(smoke, pilot, n, k)
    print(f"main: projected {m:.1f} min for N = {n} at max_new {pilot['max_new_main']} (budget {budget_min} min)", flush=True)
    if budget_min is not None and m > budget_min:
        raise Stop(f'the main run is projected at {m:.1f} min, over its {budget_min} min: not started')
    return m


# --- the verdict ------------------------------------------------------------------------------------------------------------

def h1_bound(n_main, r):
    return max(2, math.ceil(n_main * r / 2))


def read_items(d):
    return [json.loads(f.read_text(encoding='utf-8')) for f in sorted((Path(d) / 'items').glob('*.json'))]


def _cand_verdict(ok, cand, r, gap3, partial):
    loss = sum(x['E2'] and not x[cand] for x in ok) - sum(x[cand] and not x['E2'] for x in ok)
    bound = h1_bound(len(ok), r) if ok else math.nan
    net = sum(x[cand] and not x['E3'] for x in ok) - sum(x['E3'] and not x[cand] for x in ok)
    sep = gap3 >= 2
    h1 = dict(loss=loss, bound=bound, met=bool(ok) and loss <= bound)
    h2 = dict(net=net, separated=sep, met=bool(ok) and (net > 0 if sep else net >= 0))
    outcome = 'partial' if partial else ('pass' if h1['met'] and h2['met'] else 'fail')
    return dict(h1=h1, h2=h2, outcome=outcome)


def verdict_137(pilot_items, main_items, n):
    """H1 and H2 on the main items of the pilot's kept tasks (each with every arm scored), for each DKV arm (A16, SFA16),
    and the reported-only tables. A run with fewer than n x kept x lengths complete items is partial, never a pass."""
    ps = pilot_summary(pilot_items)
    kept = ps['kept']
    items = [r for r in main_items if r['task'] in kept and r['index'] < n    # PR #144 review: no stale rows of a larger N
             and all('correct' in r['arms'].get(a, {}) for a in ARMS_137)]
    want = n * len(kept) * len(SETS)
    ok = [{a: r['arms'][a]['correct'] for a in ARMS_137} for r in items]
    partial = len(items) < want
    cands = {a: _cand_verdict(ok, a, ps['r'], ps['gap3'], partial) for a in CANDS_137}
    h1, h2 = cands['A16']['h1'], cands['A16']['h2']
    outcome = 'partial' if partial else ('pass' if all(c['outcome'] == 'pass' for c in cands.values()) else 'fail')

    def acc(rs, a):
        return 100 * sum(r['arms'][a]['score'] for r in rs) / len(rs) if rs else math.nan
    table = {}
    for L in SETS:
        for t in TASKS:
            rs = [r for r in items if r['set'] == L and r['task'] == t]
            table[f'{L}/{t}'] = {a: dict(n=len(rs), right=sum(r['arms'][a]['correct'] for r in rs), accuracy=acc(rs, a))
                                 for a in ARMS_137}
    lengths = {}
    for L in SETS:
        ns = [r['n_tokens'] for r in pilot_items + main_items if r['set'] == L]
        lengths[L] = (min(ns), max(ns)) if ns else None
    discordant = [dict(set=r['set'], task=r['task'], index=r['index'], **x) for r, x in zip(items, ok, strict=True)
                  if len(set(x.values())) > 1]
    capped = {a: sum(r['arms'][a]['capped'] for r in items) for a in ARMS_137}
    return dict(n=n, kept=kept, dropped=ps['dropped'], e1_longest=ps['e1_longest'], fast_cut=ps['fast_cut'], r=ps['r'],
                gap3=ps['gap3'],
                n_pilot=ps['n_pilot'], max_new_main=ps['max_new_main'], n_main=len(ok), want=want, partial=partial,
                accuracy={a: acc(items, a) for a in ARMS_137}, h1=h1, h2=h2, cands=cands, outcome=outcome, table=table,
                e1_vs_e2=dict(e1_only=sum(x['E1'] and not x['E2'] for x in ok), e2_only=sum(x['E2'] and not x['E1'] for x in ok)),
                discordant=discordant, lengths=lengths, capped=capped, deviation=DEVIATION)


def lines_137(v):
    """The readout: accuracy against E2 and E3 first (the common convention), then the rule per DKV arm, the labels, the
    deviation and the reported-only tables."""
    a = v['accuracy']

    def met(x):
        return 'met' if x else 'NOT met'
    out = [f"accuracy (RULER string_match_all, mean x100; ✓ = every reference found, Amendment 2) over {v['n_main']} main "
           f"items: SFA16 {a['SFA16']:.1f} and A16 {a['A16']:.1f} vs E2 (q8_0) "
           f"{a['E2']:.1f} and E3 (q4_0) {a['E3']:.1f}; E1 (bf16) {a['E1']:.1f}"]
    for cand in CANDS_137:
        c = v['cands'][cand]
        out += [
            f"H1 ({cand}, non-inferior to q8): loss #(E2✓ {cand}✗) - #(E2✗ {cand}✓) = {c['h1']['loss']} <= "
            f"max(2, ceil(N_main r / 2)) = {c['h1']['bound']} (r {v['r']:.4f} from {v['n_pilot']} pilot items): "
            f"{met(c['h1']['met'])}",
            f"H2 ({cand}, against q4): net #({cand}✓ E3✗) - #({cand}✗ E3✓) = {c['h2']['net']} "
            + (f"> 0 (the pilot's gap3 {v['gap3']} >= 2)" if c['h2']['separated'] else
               f">= 0 (the pilot's gap3 {v['gap3']} < 2: RULER did not separate q8 from q4 on this model)")
            + f": {met(c['h2']['met'])}",
            f"outcome ({cand}): {c['outcome']}"]
    out.append(f"outcome: {v['outcome']}" + (f" ({v['n_main']} of {v['want']} main items complete)" if v['partial'] else ''))
    for L, lab in SET_LABEL.items():
        mm = v['lengths'][L]
        out.append(f'{lab}: measured {mm[0]:,}-{mm[1]:,} tokens (Qwen3.5 tokenizer)' if mm else f'{lab}: no rows read')
    out.append(f"deviation: {v['deviation']}")
    out.append(f"pilot: kept {v['kept']}; dropped {v['dropped'] or 'none'}; fast cut (E1 right of 4) {v['fast_cut']}; "
               f"E1's longest pilot answer {v['e1_longest']} tokens to its first newline (over every pilot row, the dropped "
               f"tasks' too: the larger cap, the safe side) -> main max_new {v['max_new_main']}")
    out.append(f"reported, not gated: E1 vs E2 on the main items: E1 only right {v['e1_vs_e2']['e1_only']}, E2 only right "
               f"{v['e1_vs_e2']['e2_only']}; answers stopped at max_new {v['capped']}")
    out.append(f"{'set/task':<24} " + ' '.join(f'{x:>13}' for x in ARMS_137))
    for key, row in v['table'].items():
        out.append(f'{key:<24} ' + ' '.join(f"{e['accuracy']:>6.1f} {e['right']:>2}/{e['n']:<3}" for e in row.values()))
    out.append(f"discordant items (✓ per arm, {len(v['discordant'])}):")
    out += [f"  {d['set']}/{d['task']}/{d['index']}: " + ' '.join(f"{x}{'✓' if d[x] else '✗'}" for x in ARMS_137)
            for d in v['discordant']]
    return out


def report(pilot_dir, main_dir, out, n):
    v = verdict_137(read_items(pilot_dir), read_items(main_dir), n)
    Path(out).mkdir(parents=True, exist_ok=True)
    write_json_atomic(Path(out) / 'report.json', json.loads(json.dumps(v, default=str).replace('NaN', 'null')))
    text = '\n'.join(lines_137(v))
    (Path(out) / 'report.txt').write_text(text + '\n', encoding='utf-8')
    print(text, flush=True)
    return v


# --- the CLI ----------------------------------------------------------------------------------------------------------------

def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('cmd', choices=('fetch', 'smoke', 'pilot', 'main', 'report'))
    a.add_argument('--model')
    a.add_argument('--out')
    a.add_argument('--card')
    a.add_argument('--commit')
    a.add_argument('--pilot', help='main / report: the pilot stage\'s folder (its pilot.json and items)')
    a.add_argument('--main', help='report: the main stage\'s folder')
    a.add_argument('--smoke', help='main: the smoke stage\'s folder (its smoke.json, for the projection)')
    a.add_argument('--n', type=int, default=N_MAIN)
    a.add_argument('--budget-min', type=float, help='main: stop (exit 3) when the projection is over it')
    a.add_argument('--prefill-check', type=int, metavar='N')
    a.add_argument('--device', default='cuda')
    args = a.parse_args(argv)
    if args.cmd in ('smoke', 'pilot', 'main') and (miss := [k for k in ('model', 'out', 'card', 'commit')
                                                           if getattr(args, k) is None]):
        a.error(f'{args.cmd} needs {miss}')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == 'fetch':
        fetch()
        return 0
    if args.cmd == 'report':
        report(args.pilot, args.main, args.out, args.n)
        return 0
    from transformers import AutoTokenizer

    from phase1a.generate import eos_ids
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, args.device)
    eos = eos_ids(tokenizer, model)
    cache = {}

    def rows_of(L, task):
        if (L, task) not in cache:
            cache[L, task] = load_split(L, task)
        return cache[L, task]
    kw = dict(rows_of=rows_of, eos=eos, commit=args.commit, card=args.card)
    print(f'RULER (#137): K {K}, eos {eos}, sets {[f"{r}@{v[:8]}" for r, v in SETS.values()]}', flush=True)
    try:
        if args.cmd == 'smoke':
            run_smoke(model, tokenizer, args.out, think=tokenizer.convert_tokens_to_ids('<think>'),
                      prefill_check=args.prefill_check, **kw)
        elif args.cmd == 'pilot':
            run_pilot(model, tokenizer, args.out, **kw)
        else:
            smoke, pilot = read_inputs(args.smoke, args.pilot)
            check_budget(smoke, pilot, args.n, budget_min=args.budget_min)
            run_main(model, tokenizer, args.out, args.pilot, n=args.n, **kw)
    except Stop as e:
        print(f'STOP: {e}', file=sys.stderr)
        raise SystemExit(STOP_EXIT) from e
    print(f'peak_gb={_peak():.2f}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
