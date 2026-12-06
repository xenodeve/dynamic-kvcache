"""The records the slices pass to one another (one owner: change a field here and in every reader together).

Generation record (slice 3 writes; 4-7 read), census (slice 4), replay summary (slices 5/6; slice 7 reads).
Positions are absolute indices into the full token sequence (prompt included). `think_end` is the index of the
`</think>` token. The gate-set window is input positions [think_end - 512, think_end); the capped stratum's is [L - 512, L).
"""
from phase1a.constants import SPLIT_COUNTS, W_RECENT, W_RECENT_FALLBACK

ARMS = ('E2', 'E3', 'E4', 'E5', 'E6', 'E7')
POOLS = frozenset(SPLIT_COUNTS)                       # an enum is a frozenset of allowed values; a type spec is a type tuple
HALVES = frozenset({'dev', 'heldout'})
W_RECENTS = frozenset({W_RECENT, W_RECENT_FALLBACK})

_INT, _FLOAT, _STR, _BOOL = (int,), (int, float), (str,), (bool,)


def _opt(t):
    return t | {None} if isinstance(t, frozenset) else (*t, type(None))


GEN = {
    'pool': POOLS, 'id': _STR, 'half': HALVES, 'rank': _INT, 'n_prompt': _INT, 'n_gen': _INT,
    'finish_kind': frozenset({'stop', 'length'}), 'think_end': _opt(_INT), 'repeat_cycle': _BOOL, 'loop_at': _opt(_INT),
    'batch': _INT,
    'batch_size': _INT, 'seed': _INT, 'card': _STR, 'build': _STR, 'seconds': _FLOAT, 'tok': _STR, 'hf_rev': _STR,
    'dataset_rev': _STR, 'transformers': _STR, 'think_id': _INT,   # the tokenizer's `</think>` id at HF_REV
}
CENSUS_ROW = {
    'pool': POOLS, 'id': _STR, 'half': HALVES, 'rank': _INT,
    'stratum': frozenset({'gate', 'capped', 'loop', 'short', 'other'}), 'window_start': _opt(_INT), 'window_end': _opt(_INT),
    'l_bin': _opt(_STR), 'ngram8_ratio': _opt(_FLOAT), 'exercised_1024': _BOOL, 'exercised_512': _BOOL,
    'tok': _STR,                                      # #91: the token file the census read; replay loads exactly it
}
CENSUS = {                                            # decision 'long': #108's long census (phase1a.longctx)
    'rows': (list,), 'w_recent': _opt(W_RECENTS), 'decision': frozenset({'keep-1024', 'fallback-512', 'stop', 'unread', 'long'}),
    'r': _FLOAT, 'r_prime': _opt(_FLOAT), 'gate_ids': (list,), 'reason': _STR,
}
REPLAY = {
    'pool': POOLS, 'id': _STR, 'half': HALVES, 'rank': _INT, 'stratum': frozenset({'gate', 'capped'}),
    'window_start': _INT, 'window_end': _INT, 'l_bin': _STR, 'w_recent': W_RECENTS, 'kl_mean': (dict,), 'kl_p99': (dict,),
    'misses_mean': (dict,), 'harness_commit': _STR, 'build': _STR, 'card': _STR, 'invariants': (dict,),
}
# #99: the root-cause ablation's per-question summary (phase1a/ablation.py), development rows only; #101 adds E3S, A6, A6b.
# A summary holds any non-empty subset of these (`--arms`); a3_share is None when A3 did not run.
ABLATION_ARMS = ('E3', 'E4', 'A1', 'A2', 'A3', 'A4', 'A5', 'E3S', 'A6', 'A6b', 'A7', 'A7b', 'A8', 'A9', 'A10',
                 'E1b', 'A6q', 'A11', 'A12', 'A13', 'A14',   # #105: E1 recomputed (the noise floor), the q8_0-refine arms
                 'E2', 'A15', 'A16', 'A17', 'A18', 'A19', 'A20',   # #113: the q8_0 floor, A12's refinements and A20
                 'E2S',                     # #121: E2 with the sink and the tail bf16, as E3S is to E3 (the A-arms' floor)
                 'A16L', 'A16R', 'A16LR',   # #131: A16 with the late refine, with A20's residual, and both
                 'SF22', 'SF33', 'SF22-B', 'SFA16')   # #132: StrataFlux's KVarN shadow and nested refine
ABLATION_INVARIANTS = ('finite', 'kl_nonneg', 'steps', 'partition')
ABLATION = {
    'pool': POOLS, 'id': _STR, 'window_start': _INT, 'window_end': _INT, 'kl_mean': (dict,), 'kl_p99': (dict,),
    'a3_M': _INT, 'a3_share': _opt(_FLOAT), 'invariants': (dict,), 'harness_commit': _STR, 'card': _STR, 'build': _STR,
    'vram_frac': (dict,),                # #101: per arm that ran, resident KV bits / (16·T)
    'vram_frac_128k': (dict,),           # #101 Amendment 2: the same at T 131,072, the row's fixed bf16 part kept
    'vram_frac_cache': (dict,),          # #103: {arm: {str(C): vram_frac with a C-page cache}} per SEL_ARMS arm that ran
    'vram_frac_cache_128k': (dict,),     # #103: the same at T 131,072
    'ram_frac': (dict,),                 # #113 Amendment 1: per arm that ran, resident RAM bits / (16·T) (the refine copy)
    'mem_total': (dict,),                # #113 Amendment 1: per arm that ran, its VRAM (the ring's, for a ring arm) + ram_frac
    'ssd_frac': (dict,),                 # #113 Amendment 2: per arm that ran, refine-copy bytes / bf16 KV bytes (NVMe tier)
    'mem_total_nvme': (dict,),           # #113 Amendment 2: per arm that ran, its VRAM (the ring's) + the 32 MiB bounce_frac
    'vram_frac_ring': (dict,),           # #113: {arm: vram_frac with the arm's own ring (ablation.RING_C)} per RING_ARMS arm
}


def _check(rec, spec, what):
    if not isinstance(rec, dict):
        raise ValueError(f'{what}: not a dict')
    missing, extra = set(spec) - set(rec), set(rec) - set(spec)
    if missing or extra:
        raise ValueError(f'{what}: missing {sorted(missing)} extra {sorted(extra)}')
    for k, t in spec.items():
        v = rec[k]
        if isinstance(t, frozenset):
            ok = isinstance(v, (str, int, type(None))) and not isinstance(v, bool) and v in t
        else:
            ok = isinstance(v, t) and not (isinstance(v, bool) and bool not in t)
        if not ok:
            raise ValueError(f'{what}: {k}={v!r} is not {t}')
    return rec


def validate_gen(rec):
    return _check(rec, GEN, 'generation record')


def validate_census_row(rec):
    return _check(rec, CENSUS_ROW, 'census row')


def validate_census(rec):
    _check(rec, CENSUS, 'census')
    for r in rec['rows']:
        validate_census_row(r)
    return rec


def validate_replay(rec):
    _check(rec, REPLAY, 'replay summary')
    for k in ('kl_mean', 'kl_p99'):
        if set(rec[k]) != set(ARMS):
            raise ValueError(f'replay summary: {k} keys {sorted(rec[k])} are not {ARMS}')
    if set(rec['misses_mean']) != {'E6', 'E7'}:
        raise ValueError('replay summary: misses_mean keys are not E6, E7')
    return rec


CHURN_ARMS = ('A6', 'A6b', 'A7', 'A7b', 'A8', 'A9', 'A10',   # shadow-selected arms with M > 0, whose churn is recorded
              'A6q', 'A11', 'A12', 'A13', 'A14', 'A15', 'A16', 'A17', 'A18', 'A19', 'A20', 'A16L', 'A16R', 'A16LR',
              'SFA16')   # #132: SF22, SF33 and SF22-B fetch every step (no ring), so no churn is recorded
SEL_ARMS = ('A6', 'A7', 'A9', 'A10',   # #103: arms whose selected page ids are logged (npz sel_<arm>) for the cache
            'A6q', 'A11', 'A12', 'A13', 'A14')   # #105
CACHE_C = (32, 48, 64, 96, 128, 160, 192, 224, 256)   # #103 (#105: 48, 96; #108: 160, 192, 224): the VRAM page
                                                     # cache capacities simulated, pages per layer
RING_ARMS = ('A12', 'A15', 'A16', 'A17', 'A18', 'A19', 'A20',   # #113: each logged (sel_<arm>) and read at its own ring
             'A16L', 'A16R', 'A16LR',                          # #131
             'SFA16')                                          # #132
LATE_ARMS = ('A16L', 'A16LR')   # #131: the late-refine arms, each with its per-question late summary (`late`)
LATE_KEYS = ('steps', 'units_mean', 'kl_late', 'kl_all', 'mass_median', 'mass_p99',
             'units_mean_1', 'mass_median_1', 'mass_p99_1')   # _1: from step 1, the cold step 0 left out
# #146: a truncated replay's N (its window end), the row's true T and the user-turn tokens kept before the assistant turn,
# together
TRUNCATE_KEYS = ('truncate', 't_full', 'prompt_kept')
CHURN_STATS = ('mean', 'med', 'p90')   # over every (step >= 1, layer) cell of misses per layer-step, B = M


def churn_keys(arm):
    return tuple(f'{arm.lower()}_misses_{s}' for s in CHURN_STATS)


def validate_ablation(rec):
    km = rec.get('kl_mean') if isinstance(rec, dict) else None
    churn = {k: _FLOAT for a in CHURN_ARMS if isinstance(km, dict) and a in km for k in churn_keys(a)}   # only arms that ran
    rc = {'ring_c': (dict,)} if isinstance(rec, dict) and 'ring_c' in rec else {}   # #121; a #113 row has none (RING_C)
    hf = {'half': (str,)} if isinstance(rec, dict) and 'half' in rec else {}        # #121; a row before it has none (dev)
    lt = {'late': (dict,)} if isinstance(rec, dict) and 'late' in rec else {}       # #131; required with a late arm
    fr = {k: (dict,) for k in ('flip_rate', 'kl_top1024') if isinstance(rec, dict) and k in rec}   # #135, #131; optional
    tr = dict.fromkeys(TRUNCATE_KEYS, _INT) if isinstance(rec, dict) and set(TRUNCATE_KEYS) & set(rec) else {}   # #146
    _check(rec, {**ABLATION, **churn, **rc, **hf, **lt, **fr, **tr}, 'ablation summary')
    if tr and not (rec['truncate'] == rec['window_end'] < rec['t_full'] and rec['prompt_kept'] > 0):
        raise ValueError(f"ablation summary: truncate {rec['truncate']} is not the replayed window end "
                         f"{rec['window_end']} below the row's true T {rec['t_full']} with a prompt kept "
                         f"({rec['prompt_kept']})")
    if hf and rec['half'] not in ('dev', 'heldout'):
        raise ValueError(f"ablation summary: half {rec['half']!r} is not 'dev' or 'heldout'")
    arms = set(rec['kl_mean'])
    if not arms or not arms <= set(ABLATION_ARMS) or set(rec['kl_p99']) != arms or set(rec['vram_frac']) != arms \
            or set(rec['vram_frac_128k']) != arms:
        raise ValueError(f"ablation summary: kl_mean keys {sorted(rec['kl_mean'])}, kl_p99 keys {sorted(rec['kl_p99'])}, "
                         f"vram_frac keys {sorted(rec['vram_frac'])} and vram_frac_128k keys {sorted(rec['vram_frac_128k'])} "
                         f'are not one non-empty subset of {ABLATION_ARMS}')
    for k in ('vram_frac', 'vram_frac_128k'):
        if not all(isinstance(v, float) for v in rec[k].values()):
            raise ValueError(f'ablation summary: {k} {rec[k]} is not floats')
    logged = {a for a in SEL_ARMS if a in arms}
    for k in ('vram_frac_cache', 'vram_frac_cache_128k'):
        if set(rec[k]) != logged or not all(isinstance(c, dict) and set(c) == {str(x) for x in CACHE_C}
                                            and all(isinstance(v, float) for v in c.values()) for c in rec[k].values()):
            raise ValueError(f'ablation summary: {k} is not {{arm: {{C: float}}}} for {sorted(logged)} and C in {CACHE_C}')
    for k in ('ram_frac', 'mem_total', 'ssd_frac', 'mem_total_nvme'):
        if set(rec[k]) != arms or not all(isinstance(v, float) for v in rec[k].values()):
            raise ValueError(f'ablation summary: {k} is not {{arm: float}} for every arm that ran ({sorted(arms)})')
    ring = {a for a in RING_ARMS if a in arms}
    if set(rec['vram_frac_ring']) != ring or not all(isinstance(v, float) for v in rec['vram_frac_ring'].values()):
        raise ValueError(f'ablation summary: vram_frac_ring is not {{arm: float}} for the ring arms {sorted(ring)}')
    if rc and (set(rec['ring_c']) != ring or not all(type(v) is int and v > 0 for v in rec['ring_c'].values())):
        raise ValueError(f"ablation summary: ring_c {rec['ring_c']} is not {{arm: int pages}} for the ring arms {sorted(ring)}")
    late = {a for a in LATE_ARMS if a in arms}
    if late or lt:
        got = rec.get('late')
        if not isinstance(got, dict) or set(got) != late or not all(
                isinstance(e, dict) and set(e) == set(LATE_KEYS)
                and all(isinstance(e[k], (int, float)) and not isinstance(e[k], bool) for k in LATE_KEYS)
                for e in got.values()):
            raise ValueError(f'ablation summary: late is not {{arm: {{{", ".join(LATE_KEYS)}}}}} for the late arms '
                             f'{sorted(late)}')
    for k in fr:
        if set(rec[k]) != arms or not all(isinstance(v, float) for v in rec[k].values()):
            raise ValueError(f'ablation summary: {k} is not {{arm: float}} for every arm that ran ({sorted(arms)})')
    inv = rec['invariants']
    if set(inv) != set(ABLATION_INVARIANTS) or not all(isinstance(v, bool) for v in inv.values()):
        raise ValueError(f'ablation summary: invariants {inv} are not booleans for {ABLATION_INVARIANTS}')
    return rec
