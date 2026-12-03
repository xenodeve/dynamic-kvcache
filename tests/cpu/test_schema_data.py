"""The shared records (phase1a/schema.py) and the split / hash order of plan A (phase1a/data.py)."""
import json

import pytest

from phase1a import data, schema


def gen_record(**kw):
    r = dict(pool='olympiadbench', id='1606', half='dev', rank=0, n_prompt=120, n_gen=17000, finish_kind='stop',
             think_end=16900, repeat_cycle=False, loop_at=None, batch=0, batch_size=8, seed=20261203, card='L4',
             build='4B bf16 · HF transformers · L4', seconds=812.5, tok='gen/tok/olympiadbench-1606.npy',
             hf_rev='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a', dataset_rev='4faaf1e6ec17d11a4218a9bf4c049ecaf954dd84',
             transformers='5.14.1', think_id=248069)
    r.update(kw)
    return r


def test_gen_record_round_trips_through_json():
    r = gen_record()
    assert schema.validate_gen(json.loads(json.dumps(r))) == r


@pytest.mark.parametrize('bad', [dict(finish_kind='eos'), dict(half='test'), dict(think_end='12'), dict(finish_kind=['stop'])])
def test_gen_record_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        schema.validate_gen(gen_record(**bad))


def test_gen_record_rejects_missing_and_extra_fields():
    r = gen_record()
    del r['seed']
    with pytest.raises(ValueError):
        schema.validate_gen(r)
    with pytest.raises(ValueError):
        schema.validate_gen(gen_record(extra=1))


def test_census_and_replay_records_validate():
    row = dict(pool='olympiadbench', id='1606', half='dev', rank=0, stratum='gate', window_start=16388,
               window_end=16900, l_bin='16-20K', ngram8_ratio=0.93, exercised_1024=True, exercised_512=True,
               tok='gen/tok/olympiadbench-1606.npy')
    assert schema.validate_census_row(row) == row
    cen = dict(rows=[row], w_recent=1024, decision='keep-1024', r=0.5, r_prime=None, gate_ids=[], reason='r x 332 >= 40')
    assert schema.validate_census(cen) == cen
    assert schema.validate_census(dict(cen, decision='unread', w_recent=None))['decision'] == 'unread'
    arms = dict.fromkeys(schema.ARMS, 0.01)
    rep = dict(pool='olympiadbench', id='1606', half='heldout', rank=3, stratum='gate', window_start=16388, window_end=16900,
               l_bin='16-20K', w_recent=1024, kl_mean=arms, kl_p99=arms, misses_mean={'E6': 3.0, 'E7': 4.0},
               harness_commit='abc123', build='4B bf16 · HF transformers · L4', card='L4', invariants={'partition': True})
    assert schema.validate_replay(rep) == rep
    with pytest.raises(ValueError):
        schema.validate_replay(dict(rep, kl_mean={'E2': 0.1}))


def test_split_and_order_follow_plan_a():
    # sha256("dkv-p1a/" + id)[0]: 0-7 development, 8-f held-out
    assert data.half_of('2') == 'dev' and data.half_of('0') == 'heldout' and data.half_of('1995-9') == 'dev'
    assert data.half_of(2) == data.half_of('2')
    # ascending sha256("dkv-p1a/order/" + id): '1' (9def...) < '3' (be5a...) < '0' (ce3d...) < '2' (e149...)
    assert data.hash_order(['0', '1', '2', '3']) == ['1', '3', '0', '2']
