"""The replay driver (slices 5 / 6): one question through E1-E7, its summary and arrays, resume, and the fail-closed stop."""
import json
import pathlib
import re

import numpy as np
import pytest
import torch

from phase1a import replay, schema
from phase1a.tiny import tiny_model

SMALL = dict(P=16, sink=16, w_recent=32, M=3, steps=24)   # the summary still records the plan's W_recent


def _row(ws, we, rank=0, stratum='gate', qid='7'):
    return dict(pool='olympiadbench', id=qid, half='dev', rank=rank, stratum=stratum, window_start=ws, window_end=we,
                l_bin='<16K', ngram8_ratio=0.9, exercised_1024=True, exercised_512=True, tok=f'gen/tok/olympiadbench-{qid}.npy')


@pytest.fixture(scope='module')
def model():
    return tiny_model(seed=9)


def test_one_question_yields_a_valid_summary_and_arrays(model):
    tok = torch.randint(0, 512, (300,), generator=torch.Generator().manual_seed(4))
    s, arr = replay.run_question(model, tok, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                 small=SMALL)
    schema.validate_replay(s)
    assert all(np.isfinite(v) and v >= 0 for v in s['kl_mean'].values())
    assert s['kl_mean']['E3'] > 0 and s['misses_mean']['E6'] >= 0
    assert all(s['invariants'].values()), s['invariants']
    assert arr['kl'].shape == (6, 24) and arr['top1_flip'].shape == (6, 24)
    assert arr['s2_margin'].shape == (3, 24)                     # E5, E6, E7
    assert arr['selected_E6'].shape == (24, 2, 3) and arr['selected_E7'].shape == (24, 2, 3)


def test_run_writes_one_file_per_question_and_resumes(model, tmp_path):
    toks = {q: torch.randint(0, 512, (300,), generator=torch.Generator().manual_seed(i)) for i, q in enumerate('ab')}
    rows = [_row(240, 264, rank=i, qid=q) for i, q in enumerate('ab')]
    done = replay.run(model, rows, lambda r: toks[r['id']], tmp_path, w_recent=1024, card='cpu', commit='abc', build='tiny',
                      small=SMALL)
    assert done == ['a', 'b']
    for q in 'ab':
        schema.validate_replay(json.loads((tmp_path / f'olympiadbench-{q}.json').read_text()))
        assert (tmp_path / f'olympiadbench-{q}.npz').exists()
    assert replay.run(model, rows, lambda r: toks[r['id']], tmp_path, w_recent=1024, card='cpu', commit='abc', build='tiny',
                      small=SMALL) == []


def test_a_failed_invariant_on_development_stops_before_the_next_question(model, tmp_path, monkeypatch):
    toks = torch.randint(0, 512, (300,), generator=torch.Generator().manual_seed(1))
    monkeypatch.setattr(replay, '_invariants', lambda *a, **k: {'finite': False})
    with pytest.raises(replay.Stop):
        replay.run(model, [_row(240, 264)], lambda r: toks, tmp_path, w_recent=1024, card='cpu', commit='abc', build='tiny',
                   small=SMALL)
    assert (tmp_path / 'STOP').exists()


def test_pass1_logs_and_the_window_token_ids_go_into_the_arrays(model):
    tok = torch.randint(0, 512, (300,), generator=torch.Generator().manual_seed(6))
    _, arr = replay.run_question(model, tok, _row(240, 264), w_recent=1024, card='cpu', commit='abc', build='tiny',
                                 small={**SMALL, 'sink': 64, 'P': 16}, pass1=replay.pass1_factory(model, steps=24,
                                                                                                    m_curve=(2, 3), p_diag=(16,)))
    assert any(k.startswith('p1_') for k in arr)
    assert np.array_equal(arr['token_ids'], tok[240:264].numpy())


def test_a_stop_file_refuses_a_rerun_and_a_failed_question_writes_no_summary(model, tmp_path, monkeypatch):
    toks = torch.randint(0, 512, (300,), generator=torch.Generator().manual_seed(2))
    monkeypatch.setattr(replay, '_invariants', lambda *a, **k: {'finite': False})
    with pytest.raises(replay.Stop):
        replay.run(model, [_row(240, 264)], lambda r: toks, tmp_path, w_recent=1024, card='cpu', commit='abc', build='tiny',
                   small=SMALL)
    assert not (tmp_path / 'olympiadbench-7.json').exists()
    monkeypatch.undo()
    with pytest.raises(replay.Stop):
        replay.run(model, [_row(240, 264, qid='8')], lambda r: toks, tmp_path, w_recent=1024, card='cpu', commit='abc',
                   build='tiny', small=SMALL)
    assert not (tmp_path / 'olympiadbench-8.json').exists()


def test_the_window_length_must_be_the_steps(model):
    tok = torch.randint(0, 512, (300,), generator=torch.Generator().manual_seed(5))
    with pytest.raises(ValueError):
        replay.run_question(model, tok, _row(240, 250), w_recent=1024, card='cpu', commit='abc', build='tiny', small=SMALL)


def test_summaries_are_written_atomically(tmp_path, monkeypatch):
    calls = []
    real = pathlib.Path.replace

    def spy(self, target):
        calls.append((self.name, pathlib.Path(target).name))
        return real(self, target)

    monkeypatch.setattr(pathlib.Path, 'replace', spy)
    replay.write_json_atomic(tmp_path / 'olympiadbench-1.json', {'a': 1})
    assert calls == [('olympiadbench-1.json.tmp', 'olympiadbench-1.json')]
    assert json.loads((tmp_path / 'olympiadbench-1.json').read_text()) == {'a': 1}


def test_each_replay_line_carries_the_reserved_peak_beside_the_allocated(model, tmp_path, capsys):
    """#91 follow-up: the L4 smoke's pass rule reads the reserved peak too (generation showed ~1.6 GiB above allocated)."""
    toks = torch.randint(0, 512, (300,), generator=torch.Generator().manual_seed(0))
    replay.run(model, [_row(240, 264, qid='a')], lambda r: toks, tmp_path, w_recent=1024, card='cpu', commit='abc',
               build='tiny', small=SMALL)
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith('replay '))
    assert re.search(r' peak_gb=\d+\.\d\d reserved_gb=\d+\.\d\d$', line), line
