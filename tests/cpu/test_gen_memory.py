"""#76: generation's decode attention must not copy K / V out to every query head (transformers' repeat_kv), and the
smoke must measure the real decode peak at full batch near the cap."""
import torch
import transformers.integrations.sdpa_attention as S

from phase1a import generate, replay_attn
from phase1a.tiny import tiny_model


def _padded(seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, 512, (3, 20), generator=g)
    mask = torch.ones_like(ids)
    mask[0, :5], mask[1, :2] = 0, 0
    ids[mask == 0] = 0
    return ids, mask


def test_gqa_attention_equals_eager_on_a_left_padded_batch():
    ids, mask = _padded()
    eager = tiny_model(seed=4)
    out_e = eager.generate(input_ids=ids, attention_mask=mask, max_new_tokens=6, do_sample=False, pad_token_id=0,
                           output_scores=True, return_dict_in_generate=True)
    gqa = tiny_model(seed=4)
    with replay_attn.gqa_attention_used(gqa):
        out_g = gqa.generate(input_ids=ids, attention_mask=mask, max_new_tokens=6, do_sample=False, pad_token_id=0,
                             output_scores=True, return_dict_in_generate=True)
    assert torch.equal(out_e.sequences, out_g.sequences)
    for a, b in zip(out_e.scores, out_g.scores, strict=True):
        assert torch.allclose(a, b, atol=1e-4)
    assert gqa.config._attn_implementation == 'eager'          # restored


def test_decode_steps_never_copy_kv_to_every_head(monkeypatch):
    calls = []
    orig = S.repeat_kv
    monkeypatch.setattr(S, 'repeat_kv', lambda h, n: calls.append(tuple(h.shape)) or orig(h, n))
    ids, mask = _padded(1)
    m = tiny_model(seed=2)
    with replay_attn.gqa_attention_used(m):
        m.generate(input_ids=ids, attention_mask=mask, max_new_tokens=5, do_sample=False, pad_token_id=0)
    assert all(shape[2] == ids.shape[1] for shape in calls), calls      # only the prefill (prompt length) may copy


def test_batch_generate_runs_under_the_gqa_attention(monkeypatch):
    seen = []
    m = tiny_model(seed=3)
    real = m.generate

    def spy(*a, **k):
        seen.append(m.config._attn_implementation)
        return real(*a, **k)

    monkeypatch.setattr(m, 'generate', spy)
    from transformers import GenerationConfig
    gc = GenerationConfig(max_new_tokens=2, do_sample=False, pad_token_id=0, eos_token_id=[1])
    generate.batch_generate(m, [[5, 6, 7], [8, 9]], gc)
    assert seen == [replay_attn.GQA]


def test_decode_peak_decodes_at_full_batch_with_a_padding_mask(monkeypatch):
    masks = []
    real = replay_attn.gqa_attention

    def spy(module, q, k, v, am, **kw):
        if q.shape[-2] == 1:
            masks.append(None if am is None else tuple(am.shape))
        return real(module, q, k, v, am, **kw)

    monkeypatch.setattr(replay_attn, 'gqa_attention', spy)
    m = tiny_model(seed=5)
    r = generate.decode_peak(m, batch=4, length=300, steps=3, device='cpu')
    assert r['batch'] == 4 and r['length'] == 300 and r['steps'] == 3
    assert {'peak_allocated', 'peak_reserved', 'step_s'} <= set(r)
    assert masks and all(s is not None and s[0] == 4 and s[-1] >= 300 for s in masks)   # a real mask at full length
