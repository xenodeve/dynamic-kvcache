"""A tiny random-weight Qwen3.5 text model with Qwen3.5-4B's layer layout, for the CPU tests only (no download).

Ported from the P1 oracle's test (Strata-xeno #297, test_hf_oracle_tiny.py): 3 Gated DeltaNet layers to 1 full-attention
layer, GQA with 4 query heads per KV head, partial rotary 0.25, QK-Norm, the attention output gate, tied embeddings.
Weights get small random offsets so no norm or gate is trivially 0 or 1.
"""
import torch

TINY = dict(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=8,
            num_key_value_heads=2, head_dim=32, linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=4, tie_word_embeddings=True,
            layer_types=['linear_attention'] * 3 + ['full_attention'] + ['linear_attention'] * 3 + ['full_attention'],
            rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0, 'partial_rotary_factor': 0.25,
                             'mrope_section': [2, 1, 1], 'mrope_interleaved': True},
            max_position_embeddings=8192, rms_norm_eps=1e-6)


def tiny_config(attn='eager', **over):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    cfg = Qwen3_5TextConfig(**{**TINY, **over})
    cfg._attn_implementation = attn
    return cfg


def tiny_model(seed=0, attn='eager', dtype=torch.float32, **over):
    """The same weights for the same seed, whatever `attn` is."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    torch.manual_seed(seed)
    model = Qwen3_5ForCausalLM(tiny_config(attn, **over)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    model = model.to(dtype)
    for name, buf in model.named_buffers():          # .to(bf16) would round the RoPE frequencies; from_pretrained keeps them fp32
        if name.endswith('inv_freq'):
            buf.data = buf.data.float()
    return model
