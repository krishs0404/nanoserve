"""Model presets for pre-training (provided).

All presets are Llama-3-style (RMSNorm, RoPE, GQA, SwiGLU, tied embeddings), so the
checkpoint you train exports to a HF ``LlamaForCausalLM`` layout and loads with your M1
loader and M4 engine unchanged.

Vocab: GPT-2 BPE (50257 tokens) padded to 50304 (a multiple of 128, which keeps the
embedding / lm_head matmuls on fast tensor-core shapes). The padding slots hold the chat
special tokens for M8 (see ``tokenizer.py``).

Sizes (non-embedding / total params, tied embeddings):
    tiny             ~0.1M / 0.1M    CPU tests only (CharTokenizer vocab)
    tinystories-30m  ~9M   / 29M     TinyStories, a 4090 or a laptop GPU, ~30-60 min
    125m             ~83M  / 121M    FineWeb-Edu, ~2.5B tokens (~20 tokens/param, Chinchilla)

Why 125M and not bigger: 6 * N * D = 6 * 121e6 * 2.5e9 ~= 1.8e18 FLOPs, about 1.5-3 hours on
one H100 at 20-40% MFU (or ~10 h overnight on a 4090), so you can afford to run it more
than once. It is GPT-2-small-sized, so llm.c / nanoGPT / modded-nanogpt numbers are a
sanity check for your loss curve (llm.c's GPT-2 124M reaches ~3.3 val loss on FineWeb
after 10B tokens; treat published curves as a rough guide, not a target).
"""

from __future__ import annotations

from nanoserve.config import ModelConfig

GPT2_EOT = 50256
PADDED_VOCAB = 50304

PRESETS: dict[str, dict] = {
    "tiny": dict(
        vocab_size=260,  # CharTokenizer: 256 bytes + 3 specials (+1 spare)
        hidden_size=64,
        intermediate_size=172,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        eos_token_id=258,  # CharTokenizer "<|eot|>"
        bos_token_id=None,
    ),
    "tinystories-30m": dict(
        vocab_size=PADDED_VOCAB,
        hidden_size=384,
        intermediate_size=1024,
        num_layers=6,
        num_heads=6,
        num_kv_heads=2,
        head_dim=64,
        max_position_embeddings=1024,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        eos_token_id=GPT2_EOT,
        bos_token_id=None,
    ),
    "125m": dict(
        vocab_size=PADDED_VOCAB,
        hidden_size=768,
        intermediate_size=2304,
        num_layers=12,
        num_heads=12,
        num_kv_heads=4,
        head_dim=64,
        max_position_embeddings=2048,  # train at 1024; headroom for SFT / GRPO prompts + answers
        rope_theta=10000.0,
        tie_word_embeddings=True,
        eos_token_id=GPT2_EOT,
        bos_token_id=None,
    ),
}


def model_config(name: str, **overrides) -> ModelConfig:
    """ModelConfig for a preset, e.g. ``model_config("125m")``."""
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; have {list(PRESETS)}")
    kw = dict(PRESETS[name], arch="llama", rms_norm_eps=1e-5, rope_scaling=None)
    kw.update(overrides)
    return ModelConfig(**kw)


def count_params(config: ModelConfig, non_embedding: bool = False) -> int:
    """Analytic parameter count (matches ``sum(p.numel())`` of your Transformer)."""
    D, I, L = config.hidden_size, config.intermediate_size, config.num_layers
    H, Hkv, Dh = config.num_heads, config.num_kv_heads, config.head_dim
    attn = D * H * Dh + 2 * D * Hkv * Dh + H * Dh * D
    if config.attention_bias:
        attn += H * Dh + 2 * Hkv * Dh
    per_layer = attn + 3 * D * I + 2 * D
    body = L * per_layer + D  # + final norm
    if non_embedding:
        return body
    emb = config.vocab_size * D * (1 if config.tie_word_embeddings else 2)
    return body + emb
