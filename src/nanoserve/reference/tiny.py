"""Tiny random HF models (provided): the CPU-fast oracle for model tests.

They exercise everything the real checkpoints do (GQA, RoPE scaling, tied
embeddings, Qwen2's qkv bias) in milliseconds, so the M1 suite runs in CI.
"""

from __future__ import annotations

import torch

from nanoserve.config import ModelConfig

TINY_COMMON = dict(
    vocab_size=512,
    hidden_size=128,
    intermediate_size=344,
    num_hidden_layers=3,
    num_attention_heads=8,
    num_key_value_heads=2,
    max_position_embeddings=512,
    rms_norm_eps=1e-5,
)


def tiny_hf_config(arch: str = "llama", **overrides):
    """arch: "llama" (Llama-3 style, llama3 rope scaling, tied embeddings) or "qwen2"."""
    import transformers

    if arch == "llama":
        kw = dict(
            TINY_COMMON,
            rope_theta=500000.0,
            rope_scaling={
                "rope_type": "llama3",
                "factor": 32.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 64,
            },
            tie_word_embeddings=True,
            attention_bias=False,
            head_dim=16,
        )
        kw.update(overrides)
        cfg = transformers.LlamaConfig(**kw)
        cfg.architectures = ["LlamaForCausalLM"]
    elif arch == "qwen2":
        kw = dict(TINY_COMMON, rope_theta=1000000.0, tie_word_embeddings=True)
        kw.update(overrides)
        cfg = transformers.Qwen2Config(**kw)
        cfg.architectures = ["Qwen2ForCausalLM"]
    else:
        raise ValueError(arch)
    return cfg


def make_tiny_hf_model(
    arch: str = "llama", seed: int = 0, dtype: torch.dtype = torch.float32, **overrides
):
    """Returns (hf_model in eval mode, nanoserve ModelConfig)."""
    import transformers

    cfg = tiny_hf_config(arch, **overrides)
    torch.manual_seed(seed)
    cls = transformers.LlamaForCausalLM if arch == "llama" else transformers.Qwen2ForCausalLM
    model = cls(cfg).to(dtype).eval()
    # random init leaves norms at 1.0; perturb so a missing/miswired norm weight is caught
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.add_(0.1 * torch.randn_like(p))
            if name.endswith("bias"):
                p.normal_(0, 0.02)
    ns_cfg = ModelConfig.from_hf_dict(cfg.to_dict())
    return model, ns_cfg
