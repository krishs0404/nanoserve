"""Tests for the provided plumbing. These run (and must pass) from day one."""

from __future__ import annotations

import importlib
import pkgutil

import pytest
import torch

import nanoserve
from nanoserve.bench.metrics import RequestTiming, summarize
from nanoserve.config import ModelConfig
from nanoserve.reference.compare import compare_logits, compare_tokens


def test_every_module_imports():
    """Catches syntax errors / bad imports anywhere in the package (also on CPU-only boxes)."""
    for mod in pkgutil.walk_packages(nanoserve.__path__, prefix="nanoserve."):
        importlib.import_module(mod.name)


@pytest.mark.parametrize("arch", ["llama", "qwen2"])
def test_tiny_config_parses(arch):
    from nanoserve.reference.tiny import make_tiny_hf_model

    _hf, cfg = make_tiny_hf_model(arch)
    assert cfg.arch == arch
    assert cfg.num_queries_per_kv == 4
    assert cfg.head_dim == 16
    assert cfg.attention_bias == (arch == "qwen2")
    if arch == "llama":
        assert cfg.rope_scaling["rope_type"] == "llama3"
        assert cfg.rope_theta == 500000.0


def test_config_from_hub_style_dict():
    d = {
        "architectures": ["Qwen2ForCausalLM"],
        "vocab_size": 151936,
        "hidden_size": 896,
        "intermediate_size": 4864,
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
    }
    cfg = ModelConfig.from_hf_dict(d)
    assert cfg.head_dim == 64 and cfg.attention_bias and cfg.rope_scaling is None


def test_compare_logits():
    a = torch.randn(2, 5, 50)
    r = compare_logits(a, a.clone())
    assert r.max_abs_err == 0 and r.top1_agreement == 1 and abs(r.kl_ref_ours) < 1e-6
    r2 = compare_logits(a + 0.01 * torch.randn_like(a), a)
    assert 0 < r2.max_abs_err < 0.1
    assert compare_tokens([1, 2, 3], [1, 2, 4]) == 2
    assert compare_tokens([1, 2], [1, 2]) == -1


def test_metrics_summary():
    ts = [RequestTiming(0.0, 0.1, 1.1, 10, 11) for _ in range(4)]
    s = summarize(ts, duration_s=2.0)
    assert s.output_tok_per_s == pytest.approx(22.0)
    assert s.ttft_ms_p50 == pytest.approx(100.0)
    assert s.tpot_ms_p50 == pytest.approx(100.0)


def test_training_presets():
    from nanoserve.train.configs import PRESETS, count_params, model_config

    assert set(PRESETS) >= {"tiny", "tinystories-30m", "125m"}
    cfg = model_config("125m")
    assert cfg.vocab_size % 128 == 0 and cfg.tie_word_embeddings
    assert 115e6 < count_params(cfg) < 130e6
    assert 20e6 < count_params(model_config("tinystories-30m")) < 35e6


def test_char_tokenizer_roundtrip():
    from nanoserve.train.tokenizer import CharTokenizer

    tok = CharTokenizer()
    s = "<|im_start|>user\nhé!<|im_end|>\n"
    ids = tok.encode(s)
    assert ids[0] == tok.convert_tokens_to_ids("<|im_start|>") and max(ids) < tok.vocab_size
    assert tok.decode(ids) == s


def test_arithmetic_dataset():
    from nanoserve.posttrain.rewards import make_arithmetic_dataset

    a = make_arithmetic_dataset(50, seed=1)
    assert a == make_arithmetic_dataset(50, seed=1)
    for ex in a:
        expr = ex["question"].removeprefix("What is ").removesuffix("?")
        assert str(eval(expr)) == ex["answer"]
        assert ex["solution"].endswith(f"#### {ex['answer']}")
