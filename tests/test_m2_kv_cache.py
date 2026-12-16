"""Milestone 2.1: contiguous KV cache. Cached decoding == naive decoding."""

from __future__ import annotations

import pytest
import torch

from helpers import build_ours, random_prompts

pytestmark = pytest.mark.m2


def test_kv_cache_update_and_lens():
    from nanoserve.engine.kv_cache import KVCache

    c = KVCache(
        num_layers=2, batch_size=2, max_seq_len=16, num_kv_heads=2, head_dim=4, dtype=torch.float32
    )
    k = torch.randn(2, 2, 5, 4)
    v = torch.randn(2, 2, 5, 4)
    pos = torch.arange(5).expand(2, 5)
    k_all, v_all = c.update(0, k, v, pos)
    torch.testing.assert_close(k_all[..., :5, :], k)
    torch.testing.assert_close(v_all[..., :5, :], v)
    k1, v1 = torch.randn(2, 2, 1, 4), torch.randn(2, 2, 1, 4)
    k_all, _ = c.update(0, k1, v1, torch.full((2, 1), 5))
    torch.testing.assert_close(k_all[..., 5:6, :], k1)
    torch.testing.assert_close(k_all[..., :5, :], k)
    c.update(1, k, v, pos)
    c.update(1, k1, v1, torch.full((2, 1), 5))
    assert c.seq_lens.tolist() == [6, 6]  # per sequence, not per update() call


def test_prefill_then_decode_logits_match_full_forward(tiny_hf):
    from nanoserve.engine.kv_cache import KVCache

    hf, cfg = tiny_hf
    model = build_ours(hf, cfg)
    ids = torch.randint(0, cfg.vocab_size, (1, 20))
    cache = KVCache(cfg.num_layers, 1, 64, cfg.num_kv_heads, cfg.head_dim, dtype=torch.float32)
    with torch.no_grad():
        full = model(ids)
        pre = model(ids[:, :15], positions=torch.arange(15)[None], kv_cache=cache)
        steps = [
            model(ids[:, t : t + 1], positions=torch.tensor([[t]]), kv_cache=cache)
            for t in range(15, 20)
        ]
    torch.testing.assert_close(pre, full[:, :15], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(steps, 1), full[:, 15:], atol=1e-5, rtol=1e-5)


def test_generate_cached_equals_naive(tiny_hf):
    from nanoserve.model.generate import generate_cached, generate_naive

    hf, cfg = tiny_hf
    model = build_ours(hf, cfg)
    for prompt in random_prompts(3, cfg.vocab_size, seed=2):
        x = torch.tensor([prompt])
        assert torch.equal(generate_cached(model, x, 20), generate_naive(model, x, 20))
