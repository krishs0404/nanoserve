"""Milestone 10: roofline math. Do these on paper first, then make the code agree."""

from __future__ import annotations

import pytest

from nanoserve.bench.roofline import GPUS
from nanoserve.config import ModelConfig

pytestmark = pytest.mark.m10

LLAMA_1B = ModelConfig(
    vocab_size=128256, hidden_size=2048, intermediate_size=8192, num_layers=16,
    num_heads=32, num_kv_heads=8, head_dim=64, tie_word_embeddings=True,
)  # fmt: skip


def test_matmul_counts():
    from nanoserve.bench.roofline import arithmetic_intensity, matmul_bytes, matmul_flops

    assert matmul_flops(2, 3, 4) == 48
    assert matmul_bytes(2, 3, 4, dtype_bytes=2) == 2 * (2 * 4 + 4 * 3 + 2 * 3)
    # square bf16 GEMM intensity grows ~ n/3
    n = 4096
    ai = arithmetic_intensity(matmul_flops(n, n, n), matmul_bytes(n, n, n))
    assert ai == pytest.approx(n / 3, rel=1e-6)


def test_attainable():
    from nanoserve.bench.roofline import attainable_tflops

    h100 = GPUS["H100-SXM"]
    assert attainable_tflops(1.0, h100) == pytest.approx(3.35)  # memory-bound
    assert attainable_tflops(10_000, h100) == pytest.approx(989.0)  # compute-bound


def test_decode_is_memory_bound_at_batch_1():
    from nanoserve.bench.roofline import arithmetic_intensity, decode_step_cost

    flops, bytes_ = decode_step_cost(LLAMA_1B, batch_size=1, context_len=512)
    # weights dominate: ~1.24B params * 2 bytes (tied embedding read once for lm_head)
    assert 2.2e9 < bytes_ < 3.0e9
    assert 2.0e9 < flops < 3.2e9
    assert arithmetic_intensity(flops, bytes_) < 2


def test_decode_intensity_grows_with_batch_until_kv_dominates():
    from nanoserve.bench.roofline import arithmetic_intensity, decode_step_cost

    ai = [arithmetic_intensity(*decode_step_cost(LLAMA_1B, b, 512)) for b in (1, 8, 64)]
    assert ai[0] < ai[1] < ai[2]
    # at long context the KV cache read per sequence caps intensity
    short = arithmetic_intensity(*decode_step_cost(LLAMA_1B, 64, 512))
    long = arithmetic_intensity(*decode_step_cost(LLAMA_1B, 64, 32768))
    assert long < short


def test_prefill_is_compute_bound():
    from nanoserve.bench.roofline import arithmetic_intensity, prefill_cost

    ai = arithmetic_intensity(*prefill_cost(LLAMA_1B, num_tokens=2048))
    assert ai > GPUS["H100-SXM"].ridge_point
