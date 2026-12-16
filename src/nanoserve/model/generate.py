"""Simple generation loops (before the engine exists). YOURS."""

from __future__ import annotations

import torch


@torch.inference_mode()
def generate_naive(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    eos_token_id: int | None = None,
) -> torch.Tensor:
    """M1: re-run the full sequence every step (O(T^2) work, no cache).

    input_ids: (B, T) -> (B, T + max_new_tokens). This is the correctness oracle
    for every faster path you build later.
    """
    raise NotImplementedError("M1: generate_naive")


@torch.inference_mode()
def generate_cached(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    eos_token_id: int | None = None,
) -> torch.Tensor:
    """M4: prefill once, then decode one token per step using ``engine.kv_cache.KVCache``.

    Must produce exactly the same greedy tokens as ``generate_naive``.
    """
    raise NotImplementedError("M4: generate_cached")
