"""Sampling. YOURS (Milestone 1)."""

from __future__ import annotations

import torch


def sample(
    logits: torch.Tensor,
    temperature: float | torch.Tensor = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Pick the next token per row.

    Args:
        logits: (B, V) fp32
        temperature: 0 means greedy (argmax). Scalar, or (B,) for per-request
            temperatures once the engine batches requests with different params.
        top_k: keep the k largest logits (None = off)
        top_p: nucleus sampling, keep the smallest set with cum prob >= p (None = off)
        generator: for reproducible tests

    Returns:
        (B,) int64 token ids

    Hints: apply temperature, then top-k, then top-p; mask with -inf, softmax,
    ``torch.multinomial``. Always keep at least one token for top-p.
    """
    raise NotImplementedError("M1: sample")
