"""Paged decode attention in Triton (flash-decoding). YOURS (M5).

Decode is one query token per sequence, so a (B, H) grid has too little
parallelism for long contexts. Split the KV length into partitions:
    stage 1: grid (B, Hkv or H, num_splits): partial (max, sum, acc) per split,
             reading K/V through the block table
    stage 2: reduce splits with the log-sum-exp trick
Oracle: ``nanoserve.engine.paged.paged_attention_ref`` and, in the test, SDPA on
the same K/V laid out contiguously.

Stretch: process all query heads of a GQA group in one program so each K/V
block is loaded once per group (big win for Hkv << H).
"""

from __future__ import annotations

import torch

from nanoserve.kernels import HAS_TRITON

if HAS_TRITON:
    import triton  # noqa: F401
    import triton.language as tl  # noqa: F401


def paged_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float | None = None,
    num_splits: int | None = None,
) -> torch.Tensor:
    """q: (B, H, Dh); k/v_cache: (num_blocks, block_size, Hkv, Dh);
    block_tables: (B, max_blocks) int32; seq_lens: (B,) int32 -> (B, H, Dh)."""
    raise NotImplementedError("M5: paged_decode_attention (Triton)")
