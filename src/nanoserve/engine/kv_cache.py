"""Step 1 of M4: a contiguous KV cache. YOURS."""

from __future__ import annotations

import torch


class KVCache:
    """Preallocated K/V buffers for a fixed batch of sequences.

    Layout suggestion: k, v of shape (num_layers, B, Hkv, max_seq_len, Dh).

    Memory math to do by hand first (put it in your notes): bytes per token =
    2 (K and V) * num_layers * Hkv * Dh * dtype_bytes. For Llama 3.2 1B in bf16
    that's 2*16*8*64*2 = 32 KiB/token, so 8K context x 64 seqs = 16 GiB.
    That waste for short sequences is the motivation for paging.
    """

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        max_seq_len: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        raise NotImplementedError("M4: KVCache.__init__")

    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write k, v (B, Hkv, T, Dh) at ``positions`` (B, T); return all valid K/V
        for this layer so far, e.g. (B, Hkv, T_total, Dh)."""
        raise NotImplementedError("M4: KVCache.update")

    def truncate(self, seq_lens: torch.Tensor | list[int]) -> None:
        """Roll back to ``seq_lens`` cached tokens per sequence (speculative decoding:
        drop K/V of rejected draft tokens)."""
        raise NotImplementedError("M6: KVCache.truncate")

    @property
    def seq_lens(self) -> torch.Tensor:
        """(B,) number of cached tokens per sequence."""
        raise NotImplementedError("M4: KVCache.seq_lens")
