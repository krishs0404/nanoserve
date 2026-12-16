"""Step 2 of M2: paged KV cache (PagedAttention-style). YOURS."""

from __future__ import annotations

import torch


class OutOfBlocks(RuntimeError):
    """Raised when the allocator can't satisfy a request; the scheduler should preempt."""


class BlockAllocator:
    """Free-list allocator over ``num_blocks`` fixed-size KV blocks.

    Stretch: reference counts so sequences with a shared prompt prefix can share
    blocks (prefix caching), with copy-on-write when a shared block is appended to.
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        raise NotImplementedError("M2: BlockAllocator.__init__")

    @property
    def num_free(self) -> int:
        raise NotImplementedError

    def allocate(self) -> int:
        """Return a free block id; raise OutOfBlocks if none."""
        raise NotImplementedError("M2: BlockAllocator.allocate")

    def free(self, block_id: int) -> None:
        """Return a block (decrement its ref count; free at 0). Double free must raise."""
        raise NotImplementedError("M2: BlockAllocator.free")

    def blocks_needed(self, num_tokens: int) -> int:
        """ceil(num_tokens / block_size)."""
        raise NotImplementedError


def compute_slot_mapping(
    block_table: list[int], start_pos: int, num_tokens: int, block_size: int
) -> list[int]:
    """Physical slot (block_id * block_size + offset) for logical positions
    [start_pos, start_pos + num_tokens) of one sequence."""
    raise NotImplementedError("M2: compute_slot_mapping")


class PagedKVCache:
    """One preallocated pool shared by all sequences.

    k_cache, v_cache: (num_layers, num_blocks, block_size, Hkv, Dh)

    The model's attention gets, per forward:
        slot_mapping: (num_tokens,) where to write each new token's K/V
        block_tables: (B, max_blocks) padded with -1 (or 0 + seq_lens)
        seq_lens:     (B,) tokens of context per sequence, including new ones
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        raise NotImplementedError("M2: PagedKVCache.__init__")

    def write(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, slot_mapping: torch.Tensor
    ) -> None:
        """k, v: (num_tokens, Hkv, Dh) -> scatter into the pool at slot_mapping."""
        raise NotImplementedError("M2: PagedKVCache.write")

    def gather(
        self, layer_idx: int, block_table: list[int] | torch.Tensor, seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return contiguous (seq_len, Hkv, Dh) K and V for one sequence (slow path / tests)."""
        raise NotImplementedError("M2: PagedKVCache.gather")


def paged_attention_ref(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """Pure-PyTorch decode attention over a paged cache (one query token per sequence).

    q: (B, H, Dh); k_cache/v_cache: (num_blocks, block_size, Hkv, Dh) for ONE layer;
    block_tables: (B, max_blocks) int32; seq_lens: (B,) int32 -> out (B, H, Dh)

    This is the oracle for the Triton decode kernel in M3. It covers decode only;
    prefill chunks in a mixed batch need a gather + offset-causal-mask path
    (query at absolute position p sees keys 0..p) until a varlen kernel exists.
    """
    raise NotImplementedError("M2: paged_attention_ref")
