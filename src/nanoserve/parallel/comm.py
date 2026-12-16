"""Collectives built from point-to-point send/recv. YOURS (M7)."""

from __future__ import annotations

import torch
import torch.distributed as dist


def ring_all_reduce(tensor: torch.Tensor, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    """Sum-all-reduce ``tensor`` in place across ranks using a ring.

    Two phases over world_size chunks: reduce-scatter (W-1 steps, each rank
    sends one chunk to rank+1 and adds the chunk received from rank-1), then
    all-gather (W-1 steps). Use dist.isend / dist.irecv (or batch_isend_irecv)
    to avoid deadlock. Each rank sends 2(W-1)/W * N bytes: bandwidth-optimal.

    Must match ``dist.all_reduce`` exactly for integer tensors and to fp
    tolerance for floats; handle numel not divisible by world_size.
    """
    raise NotImplementedError("M7: ring_all_reduce")


def all_gather_last_dim(
    tensor: torch.Tensor, group: dist.ProcessGroup | None = None
) -> torch.Tensor:
    """Concatenate each rank's tensor along the last dim (for vocab-parallel lm_head)."""
    raise NotImplementedError("M7: all_gather_last_dim")
