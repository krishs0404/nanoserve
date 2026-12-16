"""Tensor-parallel layers and model sharding. YOURS (M7).

Megatron split for one block (world size W):
    attention: q/k/v_proj column-parallel (each rank owns H/W query heads and
               Hkv/W KV heads), o_proj row-parallel -> one all-reduce
    mlp:       gate/up column-parallel, down row-parallel -> one all-reduce
So: 2 all-reduces per layer. KV cache per rank shrinks by W.
"""

from __future__ import annotations

import torch
from torch import nn


class ColumnParallelLinear(nn.Module):
    """Holds rows [rank*N/W, (rank+1)*N/W) of the (N, K) weight. Output stays sharded."""

    def __init__(
        self, in_features: int, out_features: int, bias: bool, rank: int, world_size: int
    ) -> None:
        super().__init__()
        raise NotImplementedError("M7: ColumnParallelLinear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class RowParallelLinear(nn.Module):
    """Holds columns [rank*K/W, ...) of the weight; input is sharded; output all-reduced."""

    def __init__(
        self, in_features: int, out_features: int, bias: bool, rank: int, world_size: int
    ) -> None:
        super().__init__()
        raise NotImplementedError("M7: RowParallelLinear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def shard_model(model: nn.Module, rank: int, world_size: int) -> nn.Module:
    """Convert a full ``Transformer`` (weights loaded) into this rank's TP shard, in place.

    Requires num_heads % W == 0 and num_kv_heads % W == 0. Works only if Attention
    reads its head counts from module attributes (self.num_heads, self.num_kv_heads),
    which you divide by W here.
    """
    raise NotImplementedError("M7: shard_model")
