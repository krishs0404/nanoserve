"""Data-parallel training, by hand. YOURS (Milestone 3).

Build it in this order (each step has tests; CS336 assignment 2 walks the same path):
    1. ``broadcast_params`` + a naive DDP: after backward, all-reduce every grad, divide by
       world size. Correct but slow: one tiny collective per parameter, none overlapped.
    2. ``assign_buckets`` + ``DDP``: group grads into ~25 MB buckets in REVERSE parameter
       order (that's the order backward produces them), and launch each bucket's
       ``dist.all_reduce(..., async_op=True)`` from a ``register_post_accumulate_grad_hook``
       the moment its last grad is ready. Communication now overlaps backward compute.
    3. ``ShardedOptimizer`` (ZeRO stage 1): each rank keeps optimizer state for only
       1/world of the params, steps those, then broadcasts them to the other ranks.

Stretch (no tests): FSDP / ZeRO-3 for one decoder layer at a time (all-gather the layer's
flat params before its forward and backward, reduce-scatter its grads, free the full
params after), then compare memory and step time with ``torch.distributed.fsdp.fully_shard``.

Everything must work on CPU with the gloo backend (the tests spawn 2 processes) and on
GPUs with NCCL via ``torchrun --nproc_per_node=N scripts/pretrain.py ...``.
Note on gloo: its all_reduce supports SUM, so do the division by world size yourself.
"""

from __future__ import annotations

import contextlib  # noqa: F401
from collections.abc import Iterator  # noqa: F401

import torch
import torch.distributed as dist  # noqa: F401
from torch import nn


def broadcast_params(module: nn.Module, src: int = 0) -> None:
    """Make every rank's parameters AND buffers equal to rank ``src``'s (in place)."""
    raise NotImplementedError("M3: broadcast_params")


def allreduce_grads_naive(module: nn.Module) -> None:
    """Step 1: for each param with a grad, all-reduce it (SUM) and divide by world size."""
    raise NotImplementedError("M3: allreduce_grads_naive")


def assign_buckets(param_numels: list[int], bucket_numel: int) -> list[list[int]]:
    """Greedy bucketing in REVERSE order of the given params.

    ``param_numels[i]`` is the size of param i (in forward / registration order). Walk
    i = n-1, n-2, ..., 0, appending to the current bucket; close the bucket once its
    total numel is >= ``bucket_numel`` (so a param bigger than the cap gets a bucket of
    its own, and no bucket is empty). Returns lists of param indices, each in the order
    they were added. Example: numels [4, 4, 4, 4], cap 8 -> [[3, 2], [1, 0]].
    """
    raise NotImplementedError("M3: assign_buckets")


class DDP(nn.Module):
    """Bucketed DDP with communication overlapped with backward.

    Usage (what ``train_step`` does):
        model = DDP(model, bucket_size_mb=25)
        with model.no_sync():           # all micro-batches but the last: local accumulation only
            loss.backward()
        loss.backward()                 # last micro-batch: hooks launch async all-reduces
        model.finish_gradient_synchronization()   # wait, copy back, average
        optimizer.step()

    Must give each rank exactly the grads of the full global batch (sum over ranks / world).
    Expose the wrapped model as ``self.module`` (checkpoints save ``model.module``).

    Hints:
        - In __init__: broadcast_params, then ``assign_buckets`` with
          bucket_numel = int(bucket_size_mb * 2**20) // element_size (0 = one bucket per param), and register
          ``p.register_post_accumulate_grad_hook(hook)`` on each param that requires grad.
        - Tied embeddings: ``named_parameters()`` yields the shared tensor once, so it gets
          one hook and one slot in a bucket. Good. Don't iterate ``state_dict()``.
        - The hook marks the param ready; when a bucket is complete, flatten its grads
          (``torch._utils._flatten_dense_tensors`` or a preallocated buffer) and launch
          ``dist.all_reduce(flat, async_op=True)``; keep the work handle.
        - ``finish_gradient_synchronization``: wait on every handle, divide, unflatten
          back into ``p.grad``, reset per-step state. Params that got no grad this step
          (unused) must not deadlock: launch any bucket still pending here, and leave
          those params' ``.grad`` as None (a zero grad would still move them through
          AdamW's weight decay; the test checks this).
        - ``no_sync()``: a context manager that turns the hooks into no-ops.
    """

    def __init__(self, module: nn.Module, bucket_size_mb: float = 25.0) -> None:
        super().__init__()
        self.module = module
        raise NotImplementedError("M3: DDP.__init__")

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def no_sync(self):
        raise NotImplementedError("M3: DDP.no_sync")

    def finish_gradient_synchronization(self) -> None:
        raise NotImplementedError("M3: DDP.finish_gradient_synchronization")


class ShardedOptimizer(torch.optim.Optimizer):
    """ZeRO stage 1: shard optimizer state across ranks.

    ``ShardedOptimizer(model.parameters(), AdamW, lr=..., weight_decay=...)``. Param i is
    owned by rank ``i % world_size`` (or balance by numel: your call, but every param has
    exactly one owner). Each rank builds an inner ``optimizer_cls`` over ONLY its owned
    params, so its state is ~1/world of the total. ``step()``: inner step, then for every
    param ``dist.broadcast(p.data, src=owner)``. Grads must already be averaged (DDP).

    Results must equal the unsharded optimizer exactly (same math, just split up).
    Hint: subclass ``torch.optim.Optimizer`` so LR schedules can write ``param_groups``;
    forward ``param_groups`` changes (lr) to the inner optimizer before stepping.
    """

    def __init__(self, params, optimizer_cls: type[torch.optim.Optimizer], **kwargs) -> None:
        raise NotImplementedError("M3: ShardedOptimizer.__init__")

    @torch.no_grad()
    def step(self, closure=None):
        raise NotImplementedError("M3: ShardedOptimizer.step")

    def local_state_numel(self) -> int:
        """Elements of optimizer state held on THIS rank: the sum of ``t.numel()`` over every
        state tensor ``t`` with the same shape as its param (exp_avg, exp_avg_sq for AdamW)."""
        raise NotImplementedError("M3: ShardedOptimizer.local_state_numel")
