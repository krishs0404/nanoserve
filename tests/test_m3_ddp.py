"""Milestone 3: your own DDP + ZeRO-1. Runs on CPU with 2 gloo processes; NCCL on 2 GPUs.

The oracle is always the same: one process training on the full global batch.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from dist_utils import run_distributed

pytestmark = pytest.mark.m3

VOCAB, D, B_GLOBAL, T = 11, 8, 8, 6


class Toy(nn.Module):
    """Tied embedding (one param used twice), an MLP, and optionally an unused param."""

    def __init__(self, with_unused: bool = False) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.fc1 = nn.Linear(D, 4 * D)
        self.fc2 = nn.Linear(4 * D, D)
        if with_unused:
            self.unused = nn.Linear(3, 3)

    def forward(self, ids):
        h = self.emb(ids)
        h = h + self.fc2(F.gelu(self.fc1(h)))
        return h @ self.emb.weight.T


def _data(step):
    g = torch.Generator().manual_seed(1000 + step)
    ids = torch.randint(0, VOCAB, (B_GLOBAL, T + 1), generator=g)
    return ids[:, :-1], ids[:, 1:]


def _loss(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


def _reference(steps, with_unused=False, accum=1):
    torch.manual_seed(0)  # == rank 0's init
    model = Toy(with_unused)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for s in range(steps):
        x, y = _data(s)
        _loss(model, x, y).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _local(x, y, rank, world):
    n = x.shape[0] // world
    return x[rank * n : (rank + 1) * n], y[rank * n : (rank + 1) * n]


def _device():
    return f"cuda:{dist.get_rank()}" if dist.get_backend() == "nccl" else "cpu"


# --------------------------------------------------------------------------- workers


def _broadcast_worker(rank, world):
    from nanoserve.train.ddp import broadcast_params

    torch.manual_seed(rank)  # different init per rank
    model = Toy()
    model.register_buffer("buf", torch.full((2,), float(rank)))
    broadcast_params(model, src=0)
    return {k: v.clone() for k, v in model.state_dict().items()}


def _naive_worker(rank, world):
    from nanoserve.train.ddp import allreduce_grads_naive, broadcast_params

    torch.manual_seed(rank)
    model = Toy()
    broadcast_params(model)
    x, y = _local(*_data(0), rank, world)
    _loss(model, x, y).backward()
    allreduce_grads_naive(model)
    return {n: p.grad.clone() for n, p in model.named_parameters()}


def _ddp_worker(rank, world, bucket_mb, steps, with_unused):
    from nanoserve.train.ddp import DDP

    torch.manual_seed(rank)
    dev = _device()
    model = DDP(Toy(with_unused).to(dev), bucket_size_mb=bucket_mb)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for s in range(steps):
        x, y = _local(*_data(s), rank, world)
        _loss(model, x.to(dev), y.to(dev)).backward()
        model.finish_gradient_synchronization()
        opt.step()
        opt.zero_grad(set_to_none=True)
    return {k: v.detach().cpu().clone() for k, v in model.module.state_dict().items()}


def _no_sync_worker(rank, world):
    from nanoserve.train.ddp import DDP

    torch.manual_seed(rank)
    model = DDP(Toy(), bucket_size_mb=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for s in range(2):
        x, y = _local(*_data(s), rank, world)
        half = x.shape[0] // 2
        with model.no_sync():
            (_loss(model, x[:half], y[:half]) / 2).backward()
        (_loss(model, x[half:], y[half:]) / 2).backward()
        model.finish_gradient_synchronization()
        opt.step()
        opt.zero_grad(set_to_none=True)
    return {k: v.detach().clone() for k, v in model.module.state_dict().items()}


def _overlap_worker(rank, world):
    """All buckets must be launched by hooks DURING backward, not after it."""
    from nanoserve.train.ddp import DDP

    model = DDP(Toy(), bucket_size_mb=0.0)  # cap 0: one bucket per param
    calls = {"n": 0}
    real = dist.all_reduce

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    x, y = _local(*_data(0), rank, world)
    loss = _loss(model, x, y)
    dist.all_reduce = counting
    try:
        loss.backward()
        during = calls["n"]
        model.finish_gradient_synchronization()
    finally:
        dist.all_reduce = real
    return during, len(list(model.module.parameters()))


def _zero1_worker(rank, world):
    from nanoserve.train.ddp import DDP, ShardedOptimizer

    torch.manual_seed(rank)
    model = DDP(Toy(), bucket_size_mb=25)
    opt = ShardedOptimizer(model.parameters(), torch.optim.AdamW, lr=1e-2)
    for s in range(3):
        x, y = _local(*_data(s), rank, world)
        _loss(model, x, y).backward()
        model.finish_gradient_synchronization()
        opt.step()
        opt.zero_grad(set_to_none=True)
    state = {k: v.detach().clone() for k, v in model.module.state_dict().items()}
    return state, opt.local_state_numel()


def _train_step_worker(rank, world):
    """Your M2 train_step must be DDP-aware (no_sync on all but the last micro-batch)."""
    from helpers import tiny_model
    from nanoserve.train.ddp import DDP
    from nanoserve.train.optim import AdamW
    from nanoserve.train.pretrain import train_step

    model = DDP(tiny_model(seed=rank))
    opt = AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(0, 260, (8, 17), generator=g)
    x, y = _local(ids[:, :-1], ids[:, 1:], rank, world)
    micro = [(x[i : i + 2], y[i : i + 2]) for i in range(0, 4, 2)]
    out = train_step(model, opt, micro, lr=1e-3, grad_clip=1.0)
    return {k: v.detach().clone() for k, v in model.module.state_dict().items()}, out["grad_norm"]


# --------------------------------------------------------------------------- tests


def _assert_states(states, ref, atol=1e-6):
    for st in states:
        assert st.keys() == ref.keys()
        for k in ref:
            torch.testing.assert_close(
                st[k], ref[k], atol=atol, rtol=1e-5, msg=lambda m, k=k: f"{k}: {m}"
            )


def test_assign_buckets():
    from nanoserve.train.ddp import assign_buckets

    assert assign_buckets([4, 4, 4, 4], 8) == [[3, 2], [1, 0]]
    assert assign_buckets([10, 1, 1], 5) == [[2, 1, 0]]
    assert assign_buckets([1, 10, 1], 5) == [[2, 1], [0]]
    assert assign_buckets([3, 3, 3], 1) == [[2], [1], [0]]
    assert assign_buckets([3, 3, 3], 10**9) == [[2, 1, 0]]


def test_broadcast_params():
    out = run_distributed(_broadcast_worker, 2)
    torch.manual_seed(0)
    ref = Toy().state_dict()
    for st in out:
        for k in ref:
            torch.testing.assert_close(st[k], ref[k])
        assert torch.equal(st["buf"], torch.zeros(2))


def test_naive_allreduce_equals_full_batch_grads():
    out = run_distributed(_naive_worker, 2)
    torch.manual_seed(0)
    model = Toy()
    _loss(model, *_data(0)).backward()
    for grads in out:
        for n, p in model.named_parameters():
            torch.testing.assert_close(grads[n], p.grad, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("bucket_mb", [0.0, 0.002, 25.0], ids=["per-param", "few", "one"])
def test_ddp_matches_single_process(bucket_mb):
    _assert_states(run_distributed(_ddp_worker, 2, bucket_mb, 3, False), _reference(3))


def test_ddp_unused_param_no_deadlock():
    _assert_states(
        run_distributed(_ddp_worker, 2, 0.0001, 2, True), _reference(2, with_unused=True)
    )


def test_ddp_4_ranks():
    _assert_states(run_distributed(_ddp_worker, 4, 0.002, 2, False), _reference(2))


def test_ddp_no_sync_grad_accumulation():
    _assert_states(run_distributed(_no_sync_worker, 2), _reference(2))


def test_ddp_overlaps_communication_with_backward():
    for during, n_params in run_distributed(_overlap_worker, 2):
        assert during == n_params, f"{during} of {n_params} buckets launched during backward"


def test_zero1_matches_adamw_and_shards_state():
    out = run_distributed(_zero1_worker, 2)
    _assert_states([st for st, _ in out], _reference(3))
    torch.manual_seed(0)
    total = 2 * sum(p.numel() for p in Toy().parameters())  # exp_avg + exp_avg_sq
    local = [n for _, n in out]
    assert sum(local) == total
    assert all(0 < n < total for n in local)  # each rank holds only its shard


def test_train_step_with_ddp():
    from helpers import tiny_model
    from nanoserve.train.optim import AdamW
    from nanoserve.train.pretrain import train_step

    out = run_distributed(_train_step_worker, 2)
    ref = tiny_model(seed=0)
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(0, 260, (8, 17), generator=g)
    r = train_step(
        ref, AdamW(ref.parameters(), lr=1e-3), [(ids[:, :-1], ids[:, 1:])], lr=1e-3, grad_clip=1.0
    )
    _assert_states([st for st, _ in out], dict(ref.state_dict()), atol=1e-5)
    for _, gn in out:
        assert gn == pytest.approx(r["grad_norm"], rel=1e-4)


@pytest.mark.multigpu
def test_ddp_nccl():
    out = run_distributed(_ddp_worker, 2, 0.002, 3, False, backend="nccl")
    _assert_states(out, _reference(3), atol=1e-4)
