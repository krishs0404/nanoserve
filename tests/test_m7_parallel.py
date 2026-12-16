"""Milestone 7: tensor parallel. Runs on CPU with 2 gloo processes; NCCL test on 2 GPUs."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from dist_utils import run_distributed

pytestmark = pytest.mark.m7


def _allreduce_worker(rank, world_size, numel, dtype):
    from nanoserve.parallel.comm import ring_all_reduce

    device = "cuda" if dist.get_backend() == "nccl" else "cpu"
    g = torch.Generator().manual_seed(rank)
    if dtype.is_floating_point:
        x = torch.randn(numel, generator=g).to(dtype)
    else:
        x = torch.randint(-100, 100, (numel,), generator=g).to(dtype)
    x = x.to(device)
    ref = x.clone()
    dist.all_reduce(ref)
    out = ring_all_reduce(x)
    return (out.cpu(), ref.cpu())


@pytest.mark.parametrize("numel", [1, 7, 1024, 100_003])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_ring_all_reduce_matches_dist(numel, dtype):
    for out, ref in run_distributed(_allreduce_worker, 2, numel, dtype):
        if dtype.is_floating_point:
            torch.testing.assert_close(out, ref)
        else:
            assert torch.equal(out, ref)


def test_ring_all_reduce_4_ranks():
    for out, ref in run_distributed(_allreduce_worker, 4, 1001, torch.float32):
        torch.testing.assert_close(out, ref)


def _gather_worker(rank, world_size):
    from nanoserve.parallel.comm import all_gather_last_dim

    x = torch.full((2, 3), float(rank))
    return all_gather_last_dim(x)


def test_all_gather_last_dim():
    for out in run_distributed(_gather_worker, 2):
        assert out.shape == (2, 6)
        assert torch.equal(out[:, :3], torch.zeros(2, 3)) and torch.equal(
            out[:, 3:], torch.ones(2, 3)
        )


def _tp_model_worker(rank, world_size, arch):
    from helpers import build_ours
    from nanoserve.parallel.tp import shard_model
    from nanoserve.reference.tiny import make_tiny_hf_model

    hf, cfg = make_tiny_hf_model(arch, seed=0)
    full = build_ours(hf, cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 17), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ref = full(ids)
        tp = shard_model(build_ours(hf, cfg), rank, world_size)
        n_full = sum(p.numel() for p in full.parameters())
        n_tp = sum(p.numel() for p in tp.parameters())
        out = tp(ids)
    return out, ref, n_tp / n_full


@pytest.mark.parametrize("arch", ["llama", "qwen2"])
def test_tp2_model_matches_single(arch):
    for out, ref, frac in run_distributed(_tp_model_worker, 2, arch):
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
        assert frac < 0.8, "each rank should hold roughly half the layer weights"


@pytest.mark.multigpu
def test_ring_all_reduce_nccl():
    for out, ref in run_distributed(_allreduce_worker, 2, 1 << 20, torch.float32, backend="nccl"):
        torch.testing.assert_close(out, ref)
