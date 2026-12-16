"""Run a function on N CPU processes with the gloo backend (for M7 tests)."""

from __future__ import annotations

import os
import pickle
import socket
import traceback

import torch.distributed as dist
import torch.multiprocessing as mp


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world_size, port, fn, args, queue, backend):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    try:
        dist.init_process_group(backend, rank=rank, world_size=world_size)
        if backend == "nccl":
            import torch

            torch.cuda.set_device(rank)
        result = fn(rank, world_size, *args)
        queue.put((rank, "ok", pickle.dumps(result)))  # by value: no fd-shared tensors
    except NotImplementedError as e:
        queue.put((rank, "notimpl", str(e)))
    except Exception:
        queue.put((rank, "error", traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_distributed(fn, world_size: int = 2, *args, backend: str = "gloo", timeout: float = 300):
    """Returns [result of rank 0, rank 1, ...]. Re-raises NotImplementedError from workers."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target=_worker, args=(r, world_size, port, fn, args, queue, backend))
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    results = {}
    try:
        for _ in range(world_size):
            rank, status, payload = queue.get(timeout=timeout)
            if status == "notimpl":
                raise NotImplementedError(payload)
            if status == "error":
                raise RuntimeError(f"rank {rank} failed:\n{payload}")
            results[rank] = pickle.loads(payload)
    finally:
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
    return [results[r] for r in range(world_size)]
