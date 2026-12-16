"""Pre-train with YOUR training stack (M2), single GPU or DDP via torchrun (M3).

    # CPU / laptop sanity check on TinyStories
    uv run python scripts/pretrain.py --preset tinystories-30m --data-dir data/tinystories \\
        --out-dir checkpoints/ts30m --device cpu --dtype float32 --max-steps 200 \\
        --micro-batch-size 8 --grad-accum-steps 1 --seq-len 256 --warmup-steps 20
    # the real run, 1 GPU
    uv run python scripts/pretrain.py --preset 125m --data-dir data/fineweb_edu --out-dir checkpoints/125m
    # the real run, 8 GPUs with your DDP (same tokens per step: accumulation 32 -> 4)
    uv run torchrun --nproc_per_node=8 scripts/pretrain.py --preset 125m --grad-accum-steps 4 \\
        --data-dir data/fineweb_edu --out-dir checkpoints/125m

Every TrainConfig field is a flag (``--max-lr 6e-4`` etc.). Re-running the same command resumes
from ``out_dir/ckpt_latest.pt``. Writes ``out_dir/log.jsonl`` and ``out_dir/hf/`` at the end.
"""

from __future__ import annotations

import argparse
import dataclasses
import os

import torch
import torch.distributed as dist

from nanoserve.train.pretrain import TrainConfig, train


def parse() -> TrainConfig:
    ap = argparse.ArgumentParser()
    for f in dataclasses.fields(TrainConfig):
        if f.name == "extra":
            continue
        flag = "--" + f.name.replace("_", "-")
        default = f.default
        if isinstance(default, bool):
            ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        elif isinstance(default, tuple):
            ap.add_argument(flag, type=float, nargs=len(default), default=default)
        else:
            ap.add_argument(flag, type=type(default), default=default)
    ns = vars(ap.parse_args())
    ns["betas"] = tuple(ns["betas"])
    return TrainConfig(**ns)


def main() -> None:
    cfg = parse()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
        if torch.cuda.is_available():
            local = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local)
            cfg.device = f"cuda:{local}"
    if cfg.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
    try:
        out = train(cfg)
        if int(os.environ.get("RANK", "0")) == 0:
            print(out)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
