"""Optimizer, LR schedule, grad clipping. YOURS (Milestone 2)."""

from __future__ import annotations

import math  # noqa: F401  (you'll want it for the cosine)
from collections.abc import Iterable

import torch
from torch import nn


class AdamW(torch.optim.Optimizer):
    """AdamW (Loshchilov & Hutter), written by hand. Must match ``torch.optim.AdamW``
    (default ``foreach``/``fused`` off) to ~1e-6 over many steps.

    For each param p with grad g, at step t (starting at 1):
        m = b1*m + (1-b1)*g
        v = b2*v + (1-b2)*g^2
        p = p - lr*wd*p                                  # decoupled weight decay, applied first
        p = p - lr * (m / (1-b1^t)) / (sqrt(v / (1-b2^t)) + eps)

    State per param: ``step`` (int or 0-d tensor), ``exp_avg``, ``exp_avg_sq`` (fp32, same
    shape). Keep the state names: checkpoints and the ZeRO-1 test (M3) read them.
    Read ``lr`` / ``weight_decay`` from ``group`` every step: the LR schedule writes
    ``group["lr"]`` before each step, and param groups give norms / biases wd=0.

    Hint: do the math under ``torch.no_grad()``; skip params whose ``.grad`` is None.
    Memory: 2 fp32 states per param = 8 bytes/param (+4 for a fp32 master copy in mixed
    precision): that is what ZeRO shards in M3.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        raise NotImplementedError("M2: AdamW.step")


def cosine_lr(
    step: int, max_lr: float, min_lr: float, warmup_steps: int, total_steps: int
) -> float:
    """Linear warmup then cosine decay (the CS336 / nanoGPT schedule).

        step <  warmup_steps:              max_lr * (step + 1) / warmup_steps
        warmup_steps <= step <= total:     min_lr + 0.5 * (1 + cos(pi * progress)) * (max_lr - min_lr)
                                           with progress = (step - warmup_steps) / (total_steps - warmup_steps)
        step >  total_steps:               min_lr

    So lr(warmup_steps) == max_lr and lr(total_steps) == min_lr. Handle warmup_steps == 0.
    Stretch: WSD (warmup-stable-decay), which lets you branch off checkpoints for free.
    """
    raise NotImplementedError("M2: cosine_lr")


def clip_grad_norm_(
    params: Iterable[torch.Tensor], max_norm: float, eps: float = 1e-6
) -> torch.Tensor:
    """Scale grads in place so their global L2 norm is at most ``max_norm``.

    Returns the total norm BEFORE clipping (fp32 0-d tensor), like
    ``torch.nn.utils.clip_grad_norm_``. Scale factor: ``max_norm / (total + eps)``, applied
    only when it is < 1. Skip params without grads. Log this number every step: spikes in
    grad norm are the first sign of an LR that is too high.
    """
    raise NotImplementedError("M2: clip_grad_norm_")


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Two groups: ``{"params": [...], "weight_decay": weight_decay}`` for every param with
    ndim >= 2 that is not an embedding (matmul weights), and ``{"params": [...],
    "weight_decay": 0.0}`` for the rest (norm weights, biases, ``embed_tokens``).

    Tied embeddings: ``embed_tokens.weight`` is ``lm_head.weight``; it must appear exactly
    once across both groups (iterate ``model.named_parameters()``, which de-duplicates).
    """
    raise NotImplementedError("M2: param_groups")
