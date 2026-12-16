"""Weight-only int8 (W8A16). YOURS (M4)."""

from __future__ import annotations

import torch
from torch import nn


def quantize_int8(
    w: torch.Tensor, group_size: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel (or per-group along K) int8.

    w: (N, K) -> (q int8 (N, K), scale fp32 (N, 1) or (N, K // group_size))
    scale = absmax / 127; q = round(w / scale).clamp(-127, 127)
    """
    raise NotImplementedError("M4: quantize_int8")


def dequantize_int8(
    q: torch.Tensor, scale: torch.Tensor, group_size: int | None = None
) -> torch.Tensor:
    raise NotImplementedError("M4: dequantize_int8")


class Int8Linear(nn.Module):
    """Drop-in for nn.Linear storing int8 weights + scales.

    v1: dequantize then matmul (correct, slow). v2: a Triton W8A16 GEMM that
    loads int8 tiles and dequantizes in registers (fast for decode / small M).
    """

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int | None = None) -> Int8Linear:
        raise NotImplementedError("M4: Int8Linear.from_linear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("M4: Int8Linear.forward")


def quantize_model_int8(model: nn.Module, skip: tuple[str, ...] = ("lm_head",)) -> nn.Module:
    """Replace every nn.Linear (except names in ``skip``) with Int8Linear, in place."""
    raise NotImplementedError("M4: quantize_model_int8")
