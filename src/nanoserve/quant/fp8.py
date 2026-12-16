"""FP8 (e4m3) weights. YOURS (M4).

e4m3 max = 448. Per-tensor or per-channel scale = absmax / 448.
On Hopper/Ada (sm_89+), ``torch._scaled_mm`` does a real FP8 GEMM (W8A8 with a
dynamic per-token activation scale). On older GPUs, fall back to dequant + bf16
matmul (still halves weight memory).
"""

from __future__ import annotations

import torch
from torch import nn

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0


def quantize_fp8(w: torch.Tensor, per_channel: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """w: (N, K) -> (q float8_e4m3fn (N, K), scale fp32 (N, 1) or scalar)."""
    raise NotImplementedError("M4: quantize_fp8")


def dequantize_fp8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError("M4: dequantize_fp8")


class Fp8Linear(nn.Module):
    @classmethod
    def from_linear(cls, linear: nn.Linear, per_channel: bool = True) -> Fp8Linear:
        raise NotImplementedError("M4: Fp8Linear.from_linear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("M4: Fp8Linear.forward")
