"""Fused RMSNorm (+ residual add) in Triton. YOURS (M3, warm-up).

Hints:
    - One program per row; BLOCK_SIZE = next_power_of_2(D); load, square, sum,
      rsqrt, scale, store. Accumulate in fp32.
    - The fused variant does ``residual = x + residual; out = rmsnorm(residual)``
      in one pass, writing both, saving a full read+write of the hidden states.
    - Benchmark with ``triton.testing.do_bench`` against torch and report GB/s
      vs your GPU's peak bandwidth: this kernel should be memory-bound.
"""

from __future__ import annotations

import torch

from nanoserve.kernels import HAS_TRITON

if HAS_TRITON:
    import triton  # noqa: F401
    import triton.language as tl  # noqa: F401

    # @triton.jit
    # def _rmsnorm_kernel(...):
    #     ...


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """x: (..., D), weight: (D,) -> same shape/dtype as x."""
    raise NotImplementedError("M3: rmsnorm (Triton)")


def fused_add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (rmsnorm(x + residual), x + residual)."""
    raise NotImplementedError("M3: fused_add_rmsnorm (Triton)")
