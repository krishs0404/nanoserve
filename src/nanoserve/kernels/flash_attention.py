"""FlashAttention-2 forward in Triton. YOURS (M5).

Hints:
    - Grid: (cdiv(T, BLOCK_M), B * H). Each program owns BLOCK_M query rows,
      loops over K/V tiles of BLOCK_N keeping running max m_i, normalizer l_i,
      and accumulator acc in registers (online softmax). Rescale acc by
      exp(m_old - m_new) each tile; divide by l_i at the end.
    - Causal: skip K/V tiles entirely above the diagonal; mask only the diagonal tile.
    - GQA: kv_head = q_head // (H // Hkv). Don't materialise repeated K/V.
    - Use exp2 with log2(e) folded into sm_scale (what the official kernels do).
    - Stretch: varlen (cu_seqlens) so the engine's flattened prefill batch works,
      and a KV-cache offset so a prefill chunk attends to earlier cached tokens.
    - Report TFLOP/s: flops = 4 * B * H * T * T * Dh (/2 for causal).
"""

from __future__ import annotations

import torch

from nanoserve.kernels import HAS_TRITON

if HAS_TRITON:
    import triton  # noqa: F401
    import triton.language as tl  # noqa: F401


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """q: (B, H, T, Dh), k/v: (B, Hkv, T, Dh) -> (B, H, T, Dh). fp16/bf16, Dh in {64, 128}."""
    raise NotImplementedError("M5: flash_attention (Triton)")
