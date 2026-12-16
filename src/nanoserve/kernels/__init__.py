"""Milestone 5: Triton kernels.

Order: rmsnorm (warm-up, learn the Triton model) -> flash_attention (prefill)
-> decode_attention (paged, split-K / flash-decoding).

Every kernel has a torch oracle in its test; GPU tests skip without CUDA.
``HAS_TRITON`` lets the rest of the package import on CPU-only machines.
"""

try:
    import triton  # noqa: F401
    import triton.language as tl  # noqa: F401

    HAS_TRITON = True
except ImportError:  # CPU-only install (CI, laptop)
    HAS_TRITON = False

__all__ = ["HAS_TRITON"]
