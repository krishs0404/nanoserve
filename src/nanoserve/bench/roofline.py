"""Roofline helpers. Hardware table provided; the FLOP / byte models are YOURS (M10).

Write these by hand: being able to do this math on a whiteboard ("is decode at
batch 1 compute- or memory-bound on an H100? at what batch does it flip?") is
exactly what inference interviews probe.
"""

from __future__ import annotations

from dataclasses import dataclass

from nanoserve.config import ModelConfig


@dataclass(frozen=True)
class GPUSpec:
    name: str
    bf16_tflops: float  # dense tensor-core peak
    fp8_tflops: float | None
    hbm_gbps: float  # memory bandwidth, GB/s
    memory_gb: float

    @property
    def ridge_point(self) -> float:
        """FLOPs/byte where the roofline turns from memory- to compute-bound (bf16)."""
        return self.bf16_tflops * 1e12 / (self.hbm_gbps * 1e9)


# Datasheet peaks (dense, no sparsity). Real achievable is ~70-85% of these.
GPUS: dict[str, GPUSpec] = {
    "H100-SXM": GPUSpec("H100-SXM", 989.0, 1979.0, 3350.0, 80),
    "H100-PCIe": GPUSpec("H100-PCIe", 756.0, 1513.0, 2000.0, 80),
    "A100-80G": GPUSpec("A100-80G", 312.0, None, 2039.0, 80),
    "L40S": GPUSpec("L40S", 362.0, 733.0, 864.0, 48),
    "RTX-4090": GPUSpec("RTX-4090", 165.0, 330.0, 1008.0, 24),
    "A10G": GPUSpec("A10G", 125.0, None, 600.0, 24),
}


def matmul_flops(m: int, n: int, k: int) -> int:
    """FLOPs of (m, k) @ (k, n)."""
    raise NotImplementedError("M10: matmul_flops")


def matmul_bytes(m: int, n: int, k: int, dtype_bytes: int = 2) -> int:
    """Minimum HBM traffic: read A and B once, write C once."""
    raise NotImplementedError("M10: matmul_bytes")


def arithmetic_intensity(flops: float, bytes_: float) -> float:
    raise NotImplementedError("M10: arithmetic_intensity")


def attainable_tflops(intensity: float, gpu: GPUSpec) -> float:
    """min(peak, intensity * bandwidth), in TFLOP/s."""
    raise NotImplementedError("M10: attainable_tflops")


def decode_step_cost(
    config: ModelConfig,
    batch_size: int,
    context_len: int,
    weight_bytes: float = 2,
    kv_bytes: float = 2,
) -> tuple[float, float]:
    """(FLOPs, bytes) for one decode step of the whole model at this batch/context.

    Count: weight matmuls (~2 * params * B), attention (QK^T and PV over
    context_len), weight bytes (read once per step, shared by the batch!) and
    KV-cache bytes (per sequence). Ignore norms/activations or justify them.
    With tied embeddings the (V, D) matrix is stored, and read, once (by lm_head).
    """
    raise NotImplementedError("M10: decode_step_cost")


def prefill_cost(
    config: ModelConfig, num_tokens: int, weight_bytes: float = 2
) -> tuple[float, float]:
    """(FLOPs, bytes) for prefilling ``num_tokens`` of one sequence."""
    raise NotImplementedError("M10: prefill_cost")
