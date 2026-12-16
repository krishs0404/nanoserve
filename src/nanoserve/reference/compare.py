"""Numerical comparison utilities (provided)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class ComparisonReport:
    max_abs_err: float
    mean_abs_err: float
    top1_agreement: float  # fraction of positions where argmax matches
    topk_overlap: float  # mean |topk(ours) ∩ topk(ref)| / k
    kl_ref_ours: float  # mean KL(ref || ours) over positions, nats

    def ok(self, atol: float = 1e-3, min_top1: float = 1.0) -> bool:
        return self.max_abs_err <= atol and self.top1_agreement >= min_top1

    def __str__(self) -> str:
        return (
            f"max|Δ|={self.max_abs_err:.3e}  mean|Δ|={self.mean_abs_err:.3e}  "
            f"top1={self.top1_agreement:.4f}  top5∩={self.topk_overlap:.4f}  KL={self.kl_ref_ours:.3e}"
        )


@torch.no_grad()
def compare_logits(ours: torch.Tensor, ref: torch.Tensor, k: int = 5) -> ComparisonReport:
    """ours, ref: (..., V) logits. Compared in fp32."""
    if ours.shape != ref.shape:
        raise ValueError(f"shape mismatch: ours {tuple(ours.shape)} vs ref {tuple(ref.shape)}")
    a = ours.float().reshape(-1, ours.shape[-1])
    b = ref.float().reshape(-1, ref.shape[-1])
    diff = (a - b).abs()
    top1 = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    ka, kb = a.topk(k, -1).indices, b.topk(k, -1).indices
    overlap = (ka.unsqueeze(-1) == kb.unsqueeze(-2)).any(-1).float().sum(-1).mean().item() / k
    kl = F.kl_div(
        F.log_softmax(a, -1), F.log_softmax(b, -1), log_target=True, reduction="batchmean"
    )
    return ComparisonReport(diff.max().item(), diff.mean().item(), top1, overlap, kl.item())


def compare_tokens(ours: list[int] | torch.Tensor, ref: list[int] | torch.Tensor) -> int:
    """Index of the first differing token, or -1 if identical (and same length)."""
    a = ours.tolist() if isinstance(ours, torch.Tensor) else list(ours)
    b = ref.tolist() if isinstance(ref, torch.Tensor) else list(ref)
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))
