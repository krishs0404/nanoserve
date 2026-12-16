"""Cross-entropy. YOURS (Milestone 2). Reused by SFT (M8) and GRPO's log-probs (M9)."""

from __future__ import annotations

import torch

IGNORE_INDEX = -100


def cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
    reduction: str = "mean",
) -> torch.Tensor:
    """Token-level cross-entropy, written without ``F.cross_entropy`` / ``F.log_softmax``.

    Args:
        logits: (..., V) any float dtype; compute in fp32.
        targets: (...) int64, same leading shape; positions equal to ``ignore_index``
            contribute nothing.
        reduction: "mean" (over non-ignored positions), "sum", or "none" (same shape as
            targets, 0.0 at ignored positions).

    Must be stable for huge logits (1e4) and match ``F.cross_entropy`` to ~1e-5 in fp32.
    If every position is ignored, "mean" returns 0.0 (not NaN).

    Hints:
        - loss_i = logsumexp(logits_i) - logits_i[target_i]; subtract the row max before
          exp. ``torch.logsumexp`` is allowed; writing the max-subtraction yourself once
          is the point of the exercise.
        - Gather with a clamped target (ignored ids are -100), then zero those rows out.
        - Memory: for V=50K, (B*T, V) fp32 logits are the biggest activation in a small
          model. Stretch: chunk over rows, or fuse with lm_head (Liger-style).
    """
    raise NotImplementedError("M2: cross_entropy")
