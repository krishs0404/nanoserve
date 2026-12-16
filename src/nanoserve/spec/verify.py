"""Verification of draft tokens. YOURS (M6)."""

from __future__ import annotations

import torch


def verify_greedy(draft_tokens: torch.Tensor, target_logits: torch.Tensor) -> list[int]:
    """Greedy verification.

    draft_tokens: (k,); target_logits: (k + 1, V), where row i is the target's
    prediction AFTER consuming draft tokens [0, i).
    Accept the longest prefix where argmax(target_logits[i]) == draft_tokens[i],
    then append the target's token at the first mismatch (or the bonus token
    from row k if all accepted). Returns 1..k+1 tokens.
    """
    raise NotImplementedError("M6: verify_greedy")


def rejection_sample(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Speculative sampling (Leviathan et al. 2023 / Chen et al. 2023).

    draft_tokens: (k,); draft_probs: (k, V); target_probs: (k + 1, V)
    For each i: accept with prob min(1, p(x)/q(x)); on reject sample from
    norm(max(0, p - q)) and stop. All accepted -> sample bonus from p[k].
    The output distribution must equal sampling from the target alone
    (tests check this statistically).
    """
    raise NotImplementedError("M6: rejection_sample")
