"""Draft-model proposer + speculative generation loop. YOURS (M6)."""

from __future__ import annotations

import torch


class DraftModelProposer:
    """Run a small model (e.g. Qwen2.5-0.5B drafting for Qwen2.5-1.5B/3B, same
    tokenizer) autoregressively for k steps with its own KV cache.
    Remember to roll the draft cache back to the accepted length."""

    def __init__(self, draft_model, k: int = 4) -> None:
        raise NotImplementedError("M6: DraftModelProposer.__init__")

    def propose(self, token_ids: list[int]) -> tuple[list[int], torch.Tensor | None]:
        """Returns (draft tokens, their draft probs (k, V) or None for greedy)."""
        raise NotImplementedError("M6: DraftModelProposer.propose")


@torch.inference_mode()
def speculative_generate(
    target_model,
    proposer,
    input_ids: list[int],
    max_new_tokens: int,
    temperature: float = 0.0,
) -> tuple[list[int], dict]:
    """Single-sequence speculative decoding loop.

    Returns (output token ids, stats dict with at least
    {"num_target_forwards", "num_proposed", "num_accepted"}).
    With temperature 0 the output must equal plain greedy decoding of the target.
    Proposers: ``NgramProposer.propose`` returns list[int]; ``DraftModelProposer.propose``
    returns (list[int], probs | None). Handle both (or wrap n-gram as (tokens, None)).
    Count the prefill as one target forward (it yields the first new token);
    each later target forward scores the k drafts + 1 and yields 1..k+1 tokens.
    """
    raise NotImplementedError("M6: speculative_generate")
