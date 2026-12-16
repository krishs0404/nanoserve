"""N-gram / prompt-lookup proposer. YOURS (M6)."""

from __future__ import annotations


class NgramProposer:
    """Propose up to ``k`` tokens by matching the last n tokens earlier in the context.

    Try n = max_n down to min_n: find the most recent earlier occurrence of the
    last n tokens, propose the (up to k) tokens that followed it. No match -> [].
    Great on summarisation / code edits where output copies the prompt.
    """

    def __init__(self, k: int = 4, max_n: int = 3, min_n: int = 1) -> None:
        raise NotImplementedError("M6: NgramProposer.__init__")

    def propose(self, token_ids: list[int]) -> list[int]:
        raise NotImplementedError("M6: NgramProposer.propose")
