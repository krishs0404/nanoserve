"""Step 3 of M4: continuous batching scheduler with chunked prefill. YOURS."""

from __future__ import annotations

from dataclasses import dataclass, field

from nanoserve.engine.paged import BlockAllocator
from nanoserve.engine.request import Sequence


@dataclass
class SchedulerConfig:
    max_num_seqs: int = 64  # max sequences in a batch
    max_num_batched_tokens: int = 2048  # token budget per step (prefill chunks + decodes)
    block_size: int = 16
    num_blocks: int = 1024
    enable_chunked_prefill: bool = True


@dataclass
class ScheduledChunk:
    seq: Sequence
    start: int  # first token position computed this step
    num_tokens: int  # 1 for decode, <= chunk for prefill


@dataclass
class SchedulerOutput:
    chunks: list[ScheduledChunk] = field(default_factory=list)
    preempted: list[Sequence] = field(default_factory=list)

    @property
    def num_batched_tokens(self) -> int:
        return sum(c.num_tokens for c in self.chunks)

    @property
    def is_empty(self) -> bool:
        return not self.chunks


class Scheduler:
    """Decides, every step, which tokens of which sequences run.

    Policy to implement (vLLM-v1-like; document deviations in your writeup):
        1. Running decodes first: each needs 1 token of budget and maybe a new block.
        2. Then continue partially-prefilled sequences, then admit WAITING ones
           FCFS, each taking min(remaining prompt, remaining budget) tokens
           (chunked prefill) as long as blocks and max_num_seqs allow.
        3. If a running sequence can't get a block: preempt the most recently
           admitted running sequence (free its blocks, back to WAITING front,
           num_computed_tokens = 0, recompute later).
        4. Never exceed max_num_batched_tokens or max_num_seqs.

    The scheduler does no tensor math; it only moves Sequences between queues and
    allocates blocks. ``update`` gets the sampled tokens after the model runs.
    """

    def __init__(self, config: SchedulerConfig, allocator: BlockAllocator | None = None) -> None:
        raise NotImplementedError("M4: Scheduler.__init__")

    def add(self, seq: Sequence) -> None:
        raise NotImplementedError("M4: Scheduler.add")

    def schedule(self) -> SchedulerOutput:
        raise NotImplementedError("M4: Scheduler.schedule")

    def update(self, output: SchedulerOutput, sampled: dict[int, int]) -> list[Sequence]:
        """Advance num_computed_tokens, append sampled tokens (seq_id -> token) for
        sequences that finished prefill or decoded, mark finished (EOS / length),
        free their blocks. Returns sequences finished this step."""
        raise NotImplementedError("M4: Scheduler.update")

    def has_unfinished(self) -> bool:
        raise NotImplementedError

    def abort(self, seq_id: int) -> None:
        raise NotImplementedError
