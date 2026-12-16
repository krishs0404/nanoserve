"""Request / sequence bookkeeping types (plain data, provided).

Add fields freely as your scheduler needs them.
"""

from __future__ import annotations

import enum
import itertools
import time
from dataclasses import dataclass, field

_ids = itertools.count()


@dataclass
class SamplingParams:
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float | None = None
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False  # benchmarks generate a fixed number of tokens


class SequenceStatus(enum.Enum):
    WAITING = "waiting"  # queued, no KV allocated (or preempted and freed)
    RUNNING = "running"  # has KV blocks; prefilling (maybe chunked) or decoding
    FINISHED = "finished"


class FinishReason(enum.Enum):
    STOP = "stop"  # hit EOS / stop token
    LENGTH = "length"  # hit max_new_tokens
    ABORTED = "aborted"


@dataclass
class Sequence:
    prompt_token_ids: list[int]
    params: SamplingParams = field(default_factory=SamplingParams)
    seq_id: int = field(default_factory=lambda: next(_ids))
    output_token_ids: list[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    finish_reason: FinishReason | None = None
    # number of tokens whose K/V are already in the cache (prefill progress for chunking)
    num_computed_tokens: int = 0
    # physical KV block ids, in logical order (paged KV)
    block_table: list[int] = field(default_factory=list)
    # timing, for TTFT / TPOT metrics
    arrival_time: float = field(default_factory=time.perf_counter)
    first_token_time: float | None = None
    finish_time: float | None = None

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def is_prefill(self) -> bool:
        """True until only the newest sampled token lacks K/V. After a preemption
        (num_computed_tokens reset to 0) prompt + outputs are recomputed as prefill."""
        return not self.output_token_ids or self.num_computed_tokens < self.num_tokens - 1

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED
