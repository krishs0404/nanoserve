"""Step 4 of M4: the engine loop. YOURS."""

from __future__ import annotations

from dataclasses import dataclass

from nanoserve.engine.request import SamplingParams, Sequence
from nanoserve.engine.scheduler import SchedulerConfig


@dataclass
class EngineConfig:
    scheduler: SchedulerConfig
    # On GPU, size the KV pool from free memory after loading weights and override
    # scheduler.num_blocks. On CPU (tests) scheduler.num_blocks is used as given.
    gpu_memory_utilization: float = 0.85
    use_cuda_graphs: bool = False  # stretch: capture decode steps for small batches
    attention_backend: str = "torch"  # "torch" (paged_attention_ref) | "triton" (M5)


@dataclass
class RequestOutput:
    """token_ids: ALL output tokens so far (cumulative, not a delta)."""

    seq_id: int
    token_ids: list[int]
    finished: bool
    text: str | None = None


class LLMEngine:
    """add_request() any time; step() runs one scheduler step + one model forward.

    One step:
        out = scheduler.schedule()
        build flat inputs: input_ids, positions, slot_mapping, block_tables,
            seq_lens, and which rows to sample from (last token of each chunk
            that completes a prefill, and every decode)
        logits = model(...)  -> sample -> scheduler.update(out, sampled)

    Hint: flatten all tokens of the step into one (1, num_tokens) "batch" (varlen)
    rather than padding to (B, T_max); attention then needs cu_seqlens / per-token
    seq ids. That is what makes mixing prefill chunks and decodes cheap.
    """

    def __init__(self, model, config: EngineConfig, tokenizer=None) -> None:
        raise NotImplementedError("M4: LLMEngine.__init__")

    def add_request(self, prompt_token_ids: list[int], params: SamplingParams | None = None) -> int:
        raise NotImplementedError("M4: LLMEngine.add_request")

    def step(self) -> list[RequestOutput]:
        raise NotImplementedError("M4: LLMEngine.step")

    def generate(
        self, prompts: list[list[int]], params: SamplingParams | list[SamplingParams] | None = None
    ) -> list[list[int]]:
        """Blocking helper: add all, step until done, return output token ids in input order."""
        raise NotImplementedError("M4: LLMEngine.generate")

    def _finished(self) -> list[Sequence]:
        raise NotImplementedError
