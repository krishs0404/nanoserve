"""Milestone 2.4: the engine. Continuous batching must not change greedy outputs."""

from __future__ import annotations

import pytest
import torch

from helpers import build_ours, hf_greedy, random_prompts
from nanoserve.engine.request import SamplingParams

pytestmark = pytest.mark.m2


def make_engine(model, **sched_kwargs):
    from nanoserve.engine.engine import EngineConfig, LLMEngine
    from nanoserve.engine.scheduler import SchedulerConfig

    return LLMEngine(model, EngineConfig(scheduler=SchedulerConfig(**sched_kwargs)))


@pytest.mark.parametrize(
    "sched_kwargs",
    [
        dict(),  # roomy
        dict(max_num_batched_tokens=16, block_size=4),  # forces chunked prefill + mixed batches
        dict(num_blocks=24, block_size=4, max_num_batched_tokens=32),  # forces preemption
    ],
    ids=["default", "chunked", "preempt"],
)
def test_engine_greedy_matches_hf(tiny_llama, sched_kwargs):
    hf, cfg = tiny_llama
    model = build_ours(hf, cfg)
    engine = make_engine(model, **sched_kwargs)
    prompts = random_prompts(6, cfg.vocab_size, lo=3, hi=30, seed=3)
    params = SamplingParams(max_new_tokens=10, ignore_eos=True)
    outs = engine.generate(prompts, params)
    for p, o in zip(prompts, outs, strict=True):
        assert o == hf_greedy(hf, p, 10)


def test_engine_step_api_streams(tiny_llama):
    hf, cfg = tiny_llama
    engine = make_engine(build_ours(hf, cfg))
    rid = engine.add_request([1, 2, 3, 4], SamplingParams(max_new_tokens=5, ignore_eos=True))
    seen, finished = 0, False
    for _ in range(50):
        for out in engine.step():
            assert out.seq_id == rid
            assert len(out.token_ids) >= seen
            seen = len(out.token_ids)
            finished |= out.finished
        if finished:
            break
    assert finished and seen == 5


def test_engine_mixed_sampling_params(tiny_llama):
    hf, cfg = tiny_llama
    engine = make_engine(build_ours(hf, cfg))
    prompts = random_prompts(4, cfg.vocab_size, seed=4)
    params = [
        SamplingParams(max_new_tokens=6, temperature=0.0, ignore_eos=True),
        SamplingParams(max_new_tokens=3, temperature=1.0, top_p=0.9, ignore_eos=True),
        SamplingParams(max_new_tokens=8, temperature=0.0, ignore_eos=True),
        SamplingParams(max_new_tokens=1, temperature=0.8, top_k=5, ignore_eos=True),
    ]
    torch.manual_seed(0)
    outs = engine.generate(prompts, params)
    assert [len(o) for o in outs] == [6, 3, 8, 1]
    assert outs[0] == hf_greedy(hf, prompts[0], 6)
    assert outs[2] == hf_greedy(hf, prompts[2], 8)
