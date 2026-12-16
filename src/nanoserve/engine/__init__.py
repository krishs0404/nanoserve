"""Milestone 2: the serving engine.

Build in this order, each step keeping tests/test_m2_*.py green:
    1. kv_cache.KVCache          contiguous per-sequence cache, generate_cached == generate_naive
    2. paged.BlockAllocator      fixed-size KV blocks + free list (+ ref counts for prefix sharing)
       paged.PagedKVCache        one big [L, num_blocks, block_size, Hkv, Dh] pool, slot mapping
    3. scheduler.Scheduler       continuous batching: admit/finish requests every step,
                                 token budget, chunked prefill, preemption when out of blocks
    4. engine.LLMEngine          ties it together: add_request / step / generate
"""

from nanoserve.engine.request import FinishReason, SamplingParams, Sequence, SequenceStatus

__all__ = ["FinishReason", "SamplingParams", "Sequence", "SequenceStatus"]
