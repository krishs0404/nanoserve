"""Milestone 2.3: continuous batching scheduler with chunked prefill and preemption.

Contract used by these tests (and by your engine):
    out = sched.schedule()
    for each chunk that reaches the end of the sequence's known tokens
    (chunk.start + chunk.num_tokens == chunk.seq.num_tokens) the model samples
    one token: sampled[seq_id] = token
    finished = sched.update(out, sampled)
"""

from __future__ import annotations

import pytest

from nanoserve.engine.request import SamplingParams, Sequence, SequenceStatus

pytestmark = pytest.mark.m2


def make(cfg_kwargs=None):
    from nanoserve.engine.paged import BlockAllocator
    from nanoserve.engine.scheduler import Scheduler, SchedulerConfig

    cfg = SchedulerConfig(**(cfg_kwargs or {}))
    alloc = BlockAllocator(cfg.num_blocks, cfg.block_size)
    return Scheduler(cfg, alloc), cfg, alloc


def seq(prompt_len, max_new=8, eos=None):
    params = SamplingParams(max_new_tokens=max_new, stop_token_ids=[eos] if eos is not None else [])
    return Sequence(prompt_token_ids=list(range(1, prompt_len + 1)), params=params)


def run_step(sched, token=7):
    out = sched.schedule()
    sampled = {
        c.seq.seq_id: token for c in out.chunks if c.start + c.num_tokens == c.seq.num_tokens
    }
    finished = sched.update(out, sampled)
    return out, finished


def run_to_completion(sched, max_steps=10_000, token=7):
    outs, done = [], []
    for _ in range(max_steps):
        if not sched.has_unfinished():
            break
        out, fin = run_step(sched, token)
        outs.append(out)
        done += fin
    else:
        raise AssertionError("scheduler did not finish (livelock?)")
    return outs, done


def test_single_request_lifecycle():
    sched, cfg, alloc = make()
    s = seq(10, max_new=5)
    sched.add(s)
    out, _ = run_step(sched)
    assert [(c.start, c.num_tokens) for c in out.chunks] == [(0, 10)]
    assert s.output_token_ids == [7]
    outs, done = run_to_completion(sched)
    assert all(c.num_tokens == 1 for o in outs for c in o.chunks)  # pure decode
    assert done == [s] and s.status == SequenceStatus.FINISHED
    assert len(s.output_token_ids) == 5
    assert alloc.num_free == cfg.num_blocks


def test_token_and_seq_budgets_respected():
    sched, _cfg, _ = make(dict(max_num_batched_tokens=256, max_num_seqs=4))
    seqs = [seq(100, max_new=4) for _ in range(10)]
    for s in seqs:
        sched.add(s)
    outs, done = run_to_completion(sched)
    for o in outs:
        assert o.num_batched_tokens <= 256
        assert len(o.chunks) <= 4
    assert len(done) == 10
    assert all(len(s.output_token_ids) == 4 for s in seqs)


def test_chunked_prefill_splits_long_prompt():
    sched, _, _ = make(dict(max_num_batched_tokens=128))
    s = seq(300, max_new=2)
    sched.add(s)
    o1, _ = run_step(sched)
    o2, _ = run_step(sched)
    o3, _ = run_step(sched)
    assert [(c.start, c.num_tokens) for c in o1.chunks] == [(0, 128)]
    assert [(c.start, c.num_tokens) for c in o2.chunks] == [(128, 128)]
    assert [(c.start, c.num_tokens) for c in o3.chunks] == [(256, 44)]
    assert s.output_token_ids == [7]  # sampled only after the last chunk


def test_decodes_keep_running_while_new_prompt_prefills():
    """Continuous batching: a running decode is not stalled by a long new prompt."""
    sched, _, _ = make(dict(max_num_batched_tokens=64))
    a = seq(8, max_new=50)
    sched.add(a)
    run_step(sched)  # a prefilled
    b = seq(500, max_new=2)
    sched.add(b)
    for _ in range(5):
        out, _ = run_step(sched)
        ids = {c.seq.seq_id: c for c in out.chunks}
        assert a.seq_id in ids and ids[a.seq_id].num_tokens == 1
        assert b.seq_id in ids and ids[b.seq_id].num_tokens == 63
        assert out.num_batched_tokens <= 64


def test_new_requests_join_mid_flight():
    sched, _, _ = make()
    a = seq(4, max_new=20)
    sched.add(a)
    for _ in range(3):
        run_step(sched)
    b = seq(4, max_new=3)
    sched.add(b)
    out, _ = run_step(sched)
    assert {c.seq.seq_id for c in out.chunks} == {a.seq_id, b.seq_id}


def test_stop_token_finishes_early():
    sched, _, _ = make()
    s = seq(4, max_new=100, eos=7)
    sched.add(s)
    _, fin = run_step(sched, token=7)
    assert fin == [s] and s.output_token_ids == [7]
    assert not sched.has_unfinished()


def test_blocks_freed_after_finish():
    sched, cfg, alloc = make(dict(num_blocks=64, block_size=4))
    for _ in range(6):
        sched.add(seq(10, max_new=6))
    run_to_completion(sched)
    assert alloc.num_free == cfg.num_blocks


def test_preemption_under_memory_pressure():
    """Tiny KV pool: sequences must be preempted (recompute) yet all finish correctly."""
    sched, cfg, alloc = make(
        dict(num_blocks=12, block_size=4, max_num_batched_tokens=64, max_num_seqs=8)
    )
    seqs = [seq(8, max_new=12) for _ in range(6)]  # each needs 5 blocks at the end
    for s in seqs:
        sched.add(s)
    outs, done = run_to_completion(sched)
    assert any(o.preempted for o in outs), "expected at least one preemption"
    assert sorted(s.seq_id for s in done) == sorted(s.seq_id for s in seqs)
    assert all(len(s.output_token_ids) == 12 for s in seqs)
    assert alloc.num_free == cfg.num_blocks
