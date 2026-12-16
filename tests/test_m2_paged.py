"""Milestone 2.2: block allocator, slot mapping, paged KV pool, reference paged attention."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.m2


def test_allocator_basics():
    from nanoserve.engine.paged import BlockAllocator, OutOfBlocks

    a = BlockAllocator(num_blocks=4, block_size=16)
    assert a.num_free == 4
    got = {a.allocate() for _ in range(4)}
    assert got == {0, 1, 2, 3} and a.num_free == 0
    with pytest.raises(OutOfBlocks):
        a.allocate()
    a.free(2)
    assert a.num_free == 1 and a.allocate() == 2
    assert a.blocks_needed(0) == 0
    assert a.blocks_needed(1) == 1
    assert a.blocks_needed(16) == 1
    assert a.blocks_needed(17) == 2


def test_allocator_double_free_raises():
    from nanoserve.engine.paged import BlockAllocator

    a = BlockAllocator(num_blocks=2, block_size=4)
    b = a.allocate()
    a.free(b)
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        a.free(b)


def test_slot_mapping():
    from nanoserve.engine.paged import compute_slot_mapping

    # logical blocks -> physical [7, 2, 5], block_size 4
    assert compute_slot_mapping([7, 2, 5], 0, 6, 4) == [28, 29, 30, 31, 8, 9]
    assert compute_slot_mapping([7, 2, 5], 6, 3, 4) == [10, 11, 20]


def test_paged_write_gather_roundtrip():
    from nanoserve.engine.paged import PagedKVCache, compute_slot_mapping

    L, NB, BS, Hkv, Dh = 2, 32, 8, 2, 16
    cache = PagedKVCache(L, NB, BS, Hkv, Dh, dtype=torch.float32)
    g = torch.Generator().manual_seed(0)
    tables = {0: [5, 17, 3], 1: [9, 0], 2: [30]}
    lens = {0: 20, 1: 9, 2: 8}
    ref = {}
    for sid, table in tables.items():
        n = lens[sid]
        k, v = torch.randn(n, Hkv, Dh, generator=g), torch.randn(n, Hkv, Dh, generator=g)
        slots = torch.tensor(compute_slot_mapping(table, 0, n, BS))
        cache.write(1, k, v, slots)
        ref[sid] = (k, v)
    for sid, table in tables.items():
        k, v = cache.gather(1, table, lens[sid])
        torch.testing.assert_close(k, ref[sid][0])
        torch.testing.assert_close(v, ref[sid][1])


def scatter_to_pages(k: torch.Tensor, num_blocks: int, block_size: int, seed: int = 0):
    """k: (B, S, Hkv, Dh) contiguous -> (pool (num_blocks, bs, Hkv, Dh), block_tables (B, max_blocks))."""
    B, S, Hkv, Dh = k.shape
    nb = math.ceil(S / block_size)
    perm = torch.randperm(num_blocks, generator=torch.Generator().manual_seed(seed))[: B * nb]
    tables = perm.view(B, nb).to(torch.int32)
    pool = torch.zeros(num_blocks, block_size, Hkv, Dh, dtype=k.dtype, device=k.device)
    pad = nb * block_size - S
    kp = F.pad(k, (0, 0, 0, 0, 0, pad)).view(B, nb, block_size, Hkv, Dh)
    pool[tables.long().to(k.device)] = kp
    return pool, tables.to(k.device)


def make_decode_case(
    B=3, H=8, Hkv=2, Dh=32, seq_lens=(5, 17, 33), block_size=8, dtype=torch.float32, device="cpu"
):
    """Returns (q, k_pool, v_pool, block_tables, seq_lens, expected) with expected from SDPA."""
    S = max(seq_lens)
    q = torch.randn(B, H, Dh, dtype=dtype, device=device)
    k = torch.randn(B, S, Hkv, Dh, dtype=dtype, device=device)
    v = torch.randn(B, S, Hkv, Dh, dtype=dtype, device=device)
    num_blocks = B * math.ceil(S / block_size) + 4
    k_pool, tables = scatter_to_pages(k, num_blocks, block_size, seed=1)
    v_pool, _ = scatter_to_pages(v, num_blocks, block_size, seed=1)
    lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    expected = torch.empty_like(q)
    for b, n in enumerate(seq_lens):
        qb = q[b].unsqueeze(1)  # (H, 1, Dh)
        kb = k[b, :n].transpose(0, 1).repeat_interleave(H // Hkv, 0)  # (H, n, Dh)
        vb = v[b, :n].transpose(0, 1).repeat_interleave(H // Hkv, 0)
        expected[b] = (
            F.scaled_dot_product_attention(qb.float(), kb.float(), vb.float()).squeeze(1).to(dtype)
        )
    return q, k_pool, v_pool, tables, lens, expected


def test_paged_attention_ref_matches_sdpa():
    from nanoserve.engine.paged import paged_attention_ref

    q, kp, vp, tables, lens, expected = make_decode_case()
    out = paged_attention_ref(q, kp, vp, tables, lens, sm_scale=1 / math.sqrt(q.shape[-1]))
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
