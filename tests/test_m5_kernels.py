"""Milestone 5: Triton kernels vs torch oracles. All GPU-only.

Run on the GPU box:  uv run pytest -m m5 -v
Then benchmark:      uv run python scripts/bench_kernels.py
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

pytestmark = [pytest.mark.m5, pytest.mark.gpu]

DTYPES = [torch.float16, torch.bfloat16]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(1, 2048), (7, 4096), (3, 37, 896), (128, 8192)])
def test_rmsnorm(shape, dtype, cuda):
    from nanoserve.kernels.rmsnorm import rmsnorm

    x = torch.randn(shape, dtype=dtype, device=cuda)
    w = torch.randn(shape[-1], dtype=dtype, device=cuda)
    ref = F.rms_norm(x.float(), (shape[-1],), w.float(), eps=1e-6).to(dtype)
    torch.testing.assert_close(rmsnorm(x, w, 1e-6), ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_add_rmsnorm(dtype, cuda):
    from nanoserve.kernels.rmsnorm import fused_add_rmsnorm

    x = torch.randn(33, 2048, dtype=dtype, device=cuda)
    r = torch.randn_like(x)
    w = torch.randn(2048, dtype=dtype, device=cuda)
    out, new_res = fused_add_rmsnorm(x, r, w, 1e-6)
    s = x.float() + r.float()
    torch.testing.assert_close(new_res, s.to(dtype), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        out, F.rms_norm(s, (2048,), w.float(), 1e-6).to(dtype), atol=2e-2, rtol=2e-2
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize(
    "B,H,Hkv,T,Dh",
    [(1, 4, 4, 128, 64), (2, 8, 2, 333, 64), (1, 32, 8, 1024, 64), (2, 14, 2, 517, 128)],
)
def test_flash_attention(B, H, Hkv, T, Dh, causal, dtype, cuda):
    from nanoserve.kernels.flash_attention import flash_attention

    torch.manual_seed(0)
    q = torch.randn(B, H, T, Dh, dtype=dtype, device=cuda)
    k = torch.randn(B, Hkv, T, Dh, dtype=dtype, device=cuda)
    v = torch.randn(B, Hkv, T, Dh, dtype=dtype, device=cuda)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
    out = flash_attention(q, k, v, causal=causal)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "seq_lens,block_size,H,Hkv,Dh",
    [
        ((1, 16, 17), 16, 8, 2, 64),
        ((100, 3, 2049, 511), 16, 32, 8, 64),
        ((4096, 8000), 32, 14, 2, 64),
        ((77,), 16, 16, 16, 128),
    ],
)
def test_paged_decode_attention(seq_lens, block_size, H, Hkv, Dh, dtype, cuda):
    from nanoserve.kernels.decode_attention import paged_decode_attention
    from test_m4_paged import make_decode_case

    torch.manual_seed(0)
    q, kp, vp, tables, lens, expected = make_decode_case(
        B=len(seq_lens),
        H=H,
        Hkv=Hkv,
        Dh=Dh,
        seq_lens=seq_lens,
        block_size=block_size,
        dtype=dtype,
        device=cuda,
    )
    out = paged_decode_attention(q, kp, vp, tables, lens, sm_scale=1 / math.sqrt(Dh))
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
