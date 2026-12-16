"""Milestone 4b: int8 and FP8 weight quantization."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from helpers import build_ours
from nanoserve.reference.compare import compare_logits

pytestmark = pytest.mark.m4


@pytest.mark.parametrize("group_size", [None, 32])
def test_int8_roundtrip_error_bound(group_size):
    from nanoserve.quant.int8 import dequantize_int8, quantize_int8

    w = torch.randn(64, 128) * torch.logspace(-2, 1, 64).unsqueeze(1)  # very different row scales
    q, s = quantize_int8(w, group_size=group_size)
    assert q.dtype == torch.int8 and q.shape == w.shape
    assert q.abs().max() <= 127
    w2 = dequantize_int8(q, s, group_size=group_size)
    # error per element at most half a quantization step
    step = s if group_size is None else s.repeat_interleave(group_size, dim=1)
    assert ((w - w2).abs() <= step / 2 + 1e-6).all()


def test_int8_linear_close():
    from nanoserve.quant.int8 import Int8Linear

    lin = nn.Linear(256, 128, bias=False)
    ql = Int8Linear.from_linear(lin)
    x = torch.randn(4, 256)
    rel = (ql(x) - lin(x)).norm() / lin(x).norm()
    assert rel < 0.01
    assert not any(
        p.dtype == torch.float32 and p.numel() == lin.weight.numel() for p in ql.parameters()
    )


def test_int8_model_close(tiny_llama):
    from nanoserve.quant.int8 import Int8Linear, quantize_model_int8

    hf, cfg = tiny_llama
    ref = build_ours(hf, cfg)
    q = quantize_model_int8(build_ours(hf, cfg))
    assert any(isinstance(m, Int8Linear) for m in q.modules())
    ids = torch.randint(0, cfg.vocab_size, (2, 24))
    with torch.no_grad():
        r = compare_logits(q(ids), ref(ids))
    assert r.top1_agreement > 0.9, r


@pytest.mark.parametrize("per_channel", [True, False])
def test_fp8_roundtrip(per_channel):
    from nanoserve.quant.fp8 import FP8_MAX, dequantize_fp8, quantize_fp8

    w = torch.randn(64, 128)
    q, s = quantize_fp8(w, per_channel=per_channel)
    assert q.dtype == torch.float8_e4m3fn
    assert q.float().abs().max() <= FP8_MAX
    rel = (dequantize_fp8(q, s) - w).norm() / w.norm()
    assert rel < 0.05  # e4m3 has 3 mantissa bits: ~2-3% rms error


def test_fp8_linear_close():
    from nanoserve.quant.fp8 import Fp8Linear

    lin = nn.Linear(256, 128, bias=True)
    ql = Fp8Linear.from_linear(lin)
    x = torch.randn(4, 256)
    rel = (ql(x) - lin(x)).norm() / lin(x).norm()
    assert rel < 0.05


@pytest.mark.gpu
def test_fp8_linear_gpu_bf16(cuda):
    from nanoserve.quant.fp8 import Fp8Linear

    lin = nn.Linear(4096, 4096, bias=False).to(cuda, torch.bfloat16)
    ql = Fp8Linear.from_linear(lin)
    x = torch.randn(16, 4096, device=cuda, dtype=torch.bfloat16)
    rel = (ql(x).float() - lin(x).float()).norm() / lin(x).float().norm()
    assert rel < 0.06
