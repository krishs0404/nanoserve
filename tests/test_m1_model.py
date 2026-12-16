"""Milestone 1: the model matches Hugging Face.

Oracle: tiny random HF Llama-3-style and Qwen2 models (CPU, fp32), plus an
opt-in real-checkpoint test. Debug order if logits mismatch: RMSNorm -> RoPE
-> one layer (compare ``HFReference.hidden_states``) -> full model.
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

from helpers import build_ours, hf_greedy, random_prompts
from nanoserve.reference.compare import compare_logits

pytestmark = pytest.mark.m1


def test_rmsnorm_matches_hf():
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    from nanoserve.model.layers import RMSNorm

    ref = LlamaRMSNorm(64, eps=1e-5)
    ours = RMSNorm(64, eps=1e-5)
    with torch.no_grad():
        ref.weight.normal_()
        ours.weight.copy_(ref.weight)
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(3, 7, 64, dtype=dtype)
        torch.testing.assert_close(ours.to(dtype)(x), ref.to(dtype)(x))


@pytest.mark.parametrize("arch", ["llama", "qwen2"])
def test_rope_matches_hf(arch):
    """Your RoPE (incl. llama3 frequency scaling) vs HF's rotary embedding."""
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb

    from nanoserve.model.layers import apply_rope, precompute_rope
    from nanoserve.reference.tiny import tiny_hf_config

    hf_cfg = tiny_hf_config(arch)
    from nanoserve.config import ModelConfig

    cfg = ModelConfig.from_hf_dict(hf_cfg.to_dict())
    B, T, H, Hkv, Dh = 2, 300, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
    q, k = torch.randn(B, H, T, Dh), torch.randn(B, Hkv, T, Dh)
    positions = torch.stack([torch.arange(T), torch.arange(T) + 100])  # non-zero offsets

    rot = LlamaRotaryEmbedding(config=hf_cfg)
    cos_hf, sin_hf = rot(q, positions)
    q_ref, k_ref = apply_rotary_pos_emb(q, k, cos_hf, sin_hf)

    cos, sin = precompute_rope(Dh, 512, cfg.rope_theta, cfg.rope_scaling)
    q_ours, k_ours = apply_rope(q, k, cos, sin, positions)
    torch.testing.assert_close(q_ours, q_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_ours, k_ref, atol=1e-5, rtol=1e-5)


def test_logits_match_hf(tiny_hf):
    hf, cfg = tiny_hf
    ours = build_ours(hf, cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 33))
    with torch.no_grad():
        ref = hf(ids).logits
        out = ours(ids)
    assert out.shape == ref.shape
    report = compare_logits(out, ref)
    assert report.max_abs_err < 1e-4, report
    assert report.top1_agreement == 1.0, report


def test_explicit_positions(tiny_llama):
    """Explicit positions=arange(T) equals the default, and positions really reach RoPE."""
    hf, cfg = tiny_llama
    ours = build_ours(hf, cfg)
    ids = torch.randint(0, cfg.vocab_size, (1, 20))
    with torch.no_grad():
        full = ours(ids)
        pos = torch.arange(20).unsqueeze(0)
        again = ours(ids, positions=pos)
        stretched = ours(ids, positions=pos * 2)  # non-uniform change must matter
    torch.testing.assert_close(full, again)
    assert not torch.allclose(stretched, full)


def test_batch_rows_independent(tiny_llama):
    hf, cfg = tiny_llama
    ours = build_ours(hf, cfg)
    ids = torch.randint(0, cfg.vocab_size, (3, 16))
    with torch.no_grad():
        batched = ours(ids)
        single = torch.cat([ours(ids[i : i + 1]) for i in range(3)])
    torch.testing.assert_close(batched, single, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("arch", ["llama", "qwen2"])
def test_load_from_checkpoint_dir(arch, tmp_path):
    """save_pretrained -> your safetensors loader (tied lm_head is NOT in the file)."""
    from nanoserve.model.weights import load_pretrained
    from nanoserve.reference.tiny import make_tiny_hf_model

    hf, _ = make_tiny_hf_model(arch)
    hf.save_pretrained(tmp_path, safe_serialization=True)
    ours = load_pretrained(str(tmp_path), device="cpu", dtype=torch.float32).eval()
    ids = torch.randint(0, 512, (1, 12))
    with torch.no_grad():
        torch.testing.assert_close(ours(ids), hf(ids).logits, atol=1e-4, rtol=1e-4)


def test_generate_naive_matches_hf(tiny_hf):
    from nanoserve.model.generate import generate_naive

    hf, cfg = tiny_hf
    ours = build_ours(hf, cfg)
    for prompt in random_prompts(3, cfg.vocab_size, seed=1):
        out = generate_naive(ours, torch.tensor([prompt]), max_new_tokens=12)
        assert out.shape == (1, len(prompt) + 12)
        assert out[0, len(prompt) :].tolist() == hf_greedy(hf, prompt, 12)


def test_bf16_close_to_fp32(tiny_llama):
    hf, cfg = tiny_llama
    ours32 = build_ours(hf, cfg)
    ours16 = build_ours(hf, cfg, dtype=torch.bfloat16)
    ids = torch.randint(0, cfg.vocab_size, (1, 24))
    with torch.no_grad():
        r = compare_logits(ours16(ids).float(), ours32(ids))
    assert r.top1_agreement > 0.9, r


def test_model_is_trainable(tiny_llama):
    """Sanity for the optional training loop: overfit one batch."""
    from nanoserve.model.transformer import Transformer

    _, cfg = tiny_llama
    torch.manual_seed(0)
    model = Transformer(cfg).train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    ids = torch.randint(0, cfg.vocab_size, (4, 32))
    losses = []
    for _ in range(40):
        logits = model(ids[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


# ----------------------------------------------------------------------- sampling


def test_sample_greedy_and_topk1():
    from nanoserve.model.sampling import sample

    logits = torch.randn(8, 100)
    am = logits.argmax(-1)
    assert torch.equal(sample(logits, temperature=0.0), am)
    assert torch.equal(sample(logits, temperature=1.0, top_k=1), am)
    assert torch.equal(sample(logits, temperature=1.0, top_p=1e-6), am)


def test_sample_matches_softmax_distribution():
    from nanoserve.model.sampling import sample

    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]]).repeat(20000, 1)
    g = torch.Generator().manual_seed(0)
    toks = sample(logits, temperature=0.7, generator=g)
    freq = torch.bincount(toks, minlength=4).float() / len(toks)
    torch.testing.assert_close(freq, torch.softmax(logits[0] / 0.7, -1), atol=0.015, rtol=0)


def test_sample_top_k_top_p_support():
    from nanoserve.model.sampling import sample

    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0, -1.0]]).repeat(5000, 1)
    g = torch.Generator().manual_seed(0)
    assert sample(logits, 1.0, top_k=2, generator=g).max() <= 1
    p = torch.softmax(logits[0], -1)  # [0.64, 0.23, 0.09, ...]
    assert p[0] < 0.8 < p[0] + p[1]
    assert sample(logits, 1.0, top_p=0.8, generator=g).max() <= 1


def test_sample_per_row_temperature():
    from nanoserve.model.sampling import sample

    logits = torch.randn(4, 50)
    temps = torch.tensor([0.0, 0.0, 1.0, 1.0])
    out = sample(logits, temperature=temps, generator=torch.Generator().manual_seed(0))
    assert torch.equal(out[:2], logits[:2].argmax(-1))


# ----------------------------------------------------------------- real weights


@pytest.mark.real_weights
@pytest.mark.slow
def test_real_checkpoint_matches_hf():
    """NANOSERVE_REAL_WEIGHTS=1 [NANOSERVE_MODEL=meta-llama/Llama-3.2-1B] pytest -k real"""
    from nanoserve.model.weights import load_pretrained
    from nanoserve.reference.hf import DEFAULT_MODEL, HFReference

    name = os.environ.get("NANOSERVE_MODEL", DEFAULT_MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ref = HFReference(name, device=device, dtype=torch.float32)
    ours = load_pretrained(name, device=device, dtype=torch.float32).eval()
    prompts = ["The capital of France is", "def fibonacci(n):\n    "]
    for ids in ref.encode(prompts):
        x = torch.tensor([ids], device=device)
        with torch.no_grad():
            r = compare_logits(ours(x), ref.logits(x))
        assert r.max_abs_err < 5e-3 and r.top1_agreement == 1.0, r
        from nanoserve.model.generate import generate_naive

        out = generate_naive(ours, x, max_new_tokens=16)[0, len(ids) :].tolist()
        assert out == ref.greedy(ids, 16)
