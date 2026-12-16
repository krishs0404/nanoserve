"""Shared test helpers."""

from __future__ import annotations

import torch


def build_ours(hf_model, config, dtype=torch.float32, device="cpu"):
    """Build a nanoserve Transformer with the HF model's weights."""
    from nanoserve.model.transformer import Transformer
    from nanoserve.model.weights import load_hf_state_dict

    model = Transformer(config)
    load_hf_state_dict(model, dict(hf_model.state_dict()))
    return model.to(device=device, dtype=dtype).eval()


def random_prompts(n: int, vocab: int, lo: int = 3, hi: int = 40, seed: int = 0) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(lo, hi, (n,), generator=g).tolist()
    return [torch.randint(0, vocab, (t,), generator=g).tolist() for t in lens]


@torch.inference_mode()
def hf_greedy(hf_model, prompt: list[int], max_new_tokens: int) -> list[int]:
    """Plain argmax loop on the HF model (no generate() config surprises)."""
    ids = torch.tensor([prompt])
    out = []
    for _ in range(max_new_tokens):
        nxt = hf_model(ids).logits[0, -1].argmax().item()
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
    return out


def tiny_model(seed: int = 0, small_init: bool = False, **overrides):
    """A fresh (random-init) nanoserve Transformer with the "tiny" training preset (fp32, CPU).

    ``small_init``: re-draw every matrix from N(0, 0.02) so the initial policy is close to
    uniform no matter how your Transformer initializes itself (RL tests need sampling noise).
    """
    from nanoserve.model.transformer import Transformer
    from nanoserve.train.configs import model_config

    torch.manual_seed(seed)
    model = Transformer(model_config("tiny", **overrides))
    if small_init:
        with torch.no_grad():
            for p in model.parameters():
                if p.ndim >= 2:
                    p.normal_(0, 0.02)
    return model


def params_close(a, b, atol=1e-6, rtol=1e-5) -> None:
    sa, sb = dict(a.named_parameters()), dict(b.named_parameters())
    assert sa.keys() == sb.keys()
    for k in sa:
        torch.testing.assert_close(
            sa[k], sb[k], atol=atol, rtol=rtol, msg=lambda m, k=k: f"{k}: {m}"
        )
