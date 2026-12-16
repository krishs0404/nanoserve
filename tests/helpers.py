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
