"""Shared glue for the post-training scripts (provided)."""

from __future__ import annotations

import torch

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def load_model_and_tokenizer(model: str, tokenizer: str | None, device: str, dtype: str = "fp32"):
    """YOUR M1 loader on a HF id or a dir from ``export_hf``; tokenizer with ChatML tokens.

    Your own 125M uses GPT-2 + chat tokens (``--tokenizer gpt2``); Qwen2.5 brings its own.
    """
    from nanoserve.model.weights import load_pretrained
    from nanoserve.train.tokenizer import load_tokenizer

    tok = load_tokenizer(tokenizer or model)
    net = load_pretrained(model, device=device, dtype=DTYPES[dtype])
    if len(tok) > net.config.vocab_size:
        raise ValueError(f"tokenizer has {len(tok)} ids but the model only {net.config.vocab_size}")
    return net, tok


def make_engine(model, max_num_seqs: int = 256, num_blocks: int = 4096, block_size: int = 16):
    """YOUR M4 engine on the given module (shares its weights: no sync needed after updates)."""
    from nanoserve.engine.engine import EngineConfig, LLMEngine
    from nanoserve.engine.scheduler import SchedulerConfig

    sched = SchedulerConfig(max_num_seqs=max_num_seqs, num_blocks=num_blocks, block_size=block_size)
    return LLMEngine(model, EngineConfig(scheduler=sched))


def stop_ids(tok) -> list[int]:
    ids = [tok.convert_tokens_to_ids("<|im_end|>")]
    if tok.eos_token_id is not None:
        ids.append(tok.eos_token_id)
    return ids
