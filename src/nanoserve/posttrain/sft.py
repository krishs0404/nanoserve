"""Supervised fine-tuning. YOURS (Milestone 8).

Data (see ``scripts/sft.py``):
    - your 125M: ``HuggingFaceTB/smol-smoltalk`` (chat data built for 100M-400M models),
      plus the synthetic arithmetic set from ``rewards.make_arithmetic_dataset`` so GRPO
      (M9) starts from a model that already answers in the right format.
    - Qwen2.5-0.5B: ``openai/gsm8k`` train, assistant turn = worked solution ending in
      "#### <answer>" (teaches the format the GSM8K reward parses).

Typical settings: lr 2e-5 (Qwen) / 1e-4 (125M), cosine, 2-3 epochs, effective batch ~64 sequences.
Watch the loss on held-out conversations, and sample a few answers every eval: SFT loss
alone won't tell you the model learned to stop at <|im_end|>.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class SFTConfig:
    lr: float = 2e-5
    min_lr_ratio: float = 0.1
    warmup_steps: int = 20
    epochs: int = 2
    batch_size: int = 8  # sequences per micro-batch
    grad_accum_steps: int = 8
    max_len: int = 1024
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    dtype: str = "bfloat16"
    seed: int = 0
    out_dir: str = "checkpoints/sft"
    log_interval: int = 10


def sft_loss(model: nn.Module, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over supervised (label != -100) tokens of the whole batch.

    input_ids, labels: (B, T) from ``chat.collate``. Use YOUR ``train.loss.cross_entropy``.
    Note the normalization choice: mean over all supervised tokens in the batch (long
    answers weigh more) vs mean per sequence then over sequences. Pick token-mean here;
    know the trade-off (it comes back in GRPO's loss aggregation).
    With grad accumulation, normalize by the supervised-token count of the WHOLE step, not
    per micro-batch, or short micro-batches get over-weighted (the bug HF fixed in 2024).
    """
    raise NotImplementedError("M8: sft_loss")


def train_sft(
    model: nn.Module,
    train_examples: Sequence[tuple[list[int], list[int]]],
    config: SFTConfig,
    pad_id: int,
    val_examples: Sequence[tuple[list[int], list[int]]] | None = None,
) -> list[dict]:
    """Fine-tune in place. Returns the log: one dict per optimizer step
    ({"step", "loss", "lr", "grad_norm"}, plus "val_loss" when evaluated).

    Reuse M2: YOUR AdamW, ``cosine_lr``, ``clip_grad_norm_``, ``autocast_ctx``.
    Shuffle each epoch with ``torch.Generator().manual_seed(config.seed + epoch)``;
    stretch: length-grouped batching or packing to cut padding waste.
    """
    raise NotImplementedError("M8: train_sft")
