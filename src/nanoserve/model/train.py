"""OPTIONAL (Milestone 1 stretch): train a tiny (~50M param) model from scratch.

Not needed for the serving work, but it's a great way to own the forward/backward
and get a checkpoint whose every weight you made. Suggested setup:
    - config: D=512, 8 layers, 8 heads, 4 KV heads, I=1536, vocab = GPT-2 or Llama tokenizer
    - data: TinyStories (HF ``roneneldan/TinyStories``), pre-tokenized into a uint16 memmap
    - AdamW, lr 3e-4 with warmup + cosine, bf16 autocast, ~1-2 h on one GPU
    - save in HF safetensors layout so your own loader + engine can serve it
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    data_path: str = "data/tinystories_train.bin"
    batch_size: int = 32
    seq_len: int = 512
    lr: float = 3e-4
    warmup_steps: int = 200
    max_steps: int = 5000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    out_dir: str = "checkpoints/tiny"


def train(model_config, train_config: TrainConfig) -> None:
    raise NotImplementedError("M1 (optional): train")
