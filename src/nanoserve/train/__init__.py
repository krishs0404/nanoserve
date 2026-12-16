"""Milestones 2 and 3: pre-train your own model with your own training stack.

    configs.py    model presets (tiny for tests, 30M for TinyStories, 125M for FineWeb-Edu) [provided]
    tokenizer.py  GPT-2 BPE + chat special tokens in the padded vocab slots               [provided]
    data.py       M2: tokenize -> uint16 shards, random-window batches, sharded resumable loader
    loss.py       M2: numerically stable cross-entropy with ignore_index
    optim.py      M2: AdamW, warmup + cosine LR, grad-norm clipping, weight-decay param groups
    pretrain.py   M2: train_step (grad accumulation, bf16 autocast), eval, checkpoints, HF export, MFU, train()
    ddp.py        M3: your own DDP (naive -> bucketed + overlapped with backward), ZeRO-1 optimizer sharding

The model is the M1 ``Transformer``: the same class you serve in M4 and post-train in M8/M9.
"""
