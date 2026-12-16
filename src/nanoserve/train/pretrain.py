"""The pre-training loop. YOURS (Milestone 2; DDP hooks in Milestone 3).

Recipe for the real run (``scripts/pretrain.py --preset 125m``), GPT-2-small-ish:
    seq_len 1024, ~0.5M tokens per optimizer step (e.g. micro-batch 16 x 1024 x 32 accumulation
    steps on 1 GPU, or 8 GPUs x 16 x 1024 x 4), AdamW(0.9, 0.95), wd 0.1, max_lr 6e-4 -> min_lr 6e-5,
    warmup 700 steps, ~5000 steps = 2.5B tokens, grad clip 1.0, bf16 autocast,
    ``torch.compile`` once everything is correct.

Rules of thumb you should be able to defend in an interview:
    - bf16 autocast: matmuls in bf16, params + optimizer state + reductions in fp32. No
      loss scaling needed (bf16 has fp32's exponent range); fp16 would need it.
    - Grad accumulation: divide each micro-batch loss by the number of micro-batches so
      the summed grads equal the big-batch mean.
    - MFU = achieved FLOP/s / peak FLOP/s, with ~6N FLOPs per token (2N forward, 4N backward)
      plus attention. 30-50% is good for a small model on one GPU.
"""

from __future__ import annotations

import time  # noqa: F401
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn


@dataclass
class TrainConfig:
    preset: str = "125m"  # nanoserve.train.configs.PRESETS
    data_dir: str = "data/fineweb_edu"  # train_*.bin / val_*.bin from scripts/prepare_data.py
    out_dir: str = "checkpoints/125m"
    seq_len: int = 1024
    micro_batch_size: int = 16  # per GPU
    grad_accum_steps: int = 32  # per GPU; tokens/step = world * micro * seq_len * accum
    max_steps: int = 5000
    warmup_steps: int = 700
    max_lr: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    dtype: str = "bfloat16"  # autocast dtype: "bfloat16" | "float32" (no autocast)
    eval_interval: int = 250
    eval_steps: int = 20  # val micro-batches per eval
    ckpt_interval: int = 1000
    log_interval: int = 10
    seed: int = 1337
    compile: bool = False
    device: str = "cuda"
    resume: bool = True  # pick up out_dir/ckpt_latest.pt if it exists
    extra: dict = field(default_factory=dict)


def autocast_ctx(device: str | torch.device, dtype: str):
    """Provided: ``torch.autocast`` for bf16 (CPU or CUDA), a no-op context for fp32."""
    import contextlib

    if dtype == "float32":
        return contextlib.nullcontext()
    device_type = torch.device(device).type
    return torch.autocast(device_type=device_type, dtype=getattr(torch, dtype))


def lm_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean next-token loss: ``cross_entropy(model(x), y)`` with YOUR cross_entropy.

    x, y: (B, T) int64 -> 0-d fp32 tensor.
    """
    raise NotImplementedError("M2: lm_loss")


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    micro_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    lr: float,
    grad_clip: float | None = 1.0,
    dtype: str = "float32",
) -> dict[str, float]:
    """One optimizer step over ``len(micro_batches)`` accumulated micro-batches.

    1. set ``group["lr"] = lr`` for every param group
    2. for each (x, y): under ``autocast_ctx``, loss = lm_loss(...) / n_micro; backward
    3. clip with YOUR ``clip_grad_norm_`` (if grad_clip), optimizer.step(), zero grads
       (``set_to_none=True``)

    Returns {"loss": mean un-divided micro-batch loss, "grad_norm": pre-clip norm, "lr": lr}.
    The result must equal one step on the concatenated batch (fp32, same total tokens).

    M3: when ``model`` is your ``DDP``, skip the all-reduce on all but the last micro-batch
    (``with model.no_sync():``) and call ``model.finish_gradient_synchronization()`` before
    clipping. Clipping must see the all-reduced grads, or ranks clip differently and diverge.
    """
    raise NotImplementedError("M2: train_step")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    dtype: str = "float32",
) -> float:
    """Mean loss over ``batches`` in eval mode (restore the previous train/eval mode after)."""
    raise NotImplementedError("M2: evaluate")


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    extra: dict | None = None,
) -> None:
    """Everything needed to resume bit-exactly: model + optimizer state, ``step``, RNG states
    (torch CPU, and CUDA if available), and ``extra`` (e.g. the loader's ``state_dict()``,
    the TrainConfig as a dict). Write to ``path.tmp`` then rename, so a pre-empted spot
    instance never leaves a half-written checkpoint.

    With DDP, call on rank 0 only and save the unwrapped module's state dict
    (no ``module.`` prefixes).
    """
    raise NotImplementedError("M2: save_checkpoint")


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[int, dict]:
    """Restore model (+ optimizer) and RNG states in place. Returns (step, extra)."""
    raise NotImplementedError("M2: load_checkpoint")


def export_hf(model: nn.Module, out_dir: str | Path, dtype: torch.dtype = torch.bfloat16) -> None:
    """Write ``out_dir/{config.json, model.safetensors}`` in HF ``LlamaForCausalLM`` layout.

    This is the bridge to the rest of the repo: ``load_pretrained(out_dir)`` (your M1
    loader), ``LLMEngine`` (M4), the SFT / GRPO scripts (M8/M9), and plain
    ``transformers.LlamaForCausalLM.from_pretrained(out_dir)`` must all load it, with
    identical logits.

    Hints:
        - Invert your ``hf_to_nanoserve_name`` mapping ("layers.0..." -> "model.layers.0...").
        - Tied embeddings: write ``model.embed_tokens.weight`` only (safetensors refuses
          shared storage), and set "tie_word_embeddings": true.
        - config.json needs at least: architectures ["LlamaForCausalLM"], model_type "llama",
          vocab_size, hidden_size, intermediate_size, num_hidden_layers,
          num_attention_heads, num_key_value_heads, head_dim, max_position_embeddings,
          rms_norm_eps, rope_theta, tie_word_embeddings, eos_token_id, bos_token_id,
          torch_dtype, attention_bias false.
        - ``config.arch == "qwen2"`` (SFT / GRPO on Qwen2.5 in M8/M9 reuse this): write
          "Qwen2ForCausalLM" / "qwen2" and keep the q/k/v biases. The test covers llama.
        - Copy the tokenizer files next to it (``tokenizer.save_pretrained(out_dir)``) in
          the script, so the checkpoint dir is self-contained.
    """
    raise NotImplementedError("M2: export_hf")


def flops_per_token(
    n_params_non_embedding: int, n_layers: int, seq_len: int, d_model: int
) -> float:
    """Training FLOPs per token: 6 * N + 12 * L * T * D (forward + backward).

    The 6N term is the matmuls (2 FLOPs per multiply-add, x3 for fwd + 2x bwd); the
    12LTD term is attention scores and values (PaLM appendix B, Kaplan et al. 2020).
    Use the non-embedding count: the embedding lookup is not a matmul (the tied lm_head
    IS one, so add V * D to N if you want to count it; say which you did in the writeup).
    """
    raise NotImplementedError("M2: flops_per_token")


def mfu(tokens_per_sec: float, flops_per_tok: float, peak_flops: float) -> float:
    """Model FLOPs utilization in [0, 1]: tokens/s * FLOPs/token / peak FLOP/s.

    Peak bf16 dense: H100 SXM ~989e12, A100 ~312e12, RTX 4090 ~165e12
    (``nanoserve.bench.roofline`` has the table).
    """
    raise NotImplementedError("M2: mfu")


def train(config: TrainConfig) -> dict:
    """The full loop. Returns {"final_step", "train_loss", "val_loss"}.

    Wire together: seed -> ``model_config(config.preset)`` -> Transformer on device
    (init: normal(0, 0.02) for linears and embeddings; scale residual output projections
    (o_proj, down_proj) by 1/sqrt(2 * n_layers) like GPT-2) -> YOUR AdamW over
    ``param_groups`` -> ``ShardedTokenLoader`` for train and val -> resume from
    ``out_dir/ckpt_latest.pt`` if present -> for step in range(start, max_steps):
    lr = cosine_lr(...), micro-batches from the loader, ``train_step``, log, eval, checkpoint.

    Logging: append one JSON object per line to ``out_dir/log.jsonl``:
        {"step", "loss", "lr", "grad_norm", "tokens_per_sec", "mfu"} every ``log_interval``,
        {"step", "val_loss"} every ``eval_interval`` and at the end.
    ``scripts/plot_curves.py`` reads this for the writeup.

    At the end: save the final checkpoint and ``export_hf(model, out_dir / "hf")``.

    M3: if ``torch.distributed`` is initialized (torchrun), wrap the model in your ``DDP``,
    give the loader ``rank`` / ``world_size``, and only log / eval-print / save on rank 0
    (every rank must still run eval forward passes if you all-reduce the val loss).
    """
    raise NotImplementedError("M2: train")
