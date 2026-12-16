"""Loading HF checkpoints into ``Transformer``.

Done for you (plumbing): finding / downloading a checkpoint and iterating its
safetensors shards. Yours: the name mapping and the actual copy into params.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import torch

from nanoserve.config import ModelConfig


def resolve_checkpoint(name_or_path: str) -> Path:
    """Local dir, or download a HF repo snapshot (config + tokenizer + safetensors only)."""
    p = Path(name_or_path)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            name_or_path,
            allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt"],
        )
    )


def iter_safetensors(ckpt_dir: str | Path) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield (hf_param_name, tensor) across all shards, on CPU."""
    from safetensors import safe_open

    files = sorted(Path(ckpt_dir).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {ckpt_dir}")
    for f in files:
        with safe_open(str(f), framework="pt", device="cpu") as sf:
            for name in sf.keys():  # noqa: SIM118 (safe_open is not a dict)
                yield name, sf.get_tensor(name)


def hf_to_nanoserve_name(hf_name: str) -> str | None:
    """Map a HF parameter name to the name in your ``Transformer.state_dict()``.

    e.g. "model.layers.3.self_attn.q_proj.weight" -> "layers.3.self_attn.q_proj.weight"
         "model.embed_tokens.weight"              -> "embed_tokens.weight"
         "lm_head.weight"                         -> "lm_head.weight"
    Return None for tensors to skip (e.g. "rotary_emb.inv_freq" in old checkpoints).
    """
    raise NotImplementedError("M1: hf_to_nanoserve_name")


def load_hf_state_dict(
    model: torch.nn.Module,
    tensors: dict[str, torch.Tensor] | Iterator[tuple[str, torch.Tensor]],
    strict: bool = True,
) -> None:
    """Copy HF tensors into ``model`` in place.

    Must handle: tied embeddings (lm_head.weight is missing from safetensors files,
    but present as an alias of embed_tokens.weight in an in-memory ``hf.state_dict()``),
    dtype/device casting, and (strict) erroring on missing/unexpected params.
    Later (M5) a TP variant shards each tensor along the right dim instead.
    """
    raise NotImplementedError("M1: load_hf_state_dict")


def load_pretrained(
    name_or_path: str,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
):
    """resolve -> ModelConfig.from_pretrained -> Transformer(config) -> load_hf_state_dict.

    Tip: construct on the "meta" device (or directly on GPU in the target dtype)
    so a 1B model doesn't first get materialised in fp32 on CPU.
    """
    ckpt = resolve_checkpoint(name_or_path)
    config = ModelConfig.from_pretrained(ckpt)
    raise NotImplementedError(f"M1: load_pretrained (config parsed fine: {config.arch})")
