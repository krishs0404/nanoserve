"""The full causal LM. YOURS (Milestone 1)."""

from __future__ import annotations

import torch
from torch import nn

from nanoserve.config import ModelConfig


class Transformer(nn.Module):
    """Decoder-only LM: embed -> N x DecoderLayer -> norm -> lm_head.

    Parameters (names used by the weight loader):
        embed_tokens: Embedding(V, D)
        layers: ModuleList[DecoderLayer]
        norm: RMSNorm(D)
        lm_head: Linear(D, V, bias=False); when ``config.tie_word_embeddings``
            (Llama 3.2 1B, Qwen2.5 0.5B) it shares its weight with embed_tokens.
        rope buffers: cos/sin from ``precompute_rope`` (register_buffer, persistent=False).
            Careful: ``model.to(torch.bfloat16)`` casts buffers too; keep cos/sin fp32
            (e.g. re-cast in forward or override ``_apply``) or bf16 accuracy suffers.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        raise NotImplementedError("M1: Transformer.__init__")

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        kv_cache=None,
    ) -> torch.Tensor:
        """input_ids: (B, T) int64 -> logits (B, T, V) in fp32.

        positions defaults to arange(T) broadcast over B. With a KV cache (M2)
        the caller passes the absolute positions of these T tokens.
        """
        raise NotImplementedError("M1: Transformer.forward")

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> Transformer:
        """Build the model from a HF repo id or local dir and load its weights.

        Thin wrapper you can keep as is once ``nanoserve.model.weights`` works.
        """
        from nanoserve.model.weights import load_pretrained

        return load_pretrained(name_or_path, device=device, dtype=dtype)
