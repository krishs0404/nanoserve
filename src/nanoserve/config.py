"""Model configuration.

This is plumbing (already implemented): it maps a Hugging Face ``config.json``
for Llama-3.x or Qwen2.x into one flat dataclass your model code reads.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_ARCHS = {"LlamaForCausalLM": "llama", "Qwen2ForCausalLM": "qwen2"}


@dataclass
class ModelConfig:
    arch: str = "llama"  # "llama" | "qwen2"
    vocab_size: int = 32000
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_layers: int = 16
    num_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 64
    max_position_embeddings: int = 8192
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    # e.g. Llama 3.x: {"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
    #                  "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}
    rope_scaling: dict[str, Any] | None = None
    tie_word_embeddings: bool = False
    attention_bias: bool = False  # Qwen2 has bias on q/k/v projections, Llama does not
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    torch_dtype: str = "bfloat16"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def num_queries_per_kv(self) -> int:
        """GQA group size: how many query heads share one KV head."""
        return self.num_heads // self.num_kv_heads

    @classmethod
    def from_hf_dict(cls, d: dict[str, Any]) -> ModelConfig:
        archs = d.get("architectures") or ["LlamaForCausalLM"]
        arch = SUPPORTED_ARCHS.get(archs[0])
        if arch is None:
            raise ValueError(
                f"unsupported architecture {archs[0]!r}; supported: {list(SUPPORTED_ARCHS)}"
            )
        num_heads = d["num_attention_heads"]
        # transformers>=5 folds rope_theta + rope_scaling into "rope_parameters";
        # checkpoints on the Hub still use the old keys. Normalise to the old form.
        rope_params = dict(d.get("rope_parameters") or {})
        rope_theta = d.get("rope_theta") or rope_params.pop("rope_theta", None) or 10000.0
        rope_scaling = d.get("rope_scaling")
        if rope_scaling is None and rope_params.get("rope_type", "default") != "default":
            rope_params.pop("rope_theta", None)
            rope_scaling = rope_params
        attention_bias = d.get("attention_bias")
        return cls(
            arch=arch,
            vocab_size=d["vocab_size"],
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_layers=d["num_hidden_layers"],
            num_heads=num_heads,
            num_kv_heads=d.get("num_key_value_heads", num_heads),
            head_dim=d.get("head_dim") or d["hidden_size"] // num_heads,
            max_position_embeddings=d.get("max_position_embeddings", 4096),
            rms_norm_eps=d.get("rms_norm_eps", 1e-6),
            rope_theta=float(rope_theta),
            rope_scaling=rope_scaling,
            tie_word_embeddings=d.get("tie_word_embeddings", False),
            attention_bias=(arch == "qwen2") if attention_bias is None else attention_bias,
            bos_token_id=d.get("bos_token_id"),
            eos_token_id=d.get("eos_token_id"),
            torch_dtype=str(d.get("torch_dtype") or d.get("dtype") or "bfloat16"),
        )

    @classmethod
    def from_pretrained(cls, path: str | Path) -> ModelConfig:
        """Load from a local checkpoint directory (containing ``config.json``)."""
        with open(Path(path) / "config.json") as f:
            return cls.from_hf_dict(json.load(f))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
