"""Transformer building blocks. ALL YOURS (Milestone 1).

Target: match ``transformers.LlamaForCausalLM`` / ``Qwen2ForCausalLM`` logits to
~1e-4 in fp32 (tests/test_m1_model.py builds tiny random HF models as the oracle).

Shape conventions used across the repo:
    B = batch, T = sequence length (tokens in this forward), D = hidden_size,
    H = num_heads, Hkv = num_kv_heads, Dh = head_dim, V = vocab_size

Parameter names matter: ``nanoserve.model.weights`` maps HF names onto these, so
keep the attribute names in the docstrings (or update the mapping you write).
"""

from __future__ import annotations

import torch
from torch import nn

from nanoserve.config import ModelConfig


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * weight

    Parameters:
        weight: (dim,), initialised to ones.

    Hints:
        - Compute in fp32 and cast back to the input dtype (HF does this; bf16
          parity depends on it).
        - Milestone 5 replaces this with a fused Triton kernel
          (``nanoserve.kernels.rmsnorm``); keep this version as the reference.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        raise NotImplementedError("M1: RMSNorm.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("M1: RMSNorm.forward")


def precompute_rope(
    head_dim: int,
    max_positions: int,
    theta: float,
    scaling: dict | None = None,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute rotary embedding tables.

    Returns:
        (cos, sin), each of shape (max_positions, head_dim), fp32.

    Hints:
        - inv_freq = 1 / theta ** (arange(0, Dh, 2) / Dh)
        - Llama 3.x uses ``rope_scaling["rope_type"] == "llama3"``: it rescales
          inv_freq by wavelength band (low / high freq factors). Read the HF
          ``_compute_llama3_parameters`` once, then write it from memory.
        - HF uses the "rotate_half" layout (first half / second half of Dh), NOT
          interleaved pairs. Getting this wrong still "works" but won't match HF.
    """
    raise NotImplementedError("M1: precompute_rope")


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate q and k by their absolute positions.

    Args:
        q: (B, H, T, Dh)    k: (B, Hkv, T, Dh)
        cos, sin: tables from ``precompute_rope``
        positions: (B, T) int64 absolute positions. With a KV cache these do NOT
            start at 0 (decode step t has position t), so index the tables, don't slice.

    Returns:
        (q_rot, k_rot) with the same shapes/dtypes as the inputs.
    """
    raise NotImplementedError("M1: apply_rope")


class Attention(nn.Module):
    """Multi-head attention with grouped-query attention (GQA) and RoPE.

    Parameters (names used by the weight loader):
        q_proj: Linear(D, H*Dh, bias=config.attention_bias)
        k_proj: Linear(D, Hkv*Dh, bias=config.attention_bias)
        v_proj: Linear(D, Hkv*Dh, bias=config.attention_bias)
        o_proj: Linear(H*Dh, D, bias=False)

    Milestone 1: causal attention over the T tokens passed in (no cache).
    Milestone 4: when ``kv_cache`` is given, write this step's K/V into it and
    attend over everything cached so far. ``kv_cache`` is the one hook for both paths;
    a suggested protocol (yours to change):
        - ``KVCache``: ``k_all, v_all = kv_cache.update(self.layer_idx, k, v, positions)``,
          then attend with key j visible to query i iff j <= positions[b, i].
        - paged engine: the engine passes a per-step context object (e.g. an
          ``AttentionMetadata`` holding the PagedKVCache, slot_mapping, block_tables,
          seq_lens, cu_seqlens) and Attention calls something like
          ``kv_cache.attend(self.layer_idx, q, k, v, positions)``, which writes K/V by
          slot mapping and runs paged attention (decode) or gather + offset-causal
          attention (prefill chunks).
    Read head counts from ``self.num_heads`` / ``self.num_kv_heads`` (set in __init__),
    not from config: tensor parallel (M7) shrinks them per rank.

    Hints:
        - First version: ``torch.nn.functional.scaled_dot_product_attention``
          (with ``enable_gqa=True`` or repeat_interleave KV heads). Write the
          explicit softmax(QK^T/sqrt(d))V version too; you'll need it to
          reason about FlashAttention in M5.
        - Causal mask with a cache: query i (absolute pos p_i) sees keys at
          positions <= p_i, which is NOT the square tril mask once T_q != T_k.
    """

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        raise NotImplementedError("M1: Attention.__init__")

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        kv_cache=None,
    ) -> torch.Tensor:
        """x: (B, T, D), positions: (B, T) -> (B, T, D)"""
        raise NotImplementedError("M1: Attention.forward")


class MLP(nn.Module):
    """SwiGLU feed-forward: down_proj(silu(gate_proj(x)) * up_proj(x)).

    Parameters: gate_proj (D->I), up_proj (D->I), down_proj (I->D), all bias=False.
    Later (M5/M6): fuse gate+up into one matmul, quantize these weights.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        raise NotImplementedError("M1: MLP.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("M1: MLP.forward")


class DecoderLayer(nn.Module):
    """Pre-norm block:  h = x + attn(input_layernorm(x));  out = h + mlp(post_attention_layernorm(h))

    Parameters: input_layernorm, self_attn, post_attention_layernorm, mlp
    """

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        raise NotImplementedError("M1: DecoderLayer.__init__")

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        kv_cache=None,
    ) -> torch.Tensor:
        raise NotImplementedError("M1: DecoderLayer.forward")
