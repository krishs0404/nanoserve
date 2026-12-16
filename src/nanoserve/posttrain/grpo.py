"""GRPO (Group Relative Policy Optimization, DeepSeekMath 2024). YOURS (Milestone 9).

One GRPO step:
    1. take P prompts, sample G completions each with YOUR M4 engine (temperature ~1.0)
    2. score every completion with a verifiable reward (``rewards.py``)
    3. advantage of completion i in its group: A_i = (r_i - mean(r_group)) / (std(r_group) + eps)
       (no value network: the group is the baseline; that's the whole trick)
    4. old_logprobs = log pi_old(token) for every completion token (policy before the update),
       ref_logprobs = log pi_ref(token) under the frozen SFT model (for the KL penalty)
    5. maximize the PPO-clipped surrogate, per completion token t:
           ratio_t = exp(logp_t - old_logp_t)
           obj_t   = min(ratio_t * A, clip(ratio_t, 1 - eps, 1 + eps) * A) - beta * KL_t
       with the k3 estimator KL_t = exp(ref_t - logp_t) - (ref_t - logp_t) - 1  (>= 0, unbiased)
    6. repeat

Shapes: B = P * G sequences, T = longest prompt + completion (right-padded). Log-prob
tensors are (B, T - 1): position t holds log p(input_ids[:, t + 1] | input_ids[:, :t + 1]),
the same shift as SFT labels. ``mask`` (B, T - 1) is 1 exactly where input_ids[:, t + 1] is
a completion token (not prompt, not padding).

Settings that work for Qwen2.5-0.5B on GSM8K (start here, then tune): P=32, G=8,
max_new_tokens=300, temperature 1.0, lr 1e-6 constant, eps 0.2, beta 0.04 (or 0: many
recent recipes drop the KL), one gradient step per batch, ~200 steps.
Watch: mean reward, reward std within groups (0 = no signal), completion length,
clip fraction, KL. Reward up + length collapsing to "#### 7" is reward hacking.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class GRPOConfig:
    steps: int = 200
    prompts_per_step: int = 32  # P
    group_size: int = 8  # G
    max_new_tokens: int = 300
    temperature: float = 1.0
    lr: float = 1e-6
    weight_decay: float = 0.0
    clip_eps: float = 0.2
    kl_coef: float = 0.04  # beta; 0 disables the reference model
    normalize_std: bool = True  # False = "Dr. GRPO": mean-centering only
    loss_agg: str = "token_mean"  # "token_mean" | "seq_mean" (original GRPO paper)
    num_inner_epochs: int = 1  # mu: gradient passes over each batch of rollouts
    micro_batch_size: int = 8  # sequences per forward/backward
    grad_clip: float = 1.0
    dtype: str = "bfloat16"
    eval_interval: int = 20
    seed: int = 0
    out_dir: str = "checkpoints/grpo"


@dataclass
class Rollout:
    prompt_ids: list[int]
    completion_ids: list[int]
    reward: float
    group: int  # index of the prompt this completion came from


def group_advantages(
    rewards: torch.Tensor, group_size: int, normalize_std: bool = True, eps: float = 1e-6
) -> torch.Tensor:
    """rewards: (P * G,) fp32, groups contiguous ([g0 s0..sG-1, g1 s0..]) -> advantages (P * G,).

    A = r - mean(group); if ``normalize_std``, divide by (std(group) + eps) with the
    UNBIASED std (``torch.std`` default; what the paper and TRL use). A group where every
    reward is equal gets all-zero advantages (no NaN): it carries no learning signal.
    Raise ValueError if the length isn't a multiple of group_size.
    """
    raise NotImplementedError("M9: group_advantages")


def token_logprobs(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """(B, T) int64 -> (B, T - 1) fp32: log-prob of each next token under ``model``.

    ``out[:, t] = log_softmax(model(input_ids)[:, t])[input_ids[:, t + 1]]``. Use the
    identity log_softmax(x)[y] = x[y] - logsumexp(x) (or ``-cross_entropy(..., reduction="none")``
    with your M2 function) rather than materializing a full (B, T, V) log_softmax.
    Gradients flow (the caller wraps it in no_grad for old/ref log-probs).
    """
    raise NotImplementedError("M9: token_logprobs")


def kl_k3(logprobs: torch.Tensor, ref_logprobs: torch.Tensor) -> torch.Tensor:
    """Per-token k3 estimate of KL(pi || pi_ref): exp(ref - lp) - (ref - lp) - 1. Same shape."""
    raise NotImplementedError("M9: kl_k3")


def grpo_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_eps: float = 0.2,
    ref_logprobs: torch.Tensor | None = None,
    kl_coef: float = 0.0,
    loss_agg: str = "token_mean",
) -> tuple[torch.Tensor, dict[str, float]]:
    """The clipped GRPO objective as a loss to MINIMIZE (i.e. minus the objective).

    Args:
        logprobs: (B, L) current policy, with grad.   old_logprobs, ref_logprobs: (B, L), no grad.
        advantages: (B,), broadcast over tokens.      mask: (B, L) 0/1 (bool or float).
    Per token: loss_t = -min(ratio_t * A, clip(ratio_t, 1-eps, 1+eps) * A) + kl_coef * kl_k3_t
    (the KL term only if ref_logprobs is given and kl_coef > 0).
    Aggregation over masked tokens:
        "token_mean": sum_bt(loss * mask) / sum_bt(mask)          (DAPO / Dr. GRPO style)
        "seq_mean":   mean_b( sum_t(loss * mask) / sum_t(mask) )  (original GRPO; long answers
                      get less weight per token; this is the length bias Dr. GRPO points out)
    Returns (loss, stats) with stats floats: "clip_frac" (fraction of masked tokens whose
    ratio is outside [1-eps, 1+eps] in the direction that clipping removes the gradient),
    "ratio_mean", "kl" (masked mean of kl_k3, 0.0 if no ref).

    Sanity: when logprobs == old_logprobs, the gradient is -A * grad(logprobs) per token
    (REINFORCE with a group baseline): the test checks exactly that.
    """
    raise NotImplementedError("M9: grpo_loss")


def generate_rollouts(
    generate_fn: Callable[[list[list[int]]], list[list[int]]],
    prompts: Sequence[list[int]],
    reward_fn: Callable[[int, list[int]], float],
    group_size: int,
) -> list[Rollout]:
    """Sample ``group_size`` completions per prompt and score them.

    Call ``generate_fn`` ONCE with every prompt repeated ``group_size`` times, contiguous
    (p0, p0, ..., p1, p1, ...), so the engine batches all P * G sequences together; it
    returns completion token ids (no prompt) in the same order. ``reward_fn(prompt_index,
    completion_ids)`` scores one completion. Returns P * G Rollouts in that order.

    Stretch: prefix caching in your engine makes the G copies of a prompt share KV blocks.
    """
    raise NotImplementedError("M9: generate_rollouts")


def build_batch(rollouts: Sequence[Rollout], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(input_ids (B, T) int64, mask (B, T - 1) float32) for ``token_logprobs`` / ``grpo_loss``.

    input_ids[b] = prompt + completion, right-padded with ``pad_id`` to the longest;
    mask[b, t] = 1.0 iff input_ids[b, t + 1] is a completion token. A rollout with an
    empty completion has an all-zero mask row (it contributes nothing; don't divide by 0).
    """
    raise NotImplementedError("M9: build_batch")


def engine_generate_fn(
    engine,
    max_new_tokens: int,
    temperature: float = 1.0,
    stop_token_ids: list[int] | None = None,
    ignore_eos: bool = False,
) -> Callable[[list[list[int]]], list[list[int]]]:
    """Adapter: a ``generate_fn`` backed by YOUR ``LLMEngine`` (M4).

    Returns ``fn(prompts) -> completions`` calling ``engine.generate(prompts,
    SamplingParams(max_new_tokens=..., temperature=..., stop_token_ids=..., ignore_eos=...))``. Strip the stop
    token from the end of each completion? No: KEEP it (the policy must learn to emit
    <|im_end|>, so it's part of the completion it gets credit for).

    Weight sync: the simplest correct setup builds the engine on the SAME nn.Module as
    the policy, so every optimizer step is visible to the next rollout with no copy. If
    you keep a separate copy (bf16, CUDA graphs, quantized), copy the policy's weights
    into it after each step, and invalidate any prefix cache either way: cached KV from
    the old weights is stale. (vLLM-based trainers do the same over NCCL.)
    """
    raise NotImplementedError("M9: engine_generate_fn")


def train_grpo(
    policy: nn.Module,
    generate_fn: Callable[[list[list[int]]], list[list[int]]],
    prompts: Sequence[list[int]],
    reward_fn: Callable[[int, list[int]], float],
    config: GRPOConfig,
    pad_id: int,
    ref_model: nn.Module | None = None,
    eval_fn: Callable[[], dict] | None = None,
) -> list[dict]:
    """The RL loop; updates ``policy`` in place. Returns one log dict per step:
    {"step", "reward_mean", "reward_std_in_group", "loss", "clip_frac", "kl",
    "completion_len", "grad_norm"} (+ whatever ``eval_fn`` returns, every eval_interval).

    Each step: pick ``prompts_per_step`` prompt indices (``torch.Generator`` seeded with
    config.seed, so runs repeat) -> ``generate_rollouts`` (reward_fn gets the ORIGINAL
    prompt index) -> ``group_advantages`` -> ``build_batch`` -> old (and ref) log-probs
    under no_grad -> ``num_inner_epochs`` passes of micro-batched ``grpo_loss`` backward,
    one optimizer step per pass (YOUR AdamW, clip) -> log.

    Put the policy in train mode for the update and back in eval mode for generation.
    """
    raise NotImplementedError("M9: train_grpo")
