"""Milestone 9: GRPO. Reward parsing, advantage math, the clipped objective, rollouts, and a
tiny end-to-end RL run on CPU where the reward has to go up."""

from __future__ import annotations

import math

import pytest
import torch

from helpers import tiny_model

pytestmark = pytest.mark.m9


# --------------------------------------------------------------------------- rewards


@pytest.mark.parametrize(
    ("s", "want"),
    [("1,234", "1234"), ("$5", "5"), ("3.50", "3.5"), ("7.", "7"), ("-0", "0"), ("12.0", "12"),
     (" 42 ", "42"), ("-17", "-17"), ("0.25", "0.25"), ("abc", None), ("", None), ("1/2", None)],
)  # fmt: skip
def test_normalize_number(s, want):
    from nanoserve.posttrain.rewards import normalize_number

    assert normalize_number(s) == want


def test_gsm8k_gold():
    from nanoserve.posttrain.rewards import gsm8k_gold

    assert gsm8k_gold("She has 3 + 15 = <<3+15=18>>18 apples.\n#### 18") == "18"
    assert gsm8k_gold("...\n#### 1,000") == "1000"


@pytest.mark.parametrize(
    ("completion", "want"),
    [
        ("3 + 4 = 7\n#### 7", "7"),
        ("#### 5 wait no\n#### 6", "6"),  # the LAST ####
        ("so the total is \\boxed{42}.", "42"),
        ("The answer is $1,200.", "1200"),
        ("The Answer is: 9", "9"),
        ("#### 8 and \\boxed{9}", "8"),  # #### beats boxed
        ("I think 7 or 8", None),  # no format, no answer
        ("", None),
    ],
)
def test_extract_answer(completion, want):
    from nanoserve.posttrain.rewards import extract_answer

    assert extract_answer(completion) == want


def test_math_reward():
    from nanoserve.posttrain.rewards import math_reward

    assert math_reward("... #### 18", "18") == 1.0
    assert math_reward("... #### 18.00", "18") == 1.0
    assert math_reward("... #### 19", "18") == 0.0
    assert math_reward("18", "18") == 0.0  # right number, wrong format


# --------------------------------------------------------------------------- advantages / loss


def test_group_advantages():
    from nanoserve.posttrain.grpo import group_advantages

    r = torch.tensor([1.0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 3])
    a = group_advantages(r, 4)
    s = torch.tensor([1.0, 0, 0, 1]).std()
    torch.testing.assert_close(a[:4], (torch.tensor([1.0, 0, 0, 1]) - 0.5) / (s + 1e-6))
    assert torch.equal(a[4:8], torch.zeros(4))  # no variance, no signal, no NaN
    torch.testing.assert_close(a[8:].sum(), torch.tensor(0.0), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        group_advantages(r, 4, normalize_std=False)[:4], torch.tensor([0.5, -0.5, -0.5, 0.5])
    )
    with pytest.raises(ValueError):
        group_advantages(r, 5)


class _FixedLogits(torch.nn.Module):
    def __init__(self, B, T, V):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.randn(B, T, V))

    def forward(self, input_ids):
        return self.logits


def test_token_logprobs():
    from nanoserve.posttrain.grpo import token_logprobs

    ids = torch.randint(0, 30, (3, 9))
    m = _FixedLogits(3, 9, 30)
    lp = token_logprobs(m, ids)
    ref = torch.log_softmax(m.logits[:, :-1], -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    assert lp.shape == (3, 8)
    torch.testing.assert_close(lp, ref)
    lp.sum().backward()
    assert m.logits.grad is not None


def test_token_logprobs_ignore_right_padding():
    from nanoserve.posttrain.grpo import token_logprobs

    model = tiny_model().eval()
    ids = torch.randint(0, 260, (1, 10))
    padded = torch.cat([ids, torch.zeros(1, 5, dtype=torch.long)], 1)
    with torch.no_grad():
        torch.testing.assert_close(
            token_logprobs(model, padded)[:, :9], token_logprobs(model, ids), atol=1e-5, rtol=1e-5
        )


def test_kl_k3():
    from nanoserve.posttrain.grpo import kl_k3

    lp = torch.tensor([-1.0, -2.0, -0.5])
    assert torch.equal(kl_k3(lp, lp), torch.zeros(3))
    ref = torch.tensor([-1.5, -1.0, -0.4])
    d = ref - lp
    torch.testing.assert_close(kl_k3(lp, ref), d.exp() - d - 1)
    assert (kl_k3(lp, ref) > 0).all()


def test_grpo_loss_on_policy_is_reinforce():
    """ratio == 1: loss = -(token-mean of A), gradient = -A / n_tokens on masked tokens."""
    from nanoserve.posttrain.grpo import grpo_loss

    lp = torch.randn(3, 5)
    x = lp.clone().requires_grad_()
    adv = torch.tensor([1.0, -2.0, 0.5])
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [0, 1, 1, 0, 0]], dtype=torch.float32)
    loss, stats = grpo_loss(x, lp, adv, mask, clip_eps=0.2)
    n = mask.sum()
    torch.testing.assert_close(loss, -(adv[:, None] * mask).sum() / n)
    loss.backward()
    torch.testing.assert_close(x.grad, -adv[:, None] * mask / n)
    assert stats["clip_frac"] == 0.0 and stats["ratio_mean"] == pytest.approx(1.0)


def test_grpo_loss_clipping():
    """One token per sequence; ratios 1.5 / 0.5 with A = +1 / -1 (eps = 0.2)."""
    from nanoserve.posttrain.grpo import grpo_loss

    old = torch.zeros(4, 1)
    ratio = torch.tensor([[1.5], [0.5], [0.5], [1.5]])
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0])
    x = ratio.log().requires_grad_()
    loss, stats = grpo_loss(x, old, adv, torch.ones(4, 1), clip_eps=0.2)
    # objectives: min(1.5, 1.2)=1.2 (clipped), min(0.5, 0.8)=0.5, min(-0.5, -0.8)=-0.8 (clipped), min(-1.5, -1.2)=-1.5
    torch.testing.assert_close(loss, -torch.tensor(1.2 + 0.5 - 0.8 - 1.5) / 4)
    loss.backward()
    # d(-ratio*A)/dlogp = -ratio*A where unclipped, 0 where clipped
    torch.testing.assert_close(x.grad, torch.tensor([[0.0], [-0.5], [0.0], [1.5]]) / 4)
    assert stats["clip_frac"] == pytest.approx(0.5)


def test_grpo_loss_aggregation_and_mask():
    from nanoserve.posttrain.grpo import grpo_loss

    lp = torch.zeros(2, 4)
    adv = torch.tensor([1.0, 3.0])
    mask = torch.tensor([[1, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.float32)
    tok, _ = grpo_loss(lp, lp, adv, mask, loss_agg="token_mean")
    seq, _ = grpo_loss(lp, lp, adv, mask, loss_agg="seq_mean")
    torch.testing.assert_close(tok, torch.tensor(-(1.0 + 4 * 3.0) / 5))
    torch.testing.assert_close(seq, torch.tensor(-(1.0 + 3.0) / 2))
    junk = lp.clone()
    junk[0, 1:] = 50.0  # masked-out positions must not matter
    torch.testing.assert_close(grpo_loss(junk, lp, adv, mask)[0], tok)


def test_grpo_loss_kl_term():
    from nanoserve.posttrain.grpo import grpo_loss, kl_k3

    lp = torch.randn(2, 3)
    ref = lp + 0.3 * torch.randn(2, 3)
    adv = torch.tensor([0.5, -0.5])
    mask = torch.ones(2, 3)
    base, _ = grpo_loss(lp, lp, adv, mask)
    with_kl, stats = grpo_loss(lp, lp, adv, mask, ref_logprobs=ref, kl_coef=0.1)
    k = kl_k3(lp, ref).mean()
    torch.testing.assert_close(with_kl, base + 0.1 * k)
    assert stats["kl"] == pytest.approx(k.item(), rel=1e-5)


# --------------------------------------------------------------------------- rollouts


def test_generate_rollouts_groups_and_rewards():
    from nanoserve.posttrain.grpo import generate_rollouts

    calls = []

    def gen(prompts):
        calls.append([list(p) for p in prompts])
        return [[len(p), i] for i, p in enumerate(prompts)]

    prompts = [[1], [2, 3]]
    ro = generate_rollouts(gen, prompts, lambda i, c: 10.0 * i + c[1], group_size=3)
    assert calls == [[[1], [1], [1], [2, 3], [2, 3], [2, 3]]]
    assert [r.group for r in ro] == [0, 0, 0, 1, 1, 1]
    assert [r.reward for r in ro] == [0.0, 1.0, 2.0, 13.0, 14.0, 15.0]
    assert ro[4].prompt_ids == [2, 3] and ro[4].completion_ids == [2, 4]


def test_build_batch():
    from nanoserve.posttrain.grpo import Rollout, build_batch

    ro = [
        Rollout([5, 6], [7, 8, 9], 1.0, 0),
        Rollout([5], [4], 0.0, 0),
        Rollout([1, 2, 3], [], 0.0, 1),
    ]
    ids, mask = build_batch(ro, pad_id=0)
    assert ids.tolist() == [[5, 6, 7, 8, 9], [5, 4, 0, 0, 0], [1, 2, 3, 0, 0]]
    assert mask.dtype == torch.float32
    assert mask.tolist() == [[0, 1, 1, 1], [1, 0, 0, 0], [0, 0, 0, 0]]


def test_engine_generate_fn(tiny_llama):
    """Rollouts from YOUR M4 engine: greedy must equal HF greedy; stop tokens are kept."""
    from helpers import build_ours, hf_greedy, random_prompts
    from nanoserve.engine.engine import EngineConfig, LLMEngine
    from nanoserve.engine.scheduler import SchedulerConfig
    from nanoserve.posttrain.grpo import engine_generate_fn

    hf, cfg = tiny_llama
    engine = LLMEngine(build_ours(hf, cfg), EngineConfig(scheduler=SchedulerConfig()))
    prompts = random_prompts(4, cfg.vocab_size, seed=7)
    refs = [hf_greedy(hf, p, 8) for p in prompts]
    outs = engine_generate_fn(engine, max_new_tokens=8, temperature=0.0, ignore_eos=True)(prompts)
    assert outs == refs
    stop = refs[0][3]
    gen = engine_generate_fn(
        engine, max_new_tokens=8, temperature=0.0, stop_token_ids=[stop], ignore_eos=True
    )
    outs = gen(prompts[:1])
    assert outs[0] == refs[0][: refs[0].index(stop) + 1]


# --------------------------------------------------------------------------- end to end


@pytest.mark.timeout(400)
def test_grpo_increases_reward():
    """Toy task: reward = fraction of completion tokens that are lowercase letters a-z.
    A random-init model gets ~10%; GRPO must push it well above that."""
    from nanoserve.model.generate import generate_naive
    from nanoserve.posttrain.grpo import GRPOConfig, train_grpo

    torch.manual_seed(0)
    policy = tiny_model(seed=0, small_init=True)
    prompts = [torch.randint(0, 260, (4,)).tolist() for _ in range(16)]
    n_new = 6

    def gen(batch):
        out = generate_naive(policy, torch.tensor(batch), max_new_tokens=n_new, temperature=1.0)
        return out[:, len(batch[0]) :].tolist()

    def reward(i, completion):
        return sum(97 <= t <= 122 for t in completion) / max(len(completion), 1)

    cfg = GRPOConfig(steps=40, prompts_per_step=4, group_size=8, max_new_tokens=n_new, lr=3e-3,
                     kl_coef=0.0, micro_batch_size=16, dtype="float32", eval_interval=10**9)  # fmt: skip
    log = train_grpo(policy, gen, prompts, reward, cfg, pad_id=0)
    assert len(log) == 40
    first = sum(l["reward_mean"] for l in log[:5]) / 5
    last = sum(l["reward_mean"] for l in log[-5:]) / 5
    assert first < 0.3
    assert last > first + 0.3, [round(l["reward_mean"], 2) for l in log]
    assert all(math.isfinite(l["loss"]) for l in log)


def test_grpo_with_reference_kl_runs():
    from nanoserve.model.generate import generate_naive
    from nanoserve.posttrain.grpo import GRPOConfig, train_grpo

    torch.manual_seed(1)
    policy, ref = tiny_model(seed=1, small_init=True), tiny_model(seed=1, small_init=True)
    prompts = [torch.randint(0, 260, (3,)).tolist() for _ in range(4)]

    def gen(batch):
        out = generate_naive(policy, torch.tensor(batch), max_new_tokens=4, temperature=1.0)
        return out[:, 3:].tolist()

    cfg = GRPOConfig(steps=3, prompts_per_step=2, group_size=4, max_new_tokens=4, lr=1e-3, kl_coef=0.1,
                     num_inner_epochs=2, micro_batch_size=3, dtype="float32", eval_interval=10**9)  # fmt: skip
    log = train_grpo(
        policy, gen, prompts, lambda i, c: float(c[0] % 2), cfg, pad_id=0, ref_model=ref
    )
    assert len(log) == 3
    assert all(math.isfinite(l["kl"]) and l["kl"] >= 0.0 for l in log)
