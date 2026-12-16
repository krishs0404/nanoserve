"""Milestone 8: SFT. Chat template, loss masking, the masked loss, and a tiny overfit run."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from helpers import tiny_model
from nanoserve.train.tokenizer import CharTokenizer

pytestmark = pytest.mark.m8

CONVO = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "2+2?"},
    {"role": "assistant", "content": "4"},
    {"role": "user", "content": "and 3+3?"},
    {"role": "assistant", "content": "6, easy"},
]


@pytest.fixture
def fmt():
    from nanoserve.posttrain.chat import ChatFormat

    return ChatFormat.from_tokenizer(CharTokenizer())


def _expected_tokens(fmt, messages):
    toks, sup = [], []
    for m in messages:
        body = fmt.encode(f"{m['role']}\n")
        content = fmt.encode(m["content"])
        a = m["role"] == "assistant"
        toks += [fmt.im_start_id, *body, *content, fmt.im_end_id, *fmt.encode("\n")]
        sup += [False] * (1 + len(body)) + [a] * len(content) + [a] + [False]
    return toks, sup


def test_render_chat(fmt):
    from nanoserve.posttrain.chat import render_chat

    tok = CharTokenizer()
    ids = render_chat(fmt, CONVO)
    assert ids == _expected_tokens(fmt, CONVO)[0]
    assert tok.decode(ids).startswith("<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n")
    gen = render_chat(fmt, CONVO[:2], add_generation_prompt=True)
    assert tok.decode(gen).endswith("<|im_end|>\n<|im_start|>assistant\n")
    assert gen[: len(render_chat(fmt, CONVO[:2]))] == render_chat(fmt, CONVO[:2])


def test_sft_example_masks_everything_but_assistant(fmt):
    from nanoserve.posttrain.chat import build_sft_example

    tok = CharTokenizer()
    tokens, sup = _expected_tokens(fmt, CONVO)
    inp, labels = build_sft_example(fmt, CONVO)
    assert inp == tokens[:-1] and len(labels) == len(inp)
    for t, lab in enumerate(labels):
        assert lab == (tokens[t + 1] if sup[t + 1] else -100), t
    trained = [l for l in labels if l != -100]
    assert tok.decode(trained) == "4<|im_end|>6, easy<|im_end|>"
    # the first supervised target sits at the "\n" right after "assistant"
    first = next(t for t, l in enumerate(labels) if l != -100)
    assert tok.decode(inp[first - 9 : first + 1]) == "assistant\n"


def test_sft_example_truncation(fmt):
    from nanoserve.posttrain.chat import build_sft_example

    tokens, _ = _expected_tokens(fmt, CONVO)
    inp, labels = build_sft_example(fmt, CONVO, max_len=20)
    assert len(inp) == len(labels) == 20
    assert inp == tokens[:20]
    _full_inp, full_labels = build_sft_example(fmt, CONVO)
    assert labels == full_labels[:20]


def test_collate(fmt):
    from nanoserve.posttrain.chat import build_sft_example, collate

    exs = [build_sft_example(fmt, CONVO), build_sft_example(fmt, CONVO[:3])]
    ids, labels = collate(exs, pad_id=fmt.pad_id)
    n0, n1 = len(exs[0][0]), len(exs[1][0])
    assert ids.shape == labels.shape == (2, max(n0, n1)) and ids.dtype == torch.int64
    assert ids[1, :n1].tolist() == exs[1][0] and (ids[1, n1:] == fmt.pad_id).all()
    assert labels[1, :n1].tolist() == exs[1][1] and (labels[1, n1:] == -100).all()


class _FixedLogits(torch.nn.Module):
    """A 'model' whose logits are a leaf tensor, so we can see which positions get gradient."""

    def __init__(self, B, T, V):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.randn(B, T, V))

    def forward(self, input_ids):
        return self.logits


def test_sft_loss_only_trains_assistant_tokens(fmt):
    from nanoserve.posttrain.chat import build_sft_example, collate
    from nanoserve.posttrain.sft import sft_loss

    ids, labels = collate(
        [build_sft_example(fmt, CONVO), build_sft_example(fmt, CONVO[:3])], fmt.pad_id
    )
    model = _FixedLogits(*ids.shape, 260)
    loss = sft_loss(model, ids, labels)
    keep = labels != -100
    ref = F.cross_entropy(model.logits[keep], labels[keep])
    torch.testing.assert_close(loss, ref)
    loss.backward()
    g = model.logits.grad.abs().sum(-1)
    assert (g[~keep] == 0).all() and (g[keep] > 0).all()


@pytest.mark.timeout(300)
def test_sft_overfits_and_answers_in_format(fmt):
    """Train the tiny model on two conversations; greedy decoding must reproduce the replies
    and stop at <|im_end|>."""
    from nanoserve.model.generate import generate_naive
    from nanoserve.posttrain.chat import build_sft_example, render_chat
    from nanoserve.posttrain.sft import SFTConfig, train_sft

    tok = CharTokenizer()
    data = [("2+2?", "4"), ("say hi", "hi there")]
    convos = [
        [{"role": "user", "content": q}, {"role": "assistant", "content": a}] for q, a in data
    ]
    model = tiny_model(seed=0)
    cfg = SFTConfig(
        lr=3e-3,
        warmup_steps=5,
        epochs=150,
        batch_size=2,
        grad_accum_steps=1,
        dtype="float32",
        max_len=64,
    )
    log = train_sft(model, [build_sft_example(fmt, c) for c in convos], cfg, pad_id=fmt.pad_id)
    assert log[-1]["loss"] < 0.1 * log[0]["loss"]
    model.eval()
    for (_q, a), convo in zip(data, convos, strict=True):
        prompt = torch.tensor([render_chat(fmt, convo[:1], add_generation_prompt=True)])
        out = generate_naive(model, prompt, max_new_tokens=len(a) + 3, eos_token_id=fmt.im_end_id)
        completion = out[0, prompt.shape[1] :].tolist()
        assert fmt.im_end_id in completion, tok.decode(completion)
        assert tok.decode(completion[: completion.index(fmt.im_end_id)]) == a
