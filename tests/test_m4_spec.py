"""Milestone 4a: speculative decoding. Lossless: outputs/distributions equal the target's."""

from __future__ import annotations

import pytest
import torch

from helpers import build_ours, hf_greedy, random_prompts

pytestmark = pytest.mark.m4


def test_ngram_proposer():
    from nanoserve.spec.ngram import NgramProposer

    p = NgramProposer(k=3, max_n=3, min_n=1)
    #            a  b  c  d  e  ... a  b  c  -> propose d e f? (continuation after earlier "a b c")
    ctx = [1, 2, 3, 4, 5, 6, 9, 9, 1, 2, 3]
    assert p.propose(ctx) == [4, 5, 6]
    assert p.propose([1, 2, 3, 4]) == []  # last token never seen before
    # earlier match whose continuation runs to the end of the context
    assert p.propose([5, 6, 7, 5, 6]) == [7, 5, 6]
    assert p.propose([7, 8, 9, 8]) == [9, 8]  # continuation shorter than k
    assert len(NgramProposer(k=2).propose(ctx)) <= 2


def test_verify_greedy():
    from nanoserve.spec.verify import verify_greedy

    V = 10

    def logits_for(tokens):
        out = torch.full((len(tokens), V), -10.0)
        for i, t in enumerate(tokens):
            out[i, t] = 10.0
        return out

    # target would say 3, 4, 5, 6 (last row = bonus)
    tl = logits_for([3, 4, 5, 6])
    assert verify_greedy(torch.tensor([3, 4, 5]), tl) == [3, 4, 5, 6]  # all accepted + bonus
    assert verify_greedy(torch.tensor([3, 9, 5]), tl) == [3, 4]  # reject at 1, correct token
    assert verify_greedy(torch.tensor([0, 4, 5]), tl) == [3]


def test_rejection_sampling_is_lossless():
    """First emitted token must be distributed exactly as the target's p[0]."""
    from nanoserve.spec.verify import rejection_sample

    V, k, N = 5, 2, 20000
    g = torch.Generator().manual_seed(0)
    p = torch.softmax(torch.randn(k + 1, V, generator=g), -1)
    q = torch.softmax(torch.randn(k, V, generator=g), -1)
    counts = torch.zeros(V)
    lens = []
    for _ in range(N):
        draft = torch.stack([torch.multinomial(q[i], 1, generator=g)[0] for i in range(k)])
        out = rejection_sample(draft, q, p, generator=g)
        assert 1 <= len(out) <= k + 1
        counts[out[0]] += 1
        lens.append(len(out))
    torch.testing.assert_close(counts / N, p[0], atol=0.015, rtol=0)
    # expected acceptance of the first draft token = sum_x min(p, q)
    acc = sum(l > 1 for l in lens) / N
    assert abs(acc - torch.minimum(p[0], q[0]).sum().item()) < 0.02


def test_rejection_sampling_identical_models_accepts_all():
    from nanoserve.spec.verify import rejection_sample

    V, k = 6, 4
    g = torch.Generator().manual_seed(1)
    p = torch.softmax(torch.randn(k + 1, V, generator=g), -1)
    draft = torch.stack([torch.multinomial(p[i], 1, generator=g)[0] for i in range(k)])
    out = rejection_sample(draft, p[:k], p, generator=g)
    assert out[:k] == draft.tolist() and len(out) == k + 1


@pytest.mark.parametrize("proposer_kind", ["ngram", "draft"])
def test_speculative_generate_greedy_is_exact(tiny_llama, proposer_kind):
    from nanoserve.reference.tiny import make_tiny_hf_model
    from nanoserve.spec.draft import DraftModelProposer, speculative_generate
    from nanoserve.spec.ngram import NgramProposer

    hf, cfg = tiny_llama
    target = build_ours(hf, cfg)
    if proposer_kind == "ngram":
        proposer = NgramProposer(k=4)
    else:
        hf_draft, dcfg = make_tiny_hf_model("llama", seed=1, num_hidden_layers=1)
        proposer = DraftModelProposer(build_ours(hf_draft, dcfg), k=4)
    for prompt in random_prompts(3, cfg.vocab_size, seed=5):
        prompt = prompt + prompt  # repetition gives the n-gram proposer something to find
        out, stats = speculative_generate(target, proposer, prompt, max_new_tokens=16)
        assert out == hf_greedy(hf, prompt, 16)
        assert stats["num_target_forwards"] <= 16
        assert 0 <= stats["num_accepted"] <= stats["num_proposed"]


def test_self_draft_accepts_everything(tiny_llama):
    """Target drafting for itself: every proposal accepted, ~max_new/(k+1) target forwards."""
    from nanoserve.spec.draft import DraftModelProposer, speculative_generate

    hf, cfg = tiny_llama
    target = build_ours(hf, cfg)
    out, stats = speculative_generate(
        target, DraftModelProposer(target, k=4), [1, 2, 3], max_new_tokens=20
    )
    assert out == hf_greedy(hf, [1, 2, 3], 20)
    assert stats["num_accepted"] == stats["num_proposed"]
    assert stats["num_target_forwards"] <= 5
