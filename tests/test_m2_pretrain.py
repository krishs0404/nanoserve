"""Milestone 2: pre-training. Everything runs on CPU with the "tiny" preset.

Order to make these pass: data (tokenize_to_shards, get_batch, ShardedTokenLoader) ->
cross_entropy -> AdamW / cosine_lr / clip_grad_norm_ / param_groups -> train_step ->
checkpoints -> export_hf -> train().
"""

from __future__ import annotations

import copy
import itertools
import json
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from helpers import params_close, tiny_model
from nanoserve.train.tokenizer import CharTokenizer

pytestmark = pytest.mark.m2


# --------------------------------------------------------------------------- data


def test_tokenize_to_shards(tmp_path):
    from nanoserve.train.data import list_shards, open_shard, tokenize_to_shards

    tok = CharTokenizer()
    docs = ["hello", "world!!", "", "a longer document here", "xyz"]
    eos = tok.eos_token_id
    stream = [t for d in docs for t in [*tok.encode(d), eos]]
    counts = tokenize_to_shards(iter(docs), tok.encode, eos, tmp_path, shard_tokens=7, val_tokens=5)
    assert counts == {"train": len(stream) - 5, "val": 5}
    assert open_shard(list_shards(tmp_path, "val")[0]).tolist() == stream[:5]
    shards = list_shards(tmp_path, "train")
    rest = stream[5:]
    assert len(shards) == math.ceil(len(rest) / 7)
    for i, path in enumerate(shards):
        assert open_shard(path).tolist() == rest[i * 7 : (i + 1) * 7], path.name


def test_tokenize_to_shards_rejects_ids_over_uint16(tmp_path):
    from nanoserve.train.data import tokenize_to_shards

    with pytest.raises(ValueError):
        tokenize_to_shards(["a"], lambda s: [70_000], 0, tmp_path, shard_tokens=10)


def test_get_batch_shapes_shift_and_coverage():
    from nanoserve.train.data import get_batch

    data = np.arange(20, dtype=np.uint16)
    g = torch.Generator().manual_seed(0)
    x, y = get_batch(data, 4, 8, generator=g)
    assert x.shape == y.shape == (4, 8) and x.dtype == y.dtype == torch.int64
    assert torch.equal(y, x + 1)  # data is arange: the target is the next token
    assert torch.equal(x[:, 1:], x[:, :-1] + 1)  # contiguous windows
    starts = set()
    for _ in range(300):
        x, _ = get_batch(data, 4, 8, generator=g)
        starts.update(x[:, 0].tolist())
    assert starts == set(range(20 - 8))  # every valid start, nothing past the end
    a = get_batch(data, 4, 8, generator=torch.Generator().manual_seed(1))
    b = get_batch(data, 4, 8, generator=torch.Generator().manual_seed(1))
    assert torch.equal(a[0], b[0])


def _write_stream(tmp_path, sizes, split="train"):
    from nanoserve.train.data import write_shard

    stream = np.arange(sum(sizes), dtype=np.uint16)
    off = 0
    for i, n in enumerate(sizes):
        write_shard(tmp_path / f"{split}_{i:06d}.bin", stream[off : off + n])
        off += n
    return torch.from_numpy(stream.astype(np.int64))


def test_sharded_loader_contract(tmp_path):
    from nanoserve.train.data import ShardedTokenLoader

    stream = _write_stream(tmp_path, [50, 30, 45])  # 125 tokens over 3 shards
    B, T, W = 2, 5, 2
    loaders = [ShardedTokenLoader(tmp_path, "train", B, T, rank=r, world_size=W) for r in range(W)]
    pos = 0
    for step in range(9):  # 6 full steps fit (pos + 21 <= 125), then wrap to the start
        if pos + W * B * T + 1 > len(stream):
            pos = 0
        for r, ld in enumerate(loaders):
            x, y = ld.next_batch()
            s = pos + r * B * T
            assert torch.equal(x, stream[s : s + B * T].view(B, T)), (step, r)
            assert torch.equal(y, stream[s + 1 : s + B * T + 1].view(B, T)), (step, r)
        pos += W * B * T
    assert loaders[0].epoch == 1 and loaders[1].epoch == 1


def test_sharded_loader_resume(tmp_path):
    from nanoserve.train.data import ShardedTokenLoader

    _write_stream(tmp_path, [40, 40])
    a = ShardedTokenLoader(tmp_path, "train", 2, 4, rank=1, world_size=2)
    for _ in range(3):
        a.next_batch()
    state = a.state_dict()
    json.dumps(state)  # plain data, goes into the checkpoint
    b = ShardedTokenLoader(tmp_path, "train", 2, 4, rank=1, world_size=2)
    b.load_state_dict(state)
    for _ in range(5):  # including a wrap-around
        xa, ya = a.next_batch()
        xb, yb = b.next_batch()
        assert torch.equal(xa, xb) and torch.equal(ya, yb)


# --------------------------------------------------------------------------- loss


def test_cross_entropy_matches_torch():
    from nanoserve.train.loss import cross_entropy

    g = torch.Generator().manual_seed(0)
    logits = torch.randn(4, 7, 50, generator=g)
    targets = torch.randint(0, 50, (4, 7), generator=g)
    targets[0, :3] = -100
    targets[2, 5] = -100
    ref = F.cross_entropy(logits.view(-1, 50), targets.view(-1), reduction="none").view(4, 7)
    torch.testing.assert_close(
        cross_entropy(logits, targets), F.cross_entropy(logits.view(-1, 50), targets.view(-1))
    )
    torch.testing.assert_close(cross_entropy(logits, targets, reduction="sum"), ref.sum())
    torch.testing.assert_close(cross_entropy(logits, targets, reduction="none"), ref)


def test_cross_entropy_stable_and_edge_cases():
    from nanoserve.train.loss import cross_entropy

    logits = torch.randn(8, 30) * 1e4
    targets = torch.randint(0, 30, (8,))
    out = cross_entropy(logits, targets)
    assert torch.isfinite(out)
    torch.testing.assert_close(out, F.cross_entropy(logits, targets))
    assert cross_entropy(logits, torch.full((8,), -100)).item() == 0.0
    bf = torch.randn(3, 40).bfloat16()
    t = torch.randint(0, 40, (3,))
    out = cross_entropy(bf, t)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, F.cross_entropy(bf.float(), t))


def test_cross_entropy_grad():
    from nanoserve.train.loss import cross_entropy

    a = torch.randn(5, 11, requires_grad=True)
    b = a.detach().clone().requires_grad_()
    t = torch.tensor([1, 2, -100, 4, 10])
    cross_entropy(a, t).backward()
    F.cross_entropy(b, t).backward()
    torch.testing.assert_close(a.grad, b.grad)


# --------------------------------------------------------------------------- optim


def test_adamw_matches_torch():
    from nanoserve.train.optim import AdamW

    torch.manual_seed(0)
    p1 = [torch.randn(5, 3, requires_grad=True), torch.randn(7, requires_grad=True)]
    p2 = [p.detach().clone().requires_grad_() for p in p1]
    kw = dict(lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    ours = AdamW(p1, **kw)
    ref = torch.optim.AdamW(p2, **kw, foreach=False)
    for step in range(25):
        lr = 1e-2 * (0.5 + 0.5 * math.cos(step / 25 * math.pi))
        for opt in (ours, ref):
            for gr in opt.param_groups:
                gr["lr"] = lr
        for a, b in zip(p1, p2, strict=True):
            g = torch.randn_like(a)
            a.grad, b.grad = g.clone(), g.clone()
        ours.step()
        ref.step()
    for a, b in zip(p1, p2, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    st = ours.state[p1[0]]
    assert {"exp_avg", "exp_avg_sq"} <= set(st)


def test_adamw_param_group_weight_decay():
    from nanoserve.train.optim import AdamW

    a = torch.ones(3, requires_grad=True)
    b = torch.ones(3, requires_grad=True)
    opt = AdamW(
        [{"params": [a], "weight_decay": 0.5}, {"params": [b], "weight_decay": 0.0}], lr=0.1
    )
    a.grad, b.grad = torch.zeros(3), torch.zeros(3)
    opt.step()
    torch.testing.assert_close(a, torch.full((3,), 0.95))  # decay only
    torch.testing.assert_close(b, torch.ones(3))


def test_cosine_lr_values():
    from nanoserve.train.optim import cosine_lr

    f = lambda s: cosine_lr(s, max_lr=1.0, min_lr=0.1, warmup_steps=10, total_steps=110)  # noqa: E731
    assert f(0) == pytest.approx(0.1)
    assert f(4) == pytest.approx(0.5)
    assert f(9) == pytest.approx(1.0)
    assert f(10) == pytest.approx(1.0)
    assert f(60) == pytest.approx(0.55)
    assert f(110) == pytest.approx(0.1)
    assert f(500) == pytest.approx(0.1)
    vals = [f(s) for s in range(10, 111)]
    assert all(a >= b for a, b in itertools.pairwise(vals))
    assert cosine_lr(0, 3e-4, 3e-5, 0, 100) == pytest.approx(3e-4)


def test_clip_grad_norm():
    from nanoserve.train.optim import clip_grad_norm_

    torch.manual_seed(0)
    a = [torch.randn(4, 4, requires_grad=True), torch.randn(3, requires_grad=True)]
    b = [p.detach().clone().requires_grad_() for p in a]
    for x, y in zip(a, b, strict=True):
        x.grad = torch.randn_like(x) * 3
        y.grad = x.grad.clone()
    n1 = clip_grad_norm_(a, 1.0)
    n2 = torch.nn.utils.clip_grad_norm_(b, 1.0)
    torch.testing.assert_close(n1, n2)
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x.grad, y.grad)
    before = [x.grad.clone() for x in a]
    clip_grad_norm_(a, 100.0)  # already below: untouched
    for x, g in zip(a, before, strict=True):
        assert torch.equal(x.grad, g)


def test_param_groups_and_param_count():
    from nanoserve.train.configs import count_params, model_config
    from nanoserve.train.optim import param_groups

    model = tiny_model()
    groups = param_groups(model, 0.1)
    decay = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    no_decay = {id(p) for g in groups if g["weight_decay"] == 0 for p in g["params"]}
    named = dict(model.named_parameters())
    assert not decay & no_decay
    assert decay | no_decay == {id(p) for p in named.values()}
    for name, p in named.items():
        is_matmul = p.ndim >= 2 and "embed" not in name
        assert (id(p) in decay) == is_matmul, name
    assert sum(p.numel() for p in named.values()) == count_params(model_config("tiny"))


@pytest.mark.parametrize("preset", ["tinystories-30m", "125m"])
def test_preset_param_counts(preset):
    from nanoserve.model.transformer import Transformer
    from nanoserve.train.configs import count_params, model_config

    cfg = model_config(preset)
    with torch.device("meta"):
        model = Transformer(cfg)
    n = sum(p.numel() for p in model.parameters())  # de-duplicates the tied embedding
    assert n == count_params(cfg)


# --------------------------------------------------------------------------- the step


def _batch(B=8, T=16, seed=0, vocab=260):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (B, T + 1), generator=g)
    return ids[:, :-1], ids[:, 1:]


def test_lm_loss_matches_torch():
    from nanoserve.train.pretrain import lm_loss

    model = tiny_model()
    x, y = _batch()
    with torch.no_grad():
        ref = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        torch.testing.assert_close(lm_loss(model, x, y), ref)


def test_grad_accumulation_equals_big_batch():
    from nanoserve.train.optim import AdamW
    from nanoserve.train.pretrain import train_step

    a = tiny_model(seed=1)
    b = copy.deepcopy(a)
    oa, ob = AdamW(a.parameters(), lr=1e-3), AdamW(b.parameters(), lr=1e-3)
    for step in range(3):
        x, y = _batch(seed=step)
        ra = train_step(a, oa, [(x, y)], lr=1e-3, grad_clip=1.0)
        rb = train_step(
            b, ob, [(x[i : i + 2], y[i : i + 2]) for i in range(0, 8, 2)], lr=1e-3, grad_clip=1.0
        )
        assert ra["loss"] == pytest.approx(rb["loss"], rel=1e-5)
        assert ra["grad_norm"] == pytest.approx(rb["grad_norm"], rel=1e-4)
    params_close(a, b, atol=1e-5)
    assert all(p.grad is None for p in a.parameters())  # zero_grad(set_to_none=True)


def test_train_step_sets_lr_and_clips():
    from nanoserve.train.optim import AdamW
    from nanoserve.train.pretrain import train_step

    model = tiny_model()
    opt = AdamW(model.parameters(), lr=123.0)
    out = train_step(model, opt, [_batch()], lr=5e-4, grad_clip=1e-3)
    assert all(g["lr"] == 5e-4 for g in opt.param_groups) and out["lr"] == 5e-4
    assert out["grad_norm"] > 1e-3  # reports the PRE-clip norm


def test_overfits_one_batch():
    """The classic first check of any training loop: memorize one batch."""
    from nanoserve.train.optim import AdamW, cosine_lr
    from nanoserve.train.pretrain import train_step

    model = tiny_model()
    opt = AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    batch = _batch(B=4, T=32)
    losses = [
        train_step(model, opt, [batch], lr=cosine_lr(s, 1e-2, 1e-3, 10, 150), grad_clip=1.0)["loss"]
        for s in range(150)
    ]
    assert losses[-1] < 0.5, losses[::10]


def test_bf16_autocast_cpu():
    from nanoserve.train.optim import AdamW
    from nanoserve.train.pretrain import train_step

    a = tiny_model()
    b = copy.deepcopy(a)
    batch = _batch()
    ra = train_step(a, AdamW(a.parameters(), lr=1e-3), [batch], lr=1e-3, dtype="float32")
    rb = train_step(b, AdamW(b.parameters(), lr=1e-3), [batch], lr=1e-3, dtype="bfloat16")
    assert math.isfinite(rb["loss"]) and rb["loss"] == pytest.approx(ra["loss"], abs=0.05)
    assert all(p.dtype == torch.float32 for p in b.parameters())  # master weights stay fp32


def test_evaluate_restores_mode():
    from nanoserve.train.pretrain import evaluate, lm_loss

    model = tiny_model().train()
    batches = [_batch(seed=s) for s in range(3)]
    val = evaluate(model, batches)
    assert model.training
    with torch.no_grad():
        ref = sum(lm_loss(model, x, y).item() for x, y in batches) / 3
    assert val == pytest.approx(ref, rel=1e-5)


def test_checkpoint_resume_is_exact(tmp_path):
    from nanoserve.train.optim import AdamW, cosine_lr
    from nanoserve.train.pretrain import load_checkpoint, save_checkpoint, train_step

    def run(model, opt, steps):
        for s in steps:
            train_step(model, opt, [_batch(seed=s)], lr=cosine_lr(s, 1e-3, 1e-4, 2, 10))

    a = tiny_model(seed=0)
    oa = AdamW(a.parameters(), lr=1e-3)
    run(a, oa, range(3))
    save_checkpoint(tmp_path / "ckpt.pt", a, oa, step=3, extra={"loader": {"pos": 7}})
    r1 = torch.rand(3)
    run(a, oa, range(3, 6))

    b = tiny_model(seed=99)
    ob = AdamW(b.parameters(), lr=1e-3)
    step, extra = load_checkpoint(tmp_path / "ckpt.pt", b, ob)
    assert step == 3 and extra["loader"] == {"pos": 7}
    assert torch.equal(torch.rand(3), r1)  # RNG state restored
    run(b, ob, range(3, 6))
    for (n, pa), pb in zip(a.named_parameters(), b.parameters(), strict=True):
        assert torch.equal(pa, pb), n


def test_export_hf_roundtrip(tmp_path):
    """Your checkpoint must load in HF transformers AND your own M1 loader."""
    import transformers

    from nanoserve.model.weights import load_pretrained
    from nanoserve.train.pretrain import export_hf

    model = tiny_model(seed=3).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.02 * torch.randn_like(p))  # norms != 1
    export_hf(model, tmp_path, dtype=torch.float32)
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["architectures"] == ["LlamaForCausalLM"] and cfg["tie_word_embeddings"] is True
    ids = torch.randint(0, 260, (2, 17))
    with torch.no_grad():
        ours = model(ids)
        hf = transformers.LlamaForCausalLM.from_pretrained(
            tmp_path, torch_dtype=torch.float32
        ).eval()
        torch.testing.assert_close(hf(ids).logits, ours, atol=1e-4, rtol=1e-4)
        again = load_pretrained(str(tmp_path), device="cpu", dtype=torch.float32).eval()
        torch.testing.assert_close(again(ids), ours, atol=1e-5, rtol=1e-5)


def test_flops_and_mfu():
    from nanoserve.train.pretrain import flops_per_token, mfu

    assert flops_per_token(100_000_000, 12, 1024, 768) == pytest.approx(6e8 + 12 * 12 * 1024 * 768)
    assert mfu(1e5, 1e9, 1e15) == pytest.approx(0.1)


# --------------------------------------------------------------------------- the loop


def _pattern_shards(path, n_train=40_000, n_val=2_000):
    from nanoserve.train.data import write_shard

    text = b"the cat sat on the mat. " * ((n_train + n_val) // 24 + 1)
    toks = np.frombuffer(text, dtype=np.uint8).astype(np.uint16)
    write_shard(path / "val_000000.bin", toks[:n_val])
    write_shard(path / "train_000000.bin", toks[n_val : n_val + n_train // 2])
    write_shard(path / "train_000001.bin", toks[n_val + n_train // 2 : n_val + n_train])


@pytest.mark.timeout(300)
def test_train_loop_end_to_end(tmp_path):
    from nanoserve.train.pretrain import TrainConfig, train

    data = tmp_path / "data"
    _pattern_shards(data)
    cfg = TrainConfig(
        preset="tiny", data_dir=str(data), out_dir=str(tmp_path / "run"), seq_len=32,
        micro_batch_size=4, grad_accum_steps=2, max_steps=40, warmup_steps=5, max_lr=1e-2,
        min_lr=1e-3, dtype="float32", eval_interval=20, eval_steps=2, ckpt_interval=20,
        log_interval=1, device="cpu",
    )  # fmt: skip
    out = train(cfg)
    assert out["final_step"] == 40
    lines = [json.loads(l) for l in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    train_lines = [l for l in lines if "loss" in l]
    val_lines = [l for l in lines if "val_loss" in l]
    assert train_lines and val_lines
    assert {"step", "loss", "lr", "grad_norm", "tokens_per_sec"} <= set(train_lines[0])
    assert train_lines[-1]["loss"] < 0.5 * train_lines[0]["loss"]
    assert val_lines[-1]["val_loss"] < 2.0  # a repeated sentence is easy
    assert (tmp_path / "run" / "ckpt_latest.pt").exists()
    assert (tmp_path / "run" / "hf" / "config.json").exists()

    cfg.max_steps = 45  # resume from ckpt_latest.pt and continue
    out = train(cfg)
    assert out["final_step"] == 45
    lines = [json.loads(l) for l in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    resumed = [l["step"] for l in lines if "loss" in l][len(train_lines) :]
    assert resumed and min(resumed) >= 40
