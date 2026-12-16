"""RL with GRPO, rollouts from YOUR engine (M9).

    # Qwen2.5-0.5B after SFT, on GSM8K (the main run)
    uv run python scripts/grpo.py --model checkpoints/qwen-sft --task gsm8k --out checkpoints/qwen-grpo
    # your own 125M after SFT, on 3-digit arithmetic
    uv run python scripts/grpo.py --model checkpoints/125m-sft --tokenizer gpt2 --task arithmetic \\
        --lr 5e-6 --max-new-tokens 64 --out checkpoints/125m-grpo

The policy trains in fp32 (bf16 autocast); the engine runs on the SAME module, so each
update is visible to the next rollout with no weight copy. The frozen reference model is a
bf16 copy of the starting checkpoint. Every ``--eval-interval`` steps: greedy accuracy on
``--eval-n`` held-out problems. Writes out/log.jsonl and the final checkpoint to out/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from _common import load_model_and_tokenizer, make_engine, stop_ids
from eval_math import evaluate
from nanoserve.posttrain.chat import ChatFormat, render_chat
from nanoserve.posttrain.data import prompt_messages, rl_problems
from nanoserve.posttrain.grpo import GRPOConfig, engine_generate_fn, train_grpo
from nanoserve.posttrain.rewards import math_reward
from nanoserve.train.pretrain import export_hf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--task", choices=["gsm8k", "arithmetic"], default="gsm8k")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--prompts-per-step", type=int, default=32)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    ap.add_argument("--loss-agg", default="token_mean")
    ap.add_argument("--eval-interval", type=int, default=20)
    ap.add_argument("--eval-n", type=int, default=300)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    policy, tok = load_model_and_tokenizer(args.model, args.tokenizer, args.device, "fp32")
    ref = None
    if args.kl_coef > 0:
        ref, _ = load_model_and_tokenizer(args.model, args.tokenizer, args.device, "bf16")
        ref.eval().requires_grad_(False)
    fmt = ChatFormat.from_tokenizer(tok)
    train_set = rl_problems(args.task, "train")
    eval_set = rl_problems(args.task, "test" if args.task == "gsm8k" else "val", args.eval_n)
    prompts = [
        render_chat(fmt, prompt_messages(p["question"], p["system"]), add_generation_prompt=True)
        for p in train_set
    ]

    engine = make_engine(policy)
    gen = engine_generate_fn(
        engine, args.max_new_tokens, temperature=1.0, stop_token_ids=stop_ids(tok)
    )

    def reward_fn(i: int, completion: list[int]) -> float:
        return math_reward(tok.decode(completion, skip_special_tokens=True), train_set[i]["gold"])

    def eval_fn() -> dict:
        policy.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
            acc, _ = evaluate(engine, tok, eval_set, args.max_new_tokens)
        print(f"eval accuracy {acc:.3f}")
        return {"eval_accuracy": acc}

    cfg = GRPOConfig(steps=args.steps, prompts_per_step=args.prompts_per_step, group_size=args.group_size,
                     max_new_tokens=args.max_new_tokens, lr=args.lr, kl_coef=args.kl_coef,
                     loss_agg=args.loss_agg, eval_interval=args.eval_interval, out_dir=args.out)  # fmt: skip
    log = [{"step": -1, **eval_fn()}]
    log += train_grpo(
        policy, gen, prompts, reward_fn, cfg, pad_id=fmt.pad_id, ref_model=ref, eval_fn=eval_fn
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.jsonl").write_text("".join(json.dumps(l) + "\n" for l in log))
    export_hf(policy, out)
    tok.save_pretrained(out)


if __name__ == "__main__":
    main()
