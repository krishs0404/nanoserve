"""Supervised fine-tuning with YOUR SFT code (M8).

    # your 125M: chat data + the arithmetic format GRPO will use
    uv run python scripts/sft.py --model checkpoints/125m/hf --tokenizer gpt2 \\
        --data smol-smoltalk arithmetic --n 50000 20000 --lr 1e-4 --out checkpoints/125m-sft
    # Qwen2.5-0.5B base: GSM8K worked solutions ending in "#### <answer>"
    uv run python scripts/sft.py --model Qwen/Qwen2.5-0.5B --data gsm8k --lr 2e-5 --epochs 2 \\
        --out checkpoints/qwen-sft

Writes ``out/log.jsonl`` and an HF-layout checkpoint (``export_hf``) + tokenizer in ``out/``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from _common import load_model_and_tokenizer
from nanoserve.posttrain.chat import ChatFormat, build_sft_example
from nanoserve.posttrain.data import sft_conversations
from nanoserve.posttrain.sft import SFTConfig, train_sft
from nanoserve.train.pretrain import export_hf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--data", nargs="+", default=["gsm8k"])
    ap.add_argument("--n", nargs="+", type=int, default=None, help="examples per dataset")
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum-steps", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model, tok = load_model_and_tokenizer(args.model, args.tokenizer, args.device)
    fmt = ChatFormat.from_tokenizer(tok)
    convos = []
    for i, name in enumerate(args.data):
        convos += sft_conversations(name, "train", args.n[i] if args.n else None)
    random.Random(0).shuffle(convos)
    examples = [build_sft_example(fmt, c, args.max_len) for c in convos]
    examples = [e for e in examples if any(l != -100 for l in e[1])]  # truncated away: skip
    val, train = examples[: args.val], examples[args.val :]
    cfg = SFTConfig(lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
                    grad_accum_steps=args.grad_accum_steps, max_len=args.max_len, out_dir=args.out)  # fmt: skip
    log = train_sft(model, train, cfg, pad_id=fmt.pad_id, val_examples=val)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.jsonl").write_text("".join(json.dumps(l) + "\n" for l in log))
    export_hf(model, out)
    tok.save_pretrained(out)
    print(f"{len(train)} examples, final loss {log[-1]['loss']:.3f} -> {out}")


if __name__ == "__main__":
    main()
