"""Tokenize a pre-training corpus into uint16 shards (M2). Glue around YOUR ``tokenize_to_shards``.

    uv run python scripts/prepare_data.py --dataset tinystories --out data/tinystories
    uv run python scripts/prepare_data.py --dataset fineweb-edu --out data/fineweb_edu --max-tokens 2.6e9

Streams from the Hub (nothing is fully downloaded first). FineWeb-Edu uses the
``sample-10BT`` subset; 2.6B tokens is ~2.5B train + val, about 30-60 min of tokenizing on a
16-core box, ~5 GB on disk. Needs ``uv sync --extra train``.
"""

from __future__ import annotations

import argparse
import time

from nanoserve.train.data import tokenize_to_shards
from nanoserve.train.tokenizer import load_tokenizer

DATASETS = {
    "tinystories": dict(path="roneneldan/TinyStories", name=None, split="train"),
    "fineweb-edu": dict(path="HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), default="tinystories")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--max-tokens", type=float, default=float("inf"), help="stop after ~this many tokens"
    )
    ap.add_argument("--shard-tokens", type=float, default=1e8)
    ap.add_argument("--val-tokens", type=float, default=1e7)
    args = ap.parse_args()

    from datasets import load_dataset

    spec = DATASETS[args.dataset]
    ds = load_dataset(spec["path"], name=spec["name"], split=spec["split"], streaming=True)
    tok = load_tokenizer("gpt2", add_chat_tokens=False)
    seen = {"tokens": 0}

    def encode(text: str) -> list[int]:
        ids = tok.encode(text, add_special_tokens=False)
        seen["tokens"] += len(ids) + 1
        return ids

    def docs():
        for row in ds:
            if seen["tokens"] >= args.max_tokens:
                return
            yield row["text"]

    t0 = time.time()
    counts = tokenize_to_shards(
        docs(), encode, tok.eos_token_id, args.out, int(args.shard_tokens), int(args.val_tokens)
    )
    print(f"{counts} in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
