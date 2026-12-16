"""Plot training curves from log.jsonl files for the writeup (M2, M8, M9, M10).

    uv run python scripts/plot_curves.py checkpoints/125m/log.jsonl --keys loss val_loss --out results/pretrain.png
    uv run python scripts/plot_curves.py checkpoints/qwen-grpo/log.jsonl --keys reward_mean eval_accuracy completion_len \\
        --out results/grpo.png

One subplot per key; several log files overlay (e.g. an ablation). Needs ``--extra train``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--keys", nargs="+", default=["loss", "val_loss"])
    ap.add_argument("--out", default="results/curves.png")
    ap.add_argument("--smooth", type=int, default=1, help="moving-average window")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(args.keys), figsize=(5 * len(args.keys), 3.5), squeeze=False)
    for path in args.logs:
        rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        for ax, key in zip(axes[0], args.keys, strict=True):
            pts = [(r["step"], r[key]) for r in rows if key in r]
            if not pts:
                continue
            xs, ys = zip(*pts, strict=True)
            w = args.smooth if key not in ("val_loss", "eval_accuracy") else 1
            ys = [
                sum(ys[max(0, i - w + 1) : i + 1]) / len(ys[max(0, i - w + 1) : i + 1])
                for i in range(len(ys))
            ]
            ax.plot(xs, ys, label=Path(path).parent.name)
            ax.set_title(key)
            ax.set_xlabel("step")
    axes[0][0].legend()
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
