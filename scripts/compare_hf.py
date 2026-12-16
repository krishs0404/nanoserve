"""Compare nanoserve against Hugging Face transformers on a real checkpoint.

    uv run python scripts/compare_hf.py                                   # Qwen2.5-0.5B, fp32, CPU ok
    uv run python scripts/compare_hf.py --model meta-llama/Llama-3.2-1B --device cuda --dtype bf16
    uv run python scripts/compare_hf.py --layers                          # per-layer hidden-state diff

Prints logit error / top-1 agreement per prompt, then greedy-generation agreement.
"""

from __future__ import annotations

import argparse

import torch

from nanoserve.reference.compare import compare_logits, compare_tokens
from nanoserve.reference.hf import DEFAULT_MODEL, HFReference

PROMPTS = [
    "The capital of France is",
    "def quicksort(arr):\n    ",
    "In 1905, Albert Einstein published",
    "Here is a list of prime numbers: 2, 3, 5,",
]
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="fp32", choices=DTYPES)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument(
        "--layers",
        action="store_true",
        help="also diff hidden states layer by layer (needs Transformer.forward_hidden_states)",
    )
    args = ap.parse_args()
    dtype = DTYPES[args.dtype]

    print(f"loading HF reference {args.model} ({args.dtype}, {args.device})")
    ref = HFReference(args.model, device=args.device, dtype=dtype)

    from nanoserve.model.weights import load_pretrained

    print("loading nanoserve model")
    ours = load_pretrained(args.model, device=args.device, dtype=dtype).eval()

    print("\n== logits ==")
    for prompt, ids in zip(PROMPTS, ref.encode(PROMPTS), strict=True):
        x = torch.tensor([ids], device=args.device)
        with torch.no_grad():
            report = compare_logits(ours(x), ref.logits(x))
        print(f"{prompt[:32]!r:36} {report}")

        if args.layers and hasattr(ours, "forward_hidden_states"):
            # Optional hook: implement Transformer.forward_hidden_states(x) -> list of
            # (B, T, D) tensors [embeddings, after layer 0, ..., after final norm].
            for i, (a, b) in enumerate(
                zip(ours.forward_hidden_states(x), ref.hidden_states(x), strict=False)
            ):
                print(f"    layer {i:2d}: max|Δ| = {(a.float() - b).abs().max().item():.3e}")

    print("\n== greedy generation ==")
    from nanoserve.model.generate import generate_naive

    for prompt, ids in zip(PROMPTS, ref.encode(PROMPTS), strict=True):
        want = ref.greedy(ids, args.max_new_tokens)
        got = generate_naive(ours, torch.tensor([ids], device=args.device), args.max_new_tokens)
        got = got[0, len(ids) :].tolist()
        first = compare_tokens(got, want)
        status = "MATCH" if first == -1 else f"diverges at token {first}"
        print(f"{prompt[:32]!r:36} {status}")
        if first != -1:
            print(
                f"    ours: {ref.tokenizer.decode(got)!r}\n    hf:   {ref.tokenizer.decode(want)!r}"
            )


if __name__ == "__main__":
    main()
