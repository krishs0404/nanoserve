"""Post-training datasets as chat messages (provided plumbing; needs ``--extra train``).

sft_conversations("smol-smoltalk" | "gsm8k" | "arithmetic", split, n)  -> list of message lists
rl_problems("gsm8k" | "arithmetic", split, n)                          -> [{"question", "gold"}]
prompt_messages(question, system)                                       -> messages for a rollout
"""

from __future__ import annotations

from nanoserve.posttrain.rewards import ARITH_SYSTEM, GSM8K_SYSTEM, make_arithmetic_dataset


def prompt_messages(question: str, system: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def _gsm8k(split: str):
    from datasets import load_dataset

    return load_dataset("openai/gsm8k", "main", split=split)


def _gsm8k_solution(answer: str) -> str:
    """GSM8K answers contain calculator annotations like <<3+15=18>>; drop them."""
    import re

    body, final = answer.rsplit("####", 1)
    return re.sub(r"<<[^>]*>>", "", body).strip() + f"\n#### {final.strip()}"


def sft_conversations(
    name: str, split: str = "train", n: int | None = None, seed: int = 0
) -> list[list[dict]]:
    if name == "smol-smoltalk":
        from datasets import load_dataset

        ds = load_dataset("HuggingFaceTB/smol-smoltalk", split=split)
        if n is not None:
            ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
        return [list(row["messages"]) for row in ds]
    if name == "gsm8k":
        ds = _gsm8k(split)
        rows = ds if n is None else ds.select(range(min(n, len(ds))))
        return [
            [
                *prompt_messages(r["question"], GSM8K_SYSTEM),
                {"role": "assistant", "content": _gsm8k_solution(r["answer"])},
            ]
            for r in rows
        ]
    if name == "arithmetic":
        exs = make_arithmetic_dataset(n or 20_000, seed=seed if split == "train" else seed + 1)
        return [
            [
                *prompt_messages(e["question"], ARITH_SYSTEM),
                {"role": "assistant", "content": e["solution"]},
            ]
            for e in exs
        ]
    raise ValueError(name)


def rl_problems(name: str, split: str = "train", n: int | None = None, seed: int = 0) -> list[dict]:
    if name == "gsm8k":
        ds = _gsm8k(split)
        rows = ds if n is None else ds.select(range(min(n, len(ds))))
        return [
            {
                "question": r["question"],
                "gold": r["answer"].rsplit("####", 1)[1].strip(),
                "system": GSM8K_SYSTEM,
            }
            for r in rows
        ]
    if name == "arithmetic":
        # different seed from the SFT set, and 3 digits: harder than what SFT saw
        exs = make_arithmetic_dataset(n or 5_000, seed=seed + 100, max_digits=3)
        return [
            {"question": e["question"], "gold": e["answer"], "system": ARITH_SYSTEM} for e in exs
        ]
    raise ValueError(name)
