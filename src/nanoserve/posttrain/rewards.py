"""Verifiable rewards. Problem generators provided; parsing + reward YOURS (Milestone 9).

The reward is the whole spec of the task in RL with verifiable rewards: if the parser
accepts "the answer is 7 or 8" as 7, the policy will learn to hedge. Keep it strict and
log a few (completion, parsed, gold) triples every eval.
"""

from __future__ import annotations

import random

ARITH_SYSTEM = "Solve the problem. End with: #### <answer>"
GSM8K_SYSTEM = "Solve the math problem step by step. End with: #### <answer>"

# --------------------------------------------------------------------------- provided


def make_arithmetic_problem(rng: random.Random, max_digits: int = 2) -> tuple[str, str]:
    """(question, answer) for synthetic integer arithmetic, e.g. ("What is 37 + 4 * 12?", "85").

    Difficulty grows with ``max_digits``; a 125M model after SFT gets 2-digit +/- mostly
    right and multi-step expressions mostly wrong, which is the sweet spot for GRPO
    (rewards that vary within a group).
    """
    ops = ["+", "-", "*"]
    n_ops = rng.randint(1, 2)
    nums = [rng.randint(0, 10**max_digits - 1) for _ in range(n_ops + 1)]
    expr = str(nums[0])
    for i in range(n_ops):
        op = rng.choice(ops)
        b = nums[i + 1] if op != "*" else rng.randint(0, 12)
        expr += f" {op} {b}"
    return f"What is {expr}?", str(eval(expr))  # only ints and + - *: safe


def make_arithmetic_dataset(n: int, seed: int = 0, max_digits: int = 2) -> list[dict]:
    """[{"question", "answer", "solution"}]: "solution" is a short worked answer for SFT."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        q, a = make_arithmetic_problem(rng, max_digits)
        expr = q.removeprefix("What is ").removesuffix("?")
        out.append({"question": q, "answer": a, "solution": f"{expr} = {a}\n#### {a}"})
    return out


# --------------------------------------------------------------------------- yours


def normalize_number(s: str) -> str | None:
    """Canonical string for a number, or None if ``s`` isn't one.

    "1,234" -> "1234", "$5" -> "5", "3.50" -> "3.5", "7." -> "7", "-0" -> "0",
    "12.0" -> "12", " 42 " -> "42", "abc" -> None, "" -> None.
    """
    raise NotImplementedError("M9: normalize_number")


def gsm8k_gold(answer_field: str) -> str:
    """The gold answer from a GSM8K ``answer`` field: the normalized text after the final
    "####" (e.g. "...so she has 18.\\n#### 18" -> "18")."""
    raise NotImplementedError("M9: gsm8k_gold")


def extract_answer(completion: str) -> str | None:
    """The model's final answer, normalized, or None.

    In priority order:
        1. the number after the LAST "####"
        2. the number in the last ``\\boxed{...}``
        3. the number after the last "answer is" (case-insensitive)
    Return None if none of these is present: no fallback to "last number in the text"
    (that rewards rambling, and the format is part of the task).
    """
    raise NotImplementedError("M9: extract_answer")


def math_reward(completion: str, gold: str) -> float:
    """1.0 if ``extract_answer(completion)`` equals ``normalize_number(gold)``, else 0.0."""
    raise NotImplementedError("M9: math_reward")
