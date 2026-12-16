"""Chat format + SFT examples. YOURS (Milestone 8).

ChatML, the format Qwen2.5 uses natively (and the one ``train/tokenizer.py`` adds to GPT-2):

    <|im_start|>system\\nYou are helpful.<|im_end|>\\n<|im_start|>user\\nHi<|im_end|>\\n<|im_start|>assistant\\nHello!<|im_end|>\\n

Loss masking: SFT trains ONLY on what the assistant says. Prompt tokens (system, user,
role headers) get label -100, so the model learns to answer, not to predict the user.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass
class ChatFormat:
    """Tokenizer-agnostic ChatML. Build with ``ChatFormat.from_tokenizer(tok)`` (provided)."""

    encode: Callable[[str], list[int]]
    im_start_id: int
    im_end_id: int
    pad_id: int = 0

    @classmethod
    def from_tokenizer(cls, tok) -> ChatFormat:
        """Works with ``nanoserve.train.tokenizer.load_tokenizer`` / HF tokenizers and
        ``CharTokenizer``. Provided."""

        def encode(s: str) -> list[int]:
            try:
                return tok.encode(s, add_special_tokens=False)
            except TypeError:
                return tok.encode(s)

        pad = getattr(tok, "pad_token_id", None)
        if pad is None:
            pad = getattr(tok, "eos_token_id", None) or 0
        return cls(
            encode=encode,
            im_start_id=tok.convert_tokens_to_ids("<|im_start|>"),
            im_end_id=tok.convert_tokens_to_ids("<|im_end|>"),
            pad_id=pad,
        )


Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": str}


def render_chat(
    fmt: ChatFormat, messages: list[Message], add_generation_prompt: bool = False
) -> list[int]:
    """Token ids for a conversation.

    Each message is ``[im_start] + encode(f"{role}\\n") + encode(content) + [im_end] + encode("\\n")``.
    Encode the header and the content separately: with BPE, encode(a + b) != encode(a) + encode(b),
    and loss masking needs the exact token where the assistant's content starts.
    With ``add_generation_prompt``, append ``[im_start] + encode("assistant\\n")`` (what you
    feed the model at inference so it writes the next assistant turn; stop on im_end).

    Append the special tokens as ids (``fmt.im_start_id``), don't encode them from text:
    tokenizers differ in whether they parse "<|im_start|>" inside a string.
    """
    raise NotImplementedError("M8: render_chat")


def build_sft_example(
    fmt: ChatFormat, messages: list[Message], max_len: int | None = None
) -> tuple[list[int], list[int]]:
    """(input_ids, labels) for next-token training on one conversation.

    Let ``tokens = render_chat(fmt, messages)`` and ``supervised[i]`` be True for the tokens
    of every assistant message's ``content`` AND its closing ``im_end`` (so the model learns
    to stop), False for everything else (role headers, system/user turns, the "\\n" after
    im_end). Then, already shifted for ``cross_entropy(model(input_ids), labels)``:

        input_ids = tokens[:-1]
        labels[t] = tokens[t + 1] if supervised[t + 1] else IGNORE_INDEX

    ``max_len``: truncate ``tokens`` to its first ``max_len + 1`` before shifting (so both
    outputs have length <= max_len).

    Hint: build ``tokens`` and ``supervised`` together, message by message, instead of
    trying to find the assistant spans after the fact.
    """
    raise NotImplementedError("M8: build_sft_example")


def collate(
    examples: list[tuple[list[int], list[int]]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad to the longest example: (input_ids, labels), both (B, T_max) int64.

    Pad input_ids with ``pad_id`` and labels with IGNORE_INDEX. Right padding needs no
    attention mask for a causal model: real tokens never attend to the pads after them.
    """
    raise NotImplementedError("M8: collate")
