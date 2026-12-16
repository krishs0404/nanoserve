"""Tokenizer plumbing (provided).

Pre-training uses the GPT-2 BPE tokenizer. Writing your own byte-level BPE trainer is a
great stretch (CS336 assignment 1 does exactly this); if you do, keep the same interface:
``encode(str) -> list[int]``, ``decode(list[int]) -> str``, ``eos_token_id``.

Chat special tokens for M8 live in the padding slots of the 50304-row embedding
(50257 and 50258), so adding them later does not change the model's shape. They are
untrained until SFT, which is fine: SFT teaches them.
"""

from __future__ import annotations

CHAT_SPECIAL_TOKENS = ["<|im_start|>", "<|im_end|>"]


def load_tokenizer(name: str = "gpt2", add_chat_tokens: bool = True):
    """HF tokenizer with ChatML special tokens added (ids 50257, 50258 for GPT-2).

    For a HF model that already has a chat format (e.g. Qwen2.5 uses the same ChatML
    tokens), pass its repo id: existing tokens are reused, nothing is added.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if add_chat_tokens:
        missing = [t for t in CHAT_SPECIAL_TOKENS if t not in tok.get_vocab()]
        if missing:
            tok.add_special_tokens({"additional_special_tokens": missing})
    return tok


class CharTokenizer:
    """Byte-level toy tokenizer for CPU tests and quick experiments (vocab 256 + specials).

    ids 0..255 are bytes; ``specials`` get ids 256, 257, ... Not used for real runs.
    """

    def __init__(self, specials: tuple[str, ...] = ("<|im_start|>", "<|im_end|>", "<|eot|>")):
        self.specials = {s: 256 + i for i, s in enumerate(specials)}
        self.inv = {v: k for k, v in self.specials.items()}
        self.vocab_size = 256 + len(specials)
        self.eos_token_id = self.specials.get("<|eot|>")

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(text):
            for s, sid in self.specials.items():
                if text.startswith(s, i):
                    out.append(sid)
                    i += len(s)
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids: list[int]) -> str:
        buf, out = bytearray(), []
        for t in ids:
            if t in self.inv:
                out.append(buf.decode("utf-8", errors="replace"))
                buf = bytearray()
                out.append(self.inv[t])
            else:
                buf.append(t)
        out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.specials[token]
