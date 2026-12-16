"""Real-checkpoint HF reference (provided)."""

from __future__ import annotations

import torch

DEFAULT_MODEL = (
    "Qwen/Qwen2.5-0.5B"  # ungated; "meta-llama/Llama-3.2-1B" needs an HF token + license click
)


class HFReference:
    def __init__(
        self,
        name_or_path: str = DEFAULT_MODEL,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name_or_path
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                name_or_path, torch_dtype=dtype, attn_implementation="eager"
            )
            .to(device)
            .eval()
        )

    def encode(self, prompts: list[str]) -> list[list[int]]:
        return [self.tokenizer(p)["input_ids"] for p in prompts]

    @torch.inference_mode()
    def logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """(B, T) -> (B, T, V) fp32. No padding: pass equal-length rows or B=1."""
        return self.model(input_ids.to(self.device)).logits.float()

    @torch.inference_mode()
    def hidden_states(self, input_ids: torch.Tensor) -> list[torch.Tensor]:
        """Per-layer residual stream [embeddings, after layer 0, ..., final norm] for bisecting bugs."""
        out = self.model(input_ids.to(self.device), output_hidden_states=True)
        return [h.float() for h in out.hidden_states]

    @torch.inference_mode()
    def greedy(self, input_ids: list[int], max_new_tokens: int) -> list[int]:
        ids = torch.tensor([input_ids], device=self.device)
        out = self.model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
        return out[0, len(input_ids) :].tolist()
