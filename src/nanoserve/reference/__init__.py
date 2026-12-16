"""Reference harness (provided): Hugging Face transformers as the oracle.

    tiny.make_tiny_hf_model   random-init tiny Llama/Qwen2 for fast CPU parity tests
    hf.HFReference            load a real HF model; logits, greedy generations, per-layer hidden states
    compare.compare_logits    max/mean abs error, top-1 / top-k agreement, KL

See scripts/compare_hf.py for the CLI.
"""

from nanoserve.reference.compare import ComparisonReport, compare_logits, compare_tokens

__all__ = ["ComparisonReport", "compare_logits", "compare_tokens"]
