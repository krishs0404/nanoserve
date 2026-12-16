"""nanoserve: a small LLM inference engine, built from scratch.

Package map (each subpackage maps to a milestone in the README):

    config      ModelConfig, parsed from a HF ``config.json``           (infra, done)
    model/      Llama/Qwen2-style transformer, weight loading, sampling (M1, yours)
    engine/     KV cache -> paged KV -> continuous batching scheduler   (M2, yours)
    kernels/    Triton: fused RMSNorm, FlashAttention fwd, decode attn  (M3, yours)
    spec/       speculative decoding: n-gram + draft model              (M4, yours)
    quant/      int8 / FP8 weight quantization                          (M4, yours)
    parallel/   tensor parallel + hand-written all-reduce               (M5, yours)
    bench/      metrics + roofline helpers                              (M6, mixed)
    reference/  HF transformers oracle + comparison utilities           (infra, done)

Everything marked ``raise NotImplementedError`` is yours to write. The test-suite
treats ``NotImplementedError`` as "skipped: not implemented yet", so tests turn
on automatically as you fill things in.
"""

__version__ = "0.1.0"
