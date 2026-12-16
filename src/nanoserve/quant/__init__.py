"""Milestone 4b: weight-only int8 and FP8 quantization.

Measure for each: weight memory, decode tokens/s (decode is weight-bandwidth
bound, so halving bytes should ~2x it at small batch), and quality (logit
error vs bf16 + perplexity on a small text set via bench/).
"""
