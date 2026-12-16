# nanoserve: benchmarks and roofline analysis

> Template: fill in as you go. Keep every number reproducible: the exact command, commit, and GPU.

## Setup
- GPU: <!-- e.g. 1x H100 SXM 80GB, driver, CUDA, torch, triton versions -->
- Models: Qwen2.5-0.5B, Llama-3.2-1B (bf16)
- Baselines: vLLM <!-- version -->, HF transformers generate()
- Commit: <!-- git sha -->

## 1. Correctness
| check | result |
|---|---|
| fp32 max abs logit error vs HF (Qwen2.5-0.5B / Llama-3.2-1B) | |
| greedy generations identical to HF (n prompts x 64 tokens) | |
| engine (continuous batching, chunked prefill, preemption) == single-request greedy | |
| spec decoding greedy == target greedy; rejection sampling distribution test | |
| TP=2 logits vs TP=1 | |

## 2. Roofline
- Ridge point of this GPU (bf16): peak FLOP/s / HBM bandwidth = ___ FLOP/byte
- Decode, batch 1: ___ FLOP/byte → memory-bound; ideal tok/s = bandwidth / weight bytes = ___; measured ___ (___% of ideal)
- Batch size where decode becomes compute-bound (short context): ___; at 8K context: ___
- Prefill at 2K tokens: ___ FLOP/byte; measured ___ TFLOP/s (___% of peak)
<!-- plot: attainable vs measured, one point per (phase, batch, context) -->

## 3. Kernels
| kernel | shape | torch | ours | % of roofline |
|---|---|---|---|---|
| fused add+RMSNorm | | GB/s | GB/s | |
| FlashAttention fwd (causal) | | TFLOP/s | TFLOP/s | |
| paged decode attention | | GB/s | GB/s | |

## 4. Serving: nanoserve vs vLLM
- Offline throughput (output tok/s) vs max batch size
- TTFT p50/p99 and TPOT p50/p99 vs request rate (Poisson)
- Chunked prefill on vs off: effect on TPOT p99 under load
<!-- where are we within X% and where not; attribute the gap: kernels, CPU overhead / no CUDA graphs, scheduling, sampling -->

## 5. Speculative decoding
| proposer | k | acceptance rate | mean accepted len | tok/s vs baseline | workload |
|---|---|---|---|---|---|
| n-gram | | | | | summarisation / code-edit (copy-heavy) |
| draft (0.5B → 1.5B/3B) | | | | | chat |

## 6. Quantization
| weights | memory | decode tok/s (bs=1) | decode tok/s (bs=64) | max logit Δ / perplexity |
|---|---|---|---|---|
| bf16 | | | | |
| int8 W8A16 | | | | |
| FP8 e4m3 | | | | |

## 7. Tensor parallel
- TP=2 vs TP=1: decode latency, throughput, all-reduce time per layer (own ring vs NCCL)
- Interconnect: PCIe vs NVLink; bytes per all-reduce = 2(W-1)/W x B x D x 2 bytes

## 8. What I'd do next
