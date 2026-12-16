# nanoserve: training, serving, and post-training a model with my own stack

> Template: fill in as you go. Keep every number reproducible: the exact command, commit, and GPU.

## Setup
- GPUs: <!-- e.g. 8x H100 SXM for pre-training, 1x H100 for serving benchmarks, 1x 4090 for SFT; driver, CUDA, torch, triton versions -->
- Models: my 125M (pre-trained here), Qwen2.5-0.5B, Llama-3.2-1B (bf16)
- Baselines: vLLM <!-- version -->, HF transformers generate(), torch DDP
- Commit: <!-- git sha -->

## 0. Summary
<!-- 5 bullets an interviewer reads first: val loss of my 125M, MFU, DDP scaling efficiency,
throughput vs vLLM, GSM8K base -> SFT -> GRPO -->

## 1. Pre-training (M2)
- Data: FineWeb-Edu sample-10BT, ___B tokens (GPT-2 BPE), ___ val tokens
- Model: 125M Llama-style (D=768, 12 layers, 12 heads / 4 KV heads, SwiGLU 2304, tied embeddings, ctx 1024)
- Recipe: ___ tokens/step, AdamW(0.9, 0.95), wd 0.1, lr 6e-4 -> 6e-5 cosine, warmup ___, bf16, clip 1.0
- Result: final val loss ___ (compare: llm.c GPT-2 124M), ___ tokens/s, MFU ___%, wall-clock ___, cost $___
<!-- plot: train + val loss vs tokens (scripts/plot_curves.py) -->
- What went wrong and how I found it (loss spikes, data bugs, resume): ___

## 2. Distributed training (M3)
| GPUs | tokens/s | scaling efficiency | step time | comm overlap |
|---|---|---|---|---|
| 1 | | 100% | | n/a |
| 2 | | | | |
| 8 | | | | |
- Naive per-param all-reduce vs bucketed + overlapped: ___
- ZeRO-1: optimizer memory per rank ___ GB -> ___ GB
- Bucket size sweep: ___

## 3. Correctness
| check | result |
|---|---|
| fp32 max abs logit error vs HF (Qwen2.5-0.5B / Llama-3.2-1B) | |
| greedy generations identical to HF (n prompts x 64 tokens) | |
| engine (continuous batching, chunked prefill, preemption) == single-request greedy | |
| spec decoding greedy == target greedy; rejection sampling distribution test | |
| TP=2 logits vs TP=1 | |
| own DDP / ZeRO-1 == single-process training (CPU gloo, 2 GPUs NCCL) | |
| exported 125M loads in HF transformers with identical logits | |

## 4. Roofline
- Ridge point of this GPU (bf16): peak FLOP/s / HBM bandwidth = ___ FLOP/byte
- Decode, batch 1: ___ FLOP/byte → memory-bound; ideal tok/s = bandwidth / weight bytes = ___; measured ___ (___% of ideal)
- Batch size where decode becomes compute-bound (short context): ___; at 8K context: ___
- Prefill at 2K tokens: ___ FLOP/byte; measured ___ TFLOP/s (___% of peak)
<!-- plot: attainable vs measured, one point per (phase, batch, context) -->

## 5. Kernels
| kernel | shape | torch | ours | % of roofline |
|---|---|---|---|---|
| fused add+RMSNorm | | GB/s | GB/s | |
| FlashAttention fwd (causal) | | TFLOP/s | TFLOP/s | |
| paged decode attention | | GB/s | GB/s | |

## 6. Serving: nanoserve vs vLLM
- Offline throughput (output tok/s) vs max batch size
- TTFT p50/p99 and TPOT p50/p99 vs request rate (Poisson)
- Chunked prefill on vs off: effect on TPOT p99 under load
<!-- where are we within X% and where not; attribute the gap: kernels, CPU overhead / no CUDA graphs, scheduling, sampling -->

## 7. Speculative decoding
| proposer | k | acceptance rate | mean accepted len | tok/s vs baseline | workload |
|---|---|---|---|---|---|
| n-gram | | | | | summarisation / code-edit (copy-heavy) |
| draft (0.5B → 1.5B/3B) | | | | | chat |

## 8. Quantization
| weights | memory | decode tok/s (bs=1) | decode tok/s (bs=64) | max logit Δ / perplexity |
|---|---|---|---|---|
| bf16 | | | | |
| int8 W8A16 | | | | |
| FP8 e4m3 | | | | |

## 9. Tensor parallel
- TP=2 vs TP=1: decode latency, throughput, all-reduce time per layer (own ring vs NCCL)
- Interconnect: PCIe vs NVLink; bytes per all-reduce = 2(W-1)/W x B x D x 2 bytes

## 10. Post-training (M8, M9)
| model | stage | task | accuracy | mean completion length |
|---|---|---|---|---|
| Qwen2.5-0.5B | base (few-shot) | GSM8K test | | |
| Qwen2.5-0.5B | SFT | GSM8K test | | |
| Qwen2.5-0.5B | SFT + GRPO | GSM8K test | | |
| my 125M | SFT | arithmetic (3-digit) | | |
| my 125M | SFT + GRPO | arithmetic (3-digit) | | |
- GRPO settings: P=___ prompts x G=___, lr ___, eps 0.2, beta ___, ___ steps, ___ GPU-hours
<!-- plots: reward mean, reward std within groups, eval accuracy, completion length, KL vs step -->
- Where the time went in a GRPO step: rollouts ___% (tokens/s of my engine), log-probs ___%, update ___%
- Ablation (KL on/off, token- vs seq-mean): ___
- Reward hacking / failure modes seen: ___

## 11. What I'd do next
