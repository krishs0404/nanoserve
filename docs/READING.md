# nanoserve reading list

What to read while building each nanoserve milestone, from the model and pre-training through the inference engine, kernels, post-training, and benchmarks.
Each section lists 3-6 items in the order to read them while you implement. Primary sources come first, plus the single best explainer per topic.
Stanford CS336 (Spring 2025) lectures and assignments sit inside the milestones they match.

## How to use this

- Read the items in order when you start a milestone and tick them off. Every item says what to take from it, so skim anything that does not serve that.
- CS336 handouts work as specs: implement the part they describe in your own code, then compare. Lecture videos are in the [CS336 2025 YouTube playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_). The runnable lecture code is in [stanford-cs336/spring2025-lectures](https://github.com/stanford-cs336/spring2025-lectures). The [course site](https://cs336.stanford.edu/spring2025/) has the schedule.
- The assignment repos' `main` branches now hold the Spring 2026 versions, so the handout links below are pinned to the last Spring 2025 commits.

## M1 Model + HF parity

1. [CS336 Assignment 1 handout (Spring 2025)](https://github.com/stanford-cs336/assignment1-basics/blob/87524b3197297c9504014c9d49e1f1b74e826663/cs336_spring2025_assignment1_basics.pdf) - Section 3 is an exact pre-norm Transformer spec (RMSNorm, RoPE, SwiGLU, causal attention) with shapes, and the generation section covers temperature and top-p sampling.
2. [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) - derive the rotation yourself, then note that HF Llama pairs dimensions as halves (`rotate_half`) rather than interleaved. This matters for parity.
3. [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245) - how n_kv_heads < n_heads shrinks the KV cache, and why you repeat KV heads at attention time.
4. [GLU Variants Improve Transformer (Shazeer)](https://arxiv.org/abs/2002.05202) - the SwiGLU FFN, and why the hidden size is scaled by 2/3 to keep the parameter count fixed.
5. [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) - read Section 3.2 and Table 3 for the exact config you must match (8 KV heads, RoPE theta 500,000, 128K vocab, SwiGLU) and the intra-document attention mask.
6. [HF transformers modeling_llama.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py) - the ground truth for logit-parity tests. The Llama 3 RoPE frequency scaling is `_compute_llama3_parameters` in the sibling `modeling_rope_utils.py`.

## M2 Pre-training

1. [CS336 Assignment 1 handout (Spring 2025)](https://github.com/stanford-cs336/assignment1-basics/blob/87524b3197297c9504014c9d49e1f1b74e826663/cs336_spring2025_assignment1_basics.pdf) - Section 2 covers training your own byte-level BPE (optional). Section 4 covers stable cross-entropy, AdamW, warmup+cosine LR, and gradient clipping. Section 5 covers the np.memmap data loader and checkpointing. Its small runs use TinyStories.
2. [The FineWeb Datasets (Penedo et al.)](https://arxiv.org/abs/2406.17557) - how FineWeb-Edu was filtered, and why it gives a small model more quality per token than raw web text.
3. [CS336 Assignment 4 handout: data filtering (Spring 2025)](https://github.com/stanford-cs336/assignment4-data/blob/4d364a00179ceae07e7d9db404ed403e3019f81e/cs336_spring2025_assignment4_data.pdf) - optional. Covers what HTML extraction, quality/PII filtering, and dedup involve if you ever build data instead of downloading FineWeb-Edu.
4. [Karpathy: Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) - a full 124M run on FineWeb-Edu shards: bf16 autocast, grad accumulation, clipping, the LR schedule, tokens/sec (turn it into MFU with about 6N FLOPs/token), and eval.
5. [Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556) - about 20 tokens per parameter, so roughly 2.5B tokens for your 125M model. Use it to size the run.
6. [CS336 Assignment 3 handout: scaling laws (Spring 2025)](https://github.com/stanford-cs336/assignment3-scaling/blob/74ee3901f6d471b6555a292372435d8e37d618b9/cs336_spring2025_assignment3_scaling.pdf) - fit your own IsoFLOP curve under a fixed compute budget. This is the Chinchilla method in miniature.

## M3 Distributed training

1. [CS336 Lecture 8: Parallelism (executable lecture)](https://cs336.stanford.edu/spring2025-lectures/?trace=var/traces/lecture_08.json) - runnable torch.distributed collectives (all-reduce, reduce-scatter), how to benchmark them, and minimal DP/TP/PP loops you can launch with torchrun.
2. [CS336 Assignment 2 handout: systems (Spring 2025)](https://github.com/stanford-cs336/assignment2-systems/blob/54e4efe904a376c10b8ca706775ed2d8f7e52713/cs336_spring2025_assignment2_systems.pdf) - the spec for naive DDP, then bucketed DDP that overlaps communication with backward, then optimizer-state sharding, with the benchmarks to report.
3. [PyTorch Distributed: Experiences on Accelerating Data Parallel Training (Li et al. 2020)](https://arxiv.org/abs/2006.15704) - why gradient buckets, autograd hooks, and comm/compute overlap give near-linear scaling, and how bucket size trades off.
4. [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) - the memory math for stages 1/2/3. You implement stage 1 (sharded optimizer state).
5. [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277) - stretch goal. Shows how per-unit all-gather and reduce-scatter shard params, grads, and optimizer state.
6. [The Ultra-Scale Playbook (Hugging Face)](https://huggingface.co/spaces/nanotron/ultrascale-playbook) - measured DP/ZeRO/TP scaling with memory and comm math. Use it as the reference for your own scaling-efficiency plot.

## M4 Inference engine

1. [CS336 Lecture 10: Inference (executable lecture)](https://cs336.stanford.edu/spring2025-lectures/?trace=var/traces/lecture_10.json) - the arithmetic intensity of prefill vs decode, KV cache size math, and a first look at continuous batching, paged attention, and speculative sampling.
2. [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu) - iteration-level scheduling, the idea behind continuous batching.
3. [Efficient Memory Management for LLM Serving with PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180) - block tables for the KV cache, near-zero fragmentation, copy-on-write sharing, and preemption by swap or recompute.
4. [Sarathi-Serve: Taming Throughput-Latency Tradeoff](https://arxiv.org/abs/2403.02310) - chunked prefill and stall-free batching, so long prompts don't blow up decode latency.
5. [Aleksa Gordic: Inside vLLM](https://www.aleksagordic.com/blog/vllm) - how a real engine wires together the scheduler, KV block manager, hash-based prefix caching, chunked prefill, preemption, and CUDA graphs. Use it as the blueprint for yours.
6. [Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) - capture and replay to remove CPU launch overhead from decode, plus the static-shape rules that force batch-size buckets.

## M5 Triton kernels

1. [Horace He: Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) - compute vs memory bandwidth vs overhead. This roofline mindset tells you which kernels are worth writing.
2. [CS336 Lecture 6: Kernels, Triton (executable lecture)](https://cs336.stanford.edu/spring2025-lectures/?trace=var/traces/lecture_06.json) - benchmarking and profiling done right, kernel fusion, and Triton GeLU, softmax, and matmul kernels you can run.
3. [Triton tutorial: Layer Normalization](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html) - a fused norm forward and backward. Turn it into your fused RMSNorm.
4. [FlashAttention (Dao et al.)](https://arxiv.org/abs/2205.14135) - tiling plus online softmax, so attention never materializes the N x N matrix.
5. [FlashAttention-2](https://arxiv.org/abs/2307.08691) - the loop order and work partitioning for your Triton forward kernel. The A2 handout (linked in M3) gives a Triton FA2 spec and tests.
6. [Flash-Decoding for long-context inference (Stanford CRFM)](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) - split the KV sequence across blocks and merge with log-sum-exp. This is the split-K trick for your paged decode kernel.

## M6 Speculative decoding + quantization

1. [Fast Inference from Transformers via Speculative Decoding (Leviathan et al.)](https://arxiv.org/abs/2211.17192) - draft-then-verify, and the rejection rule that keeps samples exactly from the target distribution.
2. [Accelerating LLM Decoding with Speculative Sampling (Chen et al.)](https://arxiv.org/abs/2302.01318) - an independent derivation with a clean proof. Check your residual-distribution resampling against it.
3. [Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding) - n-gram drafts taken from the prompt with no draft model. It's the simplest speculator, so build it first.
4. [Lilian Weng: Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/) - a map of quantization (weight-only vs activation, outliers, granularity) before you pick schemes.
5. [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339) - absmax and vector-wise int8 and the activation-outlier problem, which is why weight-only W8A16 is the safe first step.
6. [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) - e4m3 vs e5m2 ranges and special values, plus the scaling your FP8 casts need.

## M7 Tensor parallelism

1. [Andrew Gibiansky: Bringing HPC Techniques to Deep Learning](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/) - ring all-reduce as reduce-scatter plus all-gather, and why its per-GPU bandwidth cost doesn't grow with the number of GPUs.
2. [PyTorch: Writing Distributed Applications](https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html) - point-to-point send/recv and a ring all-reduce built from them. This is exactly your first M7 task.
3. [CS336 Lecture 7: Parallelism basics (slides)](https://github.com/stanford-cs336/spring2025-lectures/blob/4eff81bee0a853217209e163936b264f03572b66/nonexecutable/2025%20Lecture%207%20-%20Parallelism%20basics.pdf) - DP vs TP vs PP trade-offs, and when TP communication starts to dominate.
4. [Megatron-LM: Training Multi-Billion Parameter LMs Using Model Parallelism](https://arxiv.org/abs/1909.08053) - a column-parallel then row-parallel MLP and head-split attention, with just two all-reduces per layer in the forward pass.
5. [How To Scale Your Model: Sharded Matrices and How to Multiply Them](https://jax-ml.github.io/scaling-book/sharding/) - the cost of every collective and sharded matmul, so you can predict TP speedup before you measure it.

## M8 SFT

1. [CS336 Lecture 15: Alignment - SFT/RLHF (slides)](https://github.com/stanford-cs336/spring2025-lectures/blob/61eddac004df975466cff0329b615f2d24230069/nonexecutable/2025%20Lecture%2015%20-%20RLHF%20Alignment.pdf) - what instruction data looks like, what SFT does and doesn't teach, and where RL fits next.
2. [CS336 Assignment 5 handout: alignment (Spring 2025)](https://github.com/stanford-cs336/assignment5-alignment/blob/master/cs336_spring2025_assignment5_alignment.pdf) - a concrete spec for SFT on math reasoning with response-only loss and evaluation. Its GRPO half is for M9.
3. [Hugging Face: Chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating) - how messages render to tokens, special tokens, and `add_generation_prompt`. Training and your engine must render identically.
4. [TRL SFTTrainer docs](https://huggingface.co/docs/trl/sft_trainer) - reference behavior for `completion_only_loss` / `assistant_only_loss` and packing. Check your prompt-token masking against it.
5. [smol-smoltalk dataset](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) - a chat SFT mix built for the 135M/360M SmolLM2 models, so it's sized right for your 125M model.
6. [Training Verifiers to Solve Math Word Problems (GSM8K)](https://arxiv.org/abs/2110.14168) - the dataset and its `#### answer` format, which you'll parse for SFT targets and M9 rewards.

## M9 RL with GRPO

1. [Lilian Weng: Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) - the policy gradient theorem, REINFORCE, baselines, and advantages, the math under everything else here.
2. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) - the clipped surrogate objective you'll reuse inside GRPO.
3. [CS336 Lecture 17: Alignment - RL (executable lecture)](https://cs336.stanford.edu/spring2025-lectures/?trace=var/traces/lecture_17.json) - a minimal policy-gradient loop in code: rewards, baselines/deltas, log-probs, clipped loss, and a KL penalty to a reference model.
4. [DeepSeekMath (introduces GRPO)](https://arxiv.org/abs/2402.03300) - Section 4: group-normalized advantages with no value model, and KL to the reference via an unbiased estimator in the loss.
5. [Nathan Lambert, RLHF Book: Reinforcement Learning (policy gradients)](https://rlhfbook.com/c/06-policy-gradients) - REINFORCE, RLOO, PPO, and GRPO side by side, with implementation details (loss aggregation, KL placement, masking).
6. [DeepSeek-R1](https://arxiv.org/abs/2501.12948) - rule-based accuracy and format rewards at scale. It shows what RL with verifiable rewards does and what behavior to expect.

## M10 Benchmarks + writeup

1. [How To Scale Your Model: All About Rooflines](https://jax-ml.github.io/scaling-book/roofline/) - compute arithmetic intensity and place your kernels and decode steps on a roofline.
2. [Databricks: LLM Inference Performance Engineering Best Practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) - clear definitions of TTFT, TPOT, throughput vs latency, and MBU, and how to report them.
3. [vLLM docs: vllm bench serve](https://docs.vllm.ai/en/stable/cli/bench/serve/) - the baseline harness (dataset, request rate, percentiles). Drive your engine with the same load for a fair comparison.
4. [Simon Boehm: How to Optimize a CUDA Matmul Kernel](https://siboehm.com/articles/22/CUDA-MMM) - a model performance worklog: each optimization, its measured throughput, and why it helped.
5. [llm.c: Reproducing GPT-2 (124M) in 90 minutes for $20](https://github.com/karpathy/llm.c/discussions/481) - a model results writeup: exact config, cost, loss and eval curves, and copy-paste reproduce commands.
6. [Keller Jordan: modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) - a records table with a reproducible script per entry, a good format for logging your speedups as ablations.

## Top 6 must-reads overall

1. [Karpathy: Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) - the whole pre-training loop at your scale, end to end, with every practical trick explained.
2. [Horace He: Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) - the compute/bandwidth/overhead lens you'll use in every milestone from M3 to M10.
3. [How To Scale Your Model (JAX scaling book)](https://jax-ml.github.io/scaling-book/) - one coherent model of FLOPs, memory, and communication for training, parallelism, and inference.
4. [Aleksa Gordic: Inside vLLM](https://www.aleksagordic.com/blog/vllm) - the full design of a modern inference engine, the biggest system you'll build.
5. [FlashAttention-2](https://arxiv.org/abs/2307.08691) - the core kernel idea behind modern training and serving. Implementing it teaches tiling and online softmax for good.
6. [DeepSeekMath (introduces GRPO)](https://arxiv.org/abs/2402.03300) - the exact algorithm for your RL milestone, and why it drops the value model.
