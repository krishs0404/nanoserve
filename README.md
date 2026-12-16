# nanoserve

A small LLM stack, built from scratch to learn (and be able to explain) every layer of how
models are trained and served: a Llama-style model, **pre-training** it on FineWeb-Edu with
your own optimizer, data loader and DDP, an **inference engine** like vLLM / SGLang (paged KV
cache, continuous batching with chunked prefill, Triton kernels, speculative decoding,
int8/FP8 weights, tensor parallelism), then **post-training** the same model with SFT and
GRPO, where the RL rollouts come from your own engine. It ends with benchmarks against vLLM, a
roofline analysis, and loss / reward curves.

One model, all your own code:

```
M1 model ──> M2 pre-train (125M, FineWeb-Edu) ──> M3 DDP ──> M4-M7 serve it (engine, kernels,
spec decoding, quant, TP) ──> M8 SFT ──> M9 GRPO (rollouts from your engine) ──> M10 bench + writeup
```

**The repo is scaffolding only.** Every module has its signatures, shapes, and hints in
docstrings, with `raise NotImplementedError` where the real code goes. The tests define
"done" for each milestone: they show up as `todo` until you implement what they need, then
switch on by themselves.

**Reading list:** [docs/READING.md](docs/READING.md) has 3-6 things to read per milestone, in
order (Stanford CS336 lectures and assignments, the key papers, and the best blogs), with a
top-6 at the end.

```
uv run pytest            # ends with a per-milestone progress table
...
nanoserve milestone progress
milestone                             passed  failed    todo  skipped
M1 model + HF parity                       0       0      17        1
M2 pre-training                            0       0      25        0
M3 distributed training (DDP)              0       0      12        1
M4 engine (KV, paging, batching)           0       0      23        0
...
M9 RL (GRPO)                               0       0      35        0
```

## Layout

```
src/nanoserve/
  config.py              ModelConfig parsed from HF config.json (Llama 3.x, Qwen2.x)    [provided]
  model/                 M1: layers.py (RMSNorm, RoPE, GQA attention, SwiGLU), transformer.py,
                             weights.py (safetensors -> your params), sampling.py, generate.py
  train/                 M2: data.py (tokenize -> uint16 shards, sharded resumable loader),
                             loss.py (stable cross-entropy), optim.py (AdamW, warmup+cosine, clipping),
                             pretrain.py (grad accumulation, bf16, checkpoints, HF export, MFU, train())
                         M3: ddp.py (naive -> bucketed + overlapped DDP, ZeRO-1 sharded optimizer)
                             configs.py (tiny / 30M / 125M presets), tokenizer.py   [provided]
  engine/                M4: kv_cache.py -> paged.py (block allocator, slot mapping, paged pool)
                             -> scheduler.py (continuous batching, chunked prefill, preemption)
                             -> engine.py (add_request / step / generate). request.py [provided]
  kernels/               M5: rmsnorm.py, flash_attention.py, decode_attention.py (Triton)
  spec/                  M6: ngram.py, verify.py (greedy + rejection sampling), draft.py
  quant/                 M6: int8.py (W8A16), fp8.py (e4m3)
  parallel/              M7: comm.py (ring all-reduce from send/recv), tp.py (column/row parallel)
  posttrain/             M8: chat.py (ChatML, loss masking, collate), sft.py
                         M9: rewards.py (answer parsing, verifiable rewards), grpo.py (advantages,
                             clipped objective + KL, rollouts via your engine, the RL loop)
                             data.py (smol-smoltalk / GSM8K / arithmetic as chat)   [provided]
  bench/                 M10: metrics.py [provided], roofline.py (GPU table provided, math yours)
  reference/             HF oracle [provided]: tiny random HF models, HFReference, compare_logits
scripts/
  prepare_data.py        TinyStories / FineWeb-Edu -> token shards (M2)
  pretrain.py            pre-train, 1 GPU or `torchrun` with your DDP (M2, M3)
  compare_hf.py          your model vs HF on a real checkpoint (logits + greedy generations)
  bench_serving.py       nanoserve vs vLLM vs HF on one synthetic workload -> results/*.json
  bench_kernels.py       Triton kernels vs torch: achieved GB/s and TFLOP/s
  sft.py, grpo.py        post-training drivers (M8, M9); eval_math.py: GSM8K / arithmetic accuracy
  plot_curves.py         loss / reward curves from log.jsonl for the writeup
  runpod_setup.sh        one-shot GPU box setup
tests/                   test_m1_model.py ... test_m10_roofline.py, test_infra.py
docs/WRITEUP.md          template for the final writeup (training + serving + post-training)
docs/READING.md          reading list per milestone
```

## How the tests work

- **Oracles, not your code.** Model tests compare against tiny random-init HF
  `LlamaForCausalLM` (with Llama 3 RoPE scaling, GQA, tied embeddings) and `Qwen2ForCausalLM`
  (qkv bias) built in milliseconds on CPU. Training tests compare against `torch.optim.AdamW`,
  `F.cross_entropy`, `clip_grad_norm_`, and "one process on the full batch" (grad accumulation,
  DDP, ZeRO-1); your exported checkpoint must load in HF `transformers` with identical logits.
  Kernels compare against `F.scaled_dot_product_attention` / `F.rms_norm`. Speculative decoding
  must match plain greedy output exactly, and rejection sampling is checked statistically.
  GRPO's math is checked against hand-computed values (clipping, aggregation, KL), and a tiny
  end-to-end RL run on CPU must raise the reward.
- Everything except the Triton kernels and FP8 runs on CPU: DDP and TP tests spawn 2-4 gloo
  processes, and "learning" tests (overfit a batch, SFT a reply, GRPO a toy reward) use a
  ~0.1M-param model. So M1-M4 and M6-M9 all run in CI.
- `NotImplementedError` → reported as `todo` (skipped). `pytest --strict-impl` makes them failures.
- `@gpu` tests skip without CUDA, `@multigpu` without 2 GPUs.
- `@real_weights` tests download a real checkpoint and run only with
  `NANOSERVE_REAL_WEIGHTS=1` (default `Qwen/Qwen2.5-0.5B`, set `NANOSERVE_MODEL=meta-llama/Llama-3.2-1B` for Llama).
- Select a milestone: `uv run pytest -m m2 -v`. Only what's implemented: `uv run pytest -m m1 -rs`.

## Setup

### Laptop / CPU (everything but kernels / FP8 works here)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh    # if you don't have uv
git clone https://github.com/krishs0404/nanoserve && cd nanoserve
uv sync --extra cpu --extra hf --extra train       # train = datasets + matplotlib (data prep, plots)
uv run pytest
uv run ruff check . && uv run ruff format .
```

### Cloud GPU (RunPod or similar) for pre-training, M5, M6 FP8, M7 on real GPUs, M9, M10

```bash
# on the pod, in /workspace (the persistent volume):
bash <(curl -LsSf https://raw.githubusercontent.com/krishs0404/nanoserve/main/scripts/runpod_setup.sh)
# with the vLLM baseline in its own venv:
WITH_VLLM=1 bash scripts/runpod_setup.sh
```

Notes:
- **Which GPU.** Develop on 1x RTX 4090 or L40S (cheap, Ada sm_89, so FP8 works). Do the 125M
  pre-training run and the final benchmarks on H100s so your numbers compare with published
  ones. M3 and M7 need a multi-GPU pod: 2x 4090 (PCIe, no NVLink: fine for correctness, and a
  nice "why is all-reduce slow here" talking point) or 2-8x H100 SXM (NVLink) for real numbers.
- **Template / driver.** Pick a PyTorch template whose host driver supports CUDA 12.8 (RunPod
  lets you filter pods by CUDA version). `uv sync --extra cu128` brings its own torch + triton,
  so the image's preinstalled torch doesn't matter.
- **Persist** `/workspace` with a network volume; the setup script points `UV_CACHE_DIR` and
  `HF_HOME` there so restarts don't re-download wheels or weights. Put `data/` and
  `checkpoints/` there too: tokenized FineWeb-Edu is ~5 GB, and checkpoints let a pre-empted
  spot pod resume (`scripts/pretrain.py` resumes by itself).
- **SSH + editor.** Add your public key in RunPod settings, then use "Connect → SSH over exposed
  TCP" with VS Code / Cursor Remote-SSH. Develop locally on CPU, `git push`, `git pull` on the pod.
- **Llama weights are gated.** Accept the license on the HF model page, then `huggingface-cli login`
  on the pod. Qwen2.5 is ungated, which is why it's the default.
- **Stop the pod** when you're not running something. Profile with
  `nsys profile -o prof uv run python scripts/bench_serving.py ...` and `ncu` for kernels (ncu
  needs a pod with profiling permissions, which not all community pods allow).

### What the long runs cost (rough, RunPod-style prices: H100 ~$2.5-3/h, 4090 ~$0.4-0.7/h)

| run | where | time | cost |
|---|---|---|---|
| M2 TinyStories, 30M model (pipeline check) | 1x 4090 (or a laptop, smaller) | 30-60 min | < $1 |
| M2 tokenize FineWeb-Edu, 2.6B tokens | any 16+ core CPU box | 30-60 min | < $1 |
| M2/M3 125M on 2.5B tokens (6ND ≈ 1.8e18 FLOPs) | 1x H100 at 20-40% MFU | 1.5-3 h | $4-9 |
| | 8x H100 with your DDP | 15-30 min | $6-12 |
| | 1x 4090 (overnight) | 8-12 h | $3-7 |
| M3 DDP scaling check (1 vs 2 GPUs, a few hundred steps) | 2x 4090 | 30 min | < $1 |
| M8 SFT: 125M (smol-smoltalk + arithmetic) / Qwen2.5-0.5B (GSM8K) | 1x 4090 | 20-40 min each | ~$1 |
| M9 GRPO: Qwen2.5-0.5B on GSM8K, 200 steps x 256 rollouts | 1x H100 | 3-6 h (your engine's speed decides) | $8-18 |
| M9 GRPO: your 125M on arithmetic | 1x 4090 | 30-60 min | < $1 |

All in, the new training milestones are roughly **$25-50** of GPU time if each big run goes
once or twice. Kick the long runs off and keep building while they go (pre-training during
M4, GRPO overnight).

**Why two models in post-training.** Your 125M trained on 2.5B tokens will score ~0% on
GSM8K, so every group of rollouts gets reward 0, every advantage is 0, and GRPO learns
nothing. So the same SFT and GRPO code runs twice: on your own model with a task it can
partly solve (synthetic 2-3 digit arithmetic, after SFT teaches the format), and on
Qwen2.5-0.5B base (loaded by your M1 loader, served by your M4 engine) for GSM8K, the
benchmark people recognize. Qwen reports roughly 40% few-shot GSM8K for the base model;
the point of the writeup is a clean before/after table, not a record.

## Roadmap (about 7 weeks: Dec 16 → Feb 2)

Each milestone has a GitHub issue with the full checklist and a due date. Rough budget: ~3-4
focused hours a day. Read the milestone's section of [docs/READING.md](docs/READING.md) first.

### M1, the model (Dec 16-19)

Goal: your `Transformer` loads Qwen2.5-0.5B and Llama-3.2-1B and matches HF.
- [ ] RMSNorm, RoPE (rotate-half layout, Llama 3 frequency scaling), GQA attention, SwiGLU MLP, decoder block
- [ ] Weight loading from safetensors (name mapping, tied embeddings, meta-device init)
- [ ] Sampling: greedy, temperature, top-k, top-p, per-row temperatures
- [ ] `generate_naive`; `scripts/compare_hf.py` shows max|Δlogits| < 1e-3 in fp32 and identical greedy text
- [ ] `test_m1_model.py` green (+ `NANOSERVE_REAL_WEIGHTS=1` on the GPU box)

### M2, pre-training (Dec 20-24)

Goal: your own 125M model, trained by your own loop, that your loader and HF both load.
- [ ] `tokenize_to_shards`, `get_batch`, `ShardedTokenLoader` (rank-disjoint, resumable)
- [ ] `cross_entropy`, `AdamW`, `cosine_lr`, `clip_grad_norm_`, `param_groups`
- [ ] `train_step` (grad accumulation, bf16 autocast), `evaluate`, checkpoints that resume bit-exactly
- [ ] `export_hf` (HF Llama layout), `flops_per_token` / `mfu`, `train()` with log.jsonl
- [ ] `test_m2_pretrain.py` green; TinyStories 30M run: coherent stories, loss curve
- [ ] Tokenize FineWeb-Edu (2.6B tokens), start the 125M run; report tokens/s and MFU

### M3, distributed training (Dec 25-28)

Goal: your own DDP gives the same model as one GPU, faster.
- [ ] `broadcast_params`, naive all-reduce DDP, then `assign_buckets` + bucketed DDP overlapped with backward (hooks)
- [ ] `no_sync` for grad accumulation; `train_step` is DDP-aware
- [ ] `ShardedOptimizer` (ZeRO-1); memory per rank before/after
- [ ] `test_m3_ddp.py` green on CPU (gloo) and on 2 GPUs (NCCL)
- [ ] The 125M FineWeb-Edu run on N GPUs with `torchrun`; scaling efficiency 1 → 2 → N GPUs
- [ ] Stretch: FSDP / ZeRO-3 for one layer at a time vs `torch.distributed.fsdp.fully_shard`

### M4, the engine (Dec 29 - Jan 6)

Goal: a continuous-batching engine whose outputs are identical to one-at-a-time greedy.
- [ ] Contiguous `KVCache` + `generate_cached` == `generate_naive`; measure the tok/s jump
- [ ] `BlockAllocator`, slot mapping, `PagedKVCache`, `paged_attention_ref`
- [ ] Varlen "flattened batch" forward: prefill chunks and decodes in one model call
- [ ] `Scheduler`: token budget, decode-first, chunked prefill, FCFS admission, recompute preemption
- [ ] `LLMEngine.step/generate`; `test_m4_*.py` green
- [ ] Serve your own 125M checkpoint from M2/M3
- [ ] First real numbers with `bench_serving.py --backend nanoserve --attention-backend torch` vs `--backend hf`
- [ ] Stretch: prefix caching with ref-counted blocks (GRPO's G copies of a prompt share it); CUDA graphs for decode

### M5, Triton kernels (Jan 7-10)

Goal: your kernels replace the torch paths in the engine.
- [ ] Fused RMSNorm (+residual): report GB/s vs peak bandwidth
- [ ] FlashAttention-2 forward (causal, GQA): report TFLOP/s vs SDPA
- [ ] Paged decode attention with split-K (flash-decoding); engine `attention_backend="triton"`
- [ ] `test_m5_*` green on GPU

### M6, speculative decoding + quantization (Jan 11-13)

- [ ] N-gram proposer, greedy verification, lossless rejection sampling, draft-model proposer
- [ ] int8 W8A16 (dequant first, then a Triton GEMM), FP8 e4m3 (`torch._scaled_mm` on sm_89+)
- [ ] `test_m6_*` green

### M7, tensor parallel (Jan 14-16)

Goal: TP=2 works with your own all-reduce.
- [ ] `ring_all_reduce` from isend/irecv (reduce-scatter + all-gather), verify vs `dist.all_reduce`
- [ ] Column/row-parallel layers, `shard_model`; TP=2 logits == TP=1 (gloo on CPU, then NCCL)
- [ ] Compare with M3: DP all-reduces gradients once per step, TP all-reduces activations twice per layer

### M8, SFT (Jan 17-20)

Goal: your model answers in a chat format, trained only on what the assistant says.
- [ ] `render_chat` (ChatML), `build_sft_example` (labels -100 on everything but assistant replies + `<|im_end|>`), `collate`
- [ ] `sft_loss`, `train_sft` (reuse your AdamW / schedule / clipping)
- [ ] `test_m8_sft.py` green
- [ ] SFT your 125M on smol-smoltalk + arithmetic; SFT Qwen2.5-0.5B on GSM8K
- [ ] `scripts/eval_math.py` before/after SFT (served by your engine)

### M9, RL with GRPO (Jan 21-27)

Goal: reward goes up, accuracy goes up, and you can explain every term of the loss.
- [ ] `normalize_number`, `gsm8k_gold`, `extract_answer`, `math_reward`
- [ ] `group_advantages`, `token_logprobs`, `kl_k3`, `grpo_loss` (clipping, token- vs seq-mean, KL)
- [ ] `generate_rollouts`, `build_batch`, `engine_generate_fn` (rollouts from your engine), `train_grpo`
- [ ] `test_m9_grpo.py` green (the CPU toy run must raise the reward)
- [ ] GRPO Qwen2.5-0.5B-SFT on GSM8K; GRPO your 125M-SFT on arithmetic; eval before/after
- [ ] Ablation: KL on/off or token- vs seq-mean; watch completion length and reward hacking

### M10, benchmarks + writeup (Jan 28 - Feb 2)

Goal: a writeup you can walk an interviewer through, from the first token of training data to TTFT.
- [ ] Roofline math in `bench/roofline.py`; `test_m10_roofline.py` green
- [ ] Benchmarks vs vLLM on one H100: throughput vs batch, TTFT/TPOT vs request rate, chunked prefill on/off, spec decoding on/off, int8/FP8 vs bf16
- [ ] Training section: loss curves (`plot_curves.py`), MFU, DDP scaling, eval before/after SFT and GRPO
- [ ] `docs/WRITEUP.md`: where you're within X% of vLLM, where you're not, and why (with the roofline plots)

## Interview angle

For every milestone, be able to answer without notes: what is the bottleneck (compute, memory
bandwidth, launch overhead, communication, scheduling, or for RL, rollout generation), what
number proves it, and what the next optimization would be. Training adds: why bf16 needs no
loss scaling, why AdamW costs 16 bytes/param with fp32 master weights and what ZeRO shards,
why DDP buckets in reverse order, why GRPO needs no value model, and what breaks when every
completion in a group gets the same reward. The writeup template in `docs/WRITEUP.md` is
organized around those questions.
