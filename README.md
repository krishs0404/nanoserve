# nanoserve

A small LLM inference engine, built from scratch to learn (and be able to explain) how
production serving stacks like vLLM and SGLang work: a Llama-style model loading real
weights, a paged KV cache, a continuous-batching scheduler with chunked prefill, Triton
kernels, speculative decoding, int8/FP8 weights, tensor parallelism, and benchmarks against
vLLM with a roofline analysis.

**The repo is scaffolding only.** Every module has its signatures, shapes, and hints in
docstrings, with `raise NotImplementedError` where the real code goes. The tests define
"done" for each milestone: they show up as `todo` until you implement what they need, then
switch on by themselves.

```
uv run pytest            # ends with a per-milestone progress table
...
nanoserve milestone progress
milestone                             passed  failed    todo  skipped
M1 model + HF parity                       0       0      17        1
M2 engine (KV, paging, batching)           0       0      23        0
M3 Triton kernels                          0       0       0       34
...
```

## Layout

```
src/nanoserve/
  config.py              ModelConfig parsed from HF config.json (Llama 3.x, Qwen2.x)    [provided]
  model/                 M1: layers.py (RMSNorm, RoPE, GQA attention, SwiGLU), transformer.py,
                             weights.py (safetensors -> your params), sampling.py, generate.py,
                             train.py (optional tiny training run)
  engine/                M2: kv_cache.py -> paged.py (block allocator, slot mapping, paged pool)
                             -> scheduler.py (continuous batching, chunked prefill, preemption)
                             -> engine.py (add_request / step / generate). request.py [provided]
  kernels/               M3: rmsnorm.py, flash_attention.py, decode_attention.py (Triton)
  spec/                  M4: ngram.py, verify.py (greedy + rejection sampling), draft.py
  quant/                 M4: int8.py (W8A16), fp8.py (e4m3)
  parallel/              M5: comm.py (ring all-reduce from send/recv), tp.py (column/row parallel)
  bench/                 M6: metrics.py [provided], roofline.py (GPU table provided, math yours)
  reference/             HF oracle [provided]: tiny random HF models, HFReference, compare_logits
scripts/
  compare_hf.py          your model vs HF on a real checkpoint (logits + greedy generations)
  bench_serving.py       nanoserve vs vLLM vs HF on one synthetic workload -> results/*.json
  bench_kernels.py       Triton kernels vs torch: achieved GB/s and TFLOP/s
  runpod_setup.sh        one-shot GPU box setup
tests/                   test_m1_model.py ... test_m6_roofline.py, test_infra.py
docs/WRITEUP.md          template for the final benchmark + roofline writeup
```

## How the tests work

- **Oracles, not your code.** Model tests compare against tiny random-init HF
  `LlamaForCausalLM` (with Llama 3 RoPE scaling, GQA, tied embeddings) and `Qwen2ForCausalLM`
  (qkv bias) built in milliseconds on CPU, so M1, M2, M4 and M5 all run in CI. Kernels compare
  against `F.scaled_dot_product_attention` / `F.rms_norm`. Speculative decoding must match plain
  greedy output exactly, and rejection sampling is checked statistically.
- `NotImplementedError` → reported as `todo` (skipped). `pytest --strict-impl` makes them failures.
- `@gpu` tests skip without CUDA, `@multigpu` without 2 GPUs.
- `@real_weights` tests download a real checkpoint and run only with
  `NANOSERVE_REAL_WEIGHTS=1` (default `Qwen/Qwen2.5-0.5B`, set `NANOSERVE_MODEL=meta-llama/Llama-3.2-1B` for Llama).
- Select a milestone: `uv run pytest -m m2 -v`. Only what's implemented: `uv run pytest -m m1 -rs`.

## Setup

### Laptop / CPU (M1, M2, M4, M5 all work here)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh    # if you don't have uv
git clone https://github.com/krishs0404/nanoserve && cd nanoserve
uv sync --extra cpu --extra hf
uv run pytest
uv run ruff check . && uv run ruff format .
```

### Cloud GPU (RunPod or similar) for M3, M4 FP8, M5 on real GPUs, M6

```bash
# on the pod, in /workspace (the persistent volume):
bash <(curl -LsSf https://raw.githubusercontent.com/krishs0404/nanoserve/main/scripts/runpod_setup.sh)
# with the vLLM baseline in its own venv:
WITH_VLLM=1 bash scripts/runpod_setup.sh
```

Notes:
- **Which GPU.** Develop on 1x RTX 4090 or L40S (cheap, Ada sm_89, so FP8 works). Do the final
  benchmarks on 1x H100 so your numbers compare with published vLLM ones. M5 needs a 2-GPU pod:
  2x 4090 (PCIe, no NVLink: fine for correctness, and a nice "why is all-reduce slow here"
  talking point) or 2x H100 SXM (NVLink) for real numbers.
- **Template / driver.** Pick a PyTorch template whose host driver supports CUDA 12.8 (RunPod
  lets you filter pods by CUDA version). `uv sync --extra cu128` brings its own torch + triton,
  so the image's preinstalled torch doesn't matter.
- **Persist** `/workspace` with a network volume; the setup script points `UV_CACHE_DIR` and
  `HF_HOME` there so restarts don't re-download wheels or weights.
- **SSH + editor.** Add your public key in RunPod settings, then use "Connect → SSH over exposed
  TCP" with VS Code / Cursor Remote-SSH. Develop locally on CPU, `git push`, `git pull` on the pod.
- **Llama weights are gated.** Accept the license on the HF model page, then `huggingface-cli login`
  on the pod. Qwen2.5 is ungated, which is why it's the default.
- **Stop the pod** when you're not running something. Profile with
  `nsys profile -o prof uv run python scripts/bench_serving.py ...` and `ncu` for kernels (ncu
  needs a pod with profiling permissions, which not all community pods allow).

## Roadmap (about 4 weeks)

Each milestone has a GitHub issue with the full checklist. Rough budget: ~3-4 focused hours a day.

### Week 1: M1, the model (days 1-4) + M2 start (days 5-7)

Goal: your `Transformer` loads Qwen2.5-0.5B and Llama-3.2-1B and matches HF.
- [ ] RMSNorm, RoPE (rotate-half layout, Llama 3 frequency scaling), GQA attention, SwiGLU MLP, decoder block
- [ ] Weight loading from safetensors (name mapping, tied embeddings, meta-device init)
- [ ] Sampling: greedy, temperature, top-k, top-p, per-row temperatures
- [ ] `generate_naive`; `scripts/compare_hf.py` shows max|Δlogits| < 1e-3 in fp32 and identical greedy text
- [ ] `test_m1_model.py` green (+ `NANOSERVE_REAL_WEIGHTS=1` on the GPU box)
- [ ] Optional: train a ~50M model on TinyStories with `model/train.py`, serve it with your own stack later
- [ ] Contiguous `KVCache` + `generate_cached` == `generate_naive`; measure the tok/s jump

### Week 2: M2, the engine

Goal: a continuous-batching engine whose outputs are identical to one-at-a-time greedy.
- [ ] `BlockAllocator`, slot mapping, `PagedKVCache`, `paged_attention_ref`
- [ ] Varlen "flattened batch" forward: prefill chunks and decodes in one model call
- [ ] `Scheduler`: token budget, decode-first, chunked prefill, FCFS admission, recompute preemption
- [ ] `LLMEngine.step/generate`; `test_m2_*.py` green
- [ ] First real numbers with `bench_serving.py --backend nanoserve --attention-backend torch` vs `--backend hf`
- [ ] Stretch: prefix caching with ref-counted blocks; CUDA graphs for decode

### Week 3: M3, Triton kernels (days 1-4) + M4, spec decoding and quantization (days 5-7)

Goal: your kernels replace the torch paths in the engine.
- [ ] Fused RMSNorm (+residual): report GB/s vs peak bandwidth
- [ ] FlashAttention-2 forward (causal, GQA): report TFLOP/s vs SDPA
- [ ] Paged decode attention with split-K (flash-decoding); engine `attention_backend="triton"`
- [ ] N-gram proposer, greedy verification, lossless rejection sampling, draft-model proposer
- [ ] int8 W8A16 (dequant first, then a Triton GEMM), FP8 e4m3 (`torch._scaled_mm` on sm_89+)
- [ ] `test_m3_*` green on GPU, `test_m4_*` green

### Week 4: M5, tensor parallel (days 1-3) + M6, benchmarks and writeup (days 4-7)

Goal: TP=2 works with your own all-reduce; a writeup you can walk an interviewer through.
- [ ] `ring_all_reduce` from isend/irecv (reduce-scatter + all-gather), verify vs `dist.all_reduce`
- [ ] Column/row-parallel layers, `shard_model`; TP=2 logits == TP=1 (gloo on CPU, then NCCL)
- [ ] Roofline math in `bench/roofline.py`; `test_m6_roofline.py` green
- [ ] Benchmarks vs vLLM on one H100: throughput vs batch, TTFT/TPOT vs request rate, chunked prefill on/off, spec decoding on/off, int8/FP8 vs bf16
- [ ] `docs/WRITEUP.md`: where you're within X% of vLLM, where you're not, and why (with the roofline plots)

## Interview angle

For every milestone, be able to answer without notes: what is the bottleneck (compute, memory
bandwidth, launch overhead, scheduling), what number proves it, and what the next optimization
would be. The writeup template in `docs/WRITEUP.md` is organized around those questions.
