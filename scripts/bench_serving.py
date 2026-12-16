"""Offline serving benchmark: nanoserve vs vLLM vs HF on the same synthetic workload.

    uv run python scripts/bench_serving.py --backend nanoserve --num-prompts 256
    uv run python scripts/bench_serving.py --backend hf --num-prompts 32          # slow baseline
    .venv-vllm/bin/python scripts/bench_serving.py --backend vllm --num-prompts 256

Workload: random token prompts with lengths ~U[input_len*(1-r), input_len*(1+r)],
fixed output length (ignore_eos) so all backends do identical work. Requests
either arrive all at once (offline throughput) or by a Poisson process
(--request-rate), which is what exposes TTFT/TPOT trade-offs of chunked prefill.

Results go to results/<backend>_<tag>.json; plot with your own notebook for the writeup.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from nanoserve.bench.metrics import RequestTiming, summarize


def make_workload(
    n: int, input_len: int, output_len: int, range_ratio: float, vocab: int, seed: int
):
    rng = random.Random(seed)
    lo, hi = int(input_len * (1 - range_ratio)), int(input_len * (1 + range_ratio))
    prompts = [
        [rng.randrange(100, vocab - 100) for _ in range(rng.randint(max(lo, 1), max(hi, 1)))]
        for _ in range(n)
    ]
    return prompts, [output_len] * n


def arrival_times(n: int, rate: float | None, seed: int) -> list[float]:
    if not rate:
        return [0.0] * n
    rng = random.Random(seed + 1)
    t, out = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append(t)
    return out


# ------------------------------------------------------------------ backends


def run_nanoserve(args, prompts, out_lens, arrivals) -> list[RequestTiming]:
    """Drives LLMEngine.step() directly so arrivals can interleave with decoding.

    TODO(M4/M10): this works once LLMEngine exposes per-request timings
    (Sequence.arrival_time / first_token_time / finish_time are already there).
    """
    import torch

    from nanoserve.engine.engine import EngineConfig, LLMEngine
    from nanoserve.engine.request import SamplingParams
    from nanoserve.engine.scheduler import SchedulerConfig
    from nanoserve.model.weights import load_pretrained

    model = load_pretrained(args.model, device="cuda", dtype=torch.bfloat16).eval()
    engine = LLMEngine(
        model,
        EngineConfig(
            scheduler=SchedulerConfig(
                max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens
            ),
            attention_backend=args.attention_backend,
        ),
    )
    t0 = time.perf_counter()
    pending = list(zip(arrivals, prompts, out_lens, strict=True))
    timings: dict[int, dict] = {}
    while pending or engine.scheduler.has_unfinished():
        now = time.perf_counter() - t0
        while pending and pending[0][0] <= now:
            _, p, n = pending.pop(0)
            rid = engine.add_request(p, SamplingParams(max_new_tokens=n, ignore_eos=True))
            timings[rid] = dict(arrival=time.perf_counter(), prompt_tokens=len(p))
        for out in engine.step():
            t = timings[out.seq_id]
            t.setdefault("first_token", time.perf_counter())
            if out.finished:
                t["finish"] = time.perf_counter()
                t["output_tokens"] = len(out.token_ids)
    return [RequestTiming(**t) for t in timings.values()]


def run_vllm(args, prompts, out_lens, arrivals) -> list[RequestTiming]:
    """Offline vLLM baseline (all requests at once). For arrival-rate runs use
    `vllm serve` + `vllm bench serve` and copy the numbers into results/."""
    from vllm import LLM, SamplingParams, TokensPrompt

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=False,
    )
    params = [SamplingParams(max_tokens=n, ignore_eos=True, temperature=0.0) for n in out_lens]
    t0 = time.perf_counter()
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], params)
    dur = time.perf_counter() - t0
    timings = []
    for o in outs:
        m = o.metrics  # may be None depending on vLLM version / V1 stats settings
        if m is not None and getattr(m, "first_token_time", None):
            timings.append(
                RequestTiming(
                    m.arrival_time,
                    m.first_token_time,
                    m.finished_time or m.last_token_time,
                    len(o.prompt_token_ids),
                    len(o.outputs[0].token_ids),
                )
            )
        else:
            timings.append(
                RequestTiming(
                    t0, t0 + dur, t0 + dur, len(o.prompt_token_ids), len(o.outputs[0].token_ids)
                )
            )
    return timings


def run_hf(args, prompts, out_lens, arrivals) -> list[RequestTiming]:
    """Naive baseline: HF generate, one request at a time."""
    import torch
    from transformers import AutoModelForCausalLM

    model = (
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    )
    timings = []
    for p, n in zip(prompts, out_lens, strict=True):
        t_arr = time.perf_counter()
        ids = torch.tensor([p], device="cuda")
        with torch.inference_mode():
            model.generate(ids, max_new_tokens=1, min_new_tokens=1, do_sample=False)
            torch.cuda.synchronize()
            t_first = time.perf_counter()
            model.generate(ids, max_new_tokens=n, min_new_tokens=n, do_sample=False)
            torch.cuda.synchronize()
        timings.append(RequestTiming(t_arr, t_first, time.perf_counter(), len(p), n))
    return timings


BACKENDS = {"nanoserve": run_nanoserve, "vllm": run_vllm, "hf": run_hf}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=BACKENDS, default="nanoserve")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--num-prompts", type=int, default=256)
    ap.add_argument("--input-len", type=int, default=512)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--range-ratio", type=float, default=0.5)
    ap.add_argument(
        "--request-rate",
        type=float,
        default=None,
        help="req/s Poisson arrivals; default all at t=0",
    )
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--max-num-batched-tokens", type=int, default=4096)
    ap.add_argument("--attention-backend", default="triton", choices=["torch", "triton"])
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    prompts, out_lens = make_workload(
        args.num_prompts, args.input_len, args.output_len, args.range_ratio, args.vocab, args.seed
    )
    arrivals = arrival_times(args.num_prompts, args.request_rate, args.seed)

    t0 = time.perf_counter()
    timings = BACKENDS[args.backend](args, prompts, out_lens, arrivals)
    summary = summarize(timings, time.perf_counter() - t0)
    print(summary.pretty())

    out = Path("results") / f"{args.backend}_{args.tag or 'default'}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"args": vars(args), "summary": summary.to_dict()}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
