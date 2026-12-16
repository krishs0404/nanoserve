"""Latency / throughput metrics (provided, plumbing)."""

from __future__ import annotations

import statistics
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class RequestTiming:
    arrival: float
    first_token: float
    finish: float
    prompt_tokens: int
    output_tokens: int

    @property
    def ttft(self) -> float:
        return self.first_token - self.arrival

    @property
    def tpot(self) -> float:
        """Time per output token after the first (a.k.a. inter-token latency)."""
        n = self.output_tokens - 1
        return (self.finish - self.first_token) / n if n > 0 else 0.0

    @property
    def e2e(self) -> float:
        return self.finish - self.arrival


@dataclass
class BenchSummary:
    num_requests: int
    duration_s: float
    output_tok_per_s: float
    total_tok_per_s: float
    req_per_s: float
    ttft_ms_p50: float
    ttft_ms_p99: float
    tpot_ms_p50: float
    tpot_ms_p99: float
    e2e_ms_p50: float
    e2e_ms_p99: float

    def to_dict(self) -> dict:
        return asdict(self)

    def pretty(self) -> str:
        return "\n".join(f"{k:>18}: {v:,.2f}" for k, v in self.to_dict().items())


def _pct(xs: list[float], p: float) -> float:
    return float(np.percentile(xs, p)) * 1000 if xs else float("nan")


def summarize(timings: list[RequestTiming], duration_s: float) -> BenchSummary:
    out_tok = sum(t.output_tokens for t in timings)
    tot_tok = out_tok + sum(t.prompt_tokens for t in timings)
    ttft = [t.ttft for t in timings]
    tpot = [t.tpot for t in timings if t.output_tokens > 1]
    e2e = [t.e2e for t in timings]
    return BenchSummary(
        num_requests=len(timings),
        duration_s=duration_s,
        output_tok_per_s=out_tok / duration_s,
        total_tok_per_s=tot_tok / duration_s,
        req_per_s=len(timings) / duration_s,
        ttft_ms_p50=_pct(ttft, 50),
        ttft_ms_p99=_pct(ttft, 99),
        tpot_ms_p50=_pct(tpot, 50),
        tpot_ms_p99=_pct(tpot, 99),
        e2e_ms_p50=_pct(e2e, 50),
        e2e_ms_p99=_pct(e2e, 99),
    )


@contextmanager
def cuda_timer(results: list[float]):
    """Append elapsed ms of the block, measured with CUDA events (falls back to wall clock)."""
    import torch

    if torch.cuda.is_available():
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        torch.cuda.synchronize()
        results.append(start.elapsed_time(end))
    else:
        t0 = time.perf_counter()
        yield
        results.append((time.perf_counter() - t0) * 1000)


def bench_fn(fn, warmup: int = 5, iters: int = 20) -> dict[str, float]:
    """Time a zero-arg callable; returns ms stats. (For kernels prefer triton.testing.do_bench.)"""
    for _ in range(warmup):
        fn()
    times: list[float] = []
    for _ in range(iters):
        with cuda_timer(times):
            fn()
    return {
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "min_ms": min(times),
    }
