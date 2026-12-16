"""Kernel microbenchmarks (M3): your Triton kernels vs torch, with achieved GB/s and TFLOP/s.

    uv run python scripts/bench_kernels.py --gpu H100-SXM

Fill in the roofline columns once nanoserve.bench.roofline is implemented.
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F

from nanoserve.bench.roofline import GPUS


def do_bench(fn) -> float:
    import triton.testing

    return triton.testing.do_bench(fn)  # ms (median)


def bench_rmsnorm(gpu):
    from nanoserve.kernels.rmsnorm import rmsnorm

    print("\n== rmsnorm ==  (memory-bound: compare GB/s to", gpu.hbm_gbps, "GB/s peak)")
    for M, N in [(1, 2048), (256, 2048), (4096, 4096), (16384, 8192)]:
        x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(N, device="cuda", dtype=torch.bfloat16)
        bytes_ = 2 * x.numel() * x.element_size() + w.numel() * w.element_size()
        t_ref = do_bench(lambda x=x, w=w, N=N: F.rms_norm(x, (N,), w, 1e-6))
        try:
            t = do_bench(lambda x=x, w=w: rmsnorm(x, w, 1e-6))
        except NotImplementedError:
            t = float("nan")
        print(
            f"M={M:6d} N={N:5d}  torch {t_ref * 1e3:8.1f}us {bytes_ / t_ref / 1e6:7.0f}GB/s | ours {t * 1e3:8.1f}us {bytes_ / t / 1e6:7.0f}GB/s"
        )


def bench_flash(gpu):
    from nanoserve.kernels.flash_attention import flash_attention

    print("\n== flash attention fwd (causal) ==  (compare TFLOP/s to", gpu.bf16_tflops, "peak)")
    for B, H, Hkv, T, D in [
        (1, 32, 8, 1024, 64),
        (4, 32, 8, 2048, 64),
        (1, 32, 8, 8192, 64),
        (2, 16, 16, 4096, 128),
    ]:
        q = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, Hkv, T, D, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        flops = 4 * B * H * T * T * D / 2
        t_ref = do_bench(
            lambda q=q, k=k, v=v: F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=True
            )
        )
        try:
            t = do_bench(lambda q=q, k=k, v=v: flash_attention(q, k, v, causal=True))
        except NotImplementedError:
            t = float("nan")
        print(
            f"B={B} H={H} T={T:5d} D={D}  sdpa {flops / t_ref / 1e9:6.1f}TF/s | ours {flops / t / 1e9:6.1f}TF/s"
        )


def bench_decode(gpu):
    from nanoserve.kernels.decode_attention import paged_decode_attention

    print("\n== paged decode attention ==  (memory-bound: KV bytes / time)")
    H, Hkv, D, bs = 32, 8, 64, 16
    for B, S in [(1, 1024), (1, 32768), (32, 2048), (128, 1024)]:
        nb = math.ceil(S / bs)
        kc = torch.randn(B * nb, bs, Hkv, D, device="cuda", dtype=torch.bfloat16)
        vc = torch.randn_like(kc)
        tables = torch.randperm(B * nb, device="cuda", dtype=torch.int32).view(B, nb)
        lens = torch.full((B,), S, device="cuda", dtype=torch.int32)
        q = torch.randn(B, H, D, device="cuda", dtype=torch.bfloat16)
        kv_bytes = 2 * B * S * Hkv * D * 2
        try:
            t = do_bench(
                lambda q=q, kc=kc, vc=vc, tables=tables, lens=lens: paged_decode_attention(
                    q, kc, vc, tables, lens
                )
            )
        except NotImplementedError:
            t = float("nan")
        print(f"B={B:4d} S={S:6d}  ours {t * 1e3:8.1f}us {kv_bytes / t / 1e6:7.0f}GB/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="H100-SXM", choices=GPUS)
    ap.add_argument("--only", choices=["rmsnorm", "flash", "decode"])
    args = ap.parse_args()
    assert torch.cuda.is_available(), "needs a GPU"
    gpu = GPUS[args.gpu]
    print(torch.cuda.get_device_name(), "| roofline ref:", gpu)
    for name, fn in [("rmsnorm", bench_rmsnorm), ("flash", bench_flash), ("decode", bench_decode)]:
        if args.only in (None, name):
            fn(gpu)


if __name__ == "__main__":
    main()
