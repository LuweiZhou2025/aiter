"""FP8 blockscale (PR #8765 FlyDSL pf1, S1 weights) vs BF16 hipBLASLt on large GEMMs:
TFLOPS, socket power and GFX clock under sustained load (one gfx942 GPU).

usage: HIP_VISIBLE_DEVICES=7 python bench_fp8_vs_bf16_ideal.py
"""

import os
import re
import subprocess
import time

import torch

from sglang.srt.layers.quantization import mxfp8_block128_gfx942 as b128

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_linears.py")).read().split("def main")[0])


def sustained(fn, seconds=4.0):
    """Enqueue ~seconds of fn via a CUDA graph, sample power/clock mid-run, return (us/call, W, MHz)."""
    per = bench(fn)
    iters = max(1, int(20000 / per))  # ~20 ms per graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    reps = max(1, int(seconds * 1e6 / (per * iters)))
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record()
    time.sleep(seconds / 2)
    gpu = os.environ.get("AMD_SMI_GPU", os.environ.get("HIP_VISIBLE_DEVICES", "0").split(",")[0])
    out = subprocess.run(["amd-smi", "metric", "-g", gpu, "-p", "-c"], capture_output=True, text=True).stdout
    torch.cuda.synchronize()
    us = e0.elapsed_time(e1) * 1000 / (reps * iters)
    power = re.search(r"SOCKET_POWER:\s*([\d.]+)", out)
    clk = re.search(r"GFX_0:\s*CLK:\s*([\d.]+)", out)
    return us, float(power.group(1)) if power else float("nan"), float(clk.group(1)) if clk else float("nan")


def main():
    run_gemm, kernel_name = b128._flydsl_gemm()
    quant, fp8 = b128._quant_1x128()
    print(f"{'M x N x K':>22s} | {'FP8 GEMM TF':>11s} {'W':>5s} {'MHz':>5s} | {'FP8+quant TF':>12s} | {'BF16 TF':>8s} {'W':>5s} {'MHz':>5s} | FP8/BF16")
    for m, n, k in [(16384, 8192, 8192), (8192, 8192, 8192), (16384, 8192, 1280), (16384, 5120, 2048)]:
        q, s = checkpoint(n, k)
        layer = Layer()
        layer.weight = torch.nn.Parameter(q, requires_grad=False)
        layer.weight_scale_inv = torch.nn.Parameter(s, requires_grad=False)
        b128.convert_layer_to_block128_fnuz(layer)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        xq, xs = quant(x, quant_dtype=fp8, transpose_scale=True)
        xs = xs.view(-1).view(k // 128, m)
        out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        w_bf16 = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        flops = 2 * m * n * k
        t8, p8, c8 = sustained(lambda: run_gemm(xq, layer.weight, xs, layer.weight_scale_inv, out, kernel_name, preshuffle_b=True))
        old = b128._flydsl_min_m
        b128._flydsl_min_m = lambda: 0
        t8q = bench(lambda: b128.block128_fnuz_linear(layer, x))
        b128._flydsl_min_m = old
        tb, pb, cb = sustained(lambda: torch.nn.functional.linear(x, w_bf16))
        print(f"{m:6d} x {n:5d} x {k:5d} | {flops / t8 / 1e6:11.0f} {p8:5.0f} {c8:5.0f} | {flops / t8q / 1e6:12.0f} | "
              f"{flops / tb / 1e6:8.0f} {pb:5.0f} {cb:5.0f} | {tb / t8:4.2f}x GEMM, {tb / t8q:4.2f}x with quant", flush=True)


if __name__ == "__main__":
    main()
