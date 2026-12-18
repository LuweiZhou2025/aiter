"""DSV4.1 TP4 per-rank linears on gfx942, per launch in CUDA-graph replays with cold
weights (copies past the 256 MB MALL), paths interleaved over rounds; median us.

--mode old_new (M > 64): the previous sglang dispatch (b21c2bfdd0: 1x128 quant +
  default CK for M < 8192 or KP < 512, else 1x128 quant + FlyDSL pf1 256x256)
  against aiter.gemm_a16w8_blockscale_bpreshuffle (tuned-CSV dispatch).
--mode split: A16W8 (forced) against 1x128 quant + tuned A8W8 (forced), to check
  the A16W8 M limit.
"""

import argparse
import json
import statistics
from unittest import mock

import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.ops.flydsl.gemm_a16w8_blockscale import run_gemm_a16w8_blockscale
from aiter.ops.flydsl.gemm_a8w8_blockscale import run_gemm_a8w8_blockscale
from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
    kernels_by_name,
)
from aiter.ops.shuffle import shuffle_weight

SHAPES = {
    "wqkv_a": (1792, 5120),
    "wq_b": (8192, 1280),
    "wo_b": (5120, 2048),
    "w13": (1152, 5120),
    "w2": (5120, 576),
    "indexer_wq_b": (4096, 1280),
    "engram_wkv": (25600, 6144),
}
PF1 = "flydsl_blockscale_8w_2x4lds_pf1_256x256x128_F8_F8_B16_ps1"
assert PF1 in kernels_by_name
QUANT = aiter.get_hip_quant(aiter.QuantType.per_1x128)


def make_weight(n, k):
    kp = -(-k // 128) * 128
    w = torch.randn((n, kp), device="cuda") / 10
    w[:, k:] = 0
    s = torch.rand((-(-n // 128), kp // 128), device="cuda") * 1e-3 + 1e-3
    return shuffle_weight(w.to(dtypes.fp8), (16, 16)), s


def old_path(x, wq, ws):
    m, k = x.shape
    n, kp = wq.shape
    xp = F.pad(x, (0, kp - k)) if kp != k else x
    q, xs = QUANT(xp, quant_dtype=dtypes.fp8, transpose_scale=True)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m < 8192 or kp < 512:
        return aiter.gemm_a8w8_blockscale_bpreshuffle_ck(q, wq, xs, ws, out)
    run_gemm_a8w8_blockscale(
        q, wq, xs.view(-1).view(kp // 128, m), ws, out, PF1, preshuffle_b=True
    )
    return out


def new_path(x, wq, ws):
    return aiter.gemm_a16w8_blockscale_bpreshuffle(x, wq, ws)


def a8w8_path(x, wq, ws):
    with mock.patch(
        "aiter.ops.gemm_op_a16w8._a16w8_blockscale_max_m", return_value=0
    ):
        return aiter.gemm_a16w8_blockscale_bpreshuffle(x, wq, ws)


def a16w8_path(x, wq, ws):
    return run_gemm_a16w8_blockscale(x, wq, ws)


def time_paths(paths, launches, reps):
    stream = torch.cuda.Stream()
    graphs = {}
    with torch.cuda.stream(stream):
        for name, calls in paths.items():
            for c in calls:
                c()
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                for i in range(launches):
                    calls[i % len(calls)]()
            graphs[name] = (g, [])
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        for g, ts in graphs.values():
            g.replay()
            e0.record()
            g.replay()
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3 / launches)
    return {name: statistics.median(ts) for name, (_, ts) in graphs.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("old_new", "split"), default="old_new")
    p.add_argument("--ms", type=int, nargs="+", default=None)
    p.add_argument("--names", nargs="+", default=list(SHAPES))
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--fresh-x", action="store_true",
                   help="rewrite X (a copy kernel) before every launch")  # fmt: skip
    p.add_argument("--json", default=None)
    a = p.parse_args()
    if a.mode == "old_new":
        paths = {"old": old_path, "new": new_path}
        ms = a.ms or [65, 96, 128, 256, 300, 512, 1000, 1024, 2048, 3000, 4096,
                      6000, 8192, 12000, 16384]  # fmt: skip
    else:
        paths = {"a8w8": a8w8_path, "a16w8": a16w8_path}
        ms = a.ms or [16, 32, 48, 64, 80, 96, 128]
    first, second = paths
    rows = []
    print(f"{'shape':13s} {'M':>6s} | {first:>9s} {second:>9s} {'speedup':>7s}")
    for name in a.names:
        n, k = SHAPES[name]
        wq, ws = make_weight(n, k)
        copies = max(4, min(256, -(-(1 << 30) // wq.numel())))
        weights = [wq] + [wq.clone() for _ in range(copies - 1)]
        for m in ms:
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            xsrc = x.clone()
            ref = paths[first](x, wq, ws).float()
            got = paths[second](x, wq, ws).float()
            rel = float((got - ref).norm() / ref.norm())
            launches = max(copies, min(4 * copies, 256))
            if m * n * k > 1 << 37:
                launches = copies

            def call(f, w):
                if a.fresh_x:
                    x.copy_(xsrc)
                return f(x, w, ws)

            t = time_paths(
                {
                    p: [lambda w=w, f=f: call(f, w) for w in weights]
                    for p, f in paths.items()
                },
                launches,
                a.reps,
            )
            tflops = 2 * m * n * k / t[second] / 1e6
            rows.append(dict(name=name, N=n, K=k, M=m, rel=rel, tflops=tflops,
                             **{f"{p}_us": t[p] for p in paths}))  # fmt: skip
            print(
                f"{name:13s} {m:6d} | {t[first]:9.2f} {t[second]:9.2f} "
                f"{t[first] / t[second]:6.2f}x  {tflops:6.1f} TFLOPS rel={rel:.1e}",
                flush=True,
            )
        del weights, wq
        torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
