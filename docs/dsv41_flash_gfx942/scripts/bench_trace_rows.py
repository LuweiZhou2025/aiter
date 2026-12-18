"""Section 2 of "DeepSeek-V4-gemm.md" (a MI325X trace), re-timed per kernel on MI300X.

The five dense 32x32-block FP8 rows of each stage that can switch to aiter (shared
expert and the grouped wo_a are left out), both paths on the same checkpoint tensor:

  old  quant: aiter per_group_quant_hip 1x32, then
         M >= 64: dequant (_dequant_group_fp8_kernel) + hipBLASLt BF16 GEMM on the
                  cached BF16 weight: torch F.linear, or the solution that
                  tune_old_bf16.py picked for this GPU (--bf16-solutions)
         M <  64: Triton w8a8_block_fp8_matmul_triton [32, 32] (+ its split-K
                  reduce) with the configs of --triton-configs (default: the
                  trace's MI325X ones; tune_old_triton.py tunes them for this GPU)
       (dequant and Triton GEMM from bozha1115/sglang@dsv41-flash-gfx942)
  new  aiter.gemm_a16w8_blockscale_bpreshuffle: A16W8 up to M = 64, else
       1x128 quant + tuned A8W8

Every kernel is timed alone, per launch in CUDA-graph replays of back-to-back launches,
each launch reading its own weight copy (>= 1 GiB cycled, so weights are cold); "path"
times the whole call the same way. Eager profiler durations are not used: on an idle GPU
they come out up to 2.5x the back-to-back time for few-us kernels.

PYTHONPATH=/tmp/sglang_bozha/python:<aiter>:<flydsl> HIP_VISIBLE_DEVICES=0 \
    python bench_trace_rows.py --json ../data/trace_rows_mi300x_tuned.json \
    --triton-configs ../data/triton_mi300x --triton-device AMD_Instinct_MI300X \
    --bf16-solutions ../data/bf16_mi300x.json
"""

import argparse
import functools
import json
import os
import statistics

import aiter
import sglang.kernels.ops.gemm.fp8_kernel as tri
import torch
import torch.nn.functional as F
from aiter import dtypes
from aiter.ops.quant import per_group_quant_hip
from aiter.ops.shuffle import shuffle_weight
from sglang.kernels.ops.quantization.fp8_kernel import dequant_group_fp8_to_bf16

FN, FNUZ = torch.float8_e4m3fn, torch.float8_e4m3fnuz
STAGES = ("prefill_head", "prefill_tail", "decode")
BF16_SOLUTIONS = {}  # (N, K) -> hipBLASLt solution of the old BF16 GEMM, -1: F.linear

# stage, row, M, N, K, calls per forward (prefill) or step (decode),
# trace us per call on MI325X: GEMM, act quant, dequant or split-K reduce
ROWS = [
    ("prefill_head", "Q-A+KV", 4096, 1792, 5120, 20, (145.05, 23.24, 19.80)),
    ("prefill_head", "Q-B", 4096, 32768, 1280, 20, (626.16, 8.85, 8.14)),
    ("prefill_head", "O-B", 4096, 5120, 8192, 20, (514.89, 31.70, 26.93)),
    ("prefill_head", "Index Q", 4096, 4096, 1280, 6, (81.13, 7.68, 7.02)),
    ("prefill_head", "Engram WKV", 4096, 25600, 6144, 2, (2176.73, 32.30, 20.63)),
    ("prefill_tail", "Q-A+KV", 32, 1792, 5120, 20, (11.83, 4.32, 4.30)),
    ("prefill_tail", "Q-B", 32, 32768, 1280, 20, (23.98, 4.38, 0.0)),
    ("prefill_tail", "O-B", 32, 5120, 8192, 20, (33.49, 4.14, 4.33)),
    ("prefill_tail", "Index Q", 32, 4096, 1280, 10, (9.99, 4.45, 0.0)),
    ("decode", "Q-A+KV", 8, 1792, 5120, 40, (7.79, 4.96, 4.87)),
    ("decode", "Q-B", 8, 8192, 1280, 40, (11.23, 4.88, 0.0)),
    ("decode", "O-B", 8, 5120, 2048, 40, (7.90, 4.92, 5.32)),
    ("decode", "Index Q", 8, 4096, 1280, 16, (5.14, 4.75, 4.88)),
    ("decode", "Engram WKV", 8, 25600, 6144, 2, (74.78, 5.12, 0.0)),
]


def checkpoint(n, k, seed):
    """E4M3FN [N, K] + power-of-two FP32 32x32 scales, block maxima over 7 octaves."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    t = (torch.randn((n, k), device="cuda", generator=g) / 10).view(
        n // 32, 32, k // 32, 32
    )
    t *= torch.exp2(
        torch.randint(
            -3, 4, (n // 32, 1, k // 32, 1), device="cuda", generator=g
        ).float()
    )
    s = torch.exp2(torch.ceil(torch.log2(t.abs().amax(dim=(1, 3)) / 448)))
    return (t / s[:, None, :, None]).to(FN).view(n, k), s


def dequant(q, s):
    n, k = q.shape
    return (q.float().view(n // 32, 32, k // 32, 32) * s[:, None, :, None]).view(n, k)


def to_block128(q, s):
    """sglang convert_ue8m0_block32_to_block128_fnuz (N, K % 128 == 0) + shuffle."""
    n, k = q.shape
    e = torch.frexp(s)[1]  # s = 2^(e - 1)
    top = e.view(n // 128, 4, k // 128, 4).amax(dim=(1, 3))
    f = torch.exp2(
        (e - top.repeat_interleave(4, 0).repeat_interleave(4, 1) - 1).float()
    )
    w = (q.float().view(n // 32, 32, k // 32, 32) * f[:, None, :, None]).view(n, k)
    return shuffle_weight(w.to(FNUZ), (16, 16)), torch.exp2(top.float())


def quant32(x):
    return per_group_quant_hip(x, quant_dtype=dtypes.fp8, group_size=32)


def use_triton_configs(path, device):
    """Point the branch's Triton config lookup at `path` for `device`."""

    @functools.lru_cache
    def get(n, k, block_n, block_k):
        name = (
            f"N={n},K={k},device_name={device},dtype=fp8_w8a8,"
            f"block_shape=[{block_n}, {block_k}].json"
        )
        with open(os.path.join(path, name)) as f:
            return {int(m): c for m, c in json.load(f).items()}

    tri.get_w8a8_block_fp8_configs = get


def quant128(x):
    return per_group_quant_hip(
        x, quant_dtype=dtypes.fp8, group_size=128, transpose_scale=True
    )


def old_gemm(xq, xs, w):
    return tri.w8a8_block_fp8_matmul_triton(
        xq, w[0], xs, w[1], [32, 32], output_dtype=torch.bfloat16
    )


def bf16_gemm(x, w):
    sol = BF16_SOLUTIONS.get(tuple(w.shape), -1)
    if sol < 0:
        return F.linear(x, w)
    return aiter.hipb_mm(x, w.t(), sol, out_dtype=torch.bfloat16)


def old_path(x, w):
    xq, xs = quant32(x)
    if x.shape[0] >= 64:
        return bf16_gemm(dequant_group_fp8_to_bf16(xq, xs), w[0])
    return old_gemm(xq, xs, w)


def new_path(x, w):
    return aiter.gemm_a16w8_blockscale_bpreshuffle(x, w[0], w[1])


def new_gemm(xq, xs, w):
    return aiter.gemm_a8w8_blockscale_bpreshuffle(xq, w[0], xs, w[1], torch.bfloat16)


def time_graphs(fns, launches, reps):
    """Median per-launch us of each fn(i), i < launches, in CUDA-graph replays."""
    stream = torch.cuda.Stream()
    graphs = {}
    for name, fn in fns.items():
        with torch.cuda.stream(stream):  # warm up where aiter keeps per-stream state
            for i in range(launches):
                fn(i)
        torch.cuda.synchronize()
        graphs[name] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[name], stream=stream):
            for i in range(launches):
                fn(i)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = {name: [] for name in graphs}
    for _ in range(reps):
        for name, g in graphs.items():
            g.replay()
            e0.record()
            g.replay()
            e1.record()
            e1.synchronize()
            ts[name].append(e0.elapsed_time(e1) * 1e3 / launches)
    return {name: statistics.median(v) for name, v in ts.items()}


def bench_row(stage, row, m, n, k, calls, trace, reps):
    q, s = checkpoint(n, k, seed=n + k)
    exact = dequant(q, s)
    if m >= 64:
        old_w = (exact.to(torch.bfloat16),)
    else:
        b = q.view(torch.int8).clone()
        b[b == -128] = 0  # the branch's FN -> FNUZ normalization, scale x2
        old_w = (b.view(FNUZ), s * 2)
    new_w = to_block128(q, s)
    x = torch.randn(
        (m, k), device="cuda", generator=torch.Generator("cuda").manual_seed(m)
    ).to(torch.bfloat16)
    ref = x.float() @ exact.t()
    r = {"stage": stage, "row": row, "M": m, "N": n, "K": k, "calls": calls}
    r["trace"] = dict(zip(("gemm", "quant", "dequant_or_reduce"), trace, strict=True))
    r["trace_total"] = sum(trace)
    if m < 64:
        cfgs = tri.get_w8a8_block_fp8_configs(n, k, 32, 32)
        r["old_triton_config"] = cfgs[min(cfgs, key=lambda v: abs(v - m))]
    for name, path, w in (("old", old_path, old_w), ("new", new_path, new_w)):
        out = path(x, w).float()
        r[f"{name}_rel_err"] = float((out - ref).norm() / ref.norm())

    def cycle(w):
        nbytes = sum(t.numel() * t.element_size() for t in w)
        copies = max(calls, -(-(1 << 30) // nbytes))
        return [w] + [tuple(t.clone() for t in w) for _ in range(copies - 1)]

    ow, nw = cycle(old_w), cycle(new_w)
    most = max(len(ow), len(nw))
    launches = most * -(-(16 if m >= 64 else 256) // most)
    xq32, xs32 = quant32(x)
    fns = {
        "old_quant": lambda i: quant32(x),
        "old_path": lambda i: old_path(x, ow[i % len(ow)]),
        "new_path": lambda i: new_path(x, nw[i % len(nw)]),
    }
    if m >= 64:
        xd = dequant_group_fp8_to_bf16(xq32, xs32)
        xq128, xs128 = quant128(x)
        fns["old_dequant"] = lambda i: dequant_group_fp8_to_bf16(xq32, xs32)
        fns["old_gemm"] = lambda i: bf16_gemm(xd, ow[i % len(ow)][0])
        fns["new_quant"] = lambda i: quant128(x)
        fns["new_gemm"] = lambda i: new_gemm(xq128, xs128, nw[i % len(nw)])
    else:
        fns["old_gemm"] = lambda i: old_gemm(xq32, xs32, ow[i % len(ow)])
    t = time_graphs(fns, launches, reps)
    if m < 64:
        t["new_gemm"] = t["new_path"]  # A16W8 is the whole call
    r["us"] = t
    r["copies"] = {"old": len(ow), "new": len(nw), "launches": launches}
    r["old_sum"] = t["old_quant"] + t["old_gemm"] + t.get("old_dequant", 0.0)
    r["new_sum"] = t.get("new_quant", 0.0) + t["new_gemm"]
    old_parts = f"q {t['old_quant']:6.2f} + gemm {t['old_gemm']:7.2f}"
    new_parts = f"a16w8 {t['new_gemm']:6.2f}"
    if m >= 64:
        old_parts += f" + dq {t['old_dequant']:5.2f}"
        new_parts = f"q {t['new_quant']:6.2f} + gemm {t['new_gemm']:7.2f}"
    print(
        f"{stage:12s} {row:10s} M={m:4d} N={n:5d} K={k:4d} "
        f"| MI325X {r['trace_total']:8.2f} "
        f"| old {old_parts} = {r['old_sum']:8.2f} (path {t['old_path']:8.2f}) "
        f"| new {new_parts} = {r['new_sum']:8.2f} (path {t['new_path']:8.2f}) "
        f"| {r['old_sum'] / r['new_sum']:.2f}x "
        f"| rel err old {r['old_rel_err']:.1e} new {r['new_rel_err']:.1e}",
        flush=True,
    )
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=list(STAGES))
    ap.add_argument("--rows", nargs="+", default=None)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--json", required=True)
    ap.add_argument(
        "--triton-configs",
        default=os.path.join(os.path.dirname(tri.__file__), "configs"),
    )
    ap.add_argument("--triton-device", default="AMD_Instinct_MI325X")
    ap.add_argument("--bf16-solutions", default=None, help="tune_old_bf16.py output")
    a = ap.parse_args()
    use_triton_configs(a.triton_configs, a.triton_device)
    if a.bf16_solutions:
        aiter.hipb_create_extension()
        sols = json.load(open(a.bf16_solutions))["solutions"]
        BF16_SOLUTIONS.update(
            {tuple(map(int, nk.split(","))): s for nk, s in sols.items()}
        )

    results = []
    for stage, row, *rest in ROWS:
        if stage in a.stages and (not a.rows or row in a.rows):
            results.append(bench_row(stage, row, *rest, a.reps))
            torch.cuda.empty_cache()

    print("\nper forward (prefill) / step (decode), us:")
    for stage in STAGES:
        rs = [r for r in results if r["stage"] == stage]
        if not rs:
            continue
        tr, o, nw, op, np_ = (
            sum(r["calls"] * f(r) for r in rs)
            for f in (
                lambda r: r["trace_total"],
                lambda r: r["old_sum"],
                lambda r: r["new_sum"],
                lambda r: r["us"]["old_path"],
                lambda r: r["us"]["new_path"],
            )
        )
        print(
            f"{stage:12s} MI325X {tr:9.1f} | old {o:9.1f} (path {op:9.1f}) "
            f"| new {nw:9.1f} (path {np_:9.1f}) "
            f"| {o / nw:.2f}x (path {op / np_:.2f}x)"
        )
    meta = {
        "gpu": torch.cuda.get_device_name(),
        "blas": str(torch.backends.cuda.preferred_blas_library()),
        "torch": torch.__version__,
        "triton_configs": [a.triton_configs, a.triton_device],
        "bf16_solutions": {f"{n},{k}": s for (n, k), s in BF16_SOLUTIONS.items()},
    }
    with open(a.json, "w") as f:
        json.dump({"meta": meta, "rows": results}, f, indent=1)


if __name__ == "__main__":
    main()
