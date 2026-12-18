"""Per-call latency of the V4.1 dense FP8 linears on one gfx942 GPU (per-rank TP4 / TP8 shapes).

Paths: Triton 32x32 (previous MXFP8: 1x32 UE8M0 act quant + _w8a8_block_fp8_matmul, uses
the tuned configs in sglang's kernels/ops/gemm/configs if present), S1 (1x128 FP32 act quant
+ PR #8765 FlyDSL pf1 for M >= SGLANG_GFX942_MXFP8_BLOCK128_FLYDSL_MIN_M, else aiter CK
bpreshuffle), BF16 expansion (F.linear / hipBLASLt). Times include the activation quant.

usage: python bench_linears.py [--tp 4 8] [--ms 1 64 512 4096 8192 16384] [--split] [--json out.json]
  --split: also time S1 forced to FlyDSL / CK and the quant kernels alone.
"""

import argparse
import json

import torch

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
from sglang.srt.layers.quantization import mxfp8_block128_gfx942 as b128
from sglang.srt.layers.quantization.fp8_utils import block_quant_dequant, triton_w8a8_block_fp8_linear

SHAPES = {
    4: {
        "wqkv_a": (1792, 5120),
        "wq_b": (8192, 1280),
        "wo_b": (5120, 2048),
        "shared w13": (1152, 5120),
        "shared w2": (5120, 576),
        "indexer wq_b": (4096, 1280),
        "engram wkv": (25600, 6144),
    },
    8: {
        "wqkv_a": (1792, 5120),
        "wq_b": (4096, 1280),
        "wo_b": (5120, 1024),
        "shared w13": (576, 5120),
        "shared w2": (5120, 288),
        "indexer wq_b": (4096, 1280),
        "engram wkv": (25600, 6144),
    },
}


def checkpoint(n, k):
    w = torch.randn((n, k), device="cuda") / 10
    t = w.view(n // 32, 32, k // 32, 32)
    s = torch.exp2(torch.ceil(torch.log2(t.abs().amax(dim=(1, 3)).clamp(min=1e-30) / 448)))
    return (t / s[:, None, :, None]).to(torch.float8_e4m3fn).view(n, k), s


def bench(fn, iters=None):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    if iters is None:
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        iters = max(2, min(50, int(5.0 / max(e0.elapsed_time(e1), 1e-3))))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    g.replay()
    torch.cuda.synchronize()
    e0.record()
    for _ in range(3):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / (3 * iters) * 1000  # us


class Layer(torch.nn.Module):
    pass


def with_min_m(min_m, fn):
    def run():
        old = b128._flydsl_min_m
        b128._flydsl_min_m = lambda: min_m
        try:
            return fn()
        finally:
            b128._flydsl_min_m = old

    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tp", type=int, nargs="+", default=[4, 8])
    p.add_argument("--ms", type=int, nargs="+", default=[1, 64, 512, 4096, 8192, 16384])
    p.add_argument("--split", action="store_true")
    p.add_argument("--json", default=None)
    args = p.parse_args()
    rows, done = [], {}
    quant, fp8 = b128._quant_1x128()
    for tp in args.tp:
        print(f"\n== TP{tp} per-rank shapes ==")
        hdr = f"{'GEMM':13s} {'N':>5s} {'K':>5s} {'M':>6s} | {'Triton':>8s} {'S1':>8s} {'BF16':>8s} |"
        if args.split:
            hdr += f" {'S1 fly':>8s} {'S1 ck':>8s} {'q1x32':>7s} {'q1x128':>7s} |"
        print(hdr + " S1/Tri  S1/BF16  (us)")
        for name, (n, k) in SHAPES[tp].items():
            q, s = checkpoint(n, k)
            # Triton path operates on FNUZ-normalized weights (bytes as-is, scale x2).
            q_fnuz = q.view(torch.int8).clone()
            q_fnuz[q_fnuz == -128] = 0
            q_fnuz = q_fnuz.view(torch.float8_e4m3fnuz)
            s_fnuz = s * 2
            w_bf16 = block_quant_dequant(q_fnuz, s_fnuz, [32, 32], torch.bfloat16)
            layer = Layer()
            layer.weight = torch.nn.Parameter(q, requires_grad=False)
            layer.weight_scale_inv = torch.nn.Parameter(s, requires_grad=False)
            b128.convert_layer_to_block128_fnuz(layer)
            kp = k + layer.block128_fnuz_k_pad
            for m in args.ms:
                if (n, k, m) in done:
                    r = {**done[(n, k, m)], "tp": tp, "name": name}
                else:
                    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                    r = dict(tp=tp, name=name, N=n, K=k, M=m)
                    r["triton"] = bench(lambda: triton_w8a8_block_fp8_linear(x, q_fnuz, [32, 32], s_fnuz, act_scale_ue8m0=True))
                    r["s1"] = bench(lambda: b128.block128_fnuz_linear(layer, x))
                    r["bf16"] = bench(lambda: torch.nn.functional.linear(x, w_bf16))
                    if args.split:
                        r["s1_fly"] = bench(with_min_m(0, lambda: b128.block128_fnuz_linear(layer, x)))
                        r["s1_ck"] = bench(with_min_m(1 << 30, lambda: b128.block128_fnuz_linear(layer, x)))
                        r["q1x32"] = bench(lambda: sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True))
                        xp = torch.nn.functional.pad(x, (0, kp - k))
                        r["q1x128"] = bench(lambda: quant(xp, quant_dtype=fp8, transpose_scale=True))
                    done[(n, k, m)] = r
                    del x
                line = f"{name:13s} {n:5d} {k:5d} {m:6d} | {r['triton']:8.1f} {r['s1']:8.1f} {r['bf16']:8.1f} |"
                if args.split:
                    line += f" {r['s1_fly']:8.1f} {r['s1_ck']:8.1f} {r['q1x32']:7.1f} {r['q1x128']:7.1f} |"
                print(line + f" {r['triton'] / r['s1']:5.2f}x {r['bf16'] / r['s1']:5.2f}x", flush=True)
                rows.append(r)
            del q, s, q_fnuz, s_fnuz, w_bf16, layer
            torch.cuda.empty_cache()
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
