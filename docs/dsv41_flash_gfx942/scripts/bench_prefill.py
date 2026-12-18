"""Prefill (M = 16384) TP4 dense FP8 linears of DeepSeek-V4.1-Flash on one gfx942 GPU:
sustained per-call time (back-to-back CUDA-graph replays at the 750 W steady state)
with socket power and GFX clock sampled by amd-smi during each run.

Paths (same checkpoint tensor; outputs checked against the FP32 reference first):
  fly_gemm   FlyDSL A8W8 blockscale pf1 256x256 ps1 (sglang S1 _flydsl_gemm()) on
             pre-quantized 1x128 FNUZ activations
  q128       aiter per_1x128 HIP quant (FP32 scales, transpose_scale) [+ F.pad when K % 128]
  s1_full    sglang block128_fnuz_linear = pad + q128 + fly_gemm (what S1 runs)
  tri_gemm   sglang w8a8_block_fp8_matmul_triton [32, 32] (tuned MI300X configs) on
             pre-quantized 1x32 UE8M0 activations
  q32        sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)
  tri_full   sglang triton_w8a8_block_fp8_linear(.., act_scale_ue8m0=True) = q32 + tri_gemm

HIP_VISIBLE_DEVICES=0 python bench_prefill.py --rounds 3 --json ../data/prefill_m16384.json
"""

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


class Layer(torch.nn.Module):
    pass


def sustained(fn, sampler, seconds, target_ms=40.0):
    """Per-call us at steady state: a CUDA graph of back-to-back calls (~target_ms per
    replay) replayed for `seconds`; the first third of the replays is the ramp."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    fn()
    e1.record()
    e1.synchronize()
    one = e0.elapsed_time(e1)
    iters = max(1, min(400, int(target_ms / max(one, 1e-3))))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for _ in range(iters):
            fn()
    torch.cuda.synchronize()
    reps = max(6, int(seconds * 1e3 / (one * iters)))
    evs = [torch.cuda.Event(enable_timing=True) for _ in range(reps + 1)]
    t0 = time.time()
    evs[0].record()
    for r in range(reps):
        g.replay()
        evs[r + 1].record()
    torch.cuda.synchronize()
    t1 = time.time()
    per = sorted(evs[r].elapsed_time(evs[r + 1]) * 1e3 / iters for r in range(reps // 3, reps))
    # the power/clock window: the steady part of the run
    w, mhz, n = sampler.window(t0 + (t1 - t0) / 3, t1)
    del g
    return {"us": per[len(per) // 2], "us_min": per[0], "us_max": per[-1], "iters": iters, "reps": reps, "W": w, "MHz": mhz, "samples": n}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, default=16384)
    p.add_argument("--names", nargs="+", default=list(C.SHAPES))
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--json", required=True)
    a = p.parse_args()

    from sglang.kernels.ops.gemm.fp8_kernel import get_w8a8_block_fp8_configs, w8a8_block_fp8_matmul_triton
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
    from sglang.srt.layers.quantization import mxfp8_block128_gfx942 as b128
    from sglang.srt.layers.quantization.fp8_utils import triton_w8a8_block_fp8_linear

    run_gemm, kname = b128._flydsl_gemm()
    quant128, fp8 = b128._quant_1x128()
    m = a.m
    assert m >= b128._flydsl_min_m()
    gpu = C.physical_gpu()
    setups = {}
    acc = {}
    for name in a.names:
        n, k, _, _ = C.SHAPES[name]
        kp = C.kpad(k)
        q, s = C.checkpoint(n, k)
        f = C.formats(q, s)
        w_ref = C.dequant_ckpt(q, s)
        layer = Layer()
        layer.weight = torch.nn.Parameter(q.clone(), requires_grad=False)
        layer.weight_scale_inv = torch.nn.Parameter(s.clone(), requires_grad=False)
        b128.convert_layer_to_block128_fnuz(layer)
        assert torch.equal(layer.weight.view(torch.uint8), f["s1_w"].view(torch.uint8))
        x = torch.randn((m, k), device="cuda").to(torch.bfloat16)
        xp = F.pad(x, (0, kp - k)) if kp != k else x
        xq, xs = quant128(xp, quant_dtype=fp8, transpose_scale=True)
        xs = xs.view(-1).view(kp // 128, m)
        out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        tq, ts = sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)
        cfgs = get_w8a8_block_fp8_configs(n, k, 32, 32)
        tri_cfg = cfgs[min(cfgs, key=lambda v: abs(v - m))] if cfgs else None
        wb, sb = f["tri_b_w"], f["tri_b_s"]
        paths = {
            "fly_gemm": lambda xq=xq, w=f["s1_w"], xs=xs, ws=f["s1_s"], out=out: run_gemm(xq, w, xs, ws, out, kname, preshuffle_b=True),
            "q128": (lambda xp=xp: quant128(xp, quant_dtype=fp8, transpose_scale=True)) if kp == k else (lambda x=x, pad=kp - k: quant128(F.pad(x, (0, pad)), quant_dtype=fp8, transpose_scale=True)),
            "s1_full": lambda layer=layer, x=x: b128.block128_fnuz_linear(layer, x),
            "tri_gemm": lambda tq=tq, ts=ts, wb=wb, sb=sb: w8a8_block_fp8_matmul_triton(tq, wb, ts, sb, [32, 32], output_dtype=torch.bfloat16),
            "q32": lambda x=x: sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True),
            "tri_full": lambda x=x, wb=wb, sb=sb: triton_w8a8_block_fp8_linear(x, wb, [32, 32], sb, act_scale_ue8m0=True),
        }
        # accuracy vs the FP32 reference (BF16 x times the exact checkpoint weight)
        ref = x.float() @ w_ref.t()
        paths["fly_gemm"]()
        o_fly = out.float()
        o_s1 = paths["s1_full"]().float()
        o_tri = paths["tri_full"]().float()
        o_trig = paths["tri_gemm"]().float()
        acc[name] = {
            "fly_rel_l2": C.rel_l2(o_fly, ref), "fly_calc_diff": C.calc_diff(o_fly, ref),
            "s1_full_equals_fly_gemm": bool(torch.equal(o_s1, o_fly)),
            "tri_rel_l2": C.rel_l2(o_tri, ref), "tri_calc_diff": C.calc_diff(o_tri, ref),
            "tri_full_equals_tri_gemm": bool(torch.equal(o_tri, o_trig)),
            "tri_cfg": tri_cfg,
        }
        print(f"{name}: N={n} K={k} M={m} acc {acc[name]}", flush=True)
        del ref, o_fly, o_s1, o_tri, o_trig, w_ref
        setups[name] = (paths, (q, s, f, layer, x, xp, xq, xs, out, tq, ts))
        torch.cuda.empty_cache()

    results = {name: {p: [] for p in setups[name][0]} for name in setups}
    with C.PowerSampler(gpu) as sampler:
        for rnd in range(a.rounds):
            for name, (paths, _) in setups.items():
                for pth, fn in paths.items():
                    r = sustained(fn, sampler, a.seconds if pth not in ("q128", "q32") else a.seconds / 2)
                    results[name][pth].append(r)
                    print(f"round {rnd} {name:13s} {pth:9s} {r['us']:10.1f} us  ({r['us_min']:.1f}-{r['us_max']:.1f}) {r['W']:.0f} W {r['MHz']:.0f} MHz n={r['samples']}", flush=True)
                torch.cuda.synchronize()
    rows = []
    for name, per in results.items():
        n, k, calls_prefill, calls_decode = C.SHAPES[name]
        rows.append({"name": name, "N": n, "K": k, "M": m, "calls_prefill_step": calls_prefill, "accuracy": acc[name], "runs": per})
    json.dump({"gpu": gpu, "kernel": kname, "m": m, "rows": rows}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
