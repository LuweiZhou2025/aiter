"""Achievable FP8 peak of this MI300X under its 750 W cap (for the prefill roofline):
  mfma      MFMA-only kernel (mfma_fp8_peak.hip), no memory traffic
  fly       FlyDSL A8W8 blockscale pf1 256x256 ps1 GEMM (sglang S1 kernel), large square shapes
  hipblaslt torch._scaled_mm E4M3FNUZ, per-tensor scales, BF16 out
Each sustained for --seconds in back-to-back CUDA-graph replays; amd-smi power/clock.

HIP_VISIBLE_DEVICES=7 python peak_fp8.py --json ../data/peak_fp8.json
"""

import argparse
import ctypes
import json
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
from bench_prefill import sustained  # noqa: E402

LIB = "/tmp/a16w8/report02_libmfma_fp8_peak.so"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--json", required=True)
    a = p.parse_args()
    if not os.path.exists(LIB):
        subprocess.run(["hipcc", "-O3", "-std=c++17", "--offload-arch=gfx942", "-shared", "-fPIC", "-o", LIB, os.path.join(HERE, "mfma_fp8_peak.hip")], check=True)
    lib = ctypes.CDLL(LIB)
    lib.mfma_fp8_launch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulonglong, ctypes.c_void_p]

    from sglang.srt.layers.quantization import mxfp8_block128_gfx942 as b128

    run_gemm, kname = b128._flydsl_gemm()
    quant128, fp8 = b128._quant_1x128()
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    sink = torch.empty(cus * 4 * 512, dtype=torch.float32, device="cuda")
    grid, block, iters = cus * 2, 512, 50000
    mfma_flop = grid * (block // 64) * iters * 4 * 32768

    def mfma():
        rc = lib.mfma_fp8_launch(sink.data_ptr(), grid, block, iters, 12345, torch.cuda.current_stream().cuda_stream)
        assert rc == 0, rc

    tests = {"mfma": (mfma, mfma_flop)}
    keep = []
    for m, n, k in [(16384, 8192, 8192), (8192, 8192, 8192)]:
        q, s = C.checkpoint(n, k)
        f = C.formats(q, s)
        x = torch.randn((m, k), device="cuda").to(torch.bfloat16)
        xq, xs = quant128(x, quant_dtype=fp8, transpose_scale=True)
        xs = xs.view(-1).view(k // 128, m)
        out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        flop = 2 * m * n * k
        tests[f"fly {m}x{n}x{k}"] = (lambda xq=xq, w=f["s1_w"], xs=xs, ws=f["s1_s"], out=out: run_gemm(xq, w, xs, ws, out, kname, preshuffle_b=True), flop)
        a8 = (torch.randn((m, k), device="cuda") * 4).to(C.FNUZ)
        b8 = (torch.randn((n, k), device="cuda") * 4).to(C.FNUZ)
        one = torch.tensor(1.0, device="cuda")
        tests[f"hipblaslt {m}x{n}x{k}"] = (lambda a8=a8, b8=b8, one=one: torch._scaled_mm(a8, b8.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16), flop)
        keep += [q, s, f, x, xq, xs, out, a8, b8]
    res = {lab: [] for lab in tests}
    with C.PowerSampler(C.physical_gpu()) as sampler:
        for rnd in range(a.rounds):
            for lab, (fn, flop) in tests.items():
                r = sustained(fn, sampler, a.seconds)
                r["tflops"] = flop / r["us"] / 1e6
                res[lab].append(r)
                print(f"round {rnd} {lab:28s} {r['us']:9.1f} us  {r['tflops']:7.1f} TFLOPS  {r['W']:.0f} W  {r['MHz']:.0f} MHz (n={r['samples']})", flush=True)
    json.dump({"gpu": C.physical_gpu(), "kernel": kname, "mfma": {"grid": grid, "block": block, "iters": iters, "flop": mfma_flop}, "results": res}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
