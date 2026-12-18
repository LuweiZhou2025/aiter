"""Decode (M = 4..64) TP4 dense FP8 linears of DeepSeek-V4.1-Flash on one gfx942 GPU:
per-launch time in CUDA-graph replays of back-to-back launches, cold weights (every
launch reads its own weight copy, >= 1.2 GB of copies cycled, caches flushed before
each replay), variants interleaved over reps; median per variant.

  fly        FlyDSL A16W8 blockscale (BF16 X, S1 128x128 FNUZ weights, tuned CSV config)
  tri_gemm   sglang w8a8_block_fp8_matmul_triton [32, 32] (tuned MI300X configs, split-K /
             swap-AB) on pre-quantized 1x32 UE8M0 activations
  tri_full   sglang triton_w8a8_block_fp8_linear(.., act_scale_ue8m0=True) = q32 + tri_gemm
  q32        the 1x32 UE8M0 activation quant alone
  ref        best streaming read of the N*K FP8 weight bytes (ref_read.hip), same rotation

HIP_VISIBLE_DEVICES=0 python bench_decode.py --json ../data/decode_tp4_run1.json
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

LIB = "/tmp/a16w8/report02_libref_read.so"


def ref_lib():
    if not os.path.exists(LIB):
        subprocess.run(
            ["hipcc", "-O3", "-std=c++17", "--offload-arch=gfx942", "-shared", "-fPIC", "-o", LIB, os.path.join(HERE, "ref_read.hip")],
            check=True,
        )
    lib = ctypes.CDLL(LIB)
    lib.ref_read.argtypes = [ctypes.c_void_p, ctypes.c_long] + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3
    return lib


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", default=list(C.SHAPES))
    p.add_argument("--ms", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--json", required=True)
    a = p.parse_args()

    from aiter.ops.flydsl.gemm_a16w8_blockscale import kernel_name, run_gemm_a16w8_blockscale, select_config
    from sglang.kernels.ops.gemm.fp8_kernel import get_w8a8_block_fp8_configs, w8a8_block_fp8_matmul_triton
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
    from sglang.srt.layers.quantization.fp8_utils import triton_w8a8_block_fp8_linear

    lib = ref_lib()
    sink = torch.empty(1024, dtype=torch.int32, device="cuda")
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    stream = torch.cuda.Stream()
    rows = []
    for name in a.names:
        n, k, _, calls_decode = C.SHAPES[name]
        kp = C.kpad(k)
        q, s = C.checkpoint(n, k)
        f = C.formats(q, s)
        w_ref = C.dequant_ckpt(q, s)
        copies = max(8, -(-int(1.2e9) // (n * kp)))
        count = min(max(copies * 4, 32), 256)
        s1w = [f["s1_w"]] + [f["s1_w"].clone() for _ in range(copies - 1)]
        s1s = [f["s1_s"]] + [f["s1_s"].clone() for _ in range(copies - 1)]
        tbw = [f["tri_b_w"]] + [f["tri_b_w"].clone() for _ in range(copies - 1)]
        tbs = [f["tri_b_s"]] + [f["tri_b_s"].clone() for _ in range(copies - 1)]
        nbytes = n * k

        def ref_launch(i, wg, u):
            rc = lib.ref_read(tbw[i % copies].data_ptr(), nbytes, cus, wg, u, sink.data_ptr(), None, torch.cuda.current_stream().cuda_stream)
            assert rc == 0, rc

        ref_us = {}
        for wg in (1, 2, 4):
            for u in (2, 4, 8):
                g = C.capture(lambda i, wg=wg, u=u: ref_launch(i, wg, u), count, stream)
                ref_us[(wg, u)] = sorted(C.replay_us(g, count) for _ in range(3))[1]
                del g
        ref_best = min(ref_us.values())
        print(f"{name}: N={n} K={k} copies={copies} count={count} pure read {nbytes / 1e6:.2f} MB {ref_best:.2f} us/launch", flush=True)
        cfgs = get_w8a8_block_fp8_configs(n, k, 32, 32)
        for m in a.ms:
            x = torch.randn((m, k), device="cuda").to(torch.bfloat16)
            out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
            tq, ts = sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)
            ref = x.float() @ w_ref.t()
            o_fly = run_gemm_a16w8_blockscale(x, f["s1_w"], f["s1_s"]).float()
            o_tri = triton_w8a8_block_fp8_linear(x, f["tri_b_w"], [32, 32], f["tri_b_s"], act_scale_ue8m0=True).float()
            o_trig = w8a8_block_fp8_matmul_triton(tq, f["tri_b_w"], ts, f["tri_b_s"], [32, 32], output_dtype=torch.bfloat16).float()
            fly_cfg = select_config(m, n, k, kp, cus)
            tri_cfg = cfgs[min(cfgs, key=lambda v: abs(v - m))] if cfgs else None
            r = {
                "name": name, "N": n, "K": k, "M": m, "calls_decode_step": calls_decode,
                "fly_cfg": kernel_name(fly_cfg), "tri_cfg": tri_cfg,
                "copies": copies, "count": count, "ref_read_us": ref_best,
                "fly_rel_l2": C.rel_l2(o_fly, ref), "fly_calc_diff": C.calc_diff(o_fly, ref),
                "tri_rel_l2": C.rel_l2(o_tri, ref), "tri_calc_diff": C.calc_diff(o_tri, ref),
                "tri_full_equals_tri_gemm": bool(torch.equal(o_tri, o_trig)),
            }
            launches = {
                "fly": lambda i: run_gemm_a16w8_blockscale(x, s1w[i % copies], s1s[i % copies], out),
                "tri_gemm": lambda i: w8a8_block_fp8_matmul_triton(tq, tbw[i % copies], ts, tbs[i % copies], [32, 32], output_dtype=torch.bfloat16),
                "tri_full": lambda i: triton_w8a8_block_fp8_linear(x, tbw[i % copies], [32, 32], tbs[i % copies], act_scale_ue8m0=True),
                "q32": lambda i: sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True),
            }
            graphs = {lab: C.capture(fn, count, stream) for lab, fn in launches.items()}
            ts_ = {lab: [] for lab in graphs}
            for _ in range(a.reps):
                for lab, g in graphs.items():
                    ts_[lab].append(C.replay_us(g, count))
            for lab, vals in ts_.items():
                vals.sort()
                r[f"{lab}_us"] = vals[len(vals) // 2]
                r[f"{lab}_us_all"] = vals
            rows.append(r)
            print(
                f"  M={m:2d}: fly {r['fly_us']:6.2f}  tri_gemm {r['tri_gemm_us']:6.2f}  tri_full {r['tri_full_us']:6.2f}  q32 {r['q32_us']:5.2f}  "
                f"(fly cfg {r['fly_cfg']}; rel_l2 fly {r['fly_rel_l2']:.1e} tri {r['tri_rel_l2']:.1e})",
                flush=True,
            )
            del graphs
            torch.cuda.empty_cache()
        del s1w, s1s, tbw, tbs, f, q, s, w_ref
        torch.cuda.empty_cache()
    json.dump({"gpu": C.physical_gpu(), "rows": rows}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
