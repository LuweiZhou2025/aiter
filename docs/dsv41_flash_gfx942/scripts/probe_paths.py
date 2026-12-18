"""Probe: do the two Triton MXFP8 baselines and the FlyDSL paths run and agree with
an FP32 reference on gfx942? (a) aiter gemm_afp8wfp8 (E4M3FN + E8M0 32x32, 1x32
dynamic_mxfp8_quant), (b) sglang triton_w8a8_block_fp8_linear (FNUZ, [32, 32]).

HIP_VISIBLE_DEVICES=0 python probe_paths.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def main():
    from aiter.ops.flydsl.gemm_a16w8_blockscale import run_gemm_a16w8_blockscale
    from aiter.ops.triton.gemm.basic.gemm_afp8wfp8 import gemm_afp8wfp8
    from aiter.ops.triton.quant.quant import dynamic_mxfp8_quant
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
    from sglang.srt.layers.quantization import mxfp8_block128_gfx942 as b128
    from sglang.srt.layers.quantization.fp8_utils import triton_w8a8_block_fp8_linear

    run_gemm, kname = b128._flydsl_gemm()
    quant128, fp8 = b128._quant_1x128()
    print("FlyDSL A8W8 kernel:", kname, "| arch", torch.cuda.get_device_properties(0).gcnArchName)
    for name, (n, k, _, _) in C.SHAPES.items():
        q, s = C.checkpoint(n, k)
        f = C.formats(q, s)
        w_ref = C.dequant_ckpt(q, s)
        kp = C.kpad(k)
        for m in (4, 64, 16384):
            if m == 16384 and name == "engram_wkv":
                continue
            x = (torch.randn((m, k), device="cuda") * 2).to(torch.bfloat16)
            ref = x.float() @ w_ref.t()
            res = {}
            # FlyDSL A16W8 (no activation quant)
            if m <= 64:
                res["fly_a16w8"] = run_gemm_a16w8_blockscale(x, f["s1_w"], f["s1_s"])
            # S1: 1x128 quant + FlyDSL A8W8 pf1
            xp = torch.nn.functional.pad(x, (0, kp - k)) if kp != k else x
            xq, xs = quant128(xp, quant_dtype=fp8, transpose_scale=True)
            xs = xs.view(-1).view(kp // 128, m)
            out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
            run_gemm(xq, f["s1_w"], xs, f["s1_s"], out, kname, preshuffle_b=True)
            res["fly_a8w8"] = out
            # (b) sglang Triton 32x32
            res["tri_b"] = triton_w8a8_block_fp8_linear(x, f["tri_b_w"], [32, 32], f["tri_b_s"], act_scale_ue8m0=True)
            # (a) aiter Triton gemm_afp8wfp8 (MX 1x32 activations, 32x32 weights)
            try:
                xa, xas = dynamic_mxfp8_quant(x, quant_dtype=C.FN)
                res["tri_a"] = gemm_afp8wfp8(
                    xa, f["tri_a_w"], xas, f["tri_a_s"], dtype=torch.bfloat16,
                    x_scale_group_size=32, w_scale_group_size=(32, 32),
                )
            except Exception as e:  # noqa: BLE001
                print(f"  tri_a failed: {type(e).__name__}: {str(e)[:300]}")
            line = " ".join(f"{p}: rel {C.rel_l2(o[:, :n].float(), ref):.2e} diff {C.calc_diff(o.float(), ref):.1e}" for p, o in res.items())
            print(f"{name:13s} M={m:5d}: {line}", flush=True)
            # sanity of the activation quants alone
            if m == 64:
                qb, sb = sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)
                print(f"   1x32 sglang quant: {qb.dtype} scale {sb.dtype} {tuple(sb.shape)} | aiter mxfp8 quant: {xa.dtype} {xas.dtype} {tuple(xas.shape)}")
        del f, q, s, w_ref
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
