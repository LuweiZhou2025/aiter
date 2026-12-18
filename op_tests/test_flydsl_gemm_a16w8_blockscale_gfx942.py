# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx942 small-M A16W8 blockscale GEMM (FlyDSL): Out = X @ dequant(WQ).T with BF16 X
and Out and the 128x128 block-scaled E4M3FNUZ weight of the gfx942 blockscale GEMMs
(``shuffle_weight(.., (16, 16))`` bytes [N, KP], FP32 scales [ceil(N / 128), KP / 128]).

Checks every tuned row of this GPU in aiter/configs/a16w8_blockscale_tuned_gemm.csv,
the default configuration (K tails, partial N tiles, several M tiles) and the
4/8-row M tile, N-group and split-K options against an FP32 torch reference, that
one wrong block scale is caught, CUDA-graph replay, and the M split of
aiter.gemm_a16w8_blockscale_bpreshuffle; then reports the kernel time and weight
bandwidth of the DeepSeek-V4.1-Flash decode shapes.
"""

import argparse
from unittest import mock

import pandas as pd
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.core import AITER_CONFIGS
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.gemm_a16w8_blockscale import (
    parse_kernel_name,
    run_gemm_a16w8_blockscale,
    select_config,
)
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import run_perftest

torch.set_default_device("cuda")

FNUZ = torch.float8_e4m3fnuz
# DeepSeek-V4.1-Flash decode linears: name -> (N, K)
SHAPES = {
    "wqkv_a": (1792, 5120),
    "wq_b_tp4": (8192, 1280),
    "wq_b_tp8": (4096, 1280),
    "wo_b_tp4": (5120, 2048),
    "wo_b_tp8": (5120, 1024),
    "w13_tp4": (1152, 5120),
    "w13_tp8": (576, 5120),
    "w2_tp4": (5120, 576),
    "w2_tp8": (5120, 288),
    "engram_wkv": (25600, 6144),
}


def make_weight(n, k, seed=0):
    """(shuffled E4M3FNUZ [N, KP], FP32 scales [ceil(N / 128), KP / 128], the
    dequantized FP32 [N, K]): 128x128 blocks quantized to amax / 240, block scales
    spread over a few octaves as in real checkpoints."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    kp = -(-k // 128) * 128
    n128 = -(-n // 128)
    w = torch.randn((n128 * 128, kp), generator=g) / 10
    w[:, k:] = 0
    w[n:] = 0
    blocks = w.view(n128, 128, kp // 128, 128)
    spread = torch.randint(-3, 4, (n128, 1, kp // 128, 1), generator=g).float()
    blocks = blocks * torch.exp2(spread)
    scale = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-12) / 240.0
    q = (blocks / scale).to(FNUZ)
    deq = (q.float() * scale).view(n128 * 128, kp)[:n, :k]
    q = q.view(n128 * 128, kp)[:n].contiguous()
    return shuffle_weight(q, (16, 16)), scale.view(n128, kp // 128).contiguous(), deq


def max_err_ratio(out, ref):
    """max |out - ref| / (2^-7 |ref| + 3e-5 max |ref|): the BF16 rounding of the FP32
    result (half an ulp, up to 2^-8 relative, uses half of it) plus FP32
    summation-order noise."""
    tol = ref.abs() * 2**-7 + ref.abs().max() * 3e-5
    return ((out.float() - ref).abs() / tol).max().item()


def check(m, n, k, config=None, seed=0):
    wq, ws, deq = make_weight(n, k, seed)
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    x = (torch.randn((m, k), generator=g) * 2).to(torch.bfloat16)
    ref = x.float() @ deq.t()
    out = run_gemm_a16w8_blockscale(x, wq, ws, config=config)
    ratio = max_err_ratio(out, ref)
    mismatch = (out.float() != ref.to(torch.bfloat16).float()).float().mean().item()
    cfg = config or select_config(m, n, k, wq.shape[1], _cu_num())
    assert torch.isfinite(out).all() and ratio <= 1, (m, n, k, cfg, ratio)
    aiter.logger.info(
        "M=%d N=%d K=%d cfg=%s: max err / tol %.2f, bf16 mismatch %.4f",
        m, n, k, cfg, ratio, mismatch,
    )  # fmt: skip
    return x, wq, ws, ref, out


def _cu_num():
    return torch.cuda.get_device_properties(0).multi_processor_count


def test_tuned_rows():
    """Every tuned row of this GPU at its own M and just past the previous row of
    its shape (M = 1 for the first), each the configuration ``select_config``
    picks there, so a bad row in the tuned CSV fails here."""
    gfx, cu_num = get_gfx_runtime(), _cu_num()
    df = pd.read_csv(AITER_CONFIGS.AITER_CONFIG_GEMM_A16W8_BLOCKSCALE_FILE)
    df = df[(df.gfx == gfx) & (df.cu_num == cu_num)].sort_values(["N", "K", "M"])
    for (n, k), rows in df.groupby(["N", "K"]):
        lo = 1
        for bound, name in zip(rows.M, rows.kernelName):
            config = parse_kernel_name(name)
            for m in sorted({lo, bound}):
                kp = -(-k // 128) * 128
                assert select_config(m, n, k, kp, cu_num, gfx) == config, (m, n, k)
                check(m, n, k, config)
            lo = bound + 1


def test_default_config():
    """Untuned shapes through the default configuration: K tails (KP > K), N not a
    multiple of the N tile, several M tiles, M past the tuned range."""
    for m, n, k in (
        (3, 1040, 1056),
        (37, 1040, 1056),
        (5, 2064, 2000),
        (70, 2064, 2000),
    ):
        check(m, n, k)


def test_config_variants():
    """Options the tuned rows may not cover: 4- and 8-row M tiles (with rows past
    M), N-group waves sharing each X window through LDS (NG), and K split over
    workgroups (SK, with a K tail and a partial N tile), each SK case run twice:
    a launch must leave its counters at zero for the next."""
    for m, n, k, config in (
        (3, 1152, 5120, (16, 4, 8, 3)),
        (13, 4096, 1280, (16, 8, 4, 3)),
        (33, 8192, 1280, (64, 32, 2, 3, 1, 2)),
        (64, 5120, 2048, (64, 32, 1, 3, 1, 4)),
        (5, 576, 5120, (16, 4, 4, 3, 4)),
        (5, 576, 5120, (16, 4, 4, 3, 4)),
        (17, 1040, 1056, (32, 16, 2, 3, 3)),
        (17, 1040, 1056, (32, 16, 2, 3, 3)),
    ):
        check(m, n, k, config)


def test_wrong_scale_caught():
    """The check must catch one wrong block scale: double scale block (0, 0) and the
    rows it covers must fail the tolerance."""
    m, n, k = 4, 1792, 5120
    x, wq, ws, ref, _ = check(m, n, k)
    bad = ws.clone()
    bad[0, 0] *= 2
    out = run_gemm_a16w8_blockscale(x, wq, bad)
    assert max_err_ratio(out, ref) > 1, "a doubled block scale passed the check"


def test_graph_replay():
    """Decode runs under CUDA graphs: the launch must be capturable and replay the
    eager output bit for bit (the kernel's sums have a fixed order)."""
    m, n, k = 16, 4096, 1280
    x, wq, ws, _, eager = check(m, n, k)
    out = torch.empty_like(eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_gemm_a16w8_blockscale(x, wq, ws, Out=out)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager), "graph replay differs from eager"


def test_unified_entry():
    """gemm_a16w8_blockscale_bpreshuffle runs the A16W8 GEMM on X as it is up to the
    M limit (AITER_A16W8_BLOCKSCALE_MAX_M, 64) for BF16 in and out, else quantizes X
    (padded to KP) to FP8 in 1x128 groups for gemm_a8w8_blockscale_bpreshuffle,
    whose tuned split-K rows add their partials in BF16 (hence 1%, not exact)."""
    quant = aiter.get_hip_quant(aiter.QuantType.per_1x128)
    for n, k in ((1792, 5120), (5120, 576)):
        wq, ws, deq = make_weight(n, k)
        kp = wq.shape[1]
        for m, dtype, max_m in (
            (1, dtypes.bf16, 64),
            (64, dtypes.bf16, 64),
            (65, dtypes.bf16, 64),
            (300, dtypes.bf16, 64),
            (16, dtypes.fp16, 64),
            (16, dtypes.bf16, 0),
        ):
            x = (torch.randn((m, k)) * 2).to(torch.bfloat16)
            with mock.patch(
                "aiter.ops.gemm_op_a16w8._a16w8_blockscale_max_m",
                return_value=max_m,
            ):
                out = aiter.gemm_a16w8_blockscale_bpreshuffle(x, wq, ws, dtype)
            assert out.dtype == dtype and tuple(out.shape) == (m, n)
            if m <= max_m and dtype == dtypes.bf16:
                ratio = max_err_ratio(out, x.float() @ deq.t())
                assert ratio <= 1, (m, n, k, max_m, ratio)
                continue
            xq, xs = quant(F.pad(x, (0, kp - k)), quant_dtype=dtypes.fp8)
            ref = (xq.float() * xs.repeat_interleave(128, 1))[:, :k] @ deq.t()
            rel = ((out.float() - ref).norm() / ref.norm()).item()
            assert rel < 1e-2, (m, n, k, dtype, max_m, rel)
    out = aiter.gemm_a16w8_blockscale_bpreshuffle(
        torch.empty((0, k), dtype=torch.bfloat16), wq, ws
    )
    assert tuple(out.shape) == (0, n)


def bench(names, ms):
    for name in names:
        n, k = SHAPES[name]
        wq, ws, _ = make_weight(n, k)
        for m in ms:
            x = torch.randn((m, k)).to(torch.bfloat16)
            _, us = run_perftest(run_gemm_a16w8_blockscale, x, wq, ws)
            cfg = select_config(m, n, k, wq.shape[1], _cu_num())
            aiter.logger.info(
                "%-10s N=%5d K=%4d M=%2d cfg=%s: %7.2f us, %.2f TB/s of weights",
                name, n, k, m, cfg, us, wq.numel() / us / 1e6,
            )  # fmt: skip


def main():
    if get_gfx_runtime() != "gfx942":
        aiter.logger.warning("gemm_a16w8_blockscale is gfx942 only; skipping")
        return
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-s", "--shapes", nargs="*", default=list(SHAPES), choices=list(SHAPES)
    )
    parser.add_argument(
        "-m", type=int, nargs="*", default=[1, 4, 16, 64], help="M of the timings"
    )
    parser.add_argument("--no-perf", action="store_true")
    args = parser.parse_args()
    test_tuned_rows()
    test_default_config()
    test_config_variants()
    test_wrong_scale_caught()
    test_graph_replay()
    test_unified_entry()
    if not args.no_perf:
        bench(args.shapes, args.m)


if __name__ == "__main__":
    main()
