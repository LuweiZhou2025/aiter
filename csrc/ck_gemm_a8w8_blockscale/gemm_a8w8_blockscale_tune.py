# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import torch
import torch.nn.functional as F
from einops import rearrange

import aiter
from aiter import dtypes
from aiter.jit.core import (
    AITER_CONFIG_GEMM_A8W8_BLOCKSCALE,
    AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE,
    get_asm_dir,
)
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.opus._arch import _device_arch_and_cu
from aiter.ops.opus.gemm_op_a8w8 import (
    opus_gemm_a8w8_blockscale_bpreshuffle_tune,
)
from aiter.ops.shuffle import shuffle_weight
from aiter.utility.base_tuner import GemmCommonTuner
from aiter.utility.mp_tuner import mp_tuner

sys.path.insert(0, str(Path(__file__).parent.parent))
from ck_gemm_a8w8_blockscale_bpreshuffle.gemm_a8w8_blockscale_bpreshuffle_common import (
    kernels_list as candidate_kernels_bpreshuffle_dict,
)

# cktile
from gemm_a8w8_blockscale_cktile_instance import (
    BLOCK_PER_CU_MAX,
    candidate_kernels_cktile_dict,
)
from gemm_a8w8_blockscale_instance import candidate_kernels_dict

from csrc.opus_gemm.opus_gemm_common import get_registry

block_shape = (128, 128)


def get_valid_asm_splitK_list(K: int, max_splitK: int, tile_k: int = 128):
    """Filter splitK values to only those that produce valid TileK-aligned partitions."""
    valid = []
    for sk in range(1, max_splitK + 1):
        k_per_split = (K + sk - 1) // sk
        k_per_split_aligned = ((k_per_split + tile_k - 1) // tile_k) * tile_k
        actual_ksplit = (K + k_per_split_aligned - 1) // k_per_split_aligned
        if actual_ksplit == sk:
            valid.append(sk)
    return valid if valid else [1]


"""
a8w8_blockscale_gemm tuning for ck, ck_tile, asm, opus and flydsl
"""


def run_torch(x, weight, x_scale, w_scale, bias=None, dtype=dtypes.bf16):
    """
    Run the reference GEMM operation using PyTorch.
    """

    block_shape_n, block_shape_k = block_shape
    m, k = x.shape
    n = weight.shape[0]
    scale_n = (n + block_shape_n - 1) // block_shape_n
    scale_k = (k + block_shape_k - 1) // block_shape_k

    x = x.to(x_scale.dtype).view(
        m, k // block_shape[1], block_shape[1]
    ) * x_scale.unsqueeze(-1)
    x = x.view(m, k)

    w_scale = rearrange(
        w_scale.view(-1, 1)
        .repeat(1, block_shape_n * block_shape_k)
        .view(scale_n, scale_k, block_shape_n, block_shape_k),
        "num_blk_n num_blk_k blk_n blk_k -> (num_blk_n blk_n) (num_blk_k blk_k)",
    )
    w_scale = w_scale[:n, :k]
    weight = weight.to(w_scale.dtype) * w_scale

    out = F.linear(x.to(dtypes.fp32), weight.to(dtypes.fp32))

    if bias is not None:
        out = out.to(bias) + bias
    return out.to(dtype)


def run_gemm_a8w8_blockscale_cktile(
    x, weight, x_scale, w_scale, out, kernel_id, splitK, preshuffleB
):
    """
    Run gemm a8w8 blockscale tuned kernel for ck_tile type.
    """

    if preshuffleB:
        return aiter.gemm_a8w8_blockscale_bpreshuffle_cktile_tune(
            x, weight, x_scale, w_scale, out, kernel_id, splitK
        )
    else:
        return aiter.gemm_a8w8_blockscale_cktile_tune(
            x, weight, x_scale, w_scale, out, kernel_id, splitK
        )


def run_gemm_a8w8_blockscale(
    x, weight, x_scale, w_scale, out, kernel_id, splitK, preshuffleB
):
    """
    Run gemm a8w8 blockscale tuned kernel for ck type.
    """

    if preshuffleB:
        return aiter.gemm_a8w8_blockscale_bpreshuffle_tune(
            x, weight, x_scale, w_scale, out, kernel_id, splitK
        )
    else:
        return aiter.gemm_a8w8_blockscale_tune(
            x, weight, x_scale, w_scale, out, kernel_id, splitK
        )


def run_gemm_a8w8_blockscale_asm(
    x,
    weight,
    x_scale,
    w_scale,
    out,
    zero_bias_buf,
    kernel_name,
    splitK=1,
    preshuffleB=True,
):
    """
    Run gemm a8w8 blockscale tuned kernel for asm type.
    """

    return aiter.gemm_a8w8_blockscale_bpreshuffle_asm(
        x,
        weight,
        out,
        x_scale,
        w_scale,
        None,
        splitK,
        kernel_name,
        preshuffleB,
        zero_bias_buf,
    )


def run_gemm_a8w8_blockscale_opus(
    x,
    weight,
    x_scale,
    w_scale,
    out,
    kernel_id,
):
    """
    Run gfx942 Opus a8w8 blockscale bpreshuffle tuned kernel.
    """
    return opus_gemm_a8w8_blockscale_bpreshuffle_tune(
        x, weight, x_scale, w_scale, out, kernelId=kernel_id
    )


def run_gemm_a8w8_blockscale_flydsl(
    x, weight, x_scale, w_scale, out, kernel_name, preshuffleB
):
    from aiter.ops.flydsl.gemm_a8w8_blockscale import run_gemm_a8w8_blockscale

    return run_gemm_a8w8_blockscale(
        x, weight, x_scale, w_scale, out, kernel_name, preshuffleB
    )


def generate_data(m, n, k, seed, device="cuda"):
    """
    Generate random data for testing the gemm a8w8 blockscale kernel.
    """

    torch.manual_seed(seed)
    block_shape_n, block_shape_k = block_shape
    scale_n = (n + block_shape_n - 1) // block_shape_n
    scale_k = (k + block_shape_k - 1) // block_shape_k
    x = (torch.rand((m, k), dtype=dtypes.fp16, device=device) / 10).to(dtypes.fp8)
    weight = (torch.rand((n, k), dtype=dtypes.fp16, device=device) / 10).to(dtypes.fp8)
    x_scale = torch.rand([m, scale_k], dtype=dtypes.fp32, device=device)
    w_scale = torch.rand([scale_n, scale_k], dtype=dtypes.fp32, device=device)
    weight_shuffle = shuffle_weight(weight, layout=(16, 16))
    out = torch.empty(m, n, dtype=dtypes.bf16, device=device)
    x_scale_t = x_scale.transpose(0, 1).contiguous().view(*x_scale.shape)
    zero_bias = torch.zeros((1, n), dtype=torch.float32, device=device)
    return {
        "x": x,
        "weight": weight,
        "x_scale": x_scale,
        "w_scale": w_scale,
        "out": out,
        "weight_shuffle": weight_shuffle,
        "x_scale_t": x_scale_t,
        "zero_bias": zero_bias,
    }


def rerank_gemm(row, preshuffleB, zero_bias):
    """f(x, weight, x_scale, w_scale, out) running a profiled candidate's kernel."""
    lib, kid, split_k = row["libtype"], int(row["kernelId"]), int(row["splitK"])
    name = str(row["kernelName"])
    if lib == "ck":
        return lambda *a: run_gemm_a8w8_blockscale(*a, kid, split_k, preshuffleB)
    if lib == "cktile":
        return lambda *a: run_gemm_a8w8_blockscale_cktile(*a, kid, split_k, preshuffleB)
    if lib == "asm":
        return lambda *a: run_gemm_a8w8_blockscale_asm(
            *a, zero_bias, name, split_k, preshuffleB
        )
    if lib == "opus":
        return lambda *a: run_gemm_a8w8_blockscale_opus(*a, kid)
    return lambda *a: run_gemm_a8w8_blockscale_flydsl(*a, name, preshuffleB)


def rerank_time_us(M, N, K, gemms, preshuffleB, reps, est_us):
    """Per-launch us of each GEMM of ``gemms`` (key -> f(x, weight, x_scale,
    w_scale, out)) behind the 1x128 BF16 activation quant that writes its XQ, as
    a linear layer runs it, and of that quant alone (key "quant"). CUDA-graph
    replays over weight copies past the 256 MB MALL, the paths interleaved over
    ``reps`` rounds; the median. ``est_us`` sizes the replays."""
    quant = aiter.get_hip_quant(aiter.QuantType.per_1x128)
    x = torch.randn((M, K), device="cuda").to(dtypes.bf16)
    weight = (torch.randn((N, K), device="cuda") / 10).to(dtypes.fp8)
    if preshuffleB:
        weight = shuffle_weight(weight, layout=(16, 16))
    block_n, block_k = block_shape
    w_scale = torch.rand(
        (-(-N // block_n), -(-K // block_k)), dtype=dtypes.fp32, device="cuda"
    )
    copies = max(4, min(256, -(-(1 << 30) // weight.numel())))
    weights = [weight] + [weight.clone() for _ in range(copies - 1)]
    out = torch.empty((M, N), dtype=dtypes.bf16, device="cuda")
    launches = max(copies, min(4 * copies, 128, int(40000 / (est_us + 5))))

    def launch(gemm, w):
        xq, xs = quant(x, quant_dtype=dtypes.fp8, transpose_scale=preshuffleB)
        if gemm is not None:
            gemm(xq, w, xs, w_scale, out)

    stream = torch.cuda.Stream()
    graphs = {}
    with torch.cuda.stream(stream):
        for key, gemm in {"quant": None, **gemms}.items():
            launch(gemm, weight)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for i in range(launches):
                    launch(gemm, weights[i % copies])
            graphs[key] = (graph, [])
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        for graph, times in graphs.values():
            graph.replay()
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1e3 / launches)
    return {key: statistics.median(times) for key, (_, times) in graphs.items()}


class GemmA8W8BlockScaleTuner(GemmCommonTuner):
    def get_gfx(self):
        return _device_arch_and_cu(torch.cuda.current_device())[0]

    ARG_DEFAULTS: ClassVar[dict[str, Any]] = {
        **GemmCommonTuner.ARG_DEFAULTS,
        "tune_file": f"{AITER_CONFIG_GEMM_A8W8_BLOCKSCALE}",
        "untune_file": "aiter/configs/a8w8_blockscale_untuned_gemm.csv",
        "errRatio": 0.05,
        "batch": 100,
        "profile_file": "",  # for both results
        "config_env_name": "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE",
        "rerank_per_lib": 3,
        "rerank_reps": 7,
    }

    def __init__(self, name, keys, resultList, description=""):
        """
        Initialize the Gemm A8W8 BlockScale Tuner.
        """

        super().__init__(name, keys, resultList, description)

    def run(self, args, fast_mode=False):
        if getattr(args, "preshuffle", False):
            self.ARG_DEFAULTS["config_env_name"] = (
                "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE"
            )
            self.ARG_DEFAULTS["tune_file"] = (
                f"{AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE}"
            )
        return super().run(args, fast_mode)

    def _clear_op_caches(self):
        from aiter.ops import gemm_op_a8w8 as _op

        _op.get_CKGEMM_config.cache_clear()
        _op._CKGEMM_CONFIG_CACHE.clear()
        _op._CKGEMM_HAS_GFX.clear()

    def _setup_specific_arguments(self):
        """
        Setup specific arguments for the tuner.
        """

        self.parser.add_argument(
            "--libtype",
            type=str,
            default="all",
            choices=["ck", "cktile", "asm", "opus", "flydsl", "all", "both"],
            required=False,
            help="CK gemm a8w8 blockscale type to tune: ck, cktile, asm, opus, flydsl, both or all (covers all supported backends across standard/preshuffleB modes)",
        )

        self.parser.add_argument(
            "--preshuffle",
            action="store_true",
            help="Enable B-matrix preshuffle for CK gemm a8w8 blockscale",
        )

        self.parser.add_argument(
            "--blockPerCu",
            nargs="+",
            type=int,
            default=list(range(1, BLOCK_PER_CU_MAX + 1)),
            help="List of BlockPerCu values to tune (CKTile only)",
        )

        defaults = self.get_arg_defaults()
        self.parser.add_argument(
            "--rerank",
            action="store_true",
            help="Re-time the --rerank-per-lib profiled-fastest candidates of each "
            "libtype of a shape behind the 1x128 activation quant that writes "
            "their XQ, over weights past the MALL, in CUDA-graph replays, at M and "
            "at M - 1 - M/16, and keep the lowest sum. Profiling reruns a kernel "
            "on the inputs it last read, which favors kernels that lose more to a "
            "freshly written XQ.",
        )
        self.parser.add_argument(
            "--rerank-per-lib",
            type=int,
            default=defaults["rerank_per_lib"],
            help="Candidates of each libtype re-timed by --rerank (default: 3).",
        )
        self.parser.add_argument(
            "--rerank-reps",
            type=int,
            default=defaults["rerank_reps"],
            help="Interleaved rounds of the --rerank timing (default: 7).",
        )

    def post_process(self, rets, args, topk=-1, fast_mode=False):
        if topk != 1 or fast_mode or not args.rerank:
            return super().post_process(rets, args, topk, fast_mode)
        rets = list(rets)
        # Every valid candidate of each shape, fastest first.
        result = super().post_process(rets, args, len(rets), fast_mode)
        self.topk = 1
        if not isinstance(result, pd.DataFrame) or result.empty:
            return result
        return self._rerank(result, args)

    def _rerank(self, resultdf, args):
        """One row per shape: of its passing candidates, the --rerank-per-lib
        fastest of each libtype timed by ``rerank_time_us`` at M and (M >= 4) at
        M - 1 - M // 16; the lowest sum, with us its time at M less the
        quant's."""
        rows = []
        for key, group in resultdf.groupby(self.keys, sort=False):
            gfx, cu_num, M, N, K = key[0], *(int(v) for v in key[1:])
            passed = group["us"].map(lambda t: math.isfinite(t) and t > 0) & (
                group["errRatio"] <= args.errRatio
            )
            if not passed.any():
                rows.append(group.iloc[0])
                continue
            group = group[passed].sort_values("us", kind="stable")
            cands = group.groupby("libtype", sort=False).head(args.rerank_per_lib)
            zero_bias = torch.zeros((1, N), dtype=dtypes.fp32, device="cuda")
            gemms = {
                i: rerank_gemm(row, args.preshuffle, zero_bias)
                for i, row in cands.iterrows()
            }
            est_us = float(group["us"].iloc[0])
            times = rerank_time_us(
                M, N, K, gemms, args.preshuffle, args.rerank_reps, est_us
            )
            quant_us = times.pop("quant")
            # A row also serves the M below it that pad up to it, most of which
            # no tile divides; some kernels slow down there by more than half.
            score = dict(times)
            if M >= 4:
                odd = rerank_time_us(
                    M - 1 - M // 16,
                    N,
                    K,
                    gemms,
                    args.preshuffle,
                    args.rerank_reps,
                    est_us,
                )
                odd.pop("quant")
                score = {i: t + odd[i] for i, t in times.items()}
            torch.cuda.empty_cache()
            best = min(score, key=score.get)
            print(
                f"[rerank] M={M} N={N} K={K} quant {quant_us:.2f} us, "
                + ", ".join(
                    f"{cands.loc[i, 'libtype']} {cands.loc[i, 'kernelName']} "
                    f"splitK={cands.loc[i, 'splitK']} {times[i]:.2f}"
                    + (f"/{s - times[i]:.2f}" if s != times[i] else "")
                    for i, s in sorted(score.items(), key=lambda kv: kv[1])
                )
                + f" -> {cands.loc[best, 'kernelName']}",
                flush=True,
            )
            row = group.loc[best].copy()
            row["us"] = round(times[best] - quant_us, 4)
            info = ((gfx, cu_num, M, N, K), row["kernelId"], row["splitK"], "")
            row["tflops"], row["bw"] = self.calculate((info, row["us"], 0))
            rows.append(row)
        return pd.DataFrame(rows).reset_index(drop=True).infer_objects()

    def calculate(self, results, bpes=(1, 1, 2)):
        """
        Calculate performance metrics based on results.
        """

        _info, time, _err_ratio = results
        if time == self.INVALID_TIME or time == self.INF_TIME:
            return 0, 0
        return super().calculate(results, bpes=(1, 1, 2))

    def getKernelName(self, kernelId, libType="ck", preshuffleB=False):
        """
        Get the kernel name based on the kernel ID for different types.
        """
        if libType == "ck":
            kernel_list = (
                candidate_kernels_bpreshuffle_dict
                if preshuffleB
                else candidate_kernels_dict
            )
        elif libType == "cktile":
            # kernel_list = candidate_kernels_bpreshuffle_cktile_dict if preshuffleB else candidate_kernels_cktile_dict
            kernel_list = candidate_kernels_cktile_dict
        elif libType == "flydsl":
            from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
                kernels_list,
            )

            kernel = kernels_list.get(kernelId)
            return kernel.name if kernel is not None else None
        else:
            return None

        if kernelId >= len(kernel_list) or kernelId < 0:
            return None
        return kernel_list[kernelId].name

    def get_asm_kernels(self, file, preshuffleB):
        if not os.path.exists(file):
            print(f"ASM kernel list file not exist: {file}")
            return {}

        df = pd.read_csv(file)
        asm_df = (
            df[df["bpreshuffle"] == int(preshuffleB)]
            .reset_index(drop=True)
            .sort_values(by=["tile_m", "tile_n", "splitK"])
        )
        kernel_dict = (
            asm_df.groupby(["tile_m", "tile_n", "splitK"])["knl_name"]
            .apply(list)
            .to_dict()
        )
        return kernel_dict

    def get_gemm_a8w8_blockscale_cktile_tune_task(
        self,
        info_keys,
        useSplitK,
        seed,
        preshuffleB,
        block_per_cu,
        run_kwargs,
    ):
        _gfx, _cu_num, M, N, K = info_keys
        # kernel_list = candidate_kernels_bpreshuffle_cktile_dict if preshuffleB else candidate_kernels_cktile_dict
        kernel_list = {
            k: v
            for k, v in candidate_kernels_cktile_dict.items()
            if v.BlockPerCu in block_per_cu
        }
        gemm_keys = (
            ["x", "weight_shuffle", "x_scale_t", "w_scale", "out"]
            if preshuffleB
            else ["x", "weight", "x_scale", "w_scale", "out"]
        )
        ref_keys = ["x", "weight", "x_scale", "w_scale"]
        tasks_cktile = []
        for i, kernel in kernel_list.items():
            if not get_gfx().startswith("gfx95") and (
                (kernel.M_Warp * kernel.N_Warp * kernel.K_Warp == 8)
                or (kernel.K_Warp_Tile > 64)  # gfx942 not support
            ):
                continue

            maxsplitK = (
                0
                if preshuffleB
                else (
                    aiter.compute_gemm_SplitK(
                        M,
                        N,
                        K,
                        kernel.M_Tile,
                        kernel.N_Tile,
                        kernel.K_Tile,
                    )
                    if useSplitK
                    else 0
                )
            )
            for splitK in range(maxsplitK + 1):
                info = (info_keys, i, splitK, "", "cktile", preshuffleB)
                tasks_cktile.append(
                    (
                        info,
                        generate_data,
                        (M, N, K, seed),
                        run_gemm_a8w8_blockscale_cktile,
                        (
                            gemm_keys,
                            i,
                            splitK,
                            preshuffleB,
                        ),
                        dict(run_kwargs),
                        run_torch,
                        (
                            ref_keys,
                            None,
                            dtypes.bf16,
                        ),
                        {},
                        None,
                        1e-2,
                        0.01,
                        None,
                        None,
                        ("out",),
                    )
                )
        return tasks_cktile

    def get_gemm_a8w8_blockscale_tune_task(
        self,
        info_keys,
        useSplitK,
        seed,
        preshuffleB,
        run_kwargs,
    ):
        _gfx, _cu_num, M, N, K = info_keys
        kernel_list = (
            candidate_kernels_bpreshuffle_dict
            if preshuffleB
            else candidate_kernels_dict
        )
        kernels_num = len(kernel_list)
        gemm_keys = (
            ["x", "weight_shuffle", "x_scale_t", "w_scale", "out"]
            if preshuffleB
            else ["x", "weight", "x_scale", "w_scale", "out"]
        )
        ref_keys = ["x", "weight", "x_scale", "w_scale"]
        tasks_ck = []
        for i in range(kernels_num):
            kernel = kernel_list[i]
            maxsplitK = (
                0
                if preshuffleB
                else (
                    aiter.compute_gemm_SplitK(
                        M,
                        N,
                        K,
                        kernel.MPerBLOCK,
                        kernel.NPerBLOCK,
                        kernel.KPerBLOCK,
                    )
                    if useSplitK
                    else 0
                )
            )
            for splitK in range(maxsplitK + 1):
                info = (info_keys, i, splitK, "", "ck", preshuffleB)
                tasks_ck.append(
                    (
                        info,
                        generate_data,
                        (M, N, K, seed),
                        run_gemm_a8w8_blockscale,
                        (
                            gemm_keys,
                            i,
                            splitK,
                            preshuffleB,
                        ),
                        dict(run_kwargs),
                        run_torch,
                        (
                            ref_keys,
                            None,
                            dtypes.bf16,
                        ),
                        {},
                        None,
                        1e-2,
                        0.01,
                        None,
                        None,
                        ("out",),
                    )
                )
        return tasks_ck

    def get_gemm_a8w8_blockscale_opus_tune_task(
        self,
        info_keys,
        seed,
        preshuffleB,
        run_kwargs,
    ):
        gfx, cu_num, M, N, K = info_keys
        if not preshuffleB or gfx != "gfx942":
            return []

        gemm_keys = ["x", "weight_shuffle", "x_scale_t", "w_scale", "out"]
        ref_keys = ["x", "weight", "x_scale", "w_scale"]
        ref_args = (ref_keys, None, dtypes.bf16)
        tasks_opus = []
        for kernel_id, kernel in get_registry(
            "a8w8_blockscale_bpreshuffle", gfx, cu_num
        ).items():
            if N % kernel.B_N != 0 or K % kernel.B_K != 0:
                continue
            if not kernel.has_oob and M % kernel.B_M != 0:
                continue
            info = (info_keys, kernel_id, 0, kernel.name, "opus", preshuffleB)
            gemm_args = (gemm_keys, kernel_id)
            tasks_opus.append(
                (
                    info,
                    generate_data,
                    (M, N, K, seed),
                    run_gemm_a8w8_blockscale_opus,
                    gemm_args,
                    dict(run_kwargs),
                    run_torch,
                    ref_args,
                    {},
                    None,
                    1e-2,
                    0.01,
                    None,
                    None,
                    ("out",),
                )
            )
        return tasks_opus

    def get_gemm_a8w8_blockscale_flydsl_tune_task(
        self, info_keys, seed, preshuffleB, run_kwargs
    ):
        gfx, _, M, N, K = info_keys
        # kernel_fits_shape gates each candidate by arch: IDs 0/1 run on gfx950,
        # IDs 2-7 on gfx942.
        if gfx not in ("gfx942", "gfx950"):
            return []
        try:
            from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
                kernel_fits_shape,
                kernels_list,
            )
        except ImportError as exc:
            aiter.logger.warning("Skipping FlyDSL FP32 blockscale tuning: %s", exc)
            return []

        # preshuffle B would pass tranposed x_scale_t to kernel
        # plain B would pass x_scale to kernel and kernel would tranposed it to needed format.
        gemm_keys = (
            ["x", "weight_shuffle", "x_scale_t", "w_scale", "out"]
            if preshuffleB
            else ["x", "weight", "x_scale", "w_scale", "out"]
        )
        tasks_flydsl = []
        for kernel_id, kernel in kernels_list.items():
            if kernel.preshuffle_b != preshuffleB:
                continue
            if not kernel_fits_shape(kernel, M, N, K, gfx):
                continue
            info = (info_keys, kernel_id, 0, kernel.name, "flydsl", preshuffleB)
            tasks_flydsl.append(
                (
                    info,
                    generate_data,
                    (M, N, K, seed),
                    run_gemm_a8w8_blockscale_flydsl,
                    (gemm_keys, kernel.name, preshuffleB),
                    dict(run_kwargs),
                    run_torch,
                    (["x", "weight", "x_scale", "w_scale"], None, dtypes.bf16),
                    {},
                    None,
                    1e-2,
                    0.01,
                    None,
                    None,
                    ("out",),
                )
            )
        return tasks_flydsl

    def run_config(self, args):
        from aiter.ops.gemm_op_a8w8 import (
            gemm_a8w8_blockscale,
            gemm_a8w8_blockscale_bpreshuffle,
        )
        from aiter.test_common import checkAllclose, run_perftest

        is_preshuffle = args.preshuffle
        untunedf = self.untunedf
        run_kwargs = {
            "num_warmup": args.warmup,
            "num_iters": args.iters,
        }
        results = []
        for i in range(len(untunedf)):
            row = untunedf.iloc[i]
            M = int(row["M"])
            N = int(row["N"])
            K = int(row["K"])
            shape_str = f"({M}, {N}, {K})"
            allowed_err_ratio, allowed_err_ratio_desc = (
                self._get_run_config_err_ratio_limit(row, args)
            )
            try:
                gd = generate_data(M, N, K, 0)
                x, weight, x_scale, w_scale, out = (
                    gd["x"],
                    gd["weight"],
                    gd["x_scale"],
                    gd["w_scale"],
                    gd["out"],
                )
                weight_shuffle, x_scale_t = gd["weight_shuffle"], gd["x_scale_t"]
                if is_preshuffle:
                    out, us = run_perftest(
                        gemm_a8w8_blockscale_bpreshuffle,
                        x,
                        weight_shuffle,
                        x_scale_t,
                        w_scale,
                        **run_kwargs,
                    )
                else:
                    out, us = run_perftest(
                        gemm_a8w8_blockscale,
                        x,
                        weight,
                        x_scale,
                        w_scale,
                        **run_kwargs,
                    )
                ref = run_torch(x, weight, x_scale, w_scale)
                err_ratio = checkAllclose(out, ref, msg=f"run_config {shape_str}")
                status = (
                    "ok"
                    if err_ratio <= allowed_err_ratio
                    else f"mismatch:err_ratio={err_ratio:.6g}(>{allowed_err_ratio_desc})"
                )
                results.append({"shape": shape_str, "e2e_us": us, "status": status})
            except Exception as e:  # noqa: BLE001
                results.append(
                    {"shape": shape_str, "e2e_us": -1, "status": f"error:{e}"}
                )
            finally:
                torch.cuda.empty_cache()
        return results

    def get_gemm_a8w8_blockscale_asm_tune_task(
        self,
        info_keys,
        useSplitK,
        seed,
        preshuffleB,
        run_kwargs,
    ):
        _gfx, _cu_num, M, N, K = info_keys
        asm_kernel_list_csv = (
            f"{get_asm_dir()}/fp8gemm_blockscale/fp8gemm_bf16_blockscale.csv"
        )
        asm_kernels = self.get_asm_kernels(asm_kernel_list_csv, preshuffleB)
        if not asm_kernels:
            return []

        gemm_asm_keys = (
            ["x", "weight_shuffle", "x_scale_t", "w_scale", "out", "zero_bias"]
            if preshuffleB
            else ["x", "weight", "x_scale", "w_scale", "out", "zero_bias"]
        )
        ref_keys = ["x", "weight", "x_scale", "w_scale"]
        tasks_asm = []
        asm_kernel_id = 0
        for key, kernel_names in asm_kernels.items():
            _tile_m, tile_n, splitk_supported = key
            # Respect ASM kernel tile constraints from the config CSV.
            if N % tile_n != 0:
                continue
            splitK_list = (
                get_valid_asm_splitK_list(K, 8)
                if useSplitK and int(splitk_supported) == 1
                else [1]
            )
            for kernel_name in kernel_names:
                for splitK in splitK_list:
                    info = (
                        info_keys,
                        asm_kernel_id,
                        splitK,
                        kernel_name,
                        "asm",
                        preshuffleB,
                    )
                    tasks_asm.append(
                        (
                            info,
                            generate_data,
                            (M, N, K, seed),
                            run_gemm_a8w8_blockscale_asm,
                            (
                                gemm_asm_keys,
                                kernel_name,
                                splitK,
                                preshuffleB,
                            ),
                            dict(run_kwargs),
                            run_torch,
                            (
                                ref_keys,
                                None,
                                dtypes.bf16,
                            ),
                            {},
                            None,
                            1e-2,
                            0.01,
                            None,
                            None,
                            ("out",),
                        )
                    )
                    asm_kernel_id += 1
        return tasks_asm

    def tune(
        self,
        untunedf,
        tunedf,
        args,
    ):
        useSplitK = args.splitK
        mp_num = args.mp
        isPreshuffleB = args.preshuffle
        shape_grouped = args.shape_grouped
        errRatio = args.errRatio
        block_per_cu = args.blockPerCu
        cu_num = self.get_cu_num()
        gfx = self.get_gfx()
        run_kwargs = {
            "num_warmup": args.warmup,
            "num_iters": args.iters,
        }
        task = []
        tasks_data = []  # [(kernel_nums, datas)]
        seed = 0
        for i in range(len(untunedf)):
            M = untunedf.loc[i, "M"]
            N = untunedf.loc[i, "N"]
            K = untunedf.loc[i, "K"]
            prev_task_count = len(task)
            info_keys = (gfx, cu_num, M, N, K)
            lib = args.libtype
            if lib in ("ck", "both", "all"):
                task.extend(
                    self.get_gemm_a8w8_blockscale_tune_task(
                        info_keys,
                        useSplitK,
                        seed,
                        isPreshuffleB,
                        run_kwargs,
                    )
                )
            if lib in ("cktile", "both", "all"):
                task.extend(
                    self.get_gemm_a8w8_blockscale_cktile_tune_task(
                        info_keys,
                        useSplitK,
                        seed,
                        isPreshuffleB,
                        block_per_cu,
                        run_kwargs,
                    )
                )
            if lib in ("asm", "all"):
                task.extend(
                    self.get_gemm_a8w8_blockscale_asm_tune_task(
                        info_keys,
                        useSplitK,
                        seed,
                        isPreshuffleB,
                        run_kwargs,
                    )
                )
            if lib in ("opus", "all"):
                task.extend(
                    self.get_gemm_a8w8_blockscale_opus_tune_task(
                        info_keys,
                        seed,
                        isPreshuffleB,
                        run_kwargs,
                    )
                )
            if lib in ("flydsl", "all"):
                task.extend(
                    self.get_gemm_a8w8_blockscale_flydsl_tune_task(
                        info_keys,
                        seed,
                        isPreshuffleB,
                        run_kwargs,
                    )
                )
            shape_kernel_nums = len(task) - prev_task_count

            tasks_data.append((shape_kernel_nums, ()))
        ret = []
        if task:
            ret = mp_tuner(
                task,
                tasks_data,
                mp_num,
                False,
                shape_grouped,
                errRatio,
                timeout=args.timeout,
                verbose=args.verbose,
            )
        return ret

    def result_to_df(self, results):
        """
        post-process the tuning results into a DataFrame.
        """

        resultdf = pd.DataFrame(columns=self.columns)
        rows = []
        for el in results:
            info, time, err_ratio = el
            keys, kernelId, splitK, kernelName, libtype, preshuffleB = info
            kernelName = (
                "None"
                if time == self.INVALID_TIME or time == self.INF_TIME
                else (
                    self.getKernelName(kernelId, libtype, preshuffleB)
                    if kernelName == ""
                    else kernelName
                )
            )
            tflops, bw = self.calculate(el)
            key_dict = dict(zip(self.keys, keys))

            if len(results) == self.topk:
                print(
                    f"Tuning result for {str(key_dict).strip('{}')} is kernelId={kernelId} "
                    f"{kernelName} splitK={splitK}, {time}us, err_ratio={err_ratio}, "
                    f"tflops={tflops} TFLOPS, bw={bw} GB/s"
                )
            key_dict.update(
                {
                    "libtype": [libtype],
                    "kernelId": [kernelId],
                    "splitK": [splitK],
                    "us": [time],
                    "kernelName": [kernelName],
                    "errRatio": [err_ratio],
                    "tflops": [tflops],
                    "bw": [bw],
                }
            )
            rows.append(key_dict)
        # Build the frame once. Concatenating per row is O(n^2) in both time and
        # allocation: with -o2 (profile of every candidate) a 42-shape x ~600
        # candidate run spends hours here AFTER all GPU work is done.
        if rows:
            resultdf = pd.concat([pd.DataFrame(r) for r in rows], ignore_index=True)
        return resultdf


if __name__ == "__main__":
    key = ["gfx", "cu_num", "M", "N", "K"]
    resultList = [
        "libtype",
        "kernelId",
        "splitK",
        "us",
        "kernelName",
        "tflops",
        "bw",
        "errRatio",
    ]
    tuner = GemmA8W8BlockScaleTuner(
        "GemmA8W8BlockScaleTuner",
        key,
        resultList,
        description="Tune a8w8 blockscale GEMM (CK, CKTile, ASM, Opus, FlyDSL backends)",
    )

    args = tuner.parse_args()
    tuner.run(args, False)
