# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tune the gfx942 FlyDSL A16W8 blockscale GEMM (BF16 X, 128x128 block-scaled
E4M3FNUZ weight; aiter/ops/flydsl/gemm_a16w8_blockscale.py): pick the
(N_TILE, M_TILE, KW, D, SK, NG) of each (M, N, K) of the untuned CSV.

    python3 csrc/gemm_a16w8_blockscale/gemm_a16w8_blockscale_tune.py \\
        -i aiter/configs/a16w8_blockscale_untuned_gemm.csv \\
        -o aiter/configs/a16w8_blockscale_tuned_gemm.csv --mp 8 --shape_grouped

A tuned row serves every M from just past the next smaller tuned M of its shape
up to its own M, so tune the largest M of each bucket (4, 8, 16, 32, 64).
``--splitK`` adds K split over 2 and 4 workgroups for grids under half the CUs.

Two stages: every candidate is profiled (kernel time, ``--mp`` GPUs), then the
``--rerank-top`` fastest of each shape, its tuned and its default configuration
are re-timed on one GPU the way decode runs them (``graph_time_us``, rounds over
all of them in turn) and compared by the median over rounds of each time over
the tuned configuration's in the same round: the fastest is kept, the tuned one
unless that beats it by ``--min-gain-pct``. The CSV ``us`` is the median
per-launch time. Kernel time alone misranks these few-microsecond kernels by up
to ~15% (launch overhead and weights still in the 256 MB MALL vary by
configuration); configurations within ~3% trade places between GPUs.
"""

import math
import statistics
from typing import Any, ClassVar

import pandas as pd
import torch

from aiter.jit.core import AITER_CONFIG_GEMM_A16W8_BLOCKSCALE
from aiter.ops.flydsl.gemm_a16w8_blockscale import (
    clear_config_cache,
    default_config,
    kernel_name,
    parse_kernel_name,
    run_gemm_a16w8_blockscale,
    select_config,
)
from aiter.ops.flydsl.kernels.gemm_a16w8_blockscale_gfx942 import config_ok
from aiter.ops.shuffle import shuffle_weight
from aiter.utility.base_tuner import GemmCommonTuner
from aiter.utility.mp_tuner import mp_tuner

# Weight copies of one re-timing graph: together past the 256 MB MALL.
GRAPH_WEIGHT_BYTES = 1 << 30


def candidate_configs(
    M: int, N: int, K: int, cu_num: int, gfx: str, split_k: bool = False
) -> list[tuple]:
    """(N_TILE, M_TILE, KW, D, SK, NG) to time for one shape: the tuned and the
    default configuration plus a sweep pruned by M. 4/8-row M tiles only up to
    M = 16, wider N tiles, wave groups (NG) and fewer K groups (KW) only past it,
    128-wide N tiles once they alone fill half the CUs; loaded operands within
    ~160 VGPRs ((D + 1) windows of 4 VGPRs per 16 weight rows and 8 per 16 X rows,
    4 for a 4/8-row tile, split over NG), 4..128 weight loads in flight per
    workgroup and at most 16 waves."""
    KP = -(-K // 128) * 128
    if M <= 4:
        m_tiles, kws = (4,), (4, 8, 16)
    elif M <= 8:
        m_tiles, kws = (4, 8), (4, 8, 16)
    elif M <= 16:
        m_tiles, kws = (4, 8, 16), (2, 4, 8)
    elif M <= 32:
        m_tiles, kws = (16, 32), (1, 2, 4, 8)
    else:
        m_tiles, kws = (16, 32, 64), (1, 2, 4, 8)
    n_tiles = (16, 32) if M <= 16 else (16, 32, 64)
    if M > 16 and N // 128 >= cu_num // 2:
        n_tiles += (128,)
    ngs = (1,) if M <= 16 else (1, 2) if M <= 32 else (1, 2, 4)
    configs = {
        (*select_config(M, N, K, KP, cu_num, gfx), 1, 1)[:6],
        (*default_config(M, N, KP, cu_num), 1, 1)[:6],
    }
    for m_tile in m_tiles:
        x_regs = 8 * m_tile // 16 if m_tile >= 16 else 4
        ds = (1, 3, 5, 7) if m_tile == 4 else (1, 3, 5) if m_tile <= 16 else (1, 3)
        for n_tile in n_tiles:
            grid = -(-N // n_tile) * -(-M // m_tile)
            sks = (1, 2, 4) if split_k and grid < cu_num // 2 else (1,)
            for kw in kws:
                for d in ds:
                    for ng in ngs:
                        regs = (d + 1) * (4 * n_tile // 16 // ng + x_regs // ng)
                        inflight = (d + 1) * kw * n_tile // 16
                        if regs > 160 or not 4 <= inflight <= 128 or kw * ng > 16:
                            continue
                        for sk in sks:
                            configs.add((n_tile, m_tile, kw, d, sk, ng))
    return sorted(c for c in configs if config_ok(N, K, KP, *c))


def config_id(config: tuple) -> int:
    """A kernelId for the CSV: the digits of N_TILE (3), M_TILE (2), KW (2), D,
    SK and NG."""
    n_tile, m_tile, kw, d, sk, ng = config
    return int(f"{n_tile:03d}{m_tile:02d}{kw:02d}{d}{sk}{ng}")


def generate_data(M: int, N: int, K: int, seed: int, device: str = "cuda") -> dict:
    """X, the shuffled 128x128 block-scaled weight, its scales, the output and the
    FP32 X @ dequant(weight).T rounded to BF16 as the reference."""
    gen = torch.Generator(device=device).manual_seed(seed)
    KP = -(-K // 128) * 128
    n128 = -(-N // 128)
    w = torch.randn((n128 * 128, KP), generator=gen, device=device) / 10
    w[:, K:] = 0
    blocks = w.view(n128, 128, KP // 128, 128)
    scale = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-12) / 240.0
    q = (blocks / scale).to(torch.float8_e4m3fnuz)
    deq = (q.float() * scale).view(n128 * 128, KP)[:N, :K]
    x = torch.randn((M, K), generator=gen, device=device).to(torch.bfloat16)
    return {
        "x": x,
        "wq": shuffle_weight(q.view(n128 * 128, KP)[:N].contiguous(), (16, 16)),
        "w_scale": scale.view(n128, KP // 128).contiguous(),
        "out": torch.empty((M, N), dtype=torch.bfloat16, device=device),
        "ref": (x.float() @ deq.t()).to(torch.bfloat16),
    }


def return_reference(ref: torch.Tensor) -> torch.Tensor:
    return ref


def run_a16w8(x, wq, w_scale, out, config):
    return run_gemm_a16w8_blockscale(x, wq, w_scale, out, config=config)


@torch.no_grad()
def graph_time_us(M: int, N: int, K: int, configs: list, reps: int) -> dict:
    """Microseconds per launch of each configuration in each of ``reps`` rounds:
    a CUDA graph of back-to-back launches, each reading the next of enough weight
    copies to miss the MALL, replayed for every configuration in turn."""
    data = generate_data(M, N, K, 0)
    x, w_scale, out = data["x"], data["w_scale"], data["out"]
    copies = max(4, min(256, -(-GRAPH_WEIGHT_BYTES // data["wq"].numel())))
    launches = max(copies, min(4 * copies, 256))
    wqs = [data["wq"]] + [data["wq"].clone() for _ in range(copies - 1)]
    stream = torch.cuda.Stream()
    graphs = {}
    with torch.cuda.stream(stream):
        for config in configs:
            # Compile, warm and allocate split-K buffers on the capture stream.
            for wq in wqs:
                run_a16w8(x, wq, w_scale, out, config)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for i in range(launches):
                    run_a16w8(x, wqs[i % copies], w_scale, out, config)
            graphs[config] = (graph, [])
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
    return {config: times for config, (_, times) in graphs.items()}


class GemmA16W8BlockscaleTuner(GemmCommonTuner):
    ARG_DEFAULTS: ClassVar[dict[str, Any]] = {
        **GemmCommonTuner.ARG_DEFAULTS,
        "tune_file": AITER_CONFIG_GEMM_A16W8_BLOCKSCALE,
        "untune_file": "aiter/configs/a16w8_blockscale_untuned_gemm.csv",
        "config_env_name": "AITER_CONFIG_GEMM_A16W8_BLOCKSCALE",
        "rerank_top": 8,
        "rerank_reps": 11,
        "min_gain_pct": 2.0,
    }

    def _setup_specific_arguments(self):
        defaults = self.get_arg_defaults()
        self.parser.add_argument(
            "--rerank-top",
            type=int,
            default=defaults["rerank_top"],
            help="Profiled-fastest configurations of each shape re-timed in "
            "CUDA-graph replays (default: 8).",
        )
        self.parser.add_argument(
            "--rerank-reps",
            type=int,
            default=defaults["rerank_reps"],
            help="Interleaved rounds of the re-timing (default: 11).",
        )
        self.parser.add_argument(
            "--min-gain-pct",
            type=float,
            default=defaults["min_gain_pct"],
            help="Replace the tuned configuration only when the re-timing finds "
            "one faster by this percentage (default: 2).",
        )
        self.parser.add_argument(
            "--disable-rerank",
            action="store_true",
            help="Keep the profiled-fastest configuration (kernel time).",
        )

    def calculate(self, results, bpes=(2, 1, 2)):
        return super().calculate(results, bpes=bpes)

    def _clear_op_caches(self):
        clear_config_cache()

    def post_process(self, rets, args, topk=-1, fast_mode=False):
        if topk != 1 or fast_mode or args.disable_rerank:
            return super().post_process(rets, args, topk, fast_mode)
        rets = list(rets)
        # Every valid candidate of each shape, fastest first.
        result = super().post_process(rets, args, len(rets), fast_mode)
        self.topk = 1
        if not isinstance(result, pd.DataFrame) or result.empty:
            return result
        return self._rerank(result, args)

    def _rerank(self, resultdf, args):
        """One row per shape: of its ``--rerank-top`` profiled-fastest, tuned and
        default configurations (those that passed), the fastest in
        ``graph_time_us`` by the median over rounds of its time over the tuned
        one's in the same round; the tuned one unless that beats
        ``--min-gain-pct``."""
        rows = []
        for key, group in resultdf.groupby(self.keys, sort=False):
            gfx, cu_num, M, N, K = key[0], *(int(v) for v in key[1:])
            passed = group["us"].map(lambda t: math.isfinite(t) and t > 0) & (
                group["errRatio"] <= args.errRatio
            )
            if not passed.any():
                rows.append(group.iloc[0])
                continue
            group = group[passed]
            by_config = {
                parse_kernel_name(n): i for i, n in group["kernelName"].items()
            }
            KP = -(-K // 128) * 128
            tuned = (*select_config(M, N, K, KP, cu_num, gfx), 1, 1)[:6]
            default = (*default_config(M, N, KP, cu_num), 1, 1)[:6]
            configs = list(by_config)[: args.rerank_top]
            configs += [c for c in (tuned, default) if c in by_config]
            rounds = graph_time_us(
                M, N, K, list(dict.fromkeys(configs)), args.rerank_reps
            )
            torch.cuda.empty_cache()
            base = rounds.get(tuned) or [min(ts) for ts in zip(*rounds.values())]
            ratios = {
                c: statistics.median(t / b for t, b in zip(ts, base))
                for c, ts in rounds.items()
            }
            best = min(ratios, key=ratios.get)
            if tuned in ratios and ratios[best] > 1 - args.min_gain_pct / 100:
                best = tuned
            ranked = sorted(ratios.items(), key=lambda item: item[1])
            print(
                f"[rerank] M={M} N={N} K={K} "
                + ", ".join(f"{kernel_name(c)} {r:.3f}" for c, r in ranked)
                + f" -> {kernel_name(best)}",
                flush=True,
            )
            row = group.loc[by_config[best]].copy()
            row["us"] = round(statistics.median(rounds[best]), 4)
            info = ((gfx, cu_num, M, N, K), row["kernelId"], row["splitK"], "")
            row["tflops"], row["bw"] = self.calculate((info, row["us"], 0))
            rows.append(row)
        return pd.DataFrame(rows).reset_index(drop=True).infer_objects()

    def tune(self, untunedf, tunedf, args):
        del tunedf
        gfx, cu_num = self.get_gfx(), self.get_cu_num()
        if gfx != "gfx942":
            raise RuntimeError(f"A16W8 blockscale tuning requires gfx942, got {gfx}")
        tasks = []
        tasks_in_data = []
        gemm_keys = ["x", "wq", "w_scale", "out"]
        seed = 0
        for _, row in untunedf.iterrows():
            M, N, K = int(row["M"]), int(row["N"]), int(row["K"])
            configs = candidate_configs(M, N, K, cu_num, gfx, args.splitK)
            for config in configs:
                sk = config[4]
                info = (
                    (gfx, cu_num, M, N, K),
                    config_id(config),
                    sk if sk > 1 else 0,
                    kernel_name(config),
                )
                tasks.append(
                    (
                        info,
                        generate_data,
                        (M, N, K, seed),
                        run_a16w8,
                        (gemm_keys, config),
                        {"num_warmup": args.warmup, "num_iters": args.iters},
                        return_reference,
                        (["ref"],),
                        {},
                        None,
                        1e-2,
                        1e-2,
                        None,
                        None,
                        ("out",),
                    )
                )
            tasks_in_data.append((len(configs), ()))
        if not tasks:
            return []
        return mp_tuner(
            tasks,
            tasks_in_data,
            args.mp,
            False,
            args.shape_grouped,
            args.errRatio,
            timeout=args.timeout,
            verbose=args.verbose,
        )

    def run_config(self, args):
        """Time the production op (configuration from the tuned CSV) per shape."""
        from aiter.test_common import checkAllclose, run_perftest

        results = []
        for _, row in self.untunedf.iterrows():
            M, N, K = int(row["M"]), int(row["N"]), int(row["K"])
            shape = f"({M}, {N}, {K})"
            limit, limit_desc = self._get_run_config_err_ratio_limit(row, args)
            try:
                data = generate_data(M, N, K, 0)
                out, us = run_perftest(
                    run_gemm_a16w8_blockscale,
                    data["x"],
                    data["wq"],
                    data["w_scale"],
                    data["out"],
                    num_warmup=args.warmup,
                    num_iters=args.iters,
                )
                err = checkAllclose(out, data["ref"], msg=f"run_config {shape}")
                status = (
                    "ok"
                    if err <= limit
                    else f"mismatch:err_ratio={err:.6g}(>{limit_desc})"
                )
                results.append({"shape": shape, "e2e_us": us, "status": status})
            except Exception as e:  # noqa: BLE001
                results.append({"shape": shape, "e2e_us": -1, "status": f"error:{e}"})
            finally:
                torch.cuda.empty_cache()
        return results


if __name__ == "__main__":
    tuner = GemmA16W8BlockscaleTuner(
        "GemmA16W8BlockscaleTuner",
        description="Tune the gfx942 FlyDSL A16W8 blockscale GEMM",
    )
    tuner.run(tuner.parse_args(), False)
