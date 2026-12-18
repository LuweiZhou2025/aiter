"""Re-rank the tuner's candidates of each tuned row in the production setting: the
1x128 activation quant writes XQ right before the GEMM reads it, cold weights (copies
past the 256 MB MALL), CUDA-graph replays, candidates interleaved over rounds.

python rerank.py --profile profile.csv --tuned tuned.csv --nk 8192:1280 --out out.csv
Writes the winning candidate's profile row per (M, N, K) to --out and logs every
candidate's time (quant + GEMM, us per launch).
"""

import argparse
import statistics

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.ops.flydsl.gemm_a8w8_blockscale import run_gemm_a8w8_blockscale
from aiter.ops.opus.gemm_op_a8w8 import opus_gemm_a8w8_blockscale_bpreshuffle_tune
from aiter.ops.shuffle import shuffle_weight

QUANT = aiter.get_hip_quant(aiter.QuantType.per_1x128)
LIBS = ("ck", "cktile", "asm", "flydsl", "opus")


def gemm_of(row):
    lib, kid, sk, name = row.libtype, int(row.kernelId), int(row.splitK), str(row.kernelName)
    if lib == "ck":
        return lambda xq, w, xs, ws, out: aiter.gemm_a8w8_blockscale_bpreshuffle_tune(
            xq, w, xs, ws, out, kid, sk
        )
    if lib == "cktile":
        return lambda xq, w, xs, ws, out: aiter.gemm_a8w8_blockscale_bpreshuffle_cktile_tune(
            xq, w, xs, ws, out, kid, sk
        )
    if lib == "asm":
        return lambda xq, w, xs, ws, out: aiter.gemm_a8w8_blockscale_bpreshuffle_asm(
            xq, w, out, xs, ws, splitK=sk, kernelName=name
        )
    if lib == "flydsl":
        return lambda xq, w, xs, ws, out: run_gemm_a8w8_blockscale(
            xq, w, xs, ws, out, name, True
        )
    if lib == "opus":
        return lambda xq, w, xs, ws, out: opus_gemm_a8w8_blockscale_bpreshuffle_tune(
            xq, w, xs, ws, out, kernelId=kid
        )
    raise ValueError(lib)


def default_ck(xq, w, xs, ws, out):
    aiter.gemm_a8w8_blockscale_bpreshuffle_ck(xq, w, xs, ws, out)


def time_graphs(paths, launches, reps):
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
    p.add_argument("--profile", required=True)
    p.add_argument("--tuned", required=True)
    p.add_argument("--nk", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-lib", type=int, default=3)
    p.add_argument("--reps", type=int, default=7)
    a = p.parse_args()
    n, k = (int(v) for v in a.nk.split(":"))
    prof = pd.read_csv(a.profile)
    prof = prof[(prof.N == n) & (prof.K == k) & (prof.us > 0) & (prof.errRatio <= 0.05)]
    tuned = pd.read_csv(a.tuned)
    tuned = tuned[(tuned.N == n) & (tuned.K == k)].sort_values("M")
    torch.set_default_device("cuda")
    w = shuffle_weight((torch.randn((n, k)) / 10).to(dtypes.fp8), (16, 16))
    ws = torch.rand((-(-n // 128), k // 128)) * 1e-2 + 1e-2
    copies = max(4, min(256, -(-(1 << 30) // w.numel())))
    weights = [w] + [w.clone() for _ in range(copies - 1)]
    winners = []
    for trow in tuned.itertuples():
        m = int(trow.M)
        cands = prof[prof.M == m].sort_values("us")
        pick = pd.concat(
            [cands[cands.libtype == lib].head(a.per_lib) for lib in LIBS]
        ).drop_duplicates(["libtype", "kernelId", "splitK", "kernelName"])
        x = torch.randn((m, k)).to(torch.bfloat16)
        out = torch.empty((m, n), dtype=torch.bfloat16)

        def steps(gemm):
            def step(wj):
                xq, xs = QUANT(x, quant_dtype=dtypes.fp8, transpose_scale=True)
                gemm(xq, wj, xs, ws, out)

            return [lambda wj=wj: step(wj) for wj in weights]

        paths = {"default_ck": steps(default_ck)}
        rows = {}
        for r in pick.itertuples():
            key = f"{r.libtype}:{int(r.kernelId)}:{int(r.splitK)}"
            paths[key] = steps(gemm_of(r))
            rows[key] = r
        est = float(cands.us.iloc[0]) + 5
        launches = max(copies, min(4 * copies, 128, int(40000 / est)))
        t = time_graphs(paths, launches, a.reps)
        best = min(rows, key=t.get)
        tkey = f"{trow.libtype}:{int(trow.kernelId)}:{int(trow.splitK)}"
        winners.append(rows[best]._asdict())
        ranked = sorted(t.items(), key=lambda kv: kv[1])
        print(
            f"N={n} K={k} M={m}: winner {best} {t[best]:.2f} | tuner pick {tkey} "
            f"{t.get(tkey, float('nan')):.2f} | default_ck {t['default_ck']:.2f} | "
            + " ".join(f"{kk}={v:.1f}" for kk, v in ranked[:8]),
            flush=True,
        )
    out_df = pd.DataFrame(winners).drop(columns=["Index"])
    out_df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
