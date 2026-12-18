"""Pick the hipBLASLt solution of each old-path BF16 GEMM (the M = 4096 rows of
bench_trace_rows.py) on this GPU, timed as the bench times it: CUDA-graph replays,
each launch on its own weight copy (>= 1 GiB cycled, so weights are cold).

Every solution from aiter.hipb_findallsols is timed once; the 12 fastest, torch's
default F.linear (-1) and TunableOp's pick (if --tunableop names its CSV) are then
re-timed interleaved over 7 rounds, and the median-fastest within 1e-2 of F.linear
wins. Writes {"N,K": solution index, -1 for F.linear} and the timings to --out.

PYTHONPATH=<aiter> python tune_old_bf16.py --out ../data/bf16_mi300x.json \
    --tunableop ../data/tunableop_mi300x.csv --gpus 0,1,2,3,4
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import statistics
import time

JOBS = [  # (M, N, K)
    (4096, 25600, 6144),
    (4096, 32768, 1280),
    (4096, 5120, 8192),
    (4096, 1792, 5120),
    (4096, 4096, 1280),
]


def tunableop_picks(path):
    """{(N, K): hipBLASLt solution} from a TunableOp results CSV (BF16 TN rows)."""
    picks = {}
    if path and os.path.exists(path):
        for line in open(path):
            m = re.match(
                r"GemmTunableOp_BFloat16_TN,tn_(\d+)_(\d+)_(\d+)_.*,Gemm_Hipblaslt_(\d+),",
                line,
            )
            if m:
                n, _, k, sol = map(int, m.groups())
                picks[(n, k)] = sol
    return picks


def tune_job(m, n, k, pick):
    import aiter
    import torch
    import torch.nn.functional as F

    aiter.hipb_create_extension()
    stream = torch.cuda.Stream()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    x = torch.randn((m, k), device="cuda").to(torch.bfloat16)
    w = (torch.randn((n, k), device="cuda") / 10).to(torch.bfloat16)
    copies = max(2, -(-(1 << 30) // (w.numel() * 2)))
    ws = [w] + [w.clone() for _ in range(copies - 1)]
    launches = copies * -(-16 // copies)
    ref = F.linear(x, w).float()

    def call(sol, i):
        if sol < 0:
            return F.linear(x, ws[i])
        return aiter.hipb_mm(x, ws[i].t(), sol, out_dtype=torch.bfloat16)

    def graph(sol):
        with torch.cuda.stream(stream):
            for i in range(launches):
                call(sol, i % copies)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            for i in range(launches):
                call(sol, i % copies)
        return g

    def replay_us(g):
        g.replay()
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        return e0.elapsed_time(e1) * 1e3 / launches

    sols = aiter.hipb_findallsols(x, w.t(), out_dtype=torch.bfloat16)
    first = {}
    for sol in [-1] + list(sols):
        try:
            err = float((call(sol, 0).float() - ref).norm() / ref.norm())
            if err < 1e-2:
                g = graph(sol)
                first[sol] = replay_us(g)
                del g
        except Exception:  # a solution the problem rejects at run time
            pass
    finalists = sorted(first, key=first.get)[:12]
    for extra in (-1, pick):
        if extra is not None and extra in first and extra not in finalists:
            finalists.append(extra)
    graphs = {sol: graph(sol) for sol in finalists}
    ts = {sol: [] for sol in finalists}
    for _ in range(7):
        for sol, g in graphs.items():
            ts[sol].append(replay_us(g))
    med = {sol: statistics.median(v) for sol, v in ts.items()}
    best = min(med, key=med.get)
    return {
        "M": m, "N": n, "K": k, "solution": best, "us": med[best],
        "torch_default_us": med.get(-1), "tunableop_solution": pick,
        "tunableop_us": med.get(pick), "solutions": len(sols),
        "finalists_us": {str(s): t for s, t in sorted(med.items(), key=lambda t: t[1])},
    }  # fmt: skip


def worker(gpu, jobs, picks, q):
    os.environ["HIP_VISIBLE_DEVICES"] = str(gpu)
    for m, n, k in jobs:
        t0 = time.time()
        r = tune_job(m, n, k, picks.get((n, k)))
        r["seconds"] = time.time() - t0
        q.put(r)
    q.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tunableop", default=None)
    ap.add_argument("--gpus", default="0,1,2,3,4")
    a = ap.parse_args()
    picks = tunableop_picks(a.tunableop)
    gpus = [int(g) for g in a.gpus.split(",")]
    per_gpu = [JOBS[i :: len(gpus)] for i in range(len(gpus))]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=worker, args=(g, js, picks, q))
        for g, js in zip(gpus, per_gpu, strict=True)
        if js
    ]
    for p in procs:
        p.start()
    rows, finished = [], 0
    while finished < len(procs):
        r = q.get()
        if r is None:
            finished += 1
            continue
        rows.append(r)
        print(
            f"M={r['M']} N={r['N']} K={r['K']}: solution {r['solution']}"
            f" {r['us']:.2f} us | F.linear {r['torch_default_us']:.2f} | TunableOp"
            f" {r['tunableop_solution']} {r['tunableop_us']} | {r['solutions']} sols"
            f" {r['seconds']:.0f}s",
            flush=True,
        )
    for p in procs:
        p.join()
    rows.sort(key=lambda r: (r["N"], r["K"]))
    with open(a.out, "w") as f:
        json.dump(
            {"solutions": {f"{r['N']},{r['K']}": r["solution"] for r in rows},
             "rows": rows}, f, indent=1,
        )  # fmt: skip


if __name__ == "__main__":
    main()
