"""Tune the old path's Triton [32, 32] GEMM on this GPU for the M < 64 rows of
bench_trace_rows.py, timed as the bench times it: through the trace branch's
w8a8_block_fp8_matmul_triton, CUDA-graph replays, each launch on its own weight copy
(>= 1 GiB cycled, so weights are cold).

Candidates per (N, K, M): the tile / warps / split-K / swap-AB sweep, then num_stages /
waves_per_eu / matrix_instr_nonkdim / kpack around the 4 best (the space of the earlier
/tmp/sgl_env/tune_triton_block32.py, which timed hot weights, plus 1 and 2 warps), then
GROUP_M; plus the trace's MI325X config and the earlier MI300X config of the shape. The
fastest config within 1e-2 of the FP32 GEMM of the quantized operands wins.

PYTHONPATH=/tmp/sglang_bozha/python:<aiter>:<flydsl> \
    python tune_old_triton.py --out ../data/triton_mi300x --gpus 0,1,2,3,4,5,6,7
"""

import argparse
import itertools
import json
import multiprocessing as mp
import os
import statistics
import time

JOBS = [  # (N, K, M) of the Triton rows: decode M = 8, prefill tail M = 32
    (25600, 6144, 8),
    (32768, 1280, 32),
    (5120, 8192, 32),
    (1792, 5120, 32),
    (1792, 5120, 8),
    (8192, 1280, 8),
    (5120, 2048, 8),
    (4096, 1280, 32),
    (4096, 1280, 8),
]
DEVICE = "AMD_Instinct_MI300X"
EARLIER = "/tmp/sgl_env/tune"  # hot-weight MI300X configs tuned earlier this session


def config_name(n, k, device):
    return f"N={n},K={k},device_name={device},dtype=fp8_w8a8,block_shape=[32, 32].json"


def stage1(m):
    out = []
    bms = [
        bm for bm in (16, 32, 64, 128, 256) if bm <= max(32, 1 << (m - 1).bit_length())
    ]
    warps = (1, 2, 4, 8)
    for bm, bn, w, gm in itertools.product(bms, (16, 32, 64, 128, 256), warps, (1, 8)):
        if bm * bn >= 64 * w:
            out.append(
                {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": 32,
                 "GROUP_SIZE_M": gm, "num_warps": w, "num_stages": 2}
            )  # fmt: skip
    for bm, bn, w, sk, sw in itertools.product(
        (16, 32), (32, 64, 128), (1, 2, 4), (1, 2, 4, 8, 16, 32), (False, True)
    ):
        if sk > 1 or sw:
            out.append(
                {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": 32,
                 "GROUP_SIZE_M": 1, "num_warps": w, "num_stages": 2,
                 "SPLIT_K": sk, "SWAP_AB": sw}
            )  # fmt: skip
    return out


def stage2(bases):
    knobs = list(itertools.product((1, 2, 3), (0, 1, 2), (16, 32), (1, 2)))
    return [
        {**b, "num_stages": st, "waves_per_eu": wpe, "matrix_instr_nonkdim": nk,
         "kpack": kp}
        for b in bases
        for st, wpe, nk, kp in knobs
    ]  # fmt: skip


def known_configs(n, k, m, tri_dir):
    """The trace's MI325X config and the earlier MI300X config for (N, K) near M."""
    out = {}
    for label, path in (
        (
            "trace_mi325x",
            os.path.join(tri_dir, config_name(n, k, "AMD_Instinct_MI325X")),
        ),
        ("earlier_mi300x", os.path.join(EARLIER, config_name(n, k, DEVICE))),
    ):
        if os.path.exists(path):
            cfgs = {int(key): c for key, c in json.load(open(path)).items()}
            out[label] = cfgs[min(cfgs, key=lambda v: abs(v - m))]
    return out


def tune_job(n, k, m):
    """(us, cfg, rel err, us of the known configs, configs tried) for one shape."""
    import sglang.kernels.ops.gemm.fp8_kernel as tri
    import torch
    from bench_trace_rows import FNUZ, checkpoint, dequant, quant32

    current = {}
    tri.get_w8a8_block_fp8_configs = lambda n_, k_, bn, bk: {m: current["cfg"]}
    stream = torch.cuda.Stream()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    q8, s = checkpoint(n, k, seed=n + k)
    exact = dequant(q8, s)
    b = q8.view(torch.int8).clone()
    b[b == -128] = 0
    w = (b.view(FNUZ), s * 2)
    x = torch.randn(
        (m, k), device="cuda", generator=torch.Generator("cuda").manual_seed(m)
    ).to(torch.bfloat16)
    xq, xs = quant32(x)
    xd = (xq.float().view(m, k // 32, 32) * xs[..., None]).view(m, k)
    ref = xd @ exact.t()
    del q8, exact, xd
    copies = -(-(1 << 30) // (w[0].numel() + w[1].numel() * 4))
    ws = [w] + [tuple(t.clone() for t in w) for _ in range(copies - 1)]
    launches = copies * -(-64 // copies)

    def call(i):
        return tri.w8a8_block_fp8_matmul_triton(
            xq, ws[i][0], xs, ws[i][1], [32, 32], output_dtype=torch.bfloat16
        )

    results = {}

    def run(cfgs):
        for cfg in cfgs:
            key = json.dumps(cfg, sort_keys=True)
            if key in results:
                continue
            current["cfg"] = cfg
            try:
                out = call(0).float()
                err = float((out - ref).norm() / ref.norm())
                with torch.cuda.stream(stream):
                    for i in range(launches):
                        call(i % copies)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    for i in range(launches):
                        call(i % copies)
                ts = []
                for _ in range(3):
                    g.replay()
                    e0.record()
                    g.replay()
                    e1.record()
                    e1.synchronize()
                    ts.append(e0.elapsed_time(e1) * 1e3 / launches)
                del g
                us = statistics.median(ts) if err < 1e-2 else float("inf")
            except Exception:  # compile failure (resources) or invalid combination
                us, err = float("inf"), float("nan")
            results[key] = (us, cfg, err)

    known = known_configs(
        n, k, m, os.path.join(os.path.dirname(tri.__file__), "configs")
    )
    run(list(known.values()))
    run(stage1(m))
    ranked = sorted(results.values(), key=lambda r: r[0])
    run(stage2([c for _, c, _ in ranked[:4]]))
    best = min(results.values(), key=lambda r: r[0])[1]
    run([{**best, "GROUP_SIZE_M": gm} for gm in (1, 4, 8, 16, 32)])
    us, cfg, err = min(results.values(), key=lambda r: r[0])
    known_us = {
        label: results[json.dumps(c, sort_keys=True)][0] for label, c in known.items()
    }
    return us, cfg, err, known_us, len(results)


def worker(gpu, jobs, q):
    os.environ["HIP_VISIBLE_DEVICES"] = str(gpu)
    import torch

    for n, k, m in jobs:
        t0 = time.time()
        q.put((n, k, m, *tune_job(n, k, m), time.time() - t0))
        torch.cuda.empty_cache()
    q.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gpus = [int(g) for g in a.gpus.split(",")]
    per_gpu = [JOBS[i :: len(gpus)] for i in range(len(gpus))]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=worker, args=(g, js, q))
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
        n, k, m, us, cfg, err, ref_us, count, dt = r
        rows.append({"N": n, "K": k, "M": m, "us": us, "cfg": cfg, "rel_err": err,
                     "known_us": ref_us, "configs_tried": count,
                     "seconds": dt})  # fmt: skip
        known = " ".join(f"{label} {t:.2f}" for label, t in ref_us.items())
        print(f"N={n} K={k} M={m}: {us:.2f} us ({known}) {count} cfgs {dt:.0f}s {cfg}")
    for p in procs:
        p.join()
    by_shape = {}
    for r in rows:
        by_shape.setdefault((r["N"], r["K"]), {})[r["M"]] = r["cfg"]
    for (n, k), cfgs in by_shape.items():
        with open(os.path.join(a.out, config_name(n, k, DEVICE)), "w") as f:
            json.dump({str(m): cfgs[m] for m in sorted(cfgs)}, f, indent=4)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(sorted(rows, key=lambda r: (r["M"], r["N"], r["K"])), f, indent=1)


if __name__ == "__main__":
    main()
