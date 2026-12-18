"""Tune sglang's Triton `_w8a8_block_fp8_matmul` for block [32, 32] (V4.1 MXFP8 weights) on gfx942.

Two stages per (N, K, M): a tile sweep (BLOCK_M/N, warps, GROUP_M), then the AMD knobs
(num_stages, waves_per_eu, matrix_instr_nonkdim, kpack) and GROUP_M around the best tiles.
Timing is CUDA-graph replay (pure GPU time). BLOCK_SIZE_K must equal 32 (one scale per K tile).

usage: python tune_triton_block32.py --out /tmp/sgl_env/tune [--gpus 4,5,6,7] [--shapes N,K ...] [--ms ...]
Writes sglang config JSONs into --out (file names as in kernels/ops/gemm/configs).
"""

import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
import time

SHAPES = [  # per-rank (N, K) at TP4 / TP8 for DeepSeek-V4.1-Flash
    (1792, 5120), (8192, 1280), (5120, 2048), (1152, 5120), (5120, 576),
    (4096, 1280), (25600, 6144), (5120, 1024), (576, 5120), (5120, 288),
]
MS = [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
DEVICE_NAME = "AMD_Instinct_MI300X"


def stage1_space(M):
    out = []
    bms = [bm for bm in (16, 32, 64, 128, 256) if bm <= max(32, 1 << (M - 1).bit_length())]
    for bm, bn, w, gm in itertools.product(bms, (16, 32, 64, 128, 256), (4, 8), (1, 8)):
        if bm * bn < 64 * w:  # fewer than 16 outputs per lane... skip pathological tiny tiles
            continue
        out.append(dict(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=32, GROUP_SIZE_M=gm,
                        num_warps=w, num_stages=2, waves_per_eu=0, matrix_instr_nonkdim=16, kpack=1))
    if M <= 512:  # split-K / swap-AB kernel (_w8a8_block_fp8_matmul_hopper) for small M
        for bm, bn, sk, sw in itertools.product((16, 32) if M <= 32 else (32, 64), (32, 64, 128),
                                                (1, 2, 4, 8, 16, 32) if M <= 32 else (1, 2, 4, 8, 16),
                                                (False, True)):
            if sk == 1 and not sw:
                continue
            out.append(dict(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=32, GROUP_SIZE_M=1,
                            num_warps=4, num_stages=2, waves_per_eu=0, matrix_instr_nonkdim=16, kpack=1,
                            SPLIT_K=sk, SWAP_AB=sw))
    return out


def stage2_space(bases):
    out = []
    for b in bases:
        for st, wpe, nk, kp in itertools.product((1, 2, 3), (0, 1, 2), (16, 32), (1, 2)):
            out.append({**b, "num_stages": st, "waves_per_eu": wpe, "matrix_instr_nonkdim": nk, "kpack": kp})
    return out


def key(c):
    return tuple(sorted(c.items()))


def worker(gpu, jobs, out_dir, q):
    os.environ["HIP_VISIBLE_DEVICES"] = str(gpu)
    import torch
    import triton

    from sglang.kernels.ops.gemm.fp8_kernel import (
        _reduce_block_fp8_split_k,
        _w8a8_block_fp8_matmul,
        _w8a8_block_fp8_matmul_hopper,
    )

    fp8 = torch.float8_e4m3fnuz
    dev = "cuda"
    parts = {}

    def launch(A, B, As, Bs, C, cfg):
        M, K = A.shape
        N = B.shape[0]
        blocks = triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"])
        args = (M, N, K, 32, 32, A.stride(0), A.stride(1), B.stride(1), B.stride(0), C.stride(0), C.stride(1),
                As.stride(0), As.stride(1), Bs.stride(1), Bs.stride(0))
        sk = cfg.get("SPLIT_K", 1)
        if sk > 1 or cfg.get("SWAP_AB", False):
            out = C
            if sk > 1:
                if (sk, M, N) not in parts:
                    parts[(sk, M, N)] = torch.empty((sk, M, N), device=dev, dtype=torch.float32)
                out = parts[(sk, M, N)]
            _w8a8_block_fp8_matmul_hopper[(blocks, sk)](
                A, B, out, As, Bs, *args, **cfg, needs_masking=False, USE_INT64_OFFSETS=False)
            if sk > 1:
                _reduce_block_fp8_split_k[(triton.cdiv(M * N, 256),)](out, C, M * N, sk, 256)
        else:
            _w8a8_block_fp8_matmul[(blocks,)](
                A, B, C, As, Bs, *args, **cfg, needs_masking=False, USE_INT64_OFFSETS=False)

    def timeit(fn):
        fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        est = e0.elapsed_time(e1)  # ms
        n = max(1, min(100, int(4.0 / max(est, 1e-3))))
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
            for _ in range(n):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g.replay()
        torch.cuda.synchronize()
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1000 / n  # us

    for N, K, M in jobs:
        t0 = time.time()
        torch.manual_seed(0)
        A = (torch.randn(M, K, device=dev) * 2).to(fp8)
        B = (torch.randn(N, K, device=dev) * 2).to(fp8)
        As = torch.rand(M, K // 32, device=dev) * 1e-2 + 1e-3
        Bs = torch.rand(N // 32, K // 32, device=dev) * 1e-2 + 1e-3
        C = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        ref = (A.float().view(M, K // 32, 32) * As[..., None]).view(M, K) @ (
            B.float().view(N // 32, 32, K // 32, 32) * Bs[:, None, :, None]).view(N, K).t()

        results = {}

        def run(cfgs):
            for cfg in cfgs:
                k = key(cfg)
                if k in results:
                    continue
                try:
                    results[k] = (timeit(lambda: launch(A, B, As, Bs, C, cfg)), cfg)
                except Exception as e:  # compile failure (resources) or invalid combination
                    results[k] = (float("inf"), cfg)

        run(stage1_space(M))
        ranked = sorted(results.values(), key=lambda t: t[0])
        bases = [c for _, c in ranked[:4]]
        run(stage2_space(bases))
        best_t, best = min(results.values(), key=lambda t: t[0])
        run([{**best, "GROUP_SIZE_M": gm} for gm in (1, 4, 8, 16, 32)])
        ranked = sorted(results.values(), key=lambda t: t[0])
        chosen = None
        for t, cfg in ranked[:5]:
            C.zero_()
            launch(A, B, As, Bs, C, cfg)
            torch.cuda.synchronize()
            err = ((C.float() - ref).norm() / ref.norm()).item()
            if err < 1e-2:
                chosen = (t, cfg, err)
                break
        default = dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=32, BLOCK_SIZE_K=32, GROUP_SIZE_M=32, num_warps=4, num_stages=3)
        t_def = timeit(lambda: launch(A, B, As, Bs, C, default))
        q.put((N, K, M, chosen[0], chosen[1], t_def, len(results), time.time() - t0, chosen[2]))
        del A, B, As, Bs, C, ref
        parts.clear()
        torch.cuda.empty_cache()
    q.put(None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--gpus", default="4,5,6,7")
    p.add_argument("--shapes", nargs="*", default=None)
    p.add_argument("--ms", nargs="*", type=int, default=MS)
    args = p.parse_args()
    shapes = [tuple(map(int, s.split(","))) for s in args.shapes] if args.shapes else SHAPES
    gpus = [int(g) for g in args.gpus.split(",")]
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "results.jsonl")
    done = set()
    if os.path.exists(log_path):
        for line in open(log_path):
            r = json.loads(line)
            done.add((r["N"], r["K"], r["M"]))
    jobs = [(N, K, M) for N, K in shapes for M in args.ms if (N, K, M) not in done]
    jobs.sort(key=lambda j: -(j[0] * j[1] * max(j[2], 64)))
    per_gpu, load = [[] for _ in gpus], [0.0] * len(gpus)
    for j in jobs:  # longest-processing-time first
        i = load.index(min(load))
        per_gpu[i].append(j)
        load[i] += j[0] * j[1] * max(j[2], 64) + 5e9
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(g, js, args.out, q)) for g, js in zip(gpus, per_gpu)]
    for pr in procs:
        pr.start()
    finished = 0
    with open(log_path, "a") as f:
        while finished < len(procs):
            r = q.get()
            if r is None:
                finished += 1
                continue
            N, K, M, t, cfg, t_def, n, dt, err = r
            f.write(json.dumps(dict(N=N, K=K, M=M, us=t, cfg=cfg, default_us=t_def, n=n, err=err)) + "\n")
            f.flush()
            print(f"N={N} K={K} M={M}: {t:.1f} us (default {t_def:.1f}, x{t_def / t:.2f}) "
                  f"{n} cfgs {dt:.0f}s {cfg}", flush=True)
    for pr in procs:
        pr.join()
    by_shape = {}
    for line in open(log_path):
        r = json.loads(line)
        by_shape.setdefault((r["N"], r["K"]), {})[r["M"]] = r["cfg"]
    for (N, K), cfgs in by_shape.items():
        name = f"N={N},K={K},device_name={DEVICE_NAME},dtype=fp8_w8a8,block_shape=[32, 32].json"
        with open(os.path.join(args.out, name), "w") as f:
            json.dump({str(m): cfgs[m] for m in sorted(cfgs)}, f, indent=4)
            f.write("\n")
    print("wrote", len(by_shape), "config files to", args.out)


if __name__ == "__main__":
    sys.exit(main())
