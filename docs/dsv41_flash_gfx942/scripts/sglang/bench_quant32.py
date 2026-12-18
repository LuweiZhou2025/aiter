"""Benchmark 1x32 UE8M0 FP8 activation quant kernels on HIP (Triton tile kernel vs old per-group kernel)."""

import sys

import torch
import triton

from sglang.kernels.ops.quantization.fp8_kernel import (
    _per_token_group_quant_8bit_colmajor,
    _per_token_group_quant_8bit_tiles,
    fp8_dtype,
    fp8_max,
)


def ref(x, g=32):
    m, k = x.shape
    xf = x.float().view(m, k // g, g)
    s = torch.clamp(xf.abs().amax(-1), min=1e-10) / fp8_max
    s = torch.exp2(torch.ceil(torch.log2(s)))
    q = torch.clamp(xf / s[..., None], -fp8_max, fp8_max).to(fp8_dtype).view(m, k)
    return q, s


def run_tiles(x, q, s, rows, groups, warps):
    m, k = x.shape
    grid = (triton.cdiv(m, rows), triton.cdiv(k // 32, groups))
    _per_token_group_quant_8bit_tiles[grid](
        x, q, s, m, k, s.stride(0), s.stride(1), 1e-10, -fp8_max, fp8_max,
        GROUP=32, ROWS=rows, GROUPS=groups, SCALE_UE8M0=True, num_warps=warps, num_stages=1,
    )


def run_old(x, q, s):
    m, k = x.shape
    st = torch.empty((k // 32, m), dtype=torch.float32, device=x.device)
    _per_token_group_quant_8bit_colmajor[(m * (k // 32),)](
        x, q, st, 32, k, m, 1e-10, bit8_min=-fp8_max, bit8_max=fp8_max,
        BLOCK=32, num_warps=1, num_stages=1, SCALE_UE8M0=True,
    )
    s.copy_(st.t())


def bench(fn, iters=50):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / iters


CANDS = [(1, 16, 1), (1, 32, 2), (2, 16, 2), (4, 16, 4), (8, 16, 4), (4, 32, 4), (8, 8, 4), (16, 16, 8), (8, 32, 8)]

if __name__ == "__main__":
    shapes = [(16384, 5120), (16384, 1280), (16384, 2048), (16384, 576), (16384, 6144), (16384, 288), (512, 5120), (1, 5120)]
    for m, k in shapes:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 3
        x[:, 7] *= 100
        q_ref, s_ref = ref(x)
        q = torch.empty_like(x, dtype=fp8_dtype)
        s = torch.empty(m, k // 32, device="cuda", dtype=torch.float32)
        res = []
        if m * k <= 16384 * 6144:
            res.append(("old", bench(lambda: run_old(x, q, s))))
            assert torch.equal(s, s_ref) and torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
        for rows, groups, warps in CANDS:
            if groups > k // 32 and groups > 8:
                continue
            q.zero_(), s.zero_()
            run_tiles(x, q, s, rows, groups, warps)
            assert torch.equal(s, s_ref), (rows, groups, warps)
            assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8)), (rows, groups, warps)
            res.append((f"r{rows}g{groups}w{warps}", bench(lambda: run_tiles(x, q, s, rows, groups, warps))))
        best = min(res[1:] if res[0][0] == "old" else res, key=lambda t: t[1])
        gbs = (m * k * 3 + m * k // 32 * 4) / best[1] / 1e3
        print(f"M={m:6d} K={k:5d} " + " ".join(f"{n}={t:.1f}" for n, t in res) + f" | best {best[0]} {best[1]:.1f}us {gbs:.0f}GB/s")
        sys.stdout.flush()
