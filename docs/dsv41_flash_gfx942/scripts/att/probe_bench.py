"""Kernel-level timing and per-WG phase stamps for the gfx942 pf1 blockscale GEMM at prefill shapes.

For each (N, K) at M tokens: CUDA-graph time of aiter PR #8765's kernel (the S1 path), the pyhip pf1 probe with
early_barrier 0/1, the probe without C stores, and BF16 hipBLASLt. Then one stamped launch (probe, eb=0) gives
per-WG prologue / K loop / epilogue (s_memrealtime, 100 MHz) for every WG and the loop SCLK.

usage: HIP_VISIBLE_DEVICES=7 python probe_bench.py [--m 16384] [N,K ...]
"""

import argparse
import sys

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.shuffle import shuffle_weight

sys.path.insert(0, "/tmp/att")
from pf1_probe import compile_gemm_a8w8_blockscale_gfx942_2x4_lds_pf1 as compile_probe  # noqa: E402

from sglang.srt.layers.quantization import mxfp8_block128_gfx942 as b128  # noqa: E402

SHAPES = [(1792, 5120), (8192, 1280), (5120, 2048), (4096, 1280), (5120, 1024), (8192, 8192)]
CUS = 304


def graph_time(fn, reps=20):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    times = []
    for _ in range(7):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) * 1000 / reps)
    return sorted(times)[3]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("shapes", nargs="*")
    p.add_argument("--m", type=int, default=16384)
    a = p.parse_args()
    shapes = [tuple(map(int, s.split(","))) for s in a.shapes] or SHAPES
    run_gemm, name = b128._flydsl_gemm()
    m = a.m
    for n, k in shapes:
        torch.manual_seed(0)
        x = (torch.randn(m, k, device="cuda") / 4).to(torch.float8_e4m3fnuz)
        w = shuffle_weight((torch.randn(n, k, device="cuda") / 4).to(torch.float8_e4m3fnuz), layout=(16, 16))
        sa = torch.rand(k // 128, m, device="cuda") + 0.5
        sb = torch.rand((n + 127) // 128, k // 128, device="cuda") + 0.5
        out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        grid = (m + 255) // 256 * ((n + 255) // 256)
        stamps = torch.zeros(grid, 8, 8, dtype=torch.int64, device="cuda")
        xb = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        wb = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)

        def probe(eb, store_c, st=None, coal=False):
            launch = compile_probe(n, k, True, eb, True, st is not None, store_c, 0, coal)
            tensors = ((fx.Int32, x), (fx.Int32, w), (fx.Int32, out), (fx.Float32, sa), (fx.Float32, sb),
                       (fx.Int32, out if st is None else st))

            def args():  # the stream must be read at call time so graph capture sees the capture stream
                return [flyc.from_c_void_p(t, p.data_ptr()) for t, p in tensors] + [m, torch.cuda.current_stream()]

            compiled = flyc.compile(launch, *args())
            return lambda: compiled(*args())

        fl = 2 * m * n * k
        t = {
            "pr8765": graph_time(lambda: run_gemm(x, w, sa, sb, out, name, preshuffle_b=True)),
            "eb0": graph_time(probe(0, True)),
            "eb1": graph_time(probe(1, True)),
            "eb0_nostore": graph_time(probe(0, False)),
            "eb0_coalesced": graph_time(probe(0, True, coal=True)),
            "bf16": graph_time(lambda: torch.nn.functional.linear(xb, wb)),
        }
        tiles = grid
        rounds = -(-tiles // CUS)
        print(f"N={n} K={k} M={m}: {tiles} tiles = {tiles / CUS:.2f} rounds (tail eff {tiles / (CUS * rounds) * 100:.1f}%)")
        print("  time us / TFLOPS: " + ", ".join(f"{key} {v:.1f} / {fl / v / 1e6:.0f}" for key, v in t.items())
              + f" | FP8(PR)/BF16 {t['bf16'] / t['pr8765']:.2f}x, eb1/BF16 {t['bf16'] / t['eb1']:.2f}x, "
              f"coalesced/BF16 {t['bf16'] / t['eb0_coalesced']:.2f}x, no-store/BF16 {t['bf16'] / t['eb0_nostore']:.2f}x")
        for coal in (False, True):
            stamped_phases(probe(0, True, stamps, coal), stamps, k, "coalesced" if coal else "default ")
        del x, w, sa, sb, out, xb, wb, stamps
        torch.cuda.empty_cache()


def stamped_phases(stamped, stamps, k, label):
    # Stamped launches right after the timed ones (same power state).
    for _ in range(3):
        stamps.zero_()
        stamped()
    torch.cuda.synchronize()
    st = stamps.double()
    mt0, mt1, rt0, rt1, mte, rte, mtx, rtx = (st[..., i] for i in range(8))
    sclk = ((mt1 - mt0) / (rt1 - rt0) / 10).median().item()  # GHz
    eff = (4096 * (k // 128) / (mt1 - mt0)).median().item()
    wg_entry, wg_exit = rte.min(1).values, rtx.max(1).values
    pro = (rt0.min(1).values - wg_entry) / 100  # us
    loop = (rt1.max(1).values - rt0.min(1).values) / 100
    epi = (wg_exit - rt1.max(1).values) / 100
    span = (wg_exit.max() - wg_entry.min()).item() / 100
    busy = ((wg_exit - wg_entry).sum().item() / 100) / (CUS * span)
    wg = (pro + loop + epi).mean().item()
    print(f"  stamped WG eb0 {label}: prologue {pro.mean():.2f} us ({pro.mean() / wg * 100:.1f}%), loop {loop.mean():.2f} us "
          f"({loop.mean() / wg * 100:.1f}%), epilogue {epi.mean():.2f} us ({epi.mean() / wg * 100:.1f}%) | loop MFMA eff p50 {eff * 100:.1f}%, "
          f"loop SCLK {sclk:.2f} GHz | span {span:.1f} us, CU busy {busy * 100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
