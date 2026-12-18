"""pf1 probe: default epilogue (buffer_store_dwordx2, 16 rows x 32 B per instruction) vs LDS-staged coalesced
epilogue (buffer_store_dwordx4, full 512 B rows). Checks bitwise-equal outputs, then times both."""

import sys

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.shuffle import shuffle_weight

sys.path.insert(0, "/tmp/att")
from pf1_probe import compile_gemm_a8w8_blockscale_gfx942_2x4_lds_pf1 as compile_probe  # noqa: E402
from probe_bench import graph_time  # noqa: E402

from sglang.srt.layers.quantization import mxfp8_block128_gfx942 as b128  # noqa: E402

run_gemm, name = b128._flydsl_gemm()


def case(m, n, k, timing=True):
    torch.manual_seed(0)
    x = (torch.randn(m, k, device="cuda") / 4).to(torch.float8_e4m3fnuz)
    w = shuffle_weight((torch.randn(n, k, device="cuda") / 4).to(torch.float8_e4m3fnuz), layout=(16, 16))
    sa = torch.rand(k // 128, m, device="cuda") + 0.5
    sb = torch.rand((n + 127) // 128, k // 128, device="cuda") + 0.5
    out = torch.full((m, n), 7.0, device="cuda", dtype=torch.bfloat16)
    tensors = ((fx.Int32, x), (fx.Int32, w), (fx.Int32, out), (fx.Float32, sa), (fx.Float32, sb), (fx.Int32, out))

    def args():
        return [flyc.from_c_void_p(t, p.data_ptr()) for t, p in tensors] + [m, torch.cuda.current_stream()]

    ref = torch.empty_like(out)
    run_gemm(x, w, sa, sb, ref, name, preshuffle_b=True)
    res = {}
    for label, eb, coal in (("eb0", 0, False), ("eb0+coalesced", 0, True), ("eb1+coalesced", 1, True)):
        compiled = flyc.compile(compile_probe(n, k, True, eb, True, False, True, 0, coal), *args())
        out.fill_(7.0)
        compiled(*args())
        torch.cuda.synchronize()
        assert torch.equal(out, ref), (label, m, n, k, (out != ref).sum().item())
        if timing:
            res[label] = graph_time(lambda: compiled(*args()))
    if timing:
        res["pr8765"] = graph_time(lambda: run_gemm(x, w, sa, sb, out, name, preshuffle_b=True))
        xb = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        wb = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        res["bf16"] = graph_time(lambda: torch.nn.functional.linear(xb, wb))
        fl = 2 * m * n * k
        base = res["pr8765"]
        print(f"N={n} K={k} M={m}: " + ", ".join(f"{lbl} {t:.1f} us / {fl / t / 1e6:.0f} TF" for lbl, t in res.items())
              + f" | coalesced vs PR {base / res['eb0+coalesced']:.3f}x, FP8/BF16 PR {res['bf16'] / base:.2f}x -> "
              f"coalesced {res['bf16'] / res['eb0+coalesced']:.2f}x / +eb1 {res['bf16'] / res['eb1+coalesced']:.2f}x", flush=True)


for m, n, k in ((300, 576, 5120), (16384 - 100, 1792, 640), (1000, 5120, 1024)):
    case(m, n, k, timing=False)
print("bitwise checks passed (M/N tails)")
for n, k in ((1792, 5120), (8192, 1280), (5120, 2048), (4096, 1280), (5120, 1024), (576, 5120), (1152, 5120), (5120, 640), (25600, 6144)):
    case(16384, n, k)
