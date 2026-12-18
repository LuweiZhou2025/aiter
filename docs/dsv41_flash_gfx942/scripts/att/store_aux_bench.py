"""C-store cache policy (aux bits: 1 sc0, 2 nt, 16 sc1) vs kernel time for the pf1 probe at M=16384."""

import sys

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.shuffle import shuffle_weight

sys.path.insert(0, "/tmp/att")
from pf1_probe import compile_gemm_a8w8_blockscale_gfx942_2x4_lds_pf1 as compile_probe  # noqa: E402
from probe_bench import graph_time  # noqa: E402

SHAPES = [(1792, 5120), (8192, 1280), (5120, 2048), (4096, 1280), (5120, 1024)]
AUX = {"default": 0, "sc0": 1, "nt": 2, "sc0|nt": 3, "sc1": 16, "sc0|sc1": 17, "nt|sc1": 18}

m = 16384
for n, k in SHAPES:
    x = (torch.randn(m, k, device="cuda") / 4).to(torch.float8_e4m3fnuz)
    w = shuffle_weight((torch.randn(n, k, device="cuda") / 4).to(torch.float8_e4m3fnuz), layout=(16, 16))
    sa = torch.rand(k // 128, m, device="cuda") + 0.5
    sb = torch.rand((n + 127) // 128, k // 128, device="cuda") + 0.5
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    tensors = ((fx.Int32, x), (fx.Int32, w), (fx.Int32, out), (fx.Float32, sa), (fx.Float32, sb), (fx.Int32, out))

    def args():
        return [flyc.from_c_void_p(t, p.data_ptr()) for t, p in tensors] + [m, torch.cuda.current_stream()]

    res = {}
    ref = None
    for name, aux in AUX.items():
        compiled = flyc.compile(compile_probe(n, k, True, 0, True, False, True, aux), *args())
        out.zero_()
        compiled(*args())
        torch.cuda.synchronize()
        if ref is None:
            ref = out.clone()
        assert torch.equal(out, ref), name
        res[name] = graph_time(lambda: compiled(*args()))
    base = res["default"]
    print(f"N={n} K={k}: " + ", ".join(f"{name} {t:.1f} us ({(base / t - 1) * 100:+.1f}%)" for name, t in res.items()), flush=True)
