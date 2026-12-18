"""Every row of the DSV4.1-Flash bpreshuffle table dispatches: at its own M and at an
M that pads to it, aiter.gemm_a16w8_blockscale_bpreshuffle (A16W8 off) looks up the
row and runs its kernel; the output matches a dequantized FP32 reference."""

import sys
from unittest import mock

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.core import AITER_CONFIGS
from aiter.ops.gemm_op_a8w8 import get_CKGEMM_config
from aiter.ops.gemm_op_common import get_padded_m
from aiter.ops.shuffle import shuffle_weight

torch.set_default_device("cuda")
table = sys.argv[1]
d = pd.read_csv(table)
merged = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_FILE
bad = 0
for (n, kp), g in d.groupby(["N", "K"], sort=False):
    k = 576 if kp == 640 else kp
    w = torch.randn((n, kp)) / 10
    w[:, k:] = 0
    q = w.to(dtypes.fp8)
    s = torch.rand((-(-n // 128), kp // 128)) * 1e-2 + 1e-2
    wq = shuffle_weight(q, (16, 16))
    deq = (q.float() * s.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1))[:, :k]
    for row in g.sort_values("M").itertuples():
        m2 = row.M // 2 + 1
        for m in sorted({row.M} | ({m2} if get_padded_m(m2, n, kp, 1) == row.M else set())):
            cfg = get_CKGEMM_config(m, n, kp, merged)
            ok_cfg = cfg is not None and cfg["kernelName"] == row.kernelName
            x = torch.randn((m, k)).to(torch.bfloat16)
            with mock.patch(
                "aiter.ops.gemm_op_a16w8._a16w8_blockscale_max_m", return_value=0
            ):
                out = aiter.gemm_a16w8_blockscale_bpreshuffle(x, wq, s)
            ref = x.float() @ deq.t()
            rel = float((out.float() - ref).norm() / ref.norm())
            if not ok_cfg or not rel < 0.05:
                bad += 1
                print(f"BAD M={m} N={n} K={kp} rel={rel:.3g} cfg={cfg and cfg['kernelName']} want={row.kernelName}")
        print(f"N={n} K={kp} M={row.M} {row.libtype:6s} rel={rel:.2e}", flush=True)
print("rows", len(d), "bad", bad)
