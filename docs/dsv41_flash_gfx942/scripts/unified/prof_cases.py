"""Per-kernel device times (torch profiler) of the old and new paths of unified_ab.py,
hot weights (one copy) and cold weights (copies past the MALL)."""

import sys
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, "/tmp/a16w8")
from unified_ab import SHAPES, make_weight, new_path, old_path  # noqa: E402

cases = [(s, int(m)) for s, m in (a.split(":") for a in sys.argv[1:])]
for name, m in cases:
    n, k = SHAPES[name]
    wq, ws = make_weight(n, k)
    copies = max(4, min(256, -(-(1 << 30) // wq.numel())))
    weights = [wq] + [wq.clone() for _ in range(copies - 1)]
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    for label, f in (("old", old_path), ("new", new_path)):
        for temp, ws_list in (("hot", [wq]), ("cold", weights)):
            for w in ws_list[:4]:
                f(x, w, ws)
            torch.cuda.synchronize()
            iters = 64
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for i in range(iters):
                    f(x, ws_list[i % len(ws_list)], ws)
                torch.cuda.synchronize()
            per = defaultdict(float)
            for e in prof.events():
                if e.device_type == torch.autograd.DeviceType.CUDA:
                    per[e.name[:70]] += e.device_time_total / iters
            total = sum(per.values())
            parts = ", ".join(f"{v:.1f} {k_}" for k_, v in sorted(per.items(), key=lambda t: -t[1]))
            print(f"{name:12s} M={m:5d} {label} {temp:4s} total {total:7.1f} us: {parts}", flush=True)
    del weights, wq
    torch.cuda.empty_cache()
