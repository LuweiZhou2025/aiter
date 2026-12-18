"""Sum GPU kernel time by kernel name in a torch profiler trace (.json or .json.gz), top N,
then by category (dense FP8 GEMM, MoE, attention, all-reduce, ...)."""

import gzip
import json
import re
import sys
from collections import defaultdict

CATEGORIES = [  # first match wins
    ("dense GEMM: S1 (FlyDSL pf1 / CK blockscale)", r"gemm_a8w8_blockscale|multi_d_blockscale"),
    ("dense GEMM: Triton 32x32", r"_w8a8_block_fp8_matmul|_reduce_block_fp8_split_k"),
    ("dense act quant (1x128 aiter / 1x32 Triton)", r"_per_token_group_quant_8bit|dynamic_per_group_scaled_quant_kernelIDF16bDB8_Li32ELi128ELb1E"),
    ("hipBLASLt BF16 GEMM", r"^Cijk_Alik_Bljk_BBS"),
    ("hipBLASLt FP32 GEMM (mHC)", r"^Cijk_"),
    ("MoE (routed experts)", r"moe|Moe|topk|dynamic_per_group_scaled_quant"),
    ("attention + indexer", r"attn|mqa_logits|indexer|compress|flash|_fused_gather|rotary|rope"),
    ("all-reduce / comm", r"allreduce|cross_device_reduce|nccl|quickreduce|all_gather|reduce_scatter"),
    ("mHC + norms + elementwise", r"mhc|hc_split|rmsnorm|elementwise|reduce_kernel|pow_tensor|copy_kernel|Functor"),
    ("engram", r"engram"),
]


def main(path, top=25):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        trace = json.load(f)
    events = trace["traceEvents"] if isinstance(trace, dict) else trace
    total = defaultdict(float)
    count = defaultdict(int)
    for e in events:
        if e.get("ph") != "X" or e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        name = e.get("name", "?")
        total[name] += e.get("dur", 0.0)
        count[name] += 1
    grand = sum(total.values())
    print(f"total GPU time {grand / 1e3:.1f} ms over {sum(count.values())} kernels")
    for name, t in sorted(total.items(), key=lambda kv: -kv[1])[:top]:
        print(f"{t / 1e3:9.2f} ms {100 * t / grand:5.1f}% {count[name]:6d}  {name[:110]}")
    cats = defaultdict(float)
    for name, t in total.items():
        cat = next((c for c, pat in CATEGORIES if re.search(pat, name)), "other")
        cats[cat] += t
    print("by category:")
    for cat, t in sorted(cats.items(), key=lambda kv: -kv[1]):
        print(f"{t / 1e3:9.2f} ms {100 * t / grand:5.1f}%  {cat}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 25)
