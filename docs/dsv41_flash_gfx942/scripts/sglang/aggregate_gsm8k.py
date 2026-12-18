"""Aggregate repeated GSM8K runs per config: per-run accuracy, mean, std, 95% CI of mean differences."""

import glob
import json
import math
import statistics as st

CONFIGS = {
    "S1 + PR #8765": "/tmp/gsm8k_s1_run*.json",
    "Triton 32x32 (previous MXFP8)": "/tmp/gsm8k_triton_run*.json",
    "BF16 expansion (upstream default)": "/tmp/gsm8k_bf16_run*.json",
}


def runs(pattern):
    out = []
    for p in sorted(glob.glob(pattern), key=lambda s: int(s.split("run")[-1].split(".")[0])):
        r = json.load(open(p))
        out.append((p, r["accuracy"], r["correct"], r["latency_s"]))
    return out


data = {k: runs(v) for k, v in CONFIGS.items()}
for k, rs in data.items():
    accs = [a for _, a, _, _ in rs]
    print(f"{k}: n={len(accs)} mean {st.mean(accs):.4f} std {st.stdev(accs):.4f} "
          f"min {min(accs):.4f} max {max(accs):.4f}  runs {' '.join(f'{a:.4f}' for a in accs)}")

names = list(data)
ref = names[0]
for other in names[1:]:
    a = [x for _, x, _, _ in data[ref]]
    b = [x for _, x, _, _ in data[other]]
    d = st.mean(a) - st.mean(b)
    se = math.sqrt(st.variance(a) / len(a) + st.variance(b) / len(b))
    print(f"{ref} - {other}: {d * 100:+.2f} pt, 95% CI [{(d - 1.96 * se) * 100:+.2f}, {(d + 1.96 * se) * 100:+.2f}] pt")

# Per-question solve rate pooled over runs: how many questions differ systematically.
for k, rs in data.items():
    n = len(rs[0][2])
    rate = [sum(r[2][i] for r in rs) / len(rs) for i in range(n)]
    always = sum(x == 1 for x in rate)
    never = sum(x == 0 for x in rate)
    print(f"{k}: always correct {always}, never correct {never}, flaky {n - always - never} of {n}")
