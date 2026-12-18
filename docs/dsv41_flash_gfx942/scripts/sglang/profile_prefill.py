"""Profile one 8192-token prefill forward on a running server and summarize GPU kernel time (TP0).

usage: python profile_prefill.py --port 30000 --out /tmp/prof_x
"""

import argparse
import glob
import os
import random
import subprocess
import sys
import time

import requests

HDR = {"Authorization": "Bearer sgl-admin"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--out", required=True)
    p.add_argument("--len", type=int, default=8192)
    args = p.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(7)

    def gen():
        ids = [rng.randrange(1000, 100000) for _ in range(args.len)]
        t = time.perf_counter()
        r = requests.post(base + "/generate", json={"input_ids": ids, "sampling_params": {"max_new_tokens": 1}}, timeout=900)
        r.raise_for_status()
        return time.perf_counter() - t

    for _ in range(2):
        print(f"warm-up prefill {args.len} tokens: {gen():.3f} s")
    r = requests.post(base + "/start_profile", headers=HDR, timeout=60,
                      json={"output_dir": args.out, "num_steps": 1, "activities": ["GPU"]})
    print("start_profile", r.status_code, r.text[:200])
    print(f"profiled prefill: {gen():.3f} s")
    # The profiler stops at the start of the next step, so run one more.
    requests.post(base + "/generate", json={"text": "hi", "sampling_params": {"max_new_tokens": 2}}, timeout=300)
    for _ in range(120):
        files = glob.glob(os.path.join(args.out, "**", "*TP-0*"), recursive=True)
        if files:
            break
        time.sleep(5)
    time.sleep(10)
    files = sorted(glob.glob(os.path.join(args.out, "**", "*TP-0*"), recursive=True))
    print(files)
    if files:
        subprocess.run([sys.executable, "/tmp/sgl_env/trace_summary.py", files[0], "30"], check=False)


if __name__ == "__main__":
    main()
