"""Prefill throughput: N random-token prompts of length L, 1 output token each, all submitted at once.

usage: python bench_prefill.py --port 30000 [--num 32] [--len 8192] [--seed 0]
"""

import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor

import requests


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--num", type=int, default=32)
    p.add_argument("--len", type=int, default=8192)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    url = f"http://127.0.0.1:{args.port}/generate"
    rng = random.Random(args.seed)
    prompts = [[rng.randrange(1000, 100000) for _ in range(args.len)] for _ in range(args.num)]

    def run(ids):
        r = requests.post(url, json={"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": 1}}, timeout=3600)
        r.raise_for_status()

    def flush():
        r = requests.post(f"http://127.0.0.1:{args.port}/flush_cache", timeout=60,
                          headers={"Authorization": "Bearer sgl-admin"})
        r.raise_for_status()  # without the admin key it is a 401 and the radix cache stays warm

    flush()
    run(prompts[0])  # warm up (JIT for the full-length shapes)
    flush()
    tic = time.perf_counter()
    with ThreadPoolExecutor(args.num) as ex:
        list(ex.map(run, prompts))
    dt = time.perf_counter() - tic
    print(f"{args.num} x {args.len} tokens in {dt:.2f} s -> {args.num * args.len / dt:.0f} prefill tok/s")


if __name__ == "__main__":
    main()
