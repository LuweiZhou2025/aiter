"""Few-shot GSM8K (same prompts/stops/parsing as sglang.test.few_shot_gsm8k), saving per-question results.

usage: python gsm8k_eval.py --port 30000 --out result.json [--num-questions 1319] [--parallel 256]
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.test.few_shot_gsm8k import (
    INVALID,
    get_answer_value,
    get_few_shot_examples,
    get_one_example,
)
from sglang.utils import download_and_cache_file, read_jsonl

URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--out", required=True)
    p.add_argument("--num-questions", type=int, default=1319)
    p.add_argument("--num-shots", type=int, default=8)
    p.add_argument("--parallel", type=int, default=256)
    p.add_argument("--max-new-tokens", type=int, default=512)
    args = p.parse_args()

    lines = list(read_jsonl(download_and_cache_file(URL)))
    shots = get_few_shot_examples(lines, args.num_shots)
    n = min(args.num_questions, len(lines))
    prompts = [shots + get_one_example(lines, i, False) for i in range(n)]
    labels = [get_answer_value(lines[i]["answer"]) for i in range(n)]

    url = f"http://127.0.0.1:{args.port}/generate"
    params = {
        "temperature": 0,
        "max_new_tokens": args.max_new_tokens,
        "stop": ["Question", "Assistant:", "<|separator|>"],
    }

    def run(i):
        for attempt in range(3):
            try:
                r = requests.post(url, json={"text": prompts[i], "sampling_params": params}, timeout=3600)
                r.raise_for_status()
                j = r.json()
                return j["text"], j["meta_info"]["completion_tokens"]
            except Exception as exc:  # noqa: BLE001
                err = repr(exc)
                time.sleep(2)
        return None, err

    tic = time.perf_counter()
    with ThreadPoolExecutor(args.parallel) as ex:
        outs = list(ex.map(run, range(n)))
    latency = time.perf_counter() - tic

    preds = [get_answer_value(t) if t is not None else INVALID for t, _ in outs]
    correct = [int(p_ == l) for p_, l in zip(preds, labels)]
    acc = sum(correct) / n
    invalid = sum(p_ == INVALID for p_ in preds) / n
    tokens = sum(c for t, c in outs if t is not None)
    res = {
        "accuracy": acc,
        "invalid": invalid,
        "num_questions": n,
        "latency_s": latency,
        "output_tok_per_s": tokens / latency,
        "errors": sum(t is None for t, _ in outs),
        "preds": preds,
        "labels": labels,
        "correct": correct,
        "outputs": [t for t, _ in outs],
    }
    json.dump(res, open(args.out, "w"))
    print(f"Accuracy: {acc:.4f}  Invalid: {invalid:.4f}  Latency: {latency:.1f} s  "
          f"Output throughput: {tokens / latency:.1f} tok/s  errors={res['errors']}")


if __name__ == "__main__":
    main()
