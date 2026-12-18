#!/bin/bash
# usage: e2e_prefill2.sh <tag>   (server on port 30000, radix cache off)
# Each case runs once to warm up (JIT compiles of first-used kernels) and once measured.
source /tmp/sgl_env/env.sh >/dev/null 2>&1
cd /tmp/a16w8
run() {  # name input_len num_prompts concurrency tag
  for pass in warm meas; do
    timeout 1800 python -m sglang.benchmark.server_traffic --backend sglang --host 127.0.0.1 --port 30000 \
      --model /dev/shm/DeepSeek-V4.1-Flash --dataset-name random-ids --random-input-len $2 --random-output-len 1 \
      --random-range-ratio 1 --num-prompts $3 --max-concurrency $4 > e2e_prefill2_$5_$1_$pass.log 2>&1
  done
  f=e2e_prefill2_$5_$1_meas.log
  ttft=$(grep "Median TTFT" $f | awk '{print $NF}')
  mttft=$(grep "Mean TTFT" $f | awk '{print $NF}')
  inthr=$(grep "^Input token throughput" $f | awk '{print $NF}')
  echo "$5 $1 in=$2 prompts=$3 conc=$4 medianTTFT=${ttft}ms meanTTFT=${mttft}ms input_tok/s=$inthr"
}
run in8k 8192 16 1 $1
run in2k 2048 32 1 $1
run in512 512 64 1 $1
run in1k_c8 1024 128 8 $1
run in8k_c4 8192 32 4 $1
