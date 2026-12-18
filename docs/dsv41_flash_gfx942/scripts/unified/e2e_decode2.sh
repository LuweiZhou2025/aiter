#!/bin/bash
# usage: e2e_decode2.sh <tag>   (server on port 30000)
source /tmp/sgl_env/env.sh >/dev/null 2>&1
cd /tmp/a16w8
for c in 1 32 64 128; do
  n=$(( c < 4 ? 8 : 4 * c ))
  timeout 1800 python -m sglang.benchmark.server_traffic --backend sglang --host 127.0.0.1 --port 30000 \
    --model /dev/shm/DeepSeek-V4.1-Flash --dataset-name random-ids --random-input-len 1024 --random-output-len 256 \
    --random-range-ratio 1 --num-prompts $n --max-concurrency $c > e2e2_$1_c$c.log 2>&1
  tpot=$(grep "Median TPOT" e2e2_$1_c$c.log | awk '{print $NF}')
  itl=$(grep "Median ITL" e2e2_$1_c$c.log | awk '{print $NF}')
  thr=$(grep "^Output token throughput" e2e2_$1_c$c.log | awk '{print $NF}')
  echo "$1 concurrency=$c prompts=$n medianTPOT=${tpot}ms medianITL=${itl}ms output_tok/s=$thr"
done
