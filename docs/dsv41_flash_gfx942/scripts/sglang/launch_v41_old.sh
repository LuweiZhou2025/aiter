#!/bin/bash
# usage: launch_v41.sh <port> <log> [extra sglang args...]
# Default TP4 on GPUs 4-7. TP8: HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TP=8 EP=8. CHUNK: chunked prefill size.
source /tmp/sgl_env/env.sh
export PYTHONPATH=${PYTHONPATH//\/tmp\/sglang_main\/python/\/tmp\/sglang_old\/python}
cd /tmp
PORT=$1; LOG=$2; shift 2
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-4,5,6,7}
export SGLANG_USE_ROCM700A=0 TORCH_BLAS_PREFER_HIPBLASLT=1 AITER_BF16_FP8_MOE_BOUND=0 SGLANG_HACK_FLASHMLA_BACKEND=triton
export SGLANG_DSV4_FP4_DEQUANT=${SGLANG_DSV4_FP4_DEQUANT:-1}
nohup python -m sglang.launch_server --model-path /dev/shm/DeepSeek-V4.1-Flash --trust-remote-code \
  --tp ${TP:-4} --ep-size ${EP:-4} --attention-backend dsv4 --page-size 256 --mem-fraction-static ${MEM_FRAC:-0.88} \
  --swa-full-tokens-ratio 0.1 --disable-shared-experts-fusion --chunked-prefill-size ${CHUNK:-8192} \
  --image-processor-backend pil --engram-config '{"placement": "cpu"}' \
  --admin-api-key sgl-admin --host 127.0.0.1 --port $PORT "$@" > $LOG 2>&1 &
echo $! > $LOG.pid
