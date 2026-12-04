#!/usr/bin/env bash
set -euo pipefail

unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES PYTHONPATH _HCU_ADAPTER_ACTIVE_HOST
export PYTHONPATH=/workspace/sglang-plugin-das
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCU_ADAPTER_HOST=sglang HCU_SLIMQUANT=0 SGLANG_PLUGINS=hcu
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 SGLANG_USE_LIGHTOP_CHANNEL_FP8=1
export USE_DCU_CUSTOM_ALLREDUCE=0 SGLANG_USE_AITER_AR=0
export SGLANG_DSA_HCU_MQA_LOGITS_WORKSPACE_GB=0.25

mkdir -p /workspace/glm54-deploy/logs

exec python3 -u -m hcu_sglang \
  --model-path /models/GLM-5.4-1119-Channel-FP8 \
  --speculative-algorithm EAGLE \
  --speculative-draft-model-path /models/GLM-5.4-1119-Channel-FP8 \
  --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --served-model-name glm-5.4 \
  --tp-size 8 --ep-size 1 --pp-size 1 --dp-size 1 --attn-cp-size 1 \
  --language-model-only --dtype bfloat16 --kv-cache-dtype bf16 \
  --attention-backend dsa \
  --dsa-prefill-backend flashmla_sparse --dsa-decode-backend flashmla_sparse \
  --moe-runner-backend aiter \
  --disable-shared-experts-fusion --disable-custom-all-reduce --disable-cuda-graph \
  --page-size 64 --mem-fraction-static 0.80 \
  --context-length 1048576 \
  --chunked-prefill-size 8192 --max-running-requests 64 \
  --dist-timeout 10000 --watchdog-timeout 3600 --random-seed 31 \
  --host 0.0.0.0 --port 30000 \
  2>&1 | tee -a /workspace/glm54-deploy/logs/service_tp8_mtp.log
