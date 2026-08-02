#!/bin/bash
# Speculative decoding test launcher — MTP (built into Qwen3.6-35B)
# vLLM 0.26: --spec-method mtp uses the model's own MTP head.
# No external draft model needed (qwen3.5-2b auto-detects as MTP module and
# mismatches — dense weights vs MoE MTP predictor shape).
source ~/vllm/bin/activate
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
CUDA_VISIBLE_DEVICES=0,1 vllm serve /home/ahmed/models/qwen3.6-35b-a3b-awq \
    --tensor-parallel-size 2 \
    --dtype bfloat16 \
    --max-model-len 262144 \
    --max-num-seqs 32 \
    --max-num-batched-tokens 32768 \
    --gpu-memory-utilization 0.80 \
    --kv-cache-dtype fp8 \
    --attention-backend flashinfer \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --spec-method mtp \
    --spec-tokens 3 \
    --port 8000
