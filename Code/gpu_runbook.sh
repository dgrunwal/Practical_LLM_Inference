#!/usr/bin/env bash
# GPU runbook: every command the GPU labs need, in chapter order. Not run by run_all.sh.
# Copy one block at a time into a terminal on a machine with an NVIDIA GPU.
# Tested flags come from the vLLM, GuideLLM and lm-eval docs (Dec 2026); check them if a
# release renames something.   pip install -r requirements-gpu.txt
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3-0.6B}
URL=http://localhost:8000

ch6_naive() {         # Ch 6: no batching, one request at a time
  python lab6_1_naive_server.py "$MODEL" &
  sleep 60; python lab5_1_benchmark_harness.py --url $URL --n 16; kill %1; }

ch9_vllm() {          # Ch 9: same model, same harness, now with continuous batching + PagedAttention
  vllm serve "$MODEL" --max-model-len 4096 --gpu-memory-utilization 0.85 &
  sleep 90
  python lab5_1_benchmark_harness.py --url $URL --n 64
  python lab9_1_vllm_client.py             # KV usage, prefix hits, running/waiting from /metrics
  kill %1; }

ch9_prefix_ab() {     # Ch 8-9: prefix caching on vs off (run lab9_1 against each)
  vllm serve "$MODEL" --no-enable-prefix-caching    # then: python lab9_1_vllm_client.py
}

ch12_quantized() {    # Ch 12: quantize, serve, benchmark again
  python lab12_2_llmcompressor.py gptq      # or fp8 (needs compute capability 8.9+) or awq
  vllm serve ./Qwen3-0.6B-GPTQ & sleep 90
  python lab5_1_benchmark_harness.py --url $URL --n 64; kill %1; }

ch13_eval() {         # Ch 13: quality check through the server (run once per model variant)
  lm_eval --model local-completions --tasks hellaswag --limit 200 \
    --model_args model=$MODEL,base_url=$URL/v1/completions,tokenized_requests=False,tokenizer=$MODEL,num_concurrent=8
}

ch15_speculative() {  # Ch 15: n-gram (no extra model) and draft-model speculation
  vllm serve "$MODEL" --speculative-config \
    '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_min": 2, "prompt_lookup_max": 5}'
  # vllm serve Qwen/Qwen3-8B --speculative-config \
  #   '{"method": "draft_model", "model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 5}'
}

ch16_tensor_parallel() {  # Ch 16: needs 2+ GPUs
  vllm serve Qwen/Qwen3-8B --tensor-parallel-size 2
}

ch18_guidellm() {     # Ch 18: full sweep with GuideLLM, then feed the numbers to lab18_2
  guidellm run --backend kind=openai_http,target=$URL \
    --profile kind=synchronous --constraint kind=max_requests,count=20 \
    --data kind=synthetic_text,prompt_tokens=256,output_tokens=128
  guidellm run --backend kind=openai_http,target=$URL \
    --profile kind=sweep --constraint kind=max_duration,seconds=60 \
    --data kind=synthetic_text,prompt_tokens=512,output_tokens=128
  # Results: benchmarks.json and benchmarks.csv in the current directory.
}

ch19_stack() {        # Ch 19: vLLM + Prometheus + Grafana
  (cd deploy && MODEL=$MODEL docker compose up -d)
  echo "Grafana: http://localhost:3000 (admin/admin), Prometheus: http://localhost:9090"
}

"${1:-ch9_vllm}"
