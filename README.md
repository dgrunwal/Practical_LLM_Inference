# Practical LLM Inference: lab code

The runnable code that goes with the book **Practical LLM Inference**. There are 26 lab scripts across 19 chapters, from "what does a token cost?" up to running vLLM with Prometheus and Grafana in production.

The book's approach is **learn by practicing**. Each chapter has one or more labs, and each lab is a short Python file (most are under 150 lines) that prints its results part by part. The book shows that output and explains it line by line, so run the lab next to the chapter and compare.

> **No GPU? No problem.** 23 of the 26 labs run on an ordinary laptop with only Python and NumPy. All 23 take about 10 seconds in total. The GPU labs are optional, and the book shows CPU-only ways to try most of them, including running vLLM itself on a CPU.

---

## Contents

- [Quick start (CPU, about 2 minutes)](#quick-start-cpu-about-2-minutes)
- [What you need: hardware tiers](#what-you-need-hardware-tiers)
- [Setup in detail](#setup-in-detail)
- [Labs by chapter](#labs-by-chapter)
- [Shared modules](#shared-modules)
- [GPU runbook](#gpu-runbook)
- [Production stacks (Chapter 19)](#production-stacks-chapter-19)
- [Checking your output](#checking-your-output)
- [Troubleshooting](#troubleshooting)
- [Notes on versions and numbers](#notes-on-versions-and-numbers)

---

## Quick start (CPU, about 2 minutes)

Works on Linux, macOS, or Windows through **WSL (Ubuntu)**. On Windows, use the Ubuntu terminal for every command in this README, not Command Prompt or PowerShell.

```bash
git clone https://github.com/dgrunwal/Practical_LLM_Inference.git
cd Practical_LLM_Inference

python3 -m venv ~/.venv              # a virtual environment ("venv") keeps packages tidy
source ~/.venv/bin/activate          # run this in every new terminal
pip install -r requirements-cpu.txt  # installs NumPy, the only package the CPU labs need

./run_all.sh > my_output.txt         # runs all 23 CPU labs, about 10 seconds
diff my_output.txt expected_output.txt
```

Only timing lines should differ (see [Checking your output](#checking-your-output)). To run one lab on its own:

```bash
python lab3_1_prefill_decode_kv_cache.py
```

> **Tip: check what is installed.** Whenever a lab stops with `ModuleNotFoundError`, check your venv first:
> `pip list` (everything installed), `pip show numpy` (one package and its version), `pip freeze` (exact versions, ready to save as a file).

---

## What you need: hardware tiers

Each lab is tagged with a tier. Start at the top; you can stop wherever your hardware does.

| Tier | What you need | What it unlocks |
|---|---|---|
| **CPU** | Python 3.10+ and NumPy | The 23 labs run by `run_all.sh` (Chapters 1-5, 7-8, 10-18) |
| **CPU+** | + torch (CPU build), transformers, fastapi, uvicorn | Lab 6.1, a real inference server with a 135M model; also the live part of Lab 1.1 |
| **CPU + Docker** | Docker (Docker Desktop with WSL integration on Windows), 8 GB RAM for WSL | vLLM's CPU image: Lab 9.1, the Chapter 9 benchmarks and the Chapter 19 monitoring stack, all without a GPU |
| **GPU-S** | One NVIDIA GPU (a T4 or L4, e.g. Google Colab, is enough) | Labs 9.1 and 12.2 at full speed, and the `gpu_runbook.sh` blocks for Chapters 6, 9, 12, 13, 15, 18, 19 |
| **GPU-M** | Ada or Hopper GPU (compute capability 8.9+: L4, RTX 4090, H100) | Native FP8 compute for `lab12_2_llmcompressor.py fp8` |
| **Cluster** | 2+ GPUs in one machine | `gpu_runbook.sh ch16_tensor_parallel` |

---

## Setup in detail

There are three requirements files. Install the ones for the tiers you want, each into a venv.

| File | Installs | For |
|---|---|---|
| `requirements-cpu.txt` | `numpy>=1.24` | All 23 CPU labs. The comments in the file list the optional CPU+ packages and how to install them. |
| `requirements-gpu.txt` | `vllm`, `llmcompressor`, `datasets`, `guidellm`, `lm-eval[api]`, `fastapi`, `uvicorn`, `openai`, `requests` | Every lab and every runbook block, on Linux with an NVIDIA GPU. |
| `requirements-llmc.txt` | `llmcompressor>=0.16.0`, `datasets` | Lab 12.2 (compress a real model), on a GPU or slowly on a CPU. |

### CPU+ (Lab 6.1, and the live part of Lab 1.1)

Install the small CPU build of PyTorch first. If you skip `--index-url`, pip downloads the multi-gigabyte CUDA build.

```bash
source ~/.venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers fastapi uvicorn
pip install openai requests          # Lab 9.1's client (only the client, no server)
```

### Lab 12.2 on its own venv

LLM Compressor pins its own versions of torch and transformers (it needs Python 3.11+) and can upgrade the ones in your main venv. A second venv is safest:

```bash
python3 -m venv ~/.venv-llmc && source ~/.venv-llmc/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU only: do this first
pip install -r requirements-llmc.txt
pip show llmcompressor datasets torch transformers
```

### GPU machine

vLLM pins its own torch version, so install it into a **fresh** venv, not on top of a CPU torch install:

```bash
python3 -m venv ~/.venv-gpu && source ~/.venv-gpu/bin/activate
pip install -r requirements-gpu.txt
```

GuideLLM (Chapter 18) is also happiest in its own venv: `python3 -m venv ~/.venv-guidellm`, then `pip install guidellm`.

---

## Labs by chapter

The "Tier" column says what each lab needs. Everything marked CPU runs in `run_all.sh`.

| Ch | Chapter | Lab file | Tier | What you see |
|---|---|---|---|---|
| 1 | Why Inference Matters | `lab1_1_cost_and_latency.py` | CPU (`--url` part: CPU+) | API price vs a rented GPU, why utilization decides the winner, TTFT/ITL/E2E; `--url http://localhost:8000` times a real request |
| 2 | From Text to Tokens to Logits | `lab2_1_tokenizers.py` | CPU | Character vs word vs BPE tokenizers; token cost by content type |
| | | `lab2_2_tiny_transformer.py` | CPU | Attention, causal mask, linear layers, parameter counts, RoPE |
| | | `lab2_3_sampling.py` | CPU | Greedy, temperature, top-k / top-p, logprobs |
| 3 | Prefill, Decode and the KV Cache | `lab3_1_prefill_decode_kv_cache.py` | CPU | Prefill vs decode; the KV cache gives the same answer with far fewer FLOPs |
| | | `lab3_2_memory_calculator.py` | CPU | Weights + KV cache memory, GQA / MQA / MLA, users per GPU |
| 4 | Hardware and the Roofline | `lab4_1_memory_hierarchy.py` | CPU | The memory hierarchy and why decode is memory-bound |
| | | `lab4_2_roofline.py` | CPU | Ridge points, prefill and decode on the roofline, MFU and MBU |
| 5 | Measuring Inference: Metrics and SLOs | `lab5_1_benchmark_harness.py` | CPU | Concurrency sweep with p50/p95/p99; offline against a fake server, or `--url` against a real one |
| 6 | A Naive Baseline Server | `lab6_1_naive_server.py` | CPU+ / GPU-S | A streaming OpenAI-compatible server in about 60 lines, with no batching, and why it does not scale |
| 7 | Batching and Scheduling | `lab7_1_continuous_batching.py` | CPU | Static vs continuous batching, plus chunked prefill |
| 8 | PagedAttention and Prefix Caching | `lab8_1_paged_attention.py` | CPU | Block tables and memory fragmentation |
| | | `lab8_2_prefix_caching.py` | CPU | Hashed prefix blocks, multi-turn reuse, LRU eviction |
| 9 | Serving with vLLM | `lab9_1_vllm_client.py` | GPU-S or CPU + Docker | Live vLLM metrics: KV usage, prefix-cache hits, running vs waiting requests |
| 10 | Number Formats and Quantization Basics | `lab10_1_quantization_basics.py` | CPU | INT8 / FP8 / INT4 error, scale granularity, W8A16 vs W8A8, MXFP4 / NVFP4 |
| 11 | Quantization and Sparsity Algorithms | `lab11_1_awq_gptq_smoothquant.py` | CPU | AWQ, GPTQ, SmoothQuant and 2:4 sparsity on one toy layer |
| 12 | Compressing a Real Model | `lab12_1_model_size_reduction.py` | CPU | Why 4-bit saves about 55% on Qwen3-0.6B, not 75% |
| | | `lab12_2_llmcompressor.py` | GPU-S (slow on CPU) | Real GPTQ / FP8 / AWQ quantization of Qwen3-0.6B with LLM Compressor |
| 13 | Did It Break? Evaluating Quality | `lab13_1_perplexity.py` | CPU | Perplexity before and after quantization |
| | | `lab13_2_eval_and_decide.py` | CPU | Accuracy vs speed vs cost: a deploy decision table |
| 14 | Attention and Kernel Optimizations | `lab14_1_tiled_attention.py` | CPU | FlashAttention's online softmax, and how many bytes it saves |
| 15 | Speculative Decoding | `lab15_1_speculative_decoding.py` | CPU | Rejection sampling keeps the big model's output exactly; acceptance rate vs speedup |
| 16 | Multi-GPU Inference and MoE | `lab16_1_tensor_parallel_moe.py` | CPU | Tensor-parallel sharding, all-reduce cost, MoE routing imbalance |
| 17 | Disaggregated Serving and Distributed KV Cache | `lab17_1_disaggregation.py` | CPU | Co-located vs disaggregated ITL, KV transfer cost, prefill/decode pool sizing |
| 18 | Load Testing and Capacity Planning | `lab18_1_benchmark_slo.py` | CPU | GuideLLM-style load profiles against chatbot and RAG SLOs |
| | | `lab18_2_capacity_plan.py` | CPU | Sweep -> operating point -> replicas -> $ per 1M tokens |
| 19 | Running Inference in Production | `deploy/`, `deploy_cpu/` | GPU-S / CPU + Docker | No new lab script; vLLM + Prometheus + Grafana with Docker Compose, plus a capstone deploy decision built from your Labs 5.1, 13.2 and 18.2 runs |

> **One harness for every server.** `lab5_1_benchmark_harness.py` measures the fake server (Ch 5), the naive server (Ch 6), vLLM (Ch 9) and the quantized model (Ch 12). Only `--url` changes, so the numbers compare directly across chapters.

### Running the CPU+ server labs (two terminals)

```bash
# Terminal 1: start the server and wait for the "Serving" line (first start downloads ~270 MB)
source ~/.venv/bin/activate
python lab6_1_naive_server.py                 # default model: HuggingFaceTB/SmolLM2-135M-Instruct

# Terminal 2: check it, then measure it
source ~/.venv/bin/activate
curl http://localhost:8000/v1/models
python lab1_1_cost_and_latency.py --url http://localhost:8000
python lab5_1_benchmark_harness.py --url http://localhost:8000 --n 8
```

Use `--n 8` against the naive server on a CPU. It serves one request at a time, so the default of 24 requests takes a long time at high concurrency.

### Lab 12.2 (compress a real model)

```bash
source ~/.venv-llmc/bin/activate
python lab12_2_llmcompressor.py gptq 64   # quick test: 64 calibration samples (about 1 hour on a laptop CPU)
python lab12_2_llmcompressor.py gptq      # the full recipe: 256 samples
python lab12_2_llmcompressor.py fp8       # FP8 W8A8, no calibration data
python lab12_2_llmcompressor.py awq       # AWQ W4A16
```

The result is a folder such as `Qwen3-0.6B-GPTQ/` (about 550 MB, down from a 1.5 GB download), ready for `vllm serve ./Qwen3-0.6B-GPTQ`. This folder is not stored in the repository, because GitHub refuses files over 100 MB; the lab makes it for you.

---

## Shared modules

The labs share two small helper files. Keep them in the same folder as the labs.

- **`tiny_llama.py`**: a Llama-style decoder in about 120 lines of NumPy (embeddings, RMSNorm, RoPE, grouped-query attention, SwiGLU, KV cache, FLOP counter). The weights are random, so the text means nothing; the mechanics are the point. Built in Lab 2.2, reused in Lab 3.1.
- **`inferlab.py`**: a GPU spec table, percentile helpers, a standard-library streaming client for any OpenAI-compatible server, a fake server so labs run offline, a concurrency benchmark loop, and a vLLM `/metrics` reader.

---

## GPU runbook

`gpu_runbook.sh` holds every GPU command in the book, in chapter order. `run_all.sh` never runs it. Run one block at a time on a machine with an NVIDIA GPU:

```bash
./gpu_runbook.sh ch9_vllm                    # default model Qwen/Qwen3-0.6B
MODEL=Qwen/Qwen3-1.7B ./gpu_runbook.sh ch9_vllm
```

| Block | Ch | What it does |
|---|---|---|
| `ch6_naive` | 6 | Naive server + harness |
| `ch9_vllm` | 9 | Same model and harness on vLLM, then Lab 9.1 |
| `ch9_prefix_ab` | 8-9 | Prefix caching on vs off |
| `ch12_quantized` | 12 | Quantize with Lab 12.2, serve, benchmark again |
| `ch13_eval` | 13 | HellaSwag through the server with lm-eval |
| `ch15_speculative` | 15 | n-gram and draft-model speculative decoding |
| `ch16_tensor_parallel` | 16 | Tensor parallelism across 2 GPUs |
| `ch18_guidellm` | 18 | GuideLLM synchronous run and full sweep; feed the results to Lab 18.2 |
| `ch19_stack` | 19 | Start the `deploy/` monitoring stack |

---

## Production stacks (Chapter 19)

Two Docker Compose stacks start vLLM, Prometheus (collects metrics every 5 s) and Grafana (dashboards):

| Folder | Runs on | Start with |
|---|---|---|
| `deploy/` | Linux + NVIDIA GPU + NVIDIA Container Toolkit | `cd deploy && MODEL=Qwen/Qwen3-0.6B docker compose up -d` |
| `deploy_cpu/` | Any machine with Docker (slow; for learning) | `cd deploy_cpu && CPU_BIND=0-2 docker compose -f docker-compose.cpu.yml up -d` |

Then open Grafana at http://localhost:3000 (admin / admin) and Prometheus at http://localhost:9090. Labs 5.1 and 9.1 run against either stack unchanged.

`deploy_cpu/` uses the settings that worked in Chapter 9 on a small PC: the pinned `vllm/vllm-openai-cpu:v0.35.0` image, SmolLM2-135M-Instruct, `--dtype float32` and `--enforce-eager`. Set `CPU_BIND` to your core count minus 2 (`0-2` on 4 cores, `0-6` on 8).

> **Security note.** These stacks are for learning on your own machine. They use the default Grafana password and listen on all network interfaces. Change both before putting them anywhere others can reach.

---

## Checking your output

`expected_output.txt` is a full `run_all.sh` run. Every lab is seeded, so your output should match it exactly, except for:

- timing lines (Lab 3.1 Part 2 wall-clock and the Lab 5.1 tables), which change on every run;
- Lab 14.1 Part 1, where NumPy 1.x prints errors around `1e-07` and NumPy 2.x around `1e-16`. Both are correct.

---

## Troubleshooting

| What you see | Why | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'torch'` (or `fastapi`, `requests`, `openai`, `llmcompressor`) | The package belongs to an optional tier | Activate the venv, then install it (see [Setup in detail](#setup-in-detail)). Check with `pip list`. |
| `ConnectionRefusedError [Errno 111]` from Lab 1.1, 5.1 or 9.1 | No server is listening on the URL yet | Start the server in another terminal, wait for it to be ready, check with `curl http://localhost:8000/v1/models`. |
| `./activate: Permission denied` | The activate script is read, not run | `source ~/.venv/bin/activate` |
| `curl` gives `Internal Server Error` on Windows | Command Prompt mangles single quotes | Run curl in the WSL Ubuntu terminal. |
| `Cannot connect to the Docker daemon` in WSL | Docker Desktop is not running, or not shared with Ubuntu | Start Docker Desktop, turn on Settings > Resources > WSL integration for Ubuntu, reopen the terminal, check `docker info`. |
| vLLM CPU container hangs while loading the model | WSL has too little RAM or too few cores | In `%UserProfile%\.wslconfig` set `[wsl2]` `memory=8GB` and `processors=4`, run `wsl --shutdown`, check `free -h` and `nproc`. Or use the 135M model. |
| vLLM CPU: `temperature=0` requests time out, engine dies | A bfloat16 sampler hang in vLLM CPU 0.35 | Serve with `--dtype float32` (the `deploy_cpu/` default). |
| Serving the GPTQ folder on the vLLM CPU image fails with `not implemented for 'Float'` | 4-bit CPU kernels need bfloat16 | Use `--dtype bfloat16` for that model. |
| `--dtype=bfloat16` fails on a T4 / Colab | GPUs below compute capability 8.0 have no BF16 | Use `--dtype half`. |
| `container name "/vllm" is already in use` | An old container still exists | `docker rm -f vllm` |

---

## Notes on versions and numbers

- Package names, flags and metric names were checked in December 2026 (vLLM CPU 0.35.0, LLM Compressor 0.16.0, GuideLLM 0.9.0, lm-eval 0.4.13). If a release renames something, the project docs are the reference: [vLLM](https://docs.vllm.ai), [LLM Compressor](https://github.com/vllm-project/llm-compressor), [GuideLLM](https://github.com/vllm-project/guidellm), [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
- GPU numbers in `inferlab.GPUS` are approximate dense vendor peaks; real kernels reach less.
- Prices in Labs 1.1 and 18.2 are example inputs. Replace them with current quotes and your own measurements.
- Lab 18.2 starts from built-in example benchmark numbers. To plan with your own, copy your GuideLLM (or Lab 5.1) throughput and p95 latencies into the `sweep` dictionary at the top of the file, and your own GPU price into `gpu_hour`.
- Pin image tags you have tested (for example `vllm/vllm-openai:v0.x.y`) rather than `:latest` before relying on a stack.
