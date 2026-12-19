"""Lab 9.1 (was 90) [GPU-S]: needs a running vLLM server; not run by run_all.sh.
Start one first, for example on a GPU machine:
    pip install vllm openai requests
    vllm serve Qwen/Qwen3-0.6B --dtype=bfloat16 --max-model-len 4096
Then run:  python lab9_1_vllm_client.py
Adapted from the course notebook: first request, logprobs, /metrics,
5 concurrent requests (continuous batching), shared system prompt (prefix caching)."""
import concurrent.futures, math, time
import requests
from openai import OpenAI

URL = "http://localhost:8000"
MODEL = requests.get(f"{URL}/v1/models", timeout=5).json()["data"][0]["id"]
client = OpenAI(base_url=f"{URL}/v1", api_key="unused")
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}   # Qwen3 only

def metrics():
    out = {}
    for line in requests.get(f"{URL}/metrics").text.splitlines():
        if line and not line.startswith("#"):
            try:
                out[line.split("{")[0].split()[0]] = float(line.split()[-1])
            except ValueError:
                pass
    return out

def first(m, *names):           # metric names differ across vLLM versions
    for n in names:
        if n in m:
            return n, m[n]
    return names[0], None

print("Model:", MODEL)
r = client.chat.completions.create(model=MODEL, max_tokens=60, temperature=0.7,
        messages=[{"role": "user", "content": "What is PagedAttention in one sentence?"}],
        extra_body=NO_THINK)
print("Answer:", r.choices[0].message.content)

r = client.chat.completions.create(model=MODEL, max_tokens=5, temperature=0, logprobs=True,
        top_logprobs=5, messages=[{"role": "user", "content": "The capital of France is"}],
        extra_body=NO_THINK)
for t in r.choices[0].logprobs.content[:3]:
    print(f"  chose {t.token!r}: " + ", ".join(f"{a.token!r} {math.exp(a.logprob):.1%}" for a in t.top_logprobs))

prompts = ["What is quantization?", "Explain KV caching briefly.", "What is continuous batching?",
           "Why is LLM inference memory-bound?", "What is PagedAttention?"]
ask = lambda p: client.chat.completions.create(model=MODEL, max_tokens=60,
        messages=[{"role": "user", "content": p}], extra_body=NO_THINK)
t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(5) as pool:
    futs = [pool.submit(ask, p) for p in prompts]
    peak = 0
    while not all(f.done() for f in futs):      # sample repeatedly to catch the peak
        peak = max(peak, first(metrics(), "vllm:num_requests_running")[1] or 0); time.sleep(0.05)
print(f"5 concurrent requests in {time.time()-t0:.2f}s, peak running = {peak:g}")
print("KV cache usage:", first(metrics(), "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"))

SYSTEM = ("You are a helpful AI teaching assistant for a course on LLM optimization. "
          "Keep answers concise -- one or two sentences.") * 8
names = ("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total")
hnames = ("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total")
before = metrics()
for q in ["What is weight quantization?", "How does vLLM handle memory?", "What is GPTQ?"]:
    client.chat.completions.create(model=MODEL, max_tokens=40, extra_body=NO_THINK,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}])
after = metrics()
for n in (names, hnames):
    k, b = first(before, *n); _, a = first(after, *n)
    print(f"{k}: {b} -> {a}")
