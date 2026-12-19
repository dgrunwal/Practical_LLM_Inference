"""inferlab.py: small helpers shared by the labs (Python standard library + NumPy).
- GPUS: approximate peak specs used by the roofline, cost and capacity labs
- summarize / print_table: mean, p50, p95, p99
- stream_chat: one streaming request to any OpenAI-compatible server, timed
- fake_server: a local stand-in with the same interface, so labs run offline
- bench: send N requests at a fixed concurrency and collect timings
- get_metrics: read a vLLM /metrics endpoint into a dict
"""
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Approximate vendor peak numbers (dense, no sparsity). Real kernels reach less.
# name: (BF16/FP16 TFLOP/s, HBM TB/s, memory GB, FP8 tensor cores)
GPUS = {
    "T4":        (65,   0.32,  16, False),   # FP16 only, no BF16
    "L4":        (121,  0.30,  24, True),
    "RTX 4090":  (165,  1.01,  24, True),
    "A100-40GB": (312,  1.5,   40, False),   # the course's numbers
    "A100-80GB": (312,  2.0,   80, False),
    "H100 SXM":  (989,  3.35,  80, True),
    "B200":      (2250, 8.0,  180, True),
}


def summarize(values):
    a = np.asarray(values, dtype=float)
    return {"mean": a.mean(), "p50": np.percentile(a, 50),
            "p95": np.percentile(a, 95), "p99": np.percentile(a, 99)}


def print_table(rows, indent="  "):
    """rows: list of (label, values, unit)."""
    print(f"{indent}{'metric':<16}{'mean':>9}{'p50':>9}{'p95':>9}{'p99':>9}")
    for label, values, unit in rows:
        s = summarize(values)
        print(f"{indent}{label + ' (' + unit + ')':<16}" +
              "".join(f"{s[k]:9.1f}" for k in ("mean", "p50", "p95", "p99")))


def stream_chat(base_url, model, prompt, max_tokens=64, api_key="none", temperature=0.0,
                extra=None, timeout=120):
    """Send one streaming chat request; return timings in ms and the token count."""
    body = {"model": model, "stream": True, "max_tokens": max_tokens,
            "temperature": temperature, "messages": [{"role": "user", "content": prompt}],
            "stream_options": {"include_usage": True}, **(extra or {})}
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {api_key}"})
    t0 = time.perf_counter()
    stamps, text, usage = [], [], None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            usage = chunk.get("usage") or usage
            for ch in chunk.get("choices", []):
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    stamps.append(time.perf_counter()); text.append(piece)
    end = time.perf_counter()
    n = (usage or {}).get("completion_tokens") or len(stamps)
    ttft = (stamps[0] - t0) * 1e3 if stamps else float("nan")
    itl = (stamps[-1] - stamps[0]) * 1e3 / max(n - 1, 1) if len(stamps) > 1 else float("nan")
    return {"ttft": ttft, "itl": itl, "e2e": (end - t0) * 1e3, "tokens": n, "text": "".join(text)}


class FakeServer:
    """Offline stand-in for an inference server with `slots` batch slots.
    Prefill costs prefill_ms_per_tok per prompt token; each decode step costs
    base_ms + per_req_ms * (requests running). Requests beyond `slots` wait."""

    def __init__(self, slots=8, base_ms=4.0, per_req_ms=0.5, prefill_ms_per_tok=0.02):
        self.sem = threading.Semaphore(slots)
        self.lock, self.running = threading.Lock(), 0
        self.base, self.per, self.pf = base_ms, per_req_ms, prefill_ms_per_tok

    def __call__(self, prompt, max_tokens=32, **_):
        t0 = time.perf_counter()
        with self.sem:
            with self.lock:
                self.running += 1
            time.sleep(self.pf * len(prompt.split()) * 1.3 / 1e3)       # ~1.3 tokens per word
            stamps = []
            for _ in range(max_tokens):
                time.sleep((self.base + self.per * self.running) / 1e3)
                stamps.append(time.perf_counter())
            with self.lock:
                self.running -= 1
        end = time.perf_counter()
        return {"ttft": (stamps[0] - t0) * 1e3, "itl": (stamps[-1] - stamps[0]) * 1e3 / (max_tokens - 1),
                "e2e": (end - t0) * 1e3, "tokens": max_tokens, "text": ""}


def bench(send, prompts, concurrency, max_tokens=32):
    """Run all prompts through `send(prompt, max_tokens=...)` with `concurrency` workers."""
    t0 = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as pool:
        results = list(pool.map(lambda p: send(p, max_tokens=max_tokens), prompts))
    wall = time.perf_counter() - t0
    return results, wall


def get_metrics(base_url):
    """Parse Prometheus text from vLLM's /metrics (sums series that share a name)."""
    out = {}
    with urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=10) as r:
        for line in r.read().decode().splitlines():
            if line and not line.startswith("#"):
                name = line.split("{")[0].split()[0]
                try:
                    out[name] = out.get(name, 0.0) + float(line.split()[-1])
                except ValueError:
                    pass
    return out


def first_model(base_url):
    with urllib.request.urlopen(f"{base_url.rstrip('/')}/v1/models", timeout=10) as r:
        return json.loads(r.read())["data"][0]["id"]
