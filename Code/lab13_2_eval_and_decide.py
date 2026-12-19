"""Lab 13.2 (was 12): Reading evals - recovery %, standard error, logprobs, and a deploy decision.
Numbers come from the course notebook (RedHatAI/Qwen3-0.6B-quantized.w4a16 model card).
Plain Python."""
import math

card = {  # benchmark: (base BF16, W4A16)
    "MMLU (5-shot)": (42.82, 39.80), "ARC Challenge (25-shot)": (32.85, 30.72),
    "GSM-8K (5-shot)": (1.82, 2.20), "Hellaswag (10-shot)": (43.04, 41.02),
    "Winogrande (5-shot)": (54.54, 54.62), "TruthfulQA (0-shot)": (51.61, 48.77),
}
print("Part 1. Recovery = quantized score / base score")
for name, (b, q) in card.items():
    note = "  <- base score too low to judge" if b < 5 else ""
    print(f"  {name:<25} {b:6.2f} -> {q:6.2f}  recovery {q/b:6.1%}{note}")
b_avg = sum(b for b, _ in card.values()) / len(card)
q_avg = sum(q for _, q in card.values()) / len(card)
print(f"  OpenLLM v1 average        {b_avg:6.2f} -> {q_avg:6.2f}  recovery {q_avg/b_avg:6.1%}"
      f"  ({1 - q_avg/b_avg:.1%} loss)")

print("\nPart 2. Why the course's 20-example Hellaswag run is noisy")
for n in [20, 100, 1000, 10042]:
    p = 0.30
    se = math.sqrt(p * (1 - p) / n)
    print(f"  n={n:>6}: accuracy 0.30 +/- {se:.3f} (95% range {p-1.96*se:.2f} to {p+1.96*se:.2f})")

print("\nPart 3. Logprobs -> confidence (course example: 'Paris' at 92.5%)")
for tok, lp in [("Paris", -0.078), (" Paris", -2.9), ("Lyon", -5.2)]:
    print(f"  '{tok}': logprob {lp:6.3f} -> probability {math.exp(lp):6.1%}")

print("\nPart 4. Reading vLLM's Prometheus /metrics text (sample, offline)")
sample = """# HELP vllm:num_requests_running Number of requests in model execution batches.
vllm:num_requests_running{model_name="Qwen/Qwen3-0.6B"} 5.0
vllm:num_requests_waiting{model_name="Qwen/Qwen3-0.6B"} 0.0
vllm:kv_cache_usage_perc{model_name="Qwen/Qwen3-0.6B"} 0.031
vllm:prefix_cache_queries_total{model_name="Qwen/Qwen3-0.6B"} 550.0
vllm:prefix_cache_hits_total{model_name="Qwen/Qwen3-0.6B"} 320.0"""
m = {}
for line in sample.splitlines():
    if line and not line.startswith("#"):
        m[line.split("{")[0]] = float(line.split()[-1])
for k, v in m.items():
    print(f"  {k:<36} {v:g}")
print(f"  prefix cache hit rate = hits / queries = {m['vllm:prefix_cache_hits_total']/m['vllm:prefix_cache_queries_total']:.0%}")

print("\nPart 5. A simple deploy gate: needs BOTH speed and quality")
def decide(recovery, p99_ttft_ms, slo_ttft_ms, min_recovery=0.95):
    quality = recovery >= min_recovery
    speed = p99_ttft_ms <= slo_ttft_ms
    return "DEPLOY" if quality and speed else f"NO (quality {'ok' if quality else 'low'}, speed {'ok' if speed else 'slow'})"
for label, rec, ttft in [("W4A16, fast", q_avg / b_avg, 150), ("aggressive, faster", 0.85, 90),
                         ("BF16, too slow", 1.0, 420)]:
    print(f"  {label:<20} recovery {rec:5.1%}, p99 TTFT {ttft} ms (SLO 200) -> {decide(rec, ttft, 200)}")
