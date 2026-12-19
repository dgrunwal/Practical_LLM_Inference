"""Lab 18.2: From one benchmark to a capacity plan and a price per 1M tokens.
Input: a sweep from lab5_1 / lab18_1 / GuideLLM on one GPU (or replica), e.g.
the throughput reached at each concurrency and its p95 TTFT and ITL.
Output: the best operating point under an SLO, replicas needed, and cost.
Replace the example sweep with your own measurements.
"""
import math

# concurrency: (output tok/s, p95 TTFT ms, p95 ITL ms)  -- example one-replica sweep
sweep = {1: (95, 60, 11), 4: (360, 75, 12), 8: (680, 95, 13), 16: (1200, 150, 15),
         32: (1900, 320, 19), 64: (2500, 900, 28), 128: (2700, 2600, 45)}
slos = {"chatbot": (500, 25), "RAG (long prompts)": (1500, 50), "batch/offline": (60_000, 200)}
gpu_hour, gpus_per_replica = 2.50, 1
peak_req_s, out_tokens = 40, 250             # traffic forecast at the busiest hour

print("Part 1. Best concurrency that still meets each SLO")
for name, (ttft_slo, itl_slo) in slos.items():
    ok = [c for c, (_, t, i) in sweep.items() if t <= ttft_slo and i <= itl_slo]
    c = max(ok)
    tput = sweep[c][0]
    need = peak_req_s * out_tokens / tput
    replicas = math.ceil(need * 1.3)                 # 30% headroom for bursts and failures
    cost_m = gpu_hour * gpus_per_replica / (tput * 3600) * 1e6
    print(f"  {name:<20} SLO TTFT<{ttft_slo} ms ITL<{itl_slo} ms -> concurrency {c:>3}, "
          f"{tput:,} tok/s per replica")
    print(f"  {'':<20} {need:.1f} replicas at peak -> {replicas} with headroom, "
          f"${cost_m:.2f} per 1M output tokens when busy")

print("\nPart 2. Daily cost: fixed fleet vs autoscaling to a daily traffic curve")
hourly = [0.2, 0.15, 0.1, 0.1, 0.15, 0.3, 0.5, 0.7, 0.9, 1.0, 1.0, 0.95,
          0.9, 0.95, 1.0, 0.95, 0.85, 0.7, 0.6, 0.5, 0.45, 0.4, 0.3, 0.25]
tput = sweep[16][0]
per_hour = [max(1, math.ceil(peak_req_s * f * out_tokens / tput * 1.3)) for f in hourly]
fixed = max(per_hour) * 24 * gpu_hour
auto = sum(per_hour) * gpu_hour
print(f"  fixed fleet of {max(per_hour)} replicas: ${fixed:,.0f}/day")
print(f"  autoscaled (min 1):        ${auto:,.0f}/day  ({1 - auto / fixed:.0%} less)")
print("  Cold starts (model load time) decide how fast you can scale up; measure them.")
