"""Lab 18.1 (was 11): Benchmark metrics, percentiles, SLOs and traffic profiles - GuideLLM style.
A small simulated server: continuous batching with 8 slots; each decode step
gets slower as the batch fills. We replay GuideLLM's profiles
(synchronous, concurrent, constant, poisson, sweep) and report TTFT, ITL,
end-to-end latency, throughput, and p50/p95/p99. NumPy only."""
import numpy as np

SLOTS, PROMPT, OUT, N = 8, 256, 64, 400

JITTER = np.random.default_rng(42)

def step_ms(batch):          # decode step time grows with batch size, plus +/-10% noise
    return (12 + 1.5 * batch) * JITTER.uniform(0.9, 1.1)

def prefill_ms(tokens):
    return 0.08 * tokens

def simulate(arrivals):
    """arrivals: sorted send times (ms). Returns per-request ttft, itl, e2e and makespan."""
    t, queue, running, i, res = 0.0, [], [], 0, []
    while i < len(arrivals) or queue or running:
        while i < len(arrivals) and arrivals[i] <= t:
            queue.append(arrivals[i]); i += 1
        if not queue and not running:
            t = arrivals[i]; continue
        while queue and len(running) < SLOTS:                 # admit + prefill
            sent = queue.pop(0); t += prefill_ms(PROMPT)
            running.append({"sent": sent, "first": t, "left": OUT - 1})
        dt = step_ms(len(running)); t += dt
        for r in running:
            r["left"] -= 1
        for r in [r for r in running if r["left"] <= 0]:
            running.remove(r)
            e2e = t - r["sent"]
            res.append((r["first"] - r["sent"], (t - r["first"]) / (OUT - 1), e2e))
    return np.array(res), t - arrivals[0]

def run(profile, rate=None, conc=None, seed=0):
    rng = np.random.default_rng(seed)
    if profile == "synchronous":                 # one at a time
        res, t = [], 0.0
        for _ in range(40):
            r, dur = simulate([t]); res.append(r[0]); t += dur
        return np.array(res), t
    if profile == "concurrent":                  # `conc` users, each sends again when done
        res, t = [], 0.0
        for _ in range(N // conc):
            r, dur = simulate([t] * conc); res.extend(r); t += dur
        return np.array(res), t
    gaps = (np.full(N, 1000 / rate) if profile == "constant"
            else rng.exponential(1000 / rate, N))   # poisson: random gaps, same mean
    return simulate(list(np.cumsum(gaps)))

def report(name, res, dur):
    ttft, itl, e2e = res[:, 0], res[:, 1], res[:, 2] / 1000
    p = lambda a: [np.mean(a)] + list(np.percentile(a, [50, 95, 99]))
    print(f"\n{name}: {len(res)} requests, {len(res)/dur*1000:5.2f} req/s, "
          f"{len(res)*OUT/dur*1000:6.0f} output tok/s")
    print(f"  {'metric':<14}{'mean':>9}{'p50':>9}{'p95':>9}{'p99':>9}")
    for label, a in [("TTFT (ms)", ttft), ("ITL (ms)", itl), ("E2E (s)", e2e)]:
        print(f"  {label:<14}" + "".join(f"{v:9.2f}" for v in p(a)))
    return np.percentile(ttft, 99), np.percentile(itl, 99), np.percentile(e2e, 99)

report("synchronous", *run("synchronous"))
report("concurrent x8", *run("concurrent", conc=8))
report("constant 6 req/s", *run("constant", rate=6))
report("poisson 6 req/s", *run("poisson", rate=6))

print("\nSweep (poisson) against two SLOs from the course, judged at p99:")
slos = {"chatbot": (200, 50, None), "RAG": (300, 100, 3.0)}
print(f"  {'rate':>5} {'p99 TTFT':>9} {'p99 ITL':>8} {'p99 E2E':>8}  chatbot  RAG")
for rate in [1, 2, 4, 6, 8, 10]:
    res, dur = run("poisson", rate=rate)
    t99, i99, e99 = (np.percentile(res[:, 0], 99), np.percentile(res[:, 1], 99),
                     np.percentile(res[:, 2], 99) / 1000)
    ok = lambda s: "PASS" if t99 <= s[0] and i99 <= s[1] and (s[2] is None or e99 <= s[2]) else "fail"
    print(f"  {rate:>5} {t99:9.0f} {i99:8.1f} {e99:8.2f}   {ok(slos['chatbot']):>5}  {ok(slos['RAG']):>4}")
print("Averages hide the tail: always compare mean with p95/p99.")
