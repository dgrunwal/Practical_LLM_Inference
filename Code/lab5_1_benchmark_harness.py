"""Lab 5.1: A minimal benchmark harness (reused in Chapters 6, 9, 12 and 18).
It sends requests at several concurrency levels and reports TTFT, ITL, E2E
and throughput. By default it uses inferlab.FakeServer (8 batch slots) so it
runs anywhere. Point it at a real server with:
    python lab5_1_benchmark_harness.py --url http://localhost:8000 [--n 32]
"""
import sys

from inferlab import FakeServer, bench, first_model, print_table, stream_chat

url = sys.argv[sys.argv.index("--url") + 1] if "--url" in sys.argv else None
n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 24
max_tokens = 64 if url else 24
prompts = [f"Request {i}: summarize the benefits of caching in {20 + i % 5} words." for i in range(n)]

if url:
    model = first_model(url)
    def send(p, max_tokens):
        return stream_chat(url, model, p, max_tokens=max_tokens)
    print(f"Target: {url} model={model}")
else:
    send = FakeServer(slots=16)
    print("Target: FakeServer (8 slots, step = 4 ms + 0.5 ms per running request)")

print("\nPart 1. Warm-up (first requests include one-time costs)")
bench(send, prompts[:2], concurrency=1, max_tokens=8)
print("  done")

print("\nPart 2. Sweep concurrency")
summary = []
for c in (1, 4, 8, 16):
    results, wall = bench(send, prompts, concurrency=c, max_tokens=max_tokens)
    toks = sum(r["tokens"] for r in results)
    print(f"\n  concurrency {c}: {len(results)} requests in {wall:.2f} s, {toks / wall:,.0f} output tok/s")
    print_table([("TTFT", [r["ttft"] for r in results], "ms"),
                 ("ITL", [r["itl"] for r in results], "ms"),
                 ("E2E", [r["e2e"] for r in results], "ms")], indent="    ")
    summary.append((c, toks / wall, sorted(r["ttft"] for r in results)[int(0.95 * (len(results) - 1))]))

print("\nPart 3. The trade-off")
print(f"  {'conc':>5}{'tok/s':>10}{'p95 TTFT ms':>14}")
for c, tput, p95 in summary:
    print(f"  {c:>5}{tput:>10,.0f}{p95:>14.0f}")
print("  Throughput rises with concurrency until the slots fill; after that, requests queue")
print("  and TTFT grows. Always report latency percentiles next to throughput.")
