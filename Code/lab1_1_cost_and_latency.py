"""Lab 1.1: What does a token cost, and how fast does it arrive?
Part 1 compares an API price with renting a GPU. Part 2 shows the latency
terms (TTFT, ITL, E2E) the rest of the book measures.
Optional: python lab1_1_cost_and_latency.py --url http://localhost:8000
times one real request against any OpenAI-compatible server.
All prices are example inputs; replace them with current ones.
"""
import argparse
import sys
import urllib.error

from inferlab import first_model, stream_chat

ap = argparse.ArgumentParser(description="Lab 1.1: token cost and latency.")
ap.add_argument("--url", metavar="ADDRESS",
                help="OpenAI-compatible server to time in Part 3, "
                     "e.g. http://localhost:8000 (Ollama: http://localhost:11434)")
args = ap.parse_args()

print("Part 1. API price vs a rented GPU")
api_in, api_out = 0.15, 0.60           # $ per 1M input / output tokens (example)
in_tok, out_tok = 1000, 300            # one typical request
requests_per_day = 200_000
api_day = requests_per_day * (in_tok * api_in + out_tok * api_out) / 1e6
print(f"  API: {requests_per_day:,} req/day x ({in_tok} in + {out_tok} out) = ${api_day:,.0f}/day")

gpu_hour = 2.50                        # $ per GPU-hour (example rental price)
out_tok_per_s = 2500                   # measured output throughput of one GPU at your SLO
need_out = requests_per_day * out_tok / 86400
gpus = max(1, -(-need_out // out_tok_per_s))          # ceiling
self_day = gpus * gpu_hour * 24
print(f"  Self-host: need {need_out:,.0f} output tok/s on average -> {gpus:.0f} GPU(s) "
      f"= ${self_day:,.0f}/day")
print(f"  Cost per 1M output tokens if the GPU is busy all day: "
      f"${gpu_hour / (out_tok_per_s * 3600) * 1e6:.2f}")
for util in (1.0, 0.5, 0.2):
    print(f"    at {util:>4.0%} average utilization: "
          f"${gpu_hour / (out_tok_per_s * 3600 * util) * 1e6:.2f} per 1M output tokens")
print("  Lesson: a self-hosted GPU is only cheap when it stays busy.")

print("\nPart 2. The three latency numbers")
ttft_ms, itl_ms, n = 250, 20, out_tok
e2e = ttft_ms + itl_ms * (n - 1)
print(f"  TTFT {ttft_ms} ms (prefill + queue), ITL {itl_ms} ms per token, {n} tokens")
print(f"  E2E = TTFT + ITL x (n - 1) = {e2e / 1000:.2f} s; reading speed needs ITL < ~200 ms")
print(f"  Per-user speed = {1000 / itl_ms:.0f} tok/s; prefill shapes TTFT, decode shapes ITL.")

if args.url:
    url = args.url if "://" in args.url else "http://" + args.url   # accept localhost:8000
    try:
        model = first_model(url)
        r = stream_chat(url, model, "Explain what a KV cache is in two sentences.", max_tokens=80)
    except urllib.error.HTTPError as e:
        sys.exit(f"\nPart 3 stopped: {url} answered HTTP {e.code} {e.reason}.")
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        sys.exit(f"\nPart 3 stopped: could not reach {url} ({getattr(e, 'reason', e)}).\n"
                 "  Start a server first, for example python lab6_1_naive_server.py\n"
                 "  in another terminal (port 8000) or Ollama (port 11434).")
    except (IndexError, KeyError, ValueError):
        sys.exit(f"\nPart 3 stopped: {url} lists no models. With Ollama, pull one\n"
                 "  first, for example: ollama pull qwen2.5:0.5b")
    print(f"\nPart 3. Live request to {model}")
    print(f"  TTFT {r['ttft']:.0f} ms, ITL {r['itl']:.1f} ms, E2E {r['e2e']:.0f} ms, "
          f"{r['tokens']} tokens")
    print("  The first request after a server starts includes warm-up; run again to compare.")
