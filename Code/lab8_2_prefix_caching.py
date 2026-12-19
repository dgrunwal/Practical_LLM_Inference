"""Lab 8.2 (was 10): Prefix caching with hashed KV blocks.
Each full block of 16 tokens gets a key = hash(previous key, its tokens), so a block
can be reused only when the whole prefix before it matches (like vLLM).
We count prefill tokens computed with and without the cache. Plain Python."""
BLOCK = 16
cache = {}                                    # block key -> physical block id
stats = {"queries": 0, "hits": 0}

def prefill(tokens, use_cache=True):
    computed, parent = 0, None
    full = len(tokens) // BLOCK
    for i in range(full):
        key = hash((parent, tuple(tokens[i * BLOCK:(i + 1) * BLOCK])))
        stats["queries"] += BLOCK
        if use_cache and key in cache:
            stats["hits"] += BLOCK            # KV already in memory: skip the math
        else:
            computed += BLOCK; cache[key] = len(cache)
        parent = key
    return computed + len(tokens) - full * BLOCK   # partial last block is always computed

system = list(range(1000, 1000 + 480))          # a 480-token system prompt
questions = [list(range(q * 100, q * 100 + 20)) for q in range(5)]

print("Part 1. Shared system prompt, 5 different questions (500 tokens each)")
for use in (False, True):
    cache.clear(); stats.update(queries=0, hits=0)
    work = [prefill(system + q, use) for q in questions]
    label = "with prefix cache" if use else "no prefix cache  "
    print(f"  {label}: tokens computed per request {work}, total {sum(work)}")
print(f"  hit rate {stats['hits']/stats['queries']:.0%}")

print("\nPart 2. Multi-turn chat: round 2 repeats round 1 plus a new question")
cache.clear()
round1 = system + questions[0] + list(range(5000, 5060))      # prompt + answer
round2 = round1 + list(range(6000, 6030))
print(f"  round 1 computes {prefill(round1)} tokens")
print(f"  round 2 is {len(round2)} tokens but computes only {prefill(round2)}")

print("\nPart 3. Prefill work vs hit rate (ideal: only misses cost compute)")
for hit in [0, 0.25, 0.5, 0.75, 0.9]:
    print(f"  hit rate {hit:4.0%} -> prefill work x{1 - hit:.2f} -> up to {1/(1-hit):4.1f}x prefill throughput")
print("  The course chart showed ~4x throughput at a 75% hit rate.")

print("\nPart 4. A full cache must evict: least recently used (LRU) blocks go first")
from collections import OrderedDict
def lru_run(capacity, requests):
    lru, hits, total = OrderedDict(), 0, 0
    for tokens in requests:
        parent = None
        for i in range(len(tokens) // BLOCK):
            key = hash((parent, tuple(tokens[i * BLOCK:(i + 1) * BLOCK]))); total += 1
            if key in lru:
                hits += 1; lru.move_to_end(key)
            else:
                lru[key] = True
                if len(lru) > capacity:
                    lru.popitem(last=False)       # evict the oldest block
            parent = key
    return hits / total
docs = [list(range(20000 + d * 1000, 20000 + d * 1000 + 320)) for d in range(6)]  # 6 RAG docs, 20 blocks each
import random; random.seed(1)
reqs = [system + random.choice(docs[:3] if random.random() < 0.8 else docs) for _ in range(200)]
for cap in (40, 80, 120, 200):
    print(f"  cache of {cap:>3} blocks -> hit rate {lru_run(cap, reqs):4.0%}")
print("  Hit rate depends on cache size vs the working set of popular prefixes.")
