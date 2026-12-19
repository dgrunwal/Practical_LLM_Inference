"""Lab 3.1: Prefill, decode and the KV cache.
Uses the tiny Llama-style model from Lab 2.2 (tiny_llama.py: 2 layers, 4 query
heads, 2 KV heads, RoPE). We check that prefill in one pass matches token-by-token
processing, that the KV cache changes the cost but not the output, look inside
the cache, and then estimate prefill vs decode time for a real 8B model.
Extends old lab 02, part 2. Python 3 + NumPy.
"""
import time

import numpy as np

import tiny_llama as tl
from tiny_llama import Config

params = tl.init_params(seed=0)
prompt = [1, 2, 3, 4, 5, 6]                          # the quick brown fox jumps over

# ---------------------------------------------------------------------------
print("Part 1. Prefill: the whole prompt in ONE forward pass")
logits_par, _ = tl.forward(params, prompt)          # all 6 positions at once
cache = tl.new_cache()
rows = []
for i, t in enumerate(prompt):                       # the same, one token at a time
    lg, _ = tl.forward(params, [t], start_pos=i, cache=cache)
    rows.append(lg[0])
diff = np.abs(logits_par - np.array(rows)).max()
print(f"  prompt: '{tl.text(prompt)}' ({len(prompt)} tokens)")
print(f"  one pass vs {len(prompt)} sequential passes: max logit difference {diff:.1e}")
print("  Same math, but one pass turns 6 matrix-vector products into one matrix-matrix")
print("  product per weight: the GPU reads each weight once for all prompt tokens.")
print("  That is why prefill is compute-heavy and fast per token, and it sets TTFT.")

# ---------------------------------------------------------------------------
print("\nPart 2. Decode with and without a KV cache (greedy, 40 new tokens)")
N = 40
a, la, fa, _ = tl.generate(params, prompt, N, use_cache=False, stop_ids=())
b, lb, fb, _ = tl.generate(params, prompt, N, use_cache=True, stop_ids=())
print(f"  same tokens: {a == b}; max logit difference {max(np.abs(x - y).max() for x, y in zip(la, lb)):.1e}")
print(f"  output: {tl.text(b[len(prompt):len(prompt) + 10])} ...")
print(f"  FLOPs  no cache: {fa:,}   with cache: {fb:,}   ({fa / fb:.1f}x less work)")

print("\n  Cost of each decode step as the sequence grows (FLOPs):")
print("   position   no cache   with cache")
for pos in [8, 16, 32, 64, 128, 256, 512]:
    print(f"   {pos:8d} {tl.forward_flops(pos, pos):10,} {tl.forward_flops(1, pos):12,}")
print("  Without a cache every step redoes the whole sequence (total work grows ~n^2).")
print("  With a cache a step costs the same projections plus one attention dot product")
print("  per cached token, so it grows only slowly.")

T_LONG = 200
t0 = time.perf_counter(); tl.generate(params, prompt, T_LONG, use_cache=False, stop_ids=())
t1 = time.perf_counter(); tl.generate(params, prompt, T_LONG, use_cache=True, stop_ids=())
t2 = time.perf_counter()
print(f"\n  Wall clock for {T_LONG} tokens (your numbers will differ): "
      f"no cache {t1 - t0:.2f} s, with cache {t2 - t1:.2f} s")

# ---------------------------------------------------------------------------
print("\nPart 3. What is inside the cache")
cache = tl.new_cache()
tl.forward(params, prompt, 0, cache)
k0 = cache[0]["k"]
print(f"  per layer: K and V, each shaped (kv_heads, tokens, head_dim) = {k0.shape}")
per_tok = 2 * Config.n_layers * Config.n_kv_heads * Config.head_dim
print(f"  numbers per token = 2 x layers x kv_heads x head_dim = 2 x {Config.n_layers} x "
      f"{Config.n_kv_heads} x {Config.head_dim} = {per_tok}  ({per_tok * 2} bytes in BF16)")
mha = 2 * Config.n_layers * Config.n_heads * Config.head_dim
print(f"  with one KV head per query head (MHA) it would be {mha}: GQA halves the cache here")
print("  K is stored AFTER RoPE, so a cached key never needs updating (Lab 2.2, Part 5).")
print("   tokens   cache numbers   BF16 bytes")
seq = list(prompt)
for target in [6, 16, 64, 256]:
    while len(seq) < target:
        lg, _ = tl.forward(params, seq[-1:], len(seq) - 1, cache)
        seq.append(int(np.argmax(lg[-1])))
        if len(seq) == target:
            break
    n = sum(c["k"].size + c["v"].size for c in cache)
    print(f"   {cache[0]['k'].shape[1]:6d} {n:15,} {n * 2:12,}")
print("  The cache grows by the same amount for every token: memory is linear in context.")

# ---------------------------------------------------------------------------
print("\nPart 4. Prefill vs decode on a real model (Llama 3 8B, BF16, one A100)")
P_PARAMS = 8.0e9
W_BYTES = P_PARAMS * 2
KV_TOK = 2 * 32 * 8 * 128 * 2                      # 32 layers, 8 KV heads, head_dim 128
PEAK, BW = 312e12, 1.5e12                          # A100 BF16 FLOP/s and HBM bytes/s (Lab 4.1)
print(f"  A100 ridge point = {PEAK / 1e12:.0f} TFLOP/s / {BW / 1e12:.1f} TB/s = {PEAK / BW:.0f} FLOPs per byte")
print("  phase              FLOPs      bytes read   FLOPs/byte   math ms  memory ms  -> bound")
for label, tokens, ctx in [("prefill 1,000 tok", 1000, 0), ("prefill 8,000 tok", 8000, 0),
                           ("decode 1 tok @1K", 1, 1000), ("decode 1 tok @8K", 1, 8000)]:
    flops = 2 * P_PARAMS * tokens
    bytes_ = W_BYTES + KV_TOK * (ctx + tokens)
    t_math, t_mem = flops / PEAK * 1e3, bytes_ / BW * 1e3
    bound = "compute" if t_math > t_mem else "memory"
    print(f"  {label:<17} {flops:9.2e} {bytes_ / 1e9:9.1f} GB {flops / bytes_:11.1f}"
          f" {t_math:9.1f} {t_mem:10.1f}  -> {bound}")
print("  Prefill does about one FLOP per byte per prompt token (~1,000 for 1,000 tokens):")
print("  far above the ridge, so it is compute-bound and sets TTFT.")
print("  Decode does ~1 FLOP per byte at batch 1: far below the ridge, so it is")
print("  memory-bound and sets ITL (~11 ms per token here).")
print("  (Attention FLOPs and real-world efficiency are ignored; these are lower bounds.)")
print("  Chapter 4 turns this into the roofline; Chapter 7 shows how batching fixes decode.")
