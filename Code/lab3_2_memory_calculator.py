"""Lab 3.2: A GPU memory calculator for weights and the KV cache.
Extends old lab 01 with: attention variants (MHA, GQA, MQA, MLA, sliding window),
a realistic KV budget (vLLM's --gpu-memory-utilization plus runtime overhead),
FP8 KV cache, users per GPU budget, and mixture-of-experts memory vs compute.
Model shapes come from each model's Hugging Face config.json. Plain Python.
"""
import math

GB = 1e9          # decimal GB, as in the course
GPU_GB = 80       # one H100 / A100-80GB

MODELS = {   # params (B), layers, kv_heads, head_dim, native context
    # ctx 128K is Llama 3.1/3.3 (same shapes as Llama 3); the original Llama 3 release had 8K.
    "Llama 3 70B":   dict(params=70.6, layers=80, kv_heads=8, head_dim=128, ctx=131_072),
    "Llama 3 8B":    dict(params=8.0,  layers=32, kv_heads=8, head_dim=128, ctx=131_072),
    "Llama 4 Scout": dict(params=109,  layers=48, kv_heads=8, head_dim=128, ctx=10_485_760),
    "Qwen3-0.6B":    dict(params=0.6,  layers=28, kv_heads=8, head_dim=128, ctx=32_768),
}


def weight_gb(params_b, bits):
    return params_b * 1e9 * bits / 8 / GB


def kv_bytes_per_token(layers, kv_heads, head_dim, dtype_bytes=2):
    return 2 * layers * kv_heads * head_dim * dtype_bytes      # 2 = K and V


def kv_budget_gb(n_gpus, weights_gb, util=0.9, overhead_gb_per_gpu=3.0):
    """What is left for KV blocks. vLLM claims `util` of each GPU (default 0.9);
    activations, CUDA graphs and buffers take some of that (an assumption here)."""
    return n_gpus * (GPU_GB * util - overhead_gb_per_gpu) - weights_gb


# ---------------------------------------------------------------------------
print("Part 1. Weights: parameters x bytes per parameter")
for name in ["Llama 3 70B", "Llama 4 Scout", "Qwen3-0.6B"]:
    p = MODELS[name]["params"]
    cells = "   ".join(f"{fmt} {weight_gb(p, b):6.1f} GB" for fmt, b in [("BF16", 16), ("FP8", 8), ("INT4", 4)])
    print(f"  {name:<14} {cells}")
print("  70.6B is the exact Llama 3 70B count from Lab 2.2; the course rounds to 70B = 140 GB.")
print("  (Real INT4 checkpoints are a bit larger: scales, and layers kept in BF16 - see Lab 12.1.)")

# ---------------------------------------------------------------------------
print("\nPart 2. KV cache per token depends on the attention design")
L, hd = 80, 128
print("  Llama 3 70B shape (80 layers, 64 query heads, head_dim 128), BF16:")
for label, kvh in [("MHA (64 KV heads)", 64), ("GQA (8 KV heads) <- actual", 8), ("MQA (1 KV head)", 1)]:
    b = kv_bytes_per_token(L, kvh, hd)
    print(f"    {label:<27} {b / 1024:7.0f} KiB/token   32K tokens = {b * 32_000 / GB:6.2f} GB")
# DeepSeek-V3: 61 layers, 128 heads, K head = 128 (nope) + 64 (rope), V head = 128
mha_ds = 61 * 128 * ((128 + 64) + 128) * 2
mla_ds = 61 * (512 + 64) * 2                       # latent (kv_lora_rank) + shared RoPE key
print("  DeepSeek-V3 (61 layers, 128 heads), BF16:")
print(f"    {'MHA-equivalent K and V':<27} {mha_ds / 1024:7.0f} KiB/token")
print(f"    {'MLA latent (512 + 64)':<27} {mla_ds / 1024:7.1f} KiB/token   ({mha_ds / mla_ds:.0f}x smaller)")
win = 4096
b = kv_bytes_per_token(L, 8, hd)
print(f"  Sliding-window attention caps the cache: if every layer used a {win:,}-token window,")
print(f"    a 128K request would store {win * b / GB:.2f} GB instead of {131_072 * b / GB:.2f} GB.")
print("    (Models such as Gemma and gpt-oss mix window layers with full-attention layers.)")

# ---------------------------------------------------------------------------
print("\nPart 3. The real KV budget: Llama 3 70B BF16 on 4 x 80 GB")
w = weight_gb(70.6, 16)
naive = 4 * GPU_GB - w
real = kv_budget_gb(4, w)
per_user = kv_bytes_per_token(80, 8, 128) * 32_000 / GB
print(f"  naive : 4 x {GPU_GB} GB - {w:.1f} GB weights = {naive:.1f} GB")
print(f"  vLLM  : 4 x ({GPU_GB} x 0.9 - 3 GB overhead) - {w:.1f} GB = {real:.1f} GB  (overhead is an assumption;")
print("          vLLM logs the real KV cache size and 'maximum concurrency' at startup)")
print(f"  32K-token users: naive {int(naive // per_user)}, realistic {int(real // per_user)}")
print(f"  With FP8 KV cache (--kv-cache-dtype fp8): {int(real // (per_user / 2))} users")

# ---------------------------------------------------------------------------
print("\nPart 4. Concurrent users at full context (paged KV, no wasted blocks)")
setups = [("Llama 3 70B  BF16, 4x80 GB", "Llama 3 70B", 16, 4, 2),
          ("Llama 3 70B  BF16, FP8 KV", "Llama 3 70B", 16, 4, 1),
          ("Llama 3 8B   BF16, 1x80 GB", "Llama 3 8B", 16, 1, 2),
          ("Llama 4 Scout INT4, 1x80 GB", "Llama 4 Scout", 4, 1, 2),
          ("Qwen3-0.6B   BF16, 1x24 GB*", "Qwen3-0.6B", 16, None, 2)]
ctxs = [2_000, 8_000, 32_000, 128_000]
print(f"  {'setup':<30} {'KV GB':>6} " + "".join(f"{c // 1000:>6}K" for c in ctxs))
for label, m, bits, gpus, kvb in setups:
    cfg = MODELS[m]
    wgb = weight_gb(cfg["params"], bits)
    budget = (24 * 0.9 - 1.0 - wgb) if gpus is None else kv_budget_gb(gpus, wgb)
    per_tok = kv_bytes_per_token(cfg["layers"], cfg["kv_heads"], cfg["head_dim"], kvb)
    cells = ""
    for c in ctxs:
        cells += f"{'-':>7}" if c > cfg["ctx"] else f"{int(budget * GB // (per_tok * c)):7d}"
    print(f"  {label:<30} {budget:6.1f} " + cells)
print("  * consumer GPU with 1 GB overhead. '-' = beyond the model's native context (32K).")
print("  Scout INT4 fits on one GPU but leaves little room for KV: memory for weights and")
print("  memory for users compete. (Scout's chunked-attention layers can cut this further")
print("  in engines that exploit them; the plain formula is used here.)")

# ---------------------------------------------------------------------------
print("\nPart 5. Mixture of experts: memory follows total params, compute follows active params")
dense, moe_total, moe_active = 70.6, 109, 17
print(f"  {'':<22}{'weights BF16':>13}{'FLOPs/token':>13}")
print(f"  {'Llama 3 70B (dense)':<22}{weight_gb(dense, 16):10.0f} GB{2 * dense:10.0f} G")
print(f"  {'Llama 4 Scout (MoE)':<22}{weight_gb(moe_total, 16):10.0f} GB{2 * moe_active:10.0f} G"
      f"   (17B active of 109B, 16 routed experts, 1 per token)")
print("  At batch 1 decode only the active experts are read, so Scout moves ~17B params")
print("  per token. In a batch, different tokens pick different experts:")
print("   batch   expected routed experts touched (of 16)")
for B in [1, 4, 16, 64]:
    touched = 16 * (1 - (15 / 16) ** B)
    print(f"   {B:5d}   {touched:5.1f}")
print("  (assuming uniform routing). By batch 64 almost every expert is read each step:")
print("  MoE saves compute, not memory - all 109B must stay resident.")

# ---------------------------------------------------------------------------
print("\nPart 6. Turn it around: longest context per user for a target concurrency")
cfg = MODELS["Llama 3 70B"]
per_tok = kv_bytes_per_token(cfg["layers"], cfg["kv_heads"], cfg["head_dim"])
for users in [1, 8, 32, 128]:
    tokens = real * GB / (per_tok * users)
    print(f"  {users:4d} users on 4x80 GB -> up to {min(tokens, cfg['ctx']):>9,.0f} tokens each"
          + ("  (capped at the model's 128K context)" if tokens > cfg["ctx"] else ""))
print("  This is the --max-model-len vs --max-num-seqs trade-off you set in Chapter 9.")
