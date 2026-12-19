"""Lab 17.1: Prefill/decode disaggregation (step-level simulation).
Co-located: one GPU pool runs prefill and decode, so each new prompt stalls
everyone's decode. Disaggregated: separate prefill and decode pools; the KV
cache moves over the network between them.
"""
import random

random.seed(0)
PREFILL_MS_PER_TOK, DECODE_STEP_MS = 0.05, 20     # simple per-GPU cost model


def colocated(arrivals, prompt, out_tokens):
    """One GPU. A prefill blocks the next decode step for every running request."""
    itl = []
    for _ in range(out_tokens):
        stall = PREFILL_MS_PER_TOK * prompt if random.random() < arrivals else 0
        itl.append(DECODE_STEP_MS + stall)
    return itl


def disaggregated(prompt, out_tokens, kv_mb, link_gbs):
    transfer_ms = kv_mb / 1e3 / link_gbs * 1e3
    ttft = PREFILL_MS_PER_TOK * prompt + transfer_ms
    return [DECODE_STEP_MS] * out_tokens, ttft, transfer_ms


prompt, out_tokens = 4000, 300
print(f"Part 1. ITL seen by a running user (prompt {prompt} tokens, decode step {DECODE_STEP_MS} ms)")
for p in (0.05, 0.2, 0.5):
    itl = sorted(colocated(p, prompt, out_tokens))
    print(f"  co-located, new prompt in {p:>4.0%} of steps: mean ITL {sum(itl) / len(itl):5.0f} ms, "
          f"p50 {itl[len(itl) // 2]:4.0f} ms, p99 {itl[int(0.99 * len(itl))]:4.0f} ms")
itl, ttft, _ = disaggregated(prompt, out_tokens, kv_mb=0, link_gbs=1)
print(f"  disaggregated (decode pool only):       mean ITL {itl[0]:5.0f} ms, p50 {itl[0]:4.0f} ms, p99 {itl[0]:4.0f} ms")

print("\nPart 2. The price: moving the KV cache")
# Llama-3.1-8B-like: 32 layers, 8 KV heads, head_dim 128, BF16
kv_per_tok = 2 * 32 * 8 * 128 * 2
kv_mb = kv_per_tok * prompt / 1e6
print(f"  KV per token {kv_per_tok / 1024:.0f} KiB -> {kv_mb:.0f} MB for a {prompt}-token prompt")
for link, gbs in [("NVLink ~450 GB/s", 450), ("400 Gb/s InfiniBand ~50 GB/s", 50),
                  ("100 Gb/s Ethernet ~12 GB/s", 12)]:
    _, ttft, t = disaggregated(prompt, out_tokens, kv_mb, gbs)
    print(f"  {link:<30} transfer {t:6.1f} ms -> TTFT {ttft:6.1f} ms")

print("\nPart 3. Sizing the two pools")
prefill_tok_s = 1000 / PREFILL_MS_PER_TOK          # prompt tokens per second per GPU
decode_slots = 64                                  # requests decoding together per GPU
rate = 10                                          # requests per second
need_p = rate * prompt / prefill_tok_s
need_d = rate * out_tokens * DECODE_STEP_MS / 1000 / decode_slots
print(f"  {rate} req/s: prefill needs {need_p:.1f} GPUs, decode needs {need_d:.1f} GPUs")
print("  The best ratio follows the prompt/output length mix; that is why the pools scale separately.")
