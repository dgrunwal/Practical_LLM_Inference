"""Lab 4.2: The roofline model for LLM inference.
Arithmetic intensity (AI) = FLOPs / bytes moved. If AI is below the GPU's
ridge point (peak FLOP/s / bandwidth), the step is memory bound.
We place prefill and decode of an 8B model on the roofline, then turn a
measured speed into MFU (compute use) and MBU (bandwidth use).
"""
from inferlab import GPUS

print("Part 1. Ridge points (FLOPs per byte needed to become compute bound)")
for name, (tflops, tbs, gb, _) in GPUS.items():
    print(f"  {name:<10} {tflops:>5} TFLOP/s  {tbs:>5} TB/s  ridge = {tflops / tbs:6.0f} FLOP/byte")

print("\nPart 2. Prefill vs decode for an 8B model in BF16 (2 bytes per weight)")
P, BYTES = 8e9, 2
gpu = "H100 SXM"
tflops, tbs, _, _ = GPUS[gpu]
ridge = tflops / tbs


def step(tokens):
    """One forward pass over `tokens` tokens (whole batch). Weights read once."""
    flops = 2 * P * tokens
    bytes_ = P * BYTES                       # ignore KV and activations for clarity
    ai = flops / bytes_
    t_compute = flops / (tflops * 1e12)
    t_memory = bytes_ / (tbs * 1e12)
    return ai, max(t_compute, t_memory), "compute" if t_compute > t_memory else "memory"


print(f"  GPU: {gpu}, ridge {ridge:.0f} FLOP/byte")
print(f"  {'case':<28}{'tokens':>8}{'AI':>8}{'time ms':>10}  bound")
for label, tokens in [("decode, batch 1", 1), ("decode, batch 32", 32), ("decode, batch 256", 256),
                      ("prefill, 512-token prompt", 512), ("prefill, 4096-token prompt", 4096)]:
    ai, t, bound = step(tokens)
    print(f"  {label:<28}{tokens:>8}{ai:>8.0f}{t * 1e3:>10.2f}  {bound}")
print("  AI = tokens per pass, so decode needs a batch near the ridge to use the compute.")

print("\nPart 3. MFU and MBU from a measured speed")
measured_tok_s = 120                  # e.g. one user, batch 1, decode (example measurement)
mbu = measured_tok_s * P * BYTES / (tbs * 1e12)
mfu = measured_tok_s * 2 * P / (tflops * 1e12)
print(f"  {measured_tok_s} tok/s at batch 1: MBU = {mbu:.0%}, MFU = {mfu:.2%}")
print(f"  Upper bound at batch 1 = bandwidth / model bytes = {tbs * 1e12 / (P * BYTES):.0f} tok/s")
measured_prefill = 40_000             # prompt tokens per second (example measurement)
print(f"  Prefill at {measured_prefill:,} tok/s: MFU = {measured_prefill * 2 * P / (tflops * 1e12):.0%}")
print("  Lesson: report MBU for decode and MFU for prefill.")
