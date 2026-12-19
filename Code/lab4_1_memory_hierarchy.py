"""Lab 4.1 (was 03): The GPU memory hierarchy and why decode is memory-bound.
Course numbers for an NVIDIA A100-40GB: SRAM ~20 MB at ~19 TB/s,
HBM 40 GB at ~1.5 TB/s, host-to-GPU ~12 GB/s. Plain Python."""
tiers = [("SRAM (on-chip)", 20e6, 19e12), ("HBM (GPU memory)", 40e9, 1.5e12),
         ("Host DRAM -> GPU", None, 12e9)]
print("Part 1. Three tiers: closer = faster but smaller")
for name, size, bw in tiers:
    s = f"{size/1e9:g} GB" if size and size >= 1e9 else (f"{size/1e6:g} MB" if size else "host RAM")
    print(f"  {name:<18} size {s:>9}   bandwidth {bw/1e12:6.3f} TB/s")

w = 8e9 * 2  # an 8B model in BF16 = 16 GB
print("\nPart 2. Time to move 16 GB of weights (8B model, BF16) once")
for name, _, bw in tiers[1:]:
    print(f"  over {name:<18}: {w/bw*1e3:9.1f} ms")
print("  Loading from the host happens ONCE at startup; HBM->SRAM happens EVERY token.")

print("\nPart 3. Decode one token: memory time vs math time (A100, BF16 peak 312 TFLOPS)")
PEAK = 312e12
for batch in [1, 8, 64, 256]:
    flops = 2 * 8e9 * batch                 # 2 FLOPs per weight per token
    t_mem = w / 1.5e12                      # weights read once per step, shared by the batch
    t_math = flops / PEAK
    bound = "memory-bound" if t_mem > t_math else "compute-bound"
    print(f"  batch {batch:>3}: move weights {t_mem*1e3:6.2f} ms, math {t_math*1e3:6.2f} ms"
          f" -> {bound}; ~{batch/max(t_mem,t_math):7.0f} tokens/s")
print("  Batching reuses each weight read for many users: same memory cost, more work.")

print("\nPart 4. Halving the bytes (quantization) halves the memory time")
for fmt, b in [("BF16", 2), ("INT8/FP8", 1), ("INT4", 0.5)]:
    print(f"  {fmt:<9} weights {8e9*b/1e9:5.1f} GB -> {8e9*b/1.5e12*1e3:5.2f} ms per decode step at batch 1")
