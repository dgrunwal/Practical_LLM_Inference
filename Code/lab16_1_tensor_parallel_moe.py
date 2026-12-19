"""Lab 16.1: Tensor parallelism and Mixture-of-Experts routing (NumPy simulation).
Part 1 splits an MLP across "GPUs" (column then row parallel) and checks the
all-reduce gives the same answer. Part 2 estimates communication cost. Part 3
routes tokens to experts and shows load imbalance.
"""
import numpy as np

rng = np.random.default_rng(0)
d, ff, T = 64, 256, 8
x = rng.normal(size=(T, d))
W1, W2 = rng.normal(size=(d, ff)) * 0.1, rng.normal(size=(ff, d)) * 0.1
relu = lambda z: np.maximum(z, 0)
ref = relu(x @ W1) @ W2

print("Part 1. Megatron-style tensor parallel MLP")
for tp in (2, 4):
    parts = []
    for g in range(tp):                              # each GPU holds 1/tp of W1 cols and W2 rows
        cols = slice(g * ff // tp, (g + 1) * ff // tp)
        parts.append(relu(x @ W1[:, cols]) @ W2[cols])
    out = sum(parts)                                 # the all-reduce
    print(f"  TP={tp}: each GPU holds {W1[:, :ff // tp].size + W2[:ff // tp].size:,} of "
          f"{W1.size + W2.size:,} weights, max error {np.abs(out - ref).max():.1e}")

print("\nPart 2. All-reduce cost per decode step, Llama-3.3-70B-like (80 layers, hidden 8192)")
layers, hidden, bytes_ = 80, 8192, 2
for link, gbs in [("NVLink (~450 GB/s per direction)", 450), ("PCIe 4.0 x16 (~25 GB/s)", 25)]:
    for tp in (2, 4, 8):
        for batch in (1, 64):
            msg = batch * hidden * bytes_
            per_ar = 2 * (tp - 1) / tp * msg / (gbs * 1e9)       # ring all-reduce
            total = 2 * layers * per_ar                          # 2 all-reduces per layer
            print(f"  {link:<34} TP={tp} batch {batch:>2}: {total * 1e3:6.2f} ms per step")
print("  (Bandwidth only; real all-reduces add a few microseconds of latency each.)")

print("\nPart 3. MoE: a router sends each token to its top-k experts")
E, k, tokens = 16, 1, 4096                   # Llama 4 Scout: 16 experts, 1 routed per token
logits = rng.normal(size=(tokens, E)) + np.linspace(0, 1.0, E)   # router slightly prefers some
chosen = np.argsort(-logits, axis=1)[:, :k]
load = np.bincount(chosen.ravel(), minlength=E)
print(f"  tokens per expert: min {load.min()}, max {load.max()}, ideal {tokens * k // E}")
print(f"  busiest expert does {load.max() / (tokens * k / E):.1f}x its share; with one expert per GPU")
print("  (expert parallelism), everyone waits for that GPU.")
total_b, active_b = 109, 17
print(f"\n  Memory vs compute: Scout stores {total_b}B parameters but uses ~{active_b}B per token,")
print(f"  so it needs {total_b / active_b:.1f}x the memory of a dense model with the same per-token FLOPs.")
