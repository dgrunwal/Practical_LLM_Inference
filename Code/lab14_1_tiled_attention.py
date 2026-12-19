"""Lab 14.1: FlashAttention's core idea in NumPy (tiling + online softmax).
Standard attention writes the full N x N score matrix to memory. FlashAttention
processes K/V in tiles and keeps a running max and running sum, so the N x N
matrix never exists. Same answer, far fewer bytes moved.
"""
import numpy as np

rng = np.random.default_rng(0)
N, d, TILE = 1024, 64, 128
Q, K, V = (rng.normal(size=(N, d)).astype(np.float32) for _ in range(3))


def standard(Q, K, V):
    S = Q @ K.T / np.sqrt(d)                       # N x N, stored in memory
    P = np.exp(S - S.max(axis=1, keepdims=True))
    return (P / P.sum(axis=1, keepdims=True)) @ V


def tiled(Q, K, V, tile=TILE):
    out = np.zeros_like(Q)
    m = np.full((len(Q), 1), -np.inf, dtype=np.float32)   # running max per query
    l = np.zeros((len(Q), 1), dtype=np.float32)           # running softmax sum
    for j in range(0, len(K), tile):
        S = Q @ K[j:j + tile].T / np.sqrt(d)                # only N x tile at a time
        m_new = np.maximum(m, S.max(axis=1, keepdims=True))
        scale = np.exp(m - m_new)                           # rescale what we had so far
        P = np.exp(S - m_new)
        l = l * scale + P.sum(axis=1, keepdims=True)
        out = out * scale + P @ V[j:j + tile]
        m = m_new
    return out / l


print("Part 1. Same result")
a, b = standard(Q, K, V), tiled(Q, K, V)
print(f"  max |standard - tiled| = {np.abs(a - b).max():.2e}")

print("\nPart 2. Memory traffic per head (FP16, 2 bytes), rough model")
for n in (1024, 8192, 32768, 131072):
    qkvo = 4 * n * d * 2
    std = qkvo + 2 * (n * n * 2) * 2          # write + read S, then write + read P
    print(f"  N={n:>6}: standard {std / 1e6:10.1f} MB   tiled {qkvo / 1e6:7.1f} MB   "
          f"({std / qkvo:6.0f}x less)")
print("  The N x N matrix grows with N^2; tiling keeps traffic linear in N.")

print("\nPart 3. Tile size only changes how much fits in fast on-chip SRAM")
for t in (32, 128, 512):
    sram_kb = (t * d * 2 * 2 + t * t * 4) / 1024     # one K and V tile + one score tile
    print(f"  tile {t:>3}: ~{sram_kb:6.0f} KB per block, result error {np.abs(tiled(Q, K, V, t) - a).max():.1e}")
print("  An H100 SM has 228 KB of shared memory, which caps the tile size.")
