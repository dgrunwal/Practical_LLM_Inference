"""Lab 15.1: Speculative decoding with rejection sampling (NumPy).
A cheap draft model proposes k tokens; the big target model checks all k in ONE
forward pass. Accept token x with probability min(1, p(x)/q(x)); on rejection,
sample from max(0, p - q). The output distribution equals the target's exactly.
"""
import numpy as np

rng = np.random.default_rng(0)
VOCAB = 8


def dist(seed, sharp):
    z = np.random.default_rng(seed).normal(size=VOCAB) * sharp
    return np.exp(z) / np.exp(z).sum()


p = dist(1, 2.0)                             # target model's next-token distribution
q_good = 0.8 * p + 0.2 * dist(2, 2.0)       # a draft that mostly agrees
q_bad = dist(3, 2.0)                         # a draft that disagrees


def verify(p, q):
    x = rng.choice(VOCAB, p=q)
    if rng.random() < min(1, p[x] / q[x]):
        return x, True
    residual = np.maximum(p - q, 0)
    return rng.choice(VOCAB, p=residual / residual.sum()), False


print("Part 1. The output distribution is preserved")
for name, q in [("good draft", q_good), ("bad draft", q_bad)]:
    draws = [verify(p, q) for _ in range(50_000)]
    freq = np.bincount([x for x, _ in draws], minlength=VOCAB) / len(draws)
    acc = np.mean([a for _, a in draws])
    print(f"  {name}: acceptance {acc:.0%}, max |freq - p| = {np.abs(freq - p).max():.3f}")
    print(f"    theory: acceptance = sum(min(p, q)) = {np.minimum(p, q).sum():.0%}")

print("\nPart 2. Expected tokens per target pass with k draft tokens, acceptance a")
print("  E = (1 - a^(k+1)) / (1 - a)   (includes the bonus token from the target)")
print(f"  {'a':>5}" + "".join(f"{'k=' + str(k):>8}" for k in (1, 2, 4, 8)))
for a in (0.5, 0.7, 0.8, 0.9):
    print(f"  {a:>5}" + "".join(f"{(1 - a ** (k + 1)) / (1 - a):8.2f}" for k in (1, 2, 4, 8)))

print("\nPart 3. Speedup once the draft's own cost is counted")
c = 0.05                                     # draft pass cost / target pass cost
for a in (0.6, 0.8):
    best = max(range(1, 11), key=lambda k: ((1 - a ** (k + 1)) / (1 - a)) / (1 + k * c))
    for k in sorted({2, 4, best}):
        e = (1 - a ** (k + 1)) / (1 - a)
        print(f"  a={a} k={k:>2}: {e:.2f} tokens per pass, speedup {e / (1 + k * c):.2f}x")
print("  Gains are largest at low batch sizes, where decode is memory bound (Chapter 4).")
