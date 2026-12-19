"""Lab 2.3: From logits to the next token - greedy, temperature, top-k, top-p.
We start from a fixed set of logits for the word after 'the quick brown' and apply
each sampling control, then read logprobs the way an OpenAI-compatible server
returns them. Python 3 + NumPy.
"""
import numpy as np

WORDS = ["<eos>", "the", "quick", "brown", "fox", "jumps", "over", "lazy",
         "dog", "a", "cat", "runs"]
# Hand-made logits for the next word after "the quick brown"
LOGITS = np.array([-1.0, 0.5, -0.5, -2.0, 4.0, 0.2, 0.0, 0.3, 2.6, 0.4, 2.2, 1.0])


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def log_softmax(x):
    z = x - x.max()
    return z - np.log(np.exp(z).sum())


def top_k_filter(logits, k):
    out = np.full_like(logits, -np.inf)
    idx = np.argsort(logits)[::-1][:k]
    out[idx] = logits[idx]
    return out


def top_p_filter(logits, p):
    """Keep the smallest set of tokens whose probability adds up to >= p."""
    probs = softmax(logits)
    order = np.argsort(probs)[::-1]
    cum = np.cumsum(probs[order])
    keep = order[: int(np.searchsorted(cum, p) + 1)]
    out = np.full_like(logits, -np.inf)
    out[keep] = logits[keep]
    return out


def show(title, probs, n=5):
    order = np.argsort(probs)[::-1][:n]
    kept = int((probs > 0).sum())
    cells = "  ".join(f"{WORDS[i]} {probs[i]:.2f}" for i in order if probs[i] > 0)
    print(f"  {title:<22} kept {kept:2d}: {cells}")


def entropy_bits(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


# ---------------------------------------------------------------------------
print("Part 1. Logits -> probabilities -> greedy choice")
probs = softmax(LOGITS)
show("softmax", probs)
print(f"  greedy (argmax) always picks '{WORDS[int(np.argmax(LOGITS))]}'; probabilities sum to {probs.sum():.2f}")

print("\nPart 2. Temperature: divide the logits by T before softmax")
for T in [0.2, 0.7, 1.0, 1.5]:
    p = softmax(LOGITS / T)
    show(f"T={T}  ({entropy_bits(p):.2f} bits)", p)
print("  Low T sharpens toward greedy; high T flattens toward random. T=0 means greedy.")

print("\nPart 3. Top-k and top-p (nucleus) cut off the long tail")
show("top-k  k=3", softmax(top_k_filter(LOGITS, 3)))
show("top-p  p=0.9", softmax(top_p_filter(LOGITS, 0.9)))
show("top-p  p=0.9, T=1.5", softmax(top_p_filter(LOGITS / 1.5, 0.9)))
print("  Top-k keeps a fixed number of words; top-p keeps however many it takes to reach p,")
print("  so it adapts: few words when the model is sure, many when it is not.")
print("  A common order: penalties -> temperature -> top-k/top-p -> sample.")

print("\nPart 4. Sampling is random but reproducible with a seed")
rng = np.random.default_rng(42)
p = softmax(top_p_filter(LOGITS / 0.7, 0.9))
draws = rng.choice(len(WORDS), size=10_000, p=p)
counts = np.bincount(draws, minlength=len(WORDS)) / len(draws)
print(f"  T=0.7 + top-p 0.9 keeps {int((p > 0).sum())} words; 10,000 draws:")
for i in [j for j in np.argsort(p)[::-1] if p[j] > 0]:
    print(f"  '{WORDS[i]:<4}' expected {p[i]:.3f}  observed {counts[i]:.3f}")
a = np.random.default_rng(7).choice(len(WORDS), size=8, p=p)
b = np.random.default_rng(7).choice(len(WORDS), size=8, p=p)
print(f"  seed 7 twice -> same draws: {list(a) == list(b)}  ({' '.join(WORDS[i] for i in a)})")
print("  On a real server, batching and GPU kernels can still change results slightly;")
print("  a seed makes sampling repeatable, not bit-exact across setups.")

print("\nPart 5. Repetition penalty")
history = [1, 4, 5, 6, 1, 7]                   # "the fox jumps over the lazy" so far
next_logits = np.array([-1.0, 3.0, -0.5, -1.0, 1.0, 0.0, 0.0, 0.5, 2.5, 0.4, 0.8, 0.2])
pen = 1.3
adj = next_logits.copy()
for t in set(history):                          # CTRL-style: shrink logits of seen tokens
    adj[t] = adj[t] / pen if adj[t] > 0 else adj[t] * pen
show("no penalty", softmax(next_logits))
show(f"repetition_penalty={pen}", softmax(adj))
print("  'the' was already used twice, so the penalty lets 'dog' win.")

print("\nPart 6. Logprobs: what the server reports and what they tell you")
chosen = [4, 5, 6]                              # "fox jumps over"
step_logits = [LOGITS,
               np.array([-1, 0.1, -1, -1, -1, 3.2, 1.5, 0, 0.2, 0, 0, 2.0]),
               np.array([-1, 0.5, -1, -1, -1, -1, 1.2, 0.3, 0.1, 0.8, 0, 0.6])]
total = 0.0
for tok, lg in zip(chosen, step_logits):
    lp = log_softmax(np.asarray(lg, dtype=float))
    total += lp[tok]
    alts = ", ".join(f"{WORDS[i]} {lp[i]:.2f}" for i in np.argsort(lp)[::-1][:3])
    print(f"  token '{WORDS[tok]:<5}' logprob {lp[tok]:6.2f} (p={np.exp(lp[tok]):.2f})   top-3: {alts}")
ppl = np.exp(-total / len(chosen))
print(f"  sequence logprob {total:.2f}; perplexity = exp(-mean logprob) = {ppl:.2f}")
print("  Even the chosen token can have a low probability ('over', p=0.23): a sign the model was unsure.")
print("  Perplexity over a held-out text is the quality metric used in Lab 13.1 (07).")
