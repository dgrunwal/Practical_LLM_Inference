"""Lab 13.1 (was 07): Perplexity with a sliding window, then 'quantize' the model and compare.
The model is a tiny NumPy bigram language model trained on a toy corpus.
Perplexity = exp(average cross-entropy). Lower is better."""
import numpy as np

text = ("the quick brown fox jumps over the lazy dog . the lazy dog sleeps . "
        "a quick cat runs over the brown dog . the fox runs . ") * 30
words = text.split()
vocab = sorted(set(words)); idx = {w: i for i, w in enumerate(vocab)}
ids = np.array([idx[w] for w in words])
split = int(len(ids) * 0.8)
train, test = ids[:split], ids[split:]          # held-out test split: no data leakage

V = len(vocab)
counts = np.ones((V, V))                         # add-one smoothing
for a, b in zip(train[:-1], train[1:]):
    counts[a, b] += 1
logits = np.log(counts / counts.sum(axis=1, keepdims=True))   # the 'weights'

def perplexity(logits, ids, window=32, stride=16):
    """Slide a window; score only tokens not scored by the previous window."""
    nll, n, scored_to = 0.0, 0, 0
    for start in range(0, len(ids) - 1, stride):
        end = min(start + window, len(ids))
        for t in range(max(start + 1, scored_to + 1), end):
            row = logits[ids[t - 1]]
            logp = row - np.log(np.exp(row).sum())
            nll -= logp[ids[t]]; n += 1
        scored_to = end - 1
        if end == len(ids):
            break
    return float(np.exp(nll / n)), n

def quantize(w, bits):
    q = 2 ** (bits - 1) - 1
    s = np.abs(w).max(axis=1, keepdims=True) / q
    return np.clip(np.round(w / s), -q, q) * s

base, n = perplexity(logits, test)
print(f"Scored {n} held-out tokens")
print(f"  base (full precision)  perplexity {base:6.3f}")
for bits in (8, 4, 3):
    p, _ = perplexity(quantize(logits, bits), test)
    print(f"  INT{bits} weights            perplexity {p:6.3f}  ({(p - base) / base:+6.1%})")

print("\nCourse result (Qwen3-0.6B, wikitext-2):")
b, q = 32.79, 35.48
print(f"  base {b}, W4A16 {q} -> ({q} - {b}) / {b} = {(q - b) / b:.1%} higher perplexity")
