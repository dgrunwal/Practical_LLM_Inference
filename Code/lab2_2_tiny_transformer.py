"""Lab 2.2: One generation step, from token IDs to logits.
Part 1 repeats the single-head 'fox' example from the course (old lab 02, part 1).
Parts 2-6 use tiny_llama.py, a Llama-style decoder in NumPy: causal attention,
the seven linear layers of a block, parameter counts for real models, RoPE,
and the autoregressive loop with stop conditions. Python 3 + NumPy.
"""
import numpy as np

import tiny_llama as tl
from tiny_llama import WORDS, Config

# ---------------------------------------------------------------------------
print("Part 1. One attention step for the 4th token ('fox') - single head, no masking needed")
rng = np.random.default_rng(0)            # same seed and draws as the course lab
VOCAB, D = 12, 16
E = rng.normal(size=(VOCAB, D))
Wq, Wk, Wv, Wo = (rng.normal(size=(D, D)) / np.sqrt(D) for _ in range(4))
toks = [1, 2, 3, 4]                       # the quick brown fox
X = E[toks]
Q, K, V = X @ Wq, X @ Wk, X @ Wv
scores = K @ Q[-1] / np.sqrt(D)           # one dot product per token so far
w = tl.softmax(scores)
for t, s, wt in zip(toks, scores, w):
    print(f"  '{WORDS[t]:<5}' score {s:+.2f} -> weight {wt:.2f}")
print(f"  weights sum to {w.sum():.2f}; output = weighted sum of V rows ({(w @ V).shape[0]} numbers)")

# ---------------------------------------------------------------------------
print("\nPart 2. Causal attention for the whole prompt at once (tiny_llama, layer 0, head 0)")
params = tl.init_params(seed=0)
logits, attn = tl.forward(params, toks)
A = attn[0][0]                            # (T, T) for layer 0, head 0
print("  rows = query token, columns = key token; zeros above the diagonal are the mask")
print("           " + "".join(f"{WORDS[t]:>7}" for t in toks))
for i, t in enumerate(toks):
    print(f"  {WORDS[t]:>7}  " + "".join(f"{A[i, j]:7.2f}" for j in range(len(toks))))
print(f"  logits shape {logits.shape}: one score per vocabulary word for EVERY position;")
print(f"  generation only needs the last row. Top word after 'fox': '{WORDS[int(np.argmax(logits[-1]))]}'")

# ---------------------------------------------------------------------------
print("\nPart 3. The seven linear layers in one Llama-style block")
L = params["layers"][0]
names = [("wq", "attention Q"), ("wk", "attention K"), ("wv", "attention V"), ("wo", "attention O"),
         ("w_gate", "FFN gate"), ("w_up", "FFN up"), ("w_down", "FFN down")]
total = 0
for key, label in names:
    shape = L[key].shape
    total += L[key].size
    print(f"  {label:<12} {key:<7} {str(shape):<9} {L[key].size:6,} weights")
print(f"  block total {total:,} weights (+ {2 * Config.d_model} RMSNorm weights)."
      f" K and V are narrower: {Config.n_kv_heads} KV heads vs {Config.n_heads} query heads (GQA).")
print("  GPT-2-style blocks (Raschka ch. 4) have one fused QKV and a 2-layer GELU FFN instead.")


# ---------------------------------------------------------------------------
def count_params(hidden, inter, layers, heads, kv_heads, head_dim, vocab, tied):
    attn = hidden * heads * head_dim * 2 + hidden * kv_heads * head_dim * 2   # Q,O + K,V
    ffn = 3 * hidden * inter
    norms = 2 * hidden
    body = layers * (attn + ffn + norms) + hidden
    emb = vocab * hidden * (1 if tied else 2)
    return body, emb


print("\nPart 4. The same formula gives the real model sizes (configs from Hugging Face)")
for name, cfg in [
    ("Qwen3-0.6B", dict(hidden=1024, inter=3072, layers=28, heads=16, kv_heads=8, head_dim=128,
                        vocab=151_936, tied=True)),
    ("Llama 3 70B", dict(hidden=8192, inter=28672, layers=80, heads=64, kv_heads=8, head_dim=128,
                         vocab=128_256, tied=False)),
]:
    body, emb = count_params(**cfg)
    print(f"  {name:<12} blocks {body / 1e9:6.2f}B + embeddings {emb / 1e9:5.2f}B = {(body + emb) / 1e9:6.2f}B"
          f"  ({body / (body + emb):.0%} in the blocks)")
print("  Qwen3-0.6B's model card lists 0.44B non-embedding params; the blocks above match.")
print("  (Qwen3 also has small per-head Q/K norms, ignored here.)")

# ---------------------------------------------------------------------------
print("\nPart 5. RoPE: attention scores depend on relative position only")
rq = np.random.default_rng(1)
q = rq.normal(size=(1, 1, Config.head_dim))
k = rq.normal(size=(1, 1, Config.head_dim))
for m, n in [(5, 2), (105, 102), (1005, 1002), (5, 4)]:
    s = float((tl.rope(q, [m]) * tl.rope(k, [n])).sum())
    print(f"  query at {m:>4}, key at {n:>4} (distance {m - n}): score {s:+.4f}")
print("  Same distance -> same score, wherever the pair sits. That is why RoPE models")
print("  can cache K once (already rotated) and never recompute it - see Lab 3.1.")

# ---------------------------------------------------------------------------
print("\nPart 6. The autoregressive loop and stop conditions")
prompt = [1, 2, 3]
print(f"  prompt: {tl.text(prompt)}")
seq, _, _, reason = tl.generate(params, prompt, max_new_tokens=12, stop_ids=())
print(f"  ignoring <eos>    : {tl.text(seq[len(prompt):])}")
print(f"                      stopped by {reason} after {len(seq) - len(prompt)} new tokens")
seq, _, _, reason = tl.generate(params, prompt, max_new_tokens=12)
print(f"  stopping at <eos> : {tl.text(seq[len(prompt):])}")
print(f"                      stopped by {reason} after {len(seq) - len(prompt)} new tokens")
print("  Servers use both: a stop token (or stop strings) and a max_tokens limit.")
print("  Every new token needs a full forward pass over all layers: that is the decode loop")
print("  whose cost the rest of the book attacks.")
