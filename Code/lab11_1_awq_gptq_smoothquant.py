"""Lab 11.1 (was 05): Why calibrated quantization beats naive rounding.
Toy versions of AWQ (activation-aware scaling), GPTQ (error compensation using
the Hessian H = X^T X), SmoothQuant (move activation outliers into weights),
and 2:4 sparsity. NumPy only. Real tools: LLM Compressor / AutoAWQ / GPTQModel."""
import numpy as np

rng = np.random.default_rng(2)
d_in, d_out, n_cal = 128, 64, 512
# Calibration activations: a few input channels are much louder (real LLMs do this).
scale = np.ones(d_in); scale[rng.choice(d_in, 4, replace=False)] = 20
# Real activations are correlated across channels, so we mix 32 hidden factors
X = (rng.normal(size=(n_cal, 32)) @ rng.normal(size=(32, d_in)) / np.sqrt(32)
     + 0.3 * rng.normal(size=(n_cal, d_in))) * scale
W = rng.normal(0, 0.05, size=(d_out, d_in))
Y = X @ W.T

def rtn(W, bits=4):
    q = 2 ** (bits - 1) - 1
    s = np.abs(W).max(axis=1, keepdims=True) / q
    return np.clip(np.round(W / s), -q, q) * s

def out_err(Wq):
    return np.linalg.norm(X @ Wq.T - Y) / np.linalg.norm(Y)

print("Part 1. Round-to-nearest INT4 (no calibration data)")
print(f"  output error {out_err(rtn(W)):.3%}")

print("\nPart 2. AWQ idea: scale up weights that meet big activations, then quantize")
act = np.abs(X).mean(axis=0)
best = None
for alpha in np.linspace(0, 1, 11):              # grid search, like AWQ
    s = act ** alpha; s /= np.sqrt(s.max() * s.min())
    Wq = rtn(W * s) / s                           # fold 1/s back (into the previous op)
    e = out_err(Wq)
    if best is None or e < best[0]:
        best = (e, alpha)
print(f"  best alpha {best[1]:.1f} -> output error {best[0]:.3%}")

print("\nPart 3. GPTQ idea: quantize column by column, push the error onto later columns")
def gptq(W, X, bits=4, damp=0.01, act_order=False):
    n = W.shape[1]
    H = X.T @ X
    perm = np.argsort(-np.diag(H)) if act_order else np.arange(n)  # loud columns first
    W = W[:, perm].copy(); H = H[np.ix_(perm, perm)]
    H += damp * np.mean(np.diag(H)) * np.eye(n)
    Hinv = np.linalg.cholesky(np.linalg.inv(H)).T  # upper Cholesky of H^-1
    q = 2 ** (bits - 1) - 1
    s = np.abs(W).max(axis=1, keepdims=True) / q
    Q = np.zeros_like(W)
    for j in range(n):
        Q[:, j] = np.clip(np.round(W[:, j] / s[:, 0]), -q, q) * s[:, 0]
        e = (W[:, j] - Q[:, j]) / Hinv[j, j]
        W[:, j + 1:] -= np.outer(e, Hinv[j, j + 1:])   # compensate remaining weights
    out = np.empty_like(Q); out[:, perm] = Q
    return out
print(f"  GPTQ, natural column order  output error {out_err(gptq(W, X)):.3%}")
print(f"  GPTQ, act_order (loud first) output error {out_err(gptq(W, X, act_order=True)):.3%}")

print("\nPart 4. SmoothQuant idea (for W8A8): activations have outliers, weights do not")
def q8(a, axis):
    s = np.abs(a).max(axis=axis, keepdims=True) / 127
    return np.round(a / s) * s
def w8a8_err(Xs, Ws):
    return np.linalg.norm(q8(Xs, 1) @ q8(Ws, 1).T - Y) / np.linalg.norm(Y)
s = np.sqrt(np.abs(X).max(axis=0) / np.abs(W).max(axis=0))   # alpha = 0.5
print(f"  W8A8 plain     error {w8a8_err(X, W):.3%}")
print(f"  W8A8 smoothed  error {w8a8_err(X / s, W * s):.3%}  (X/s and W*s give the same product)")

print("\nPart 5. 2:4 sparsity: keep the 2 largest of every 4 weights")
G = W.reshape(d_out, -1, 4)
keep = np.argsort(np.abs(G), axis=2)[:, :, 2:]
mask = np.zeros_like(G, dtype=bool); np.put_along_axis(mask, keep, True, axis=2)
Ws = (G * mask).reshape(W.shape)
print(f"  zeros: {np.mean(Ws == 0):.0%}  output error {out_err(Ws):.1%}"
      "  (real use needs SparseGPT + fine-tuning to recover accuracy)")
