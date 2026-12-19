"""Lab 10.1 (was 04): Quantization by hand - round-to-nearest (RTN), INT8 / INT4 / FP8,
per-tensor vs per-channel vs per-group scales, and W8A16 vs W8A8 matmuls.
NumPy only."""
import numpy as np

rng = np.random.default_rng(1)

print("Part 1. Pi with fewer digits = the idea of quantization")
for digits in (5, 2, 0):
    print(f"  {round(np.pi, digits)}")

def quant_int(x, bits, axis=None, group=None):
    """Symmetric RTN. Returns the dequantized tensor (what the math will 'see')."""
    qmax = 2 ** (bits - 1) - 1                  # 127 for INT8, 7 for INT4
    if group:                                   # one scale per `group` values in a row
        r, c = x.shape
        g = x.reshape(r, c // group, group)
        s = np.abs(g).max(axis=2, keepdims=True) / qmax
        return (np.clip(np.round(g / s), -qmax, qmax) * s).reshape(r, c)
    s = np.abs(x).max(axis=axis, keepdims=axis is not None) / qmax
    return np.clip(np.round(x / s), -qmax, qmax) * s

def to_fp8_e4m3(x):
    """Simulate FP8 E4M3: 3 mantissa bits, max 448, per-tensor scale."""
    s = np.abs(x).max() / 448.0
    y = x / s
    exp = np.floor(np.log2(np.maximum(np.abs(y), 2.0 ** -6)))
    step = 2.0 ** (exp - 3)                     # 3 mantissa bits -> 8 steps per power of 2
    return np.clip(np.round(y / step) * step, -448, 448) * s

W = rng.normal(0, 0.02, size=(256, 512))       # a linear layer's weights
W[3, :] *= 8                                    # one 'loud' output row
W[:, 7] *= 6                                    # one 'loud' input column

def err(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)

print("\nPart 2. Relative weight error by format and scale granularity")
rows = [("INT8 per-tensor", quant_int(W, 8)),
        ("INT8 per-channel (row)", quant_int(W, 8, axis=1)),
        ("FP8 E4M3 per-tensor", to_fp8_e4m3(W)),
        ("INT4 per-tensor", quant_int(W, 4)),
        ("INT4 per-channel (row)", quant_int(W, 4, axis=1)),
        ("INT4 per-group of 128", quant_int(W, 4, group=128))]
for name, Wq in rows:
    print(f"  {name:<24} error {err(Wq, W):6.2%}")
print("  Finer scales (per-channel, per-group) protect small values from big neighbours.")

print("\nPart 3. Bytes per weight (group-128 INT4 stores one FP16 scale per 128 weights)")
for name, b in [("BF16", 2), ("INT8/FP8", 1), ("INT4 + group scales", 0.5 + 2 / 128)]:
    print(f"  {name:<20} {b:.4f} bytes -> {2/b:.2f}x smaller than BF16")

print("\nPart 4. W8A16 vs W8A8 on one linear layer y = x @ W.T")
x = rng.normal(size=(4, 512))
y_ref = x @ W.T
# W8A16: weights stored INT8, DEQUANTIZED to 16-bit before the multiply
Wq = quant_int(W, 8, axis=1)
y_w8a16 = x @ Wq.T
# W8A8: integer x integer multiply, then rescale (what INT8 tensor cores do)
sw = np.abs(W).max(axis=1) / 127; sx = np.abs(x).max(axis=1) / 127
Wi = np.round(W / sw[:, None]).astype(np.int32); xi = np.round(x / sx[:, None]).astype(np.int32)
y_w8a8 = (xi @ Wi.T) * sx[:, None] * sw[None, :]
print(f"  W8A16 output error {err(y_w8a16, y_ref):6.3%}  (win: half the bytes to move)")
print(f"  W8A8  output error {err(y_w8a8, y_ref):6.3%}  (win: bytes AND faster 8-bit tensor-core math)")
print(f"  integer accumulator dtype: {(xi @ Wi.T).dtype}")

print("\nPart 5. Micro-scaled 4-bit floats (MXFP4 and NVFP4)")
# FP4 E2M1 can only represent these magnitudes:
FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
def to_fp4(v):
    idx = np.abs(np.abs(v)[..., None] - FP4).argmin(-1)
    return np.sign(v) * FP4[idx]
def mx_quant(w, block, pow2_scale):
    b = w.reshape(-1, block)
    s = np.abs(b).max(axis=1, keepdims=True) / 6
    if pow2_scale:                         # MXFP4: E8M0 scale = a power of two
        s = 2.0 ** np.ceil(np.log2(s))
    return (to_fp4(b / s) * s).reshape(w.shape)   # NVFP4 keeps an FP8 E4M3 scale (approximated here)
print(f"  {'INT4 per-group 128':<24} error {err(quant_int(W, 4, group=128), W):6.2%}")
print(f"  {'MXFP4 (block 32, 2^k)':<24} error {err(mx_quant(W, 32, True), W):6.2%}")
print(f"  {'NVFP4 (block 16, FP8)':<24} error {err(mx_quant(W, 16, False), W):6.2%}")
print("  Smaller blocks and finer scales cut error; Blackwell GPUs run these formats natively.")
