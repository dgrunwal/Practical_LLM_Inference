"""Lab 12.1 (was 06): Why W4A16 on Qwen3-0.6B saved ~42%, not 75%.
Only the Linear layers inside the transformer blocks are quantized; the embedding
and lm_head stay BF16. Shapes from the Qwen3-0.6B config (28 layers, hidden 1024,
16 query heads, 8 KV heads, head_dim 128, MLP 3072, vocab 151,936).
This is a reconstruction; the course measured the real folders."""
L, H, NQ, NKV, HD, FF, V = 28, 1024, 16, 8, 128, 3072, 151_936
linear_per_layer = (H * NQ * HD + 2 * H * NKV * HD + NQ * HD * H) + 3 * H * FF
linear = L * linear_per_layer
embed = V * H
other = L * 2 * H + L * 2 * HD + H                  # RMSNorm weights (tiny)
print(f"Linear (q,k,v,o,gate,up,down): {linear/1e6:7.1f} M params")
print(f"Embedding:                     {embed/1e6:7.1f} M params")
print(f"Norms:                         {other/1e6:7.2f} M params")

int4 = 0.5 + 2 / 128 + 0.5 / 128     # 4-bit value + FP16 scale and INT4 zero point per group of 128
for label, lm_head in [("lm_head shares the embedding (tied)", 0),
                       ("lm_head stored as its own BF16 tensor", embed)]:
    before = 2 * (linear + embed + lm_head + other)
    after = int4 * linear + 2 * (embed + lm_head + other)
    print(f"\n{label}")
    print(f"  BF16 size  {before/1e9:5.2f} GB    W4A16 size {after/1e9:5.2f} GB"
          f"    reduction {1 - after/before:5.1%}")
print("\nThe second case is close to the 42% the course measured.")
print("Linear share of all weights decides the saving:")
for share in [0.55, 0.75, 0.90, 0.97]:
    print(f"  linear share {share:4.0%} -> max saving {share * (1 - int4/2):5.1%}")
print("A 70B model is ~97% linear weights, so it gets close to 4x smaller.")
