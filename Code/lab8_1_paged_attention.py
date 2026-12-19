"""Lab 8.1 (was 09): PagedAttention in NumPy.
KV cache split into fixed-size blocks (4 tokens each) placed anywhere in a pool;
a block table maps each request's logical blocks to physical blocks.
We show (1) the course's 'Artificial Intelligence is the future of technology'
walk-through, (2) attention over scattered blocks == attention over a contiguous
cache, (3) memory waste: max-length pre-allocation vs paging."""
import numpy as np

BLOCK, NUM_BLOCKS, D = 4, 8, 8
rng = np.random.default_rng(3)
K_pool = np.zeros((NUM_BLOCKS, BLOCK, D)); V_pool = np.zeros((NUM_BLOCKS, BLOCK, D))
free = [3, 6, 1, 0, 2, 4, 5, 7]                  # free list (order picked to match slides)

class Request:
    def __init__(self, name):
        self.name, self.table, self.n = name, [], 0      # block table + token count
    def append(self, k, v):
        if self.n % BLOCK == 0:                          # last block full -> grab a new one
            self.table.append(free.pop(0))
        b, slot = self.table[-1], self.n % BLOCK
        K_pool[b, slot], V_pool[b, slot] = k, v
        self.n += 1

print("Part 1. Filling blocks one token at a time")
req = Request("A"); keys, vals = [], []
for word in ["Artificial", "Intelligence", "is", "the", "future", "of", "technology"]:
    k, v = rng.normal(size=D), rng.normal(size=D)
    keys.append(k); vals.append(v); req.append(k, v)
    filled = [min(BLOCK, req.n - i * BLOCK) for i in range(len(req.table))]
    print(f"  + {word:<13} block table {req.table}  filled {filled}")

def paged_attention(q, r):
    """Read the KV cache block by block through the block table."""
    Ks, Vs = [], []
    for i, b in enumerate(r.table):
        n = min(BLOCK, r.n - i * BLOCK)
        Ks.append(K_pool[b, :n]); Vs.append(V_pool[b, :n])
    K, V = np.vstack(Ks), np.vstack(Vs)
    s = K @ q / np.sqrt(D); w = np.exp(s - s.max()); w /= w.sum()
    return w @ V

q = rng.normal(size=D)
K, V = np.array(keys), np.array(vals)
s = K @ q / np.sqrt(D); w = np.exp(s - s.max()); w /= w.sum()
print("\nPart 2. Paged result equals contiguous result:",
      np.allclose(paged_attention(q, req), w @ V))

print("\nPart 3. Memory waste with 1,000 requests, max length 2,048")
lens = np.random.default_rng(4).integers(20, 900, size=1000)   # real lengths vary a lot
used = lens.sum()
naive = 1000 * 2048                                             # reserve max length each
for bs in (16,):
    paged = (np.ceil(lens / bs) * bs).sum()
    print(f"  tokens actually stored     {used:>10,}")
    print(f"  naive slots reserved       {naive:>10,}  -> {used/naive:5.1%} used")
    print(f"  paged slots (block {bs})     {int(paged):>10,}  -> {used/paged:5.1%} used "
          f"(waste only in each last block)")
print("  vLLM paper: existing systems used only 20.4%-38.2% of KV memory for real tokens.")
