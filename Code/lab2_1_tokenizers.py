"""Lab 2.1: Tokens are the unit of cost, speed and context length.
We build three tokenizers (characters, words, and byte-level BPE trained from
scratch), then see how vocabulary size trades sequence length against the size
of the embedding table, and why code, numbers and non-English text cost more
tokens. Plain Python + NumPy. If `tiktoken` is installed, Part 6 also counts
tokens with a production tokenizer.
"""
import re
from collections import Counter

import numpy as np

CORPUS = """
Inference is where most of the cost of a language model goes. Every request is
split into tokens, the model reads the prompt in one prefill pass, and then it
decodes one token at a time until it reaches a stop token or the token limit.
The time to the first token depends on the prompt length, and the time between
tokens depends on how fast the model weights and the key value cache can be read
from memory. Batching many requests together lets the server read the weights
once and use them for many users. Quantization stores the weights in fewer bits,
so there is less data to move. Paged attention stores the key value cache in
small blocks, so less memory is wasted. Prefix caching reuses the cache when many
requests share the same system prompt. Together these ideas let one GPU serve
many more users at the same latency.
""" * 4

# ---------------------------------------------------------------------------
print("Part 1. Characters vs words")
sample = "The model decodes one token at a time until it reaches a stop token."
chars = list(sample)
words = re.findall(r"\w+|[^\w\s]", sample)
print(f"  text: {sample!r}")
print(f"  character tokens: {len(chars):3d}   (tiny vocabulary, very long sequences)")
print(f"  word tokens     : {len(words):3d}   (short sequences, but every new word is unknown)")
vocab_words = set(re.findall(r"\w+", CORPUS.lower()))
unseen = [w for w in re.findall(r"\w+", "Speculative decoding drafts tokens cheaply".lower())
          if w not in vocab_words]
print(f"  word vocabulary from the corpus: {len(vocab_words)} words; "
      f"unknown words in a new sentence: {unseen}")


# ---------------------------------------------------------------------------
# Byte-level BPE: start from the 256 byte values, repeatedly merge the most
# frequent adjacent pair. Any string can be encoded (no unknown tokens).
PRETOKEN = re.compile(r" ?\w+| ?[^\w\s]+|\s+")


def train_bpe(text, n_merges):
    words = Counter(tuple(w.encode("utf-8")) for w in PRETOKEN.findall(text))
    vocab = {i: bytes([i]) for i in range(256)}
    merges = {}
    for _ in range(n_merges):
        pairs = Counter()
        for w, f in words.items():
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] += f
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        new_id = 256 + len(merges)
        merges[best] = new_id
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]
        merged = Counter()
        for w, f in words.items():
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and (w[i], w[i + 1]) == best:
                    out.append(new_id); i += 2
                else:
                    out.append(w[i]); i += 1
            merged[tuple(out)] += f
        words = merged
    return merges, vocab


def encode(text, merges):
    ids = []
    for piece in PRETOKEN.findall(text):
        w = list(piece.encode("utf-8"))
        while len(w) > 1:                       # apply the earliest-learned merge first
            ranked = [(merges.get((a, b), 1 << 30), i) for i, (a, b) in enumerate(zip(w, w[1:]))]
            rank, i = min(ranked)
            if rank == 1 << 30:
                break
            w[i:i + 2] = [merges[(w[i], w[i + 1])]]
        ids.extend(w)
    return ids


def decode(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")


print("\nPart 2. Train a byte-level BPE tokenizer (up to 300 merges)")
merges, vocab = train_bpe(CORPUS, 300)
first = [vocab[i].decode("utf-8", "replace") for i in range(256, 266)]
n_learned = len(merges)
late = [vocab[i].decode("utf-8", "replace") for i in range(256 + n_learned - 10, 256 + n_learned)]
print(f"  first merges learned: {first}")
print(f"  last merges learned : {late}")
print(f"  merges learned: {n_learned} (training stops early once every corpus word is a single token)")
ids = encode(sample, merges)
print(f"  {len(ids)} BPE tokens: {[vocab[i].decode('utf-8', 'replace') for i in ids]}")
print(f"  round trip exact: {decode(ids, vocab) == sample}")

print("\nPart 3. Bigger vocabulary -> fewer tokens, but a bigger embedding table")
test = "The time to the first token depends on the prompt length and the batch size."
print("  merges  vocab   tokens  tokens/word")
n_words = len(test.split())
for n in [0, 25, 75, 150, 300]:
    m, v = train_bpe(CORPUS, n)
    t = len(encode(test, m))
    print(f"  {n:6d}  {len(v):5d}   {t:6d}  {t / n_words:11.2f}")
print("  Real tokenizers use 32K-200K tokens. Each one needs an embedding row:")
for name, vocab_size, d, total, tied in [("Qwen3-0.6B", 151_936, 1024, 0.6e9, True),
                                         ("Llama 3 70B", 128_256, 8192, 70.6e9, False)]:
    emb = vocab_size * d * (1 if tied else 2)
    print(f"    {name:<12} {vocab_size:,} x {d:,} = {vocab_size * d / 1e6:7.1f}M params per table"
          f" ({'tied: 1 table' if tied else 'untied: 2 tables'}) = {emb / total:5.1%} of the model")
print("  That large embedding share in small models is why Lab 12.1 (06) sees ~42%, not 75%, savings.")

print("\nPart 4. Some text costs more tokens than others (same tokenizer)")
texts = {
    "English prose": "Batching lets the server read the weights once for many users.",
    "Python code": "def kv(n, l=28, h=8, d=128): return 2*n*l*h*d*2  # bytes",
    "Numbers": "3.14159 2.71828 1.41421 299792458 6.02214076e23",
    "German": "Die Stapelverarbeitung spart Speicherbandbreite bei der Inferenz.",
    "Japanese": "推論ではメモリ帯域幅がボトルネックになります。",
}
print("  kind           chars  tokens  chars/token")
for kind, t in texts.items():
    n = len(encode(t, merges))
    print(f"  {kind:<14} {len(t):5d}  {n:6d}  {len(t) / n:11.2f}")
print("  The tokenizer learned English inference text, so other text falls back to")
print("  short pieces or raw bytes (each Japanese character is 3 UTF-8 bytes).")

print("\nPart 5. Tokens drive cost and context limits")
price_in, price_out = 0.50, 1.50        # example prices in $ per 1M tokens
prompt_tokens, output_tokens, requests = 1_200, 300, 100_000
cost = requests * (prompt_tokens * price_in + output_tokens * price_out) / 1e6
print(f"  {requests:,} requests x ({prompt_tokens} in + {output_tokens} out) tokens at "
      f"${price_in}/${price_out} per 1M = ${cost:,.2f}")
ctx = 32_768
print(f"  A {ctx:,}-token context holds roughly {int(ctx * 0.75):,} English words (~0.75 words/token).")
print("  Code, numbers and non-English text use more tokens per word (Part 4), so the same")
print("  context holds less of them. Always count with the model's own tokenizer.")

print("\nPart 6. Optional: a production tokenizer")
try:
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    for kind, t in texts.items():
        print(f"  {kind:<14} o200k_base tokens: {len(enc.encode(t))}")
except Exception:
    print("  tiktoken not installed (pip install tiktoken) - skipped.")
    print("  For Qwen3 itself: AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B') in transformers.")
