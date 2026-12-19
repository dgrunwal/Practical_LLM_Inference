"""Lab 7.1 (was 08): Static batching vs continuous batching.
A batch has 4 slots. Each step every running request makes one token.
Static: wait for the whole batch to finish. Continuous: refill a slot the
moment its request finishes (the course's T5/T6 example). Plain Python."""
import random

def static(lengths, slots=4):
    t, busy, timeline, done_at = 0, 0, [], {}
    for i in range(0, len(lengths), slots):
        batch = list(range(i, min(i + slots, len(lengths))))
        longest = max(lengths[r] for r in batch)
        for step in range(longest):
            row = [f"R{r+1}" if step < lengths[r] else " ." for r in batch]
            timeline.append(row); busy += sum(step < lengths[r] for r in batch)
        t += longest
        for r in batch:
            done_at[r] = t                       # results are returned when the batch ends
    return t, busy / (t * slots), timeline, done_at

def continuous(lengths, slots=4):
    queue, running, left, t, busy, timeline, done_at = list(range(len(lengths))), [], {}, 0, 0, [], {}
    while queue or running:
        while queue and len(running) < slots:     # fill free slots right away
            r = queue.pop(0); running.append(r); left[r] = lengths[r]
        timeline.append([f"R{r+1}" for r in running] + [" ."] * (slots - len(running)))
        busy += len(running); t += 1
        for r in running:
            left[r] -= 1
        for r in [r for r in running if left[r] == 0]:
            running.remove(r); done_at[r] = t
    return t, busy / (t * slots), timeline, done_at

lengths = [6, 8, 5, 7, 4, 6, 3, 5]               # R3 ends at T5, R1 at T6, R2 at T8 ...
for name, fn in [("Static", static), ("Continuous", continuous)]:
    t, util, tl, done = fn(lengths)
    print(f"{name} batching: {t} steps, slot utilization {util:.0%}, "
          f"mean finish step {sum(done.values())/len(done):.1f}")
    for step, row in enumerate(tl, 1):
        print(f"  T{step:<2} " + " ".join(f"{c:>3}" for c in row))
    print()

random.seed(0)
lengths = [random.choice([5, 10, 20, 400]) for _ in range(200)]   # 'what is 2+2' vs essays
print("200 requests, mixed short answers and long essays, 16 slots:")
for name, fn in [("Static", static), ("Continuous", continuous)]:
    t, util, _, done = fn(lengths, 16)
    print(f"  {name:<10} {t:5} steps  utilization {util:4.0%}  mean finish step {sum(done.values())/len(done):7.1f}")

print("\nChunked prefill: a 2,000-token prompt arrives while 8 requests are decoding")
# Step time model: 5 ms fixed + 0.02 ms per token processed in that step.
def run(chunk):
    left, itls, steps = 2000, [], 0
    while left > 0:
        work = min(left, chunk) if chunk else left
        left -= work; steps += 1
        itls.append(5 + 0.02 * (8 + work))    # 8 decode tokens ride along in each step
    return max(itls), sum(itls), steps
for label, chunk in [("no chunking", None), ("chunk 512", 512), ("chunk 256", 256)]:
    worst, ttft, steps = run(chunk)
    print(f"  {label:<12} prefill steps {steps}  worst decode ITL {worst:5.1f} ms  new request TTFT {ttft:5.1f} ms")
print("  Chunking caps the stall that running users feel, at a small TTFT cost for the newcomer.")
