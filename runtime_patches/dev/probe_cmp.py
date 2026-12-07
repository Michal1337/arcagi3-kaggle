"""probe_cmp.py A.jsonl B.jsonl: kv_probe outputs compared token by token on the replies, robust to -inf (an LM-head
subset gives dropped ids -inf): tokens impossible under B, and the mean B - A log-probability over the others (with
a subset head = the renormalized mass of the dropped ids, ~ -log(1 - m))."""
import json
import math
import sys

load = lambda p: {r["file"]: r for r in map(json.loads, open(p).read().splitlines()) if r}
A, B = load(sys.argv[1]), load(sys.argv[2])
diffs, neginf, n, big = [], 0, 0, 0
for f in sorted(set(A) & set(B)):
    a, b = A[f]["reply_lps"], B[f]["reply_lps"]
    if len(a) != len(b):
        continue
    for x, y in zip(a, b):
        n += 1
        if y is None or (isinstance(y, float) and math.isinf(y)) or y < -1e3:
            neginf += 1
            continue
        diffs.append(y - x)
        big += abs(y - x) > 1.0
m = sum(diffs) / len(diffs)
sd = (sum((d - m) ** 2 for d in diffs) / len(diffs)) ** 0.5
print(f"{n} reply tokens: impossible under B {neginf} ({100 * neginf / n:.4f}%), mean B - A over the rest "
      f"{m:+.5f} nats (sd {sd:.4f}, se ~{sd / len(diffs) ** 0.5:.5f}), moved > 1 nat {big} ({100 * big / len(diffs):.3f}%)")
