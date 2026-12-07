"""window_stats.py LOG T0 T1: averages of vLLM's periodic stats lines (gen / prompt throughput, running, waiting, KV
usage, prefix hits) between epoch seconds T0 + 180 (warm-up) and T1, plus the time series in 5-minute buckets."""
import datetime as dt
import re
import sys

log, t0, t1 = sys.argv[1], float(sys.argv[2]) + 180, float(sys.argv[3])
pat = re.compile(
    r"(\d\d-\d\d \d\d:\d\d:\d\d).*Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) "
    r"tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%(?:, Prefix cache hit rate: "
    r"([\d.]+)%)?"
)
year = dt.datetime.now().year
rows = []
for line in open(log, errors="replace"):
    m = pat.search(line)
    if not m:
        continue
    ts = dt.datetime.strptime(f"{year}-{m.group(1)}", "%Y-%m-%d %H:%M:%S").timestamp()
    if t0 <= ts <= t1:
        rows.append((ts, *(float(x) if x is not None else float("nan") for x in m.groups()[1:])))
name = log.split("vllm_")[-1].removesuffix(".log")
if not rows:
    print(f"{name}: no stats lines in the window")
    sys.exit()
mean = lambda i: sum(r[i] for r in rows) / len(rows)
print(f"{name}: n={len(rows)} gen_tps {mean(2):.1f} prompt_tps {mean(1):.1f} running {mean(3):.2f} waiting {mean(4):.2f} "
      f"kv {mean(5):.1f}% (max {max(r[5] for r in rows):.1f}) prefix_hit {mean(6):.1f}%")
start = rows[0][0]
buckets = {}
for r in rows:
    buckets.setdefault(int((r[0] - start) // 300), []).append(r)
print("   5-min buckets (gen_tps / running / kv%): " + "  ".join(
    f"{sum(x[2] for x in b) / len(b):.0f}/{sum(x[3] for x in b) / len(b):.1f}/{sum(x[5] for x in b) / len(b):.0f}"
    for _, b in sorted(buckets.items())))
