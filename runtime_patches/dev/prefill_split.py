"""prefill_split.py RUN...: per 5-min window of a harness run (~/arc3/wt_main/runs/RUN/*.jsonl), LLM calls, generated
tokens and the prefill (uncached prompt tokens) split into: normal turns, the first turn after a context trim, and big
misses (cached < half of the game's previous prompt, not after a trim: an evicted prefix)."""
import collections
import glob
import json
import sys

for run in sys.argv[1:]:
    ev = []
    for f in glob.glob(f"/home/user/arc3/wt_main/runs/{run}/*.jsonl"):
        g = f.split("/")[-1][:-6]
        for line in open(f):
            try:
                d = json.loads(line)
            except Exception:
                continue
            d["_g"] = g
            ev.append(d)
    t0 = min(d["t"] for d in ev)
    B = collections.defaultdict(collections.Counter)
    last = {}
    for d in sorted(ev, key=lambda d: d["t"]):
        k = int((d["t"] - t0) // 300)
        if d["type"] == "trim":
            B[k]["trims"] += 1
            last[d["_g"]] = "trim"
            continue
        if d["type"] != "llm" or "usage" not in d:
            continue
        u = d["usage"]
        P = u["prompt_tokens"]
        c = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        unc = P - c
        prev = last.get(d["_g"])
        b = B[k]
        b["calls"] += 1
        b["gen"] += u.get("completion_tokens", 0)
        b["ctx"] += P
        if prev == "trim":
            b["trim_pf"] += unc
        elif isinstance(prev, tuple) and c < 0.5 * prev[0]:
            b["miss_pf"] += unc
            b["misses"] += 1
        else:
            b["norm_pf"] += unc
        last[d["_g"]] = (P, u.get("completion_tokens", 0))
    print(f"{run}  5-min: calls gen | mean ctx | prefill: normal / after-trim (trims) / big-miss (misses)")
    for k in sorted(B):
        if k > 3:
            continue
        b = B[k]
        print(f"  {k * 5:2d}-{k * 5 + 5:2d}  {b['calls']:4d} {b['gen']:7d} | {b['ctx'] // max(b['calls'], 1):6d} | "
              f"{b['norm_pf']:7d} / {b['trim_pf']:7d} ({b['trims']}) / {b['miss_pf']:7d} ({b['misses']})")
