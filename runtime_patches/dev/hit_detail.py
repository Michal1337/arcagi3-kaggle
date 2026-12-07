"""hit_detail.py RUN VLLM_LOG: for each turn of a harness run (~/arc3/wt_main/runs/RUN/*.jsonl) that resumed far back
(cached < the previous prompt's tail - 128), the dev-hit-log lines (ARC3HIT max=.. hit=.. per-group trace) of the
server log whose lookup length matches the turn's prompt: whether the attention groups or the mamba groups cut the
hit. Also counts, over all follow-up turns, how far the reply-end resume fell short and why (attention vs state)."""
import glob
import json
import re
import sys

UNIT = 128
run, log = sys.argv[1], sys.argv[2]
hits: dict[int, list[str]] = {}
for line in open(log, errors="replace"):
    m = re.search(r"ARC3HIT max=(\d+) hit=(\d+) (.*)", line)
    if m:
        hits.setdefault(int(m.group(1)), []).append(f"hit={m.group(2)} {m.group(3).strip()}")
rows = []
for f in glob.glob(f"/home/user/arc3/wt_main/runs/{run}/*.jsonl"):
    prev = None
    for line in open(f):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("type") == "trim":
            prev = None
            continue
        if d.get("type") != "llm" or "usage" not in d:
            continue
        u = d["usage"]
        P, G = u["prompt_tokens"], u.get("completion_tokens", 0)
        c = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        if prev is not None:
            pP, pG = prev
            if c < pP // UNIT * UNIT - UNIT:
                rows.append((f.split("/")[-1][:12], pP, pG, P, c))
        prev = (P, G)
print(f"{run}: {len(rows)} far-back resumes")
for game, pP, pG, P, c in rows:
    print(f"  {game} prev prompt {pP} reply {pG} -> prompt {P} cached {c}")
    for k in (P - 1, P, P - 2):
        for h in hits.get(k, [])[:3]:
            print(f"      max={k} {h}")
