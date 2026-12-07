"""evict_detail.py RUN...: the turns of a harness run that resumed far back (cached < the previous prompt's tail - 128):
when (minutes into the run), the game's previous prompt / reply, whether the reply end was registrable (margin), where
it resumed, how long the game had waited since its previous call returned (tool time + harness gate), and whether a
"wait" (gate) event came between the two calls."""
import glob
import json
import sys

UNIT, MARGIN = 128, 8
for run in sys.argv[1:]:
    rows = []
    t0 = None
    for f in glob.glob(f"/home/user/arc3/wt_main/runs/{run}/*.jsonl"):
        evs = [json.loads(l) for l in open(f) if l.strip()]
        t0 = min(t0 or 1e20, min(e["t"] for e in evs))
        prev = None
        waited = False
        for d in evs:
            if d.get("type") == "trim":
                prev = None
                continue
            if d.get("type") == "wait":
                waited = True
            if d.get("type") != "llm" or "usage" not in d:
                continue
            u = d["usage"]
            P, G = u["prompt_tokens"], u.get("completion_tokens", 0)
            c = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            if prev is not None:
                pP, pG, pt = prev
                end = pP + pG - 1
                T = pP // UNIT * UNIT - UNIT
                if c < T:
                    reg = (end + MARGIN) // UNIT == end // UNIT and end // UNIT * UNIT > pP
                    gap = d["t"] - d.get("seconds", 0) - pt
                    rows.append((d["t"], f.split("/")[-1][:-6], pP, pG, reg, c, P, gap, waited))
            prev = (P, G, d["t"])
            waited = False
    print(f"{run}: {len(rows)} far-back resumes")
    print("   min  game   prev prompt  reply  reply-end registrable  resumed at  this prompt  waited s  gate wait")
    for t, g, pP, pG, reg, c, P, gap, w in sorted(rows):
        print(f"  {(t - t0) / 60:5.1f}  {g:5s}  {pP:11d}  {pG:5d}  {str(reg):21s}  {c:10d}  {P:11d}  {gap:8.1f}  {w}")
