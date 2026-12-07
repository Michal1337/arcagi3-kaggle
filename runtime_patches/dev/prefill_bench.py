"""prefill_bench.py URL [N] [CONC]: prefill throughput on real harness prompts - N recorded requests (12k-60k tokens),
each made cache-unique (a random tag at the start of the system prompt), max_tokens 1, CONC at a time; prints prompt
tokens / wall second."""
import concurrent.futures as cf
import glob
import json
import random
import sys
import time

import requests

url, N, CONC = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 24, int(sys.argv[3]) if len(sys.argv) > 3 else 4
recs = []
for f in sorted(glob.glob("/home/user/arc3/replay/requests/*.json")):
    r = json.load(open(f))
    pt = (r.get("usage") or {}).get("prompt_tokens") or 0
    if 12000 <= pt <= 60000:
        recs.append((pt, r["body"]))
random.seed(0)
recs = random.sample(recs, min(N, len(recs)))


def one(item):
    pt, body = item
    body = json.loads(json.dumps(body))
    tag = f"[run {random.random():.12f}] "
    m0 = body["messages"][0]
    if isinstance(m0.get("content"), str):
        m0["content"] = tag + m0["content"]
    else:
        m0["content"] = [{"type": "text", "text": tag}] + list(m0["content"])
    for k in ("stream", "stream_options"):
        body.pop(k, None)
    body.update(max_tokens=1, temperature=0.0)
    r = requests.post(f"{url}/v1/chat/completions", json=body, timeout=3600)
    r.raise_for_status()
    return r.json()["usage"]["prompt_tokens"]


t0 = time.time()
with cf.ThreadPoolExecutor(CONC) as ex:
    toks = list(ex.map(one, recs))
dt = time.time() - t0
print(json.dumps({"requests": len(toks), "prompt_tokens": sum(toks), "seconds": round(dt, 1),
                  "prefill_tps": round(sum(toks) / dt, 1)}))
