"""probe_pin_delay.py PORT [GAMES] [DELAY_S] (probe_pin.py with DELAY_S seconds, default 3, after every request: a stale
state a deferred PP write has not filled yet shows without the delay, not with it): is a junction-pin resume exact? For recorded games' first turns (~/arc3/replay/requests),
the distribution of the FIRST generated token (greedy, top-20 logprobs; no continuation, so no greedy divergence) for:
  A  the prompt as is (the shared system prompt's state from the pin, when one exists; a first one creates it),
  D  the same again,
  B, C  with a cache_salt unique to the request (no cache at all: a full recompute).
Prints the mean total variation A-B (pin vs recompute), B-C (recompute vs recompute: the noise floor) and A-D (pin vs
pin), with the hit lengths. A wrong pinned state shows as A-B far above B-C."""
import glob
import json
import math
import statistics
import time
import sys
import urllib.request
import uuid

PORT = int(sys.argv[1])
GAMES = int(sys.argv[2]) if len(sys.argv) > 2 else 36
DELAY = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"


def post(body):
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def first_token(body, salt=None):
    b = dict(body, max_tokens=1, temperature=0.0, logprobs=True, top_logprobs=20, stream=False)
    if salt:
        b["cache_salt"] = salt
    r = post(b)
    time.sleep(DELAY)
    pos = r["choices"][0]["logprobs"]["content"][0]
    cached = (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return {t["token"]: math.exp(t["logprob"]) for t in pos["top_logprobs"]}, cached


def tv(p, q):
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


firsts = []
for f in sorted(glob.glob("/home/user/arc3/replay/requests/*.json")):
    d = json.load(open(f))
    if d.get("body") and len(d["body"]["messages"]) == 2:
        firsts.append(d["body"])
firsts = firsts[:GAMES]
ab, bc, ad, hits = [], [], [], []
for body in firsts:
    a, ha = first_token(body)
    d, _ = first_token(body)
    b, hb = first_token(body, uuid.uuid4().hex)
    c, _ = first_token(body, uuid.uuid4().hex)
    ab.append(tv(a, b))
    bc.append(tv(b, c))
    ad.append(tv(a, d))
    hits.append((ha, hb))
print(f"{len(firsts)} first turns, hit A (pin) {statistics.median(h[0] for h in hits)} / B (salted) "
      f"{max(h[1] for h in hits)} tokens")
print(f"mean TV of the first token: pin-vs-recompute {statistics.mean(ab):.4f}  recompute-vs-recompute "
      f"{statistics.mean(bc):.4f}  pin-vs-pin {statistics.mean(ad):.4f}   (max A-B {max(ab):.3f}, max B-C {max(bc):.3f})")
