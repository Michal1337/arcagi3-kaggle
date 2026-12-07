"""probe_dist.py PORT: decode-ckpt hit vs where the reply ends past its last 128-token boundary. One recorded first turn;
for each distance d the reply is length-capped so its last fed token sits d tokens past the boundary B (B = the 2nd
boundary after the prompt), then turn 2 (reply + "Continue.") - same cache_salt per trial, isolated from the others.
Prints turn 2's cached tokens: B = the decode checkpoint hit, the prompt tail = a miss. Sequential, then 12 at once."""
import concurrent.futures as cf
import glob
import json
import sys
import urllib.request

PORT = int(sys.argv[1])
NOSALT = len(sys.argv) > 2 and sys.argv[2] == "nosalt"
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"


def post(body):
    body = {k: v for k, v in body.items() if not (k == "cache_salt" and v is None)}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


body = next(json.load(open(f))["body"] for f in sorted(glob.glob("/home/user/arc3/replay/requests/*.json"))
            if len(json.load(open(f))["body"]["messages"]) == 2)


def trial(args):
    d, tag = args
    salt = None if NOSALT else f"dist{tag}_{d}"
    probe = post(dict(body, max_tokens=1, return_token_ids=True))
    P = len(probe["prompt_token_ids"])
    B = (P // 128 + 2) * 128
    G = B + d - P + 1  # end = P + G - 1 = B + d
    r = post(dict(body, max_tokens=G, cache_salt=salt, return_token_ids=True))
    m = r["choices"][0]["message"]
    gen = len(r["choices"][0].get("token_ids") or [])
    msg = {"role": "assistant", "content": m.get("content") or "",
           "reasoning_content": m.get("reasoning_content") or m.get("reasoning") or ""}
    if m.get("tool_calls"):
        msg["tool_calls"] = [{"id": t["id"], "type": "function", "function": t["function"]} for t in m["tool_calls"]]
    follow = ([{"role": "tool", "tool_call_id": t["id"], "content": "ok"} for t in msg.get("tool_calls", [])]
              or [{"role": "user", "content": "Continue."}])
    r2 = post(dict(body, messages=body["messages"] + [msg] + follow, max_tokens=1, cache_salt=salt))
    cached = (r2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    end = P + gen - 1
    verdict = "HIT" if cached == end // 128 * 128 else ("prompt tail" if cached < P else "other")
    return f"d {d:3d}: P {P} gen {gen} ({r['choices'][0]['finish_reason']}) end {end} (+{end % 128} past {end // 128 * 128}) -> cached {cached} {verdict}"


ds = [1, 4, 8, 12, 16, 24, 32, 48, 64, 80, 100, 120]
print("sequential:")
for d in ds:
    print(" ", trial((d, "s")))
print("12 concurrent:")
with cf.ThreadPoolExecutor(len(ds)) as ex:
    for line in ex.map(trial, [(d, "c") for d in ds]):
        print(" ", line)
