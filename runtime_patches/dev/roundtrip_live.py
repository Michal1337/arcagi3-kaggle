"""roundtrip_live.py PORT [GAMES]: where does the next turn's rendering of a generated reply stop matching the tokens the
server generated? Turn 1 (recorded first turns) with return_token_ids; turn 2's prompt via /tokenize (the reply as the
harness sends it back + a tool result); first differing position relative to the reply start and end, and the last
128-token boundary of the reply (where decode-ckpt registers) - does it precede the first difference?"""
import concurrent.futures as cf
import glob
import json
import sys
import urllib.request

PORT = int(sys.argv[1])
GAMES = int(sys.argv[2]) if len(sys.argv) > 2 else 12
BASE = f"http://127.0.0.1:{PORT}"


def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


firsts = []
for f in sorted(glob.glob("/home/user/arc3/replay/requests/*.json")):
    d = json.load(open(f))
    if d.get("body") and len(d["body"]["messages"]) == 2:
        firsts.append(d["body"])
firsts = firsts[:GAMES]


def one(body):
    b = dict(body, max_tokens=4096, stream=False, return_token_ids=True)
    r = post("/v1/chat/completions", b)
    ch = r["choices"][0]
    m = ch["message"]
    gen = ch.get("token_ids") or []
    prompt = r.get("prompt_token_ids") or []
    msg = {"role": "assistant", "content": m.get("content") or "",
           "reasoning_content": m.get("reasoning_content") or m.get("reasoning") or ""}
    if m.get("tool_calls"):
        msg["tool_calls"] = [{"id": t["id"], "type": "function", "function": t["function"]} for t in m["tool_calls"]]
    follow = ([{"role": "tool", "tool_call_id": t["id"], "content": "ok"} for t in msg.get("tool_calls", [])]
              or [{"role": "user", "content": "Continue."}])
    tb = dict(b, messages=b["messages"] + [msg] + follow, max_tokens=1, return_token_ids=True, cache_salt="rt")
    # (the chat path itself: /tokenize drops reasoning_content)
    t2 = post("/v1/chat/completions", tb)["prompt_token_ids"]
    full = prompt + gen
    n = min(len(full), len(t2))
    first = next((i for i in range(n) if full[i] != t2[i]), n)
    return len(prompt), len(gen), first, ch.get("finish_reason"), full, t2


with cf.ThreadPoolExecutor(len(firsts)) as ex:
    res = list(ex.map(one, firsts))
ok = 0
for P, G, first, fin, full, t2 in res:
    end = P + G - 1
    boundary = end // 128 * 128
    hit = boundary <= first and boundary > P
    ok += hit
    print(f"prompt {P} gen {G} fin {fin}: first diff at {first} (reply +{first - P}, {P + G - first} before its end); "
          f"last boundary {boundary} {'OK' if hit else 'MISS'}; gen tail {full[first:first + 6]} vs render {t2[first:first + 6]}")
print(f"{ok}/{len(res)} replies whose last 128-boundary precedes the first rendering difference")
