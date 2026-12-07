"""decode_probe.py: a fast screen for decode-time routing rules (route-core singleton variants) - recorded eval requests
replayed at temperature 0 with many in flight (the rules act on decode batches; prefill routing is unchanged), and per
rule: tool-call validity, agreement with a baseline's greedy output against a baseline-vs-baseline noise floor, and
throughput. Minutes per rule instead of a 2.5 h eval pair.

    python3 decode_probe.py run --url URL --out OUT.jsonl [--concurrency 25] [--per-game 4] [--max-completion 4000]
                                [--waves] REQDIR [REQDIR ...]
    python3 decode_probe.py compare BASE.jsonl RUN.jsonl [RUN.jsonl ...]

run: per game (the session tag body.vllm_xargs.arc_session = "<game>-<run>"), --per-game recorded requests whose reply
called a tool and generated <= --max-completion tokens, spread evenly over the game's recordings; each sent as recorded
but greedy (temperature 0), max_tokens = recorded completion + 512, return_token_ids, the session tag dropped; all in
the same order, --concurrency at once. One JSON line per request: id, game, finish, completion tokens, token ids, the
tool calls' status ("ok", "missing_args" - a required parameter absent, e.g. act({}) -, "bad_json", "unknown_tool",
"no_call", "truncated"); the last line: {"summary": wall seconds, tokens, tok/s}.
compare: per run the tool-call statuses, and vs BASE the share of identical replies and the first-divergence position
(tokens) - run it for a second baseline too: that is the noise floor (batch composition changes the numerics)."""
import argparse
import concurrent.futures as cf
import json
import os
import statistics
import sys
import time
import urllib.request


def select(reqdirs, per_game, max_completion):
    games = {}
    for d in reqdirs:
        for f in sorted(os.listdir(d)):
            if not f.endswith(".json"):
                continue
            r = json.load(open(os.path.join(d, f)))
            if r.get("status") != 200 or not (r.get("message") or {}).get("tool_calls"):
                continue
            if ((r.get("usage") or {}).get("completion_tokens") or 0) > max_completion:
                continue
            sess = (r["body"].get("vllm_xargs") or {}).get("arc_session", "")
            g = sess.rsplit("-", 1)[0] if sess else "?"
            games.setdefault(g, []).append(os.path.join(d, f))
    plan = []
    for g in sorted(games):
        fs = games[g]
        k = min(per_game, len(fs))
        plan += [(g, fs[round((i + 1) * len(fs) / (k + 1)) - 1]) for i in range(k)]
    return plan


def status_of(body, msg, finish):
    calls = msg.get("tool_calls") or []
    if not calls:
        return ["truncated" if finish == "length" else "no_call"]
    schema = {t["function"]["name"]: t["function"].get("parameters") or {} for t in body.get("tools") or []}
    out = []
    for c in calls:
        fn = c.get("function") or {}
        name = fn.get("name")
        if name not in schema:
            out.append("unknown_tool")
            continue
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except Exception:  # noqa: BLE001
            out.append("bad_json")
            continue
        req = schema[name].get("required") or []
        out.append("missing_args" if not isinstance(args, dict) or any(k not in args for k in req) else "ok")
    return out


def one(url, path, game, warm=False):
    rec = json.load(open(path))
    body = rec["body"]
    body.pop("vllm_xargs", None)
    body.update(temperature=0.0, top_p=1.0, top_k=-1, min_p=0.0, stream=False, return_token_ids=True,
                max_tokens=1 if warm else int((rec.get("usage") or {}).get("completion_tokens") or 2048) + 512)
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        resp = json.load(urllib.request.urlopen(req, timeout=3600))
    except Exception as e:  # noqa: BLE001
        return {"id": os.path.basename(path), "game": game, "error": str(e)[:200]}
    ch = resp["choices"][0]
    msg = ch.get("message") or {}
    return {"id": f"{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}", "game": game,
            "finish": ch.get("finish_reason"), "completion": (resp.get("usage") or {}).get("completion_tokens"),
            "token_ids": ch.get("token_ids"), "tools": status_of(body, msg, ch.get("finish_reason")),
            "seconds": round(time.time() - t0, 1)}


def run(a):
    plan = select(a.reqdirs, a.per_game, a.max_completion)
    print(f"{len(plan)} requests from {len({g for g, _ in plan})} games, {a.concurrency} at once", flush=True)
    t0 = time.time()
    res = []
    gen_wall = 0.0
    with cf.ThreadPoolExecutor(a.concurrency) as ex, open(a.out, "w") as out:
        waves = [plan[i:i + a.concurrency] for i in range(0, len(plan), a.concurrency)] if a.waves else [plan]
        for wave in waves:
            if a.waves:  # prefill the wave's prompts first (cached), then all of them decode together
                list(ex.map(lambda gp: one(a.url, gp[1], gp[0], warm=True), wave))
            tw = time.time()
            for r in ex.map(lambda gp: one(a.url, gp[1], gp[0]), wave):
                res.append(r)
                out.write(json.dumps(r) + "\n")
                out.flush()
            gen_wall += time.time() - tw
        wall = time.time() - t0
        toks = sum(r.get("completion") or 0 for r in res)
        out.write(json.dumps({"summary": {"wall": round(wall, 1), "tokens": toks, "tok_s": round(toks / gen_wall, 1),
                                          "waves": a.waves, "requests": len(res),
                                          "errors": sum("error" in r for r in res)}}) + "\n")
    print(f"done: {len(res)} requests, {toks} tokens in {wall:.0f}s ({gen_wall:.0f}s generating) = "
          f"{toks / gen_wall:.0f} tok/s", flush=True)


def load(path):
    rows, summ = {}, {}
    for line in open(path):
        j = json.loads(line)
        if "summary" in j:
            summ = j["summary"]
        else:
            rows[j["id"]] = j
    return rows, summ


def compare(a):
    base, _ = load(a.base)
    names = ["ok", "missing_args", "bad_json", "unknown_tool", "no_call", "truncated"]
    print(f"{'run':28s} {'req':>4s} {'tok/s':>6s}  " + " ".join(f"{n:>12s}" for n in names)
          + "  identical  first divergence (tokens): median / p25 / p75")
    for p in [a.base] + a.runs:
        rows, summ = load(p)
        cnt = {n: 0 for n in names}
        for r in rows.values():
            for s in r.get("tools") or []:
                cnt[s] = cnt.get(s, 0) + 1
        div, same = [], 0
        for k, r in rows.items():
            b = base.get(k)
            x, y = (r.get("token_ids") or []), ((b or {}).get("token_ids") or [])
            if not x or not y:
                continue
            n = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            if n == len(x) == len(y):
                same += 1
            else:
                div.append(n)
        q = sorted(div)
        qs = (f"{statistics.median(q):.0f} / {q[len(q) // 4]} / {q[3 * len(q) // 4]}" if q else "-")
        print(f"{os.path.basename(p):28s} {len(rows):4d} {summ.get('tok_s', 0):6.0f}  "
              + " ".join(f"{cnt.get(n, 0):12d}" for n in names) + f"  {same:9d}  {qs}")


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(dest="cmd", required=True)
r = sub.add_parser("run")
r.add_argument("--url", required=True)
r.add_argument("--out", required=True)
r.add_argument("--concurrency", type=int, default=25)
r.add_argument("--per-game", type=int, default=4)
r.add_argument("--max-completion", type=int, default=4000)
r.add_argument("--waves", action="store_true",
               help="--concurrency requests at a time: their prompts prefilled first (max_tokens 1, then cached), then "
               "all of them generate together - pure decode batches, the rules' regime (without: prefill-heavy "
               "mixed batches, where route-core's decode rules mostly do not act)")
r.add_argument("reqdirs", nargs="+")
c = sub.add_parser("compare")
c.add_argument("base")
c.add_argument("runs", nargs="+")
a = p.parse_args()
run(a) if a.cmd == "run" else compare(a)
