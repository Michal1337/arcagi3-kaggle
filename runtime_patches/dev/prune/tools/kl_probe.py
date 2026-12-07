"""kl_probe.py URL OUT.jsonl [--requests DIR] [--max 60] [--keep-turns 6] [--top 20]: teacher-forced distributions
for a KL comparison of two servers. The recorded requests of kv_probe (each with the model's reply), cut to the system
prompt plus the last user turns (a few thousand tokens, so per-position top-k log-probabilities stay small), are sent
with the reply appended, prompt_logprobs=TOP and return_token_ids; for every position of the reply it stores the
reference token, its log-probability and the top-TOP ids / log-probabilities. kl_compare.py compares two outputs."""
import os
import argparse
import importlib.util
import json
import time
from pathlib import Path

import requests

spec = importlib.util.spec_from_file_location("kv_probe", str(Path(os.environ.get("PRUNE_REPO", str(Path.home() / "arc3/wt_perf"))) / "scripts/kv_probe.py"))
kv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kv)

p = argparse.ArgumentParser()
p.add_argument("url")
p.add_argument("out")
p.add_argument("--requests", default=str(Path.home() / "arc3/fi071/probe_req"))
p.add_argument("--max", type=int, default=60)
p.add_argument("--keep-turns", type=int, default=6)
p.add_argument("--top", type=int, default=20)
a = p.parse_args()


def truncated(rec):
    msgs = rec["body"]["messages"]
    head = [m for m in msgs[:1] if m.get("role") == "system"]
    rest = msgs[len(head):]
    start = max(0, len(rest) - a.keep_turns)
    while start < len(rest) and rest[start].get("role") != "user":  # start at a user turn (no orphan tool results)
        start += 1
    if start >= len(rest):
        # no user turn in the tail (the harness's tool-call chains: the server would answer 400 "No user query found"):
        # the first user turn (the game's intro), then the tail from its first model turn (tool results stay after
        # their calls)
        first = next((i for i, m in enumerate(rest) if m.get("role") == "user"), None)
        start = max(0, len(rest) - a.keep_turns)
        while start < len(rest) and rest[start].get("role") != "assistant":
            start += 1
        lead = [rest[first]] if first is not None and first < start else []
        rec = dict(rec)
        rec["body"] = dict(rec["body"], messages=head + lead + rest[start:])
        return rec
    rec = dict(rec)
    rec["body"] = dict(rec["body"], messages=head + rest[start:])
    return rec


with open(a.out, "w") as fo:
    for name, rec in kv.records(Path(a.requests), a.max):
        body = kv.teacher_request(truncated(rec))
        body.update(prompt_logprobs=a.top, return_token_ids=True)
        t0 = time.time()
        try:
            r = requests.post(f"{a.url}/v1/chat/completions", json=body, timeout=3600)
            r.raise_for_status()
            js = r.json()
        except (requests.RequestException, ValueError) as e:
            print(f"{name}: error {e}", flush=True)
            continue
        entries, ids = js.get("prompt_logprobs"), js.get("prompt_token_ids")
        if not entries or not ids or len(entries) != len(ids):
            print(f"{name}: no prompt_logprobs / prompt_token_ids ({type(entries).__name__}, {type(ids).__name__})",
                  flush=True)
            continue
        toks = ["" if not e else (e.get(str(t)) or {}).get("decoded_token") or "" for e, t in zip(entries, ids)]
        spans = kv.assistant_spans(toks)
        if not spans:
            print(f"{name}: no assistant turn", flush=True)
            continue
        s0, s1 = spans[-1]
        pos = []
        for i in range(s0, s1):
            e = entries[i]
            if not e:
                continue
            own = e.get(str(ids[i]))
            top = sorted(((int(k), v["logprob"], v.get("rank") or 0) for k, v in e.items()), key=lambda x: -x[1])[: a.top]
            pos.append([ids[i], own["logprob"] if own else None, [t[0] for t in top], [round(t[1], 5) for t in top]])
        fo.write(json.dumps({"file": name, "prompt_tokens": len(ids), "positions": pos,
                             "seconds": round(time.time() - t0, 1)}) + "\n")
        fo.flush()
print(f"done: {a.out}")
