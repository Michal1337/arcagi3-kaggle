"""Teacher-forced quality probe for serving changes that alter the model's outputs (the KV cache in
NVFP4, an FP8 LM head): the recorded conversations of a real run (scripts/record_proxy.py, which keeps
each request and the model's reply) are sent back to a server with prompt_logprobs, and the score is the
log-probability of the recorded tokens - the reply (the last assistant turn) and every assistant turn
in the context. The same requests against two servers give a paired per-token difference: how much
less likely the changed server finds what the reference model wrote, at real context lengths (a KV
error shows up as the context grows). Much more sensitive than game scores (run SD ~5 points).

    python scripts/kv_probe.py run --url http://127.0.0.1:PORT --requests DIR --out X.probe.jsonl [--max 60]
    python scripts/kv_probe.py compare A.probe.jsonl B.probe.jsonl   (B - A, per token)

Serve the probe without MTP and without prefix caching (prompt_logprobs needs every position's
logits; MTP does not change the target model's distribution).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
import sys
import time
from pathlib import Path

import requests

DROP = ("stream", "stream_options", "n", "logprobs", "top_logprobs", "max_completion_tokens")


def records(folder: Path, limit: int) -> list[tuple[str, dict]]:
    """Usable recorded requests (a reply that ended normally), spread evenly over the prompt lengths."""
    out = []
    for f in sorted(folder.glob("*.json")):
        try:
            rec = json.loads(f.read_text())
        except ValueError:
            continue
        msg = rec.get("message") or {}
        if rec.get("status") != 200 or rec.get("finish_reason") not in ("tool_calls", "stop"):
            continue
        if not (msg.get("content") or msg.get("tool_calls")):
            continue
        out.append((f.name, rec))
    out.sort(key=lambda x: (x[1].get("usage") or {}).get("prompt_tokens") or 0)
    if limit and len(out) > limit:
        step = len(out) / limit
        out = [out[int(i * step)] for i in range(limit)]
    return out


def teacher_request(rec: dict) -> dict:
    """The recorded request with the recorded reply appended as the last assistant turn, rendered
    without a generation prompt, asking only for the prompt's log-probabilities."""
    body = {k: v for k, v in rec["body"].items() if k not in DROP}
    msg = rec["message"]
    turn = {"role": "assistant", "content": msg.get("content") or ""}
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning:
        turn["reasoning_content"] = reasoning
    if msg.get("tool_calls"):
        turn["tool_calls"] = msg["tool_calls"]
    body["messages"] = [*body["messages"], turn]
    body.update(max_tokens=1, temperature=0.0, prompt_logprobs=0, add_generation_prompt=False)
    return body


def token_logprobs(entries: list) -> tuple[list[str], list[float]]:
    """(decoded tokens, their log-probabilities) from vLLM's prompt_logprobs: per position a dict of
    token id -> {logprob, rank, decoded_token}; the prompt's own token is the only entry, or (when it
    was not the top token) the entry whose rank is not 1."""
    toks, lps = [], []
    for e in entries:
        if not e:
            toks.append("")
            lps.append(0.0)
            continue
        vals = list(e.values())
        own = vals[0] if len(vals) == 1 else next((v for v in vals if v.get("rank") != 1), vals[0])
        toks.append(own.get("decoded_token") or "")
        lps.append(float(own["logprob"]))
    return toks, lps


def assistant_spans(toks: list[str]) -> list[tuple[int, int]]:
    """[start, end) of each assistant turn's content tokens (after "<|im_start|>assistant\\n", up to
    and including its "<|im_end|>")."""
    spans, i = [], 0
    while i < len(toks):
        if toks[i] == "<|im_start|>" and i + 1 < len(toks) and toks[i + 1].strip() == "assistant":
            j = i + 2
            while j < len(toks) and toks[j] in ("\n", "Ċ"):
                j += 1
            k = j
            while k < len(toks) and toks[k] != "<|im_end|>":
                k += 1
            spans.append((j, min(len(toks), k + 1)))
            i = k
        i += 1
    return spans


def run(a) -> None:
    recs = records(Path(a.requests), a.max)
    print(f"{len(recs)} recorded requests from {a.requests}", flush=True)
    done = set()
    out = Path(a.out)
    if out.exists():  # (resume)
        done = {json.loads(line)["file"] for line in out.read_text().splitlines() if line.strip()}
    with out.open("a") as fo:
        for name, rec in recs:
            if name in done:
                continue
            t0 = time.time()
            try:
                r = requests.post(f"{a.url}/v1/chat/completions", json=teacher_request(rec), timeout=3600)
                r.raise_for_status()
                entries = r.json().get("prompt_logprobs")
            except (requests.RequestException, ValueError) as e:
                print(f"{name}: error {e}", flush=True)
                continue
            if not entries:
                print(f"{name}: no prompt_logprobs in the reply", flush=True)
                continue
            toks, lps = token_logprobs(entries)
            spans = assistant_spans(toks)
            if not spans:
                print(f"{name}: no assistant turn found", flush=True)
                continue
            s0, s1 = spans[-1]
            reply = lps[s0:s1]
            asst = [x for a0, a1 in spans for x in lps[a0:a1]]
            row = {
                "file": name,
                "prompt_tokens": len(toks),
                "reply_tokens": len(reply),
                "reply_lp": sum(reply),
                "asst_tokens": len(asst),
                "asst_lp": sum(asst),
                "reply_lps": [round(x, 5) for x in reply],
                "seconds": round(time.time() - t0, 1),
            }
            fo.write(json.dumps(row) + "\n")
            fo.flush()
            print(
                f"{name}: {len(toks)} tokens, reply {len(reply)} mean lp {sum(reply) / max(1, len(reply)):.4f}, "
                f"assistant {len(asst)} mean lp {sum(asst) / max(1, len(asst)):.4f} ({row['seconds']} s)",
                flush=True,
            )


def load(p: str) -> dict:
    return {r["file"]: r for r in map(json.loads, Path(p).read_text().splitlines()) if r}


def boot(diffs: list[float], weights: list[float], n: int = 2000) -> tuple[float, float]:
    """Token-weighted mean of per-request mean differences and its bootstrap SE over requests."""
    rng = random.Random(0)
    def wmean(ix):
        w = sum(weights[i] for i in ix)
        return sum(diffs[i] * weights[i] for i in ix) / max(1e-9, w)
    full = wmean(range(len(diffs)))
    reps = [wmean([rng.randrange(len(diffs)) for _ in diffs]) for _ in range(n)]
    return full, st.pstdev(reps)


def compare(a) -> None:
    A, B = load(a.a), load(a.b)
    common = sorted(set(A) & set(B), key=lambda f: A[f]["prompt_tokens"])
    print(f"{len(common)} requests in both ({a.a} -> {a.b}); per token, B - A (negative = B finds the recorded text less likely)")
    for key, n_key, label in (("reply_lp", "reply_tokens", "reply"), ("asst_lp", "asst_tokens", "all assistant turns")):
        d = [(B[f][key] - A[f][key]) / max(1, A[f][n_key]) for f in common if A[f][n_key] == B[f][n_key]]
        w = [A[f][n_key] for f in common if A[f][n_key] == B[f][n_key]]
        m, se = boot(d, w)
        base = sum(A[f][key] for f in common) / max(1, sum(A[f][n_key] for f in common))
        print(f"  {label:20} mean lp A {base:.4f}  diff {m:+.5f} nats/token (se {se:.5f}), {sum(w)} tokens, "
              f"perplexity {math.exp(-m) - 1:+.2%}")
    # by context length (thirds of the requests)
    third = max(1, len(common) // 3)
    for i, part in enumerate((common[:third], common[third:2 * third], common[2 * third:])):
        if not part:
            continue
        d = [(B[f]["reply_lp"] - A[f]["reply_lp"]) / max(1, A[f]["reply_tokens"]) for f in part
             if A[f]["reply_tokens"] == B[f]["reply_tokens"]]
        w = [A[f]["reply_tokens"] for f in part if A[f]["reply_tokens"] == B[f]["reply_tokens"]]
        m, se = boot(d, w)
        lo, hi = A[part[0]]["prompt_tokens"], A[part[-1]]["prompt_tokens"]
        print(f"  reply, contexts {lo:>7}-{hi:<7} diff {m:+.5f} (se {se:.5f}), {len(d)} requests")
    # large per-token changes in the reply (a token whose probability moved by more than e or 1/e)
    big = tot = 0
    for f in common:
        x, y = A[f]["reply_lps"], B[f]["reply_lps"]
        if len(x) == len(y):
            big += sum(abs(p - q) > 1.0 for p, q in zip(x, y))
            tot += len(x)
    print(f"  reply tokens whose log-probability moved by > 1 nat: {big} of {tot} ({big / max(1, tot):.3%})")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--requests", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--max", type=int, default=60)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = p.parse_args()
    run(a) if a.cmd == "run" else compare(a)


if __name__ == "__main__":
    sys.exit(main())
