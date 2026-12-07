"""token_classes.py: router mass per token class (tool calls, reasoning, images, tool results, other) - which experts a
kind of token relies on, e.g. the tool-call syntax that broke at s4 (act({}) loops).

    python3 token_classes.py --url http://127.0.0.1:PORT --dump DIR --model-dir MODEL [--mask PREV.json]
                             [--games g1,g2,...] [--per-game 4] --out OUT.pt REQDIR [REQDIR ...]

The server: dev-router-stats with ARC3_ROUTER_TOPK_DUMP=DIR and MAX_NUM_SEQS 1 (a CUDA graph replay skips the dump:
its graphs then cover batches of <= 8 tokens only, every larger prefill chunk runs eagerly; a request whose rows do not
line up - a last chunk of <= 8 tokens - is skipped), one request at a time; with prefix caching on, a request's dumped
rows are its uncached positions in order (usage.prompt_tokens_details.cached_tokens come from the cache).
REQDIR: record_proxy.py output
(eval.sh RECORD_EVERY). Per game (the session tag body.vllm_xargs.arc_session = "<game>-<run>"), --per-game requests
spread evenly over its recordings are replayed as prompts only (max_tokens 1, return_token_ids); each position is
classed by its token ids and its top-k picks are added to that class's mass / count per layer and expert (original
ids: --mask is the server's pruning, its kept experts numbered 0..E-1 ascending).
OUT.pt: {"classes", "mass" [C, 48, 512] float64, "count" [C, 48, 512], "tokens" [C], "requests", "games", "mask"}."""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rstats as R  # noqa: E402

CLASSES = ["tool_call", "think", "image", "tool_response", "other"]
_LAYER = re.compile(r"(?<!mtp\.)layers\.(\d+)\.mlp\.experts")

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--url", required=True)
p.add_argument("--dump", required=True)
p.add_argument("--model-dir", required=True)
p.add_argument("--mask")
p.add_argument("--games")
p.add_argument("--per-game", type=int, default=4)
p.add_argument("--out", required=True)
p.add_argument("reqdirs", nargs="+")
a = p.parse_args()

from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.model_dir)
special = {t: tok.convert_tokens_to_ids(t) for t in ["<tool_call>", "</tool_call>", "<think>", "</think>",
                                                     "<tool_response>", "</tool_response>", "<|image_pad|>",
                                                     "<|vision_start|>", "<|vision_end|>"]}
special = {t: i for t, i in special.items() if isinstance(i, int) and i != tok.unk_token_id}
print("special token ids:", special, flush=True)
image_ids = {special[t] for t in ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>") if t in special}


def classes_of(ids):
    """Per position: index into CLASSES (the opening / closing tags belong to their span)."""
    out, call, think, resp = [], False, False, False
    for t in ids:
        if t == special.get("<tool_call>"):
            call = True
        if t == special.get("<think>"):
            think = True
        if t == special.get("<tool_response>"):
            resp = True
        if t in image_ids:
            c = 2
        elif call:
            c = 0
        elif think:
            c = 1
        elif resp:
            c = 3
        else:
            c = 4
        out.append(c)
        if t == special.get("</tool_call>"):
            call = False
        if t == special.get("</think>"):
            think = False
        if t == special.get("</tool_response>"):
            resp = False
    return torch.tensor(out, dtype=torch.long)


games = {}
for d in a.reqdirs:
    for f in sorted(os.listdir(d)):
        if not f.endswith(".json"):
            continue
        r = json.load(open(os.path.join(d, f)))
        if r.get("status") != 200:
            continue
        sess = (r["body"].get("vllm_xargs") or {}).get("arc_session", "")
        g = sess.rsplit("-", 1)[0] if sess else "?"
        games.setdefault(g, []).append(os.path.join(d, f))
want = set(a.games.split(",")) if a.games else None
plan = []
for g in sorted(games):
    if want is not None and g not in want:
        continue
    fs = games[g]
    k = min(a.per_game, len(fs))
    plan += [(g, fs[round((i + 1) * len(fs) / (k + 1)) - 1]) for i in range(k)]  # evenly spread, not the first
print(f"{len(plan)} requests from {len({g for g, _ in plan})} games", flush=True)

mask = R.load_mask(a.mask) if a.mask else {}
kept = {i: torch.tensor(R.kept_ids(mask, i), dtype=torch.long) for i in range(48)}
mass = torch.zeros(len(CLASSES), 48, R.N_EXPERTS, dtype=torch.float64)
count = torch.zeros(len(CLASSES), 48, R.N_EXPERTS, dtype=torch.float64)
tokens = torch.zeros(len(CLASSES), dtype=torch.float64)


def wait_file(path, timeout=300):
    t = time.time()
    while not os.path.exists(path):
        if time.time() - t > timeout:
            raise TimeoutError(path)
        time.sleep(0.2)
    time.sleep(0.2)
    return torch.load(path)


def flush(tag):
    open(os.path.join(a.dump, f"flush_{tag}"), "w").close()
    out = wait_file(os.path.join(a.dump, f"topk_{tag}.pt"))
    os.remove(os.path.join(a.dump, f"topk_{tag}.pt"))
    return out


os.makedirs(a.dump, exist_ok=True)
flush("startup")  # (the startup runs' rows)
done, used_games = 0, set()
for n, (g, f) in enumerate(plan):
    body = json.load(open(f))["body"]
    body.pop("vllm_xargs", None)
    body.update(max_tokens=1, stream=False, return_token_ids=True)
    req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        resp = json.load(urllib.request.urlopen(req, timeout=900))
    except Exception as e:  # noqa: BLE001
        print(f"{g} {os.path.basename(f)}: request failed ({e})", flush=True)
        flush(f"r{n}")
        continue
    ids = resp.get("prompt_token_ids")
    rows = flush(f"r{n}")
    if not ids:
        print(f"{g} {os.path.basename(f)}: no prompt_token_ids in the response - skipped", flush=True)
        continue
    cached = ((resp.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    cls = classes_of(ids)[cached:]  # (the rows: the positions computed, after the cached prefix)
    ok = 0
    for name, (tid, tw) in rows.items():
        m = _LAYER.search(name)
        if m is None:
            continue
        i = int(m.group(1))
        if tid.shape[0] != cls.shape[0]:
            continue
        orig = kept[i][tid.long().clamp(min=0)]
        valid = (tid >= 0).double()
        w = tw.double() * valid
        for c in range(len(CLASSES)):
            sel = cls == c
            if not bool(sel.any()):
                continue
            mass[c, i].index_add_(0, orig[sel].reshape(-1), w[sel].reshape(-1))
            count[c, i].index_add_(0, orig[sel].reshape(-1), valid[sel].reshape(-1))
        ok += 1
    if ok != 48:
        print(f"{g} {os.path.basename(f)}: {len(ids)} prompt tokens ({cached} cached), rows "
              f"{[v[0].shape[0] for v in rows.values()][:3]} - {ok} of 48 layers aligned", flush=True)
    if ok:
        done += 1
        used_games.add(g)
        tokens += torch.bincount(cls, minlength=len(CLASSES)).double()
    print(f"[{n + 1}/{len(plan)}] {g}: {len(ids)} tokens ({cached} cached), {ok} layers, {time.time() - t0:.1f}s; "
          "tokens per class so far "
          + ", ".join(f"{c} {int(x)}" for c, x in zip(CLASSES, tokens)), flush=True)

torch.save({"classes": CLASSES, "mass": mass, "count": count, "tokens": tokens, "requests": done,
            "games": sorted(used_games), "mask": a.mask}, a.out)
print(f"wrote {a.out}: {done} requests, {len(used_games)} games", flush=True)
