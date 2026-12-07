"""head_curve.py OUTDIR: the LM-head subset's impossible tokens (generated ids outside the kept rows) on held-out games,
current subset (orig 32k draft list + added + lowest ids to 96k) vs orig 32k + every id our model generated on the
training games (+ added + lowest ids). Token counts per game are cached in OUTDIR/counts.pkl (vocab_curve's corpus:
all local transcripts, tool calls rendered as qwen3_coder XML). Writes OUTDIR/head_union.json (all games)."""
import ast
import collections
import glob
import hashlib
import json
import os
import pickle
import sys

OUT = sys.argv[1]
ADDED_FROM = 248044
cache = f"{OUT}/counts.pkl"
if os.path.exists(cache):
    counts = pickle.load(open(cache, "rb"))
else:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("/home/user/arc3/models/hf-mixed-mtp-nvfp4")

    def render_calls(tc):
        if not tc:
            return ""
        try:
            calls = ast.literal_eval(tc) if isinstance(tc, str) else tc
        except Exception:
            return str(tc)
        out = []
        for c in calls:
            try:
                args = json.loads(c.get("args") or "{}")
            except Exception:
                args = {"code": c.get("args", "")}
            params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
            out.append(f"<tool_call>\n<function={c.get('name', '')}>\n{params}</function>\n</tool_call>")
        return "\n".join(out)

    texts = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.expanduser("~/arcagi3/runs/*/*.jsonl")) + glob.glob(os.path.expanduser("~/arc3/wt_main/runs/*/*.jsonl"))):
        game = os.path.basename(f).split(".")[0].split("_")[0]
        for line in open(f):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("type") != "llm":
                continue
            r = d.get("reasoning") or ""
            t = (r + "\n</think>\n\n" if r else "") + (d.get("content") or "") + render_calls(d.get("tool_calls"))
            if t:
                texts[game].append(t)
    counts = {}
    for g, batch in texts.items():
        c = collections.Counter()
        for i in range(0, len(batch), 512):
            for ids in tok(batch[i : i + 512], add_special_tokens=False)["input_ids"]:
                c.update(ids)
        counts[g] = c
    pickle.dump(counts, open(cache, "wb"))
games = sorted(counts)
test = {g for g in games if int(hashlib.md5(g.encode()).hexdigest(), 16) % 3 == 0}
train_ids = set().union(*(counts[g].keys() for g in games if g not in test))
all_ids = set().union(*(counts[g].keys() for g in games))
c_test = sum((counts[g] for g in test), collections.Counter())
n_test = sum(c_test.values())
orig = json.load(open("/home/user/arc3/lord_rt_dl/draft_vocab_32k.json"))
orig_ids = {i for a, b in orig["token_ranges"] for i in range(a, b)}
VOCAB = 248320


def subset(base, size):
    keep = set(base) | set(range(ADDED_FROM, VOCAB))
    i = 0
    while len(keep) < size:
        if i not in keep:
            keep.add(i)
        i += 1
    return keep


print(f"held-out games {sorted(test)}: {n_test} tokens; ids seen on the training games {len(train_ids)}, all games {len(all_ids)}")
for size in (64000, 80000, 96000, 128000):
    for name, base in (("orig 32k", orig_ids), ("orig 32k + seen (train)", orig_ids | train_ids)):
        keep = subset(base, size)
        miss = sum(v for k, v in c_test.items() if k not in keep)
        print(f"  {size // 1000:3d}k {name:26s} impossible {miss:6d} = 1 in {n_test / max(1, miss):9.0f} tokens")
ids = sorted(orig_ids | all_ids)
rng, a = [], ids[0]
for p, q in zip(ids, ids[1:] + [None]):
    if q != p + 1:
        rng.append([a, p + 1])
        a = q
json.dump({"description": f"LM-head subset base: the orig 32k draft list + every id generated in the local transcripts ({len(ids)} ids); lm-head-subset adds the added tokens and the lowest ids", "token_ranges": rng}, open(f"{OUT}/head_union.json", "w"))
print(f"wrote {OUT}/head_union.json: {len(ids)} ids")
