"""vocab_curve.py OUTDIR: is the 32k MTP draft vocabulary the right size / composition for our traffic?
Corpus: the model's own generated text in all recorded game transcripts here (runs/*/*.jsonl: reasoning, content and
the tool calls re-rendered in the qwen3_coder XML the model actually emits). Tokens are ranked by frequency on the
training games; coverage (= share of generated tokens inside the vocabulary, the acceptance ceiling of a draft position)
is measured on held-out games (a game never seen in training, as on Kaggle). Writes candidate vocab files to OUTDIR."""
import ast
import collections
import glob
import hashlib
import json
import os
import sys

from transformers import AutoTokenizer

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained("/home/user/arc3/models/hf-mixed-mtp-nvfp4")
orig = json.load(open("/home/user/arc3/lord_rt_dl/draft_vocab_32k.json"))
orig_ids = sorted(i for a, b in orig["token_ranges"] for i in range(a, b))
base_vocab = tok.vocab_size  # ids >= this are added tokens
added_in_orig = [i for i in orig_ids if i >= base_vocab]
print(f"orig {len(orig_ids)} ids, {len(added_in_orig)} added tokens (>= {base_vocab})")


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


texts = collections.defaultdict(list)  # game -> list of texts
files = sorted(glob.glob(os.path.expanduser("~/arcagi3/runs/*/*.jsonl")) + glob.glob(os.path.expanduser("~/arc3/wt_main/runs/*/*.jsonl")))
trunc = n_rec = 0
for f in files:
    game = os.path.basename(f).split(".")[0].split("_")[0]
    for line in open(f):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("type") != "llm":
            continue
        n_rec += 1
        r = d.get("reasoning") or ""
        if d.get("reasoning_chars") and int(d["reasoning_chars"]) != len(r):
            trunc += 1
        t = (r + "\n</think>\n\n" if r else "") + (d.get("content") or "") + render_calls(d.get("tool_calls"))
        if t:
            texts[game].append(t)
print(f"{len(files)} transcripts, {n_rec} llm records ({trunc} with truncated reasoning), {len(texts)} games")

games = sorted(texts)
test_games = {g for g in games if int(hashlib.md5(g.encode()).hexdigest(), 16) % 3 == 0}
cnt_train, cnt_test = collections.Counter(), collections.Counter()
for g in games:
    c = cnt_test if g in test_games else cnt_train
    batch = texts[g]
    for i in range(0, len(batch), 512):
        for ids in tok(batch[i : i + 512], add_special_tokens=False)["input_ids"]:
            c.update(ids)
n_train, n_test = sum(cnt_train.values()), sum(cnt_test.values())
print(f"train {len(games) - len(test_games)} games {n_train} tokens ({len(cnt_train)} distinct); "
      f"test {len(test_games)} games {n_test} tokens ({len(cnt_test)} distinct)")


def cov(ids, c, n):
    s = set(ids)
    return sum(v for k, v in c.items() if k in s) / n


rank = [k for k, _ in sorted(cnt_train.items(), key=lambda kv: (-kv[1], kv[0]))]
cnt_all = cnt_train + cnt_test
rank_all = [k for k, _ in sorted(cnt_all.items(), key=lambda kv: (-kv[1], kv[0]))]


def topk(r, size, must=()):
    out = list(dict.fromkeys(list(must) + r))[:size]
    s = set(out)
    fill = iter(range(base_vocab))
    while len(out) < size:  # pad with the lowest unused ids (as the original file)
        i = next(fill)
        if i not in s:
            out.append(i)
            s.add(i)
    return sorted(out)


print(f"\n{'vocab':>28s} {'size':>6s}  test coverage  miss/1k  (in-sample all)")
rows = [("orig 32k (their transcripts)", orig_ids)]
for size in (4000, 8000, 12000, 16000, 20000, 24000, 32000, 48000, 64000):
    rows.append((f"freq top-{size // 1000}k (train games)", topk(rank, size, added_in_orig)))
for name, ids in rows:
    c = cov(ids, cnt_test, n_test)
    print(f"{name:>28s} {len(ids):6d}  {100 * c:8.3f}%   {1000 * (1 - c):6.2f}   ({100 * cov(ids, cnt_all, n_test + n_train):.3f}%)")
# composition variants at 32k: their core + our frequency instead of the lowest-id filler
print("\ncomposition at fixed size:")
core = set(orig_ids)
for size in (16000, 24000, 32000):
    mixed = topk([i for i in rank if i in core] + rank, size, added_in_orig)
    ours_first = topk(rank + [i for i in orig_ids], size, added_in_orig)
    for name, ids in ((f"orig-ranked-by-ours {size // 1000}k", mixed), (f"ours then orig {size // 1000}k", ours_first)):
        c = cov(ids, cnt_test, n_test)
        print(f"{name:>28s} {len(ids):6d}  {100 * c:8.3f}%   {1000 * (1 - c):6.2f}")
miss_orig = collections.Counter({k: v for k, v in cnt_all.items() if k not in core})
print("\nmost frequent tokens outside the orig 32k (all games):",
      [(k, tok.decode([k]), v) for k, v in miss_orig.most_common(25)])


def write(name, ids, desc):
    ids = sorted(set(ids))
    rng, a = [], ids[0]
    for p, q in zip(ids, ids[1:] + [None]):
        if q != p + 1:
            rng.append([a, p + 1])
            a = q
    json.dump({"description": desc, "token_ranges": rng}, open(f"{OUT}/{name}.json", "w"))
    print(f"wrote {OUT}/{name}.json: {len(ids)} ids, {len(rng)} ranges")


for size in (8000, 16000, 24000, 32000, 48000):
    write(f"dv_freq{size // 1000}k", topk(rank_all, size, added_in_orig),
          f"top-{size} generated ids by frequency in {len(files)} local Flash-Next game transcripts (all games) + the orig file's added tokens")
write("dv_hyb32k", topk(rank_all + orig_ids, 32000, added_in_orig),
      "local top ids (all games) first, then the orig 32k list, to 32000")
