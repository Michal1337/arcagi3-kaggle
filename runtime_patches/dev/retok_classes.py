"""retok_classes.py VLLM_LOG...: every next turn whose tokens split inside the previous reply (ARC3DIV), classified:
the text changed (the round trip re-serialized something) or the same text split differently (the model's own
non-canonical tokenization); where (inside a tool call parameter: which one; else reasoning / content)."""
import collections
import re
import sys

from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained("/home/user/arc3/models/hf-mixed-mtp-nvfp4")
LINE = re.compile(r"ARC3DIV .*? split at \d+ \((\w+), [+-]\d+ from the reply start\).*?\| prev (\[.*?\]) \| new (\[.*?\])")
counts = collections.Counter()
examples = collections.defaultdict(list)
for path in sys.argv[1:]:
    for line in open(path, errors="replace"):
        m = LINE.search(line)
        if not m or m.group(1) != "reply":
            continue
        prev, new = eval(m.group(2)), eval(m.group(3))
        k = 8  # the split index in both windows
        a, b = TOK.decode(prev[k:]), TOK.decode(new[k:])
        n = min(len(a), len(b))
        kind = "same text, re-split" if a[:n] == b[:n] else "text changed"
        ctx = TOK.decode(prev[:k])
        where = "tool call" if ("<parameter" in ctx or "parameter" in TOK.decode(prev)) else "text"
        key = (kind, where)
        counts[key] += 1
        if len(examples[key]) < 6:
            examples[key].append(f"{TOK.decode(prev[k - 4:k + 5])!r} -> {TOK.decode(new[k - 4:k + 5])!r}")
for key, n in counts.most_common():
    print(f"{n:4d}  {key[0]:20s} in {key[1]}")
    for e in examples[key]:
        print(f"        {e}")
