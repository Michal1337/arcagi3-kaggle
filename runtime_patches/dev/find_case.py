"""find_case.py NEEDLE VLLM_LOG...: the ARC3DIV split-in-reply cases whose generated window contains NEEDLE: the log,
the previous request, its prompt / reply lengths, both 16-token windows decoded."""
import re
import sys

from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained("/home/user/arc3/models/hf-mixed-mtp-nvfp4")
LINE = re.compile(r"ARC3DIV new (\d+) hit (\d+) \| prev (\S+) prompt (\d+) reply (\d+) .*? split at (\d+) \((\w+), "
                  r"([+-]\d+) from the reply start\).*?\| prev (\[.*?\]) \| new (\[.*?\])")
for path in sys.argv[2:]:
    for line in open(path, errors="replace"):
        m = LINE.search(line)
        if not m:
            continue
        prev, new = eval(m.group(9)), eval(m.group(10))
        if sys.argv[1] in TOK.decode(prev):
            print(path.split("/")[-1], line[:40].split("INFO")[-1].strip(), "prev", m.group(3), "prompt", m.group(4),
                  "reply", m.group(5), "split", m.group(8))
            print("  generated:", repr(TOK.decode(prev)))
            print("  next turn:", repr(TOK.decode(new)))
