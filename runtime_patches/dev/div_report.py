"""div_report.py VLLM_LOG...: the dev-diverge-log (ARC3DIV) lines of server logs, decoded. Per log: how many next turns
did not resume at the previous reply's end, by where the token sequences split (prompt / reply / none = tokens match,
a checkpoint was missing), the previous request's finish status, and whether the reply-end and prompt-tail states were
cached; then every line with the tokens around the split decoded side by side (previous request = what the model
generated / the prompt it was sent; new = what the next turn sent)."""
import collections
import re
import sys

from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained("/home/user/arc3/models/hf-mixed-mtp-nvfp4")
LINE = re.compile(
    r"ARC3DIV new (\d+) hit (\d+) \| prev (\S+) prompt (\d+) reply (\d+) (\w+), finished ([\d.]+) s ago \| split at "
    r"(\d+) \((\w+), ([+-]\d+) from the reply start\) \| reply end (\d+): states (\S+) attention (\S+) \| prompt tail "
    r"(\d+): states (\S+), -\d+: states (\S+) \| prev (\[.*?\]) \| new (\[.*?\])"
)


def show(ids: list[int]) -> str:
    return " ".join(repr(TOK.decode([i])) for i in ids)


for path in sys.argv[1:]:
    rows = []
    for line in open(path, errors="replace"):
        m = LINE.search(line)
        if m:
            g = m.groups()
            rows.append(dict(new=int(g[0]), hit=int(g[1]), plen=int(g[3]), reply=int(g[4]), status=g[5],
                             age=float(g[6]), split=int(g[7]), where=g[8], off=int(g[9]), end=int(g[10]),
                             end_states=g[11], end_attn=g[12], tail=int(g[13]), tail_states=g[14],
                             tail1_states=g[15], prev=eval(g[16]), newt=eval(g[17])))
    print(f"== {path.split('/')[-1]}: {len(rows)} next turns not resumed at the reply end")
    if not rows:
        continue
    by = collections.Counter((r["where"], r["status"]) for r in rows)
    for (where, status), n in by.most_common():
        print(f"   split in {where:6s} after {status}: {n}")
    far = [r for r in rows if r["hit"] < r["tail"] - 128]
    print(f"   resumed below the prompt tail (far back): {len(far)}; re-prefilled tokens beyond the reply end's "
          f"position: {sum(r['end'] - r['hit'] for r in rows)}")
    for r in rows:
        print(f"   new {r['new']} hit {r['hit']} | prev prompt {r['plen']} reply {r['reply']} {r['status']} "
              f"{r['age']:.1f}s ago | split {r['where']} {r['off']:+d} | reply-end states {r['end_states']} attn "
              f"{r['end_attn']} | prompt-tail states {r['tail_states']}/{r['tail1_states']}")
        if r["where"] != "none":
            k = 8  # the split is at index 8 of both windows
            print(f"      generated/sent: {show(r['prev'][k - 3:k + 4])}")
            print(f"      next turn:      {show(r['newt'][k - 3:k + 4])}")
