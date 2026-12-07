"""trace_report.py VLLM_LOG...: every next turn that resumed below the previous prompt's tail (dev-diverge-log ARC3DIV,
far back), with the previous request's dev-ckpt-trace lines: its finish (decode checkpoint registered or why not, its
prompt-tail fallback states) and what happened to those blocks (evicted / sent to the free queue's front, when, by
which call chain). Then counts of the far-back cases by cause."""
import collections
import re
import sys

DIV = re.compile(r"ARC3DIV new (\d+) hit (\d+) \| prev (\S+) prompt (\d+) reply (\d+) (\w+), finished ([\d.]+) s ago "
                 r"\| split at (\d+) \((\w+), ([+-]\d+) from the reply start\) \| reply end (\d+): states (\S+) "
                 r"attention (\S+) \| prompt tail (\d+): states (\S+), -\d+: states (\S+)")
FIN = re.compile(r"ARC3TRACE finish (\S+) (.*)")
EV = re.compile(r"ARC3TRACE (evict|front) (\S+) (\w+) at (\d+), ([\d.]+) s after (\w+)(.*)")

for path in sys.argv[1:]:
    finish, events, cases = {}, collections.defaultdict(list), []
    for line in open(path, errors="replace"):
        if "ARC3TRACE" in line:
            m = FIN.search(line)
            if m:
                finish[m.group(1)] = m.group(2)
                continue
            m = EV.search(line)
            if m:
                events[m.group(2)].append(f"{m.group(1)} {m.group(3)}@{m.group(4)} {m.group(5)}s after "
                                          f"{m.group(6)}{m.group(7)}")
        elif "ARC3DIV" in line:
            m = DIV.search(line)
            if m:
                g = m.groups()
                cases.append(dict(new=int(g[0]), hit=int(g[1]), prev=g[2], plen=int(g[3]), reply=int(g[4]),
                                  age=float(g[6]), where=g[8], off=int(g[9]), end_states=g[11], end_attn=g[12],
                                  tail=int(g[13]), tail_states=g[14], tail1=g[15]))
    far = [c for c in cases if c["hit"] < c["tail"] - 128]
    print(f"== {path.split('/')[-1]}: {len(cases)} next turns not at the reply end, {len(far)} far back")
    causes = collections.Counter()
    def full(short):  # (ARC3DIV prints the request id's tail)
        return next((k for k in finish if k.endswith(short)), short)

    for c in far:
        rid = full(c["prev"])
        fin = finish.get(rid, "(no finish line)")
        ev = events.get(rid, [])
        reg = "registered True" in fin
        if c["where"] == "reply":
            cause = "re-tokenized reply, fallback " + ("evicted" if any("fb" in e or "tail" in e for e in ev)
                                                       else "missing (no event)")
        elif not reg:
            cause = "tokens match, no reply-end checkpoint (" + (fin.split("(")[1].split(")")[0] if "(" in fin
                                                                 else "?") + "), fallback " + \
                ("evicted/front" if any(("fb" in e or "tail" in e) for e in ev) else "missing (no event)")
        else:
            cause = "tokens match, checkpoint registered, " + ("evicted/front" if any("dcb" in e for e in ev)
                                                                else "missing (no event)")
        causes[cause] += 1
        print(f"  new {c['new']} hit {c['hit']} | prev {c['prev']} prompt {c['plen']} reply {c['reply']} "
              f"{c['age']:.1f}s ago | split {c['where']} {c['off']:+d} | end states {c['end_states']} attn "
              f"{c['end_attn']} | tail {c['tail_states']}/{c['tail1']}")
        print(f"     finish: {fin}")
        for e in ev:
            print(f"     {e}")
    for cause, n in causes.most_common():
        print(f"  {n:3d}  {cause}")
