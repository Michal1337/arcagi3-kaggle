"""kv_audit_report.py LOG...: summary of the dev-kv-audit lines of vLLM server logs. Per 5 minutes from the first
line: running requests, used / free blocks, the free pool's composition, per KV cache group the blocks running
requests hold (per request) and the cached free blocks. Then, over the samples at >= 85% used, where the used blocks'
bytes go: attention tokens actually stored, the attention tail fragmentation (ideal * block - tokens), blocks shared
between running requests (ideal - held), state blocks (useful layers vs the 13-layer slab), the ring, decode-checkpoint
and retained prompt-tail blocks, other requests' blocks and unaccounted blocks."""
import re
import statistics
import sys

SLAB = 23961600  # bytes per block id: 13 x (1769472 main + 73728 indexer) attention pages
STATE_PAGE, RING_PAGE, LAYERS = 1769472, 2240, 13
HEAD = re.compile(
    r"INFO (\d\d-\d\d) (\d\d):(\d\d):(\d\d) .*ARC3 kv audit: total (\d+) used (\d+) free (\d+) \(cached (\d+) hashless "
    r"(\d+) evict-first (\d+)\) \| running (\d+) \((\d+) tokens\), other requests' blocks (\d+) \| (.*) \| unaccounted "
    r"(-?\d+)"
)
TAIL = re.compile(
    r"queue quarter \(head first\) (\d+)/(\d+)/(\d+)/(\d+) \| evicted so far: attention (\d+) states (\d+) "
    r"\(evict-first (\d+)\)"
)
GROUP = re.compile(
    r"g(\d+) (\w+)x(\d+) (\d+)(?: \(([\d.]+)/req max (\d+)\))?(?: ideal (\d+))?(?: dcb (\d+) tail (\d+))? cached-free "
    r"(\d+)"
)


def parse(path):
    out = []
    for line in open(path, errors="replace"):
        m = HEAD.search(line)
        if not m:
            continue
        g = m.groups()
        t = int(g[1]) * 3600 + int(g[2]) * 60 + int(g[3])
        rec = dict(t=t, total=int(g[4]), used=int(g[5]), free=int(g[6]), cached=int(g[7]), hashless=int(g[8]),
                   first=int(g[9]), running=int(g[10]), tokens=int(g[11]), other=int(g[12]), unacc=int(g[14]),
                   groups=[])
        for gm in GROUP.finditer(g[13]):
            x = gm.groups()
            rec["groups"].append(dict(gid=int(x[0]), kind=x[1], layers=int(x[2]), held=int(x[3]),
                                      per_req=float(x[4] or 0), max=int(x[5] or 0), ideal=int(x[6] or 0),
                                      dcb=int(x[7] or 0), tail=int(x[8] or 0), cached=int(x[9])))
        tm = TAIL.search(line)
        if tm:
            rec["quarters"] = [int(v) for v in tm.groups()[:4]]
            rec["evicted"] = [int(v) for v in tm.groups()[4:]]
        out.append(rec)
    if out:  # midnight wrap
        base = out[0]["t"]
        for r in out:
            r["t"] = (r["t"] - base) % 86400
    return out


def mean(xs):
    return statistics.mean(xs) if xs else 0.0


for path in sys.argv[1:]:
    recs = parse(path)
    if not recs:
        print(f"{path}: no audit lines")
        continue
    total = recs[0]["total"]
    kinds = [f"g{g['gid']} {g['kind'][:5]}x{g['layers']}" for g in recs[0]["groups"]]
    print(f"== {path.split('/')[-1]}: {len(recs)} samples, {total} blocks; unaccounted min {min(r['unacc'] for r in recs)}"
          f" max {max(r['unacc'] for r in recs)}")
    print("   min  run  used%  free (cached/hashless/evict-first)  other | per group: held (per req) cached-free")
    for b in range(0, max(r["t"] for r in recs) // 300 + 1):
        rs = [r for r in recs if b * 300 <= r["t"] < (b + 1) * 300]
        if not rs:
            continue
        s = (f"  {b * 5:3d}-{b * 5 + 5:<3d}{mean([r['running'] for r in rs]):4.1f} {mean([r['used'] for r in rs]) / total:6.1%}"
             f" {mean([r['free'] for r in rs]):5.0f} ({mean([r['cached'] for r in rs]):.0f}/{mean([r['hashless'] for r in rs]):.0f}"
             f"/{mean([r['first'] for r in rs]):.0f}) {mean([r['other'] for r in rs]):5.1f} |")
        for i, k in enumerate(kinds):
            gs = [r["groups"][i] for r in rs]
            s += f" {k} {mean([g['held'] for g in gs]):.0f} ({mean([g['per_req'] for g in gs]):.2f}) {mean([g['cached'] for g in gs]):.0f};"
        print(s)
    full = [r for r in recs if r["used"] >= 0.85 * total] or sorted(recs, key=lambda r: -r["used"])[:5]
    print(f"   where the used blocks go ({len(full)} samples at >= 85% used, else the 5 fullest), mean blocks (% of pool):")
    rows = {}
    for r in full:
        tot: dict[str, float] = {}
        for g in r["groups"]:
            if g["ideal"]:  # attention
                tot["attention: stored tokens"] = r["tokens"] / 2304
                tot["attention: last-block fragmentation"] = g["ideal"] - r["tokens"] / 2304
                tot["attention: shared between running (saved)"] = -(g["ideal"] - g["held"])
            elif g["kind"].startswith("Mamba"):
                for k, v in (("states: running", g["held"] - g["dcb"] - g["tail"]),
                             ("states: decode checkpoints", g["dcb"]),
                             ("states: retained prompt tails", g["tail"]),
                             ("states: padding inside held state slabs", g["held"] * (1 - g["layers"] * STATE_PAGE / SLAB)),
                             ("free: cached states", g["cached"]),
                             ("free: padding inside cached state slabs", g["cached"] * (1 - g["layers"] * STATE_PAGE / SLAB))):
                    tot[k] = tot.get(k, 0) + v
            else:
                tot["ring (QSA raw keys), all but 29 KB of it padding"] = g["held"]
        tot["other requests' blocks"] = r["other"]
        tot["unaccounted"] = r["unacc"]
        tot["free: cached attention"] = sum(g["cached"] for g in r["groups"] if g["ideal"])
        tot["free: hashless"] = r["hashless"]
        for k, v in tot.items():
            rows.setdefault(k, []).append(v)
    for k, v in rows.items():
        print(f"     {k:50s} {mean(v):7.1f} ({mean(v) / total:5.1%})")
    q = [r["quarters"] for r in full if "quarters" in r]
    if q:
        print("     cached states per free-queue quarter, head (evicted next) first: "
              + " / ".join(f"{mean([x[i] for x in q]):.1f}" for i in range(4)))
        ev = recs[-1]["evicted"]
        print(f"     cached blocks evicted for reuse over the run: attention {ev[0]}, states {ev[1]} "
              f"(of which marked evict-first {ev[2]})")
