"""router_sim2.py DIR: router_sim.py's policies plus hyperburst's singleton-route pruning (aiueo52/hyperburst-rtxpro6000
optimizations.md section E), on dev-router-dump files (router logits of decode batches, 100 rows x 480 experts, k 10).
Distinct experts per layer call ~ MoE weight bytes read; "mass dropped" = renormalized top-k weight removed per token.
  topK / top-c / core-c       as router_sim.py (core-c: tail picks only if in the batch's top-c union = their "OEA")
  single<tau>                 drop a pick that is not the token's top-1, has weight < tau and is the only pick of its
                              expert in the batch (one pass, as hyperburst)
  core-c+single<tau>          core-c, then singleton pruning on what is left
  singleN<tau>                singleton pruning repeated until nothing changes (drops can create new singletons)"""
import collections
import glob
import sys

import torch

stats = collections.defaultdict(lambda: [0.0, 0.0, 0, 0.0])  # policy -> [distinct, dropped mass, calls, max drop]


def singletons(top_i, keep, w, tau, ranks, num_experts, protect=1):
    count = torch.zeros(num_experts, dtype=torch.int64)
    count.index_add_(0, top_i[keep], torch.ones_like(top_i[keep]))
    lone = count[top_i] == 1
    return keep & ~(lone & (w < tau) & (ranks >= protect))


for path in sorted(glob.glob(f"{sys.argv[1]}/router_*.pt")):
    d = torch.load(path)
    logits, k = d["logits"].float(), d["k"]
    num_experts = logits.shape[1]
    probs = torch.softmax(logits, dim=-1)
    top_p, top_i = probs.topk(k, dim=-1)
    w = top_p / top_p.sum(-1, keepdim=True)
    rows = logits.shape[0]
    ranks = torch.arange(k).expand(rows, k)

    def record(name, keep):
        s = stats[name]
        s[0] += torch.unique(top_i[keep]).numel()
        dropped = (w * (~keep)).sum(-1)
        s[1] += dropped.mean().item()
        s[2] += 1
        s[3] = max(s[3], dropped.max().item())

    full = torch.ones_like(top_i, dtype=torch.bool)
    record(f"top{k}", full)
    for c in (5, 6):
        record(f"top{c}", ranks < c)
    cores = {}
    for c in (4, 5, 6):
        core = torch.zeros(num_experts, dtype=torch.bool)
        core[top_i[:, :c].flatten()] = True
        cores[c] = (ranks < c) | core[top_i]
        record(f"core{c}", cores[c])
    for tau in (0.05, 0.08, 0.12, 0.2):
        record(f"single{tau}", singletons(top_i, full, w, tau, ranks, num_experts))
        keep = full
        for _ in range(10):
            nxt = singletons(top_i, keep, w, tau, ranks, num_experts)
            if torch.equal(nxt, keep):
                break
            keep = nxt
        record(f"singleN{tau}", keep)
        for c in (5, 6):
            record(f"core{c}+single{tau}", singletons(top_i, cores[c], w, tau, ranks, num_experts))
        for m in (3, 4):
            record(f"single{tau}/top{m}", singletons(top_i, full, w, tau, ranks, num_experts, protect=m))
            record(f"core6+single{tau}/top{m}", singletons(top_i, cores[6], w, tau, ranks, num_experts, protect=m))
            # as the route-core kernel does it: singleton counts over all picks (before the core filter)
            pre = singletons(top_i, full, w, tau, ranks, num_experts, protect=m)
            record(f"core6&single{tau}/top{m}", cores[6] & pre)
            record(f"core5&single{tau}/top{m}", cores[5] & pre)

base = f"top{k}"
b_distinct = stats[base][0] / stats[base][2]
print(f"{len(glob.glob(sys.argv[1] + '/router_*.pt'))} router calls; base {base}: {b_distinct:.1f} distinct experts/call")
print(f"{'policy':20s} {'distinct':>8s} {'vs base':>8s} {'mass dropped':>12s} {'max/token':>9s}")
for name, (dsum, msum, n, mx) in sorted(stats.items(), key=lambda kv: -kv[1][0] / kv[1][2]):
    print(f"{name:20s} {dsum / n:8.1f} {dsum / n / b_distinct - 1:+8.1%} {msum / n:12.2%} {mx:9.1%}")
