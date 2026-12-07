"""test_router_stats.py GEN_SCRIPT: the dev-router-stats accumulation (HELPER of gen_router_stats_patch.py) on CPU vs a plain
reference - routings, router weight, calls / rows, top-1 picks and the pick-weight histogram, with padded rows (id -1)
and an unsorted top-k."""
import ast
import sys

import torch

src = open(sys.argv[1]).read()
helper = next(ast.literal_eval(n.value) for n in ast.parse(src).body
              if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "HELPER")
helper = helper.replace(" or not topk_indices.is_cuda", "").replace("torch.cuda.is_current_stream_capturing()", "False")
ns = {"torch": torch}
exec(compile(helper, "helper", "exec"), ns)
ns["_arc3_router_stats_thread"] = lambda *a: None
import os  # noqa: E402

os.environ["ARC3_ROUTER_STATS"] = "/tmp/x.pt"
torch.manual_seed(0)
E, K = 480, 10
ref = torch.zeros(8, E, dtype=torch.float64)
for call in range(5):
    rows = 37 + call
    ids = torch.stack([torch.randperm(E)[:K] for _ in range(rows)]).to(torch.int32)
    w = torch.rand(rows, K) ** 3
    w = (w / w.sum(1, keepdim=True)).float()
    ids[-3:] = -1  # padded rows
    ns["_arc3_router_stats"](ids, w, E)
    for r in range(rows):
        if ids[r, 0] < 0:
            continue
        ref[2, 1] += 1
        j = int(w[r].argmax())
        ref[3, int(ids[r, j])] += 1
        for c in range(K):
            e, x = int(ids[r, c]), float(w[r, c])
            ref[0, e] += 1
            ref[1, e] += x
            ref[4 + (x > 0.1) + (x > 0.25) + (x > 0.4), e] += 1
    ref[2, 0] += 1
buf = next(iter(ns["_ARC3_RSTATS"].values()))
ok = torch.allclose(buf, ref, atol=1e-5)
print("rows: routings / weight / calls+rows / top-1 / hist <=.1 / <=.25 / <=.4 / >.4 ->",
      [round(float((buf[i] - ref[i]).abs().max()), 6) for i in range(8)], "max abs diff")
print("hist total == routings:", bool(torch.allclose(buf[4:8].sum(0), buf[0])), "| top-1 total == rows:",
      float(buf[3].sum()) == float(buf[2, 1]))
print("PASS" if ok else "FAIL")
