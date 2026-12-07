"""test_route_single.py SITE APPLY_PY DUMP_DIR: the route-core kernels (core rule, singleton pruning, both) vs the
policy applied in torch to the router's own top-10 (a run of the same kernel with everything off), on dev-router-dump
batches: exact ids, weights within FP32 rounding; also the distinct experts and the routing weight dropped."""
import glob
import importlib.util
import os
import sys

import torch

SITE, APPLY, DUMPS = sys.argv[1], sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location("arc3_apply", APPLY)
ap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ap)
entry = next(e for v in vars(ap).values() if isinstance(v, list) for e in v
             if isinstance(e, dict) and e.get("id") == "route-core")
F = "vllm/model_executor/layers/fused_moe/router/fused_topk_router.py"
src = open(SITE + F).read()
for o, n in entry["edits"]:
    assert src.count(o) == 1, o[:80]
    src = src.replace(o, n)
path = "/tmp/user/rctest/fused_topk_router_single.py"
os.makedirs(os.path.dirname(path), exist_ok=True)
open(path, "w").write(src)


def load(name, cfg):
    spec = importlib.util.spec_from_file_location(f"vllm.model_executor.layers.fused_moe.router.rs_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._ARC3_ROUTE_CORE = cfg  # (core, only_e, tau, prefill group, single tau, protect), read lazily: pin it
    return module


def route(module, logits, k):
    rows = logits.shape[0]
    w = torch.empty(rows, k, dtype=torch.float32, device=logits.device)
    ids = torch.empty(rows, k, dtype=torch.int32, device=logits.device)
    tei = torch.empty(rows, k, dtype=torch.int32, device=logits.device)
    module.vllm_topk_softmax(w, ids, tei, logits, renormalize=True)
    return w, ids


base = load("base", (0, 0, 0.0, 0, 0.0, 1))
fail = 0
for core, stau, protect in ((6, 0.0, 1), (5, 0.0, 1), (0, 0.12, 3), (0, 0.08, 4), (6, 0.12, 4), (6, 0.08, 3)):
    mod = load(f"c{core}s{stau}p{protect}", (core, 0, 0.0, 0, stau, protect))
    bad_ids, worst, dropped, distinct, distinct0, calls = 0, 0.0, 0.0, 0, 0, 0
    for f in sorted(glob.glob(f"{DUMPS}/router_*.pt")):
        d = torch.load(f)
        logits, k = d["logits"].cuda(), d["k"]
        w0, i0 = route(base, logits, k)
        w1, i1 = route(mod, logits, k)
        rows = logits.shape[0]
        ranks = torch.arange(k, device=logits.device).expand(rows, k)
        keep = torch.ones_like(i0, dtype=torch.bool)
        if core:
            bits = torch.zeros(1024, dtype=torch.bool, device=logits.device)
            bits[i0[:, :core].long().flatten()] = True
            keep = (ranks < core) | bits[i0.long()]
        if stau:
            count = torch.bincount(i0.long().flatten(), minlength=1024)
            keep = keep & ~((count[i0.long()] == 1) & (w0 < stau) & (ranks >= protect))
        ref_w = torch.where(keep, w0, 0.0)
        ref_w = ref_w / ref_w.sum(-1, keepdim=True)
        ref_i = torch.where(keep, i0, i0[:, :1].expand(rows, k))
        bad_ids += int((ref_i != i1).sum())
        worst = max(worst, (ref_w - w1).abs().max().item())
        dropped += (w0 * ~keep).sum(-1).mean().item()
        distinct += torch.unique(i1).numel()
        distinct0 += torch.unique(i0).numel()
        calls += 1
    ok = bad_ids == 0 and worst < 1e-6
    fail |= not ok
    print(f"core {core} single {stau} protect {protect}: id mismatches {bad_ids}, max |weight diff| {worst:.2e}; "
          f"distinct {distinct / calls:.1f} vs {distinct0 / calls:.1f} ({distinct / distinct0 - 1:+.1%}), weight dropped "
          f"{dropped / calls:.2%} over {calls} calls {'OK' if ok else 'FAIL'}")
print("FAIL" if fail else "PASS")
sys.exit(int(fail))
