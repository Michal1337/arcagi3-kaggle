"""mk_stats_rt.py: make ~/arc3/lord_runtime_stats (cp -al of lord_runtime_fi071) whose MoE router records per-layer
expert routing counts and gate-weight mass to ~/arc3/fi071/router_stats.pt (debug only; eager mode)."""
import os
import shutil
import subprocess

HOME = os.path.expanduser("~")
RT = f"{HOME}/arc3/lord_runtime_stats"
shutil.rmtree(RT, ignore_errors=True)
subprocess.check_call(["cp", "-al", f"{HOME}/arc3/lord_runtime_fi071", RT])
f = f"{RT}/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/router/fused_topk_router.py"
src = open(f).read()
anchor = "def vllm_topk_softmax(\n"
assert src.count(anchor) == 1
hook = '''_ARC3_STATS = {}
_ARC3_CALLS = [0]


def _arc3_router_stats(ids, w):
    """(debug) per-layer expert counts + gate-weight sums, saved every 500 calls."""
    import sys

    fr, name = sys._getframe(1), None
    for _ in range(16):
        if fr is None:
            break
        s = fr.f_locals.get("self")
        n = getattr(s, "layer_name", None) if s is not None else None
        if isinstance(n, str) and "experts" in n:
            name = n
            break
        fr = fr.f_back
    name = name or "unknown"
    buf = _ARC3_STATS.get(name)
    if buf is None:
        buf = _ARC3_STATS[name] = torch.zeros(3, 512, dtype=torch.float64, device=ids.device)
    ids = ids.reshape(-1).long()
    w = w.reshape(-1).double()
    ok = (ids >= 0) & (ids < 512)
    ids, w = ids[ok], w[ok]
    buf[0].index_add_(0, ids, torch.ones_like(w))
    buf[1].index_add_(0, ids, w)
    buf[2, 0] += 1
    _ARC3_CALLS[0] += 1
    if _ARC3_CALLS[0] % 500 == 0:
        torch.save({k: v.cpu() for k, v in _ARC3_STATS.items()}, "/home/user/arc3/fi071/router_stats.pt.tmp")
        import os as _o

        _o.replace("/home/user/arc3/fi071/router_stats.pt.tmp", "/home/user/arc3/fi071/router_stats.pt")


'''
src = src.replace(anchor, hook + anchor, 1)
# call the hook at the end of vllm_topk_softmax: find its return
i = src.index(anchor)
j = src.index("\n    return ", i)
line_end = src.index("\n", j + 1)
ret = src[j + 1:line_end]
print("return line:", ret)
src = src[:j + 1] + "    _arc3_router_stats(topk_indices, topk_weights)\n" + src[j + 1:]
open(f + ".new", "w").write(src)
os.replace(f + ".new", f)
print("stats hook installed in", f)
