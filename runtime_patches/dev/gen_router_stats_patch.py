"""gen_router_stats_patch.py SITE APPLY: add the dev patch 'dev-router-stats' to runtime_patches/apply.py (anchors checked
against SITE, a site-packages with router-topk-triton applied). ARC3_ROUTER_STATS=FILE: per MoE layer and expert, the
routings and the summed router weight of every routed token (prefill and decode; "stats_decode": the decode batches
alone = the generated tokens), CUDA-graph safe, written every ARC3_ROUTER_STATS_EVERY seconds - the data for
expert-pruning masks from real (eval) traffic."""
import re
import sys

SITE, APPLY = sys.argv[1].rstrip("/") + "/", sys.argv[2]
F = "vllm/model_executor/layers/fused_moe/router/fused_topk_router.py"
HELPER = '''

# arcagi3 runtime_patches dev-router-stats: ARC3_ROUTER_STATS=FILE (dev only) - per MoE layer and expert, the routings
# and the summed router weight of every routed token (prefill and decode; CUDA-graph safe: index_add_ into buffers made
# at the layer's first, eager call; padded rows carry id -1 and are skipped), written by a daemon thread every
# ARC3_ROUTER_STATS_EVERY seconds (60) as {"t": time, "stats": {layer name: float64 [8, E] = routings, router weight,
# [calls, routed rows, 0...], top-1 picks (the row's largest weight), picks by weight <= 0.1 / <= 0.25 / <= 0.4 / > 0.4}},
# cumulative since startup (subtract a snapshot taken before the traffic starts); every dump is also kept, float32, in
# FILE.snaps/<epoch seconds>.pt (per-minute deltas: which experts spike when). "stats_decode": the same counts for the
# rows routed in FULL CUDA graphs only = the decode batches (the generated tokens: reasoning, tool calls, answers)
_ARC3_RSTATS: dict = {}
_ARC3_RSTATS_DEC: dict = {}


def _arc3_router_stats(topk_indices, topk_weights, num_experts):
    import os
    import sys

    path = os.environ.get("ARC3_ROUTER_STATS")
    dump = os.environ.get("ARC3_ROUTER_TOPK_DUMP")
    if not (path or dump) or not topk_indices.is_cuda or topk_indices.dim() != 2:
        return
    fr, name = sys._getframe(1), None
    for _ in range(40):
        if fr is None:
            break
        s = fr.f_locals.get("self")
        n = getattr(s, "layer_name", None) if s is not None else None
        if isinstance(n, str) and "experts" in n:
            name = n
            break
        fr = fr.f_back
    name = name or f"unknown_{num_experts}"
    if dump and not torch.cuda.is_current_stream_capturing():
        _arc3_topk_dump(dump, name, topk_indices, topk_weights)
    if not path:
        return
    buf = _ARC3_RSTATS.get(name)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return  # (a layer first seen while capturing: not counted)
        buf = _ARC3_RSTATS[name] = torch.zeros(8, num_experts, dtype=torch.float64, device=topk_indices.device)
        _ARC3_RSTATS_DEC[name] = torch.zeros_like(buf)
        if len(_ARC3_RSTATS) == 1:
            _arc3_router_stats_thread(path, topk_indices.device)
    bufs = (buf, _ARC3_RSTATS_DEC[name]) if _arc3_full_graph() else (buf,)
    ids = topk_indices.reshape(-1).long()
    w = topk_weights.reshape(-1).double()
    valid = ((ids >= 0) & (ids < num_experts)).double()
    ids = ids.clamp(0, num_experts - 1)
    top = topk_weights.argmax(1, keepdim=True)
    ids1 = topk_indices.gather(1, top).reshape(-1).long()
    bins = (w > 0.1).long() + (w > 0.25).long() + (w > 0.4).long()
    for b in bufs:
        b[0].index_add_(0, ids, valid)
        b[1].index_add_(0, ids, w * valid)
        b[2, 0:1].add_(1.0)
        b[2, 1:2].add_((topk_indices[:, 0] >= 0).sum().double())
        b[3].index_add_(0, ids1.clamp(0, num_experts - 1), ((ids1 >= 0) & (ids1 < num_experts)).double())
        b.view(-1).index_add_(0, (4 + bins) * num_experts + ids, valid)


def _arc3_full_graph():
    """True while a FULL CUDA graph is captured: with FULL_AND_PIECEWISE those are the uniform decode batches - the
    generated tokens (with their MTP draft rows). vLLM captures them by running the forward with mode NONE inside
    torch.cuda.graph (v1/worker/gpu/cudagraph_utils.py); piecewise captures run with mode PIECEWISE, eager calls do not
    capture. The buffer choice is baked into each graph at capture (a check of the mode alone found no decode rows)."""
    try:
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context, is_forward_context_available

        if not torch.cuda.is_current_stream_capturing():
            return False
        return not (is_forward_context_available()
                    and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE)
    except Exception:  # noqa: BLE001 -- dev stats never break serving
        return False


def _arc3_capture_guard():
    """A condition counting the CUDA graph captures in progress (torch.cuda.CUDAGraph.capture_begin .. capture_end:
    torch.cuda.graph() and vLLM's breakable graphs both go through them). The dump thread's CUDA calls (stream, pinned
    copies, synchronize) during a global-mode capture in the main thread invalidate that capture (a server start failed
    so, 10-30): the thread waits for no capture and holds the condition while it copies, so no capture starts mid-copy."""
    import threading

    G = torch.cuda.CUDAGraph
    if getattr(G, "_arc3_capture_cv", None) is not None:
        return G._arc3_capture_cv
    cv = threading.Condition()
    cv.n = 0
    begin, end = G.capture_begin, G.capture_end

    def capture_begin(self, *args, **kwargs):
        with cv:
            cv.n += 1
        try:
            return begin(self, *args, **kwargs)
        except BaseException:
            with cv:
                cv.n -= 1
                cv.notify_all()
            raise

    def capture_end(self):
        try:
            return end(self)
        finally:
            with cv:
                cv.n = max(0, cv.n - 1)
                cv.notify_all()

    G.capture_begin, G.capture_end, G._arc3_capture_cv = capture_begin, capture_end, cv
    return cv


_ARC3_TOPK: dict = {}


def _arc3_topk_dump(d, name, ids, w):
    """ARC3_ROUTER_TOPK_DUMP=DIR (dev, eager calls only - a prefill replay, prefix caching off): every routed row's
    top-k ids (int16, the layer's own expert numbering) and weights (fp16), appended per layer in call order. A file
    DIR/flush_TAG (the client, after a request) makes a thread write DIR/topk_TAG.pt = {layer name: (ids, weights)}
    with the rows since the last flush, and clears them."""
    import threading

    st = _ARC3_TOPK.get("")
    if st is None:
        st = _ARC3_TOPK[""] = threading.Lock()
        threading.Thread(target=_arc3_topk_flusher, args=(d,), daemon=True, name="arc3-topk-dump").start()
    rows = (ids.to(torch.int16).cpu(), w.to(torch.float16).cpu())
    with st:
        _ARC3_TOPK.setdefault(name, []).append(rows)


def _arc3_topk_flusher(d):
    import os
    import time

    os.makedirs(d, exist_ok=True)
    lock = _ARC3_TOPK[""]
    while True:
        time.sleep(0.2)
        try:
            for f in sorted(os.listdir(d)):
                if not f.startswith("flush_"):
                    continue
                tag = f[len("flush_"):]
                with lock:
                    data = {k: v for k, v in _ARC3_TOPK.items() if k}
                    for k in data:
                        _ARC3_TOPK[k] = []
                out = {k: (torch.cat([a for a, _ in v]), torch.cat([b for _, b in v])) for k, v in data.items() if v}
                torch.save(out, os.path.join(d, f"topk_{tag}.pt.tmp"))
                os.replace(os.path.join(d, f"topk_{tag}.pt.tmp"), os.path.join(d, f"topk_{tag}.pt"))
                os.remove(os.path.join(d, f))
        except Exception:  # noqa: BLE001 -- dev dumps never break serving
            pass


def _arc3_router_stats_thread(path, device):
    import os
    import threading
    import time

    cv = _arc3_capture_guard()  # (installed here, in the main thread, at an eager call: no capture in progress)

    def run():
        stream = None
        every = float(os.environ.get("ARC3_ROUTER_STATS_EVERY", "60"))
        while True:
            time.sleep(every)
            try:
                with cv:
                    if not cv.wait_for(lambda: cv.n == 0, timeout=every):
                        continue  # (a capture that long: skip this dump)
                    if stream is None:
                        torch.cuda.set_device(device)
                        stream = torch.cuda.Stream(device=device)
                    with torch.cuda.stream(stream):
                        snap = {k: v.to("cpu", non_blocking=True) for k, v in list(_ARC3_RSTATS.items())}
                        dec = {k: v.to("cpu", non_blocking=True) for k, v in list(_ARC3_RSTATS_DEC.items())}
                    stream.synchronize()
                now = time.time()
                torch.save({"t": now, "stats": snap, "stats_decode": dec}, path + ".tmp")
                os.replace(path + ".tmp", path)
                os.makedirs(path + ".snaps", exist_ok=True)
                torch.save({"t": now, "stats": {k: v.float() for k, v in snap.items()},
                            "stats_decode": {k: v.float() for k, v in dec.items()}},
                           os.path.join(path + ".snaps", f"{int(now)}.pt"))
            except Exception:  # noqa: BLE001 -- dev stats never break serving
                pass

    threading.Thread(target=run, daemon=True, name="arc3-router-stats").start()
'''
CALL = "        _arc3_router_stats(topk_indices, topk_weights, gating_output.shape[1])  # arcagi3 runtime_patches dev-router-stats\n"
CALL0 = "    _arc3_router_stats(topk_indices, topk_weights, gating_output.shape[1])  # arcagi3 runtime_patches dev-router-stats\n"
edits = [
    ("_ARC3_ROUTER_KERNEL = None\n", "_ARC3_ROUTER_KERNEL = None\n" + HELPER),
    ("        return topk_weights, topk_indices\n    ops.topk_softmax(\n",
     CALL + "        return topk_weights, topk_indices\n    ops.topk_softmax(\n"),
    ("        is_padding=_get_padding_mask(topk_indices.shape[0]),\n    )\n\n    return topk_weights, topk_indices\n\n\n"
     "def vllm_topk_sigmoid(",
     "        is_padding=_get_padding_mask(topk_indices.shape[0]),\n    )\n" + CALL0 +
     "\n    return topk_weights, topk_indices\n\n\ndef vllm_topk_sigmoid("),
]
text = open(SITE + F).read()
for old, _ in edits:
    assert text.count(old) == 1, f"anchor x{text.count(old)}: {old[:80]!r}"
entry = {
    "id": "dev-router-stats",
    "default": False,
    "requires": ["router-topk-triton"],
    "why": "Dev only: ARC3_ROUTER_STATS=FILE - per MoE layer and expert, the routings, the summed router weight, the "
           "top-1 picks and a pick-weight histogram (<= 0.1 / 0.25 / 0.4 / above) of every routed token (prefill and "
           "decode, CUDA-graph safe), written every ARC3_ROUTER_STATS_EVERY seconds, each dump also kept in FILE.snaps/: "
           "the data for expert-pruning masks from real (eval) traffic, specialists included. 'stats_decode' in the same "
           "file: the decode batches alone (FULL CUDA graphs = the generated tokens). ARC3_ROUTER_TOPK_DUMP=DIR (eager "
           "calls): every row's top-k per layer, flushed per request (token_classes.py).",
    "file": F,
    "edits": edits,
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'dev-router-stats'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"dev-router-stats written to {APPLY}")
