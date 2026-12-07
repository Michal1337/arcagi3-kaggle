"""Where the GPU time goes in a vLLM torch profile (the sweep's prof_<config>/*.pt.trace.json.gz,
build_notebook.py --sweep with +prof): the window, the GPU busy share, and the top kernels.

    uv run python analysis/prof_trace.py outputs/sweep_a/prof_base/*.pt.trace.json.gz [N]

2026-10-03 base (RTX PRO 6000, MTP3, ~44 tokens/step): ~34.5 ms/step, GPU busy 93.4%; the two
NVFP4 grouped GEMMs of the routed experts (cutlass GemmUniversal GroupProblemShape, gate_up 229 us +
down 112 us per MoE layer) ~50%; compute_partial_gemm (split-K) 7%; dense sm120 GEMMs 7%; GDN
RecoverSSM ~5%; QSA attention ~3%; the BF16 lm_head (cutlass_80 bf16 256x64, once per step) ~2.7%.
"""

import collections
import gzip
import json
import re
import sys

path = sys.argv[1]
top = int(sys.argv[2]) if len(sys.argv) > 2 else 20
with gzip.open(path) as f:
    trace = json.load(f)
events = trace["traceEvents"] if isinstance(trace, dict) else trace
kernels = [e for e in events if e.get("ph") == "X" and e.get("cat") == "kernel"]
t0 = min(e["ts"] for e in kernels)
t1 = max(e["ts"] + e["dur"] for e in kernels)
busy, cur_s, cur_e = 0.0, None, None
for s, e in sorted((k["ts"], k["ts"] + k["dur"]) for k in kernels):
    if cur_e is None or s > cur_e:
        if cur_e is not None:
            busy += cur_e - cur_s
        cur_s, cur_e = s, e
    else:
        cur_e = max(cur_e, e)
busy += cur_e - cur_s
steps = [
    e
    for e in events
    if e.get("ph") == "X"
    and str(e.get("name", "")).startswith("ProfilerStep")
    and e.get("cat") == "user_annotation"
]
print(
    f"window {(t1 - t0) / 1e3:.0f} ms, GPU busy {busy / (t1 - t0):.1%}, profiler steps {len(steps)}"
)
total = collections.Counter()
count = collections.Counter()
for k in kernels:
    total[k["name"]] += k["dur"]
    count[k["name"]] += 1
all_us = sum(total.values())
print(f"kernel time {all_us / 1e3:.0f} ms; top {top}:")
for name, us in total.most_common(top):
    short = re.sub(r"cutlass::|cute::|_ZN|tensorrt_llm::kernels::", "", name)[:150]
    print(
        f"{us / 1e3:8.1f} ms {us / all_us:6.1%}  n={count[name]:6d}  avg={us / count[name]:7.1f} us  {short}"
    )
