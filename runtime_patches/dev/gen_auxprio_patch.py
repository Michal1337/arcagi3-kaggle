"""gen_auxprio_patch.py APPLY_PY: the aux-stream-priority patch - vLLM's global aux stream (shared experts, and with
aux-stream-proj the GDN / QSA input projections) at the highest stream priority. With the routing glue gone
(sm12x-direct-graph) the routed MoE's GEMM1 (4840 CTAs) starts while the shared expert is still running and takes
every SM: the rest of the shared expert (down GEMM, gate GEMV, sigmoid, mul: ~17.6 us) ran after the MoE, on the
critical path. A high-priority aux stream gets SMs first as MoE CTAs retire."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_gen/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
F = "vllm/utils/torch_utils.py"
old = (
    "    if _aux_stream is None and current_platform.is_cuda_alike():\n"
    "        _aux_stream = torch.cuda.Stream()\n"
)
new = (
    "    if _aux_stream is None and current_platform.is_cuda_alike():\n"
    "        # arcagi3 runtime_patches aux-stream-priority: the side branches (shared experts, input\n"
    "        # projections) get SMs before the main stream's large MoE grids (clamped to the highest priority)\n"
    "        _aux_stream = torch.cuda.Stream(priority=-5)\n"
)
text = open(SITE + F).read()
assert text.count(old) == 1, "anchor"
entry = {
    "id": "aux-stream-priority",
    "default": False,
    "why": (
        "vLLM's global aux stream (shared experts; with aux-stream-proj also the GDN / QSA input projections) at the "
        "highest stream priority. With the routing glue gone (sm12x-direct-graph) the routed MoE's GEMM1 (4840 CTAs) "
        "started while the shared expert was still running and took every SM, so the shared expert's tail (down "
        "GEMM, gate GEMV, sigmoid, mul: ~17.6 us per layer) ran after the MoE, on the critical path. A high-priority "
        "aux stream gets SMs first as MoE CTAs retire."
    ),
    "file": F,
    "edits": [(old, new)],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'aux-stream-priority'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"aux-stream-priority written to {APPLY}")
