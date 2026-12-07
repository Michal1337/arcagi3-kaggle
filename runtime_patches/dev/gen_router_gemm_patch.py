"""gen_router_gemm_patch.py APPLY_PY: the pruned-router-gemm runtime patch - with expert-prune the target layers' router
gate is [480, 2560], not the [512, 2560] of the overlay's SM120 GEMM plan table, so it silently fell back to cuBLAS
(an SM80 GEMM + split-K reduce: ~8.3 us at 88 rows vs ~4.4 us on the plan, on the critical path router -> top-k -> MoE,
48 layers per decode step). A pruned router (same input width, fewer rows) keeps the router's plans."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_gen/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
F = "vllm/models/qwen4_exp/nvidia/arc3_sm120_gemm.py"
old = (
    "        shape, plan = specification\n"
    "        if tuple(layer.weight.shape) != shape or layer.weight.dtype != torch.bfloat16:\n"
    "            continue\n"
)
new = (
    "        shape, plan = specification\n"
    "        # arcagi3 runtime_patches pruned-router-gemm: a pruned router (expert-prune: fewer experts, same input\n"
    "        # width) keeps the router's plans\n"
    "        if (\n"
    "            name == \"mlp.gate\"\n"
    "            and layer.weight.ndim == 2\n"
    "            and layer.weight.shape[1] == shape[1]\n"
    "            and 0 < layer.weight.shape[0] < shape[0]\n"
    "        ):\n"
    "            if shape in PROJECTIONS_LARGE:\n"
    "                PROJECTIONS_LARGE.setdefault(tuple(layer.weight.shape), PROJECTIONS_LARGE[shape])\n"
    "            shape = tuple(layer.weight.shape)\n"
    "        if tuple(layer.weight.shape) != shape or layer.weight.dtype != torch.bfloat16:\n"
    "            continue\n"
)
text = open(SITE + F).read()
assert text.count(old) == 1, f"anchor x{text.count(old)}"
assert "PROJECTIONS_LARGE" in text, "needs sm120-gemm-m128"
entry = {
    "id": "pruned-router-gemm",
    "default": False,
    "requires": ["sm120-gemm-m128", "expert-prune"],
    "why": (
        "With expert-prune the router gate is [480, 2560], not the [512, 2560] of the overlay's SM120 GEMM plans, so "
        "it fell back to cuBLAS (SM80 GEMM + split-K reduce, ~8.3 us at 88 rows vs ~4.4 us on the plan; on the "
        "critical path router -> top-k -> MoE, 48 layers per decode step). A pruned router keeps the router's plans."
    ),
    "file": F,
    "edits": [(old, new)],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'pruned-router-gemm'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"pruned-router-gemm written to {APPLY}")
