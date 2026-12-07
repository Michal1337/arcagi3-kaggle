"""gen_sm12x_direct_patch.py APPLY_PY: the sm12x-direct-graph patch - sm12x-moe runs the MoE kernel at the exact token
count only up to 64 rows; above, FlashInfer's runner pads to the next power of two (88 -> 128: three fills + three
cats, a fresh output and a copy back, ~11 us per layer on the critical path at 22 contexts). Every batch up to the
max CUDA graph capture size is padded by vLLM to a capture size (all warmed up, so compiled, before capture), so the
direct path is safe up to that size."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_gen/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
F = "vllm/model_executor/layers/fused_moe/experts/flashinfer_b12x_moe.py"
old1 = "        self._arc3_act_pack = MoEActivationPack\n"
new1 = old1 + (
    "        # arcagi3 runtime_patches sm12x-direct-graph: with mixed batches CUDA-graphed, every batch up to the\n"
    "        # max capture size is padded to a capture size (warmed up, so compiled, before capture)\n"
    "        from vllm.config import CUDAGraphMode, get_current_vllm_config\n"
    "\n"
    "        _cc = get_current_vllm_config().compilation_config\n"
    "        self._arc3_direct_max = 64\n"
    "        if _cc.cudagraph_mode is not None and _cc.cudagraph_mode.mixed_mode() != CUDAGraphMode.NONE:\n"
    "            self._arc3_direct_max = max(64, _cc.max_cudagraph_capture_size or 0)\n"
)
old2 = "                hidden_states.shape[0] <= 64\n"
new2 = "                hidden_states.shape[0] <= self._arc3_direct_max\n"
text = open(SITE + F).read()
assert text.count(old1) == 1 and text.count(old2) == 1, "anchors (needs sm12x-moe applied)"
entry = {
    "id": "sm12x-direct-graph",
    "default": False,
    "requires": ["sm12x-moe"],
    "why": (
        "sm12x-moe ran the MoE kernel at the exact token count only up to 64 rows; above, FlashInfer's runner pads "
        "to the next power of two (88 -> 128 at 22 contexts: three fills + three cats, a fresh output and a copy "
        "back, ~11 us per layer on the critical path). With mixed batches CUDA-graphed (FULL_AND_PIECEWISE) every "
        "batch up to max_cudagraph_capture_size is padded to a capture size, warmed up (so compiled) before "
        "capture, so the direct path is safe up to that size; larger (eager) batches keep the padded path."
    ),
    "file": F,
    "edits": [(old1, new1), (old2, new2)],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'sm12x-direct-graph'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"sm12x-direct-graph written to {APPLY}")
