"""gen_router_patch.py APPLY_PY: router-topk-any (on top of router-topk-triton) - the Triton router for any expert count
64-512 (pruned layers: 480 / 448; the logits padded to a power of two with -inf) and up to 128 rows (17-32 sequences)."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = f"{HOME}/arc3/lord_runtime_intdev/usr/local/lib/python3.12/dist-packages/"
APPLY = sys.argv[1]
F = "vllm/model_executor/layers/fused_moe/router/fused_topk_router.py"
edits = [
    (
        "        E: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, RENORM: tl.constexpr,\n"
        "        HAS_PAD: tl.constexpr,\n"
        "    ):\n"
        "        row = tl.program_id(0)\n"
        "        offs = tl.arange(0, E)\n"
        "        x = tl.load(logits_ptr + row * stride + offs).to(tl.float32)\n",
        "        E: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, RENORM: tl.constexpr,\n"
        "        HAS_PAD: tl.constexpr, EP: tl.constexpr,\n"
        "    ):\n"
        "        row = tl.program_id(0)\n"
        "        # arcagi3 runtime_patches router-topk-any: E experts in a power-of-two block, the rest -inf\n"
        "        offs = tl.arange(0, EP)\n"
        "        x = tl.load(\n"
        "            logits_ptr + row * stride + offs, mask=offs < E, other=float(\"-inf\")\n"
        "        ).to(tl.float32)\n",
    ),
    (
        "        and gating_output.shape[1] == 512\n"
        "        and 0 < gating_output.shape[0] <= 64\n",
        "        and 64 <= gating_output.shape[1] <= 512  # arcagi3 runtime_patches router-topk-any\n"
        "        and 0 < gating_output.shape[0] <= 128\n",
    ),
    (
        "            E=512, K=topk_indices.shape[1], KP=16, RENORM=bool(renormalize),\n"
        "            HAS_PAD=arc3_padding is not None, num_warps=4,\n",
        "            E=gating_output.shape[1], K=topk_indices.shape[1], KP=16, RENORM=bool(renormalize),\n"
        "            HAS_PAD=arc3_padding is not None, EP=1 << (gating_output.shape[1] - 1).bit_length(),\n"
        "            num_warps=4,\n",
    ),
]
text = open(SITE + F).read()
for old, new in edits:
    c = text.count(old)
    if c != 1:
        sys.exit(f"{F}: old text occurs {c} times: {old[:90]!r}")
print("all anchors unique in the router-topk-triton runtime")
entry = {
    "id": "router-topk-any",
    "default": False,
    "requires": ["router-topk-triton"],
    "why": (
        "router-topk-triton for any expert count 64-512 (expert-prune's 480 / 448-expert layers fell back to the CUDA "
        "op's generic path: decode step +1-1.6%) and up to 128 rows (the MTP3 verify rows of 17-32 sequences, which "
        "fell back to the 5.2 us CUDA op). Same selection: the logits are padded to a power of two with -inf."
    ),
    "files": [{"file": F, "edits": edits}],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'router-topk-any'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"router-topk-any written to {APPLY}")
