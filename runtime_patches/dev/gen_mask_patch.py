"""gen_mask_patch.py APPLY_PY: the expert-mask runtime patch (experimental: expert-pruning drift tests) -
VLLM_ARC3_EXPERT_MASK=path to torch.save({layer index: BoolTensor[512], True = pruned}); each listed MoE block's router
gate gets a bias buffer of -3e4 on the pruned experts (never in the top-10; the top-10 renormalizes over the rest)."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = f"{HOME}/arc3/lord_runtime_fi071/usr/local/lib/python3.12/dist-packages/"
APPLY = sys.argv[1]
F = "vllm/models/qwen4_exp/nvidia/model.py"
HELPER = '''def _arc3_expert_mask(block, prefix: str) -> None:
    """arcagi3 runtime_patches expert-mask: VLLM_ARC3_EXPERT_MASK=path to {layer index: bool[512], True = pruned}.
    The block's router gate (a ReplicatedLinear without bias) gets a non-persistent bias buffer of -3e4 on the
    pruned experts, so they never enter the top-k and the kept experts' weights renormalize - pruning semantics
    without touching the expert weights (the drift test before freeing their memory)."""
    import os
    import re

    path = os.environ.get("VLLM_ARC3_EXPERT_MASK", "")
    m = re.search(r"layers\.(\d+)\.mlp$", prefix)
    if not path or m is None:
        return
    masks = _arc3_expert_masks(path)
    mask = masks.get(int(m.group(1)))
    if mask is None:
        return
    gate = block.gate
    bias = torch.zeros(gate.weight.shape[0], dtype=gate.weight.dtype, device=gate.weight.device)
    bias[mask.to(bias.device)] = -3.0e4
    del gate._parameters["bias"]
    gate.register_buffer("bias", bias, persistent=False)


_ARC3_EXPERT_MASKS: dict = {}


def _arc3_expert_masks(path: str) -> dict:
    if path not in _ARC3_EXPERT_MASKS:
        _ARC3_EXPERT_MASKS[path] = {int(k): v.bool() for k, v in torch.load(path).items()}
    return _ARC3_EXPERT_MASKS[path]


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):
'''
edits = [
    ("class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):\n", HELPER),
    (
        "        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)\n",
        "        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)\n"
        "        _arc3_expert_mask(self, prefix)  # arcagi3 runtime_patches expert-mask\n",
    ),
]
text = open(SITE + F).read()
for old, new in edits:
    c = text.count(old)
    if c != 1:
        sys.exit(f"{F}: old text occurs {c} times: {old[:80]!r}")
print("all anchors unique in the stock model.py")
entry = {
    "id": "expert-mask",
    "default": False,
    "why": (
        "(Experimental, for expert-pruning tests.) VLLM_ARC3_EXPERT_MASK=path to {layer index: bool[512]}: the "
        "listed MoE blocks (target layers 0-47, the MTP layer 48) never route to the masked experts (router gate "
        "bias -3e4; the top-10 renormalizes over the kept experts). Measures the drift / MTP acceptance of pruning "
        "cold experts before their memory is freed."
    ),
    "files": [{"file": F, "edits": edits}],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'expert-mask'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"expert-mask written to {APPLY}")
