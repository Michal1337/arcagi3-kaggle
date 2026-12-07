"""gen_prune_patch.py APPLY_PY: the expert-prune runtime patch - VLLM_ARC3_EXPERT_PRUNE=path to {layer index: bool[512],
True = pruned}: the listed MoE layers are built with only their kept experts (the block's config num_experts overridden
while it is constructed), the checkpoint's pruned experts are skipped and the kept ones renumbered 0..n-1, and the
router gate keeps only the kept experts' rows - the softmax / top-10 over the kept experts = the expert-mask semantics,
and the pruned experts' memory goes to the KV cache. Target layers 0-47; the MTP layer is 48 (checkpoint mtp.layers.0)."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = f"{HOME}/arc3/lord_runtime_fi071/usr/local/lib/python3.12/dist-packages/"
APPLY = sys.argv[1]
MODEL = "vllm/models/qwen4_exp/nvidia/model.py"
MTP = "vllm/models/qwen4_exp/nvidia/mtp.py"

HELPERS = '''def _arc3_prune_kept(layer_idx: int):
    """arcagi3 runtime_patches expert-prune: the kept expert ids (sorted) of a pruned MoE layer, else None.
    VLLM_ARC3_EXPERT_PRUNE: a torch file {layer: bool[512], True = pruned}, a JSON file or inline JSON text
    {"layer": [pruned expert ids]} (inline: no extra file, e.g. for a notebook)."""
    import json
    import os

    path = os.environ.get("VLLM_ARC3_EXPERT_PRUNE", "")
    if not path:
        return None
    if path not in _ARC3_PRUNE_MASKS:
        spec = path.strip()
        if spec.startswith("{") or spec.endswith(".json"):
            ids = json.loads(spec if spec.startswith("{") else open(spec).read())
            masks = {}
            for layer, pruned in ids.items():
                mask = torch.zeros(512, dtype=torch.bool)
                mask[torch.tensor(sorted(int(e) for e in pruned), dtype=torch.long)] = True
                masks[int(layer)] = mask
        else:
            masks = {int(k): v.bool() for k, v in torch.load(path).items()}
        _ARC3_PRUNE_MASKS[path] = masks
    mask = _ARC3_PRUNE_MASKS[path].get(int(layer_idx))
    return None if mask is None else (~mask).nonzero().flatten()


_ARC3_PRUNE_MASKS: dict = {}


def _arc3_prune_weights(weights, mtp_layer_offset: int | None = None):
    """arcagi3 runtime_patches expert-prune: drop the pruned experts' checkpoint tensors, renumber the kept experts
    0..n-1, keep the router gate's kept rows. mtp_layer_offset: the MTP model's checkpoint layer i is layer
    offset + i."""
    import os
    import re

    if not os.environ.get("VLLM_ARC3_EXPERT_PRUNE", ""):
        yield from weights
        return
    pattern = re.compile(r"layers\.(\d+)\.mlp\.(?:experts\.(\d+)\.|gate\.weight$)")
    tables: dict = {}
    for name, weight in weights:
        m = pattern.search(name)
        if m is None:
            yield name, weight
            continue
        layer = int(m.group(1))
        if mtp_layer_offset is not None and layer < mtp_layer_offset:
            layer += mtp_layer_offset
        kept = _arc3_prune_kept(layer)
        if kept is None:
            yield name, weight
            continue
        if m.group(2) is None:  # the router gate [num_experts, hidden]
            yield name, weight[kept.to(weight.device)]
            continue
        table = tables.get(layer)
        if table is None:
            table = tables[layer] = {int(e): i for i, e in enumerate(kept.tolist())}
        compact = table.get(int(m.group(2)))
        if compact is None:
            continue
        yield name[: m.start(2)] + str(compact) + name[m.end(2) :], weight


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):
'''
model_edits = [
    ("class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):\n", HELPERS),
    (
        "        super().__init__(vllm_config=vllm_config, prefix=prefix)\n"
        "        config = vllm_config.model_config.hf_text_config\n",
        "        # arcagi3 runtime_patches expert-prune: build a pruned layer with only its kept experts\n"
        "        import re as _re\n"
        "\n"
        "        _m = _re.search(r\"layers\.(\d+)\.mlp$\", prefix)\n"
        "        _kept = _arc3_prune_kept(int(_m.group(1))) if _m else None\n"
        "        _cfg = vllm_config.model_config.hf_text_config\n"
        "        _saved = _cfg.num_experts\n"
        "        if _kept is not None:\n"
        "            _cfg.num_experts = int(_kept.numel())\n"
        "        try:\n"
        "            super().__init__(vllm_config=vllm_config, prefix=prefix)\n"
        "        finally:\n"
        "            _cfg.num_experts = _saved\n"
        "        config = vllm_config.model_config.hf_text_config\n",
    ),
    (
        "    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n"
        "        weights = (\n"
        "            (\n"
        "                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),\n",
        "    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n"
        "        weights = _arc3_prune_weights(weights)  # arcagi3 runtime_patches expert-prune\n"
        "        weights = (\n"
        "            (\n"
        "                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),\n",
    ),
]
mtp_text = open(SITE + MTP).read()
i = mtp_text.index("    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n")
first = mtp_text[i:].split("\n", 2)
anchor = first[0] + "\n" + first[1] + "\n"
print("mtp load_weights anchor:", repr(anchor))
mtp_edits = [
    (
        anchor,
        "    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n"
        "        from .model import _arc3_prune_weights  # arcagi3 runtime_patches expert-prune\n"
        "\n"
        "        weights = _arc3_prune_weights(\n"
        "            weights,\n"
        "            mtp_layer_offset=getattr(self, \"mtp_start_layer_idx\", None)\n"
        "            or getattr(self.config, \"num_hidden_layers\", 48),\n"
        "        )\n"
        + first[1] + "\n",
    )
]
for path, edits in ((MODEL, model_edits), (MTP, mtp_edits)):
    text = open(SITE + path).read()
    for old, new in edits:
        c = text.count(old)
        if c != 1:
            sys.exit(f"{path}: old text occurs {c} times: {old[:90]!r}")
print("all anchors unique in the stock files")
entry = {
    "id": "expert-prune",
    "default": False,
    "why": (
        "Expert pruning for memory (VLLM_ARC3_EXPERT_PRUNE=path to {layer: bool[512]}, e.g. the 32 / 64 experts per "
        "layer with the least router mass on recorded harness traffic, ~/arc3/fi071/mask_target_k*.pt): the pruned "
        "layers are built with their kept experts only, the checkpoint's pruned experts are skipped, the router gate "
        "keeps the kept rows (softmax / top-10 over the kept experts), the freed memory goes to the KV cache "
        "(2.76 MB per expert per layer: 32 / layer = 4.2 GB). Drift test with the same masks (expert-mask): 32 / "
        "layer +0.06% perplexity vs the unpruned FP8 server (se 0.05%)."
    ),
    "files": [{"file": MODEL, "edits": model_edits}, {"file": MTP, "edits": mtp_edits}],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'expert-prune'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"expert-prune written to {APPLY}")
