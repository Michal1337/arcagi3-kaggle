"""gen_mask_live_patch.py APPLY_PY: add 'dev-expert-mask-live' to runtime_patches/apply.py - expert masking that can be
switched while the server runs (for KL sweeps over many masks without reloading the model).

VLLM_ARC3_EXPERT_MASK_LIVE=FILE: every MoE block's router gate (target layers 0-47 and the MTP layer 48) gets a bias
buffer; a daemon thread re-reads FILE whenever it changes ({"layer": [expert ids]} JSON: those experts masked, every other
expert of every layer unmasked; no FILE = nothing masked) and rewrites the buffers in place: -3e4 on the masked experts
(never in the top-10; the top-10 renormalizes over the rest - the routing a pruned layer has), then writes FILE.applied
("<FILE's mtime_ns> <experts masked>"). In place, so the captured CUDA graphs see every new mask; switch masks between
requests (wait for FILE.applied), not during one. The unpruned model only (expert-prune off): ids are original ids.
With a bias the router GEMM leaves the SM120 plan for F.linear (a few us per layer: fine for probes, not for serving).
Built on 'expert-mask' (requires it): its _arc3_expert_mask hook is split into the live path and the original static one
(VLLM_ARC3_EXPERT_MASK). The anchor is checked against the expert-mask entry already in APPLY_PY."""
import ast
import re
import sys

APPLY = sys.argv[1]
F = "vllm/models/qwen4_exp/nvidia/model.py"
OLD = "def _arc3_expert_mask(block, prefix: str) -> None:\n"
NEW = '''def _arc3_expert_mask(block, prefix: str) -> None:
    import os

    if os.environ.get("VLLM_ARC3_EXPERT_MASK_LIVE"):  # arcagi3 runtime_patches dev-expert-mask-live
        _arc3_expert_mask_live(block, prefix)
    else:
        _arc3_expert_mask_static(block, prefix)


_ARC3_LIVE_BIAS: dict = {}


def _arc3_expert_mask_live(block, prefix: str) -> None:
    """arcagi3 runtime_patches dev-expert-mask-live: VLLM_ARC3_EXPERT_MASK_LIVE=FILE - the block's router gate gets a bias
    buffer (zeros), registered for the mask thread, which rewrites it in place whenever FILE changes."""
    import os
    import re

    m = re.search(r"layers\\.(\\d+)\\.mlp$", prefix)
    if m is None:
        return
    gate = block.gate
    bias = torch.zeros(gate.weight.shape[0], dtype=gate.weight.dtype, device=gate.weight.device)
    del gate._parameters["bias"]
    gate.register_buffer("bias", bias, persistent=False)
    _ARC3_LIVE_BIAS[int(m.group(1))] = bias
    if len(_ARC3_LIVE_BIAS) == 1:
        _arc3_mask_live_thread(os.environ["VLLM_ARC3_EXPERT_MASK_LIVE"])


def _arc3_mask_live_load(path: str) -> dict:
    import json

    try:
        with open(path) as f:
            return {int(k): [int(x) for x in v] for k, v in json.load(f).items()}
    except FileNotFoundError:
        return {}


def _arc3_mask_live_apply(masks: dict) -> int:
    n = 0
    for layer, bias in list(_ARC3_LIVE_BIAS.items()):
        new = torch.zeros_like(bias)
        ids = [e for e in masks.get(layer, ()) if 0 <= e < new.shape[0]]
        if ids:
            new[torch.tensor(ids, device=new.device)] = -3.0e4
        bias.copy_(new)
        n += len(ids)
    return n


def _arc3_mask_live_thread(path: str) -> None:
    import os
    import threading
    import time

    def run():
        dev = next(iter(_ARC3_LIVE_BIAS.values())).device
        stream = None
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
            stream = torch.cuda.Stream(device=dev)
        last = None
        while True:
            try:
                mt = os.stat(path).st_mtime_ns if os.path.exists(path) else 0
                key = (mt, len(_ARC3_LIVE_BIAS))  # (re-applied as layers register during the model build)
                if key != last:
                    masks = _arc3_mask_live_load(path) if mt else {}
                    if stream is not None:
                        with torch.cuda.stream(stream):
                            n = _arc3_mask_live_apply(masks)
                        stream.synchronize()
                    else:
                        n = _arc3_mask_live_apply(masks)
                    last = key
                    with open(path + ".applied", "w") as f:
                        f.write(f"{mt} {n}\\n")
            except Exception:  # noqa: BLE001 -- dev tooling never breaks serving
                pass
            time.sleep(0.5)

    threading.Thread(target=run, daemon=True, name="arc3-mask-live").start()


def _arc3_expert_mask_static(block, prefix: str) -> None:
'''

s = open(APPLY).read()
m = re.search(r"(?m)^    (\{'id': 'expert-mask'.*\}),\n", s)
assert m, "expert-mask entry not found in apply.py (gen_mask_patch.py first)"
em = ast.literal_eval(m.group(1))
helper = next(new for f in em["files"] for old, new in f["edits"] if OLD in new)
assert helper.count(OLD) == 1, "expert-mask's helper anchor is not unique"
# (expert-mask's helper ends with the class line it is anchored on: check the code without it)
compile(helper.replace(OLD, NEW).replace("class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):\n", ""), "check", "exec")
entry = {
    "id": "dev-expert-mask-live",
    "default": False,
    "requires": ["expert-mask"],
    "why": "Dev only: VLLM_ARC3_EXPERT_MASK_LIVE=FILE - expert masking switched while the server runs: every MoE "
           "block's router gate gets a bias buffer that a thread rewrites in place (-3e4 on the experts FILE lists) "
           "whenever FILE ({layer: [ids]} JSON) changes, then writes FILE.applied. For KL sweeps over many pruning "
           "masks on one server (runtime_patches/dev/prune/tools/kl_sweep.py). Unpruned model only.",
    "file": F,
    "edits": [(OLD, NEW)],
}
s = re.sub(r"(?m)^    \{'id': 'dev-expert-mask-live'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"dev-expert-mask-live written to {APPLY}")
