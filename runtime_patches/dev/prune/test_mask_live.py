"""test_mask_live.py APPLY_PY: the dev-expert-mask-live helper (as applied on top of expert-mask) on CPU - three fake MoE
blocks, a mask file written, changed and removed; each time the gate biases must match it and FILE.applied must report
the file's mtime."""
import ast
import os
import re
import sys
import tempfile
import time

import torch

s = open(sys.argv[1]).read()
em = ast.literal_eval(re.search(r"(?m)^    (\{'id': 'expert-mask'.*\}),\n", s).group(1))
live = ast.literal_eval(re.search(r"(?m)^    (\{'id': 'dev-expert-mask-live'.*\}),\n", s).group(1))
helper = next(new for f in em["files"] for old, new in f["edits"] if "def _arc3_expert_mask(" in new)
old, new = live["edits"][0]
src = helper.replace(old, new).replace("class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):\n", "")
ns = {"torch": torch}
exec(compile(src, "helper", "exec"), ns)
d = tempfile.mkdtemp()
path = os.path.join(d, "live.json")
os.environ["VLLM_ARC3_EXPERT_MASK_LIVE"] = path


class Block:
    def __init__(self):
        self.gate = torch.nn.Linear(16, 512, bias=False)


blocks = {i: Block() for i in (0, 7, 48)}
for i, b in blocks.items():
    ns["_arc3_expert_mask"](b, f"model.layers.{i}.mlp" if i < 48 else f"mtp.layers.{i}.mlp")


def wait_applied(mt, timeout=10):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if open(path + ".applied").read().split()[0] == str(mt):
                return True
        except (OSError, IndexError):
            pass
        time.sleep(0.1)
    return False


def check(mask):
    for i, b in blocks.items():
        want = torch.zeros(512)
        if mask.get(i):
            want[mask[i]] = -3.0e4
        if not torch.equal(b.gate.bias.float(), want):
            return False
    return True


ok = True
for mask in ({0: [1, 2, 3], 48: [500]}, {7: list(range(100))}, None):
    if mask is None:
        os.remove(path)
        mt, mask = 0, {}
    else:
        with open(path + ".tmp", "w") as f:
            import json
            json.dump({str(k): v for k, v in mask.items()}, f)
        os.replace(path + ".tmp", path)
        mt = os.stat(path).st_mtime_ns
    applied = wait_applied(mt)
    good = applied and check(mask)
    if good and mask.get(7):  # the gate adds its bias: the masked experts never reach the top-10
        top = blocks[7].gate(torch.randn(4, 16)).topk(10, -1).indices
        good = not bool(torch.isin(top, torch.tensor(mask[7])).any())
    ok &= good
    print(f"mask {({k: len(v) for k, v in mask.items()})}: applied {applied}, biases (and top-10) match {good}")
print("PASS" if ok else "FAIL")
