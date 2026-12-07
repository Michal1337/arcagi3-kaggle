"""make_masks.py: expert-pruning masks from router_stats.pt - per target layer (0-47) the K coldest experts by router
mass -> ~/arc3/fi071/mask_k{K}.pt ({layer index: bool[512]}); plus an MTP-layer-only mask (layer 48)."""
import re

import torch

d = torch.load("/home/user/arc3/fi071/router_stats.pt")
for K, layers in ((32, "target"), (64, "target"), (128, "mtp")):
    masks = {}
    for name, buf in d.items():
        m = re.search(r"layers\.(\d+)\.mlp\.experts", name)
        if m is None:
            continue
        idx = int(m.group(1))
        if (layers == "mtp") != (idx == 48):
            continue
        mask = torch.zeros(512, dtype=torch.bool)
        mask[torch.argsort(buf[1])[:K]] = True
        masks[idx] = mask
    path = f"/home/user/arc3/fi071/mask_{layers}_k{K}.pt"
    torch.save(masks, path)
    print(path, len(masks), "layers")
