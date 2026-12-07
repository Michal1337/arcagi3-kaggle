"""test_mrope.py OUT.pt: Flash-Next's M-RoPE (get_rope with the checkpoint's rope parameters) on random q/k at random text
positions below 131072; saves the outputs and the cache size, or with two files compares them (mrope-headroom must
not change outputs). Run once per runtime, then: python3 test_mrope.py A.pt B.pt --compare."""
import json
import sys

import torch

if "--compare" in sys.argv:
    a, b = (torch.load(p) for p in sys.argv[1:3])
    same = all(torch.equal(a[k], b[k]) for k in ("q", "k"))
    print(f"cache rows {a['rows']} vs {b['rows']} ({(a['bytes'] - b['bytes']) / 2**20:.0f} MiB less); outputs "
          f"{'bit-identical' if same else 'DIFFER'}")
    sys.exit(0 if same else 1)

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding import get_rope

cfg = json.load(open("/home/user/arc3/models/hf-mixed-mtp-nvfp4/config.json"))
text = cfg.get("text_config", cfg)
with set_current_vllm_config(VllmConfig()):
    rope = get_rope(
        head_size=text["head_dim"],
        max_position=text["max_position_embeddings"],
        rope_parameters=dict(text["rope_parameters"]),
    ).cuda()
torch.manual_seed(0)
n = 4096
positions = torch.randint(0, 131072, (n,), device="cuda")
positions = positions.expand(3, n).contiguous()  # text: the same position in all three sections
q = torch.randn(n, 32 * text["head_dim"], device="cuda", dtype=torch.bfloat16)
k = torch.randn(n, 2 * text["head_dim"], device="cuda", dtype=torch.bfloat16)
q_out, k_out = rope.forward_native(positions, q.clone(), k.clone())
cache = rope.cos_sin_cache
torch.save({"q": q_out.cpu(), "k": k_out.cpu(), "rows": cache.shape[0], "bytes": cache.numel() * cache.element_size()},
           sys.argv[1])
print(type(rope).__name__, "cache", tuple(cache.shape), cache.dtype)
