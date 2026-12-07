"""gen_mrope_patch.py APPLY_PY: the mrope-headroom patch (the idea of vllm#59853, merged 2026-10-10). MRotaryEmbedding
sizes its cos/sin cache for 4 x max_position_embeddings positions, headroom for Qwen-VL video position shifts. Flash-Next
uses it (rope_type default + mrope_section) with max_position_embeddings 262144 and rotary dim 64: a 256 MiB FP32 cache
(and its BF16 copy) for positions a text-only server never reaches (max_model_len <= 262144). With the patch the
factor is VLLM_ARC3_MROPE_FACTOR (default 1); the cache rows for positions below the size are computed the same way,
so outputs are unchanged. Upstream keeps 4 only with video pruning enabled."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_dbtest/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
F = "vllm/model_executor/layers/rotary_embedding/mrope.py"

old = (
    "        # In Qwen2.5-VL, the maximum index value is related to the duration of\n"
    "        # the input video. We enlarge max_position_embeddings to 4 times to get\n"
    "        # a larger the cos and sin cache.\n"
    "        self.cache_max_position_num = max_position_embeddings * 4\n"
)
new = (
    "        # In Qwen2.5-VL, the maximum index value is related to the duration of\n"
    "        # the input video. We enlarge max_position_embeddings to 4 times to get\n"
    "        # a larger the cos and sin cache.\n"
    "        # arcagi3 runtime_patches mrope-headroom: text-only serving never needs the video headroom\n"
    "        # (Flash-Next: 4 x 262144 positions x 64 = 256 MiB FP32); VLLM_ARC3_MROPE_FACTOR (default 1)\n"
    "        import os as _arc3_os\n"
    "\n"
    "        self.cache_max_position_num = max_position_embeddings * max(\n"
    "            1, int(_arc3_os.environ.get(\"VLLM_ARC3_MROPE_FACTOR\", \"1\") or 1)\n"
    "        )\n"
)
text = open(SITE + F).read()
assert text.count(old) == 1, f"anchor x{text.count(old)}"
entry = {
    "id": "mrope-headroom",
    "default": False,
    "why": (
        "vllm#59853's idea: MRotaryEmbedding's cos/sin cache covers 4 x max_position_embeddings positions (Qwen-VL video "
        "headroom): 256 MiB FP32 (+ its BF16 copy) for Flash-Next (262144 x 4 x rotary dim 64). Text-only serving "
        "never reaches past max_position_embeddings: factor VLLM_ARC3_MROPE_FACTOR (default 1). Outputs unchanged; "
        "the freed memory goes to the KV cache."
    ),
    "file": F,
    "edits": [(old, new)],
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'mrope-headroom'.*\},\n")
if old_entry.search(s):
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"mrope-headroom written to {APPLY}")
