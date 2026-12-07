"""gen_decode_retune_patch.py APPLY_PY: the decode-retune patch - bit-identical launch retunes for 65-128 decode rows
(17-32 contexts, MTP3), measured at 88 rows with cold weights: the router top-k on one warp (3.69 -> 2.87 us; the
reductions stay in-warp), the HyperConnection down GEMM with 4 stages (8.58 -> 8.26 us) and up-gate-mix on 32-column
tiles with 4 stages (7.69 -> 7.18 us), the FP8 input projections with the swapped MMA and 4 stages (16384x2560
31.5 -> 30.6 us, 13312x2560 27.7 -> 26.7 us). Identical outputs (bench_hcgemm.py, bench_fp8gemm.py, test_topk.py)."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_gen/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
TAG = "arcagi3 runtime_patches decode-retune"

TOPK = "vllm/model_executor/layers/fused_moe/router/fused_topk_router.py"
topk_old = (
    "            HAS_PAD=arc3_padding is not None, EP=1 << (gating_output.shape[1] - 1).bit_length(),\n"
    "            num_warps=4,\n"
)
topk_new = (
    "            HAS_PAD=arc3_padding is not None, EP=1 << (gating_output.shape[1] - 1).bit_length(),\n"
    f"            num_warps=1,  # {TAG}: in-warp reductions (3.69 -> 2.87 us at 88 rows)\n"
)

GEMM = "vllm/models/qwen4_exp/nvidia/arc3_sm120_gemm.py"
down_old = (
    "        block_inner,\n"
    "        splits,\n"
    "        num_warps=4,\n"
    "    )\n"
    "    down_out = torch.empty((rows, columns), device=xn.device, dtype=xn.dtype)\n"
)
down_new = (
    "        block_inner,\n"
    "        splits,\n"
    "        num_warps=4,\n"
    f"        num_stages=4 if rows > 64 else 3,  # {TAG}\n"
    "    )\n"
    "    down_out = torch.empty((rows, columns), device=xn.device, dtype=xn.dtype)\n"
)
up_old = (
    "    hc_up_gate_mix[(triton.cdiv(rows, 64), triton.cdiv(hc_dim, 16))](\n"
    "        lora,\n"
    "        up_weight,\n"
    "        xn,\n"
    "        block_input,\n"
    "        rows,\n"
    "        lora_rank,\n"
    "        hc_dim,\n"
    "        hc_count,\n"
    "        64,\n"
    "        16,\n"
    "        64,\n"
    "        tl.bfloat16,\n"
    "        num_warps=4,\n"
    "    )\n"
)
up_new = (
    f"    # {TAG}: 32-column tiles, 32-wide K chunks and 4 stages above 64 rows (the same MMA\n"
    "    # sequence along K: bit-identical)\n"
    "    up_columns, up_inner, up_stages = (32, 32, 4) if rows > 64 else (16, 64, 3)\n"
    "    hc_up_gate_mix[(triton.cdiv(rows, 64), triton.cdiv(hc_dim, up_columns))](\n"
    "        lora,\n"
    "        up_weight,\n"
    "        xn,\n"
    "        block_input,\n"
    "        rows,\n"
    "        lora_rank,\n"
    "        hc_dim,\n"
    "        hc_count,\n"
    "        64,\n"
    "        up_columns,\n"
    "        up_inner,\n"
    "        tl.bfloat16,\n"
    "        num_warps=4,\n"
    "        num_stages=up_stages,\n"
    "    )\n"
)
fp8_a_old = (
    "        (128, (128, 128, 1, 8, 3, 0, 128)),\n"
    "    ),\n"
    "    (13312, 2560): (\n"
)
fp8_a_new = (
    f"        (128, (128, 128, 1, 8, 4, 1, 128)),  # {TAG} (31.5 -> 30.6 us at 88 rows)\n"
    "    ),\n"
    "    (13312, 2560): (\n"
)
fp8_b_old = (
    "        (128, (128, 128, 1, 8, 3, 0, 128)),\n"
    "    ),\n"
    "    (2560, 6144): (\n"
)
fp8_b_new = (
    f"        (128, (128, 128, 1, 8, 4, 1, 128)),  # {TAG} (27.7 -> 26.7 us at 88 rows)\n"
    "    ),\n"
    "    (2560, 6144): (\n"
)
FILES = {TOPK: [(topk_old, topk_new)], GEMM: [(down_old, down_new), (up_old, up_new), (fp8_a_old, fp8_a_new),
                                              (fp8_b_old, fp8_b_new)]}
for f, edits in FILES.items():
    text = open(SITE + f).read()
    for i, (o, _) in enumerate(edits):
        assert text.count(o) == 1, f"{f} anchor {i} x{text.count(o)}"
entry = {
    "id": "decode-retune",
    "default": False,
    "requires": ["router-topk-triton", "hc-mix-fused", "sm120-gemm-m128"],
    "why": (
        "Bit-identical launch retunes for 65-128 decode rows (17-32 contexts with MTP3), measured at 88 rows with "
        "cold weights: the router top-k on one warp (3.69 -> 2.87 us: the ten max passes reduce in-warp), the "
        "HyperConnection down GEMM with 4 stages (8.58 -> 8.26 us) and up-gate-mix on 32-column tiles / 32-wide K "
        "chunks with 4 stages (7.69 -> 7.18 us), the FP8 input projections with the swapped MMA and 4 stages "
        "(16384x2560 31.5 -> 30.6 us, 13312x2560 27.7 -> 26.7 us). Identical outputs."
    ),
    "files": [{"file": f, "edits": e} for f, e in FILES.items()],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'decode-retune'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"decode-retune written to {APPLY}")
