"""gen_gemm_patch.py APPLY_PY: the sm120-gemm-m128 runtime patch (on top of hc-mix-fused + arc3-sm120-fp8-gemm): the
overlay's SM120 BF16 projection plans and the HC mix fusion for decode rows 65-128 (17-32 sequences, MTP3), where
they fell back to cuBLAS / the unfused HC launches, plus 3 retuned M <= 64 plans (bench_sm120_gemm.py)."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = f"{HOME}/arc3/lord_runtime_intdev/usr/local/lib/python3.12/dist-packages/"
APPLY = sys.argv[1]
F = "vllm/models/qwen4_exp/nvidia/arc3_sm120_gemm.py"

edits = [
    (
        '    "mlp.gate": ((512, 2560), (32, 64, 16, 32)),\n'
        '    "mlp.shared_expert.gate_up_proj": ((1280, 2560), (64, 64, 8, 32)),\n'
        '    "mlp.shared_expert.down_proj": ((2560, 640), (32, 64, 1, 32)),\n'
        '    "self_attn.indexer.index_qk_proj": ((640, 2560), (32, 128, 8, 32)),\n'
        '    "linear_attn.in_proj_ba": ((96, 2560), (32, 64, 16, 32)),\n'
        "}\n",
        "    # arcagi3 runtime_patches sm120-gemm-m128: router / shared gate_up / indexer qk retuned at M = 56\n"
        "    # (4.4 -> 3.8, 5.6 -> 5.2, 4.7 -> 3.9 us)\n"
        '    "mlp.gate": ((512, 2560), (32, 64, 8, 64)),\n'
        '    "mlp.shared_expert.gate_up_proj": ((1280, 2560), (64, 64, 8, 64)),\n'
        '    "mlp.shared_expert.down_proj": ((2560, 640), (32, 64, 1, 32)),\n'
        '    "self_attn.indexer.index_qk_proj": ((640, 2560), (64, 64, 8, 32)),\n'
        '    "linear_attn.in_proj_ba": ((96, 2560), (32, 64, 16, 32)),\n'
        "}\n"
        "# arcagi3 runtime_patches sm120-gemm-m128: plans for M 65-128 (the MTP3 verify rows of 17-32\n"
        "# sequences), by weight shape; cuBLAS -> plan at M = 80 / 112 on the RTX PRO 6000 Max-Q (us): router\n"
        "# 6.2 / 6.3 -> 4.4 / 4.8, shared gate_up 7.4 / 9.0 -> 6.6 / 7.2, shared down 4.6 / 4.7 -> 4.0 / 4.4,\n"
        "# indexer qk 6.6 / 6.8 -> 4.8 / 5.1, HC down 8.5 / 9.0 -> 7.3 / 8.3, HC up 5.8 / 5.8 -> 5.2 / 5.5,\n"
        "# GDN ba 4.7 -> 3.0. The HC up plan keeps (64, 1, 64) for arc3_hc_mix.\n"
        "LARGE_ROWS = 128\n"
        "PROJECTIONS_LARGE = {\n"
        "    (336, 10240): (32, 64, 16, 128),\n"
        "    (10240, 320): (128, 64, 1, 64),\n"
        "    (512, 2560): (64, 64, 8, 64),\n"
        "    (1280, 2560): (64, 64, 4, 64),\n"
        "    (2560, 640): (32, 64, 1, 64),\n"
        "    (640, 2560): (64, 64, 8, 64),\n"
        "    (96, 2560): (32, 64, 16, 32),\n"
        "}\n"
        "\n"
        "\n"
        "def _arc3_rows_ok(rows: int) -> bool:\n"
        "    return rows in GEMM_ROWS or 64 < rows <= LARGE_ROWS\n"
        "\n"
        "\n"
        "def _arc3_plan_for(method, rows: int):\n"
        "    if rows > 64:\n"
        "        return PROJECTIONS_LARGE.get(method.arc3_shape, method.arc3_plan)\n"
        "    return method.arc3_plan\n",
    ),
    ("            and x.shape[0] in GEMM_ROWS\n", "            and _arc3_rows_ok(x.shape[0])\n"),
    (
        "            return run_gemm(x, weight, self.arc3_plan)\n",
        "            return run_gemm(x, weight, _arc3_plan_for(self, x.shape[0]))\n",
    ),
    (
        "    block_columns, block_inner, splits, block_rows = down_method.arc3_plan\n",
        "    block_columns, block_inner, splits, block_rows = _arc3_plan_for(down_method, xn.shape[0])\n",
    ),
    ("        or xn.shape[0] not in GEMM_ROWS\n", "        or not _arc3_rows_ok(xn.shape[0])\n"),
    (
        '        "ARC3 rc3 SM120 GEMM enabled for target M=40/44/48/52/56/64; ',
        '        "ARC3 rc3 SM120 GEMM enabled for target M=40/44/48/52/56/64 and 65-128 (sm120-gemm-m128); ',
    ),
]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fp8_edits.py")).read())
edits += FP8_EDITS
text = open(SITE + F).read()
for old, new in edits:
    c = text.count(old)
    if c != 1:
        sys.exit(f"{F}: old text occurs {c} times: {old[:80]!r}")
print("all anchors unique in the hc-mix-fused runtime")
entry = {
    "id": "sm120-gemm-m128",
    "default": False,
    "requires": ["hc-mix-fused", "arc3-sm120-fp8-gemm"],
    "why": (
        "The overlay's SM120 BF16 projection GEMMs (router, shared expert, indexer qk, GDN ba, HyperConnection "
        "down/up) and hc-mix-fused's HC tail only ran at M = 40-64 (MTP3 verify rows of <= 16 sequences); above "
        "that every projection fell back to cuBLAS and the unfused HC launches. Adds plans for M 65-128 (17-32 "
        "sequences; cuBLAS -> plan at M = 80 / 112: router 6.2 / 6.3 -> 4.4 / 4.8 us, shared gate_up 7.4 / 9.0 "
        "-> 6.6 / 7.2, indexer qk 6.6 / 6.8 -> 4.8 / 5.1, HC down 8.5 / 9.0 -> 7.3 / 8.3) and retunes 3 M <= 64 "
        "plans (router 4.4 -> 3.8, shared gate_up 5.6 -> 5.2, indexer qk 4.7 -> 3.9 us at M = 56). The FP8 "
        "projections (arc3-sm120-fp8-gemm) likewise get M 65-128 plans (cutlass -> plan at M = 80 / 112: GDN "
        "in_proj 32.2 / 33.2 -> ~25.8 / 27.2 us, QSA in_proj 28.5 / 29.4 -> ~23.5 / 24.5, out_proj 15.3 -> ~13 / "
        "14.6) and the output projection at M 33-64 a split-K plan (15.3 -> 10.4 us). Same math; "
        "the split counts change the fp32 summation order (outputs within BF16 rounding)."
    ),
    "files": [{"file": F, "edits": edits}],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'sm120-gemm-m128'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"sm120-gemm-m128 written to {APPLY}")
