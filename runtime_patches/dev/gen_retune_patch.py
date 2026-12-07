"""gen_retune_patch.py APPLY_PY: the qsa-fp8-retune runtime patch - _select_sm120_config's fp8 table re-measured at the
server's QSA row counts (tune_fp8_table*.py); checks the anchor in the stock file, writes the entry into APPLY_PY."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = f"{HOME}/arc3/lord_runtime_fi071/usr/local/lib/python3.12/dist-packages/"
APPLY = sys.argv[1]
OPS = "vllm/models/qwen4_exp/nvidia/ops/qsa.py"

old = (
    "    if is_fp8:\n"
    "        if base_programs > 2048:\n"
    "            return (32, 2, 1) if use_prefill_config else (64, 1, 2)\n"
    "        if base_programs <= 24:\n"
    "            return 64, 64, 8\n"
    "        if base_programs <= 32:\n"
    "            return 128, 8, 4\n"
    "        if base_programs <= 64:\n"
    "            return 64, 8, 4\n"
    "        if base_programs <= 128:\n"
    "            return 32, 4, 4\n"
    "        if base_programs <= 256:\n"
    "            return 128, 4, 4\n"
    "        if base_programs <= 512:\n"
    "            return 64, 4, 4\n"
    "        return 32, 2, 1\n"
)
new = (
    "    if is_fp8:\n"
    "        # arcagi3 runtime_patches qsa-fp8-retune: re-measured on the RTX PRO 6000 Max-Q at the server's row\n"
    "        # counts (MTP3: draft steps = seqs rows, verify = 4 x seqs; 2048 selected tokens, CUDA graphs). The\n"
    "        # 128-wide tiles were up to 2x slower: 14 rows 38 -> 18 us, 80 rows 136 -> 68 us, 112 rows\n"
    "        # 190 -> 122 us, 128 rows 202 -> 105 us; mid-size prefills -4%; 2048-row chunks as before\n"
    "        if base_programs > 2048:\n"
    "            return (32, 2, 1) if use_prefill_config else (64, 1, 2)\n"
    "        if base_programs <= 8:\n"
    "            return 64, 64, 8\n"
    "        if base_programs <= 16:\n"
    "            return 32, 32, 4\n"
    "        if base_programs <= 32:\n"
    "            return 32, 16, 4\n"
    "        if base_programs <= 64:\n"
    "            return 32, 8, 4\n"
    "        if base_programs <= 80:\n"
    "            return 64, 4, 4\n"
    "        if base_programs <= 112:\n"
    "            return 32, 8, 4\n"
    "        if base_programs <= 128:\n"
    "            return 32, 4, 4\n"
    "        if base_programs <= 160:\n"
    "            return 64, 2, 4\n"
    "        if base_programs <= 192:\n"
    "            return 32, 4, 4\n"
    "        if base_programs <= 256:\n"
    "            return 32, 2, 4\n"
    "        if base_programs <= 384:\n"
    "            return 32, 4, 1\n"
    "        if base_programs <= 512:\n"
    "            return 64, 4, 4\n"
    "        return 32, 1, 1\n"
)
text = open(SITE + OPS).read()
assert text.count(old) == 1, "anchor"
entry = {
    "id": "qsa-fp8-retune",
    "default": False,
    "why": (
        "The fp8 QSA sparse-attention read's sm_120 config table (block_n, splits, warps per base_programs = rows "
        "x kv heads) re-measured on the RTX PRO 6000 Max-Q at the row counts the server runs; the stock table's "
        "128-wide tiles were up to 2x slower: MTP draft steps at 14-16 sequences 38 -> 18 us, verify at 20 / 24 / "
        "28 sequences 136 -> 68, 170 -> 100, 190 -> 122 us, 128-row mixed batches 202 -> 105 us, 14 sequences "
        "53 -> 50 us, mid-size prefills -4%. Same kernel, only the split of the work changes (outputs equal up "
        "to the fp32 summation order of the split-K merge)."
    ),
    "files": [{"file": OPS, "edits": [(old, new)]}],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'qsa-fp8-retune'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"qsa-fp8-retune written to {APPLY}")
