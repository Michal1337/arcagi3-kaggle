"""gen_qsa_null_block_patch.py APPLY_PY: the pr-59528 runtime patch (vllm#59528, merged 2026-10-08, after our base).

Block 0 is the null block, shared by every KV cache group and assumed to stay zero; the runners put rows that own no
state (dummy runs, CUDA-graph capture, padding rows) on block 0. The Qwen4 QSA circular ring addresses its page through
column 0 of the block table and kept every block `>= 0`, so dummy rows wrote their ring entries into the null block.
The PR requires `> 0` in both ring slot mappings (torch `circular_qsa_slot_mapping` and the Triton
`_build_qsa_metadata_kernel`): those tokens map to PAD, which the ring writers skip. Converted hunk by hunk; the PR's
GLM-5.3 kpool-tail hunks (vllm/v1/attention/backends/mla/indexer.py) are left out - not our model. Test:
test_qsa_null_block.py (the PR's builder test: an all-zero block table must give PAD everywhere).
"""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_fi071/usr/local/lib/python3.12/dist-packages/")
QSA = "vllm/models/qwen4_exp/common/qsa_cache.py"

EDITS = [
    (
        '''        physical_blocks = block_table[safe_requests, 0].long()
        valid &= physical_blocks >= 0
''',
        '''        physical_blocks = block_table[safe_requests, 0].long()
        # Dummy and padding requests own no ring and sit on the null block,
        # which must never be written.
        valid &= physical_blocks > 0
''',
    ),
    (
        '''            other=-1,
        )
        valid &= physical_block >= 0
        slot = physical_block * circular_buffer_size + (
''',
        '''            other=-1,
        )
        # Dummy and padding requests own no ring and sit on the null block.
        valid &= physical_block > 0
        slot = physical_block * circular_buffer_size + (
''',
    ),
]


def main(apply_py: str) -> None:
    stock = open(SITE + QSA).read()
    text = stock
    for old, new in EDITS:
        c = text.count(old)
        if c != 1:
            sys.exit(f"{QSA}: old text occurs {c} times: {old[:90]!r}")
        text = text.replace(old, new)
    for old, new in EDITS:
        assert text.count(new) == 1
        text = text.replace(new, old)
    assert text == stock
    print("anchors unique; the patch reverts to the stock file")
    entry = {
        "id": "pr-59528",
        "default": False,
        "why": (
            "vllm#59528 (merged 2026-10-08, after our e9757321 base): keep the Qwen4 QSA circular ring out of the null "
            "block. Block 0 is the shared null block; dummy / padding / graph-capture rows sit on it, and the ring "
            "slot mappings (torch circular_qsa_slot_mapping, Triton _build_qsa_metadata_kernel) kept block >= 0, so "
            "those rows wrote ring entries into block 0. Now > 0: their tokens map to PAD. Converted hunk by hunk (the "
            "PR's GLM-5.3 kpool-tail hunks in mla/indexer.py left out). Test: fi071/port/topk_fix/test_qsa_null_block.py."
        ),
        "files": [{"file": QSA, "edits": EDITS}],
    }
    s = open(apply_py).read()
    old_entry = re.compile(r"(?m)^    \{'id': 'pr-59528'.*\},\n")
    if old_entry.search(s):
        s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
    else:
        marker = "\n]\n\n\ndef patch_files("
        assert s.count(marker) == 1, "apply.py marker"
        s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
    open(apply_py, "w").write(s)
    print(f"pr-59528 written to {apply_py}")


if __name__ == "__main__":
    main(sys.argv[1])
