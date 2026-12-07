"""pr-59528: dummy rows (block table column 0 == 0, the null block) must not get QSA ring slots.

The first test is the PR's (tests/models/qwen4_exp/test_qsa_reference.py::
test_qsa_circular_buffer_metadata_keeps_only_each_requests_suffix, as on main): the Triton metadata builder with real
ring blocks 1 / 3 / 2, then an all-zero (dummy) block table -> all PAD. The second covers the torch slot mapping.
Fails on the stock runtime (block 0 is a valid ring), passes with pr-59528.

    cd /tmp && RT=$HOME/arc3/lord_runtime_topkfix GPU=2 ~/arc3/rt_env_job.sh python3 ~/arc3/fi071/port/topk_fix/test_qsa_null_block.py
"""
from types import SimpleNamespace

import torch

from vllm.models.qwen4_exp.common import qsa_cache
from vllm.models.qwen4_exp.common.qsa_cache import QSAMetadataBuilder

PAD = -1


def test_builder_null_block():
    device = torch.device("cuda")
    builder = QSAMetadataBuilder.__new__(QSAMetadataBuilder)
    builder.compress_ratio = 4
    builder.reorder_batch_threshold = 1
    builder.is_circular_buffer = True
    builder.kv_cache_spec = SimpleNamespace(block_size=4)
    builder.storage_block_size = 4
    builder.token_to_req_buffer = torch.empty(16, dtype=torch.int32, device=device)
    builder.slot_mapping_buffer = torch.empty(16, dtype=torch.int64, device=device)
    builder.logical_positions_buffer = torch.empty(16, dtype=torch.int64, device=device)
    builder.visible_blocks_buffer = torch.empty(16, dtype=torch.int32, device=device)
    builder.k_work_metadata_buffer = torch.empty(0, 2, dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 7, 13, 13], dtype=torch.int32, device=device)
    token_to_req = torch.tensor([0] * 7 + [1] * 6 + [0] * 3, device=device)
    block_table = torch.tensor([[1], [3], [2]], dtype=torch.int32, device=device)
    common = SimpleNamespace(
        num_actual_tokens=16,
        num_reqs=3,
        max_query_len=7,
        max_seq_len=11,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=torch.tensor([9, 11, 0], dtype=torch.int32, device=device),
        slot_mapping=torch.full((16,), -1, dtype=torch.int64, device=device),
        block_table_tensor=block_table,
        token_to_req_indices=lambda buffer: buffer.copy_(token_to_req),
    )
    got = builder.build(0, common).slot_mapping.tolist()
    expected = [-1, -1, -1, 5, 6, 7, 4, -1, -1, 15, 12, 13, 14, -1, -1, -1]
    assert got == expected, f"real rings: {got}"
    # A dummy batch puts every request on the null block, which owns no ring.
    block_table.zero_()
    got = builder.build(0, common).slot_mapping.tolist()
    assert got == [PAD] * 16, f"dummy batch writes the null block: {got}"


def test_torch_slot_mapping_null_block():
    bt = torch.tensor([[0], [2]], dtype=torch.int32)  # request 0 dummy (null block), request 1 owns ring block 2
    reqs = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    pos = torch.tensor([0, 1, 5, 6])
    slots = qsa_cache.circular_qsa_slot_mapping(bt, reqs, pos, 4)
    assert slots.tolist() == [PAD, PAD, 2 * 4 + 1, 2 * 4 + 2], slots.tolist()


if __name__ == "__main__":
    import inspect

    print("circular_qsa_slot_mapping", inspect.signature(qsa_cache.circular_qsa_slot_mapping))
    fails = 0
    for t in (test_builder_null_block, test_torch_slot_mapping_null_block):
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL {t.__name__}: {e}")
    raise SystemExit(fails)
