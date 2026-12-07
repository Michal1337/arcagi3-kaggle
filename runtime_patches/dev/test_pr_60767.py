"""test_pr_60767.py: the pr-60767 gather kernel (GPU, a few seconds). Random block-table rows for three groups (full
attention, kernel block 64; a state group, kernel block = block; a sliding-window group, reach 2047, kernel block
16), random first scheduled positions, padded rows. With num_computed_tokens the sliding-window group's entries wholly
below first_pos - reach point at the first entry in reach, every other entry and group is copied unchanged, padded
rows are zero; without it everything is copied (the stock gather). Then BlockTables is built with
sliding_window_reach to check the constructor wiring.
Run: RT=~/arc3/lord_runtime_swatest GPU=<idle gpu> rt_env_job.sh python3 /abs/path/test_pr_60767.py"""
import random
import sys

import torch

from vllm.v1.worker.gpu.block_table import BlockTables, _gather_block_tables_kernel

FAILS = []


def check(cond: bool, what: str) -> None:
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILS.append(what)


def ptrs(ts):
    return torch.tensor([t.data_ptr() for t in ts], dtype=torch.uint64, device="cuda")


def run(mask: bool, seed: int) -> None:
    rng = random.Random(seed)
    block, kbs, reach = 2304, [64, 2304, 16], [0, 0, 2047]
    max_reqs, max_blocks, rows, padded = 24, 64, 19, 22
    widths = [max_blocks * (block // k) for k in kbs]
    src = [torch.randint(1, 10**6, (max_reqs, w), dtype=torch.int32, device="cuda") for w in widths]
    dst = [torch.full((max_reqs, w), -7, dtype=torch.int32, device="cuda") for w in widths]
    num_blocks = torch.zeros(3, max_reqs, dtype=torch.int32, device="cuda")
    num_computed = torch.zeros(max_reqs, dtype=torch.int32, device="cuda")
    idx = rng.sample(range(max_reqs), rows)
    for r in range(max_reqs):
        tokens = rng.randint(1, max_blocks * block - 1)
        first = rng.choice([rng.randint(0, tokens), max(tokens - rng.randint(1, 600), 0), rng.randint(0, 3000)])
        num_computed[r] = min(first, tokens)
        for g in range(3):
            num_blocks[g, r] = -(-tokens // kbs[g])
    reach_t = torch.tensor(reach, dtype=torch.int32, device="cuda")
    kbs_t = torch.tensor(kbs, dtype=torch.int32, device="cuda")
    _gather_block_tables_kernel[(3, padded)](
        torch.tensor(idx, dtype=torch.int32, device="cuda"),
        ptrs(src), ptrs(dst),
        torch.tensor([t.stride(0) for t in src], dtype=torch.int64, device="cuda"),
        num_blocks, num_blocks.stride(0), rows,
        num_computed if mask else reach_t, reach_t, kbs_t,
        MASK_SLIDING_WINDOW=mask, BLOCK_SIZE=1024,
    )
    torch.cuda.synchronize()
    ok = True
    replaced = 0
    for g in range(3):
        for b in range(padded):
            out = dst[g][b]
            if b >= rows:
                ok &= bool((out == 0).all())
                continue
            r = idx[b]
            n = int(num_blocks[g, r])
            want = src[g][r, :n].clone()
            if mask and reach[g]:
                k = min(max(int(num_computed[r]) - reach[g], 0) // kbs[g], max(n - 1, 0))
                want[:k] = src[g][r, k]
                replaced += k
            ok &= bool((out[:n] == want).all()) and bool((out[n:] == -7).all())
    check(ok, f"mask {mask} seed {seed}: rows match the reference ({replaced} entries redirected)")


def main() -> int:
    print("== gather kernel")
    for seed in range(4):
        run(False, seed)
        run(True, seed)
    print("== BlockTables wiring")
    bt = BlockTables(
        block_sizes=[2304, 2304], max_num_reqs=8, max_num_batched_tokens=256, max_num_blocks_per_group=[8, 8],
        device=torch.device("cuda"), kernel_block_sizes=[64, 16], sliding_window_reach=[0, 2047],
    )
    check(bt.has_sliding_window_groups and bt.sliding_window_reach.tolist() == [0, 2047], "reach per group")
    out = bt.gather_block_tables(torch.arange(4, dtype=torch.int32, device="cuda"), num_reqs_padded=4,
                                 num_computed_tokens=torch.zeros(8, dtype=torch.int32, device="cuda"))
    check(len(out) == 2, "gather with num_computed_tokens runs")
    bt2 = BlockTables(
        block_sizes=[2304], max_num_reqs=8, max_num_batched_tokens=256, max_num_blocks_per_group=[8],
        device=torch.device("cuda"), kernel_block_sizes=[16],
    )
    check(not bt2.has_sliding_window_groups, "default: no sliding-window groups")
    bt2.gather_block_tables(torch.arange(2, dtype=torch.int32, device="cuda"), num_reqs_padded=2)
    print("ALL PASS" if not FAILS else f"FAILS: {len(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
