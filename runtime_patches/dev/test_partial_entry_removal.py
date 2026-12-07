"""test_partial_entry_removal.py: does registering a later partial prefix-cache entry on an attention block (as
arcagi's decode_tail_patch ATTN_TAIL_NEW does every decode step, via BlockPool.cache_partial_block) remove the block's
prompt-tail entry? And does decode-ckpt's extra key (BlockPool._insert_block_hash) keep it? Real KV manager classes
(test_decode_ckpt_sched.py's config), CPU. Run: RT=... GPU= rt_env_job.sh python3 test_partial_entry_removal.py"""
import os
import random
import sys

os.environ.setdefault("VLLM_ARC3_DECODE_CKPT", "128")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_decode_ckpt_sched as T  # noqa: E402

from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id  # noqa: E402


def setup():
    rng = random.Random(5)
    mgr = T.make_manager()
    sent: dict = {}
    req = T.make_request("x", [rng.randrange(1000, 30000) for _ in range(5000)])  # prompt tail 4992, block 2 (4608..)
    T.prefill(mgr, req, sent)
    T.decode(mgr, req, 400, sent, rng)  # reply crosses 5120 and 5248, same block
    attn = mgr.coordinator.single_type_managers[0]
    return mgr, req, attn


def cached(mgr, req, attn, pos) -> bool:
    h = make_block_hash_with_group_id(req.block_hashes[pos // T.UNIT - 1], attn.kv_cache_group_id)
    return mgr.block_pool.cached_block_hash_to_block.get_one_block(h) is not None if hasattr(
        mgr.block_pool.cached_block_hash_to_block, "get_one_block") else bool(
        mgr.block_pool.get_cached_block(req.block_hashes[pos // T.UNIT - 1], [attn.kv_cache_group_id]))


def main() -> int:
    T.DROP[0] = False
    tail = 5000 // T.UNIT * T.UNIT
    reply_boundary = (5000 + 400 - 1) // T.UNIT * T.UNIT

    mgr, req, attn = setup()
    block = attn.req_to_blocks["x"][tail // T.BLOCK]
    T.check(cached(mgr, req, attn, tail), f"before: the prompt tail {tail} has an attention entry")
    mgr.block_pool.cache_partial_block(request=req, block=block, num_tokens=reply_boundary,
                                       kv_cache_group_id=attn.kv_cache_group_id, block_size=attn.block_size)
    T.check(cached(mgr, req, attn, reply_boundary), f"arcagi way (cache_partial_block): reply entry {reply_boundary} added")
    T.check(not cached(mgr, req, attn, tail),
            f"arcagi way: the prompt-tail entry {tail} is REMOVED (no attention fallback at the prompt tail)")

    mgr, req, attn = setup()
    block = attn.req_to_blocks["x"][tail // T.BLOCK]
    h = make_block_hash_with_group_id(req.block_hashes[reply_boundary // T.UNIT - 1], attn.kv_cache_group_id)
    mgr.block_pool._insert_block_hash(h, block, num_tokens=reply_boundary)
    T.check(cached(mgr, req, attn, reply_boundary) and cached(mgr, req, attn, tail),
            f"decode-ckpt way (_insert_block_hash extra key): both {tail} and {reply_boundary} stay reachable")
    print("PASS" if not T.FAILS else f"FAIL: {T.FAILS}")
    return 1 if T.FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
