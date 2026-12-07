"""test_arcagi_tail.py: arcagi's decode_tail_patch on the real KV cache manager classes (CPU; the scheduler side only,
no worker), in its served mode (ARC_DECODE_TAIL_UNIT=128, disable_eagle_block_drop, no reply-token pins). Run on a
scratch runtime with arcagi's patches applied (recoverssm_pp, pp_align_snapshot, decode_tail, junction_pin):
  T1   a turn (prompt 5000, prompt tail 4992, a 400-token reply): the next turn continuing it exactly resumes at the
       reply's last tail; with ONE reply token different (a re-tokenization) at the prompt tail 4992 - its state and
       its attention entry must still be there (v1: the attention entry was removed -> resumed at 0);
  T2   pipeline parallelism (pp_size 2): a tail reached in the request's last step is not registered (a non-last
       stage may never write it); one reached earlier is, one allocation later;
  SETTLE  turn 2 resumes from turn 1's reply tail; once turn 2 registers its own first tail, turn 1's tail is at the
       front of the free queue (still cached);
  LEAD a target block is held only from the step that can reach it.
Run: RT=~/arc3/lord_runtime_arcagi2 GPU= rt_env_job.sh env ARC_DECODE_TAIL_UNIT=128 VLLM_ARC3_GDN_RECOVERSSM=1
     python3 test_arcagi_tail.py"""
import random
import sys

import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec
from vllm.v1.request import Request, RequestStatus

UNIT, BLOCK, NUM_BLOCKS, NUM_SPEC = 128, 2304, 600, 3
init_none_hash(sha256)
HASHER = get_request_block_hasher(UNIT, sha256)
FAILS: list[str] = []
LEAD_SEEN: list[int] = []


def check(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILS.append(what)


def make_manager(pp: int) -> KVCacheManager:
    attn = FullAttentionSpec(block_size=BLOCK, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
    gdn = MambaSpec(block_size=BLOCK, shapes=((3, 64), (4, 16, 16)), dtypes=(torch.bfloat16, torch.bfloat16),
                    mamba_cache_mode="align")
    ple = MambaSpec(block_size=BLOCK, shapes=((3, 32),), dtypes=(torch.bfloat16,), mamba_cache_mode="align")
    config = KVCacheConfig(num_blocks=NUM_BLOCKS, kv_cache_tensors=[], kv_cache_groups=[
        KVCacheGroupSpec(["qsa"], attn), KVCacheGroupSpec(["gdn.a"], gdn), KVCacheGroupSpec(["gdn.b"], gdn),
        KVCacheGroupSpec(["ple"], ple), KVCacheGroupSpec(["mtp"], attn, is_eagle_group=False)],
        prefix_cache_retention_interval=0)
    mgr = KVCacheManager(config, max_model_len=139264, scheduler_block_size=BLOCK, hash_block_size=UNIT,
                         enable_caching=True, use_eagle=False, num_prefill_lookahead=1)
    mgr._arc_pp = pp  # (the scheduler sets it from the parallel config every step)
    return mgr


def step(mgr):
    mgr.new_step_starts()
    _, retained = mgr.take_kv_cache_block_copies()
    mgr.block_pool.free_blocks(retained)
    mgr.take_arc_decode_tails()


def prefill(mgr, req) -> int:
    blocks, hit, _ = mgr.get_computed_blocks(req)
    prompt = req.num_tokens
    tail = prompt // UNIT * UNIT
    chunks = [tail - hit, prompt - tail] if tail > hit else [prompt - hit]
    first = True
    for n in chunks:
        step(mgr)
        assert mgr.allocate_slots(req, n, num_new_computed_tokens=hit if first else 0,
                                  new_computed_blocks=blocks if first else None,
                                  num_lookahead_tokens=NUM_SPEC) is not None
        req.status = RequestStatus.RUNNING
        req.num_computed_tokens += (hit if first else 0) + n
        first = False
    step(mgr)
    return hit


def decode(mgr, req, num_tokens, rng, tail_steps=None):
    """MTP steps (1 + NUM_SPEC scheduled, 1..4 accepted). tail_steps: the accepted counts of the last steps."""
    req.append_output_token_ids(rng.randrange(1000, 30000))
    produced = 1
    forced = list(tail_steps or [])
    while produced < num_tokens:
        step(mgr)
        assert mgr.allocate_slots(req, 1 + NUM_SPEC, num_lookahead_tokens=NUM_SPEC) is not None
        held = [m.__dict__.get("_arc_tail_blocks", {}).get(req.request_id) for m in mgr._arc_tail_managers()]
        if any(b is not None for b in held):
            LEAD_SEEN.append(mgr._arc_tail_pending[req.request_id] - req.num_computed_tokens)
        left = num_tokens - produced
        n = forced.pop(0) if forced and left <= sum(forced) + 4 else min(rng.randint(1, NUM_SPEC + 1), left)
        n = min(n, left)
        for _ in range(n):
            req.append_output_token_ids(rng.randrange(1000, 30000))
        req.num_computed_tokens += n
        produced += n
    step(mgr)


def finish(mgr, req):
    req.status = RequestStatus.FINISHED_STOPPED
    mgr.free(req)
    step(mgr)


def new_req(rid, tokens):
    return Request(rid, tokens, SamplingParams(max_tokens=20000), None, block_hasher=HASHER)


def hit_of(mgr, rid, tokens):
    _, hit, _ = mgr.get_computed_blocks(new_req(rid, tokens))
    return hit


def main() -> int:
    rng = random.Random(9)
    words = lambda n: [rng.randrange(1000, 30000) for _ in range(n)]  # noqa: E731

    print("== T1 (pp 1): the prompt-tail fallback")
    mgr = make_manager(1)
    x = new_req("x", words(5000))
    prefill(mgr, x)
    decode(mgr, x, 400, rng)
    reached = (x.num_tokens - 1) // UNIT * UNIT
    finish(mgr, x)
    check(hit_of(mgr, "x2", list(x.all_token_ids) + [7] * 150) == reached,
          f"exact continuation resumes at the reply's last boundary {reached}")
    toks = list(x.all_token_ids) + [7] * 150
    toks[5300] += 1
    h = hit_of(mgr, "x3", toks)
    check(h == 4992, f"one reply token re-tokenized: resumes at the prompt tail 4992 ({h})")
    check(LEAD_SEEN and max(LEAD_SEEN) <= 1 + NUM_SPEC,
          f"LEAD: a target is held only from the step that can reach it (max distance {max(LEAD_SEEN or [0])})")

    print("== BLOCK: a reply whose last boundary is a block end (2 x 2304)")
    mgr = make_manager(1)
    z = new_req("z", words(4600))
    prefill(mgr, z)
    decode(mgr, z, 60, rng)  # ends at ~4660: its last boundary is 4608 = 2 x BLOCK
    end = (z.num_tokens - 1) // UNIT * UNIT
    finish(mgr, z)
    h = hit_of(mgr, "z2", list(z.all_token_ids) + [7] * 150)
    check(end == 2 * BLOCK and h == end, f"the next turn resumes at the block-aligned reply end {end} ({h})")

    print("== T2 (pp 2): a tail reached in the last step")
    mgr = make_manager(2)
    y = new_req("y", words(5000))
    prefill(mgr, y)
    # the reply's last step crosses 5376 (prompt 5000 + reply; 5000 + 377 tokens = position 5376 reached last)
    decode(mgr, y, 378, rng, tail_steps=[3])
    last = (y.num_tokens - 1) // UNIT * UNIT
    finish(mgr, y)
    h = hit_of(mgr, "y2", list(y.all_token_ids) + [7] * 150)
    check(h < last and h == last - UNIT, f"pp 2: the last step's tail {last} is not registered; resumes at {h} "
                                          f"(the tail before it, {last - UNIT})")
    mgr = make_manager(1)
    y = new_req("y", list(y.all_token_ids[:5000]))
    prefill(mgr, y)
    rng2 = random.Random(9)
    decode(mgr, y, 378, rng2, tail_steps=[3])
    last1 = (y.num_tokens - 1) // UNIT * UNIT
    finish(mgr, y)
    check(hit_of(mgr, "y3", list(y.all_token_ids) + [7] * 150) == last1,
          f"pp 1: the same last-step tail is registered ({last1})")

    print("== SETTLE: turn 1's reply tail superseded by turn 2's own")
    mgr = make_manager(1)
    a = new_req("a", words(5000))
    prefill(mgr, a)
    decode(mgr, a, 300, rng)
    finish(mgr, a)
    pool = mgr.block_pool
    tails1 = {b: h for b, h in pool.__dict__.get("_arc_tail_ids", {}).items() if pool.blocks[b].block_hash == h}
    b = new_req("b", list(a.all_token_ids) + words(40))
    prefill(mgr, b)
    decode(mgr, b, 300, rng)
    queue = []
    blk = pool.free_block_queue.fake_free_list_head.next_free_block
    while blk is not None and blk.block_id >= 0:
        if blk.block_hash is not None:
            queue.append(blk.block_id)
        blk = blk.next_free_block
    # superseded: at the front of the free queue, so turn 2's next target allocations already reused them, while
    # older cached blocks (turn 1's released prompt-tail states) are still cached
    reused = {t for t, h in tails1.items() if pool.blocks[t].block_hash != h}
    front = set(queue[:len(tails1) - len(reused)])
    older_cached = [b2 for b2 in queue if pool.blocks[b2].block_hash_num_tokens == 4992]
    check(tails1 and set(tails1) <= reused | front and older_cached,
          f"turn 1's {len(tails1)} tail blocks went first ({len(reused)} reused by turn 2's targets, the rest at the "
          f"front) while older cached blocks stay ({len(older_cached)} prompt-tail states)")
    finish(mgr, b)
    print("PASS" if not FAILS else f"FAIL ({len(FAILS)})")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
