"""test_decode_ckpt_sched.py: the decode-ckpt patch's scheduler side on the real KV cache manager classes (CPU, no
model). A hybrid config shaped like the served one: full attention (QSA layers) plus the MTP draft layer as an EAGLE
group, GDN and PLE mamba groups in align mode, 2304-token blocks, a 128-token prefix-match unit, retention 0. A
request is prefilled (stopping at the prompt-tail checkpoint as the scheduler does), decoded in MTP-sized steps
(1 + 3 drafts, 1-4 accepted) and finished; the next turn (all its tokens + a new message) must hit at the reply's
last 128 boundary with decode-ckpt, at the prompt tail without. Also: the in-flight margin, aborts, a lookahead
token mismatch, preemption, a separate draft group, released prompt tails, a 3-turn chain, block accounting.
Run inside the test runtime: RT=~/arc3/lord_runtime_dctest GPU= rt_env_job.sh python3 test_decode_ckpt_sched.py"""
import os
import random
import sys

os.environ.setdefault("VLLM_ARC3_DECODE_CKPT", "128")

import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import single_type_kv_cache_manager as stkm
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.request import Request, RequestStatus

UNIT, BLOCK, NUM_BLOCKS, NUM_SPEC = 128, 2304, 600, 3
init_none_hash(sha256)
HASHER = get_request_block_hasher(UNIT, sha256)
FAILS: list[str] = []
# the EAGLE/MTP trailing-unit drop (the served config disables it: speculative-config disable_eagle_block_drop)
DROP = [True]


def check(cond: bool, what: str) -> None:
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILS.append(what)


def make_manager(separate_draft: bool = False) -> KVCacheManager:
    attn = FullAttentionSpec(block_size=BLOCK, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
    draft = (
        FullAttentionSpec(block_size=BLOCK, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
        if separate_draft
        else attn
    )
    gdn = MambaSpec(
        block_size=BLOCK, shapes=((3, 64), (4, 16, 16)), dtypes=(torch.bfloat16, torch.bfloat16),
        mamba_cache_mode="align",
    )
    ple = MambaSpec(block_size=BLOCK, shapes=((3, 32),), dtypes=(torch.bfloat16,), mamba_cache_mode="align")
    config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["qsa"], attn),
            KVCacheGroupSpec(["gdn.a"], gdn),
            KVCacheGroupSpec(["gdn.b"], gdn),
            KVCacheGroupSpec(["ple"], ple),
            KVCacheGroupSpec(["mtp"], draft, is_eagle_group=DROP[0]),
        ],
        prefix_cache_retention_interval=0,
    )
    return KVCacheManager(
        config, max_model_len=139264, scheduler_block_size=BLOCK, hash_block_size=UNIT,
        enable_caching=True, use_eagle=DROP[0], num_prefill_lookahead=1,
    )


def make_request(rid: str, tokens: list[int]) -> Request:
    return Request(rid, list(tokens), SamplingParams(max_tokens=20000), None, block_hasher=HASHER)


def step(mgr: KVCacheManager, sent: dict) -> None:
    """A scheduler step boundary: the previous step's CoW copies ran (synchronous execution), their retained blocks
    go back; the decode-checkpoint blocks allocated since go to the worker."""
    mgr.new_step_starts()
    _, retained = mgr.take_kv_cache_block_copies()
    mgr.block_pool.free_blocks(retained)
    assign = mgr.arc3_take_dcb_assignments()
    if assign:
        sent.update(assign)


def prefill(mgr: KVCacheManager, req: Request, sent: dict) -> int:
    """Admit with the prefix-cache hit; stop at the prompt-tail checkpoint (as the scheduler does), then the rest."""
    blocks, hit, _ = mgr.get_computed_blocks(req)
    prompt = req.num_tokens
    tail = max(prompt // UNIT * UNIT - (UNIT if DROP[0] else 0), 0)
    chunks = [tail - hit, prompt - tail] if tail > hit else [prompt - hit]
    first = True
    for n in chunks:
        step(mgr, sent)
        out = mgr.allocate_slots(
            req, n, num_new_computed_tokens=hit if first else 0, new_computed_blocks=blocks if first else None,
            num_lookahead_tokens=NUM_SPEC,
        )
        assert out is not None, "prefill allocation failed"
        req.status = RequestStatus.RUNNING
        req.num_computed_tokens += (hit if first else 0) + n
        first = False
    step(mgr, sent)
    return hit


def decode(mgr: KVCacheManager, req: Request, num_tokens: int, sent: dict, rng: random.Random,
           vocab=range(1000, 30000)) -> None:
    """MTP steps: schedule 1 + NUM_SPEC tokens, accept 1..NUM_SPEC+1 of them."""
    req.append_output_token_ids(rng.choice(vocab))  # the token sampled at the end of prefill
    produced = 1
    while produced < num_tokens:
        step(mgr, sent)
        out = mgr.allocate_slots(req, 1 + NUM_SPEC, num_lookahead_tokens=NUM_SPEC)
        assert out is not None, "decode allocation failed"
        n = min(rng.randint(1, NUM_SPEC + 1), num_tokens - produced)
        for _ in range(n):
            req.append_output_token_ids(rng.choice(vocab))
        req.num_computed_tokens += n
        produced += n


def finish(mgr: KVCacheManager, req: Request, status=RequestStatus.FINISHED_STOPPED) -> None:
    req.status = status
    mgr.free(req)


def next_turn_hit(mgr: KVCacheManager, prev: Request, rid: str, extra: list[int]) -> tuple[Request, int]:
    req = make_request(rid, list(prev.all_token_ids) + extra)
    _, hit, _ = mgr.get_computed_blocks(req)
    return req, hit


def expected(prev: Request, prompt_len: int) -> tuple[int, int]:
    end = prev.num_tokens - 1
    return end // UNIT * UNIT, prompt_len // UNIT * UNIT - (UNIT if DROP[0] else 0)  # decode boundary, prompt tail


def one_turn(mgr, rng, sent, prompt_len, reply_len, rid="a"):
    prompt = [rng.randrange(1000, 30000) for _ in range(prompt_len)]
    req = make_request(rid, prompt)
    prefill(mgr, req, sent)
    decode(mgr, req, reply_len, sent, rng)
    return req


def free_ok(mgr: KVCacheManager, what: str) -> None:
    check(mgr.block_pool.get_num_free_blocks() == NUM_BLOCKS - 1, f"{what}: every block back in the pool")


def free_queue_ids(mgr: KVCacheManager) -> list[int]:
    """The free queue front to back (the order blocks are reused / evicted in)."""
    out, block = [], mgr.block_pool.free_block_queue.fake_free_list_head.next_free_block
    while block is not None and block.block_id >= 0:
        out.append(block.block_id)
        block = block.next_free_block
    return out


def all_block_ids(mgr: KVCacheManager, req: Request) -> set[int]:
    return {b for group in mgr.get_block_ids(req.request_id) for b in group if b > 0}


def eviction_order_case(seed: int, evict_first: bool, take: int | None = None, x_margin: bool = False) -> dict:
    """Game X finishes a turn and waits between turns (its context cached); game Y runs two turns (the 2nd resumes
    from the 1st's decode tail, both release their prompt tails) and finishes. Then new work takes `take` blocks from
    the free queue (default: every block queued in front of X's first block). Same seed -> same token streams.
    x_margin: X's reply ends within the in-flight margin - no decode tail, its released prompt tail is its resume
    point."""
    stkm.ARC3_DECODE_CKPT_EVICT_FIRST = evict_first
    rng = random.Random(seed)
    mgr, sent = make_manager(), {}
    x = one_turn(mgr, rng, sent, 9000, reply_len_for(rng, 9000, x_margin), rid="x")
    finish(mgr, x, RequestStatus.FINISHED_LENGTH_CAPPED if x_margin else RequestStatus.FINISHED_STOPPED)
    x_boundary, x_tail = expected(x, 9000)
    if x_margin:
        x_boundary = x_tail
    y = one_turn(mgr, rng, sent, 5000, reply_len_for(rng, 5000, False), rid="y1")
    y1_dcb = {m._arc3_dcb["y1"].block_id for m in mgr.coordinator.single_type_managers
              if hasattr(m, "_arc3_dcb") and "y1" in m._arc3_dcb}
    finish(mgr, y)
    # the decode-tail states by their cache entry (a block id may be reused for other data meanwhile)
    y1_dcb = {b: mgr.block_pool.blocks[b].block_hash for b in y1_dcb}
    y2 = make_request("y2", list(y.all_token_ids) + [rng.randrange(1000, 30000) for _ in range(300)])
    y2_hit = prefill(mgr, y2, sent)
    decode(mgr, y2, reply_len_for(rng, y2.num_tokens, False), sent, rng)
    finish(mgr, y2)
    step(mgr, sent)  # the copies ran: their retained endpoints go back
    # the blocks X's next turn resumes from (its own superseded prompt tail may go first: it is not among them)
    x2 = make_request("x2", list(x.all_token_ids) + [7] * 200)
    x_blocks = {b for group in mgr.get_computed_blocks(x2)[0].get_block_ids() for b in group if b > 0}
    order = free_queue_ids(mgr)
    first_x = min(order.index(b) for b in x_blocks if b in order)
    taken = mgr.block_pool.get_new_blocks(first_x if take is None else take)
    _, hit = mgr.get_computed_blocks(make_request("x2", list(x.all_token_ids) + [7] * 200))[:2]
    mgr.block_pool.free_blocks(taken)
    stkm.ARC3_DECODE_CKPT_EVICT_FIRST = True
    # Y's consumed decode-tail states either went first already (reused by Y's own later allocations) or wait in
    # front of X's context; none may sit behind it
    return {"hit": hit, "x_boundary": x_boundary, "first_x": first_x, "y2_hit": y2_hit, "y_boundary": expected(y, 5000)[0],
            "y1_dcb_behind": sum(order.index(b) > first_x for b, h in y1_dcb.items()
                                 if b in order and h is not None and mgr.block_pool.blocks[b].block_hash == h),
            "y1_dcb": len(y1_dcb)}


def reply_len_for(rng, prompt_len, margin_hit: bool) -> int:
    """A reply length whose end is (not) within the in-flight margin before a 128 boundary."""
    while True:
        n = rng.randint(700, 1400)
        end = prompt_len + n - 1
        if ((end + stkm.ARC3_DECODE_CKPT_MARGIN) // UNIT != end // UNIT) == margin_hit:
            return n


def main() -> int:
    rng = random.Random(0)
    assert stkm.ARC3_DECODE_CKPT == UNIT

    for separate in (False, True):
        print(f"== next turn hits the reply end (separate draft group: {separate})")
        mgr, sent = make_manager(separate), {}
        req = one_turn(mgr, rng, sent, 5000, reply_len_for(rng, 5000, False))
        check("a" in sent and len(sent["a"]) == 3, "decode-checkpoint blocks sent for the 3 mamba groups")
        dcb_ids = {m.kv_cache_group_id: m._arc3_dcb["a"].block_id for m in mgr.coordinator.single_type_managers
                   if hasattr(m, "_arc3_dcb") and "a" in m._arc3_dcb}
        check(dcb_ids == sent.get("a"), "sent ids are the managers' blocks")
        finish(mgr, req)
        boundary, tail = expected(req, 5000)
        req2, hit = next_turn_hit(mgr, req, "b", [rng.randrange(1000, 30000) for _ in range(300)])
        check(hit == boundary, f"hit {hit} == reply-end boundary {boundary} (prompt tail {tail})")
        blocks, hit2, _ = mgr.get_computed_blocks(req2)
        out = mgr.allocate_slots(req2, req2.num_tokens - hit2, num_new_computed_tokens=hit2,
                                 new_computed_blocks=blocks, num_lookahead_tokens=NUM_SPEC)
        check(out is not None, "next turn allocates from the hit")
        copies, retained = mgr.take_kv_cache_block_copies()
        src = {c.src_block_id for c in copies}
        check(set(dcb_ids.values()) <= src, "the decode-checkpoint blocks are copied (CoW) for the next turn")
        mgr.block_pool.free_blocks(retained)
        req2.status = RequestStatus.FINISHED_ABORTED
        mgr.free(req2)
        free_ok(mgr, "two turns")

    print("== decode-ckpt off: the next turn hits the prompt tail")
    stkm.ARC3_DECODE_CKPT = 0
    mgr, sent = make_manager(), {}
    req = one_turn(mgr, rng, sent, 5000, 900)
    check(not sent, "no decode-checkpoint blocks")
    finish(mgr, req)
    _, tail = expected(req, 5000)
    _, hit = next_turn_hit(mgr, req, "b", [7] * 300)
    check(hit == tail, f"hit {hit} == prompt tail {tail}")
    stkm.ARC3_DECODE_CKPT = UNIT

    print("== a boundary within 8 tokens after the reply end: stopped -> decode tail (stop-aware commit), "
          "length-capped -> prompt tail")
    mgr, sent = make_manager(), {}
    req = one_turn(mgr, rng, sent, 5000, reply_len_for(rng, 5000, True))
    finish(mgr, req)
    boundary, tail = expected(req, 5000)
    _, hit = next_turn_hit(mgr, req, "b", [7] * 300)
    check(hit == boundary, f"stopped: hit {hit} == reply-end boundary {boundary}")
    free_ok(mgr, "margin")
    mgr, sent = make_manager(), {}
    req = one_turn(mgr, rng, sent, 5000, reply_len_for(rng, 5000, True))
    finish(mgr, req, RequestStatus.FINISHED_LENGTH_CAPPED)
    _, tail = expected(req, 5000)
    _, hit = next_turn_hit(mgr, req, "b", [7] * 300)
    check(hit == tail, f"length-capped: hit {hit} == prompt tail {tail}")

    print("== aborted request: no decode tail")
    mgr, sent = make_manager(), {}
    req = one_turn(mgr, rng, sent, 5000, reply_len_for(rng, 5000, False))
    finish(mgr, req, RequestStatus.FINISHED_ABORTED)
    _, tail = expected(req, 5000)
    _, hit = next_turn_hit(mgr, req, "b", [7] * 300)
    check(hit == tail, f"hit {hit} == prompt tail {tail}")

    print("== length-capped request: decode tail")
    mgr, sent = make_manager(), {}
    req = one_turn(mgr, rng, sent, 5000, reply_len_for(rng, 5000, False))
    finish(mgr, req, RequestStatus.FINISHED_LENGTH_CAPPED)
    boundary, _ = expected(req, 5000)
    _, hit = next_turn_hit(mgr, req, "b", [7] * 300)
    check(hit == boundary, f"hit {hit} == reply-end boundary {boundary}")

    print("== lookahead mismatch: the next turn differs right at the boundary -> one unit down, prompt tail")
    mgr, sent = make_manager(), {}
    req = one_turn(mgr, rng, sent, 5000, reply_len_for(rng, 5000, False))
    finish(mgr, req)
    boundary, tail = expected(req, 5000)
    tokens = list(req.all_token_ids)[:boundary] + [50] + [7] * 400
    req2 = make_request("b", tokens)
    _, hit = mgr.get_computed_blocks(req2)[:2]
    check(hit == tail, f"hit {hit} == prompt tail {tail} (not {boundary})")

    print("== reply shorter than a unit past the prompt: no decode tail, prompt tail")
    mgr, sent = make_manager(), {}
    req = one_turn(mgr, rng, sent, 5000, 40)
    finish(mgr, req)
    boundary, tail = expected(req, 5000)
    _, hit = next_turn_hit(mgr, req, "b", [7] * 300)
    check(hit == (boundary if boundary > 5000 else tail), f"hit {hit} (boundary {boundary}, prompt tail {tail})")

    print("== preemption frees the decode-checkpoint block")
    mgr, sent = make_manager(), {}
    req = one_turn(mgr, rng, sent, 5000, 600)
    req.status = RequestStatus.PREEMPTED
    mgr.free(req)
    check(all("a" not in getattr(m, "_arc3_dcb", {}) for m in mgr.coordinator.single_type_managers),
          "no decode-checkpoint block left")
    free_ok(mgr, "preempted")

    print("== released prompt tails (VLLM_ARC3_DECODE_CKPT_RELEASE_TAIL=1)")
    stkm.ARC3_DECODE_CKPT_RELEASE_TAIL = True
    mgr, sent = make_manager(), {}
    req = one_turn(mgr, rng, sent, 5000, reply_len_for(rng, 5000, False))
    mambas = [m for m in mgr.coordinator.single_type_managers if hasattr(m, "_arc3_dcb")]
    check(all("a" not in m._retained_tail_blocks and "a" not in m._retained_state_block_idx for m in mambas),
          "no retained prompt-tail state during the decode")
    used = NUM_BLOCKS - 1 - mgr.block_pool.get_num_free_blocks()
    finish(mgr, req)
    boundary, tail = expected(req, 5000)
    _, hit = next_turn_hit(mgr, req, "b", [7] * 300)
    check(hit == boundary, f"hit {hit} == reply-end boundary {boundary} ({used} blocks in use at the end)")
    stkm.ARC3_DECODE_CKPT_RELEASE_TAIL = False

    print("== KV blocks held by one decoding request: off / on / on + released prompt tail")
    used = {}
    for name, unit, release in (("off", 0, False), ("on", UNIT, False), ("on+release", UNIT, True)):
        stkm.ARC3_DECODE_CKPT, stkm.ARC3_DECODE_CKPT_RELEASE_TAIL = unit, release
        mgr, sent = make_manager(), {}
        req = one_turn(mgr, random.Random(5), sent, 5000, 1000)
        step(mgr, sent)
        used[name] = NUM_BLOCKS - 1 - mgr.block_pool.get_num_free_blocks()
        finish(mgr, req)
    stkm.ARC3_DECODE_CKPT, stkm.ARC3_DECODE_CKPT_RELEASE_TAIL = UNIT, False
    print(f"  blocks in use: {used}")
    check(used["on"] == used["off"] + 3, "decode-ckpt holds one extra block per mamba group (3)")
    check(used["on+release"] == used["off"], "with the prompt tail released: no extra blocks")

    print("== three turns: each resumes at the previous reply's end")
    mgr, sent = make_manager(), {}
    req = one_turn(mgr, rng, sent, 3000, reply_len_for(rng, 3000, False))
    for turn in range(2):
        finish(mgr, req)
        boundary, _ = expected(req, req.num_prompt_tokens)
        nxt = make_request(f"t{turn}", list(req.all_token_ids) + [rng.randrange(1000, 30000) for _ in range(250)])
        hit = prefill(mgr, nxt, sent)
        check(hit == boundary, f"turn {turn + 2}: hit {hit} == previous reply end {boundary}")
        copies, retained = mgr.take_kv_cache_block_copies()
        mgr.block_pool.free_blocks(retained)
        decode(mgr, nxt, reply_len_for(rng, nxt.num_tokens, False), sent, rng)
        req = nxt
    finish(mgr, req)
    free_ok(mgr, "three turns")

    print("== served config: MTP trailing-unit drop disabled, prompt tails released (the defaults)")
    DROP[0] = False
    stkm.ARC3_DECODE_CKPT_RELEASE_TAIL = True
    mgr, sent = make_manager(), {}
    req = one_turn(mgr, rng, sent, 3000, reply_len_for(rng, 3000, False))
    for turn in range(3):
        finish(mgr, req)
        boundary, tail = expected(req, req.num_prompt_tokens)
        nxt = make_request(f"d{turn}", list(req.all_token_ids) + [rng.randrange(1000, 30000) for _ in range(250)])
        hit = prefill(mgr, nxt, sent)
        check(hit == boundary, f"turn {turn + 2}: hit {hit} == previous reply end {boundary} (prompt tail {tail})")
        decode(mgr, nxt, reply_len_for(rng, nxt.num_tokens, False), sent, rng)
        req = nxt
    finish(mgr, req)
    step(mgr, sent)
    free_ok(mgr, "served config, four turns")
    mgr, sent = make_manager(), {}
    req = one_turn(mgr, rng, sent, 5000, reply_len_for(rng, 5000, True))
    finish(mgr, req, RequestStatus.FINISHED_LENGTH_CAPPED)
    _, tail = expected(req, 5000)
    _, hit = next_turn_hit(mgr, req, "b", [7] * 300)
    check(hit == tail, f"length-capped within the margin -> the released prompt tail serves: hit {hit} == {tail}")

    print("== a released prompt tail keeps its place until a next turn resumes from the decode tail")
    stkm.ARC3_DECODE_CKPT_EVICT_FIRST = True
    mgr, sent = make_manager(), {}
    req = one_turn(mgr, rng, sent, 5000, reply_len_for(rng, 5000, False), rid="p1")
    released = [(b, h) for m in mgr.coordinator.single_type_managers for b, h in getattr(m, "_arc3_released", {}).get("p1", [])]
    finish(mgr, req)
    order = free_queue_ids(mgr)
    front = set(order[:8])
    check(len(released) == 3 and not any(b.block_id in front for b, _ in released),
          f"after the turn: its {len(released)} released prompt-tail states are not at the front")
    nxt = make_request("p2", list(req.all_token_ids) + [rng.randrange(1000, 30000) for _ in range(250)])
    hit = prefill(mgr, nxt, sent)
    boundary, _ = expected(req, 5000)
    check(hit == boundary, f"the next turn resumed at {hit} (reply end {boundary})")
    decode(mgr, nxt, reply_len_for(rng, nxt.num_tokens, False), sent, rng)
    finish(mgr, nxt)
    step(mgr, sent)
    cached = [b for b in free_queue_ids(mgr) if mgr.block_pool.blocks[b].block_hash is not None]
    check(all(b.block_id in set(cached[:16]) for b, h in released if b.block_hash == h),
          "once that turn left its own decode tail, the superseded prompt-tail states went to the front")

    print("== eviction order (served config): superseded states go before a waiting game's context")
    on = eviction_order_case(11, True)
    off = eviction_order_case(11, False, take=on["first_x"])
    check(on["y2_hit"] == on["y_boundary"], f"game Y's 2nd turn resumed at Y's reply end ({on['y2_hit']})")
    check(on["y1_dcb"] == 3 and on["y1_dcb_behind"] == 0 and off["y1_dcb_behind"] == 3,
          f"Y's consumed decode-tail states queued behind X's context: {on['y1_dcb_behind']}/3 with evict-first, "
          f"{off['y1_dcb_behind']}/3 without")
    check(on["hit"] == on["x_boundary"],
          f"evict-first: new work takes the {on['first_x']} blocks queued before X; X still resumes at {on['hit']}")
    check(off["first_x"] < on["first_x"],
          f"evict-first off: {off['first_x']} blocks queued before X (on: {on['first_x']})")
    check(off["hit"] < off["x_boundary"],
          f"evict-first off: the same {on['first_x']} blocks evict part of X's context (hit {off['hit']} < "
          f"{off['x_boundary']})")
    margin = eviction_order_case(11, True, x_margin=True)
    check(margin["hit"] == margin["x_boundary"] and margin["first_x"] >= off["first_x"],
          f"X without a decode tail (length cap within the margin): its released prompt tail is not demoted - "
          f"{margin['first_x']} blocks queued before it (LRU baseline {off['first_x']}), X resumes at {margin['hit']}")
    DROP[0] = True

    print("PASS" if not FAILS else f"FAIL ({len(FAILS)})")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
