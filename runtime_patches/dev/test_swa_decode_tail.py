"""test_swa_decode_tail.py: the swa-decode-tail patch on the real KV cache manager classes (CPU, no model). The served
DFlash shape: full attention (QSA layers), GDN and PLE mamba groups in align mode, and the drafter's sliding-window
group (window 2048), 2304-token blocks, a 128-token prefix-match unit, retention 0, the EAGLE drop disabled
(disable_eagle_block_drop), 1 + 3 drafts per step. With decode-ckpt + swa-fine-hits alone a finished request's next
turn hits only the prompt tail (the sliding-window group has no reply-end entry); with swa-decode-tail it hits the
reply's last 128 boundary, for random prompt / reply lengths (incl. replies longer than the window and boundaries on
a block edge), the next turn allocates from the hit and copies the tail, three turns chain, every block comes back.
A window that is not a multiple of the unit (2000) can lose its first block before the finish: registration skipped,
the next turn resumes at the prompt tail, nothing leaks.
Run inside a runtime with decode-ckpt, swa-fine-hits and swa-decode-tail:
RT=~/arc3/lord_runtime_dfltest GPU= rt_env_job.sh python3 /abs/path/test_swa_decode_tail.py"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("VLLM_ARC3_DECODE_CKPT", "128")

import torch

import test_decode_ckpt_sched as T
from vllm.v1.core import single_type_kv_cache_manager as stkm
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import RequestStatus

UNIT, BLOCK, NUM_SPEC, WINDOW = T.UNIT, T.BLOCK, T.NUM_SPEC, 2048
NUM_BLOCKS = 900
check = T.check


def make_manager(window: int = WINDOW, swa_block: int = BLOCK) -> KVCacheManager:
    attn = FullAttentionSpec(block_size=BLOCK, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
    swa = SlidingWindowSpec(
        block_size=swa_block, num_kv_heads=2, head_size=128, dtype=torch.bfloat16, sliding_window=window,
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
            KVCacheGroupSpec(["dflash"], swa),
        ],
        prefix_cache_retention_interval=0,
    )
    return KVCacheManager(
        config, max_model_len=139264, scheduler_block_size=BLOCK, hash_block_size=UNIT,
        enable_caching=True, use_eagle=False, num_prefill_lookahead=1,
    )


def free_ok(mgr: KVCacheManager, what: str) -> None:
    check(mgr.block_pool.get_num_free_blocks() == NUM_BLOCKS - 1, f"{what}: every block back in the pool")


def swa_manager(mgr: KVCacheManager):
    return next(m for m in mgr.coordinator.single_type_managers if isinstance(m, stkm.SlidingWindowManager))


def turn(mgr, rng, sent, prompt, reply_len, rid):
    req = T.make_request(rid, prompt)
    hit = T.prefill(mgr, req, sent)
    T.decode(mgr, req, reply_len, sent, rng)
    return req, hit


def sweep(window: int, cases: int, seed: int, swa_block: int = BLOCK) -> tuple[int, int, list[str]]:
    """Random single turns; returns (cases, reply-end hits, failure notes); every block must come back."""
    rng = random.Random(seed)
    hits, notes = 0, []
    for c in range(cases):
        mgr, sent = make_manager(window, swa_block), {}
        prompt_len = rng.randint(2500, 9000)
        prompt_len += prompt_len % UNIT == 0  # (T.prefill splits at the prompt tail: no empty last chunk)
        reply_len = rng.choice([rng.randint(150, 1400), rng.randint(1400, 7000)])
        req = T.one_turn(mgr, rng, sent, prompt_len, reply_len)
        T.finish(mgr, req)
        boundary = (req.num_tokens - 1) // UNIT * UNIT
        _, hit = T.next_turn_hit(mgr, req, "b", [rng.randrange(1000, 30000) for _ in range(300)])
        if hit == boundary:
            hits += 1
        else:
            notes.append(f"prompt {prompt_len} reply {reply_len}: hit {hit} vs boundary {boundary}")
            _, tail = T.expected(req, prompt_len)
            if hit != tail:
                notes.append(f"  ... and not the prompt tail {tail} either")
        if mgr.block_pool.get_num_free_blocks() != NUM_BLOCKS - 1:
            notes.append(f"prompt {prompt_len} reply {reply_len}: blocks missing from the pool")
    return cases, hits, notes


def main() -> int:
    T.DROP[0] = False  # the served DFlash config: disable_eagle_block_drop
    assert stkm.ARC3_DECODE_CKPT == UNIT
    rng = random.Random(1)

    print("== setup")
    mgr = make_manager()
    swa = swa_manager(mgr)
    check(mgr.coordinator.enable_partial_hash_hits, "fine-grained hits on with the sliding-window group")
    check(callable(getattr(swa, "arc3_register_decode_tail", None)), "the sliding-window manager registers tails")

    print("== without swa-decode-tail (the sliding-window group registers nothing): the prompt tail")
    method = stkm.SlidingWindowManager.arc3_register_decode_tail
    stkm.SlidingWindowManager.arc3_register_decode_tail = None
    try:
        mgr, sent = make_manager(), {}
        req = T.one_turn(mgr, rng, sent, 5000, 2500)
        T.finish(mgr, req)
        boundary, tail = T.expected(req, 5000)
        _, hit = T.next_turn_hit(mgr, req, "b", [7] * 300)
        check(hit == tail and boundary > tail, f"hit {hit} == prompt tail {tail} (reply end {boundary})")
    finally:
        stkm.SlidingWindowManager.arc3_register_decode_tail = method

    print("== next turn hits the reply end, allocates from the hit, copies the tail")
    for prompt_len, reply_len in ((5000, 900), (5000, 2500), (3000, 6500), (4000, 659)):
        mgr, sent = make_manager(), {}
        req = T.one_turn(mgr, rng, sent, prompt_len, reply_len)
        T.finish(mgr, req)
        boundary, tail = T.expected(req, prompt_len)
        edge = " (on a block edge)" if boundary % BLOCK == 0 else ""
        req2, hit = T.next_turn_hit(mgr, req, "b", [rng.randrange(1000, 30000) for _ in range(300)])
        check(hit == boundary, f"prompt {prompt_len} reply {reply_len}: hit {hit} == reply end {boundary}{edge}")
        swa = swa_manager(mgr)
        tail_block = None
        blocks, hit2, _ = mgr.get_computed_blocks(req2)
        swa_blocks = blocks.blocks[swa.kv_cache_group_id]
        if swa_blocks:
            tail_block = swa_blocks[-1].block_id
        out = mgr.allocate_slots(req2, req2.num_tokens - hit2, num_new_computed_tokens=hit2,
                                 new_computed_blocks=blocks, num_lookahead_tokens=NUM_SPEC)
        check(out is not None, "next turn allocates from the hit")
        copies, retained = mgr.take_kv_cache_block_copies()
        if boundary % BLOCK:
            check(tail_block in {c.src_block_id for c in copies}, "the sliding-window tail is copied (CoW)")
        mgr.block_pool.free_blocks(retained)
        req2.num_computed_tokens = req2.num_tokens
        req2.status = RequestStatus.RUNNING
        # the long next turn moves its window past the hit: the window blocks go back
        mgr.allocate_slots(req2, 1 + NUM_SPEC, num_lookahead_tokens=NUM_SPEC)
        req2.status = RequestStatus.FINISHED_ABORTED
        mgr.free(req2)
        free_ok(mgr, f"prompt {prompt_len} reply {reply_len}")

    print("== three turns: each resumes at the previous reply's end")
    mgr, sent = make_manager(), {}
    prompt = [rng.randrange(1000, 30000) for _ in range(4200)]
    req, _ = turn(mgr, rng, sent, prompt, 1800, "t1")
    T.finish(mgr, req)
    for t in (2, 3):
        boundary = (req.num_tokens - 1) // UNIT * UNIT
        nxt = list(req.all_token_ids) + [rng.randrange(1000, 30000) for _ in range(250)]
        req, hit = turn(mgr, rng, sent, nxt, rng.randint(600, 3000), f"t{t}")
        check(hit == boundary, f"turn {t}: hit {hit} == previous reply end {boundary}")
        T.finish(mgr, req)
    free_ok(mgr, "three turns")

    for swa_block in (BLOCK, 1152):  # 1152: the served drafter block (VLLM_ARC3_DFLASH_DRAFT_BLOCK)
        print(f"== random lengths, window {WINDOW} (a multiple of the unit), drafter block {swa_block}: "
              "every reply end reachable")
        n, hits, notes = sweep(WINDOW, 200, 7, swa_block)
        check(hits == n and not notes, f"{hits}/{n} reply-end hits, every block back")
        for note in notes[:5]:
            print("     ", note)
    print("== random lengths, window 2000: a freed window block skips the registration, prompt-tail fallback")
    n, hits, notes = sweep(2000, 200, 7)
    check(not [x for x in notes if "not the prompt tail" in x or "missing" in x],
          f"{hits}/{n} reply-end hits, the rest at the prompt tail, every block back")
    for note in notes[:3]:
        print("     ", note)

    print("FAILS:", len(T.FAILS)) if T.FAILS else print("ALL PASS")
    return 1 if T.FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
