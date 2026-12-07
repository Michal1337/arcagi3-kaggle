"""test_consumed_settle.py: decode-ckpt's VLLM_ARC3_DECODE_CKPT_SETTLE (when a copied decode-end tail is superseded),
on the real KV cache manager classes (CPU, test_decode_ckpt_sched.py's config, the served EAGLE-drop-off mode).
An older game z is cached first (the least recently used context on a busy server). Turn 1 finishes with a reply-end
checkpoint at R1; turn 2 resumes there (copies it) and finishes; then new work takes the hashless blocks and evicts
8 cached ones from the front of the free queue, and turn 3 looks up:
  - same unit: turn 2's new message stays in R1's prefix-match unit and its short reply crosses no unit boundary, so
    R1's states are its only resume point. SETTLE=1 keeps them behind z's context and turn 3 resumes at R1; SETTLE=0
    (demoted at the copy) evicts them and turn 3 falls back to nothing;
  - newer tail: turn 2's prompt tail lies past R1: R1's states are demoted before z's context right after turn 2's
    prefill, turn 3 resumes at turn 2's prompt tail;
  - registered: turn 2's reply crosses unit boundaries and registers its own checkpoint: R1's states demoted, turn 3
    resumes at turn 2's reply end.
Run inside a runtime with decode-ckpt applied: RT=... GPU= rt_env_job.sh python3 test_consumed_settle.py"""
import os
import random
import sys

os.environ.setdefault("VLLM_ARC3_DECODE_CKPT", "128")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_decode_ckpt_sched as T  # noqa: E402

from vllm.v1.core import single_type_kv_cache_manager as stkm  # noqa: E402


def run(case: str, settle: bool) -> None:
    print(f"case: {case}, SETTLE={int(settle)}")
    stkm.ARC3_DECODE_CKPT_SETTLE = settle
    rng = random.Random(7)
    mgr = T.make_manager()
    pool = mgr.block_pool
    sent: dict = {}
    words = lambda n: [rng.randrange(1000, 30000) for _ in range(n)]  # noqa: E731
    z = T.make_request("z", words(30000))
    T.prefill(mgr, z, sent)
    T.decode(mgr, z, 200, sent, rng)
    z_ids = T.all_block_ids(mgr, z)
    T.finish(mgr, z)
    T.step(mgr, sent)
    z_cached = {b: pool.blocks[b].block_hash for b in z_ids if pool.blocks[b].block_hash is not None}
    z_tails = set(pool.arc3_decode_tails)

    def sides(blocks) -> tuple[int, int]:
        """How many of blocks are queued before / behind every still-cached block of z."""
        cached = [b for b in T.free_queue_ids(mgr) if pool.blocks[b].block_hash is not None]
        at = {b: i for i, b in enumerate(cached)}
        z_at = [at[b] for b, h in z_cached.items() if b in at and pool.blocks[b].block_hash == h]
        return (sum(1 for b in blocks if at.get(b, 1 << 30) < min(z_at)),
                sum(1 for b in blocks if max(z_at) < at.get(b, -1)))

    prompt1 = words(9000)
    reply1 = 300 + (20 - len(prompt1) - 300) % 128  # turn 1 ends 19 tokens past its last unit boundary
    x1 = T.make_request("x1", prompt1)
    T.prefill(mgr, x1, sent)
    T.decode(mgr, x1, reply1, sent, rng)
    T.finish(mgr, x1)
    T.step(mgr, sent)
    r1 = (x1.num_tokens - 1) // T.UNIT * T.UNIT
    dcbs = {b.block_id for b in pool.blocks if b.block_hash is not None and b.block_id in pool.arc3_decode_tails - z_tails}
    T.check(len(dcbs) == 3, f"turn 1 registered its reply-end states at {r1} (3 mamba groups)")

    msg = 40 if case != "newer tail" else 400
    x2, hit = T.next_turn_hit(mgr, x1, "x2", words(msg))
    T.check(hit == r1, f"turn 2 resumes at R1 ({hit})")
    T.prefill(mgr, x2, sent)
    if case == "newer tail" and settle:
        T.step(mgr, sent)
        mgr.allocate_slots(x2, 1 + T.NUM_SPEC, num_lookahead_tokens=T.NUM_SPEC)  # the next step's settle check
        T.check(sides(dcbs)[0] == 3, "right after turn 2's prefill (prompt tail past R1), R1's states are demoted")
    T.decode(mgr, x2, 50 if case != "registered" else 600, sent, rng)
    T.finish(mgr, x2)
    T.step(mgr, sent)
    tail2 = x2.num_prompt_tokens // T.UNIT * T.UNIT
    r2 = (x2.num_tokens - 1) // T.UNIT * T.UNIT
    before_z, after_z = sides(dcbs)
    if case == "same unit":
        T.check(tail2 == r1 and r2 == r1, f"turn 2 left no newer resume point (tail {tail2}, reply end {r2})")
        if settle:
            T.check(after_z == 3, f"R1's states are kept behind the older game's context ({after_z}/3)")
    else:
        T.check(before_z == 3, f"R1's states are superseded: evicted before the older game's context ({before_z}/3)")
    hashless = sum(1 for b in T.free_queue_ids(mgr) if pool.blocks[b].block_hash is None)
    pool.get_new_blocks(hashless + 8)  # KV pressure
    _, hit3 = T.next_turn_hit(mgr, x2, "x3", words(40))
    want = {"same unit": r1, "newer tail": tail2, "registered": r2}[case]
    if settle:
        T.check(hit3 == want, f"turn 3 resumes at {want} under pressure ({hit3})")
    else:
        T.check(hit3 < want, f"SETTLE=0 (demoted at the copy): turn 3 loses R1 under pressure ({hit3} < {want})")


def main() -> int:
    T.DROP[0] = False  # the served config: disable_eagle_block_drop
    assert stkm.ARC3_DECODE_CKPT_EVICT_FIRST
    for case in ("same unit", "newer tail", "registered"):
        run(case, True)
    run("same unit", False)
    print("PASS" if not T.FAILS else f"FAIL: {T.FAILS}")
    return 1 if T.FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
