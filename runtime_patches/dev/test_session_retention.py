"""test_session_retention.py: the session-retention patch on the real KV cache manager classes (CPU,
test_decode_ckpt_sched.py's config, served mode):
  1. a tagged game's resume context survives pressure that takes every unprotected free block (untagged: evicted,
     the control), and its next turn still resumes at its decode boundary;
  2. protected blocks go only when nothing else is free, least recently used first (counted);
  3. a running request's released prompt-tail states are protected until it finishes, then belong to its session;
  4. arc_release drops a game's protection and puts its blocks at the front of the free queue; another game keeps its
     protection; the idle timeout drops the rest; every block back in the pool.
Run: RT=... GPU= rt_env_job.sh python3 test_session_retention.py"""
import os
import random
import sys

os.environ.setdefault("VLLM_ARC3_DECODE_CKPT", "128")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_decode_ckpt_sched as T  # noqa: E402


def tag(req, **xargs):
    req.sampling_params.extra_args = xargs
    return req


def game(mgr, rng, sent, rid, prompt_len, reply_len, **xargs):
    req = tag(T.make_request(rid, [rng.randrange(1000, 30000) for _ in range(prompt_len)]), **xargs)
    T.prefill(mgr, req, sent)
    T.decode(mgr, req, reply_len, sent, rng)
    T.finish(mgr, req)
    return req


def pressure(mgr, extra=0):
    """Take every free block except the protected ones (+ extra), then give them back uncached."""
    pool = mgr.block_pool
    n = pool.get_num_free_blocks() - len(pool.arc3_protected) + extra
    blocks = pool.get_new_blocks(n)
    pool.free_blocks(blocks)
    return n


def case(tagged: bool) -> tuple[int, int, object]:
    rng = random.Random(5)
    sent: dict = {}
    mgr = T.make_manager()
    g = game(mgr, rng, sent, "g1", 1500, 400, **({"arc_session": "g1"} if tagged else {}))
    for i in range(3):  # finished later: newer in the LRU queue
        game(mgr, rng, sent, f"z{i}", 1200, 200)
    pressure(mgr)
    _, hit = T.next_turn_hit(mgr, g, "g1b", [rng.randrange(1000, 30000) for _ in range(50)])
    return hit, T.expected(g, 1500)[0], mgr


def main() -> int:
    T.DROP[0] = False
    print("== 1. a live game's context survives the pressure")
    hit, boundary, mgr = case(tagged=False)
    T.check(hit < boundary, f"control (untagged): evicted, hit {hit} < decode boundary {boundary}")
    hit, boundary, mgr = case(tagged=True)
    pool = mgr.block_pool
    T.check(hit == boundary, f"tagged: hit {hit} == decode boundary {boundary}")
    T.check(pool.arc3_protected_evictions == 0, "no protected block evicted")

    print("== 2. protected blocks only when nothing else is free, LRU first")
    rng = random.Random(6)
    sent: dict = {}
    mgr = T.make_manager()
    pool = mgr.block_pool
    g1 = game(mgr, rng, sent, "g1", 1500, 400, arc_session="g1")
    g2 = game(mgr, rng, sent, "g2", 1500, 400, arc_session="g2")
    g1_ids = {b.block_id for b, _ in pool.arc3_sessions["g1"][1]}
    g2_ids = {b.block_id for b, _ in pool.arc3_sessions["g2"][1]}
    T.check(bool(g1_ids) and bool(g2_ids) and not g1_ids & g2_ids, f"records {len(g1_ids)} / {len(g2_ids)} blocks")
    pressure(mgr, extra=1)
    T.check(pool.arc3_protected_evictions == 1, "one more than the unprotected: one protected evicted")
    T.check(len(g1_ids - set(pool.arc3_protected)) == 1 and g2_ids <= set(pool.arc3_protected),
            "it was the least recently used game's (g1), g2 untouched")
    _, hit2 = T.next_turn_hit(mgr, g2, "g2b", [5] * 50)
    T.check(hit2 == T.expected(g2, 1500)[0], f"g2 resumes at its decode boundary ({hit2})")

    print("== 3. running requests' released prompt-tail states")
    req = tag(T.make_request("g3", [rng.randrange(1000, 30000) for _ in range(1500)]), arc_session="g3")
    T.prefill(mgr, req, sent)
    T.decode(mgr, req, 600, sent, rng)
    released = [p for m in mgr.coordinator.single_type_managers for p in getattr(m, "_arc3_released", {}).get("g3", ())]
    run = pool.arc3_running_protected.get("g3", [])
    T.check(bool(released) and {b.block_id for b, _ in released} == {b.block_id for b, _ in run},
            f"released prompt-tail states protected while running ({len(run)})")
    T.check(all(b.ref_cnt == 0 and b.block_id in pool.arc3_protected for b, _ in run), "free, cached, protected")
    T.finish(mgr, req)
    T.check("g3" not in pool.arc3_running_protected, "running protection ends at the finish")
    rec = {b.block_id for b, _ in pool.arc3_sessions["g3"][1]}
    T.check({b.block_id for b, _ in run} <= rec, "the prompt-tail states are in the session's record")

    print("== 4. release, idle timeout")
    rel = tag(T.make_request("g2r", [7] * 20), arc_session="g2", arc_release=1)
    T.prefill(mgr, rel, sent)
    T.decode(mgr, rel, 1, sent, rng)
    T.finish(mgr, rel)
    T.check("g2" not in pool.arc3_sessions and not g2_ids & set(pool.arc3_protected), "g2 released")
    # (uncached free blocks - the release request's own - may precede them: they hold nothing)
    front = [i for i in T.free_queue_ids(mgr) if pool.blocks[i].block_hash is not None][: len(g2_ids)]
    T.check(set(front) == g2_ids, "its blocks are the first cached ones in the free queue")
    T.check(all(pool.blocks[i].block_hash is not None for i in g2_ids), "still cached")
    T.check("g1" in pool.arc3_sessions and "g3" in pool.arc3_sessions, "the other games keep their protection")
    import time

    print("== 5. a trim: release, then the post-trim turn; a stale release is ignored")
    t = game(mgr, rng, sent, "g4", 1500, 400, arc_session="g4")
    old_ids = {b.block_id for b, _ in pool.arc3_sessions["g4"][1]}
    rel = tag(T.make_request("g4r", [7] * 20), arc_session="g4", arc_release=1)
    stale_arrival = rel.arrival_time
    T.prefill(mgr, rel, sent)
    T.decode(mgr, rel, 1, sent, rng)
    T.finish(mgr, rel)
    T.check("g4" not in pool.arc3_sessions and not old_ids & set(pool.arc3_protected), "trim release: old context unprotected")
    post = game(mgr, rng, sent, "g4b", 900, 300, arc_session="g4", arc_trim=1)
    new_ids = {b.block_id for b, _ in pool.arc3_sessions["g4"][1]}
    T.check(bool(new_ids) and new_ids <= set(pool.arc3_protected), "the post-trim context is the new record")
    late = tag(T.make_request("g4s", [8] * 20), arc_session="g4", arc_release=1)
    late.arrival_time = stale_arrival - 1.0  # (sent before the post-trim turn finished)
    T.prefill(mgr, late, sent)
    T.decode(mgr, late, 1, sent, rng)
    T.finish(mgr, late)
    T.check("g4" in pool.arc3_sessions and new_ids <= set(pool.arc3_protected), "a stale release keeps the post-trim record")
    _, hit4 = T.next_turn_hit(mgr, post, "g4c", [9] * 50)
    T.check(hit4 == T.expected(post, 900)[0], f"the next post-trim turn resumes at its reply end ({hit4})")
    pool.arc3_session_expire(time.time() + 1000, 300)
    T.check(not pool.arc3_sessions and not pool.arc3_protected, "idle timeout: nothing protected")
    T.free_ok(mgr, "end")
    print("ALL PASS" if not T.FAILS else f"FAILED {T.FAILS}")
    return 1 if T.FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
