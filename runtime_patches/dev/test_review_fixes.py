"""test_review_fixes.py: decode-ckpt fixes from the 2026-10-29 review, on the real KV cache manager classes (CPU,
test_decode_ckpt_sched.py's config, served mode):
  1. a decode-checkpoint assignment goes out only in a step that schedules its request (one parked for an async KV
     load keeps it unsent; a block the worker never got is not registered), and again when the worker re-adds the
     request;
  3. released prompt-tail states of a request that registers no decode tail (preempted) go back to the LRU tail;
  5. a request with more stop ids than the worker's stop clamp keeps (8) registers no decode tail.
Run: RT=... GPU= rt_env_job.sh python3 test_review_fixes.py"""
import os
import random
import sys
import types

os.environ.setdefault("VLLM_ARC3_DECODE_CKPT", "128")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_decode_ckpt_sched as T  # noqa: E402

from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.request import Request, RequestStatus  # noqa: E402


def mambas(mgr):
    return [m for m in mgr.coordinator.single_type_managers if hasattr(m, "_arc3_dcb")]


def main() -> int:
    T.DROP[0] = False
    rng = random.Random(2)
    words = lambda n: [rng.randrange(1000, 30000) for _ in range(n)]  # noqa: E731

    print("== 1. assignment delivery")
    mgr = T.make_manager()
    x = T.make_request("x", words(3000))
    blocks, hit, _ = mgr.get_computed_blocks(x)
    mgr.allocate_slots(x, 3000 - hit, num_new_computed_tokens=hit, new_computed_blocks=blocks,
                       num_lookahead_tokens=T.NUM_SPEC)
    got = mgr.arc3_take_dcb_assignments(set(), ())  # x not scheduled this step (parked for an async KV load)
    T.check(got is None and all("x" in m._arc3_dcb_unsent for m in mambas(mgr)),
            "not scheduled: no assignment sent, the decode checkpoint stays unsent")
    got = mgr.arc3_take_dcb_assignments({"x": 1}, ())
    T.check(got is not None and set(got["x"]) == {m.kv_cache_group_id for m in mambas(mgr)}
            and not any("x" in m._arc3_dcb_unsent for m in mambas(mgr)), "scheduled later: sent for every mamba group")
    got = mgr.arc3_take_dcb_assignments({"x": 1}, [types.SimpleNamespace(req_id="x")])
    T.check(got is not None and "x" in got, "the worker re-adds x (its slot entry resets): sent again")
    # a request whose block never reached the worker registers nothing
    mgr2, sent = T.make_manager(), {}
    y = T.make_request("y", words(3000))
    T.prefill(mgr2, y, sent)
    for m in mambas(mgr2):  # as if every step so far had parked it: the block never went out
        m._arc3_dcb_unsent["y"] = m._arc3_dcb["y"].block_id
    y.num_computed_tokens = y.num_tokens  # (decode without step() delivering it)
    for _ in range(300):
        y.append_output_token_ids(rng.randrange(1000, 30000))
    y.num_computed_tokens = y.num_tokens - 1
    y.status = RequestStatus.FINISHED_STOPPED
    dcbs = [m._arc3_dcb["y"] for m in mambas(mgr2)]
    mgr2.free(y)
    T.check(all(b.block_hash is None for b in dcbs), "never delivered: the decode checkpoint is not registered")

    print("== 3. preempted: released prompt tails back to the LRU tail")
    mgr3, sent = T.make_manager(), {}
    old = T.make_request("old", words(9000))  # an older cached context
    T.prefill(mgr3, old, sent)
    T.decode(mgr3, old, 50, sent, rng)
    T.finish(mgr3, old)
    T.step(mgr3, sent)
    z = T.make_request("z", words(5000))
    T.prefill(mgr3, z, sent)
    T.decode(mgr3, z, 400, sent, rng)  # past start + 2 units: the prompt tail released
    released = [(b, h) for m in mambas(mgr3) for b, h in m._arc3_released.get("z", [])]
    T.check(len(released) == 3, f"z's prompt-tail states released during its decode ({len(released)})")
    z.status = RequestStatus.PREEMPTED
    mgr3.free(z)
    T.step(mgr3, sent)
    queue = T.free_queue_ids(mgr3)
    cached = [b for b in queue if mgr3.block_pool.blocks[b].block_hash is not None]
    at = {b: i for i, b in enumerate(cached)}
    old_at = [i for b, i in at.items() if b not in {r.block_id for r, _ in released}]
    T.check(all(at[b.block_id] > len(cached) // 2 for b, _ in released),
            "preempted z: its released prompt tails are among the newest cached blocks")

    print("== 5. more stop ids than the clamp keeps")
    mgr4, sent = T.make_manager(), {}
    w = Request("w", words(3000), SamplingParams(max_tokens=20000, stop_token_ids=list(range(5, 14))), None,
                block_hasher=T.HASHER)
    T.prefill(mgr4, w, sent)
    T.decode(mgr4, w, 400, sent, rng)
    dcbs = [m._arc3_dcb["w"] for m in mambas(mgr4)]
    T.finish(mgr4, w)
    T.check(all(b.block_hash is None for b in dcbs), "9+ stop ids: no decode tail registered")
    print("PASS" if not T.FAILS else f"FAIL: {T.FAILS}")
    return 1 if T.FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
