"""test_junction_pin.py: the junction-pin patch (arcagi's junction_pin_patch) with decode-ckpt, on the real KV cache
manager classes (CPU; test_decode_ckpt_sched.py's config, the served EAGLE-drop-off mode). Game A's prompt = a shared
system prompt + '<|im_end|>' + its own text: its prefill stops at the junction P (the system prompt's end, 128
boundary), the next allocation pins the states and the attention block there, registered a step later. Then new work
evicts every cached block; game B (same system prompt, other text) still resumes at P - and without the pin
(ARC_JUNCTION_PIN=0) it resumes at 0. Also: the pin is touched by B, released by a prefix-cache reset, and holds
exactly mamba groups + attention groups blocks.
Run (both modes): RT=... GPU= rt_env_job.sh env ARC_JUNCTION_PIN=1 python3 test_junction_pin.py
                  RT=... GPU= rt_env_job.sh env ARC_JUNCTION_PIN=0 python3 test_junction_pin.py"""
import json
import os
import random
import sys
import types

os.environ.setdefault("VLLM_ARC3_DECODE_CKPT", "128")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_decode_ckpt_sched as T  # noqa: E402

from vllm.v1.request import RequestStatus  # noqa: E402

MODEL = "/home/user/arc3/models/hf-mixed-mtp-nvfp4"
ON = os.environ.get("ARC_JUNCTION_PIN", "0") == "1"
IM_END = next(a["id"] for a in json.load(open(f"{MODEL}/tokenizer.json"))["added_tokens"] if a["content"] == "<|im_end|>")
VCFG = types.SimpleNamespace(model_config=types.SimpleNamespace(tokenizer=MODEL))


def prefill(mgr, req, sent) -> int:
    """Chunks ending at block boundaries, the prompt tail, and the junction stop (the scheduler's stops)."""
    blocks, hit, _ = mgr.get_computed_blocks(req)
    prompt = req.num_tokens
    tail = prompt // T.UNIT * T.UNIT
    pos, first = hit, True
    while pos < prompt:
        end = min((pos // T.BLOCK + 1) * T.BLOCK, prompt)
        if pos < tail < end:
            end = tail
        stop = mgr.arc_junction_stop(req, pos, end, VCFG) if hasattr(mgr, "arc_junction_stop") else 0
        if stop:
            end = stop
        T.step(mgr, sent)
        assert mgr.allocate_slots(req, end - pos, num_new_computed_tokens=hit if first else 0,
                                  new_computed_blocks=blocks if first else None,
                                  num_lookahead_tokens=T.NUM_SPEC) is not None
        req.status = RequestStatus.RUNNING
        req.num_computed_tokens += (hit if first else 0) + (end - pos)
        pos, first = end, False
    T.step(mgr, sent)
    return hit


def main() -> int:
    T.DROP[0] = False
    rng = random.Random(4)
    mgr = T.make_manager()
    pool = mgr.block_pool
    sent: dict = {}
    words = lambda n: [rng.randrange(1000, 30000) for _ in range(n)]  # noqa: E731
    system = words(3300) + [IM_END] + words(4)  # the junction: 3300 + 5 = 3305 -> P = 3200
    p = (3300 + 5) // T.UNIT * T.UNIT
    a = T.make_request("a", system + words(6000))
    prefill(mgr, a, sent)
    T.decode(mgr, a, 300, sent, rng)
    pins = getattr(mgr, "_arc_pins", {})
    if ON:
        T.check(len(pins) == 1, f"one pin created ({len(pins)})")
        pin = next(iter(pins.values()))
        # copies: 3 mamba states + 2 attention blocks holding A; references: the 2 attention groups' full block 0
        T.check(pin["p"] == p and pin["attn"] and len(pin["blocks"]) == 5 + 2,
                f"pin at P={pin['p']} (want {p}), attention copied {pin['attn']}, {len(pin['blocks'])} blocks held "
                f"(5 copies + 2 full-block references)")
    T.finish(mgr, a)
    T.step(mgr, sent)
    T.step(mgr, sent)
    free = pool.get_num_free_blocks()
    taken = pool.get_new_blocks(free)  # evicts every cached block in the free queue
    pool.free_blocks(taken)
    b = T.make_request("b", system + words(5000))
    _, hit, _ = mgr.get_computed_blocks(b)
    if ON:
        T.check(hit == p, f"after every cached block was evicted, game B resumes at the pinned junction {p} ({hit})")
        before = pin["last"]
        prefill(mgr, b, sent)
        T.check(pin["last"] >= before, "B touched the pin")
        T.finish(mgr, b)
        T.step(mgr, sent)
        held = sum(1 for blk in pool.blocks if blk.ref_cnt > 0 and not blk.is_null)
        T.check(held == len(pin["blocks"]), f"only the pin's blocks stay referenced ({held})")
        mgr.reset_prefix_cache()
        T.check(not getattr(mgr, "_arc_pins", {}) and pool.get_num_free_blocks() == T.NUM_BLOCKS - 1,
                "a prefix-cache reset releases the pin; every block back in the pool")
    else:
        T.check(hit == 0, f"no pin: after the eviction game B resumes at 0 ({hit})")
    print("PASS" if not T.FAILS else f"FAIL: {T.FAILS}")
    return 1 if T.FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
