"""test_retok_fallback.py: decode-ckpt's prompt-tail fallback on the real KV cache manager classes (CPU, served mode:
EAGLE drop off, RELEASE_TAIL=1). A turn (prompt 5000, prompt tail 4992) with a short reply (same cache block) and with
a long one (2500 tokens: the prompt tail's block fills and the reply crosses into the next block); the next turn
continuing it exactly resumes at the reply end, and with ONE reply token different (a re-tokenization) at the prompt
tail - the state there released but cached, the attention entry kept (no KV pressure in this test).
Run: RT=~/arc3/lord_runtime_audit GPU= rt_env_job.sh python3 test_retok_fallback.py"""
import os
import random
import sys

os.environ.setdefault("VLLM_ARC3_DECODE_CKPT", "128")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_decode_ckpt_sched as T  # noqa: E402


def case(reply_len: int) -> None:
    rng = random.Random(9)
    mgr = T.make_manager()
    sent: dict = {}
    x = T.make_request("x", [rng.randrange(1000, 30000) for _ in range(5000)])
    T.prefill(mgr, x, sent)
    T.decode(mgr, x, reply_len, sent, rng)
    T.finish(mgr, x)
    T.step(mgr, sent)
    tail = 5000 // T.UNIT * T.UNIT
    end = (x.num_tokens - 1) // T.UNIT * T.UNIT
    _, hit = T.next_turn_hit(mgr, x, "x2", [7] * 150)
    T.check(hit == end, f"reply {reply_len}: exact continuation resumes at the reply end {end} ({hit})")
    toks = list(x.all_token_ids) + [7] * 150
    toks[5000 + 300] += 1
    req = T.make_request("x3", toks)
    _, hit, _ = mgr.get_computed_blocks(req)
    T.check(hit == tail, f"reply {reply_len}: one reply token re-tokenized -> resumes at the prompt tail {tail} ({hit})")


def main() -> int:
    T.DROP[0] = False
    case(400)
    case(2500)
    print("PASS" if not T.FAILS else f"FAIL: {T.FAILS}")
    return 1 if T.FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
