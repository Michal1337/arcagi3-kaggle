"""test_kv_audit.py: the dev-kv-audit scheduler method (Scheduler._arc3_kv_audit) on the real KV cache manager
classes of test_decode_ckpt_sched.py (CPU): two running requests and a finished one; the audit line must account for
every used block (unaccounted 0), its free count must match the pool's, and its per-group running counts must match
the blocks the requests hold. Run inside a runtime with dev-kv-audit + decode-ckpt applied:
RT=~/arc3/lord_runtime_audit GPU= rt_env_job.sh python3 test_kv_audit.py"""
import logging
import os
import random
import re
import sys
import types

os.environ["VLLM_ARC3_KV_AUDIT"] = "0"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_decode_ckpt_sched as T  # noqa: E402

from vllm.v1.core.sched import scheduler as sched_mod  # noqa: E402

lines: list[str] = []


class Grab(logging.Handler):
    def emit(self, record):
        lines.append(record.getMessage())


sched_mod.logger.addHandler(Grab())
sched_mod.logger.setLevel(logging.INFO)


def audit(mgr, running) -> str:
    fake = types.SimpleNamespace(kv_cache_manager=mgr, running=running)
    sched_mod.Scheduler._arc3_kv_audit(fake)
    line = [x for x in lines if x.startswith("ARC3 kv audit")][-1]
    print(line)
    return line


def main() -> int:
    rng = random.Random(0)
    mgr = T.make_manager()
    sent: dict = {}
    reqs = []
    for rid, plen, rlen in (("a", 5000, 700), ("b", 3100, 300), ("x", 4200, 500)):
        r = T.make_request(rid, [rng.randrange(1000, 30000) for _ in range(plen)])
        T.prefill(mgr, r, sent)
        T.decode(mgr, r, rlen, sent, rng)
        reqs.append(r)
    T.finish(mgr, reqs[2])
    T.step(mgr, sent)
    running = reqs[:2]
    line = audit(mgr, running)
    pool = mgr.block_pool
    ok = True
    m = re.search(r"used (\d+) free (\d+)", line)
    ok &= int(m.group(2)) == pool.get_num_free_blocks()
    ok &= "unaccounted 0" in line
    for gid, smgr in enumerate(mgr.coordinator.single_type_managers):
        held = set()
        for r in running:
            held |= {b.block_id for b in smgr.req_to_blocks.get(r.request_id, []) if not b.is_null}
            for extra in (getattr(smgr, "_arc3_dcb", {}), getattr(smgr, "_retained_tail_blocks", {})):
                if r.request_id in extra:
                    held.add(extra[r.request_id].block_id)
        got = int(re.search(rf"g{gid} \S+ (\d+)", line).group(1))
        if got != len(held):
            print(f"group {gid}: audit {got} vs held {len(held)}")
            ok = False
    used = sum(1 for b in pool.blocks if b.ref_cnt > 0 and not b.is_null)
    ok &= int(m.group(1)) == used
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
