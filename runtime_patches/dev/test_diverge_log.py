"""test_diverge_log.py: the dev-diverge-log scheduler methods (Scheduler._arc3_div_record / _arc3_div_check) on the
real KV cache manager classes of test_decode_ckpt_sched.py (CPU, the served config: decode-ckpt, EAGLE drop off).
A finished turn, then next turns that continue it exactly (resume at the reply end: no line), with one token changed in
the reply (split in the reply, its position), with one changed in the prompt, and after a length-capped reply whose
decode checkpoint was not registered (tokens match: split "none", reply-end states not cached, prompt tail cached).
Run inside a runtime with dev-diverge-log + decode-ckpt applied:
RT=~/arc3/lord_runtime_audit GPU= rt_env_job.sh python3 test_diverge_log.py"""
import logging
import os
import random
import re
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_decode_ckpt_sched as T  # noqa: E402

from vllm.v1.core.sched import scheduler as sched_mod  # noqa: E402
from vllm.v1.request import RequestStatus  # noqa: E402

lines: list[str] = []


class Grab(logging.Handler):
    def emit(self, record):
        if record.getMessage().startswith("ARC3DIV"):
            lines.append(record.getMessage())


sched_mod.logger.addHandler(Grab())
sched_mod.logger.setLevel(logging.INFO)
S = sched_mod.Scheduler


def turn(mgr, fake, rng, sent, rid, prompt, reply_len, status=RequestStatus.FINISHED_STOPPED):
    req = T.make_request(rid, prompt)
    T.prefill(mgr, req, sent)
    T.decode(mgr, req, reply_len, sent, rng)
    T.finish(mgr, req, status)
    S._arc3_div_record(fake, req)
    T.step(mgr, sent)
    return req


def lookup(mgr, fake, rid, tokens) -> tuple[int, str | None]:
    before = len(lines)
    req = T.make_request(rid, tokens)
    _, hit, _ = mgr.get_computed_blocks(req)
    S._arc3_div_check(fake, req, hit)
    line = lines[-1] if len(lines) > before else None
    print(f"  {rid}: hit {hit} -> {line}")
    return hit, line


def main() -> int:
    T.DROP[0] = False
    rng = random.Random(3)
    mgr = T.make_manager()
    fake = types.SimpleNamespace(kv_cache_manager=mgr)
    sent: dict = {}
    words = lambda n: [rng.randrange(1000, 30000) for _ in range(n)]  # noqa: E731
    system = words(3300)
    x = turn(mgr, fake, rng, sent, "x", system + words(6000), 700)
    plen, total = x.num_prompt_tokens, x.num_tokens
    reply_end = (total - 1) // 128 * 128

    hit, line = lookup(mgr, fake, "exact", list(x.all_token_ids) + words(150))
    T.check(hit == reply_end and line is None, "exact continuation: resumes at the reply end, no line")

    toks = list(x.all_token_ids) + words(150)
    toks[plen + 300] += 1
    hit, line = lookup(mgr, fake, "reply", toks)
    T.check(line is not None and f"split at {plen + 300} (reply, +300 " in line, "a changed reply token: split in the reply")
    T.check(line is not None and f"prev {[int(t) for t in x.all_token_ids[plen + 292:plen + 312]]}" in line,
            "the previous request's token ids around the split")

    toks = list(x.all_token_ids) + words(150)
    toks[6000] += 1
    hit, line = lookup(mgr, fake, "prompt", toks)
    T.check(line is not None and "split at 6000 (prompt" in line, "a changed prompt token: split in the prompt")

    # a length-capped reply whose last token lies 3 tokens before a unit boundary (inside the in-flight margin)
    y_prompt = system + words(5000)
    y_reply = 700 + (125 - len(y_prompt) - 700) % 128
    y = turn(mgr, fake, rng, sent, "y", y_prompt, y_reply, RequestStatus.FINISHED_LENGTH_CAPPED)
    y_end = (y.num_tokens - 1) // 128 * 128
    hit, line = lookup(mgr, fake, "capped", list(y.all_token_ids) + words(150))
    margin = (y.num_tokens - 1 + 8) // 128 != (y.num_tokens - 1) // 128
    if margin:
        m = line and re.search(r"reply end (\d+): states ([-\d]) .* prompt tail (\d+): states ([-\d])", line)
        T.check(bool(line) and "(none," in line and m and m.group(2) == "0",
                "length-capped in the margin: no token split, reply-end states not cached")
        T.check(bool(m) and m.group(4) == "1", "...the prompt-tail fallback is cached")
    else:
        T.check(hit == y_end, f"length-capped outside the margin resumes at the reply end ({hit} vs {y_end})")
    print("PASS" if not T.FAILS else f"FAIL: {T.FAILS}")
    return 1 if T.FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
