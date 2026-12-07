"""gen_diverge_log_patch.py APPLY_PY: the dev-diverge-log patch (dev only, default off). Why does a next turn not
resume at the previous reply's end? The scheduler keeps the token ids of the last 64 finished requests. When a new
request's prefix-cache hit ends before the reply end of the finished request it continues (the one sharing the longest
token prefix with it, past the shared system prompt), it logs one ARC3DIV line:
  - where the two token sequences first differ: in the previous prompt, in its reply, or not at all (the new prompt
    continues the previous request token-exactly, so a checkpoint was missing, not a token);
  - the previous request's finish status and how long ago it finished;
  - whether the reply-end states (decode checkpoint), the prompt-tail states and the attention KV at the reply end
    are cached right now (only when the tokens match up to that position);
  - the token ids on both sides of the split (8 before, 12 from it), to decode offline."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_full/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
F = "vllm/v1/core/sched/scheduler.py"

METHODS = r'''    def _arc3_div_record(self, request: Request) -> None:
        """arcagi3 runtime_patches dev-diverge-log: remember a finished request's tokens (see gen_diverge_log_patch.py)."""
        import collections
        import time as _time

        import numpy as np

        recent = getattr(self, "_arc3_recent", None)
        if recent is None:
            recent = self._arc3_recent = collections.deque(maxlen=64)
        if request.num_tokens > 4096:
            recent.append((
                request.request_id, request.num_prompt_tokens, np.asarray(request.all_token_ids, dtype=np.int64),
                request.status.name, _time.monotonic(),
            ))

    def _arc3_div_check(self, request: Request, hit: int) -> None:
        """arcagi3 runtime_patches dev-diverge-log: log why a continuing request's hit ends before the previous reply
        end (see gen_diverge_log_patch.py)."""
        import time as _time

        import numpy as np

        done = getattr(self, "_arc3_div_done", None)
        if done is None:
            done = self._arc3_div_done = set()
        recent = getattr(self, "_arc3_recent", None)
        if not recent or request.request_id in done or request.num_prompt_tokens <= 4096:
            return
        done.add(request.request_id)
        new = np.asarray(request.prompt_token_ids, dtype=np.int64)
        best = None
        for rid, plen, toks, status, t_end in recent:
            n = min(len(toks), len(new))
            neq = np.flatnonzero(toks[:n] != new[:n])
            d = int(neq[0]) if len(neq) else n
            if d > 4096 and (best is None or d > best[0]):
                best = (d, rid, plen, toks, status, t_end)
        if best is None:
            return
        d, rid, plen, toks, status, t_end = best
        total = len(toks)
        unit = self.kv_cache_manager.block_pool.hash_block_size
        reply_end = (total - 1) // unit * unit
        if hit >= reply_end:
            return
        kvm = self.kv_cache_manager
        pool = kvm.block_pool

        def cached(pos: int, kind: str):
            """Cached now at token position pos (when the new request's tokens match the old ones there)."""
            if pos <= 0 or d < pos or pos // unit > len(request.block_hashes):
                return "-"
            block_hash = request.block_hashes[pos // unit - 1]
            for m in kvm.coordinator.single_type_managers:
                name = type(m).__name__
                if (kind == "state") == ("Mamba" in name) and "Circular" not in name:
                    return int(pool.get_cached_block(block_hash, [m.kv_cache_group_id]) is not None)
            return "-"

        where = "prompt" if d < plen else "reply" if d < total else "none"
        tail = plen // unit * unit
        logger.info(
            "ARC3DIV new %d hit %d | prev %s prompt %d reply %d %s, finished %.1f s ago | split at %d (%s, %+d from "
            "the reply start) | reply end %d: states %s attention %s | prompt tail %d: states %s, -%d: states %s | "
            "prev %s | new %s",
            request.num_prompt_tokens, hit, rid[-12:], plen, total - plen, status, _time.monotonic() - t_end, d, where,
            d - plen, reply_end, cached(reply_end, "state"), cached(reply_end, "attention"), tail,
            cached(tail, "state"), unit, cached(tail - unit, "state"),
            toks[max(d - 8, 0):d + 12].tolist(), new[max(d - 8, 0):d + 12].tolist(),
        )

'''

edits = [
    (
        "                        hit_diverged,\n"
        "                    ) = self._get_local_prefix_cache_hit(request)\n",
        "                        hit_diverged,\n"
        "                    ) = self._get_local_prefix_cache_hit(request)\n"
        "                    try:  # arcagi3 runtime_patches dev-diverge-log\n"
        "                        self._arc3_div_check(request, num_new_local_computed_tokens)\n"
        "                    except Exception:\n"
        "                        logger.exception(\"ARC3 diverge log failed\")\n",
    ),
    (
        "        assert request.is_finished()\n"
        "\n"
        "        if self.aux_output_connector is not None:\n",
        "        assert request.is_finished()\n"
        "        try:  # arcagi3 runtime_patches dev-diverge-log\n"
        "            self._arc3_div_record(request)\n"
        "        except Exception:\n"
        "            logger.exception(\"ARC3 diverge log failed\")\n"
        "\n"
        "        if self.aux_output_connector is not None:\n",
    ),
    (
        "    def _build_kv_connector_meta(\n",
        METHODS + "    def _build_kv_connector_meta(\n",
    ),
]
text = open(SITE + F).read()
for old, _ in edits:
    assert text.count(old) == 1, f"anchor x{text.count(old)}: {old[:60]!r}"
entry = {
    "id": "dev-diverge-log",
    "default": False,
    "why": (
        "dev only: when a next turn's prefix-cache hit ends before the previous reply's end, log where its tokens "
        "first differ from the finished request it continues (prompt / reply / nowhere = a missing checkpoint), "
        "that request's finish status and age, which resume points are cached, and the token ids around the split."
    ),
    "file": F,
    "edits": edits,
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'dev-diverge-log'.*\},\n")
if old_entry.search(s):
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"dev-diverge-log written to {APPLY}")
