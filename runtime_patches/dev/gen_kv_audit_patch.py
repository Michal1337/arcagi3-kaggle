"""gen_kv_audit_patch.py APPLY_PY: the dev-kv-audit patch (dev only, default off). Every VLLM_ARC3_KV_AUDIT seconds
(default 30) the scheduler logs how the KV pool's blocks are assigned: per KV cache group the unique blocks the running
requests hold (attention against the ideal ceil(tokens / block size), states per request incl. decode-checkpoint and
retained prompt-tail blocks, the ring), the blocks held for requests that are not running, the free pool (cached,
hashless, evict-first) and the used blocks no request references (leaks / deferred frees)."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_full/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
F = "vllm/v1/core/sched/scheduler.py"

METHOD = r'''    def _arc3_kv_audit(self) -> None:
        """arcagi3 runtime_patches dev-kv-audit: how the KV pool's blocks are assigned (see gen_kv_audit_patch.py)."""
        import os as _os
        import time as _time

        from vllm.v1.core.kv_cache_utils import get_group_id

        period = float(_os.environ.get("VLLM_ARC3_KV_AUDIT", "30") or 30)
        now = _time.monotonic()
        if now - getattr(self, "_arc3_audit_t", 0.0) < period:
            return
        self._arc3_audit_t = now
        kvm = self.kv_cache_manager
        pool = kvm.block_pool
        state_gids = {
            m.kv_cache_group_id
            for m in kvm.coordinator.single_type_managers
            if "Mamba" in type(m.kv_cache_spec).__name__
        }
        if not hasattr(pool, "_arc3_evicted"):
            # count the cached blocks evicted for reuse: [attention, state, state marked evict-first]
            pool._arc3_evicted = [0, 0, 0]
            evict = pool._maybe_evict_cached_block

            def counted(block, _evict=evict, _pool=pool):
                if block.block_hash is not None:
                    if get_group_id(block.block_hash) in state_gids:
                        _pool._arc3_evicted[1] += 1
                        _pool._arc3_evicted[2] += block.block_id in getattr(_pool, "arc3_evict_first", ())
                    else:
                        _pool._arc3_evicted[0] += 1
                return _evict(block)

            pool._maybe_evict_cached_block = counted
        total = pool.num_gpu_blocks - 1
        free = pool.get_num_free_blocks()
        cached = hashless = first = 0
        cached_by_group: dict[int, int] = {}
        order: list[bool] = []  # cached free blocks from the queue head (evicted next): is it a state
        evict_first = getattr(pool, "arc3_evict_first", set())
        block = pool.free_block_queue.fake_free_list_head.next_free_block
        while block is not None and block.block_id >= 0:
            if block.block_hash is None:
                hashless += 1
            else:
                cached += 1
                first += block.block_id in evict_first
                gid = get_group_id(block.block_hash)
                cached_by_group[gid] = cached_by_group.get(gid, 0) + 1
                order.append(gid in state_gids)
            block = block.next_free_block
        quarters = "/".join(
            str(sum(order[i * len(order) // 4:(i + 1) * len(order) // 4])) for i in range(4)
        )
        running = {r.request_id: r for r in self.running}
        held_running: set[int] = set()
        held_other: set[int] = set()
        parts = []
        for gid, mgr in enumerate(kvm.coordinator.single_type_managers):
            kind = type(mgr.kv_cache_spec).__name__.replace("Spec", "")
            ids_run: set[int] = set()
            per_req = []
            ideal = 0
            extra_dcb = extra_tail = 0
            for rid, blocks in mgr.req_to_blocks.items():
                own = {b.block_id for b in blocks if not b.is_null}
                dcb = getattr(mgr, "_arc3_dcb", {}).get(rid)
                tail = getattr(mgr, "_retained_tail_blocks", {}).get(rid)
                if dcb is not None:
                    own.add(dcb.block_id)
                if tail is not None:
                    own.add(tail.block_id)
                if rid in running:
                    ids_run |= own
                    per_req.append(len(own))
                    extra_dcb += dcb is not None
                    extra_tail += tail is not None
                    if "Attention" in kind:
                        ideal += -(-running[rid].num_tokens // mgr.block_size)
                else:
                    held_other |= own
            held_running |= ids_run
            layers = len(kvm.kv_cache_config.kv_cache_groups[mgr.kv_cache_group_id].layer_names)
            s = f"g{gid} {kind}x{layers} {len(ids_run)}"
            if per_req:
                s += f" ({sum(per_req) / len(per_req):.1f}/req max {max(per_req)})"
            if ideal:
                s += f" ideal {ideal}"
            if extra_dcb or extra_tail:
                s += f" dcb {extra_dcb} tail {extra_tail}"
            s += f" cached-free {cached_by_group.get(mgr.kv_cache_group_id, 0)}"
            parts.append(s)
        held_other -= held_running
        unaccounted = (total - free) - len(held_running) - len(held_other)
        logger.info(
            "ARC3 kv audit: total %d used %d free %d (cached %d hashless %d evict-first %d) | running %d (%d tokens), "
            "other requests' blocks %d | %s | unaccounted %d | cached states per queue quarter (head first) %s | "
            "evicted so far: attention %d states %d (evict-first %d)",
            total, total - free, free, cached, hashless, first, len(running),
            sum(r.num_tokens for r in running.values()), len(held_other), " ; ".join(parts), unaccounted,
            quarters, *pool._arc3_evicted,
        )

'''

edits = [
    (
        "        with record_function_or_nullcontext(\"schedule: update_after_schedule\"):\n"
        "            self._update_after_schedule(scheduler_output)\n"
        "        return scheduler_output\n",
        "        with record_function_or_nullcontext(\"schedule: update_after_schedule\"):\n"
        "            self._update_after_schedule(scheduler_output)\n"
        "        try:  # arcagi3 runtime_patches dev-kv-audit\n"
        "            self._arc3_kv_audit()\n"
        "        except Exception:\n"
        "            logger.exception(\"ARC3 kv audit failed\")\n"
        "        return scheduler_output\n",
    ),
    (
        "    def _build_kv_connector_meta(\n",
        METHOD + "    def _build_kv_connector_meta(\n",
    ),
]
text = open(SITE + F).read()
for old, _ in edits:
    assert text.count(old) == 1, f"anchor x{text.count(old)}: {old[:60]!r}"
entry = {
    "id": "dev-kv-audit",
    "default": False,
    "why": (
        "dev only: every VLLM_ARC3_KV_AUDIT seconds (30) log how the KV pool's blocks are assigned - per group the "
        "unique blocks running requests hold (attention vs ceil(tokens / block), states per request, decode-checkpoint "
        "and retained prompt-tail blocks, the ring), other requests' blocks, the free pool (cached / hashless / "
        "evict-first) and used blocks no request references."
    ),
    "file": F,
    "edits": edits,
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'dev-kv-audit'.*\},\n")
if old_entry.search(s):
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"dev-kv-audit written to {APPLY}")
