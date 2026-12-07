"""gen_ckpt_trace_patch.py APPLY_PY [SITE]: the dev-ckpt-trace runtime patch (dev only, requires decode-ckpt): why a next
turn found no reply-end state or prompt-tail fallback. Logs (ARC3TRACE):
  finish  every finished request: whether its decode checkpoint registered (else the failing condition), the decode
          checkpoints (block @ position), its prompt-tail fallback states (released: still cached or 'gone'; held), and
          the free blocks;
  evict   a watched block (a registered decode checkpoint, a released or held prompt-tail state) evicted while still
          cached, how long after its release / the finish;
  front   a watched block put at the front of the free queue, and by which call chain."""
import os
import re
import sys

SITE = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
    "~/arc3/lord_runtime_audit/usr/local/lib/python3.12/dist-packages/"
)
APPLY = sys.argv[1]

KVM_METHOD = '''    def _arc3_trace_finish(self, request: Request, registered: bool) -> None:
        """arcagi3 runtime_patches dev-ckpt-trace: log a finished request's resume points, watch their blocks."""
        import time

        from vllm.logger import init_logger
        from vllm.v1.core import single_type_kv_cache_manager as _stkm

        rid = request.request_id
        pool = self.block_pool
        watch = pool.free_block_queue.arc3_watch
        now = time.time()
        unit = _stkm.ARC3_DECODE_CKPT or 128
        mambas = [m for m in self.coordinator.single_type_managers if hasattr(m, "_arc3_dcb")]
        starts = {m._arc3_dcb_start.get(rid) for m in mambas}
        start = next(iter(starts)) if len(starts) == 1 else None
        boundary = (request.num_tokens - 1) // unit * unit
        reason = "-"
        if not registered:
            params = request.sampling_params
            if request.status not in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED):
                reason = f"status {request.status.name}"
            elif params is not None and (params.eos_token_id is not None) + len(params.stop_token_ids or ()) > 8:
                reason = "stop ids"
            elif start is None:
                reason = f"starts {sorted(map(str, starts))}"
            elif boundary <= start:
                reason = f"boundary {boundary} <= start {start}"
            elif boundary // unit > len(request.block_hashes):
                reason = f"hashes {len(request.block_hashes)} < {boundary // unit}"
            elif request.status == RequestStatus.FINISHED_LENGTH_CAPPED:
                reason = "capped margin"
            else:
                reason = "dcb unhashed"
        dcbs, fbs = [], []
        for m in mambas:
            dcb = m._arc3_dcb.get(rid)
            linked = list(m._arc3_released.get(rid, ()))
            if dcb is not None:
                hashed = dcb.block_hash is not None
                dcbs.append(f"{dcb.block_id}@{dcb.block_hash_num_tokens if hashed else '-'}")
                if hashed:
                    watch[dcb.block_id] = (rid, "dcb", dcb.block_hash_num_tokens, dcb.block_hash, now)
                linked += list(pool.arc3_superseded.get(dcb.block_id, ()))
            for b, h in linked:
                live = not b.is_null and h is not None and b.block_hash == h
                fbs.append(f"{b.block_id}@{b.block_hash_num_tokens if live else 'gone'}")
            held = []
            tail = m._retained_tail_blocks.get(rid)
            if tail is not None:
                held.append(tail)
            idx = m._retained_state_block_idx.get(rid)
            if idx is not None:
                held.append(m.req_to_blocks[rid][idx])
            for b in held:
                if not b.is_null and b.block_hash is not None:
                    fbs.append(f"{b.block_id}@{b.block_hash_num_tokens}(held)")
                    watch[b.block_id] = (rid, "tail", b.block_hash_num_tokens, b.block_hash, now)
        init_logger("vllm.arc3trace").info(
            "ARC3TRACE finish %s prompt %d tokens %d %s registered %s (%s) start %s boundary %d dcb %s fallback %s "
            "free %d", rid, request.num_prompt_tokens, request.num_tokens, request.status.name, registered, reason,
            start, boundary, ",".join(dcbs) or "-", ",".join(fbs) or "-", pool.get_num_free_blocks(),
        )

'''

TRACE_LOG = (
    "import time as _arc3_t\n"
)

FILES = {
    "vllm/v1/core/kv_cache_manager.py": [
        (
            "        registered = self._arc3_register_decode_tail_inner(request)\n"
            "        self._arc3_settle_consumed(request, registered)\n",
            "        registered = self._arc3_register_decode_tail_inner(request)\n"
            "        self._arc3_trace_finish(request, registered)  # arcagi3 dev-ckpt-trace\n"
            "        self._arc3_settle_consumed(request, registered)\n",
        ),
        ("    def _arc3_register_decode_tail(self, request: Request) -> None:\n",
         KVM_METHOD + "    def _arc3_register_decode_tail(self, request: Request) -> None:\n"),
    ],
    "vllm/v1/core/single_type_kv_cache_manager.py": [
        (
            "                        (block, block.block_hash) for block in released if block.block_hash is not None\n"
            "                    )\n"
            "                    self.block_pool.free_blocks(released)\n",
            "                        (block, block.block_hash) for block in released if block.block_hash is not None\n"
            "                    )\n"
            "                    self.block_pool.free_blocks(released)\n"
            "                    _w = self.block_pool.free_block_queue.arc3_watch  # arcagi3 dev-ckpt-trace\n"
            "                    for _b in released:\n"
            "                        if _b.block_hash is not None:\n"
            "                            _w[_b.block_id] = (request_id, \"fb\", _b.block_hash_num_tokens, _b.block_hash,\n"
            "                                               __import__(\"time\").time())\n",
        ),
    ],
    "vllm/v1/core/block_pool.py": [
        (
            "        # Clean up metrics tracking first to prevent leaks\n"
            "        if self.metrics_collector:\n"
            "            self.metrics_collector.on_block_evicted(block)\n",
            "        _w = self.free_block_queue.arc3_watch  # arcagi3 dev-ckpt-trace: a watched block evicted\n"
            "        if _w:\n"
            "            _e = _w.pop(block.block_id, None)\n"
            "            if _e is not None and block.block_hash is not None and block.block_hash == _e[3]:\n"
            "                import time\n\n"
            "                from vllm.logger import init_logger\n\n"
            "                init_logger(\"vllm.arc3trace\").info(\n"
            "                    \"ARC3TRACE evict %s %s at %d, %.1f s after %s, free %d\", _e[0], _e[1], _e[2],\n"
            "                    time.time() - _e[4], \"release\" if _e[1] == \"fb\" else \"finish\",\n"
            "                    self.free_block_queue.num_free_blocks,\n"
            "                )\n"
            "        # Clean up metrics tracking first to prevent leaks\n"
            "        if self.metrics_collector:\n"
            "            self.metrics_collector.on_block_evicted(block)\n",
        ),
    ],
    "vllm/v1/core/kv_cache_utils.py": [
        (
            "    def prepend_n(self, blocks: list[KVCacheBlock]) -> None:\n"
            "        \"\"\"Put a list of blocks at the front of the free list.\"\"\"\n",
            "    # arcagi3 runtime_patches dev-ckpt-trace: block id -> (request id, kind, position, hash, time)\n"
            "    arc3_watch: dict = {}\n\n"
            "    def prepend_n(self, blocks: list[KVCacheBlock]) -> None:\n"
            "        \"\"\"Put a list of blocks at the front of the free list.\"\"\"\n"
            "        if FreeKVCacheBlockQueue.arc3_watch and blocks:  # dev-ckpt-trace: a watched block to the front\n"
            "            import time\n"
            "            import traceback\n\n"
            "            from vllm.logger import init_logger\n\n"
            "            for _b in blocks:\n"
            "                _e = FreeKVCacheBlockQueue.arc3_watch.get(_b.block_id)\n"
            "                if _e is not None and _b.block_hash is not None and _b.block_hash == _e[3]:\n"
            "                    _who = \" < \".join(f.name for f in traceback.extract_stack(limit=6)[:-1][::-1])\n"
            "                    init_logger(\"vllm.arc3trace\").info(\n"
            "                        \"ARC3TRACE front %s %s at %d, %.1f s after %s, by %s\", _e[0], _e[1], _e[2],\n"
            "                        time.time() - _e[4], \"release\" if _e[1] == \"fb\" else \"finish\", _who,\n"
            "                    )\n",
        ),
    ],
}

files = []
for path, edits in FILES.items():
    text = open(os.path.join(SITE, path)).read()
    for old, new in edits:
        if text.count(old) != 1:
            sys.exit(f"{path}: anchor x{text.count(old)}: {old[:90]!r}")
        text = text.replace(old, new)
        if text.count(new) != 1:
            sys.exit(f"{path}: new text not unique after the edit: {new[:90]!r}")
    compile(text, path, "exec")
    files.append({"file": path, "edits": list(edits)})
print("all anchors unique, patched files compile")
entry = {
    "id": "dev-ckpt-trace",
    "default": False,
    "requires": ["decode-ckpt"],
    "why": (
        "(dev) ARC3TRACE log lines: every finish's decode-checkpoint registration (or the failing condition) and "
        "prompt-tail fallback states; watched resume-point blocks evicted while cached or put at the free queue's "
        "front (with the call chain)."
    ),
    "files": files,
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'dev-ckpt-trace'.*\},\n")
if old_entry.search(s):
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"dev-ckpt-trace written to {APPLY}")
