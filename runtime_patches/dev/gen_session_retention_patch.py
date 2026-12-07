"""gen_session_retention_patch.py APPLY_PY [SITE]: the session-retention runtime patch (requires decode-ckpt).

The prefix cache evicts in LRU order. A game waiting ~30 s between turns (tools, the client gate) loses its cached
context to whatever was freed after it, while finished games, trimmed contexts and superseded resume points sit
newer in the queue: the next turn re-prefills the whole context. The harness knows which games are live: with
ARC_SESSION_XARGS=1 every model call carries vllm_xargs {"arc_session": <game key>}, and a game that ends sends a
one-token {"arc_session": key, "arc_release": 1} call (also at a context trim).

With the patch, a tagged request's finish (or preemption) records the cached blocks it held (the attention chain,
the registered decode checkpoint, the prompt-tail states) as its session's protected set, replacing the previous
turn's; a running request's released prompt-tail states (decode-ckpt RELEASE_TAIL, the re-tokenization fallback)
are protected until it finishes. get_new_blocks takes the least recently used free blocks no session protects;
protected ones, least recently used first, only when no other free block is left (counted in the log). Protected
blocks still count as free: admission is unchanged. A release, or VLLM_ARC3_SESSION_IDLE_S (300) without a turn,
drops the protection; a released game's blocks go to the front of the free queue (the harness releases a game when it
ends and when it trims its context: only the system prompt, held by junction-pin, survives a trim; a release that
arrived before the session's newest finish is ignored). Untagged requests keep LRU."""
import os
import re
import sys

SITE = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
    "~/arc3/lord_runtime_audit/usr/local/lib/python3.12/dist-packages/"
)  # any runtime with decode-ckpt applied
APPLY = sys.argv[1]

BP = "vllm/v1/core/block_pool.py"
STKM = "vllm/v1/core/single_type_kv_cache_manager.py"
KVM = "vllm/v1/core/kv_cache_manager.py"

BP_METHODS = '''    def _arc3_take_unprotected(self, num_blocks: int) -> list[KVCacheBlock]:
        """arcagi3 runtime_patches session-retention: the first num_blocks free blocks (LRU order) no live session
        protects; protected ones, least recently used first, only when no other free block is left."""
        queue = self.free_block_queue
        protected = self.arc3_protected
        take: list[KVCacheBlock] = []
        kept: list[KVCacheBlock] = []
        block = queue.fake_free_list_head.next_free_block
        end = queue.fake_free_list_tail
        while block is not end and len(take) < num_blocks:
            entry = protected.get(block.block_id)
            if entry is not None and block.block_hash is not None and entry[0] == block.block_hash:
                kept.append(block)
            else:
                take.append(block)
            block = block.next_free_block
        if len(take) < num_blocks:
            evicted = kept[: num_blocks - len(take)]
            for b in evicted:
                protected.pop(b.block_id, None)
            self.arc3_protected_evictions += len(evicted)
            take += evicted
        for b in take:
            queue.remove(b)
        return take

    def arc3_protect(self, pairs) -> None:
        """arcagi3 runtime_patches session-retention: protect (block, hash) pairs (counted per holder)."""
        for block, block_hash in pairs:
            entry = self.arc3_protected.get(block.block_id)
            if entry is not None and entry[0] == block_hash:
                entry[1] += 1
            else:
                self.arc3_protected[block.block_id] = [block_hash, 1]

    def arc3_unprotect(self, pairs, demote: bool = False) -> None:
        """arcagi3 runtime_patches session-retention: drop one protection of each pair (a pair whose block was
        evicted or re-cached meanwhile is skipped); demote: blocks left unprotected go to the front of the free
        queue, still cached."""
        front = []
        for block, block_hash in pairs:
            entry = self.arc3_protected.get(block.block_id)
            if entry is None or entry[0] != block_hash:
                continue
            entry[1] -= 1
            if entry[1] > 0:
                continue
            del self.arc3_protected[block.block_id]
            if demote and not block.is_null and block.ref_cnt == 0 and block.block_hash == block_hash:
                front.append(block)
        for block in front:
            self.free_block_queue.remove(block)
        self.free_block_queue.prepend_n(front)

    def arc3_session_record(self, session: str, pairs, now: float) -> None:
        """arcagi3 runtime_patches session-retention: replace a session's protected set (pairs None: the session
        ended, its blocks go to the front of the free queue)."""
        old = self.arc3_sessions.pop(session, None)
        if pairs is not None:
            self.arc3_protect(pairs)
            self.arc3_sessions[session] = (now, pairs)
        if old is not None:
            self.arc3_unprotect(old[1], demote=pairs is None)

    def arc3_session_expire(self, now: float, idle_s: float) -> None:
        for session, (t, pairs) in list(self.arc3_sessions.items()):
            if now - t > idle_s:
                del self.arc3_sessions[session]
                self.arc3_unprotect(pairs)

    def arc3_protect_running(self, request_id: str, pairs) -> None:
        self.arc3_protect(pairs)
        self.arc3_running_protected.setdefault(request_id, []).extend(pairs)

    def arc3_unprotect_running(self, request_id: str) -> None:
        self.arc3_unprotect(self.arc3_running_protected.pop(request_id, ()))

'''

KVM_METHOD = '''    def _arc3_session_retain(self, request: Request) -> None:
        """arcagi3 runtime_patches session-retention: a request tagged vllm_xargs arc_session leaves the cached
        blocks it holds (attention chain, decode checkpoint, prompt-tail states) protected as its session's resume
        context until the session's next finish, arc_release or VLLM_ARC3_SESSION_IDLE_S without one; its running
        protection (released prompt-tail states) ends."""
        import os
        import time

        pool = self.block_pool
        rid = request.request_id
        params = request.sampling_params
        xargs = (params.extra_args if params is not None else None) or {}
        session = xargs.get("arc_session")
        now = time.time()
        if session is not None and self.enable_caching:
            if xargs.get("arc_release"):
                # (the harness releases a game when it ends or trims its context; a release that arrived before
                # the session's newest turn finished is stale: it would drop the post-trim context)
                record = pool.arc3_sessions.get(str(session))
                if record is None or record[0] <= request.arrival_time:
                    pool.arc3_session_record(str(session), None, now)
            else:
                seen: set[int] = set()
                pairs = []
                held = [b for b, h in pool.arc3_running_protected.get(rid, ()) if b.block_hash == h]
                for m in self.coordinator.single_type_managers:
                    held += m.req_to_blocks.get(rid) or ()
                    held.append((getattr(m, "_arc3_dcb", None) or {}).get(rid))
                    held.append((getattr(m, "_retained_tail_blocks", None) or {}).get(rid))
                for block in held:
                    if (block is not None and not block.is_null and block.block_hash is not None
                            and block.block_id not in seen):
                        seen.add(block.block_id)
                        pairs.append((block, block.block_hash))
                if pairs:  # (an abort before any allocation keeps the previous turn's set)
                    pool.arc3_session_record(str(session), pairs, now)
        pool.arc3_unprotect_running(rid)
        if now - getattr(self, "_arc3_session_swept", 0.0) > 5.0:
            pool.arc3_session_expire(now, float(os.environ.get("VLLM_ARC3_SESSION_IDLE_S", "300")))
            if now - getattr(self, "_arc3_session_logged", 0.0) > 60.0:
                from vllm.logger import init_logger

                init_logger("vllm.arc3sess").info(
                    "ARC3SESS sessions=%d protected=%d running=%d protected_evictions=%d free=%d",
                    len(pool.arc3_sessions), len(pool.arc3_protected), len(pool.arc3_running_protected),
                    pool.arc3_protected_evictions, pool.get_num_free_blocks(),
                )
                self._arc3_session_logged = now
            self._arc3_session_swept = now

'''

FILES = {
    BP: [
        (
            "        self.arc3_evict_first: set[int] = set()\n",
            "        self.arc3_evict_first: set[int] = set()\n"
            "        # arcagi3 runtime_patches session-retention: block id -> [hash, holders] of the cached blocks live\n"
            "        # sessions protect; session -> (time, [(block, hash)]); running request id -> [(block, hash)]\n"
            "        self.arc3_protected: dict[int, list] = {}\n"
            "        self.arc3_sessions: dict[str, tuple] = {}\n"
            "        self.arc3_running_protected: dict[str, list] = {}\n"
            "        self.arc3_protected_evictions = 0\n",
        ),
        (
            "        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)\n",
            "        if self.arc3_protected:  # arcagi3 session-retention: live sessions' cached context goes last\n"
            "            ret: list[KVCacheBlock] = self._arc3_take_unprotected(num_blocks)\n"
            "        else:\n"
            "            ret = self.free_block_queue.popleft_n(num_blocks)\n",
        ),
        ("    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:\n",
         BP_METHODS + "    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:\n"),
        (
            "        getattr(self, \"arc3_evict_first\", set()).clear()\n",
            "        getattr(self, \"arc3_evict_first\", set()).clear()\n"
            "        for name in (\"arc3_protected\", \"arc3_sessions\", \"arc3_running_protected\"):  # session-retention\n"
            "            getattr(self, name, {}).clear()\n",
        ),
    ],
    STKM: [
        (
            "                        (block, block.block_hash) for block in released if block.block_hash is not None\n"
            "                    )\n"
            "                    self.block_pool.free_blocks(released)\n",
            "                        (block, block.block_hash) for block in released if block.block_hash is not None\n"
            "                    )\n"
            "                    self.block_pool.free_blocks(released)\n"
            "                    # arcagi3 runtime_patches session-retention: protected while the request runs (the\n"
            "                    # resume point when the next turn re-tokenizes this reply)\n"
            "                    self.block_pool.arc3_protect_running(\n"
            "                        request_id, [(b, b.block_hash) for b in released if b.block_hash is not None]\n"
            "                    )\n",
        ),
    ],
    KVM: [
        (
            "        self._arc3_register_decode_tail(request)  # arcagi3 decode-ckpt\n"
            "        self.coordinator.free(request.request_id)\n",
            "        self._arc3_register_decode_tail(request)  # arcagi3 decode-ckpt\n"
            "        self._arc3_session_retain(request)  # arcagi3 session-retention\n"
            "        self.coordinator.free(request.request_id)\n",
        ),
        ("    def _arc3_register_decode_tail(self, request: Request) -> None:\n",
         KVM_METHOD + "    def _arc3_register_decode_tail(self, request: Request) -> None:\n"),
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
    "id": "session-retention",
    "default": False,
    "requires": ["decode-ckpt"],
    "why": (
        "Session-aware prefix-cache eviction: requests tagged vllm_xargs arc_session (the harness with "
        "ARC_SESSION_XARGS=1) leave their cached resume context protected until the session's next turn finishes, "
        "it sends arc_release or VLLM_ARC3_SESSION_IDLE_S (300) pass; running requests' released prompt-tail states "
        "are protected too. Free blocks no session protects are evicted first (LRU), protected ones only when "
        "nothing else is free (ARC3SESS log: protected_evictions). Admission is unchanged."
    ),
    "files": files,
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'session-retention'.*\},\n")
if old_entry.search(s):
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"session-retention written to {APPLY}")
