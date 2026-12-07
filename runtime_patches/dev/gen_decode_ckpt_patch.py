"""gen_decode_ckpt_patch.py APPLY_PY: the decode-ckpt runtime patch (multi-turn prefix reuse of the reply).

With align-mode Mamba prefix caching and --prefix-cache-retention-interval 0, a request leaves GDN / short-conv states
only at its prompt tail (the last prefix-match-unit boundary, one unit lower with MTP), so the next turn of a chat
(previous prompt + reply + new message) hits the cache only up to there: the reply is prefilled again every turn
(measured on 403 recorded game turns: the hit is exactly that boundary in 395, ~1250 tokens recomputed per turn,
58% of the prefill of later turns; the agent re-sends the reply token-exact in 422 of 428 turns).

With VLLM_ARC3_DECODE_CKPT=U (the prefix-match unit, 128) every running request gets one extra Mamba state block per
mamba group (the decode checkpoint). When a decode step's accepted tokens cross a U boundary, the deferred RecoverSSM
commit (gdn-deferred-commit) flushes that row and stores the recurrent state at the boundary in the block (bit-exact:
the stock align checkpoint's arithmetic), and the align postprocess copies the conv windows (GDN, PLE short conv)
there. When the request finishes (stop or length), the scheduler registers the block under the prefix hash of its
last decode boundary A, and every attention group registers its tail at A as an extra key (its prompt-tail entry
stays). MTP/EAGLE hits drop one unit to recompute the draft KV of the last position, whose input is the token after
the hit; a decode-end tail records that token, and a request that has the same token there keeps the unit, so the
next turn resumes at A instead of the prompt tail. Skipped when the worker may have folded tokens past the reply
end across the next boundary (drafts after the stop token, an in-flight step: VLLM_ARC3_DECODE_CKPT_MARGIN).
VLLM_ARC3_DECODE_CKPT_RELEASE_TAIL (default 1) releases a running request's retained prompt-tail state (cached but
evictable) once its decode passed 2 units, so the extra block does not cost KV during the decode.
VLLM_ARC3_DECODE_CKPT_EVICT_FIRST (default 1): superseded states go to the front of the free queue, still cached, so
under KV pressure they go before the contexts of games waiting between turns: a decode-end tail (the mamba blocks and
the attention tail blocks) once the next turn copied it, and a request's prompt-tail state once its own decode tail
registered (until then it is the fallback resume point: the in-flight margin, short replies). 2026-10-28 e2e: without
it 3-11 whole contexts were evicted in the last 10 min; demoting released prompt tails at release instead cost the
margin turns' fallback (18-20 resumes far back, ~1.4M tokens).
VLLM_ARC3_DECODE_CKPT_SETTLE (default 1; 2026-10-29 A/B: whole-conversation re-prefills 18 -> 9): a decode-end tail the next turn copied is demoted only
once that turn holds a newer resume point (its prompt-tail states past it, checked every step, or its own decode-end
tail at its finish); otherwise it stays the game's resume point (LRU tail). 2026-10-29 (dev-diverge-log): demoting it
at the copy lost a game's only resume point when the new message stayed in the same prefix-match unit and the reply
crossed no unit boundary (~1/3 of the whole-context re-prefills).
Use with the speculative config's disable_eagle_block_drop: the EAGLE/MTP lookahead path below does not resume at
the reply end in a live server (2026-10-28: 0/24 vs 23/24 with the drop disabled).
"""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_job1/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
POOL = "vllm/v1/core/block_pool.py"
STKM = "vllm/v1/core/single_type_kv_cache_manager.py"
KVM = "vllm/v1/core/kv_cache_manager.py"
OUT = "vllm/v1/core/sched/output.py"
SCHED = "vllm/v1/core/sched/scheduler.py"
RUNNER = "vllm/v1/worker/gpu/model_runner.py"
MH = "vllm/v1/worker/gpu/model_states/mamba_hybrid.py"
MU = "vllm/v1/worker/mamba_utils.py"
OPS = "vllm/model_executor/layers/mamba/ops/arc3_gdn_recoverssm.py"

pool_edits = [
    (
        "        self.cached_block_hashes_by_block: dict[int, set[BlockHashWithGroupId]] = {}\n",
        "        self.cached_block_hashes_by_block: dict[int, set[BlockHashWithGroupId]] = {}\n"
        "        # arcagi3 runtime_patches decode-ckpt: block id -> {prefix length: the token after it} of the decode-end\n"
        "        # tails registered on the block (an EAGLE/MTP hit there may keep its last unit)\n"
        "        self.arc3_lookahead: dict[int, dict[int, int]] = {}\n"
        "        # the mamba blocks registered as decode-end tails, and the cached blocks a free puts at the front of the\n"
        "        # free queue (superseded: a decode-end tail the next turn copied, a released prompt tail)\n"
        "        self.arc3_decode_tails: set[int] = set()\n"
        "        self.arc3_evict_first: set[int] = set()\n"
        "        # decode-checkpoint block id -> the [(block, cache key)] prompt-tail states it supersedes once a next turn\n"
        "        # resumed from it\n"
        "        self.arc3_superseded: dict[int, list] = {}\n",
    ),
    (
        "        block_hashes: list[BlockHashWithGroupId] = []\n"
        "        if block.block_hash is not None:\n"
        "            block_hashes.append(block.block_hash)\n"
        "        block_hashes.extend(self.cached_block_hashes_by_block.pop(block.block_id, ()))\n",
        "        getattr(self, \"arc3_lookahead\", {}).pop(block.block_id, None)  # arcagi3 decode-ckpt\n"
        "        getattr(self, \"arc3_decode_tails\", set()).discard(block.block_id)\n"
        "        getattr(self, \"arc3_evict_first\", set()).discard(block.block_id)\n"
        "        getattr(self, \"arc3_superseded\", {}).pop(block.block_id, None)\n"
        "        block_hashes: list[BlockHashWithGroupId] = []\n"
        "        if block.block_hash is not None:\n"
        "            block_hashes.append(block.block_hash)\n"
        "        block_hashes.extend(self.cached_block_hashes_by_block.pop(block.block_id, ()))\n",
    ),
    (
        "        self.cached_block_hashes_by_block.clear()\n",
        "        self.cached_block_hashes_by_block.clear()\n"
        "        getattr(self, \"arc3_lookahead\", {}).clear()  # arcagi3 decode-ckpt\n"
        "        getattr(self, \"arc3_decode_tails\", set()).clear()\n"
        "        getattr(self, \"arc3_evict_first\", set()).clear()\n"
        "        getattr(self, \"arc3_superseded\", {}).clear()\n",
    ),
    (
        "            if block.ref_cnt == 0 and not block.is_null:\n"
        "                if block.block_hash is None or not self.enable_caching:\n",
        "            if block.ref_cnt == 0 and not block.is_null:\n"
        "                if (\n"
        "                    block.block_hash is None\n"
        "                    or not self.enable_caching\n"
        "                    # arcagi3 runtime_patches decode-ckpt: superseded states stay cached but are reused first\n"
        "                    or block.block_id in self.arc3_evict_first\n"
        "                ):\n",
    ),
]

STKM_HELPERS = r'''
# arcagi3 runtime_patches decode-ckpt: VLLM_ARC3_DECODE_CKPT = the prefix-match unit (e.g. 128; 0 = off). A finished
# request's reply stays reachable from the prefix cache up to the last unit boundary its decode crossed: the GDN
# RecoverSSM commit and the align postprocess write the states there into a per-request block (MambaManager), the
# attention groups register their tail at the same boundary next to the prompt-tail entry (FullAttentionManager).
import os as _arc3_os

ARC3_DECODE_CKPT = int(_arc3_os.environ.get("VLLM_ARC3_DECODE_CKPT", "0") or 0)
# release a running request's retained prompt-tail state once its decode checkpoint supersedes it (KV memory)
ARC3_DECODE_CKPT_RELEASE_TAIL = _arc3_os.environ.get("VLLM_ARC3_DECODE_CKPT_RELEASE_TAIL", "1") == "1"
# superseded states (a released prompt tail, a decode-end tail the next turn copied) are evicted before other cached
# blocks (the contexts of games between turns)
ARC3_DECODE_CKPT_EVICT_FIRST = _arc3_os.environ.get("VLLM_ARC3_DECODE_CKPT_EVICT_FIRST", "1") == "1"
# a decode-end tail a next turn copied is superseded only once that turn holds a newer resume point (its prompt-tail
# states past it, or its own decode-end tail); 0 = at the copy, which loses the game's only resume point when the new
# message stays in the same prefix-match unit and the reply crosses no unit boundary
ARC3_DECODE_CKPT_SETTLE = _arc3_os.environ.get("VLLM_ARC3_DECODE_CKPT_SETTLE", "1") == "1"
# tokens past the reply end the worker may still fold (drafts after the stop token, an in-flight step)
ARC3_DECODE_CKPT_MARGIN = int(_arc3_os.environ.get("VLLM_ARC3_DECODE_CKPT_MARGIN", "8") or 8)
ARC3_LOOKUP_REQUEST: list = [None]  # the request whose prefix-cache hit is being looked up (KVCacheManager)


def _arc3_lookahead_verified(
    block_pool: BlockPool,
    blocks: list[KVCacheBlock],
    hit_length: int,
    block_size: int,
    max_length: int,
    alignment_tokens: int,
) -> bool:
    """Whether an EAGLE/MTP hit may keep its last unit: it ends on a decode-end tail registered with the token that
    followed it there, and the looked-up request has the same token at that position, so the draft KV of the last
    hit position (computed from that token) is valid. Only within the coordinator's candidate length."""
    request = ARC3_LOOKUP_REQUEST[0]
    if request is None or hit_length + alignment_tokens > max_length:
        return False
    idx = (hit_length - 1) // block_size
    if idx >= len(blocks):
        return False
    token = getattr(block_pool, "arc3_lookahead", {}).get(blocks[idx].block_id, {}).get(hit_length)
    tokens = request.all_token_ids
    return token is not None and hit_length < len(tokens) and tokens[hit_length] == token
'''

FA_METHOD = r'''    def arc3_register_decode_tail(self, request: Request, num_tokens: int, token: int) -> None:
        """arcagi3 runtime_patches decode-ckpt: make the finished request's KV reachable up to ``num_tokens`` (a hash
        boundary at or before its last computed position) next to its prompt-tail entry, and record the token that
        followed it for the EAGLE/MTP hit check."""
        if not self.kv_cache_spec.prefix_cacheable or isinstance(self, CircularBufferManager):
            return
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

        hash_block_size = self.block_pool.hash_block_size
        blocks = self.req_to_blocks.get(request.request_id) or []
        if num_tokens % self.block_size:
            idx = num_tokens // self.block_size
            if idx >= len(blocks) or blocks[idx].is_null:
                return
            block = blocks[idx]
            block_hash = request.block_hashes[num_tokens // hash_block_size - 1]
            # an extra key: the block keeps its prompt-tail entry (cache_partial_block drops shorter ones)
            self.block_pool._insert_block_hash(
                make_block_hash_with_group_id(block_hash, self.kv_cache_group_id),
                block,
                num_tokens=num_tokens,
            )
        else:
            idx = num_tokens // self.block_size - 1
            if idx >= len(blocks) or blocks[idx].is_null or blocks[idx].block_hash is None:
                return
            block = blocks[idx]
        self.block_pool.arc3_lookahead.setdefault(block.block_id, {})[num_tokens] = token

'''

MAMBA_METHODS = r'''
    def arc3_register_decode_tail(self, request: Request, num_tokens: int, token: int) -> None:
        """arcagi3 runtime_patches decode-ckpt: register the request's decode-checkpoint block (the states at
        ``num_tokens``, written by the worker when its decode crossed that boundary) under the prefix hash."""
        dcb = self._arc3_dcb.get(request.request_id) if self.mamba_cache_mode == "align" else None
        if (
            dcb is None
            or request.request_id in self._arc3_dcb_unsent
            or dcb.ref_cnt != 1
            or dcb.block_hash is not None
        ):
            return
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

        block_hash = request.block_hashes[num_tokens // self.block_pool.hash_block_size - 1]
        self.block_pool._insert_block_hash(
            make_block_hash_with_group_id(block_hash, self.kv_cache_group_id),
            dcb,
            num_tokens=num_tokens,
        )
        self.block_pool.arc3_decode_tails.add(dcb.block_id)
        self._arc3_link_fallback(request.request_id, dcb)

    def _arc3_link_fallback(self, request_id: str, dcb: KVCacheBlock) -> None:
        """arcagi3 runtime_patches decode-ckpt: the request's prompt-tail states stay where they are in the free
        queue - the next turn's resume point if it does not match the reply (a re-rendering difference) - and are
        linked to the decode-checkpoint block: demoted to the front once a next turn resumed from that block."""
        linked = [(b, h) for b, h in self._arc3_released.pop(request_id, ()) if h is not None]
        tail = self._retained_tail_blocks.get(request_id)
        if tail is not None and tail.block_hash is not None:
            linked.append((tail, tail.block_hash))
        idx = self._retained_state_block_idx.get(request_id)
        if idx is not None:
            block = self.req_to_blocks[request_id][idx]
            if not block.is_null and block.block_hash is not None:
                linked.append((block, block.block_hash))
        if linked:
            self.block_pool.arc3_superseded[dcb.block_id] = linked
'''

RELEASE_TAIL = r'''            # arcagi3 runtime_patches decode-ckpt (VLLM_ARC3_DECODE_CKPT_RELEASE_TAIL=1): once the decode crossed a
            # unit boundary past its start, the decode checkpoint is the next turn's resume point; the prompt-tail
            # state stays cached, but evictable
            start = self._arc3_dcb_start.get(request_id)
            if (
                ARC3_DECODE_CKPT_RELEASE_TAIL
                and start is not None
                and processed_computed_tokens >= start + 2 * self.block_pool.hash_block_size
            ):
                released: list[KVCacheBlock] = []
                tail = self._retained_tail_blocks.pop(request_id, None)
                if tail is not None:
                    released.append(tail)
                retained_idx = self._retained_state_block_idx.pop(request_id, None)
                if retained_idx is not None:
                    blocks = self.req_to_blocks[request_id]
                    released.append(blocks[retained_idx])
                    blocks[retained_idx] = self._null_block
                if released:
                    # cached and evictable; the fallback resume point (linked to the decode tail when it registers)
                    self._arc3_released.setdefault(request_id, []).extend(
                        (block, block.block_hash) for block in released if block.block_hash is not None
                    )
                    self.block_pool.free_blocks(released)
'''

stkm_edits = [
    ("logger = init_logger(__name__)\n", "logger = init_logger(__name__)\n" + STKM_HELPERS),
    (
        "        self._pending_cow_copies.append((source_block, cow_block))\n"
        "        cow_block.ref_cnt += 1\n",
        "        self._pending_cow_copies.append((source_block, cow_block))\n"
        "        cow_block.ref_cnt += 1\n"
        "        # arcagi3 runtime_patches decode-ckpt: a decode-end tail (mamba state, attention tail) the next turn copies\n"
        "        # is superseded, and so are the prompt-tail states of the turn that left it. VLLM_ARC3_DECODE_CKPT_SETTLE=1:\n"
        "        # only once that turn holds a newer resume point (KVCacheManager._arc3_settle_consumed); until then it stays\n"
        "        # the game's resume point\n"
        "        if (\n"
        "            ARC3_DECODE_CKPT\n"
        "            and ARC3_DECODE_CKPT_EVICT_FIRST\n"
        "            and (\n"
        "                source_block.block_id in self.block_pool.arc3_decode_tails\n"
        "                or source_block.block_id in self.block_pool.arc3_lookahead\n"
        "            )\n"
        "        ):\n"
        "            pool = self.block_pool\n"
        "            if ARC3_DECODE_CKPT_SETTLE:\n"
        "                self.__dict__.setdefault(\"_arc3_consumed\", {}).setdefault(request_id, []).append(\n"
        "                    (source_block, source_block.block_hash, source_block.block_hash_num_tokens)\n"
        "                )\n"
        "            else:  # superseded at the copy (freed to the front once it ran)\n"
        "                pool.arc3_evict_first.add(source_block.block_id)\n"
        "                for block, block_hash in pool.arc3_superseded.pop(source_block.block_id, ()):\n"
        "                    if block.is_null or block.block_hash != block_hash:\n"
        "                        continue  # evicted or reused meanwhile\n"
        "                    if block.ref_cnt == 0:\n"
        "                        pool.free_block_queue.remove(block)\n"
        "                        pool.free_block_queue.prepend_n([block])\n"
        "                    else:\n"
        "                        pool.arc3_evict_first.add(block.block_id)\n",
    ),
    (
        "        # block.\n"
        "        if drop_eagle_block and hit_length > 0:\n"
        "            hit_length -= min(alignment_tokens, block_size)\n",
        "        # block.\n"
        "        if drop_eagle_block and hit_length > 0 and not (\n"
        "            # arcagi3 runtime_patches decode-ckpt: a verified decode-end tail keeps its last unit\n"
        "            ARC3_DECODE_CKPT\n"
        "            and _arc3_lookahead_verified(\n"
        "                block_pool,\n"
        "                computed_blocks[0],\n"
        "                hit_length,\n"
        "                block_size,\n"
        "                max_length,\n"
        "                alignment_tokens,\n"
        "            )\n"
        "        ):\n"
        "            hit_length -= min(alignment_tokens, block_size)\n",
    ),
    (
        "    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:\n"
        "        blocks = self.req_to_blocks[running_request_id]\n"
        "        num_common_blocks = 0\n",
        FA_METHOD
        + "    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:\n"
        "        blocks = self.req_to_blocks[running_request_id]\n"
        "        num_common_blocks = 0\n",
    ),
    (
        "            self._producer_partial_tail_reqs: dict[str, tuple[KVCacheBlock, int]] = {}\n",
        "            self._producer_partial_tail_reqs: dict[str, tuple[KVCacheBlock, int]] = {}\n"
        "            # arcagi3 runtime_patches decode-ckpt: per request one state block the GDN RecoverSSM commit writes\n"
        "            # at each prefix-match-unit boundary its decode crosses (registered when the request finishes), the\n"
        "            # block ids not yet sent to the worker, and the token count from which its decode fills the block\n"
        "            self._arc3_dcb: dict[str, KVCacheBlock] = {}\n"
        "            self._arc3_dcb_unsent: dict[str, int] = {}\n"
        "            self._arc3_dcb_start: dict[str, int] = {}\n"
        "            # the request's released prompt-tail blocks and their cache keys (demoted once its decode tail\n"
        "            # registers)\n"
        "            self._arc3_released: dict[str, list] = {}\n",
    ),
    (
        "            num_evictable_computed_blocks = self._get_num_evictable_blocks(\n"
        "                new_computed_blocks\n"
        "            )\n"
        "            return num_new_blocks + num_evictable_computed_blocks\n",
        "            num_evictable_computed_blocks = self._get_num_evictable_blocks(\n"
        "                new_computed_blocks\n"
        "            )\n"
        "            # arcagi3 runtime_patches decode-ckpt: the request's decode-checkpoint block\n"
        "            num_dcb = int(\n"
        "                bool(ARC3_DECODE_CKPT)\n"
        "                and self.enable_caching\n"
        "                and request_id not in self._arc3_dcb\n"
        "            )\n"
        "            return num_new_blocks + num_evictable_computed_blocks + num_dcb\n",
    ),
    (
        "            num_tokens = num_tokens_main_model\n"
        "            req_blocks: list[KVCacheBlock] = self.req_to_blocks[request_id]\n",
        "            num_tokens = num_tokens_main_model\n"
        "            req_blocks: list[KVCacheBlock] = self.req_to_blocks[request_id]\n"
        "            if ARC3_DECODE_CKPT and self.enable_caching and request_id not in self._arc3_dcb:\n"
        "                # arcagi3 runtime_patches decode-ckpt: counted by get_num_blocks_to_allocate; not in the block\n"
        "                # table (the worker gets it through SchedulerOutput.arc3_dcb_assign)\n"
        "                dcb = self.block_pool.get_new_blocks(1)[0]\n"
        "                self._arc3_dcb[request_id] = dcb\n"
        "                self._arc3_dcb_unsent[request_id] = dcb.block_id\n",
    ),
    (
        "                block = self._release_state_block(request_id, last_state_block_idx)\n"
        "                if block is not None:\n"
        "                    self.block_pool.free_blocks([block])\n",
        "                block = self._release_state_block(request_id, last_state_block_idx)\n"
        "                if block is not None:\n"
        "                    self.block_pool.free_blocks([block])\n" + RELEASE_TAIL,
    ),
    (
        "    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:\n"
        "        retained_tail = None\n"
        "        if self.mamba_cache_mode == \"align\":\n",
        "    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:\n"
        "        retained_tail = None\n"
        "        dcb = None\n"
        "        if self.mamba_cache_mode == \"align\":\n"
        "            # arcagi3 runtime_patches decode-ckpt\n"
        "            dcb = self._arc3_dcb.pop(request_id, None)\n"
        "            self._arc3_dcb_unsent.pop(request_id, None)\n"
        "            self._arc3_dcb_start.pop(request_id, None)\n"
        "            # prompt-tail states released but linked to no decode tail (none registered: preemption, abort, a\n"
        "            # length cap within the margin) are the request's resume point: back to the LRU tail\n"
        "            for block, block_hash in self._arc3_released.pop(request_id, ()):\n"
        "                if not block.is_null and block.block_hash == block_hash and block.ref_cnt == 0:\n"
        "                    self.block_pool.free_block_queue.remove(block)\n"
        "                    self.block_pool.free_block_queue.append(block)\n",
    ),
    (
        "        blocks = super().pop_blocks_for_free(request_id)\n"
        "        if retained_tail is None:\n"
        "            return blocks\n"
        "        # Freed last, so the copy a follow-up request resumes at is evicted last.\n"
        "        return [retained_tail, *blocks]\n",
        "        blocks = super().pop_blocks_for_free(request_id)\n"
        "        if retained_tail is not None:\n"
        "            # Freed last, so the copy a follow-up request resumes at is evicted last.\n"
        "            blocks = [retained_tail, *blocks]\n"
        "        if dcb is not None:\n"
        "            blocks = [dcb, *blocks]  # arcagi3 decode-ckpt: the reply-end state, evicted last\n"
        "        return blocks\n",
    ),
    (
        "\n\nclass CrossAttentionManager(SingleTypeKVCacheManager):\n",
        MAMBA_METHODS + "\n\nclass CrossAttentionManager(SingleTypeKVCacheManager):\n",
    ),
]

KVM_METHODS = r'''    def _arc3_register_decode_tail(self, request: Request) -> None:
        """arcagi3 runtime_patches decode-ckpt: register the finished request's decode-end tail, then settle the
        decode-end tails it copied at its start."""
        registered = self._arc3_register_decode_tail_inner(request)
        self._arc3_settle_consumed(request, registered)

    def _arc3_register_decode_tail_inner(self, request: Request) -> bool:
        """arcagi3 runtime_patches decode-ckpt: a request that finished normally (stop or length) leaves its reply
        reachable from the prefix cache up to the last prefix-match-unit boundary its decode crossed: every attention
        group registers its tail there, every mamba group its decode-checkpoint block (the GDN RecoverSSM commit and
        the conv postprocess wrote the states at that boundary into it). The worker folds no token at or past a stop
        token (the stop-aware commit), so a stopped reply's block holds that boundary; a length-capped one is skipped
        when the worker may have folded tokens past the cap across the next boundary. Returns whether it registered."""
        from vllm.v1.core import single_type_kv_cache_manager as _arc3_stkm

        unit = _arc3_stkm.ARC3_DECODE_CKPT
        if (
            not unit
            or not self.enable_caching
            or request.status
            not in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED)
            or self.block_pool.hash_block_size != unit
            or not getattr(self.coordinator, "enable_partial_hash_hits", False)
        ):
            return False
        # the worker's stop-aware commit keeps 8 stop ids per slot (mamba_hybrid ARC3_STOP_IDS: eos_token_id, then
        # stop_token_ids): with more, a stop on a later id is not clamped and the block may hold a later boundary
        params = request.sampling_params
        if params is not None and (params.eos_token_id is not None) + len(params.stop_token_ids or ()) > 8:
            return False
        mambas = [
            m for m in self.coordinator.single_type_managers if hasattr(m, "_arc3_dcb")
        ]
        starts = {m._arc3_dcb_start.get(request.request_id) for m in mambas}
        if len(starts) != 1 or None in starts:
            return False
        start = starts.pop()
        # tokens whose KV and state the decode computed (the last one is never fed)
        end = request.num_tokens - 1
        boundary = end // unit * unit
        capped = request.status == RequestStatus.FINISHED_LENGTH_CAPPED
        if (
            boundary <= start
            or (capped and (end + _arc3_stkm.ARC3_DECODE_CKPT_MARGIN) // unit != end // unit)
            or boundary // unit > len(request.block_hashes)
        ):
            return False
        token = request.all_token_ids[boundary]
        for manager in self.coordinator.single_type_managers:
            register = getattr(manager, "arc3_register_decode_tail", None)
            if register is not None and manager.enable_caching:
                register(request, boundary, token)
        return all(m._arc3_dcb.get(request.request_id) is not None
                   and m._arc3_dcb[request.request_id].block_hash is not None for m in mambas)

    def _arc3_settle_consumed(self, request: Request, registered: bool, final: bool = True) -> None:
        """arcagi3 runtime_patches decode-ckpt (VLLM_ARC3_DECODE_CKPT_SETTLE=1): the decode-end tails (reply-end
        states, attention tail) this request copied at its start are superseded once it holds a newer resume point:
        prompt-tail states past them (checked every step: right after its prefill in the usual case), or its own
        decode-end tail (at its finish). Then they and the prompt-tail states linked to them go to the front of the
        free queue, still cached. Otherwise - at its finish, after a new message within the same prefix-match unit
        and a reply that crossed no unit boundary - they are still the game's resume point: they move to the LRU tail
        with the request's own blocks. (Demoting them at the copy cost such games their whole context: the next turn
        found no state past an older block boundary.)"""
        rid = request.request_id
        consumed = [
            (m, m.__dict__.get("_arc3_consumed", {}).get(rid) or ())
            for m in self.coordinator.single_type_managers
        ]
        if not any(c for _, c in consumed):
            return
        superseded = registered
        # the position the request resumed at: where its copied reply-end states were registered
        resumed = max((pos for m, c in consumed if hasattr(m, "_arc3_dcb") for _, _, pos in c), default=None)
        if not superseded and resumed is not None:
            newest = []
            for m in self.coordinator.single_type_managers:
                if not hasattr(m, "_arc3_dcb"):
                    continue
                own = [b for b, h in m._arc3_released.get(rid, ()) if b.block_hash == h]
                tail = m._retained_tail_blocks.get(rid)
                if tail is not None:
                    own.append(tail)
                idx = m._retained_state_block_idx.get(rid)
                if idx is not None:
                    own.append(m.req_to_blocks[rid][idx])
                newest.append(max((b.block_hash_num_tokens for b in own
                                   if not b.is_null and b.block_hash is not None), default=0))
            superseded = bool(newest) and min(newest) > resumed
        if not superseded and not final:
            return
        for m in self.coordinator.single_type_managers:
            m.__dict__.get("_arc3_consumed", {}).pop(rid, None)
        pool = self.block_pool
        queue = pool.free_block_queue
        for _, blocks in consumed:
            for block, block_hash, _ in blocks:
                if block.is_null or block.block_hash != block_hash:
                    continue  # evicted or reused meanwhile
                if not superseded:
                    if block.ref_cnt == 0:
                        queue.remove(block)
                        queue.append(block)
                    continue
                for b, h in [(block, block_hash), *pool.arc3_superseded.pop(block.block_id, ())]:
                    # (a block another request holds is left to that request's free)
                    if not b.is_null and b.block_hash == h and b.ref_cnt == 0:
                        queue.remove(b)
                        queue.prepend_n([b])

    def arc3_take_dcb_assignments(self, scheduled=None, new_reqs=()) -> dict[str, dict[int, int]] | None:
        """arcagi3 runtime_patches decode-ckpt: {request id: {kv cache group id: block id}} of the decode-checkpoint
        blocks the worker does not have yet (SchedulerOutput.arc3_dcb_assign). Only for requests scheduled in this
        step: the worker drops an assignment for a request without a slot (one parked for an async KV load), and a
        block it never got must not be registered (arc3_register_decode_tail skips unsent ones). Again for a request
        the worker (re-)adds in this step: adding resets the slot's entry."""
        assign: dict[str, dict[int, int]] = {}
        new_ids = {data.req_id for data in new_reqs or ()}
        for manager in self.coordinator.single_type_managers:
            unsent = getattr(manager, "_arc3_dcb_unsent", None)
            if unsent is None:
                continue
            for request_id in new_ids:
                dcb = manager._arc3_dcb.get(request_id)
                if dcb is not None and dcb.block_hash is None:
                    unsent[request_id] = dcb.block_id
            for request_id in [r for r in unsent if scheduled is None or r in scheduled]:
                assign.setdefault(request_id, {})[manager.kv_cache_group_id] = unsent.pop(request_id)
        return assign or None

'''

kvm_edits = [
    (
        "        max_cache_hit_length = request.num_tokens - 1\n"
        "        computed_blocks, num_new_computed_tokens, num_uncached = (\n"
        "            self.coordinator.find_longest_cache_hit(\n"
        "                request.block_hashes, max_cache_hit_length\n"
        "            )\n"
        "        )\n",
        "        max_cache_hit_length = request.num_tokens - 1\n"
        "        # arcagi3 runtime_patches decode-ckpt: the request, for the EAGLE/MTP check of decode-end tails\n"
        "        from vllm.v1.core import single_type_kv_cache_manager as _arc3_stkm\n"
        "\n"
        "        _arc3_stkm.ARC3_LOOKUP_REQUEST[0] = request\n"
        "        try:\n"
        "            computed_blocks, num_new_computed_tokens, num_uncached = (\n"
        "                self.coordinator.find_longest_cache_hit(\n"
        "                    request.block_hashes, max_cache_hit_length\n"
        "                )\n"
        "            )\n"
        "        finally:\n"
        "            _arc3_stkm.ARC3_LOOKUP_REQUEST[0] = None\n",
    ),
    (
        "        new_blocks = self.coordinator.allocate_new_blocks(\n"
        "            request.request_id,\n"
        "            num_tokens_need_slot,\n"
        "            num_tokens_main_model,\n"
        "            num_encoder_tokens,\n"
        "        )\n",
        "        new_blocks = self.coordinator.allocate_new_blocks(\n"
        "            request.request_id,\n"
        "            num_tokens_need_slot,\n"
        "            num_tokens_main_model,\n"
        "            num_encoder_tokens,\n"
        "        )\n"
        "        # arcagi3 runtime_patches decode-ckpt: the decode fills a new decode-checkpoint block from here on\n"
        "        for _arc3_mgr in self.coordinator.single_type_managers:\n"
        "            if request.request_id in getattr(_arc3_mgr, \"_arc3_dcb_unsent\", ()):\n"
        "                _arc3_mgr._arc3_dcb_start.setdefault(\n"
        "                    request.request_id, request.num_tokens\n"
        "                )\n"
        "        # a decode-end tail this request copied is superseded once it holds newer prompt-tail states\n"
        "        self._arc3_settle_consumed(request, False, final=False)\n",
    ),
    (
        "        self.coordinator.free(request.request_id)\n",
        "        self._arc3_register_decode_tail(request)  # arcagi3 decode-ckpt\n"
        "        self.coordinator.free(request.request_id)\n",
    ),
    (
        "        return self.coordinator.pop_blocks_for_free(request.request_id)\n",
        "        self._arc3_register_decode_tail(request)  # arcagi3 decode-ckpt\n"
        "        return self.coordinator.pop_blocks_for_free(request.request_id)\n",
    ),
    (
        "    def remove_skipped_blocks(\n"
        "        self,\n"
        "        request_id: str,\n"
        "        processed_computed_tokens: int,\n"
        "        num_prompt_tokens: int | None = None,\n"
        "    ) -> None:\n",
        KVM_METHODS
        + "    def remove_skipped_blocks(\n"
        "        self,\n"
        "        request_id: str,\n"
        "        processed_computed_tokens: int,\n"
        "        num_prompt_tokens: int | None = None,\n"
        "    ) -> None:\n",
    ),
]

out_edits = [
    (
        "    # CoW copies to apply after zeroing new blocks and before forward.\n"
        "    kv_cache_block_copies: list[KVCacheBlockCopy] | None = None\n",
        "    # CoW copies to apply after zeroing new blocks and before forward.\n"
        "    kv_cache_block_copies: list[KVCacheBlockCopy] | None = None\n"
        "\n"
        "    # arcagi3 runtime_patches decode-ckpt: {request id: {kv cache group id: block id}} of new\n"
        "    # decode-checkpoint blocks\n"
        "    arc3_dcb_assign: dict[str, dict[int, int]] | None = None\n",
    ),
]

sched_edits = [
    (
        "            kv_cache_block_copies=pending_kv_cache_block_copies,\n",
        "            kv_cache_block_copies=pending_kv_cache_block_copies,\n"
        "            arc3_dcb_assign=getattr(  # arcagi3 runtime_patches decode-ckpt\n"
        "                self.kv_cache_manager, \"arc3_take_dcb_assignments\", lambda *_: None\n"
        "            )(num_scheduled_tokens, new_reqs_data),\n",
    ),
]

runner_edits = [
    (
        "        self.kv_caches = [\n"
        "            cache for cache in kv_caches_dict.values() if cache.device == self.device\n"
        "        ]\n",
        "        self.kv_caches = [\n"
        "            cache for cache in kv_caches_dict.values() if cache.device == self.device\n"
        "        ]\n"
        "        # arcagi3 runtime_patches decode-ckpt: the per-slot decode-checkpoint block table, rows to the layers\n"
        "        from vllm.model_executor.layers.mamba.ops import arc3_gdn_recoverssm as _arc3_gr\n"
        "\n"
        "        _arc3_gr.arc3_dcb_setup(\n"
        "            self.vllm_config,\n"
        "            self.kv_cache_config,\n"
        "            self.compilation_config.static_forward_context,\n"
        "            self.max_num_reqs,\n"
        "            self.device,\n"
        "        )\n",
    ),
    (
        "        if scheduler_output.kv_cache_block_copies:\n"
        "            copy_kv_cache_blocks_inplace(\n"
        "                self.kv_caches,\n"
        "                self.kv_cache_config.num_blocks,\n"
        "                scheduler_output.kv_cache_block_copies,\n"
        "            )\n",
        "        if scheduler_output.kv_cache_block_copies:\n"
        "            copy_kv_cache_blocks_inplace(\n"
        "                self.kv_caches,\n"
        "                self.kv_cache_config.num_blocks,\n"
        "                scheduler_output.kv_cache_block_copies,\n"
        "            )\n"
        "\n"
        "        # arcagi3 runtime_patches decode-ckpt: this step's new decode-checkpoint blocks into the slot table\n"
        "        from vllm.model_executor.layers.mamba.ops import arc3_gdn_recoverssm as _arc3_gr\n"
        "\n"
        "        _arc3_gr.arc3_dcb_assign(\n"
        "            getattr(scheduler_output, \"arc3_dcb_assign\", None),\n"
        "            self.req_states.req_id_to_index,\n"
        "        )\n",
    ),
    (
        "        self.model_state.postprocess_state(\n"
        "            idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu\n"
        "        )\n",
        "        # arcagi3 runtime_patches decode-ckpt: this step's sampled tokens, for the stop-aware commit\n"
        "        self.model_state._arc3_sampled_tokens = sampled_tokens\n"
        "        self.model_state.postprocess_state(\n"
        "            idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu\n"
        "        )\n",
    ),
]

MH_KERNEL = r'''ARC3_STOP_IDS = 8  # arcagi3 runtime_patches decode-ckpt: stop token ids kept per request slot


@triton.jit
def _arc3_stop_clamp_kernel(
    idx_mapping_ptr,  # [num_reqs] batch_idx -> req_state_idx (-1 to skip)
    num_sampled_ptr,  # [num_reqs]
    sampled_ptr,  # [num_reqs, num_cols] this step's sampled tokens (accepted drafts, then the bonus)
    sampled_stride,
    num_cols,
    stop_ids_ptr,  # [max_num_reqs, NSTOP] -1 padded
    stopped_ptr,  # [max_num_reqs] the request's reply ended
    num_computed_ptr,  # [max_num_reqs] post-step
    eff_sampled_ptr,  # out [num_reqs]
    eff_accepted_ptr,  # out [max_num_reqs]
    eff_computed_ptr,  # out [max_num_reqs]
    MAXS: tl.constexpr,
    NSTOP: tl.constexpr,
):
    """arcagi3 runtime_patches decode-ckpt: the step inputs the GDN commit may fold - those before the first stop
    token among the sampled ones (input i + 1 is sampled token i), none once the reply has ended (the in-flight step
    after it) - and, for the decode-checkpoint conv copy, that count and the matching post-step position."""
    row = tl.program_id(0)
    n = tl.load(num_sampled_ptr + row)
    req = tl.load(idx_mapping_ptr + row)
    if req < 0:
        tl.store(eff_sampled_ptr + row, n)
        return
    cols = tl.arange(0, MAXS)
    toks = tl.load(
        sampled_ptr + row * sampled_stride + cols, mask=(cols < n) & (cols < num_cols), other=-2
    ).to(tl.int64)
    ids = tl.load(stop_ids_ptr + req * NSTOP + tl.arange(0, NSTOP))
    is_stop = tl.sum(((toks[:, None] == ids[None, :]) & (ids[None, :] >= 0)).to(tl.int32), axis=1) > 0
    first = tl.min(tl.where(is_stop, cols, MAXS), axis=0)
    stopped = tl.load(stopped_ptr + req)
    n_eff = tl.where(stopped != 0, 0, tl.minimum(n, first + 1))
    tl.store(eff_sampled_ptr + row, n_eff)
    if (stopped == 0) & (first < MAXS):
        tl.store(stopped_ptr + req, 1)
    tl.store(eff_accepted_ptr + req, n_eff)
    tl.store(eff_computed_ptr + req, tl.load(num_computed_ptr + req) - n + n_eff)


'''

mh_edits = [
    (
        "        self.num_accepted_tokens_gpu = torch.ones(\n"
        "            self.max_num_reqs, dtype=torch.int32, device=self.device\n"
        "        )\n",
        "        self.num_accepted_tokens_gpu = torch.ones(\n"
        "            self.max_num_reqs, dtype=torch.int32, device=self.device\n"
        "        )\n"
        "        # arcagi3 runtime_patches decode-ckpt: per request slot the token ids that end its reply and whether it\n"
        "        # ended, for the stop-aware commit (the GDN state and the decode-checkpoint blocks stop at the stop token)\n"
        "        from vllm.model_executor.layers.mamba.ops import arc3_gdn_recoverssm as _arc3_gr\n"
        "\n"
        "        self._arc3_stop_ids = None\n"
        "        self._arc3_sampled_tokens = None\n"
        "        if _arc3_gr.ARC3_DCB_UNIT > 0:\n"
        "            self._arc3_stop_ids = torch.full(\n"
        "                (self.max_num_reqs, ARC3_STOP_IDS), -1, dtype=torch.int64, device=self.device\n"
        "            )\n"
        "            self._arc3_stopped = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=self.device)\n"
        "            self._arc3_eff = torch.zeros(3, self.max_num_reqs, dtype=torch.int32, device=self.device)\n",
    ),
    (
        "        _arc3_gr.reset_gdn_defer_history(req_index)\n",
        "        _arc3_gr.reset_gdn_defer_history(req_index)\n"
        "        _arc3_gr.arc3_dcb_reset(req_index)  # arcagi3 decode-ckpt: no checkpoint block until one is assigned\n"
        "        if self._arc3_stop_ids is not None:\n"
        "            # arcagi3 runtime_patches decode-ckpt: the scheduler's stop rule (check_stop): eos_token_id (None\n"
        "            # with ignore_eos) and stop_token_ids\n"
        "            params = new_req_data.sampling_params\n"
        "            stop_ids = []\n"
        "            if params is not None:\n"
        "                if params.eos_token_id is not None:\n"
        "                    stop_ids.append(int(params.eos_token_id))\n"
        "                stop_ids.extend(int(t) for t in (params.stop_token_ids or ()))\n"
        "            row = torch.full((ARC3_STOP_IDS,), -1, dtype=torch.int64)\n"
        "            if stop_ids:\n"
        "                row[: min(len(stop_ids), ARC3_STOP_IDS)] = torch.tensor(stop_ids[:ARC3_STOP_IDS])\n"
        "            self._arc3_stop_ids[req_index].copy_(row)\n"
        "            self._arc3_stopped[req_index].zero_()\n",
    ),
    (
        "        # Chunked prefill does not sample a token, so num_sampled can be 0.\n"
        "        # Mamba treats num_accepted_tokens=1 as the neutral non-spec value.\n"
        "        num_reqs = idx_mapping.shape[0]\n",
        "        # Chunked prefill does not sample a token, so num_sampled can be 0.\n"
        "        # Mamba treats num_accepted_tokens=1 as the neutral non-spec value.\n"
        "        num_reqs = idx_mapping.shape[0]\n"
        "        # arcagi3 runtime_patches decode-ckpt: the GDN commit and the decode-checkpoint copies fold no token at\n"
        "        # or past the request's stop token, nor in the in-flight step after it (the reply's last unit boundary\n"
        "        # state stays in the decode-checkpoint block); the other state updates keep num_sampled\n"
        "        arc3_sampled = num_sampled\n"
        "        arc3_eff = None\n"
        "        arc3_tokens = self._arc3_sampled_tokens\n"
        "        self._arc3_sampled_tokens = None\n"
        "        if (\n"
        "            arc3_tokens is not None\n"
        "            and self._arc3_stop_ids is not None\n"
        "            and num_reqs\n"
        "            and not isinstance(num_sampled, int)\n"
        "            and num_computed_tokens is not None\n"
        "        ):\n"
        "            arc3_eff = self._arc3_eff\n"
        "            _arc3_stop_clamp_kernel[(num_reqs,)](\n"
        "                idx_mapping,\n"
        "                num_sampled,\n"
        "                arc3_tokens,\n"
        "                arc3_tokens.stride(0),\n"
        "                arc3_tokens.shape[1],\n"
        "                self._arc3_stop_ids,\n"
        "                self._arc3_stopped,\n"
        "                num_computed_tokens,\n"
        "                arc3_eff[0],\n"
        "                arc3_eff[1],\n"
        "                arc3_eff[2],\n"
        "                MAXS=triton.next_power_of_2(max(arc3_tokens.shape[1], 2)),\n"
        "                NSTOP=ARC3_STOP_IDS,\n"
        "            )\n"
        "            arc3_sampled = arc3_eff[0, :num_reqs]\n",
    ),
    (
        "        if self.recoverssm is not None:\n"
        "            self.recoverssm.commit_step(\n"
        "                num_sampled,\n",
        "        if self.recoverssm is not None:\n"
        "            self.recoverssm.commit_step(\n"
        "                arc3_sampled,  # arcagi3 decode-ckpt: stop-aware\n",
    ),
    (
        "@triton.jit\ndef _scatter_num_accepted_kernel(\n",
        MH_KERNEL + "@triton.jit\ndef _scatter_num_accepted_kernel(\n",
    ),
    (
        "        # Align: save the running state to the block-aligned position when\n"
        "        # spec-decode acceptance leaves the sequence non-block-aligned (mirrors\n",
        "        # arcagi3 runtime_patches decode-ckpt: the conv windows at the prefix-match-unit boundary a\n"
        "        # decode step crossed, into the request's decode-checkpoint blocks (the GDN RecoverSSM commit\n"
        "        # stored the recurrent states); before the align postprocess resets num_accepted_tokens\n"
        "        if (\n"
        "            self._align_mode\n"
        "            and num_computed_tokens is not None\n"
        "            and self._mamba_ctx is not None\n"
        "        ):\n"
        "            self._mamba_ctx.arc3_run_dcb_conv_copy(\n"
        "                num_reqs,\n"
        "                self.num_accepted_tokens_gpu if arc3_eff is None else arc3_eff[1],\n"
        "                self._mamba_state_idx_gpu,\n"
        "                num_computed_tokens if arc3_eff is None else arc3_eff[2],\n"
        "                idx_mapping,\n"
        "            )\n"
        "\n"
        "        # Align: save the running state to the block-aligned position when\n"
        "        # spec-decode acceptance leaves the sequence non-block-aligned (mirrors\n",
    ),
]

MU_KERNEL = r'''@triton.jit(do_not_specialize=["num_reqs"])
def _arc3_dcb_conv_copy_kernel(
    num_accepted_tokens_ptr,
    mamba_state_idx_ptr,
    new_num_computed_tokens_ptr,
    idx_mapping_ptr,
    dcb_ptr,
    dcb_stride_group,
    block_table_ptrs_ptr,
    block_table_stride_req: tl.int64,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    num_reqs,
    UNIT: tl.constexpr,
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
):
    """arcagi3 runtime_patches decode-ckpt: ``postprocess_mamba_fused_kernel``'s conv-window copy with the
    prefix-match unit as the block size and the request's decode-checkpoint block as the destination. Grid
    (num_reqs, num_states); recurrent states are skipped (the GDN RecoverSSM commit stores them)."""
    batch_idx = tl.program_id(0)
    state_idx = tl.program_id(1)
    if batch_idx >= num_reqs:
        return
    req_idx = tl.load(idx_mapping_ptr + batch_idx)
    if req_idx < 0:
        return
    conv_width = tl.load(state_conv_widths_ptr + state_idx)
    if conv_width <= 0:
        return
    group_idx = tl.load(state_group_indices_ptr + state_idx).to(tl.int64)
    dest_block_id = tl.load(dcb_ptr + group_idx * dcb_stride_group + req_idx).to(tl.int64)
    if dest_block_id <= 0:
        return
    num_accepted = tl.load(num_accepted_tokens_ptr + req_idx)
    new_num_computed = tl.load(new_num_computed_tokens_ptr + req_idx)
    num_tokens_running_state = new_num_computed - num_accepted + 1
    boundary = (new_num_computed // UNIT) * UNIT
    if boundary < num_tokens_running_state:
        return
    token_bias = boundary - num_tokens_running_state
    src_col = tl.load(mamba_state_idx_ptr + req_idx)
    group_base_addr = tl.load(block_table_ptrs_ptr + group_idx)
    block_table_base = (
        group_base_addr.to(tl.pointer_type(tl.int32))
        + batch_idx * block_table_stride_req
    )
    src_col_ok = (src_col >= 0) & (src_col < block_table_stride_req)
    src_block_id = tl.load(block_table_base + src_col, mask=src_col_ok, other=-1).to(
        tl.int64
    )
    if src_block_id <= 0:
        return
    state_base_addr = tl.load(state_base_addrs_ptr + state_idx)
    state_block_stride = tl.load(state_block_strides_ptr + state_idx)
    state_elem_size = tl.load(state_elem_sizes_ptr + state_idx)
    src_block_addr = state_base_addr + src_block_id * state_block_stride
    dst_addr = state_base_addr + dest_block_id * state_block_stride
    num_dst_tokens = conv_width - token_bias
    if CONV_STATE_DIM_FIRST:
        # DS layout: the window is the last axis of every dim row
        dim_rows = tl.load(state_dim_row_count_ptr + state_idx)
        row_stride = tl.load(state_dim_row_stride_ptr + state_idx)
        offsets = tl.arange(0, COPY_BLOCK_SIZE)
        for token_idx in range(0, num_dst_tokens):
            for row_base in range(0, dim_rows, COPY_BLOCK_SIZE):
                rows = row_base + offsets
                mask = rows < dim_rows
                src_byte_addr = (
                    src_block_addr
                    + rows * row_stride
                    + (token_idx + token_bias) * state_elem_size
                )
                dst_byte_addr = (
                    dst_addr + rows * row_stride + token_idx * state_elem_size
                )
                if state_elem_size == 2:
                    data_u16 = tl.load(
                        src_byte_addr.to(tl.pointer_type(tl.uint16)), mask=mask
                    )
                    tl.store(
                        dst_byte_addr.to(tl.pointer_type(tl.uint16)), data_u16, mask=mask
                    )
                elif state_elem_size == 4:
                    data_u32 = tl.load(
                        src_byte_addr.to(tl.pointer_type(tl.uint32)), mask=mask
                    )
                    tl.store(
                        dst_byte_addr.to(tl.pointer_type(tl.uint32)), data_u32, mask=mask
                    )
                else:
                    for byte_idx in range(0, state_elem_size):
                        data_u8 = tl.load(
                            (src_byte_addr + byte_idx).to(tl.pointer_type(tl.uint8)),
                            mask=mask,
                        )
                        tl.store(
                            (dst_byte_addr + byte_idx).to(tl.pointer_type(tl.uint8)),
                            data_u8,
                            mask=mask,
                        )
        return
    # SD layout: whole token rows (distinct blocks: one vectorized copy)
    token_bytes = tl.load(state_inner_sizes_ptr + state_idx) * state_elem_size
    _memcpy_u64_tiled(
        src_block_addr + token_bias.to(tl.int64) * token_bytes,
        dst_addr,
        num_dst_tokens.to(tl.int64) * token_bytes,
        batch_idx * 0,  # tile 0 (a tensor: the helper widens it)
        COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,
        NUM_TILES=1,
    )


'''

MU_METHOD = r'''
    def arc3_run_dcb_conv_copy(
        self,
        num_reqs: int,
        num_accepted_tokens_gpu: torch.Tensor,
        state_idx_gpu: torch.Tensor,
        new_num_computed_tokens_gpu: torch.Tensor,
        idx_mapping: torch.Tensor,
    ) -> None:
        """arcagi3 runtime_patches decode-ckpt: copy the conv windows at the prefix-match-unit boundary each
        request's accepted tokens crossed into its decode-checkpoint blocks (before the align postprocess resets
        ``num_accepted_tokens_gpu``)."""
        from vllm.model_executor.layers.mamba.ops import arc3_gdn_recoverssm as _arc3_gr

        table, _, group_ids, _ = _arc3_gr.ARC3_DCB
        if table is None or num_reqs == 0 or not self.is_initialized:
            return
        assert list(group_ids) == list(self.mamba_group_ids), (
            "decode-ckpt table rows do not match the mamba groups"
        )
        _arc3_dcb_conv_copy_kernel[(num_reqs, self.num_states)](
            num_accepted_tokens_gpu,
            state_idx_gpu,
            new_num_computed_tokens_gpu,
            idx_mapping,
            table,
            table.stride(0),
            self.block_table_ptrs,
            self.block_table_stride_req,
            self.state_base_addrs,
            self.state_block_strides,
            self.state_elem_sizes,
            self.state_inner_sizes,
            self.state_conv_widths,
            self.state_group_indices,
            self.state_dim_row_count,
            self.state_dim_row_stride,
            num_reqs,
            UNIT=_arc3_gr.ARC3_DCB_UNIT,
            COPY_BLOCK_SIZE=1024,
            CONV_STATE_DIM_FIRST=is_conv_state_dim_first(),
        )
'''

mu_edits = [
    (
        "@triton.jit\ndef batch_memcpy_kernel(src_ptrs, dst_ptrs, sizes, BLOCK_SIZE: tl.constexpr):\n",
        MU_KERNEL + "@triton.jit\ndef batch_memcpy_kernel(src_ptrs, dst_ptrs, sizes, BLOCK_SIZE: tl.constexpr):\n",
    ),
    (
        "                TEMPORAL_SKIP\n"
        "                if self.recovered_temporal_states\n"
        "                else TEMPORAL_ACCEPTED_SLOT\n"
        "            ),\n"
        "        )\n"
        "\n"
        "\n"
        "@dataclasses.dataclass\n"
        "class MambaBuffers:\n",
        "                TEMPORAL_SKIP\n"
        "                if self.recovered_temporal_states\n"
        "                else TEMPORAL_ACCEPTED_SLOT\n"
        "            ),\n"
        "        )\n"
        + MU_METHOD
        + "\n"
        "\n"
        "@dataclasses.dataclass\n"
        "class MambaBuffers:\n",
    ),
]

OPS_FUNCS = r'''

def _arc3_dcb_row(layers):
    """arcagi3 runtime_patches decode-ckpt: the group's row of the decode-checkpoint table (None when off). The
    scheduler registers these blocks as cached states, so a GDN group that could not write them must not run."""
    if ARC3_DCB_UNIT <= 0:

        return None
    row = getattr(layers[0], "arc3_dcb_row", None)
    if row is None or getattr(layers[0], "arc3_defer_hist", None) is None:
        raise RuntimeError(
            "VLLM_ARC3_DECODE_CKPT needs the deferred RecoverSSM commit (gdn-deferred-commit, VLLM_ARC3_GDN_DEFER) "
            "and the decode-checkpoint table (arc3_dcb_setup)"
        )

    return row


def arc3_dcb_setup(vllm_config, kv_cache_config, forward_context, max_num_reqs, device) -> None:
    """Allocate the per-slot decode-checkpoint table (a row per mamba group, -1 = no block) and give the layers of
    each mamba group its row. Refuses configurations whose decode would not write the blocks."""
    if ARC3_DCB_UNIT <= 0:

        return
    from vllm.config.vllm import is_arc3_gdn_recoverssm_enabled
    from vllm.v1.worker.mamba_utils import get_mamba_group_ids, get_mamba_groups

    if (
        ARC3_DEFER_HIST <= 0
        or vllm_config.num_speculative_tokens <= 0
        or not is_arc3_gdn_recoverssm_enabled()
    ):
        raise RuntimeError(
            "VLLM_ARC3_DECODE_CKPT needs MTP with GDN RecoverSSM and the deferred commit (VLLM_ARC3_GDN_DEFER)"
        )
    ARC3_DCB[:] = [None, None, None, False]
    if vllm_config.cache_config.mamba_cache_mode != "align":

        return
    group_ids = get_mamba_group_ids(get_mamba_groups(kv_cache_config))
    table = torch.full((len(group_ids), max_num_reqs), -1, dtype=torch.int32, device=device)
    host = torch.full((len(group_ids), max_num_reqs), -1, dtype=torch.int32)
    ARC3_DCB[:] = [table, host, list(group_ids), False]
    for row, group_id in enumerate(group_ids):
        for layer_name in kv_cache_config.kv_cache_groups[group_id].layer_names:
            layer = forward_context.get(layer_name)
            if layer is not None:
                layer.arc3_dcb_row = table[row]


def arc3_dcb_reset(slot: int) -> None:
    """A request (re)starts in ``slot``: no decode-checkpoint block until the scheduler assigns one."""
    if ARC3_DCB[0] is not None:
        ARC3_DCB[1][:, slot] = -1
        ARC3_DCB[3] = True


def arc3_dcb_assign(assign, req_id_to_index) -> None:
    """Enter this step's new decode-checkpoint blocks ({request id: {kv cache group id: block id}}) and copy the
    table to the GPU if it changed (from a fresh pinned copy: an earlier copy may still be in flight)."""
    table, host, group_ids, dirty = ARC3_DCB
    if table is None:

        return
    for req_id, blocks in (assign or {}).items():
        slot = req_id_to_index.get(req_id)
        if slot is None:
            continue
        for row, group_id in enumerate(group_ids):
            host[row, slot] = blocks.get(group_id, -1)
        dirty = True
    if dirty:
        table.copy_(host.pin_memory(), non_blocking=True)
        ARC3_DCB[3] = False
'''

ops_edits = [
    (
        "ARC3_HIST_LENGTHS: list = []  # every layer's history lengths (reset when a request starts)\n",
        "ARC3_HIST_LENGTHS: list = []  # every layer's history lengths (reset when a request starts)\n"
        "# arcagi3 runtime_patches decode-ckpt: VLLM_ARC3_DECODE_CKPT = the prefix-match unit (e.g. 128; 0 = off); the\n"
        "# decode-checkpoint block table [mamba groups, request slots] (GPU), its host copy, the mamba group ids of its\n"
        "# rows, whether the host copy changed\n"
        "ARC3_DCB_UNIT = int(_arc3_os.environ.get(\"VLLM_ARC3_DECODE_CKPT\", \"0\") or 0)\n"
        "ARC3_DCB: list = [None, None, None, False]\n",
    ),
    (
        "    defer: tuple | None = None  # arcagi3 gdn-deferred-commit: (histories, address tensors...)\n",
        "    defer: tuple | None = None  # arcagi3 gdn-deferred-commit: (histories, address tensors...)\n"
        "    arc3_dcb_row: Any = None  # arcagi3 decode-ckpt: [request slots] this group's decode-checkpoint blocks\n",
    ),
    (
        "            defer=_arc3_defer_context(layers, device),\n        )\n",
        "            defer=_arc3_defer_context(layers, device),\n"
        "            arc3_dcb_row=_arc3_dcb_row(layers),\n"
        "        )\n",
    ),
    # the flush kernel: rows crossing a unit boundary with a decode-checkpoint block flush and store it
    (
        "    row_slot,\n    source_blocks,\n    query_start_loc,\n    num_sampled,\n    request_indices,\n"
        "    num_computed_tokens,\n    block_table,\n    stride_source_blocks,\n    stride_block_table_row,\n",
        "    row_slot,\n    source_blocks,\n    query_start_loc,\n    num_sampled,\n    request_indices,\n"
        "    num_computed_tokens,\n    block_table,\n    dcb_row,\n    stride_source_blocks,\n    stride_block_table_row,\n",
    ),
    (
        "    ALIGN_MODE: tl.constexpr,\n):\n    \"\"\"Flush the rows that cross a mamba block boundary",
        "    ALIGN_MODE: tl.constexpr,\n    UNIT: tl.constexpr = 0,\n):\n    \"\"\"Flush the rows that cross a mamba block boundary",
    ),
    (
        "    computed = tl.load(num_computed_tokens + batch_row).to(tl.int64)\n"
        "    boundary_col = computed // MAMBA_BLOCK_SIZE\n"
        "    boundary_len = ((boundary_col + 1) * MAMBA_BLOCK_SIZE - computed).to(tl.int32)\n"
        "    if (boundary_len > commit_len) | (boundary_col >= block_table_width):\n"
        "\n"
        "        return\n"
        "    target_block = tl.load(block_table + batch_row * stride_block_table_row + boundary_col).to(tl.int64)\n"
        "    slot = tl.load(row_slot + batch_row).to(tl.int64)\n",
        "    computed = tl.load(num_computed_tokens + batch_row).to(tl.int64)\n"
        "    boundary_col = computed // MAMBA_BLOCK_SIZE\n"
        "    boundary_len = ((boundary_col + 1) * MAMBA_BLOCK_SIZE - computed).to(tl.int32)\n"
        "    crosses_block = (boundary_len <= commit_len) & (boundary_col < block_table_width)\n"
        "    slot = tl.load(row_slot + batch_row).to(tl.int64)\n"
        "    # arcagi3 runtime_patches decode-ckpt: a row whose accepted tokens cross a prefix-match-unit boundary and that\n"
        "    # has a decode-checkpoint block flushes too, storing the state at that boundary there (a step's window is\n"
        "    # shorter than the unit: one boundary at most; a block boundary is a unit boundary)\n"
        "    dcb_block = tl.full([], -1, tl.int64)\n"
        "    unit_len = boundary_len\n"
        "    if UNIT > 0:\n"
        "        dcb_block = tl.load(dcb_row + slot).to(tl.int64)\n"
        "        unit_len = (((computed // UNIT) + 1) * UNIT - computed).to(tl.int32)\n"
        "    crosses_unit = (dcb_block > 0) & (unit_len <= commit_len)\n"
        "    if (crosses_block == 0) & (crosses_unit == 0):\n"
        "\n"
        "        return\n"
        "    target_block = tl.load(\n"
        "        block_table + batch_row * stride_block_table_row + boundary_col, mask=crosses_block, other=0\n"
        "    ).to(tl.int64)\n",
    ),
    (
        "    checkpoint_at = base + boundary_len - 1\n"
        "    for j in range(0, base + commit_len):\n",
        "    checkpoint_at = base + boundary_len - 1\n"
        "    dcb_at = base + unit_len - 1  # arcagi3 decode-ckpt\n"
        "    p_dcb = state_pointer + tl.maximum(dcb_block, 0) * block_stride + head_offsets\n"
        "    for j in range(0, base + commit_len):\n",
    ),
    (
        "        if j == checkpoint_at:\n"
        "            if (target_block > 0) & (target_block != source_block):\n"
        "                tl.store(p_target, b_h.to(p_target.dtype.element_ty), mask=mask_h)\n"
        "    tl.store(p_source, b_h.to(p_source.dtype.element_ty), mask=mask_h)\n",
        "        if j == checkpoint_at:\n"
        "            if (target_block > 0) & (target_block != source_block):\n"
        "                tl.store(p_target, b_h.to(p_target.dtype.element_ty), mask=mask_h)\n"
        "        if UNIT > 0:\n"
        "            if crosses_unit & (j == dcb_at):\n"
        "                tl.store(p_dcb, b_h.to(p_dcb.dtype.element_ty), mask=mask_h)\n"
        "    tl.store(p_source, b_h.to(p_source.dtype.element_ty), mask=mask_h)\n",
    ),
    # the count kernel: those rows' histories restart empty
    (
        "    row_slot,\n    source_blocks,\n    query_start_loc,\n    num_sampled,\n    request_indices,\n"
        "    num_computed_tokens,\n    block_table,\n    stride_source_blocks,\n    block_table_width,\n",
        "    row_slot,\n    source_blocks,\n    query_start_loc,\n    num_sampled,\n    request_indices,\n"
        "    num_computed_tokens,\n    block_table,\n    dcb_row,\n    stride_source_blocks,\n    block_table_width,\n",
    ),
    (
        "    ALIGN_MODE: tl.constexpr,\n):\n    \"\"\"After the flush kernel:",
        "    ALIGN_MODE: tl.constexpr,\n    UNIT: tl.constexpr = 0,\n):\n    \"\"\"After the flush kernel:",
    ),
    (
        "            if (boundary_len <= commit_len) & (boundary_col < block_table_width):\n"
        "                new_len = 0  # flushed by the commit kernel\n",
        "            if (boundary_len <= commit_len) & (boundary_col < block_table_width):\n"
        "                new_len = 0  # flushed by the commit kernel\n"
        "            if UNIT > 0:\n"
        "                # arcagi3 runtime_patches decode-ckpt: flushed at the prefix-match-unit boundary\n"
        "                dcb_block = tl.load(dcb_row + slot).to(tl.int64)\n"
        "                unit_len = (((computed // UNIT) + 1) * UNIT - computed).to(tl.int32)\n"
        "                if (dcb_block > 0) & (unit_len <= commit_len):\n"
        "                    new_len = 0\n",
    ),
    # the launches
    (
        "    row_slot = ARC3_ROW_SLOT[0]\n    if block_table is not None:\n",
        "    row_slot = ARC3_ROW_SLOT[0]\n"
        "    # arcagi3 runtime_patches decode-ckpt: this group's decode-checkpoint blocks (align mode only)\n"
        "    dcb = context.arc3_dcb_row\n"
        "    unit = ARC3_DCB_UNIT if dcb is not None and block_table is not None else 0\n"
        "    if dcb is None:\n"
        "        dcb = row_slot  # not read (UNIT = 0)\n"
        "    if block_table is not None:\n",
    ),
    (
        "            source_blocks, query_start_loc, num_sampled, request_indices, num_computed_tokens, block_table,\n"
        "            source_blocks.stride(0), block_table.stride(0), block_table.shape[1], num_rows,\n",
        "            source_blocks, query_start_loc, num_sampled, request_indices, num_computed_tokens, block_table, dcb,\n"
        "            source_blocks.stride(0), block_table.stride(0), block_table.shape[1], num_rows,\n",
    ),
    (
        "            MAMBA_BLOCK_SIZE=mamba_block_size or 1, num_warps=COMMIT_NUM_WARPS, num_stages=2,\n",
        "            MAMBA_BLOCK_SIZE=mamba_block_size or 1, UNIT=unit, num_warps=COMMIT_NUM_WARPS, num_stages=2,\n",
    ),
    (
        "        source_blocks, query_start_loc, num_sampled, request_indices, num_computed_tokens, block_table,\n"
        "        source_blocks.stride(0), 0 if block_table is None else block_table.shape[1], num_rows,\n",
        "        source_blocks, query_start_loc, num_sampled, request_indices, num_computed_tokens, block_table, dcb,\n"
        "        source_blocks.stride(0), 0 if block_table is None else block_table.shape[1], num_rows,\n",
    ),
    (
        "        RECORD_ROWS=record_rows, MAMBA_BLOCK_SIZE=mamba_block_size or 1, num_warps=1,\n",
        "        RECORD_ROWS=record_rows, MAMBA_BLOCK_SIZE=mamba_block_size or 1, UNIT=unit, num_warps=1,\n",
    ),
    (
        "\n\n__all__ = [\n",
        OPS_FUNCS + "\n\n__all__ = [\n",
    ),
]

FILES = (
    (POOL, pool_edits),
    (STKM, stkm_edits),
    (KVM, kvm_edits),
    (OUT, out_edits),
    (SCHED, sched_edits),
    (RUNNER, runner_edits),
    (MH, mh_edits),
    (MU, mu_edits),
    (OPS, ops_edits),
)
for path, edits in FILES:
    text = open(SITE + path).read()
    for old, new in edits:
        c = text.count(old)
        if c != 1:
            sys.exit(f"{path}: old text occurs {c} times: {old[:90]!r}")
        text = text.replace(old, new)
        if text.count(new) != 1:
            sys.exit(f"{path}: new text not unique after the edit: {new[:90]!r}")
print("all anchors unique in the patched runtime")
entry = {
    "id": "decode-ckpt",
    "default": False,
    "requires": ["gdn-deferred-commit"],
    "why": (
        "Multi-turn prefix reuse of the reply (VLLM_ARC3_DECODE_CKPT=128, the prefix-match unit): align-mode Mamba "
        "caching leaves states only at the prompt tail, so every turn re-prefilled the previous reply (~1250 tokens "
        "per game turn). Each running request gets a decode-checkpoint state block per mamba group; when a decode "
        "step crosses a unit boundary the deferred RecoverSSM commit flushes the row and stores the recurrent state "
        "there (bit-exact, the stock checkpoint arithmetic) and the align postprocess copies the conv windows; a "
        "request that finishes (stop / length) registers the block under its last decode boundary's prefix hash and "
        "the attention tails there as extra keys, with the lookahead token so MTP hits keep that unit."
    ),
    "files": [{"file": path, "edits": edits} for path, edits in FILES],
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'decode-ckpt'.*\},\n")
if old_entry.search(s):  # in place: gdn-verify-mma is written against it
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"decode-ckpt written to {APPLY}")
