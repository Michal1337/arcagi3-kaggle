"""Junction pins: a first call resumes at the end of the shared system prompt, a post-trim prompt at the end of its task
message.

Why (crash_repro 1934049 debug lines, 1934072 token dump): every session's first prompt shares its first 4,105 tokens
(the system message, then '<|im_start|>user\\n'), and a post-trim prompt keeps exactly the system message + the task
message (~9,029 tokens) -- yet both hit NOTHING: the hit needs a GDN / PLE state at its position and an attention entry
there (one hash unit above it with the EAGLE/MTP block drop), and those exist only where a prefill chunk ended (full
2,304-token blocks; the prompt's own tail, freed when that request ends) -- the first full block's state sits at
2,304, which the drop puts out of reach, and the first call's tail is evicted hours before the session's first trim.

Per prompt, two junctions J: after the '<|im_start|>user\\n' that follows the first '<|im_end|>' (the system prompt's end)
and after the second '<|im_end|>\\n' (the first user message's end). A = J's 128 boundary, P = A - 128 with the block
drop (A without). While no pin exists for the prompt's hash at P:
  scheduler   a prefill chunk crossing P ends AT P (_mamba_block_aligned_split's stops), so the state there is exact;
  allocation  the next allocation (nothing has overwritten it yet) copies each GDN / PLE group's running state block
              into a fresh block (the KV-block copy the prompt-tail CoW uses); once the prefill passes A, each attention
              group's block holding A likewise; the copies are held by a global registry keyed by the hash at P;
  next step   the copies' prefix-cache entries are registered one scheduler step later -- the copy has run before any
              request scheduled from then on can copy from it (same stream / PP stage order);
  lifetime    every request whose prompt carries a pin's hash at P touches it (a running session's every turn does);
              a pin untouched for ARC_JUNCTION_PIN_IDLE_S (1800) or beyond ARC_JUNCTION_PIN_MAX (64, least recently
              touched first) goes back to the pool as a cached block; a prefix-cache reset releases them all first.
Two sessions of the same task carry the same hash at P: the second one hits the first one's pin (one pin, shared,
read-only -- a hit copies it, as any partial hit), and pin creation is keyed and checked in the scheduler thread, so
two prefills ending at P in one step create one pin. Memory: 2 GDN/PLE + 2 attention blocks per pin (the system
prompt's one pin + one per live task).

Off unless ARC_JUNCTION_PIN=1. Since 2026-10-28 only the system prompt's pin by default (user: "we dont need the task
pins"): ARC_JUNCTION_PIN_TASK=1 brings back the task-message pins, which held 41-46 pins x 4 blocks of the pool in the
eval runs for ~2k tokens of reuse per trim (with the EAGLE drop off a post-trim prompt resumes at the task message's
last full 2,304 block). Apply after decode_tail_patch (anchors are stock lines it leaves in place).
    python3 junction_pin_patch.py SITE_PACKAGES      (idempotent; keeps *.orig_jpin backups)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# JUNCTION_PIN_PATCH"

KVM_IMPORT_OLD = "import itertools\n"
KVM_IMPORT_NEW = "import itertools\nimport os as _arc_jos  " + MARK + "\n"
KVM_UNIT_OLD = "\nclass KVCacheManager:\n"
KVM_UNIT_NEW = ('''
_ARC_JPIN = _arc_jos.environ.get("ARC_JUNCTION_PIN", "0") == "1"  ''' + MARK + '''
_ARC_JPIN_MAX = int(_arc_jos.environ.get("ARC_JUNCTION_PIN_MAX", "64"))
_ARC_JPIN_IDLE_S = float(_arc_jos.environ.get("ARC_JUNCTION_PIN_IDLE_S", "1800"))
_ARC_JPIN_RESERVE = int(_arc_jos.environ.get("ARC_JUNCTION_PIN_RESERVE", "64"))
# ARC_JUNCTION_PIN_TASK=1: also a per-task pin at the task message's end (default off since 2026-10-28: each holds
# 2 GDN/PLE + 2 attention blocks of the pool for up to IDLE_S after its task's last touch, for ~2k tokens per trim --
# with the EAGLE drop off a post-trim prompt resumes at the task message's last full 2,304 block anyway)
_ARC_JPIN_TASK = _arc_jos.environ.get("ARC_JUNCTION_PIN_TASK", "0") == "1"

''' + KVM_UNIT_OLD)
KVM_ALLOC_OLD = '''        self.coordinator.cache_blocks(request, num_tokens_to_cache)
'''
KVM_ALLOC_NEW = KVM_ALLOC_OLD + '''        if _ARC_JPIN:  ''' + MARK + '''
            self._arc_junction_pins(request)
'''
KVM_STEP_OLD = '''    def new_step_starts(self) -> None:
        """Notify the coordinator that a new step is starting."""
        self.coordinator.new_step_starts()
'''
KVM_STEP_NEW = KVM_STEP_OLD + '''        if _ARC_JPIN:  ''' + MARK + '''
            self._arc_jpin_step()
'''
KVM_RESET_OLD = '''        if not self.coordinator.reset_prefix_cache():
            return False
'''
KVM_RESET_NEW = '''        if _ARC_JPIN:  ''' + MARK + ''': pinned blocks are in use; a reset frees them first
            self._arc_jpin_release_all()
''' + KVM_RESET_OLD
KVM_METHODS_OLD = '''    def take_kv_cache_block_copies(
        self,
'''
KVM_METHODS_NEW = '''    # ---- ''' + MARK[2:] + ''' (see junction_pin_patch.py) -----------------------------------------------------
    def _arc_jpin_setup(self, vllm_config=None):
        state = self.__dict__.get("_arc_jpin")
        if state is not None or vllm_config is None:
            return state
        import json as _json
        import os as _os

        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager

        managers = self.coordinator.single_type_managers
        mamba = [m for m in managers if isinstance(m, MambaManager) and m.enable_caching
                 and m.mamba_cache_mode == "align"]
        attn = [m for m in managers if isinstance(m, FullAttentionManager) and m.enable_caching
                and type(m).__name__ not in ("CircularBufferManager", "KpoolTailManager")]
        im_end = None
        try:
            tok_dir = vllm_config.model_config.tokenizer
            tok = _json.load(open(_os.path.join(tok_dir, "tokenizer.json")))
            im_end = next((a["id"] for a in tok.get("added_tokens", []) if a.get("content") == "<|im_end|>"), None)
        except Exception:  # noqa: BLE001
            im_end = None
        state = None
        if mamba and attn and im_end is not None:
            state = {"mamba": mamba, "attn": attn, "im_end": im_end, "pool": mamba[0].block_pool,
                     "unit": mamba[0].block_pool.hash_block_size, "drop": any(m.drop_eagle_checkpoint_block for m in mamba)}
            self._arc_pins, self._arc_pending, self._arc_step, self._arc_jpin_created = {}, [], 0, 0
        self._arc_jpin = state
        if state is None:
            from vllm.logger import init_logger as _arc_init_logger

            _arc_init_logger("vllm.arc_junction_pin").warning(
                "ARC junction pins off: mamba %d, attention %d, im_end %s", len(mamba), len(attn), im_end)
        return state

    def _arc_junctions(self, request: Request) -> list:
        """(P, A) per junction of this prompt (cached on the request)."""
        out = request.__dict__.get("_arc_junctions")
        if out is not None:
            return out
        state = self.__dict__.get("_arc_jpin")
        out = []
        ids = request.prompt_token_ids
        if state is not None and ids is not None:
            ids = ids if isinstance(ids, list) else list(ids)
            unit, im_end = state["unit"], state["im_end"]
            block_sizes = [m.block_size for m in state["mamba"] + state["attn"]]
            junctions = []
            try:
                e1 = ids.index(im_end)
                junctions.append(e1 + 5)                       # after '<|im_end|>\\n<|im_start|>user\\n'
                if _ARC_JPIN_TASK:
                    junctions.append(ids.index(im_end, e1 + 1) + 2)  # after the first user message's '<|im_end|>\\n'
            except ValueError:
                pass
            if junctions:
                for junction in junctions:
                    if junction >= request.num_prompt_tokens:
                        continue
                    a = junction // unit * unit
                    p = a - unit if state["drop"] else a
                    if p <= 0 or any(p % bs == 0 or a % bs == 0 for bs in block_sizes):
                        continue
                    out.append((p, a))
        request.__dict__["_arc_junctions"] = out
        return out

    def _arc_jpin_failed(self, where: str) -> None:
        """An unexpected error in a pin hook: log it once and turn the pins off (never take the scheduler down)."""
        global _ARC_JPIN
        _ARC_JPIN = False
        from vllm.logger import init_logger as _arc_init_logger

        _arc_init_logger("vllm.arc_junction_pin").exception("ARC junction pins OFF after an error in %s", where)

    def arc_junction_stop(self, request: Request, start: int, end: int, vllm_config=None) -> int:
        """The scheduler's stop: a not-yet-pinned junction state position strictly inside [start, end), else 0."""
        try:
            return self._arc_junction_stop(request, start, end, vllm_config)
        except Exception:  # noqa: BLE001
            self._arc_jpin_failed("arc_junction_stop")
            return 0

    def _arc_junction_stop(self, request: Request, start: int, end: int, vllm_config=None) -> int:
        if not _ARC_JPIN or self._arc_jpin_setup(vllm_config) is None:
            return 0
        unit = self._arc_jpin["unit"]
        hashes = request.block_hashes
        for p, _ in self._arc_junctions(request):
            i = p // unit - 1
            if start < p < end and i < len(hashes) and hashes[i] not in self._arc_pins:
                return p
        return 0

    def _arc_junction_pins(self, request: Request) -> None:
        try:
            self._arc_junction_pins_impl(request)
        except Exception:  # noqa: BLE001
            self._arc_jpin_failed("_arc_junction_pins")

    def _arc_junction_pins_impl(self, request: Request) -> None:
        state = self.__dict__.get("_arc_jpin")
        if state is None:
            return
        import time as _arc_time

        pool, unit, now = state["pool"], state["unit"], _arc_time.monotonic()
        hashes, computed, request_id = request.block_hashes, request.num_computed_tokens, request.request_id
        for p, a in self._arc_junctions(request):
            ip, ia = p // unit - 1, a // unit - 1
            if ia >= len(hashes):
                continue
            pin = self._arc_pins.get(hashes[ip])
            if pin is None:
                if computed != p:
                    continue  # (this request's chunk did not end at P)
                sources = []
                for m in state["mamba"]:
                    blocks = m.req_to_blocks.get(request_id) or []
                    idx = p // m.block_size
                    if idx >= len(blocks) or blocks[idx].is_null:
                        sources = None
                        break
                    sources.append((m, blocks[idx]))
                if not sources or pool.get_num_free_blocks() < len(sources) + len(state["attn"]) + _ARC_JPIN_RESERVE:
                    continue
                if len(self._arc_pins) >= _ARC_JPIN_MAX:
                    self._arc_jpin_release(min(self._arc_pins, key=lambda h: self._arc_pins[h]["last"]))
                pin = {"p": p, "a": a, "hp": hashes[ip], "ha": hashes[ia], "blocks": [], "attn": False, "last": now}
                for m, src in sources:
                    self._arc_jpin_copy(pin, m, src, hashes[ip], p)
                self._arc_pins[hashes[ip]] = pin
                self._arc_jpin_created += 1
                if self._arc_jpin_created in (1, 2, 10, 100, 1000):
                    from vllm.logger import init_logger as _arc_init_logger

                    _arc_init_logger("vllm.arc_junction_pin").info(
                        "ARC junction pin %d: state at %d, attention at %d (%d pins held)",
                        self._arc_jpin_created, p, a, len(self._arc_pins))
            if not pin["attn"] and computed >= a and hashes[ia] == pin["ha"]:
                sources = []
                for m in state["attn"]:
                    blocks = m.req_to_blocks.get(request_id) or []
                    idx = a // m.block_size
                    if idx >= len(blocks) or blocks[idx].is_null:
                        sources = None
                        break
                    sources.append((m, blocks[idx]))
                if sources and pool.get_num_free_blocks() >= len(sources) + _ARC_JPIN_RESERVE:
                    for m, src in sources:
                        self._arc_jpin_copy(pin, m, src, hashes[ia], a)
                    pin["attn"] = True
        for pin in self._arc_pins.values():  # (touch: this request carries the pin's prefix)
            i = pin["p"] // unit - 1
            if i < len(hashes) and hashes[i] == pin["hp"]:
                pin["last"] = now

    def _arc_jpin_copy(self, pin: dict, manager, source, block_hash, num_tokens: int) -> None:
        """A held copy of `source` (queued KV-block copy), its prefix-cache entry registered next step."""
        pool = self._arc_jpin["pool"]
        copy = pool.get_new_blocks(1)[0]
        copy.ref_cnt += 1    # the registry's own reference (the allocation's goes when the copy has run)
        source.ref_cnt += 1  # (the copy's: released with it)
        manager._pending_cow_copies.append((source, copy))
        pin["blocks"].append(copy)
        self._arc_pending.append((self._arc_step, copy, block_hash, manager.kv_cache_group_id, num_tokens))

    def _arc_jpin_step(self) -> None:
        try:
            self._arc_jpin_step_impl()
        except Exception:  # noqa: BLE001
            self._arc_jpin_failed("_arc_jpin_step")

    def _arc_jpin_step_impl(self) -> None:
        state = self.__dict__.get("_arc_jpin")
        if state is None:
            return
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

        self._arc_step += 1
        pool = state["pool"]
        if self._arc_pending:
            keep = []
            for step, block, block_hash, group_id, num_tokens in self._arc_pending:
                if step >= self._arc_step:
                    keep.append((step, block, block_hash, group_id, num_tokens))
                elif block.ref_cnt > 0 and not block.is_null:
                    pool._insert_block_hash(make_block_hash_with_group_id(block_hash, group_id), block,
                                            num_tokens=num_tokens)
            self._arc_pending = keep
        if self._arc_step % 256 == 0 and self._arc_pins:
            import time as _arc_time

            now = _arc_time.monotonic()
            for h in [h for h, pin in self._arc_pins.items() if now - pin["last"] > _ARC_JPIN_IDLE_S]:
                self._arc_jpin_release(h)

    def _arc_jpin_release(self, block_hash) -> None:
        pin = self._arc_pins.pop(block_hash, None)
        if pin is None:
            return
        released = set(id(b) for b in pin["blocks"])
        self._arc_pending = [e for e in self._arc_pending if id(e[1]) not in released]
        self._arc_jpin["pool"].free_blocks(pin["blocks"])

    def _arc_jpin_release_all(self) -> None:
        if self.__dict__.get("_arc_jpin") is not None:
            for h in list(self._arc_pins):
                self._arc_jpin_release(h)

''' + KVM_METHODS_OLD

SCHED_OLD = '''            junction_stop if start < junction < end else 0,
        )
'''
SCHED_NEW = '''            junction_stop if start < junction < end else 0,
            # ''' + MARK[2:] + ''': the state where a later first call / post-trim prompt resumes
            self.kv_cache_manager.arc_junction_stop(request, start, end, self.vllm_config)
            if hasattr(self.kv_cache_manager, "arc_junction_stop")
            else 0,
        )
'''

FILES = {
    "vllm/v1/core/kv_cache_manager.py": [
        (KVM_IMPORT_OLD, KVM_IMPORT_NEW),
        (KVM_UNIT_OLD, KVM_UNIT_NEW),
        (KVM_ALLOC_OLD, KVM_ALLOC_NEW),
        (KVM_STEP_OLD, KVM_STEP_NEW),
        (KVM_RESET_OLD, KVM_RESET_NEW),
        (KVM_METHODS_OLD, KVM_METHODS_NEW),
    ],
    "vllm/v1/core/sched/scheduler.py": [(SCHED_OLD, SCHED_NEW)],
}


def main() -> int:
    root = Path(sys.argv[1])
    texts = {}
    for rel, edits in FILES.items():
        p = root / rel
        text = p.read_text()
        if MARK in text:
            print(f"{rel}: already patched")
            continue
        for old, new in edits:
            if text.count(old) != 1:
                print(f"{rel}: anchor found {text.count(old)} times -- nothing patched:\n{old[:160]}")
                return 1
            text = text.replace(old, new)
        compile(text, str(p), "exec")
        texts[p] = text
    for p, text in texts.items():  # all anchors matched: write
        shutil.copy2(p, p.with_suffix(p.suffix + ".orig_jpin"))
        p.write_text(text)
        print(f"{p.relative_to(root)}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
