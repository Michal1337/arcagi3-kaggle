"""Reply-token pinning: a session's next prompt carries the model's OWN token ids for its earlier replies.

Why (crash_repro 1934072, token dump of 192 consecutive call pairs): the chat API re-tokenizes the whole history from
text every turn. The rendered text of every reply equals what the model generated (184 of 192 pairs token-identical),
but now and then the model writes a word with a split the tokenizer would not choose ('reflect'+'ed' where encoding
the text gives 'ref'+'lected'; ' Aur', '_rec', 'some', '/', ' "', ' arm' -- 8 of 192 replies). Same text, different
ids: the prefix cache, which holds the generated ids, stops matching at that word and everything after it is
prefilled again. Older replies are re-tokenized the same way every turn, so only the newest reply could differ --
unless it is pinned, after which every later prompt must pin it too (its KV was cached with the generated ids).

  record (OutputProcessor, a request finishes): decode its generated ids, encode the text again; when the two differ,
      keep (canonical ids, generated ids) and both token-boundary byte offsets. Nothing is kept for the ~96% of replies
      the tokenizer reproduces.
  splice (renderer, right after a text prompt is tokenized, before multimodal placeholders are expanded): every
      assistant reply span -- after '<|im_start|>assistant\\n<think>\\n', up to '<|im_end|>' -- whose leading tokens match a
      kept entry gets the generated ids instead, up to the last byte offset where the two tokenizations share a
      boundary inside their common prefix (the rest of the span, e.g. a template-added '</think>' after a reply cut at
      the token cap, stays as rendered). The prompt TEXT is unchanged; only its split is the model's own.
Off unless ARC_REPLY_PIN=1. One API server process (the store lives in its memory; --api-server-count 1).

    python3 reply_token_pin_patch.py SITE_PACKAGES      (idempotent; keeps *.orig_pin backups)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# REPLY_TOKEN_PIN_PATCH"

STORE = '''"""Reply-token pins (reply_token_pin_patch.py): canonical -> generated token ids of replies whose text the tokenizer
splits differently than the model did.  ''' + MARK + '''"""
import collections
import os
import threading

ON = os.environ.get("ARC_REPLY_PIN", "0") == "1"
HEAD = 32                     # leading canonical tokens that key an entry
CAP_TOKENS = int(os.environ.get("ARC_REPLY_PIN_CAP_TOKENS", "20000000"))
_lock = threading.Lock()
_entries = collections.OrderedDict()   # id -> (canon, gen, canon_bounds, gen_index)
_by_head = {}                           # hash(tuple(canon[:HEAD])) -> [id, ...]
_tokens = 0
_next_id = 0
_ids = None                             # (assistant prefix ids, im_end id)
_stats = collections.Counter()


def _setup(tokenizer):
    global _ids
    if _ids is None:
        prefix = list(tokenizer.encode("<|im_start|>assistant\\n<think>\\n", add_special_tokens=False))
        im_end = list(tokenizer.encode("<|im_end|>", add_special_tokens=False))
        _ids = (prefix, im_end[0] if len(im_end) == 1 else None)
    return _ids


def _bounds(tokenizer, ids):
    """Cumulative byte offsets of the token boundaries (byte-level BPE: a token string's length is its byte count)."""
    out, b = [0], 0
    for t in tokenizer.convert_ids_to_tokens(list(ids)):
        b += len(t)
        out.append(b)
    return out


def record(tokenizer, gen_ids):
    """A finished reply: keep its generated ids when encoding its text gives other ids."""
    global _tokens, _next_id
    try:
        _, im_end = _setup(tokenizer)
        ids = list(gen_ids)
        if ids and ids[-1] == im_end:
            ids = ids[:-1]
        if len(ids) < HEAD:
            return
        canon = list(tokenizer.encode(tokenizer.decode(ids, skip_special_tokens=False), add_special_tokens=False))
        if canon == ids:
            _stats["same"] += 1
            return
        cb, gb = _bounds(tokenizer, canon), _bounds(tokenizer, ids)
        if cb[-1] != gb[-1]:          # the text round trip changed bytes: nothing safe to pin
            _stats["bytes_differ"] += 1
            return
        gen_index = {off: i for i, off in enumerate(gb)}
        with _lock:
            eid = _next_id
            _next_id += 1
            _entries[eid] = (canon, ids, cb, gen_index)
            _by_head.setdefault(hash(tuple(canon[:HEAD])), []).append(eid)
            _tokens += len(canon) + len(ids)
            _stats["kept"] += 1
            while _tokens > CAP_TOKENS and _entries:
                old, (c, g, _, _) = _entries.popitem(last=False)
                _tokens -= len(c) + len(g)
                lst = _by_head.get(hash(tuple(c[:HEAD])))
                if lst and old in lst:
                    lst.remove(old)
    except Exception:  # noqa: BLE001 -- never break a request over a pin
        _stats["record_error"] += 1


def _match(span):
    best = None
    for eid in _by_head.get(hash(tuple(span[:HEAD])), ()):
        entry = _entries.get(eid)
        if entry is None:
            continue
        canon, gen, cb, gen_index = entry
        n = min(len(span), len(canon))
        lcp = 0
        while lcp < n and span[lcp] == canon[lcp]:
            lcp += 1
        if lcp < HEAD:
            continue
        cut = lcp                   # the last shared boundary inside the common prefix
        while cut > 0 and cb[cut] not in gen_index:
            cut -= 1
        if cut and (best is None or cut > best[0]):
            best = (cut, gen[:gen_index[cb[cut]]])
    return best


def splice(tokenizer, ids):
    """The prompt's assistant reply spans with their pinned generated ids (the same list when nothing is pinned)."""
    if not _entries:
        return ids
    try:
        prefix, im_end = _setup(tokenizer)
        if im_end is None or not prefix:
            return ids
        out, cursor, pos, n, first, k = [], 0, 0, len(ids), prefix[0], len(prefix)
        with _lock:
            while True:
                try:
                    s = ids.index(first, pos)
                except ValueError:
                    break
                if ids[s:s + k] != prefix:
                    pos = s + 1
                    continue
                a = s + k
                try:
                    e = ids.index(im_end, a)
                except ValueError:
                    break           # (the generation prompt: no reply yet)
                if e - a >= HEAD:
                    m = _match(ids[a:e])
                    if m is not None:
                        cut, gen = m
                        out.extend(ids[cursor:a])
                        out.extend(gen)
                        cursor = a + cut
                        _stats["spliced"] += 1
                pos = e + 1
        if not cursor:
            return ids
        out.extend(ids[cursor:])
        return out
    except Exception:  # noqa: BLE001
        _stats["splice_error"] += 1
        return ids
'''

BASE_SYNC_OLD = '''            prompt = params.apply_pre_tokenization(self.tokenizer, prompt)  # type: ignore[arg-type]
            prompt = self._tokenize_prompt(prompt, params)
'''
BASE_SYNC_NEW = BASE_SYNC_OLD + '''            from vllm import _arc_reply_pins  ''' + MARK + '''
            if _arc_reply_pins.ON and "prompt_token_ids" in prompt:
                prompt["prompt_token_ids"] = _arc_reply_pins.splice(self.tokenizer, prompt["prompt_token_ids"])
'''
BASE_ASYNC_OLD = '''            prompt = params.apply_pre_tokenization(self.tokenizer, prompt)  # type: ignore[arg-type]
            prompt = await self._tokenize_prompt_async(prompt, params)
'''
BASE_ASYNC_NEW = BASE_ASYNC_OLD + '''            from vllm import _arc_reply_pins  ''' + MARK + '''
            if _arc_reply_pins.ON and "prompt_token_ids" in prompt:
                prompt["prompt_token_ids"] = _arc_reply_pins.splice(self.tokenizer, prompt["prompt_token_ids"])
'''
OUT_OLD = '''                else:
                    self._finish_request(req_state)
                    if not engine_core_output.finished:
'''
OUT_NEW = '''                else:
                    from vllm import _arc_reply_pins  ''' + MARK + '''
                    if _arc_reply_pins.ON and req_state.detokenizer is not None and self.tokenizer is not None:
                        _arc_reply_pins.record(self.tokenizer, req_state.detokenizer.output_token_ids)
                    self._finish_request(req_state)
                    if not engine_core_output.finished:
'''

FILES = {
    "vllm/renderers/base.py": [(BASE_SYNC_OLD, BASE_SYNC_NEW), (BASE_ASYNC_OLD, BASE_ASYNC_NEW)],
    "vllm/v1/engine/output_processor.py": [(OUT_OLD, OUT_NEW)],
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
    store = root / "vllm/_arc_reply_pins.py"
    compile(STORE, str(store), "exec")
    for p, text in texts.items():  # all anchors matched: write
        shutil.copy2(p, p.with_suffix(p.suffix + ".orig_pin"))
        p.write_text(text)
        print(f"{p.relative_to(root)}: patched")
    store.write_text(STORE)
    print(f"{store.relative_to(root)}: written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
