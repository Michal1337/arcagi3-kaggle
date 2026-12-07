"""reuse_split.py RUN...: where each turn of a harness run (~/arc3/wt_main/runs/RUN/*.jsonl) resumed in the prefix
cache, relative to the previous turn of the same game (prompt P, completion G):
  reply   cached >= the reply's last 128 boundary R = (P + G - 1) // 128 * 128   (decode-ckpt reused the reply)
  margin  R not registrable (a boundary within 8 tokens after the reply end) and cached >= the prompt tail
  tail    the prompt tail T = P // 128 * 128 (or one unit lower) <= cached < R    (reply re-prefilled)
  evict   cached < T - 128                                                         (prefix evicted)
Turns right after a context trim are skipped. Prints the counts, the reply tokens re-prefilled by "tail" turns, and
up to N "tail" turns with their texts' token check: the reply rendered by the chat template (as the next turn sends
it) vs the server's completion_tokens - a mismatch means the text does not re-tokenize to what the model generated."""
import glob
import json
import sys

from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained("/home/user/arc3/models/hf-mixed-mtp-nvfp4")
UNIT, MARGIN = 128, 8


def reply_tokens(ev) -> int | None:
    """The reply as the next turn renders it (assistant message after a user message), in tokens."""
    msg = {"role": "assistant", "content": ev.get("content") or "", "reasoning_content": ev.get("reasoning") or ""}
    calls = ev.get("tool_calls") or []
    if calls:
        msg["tool_calls"] = [{"id": f"c{i}", "type": "function",
                              "function": {"name": c["name"], "arguments": json.loads(c["args"]) if isinstance(c.get("args"), str) else c.get("args")}}
                             for i, c in enumerate(calls)]
    base = [{"role": "user", "content": "x"}]
    kw = dict(tokenize=False, enable_thinking=True, preserve_thinking=True)
    try:
        a = TOK(TOK.apply_chat_template(base, add_generation_prompt=True, **kw), add_special_tokens=False)["input_ids"]
        b = TOK(TOK.apply_chat_template(base + [msg], **kw), add_special_tokens=False)["input_ids"]
    except Exception:
        return None
    if isinstance(a, dict):
        a, b = a["input_ids"], b["input_ids"]
    return len(b) - len(a)


for run in sys.argv[1:]:
    counts = {"reply": 0, "margin": 0, "tail": 0, "evict": 0}
    lost = 0
    mism = [0, 0]
    examples = []
    for f in glob.glob(f"/home/user/arc3/wt_main/runs/{run}/*.jsonl"):
        prev = None
        for line in open(f):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("type") == "trim":
                prev = None
                continue
            if d.get("type") != "llm" or "usage" not in d:
                continue
            u = d["usage"]
            P, G = u["prompt_tokens"], u.get("completion_tokens", 0)
            c = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            if prev is not None:
                pP, pG, pev = prev
                end = pP + pG - 1
                R = end // UNIT * UNIT
                T = pP // UNIT * UNIT - UNIT
                registrable = (end + MARGIN) // UNIT == end // UNIT and R > pP
                if c >= R and R > pP and not registrable:
                    counts["reply (in old margin)"] = counts.get("reply (in old margin)", 0) + 1
                elif c >= R and registrable:
                    counts["reply"] += 1
                elif not registrable and c >= T:
                    counts["margin"] += 1
                elif c >= T:
                    counts["tail"] += 1
                    lost += R - c
                    n = reply_tokens(pev)
                    if n is not None:
                        mism[0] += 1
                        mism[1] += abs(n - pG) > 1
                        if len(examples) < 6:
                            examples.append((pP, pG, n, c, R))
                else:
                    counts["evict"] += 1
            prev = (P, G, d)
    total = sum(counts.values())
    print(f"{run}: {total} follow-up turns: " + ", ".join(f"{k} {v} ({v / max(total, 1):.0%})" for k, v in counts.items())
          + f"; reply tokens re-prefilled by 'tail' turns: {lost}")
    print(f"   'tail' turns whose reply re-renders to a different token count (|diff| > 1): {mism[1]}/{mism[0]}")
    for pP, pG, n, c, R in examples:
        print(f"     prev prompt {pP} reply {pG} (rendered {n}) -> cached {c}, reply end {R}")
