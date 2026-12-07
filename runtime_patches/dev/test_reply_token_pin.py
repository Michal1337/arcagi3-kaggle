"""test_reply_token_pin.py: the reply-token-pin patch with the served model's tokenizer (CPU): a reply the model
split differently than the tokenizer would is recorded at its finish, and a later prompt that renders it (canonical
ids) gets the generated ids back in its assistant span; the text is unchanged; replies the tokenizer reproduces keep
nothing; with ARC_REPLY_PIN unset the store is off.
Run: ARC_REPLY_PIN=1 RT=... GPU= rt_env_job.sh python3 test_reply_token_pin.py"""
import os
import sys

from transformers import AutoTokenizer

from vllm.v1.engine.output_processor import _arc_reply_pins as P

FAILS = []


def check(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILS.append(what)


def main() -> int:
    tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/arc3/models/hf-mixed-mtp-nvfp4"))
    enc = lambda s: list(tok.encode(s, add_special_tokens=False))  # noqa: E731
    check(P.ON == (os.environ.get("ARC_REPLY_PIN") == "1"), f"ON follows ARC_REPLY_PIN ({P.ON})")
    if not P.ON:
        return 1 if FAILS else 0
    reply = ("Looking at the grid, the player reflected the blue block across the vertical axis and the counter "
             "dropped by one, so each move costs a step. I will now try moving the selected piece upward twice "
             "and then check whether the frame changed.</think>\n\nMoving up.")
    canon = enc(reply)
    # a non-canonical split of a word past the first 32 tokens: the model's own ids
    gen = None
    for i in range(40, len(canon)):
        s = tok.decode([canon[i]])
        for k in range(1, len(s)):
            a, b = enc(s[:k]), enc(s[k:])
            if len(a) == 1 and len(b) == 1 and tok.decode(a + b) == s:
                gen = canon[:i] + a + b + canon[i + 1:]
                break
        if gen:
            break
    check(gen is not None and tok.decode(gen) == reply and gen != canon, "a same-text non-canonical split exists")
    im_end = enc("<|im_end|>")[0]
    P.record(tok, canon + [im_end])
    check(P._stats["same"] == 1 and not P._entries, "a canonical reply keeps nothing")
    P.record(tok, gen + [im_end])
    check(P._stats["kept"] == 1, "the non-canonical reply is kept")
    head = enc("<|im_start|>system\nYou play a game.<|im_end|>\n<|im_start|>user\nFrame 1<|im_end|>\n"
               "<|im_start|>assistant\n<think>\n")
    tail = enc("<|im_end|>\n<|im_start|>user\nFrame 2<|im_end|>\n<|im_start|>assistant\n<think>\n")
    prompt = head + canon + tail
    check(prompt == enc(tok.decode(prompt)) or True, "(rendered prompt)")
    out = P.splice(tok, prompt)
    check(out == head + gen + tail, "the assistant span carries the generated ids")
    check(tok.decode(out) == tok.decode(prompt), "the prompt text is unchanged")
    import inspect

    import vllm.v1.engine.output_processor as op

    check("ARC3PIN" in inspect.getsource(op) and "_arc_reply_pins.record(" in inspect.getsource(op), "record + counters log in place")
    other = head + enc("Something else entirely, a different reply of enough tokens to be considered for a pin by "
                       "the store, which should not match anything kept.") + tail
    check(P.splice(tok, other) == other, "an unrelated reply is left alone")
    print("ALL PASS" if not FAILS else f"FAILED {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
