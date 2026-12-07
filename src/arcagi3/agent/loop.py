"""The agent loop for one game: LLM <-> tools until the game is won or a budget runs out."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from arcagi3.agent.gate import PREFILL_WEIGHT, Gate, Ticket, work_tokens
from arcagi3.agent.llm import LLM, ContextTooLong, DeadlineReached
from arcagi3.agent.prompts import SYSTEM_PROMPT
from arcagi3.agent.session import Session, clip

NUDGE = "Continue: call one of your tools."


@dataclass
class Budget:
    max_llm_calls: int = 400
    max_seconds: float = 7200.0
    max_actions: int = 100_000  # (a safety net only)
    context_tokens: int = (
        90_000  # prompt budget; + max reply tokens must fit max-model-len (131072)
    )
    # work tokens per game (0 = no limit): generated tokens + PREFILL_WEIGHT x prompt tokens not in
    # the server's prefix cache - a budget that means the same on any GPU (gate.py)
    max_work_tokens: float = 0
    # LEVEL RESTARTS (0 = off): an attempt at a level that generated this many tokens without
    # completing it starts over from the level's start at its next context trim (in the trim's place)
    # - the conversation and the workspace as they were when the level began, the game's level RESET
    # (see play); at most level_restart_max times per level
    level_restart_tokens: int = 0
    level_restart_max: int = 2


@dataclass
class GameResult:
    game_id: str
    levels: int
    n_levels: int
    won: bool
    actions: int
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    llm_seconds: float
    tool_seconds: float
    stop_reason: str
    work_tokens: float = 0.0  # generated + weighted uncached prompt tokens (gate.py)


IMAGE_CHARS = 900  # (an image whose size cannot be read: ~300 tokens)


def image_chars(part: dict) -> int:
    """An attached image in estimate characters (3 a token): the encoder takes it in 32 px units
    (a 15 px frame, 1024 x 1024: 1,024 tokens; 10 px: 484; the flat ~300 was the old 8 px
    frame) - its width and height are in the PNG header (IHDR)."""
    try:
        url = part["image_url"]["url"]
        head = base64.b64decode(url.split(",", 1)[1][:44])  # (signature + IHDR: 33 bytes)
        w, h = int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
        return 3 * (-(-w // 32) * -(-h // 32) + 2)
    except (KeyError, IndexError, TypeError, ValueError):
        return IMAGE_CHARS


def user_message(text: str, images: list[str] | None = None) -> dict:
    return {"role": "user", "content": tool_content(text, images)}


def tool_content(text: str, images: list[str] | None = None) -> str | list[dict]:
    """A message's content: the text, then its images (a list of parts only with images)."""
    if not images:
        return text
    parts = [{"type": "text", "text": text}]
    parts += [{"type": "image_url", "image_url": {"url": url}} for url in images]
    return parts


def est_tokens(msg: dict) -> int:
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = " " * sum(len(p.get("text", "")) or image_chars(p) for p in content)
    n = len(content) + len(msg.get("reasoning_content") or "")
    for tc in msg.get("tool_calls") or []:
        n += len(tc["function"].get("arguments") or "") + 20
    return n // 3 + 8


# A trim keeps the newest messages verbatim, up to this share of the budget - the model's current
# train of thought; everything older lives on in notes.md and the files. (Keeping only the last 4
# turns + a notes turn before each trim lost the working context on hard levels: 61.7 levels vs
# 68 with this, 25 games on the RTX 6000.)
TRIM_KEEP = 0.6
NOTES_SHOWN = 20_000  # characters of notes.md in the summary (head and tail)
# (a harness note, not the user: after trims models wrote "The user asked me to run ...")
# after a trim: the system prompt, TRIM_NOTE, the kept messages, then the state message (STATE_NOTE)
TRIM_NOTE = "[Harness note, not from a user: earlier turns were removed to save context.]"
STATE_HEAD = "[Harness note, not from a user: where the game stands now."
STATE_NOTE = f"{STATE_HEAD} notes.md and your files are kept.]"
# the kept request once the notes are rewritten: the old notes would keep the stale claims alive
OLD_NOTES_GONE = "(taken out: your rewrite below replaces them)"
# before a trim: the notes rewritten in full in one turn, which stays in the context
# after the trim (the summary then leaves notes.md out); not again while a trim keeps that turn
# (2026-10-30, NOTES_IN_TURN). (2026-09-30 ro8, a rewrite before every trim
# without keeping the turn: -8 points, 16% of the tokens; v15 traces 2026-10-17: notes appended, wrong
# rules kept as fact under their corrections, a level's own start lost at trims.)
TRIM_NOTES_REQUEST = (
    "{cut}[Harness note, not from a user: your context is full. After this turn your older messages "
    "and reasoning are dropped - the newest part of the conversation, your notes and your files "
    "stay.\n\n"
    "Your notes (notes.md) as they are now:\n<<<\n{notes}\n>>>\n\n"
    "Rewrite them now with exactly ONE call of the notes tool, using its text field: "
    'notes(text="<the new notes>"). The text replaces the whole of notes.md (do not use add). '
    "Call no other tool in this turn - nothing else is run now. Keep everything you will need, in "
    "these sections:\n"
    "## Actions - what each action does\n"
    "## Objects & HUD - what the things on the board and in the HUD (bars, lives, counters) are\n"
    "## Rules (verified) - mechanics you confirmed by observation, each with the level where you "
    "confirmed it\n"
    "## Solved levels - one line per level: its goal, and what completed it\n"
    "## This level - where it stands, what you tested on it and what each test showed (also the "
    "tests that showed nothing, and in which state), your current hypothesis and your next steps\n"
    "## Failed ideas - one line per idea that turned out wrong, with the evidence; delete the "
    "wrong version wherever else it appears\n"
    "## Files - (if any) your helper files that work (name: what it does)\n"
    "Merge the log (## Log) into these sections and drop whatever is superseded. At most about "
    "6,000 characters.]"
)
# the request's first line ({cut}) when the reply that filled the context hit the cap
TRIM_NOTES_CUT = (
    "Your previous reply reached the token limit and was cut off before any tool call.\n"
)
# the state message's line for notes.md when the rewrite turn is kept after the trim. A later trim
# that still keeps that turn only drops older messages: no new rewrite and no new state message -
# everything it drops is older than the rewrite, so already in it, and the turn's state message
# stays right after it (2026-10-30)
NOTES_IN_TURN = "notes.md: as you just rewrote it (your notes call above)."

# LEVEL RESTARTS (Budget.level_restart_tokens; 2026-11-02, user: "the agent often gets stuck or makes a
# wrong observation that makes it impossible for it to solve the level ... revert everything, context,
# workspace and reset the game so that it starts fresh on that level"). 23 local d5cd09f runs: on the
# levels we sometimes solve and sometimes not, 35% of the failed attempts had spent more tokens on the
# level than any solved one; at 300k on a level, fresh attempts of 100k / 150k would solve 89.9 / 91.3%
# of them vs 88.0% for one long attempt (shorter ones lose: they cut slow solves). A restart happens
# only where the context is due a trim, and takes the trim's place (user: no point in a notes turn and
# a ~60k prefill for two turns before the restart prefills again; the rst150 runs restarting
# anywhere: median 6 calls / 16.8k generated after the last trim, its prefill 62k, a notes turn in
# half of them; a trim cycle on such levels ~33k generated at 110k context). The restart says
# nothing about the attempt before it. Only when the level's start was not the last thing in the
# restored conversation (the same reply went on to play on the new level) does the model hear that the
# level is back at its first frame.
RESTART_NOTE = "[Harness note, not from a user: the level is back at its first frame (attached).]"
# In the trim's place, the attempt's last turn (plain text, no tools) asks what did not work; the next
# attempt reads the answer right after the level's start (user 2026-11-02). Every earlier attempt's
# answer goes to the next one: a level restarted twice is a hard one, and an attempt that reads only
# the last answer can go back to the first attempt's dead end (by the second restart the first
# answer has mostly been trimmed out of the conversation).
RESTART_REFLECT_REQUEST = (
    "[Harness note, not from a user: this attempt at level {level} stops here. The level will start "
    "over from its first frame, with the conversation and your files as they were when the level "
    "began - nothing from this attempt stays except your answer to this message, which the next "
    "attempt reads first. In a few short bullet points: what did not work in this attempt - beliefs "
    "about the game that turned out wrong, approaches and action sequences that led nowhere - so "
    "that the next attempt does not repeat them. Plain text, no tool calls.]"
)
RESTART_REFLECT_MAX_TOKENS = 8_000  # thinking included
RESTART_REFLECT_CHARS = 3_000  # an answer passed on is cut to this
# (2026-11-02, rtr150 runs: the first attempt to read it wondered "a note about attempt 1 which I
# apparently didn't write ... from a previous conversation?" - the attempts are named as earlier
# sessions of its own, gone from this conversation)
RESTART_NOTES = (
    "[Harness note, not from a user: this level started over from its first frame{frame}, with the "
    "conversation and your files as they were when it began (the game's RESET counts as an action). "
    "You already played this level in earlier sessions that are not part of this conversation; "
    "they did not complete it. At the end of each you wrote what did not work:"
    "\n\n{attempts}]"
)


# (cluster runs, --final-feedback) after the game ends, one more turn without tools: the model's view
# of the harness. It is outside the game's budget (its tokens are not counted, its slot is still held)
FEEDBACK_REQUEST = (
    "[Harness note, not from a user: the game is over for you - {why}. Nothing you do now is run, "
    "and this answer does not change your result. One last question, about the harness rather than "
    "the game. The harness is the program you played through: these instructions, the tools you "
    "were given, what each action showed you (the images and the text) and its notes to you (like "
    "this one, or the ones at context trims). Its developers want to improve it, and your "
    "experience of this game is the best evidence they have. Answer in plain text (no tool calls), "
    "specifically, with examples from this game:\n"
    "1. What worked well - what helped you most, and how?\n"
    "2. What hindered you - what was missing, slow, confusing or misleading? Where did you lose the "
    "most actions or turns, and was the harness part of the reason?\n"
    "3. What would you change or add (tools, observations, instructions) to play better?\n"
    "At most about 400 words.]"
)
FEEDBACK_MAX_TOKENS = 12_000  # thinking included
FEEDBACK_SECONDS = 600.0  # its own time limit (the game's may be over)


def summary_message(session: Session, notes_line: str | None = None) -> dict:
    """The state message at the end of a trimmed conversation: where the game stands, notes.md and
    the file list. notes_line: notes.md is in a kept rewrite turn, so this pointer to it instead."""
    parts = [STATE_NOTE, session.summary_intro()]
    if notes_line is None:
        parts.append(f"notes.md:\n{clip(session.notes_text, NOTES_SHOWN) or '(empty)'}")
    else:
        parts.append(notes_line)
    parts.append(session.files_text())
    return user_message("\n\n".join(parts), session.intro_images())


# The server accepts at most 512 images per prompt (vLLM --limit-mm-per-prompt, also on Kaggle); a
# prompt with more is refused (HTTP 400) and the game ends. A 10 px frame is 400 tokens, so a full
# context holds ~350 at most: the limit never binds (it was 64, then frames were dropped from long
# levels for no reason). Above MAX_IMAGES the oldest frame images are dropped, down to
# MAX_IMAGES - 16 at once (every drop changes the prompt prefix); checked right before every call.
MAX_IMAGES = 512


def _n_images(msg: dict) -> int:
    content = msg.get("content")
    return sum(p.get("type") == "image_url" for p in content) if isinstance(content, list) else 0


def cap_images(messages: list[dict]) -> list[dict]:
    """Drop the oldest frame images (their text stays) when the prompt has too many; the level
    start (messages[1]) keeps its image."""
    if sum(_n_images(m) for m in messages) <= MAX_IMAGES:
        return messages
    messages, n = list(messages), sum(_n_images(m) for m in messages)
    for i in range(2, len(messages)):
        if n <= MAX_IMAGES - 16:
            break
        k = _n_images(messages[i])
        if k:
            text = " ".join(p.get("text", "") for p in messages[i]["content"] if p.get("text"))
            messages[i] = {**messages[i], "content": f"{text} [older frame image dropped]".strip()}
            n -= k
    return messages


def trim(
    messages: list[dict],
    budget: int,
    session: Session,
    scale: float = 1.0,
    force: bool = False,
    notes_line: str | None = None,
    state: bool = True,
) -> list[dict]:
    """Over the budget (or force): the system prompt + TRIM_NOTE + the newest messages up to
    TRIM_KEEP of the budget, from a model turn on (a turn = one model reply + what followed
    it: tool results, attached images, nudges) + a fresh state message (summary_message) at the end;
    an earlier trim's state message is not kept. budget 0: a hard cut to the model's last turn.
    notes_line: the state message has this pointer instead of notes.md (a kept rewrite turn has them).
    state False (the last rewrite turn stays): only the older messages go - no new state message,
    the one after that turn stays.

    scale calibrates the character-based estimate with real prompt token counts."""
    if not force and scale * sum(est_tokens(m) for m in messages) <= budget:
        return messages
    keep, total = [], 0.0
    for m in reversed(messages[2:]):
        if state and _is_state(m):
            continue
        total += scale * est_tokens(m)
        if total > budget * TRIM_KEEP:
            break
        keep.append(m)
    keep.reverse()
    while keep and keep[0]["role"] != "assistant":  # start with a model turn
        keep.pop(0)
    if not keep:  # (a hard cut, or one huge turn) the last turn alone
        starts = [i for i in range(2, len(messages)) if messages[i]["role"] == "assistant"]
        keep = [m for m in messages[starts[-1] :] if not (state and _is_state(m))] if starts else []
    tail = [summary_message(session, notes_line)] if state else []
    return [messages[0], user_message(TRIM_NOTE), *keep, *tail]


def _is_state(m: dict) -> bool:
    """An earlier trim's state message (summary_message)."""
    content = m.get("content")
    text = content[0].get("text", "") if isinstance(content, list) and content else content
    return m.get("role") == "user" and isinstance(text, str) and text.startswith(STATE_HEAD)


def play(
    session: Session,
    llm: LLM,
    budget: Budget,
    trace_path: Path | None = None,
    gate: Gate | None = None,
    ticket: Ticket | None = None,
) -> GameResult:
    """gate + ticket: the game's model calls wait for a slot of a Gate and spend its pool of work
    tokens (gate.py); budget.max_seconds stays a safety limit.
    When the context is full the model first rewrites notes.md in one turn (TRIM_NOTES_REQUEST),
    then the context is trimmed to the system prompt + a one-line note + the newest messages (that
    turn among them) + where the game stands (see trim). A later trim that still keeps that turn
    only drops the older messages (no rewrite, no new state message): all it drops is older than
    the rewrite.
    Level restarts (budget.level_restart_tokens): at each level's start the conversation, the last
    notes turn, the workspace and the trackers are kept; an attempt that has generated that many
    tokens on the level goes back to them at its next trim, instead of the trim (Session.restart_level:
    the game's RESET, the level's action numbers and python's frames from there) - like a trim for the
    server's session (its old context released) and the gate (a break; the end of its level-1 pass,
    the level's tokens counting on). Instead of the trim's notes turn the attempt's last turn says
    what did not work (RESTART_REFLECT_REQUEST); the next attempt starts with every earlier
    attempt's answer."""
    just_trimmed = False  # no model turn since the last trim
    notes_turn = None  # the last rewrite turn's reply (its notes call holds the notes) while kept
    nudged = False  # the last message is the nudge after a reply without a tool call
    cut = False  # (with nudged) that reply hit the reply cap
    too_long = 0  # consecutive ContextTooLong replies
    # this game's key for the server's session-aware KV retention (vllm_xargs arc_session; servers without it
    # ignore the tag; ARC_SESSION_XARGS=0: untagged)
    arc_session = (
        f"{session.game_id}-{uuid.uuid4().hex[:8]}" if os.environ.get("ARC_SESSION_XARGS", "1") == "1" else None
    )
    release = getattr(llm, "release", None) if arc_session else None  # (clients without it: no releases)

    def xargs() -> dict | None:
        """The session tag of a call on the game's conversation (arc_trim: its first after a trim)."""
        return arc_session and {"arc_session": arc_session, **({"arc_trim": 1} if just_trimmed else {})}

    def deadline() -> float:
        return t0 + budget.max_seconds

    def log(**rec):
        if trace_path:
            with open(trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": round(time.time(), 2), **rec}) + "\n")

    def trimmed(ms: list[dict], limit: int, force: bool = False, notes: str = "shown") -> list[dict]:
        """notes: where notes.md is after the trim - "shown" in the state message, "rewritten" in
        the newest turn, "kept" in an earlier rewrite turn that stays (with its state message)."""
        nonlocal just_trimmed
        line = NOTES_IN_TURN if notes == "rewritten" else None
        out = trim(ms, limit, session, scale, force, line, state=notes != "kept")
        if out is not ms:
            just_trimmed = True
            log(type="trim", messages_before=len(ms), messages_after=len(out), notes=notes)
            if release:  # the old context is dead (only the system prompt survives): release its KV now
                threading.Thread(target=release, args=(arc_session,), daemon=True).start()
        return out

    def size(ms: list[dict]) -> float:
        return scale * sum(est_tokens(m) for m in ms)

    def notes_survive(ms: list[dict]) -> bool:
        """The last rewrite turn's notes call stays in a trim of ms to the budget."""
        return notes_turn is not None and any(
            m is notes_turn
            for m in trim(ms, budget.context_tokens, session, scale, True, state=False)
        )

    def rewrite_notes(ms: list[dict], request_for, kind: str, **extra) -> list[dict]:
        """One turn in which the model rewrites notes.md in full with the notes tool's text field
        (only that call is run): the turn's messages to keep - the request with the old notes taken
        out, the reply and its tool results - or [] when it did not rewrite them. request_for(notes)
        is the request. Raises DeadlineReached."""
        nonlocal calls, llm_s, p_tok, c_tok, work
        chars_before = len(session.notes_text)
        request = user_message(request_for(session.notes_text or "(empty)"))
        if gate and not gate.before_call(ticket):
            return []
        try:
            reply = llm.chat([*ms, request], session.tools, deadline=deadline(), xargs=xargs())
        except ContextTooLong:
            log(type=kind, **extra, rewritten=False, error="context too long")
            return []
        calls += 1
        llm_s += reply.seconds
        p_tok += reply.usage.get("prompt_tokens", 0)
        c_tok += reply.usage.get("completion_tokens", 0)
        # (prev_end stays the last game turn's: the next prompt extends that)
        w, uncached = work_tokens(reply.usage, prev_end, PREFILL_WEIGHT)
        work += w
        if gate:
            gate.after_call(ticket, w, session.level)
        rewrite_call, notes_result = None, ""
        for tc in reply.tool_calls:
            if tc["function"]["name"] != "notes":
                continue
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                continue
            text = next(
                (
                    args.get(k)
                    for k in ("text", "content", "notes")
                    if isinstance(args, dict) and isinstance(args.get(k), str)
                ),
                None,
            )
            if text and text.strip():
                notes_result = session.notes(text=text)
                rewrite_call = tc
                break
        log(
            type=kind,
            **extra,
            call=calls,
            seconds=round(reply.seconds, 2),
            work=round(w, 1),
            uncached=uncached,
            usage=reply.usage,
            reasoning_chars=len(reply.reasoning),
            reasoning=reply.reasoning,
            tool_calls=[tc["function"]["name"] for tc in reply.tool_calls],
            rewritten=rewrite_call is not None,
            notes_before=chars_before,
            notes_after=len(session.notes_text),
        )
        if rewrite_call is None:  # (the turn goes: the game goes on as without it)
            return []
        assistant = {"role": "assistant", "content": reply.content}
        if reply.reasoning:
            assistant["reasoning_content"] = reply.reasoning
        assistant["tool_calls"] = reply.tool_calls
        turn = [user_message(request_for(OLD_NOTES_GONE)), assistant]
        for tc in reply.tool_calls:  # (a tool call needs its result in the history)
            result = (
                notes_result
                if tc is rewrite_call
                else "not run: only the notes rewrite runs in this turn"
            )
            turn.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": result})
        return turn

    def reflect(ms: list[dict]) -> str:
        """(level restarts) The attempt's last turn: its answer to RESTART_REFLECT_REQUEST, what did
        not work ("" if none). On the attempt's conversation, as the trim's notes turn would be.
        Raises DeadlineReached."""
        nonlocal calls, llm_s, p_tok, c_tok, work
        if gate and not gate.before_call(ticket):
            return ""
        request = user_message(RESTART_REFLECT_REQUEST.format(level=session.level + 1))
        try:
            reply = llm.chat(
                [*ms, request],
                session.tools,
                deadline=deadline(),
                tool_choice="none",
                max_tokens=RESTART_REFLECT_MAX_TOKENS,
                xargs=xargs(),
            )
        except ContextTooLong:
            log(type="restart_reflection", level=session.level, text="", error="context too long")
            return ""
        calls += 1
        llm_s += reply.seconds
        p_tok += reply.usage.get("prompt_tokens", 0)
        c_tok += reply.usage.get("completion_tokens", 0)
        w, uncached = work_tokens(reply.usage, prev_end, PREFILL_WEIGHT)
        work += w
        if gate:
            gate.after_call(ticket, w, session.level)
        text = reply.content.strip()[:RESTART_REFLECT_CHARS]
        log(
            type="restart_reflection",
            level=session.level,
            call=calls,
            seconds=round(reply.seconds, 2),
            work=round(w, 1),
            uncached=uncached,
            usage=reply.usage,
            finish=reply.finish_reason,
            reasoning=reply.reasoning,
            text=text,
        )
        return text

    def feedback(stop: str) -> None:
        """(final feedback) the model's view of the harness, asked once the game is over."""
        why = (
            f"you completed all {session.n_levels} levels"
            if session.won
            else f"its budget ran out on level {session.level + 1} of {session.n_levels}"
        )
        ms = cap_images(messages)
        over = size(ms) > budget.context_tokens  # (the last turn's results came after the check)
        if over:
            ms = trim(ms, budget.context_tokens, session, scale, True)
        rec = {
            "type": "feedback",
            "stop": stop,
            "level": session.level,
            "n_levels": session.n_levels,
        }
        try:
            reply = llm.chat(
                [*ms, user_message(FEEDBACK_REQUEST.format(why=why))],
                session.tools,
                deadline=time.time() + FEEDBACK_SECONDS,
                tool_choice="none",
                max_tokens=FEEDBACK_MAX_TOKENS,
            )
        except Exception as e:  # noqa: BLE001 - the game's result is already final
            log(**rec, text="", error=f"{type(e).__name__}: {e}")
            return
        log(
            **rec,
            trimmed=over,
            seconds=round(reply.seconds, 2),
            usage=reply.usage,
            finish=reply.finish_reason,
            reasoning=reply.reasoning,
            # (cut off: the end of its thinking)
            text=reply.content.strip() or reply.reasoning.strip()[-3000:],
        )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        user_message(session.intro(), session.intro_images()),
    ]
    t0 = time.time()
    calls = p_tok = c_tok = 0
    llm_s = 0.0
    work = 0.0  # work tokens (gate.py) and the previous call's prompt + reply tokens
    prev_end = 0
    scale = 1.0  # real prompt tokens / estimated (grids tokenize densely)
    stop = "budget: llm calls"
    log(type="start", game=session.game_id, intro=session.intro(), vision=session.vision_scale)
    snap = None  # (level restarts) the current level's start: its messages, notes turn and files
    restarts = 0  # restarts of the current level
    gen0 = 0  # c_tok when the current attempt at the level began

    def take_snapshot() -> None:
        nonlocal snap, restarts, gen0
        restarts, gen0 = 0, c_tok
        snap = {
            "level": session.level,
            "messages": list(messages),
            "notes_turn": notes_turn,
            "fresh": session.level_actions() == 0,  # (the same reply played on after a level-up)
            "session": session.snapshot(),  # (the workspace and the trackers)
            "failed": [],  # the restarted attempts' answers: what did not work
        }

    try:
        while calls < budget.max_llm_calls:
            if session.won:
                stop = "won"
                break
            if time.time() > deadline():
                stop = "budget: time"
                break
            if session.n_actions >= budget.max_actions:
                stop = "budget: actions"
                break
            if budget.max_work_tokens and work >= budget.max_work_tokens:
                stop = "budget: work tokens"
                break
            capped = cap_images(messages)
            if capped is not messages:
                log(type="images_dropped", images=sum(_n_images(m) for m in messages))
                messages = capped
            if budget.level_restart_tokens and (snap is None or session.level != snap["level"]):
                take_snapshot()  # the game's or a new level's start
            over = size(messages) > budget.context_tokens
            if (
                over  # (a trim is due: the restart takes its place)
                and budget.level_restart_tokens
                and c_tok - gen0 >= budget.level_restart_tokens
                and restarts < budget.level_restart_max
            ):
                generated = c_tok - gen0
                try:
                    answer = reflect(messages)
                except DeadlineReached:
                    stop = "budget: time"
                    break
                played = session.restart_level(snap["session"])
                log(
                    type="level_restart",
                    level=session.level,
                    restart=restarts + 1,
                    generated=generated,
                    reset_played=played,
                    actions=session.n_actions,
                )
                if played is None:  # (the RESET was refused: no more restarts of this level)
                    restarts = budget.level_restart_max
                else:
                    restarts += 1
                    gen0 = c_tok
                    messages = list(snap["messages"])
                    if answer:
                        snap["failed"].append(answer)
                    if snap["failed"]:
                        attempts = "\n\n".join(
                            f"Attempt {i}:\n{a}" for i, a in enumerate(snap["failed"], 1)
                        )
                        frame = "" if snap["fresh"] else " (attached)"
                        text = RESTART_NOTES.format(frame=frame, attempts=attempts)
                        images = None if snap["fresh"] else session.intro_images()
                        messages.append(user_message(text, images))
                    elif not snap["fresh"]:
                        messages.append(user_message(RESTART_NOTE, session.intro_images()))
                    notes_turn = snap["notes_turn"]
                    nudged = cut = False
                    too_long = 0
                    just_trimmed = True  # (a new context: like a trim for the server and the gate)
                    if gate:
                        gate.level_restart(ticket)
                    if release:
                        threading.Thread(target=release, args=(arc_session,), daemon=True).start()
                    over = size(messages) > budget.context_tokens  # (only if the level's start was)
            if over and not just_trimmed and notes_survive(messages):
                # the last rewrite turn stays: only the older messages go (its state message stays)
                messages = trimmed(messages, budget.context_tokens, force=True, notes="kept")
            elif over:
                # the notes rewritten first; the turn is the newest, so the trim keeps it, and the
                # state message leaves notes.md out. After a reply without a tool call (e.g. cut off
                # at the reply cap) the request takes the nudge's place; the nudge stays only if
                # there is no rewrite
                turn, base = [], messages
                if not just_trimmed:
                    if nudged:
                        base = messages[:-1]
                    line = TRIM_NOTES_CUT if nudged and cut else ""
                    try:
                        turn = rewrite_notes(
                            base,
                            lambda notes, line=line: TRIM_NOTES_REQUEST.format(
                                notes=notes, cut=line
                            ),
                            "trim_notes",
                            level=session.level,
                        )
                    except DeadlineReached:
                        stop = "budget: time"
                        break
                notes_turn = turn[1] if turn else None
                # (forced: the trim then always happens, also if the estimate is just under)
                messages = trimmed(
                    [*base, *turn] if turn else messages,
                    0 if just_trimmed else budget.context_tokens,
                    force=True,
                    notes="rewritten" if turn else "shown",
                )
                nudged = nudged and not turn
            if gate:  # (it may wait here for a slot; a trim is where it can hand its slot over)
                t_wait = time.time()
                go = gate.before_call(ticket, at_break=just_trimmed)
                if time.time() - t_wait > 1.0:
                    log(type="wait", seconds=round(time.time() - t_wait, 1), turns=ticket.turns)
                if not go:
                    stop = "budget: pool"
                    break
            try:
                # the time budget is hard: a reply still generating at the end is cut off
                reply = llm.chat(messages, session.tools, deadline=deadline(), xargs=xargs())
            except DeadlineReached:
                stop = "budget: time"
                break
            except ContextTooLong:  # (the estimate was off): cut hard
                too_long += 1
                if too_long > 3:
                    stop = "error: context too long"
                    break
                messages = trimmed(messages, 0)
                continue
            too_long = 0
            just_trimmed = nudged = cut = False
            if reply.usage.get("prompt_tokens"):
                scale = reply.usage["prompt_tokens"] / max(1, sum(est_tokens(m) for m in messages))
            calls += 1
            llm_s += reply.seconds
            p_tok += reply.usage.get("prompt_tokens", 0)
            c_tok += reply.usage.get("completion_tokens", 0)
            w, uncached = work_tokens(reply.usage, prev_end, PREFILL_WEIGHT)
            work += w
            prev_end = int(reply.usage.get("prompt_tokens") or 0) + int(
                reply.usage.get("completion_tokens") or 0
            )
            if gate:
                gate.after_call(ticket, w, session.level)
            log(
                type="llm",
                call=calls,
                seconds=round(reply.seconds, 2),
                work=round(w, 1),
                uncached=uncached,
                usage=reply.usage,
                finish=reply.finish_reason,
                reasoning_chars=len(reply.reasoning),
                reasoning=reply.reasoning,
                content=reply.content,
                tool_calls=[
                    {"name": tc["function"]["name"], "args": tc["function"].get("arguments")}
                    for tc in reply.tool_calls
                ],
            )
            # past turns keep their reasoning: it renders the same on every call, so prefix-cache
            # hits stay (v3.7 traces: without it the model re-derived its analysis every call)
            assistant = {"role": "assistant", "content": reply.content}
            if reply.reasoning:
                assistant["reasoning_content"] = reply.reasoning
            if reply.tool_calls:
                assistant["tool_calls"] = reply.tool_calls
            messages.append(assistant)
            if not reply.tool_calls:
                hint = (
                    " Your reasoning hit the token limit and was cut off without a tool call -"
                    " keep reasoning short and write code (python) instead."
                    if reply.finish_reason == "length"
                    else ""
                )
                messages.append({"role": "user", "content": NUDGE + hint})
                nudged, cut = True, reply.finish_reason == "length"
                continue
            for tc in reply.tool_calls:
                name = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                    if isinstance(args, dict):
                        result = session.call(name, args)
                    else:
                        result = "error: arguments must be a JSON object"
                except json.JSONDecodeError as e:
                    result = f"error: arguments are not valid JSON ({e})"
                log(
                    type="tool",
                    name=name,
                    result=clip(result, 4000),  # keep head and tail (level-ups are at the end)
                    actions=session.n_actions,
                    level=session.level,
                )
                # its frame images in the tool result itself, after its text (vLLM keeps a tool
                # message's image parts; until 2026-10-20 they came in a user message after all
                # the turn's results)
                content = tool_content(session.pending_note + result, session.pending_images)
                session.pending_images, session.pending_note = [], ""
                messages.append(
                    {"role": "tool", "tool_call_id": tc.get("id", ""), "content": content}
                )
                if session.won:
                    break
        if session.final_feedback and not stop.startswith("error"):
            feedback("won" if session.won else stop)
    except Exception as e:  # noqa: BLE001 - one broken game must not stop the others
        stop = f"error: {type(e).__name__}: {e}"
    finally:
        if gate:
            gate.done(ticket)
        if release:
            release(arc_session)
    if session.won:
        stop = "won"
    result = GameResult(
        session.game_id,
        session.level,
        session.n_levels,
        session.won,
        session.n_actions,
        calls,
        p_tok,
        c_tok,
        round(time.time() - t0, 1),
        round(llm_s, 1),
        round(session.tool_seconds, 1),
        stop,
        round(work, 1),
    )
    log(type="end", **asdict(result))
    return result
