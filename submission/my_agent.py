"""Submission agent: spliced verbatim into the Kaggle notebook by scripts/build_notebook.py.

Contract (ARC-AGI-3-Agents framework): subclass `agents.agent.Agent`, class named `MyAgent`.
Instead of the framework's per-action `choose_action` loop, `main()` runs our LLM harness
(package `arcagi3`, put on PYTHONPATH by the notebook) directly on the game's `arc_env` -
the same `arc_agi` EnvironmentWrapper type the harness drives locally.

Scheduling: the framework's Swarm creates one agent per game and starts ALL of them at once
(110 on the rerun). A module-level Gate (arcagi3.agent.gate, policy "priority") with the deadline
as its budget lets at most SLOTS games call the model at a time: all games open, a game keeps its
slot until its next context trim, the free slot goes to a game not started yet, then to one still on
its first attempt at level 1 (until its first level restart), then to the waiting game with the
highest expected value of continuing (cluster A/B 2026-10-04, H200, equal work: 57.7 vs 51.4 for
equal time shares; offline replay +2-3; the level-1 pass and the slower decay 2026-11-02, gate.py).

A game never runs past its budget: play() cuts off a reply still generating at its end.

Keepalive: the gateway closes the scorecard after 15 minutes without a game command (every later
action is rejected, the score freezes). When no game has sent one for KEEPALIVE_S - every slot
stuck, e.g. on the model server - a RESET on the game it costs least restarts that clock. And a
game that ends early waits for the deadline (MyAgent.main), so main.py - which closes the
scorecard when every game is done - runs the full time even if all games end.

Config (env, set by the notebook): ARC3_LLM_URL (vLLM server), ARC3_DEADLINE (epoch seconds
by which all games must be done), ARC3_SLOTS (5), ARC3_TRACE_DIR (per-game JSONL traces).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

from agents.agent import Agent
from arcengine import FrameData, GameAction, GameState

from arcagi3.agent import LLM, Budget, Session, play
from arcagi3.agent.gate import Gate, Ticket

# The harness (v43, 2026-10-22; LB 45; v57 with level restarts and the keepalive, 2026-11-02: LB
# 53.96): frame images, the board's objects by name, the notes tool
# with a notes rewrite turn before each context trim (session.py, loop.py); since 2026-10-30 only
# before a trim that would drop the last rewrite turn
VISION_SCALE = 15  # image pixels per grid cell (build_notebook.py sets it)
CONTEXT_TOKENS = 48_000
MAX_REPLY_TOKENS = 32_768  # as on the cluster; build_notebook.py sizes max-model-len for it
# sampling temperature (H200 pair 2026-10-01, 24 x 52k: 0.6 = 51.99 vs 1.0 = 45.65; MTP draft
# acceptance ~58% vs ~49%, +9% tokens/s)
TEMPERATURE = 1.0
MAX_ACTIONS = 100_000  # per game (a safety net only: the score has no action limit)
# level restarts (loop.py LEVEL RESTARTS): generated tokens on a level after which the attempt starts
# over from the level's start at its next context trim (0 = off), and how often per level. 2026-11-02:
# on - replays of 23 local runs with restarts at trims, 455k work tokens a game: none 62.3-62.8,
# 100k 64.4-64.6, 120k 64.5-64.6, 135k 64.6-65.1, 150k 64.3-65.0 (the trim adds up to ~33k)
LEVEL_RESTART_TOKENS = 135_000
LEVEL_RESTART_MAX = 2
# seconds per request: the whole reply (no streaming); a request that times out is sent again and its
# reply generated from scratch. A 32k reply at 15 tok/s per session takes ~36 min (600 s until
# 2026-10-31, at 38 slots)
LLM_TIMEOUT = 3600.0
# seconds without a game command after which the keepalive sends one (the gateway's scorecard closes
# at 15 min: arc_agi STALE_MINUTES)
KEEPALIVE_S = 600.0
# a python call may use at most this many GiB (the sandbox's RLIMIT_DATA): a runaway search
# must not push the notebook into the OOM killer, which would take the model server
os.environ.setdefault("ARC3_SANDBOX_MEM_GB", "8")

LLM_URL = os.environ.get("ARC3_LLM_URL", "http://127.0.0.1:18123")
SLOTS = int(os.environ.get("ARC3_SLOTS", "5"))
DEADLINE = float(os.environ.get("ARC3_DEADLINE", time.time() + 8 * 3600))
TRACE_DIR = os.environ.get("ARC3_TRACE_DIR") or None


for name in ("arc_agi", "urllib3", "requests"):
    logging.getLogger(name).setLevel(logging.WARNING)


# (a level's value: its score weight as the metric has it, no human baseline - 2026-10-30; until
# then an efficiency term with 25 actions a level)
GATE = Gate(SLOTS, float("inf"), "priority", deadline=DEADLINE)
AGENTS: dict[int, Agent] = {}  # ticket index -> its game's agent
LAST_CMD = [time.time()]  # when the gateway last accepted a game command
KEEPALIVE_SKIP: set[int] = set()  # tickets whose keepalive RESET the gateway did not accept


def _stamped(step):
    """env.step that records each command the gateway accepts (its scorecard's idle clock restarts)."""

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        out = step(*args, **kwargs)
        if out is not None:
            LAST_CMD[0] = time.time()
        return out

    return wrapper


def _keepalive_target() -> tuple[Ticket | None, Session | None]:
    """The game a RESET costs least (with GATE.cond held: none of these can act meanwhile), best
    first: one our play ended without a win - an error, the only way before the deadline (its
    completed levels are recorded, a RESET on its unfinished level changes no score); one not
    started yet or waiting for a slot on a level it has not acted on (the gateway answers that
    RESET without playing it: +1 action on the level); else the waiting game the gate values least
    (its stalled level restarts: +1 action). Never a won game (a RESET restarts it from level 1),
    nor one whose keepalive RESET failed before (KEEPALIVE_SKIP)."""
    best = None
    for t in GATE.tickets:
        s = getattr(AGENTS.get(t.index), "session", None)
        if s is None or s.won or t.holding or t.index in KEEPALIVE_SKIP:
            continue
        if not (t.finished or t.waiting or not t.started):
            continue
        rank = 0 if t.finished else 1 if not t.started or s._level_untouched() else 2
        key = (rank, GATE.value(t) if rank == 2 else 0.0, t.index)
        if best is None or key < best[0]:
            best = (key, t, s)
    return (best[1], best[2]) if best else (None, None)


def _keepalive_reset(session: Session | None) -> str:
    """One RESET on the game (GATE.cond held). On a level it has not acted on, the act tool would
    skip it: sent to the gateway as is, which answers it without playing it."""
    if session is None:
        return "no game to RESET"
    if session._level_untouched():
        return "answered" if session.env.step(GameAction.RESET) is not None else "rejected"
    out = session.call("act", {"actions": ["RESET"]})
    # (a paused game comes back to a restarted level: told with its next tool result, after the
    # RESET's frame the act call left in pending_images)
    session.pending_note = (
        "[While this game waited for its turn, the harness pressed RESET to keep the game server's"
        f" session open (its first image below):\n{out}]\n\n"
    )
    return out


def _keepalive() -> None:
    while time.time() < DEADLINE - 60:
        time.sleep(30)
        idle = time.time() - LAST_CMD[0]
        if idle < KEEPALIVE_S:
            continue
        with GATE.cond:  # (no slot changes meanwhile)
            ticket = session = None
            sent = LAST_CMD[0]
            try:
                ticket, session = _keepalive_target()
                out = _keepalive_reset(session)
            except Exception as e:  # noqa: BLE001 - nothing may end this thread before main.py
                out = f"error {type(e).__name__}: {e}"
            if ticket is not None and LAST_CMD[0] == sent:  # (not accepted: another game next time)
                KEEPALIVE_SKIP.add(ticket.index)
        LAST_CMD[0] = max(LAST_CMD[0], time.time() - KEEPALIVE_S + 60)  # (none sent: again in a minute)
        game = session.game_id if session else "-"
        print(f"ARC3 keepalive: no game command for {idle:.0f}s; RESET {game}: {out[:160]!r}", flush=True)


class MyAgent(Agent):
    MAX_ACTIONS = MAX_ACTIONS

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # the swarm made every game's env before creating the agents: its first frame (no action
        # taken) already has the level count, so the gate knows all games up front
        try:
            self.levels = int(self.arc_env.observation_space.win_levels)
        except Exception:  # noqa: BLE001 - unknown: the gate assumes a typical game
            self.levels = 0
        self.ticket = GATE.register(self.game_id, self.levels)
        self.session: Session | None = None  # (the keepalive's view of the game)
        AGENTS[self.ticket.index] = self
        if self.arc_env is not None:
            self.arc_env.step = _stamped(self.arc_env.step)
        if len(AGENTS) == 1:  # (the swarm's first agent; not at import: sandbox processes import this module too)
            LAST_CMD[0] = time.time()
            threading.Thread(target=_keepalive, daemon=True).start()

    def main(self) -> None:  # replaces the framework's choose_action loop
        self.timer = time.time()
        try:
            self._play()  # (the gate hands out the slots inside play())
        except Exception as e:  # noqa: BLE001 - one broken game must not stop the others
            print(f"ARC3 {self.game_id}: error {type(e).__name__}: {e}", flush=True)
        finally:
            # main.py closes the scorecard once every game's thread is done: a game that ended early
            # (an error - all of them if the model server dies -, or a win) waits for the deadline,
            # so the scorecard stays open the whole run (the keepalive keeps it from going idle)
            while time.time() < DEADLINE:
                time.sleep(min(30.0, max(0.0, DEADLINE - time.time())))
            self.cleanup()

    def _play(self) -> None:
        session = Session(
            self.arc_env,
            self.game_id,
            max_actions=MAX_ACTIONS,
            vision_scale=VISION_SCALE,
            # the model's notes.md and code: with the traces if kept, else a new temp dir
            workspace=Path(TRACE_DIR) / "files" / self.game_id if TRACE_DIR else None,
        )
        self.session = session
        llm = LLM(
            LLM_URL,
            "qwen38",
            max_tokens=MAX_REPLY_TOKENS,
            temperature=TEMPERATURE,
            timeout=LLM_TIMEOUT,
            retries=2,
        )
        budget = Budget(
            max_llm_calls=100_000,
            max_seconds=max(0.0, DEADLINE - time.time()),  # (the gate's deadline rules)
            max_actions=MAX_ACTIONS,
            context_tokens=CONTEXT_TOKENS,
            level_restart_tokens=LEVEL_RESTART_TOKENS,
            level_restart_max=LEVEL_RESTART_MAX,
        )
        trace = Path(TRACE_DIR) / f"{self.game_id}.jsonl" if TRACE_DIR else None
        if trace:
            trace.parent.mkdir(parents=True, exist_ok=True)
        r = play(session, llm, budget, trace, gate=GATE, ticket=self.ticket)
        self.action_counter = r.actions
        print(
            f"ARC3 {self.game_id}: levels {r.levels}/{r.n_levels} actions {r.actions} "
            f"calls {r.llm_calls} gen {r.completion_tokens} {r.seconds:.0f}/{budget.max_seconds:.0f}s "
            f"({r.stop_reason})",
            flush=True,
        )

    # the framework's per-action interface is unused (main() is overridden)
    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        return latest_frame.state is GameState.WIN

    def choose_action(self, frames: list[FrameData], latest_frame: FrameData) -> GameAction:
        return GameAction.RESET
