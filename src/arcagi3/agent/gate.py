"""Compute for many games sharing a few LLM slots, measured in work tokens instead of seconds.

A work token is a generated token, plus PREFILL_WEIGHT per prompt token the server had to compute
(not in its prefix cache): on the Kaggle GPU prefill runs at ~12.5k tokens/s (the notebook's stress
test: 14 x 100k prompts in 112 s) against ~700 generated tokens/s at full batch, so a prefilled
token costs ~1/18 of a generated one. Budgets in work tokens mean the same on any GPU: an A/B on a
faster one (H200) gives every arm the same compute as the Kaggle machine would, and a policy that
re-prefills more (switching games evicts their KV) pays for it.

Gate: the games of a run share `pool` work tokens and `slots` concurrent model streams.
- policy "share" (the control): games start in order; each gets a fair share of what is left
  ((pool left - what running games still hold) / games not started) and plays it out in one go -
  the submission's Scheduler, in tokens. A game that ends early leaves the rest to later ones.
- policy "priority": every game is open at once. A game keeps its slot until its next natural
  break - a context trim, where its prompt is computed again anyway, so handing the slot over costs
  no KV (the old 4,096-token turns re-read evicted prompts: twice the prefill). The free slot goes to a game that has not started yet
  (all games get a first turn), then to a game still on its first attempt at level 1 (the level-1
  pass: until its first level restart, loop.py LEVEL RESTARTS, or PriorityParams.l1_pass work
  tokens), then to the waiting game with the highest value: the current
  level's score weight as the metric has it (its number / the sum of the game's level numbers) x a
  chance that decays with the work tokens already spent on the level, restarts included (half at
  token_scale). A game stuck on a level loses its turn to games that are progressing. (2026-11-02,
  user: "start from the 1lvl pass till the trim on all games, and later we do slower decay the
  levels should still have decent value at like 300k tokens"; replays of the 3 rst150 runs and of
  23 older runs with restarts, 110 games, 38 slots, 455k work tokens a game, vs the gate before -
  128k, a restart's attempt valued from 0: +1.9 / +0.04, and with 20% / 40% of the games stuck on
  level 1 for good +0.4 / -0.0 (rst150) and -0.4 (older runs at 20%); token_scale 128k / 160k /
  192k all a bit lower. 2026-10-30: no human baseline, no later levels, no
  actions - until then an efficiency term with 25 actions a level, the later levels' weights
  halved per level ahead, and a quarter of the chance decaying with the actions on the level, after
  dfranzen's Milestone-2 priority scheduler; offline replay of 12 runs' traces, 2026-10-03: +6.0
  points at 145k work tokens a game, +2.7 at 100k.)
The game loop calls before_call() before each model call (it blocks for a slot; False = stop;
at_break = the context was just trimmed) and after_call() with the call's work and its level;
done() at the end.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

PREFILL_WEIGHT = 0.056  # a prefilled prompt token, in generated tokens (Kaggle RTX: ~700 / 12,500)


def work_tokens(usage: dict, prev_end: int, weight: float = PREFILL_WEIGHT) -> tuple[float, int]:
    """(work, uncached prompt tokens) of one model call. usage: the server's (prompt_tokens,
    completion_tokens, prompt_tokens_details.cached_tokens if it reports them). prev_end: this
    game's previous prompt + reply tokens - without the cache count, a prompt that grew past it is
    taken as cached up to it (the game kept its slot), one that shrank (a trim) as not cached."""
    gen = int(usage.get("completion_tokens") or 0)
    prompt = int(usage.get("prompt_tokens") or 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is not None:
        uncached = max(0, prompt - int(cached))
    else:
        uncached = prompt - prev_end if prompt >= prev_end else prompt
    return gen + weight * uncached, uncached


@dataclass
class PriorityParams:
    # work tokens on a level at which its chance halves (0.5^((t / token_scale)^2)): the best fit to
    # the chance of solving a level within the next 50k work tokens after t spent on it (4 Helios
    # runs, v43 / v49, 601 levels, 2026-10-30; relative to a fresh level 0.85 / 0.60 / 0.51 at 62k /
    # 100k / 150k, the fit 0.85 / 0.66 / 0.39). Replays of the rerun (110 games from the 2x Helios
    # traces, 22 slots, 200 draws, vs share): +2.39 / +1.16 at 330k / 440k a game; 62k +1.98 /
    # +1.15; 0.5^(t / 164k) +0.31 / -0.42 (too steep early, keeps hopeless late levels ahead of
    # fresh early ones); no decay -7 / -11; the v49 gate +1.99 / -0.19. 2026-11-02: 256k (a level
    # keeps 0.39 of its value at 300k, counted across its restarts; module docstring)
    token_scale: float = 256_000.0
    # the level-1 pass's end in work tokens when no level restart ends it first (restarts off)
    l1_pass: float = 250_000.0


def level_weight(n: int, level: int) -> float:
    """Level `level` (1-based) of an n-level game: its share of the game's score as the metric
    weights it - its number / the sum of the level numbers."""
    return level / (n * (n + 1) / 2)


def priority_value(
    n_levels: int,
    level: int,
    tokens_on_level: float,
    pace: float = 1.0,
    p: PriorityParams | None = None,
) -> float:
    """The value of giving this game the next turn: its current level's score weight x a chance
    that decays with the work tokens spent on the level. level: 0-based, the one being played;
    pace: the game's work per level relative to token_scale (0.5-2)."""
    p = p or PriorityParams()
    n = max(1, n_levels or 8)
    cur = min(level, n - 1) + 1  # the level being played, 1-based
    chance = 0.5 ** ((max(0.0, tokens_on_level) / (p.token_scale * pace)) ** 2)
    return level_weight(n, cur) * chance / pace


@dataclass
class Ticket:
    """One game in the gate."""

    index: int
    game_id: str
    n_levels: int
    level: int = 0
    tokens_on_level: float = 0.0  # work tokens on the current level, its restarts included
    restarts: int = 0  # level restarts of the current level
    spent: float = 0.0  # work tokens this game used
    allotment: float = math.inf  # (share) its fair share, set when it starts
    started: bool = False
    holding: bool = False
    finished: bool = False
    turns: int = 0  # times it got a slot
    waiting: bool = field(default=False, repr=False)
    wait_seq: int = field(default=0, repr=False)  # when it began waiting (ties: longest first)


class Gate:
    def __init__(
        self,
        slots: int,
        pool: float,
        policy: str = "share",
        params: PriorityParams | None = None,
        deadline: float | None = None,
        clock=time.time,
    ) -> None:
        """deadline (epoch seconds; the submission): the budget is time instead of a work-token
        pool - no call starts after it."""
        if policy not in ("share", "priority"):
            raise ValueError(f"policy {policy!r}: share or priority")
        self.slots, self.pool, self.policy = slots, float(pool), policy
        self.params = params or PriorityParams()
        self.left = float(pool)  # work tokens not spent yet
        self.deadline, self.now = deadline, clock
        self.tickets: list[Ticket] = []
        self.free = slots
        self.cond = threading.Condition()
        self.seq = 0

    # ---- the game loop's calls ------------------------------------------------------------
    def register(self, game_id: str, n_levels: int) -> Ticket:
        with self.cond:
            t = Ticket(len(self.tickets), game_id, n_levels)
            self.tickets.append(t)
            return t

    def before_call(self, t: Ticket, timeout: float | None = None, at_break: bool = False) -> bool:
        """Block until t holds a slot; False: t has no budget left (it should stop). at_break: its
        context was just trimmed (priority: the slot goes to the best game, maybe t again)."""
        with self.cond:
            if t.holding:
                if self._over() or (self.policy == "share" and t.spent >= t.allotment):
                    return False
                if self.policy == "share" or not at_break:
                    return True
                self._release(t)  # (priority) a natural break: the best waiting game next
            t.waiting, self.seq = True, self.seq + 1
            t.wait_seq = self.seq
            try:
                while True:
                    if self._over():
                        return False
                    if self.free > 0 and self._next() is t:
                        break
                    if not self.cond.wait(timeout if timeout is not None else 5.0) and timeout:
                        return False  # (tests: give up)
            finally:
                t.waiting = False
            if not t.started:
                t.started = True
                if self.policy == "share":
                    t.allotment = self._fair_share()
            self.free -= 1
            t.holding = True
            t.turns += 1
            if self.policy == "share" and t.spent >= t.allotment:
                self._release(t)
                return False
            return True

    def after_call(self, t: Ticket, work: float, level: int) -> None:
        with self.cond:
            t.spent += work
            self.left -= work
            if level > t.level:  # level-up(s) since the last call: a fresh level
                t.level, t.tokens_on_level, t.restarts = level, 0.0, 0
            t.tokens_on_level += work  # (this call is on the level the game is on now)

    def level_restart(self, t: Ticket) -> None:
        """A level restart (loop.py LEVEL RESTARTS): it ends the level-1 pass; the level's tokens go
        on counting (a restarted attempt is no fresh level: rst150 runs, 1 solve per 427k generated
        tokens after a first restart vs 1 per 59k in a level's first 150k)."""
        with self.cond:
            t.restarts += 1

    def done(self, t: Ticket) -> None:
        with self.cond:
            t.finished = True
            if t.holding:
                self._release(t)

    # ---- internals (with self.cond held) -------------------------------------------------
    def _release(self, t: Ticket) -> None:
        t.holding = False
        self.free += 1
        self.cond.notify_all()

    def _fair_share(self) -> float:
        """(share) what a game starting now gets: the pool left minus what running games still
        hold, over the games not started yet (this one included - it is marked started already)."""
        held = sum(max(0.0, x.allotment - x.spent) for x in self.tickets if x.holding)
        waiting = sum(1 for x in self.tickets if not x.started) + 1
        return max(0.0, (self.left - held) / waiting)

    def _over(self) -> bool:
        """The budget is spent: the pool, or the deadline has passed."""
        return self.left <= 0 or (self.deadline is not None and self.now() >= self.deadline)

    def value(self, t: Ticket) -> float:
        return priority_value(t.n_levels, t.level, t.tokens_on_level, p=self.params)

    def _next(self) -> Ticket | None:
        """The waiting game to get the next free slot: (share) the first registered; (priority)
        the first registered that has not started yet, else one on its first attempt at level 1,
        else the highest value (ties: the one waiting longest)."""
        waiting = [x for x in self.tickets if x.waiting and not x.finished]
        if not waiting:
            return None
        new = [x for x in waiting if not x.started]
        if self.policy == "share":
            return min(new or waiting, key=lambda x: x.index)
        if new:
            return min(new, key=lambda x: x.index)
        l1 = [
            x
            for x in waiting
            if x.level == 0 and not x.restarts and x.tokens_on_level < self.params.l1_pass
        ]
        return max(l1 or waiting, key=lambda x: (round(self.value(x), 8), -x.wait_seq))
