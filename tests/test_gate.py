import threading
import time

import pytest

from arcagi3.agent.gate import Gate, PriorityParams, level_weight, priority_value, work_tokens


def test_work_tokens_charge_generated_and_uncached_prompt_tokens():
    usage = {"prompt_tokens": 50_000, "completion_tokens": 1000}
    cached = {**usage, "prompt_tokens_details": {"cached_tokens": 48_000}}
    assert work_tokens(cached, prev_end=0, weight=0.05) == (1000 + 0.05 * 2000, 2000)
    # no cache count from the server: what grew past the previous prompt + reply is new ...
    assert work_tokens(usage, prev_end=47_000, weight=0.05) == (1000 + 0.05 * 3000, 3000)
    # ... and a prompt that shrank (a trim) is computed again
    assert work_tokens(usage, prev_end=90_000, weight=0.05) == (1000 + 0.05 * 50_000, 50_000)


def test_priority_falls_with_the_tokens_spent_on_a_level():
    fresh = priority_value(8, 2, 0)
    assert priority_value(8, 2, 60_000) < fresh  # stuck: lower
    assert priority_value(8, 2, 120_000) < priority_value(8, 2, 60_000)
    assert priority_value(8, 2, 256_000) == pytest.approx(fresh / 2)  # (token_scale: half)
    assert priority_value(8, 2, 512_000) == pytest.approx(fresh / 16)  # (0.5^(2^2): quadratic)
    assert priority_value(8, 2, 300_000) > 0.38 * fresh  # (still worth something at 300k)
    assert priority_value(8, 7, 0) > priority_value(8, 0, 0)  # later levels are worth more
    assert priority_value(8, 2, 20_000, pace=2.0) > priority_value(8, 2, 20_000, pace=0.5) / 4


def test_a_level_is_valued_by_its_metric_weight_alone():
    # its number / the sum of the level numbers: no human baseline, no later levels, no actions
    assert sum(level_weight(7, k) for k in range(1, 8)) == pytest.approx(1.0)
    assert [priority_value(7, k, 0) for k in range(7)] == pytest.approx([k / 28 for k in range(1, 8)])
    # a 6-level game's last level is worth more of it than a 10-level game's (6/21 vs 10/55)
    assert priority_value(6, 5, 0) == pytest.approx(6 / 21)
    assert priority_value(6, 5, 0) > priority_value(10, 9, 0)
    p = PriorityParams(token_scale=31_000.0)
    assert priority_value(8, 2, 31_000, p=p) == pytest.approx(priority_value(8, 2, 0) / 2)


def _play(gate, ticket, calls, log, level_at=None, trim_every=0):
    """A fake game: each model call spends 100 work tokens; level_at: call index -> level;
    trim_every: its context is trimmed before every that many-th call (a natural break)."""
    n = 0
    while n < calls and gate.before_call(
        ticket, timeout=5, at_break=bool(trim_every and n and n % trim_every == 0)
    ):
        n += 1
        log.append(ticket.game_id)
        time.sleep(0.01)  # (a model call takes time: the other games are waiting by now)
        gate.after_call(ticket, 100.0, (level_at or {}).get(n, ticket.level))
    gate.done(ticket)


def _run(gate, games):
    threads = [threading.Thread(target=_play, args=(gate, *g)) for g in games]
    for th in threads:
        th.start()
    for th in threads:
        th.join(30)
    assert not any(th.is_alive() for th in threads)


def test_share_gives_fair_shares_in_order_and_passes_unused_work_on():
    gate = Gate(slots=1, pool=900, policy="share")
    log = []
    tickets = [gate.register(g, 6) for g in ("a", "b", "c")]
    # a ends after 1 call (won): b and c share what it left
    _run(gate, [(tickets[0], 1, log), (tickets[1], 99, log), (tickets[2], 99, log)])
    assert log == ["a"] + ["b"] * 4 + ["c"] * 4  # a 100; then (900-100)/2 = 400 each
    assert tickets[0].allotment == 300 and tickets[1].allotment == 400
    assert gate.left == 0


def test_priority_hands_the_slot_over_only_at_a_trim_and_starts_every_game_first():
    gate = Gate(slots=1, pool=1000, policy="priority")
    log = []
    a, b = gate.register("a", 6), gate.register("b", 6)
    # a starts first and keeps its slot until its trim (before its 4th call); then b, which has
    # not started yet, gets it - and keeps it to the end (it never trims, it never hands over)
    _run(gate, [(a, 99, log, None, 3), (b, 99, log)])
    assert log == ["a"] * 3 + ["b"] * 7
    assert (a.turns, b.turns) == (1, 1)


def test_priority_gives_the_slot_to_progressing_games_over_a_stuck_one():
    gate = Gate(slots=1, pool=4000, policy="priority")
    log = []
    stuck = gate.register("stuck", 6)
    good = gate.register("good", 6)
    stuck.level, stuck.tokens_on_level = 1, 300_000  # a lot spent on its level (past level 1's pass)
    # both trim every 2 calls; good levels up often
    _run(gate, [(stuck, 99, log, None, 2), (good, 99, log, {2: 1, 4: 2, 6: 3}, 2)])
    assert log.count("good") > 3 * log.count("stuck")
    assert gate.left <= 0


def test_priority_with_a_deadline_stops_there():
    now = [0.0]
    gate = Gate(slots=1, pool=float("inf"), policy="priority", deadline=100.0, clock=lambda: now[0])
    t = gate.register("a", 8)
    assert gate.before_call(t, timeout=1)
    now[0] = 95.0
    assert gate.before_call(t, timeout=1)
    now[0] = 100.0
    assert not gate.before_call(t, timeout=1)  # no call starts after the deadline


def test_gate_rejects_an_unknown_policy():
    with pytest.raises(ValueError, match="share or priority"):
        Gate(1, 100, policy="fifo")


def test_a_level_restart_keeps_the_levels_tokens():
    # (loop.py LEVEL RESTARTS) a restarted attempt is no fresh level: its tokens go on counting
    gate = Gate(slots=1, pool=float("inf"), policy="priority")
    t = gate.register("a", 6)
    gate.after_call(t, 150_000.0, 2)
    gate.level_restart(t)
    assert t.level == 2 and t.tokens_on_level == 150_000.0 and t.restarts == 1
    gate.after_call(t, 100.0, 3)  # a level-up: a fresh level, no restarts yet
    assert t.tokens_on_level == 100.0 and t.restarts == 0


def test_priority_gives_level_1_its_first_attempt_before_the_values():
    # (the level-1 pass) a game on its first attempt at level 1 gets the slot before games on later
    # levels, worth more; its first restart (or l1_pass work tokens) ends that
    gate = Gate(slots=1, pool=float("inf"), policy="priority")
    ahead, l1 = gate.register("ahead", 6), gate.register("l1", 6)
    for t in (ahead, l1):
        t.started = t.waiting = True
    ahead.level, l1.tokens_on_level = 4, 100_000.0
    assert gate.value(ahead) > gate.value(l1) and gate._next() is l1
    gate.level_restart(l1)
    assert gate._next() is ahead
    l1.restarts, l1.tokens_on_level = 0, gate.params.l1_pass  # (restarts off: the pass ends here)
    assert gate._next() is ahead
