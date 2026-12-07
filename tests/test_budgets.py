"""The game's budgets in play(): a gate's work-token pool, a deadline, a work budget; the final feedback."""

import json

import pytest

from arcagi3 import ENV_DIR, make_arcade
from arcagi3.agent import Budget, Session, play
from arcagi3.agent.gate import Gate
from arcagi3.agent.llm import Reply

needs_data = pytest.mark.skipif(not ENV_DIR.exists(), reason="competition data not downloaded")


class FixedLLM:
    """Every reply: a look call (cheap: no sandbox); usage says 1000 generated tokens, prompts all cached."""

    calls = 0

    def chat(self, messages, tools, deadline=None, tool_choice="auto", max_tokens=None, xargs=None):
        self.calls += 1
        call = {
            "id": "c",
            "type": "function",
            "function": {
                "name": "look",
                "arguments": json.dumps({"r0": 0, "c0": 0, "r1": 3, "c1": 3}),
            },
        }
        usage = {
            "prompt_tokens": 100,
            "completion_tokens": 1000,
            "prompt_tokens_details": {"cached_tokens": 100},
        }
        return Reply("", "", [call], "tool_calls", usage)


@needs_data
def test_play_spends_a_gate_pool_and_a_work_budget(tmp_path):
    gate = Gate(slots=1, pool=3500, policy="share")
    t = gate.register("ls20", 7)
    llm = FixedLLM()
    s = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path)
    r = play(s, llm, Budget(max_llm_calls=50), gate=gate, ticket=t)
    assert r.stop_reason == "budget: pool" and llm.calls == 4 and r.work_tokens == 4000
    llm2 = FixedLLM()
    s2 = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path / "b")
    r2 = play(s2, llm2, Budget(max_llm_calls=50, max_work_tokens=2500))
    assert r2.stop_reason == "budget: work tokens" and llm2.calls == 3


@needs_data
def test_play_under_a_priority_gate_with_a_deadline(tmp_path):
    # (the submission's gate: no pool, the deadline is the budget)
    now = [0.0]
    gate = Gate(1, float("inf"), "priority", deadline=10.0, clock=lambda: now[0])
    t = gate.register("ls20", 7)

    class Ticking(FixedLLM):
        def chat(self, *a, **k):
            now[0] += 3.0  # each call takes 3 s of the gate's clock
            return super().chat(*a, **k)

    llm = Ticking()
    s = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path)
    r = play(s, llm, Budget(max_llm_calls=50, max_seconds=3600), gate=gate, ticket=t)
    assert r.stop_reason == "budget: pool" and llm.calls == 4  # calls start at 0, 3, 6, 9 s


@needs_data
def test_final_feedback_is_one_more_turn_outside_the_budget(tmp_path):
    class Answering(FixedLLM):
        asked = None

        def chat(self, messages, tools, deadline=None, tool_choice="auto", max_tokens=None, xargs=None):
            if tool_choice == "none":
                self.asked = messages[-1]["content"]
                return Reply("the act results helped", "", [], "stop", {"completion_tokens": 7})
            return super().chat(messages, tools, deadline, tool_choice, max_tokens)

    llm, trace = Answering(), tmp_path / "t.jsonl"
    s = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path, final_feedback=True)
    r = play(s, llm, Budget(max_llm_calls=50, max_work_tokens=2500), trace_path=trace)
    assert r.stop_reason == "budget: work tokens" and r.llm_calls == 3 and r.work_tokens == 3000
    assert llm.asked and "budget ran out on level 1 of 7" in llm.asked  # (one more call)
    recs = [json.loads(line) for line in trace.read_text().splitlines()]
    fb = [x for x in recs if x["type"] == "feedback"]
    assert len(fb) == 1 and fb[0]["text"] == "the act results helped" and recs[-1]["type"] == "end"
