import json
import math

import pytest

from llm_island.agents.agent import Agent
from llm_island.agents.intent import INTENT_KINDS, Intent
from llm_island.agents.logics import DecisionContext, make_logic
from llm_island.agents.memory import AssociativeMemory
from llm_island.agents.persona import Persona
from llm_island.llm.base import BudgetExhausted, LLMResponse
from llm_island.llm.mock import MockLLM

OPTIONS = [
    '- option: {"kind": "move", "destination": "cafe"}',
    '- option: {"kind": "talk", "target": "a01"}',
    '- option: {"kind": "rest"}',
]


class Recorder:
    """Wraps a client; records (purpose, agent_id, prompt)."""

    def __init__(self, inner=None, reply=None):
        self.name = "rec"
        self.inner = inner or MockLLM("m", 1)
        self.reply = reply
        self.calls = []

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        self.calls.append((purpose, agent_id, prompt))
        if self.reply is not None:
            return LLMResponse(self.reply, "x", 1, 1, 0.0)
        return self.inner.complete(prompt, system=system, purpose=purpose, agent_id=agent_id)


def make_agent(logic="minimal", client=None):
    p = Persona(
        id="a00", name="Ada", age=40, traits={"openness": 0.7, "neuroticism": -0.5},
        worldview="Pragmatic.", reaction_style="calm",
        formative_memories=[], occupation="baker",
    )  # fmt: skip
    return Agent(p, AssociativeMemory(), make_logic(logic), client or Recorder(), "mock")


def ctx(observations=("The bakery is busy.",), tick=3):
    return DecisionContext(
        tick=tick, time_str="Day 1 09:00", location_id="square", location_desc="the town square",
        present=[("a01", "Ben")], observations=list(observations), options=list(OPTIONS),
    )  # fmt: skip


@pytest.mark.parametrize("logic", ["minimal", "rational", "esa"])
def test_each_logic_returns_valid_intent_with_mock(logic):
    a = make_agent(logic)
    a.observe(1, "The bakery is busy.")
    intent = a.decide(ctx())
    assert intent.kind in INTENT_KINDS
    assert not a.last_parse_failure
    assert "intent" in a.last_trace
    assert a.logic_name == logic
    assert all(c[1] == "a00" for c in a.client.calls)


def test_minimal_uses_only_window():
    a = make_agent("minimal")
    for i in range(4):
        a.observe(i, f"event number {i} happened")
    a.decide(ctx())
    prompt = a.client.calls[0][2]
    assert len(a.client.calls) == 1 and a.client.calls[0][0] == "intent"
    assert "event number 0 happened" not in prompt
    for i in (1, 2, 3):
        assert f"event number {i} happened" in prompt
    for line in OPTIONS:
        assert line in prompt


def test_rational_makes_three_calls():
    a = make_agent("rational")
    a.decide(ctx())
    assert [c[0] for c in a.client.calls] == ["appraisal", "options", "intent"]
    assert set(a.last_trace) >= {"assessment", "options", "intent"}


def test_esa_sets_affect_and_writes_reflection():
    a = make_agent("esa")
    a.decide(ctx())
    assert [c[0] for c in a.client.calls] == [
        "appraisal", "self_perception", "situation_perception", "intent",
    ]  # fmt: skip
    assert a.affect is not None
    assert -1 <= a.affect["valence"] <= 1 and 0 <= a.affect["arousal"] <= 1
    assert "What kind of person is Ada?" in a.client.calls[1][2]
    assert "What kind of situation is this?" in a.client.calls[2][2]
    first = a.affect["emotion"]
    a.decide(ctx())  # previous affect flows into next appraisal prompt
    assert first in a.client.calls[4][2]
    n = len(a.memory)
    a.end_of_day(1, 9)
    assert len(a.memory) == n + 1
    e = a.memory.all()[-1]
    assert e.kind == "reflection" and e.importance == 0.8 and e.text.startswith("Journal (day 1):")


def test_affect_is_clamped():
    reply = json.dumps({"text": "t", "emotion": "rage", "valence": -5, "arousal": 9, "kind": "rest"})
    a = make_agent("esa", Recorder(reply=reply))
    a.decide(ctx())
    assert a.affect == {"emotion": "rage", "valence": -1.0, "arousal": 1.0}


def test_nan_affect_keeps_previous():
    a = make_agent("esa", Recorder(reply=json.dumps(
        {"text": "t", "emotion": "calm", "valence": 0.4, "arousal": 0.2, "kind": "rest"})))
    a.decide(ctx())
    assert a.affect == {"emotion": "calm", "valence": 0.4, "arousal": 0.2}
    for bad in ('{"text": "t", "emotion": "rage", "valence": NaN, "arousal": 0.5, "kind": "rest"}',
                '{"text": "t", "emotion": "rage", "valence": 0.1, "arousal": Infinity, "kind": "rest"}',
                '{"text": "t", "emotion": "rage", "valence": "very", "arousal": 0.5, "kind": "rest"}'):
        a.client.reply = bad
        a.decide(ctx())
        assert a.affect == {"emotion": "calm", "valence": 0.4, "arousal": 0.2}


def test_null_intent_text_is_missing_text():
    it = Intent.from_dict({"kind": "rest", "text": None})
    assert it is not None and it.text == ""
    a = make_agent("minimal", Recorder(reply='{"kind": "complain", "text": null}'))
    assert a.decide(ctx()).kind == "complain" and not a.last_parse_failure


def test_minimal_rational_end_of_day_noop():
    for name in ("minimal", "rational"):
        a = make_agent(name)
        a.end_of_day(1, 5)
        assert len(a.memory) == 0 and a.client.calls == []


@pytest.mark.parametrize("logic", ["minimal", "rational", "esa"])
def test_parse_failure_falls_back_to_rest(logic):
    a = make_agent(logic, Recorder(reply="no json here"))
    intent = a.decide(ctx())
    assert intent.kind == "rest" and intent.text == "parse_failure"
    assert a.last_parse_failure
    a.client.reply = json.dumps({"kind": "rest"})
    a.decide(ctx())
    assert not a.last_parse_failure


def test_invalid_intent_dict_is_parse_failure():
    a = make_agent("minimal", Recorder(reply='{"kind": "teleport"}'))
    assert a.decide(ctx()).text == "parse_failure"
    assert a.last_parse_failure


def test_intent_validation():
    assert Intent.from_dict({"kind": "teleport"}) is None
    assert Intent.from_dict({"kind": "take", "amount": float("nan")}) is None
    assert Intent.from_dict({"kind": "propose_rule", "cap": math.inf}) is None
    assert Intent.from_dict({"kind": "take", "amount": "lots"}) is None
    i = Intent.from_dict({"kind": "take", "resource": "fish", "amount": 2, "bogus": 1})
    assert i is not None and i.amount == 2.0 and not i.secret
    assert Intent.rest("x").kind == "rest"


def test_budget_exhausted_propagates():
    class Boom:
        name = "boom"

        def complete(self, *a, **k):
            raise BudgetExhausted("done")

    for logic in ("minimal", "rational", "esa"):
        with pytest.raises(BudgetExhausted):
            make_agent(logic, Boom()).decide(ctx())


def test_observe_and_drain_and_describe():
    a = make_agent()
    a.observe(1, "one")
    a.observe(2, "two", importance=0.9)
    assert a.drain_observations() == ["one", "two"]
    assert a.drain_observations() == []
    assert [e.kind for e in a.memory.all()] == ["observation"] * 2
    d = a.describe()
    assert "Ada" in d and "baker" in d and len(d.split()) <= 120


def test_make_logic_unknown():
    with pytest.raises(ValueError):
        make_logic("nope")


def test_huge_integer_valence_keeps_previous_affect():
    a = make_agent("esa", Recorder(reply=json.dumps(
        {"text": "t", "emotion": "calm", "valence": 0.4, "arousal": 0.2, "kind": "rest"})))
    a.decide(ctx())
    huge = '{"text": "t", "emotion": "rage", "valence": 1' + "0" * 400 + ', "arousal": 0.5, "kind": "rest"}'
    a.client.reply = huge
    intent = a.decide(ctx())
    assert intent.kind == "rest"
    assert a.affect == {"emotion": "calm", "valence": 0.4, "arousal": 0.2}



@pytest.mark.parametrize(("bad", "nulled"), [
    ('{"text": "t", "emotion": "rage", "valence": NaN, "arousal": 0.5, "kind": "rest"}',
     {"text": "t", "emotion": "rage", "valence": None, "arousal": 0.5, "kind": "rest"}),
    ('{"emotion": "rage", "valence": 0.1, "arousal": -Infinity}',
     {"emotion": "rage", "valence": 0.1, "arousal": None}),
    ('{"emotion": [NaN, {"x": Infinity}], "valence": 0.1, "arousal": 0.5, "extra_7": NaN}',
     {"emotion": [None, {"x": None}], "valence": 0.1, "arousal": 0.5, "extra_7": None}),
])
def test_esa_trace_of_non_finite_appraisal_is_strict_json(bad, nulled):
    # The trace goes into the decision event; NaN/Infinity would make events.jsonl invalid JSON.
    a = make_agent("esa", Recorder(reply=bad))
    a.decide(ctx())
    json.dumps(a.last_trace, allow_nan=False)  # raises ValueError on NaN/Infinity
    assert a.last_trace["appraisal"] == nulled
