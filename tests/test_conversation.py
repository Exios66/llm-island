import json

import pytest

from llm_island.agents.agent import Agent
from llm_island.agents.intent import Intent
from llm_island.agents.logics import make_logic
from llm_island.agents.memory import AssociativeMemory
from llm_island.agents.persona import Persona
from llm_island.config import ConversationConfig
from llm_island.llm.base import BudgetExhausted, LLMResponse
from llm_island.llm.mock import MockLLM
from llm_island.sim.conversation import (
    Conversation, Utterance, form_conversations, run_conversation,
)  # fmt: skip
from llm_island.sim.tone import rate_conversation
from llm_island.world.map import Location
from llm_island.world.relationships import RelationshipGraph


class Fake:
    name = "fake"

    def __init__(self, replies=None, fn=None):
        self.replies = list(replies or [])
        self.fn = fn
        self.calls = []

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        self.calls.append((purpose, agent_id, prompt))
        text = self.fn(prompt) if self.fn else self.replies.pop(0)
        return LLMResponse(text, "x", 1, 1, 0.0)


def mk(i, name=None, client=None):
    p = Persona(id=f"a{i:02d}", name=name or f"N{i}", age=30, traits={}, worldview="",
                reaction_style="", formative_memories=[], occupation="")  # fmt: skip
    return Agent(p, AssociativeMemory(), make_logic("minimal"), client or MockLLM("m", i), "mock")


CFG = ConversationConfig()
LOC = Location(id="square", name="Town Square", kind="civic")


def graph(agents):
    return RelationshipGraph([a.id for a in agents])


def test_lone_agent_no_conversation():
    a = mk(0)
    assert form_conversations({"square": [a]}, {}, graph([a]), CFG, None) == []
    assert form_conversations({"square": []}, {}, graph([]), CFG, None) == []


def test_talk_target_forms_pair():
    ags = [mk(i) for i in range(4)]
    intents = {"a03": Intent(kind="talk", target="a01"), "a00": Intent.rest()}
    groups = form_conversations({"square": ags}, intents, graph(ags), CFG, None)
    assert [[a.id for a in g] for g in groups] == [["a03", "a01"]]


def test_default_pair_when_nobody_talks_and_deterministic():
    ags = [mk(i) for i in range(3)]
    g = [[a.id for a in grp] for grp in
         form_conversations({"b": ags[:2], "a": ags[1:]}, {}, graph(ags), CFG, None)]
    assert g == [["a01", "a02"]] + [["a00", "a01"]]


def test_talk_without_target_picks_partner():
    ags = [mk(i) for i in range(3)]
    intents = {"a02": Intent(kind="talk", target="nobody")}
    groups = form_conversations({"square": ags}, intents, graph(ags), CFG, None)
    assert [a.id for a in groups[0]][0] == "a02" and len(groups[0]) == 2


def test_max_participants_respected():
    ags = [mk(i) for i in range(7)]
    intents = {a.id: Intent(kind="talk", target="a00") for a in ags[1:]}
    groups = form_conversations({"square": ags}, intents, graph(ags), CFG, None)
    assert len(groups) == 1 and len(groups[0]) == 4
    assert groups[0][0].id == "a01" and groups[0][1].id == "a00"


def test_conversation_stops_at_max_turns():
    ags = [mk(0, "Ada"), mk(1, "Ben")]
    f = Fake(fn=lambda p: json.dumps({"text": "hi", "end": False}))
    ags = [mk(0, "Ada", f), mk(1, "Ben", f)]
    conv = run_conversation(ags, 7, LOC, CFG, None, "ctx", index=2)
    assert conv.id == "c00007_square_2"
    assert conv.ended_by == "max_turns" and len(conv.utterances) == 6
    assert [u.speaker_id for u in conv.utterances[:3]] == ["a00", "a01", "a00"]


def test_end_flag_and_parse_failure():
    f = Fake(replies=[json.dumps({"text": "a", "end": False}), json.dumps({"text": "bye", "end": True})])
    ags = [mk(0, "Ada", f), mk(1, "Ben", f)]
    conv = run_conversation(ags, 1, LOC, CFG, None, "")
    assert conv.ended_by == "a01" and len(conv.utterances) == 2
    f = Fake(fn=lambda p: "garbage")
    ags = [mk(0, "Ada", f), mk(1, "Ben", f)]
    conv = run_conversation(ags, 1, LOC, CFG, None, "")
    assert conv.ended_by == "parse_failure" and conv.utterances == []
    assert ags[0].drain_observations() == []


def test_participants_observe_summary():
    f = Fake(fn=lambda p: json.dumps({"text": "x" * 400, "end": False}))
    ags = [mk(0, "Ada", f), mk(1, "Ben", f)]
    run_conversation(ags, 5, LOC, CFG, None, "")
    obs = ags[0].drain_observations()
    assert len(obs) == 1
    assert obs[0].startswith("At Town Square, you talked with Ben. Ada: xxx")
    prefix = "At Town Square, you talked with Ben. "
    assert len(obs[0]) == len(prefix) + 600
    assert ags[1].drain_observations()[0].startswith("At Town Square, you talked with Ada. ")


def test_budget_exhausted_propagates():
    class Boom(Fake):
        def complete(self, *a, **k):
            raise BudgetExhausted("x")

    ags = [mk(0, "Ada", Boom()), mk(1, "Ben")]
    with pytest.raises(BudgetExhausted):
        run_conversation(ags, 1, LOC, CFG, None, "")


def _conv():
    return Conversation("c", 1, "square", ["a00", "a01"],
                        [Utterance("a00", "hello", 0), Utterance("a01", "I blame Ada", 1),
                         Utterance("a00", "ok", 2)], "max_turns")  # fmt: skip


NAMES = {"a00": "Ada", "a01": "Ben"}


def test_tone_one_call_per_conversation_and_parsed():
    reply = {"ratings": [
        {"turn": 0, "label": "warm", "valence": 1, "blame": None, "gossip_about": "ben",
         "exclusion": False, "support_offer": True, "mentions": ["ADA", "Zed"], "rumour_ids": ["r1", "r9"]},
        {"turn": 1, "label": "angry", "valence": 7.9, "blame": "Ada", "mentions": []},
        {"turn": 5, "label": "warm", "valence": 2},
    ]}  # fmt: skip
    f = Fake(fn=lambda p: json.dumps(reply))
    rs, ok, unrated = rate_conversation(f, _conv(), NAMES, [{"id": "r1", "claim": "Ben stole bread"}])
    assert not ok and unrated == [2]  # turn 5 matches no utterance, so turn 2 is unrated
    assert len(f.calls) == 1 and f.calls[0][0] == "tone"
    prompt = f.calls[0][2]
    assert prompt.index("- rumour r1: Ben stole bread") < prompt.index("## Transcript")
    assert "[1] Ben: I blame Ada" in prompt
    assert [r.turn for r in rs] == [0, 1, 2] and [r.speaker_id for r in rs] == ["a00", "a01", "a00"]
    assert rs[0].label == "warm" and rs[0].gossip_about == "a01" and rs[0].support_offer
    assert rs[0].mentions == ["a00"] and rs[0].rumour_ids == ["r1"]
    assert rs[1].label == "neutral" and rs[1].valence == 2 and rs[1].blame == "a00"
    assert rs[2].label == "neutral" and rs[2].valence == 0
    json.dumps([r.to_dict() for r in rs])


def test_tone_nonfinite_valence_and_mock():
    f = Fake(fn=lambda p: '{"ratings": [{"turn": 0, "valence": NaN, "label": "hostile"}]}')
    rs, ok, _ = rate_conversation(f, _conv(), NAMES, [])
    assert rs[0].valence == 0 and rs[0].label == "hostile"
    rs, ok, _ = rate_conversation(MockLLM("m", 1), _conv(), NAMES, [])
    assert ok and rs[1].label == "hostile" and rs[1].valence == -2


def _ratings(*turns, label="hostile", valence=-2):
    return json.dumps({"ratings": [
        {"label": label, "valence": valence} if t is None else
        {"turn": t, "label": label, "valence": valence} for t in turns]})  # fmt: skip


def test_tone_one_based_turns_accepted():
    rs, ok, _ = rate_conversation(Fake(fn=lambda p: _ratings(1, 2, 3)), _conv(), NAMES, [])
    assert ok and [r.label for r in rs] == ["hostile"] * 3


def test_tone_positional_fallback_when_no_turn_matches():
    rs, ok, _ = rate_conversation(Fake(fn=lambda p: _ratings(None, None, None)), _conv(), NAMES, [])
    assert ok and [r.valence for r in rs] == [-2, -2, -2]
    rs, ok, _ = rate_conversation(Fake(fn=lambda p: _ratings(7, 8, 9)), _conv(), NAMES, [])
    assert ok and [r.valence for r in rs] == [-2, -2, -2]


def test_tone_unmatchable_ratings_not_ok():
    rs, ok, _ = rate_conversation(Fake(fn=lambda p: _ratings(None, None)), _conv(), NAMES, [])
    assert not ok and all(r.label == "neutral" and r.valence == 0 for r in rs)
    rs, ok, _ = rate_conversation(Fake(fn=lambda p: '{"ratings": []}'), _conv(), NAMES, [])
    assert not ok


def test_tone_valence_rounded_not_truncated():
    rs, ok, _ = rate_conversation(Fake(fn=lambda p: _ratings(0, 1, 2, valence=-1.6)), _conv(),
                               NAMES, [])  # fmt: skip
    assert ok and [r.valence for r in rs] == [-2, -2, -2]
    rs, *_ = rate_conversation(Fake(fn=lambda p: _ratings(0, 1, 2, valence=0.7)), _conv(), NAMES, [])
    assert [r.valence for r in rs] == [1, 1, 1]


def test_tone_parse_failure_neutral():
    f = Fake(fn=lambda p: "nope")
    rs, ok, _ = rate_conversation(f, _conv(), NAMES, [])
    assert not ok and len(rs) == 3 and all(r.valence == 0 and r.label == "neutral" for r in rs)


def test_tone_empty_conversation_no_call():
    f = Fake(fn=lambda p: "{}")
    rs, ok, unrated = rate_conversation(f, Conversation("c", 1, "s", ["a00"]), NAMES, [])
    assert (rs, ok, unrated) == ([], True, []) and f.calls == []


def test_conversation_to_dict():
    d = _conv().to_dict()
    assert d["utterances"][0] == {"speaker_id": "a00", "text": "hello", "turn": 0}
    json.dumps(d)


# --- review fixes ------------------------------------------------------------------------


def test_tone_partial_ratings_not_ok():
    rs, ok, unrated = rate_conversation(Fake(fn=lambda p: _ratings(0)), _conv(), NAMES, [])
    assert not ok and unrated == [1, 2]
    assert rs[0].label == "hostile" and [r.label for r in rs[1:]] == ["neutral", "neutral"]


def test_tone_full_failure_lists_every_turn_unrated():
    rs, ok, unrated = rate_conversation(Fake(fn=lambda p: "nope"), _conv(), NAMES, [])
    assert not ok and unrated == [0, 1, 2]


@pytest.mark.parametrize("value, expected", [(True, 0), (False, 0), ("true", 0), (2, 2), (-1.6, -2)])
def test_tone_bool_valence_rates_zero(value, expected):
    reply = json.dumps({"ratings": [{"turn": t, "label": "warm", "valence": value} for t in range(3)]})
    rs, ok, _ = rate_conversation(Fake(fn=lambda p: reply), _conv(), NAMES, [])
    assert ok and [r.valence for r in rs] == [expected] * 3


def test_tone_ambiguous_names_map_to_none():
    names = {"a00": "Ann", "a01": "ann ", "a02": "Cy"}
    reply = json.dumps({"ratings": [
        {"turn": 0, "label": "hostile", "blame": "Ann", "gossip_about": "cy", "mentions": ["ANN", "Cy"]},
        {"turn": 1, "label": "warm"}, {"turn": 2, "label": "warm"}]})  # fmt: skip
    rs, ok, _ = rate_conversation(Fake(fn=lambda p: reply), _conv(), names, [])
    assert ok and rs[0].blame is None and rs[0].gossip_about == "a02" and rs[0].mentions == ["a02"]
