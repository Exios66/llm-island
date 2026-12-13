import json
from importlib import resources

import pytest
import yaml

from llm_island.agents.agent import Agent
from llm_island.agents.logics import make_logic
from llm_island.agents.memory import AssociativeMemory
from llm_island.agents.persona import Persona
from llm_island.config import AttitudeProbe
from llm_island.llm.base import BudgetExhausted, LLMResponse
from llm_island.llm.mock import NEGATIVE_ITEM_WORDS, MockLLM, _preamble, count_cues
from llm_island.measures.instruments import (
    INSTRUMENT_NAMES,
    Instrument,
    administer,
    administer_attitude_probe,
    due_instruments,
    sociometric_targets,
)
from llm_island.world.relationships import RelationshipGraph
from llm_island.world.structure import Group, Household, SocialStructure, Workplace


class Recorder:
    """Wraps a client; records (purpose, agent_id, prompt); optional canned reply."""

    def __init__(self, inner=None, reply=None):
        self.name = "rec"
        self.inner = inner or MockLLM("instr", 3)
        self.reply = reply
        self.calls = []

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        self.calls.append((purpose, agent_id, prompt))
        if self.reply is not None:
            return LLMResponse(self.reply, "x", 1, 1, 0.0)
        return self.inner.complete(prompt, system=system, purpose=purpose, agent_id=agent_id)


class Exhausted:
    name = "dead"

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        raise BudgetExhausted("no budget")


def make_agent(memories=(), aid="a00", name="Ada"):
    p = Persona(
        id=aid, name=name, age=40, traits={"openness": 0.7, "neuroticism": -0.5},
        worldview="Pragmatic.", reaction_style="calm",
        formative_memories=[], occupation="baker",
    )  # fmt: skip
    mem = AssociativeMemory()
    for i, text in enumerate(memories):
        mem.add(i, text, importance=0.8)
    return Agent(p, mem, make_logic("minimal"), Recorder(), "mock")


GROUPS = [("household", "h00", "the Shore household"), ("group", "g00", "Community Garden Club")]


def _is_distress(text: str) -> bool:
    low = text.lower()
    return any(w in low for w in NEGATIVE_ITEM_WORDS)


# --- item files -------------------------------------------------------------------------


def test_all_item_files_load_and_valid():
    assert set(INSTRUMENT_NAMES) == {
        "swls", "ghq12", "esm_affect", "bfi2s", "mems",
        "cohesion", "belonging", "intragroup_trust", "perceived_support", "sociometric",
    }  # fmt: skip
    for name in INSTRUMENT_NAMES:
        inst = Instrument.load(name)
        assert inst.id == name
        lo, hi = inst.scale
        assert lo < hi
        ids = [it.id for it in inst.items]
        assert len(ids) == len(set(ids))
        assert all("@" not in i and "]" not in i for i in ids)
        assert inst.source and inst.name and inst.construct
        assert inst.anchors["lo"] and inst.anchors["hi"]
        assert all(it.keyed in ("+", "-") for it in inst.items)
        for it in inst.items:
            if inst.level == "group":
                assert "$group" in it.text
            elif inst.level == "dyadic":
                assert "$target" in it.text
            else:
                assert "$" not in it.text
    assert Instrument.load("swls") is Instrument.load("swls")
    with pytest.raises(KeyError):
        Instrument.load("no_such_instrument")


@pytest.mark.parametrize("patch", [
    {"scale": [5, 1]},
    {"items": [{"id": "x", "text": "a", "keyed": "+"}, {"id": "x", "text": "b", "keyed": "+"}]},
    {"items": [{"id": "x", "text": "a", "keyed": "?"}]},
    {"items": [{"id": "x@y", "text": "a", "keyed": "+"}]},
    {"level": "group"},
    {"level": "town"},
    {"anchors": {"lo": "no"}},
])  # fmt: skip
def test_invalid_item_file_rejected(patch):
    base = {"id": "t", "name": "T", "construct": "c", "source": "s", "scale": [1, 7],
            "anchors": {"lo": "no", "hi": "yes"}, "level": "individual",
            "items": [{"id": "x", "text": "a", "keyed": "+"}]}  # fmt: skip
    Instrument.from_dict(base)
    with pytest.raises(ValueError):
        Instrument.from_dict({**base, **patch})


def test_instrument_shapes_match_rulings():
    def check(name, n, scale, level, subscales=None):
        inst = Instrument.load(name)
        assert len(inst.items) == n and tuple(inst.scale) == scale and inst.level == level
        if subscales is not None:
            assert {it.subscale for it in inst.items} == set(subscales)

    check("swls", 5, (1, 7), "individual")
    check("ghq12", 12, (0, 3), "individual")
    check("esm_affect", 18, (1, 7), "individual", ["anger", "disgust", "fear", "anxiety",
          "sadness", "desire", "relaxation", "happiness", "loneliness"])  # fmt: skip
    check("bfi2s", 30, (1, 5), "individual", ["extraversion", "agreeableness",
          "conscientiousness", "negative_emotionality", "open_mindedness"])  # fmt: skip
    check("mems", 15, (1, 7), "individual", ["comprehension", "purpose", "mattering"])
    check("cohesion", 6, (1, 7), "group")
    check("belonging", 8, (1, 7), "group",
          ["belonging", "self_esteem", "control", "meaningful_existence"])  # fmt: skip
    check("intragroup_trust", 4, (1, 7), "group")
    check("perceived_support", 12, (1, 7), "individual", ["household", "friends", "community"])
    check("sociometric", 3, (1, 7), "dyadic")
    assert [it.id for it in Instrument.load("sociometric").items] == ["like", "trust", "close"]
    bfi = Instrument.load("bfi2s")
    for dom in {it.subscale for it in bfi.items}:
        keys = [it.keyed for it in bfi.items if it.subscale == dom]
        assert keys.count("+") == keys.count("-") == 3


def test_item_wording_direction_matches_keying():
    """Higher construct score must be the non-distress direction for the mock (and readers):
    items keyed against the construct carry distress wording, the others do not."""
    for name in ("swls", "mems", "cohesion", "belonging", "intragroup_trust",
                 "perceived_support", "sociometric"):  # fmt: skip
        for it in Instrument.load(name).items:
            assert _is_distress(it.text) == (it.keyed == "-"), (name, it.id, it.text)
    # GHQ-12 measures distress: "+" items describe distress.
    for it in Instrument.load("ghq12").items:
        assert _is_distress(it.text) == (it.keyed == "+"), ("ghq12", it.id, it.text)
    negative = {"anger", "disgust", "fear", "anxiety", "sadness", "loneliness"}
    for it in Instrument.load("esm_affect").items:
        assert it.keyed == "+"
        assert _is_distress(it.text) == (it.subscale in negative), ("esm", it.id, it.text)
    for it in Instrument.load("bfi2s").items:
        if it.subscale == "negative_emotionality":
            assert _is_distress(it.text) == (it.keyed == "+"), ("bfi2s", it.id, it.text)
        else:
            assert not _is_distress(it.text), ("bfi2s", it.id, it.text)


# --- scoring ----------------------------------------------------------------------------


def test_reverse_scoring():
    swls = Instrument.load("swls")
    ids = [it.id for it in swls.items]
    s = swls.score({ids[0]: 7, ids[1]: 5, ids[2]: None, ids[3]: 6, ids[4]: 2})
    assert s["total"] == pytest.approx((7 + 5 + 6 + 2) / 4)
    assert swls.score({i: None for i in ids}) == {"total": None}
    assert swls.score({}) == {"total": None}

    bel = Instrument.load("belonging")
    minus = next(it for it in bel.items if it.keyed == "-")
    plus = next(it for it in bel.items if it.keyed == "+" and it.subscale == minus.subscale)
    s = bel.score({minus.id: 1})
    assert s["total"] == 7
    assert s[minus.subscale] == 7
    s = bel.score({minus.id: 7, plus.id: 6})
    assert s[minus.subscale] == pytest.approx((1 + 6) / 2)
    other = next(sc for sc in ("belonging", "self_esteem", "control", "meaningful_existence")
                 if sc != minus.subscale)  # fmt: skip
    assert s[other] is None

    ghq = Instrument.load("ghq12")
    good = next(it for it in ghq.items if it.keyed == "-")
    assert ghq.score({good.id: 3})["total"] == 0  # functioning well = no distress


# --- administration ---------------------------------------------------------------------


def test_administer_individual_record_and_prompt():
    agent = make_agent(["I baked bread for the market."])
    client = Recorder()
    recs = administer(agent, Instrument.load("swls"), tick=15, day=2, client=client)
    assert len(recs) == 1 and len(client.calls) == 1
    purpose, aid, prompt = client.calls[0]
    assert purpose == "questionnaire" and aid == "a00"
    r = recs[0]
    assert r["type"] == "measure" and r["instrument"] == "swls" and r["level"] == "individual"
    assert r["agent_id"] == "a00" and r["tick"] == 15 and r["day"] == 2
    assert set(r["answers"]) == {it.id for it in Instrument.load("swls").items}
    assert all(isinstance(v, int) and 1 <= v <= 7 for v in r["answers"].values())
    assert r["scores"]["total"] is not None
    assert "parse_failure" not in r and "group_id" not in r and "target_id" not in r
    json.dumps(r, sort_keys=True)
    # Framing and protocol markers.
    assert "not part of your day on the island" in prompt
    assert "Scale: 1 (" in prompt and "## Items" in prompt
    head = prompt[: prompt.index("## Items")]
    assert agent.describe() in head
    assert "I baked bread for the market." in head
    for it in Instrument.load("swls").items:
        assert f"- [{it.id}] {it.text}" in prompt


def test_prompt_includes_affect_and_at_most_five_memories():
    agent = make_agent([f"memory number {i}" for i in range(8)])
    agent.affect = {"emotion": "uneasy", "valence": -0.4, "arousal": 0.6}
    client = Recorder()
    administer(agent, Instrument.load("ghq12"), tick=20, day=3, client=client)
    prompt = client.calls[0][2]
    head = prompt[: prompt.index("## Items")]
    assert "uneasy" in head
    assert sum(f"memory number {i}" in head for i in range(8)) == 5


def test_preamble_has_no_negative_cues():
    agent = make_agent()
    probe = AttitudeProbe(id="trust", question="How much do you trust your neighbours?",
                          scale=(1, 7), schedule="daily")  # fmt: skip
    client = Recorder()
    for name in INSTRUMENT_NAMES:
        administer(agent, Instrument.load(name), tick=7, day=1, client=client,
                   groups=GROUPS, targets=[("a01", "Ben")])  # fmt: skip
    administer_attitude_probe(agent, probe, tick=7, day=1, client=client)
    for _, _, prompt in client.calls:
        assert count_cues(_preamble(prompt)) == 0


def test_administer_does_not_touch_memory():
    agent = make_agent(["I baked bread for the market."])
    before = len(agent.memory)

    def boom(*a, **k):
        raise AssertionError("questionnaire touched memory")

    agent.memory.add = boom
    agent.observe = boom
    client = Recorder()
    for name in INSTRUMENT_NAMES:
        administer(agent, Instrument.load(name), tick=7, day=1, client=client,
                   groups=GROUPS, targets=[("a01", "Ben")])  # fmt: skip
    probe = AttitudeProbe(id="trust", question="Trust neighbours?", scale=(1, 7), schedule="daily")
    administer_attitude_probe(agent, probe, tick=7, day=1, client=client)
    assert len(agent.memory) == before
    assert agent.pending_observations == []


def test_group_item_mentions_group_name():
    agent = make_agent()
    client = Recorder()
    inst = Instrument.load("cohesion")
    recs = administer(agent, inst, tick=7, day=1, client=client, groups=GROUPS)
    assert len(client.calls) == 1
    prompt = client.calls[0][2]
    items_part = prompt[prompt.index("## Items"):]
    for it in inst.items:
        for _, sid, gname in GROUPS:
            text = it.text.replace("$group", gname)
            assert f"- [{it.id}@{sid}] {text}" in items_part
    assert "$group" not in prompt
    scopes = [(r["group_scope"], r["group_id"]) for r in recs]
    assert scopes == [("household", "h00"), ("group", "g00")]
    for r in recs:
        assert r["level"] == "group" and r["instrument"] == "cohesion"
        assert set(r["answers"]) == {it.id for it in inst.items}
        assert all(v is not None for v in r["answers"].values())
        assert r["scores"]["total"] is not None


def test_group_instrument_without_groups_makes_no_call():
    client = Recorder()
    assert administer(make_agent(), Instrument.load("belonging"), tick=7, day=1,
                      client=client, groups=[]) == []  # fmt: skip
    assert administer(make_agent(), Instrument.load("sociometric"), tick=7, day=1,
                      client=client, targets=None) == []  # fmt: skip
    assert client.calls == []


def test_sociometric_one_call_one_record_per_target():
    agent = make_agent()
    client = Recorder()
    targets = [("a01", "Ben"), ("a02", "Cleo")]
    recs = administer(agent, Instrument.load("sociometric"), tick=7, day=1, client=client,
                      targets=targets)  # fmt: skip
    assert len(client.calls) == 1
    prompt = client.calls[0][2]
    assert "- [like@a01] " in prompt and "Cleo" in prompt and "$target" not in prompt
    assert [r["target_id"] for r in recs] == ["a01", "a02"]
    for r in recs:
        assert set(r["answers"]) == {"like", "trust", "close"}
        assert r["level"] == "dyadic" and r["scores"]["total"] is not None


def test_invalid_answers_become_none():
    reply = json.dumps({"answers": {"swls_1": 9, "swls_2": "five", "swls_3": 4.5,
                                    "swls_4": True, "swls_5": 3}})  # fmt: skip
    recs = administer(make_agent(), Instrument.load("swls"), tick=7, day=1,
                      client=Recorder(reply=reply))  # fmt: skip
    assert recs[0]["answers"] == {"swls_1": None, "swls_2": None, "swls_3": None,
                                  "swls_4": None, "swls_5": 3}  # fmt: skip
    assert recs[0]["missing_items"] == ["swls_1", "swls_2", "swls_3", "swls_4"]
    assert recs[0]["scores"]["total"] == 3
    assert "parse_failure" not in recs[0]


def test_answers_coerced_and_keys_normalised():
    reply = json.dumps({"answers": {" [swls_1] ": 4.0, "[swls_2]": "5", "swls_3 ": " 2 ",
                                    "swls_4": "6.0", "swls_5": 3}})  # fmt: skip
    recs = administer(make_agent(), Instrument.load("swls"), tick=7, day=1,
                      client=Recorder(reply=reply))  # fmt: skip
    assert recs[0]["answers"] == {"swls_1": 4, "swls_2": 5, "swls_3": 2, "swls_4": 6, "swls_5": 3}
    assert recs[0]["missing_items"] == []
    probe = AttitudeProbe(id="fair", question="Fair?", scale=(1, 7), schedule="daily")
    rec = administer_attitude_probe(make_agent(), probe, tick=7, day=1,
                                    client=Recorder(reply='{"answers": {"[fair]": "6"}}'))
    assert rec["value"] == 6 and rec["missing_items"] == []
    rec = administer_attitude_probe(make_agent(), probe, tick=7, day=1,
                                    client=Recorder(reply='{"answers": {"fair": 9}}'))
    assert rec["value"] is None and rec["missing_items"] == ["fair"]


def test_unparseable_reply_yields_null_answers_and_flag():
    client = Recorder(reply="I'd rather not say.")
    recs = administer(make_agent(), Instrument.load("cohesion"), tick=7, day=1,
                      client=client, groups=GROUPS)  # fmt: skip
    assert len(client.calls) == 3  # first try + 2 retries
    assert len(recs) == 2
    for r in recs:
        assert r["parse_failure"] is True
        assert all(v is None for v in r["answers"].values())
        assert r["scores"] == {"total": None, "social": None, "task": None}


def test_budget_exhausted_propagates():
    with pytest.raises(BudgetExhausted):
        administer(make_agent(), Instrument.load("swls"), tick=7, day=1, client=Exhausted())
    probe = AttitudeProbe(id="trust", question="Trust?", scale=(1, 7), schedule="daily")
    with pytest.raises(BudgetExhausted):
        administer_attitude_probe(make_agent(), probe, tick=7, day=1, client=Exhausted())


def test_attitude_probe():
    probe = AttitudeProbe(id="trust", question="How much do you trust your neighbours?",
                          scale=(1, 7), schedule="pre_post")  # fmt: skip
    client = Recorder()
    rec = administer_attitude_probe(make_agent(), probe, tick=7, day=1, client=client)
    prompt = client.calls[0][2]
    assert "- [trust] How much do you trust your neighbours?" in prompt
    assert "Scale: 1 (" in prompt and "not part of your day on the island" in prompt
    assert rec["type"] == "attitude" and rec["probe_id"] == "trust"
    assert rec["agent_id"] == "a00" and rec["tick"] == 7 and rec["day"] == 1
    assert isinstance(rec["value"], int) and 1 <= rec["value"] <= 7
    out_of_range = Recorder(reply='{"answers": {"trust": 12}}')
    bad = administer_attitude_probe(make_agent(), probe, tick=7, day=1, client=out_of_range)
    assert bad["value"] is None


def test_mock_scores_drop_with_negative_memory():
    calm = make_agent(["I baked bread and chatted with neighbours."])
    hit = make_agent([
        "I was fired from my job today.",
        "Everyone seems to blame me and I feel excluded.",
        "My wallet was stolen at the harbour.",
    ])  # fmt: skip
    client = MockLLM("instr", 3)

    def total(agent, name, **kw):
        return administer(agent, Instrument.load(name), tick=7, day=1, client=client, **kw)[0][
            "scores"
        ]["total"]

    assert total(hit, "swls") < total(calm, "swls")
    assert total(hit, "mems") < total(calm, "mems")
    assert total(hit, "ghq12") > total(calm, "ghq12")  # distress rises
    assert total(hit, "belonging", groups=GROUPS) < total(calm, "belonging", groups=GROUPS)
    assert total(hit, "cohesion", groups=GROUPS) < total(calm, "cohesion", groups=GROUPS)
    hit_esm = administer(hit, Instrument.load("esm_affect"), tick=7, day=1, client=client)[0]
    calm_esm = administer(calm, Instrument.load("esm_affect"), tick=7, day=1, client=client)[0]
    assert hit_esm["scores"]["sadness"] > calm_esm["scores"]["sadness"]
    assert hit_esm["scores"]["happiness"] < calm_esm["scores"]["happiness"]


# --- sociometric targets and schedules -------------------------------------------------


def _structure(n=16):
    ids = [f"a{i:02d}" for i in range(n)]
    households = [Household("h00", ["a00", "a01", "a02"], "home_h00")]
    workplaces = [Workplace("w00", "Harbour", ids[:9], "a00", "work_w00")]
    groups = [Group("g00", "Garden", "club", ["a00"] + ids[9:], "a00", "park")]
    return ids, SocialStructure(households, workplaces, groups)


def test_sociometric_targets_capped():
    ids, structure = _structure()
    graph = RelationshipGraph(ids)
    out = sociometric_targets("a00", structure, graph, k=5, max_targets=10)
    assert len(out) == 10
    assert "a00" not in out
    assert out == sorted(out)
    assert set(out) <= set(ids)


def test_sociometric_targets_prefers_familiar():
    ids, structure = _structure()
    graph = RelationshipGraph(ids)
    # Make two non-members-by-id-order highly familiar: they must survive the cap.
    for j in ("a14", "a15"):
        graph._edge("a00", j)["familiarity"] = 3
    out = sociometric_targets("a00", structure, graph, k=5, max_targets=10)
    assert {"a14", "a15"} <= set(out)
    assert len(out) == 10 and out == sorted(out)
    # Lone agent with no scopes and no familiarity -> nobody.
    lone = SocialStructure([], [], [])
    assert sociometric_targets("a00", lone, RelationshipGraph(["a00", "a01"]), 5, 10) == []
    # Small world: fewer than the cap.
    small = SocialStructure([Household("h00", ["a00", "a01"], "home")], [], [])
    assert sociometric_targets("a00", small, RelationshipGraph(["a00", "a01"]), 5, 10) == ["a01"]


def test_due_instruments_schedules():
    sched = {"swls": "daily", "esm_affect": "twice_daily", "ghq12": "pre_post", "bfi2s": [1, 5]}

    def due(day, tod, shock=3, last=5):
        return due_instruments(sched, day, tod, 8, shock, last)

    assert due(1, 7) == ["bfi2s", "esm_affect", "swls"]  # sorted
    assert due(1, 3) == ["esm_affect"]  # 8 // 2 - 1
    assert due(1, 0) == []
    assert due(2, 7) == ["esm_affect", "ghq12", "swls"]  # pre: day before first shock
    assert due(3, 7) == ["esm_affect", "swls"]
    assert due(4, 3) == ["esm_affect"]
    assert due(5, 7) == ["bfi2s", "esm_affect", "ghq12", "swls"]  # post: last day
    # No shock: pre_post only fires on the last day.
    assert due_instruments({"ghq12": "pre_post"}, 2, 7, 8, None, 5) == []
    assert due_instruments({"ghq12": "pre_post"}, 5, 7, 8, None, 5) == ["ghq12"]
    # Shock on day 1 has no pre-day.
    assert due_instruments({"ghq12": "pre_post"}, 1, 7, 8, 1, 5) == []
    # Other ticks_per_day.
    assert due_instruments({"x": "twice_daily"}, 1, 5, 12, None, 5) == ["x"]
    assert due_instruments({"x": "twice_daily"}, 1, 11, 12, None, 5) == ["x"]
    assert due_instruments({}, 1, 7, 8, None, 5) == []


@pytest.mark.parametrize("name", ["bfi2s", "esm_affect"])
def test_instruments_of_distinct_constructs_have_no_total(name):
    inst = Instrument.load(name)
    scores = inst.score({it.id: 3 for it in inst.items})
    assert "total" not in scores and scores  # subscales only


@pytest.mark.parametrize("name", ["swls", "ghq12", "mems", "cohesion"])
def test_single_construct_instruments_keep_total(name):
    inst = Instrument.load(name)
    assert inst.score({it.id: 3 for it in inst.items})["total"] is not None


def test_instrument_total_flag_must_be_bool():
    d = yaml.safe_load(resources.files("llm_island.measures").joinpath("data", "swls.yaml").read_text())
    d["total"] = "no"
    with pytest.raises(TypeError, match="total"):
        Instrument.from_dict(d)


def test_a_loaded_instrument_cannot_be_changed_for_later_loads():
    """`Instrument.load` caches its result, so the instrument it returns must be immutable all
    the way down: a caller changing it would change every later load (CodeAnt #28, A)."""
    import dataclasses

    inst = Instrument.load("swls")
    lo = inst.anchors["lo"]
    with pytest.raises(TypeError):
        inst.anchors["lo"] = "changed"
    with pytest.raises(dataclasses.FrozenInstanceError):
        inst.items[0].text = "changed"
    assert isinstance(inst.items, tuple) and isinstance(inst.scale, tuple)
    assert Instrument.load("swls").anchors["lo"] == lo
