from types import SimpleNamespace

import numpy as np
import pytest

from llm_island.config import ConfigError, ExperimentConfig, ResourceConfig, ShockConfig, StructureConfig
from llm_island.sim.shocks import apply_shock, select_targets
from llm_island.sim.world_state import World
from llm_island.world.clock import Clock
from llm_island.world.map import default_island_map
from llm_island.world.relationships import RelationshipGraph
from llm_island.world.resources import ResourceSystem
from llm_island.world.structure import build_structure

IDS = [f"a{i}" for i in range(10)]


class FakeAgent:
    def __init__(self, aid):
        self.persona = SimpleNamespace(id=aid, name=f"Name{aid}")
        self.id = aid
        self.employed = True
        self.possessions = {"phone"}
        self.obs = []

    def observe(self, tick, text, importance=0.5):
        self.obs.append((tick, text, importance))


def make_world():
    town = default_island_map()
    s = build_structure(
        StructureConfig(
            workplaces=[{"name": "Harbour Logistics", "size": 4},
                        {"name": "Island Clinic", "size": 3}],
            groups=[{"name": "Garden Club", "members": ["a0", "a1", "a2", "a3"]}]),
        IDS, town, np.random.default_rng(0))
    res = ResourceSystem(
        [ResourceConfig(name="well", scope="group", scope_id="g00", quantity=10, regen_per_day=2),
         ResourceConfig(name="fish", scope="town", quantity=20)], s, IDS)
    return World(Clock(), town, s, res, RelationshipGraph(IDS),
                 {a: FakeAgent(a) for a in IDS}, [], np.random.default_rng(1))


def shock(type, params=None, targets=None, tick=9):
    return ShockConfig(type=type, day=2, tick=1, targets=targets or {}, params=params or {})


def rng():
    return np.random.default_rng(5)


def observed(w):
    return {a for a, ag in w.agents.items() if ag.obs}


def test_job_loss():
    w = make_world()
    employed = {a for wp in w.structure.workplaces for a in wp.member_ids}
    ev = apply_shock(w, shock("job_loss", targets={"fraction": 0.5}), 9, rng())
    assert ev["type"] == "shock" and ev["day"] == 2 and ev["shock_type"] == "job_loss"
    assert len(ev["targets"]) == round(0.5 * len(employed))
    assert set(ev["targets"]) <= employed
    for a in ev["targets"]:
        assert not w.agents[a].employed
        assert all(a not in wp.member_ids for wp in w.structure.workplaces)
        assert "termination notice" in w.agents[a].obs[0][1]
        assert "workplace automation" in w.agents[a].obs[0][1]
        assert w.agents[a].obs[0][2] == 0.9
    assert observed(w) == set(ev["targets"])


def test_mugging():
    w = make_world()
    ev = apply_shock(w, shock("mugging", {"place": "market"}, {"agents": ["a1", "a2"]}),
                     3, rng())
    assert ev["targets"] == ["a1", "a2"]
    assert "phone" not in w.agents["a1"].possessions and "phone" in w.agents["a0"].possessions
    assert observed(w) == {"a1", "a2"}


def test_resource_scarcity():
    w = make_world()
    ev = apply_shock(w, shock("resource_scarcity",
                              {"resource": "well", "quantity": 1, "regen_per_day": 0}), 3, rng())
    assert w.resources.state("well")["quantity"] == 1
    assert ev["targets"] == ["a0", "a1", "a2", "a3"] and observed(w) == set(ev["targets"])
    assert w.agents["a0"].obs[0][2] == 0.7


def test_rumour_seeds_only_targets():
    w = make_world()
    ev = apply_shock(w, shock("rumour", {"claim": "the clinic is closing", "about": "a4"},
                              {"agents": ["a5", "a6"]}), 3, rng())
    assert w.rumours == [{"id": "rum00", "claim": "the clinic is closing", "about": "a4"}]
    assert ev["details"]["id"] == "rum00"
    assert observed(w) == {"a5", "a6"}
    assert "Namea4" in w.agents["a5"].obs[0][1]


def test_exclusion():
    w = make_world()
    ev = apply_shock(w, shock("exclusion", {"agent": "a0", "scope": {"kind": "group", "id": "g00"}}),
                     3, rng())
    assert w.structure.members("group", "g00") == ["a1", "a2", "a3"]
    assert observed(w) == {"a0", "a1", "a2", "a3"}
    assert "excluded" in w.agents["a0"].obs[0][1]
    assert set(ev["controls"]) == set(IDS) - {"a0", "a1", "a2", "a3"}


def test_leader_change_adds_nonmember():
    w = make_world()
    scope = {"kind": "group", "id": "g00"}
    apply_shock(w, shock("leader_change", {"agent": "a9", "scope": scope}), 3, rng())
    assert w.structure.members("group", "g00") == ["a0", "a1", "a2", "a3", "a9"]
    assert w.structure.groups[0].leader_id == "a9"
    assert observed(w) == {"a0", "a1", "a2", "a3", "a9"}


def test_betrayal():
    w = make_world()
    ev = apply_shock(w, shock("betrayal", {"agent": "a0", "resource": "well", "amount": 99}),
                     3, rng())
    assert ev["details"]["taken"] == 10 and w.resources.state("well")["quantity"] == 0
    assert w.resources.ledger[-1]["secret"] is True
    assert observed(w) == {"a1", "a2", "a3"}
    assert w.agents["a1"].obs[0][2] == 0.85


def test_custom_with_effects():
    w = make_world()
    ev = apply_shock(w, shock("custom", {"text": "A storm hits.", "effects": [
        {"op": "set_param", "resource": "fish", "quantity": 3},
        {"op": "remove_member", "scope": {"kind": "group", "id": "g00"}, "agent": "a1"},
        {"op": "set_leader", "scope": {"kind": "group", "id": "g00"}, "agent": "a2"}]},
        {"agents": ["a7"]}), 3, rng())
    assert w.resources.state("fish")["quantity"] == 3
    assert w.structure.members("group", "g00") == ["a0", "a2", "a3"]
    assert w.structure.groups[0].leader_id == "a2"
    assert observed(w) == {"a7"} and ev["targets"] == ["a7"]


def test_custom_set_leader_outsider_becomes_member():
    w = make_world()
    scope = {"kind": "group", "id": "g00"}
    apply_shock(w, shock("custom", {"text": "t", "effects": [
        {"op": "set_leader", "scope": scope, "agent": "a9"}]}), 3, rng())
    g = w.structure.groups[0]
    assert g.leader_id == "a9" and "a9" in g.member_ids


def test_select_targets_fraction_deterministic():
    w = make_world()
    a = select_targets(w, {"fraction": 0.4}, np.random.default_rng(3))
    b = select_targets(w, {"fraction": 0.4}, np.random.default_rng(3))
    assert a == b == sorted(a) and len(a) == 4


def test_select_targets_scope_exclude_and_empty():
    w = make_world()
    assert select_targets(w, {}, rng()) == IDS
    t = select_targets(w, {"scope": {"kind": "group", "id": "g00"}, "exclude": ["a0"]}, rng())
    assert t == ["a1", "a2", "a3"]
    t = select_targets(w, {"scope": {"kind": "group", "id": "g00"}, "fraction": 0.5}, rng())
    assert len(t) == 2 and set(t) <= {"a0", "a1", "a2", "a3"}


def test_controls_are_complement():
    w = make_world()
    ev = apply_shock(w, shock("mugging", targets={"fraction": 0.3}), 3, rng())
    assert sorted(ev["targets"] + ev["controls"]) == IDS
    assert not set(ev["targets"]) & set(ev["controls"])


def test_apply_does_not_consume_rng_beyond_selection():
    w = make_world()
    r = np.random.default_rng(5)
    apply_shock(w, shock("rumour", {"claim": "x"}, {"agents": ["a1"]}), 3, r)
    assert r.random() == np.random.default_rng(5).random()


@pytest.mark.parametrize("type,params,field", [
    ("rumour", {}, "claim"),
    ("exclusion", {"agent": "zz", "scope": {"kind": "group", "id": "g00"}}, "agent"),
    ("exclusion", {"agent": "a0", "scope": {"kind": "group", "id": "nope"}}, "scope"),
    ("betrayal", {"agent": "a0", "resource": "gold", "amount": 1}, "resource"),
    ("betrayal", {"agent": "a0", "resource": "well"}, "amount"),
    ("custom", {}, "text"),
    ("leader_change", {"agent": "a0", "scope": {"kind": "household", "id": "h00"}}, "scope"),
])
def test_bad_params_raise_config_error(type, params, field):
    w = make_world()
    with pytest.raises(ConfigError) as ei:
        apply_shock(w, shock(type, params), 3, rng())
    assert type in str(ei.value) and field in str(ei.value)


@pytest.mark.parametrize("type,params,targets,field", [
    ("mugging", {}, {"agents": ["a1", "zz"]}, "targets.agents"),
    ("mugging", {}, {"fraction": 1.5}, "targets.fraction"),
    ("mugging", {}, {"fractoin": 0.5}, "targets"),
    ("mugging", {"itme": "wallet"}, {}, "params"),
    ("resource_scarcity", {"resource": "fish", "quantity": "lots"}, {}, "params.quantity"),
    ("betrayal", {"agent": "a0", "resource": "well", "amount": -2}, {}, "params.amount"),
    ("custom", {"text": "x", "effects": ["set_param"]}, {}, "effects[0]"),
    ("custom", {"text": "x", "effects": [{"op": "set_param", "resource": "fish",
                                          "quantity": "nan"}]}, {}, "effects[0].quantity"),
    ("custom", {"text": "x", "effects": [{"op": "set_param", "resource": "fish",
                                          "quantitty": 3}]}, {}, "effects[0]"),
    ("custom", {"text": "x", "effects": {"op": "set_param"}}, {}, "effects"),
])
def test_bad_targets_and_values_raise_config_error(type, params, targets, field):
    w = make_world()
    with pytest.raises(ConfigError) as ei:
        apply_shock(w, shock(type, params, targets), 3, rng())
    assert field in str(ei.value)


def test_custom_effects_validated_before_any_applies():
    w = make_world()
    effects = [{"op": "set_param", "resource": "fish", "quantity": 1},
               {"op": "remove_member", "scope": {"kind": "group", "id": "g00"}, "agent": "zz"}]
    with pytest.raises(ConfigError):
        apply_shock(w, shock("custom", {"text": "x", "effects": effects}), 3, rng())
    assert w.resources.state("fish")["quantity"] == 20


def test_unknown_shock_type_rejected_in_config(smoke_dict):
    smoke_dict["shocks"][0]["type"] = "meteor"
    with pytest.raises(ConfigError, match=r"shocks\[0\]\.type"):
        ExperimentConfig.model_validate(smoke_dict)
