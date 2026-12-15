from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from llm_island.config import (
    ConfigError,
    ExperimentConfig,
    ResourceConfig,
    ShockConfig,
    StructureConfig,
)
from llm_island.sim.shocks import TEXT_PARAMS, apply_shock, select_targets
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
        IDS, town, np.random.default_rng(0), ticks_per_day=8)
    res = ResourceSystem(
        [ResourceConfig(name="well", scope="group", scope_id="g00", quantity=10, regen_per_day=2),
         ResourceConfig(name="fish", scope="town", quantity=20)], s, IDS)
    return World(Clock(), town, s, res, RelationshipGraph(IDS),
                 {a: FakeAgent(a) for a in IDS}, [], np.random.default_rng(1))


def shock(type, params=None, targets=None, tick=1):
    return ShockConfig(type=type, day=2, tick=tick, targets=targets or {}, params=params or {})


def rng():
    return np.random.default_rng(5)


def observed(w):
    return {a for a, ag in w.agents.items() if ag.obs}


def test_shock_helper_schedules_the_given_tick():
    assert shock("mugging").tick == 1
    sc = shock("mugging", {"item": "phone"}, tick=5)
    assert (sc.day, sc.tick) == (2, 5)
    w = make_world()
    ev = apply_shock(w, sc, w.clock.ticks_per_day + sc.tick, rng())
    assert (ev["day"], ev["tick"]) == (2, w.clock.ticks_per_day + 5)


def test_scarcity_above_capacity_fills_to_capacity_only():
    w = make_world()
    w.resources.set_param("fish", capacity=25)
    ev = apply_shock(w, shock("resource_scarcity", {"resource": "fish", "quantity": 1000}), 3, rng())
    assert w.resources.state("fish")["quantity"] == 25
    assert ev["details"]["quantity"] == 25  # what was applied
    assert ev["details"]["requested_quantity"] == 1000  # what the config asked for
    assert any("only 25 remain" in o[1] for ag in w.agents.values() for o in ag.obs)


def test_scarcity_within_capacity_logs_no_requested_quantity():
    w = make_world()
    ev = apply_shock(w, shock("resource_scarcity", {"resource": "fish", "quantity": 3}), 3, rng())
    assert ev["details"] == {"resource": "fish", "quantity": 3.0}


def test_custom_set_param_zero_capacity_is_config_error():
    w = make_world()
    with pytest.raises(ConfigError, match=r"effects\[0\]\.capacity"):
        apply_shock(w, shock("custom", {"text": "x", "effects": [
            {"op": "set_param", "resource": "fish", "capacity": 0}]}), 3, rng())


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
    assert ev["controls"] == []  # every remaining member was told; outsiders are not controls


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


def test_betrayal_takes_at_most_the_stock():
    w = make_world()  # the well holds 10
    ev = apply_shock(w, shock("betrayal", {"agent": "a0", "resource": "well", "amount": 40}),
                     3, rng())
    assert ev["details"]["ok"] is True and ev["details"]["taken"] == 10
    assert ev["details"]["requested"] == 40 and ev["targets"]


def test_betrayal_on_an_empty_fund_fails_visibly():
    w = make_world()
    w.resources.take("a1", "well", 10, 1)
    ev = apply_shock(w, shock("betrayal", {"agent": "a0", "resource": "well", "amount": 40}),
                     3, rng())
    assert ev["details"]["ok"] is False and ev["details"]["taken"] == 0
    assert ev["targets"] == [] and not observed(w)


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


def _employers(w, aid):
    return [x.id for x in w.structure.workplaces if aid in x.member_ids]


def test_leader_change_transfers_an_agent_from_another_workplace():
    w = make_world()  # w00 = a4 a5 a7 a9 (leader a4), w01 = a0 a2 a8 (leader a0)
    ev = apply_shock(w, shock("leader_change", {"agent": "a0", "scope": {"kind": "workplace", "id": "w00"}}),
                     3, rng())  # fmt: skip
    assert _employers(w, "a0") == ["w00"]  # in exactly one workplace
    assert w.structure.workplaces[0].leader_id == "a0"
    assert w.structure.workplaces[1].leader_id == "a2"  # w01's leadership fell back
    assert ev["details"]["left"] == [{"id": "w01", "leader": "a2"}]
    assert observed(w) == {"a0", "a2", "a4", "a5", "a7", "a9"}
    w01 = w.structure.workplaces[1].name
    assert w.agents["a2"].obs == [(3, f"You are now the leader of {w01}.", 0.8)]


def test_moving_a_non_leader_or_the_last_member_records_the_old_workplace_leader():
    w = make_world()  # w01 = a0 a2 a8 (leader a0)
    ev = apply_shock(w, shock("leader_change", {"agent": "a8", "scope": {"kind": "workplace", "id": "w00"}}),
                     3, rng())  # fmt: skip
    assert ev["details"]["left"] == [{"id": "w01", "leader": "a0"}]  # unchanged: nobody is told
    assert not w.agents["a0"].obs
    for who in ("a0", "a2"):
        w.structure.remove_member("workplace", "w01", who)
    w.structure.add_member("workplace", "w01", "a1")  # w01 = a1 (leader None after removals)
    w.structure.workplaces[1].leader_id = "a1"
    ev = apply_shock(w, shock("leader_change", {"agent": "a1", "scope": {"kind": "workplace", "id": "w00"}}),
                     4, rng())  # fmt: skip
    assert ev["details"]["left"] == [{"id": "w01", "leader": None}]  # nobody left to lead it


def test_custom_set_leader_tells_the_old_workplace_its_new_leader():
    w = make_world()  # w01 = a0 a2 a8 (leader a0)
    apply_shock(w, shock("custom", {"text": "t", "effects": [
        {"op": "set_leader", "scope": {"kind": "workplace", "id": "w00"}, "agent": "a0"}]},
        {"agents": ["a7"]}), 5, rng())
    assert w.agents["a2"].obs == [(5, f"You are now the leader of {w.structure.workplaces[1].name}.", 0.8)]


def test_leader_change_installs_a_colleague_or_an_unemployed_agent_at_a_workplace():
    w = make_world()
    scope = {"kind": "workplace", "id": "w00"}
    ev = apply_shock(w, shock("leader_change", {"agent": "a9", "scope": scope}), 3, rng())
    assert w.structure.workplaces[0].leader_id == "a9" and ev["details"]["left"] == []
    apply_shock(w, shock("leader_change", {"agent": "a1", "scope": scope}), 4, rng())  # works nowhere
    assert w.structure.workplaces[0].leader_id == "a1" and _employers(w, "a1") == ["w00"]


def test_laid_off_agent_made_workplace_leader_is_employed_again():
    w = make_world()
    apply_shock(w, shock("job_loss", targets={"agents": ["a8"]}), 2, rng())
    assert not w.agents["a8"].employed and _employers(w, "a8") == []
    apply_shock(w, shock("leader_change", {"agent": "a8", "scope": {"kind": "workplace", "id": "w00"}}),
                3, rng())  # fmt: skip
    assert w.agents["a8"].employed and _employers(w, "a8") == ["w00"]
    w.agents["a1"].employed = False  # a group leader is not hired by it
    apply_shock(w, shock("leader_change", {"agent": "a1", "scope": {"kind": "group", "id": "g00"}}),
                4, rng())  # fmt: skip
    assert not w.agents["a1"].employed


def test_custom_set_leader_transfers_an_agent_from_another_workplace():
    w = make_world()
    apply_shock(w, shock("custom", {"text": "t", "effects": [
        {"op": "set_leader", "scope": {"kind": "workplace", "id": "w00"}, "agent": "a8"},
        {"op": "set_leader", "scope": {"kind": "workplace", "id": "w01"}, "agent": "a5"}]}), 3, rng())
    assert _employers(w, "a8") == ["w00"] and _employers(w, "a5") == ["w01"]
    assert w.structure.workplaces[0].leader_id == "a8" and w.structure.workplaces[1].leader_id == "a5"
    assert all(len(_employers(w, a)) <= 1 for a in IDS)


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


# --- review fixes: controls, validation, exclusion ---------------------------------------


def test_job_loss_controls_are_employed_untargeted():
    w = make_world()
    on_payroll = sorted(a for wp in w.structure.workplaces for a in wp.member_ids)
    w.agents[on_payroll[0]].employed = False  # e.g. laid off by an earlier shock
    employed = set(on_payroll[1:])
    assert len(employed) < len(IDS) - 1  # some agents never had a job
    ev = apply_shock(w, shock("job_loss", targets={"fraction": 0.5}), 9, rng())
    assert set(ev["controls"]) == employed - set(ev["targets"])
    assert not set(ev["controls"]) & set(ev["targets"])


def test_job_loss_notice_says_no_longer_works_there():
    w = make_world()
    ev = apply_shock(w, shock("job_loss", targets={"fraction": 1.0}), 9, rng())
    text = w.agents[ev["targets"][0]].obs[0][1]
    assert "no longer work" in text and "revoked" not in text


@pytest.mark.parametrize("type, params, targets, controls", [
    ("resource_scarcity", {"resource": "well", "quantity": 1}, {"agents": ["a1"]}, ["a0", "a2", "a3"]),
    ("exclusion", {"agent": "a0", "scope": {"kind": "group", "id": "g00"}}, {"agents": ["a1"]},
     ["a2", "a3"]),
    ("leader_change", {"agent": "a9", "scope": {"kind": "group", "id": "g00"}}, {"agents": ["a1"]},
     ["a0", "a2", "a3"]),
    ("betrayal", {"agent": "a0", "resource": "well", "amount": 1}, {"agents": ["a1"]}, ["a2", "a3"]),
    ("rumour", {"claim": "x", "about": "a4"}, {"agents": ["a5"]},
     ["a0", "a1", "a2", "a3", "a6", "a7", "a8", "a9"]),
    ("mugging", {}, {"agents": ["a5"]}, ["a0", "a1", "a2", "a3", "a4", "a6", "a7", "a8", "a9"]),
])
def test_controls_are_the_shock_pool_minus_targets_and_focal_agent(type, params, targets, controls):
    w = make_world()
    ev = apply_shock(w, shock(type, params, targets), 3, rng())
    assert ev["controls"] == controls


def test_paper_job_loss_controls_are_employed():
    from llm_island.config import load_config
    from llm_island.sim.runner import _dry_world, agent_ids

    c = load_config(Path(__file__).parent.parent / "configs" / "paper_job_loss.yaml")
    w = _dry_world(c, agent_ids(c))
    employed = {a for a, ag in w.agents.items() if ag.employed}
    ev = apply_shock(w, c.shocks[0], 40, np.random.default_rng(1))
    assert ev["controls"] and set(ev["controls"]) <= employed
    assert set(ev["controls"]) == employed - set(ev["targets"])


def test_huge_integer_param_is_config_error(smoke_dict):
    from llm_island.sim.runner import validate_run_config

    smoke_dict["shocks"] = [{"type": "resource_scarcity", "day": 1,
                             "params": {"resource": "food", "quantity": 10**400}}]
    with pytest.raises(ConfigError, match=r"params\.quantity"):
        validate_run_config(ExperimentConfig.model_validate(smoke_dict))


@pytest.mark.parametrize("type, params, targets, field", [
    ("mugging", {}, {"agents": [["a0"]]}, "targets.agents"),
    ("mugging", {}, {"exclude": [{"a": 1}]}, "targets.exclude"),
    ("mugging", {}, {"agents": None}, "targets.agents"),  # was a TypeError in select_targets
    ("job_loss", {}, {"agents": None}, "targets.agents"),
    ("rumour", {"claim": "x", "about": ["a0"]}, {}, "params.about"),
    ("exclusion", {"agent": {"id": "a0"}, "scope": {"kind": "group", "id": "g00"}}, {}, "params.agent"),
    ("custom", {"text": "x", "effects": [{"op": "set_leader", "scope": {"kind": "group", "id": "g00"},
                                          "agent": ["a0"]}]}, {}, "effects[0].agent"),
])
def test_non_string_agent_ids_are_config_errors(type, params, targets, field):
    w = make_world()
    with pytest.raises(ConfigError) as ei:
        apply_shock(w, shock(type, params, targets), 3, rng())
    assert field in str(ei.value)


def test_household_exclusion_is_config_error():
    w = make_world()
    hid = w.structure.households[0].id
    who = w.structure.households[0].member_ids[0]
    with pytest.raises(ConfigError, match="household"):
        apply_shock(w, shock("exclusion", {"agent": who, "scope": {"kind": "household", "id": hid}}),
                    3, rng())  # fmt: skip
    with pytest.raises(ConfigError, match=r"effects\[0\].scope"):
        apply_shock(w, shock("custom", {"text": "x", "effects": [
            {"op": "remove_member", "scope": {"kind": "household", "id": hid}, "agent": who}]}), 3, rng())


def test_household_exclusion_rejected_by_validation(smoke_dict):
    from llm_island.sim.runner import validate_run_config

    smoke_dict["shocks"] = [{"type": "exclusion", "day": 1,
                             "params": {"agent": "a00", "scope": {"kind": "household", "id": "h00"}}}]
    with pytest.raises(ConfigError, match=r"shocks\[0\].*household"):
        validate_run_config(ExperimentConfig.model_validate(smoke_dict))


def test_excluding_a_non_member_is_config_error():
    w = make_world()
    with pytest.raises(ConfigError, match=r"params\.agent.*not a member"):
        apply_shock(w, shock("exclusion", {"agent": "a7", "scope": {"kind": "group", "id": "g00"}}),
                    3, rng())  # fmt: skip
    assert w.structure.former_groups_of("a7") == []


def test_exclude_member_records_only_actual_removals():
    w = make_world()
    w.structure.exclude_member("group", "g00", "a7")
    assert w.structure.former_groups_of("a7") == []
    w.structure.exclude_member("group", "g00", "a1")
    assert w.structure.former_groups_of("a1") == [("group", "g00")]


def test_exclusion_of_a_member_who_already_left_is_announced_not_recorded():
    w = make_world()
    w.structure.remove_member("group", "g00", "a1")  # left earlier, e.g. through another shock
    ev = apply_shock(w, shock("exclusion", {"agent": "a1", "scope": {"kind": "group", "id": "g00"}}),
                     3, rng())  # fmt: skip
    assert "a1" in ev["targets"] and w.structure.former_groups_of("a1") == []


def test_was_member_tracks_initial_and_added_members():
    w = make_world()
    assert w.structure.was_member("group", "g00", "a0") and not w.structure.was_member("group", "g00", "a9")
    w.structure.add_member("group", "g00", "a9")
    w.structure.remove_member("group", "g00", "a9")
    assert w.structure.was_member("group", "g00", "a9")


def test_job_loss_skips_named_agents_without_a_job():
    # targets.agents replaces the eligibility pool; for a job loss only the employed can be laid
    # off, so a named agent with no employer is skipped (and listed), not a KeyError.
    w = make_world()
    on_payroll = sorted(a for wp in w.structure.workplaces for a in wp.member_ids)
    jobless = sorted(set(IDS) - set(on_payroll))
    assert jobless
    named = [jobless[0], on_payroll[0]]
    ev = apply_shock(w, shock("job_loss", targets={"agents": named}), 9, rng())
    assert ev["targets"] == [on_payroll[0]]
    assert ev["details"]["not_employed"] == [jobless[0]]
    assert not w.agents[jobless[0]].obs and jobless[0] not in ev["controls"]
    assert not w.agents[on_payroll[0]].employed
    again = apply_shock(w, shock("job_loss", targets={"agents": [on_payroll[0]]}), 10, rng())
    assert again["targets"] == [] and again["details"]["not_employed"] == [on_payroll[0]]


def test_job_loss_without_skipped_agents_has_no_not_employed_key():
    w = make_world()
    ev = apply_shock(w, shock("job_loss", targets={"fraction": 0.5}), 9, rng())
    assert "not_employed" not in ev["details"]


# The text-by-meaning params, written out here so a dropped entry fails: the chaos generator's
# non_text_param mutation reads TEXT_PARAMS itself and so cannot notice one going missing.
TEXT_BY_MEANING = {
    "job_loss": ("reason",),
    "mugging": ("item", "place"),
    "resource_scarcity": ("resource",),
    "rumour": ("claim", "id"),
    "exclusion": ("text",),
    "betrayal": ("resource",),
    "custom": ("text",),
}


def test_text_params_table_is_pinned():
    assert TEXT_PARAMS == TEXT_BY_MEANING


@pytest.mark.parametrize("type, params, key", [
    ("job_loss", {"reason": 5}, "reason"),
    ("mugging", {"item": ["phone"]}, "item"),
    ("mugging", {"place": 3}, "place"),
    ("rumour", {"claim": True}, "claim"),
    ("rumour", {"claim": "x", "id": 7}, "id"),
    ("exclusion", {"agent": "a0", "scope": {"kind": "group", "id": "g00"}, "text": 1}, "text"),
    ("custom", {"text": 2.5}, "text"),
    ("resource_scarcity", {"resource": ["well"], "quantity": 1}, "resource"),
    ("betrayal", {"agent": "a0", "resource": {"x": 1}, "amount": 1}, "resource"),
])
def test_text_params_must_be_text(type, params, key):
    # Text by meaning (a reason, an item, a name, an announcement): anything else is a config
    # mistake, caught by validation's dry run instead of crashing or garbling a run.
    assert key in TEXT_BY_MEANING[type]
    with pytest.raises(ConfigError, match=rf"shock {type!r}: params\.{key}: expected text"):
        apply_shock(make_world(), shock(type, params), 3, rng())


def test_custom_set_param_resource_must_be_text():
    effects = [{"op": "set_param", "resource": ["well"], "quantity": 1}]
    with pytest.raises(ConfigError, match=r"params\.effects\[0\]\.resource: expected text"):
        apply_shock(make_world(), shock("custom", {"text": "t", "effects": effects}), 3, rng())
