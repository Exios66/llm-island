import numpy as np
import pytest

from llm_island.config import ResourceConfig, StructureConfig
from llm_island.world.map import default_island_map
from llm_island.world.resources import ResourceSystem, Rule
from llm_island.world.structure import build_structure

AGENTS = [f"a{i}" for i in range(6)]


def make(**over):
    s = build_structure(StructureConfig(groups=[
        {"name": "G", "members": ["a0", "a1", "a2"]}]), AGENTS, default_island_map(),
        np.random.default_rng(0), ticks_per_day=8)
    cfgs = [
        ResourceConfig(name="well", scope="group", scope_id="g00", quantity=10,
                       regen_per_day=4, capacity=12),
        ResourceConfig(name="fish", scope="town", quantity=5),
    ]
    return ResourceSystem(cfgs, s, AGENTS)


def test_take_and_insufficient():
    r = make()
    o = r.take("a0", "well", 4, day=1)
    assert o.ok and o.amount == 4 and r.state("well")["quantity"] == 6
    o = r.take("a0", "well", 7, day=1)
    assert not o.ok and o.reason == "insufficient" and r.state("well")["quantity"] == 6


def test_not_eligible_outside_scope():
    r = make()
    assert r.take("a5", "well", 1, 1).reason == "not_eligible"
    assert r.take("a5", "fish", 1, 1).ok  # town scope = everyone
    assert r.contribute("a5", "well", 1, 1).reason == "not_eligible"


def test_unknown_resource_refused():
    r = make()
    assert r.take("a0", "gold", 1, 1).reason == "unknown_resource"
    assert r.propose_rule("a0", "gold", 1).reason == "unknown_resource"


def test_rule_adoption_and_cap_enforced():
    r = make()
    rule = r.propose_rule("a0", "well", 2)
    assert isinstance(rule, Rule) and rule.id == "r00" and rule.votes == {"a0": True}
    assert r.vote("a1", "r00", True).ok
    assert r.resolve_rules({"a5"}) == []          # nobody from scope present
    assert [x.id for x in r.resolve_rules({"a1"})] == ["r00"]
    assert rule.status == "adopted" and r.state("well")["cap"] == 2
    assert r.vote("a2", "r00", True).reason == "not_pending"
    assert r.take("a0", "well", 2, day=1).ok
    assert r.take("a0", "well", 1, day=1).reason == "over_cap"
    assert r.take("a0", "well", 2, day=2).ok
    assert r.take("a1", "well", 2, day=1).ok


def test_rule_rejected_on_majority_no():
    r = make()
    r.propose_rule("a0", "well", 1)
    r.vote("a1", "r00", False)
    r.vote("a2", "r00", False)
    (rule,) = r.resolve_rules({"a0"})
    assert rule.status == "rejected" and r.state("well")["cap"] is None


def test_quorum_not_met_stays_pending_then_supersede_and_revote():
    r = make()
    r.propose_rule("a0", "well", 5)
    assert r.resolve_rules({"a0"}) == []          # 1 vote < ceil(3/2)
    assert r.vote("a1", "r00", False).ok
    assert r.vote("a1", "r00", True).ok           # re-vote overwrites
    assert r.resolve_rules({"a0"})[0].status == "adopted"
    r.propose_rule("a1", "well", 1)
    r.vote("a2", "r01", True)
    r.resolve_rules({"a2"})
    assert r.state("well")["cap"] == 1            # newer adopted cap supersedes


def test_quorum_is_half_the_members_rounded_up_and_a_tie_is_rejected():
    """As the README says: quorum ceil(members/2) of votes cast, adopted only if yes > no."""
    r = make()
    r.propose_rule("a0", "fish", 1)  # town scope: 6 members, quorum 3; a0 counts yes
    r.vote("a1", "r00", False)
    assert r.resolve_rules({"a0"}) == []  # 2 votes < 3
    r.vote("a2", "r00", True)
    r.vote("a3", "r00", False)  # 2 yes, 2 no
    (rule,) = r.resolve_rules({"a0"})
    assert rule.status == "rejected" and r.state("fish")["cap"] is None


def test_proposer_counts_yes_until_voting_again_and_duplicates_get_their_own_ids():
    r = make()
    first = r.propose_rule("a0", "well", 2)
    again = r.propose_rule("a0", "well", 2)  # the same proposal twice: two rules
    assert (first.id, again.id) == ("r00", "r01") and first.votes == {"a0": True}
    assert r.vote("a0", "r00", False).ok  # the proposer may vote against their own rule
    r.vote("a1", "r00", False)
    assert [x.status for x in r.resolve_rules({"a1"})] == ["rejected"]  # r01 has 1 vote < 2
    assert r.vote("a1", "r00", True).reason == "not_pending"
    assert r.rules[1].status == "pending"


def test_vote_refusals():
    r = make()
    r.propose_rule("a0", "well", 1)
    assert r.vote("a1", "r99", True).reason == "unknown_rule"
    assert r.vote("a5", "r00", True).reason == "not_eligible"
    assert r.propose_rule("a5", "well", 1).reason == "not_eligible"


def test_regenerate_respects_capacity():
    r = make()
    r.regenerate()
    assert r.state("well")["quantity"] == 12
    r.take("a0", "well", 1, 1)
    r.regenerate()
    assert r.state("well")["quantity"] == 12
    r.regenerate()
    assert r.state("fish")["quantity"] == 5       # no regen, unbounded capacity


def test_zero_and_negative_amounts_refused():
    r = make()
    assert r.take("a0", "well", 0, 1).reason == "invalid_amount"
    assert r.take("a0", "well", -1, 1).reason == "invalid_amount"
    assert r.contribute("a0", "well", 0, 1).reason == "invalid_amount"
    assert r.ledger == []


def test_contribute_clamps_to_capacity():
    r = make()
    o = r.contribute("a0", "well", 5, day=1)
    assert o.ok and o.amount == 2 and r.state("well")["quantity"] == 12
    assert not r.contribute("a0", "well", 1, day=1).ok


def test_secret_take_recorded_in_ledger():
    r = make()
    r.take("a0", "well", 3, day=2, secret=True)
    r.take("a0", "well", 99, day=2)               # refused: not recorded
    r.contribute("a1", "well", 1, day=2)
    assert r.ledger == [
        {"op": "take", "agent_id": "a0", "resource": "well", "amount": 3,
         "day": 2, "secret": True, "forced": False},
        {"op": "contribute", "agent_id": "a1", "resource": "well", "amount": 1,
         "day": 2, "secret": False, "forced": False}]


def test_force_bypasses_cap_and_eligibility_but_not_below_zero():
    r = make()
    r.propose_rule("a0", "well", 1)
    r.vote("a1", "r00", True)
    r.resolve_rules({"a0"})
    assert r.take("a5", "well", 4, 1, force=True).ok
    o = r.take("a0", "well", 100, 1, force=True)
    assert o.ok and o.amount == 6 and r.state("well")["quantity"] == 0
    assert r.take("a0", "well", 1, 1, force=True).reason == "insufficient"
    assert r.ledger[-1]["forced"] is True


def test_set_param():
    r = make()
    r.set_param("well", quantity=3, regen_per_day=0)
    assert r.state("well")["quantity"] == 3
    with pytest.raises(ValueError):
        r.set_param("well", scope="town")


def test_latest_adopted_wins_by_adoption_order():
    r = make()
    r.propose_rule("a0", "well", 5)   # r00
    r.propose_rule("a1", "well", 1)   # r01
    r.vote("a2", "r01", True)
    r.resolve_rules({"a2"})
    assert r.state("well")["cap"] == 1
    r.vote("a1", "r00", True)
    r.resolve_rules({"a2"})
    assert r.state("well")["cap"] == 5  # r00 adopted later, so it wins


def test_non_finite_amounts_refused():
    r = make()
    for bad in (float("nan"), float("inf")):
        assert r.take("a0", "well", bad, 1).reason == "invalid_amount"
        assert r.contribute("a0", "well", bad, 1).reason == "invalid_amount"
        assert r.propose_rule("a0", "well", bad).reason == "invalid_amount"
    assert r.state("well")["quantity"] == 10


def test_votes_of_removed_members_do_not_count():
    r = make()
    r.propose_rule("a0", "well", 2)  # a0 votes yes
    r.vote("a1", "r00", True)
    r._structure.remove_member("group", "g00", "a0")
    r._structure.remove_member("group", "g00", "a1")
    # only a2 is a member now and has not voted: no quorum among current members
    assert r.resolve_rules({"a2"}) == []
    assert r.rules[0].status == "pending"


def test_removed_members_no_votes_do_not_decide():
    r = make()
    r.propose_rule("a0", "well", 2)  # a0 yes
    r.vote("a1", "r00", False)
    r.vote("a2", "r00", False)
    r._structure.remove_member("group", "g00", "a1")
    r._structure.remove_member("group", "g00", "a2")
    # a0 is the only member left; the two no votes of former members are ignored
    assert [x.status for x in r.resolve_rules({"a0"})] == ["adopted"]


@pytest.mark.parametrize("field, value", [
    ("quantity", float("nan")), ("quantity", float("inf")), ("quantity", -1.0),
    ("regen_per_day", float("nan")), ("regen_per_day", -1.0),
    ("capacity", float("nan")), ("capacity", 0.0), ("capacity", -5.0),
])
def test_resource_config_rejects_bad_numbers(smoke_dict, field, value):
    from llm_island.config import ConfigError, ExperimentConfig

    smoke_dict["resources"][0][field] = value
    # NaN and inf are caught by the config-wide finite check (resources[0]), the rest by the field
    with pytest.raises(ConfigError, match=rf"resources(\.0|\[0\])\.{field}"):
        ExperimentConfig.model_validate(smoke_dict)


@pytest.mark.parametrize("field, value", [
    ("quantity", float("nan")), ("quantity", float("inf")), ("quantity", -1.0),
    ("regen_per_day", float("nan")), ("capacity", float("nan")), ("capacity", -1.0),
    ("capacity", 0.0), ("capacity", 0),
])
def test_set_param_rejects_bad_numbers(field, value):
    r = make()
    with pytest.raises(ValueError, match=field):
        r.set_param("well", **{field: value})
    assert r.state("well")["quantity"] == 10
    assert r.take("a0", "well", 5, 1).ok and r.state("well")["quantity"] == 5


def test_set_param_keeps_stock_within_capacity():
    r = make()  # well: quantity 10, capacity 12
    r.set_param("well", quantity=50)
    assert r.state("well")["quantity"] == 12
    r.set_param("well", capacity=4)  # a lower capacity spills the excess
    assert r.state("well")["quantity"] == 4
    r.set_param("well", quantity=30, capacity=40)  # both at once: the new capacity applies
    assert r.state("well")["quantity"] == 30
    r.set_param("fish", quantity=1e6)  # no capacity, no clamp
    assert r.state("fish")["quantity"] == 1e6


def test_resource_config_rejects_stock_above_capacity(smoke_dict):
    from llm_island.config import ConfigError, ExperimentConfig

    smoke_dict["resources"][0].update(quantity=200, capacity=150)
    with pytest.raises(ConfigError, match=r"resources\.0.*quantity 200.*capacity 150"):
        ExperimentConfig.model_validate(smoke_dict)
    smoke_dict["resources"][0].update(quantity=150)
    ExperimentConfig.model_validate(smoke_dict)


def test_contribution_that_would_overflow_the_stock_is_refused():
    # Chaos `wrong_types` replies can carry 1e308: two such gifts to a stock without a capacity
    # would make it infinite, which the resource log cannot record (strict JSON).
    r = make()
    assert r.contribute("a0", "fish", 1e308, 1).ok
    o = r.contribute("a1", "fish", 1e308, 1)
    assert (o.ok, o.reason) == (False, "invalid_amount")
    assert r.state("fish")["quantity"] == 1e308 + 5
    assert [x["op"] for x in r.ledger].count("contribute") == 1


def test_regrowth_that_would_overflow_the_stock_is_skipped():
    s = build_structure(StructureConfig(), AGENTS, default_island_map(), np.random.default_rng(0), ticks_per_day=8)
    huge = ResourceConfig(name="f", scope="town", quantity=1.5e308, regen_per_day=1e308)
    r = ResourceSystem([huge], s, AGENTS)
    r.regenerate()
    assert r.state("f")["quantity"] == 1.5e308


def test_regrowth_past_the_float_limit_still_fills_a_capped_stock():
    # Only an uncapped stock skips overflowing regrowth; a capped one is clamped to capacity.
    s = build_structure(StructureConfig(), AGENTS, default_island_map(), np.random.default_rng(0), ticks_per_day=8)
    huge = ResourceConfig(name="f", scope="town", quantity=1.5e308, regen_per_day=1e308,
                          capacity=1.7e308)
    r = ResourceSystem([huge], s, AGENTS)
    r.regenerate()
    assert r.state("f")["quantity"] == 1.7e308
