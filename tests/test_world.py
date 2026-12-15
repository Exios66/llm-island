import numpy as np
import pytest

from llm_island.config import ConfigError, StructureConfig
from llm_island.world.clock import Clock, weekday
from llm_island.world.map import default_island_map
from llm_island.world.structure import build_structure

AGENTS = [f"a{i}" for i in range(12)]


def build(cfg=None, agents=AGENTS, seed=1):
    town = default_island_map()
    s = build_structure(cfg or StructureConfig(), agents, town, np.random.default_rng(seed), ticks_per_day=8)
    return s, town


def test_clock_mapping():
    c = Clock(8, 7, 120)
    assert c.day(9) == 2 and c.tick_of_day(9) == 1
    assert c.time_str(9) == "Day 2, 09:00"
    assert c.tick_for(2, 1) == 9
    assert [weekday(d) for d in (1, 7, 8)] == [0, 6, 0]


def test_default_map():
    town = default_island_map()
    assert set(town.ids_of_kind("civic")) == {
        "town_square", "community_centre", "clinic", "place_of_worship", "park"}
    assert set(town.ids_of_kind("commercial")) == {"cafe", "market"}


def test_build_structure_assigns_everyone_a_household():
    s, town = build()
    seen = [m for h in s.households for m in h.member_ids]
    assert sorted(seen) == sorted(AGENTS)
    assert all(h.home_id in town for h in s.households)
    assert s.households[0].home_id == "home_h00"


def test_households_respect_size_range():
    for n in range(1, 30):
        agents = [f"a{i}" for i in range(n)]
        s, _ = build(StructureConfig(households={"size_range": [2, 4]}), agents)
        sizes = [len(h.member_ids) for h in s.households]
        assert sum(sizes) == n
        assert all(x <= 4 for x in sizes)
        assert all(x >= 2 for x in sizes) or n < 2


def test_structure_deterministic_with_seed():
    a, _ = build(seed=5)
    b, _ = build(seed=5)
    assert a.households == b.households and a.workplaces == b.workplaces
    assert a.groups == b.groups


def test_defaults_generated():
    s, town = build()
    assert [w.name for w in s.workplaces] == [
        "Harbour Logistics", "Island Clinic", "Island Market Co-op"]
    assert [g.id for g in s.groups] == ["g00", "g01"]
    assert s.groups[0].venue_id == "park" and s.groups[0].meeting_days == [5]
    assert "work_w00" in town
    workers = [m for w in s.workplaces for m in w.member_ids]
    assert len(workers) == len(set(workers)) == 10  # 0.3+0.25+0.25 of 12 -> 4+3+3


@pytest.mark.parametrize("tpd, default", [(8, 6), (5, 3), (3, 1), (2, 0), (1, 0)])
def test_an_omitted_meeting_tick_is_the_last_tick_before_home(tpd, default):
    # ticks_per_day - 2, the last tick before the schedule sends agents home; a day of 1 or 2 ticks
    # has none (config_warnings says so), and the group keeps tick 0. A given tick, 0 included, is kept.
    cfg = StructureConfig(groups=[{"name": "Left out", "meeting_days": [0]},
                                  {"name": "Given", "meeting_days": [0], "meeting_tick": 0}])
    s = build_structure(cfg, AGENTS, default_island_map(), np.random.default_rng(1), ticks_per_day=tpd)
    assert [g.meeting_tick for g in s.groups] == [default, 0]
    assert cfg.groups[0].meeting_tick is None  # resolved in the run's structure, not in the config
    defaults = build_structure(StructureConfig(), AGENTS, default_island_map(), np.random.default_rng(1),
                               ticks_per_day=tpd)
    assert [g.meeting_tick for g in defaults.groups] == [3, 6]  # the built-in groups' own ticks


def test_build_structure_needs_the_runs_ticks_per_day():
    # No default: a caller that left it out would resolve a left-out meeting_tick for the wrong day.
    with pytest.raises(TypeError, match="ticks_per_day"):
        build_structure(StructureConfig(), AGENTS, default_island_map(), np.random.default_rng(1))


def test_groups_of_lists_all_memberships():
    s, _ = build()
    for a in AGENTS:
        kinds = [k for k, _ in s.groups_of(a)]
        assert kinds.count("household") == 1
        assert kinds.count("workplace") <= 1


def test_explicit_group_members_honoured():
    cfg = StructureConfig(groups=[{"name": "Pair", "members": ["a1", "a0"], "venue": "cafe"}])
    s, _ = build(cfg)
    g = s.groups[0]
    assert g.member_ids == ["a0", "a1"] and g.leader_id == "a0"
    assert ("group", "g00") in s.groups_of("a0")
    assert s.members("group", "g00") == ["a0", "a1"]


def test_size_beats_fraction_and_leader_and_empty_group():
    cfg = StructureConfig(
        workplaces=[{"name": "W", "size": 3, "fraction": 1.0, "leader": "a5"}],
        groups=[{"name": "Empty", "size": 0}])
    s, _ = build(cfg)
    w = s.workplaces[0]
    assert len(w.member_ids) in (3, 4)  # size 3, plus the configured leader if not drawn
    assert w.leader_id == "a5" and "a5" in w.member_ids
    assert s.groups[0].leader_id is None


def test_remove_member_and_set_leader():
    s, _ = build(StructureConfig(groups=[{"name": "P", "members": ["a0", "a1"]}]))
    s.set_leader("group", "g00", "a1")
    assert s.groups[0].leader_id == "a1"
    s.remove_member("group", "g00", "a1")
    assert s.members("group", "g00") == ["a0"]
    assert s.groups[0].leader_id == "a0"
    assert ("group", "g00") in s.groups_of("a0")
    s.remove_member("group", "g00", "a0")
    assert s.groups[0].leader_id is None


def test_set_leader_transfers_an_agent_between_workplaces():
    s, _ = build(StructureConfig(workplaces=[{"name": "A", "size": 3}, {"name": "B", "size": 3}]))
    a, b = s.workplaces
    mover = b.leader_id  # leads B, so B's leadership falls back as in remove_member
    assert s.set_leader("workplace", "w00", mover) == ["w01"]
    assert [w.id for w in s.workplaces if mover in w.member_ids] == ["w00"]
    assert a.leader_id == mover and b.leader_id == b.member_ids[0] and mover not in b.member_ids
    assert s.set_leader("workplace", "w00", mover) == []  # already there: nothing to leave
    free = min(set(AGENTS) - set(a.member_ids) - set(b.member_ids))
    assert s.set_leader("workplace", "w01", free) == []  # works nowhere: joins and leads
    assert b.leader_id == free and free in b.member_ids
    g = s.groups[0]
    s.set_leader("group", g.id, mover)  # groups overlap: no transfer
    assert mover in a.member_ids and g.leader_id == mover


def test_configured_leader_added_to_members_when_not_drawn():
    for seed in range(5):
        s, _ = build(StructureConfig(groups=[{"name": "G", "size": 2, "leader": "a11"}]), seed=seed)
        g = s.groups[0]
        assert g.leader_id == "a11" and "a11" in g.member_ids
        assert g.member_ids == sorted(g.member_ids)


def test_unknown_explicit_member_or_leader_is_config_error():
    with pytest.raises(ConfigError, match=r"structure\.groups\[0\]\.members"):
        build(StructureConfig(groups=[{"name": "G", "members": ["a0", "zz"]}]))
    with pytest.raises(ConfigError, match=r"structure\.groups\[0\]\.leader"):
        build(StructureConfig(groups=[{"name": "G", "members": ["a0"], "leader": "zz"}]))
    with pytest.raises(ConfigError, match=r"structure\.workplaces\[1\]\.leader: 'a3' already"):
        build(StructureConfig(workplaces=[{"name": "A", "size": 2, "leader": "a3"},
                                          {"name": "B", "size": 0, "leader": "a3"}]))


def test_configured_workplace_leaders_are_reserved_before_the_draws():
    # A later workplace's configured leader is never drawn into an earlier workplace, so the
    # config is valid for every persona seed (it failed validation for some before Task 8).
    cfg = StructureConfig(workplaces=[{"name": "A", "size": 12}, {"name": "B", "size": 1, "leader": "a3"},
                                      {"name": "C", "size": 3, "leader": "a7"}])
    for seed in range(20):
        s, _ = build(cfg, seed=seed)
        a, b, c = s.workplaces
        assert sorted(a.member_ids) == sorted(set(AGENTS) - {"a3", "a7"})
        assert b.member_ids == ["a3"] and b.leader_id == "a3"
        assert c.member_ids == ["a7"] and c.leader_id == "a7"
    for seed in range(20):
        s, _ = build(StructureConfig(workplaces=[{"name": "A", "size": 5}, {"name": "B", "size": 3, "leader": "a3"}]),
                     seed=seed)
        a, b = s.workplaces
        assert "a3" not in a.member_ids and b.leader_id == "a3" and len(b.member_ids) in (3, 4)
