import numpy as np

from llm_island.config import StructureConfig
from llm_island.world.clock import Clock, weekday
from llm_island.world.map import default_island_map
from llm_island.world.structure import build_structure

AGENTS = [f"a{i}" for i in range(12)]


def build(cfg=None, agents=AGENTS, seed=1):
    town = default_island_map()
    s = build_structure(cfg or StructureConfig(), agents, town, np.random.default_rng(seed))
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
    assert len(w.member_ids) == 3
    assert w.leader_id in w.member_ids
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
