import numpy as np

from llm_island.world.relationships import RelationshipGraph
from llm_island.world.structure import Group, Household, SocialStructure, Workplace

IDS = ["a", "b", "c", "d", "e"]


def structure():
    return SocialStructure(
        [Household("h1", ["a", "b"], "home1")],
        [Workplace("w1", "W", ["a", "c"], None, "loc")],
        [Group("g1", "G", "club", ["c", "d"], None, "park")],
    )


def init(traits=None, seed=0):
    g = RelationshipGraph(IDS)
    g.init_from_structure(structure(), traits or {}, np.random.default_rng(seed))
    return g


def test_init_household_stronger_than_workplace():
    g = init()
    assert g.get("a", "b")["affinity"] > g.get("a", "c")["affinity"]
    assert g.get("a", "b")["trust"] > g.get("a", "c")["trust"]
    assert g.get("b", "a")["affinity"] > 0.3
    assert not g.g.has_edge("a", "e")
    assert g.get("a", "e") == {"affinity": 0.0, "trust": 0.3, "familiarity": 0, "last_tick": -1}
    assert g.get("a", "b")["familiarity"] == 0 and g.get("a", "b")["last_tick"] == -1


def test_init_deterministic_and_traits():
    assert init(seed=3).snapshot() == init(seed=3).snapshot()
    hi = {i: {"agreeableness": 1.0} for i in IDS}
    lo = {i: {"agreeableness": -1.0} for i in IDS}
    assert init(hi).get("a", "b")["affinity"] > init(lo).get("a", "b")["affinity"]


def test_hostile_utterance_lowers_listener_affinity():
    g = init()
    before = g.get("b", "a")
    g.update_from_tone("a", ["b"], -1.0, {}, 5)
    after = g.get("b", "a")
    assert after["affinity"] < before["affinity"]
    assert after["trust"] < before["trust"]
    assert after["familiarity"] == before["familiarity"] + 1
    assert after["last_tick"] == 5


def test_update_creates_edge_and_skips_self():
    g = RelationshipGraph(IDS)
    g.update_from_tone("a", ["a", "b"], 1.0, {"support_offer": True}, 2)
    assert not g.g.has_edge("a", "a")
    e = g.get("b", "a")
    assert abs(e["affinity"] - 0.08) < 1e-9
    assert abs(e["trust"] - (0.3 + 0.04 + 0.05)) < 1e-9
    assert e["familiarity"] == 1


def test_blame_lowers_affinity_to_target():
    g = init()
    base = g.get("b", "c")["affinity"]
    g.update_from_tone("a", ["b"], -0.5, {"blame": "c"}, 1)
    assert abs(g.get("b", "c")["affinity"] - (base - 0.04)) < 1e-9
    g.update_from_tone("a", ["b"], -0.5, {"gossip_about": "c"}, 2)
    assert abs(g.get("b", "c")["affinity"] - (base - 0.08)) < 1e-9
    # target is the listener: no extra penalty; positive valence: none
    g2 = init()
    g2.update_from_tone("a", ["b"], -0.5, {"blame": "b"}, 1)
    assert g2.get("b", "b")["affinity"] == 0.0 and not g2.g.has_edge("b", "b")
    b = g2.get("b", "c")["affinity"]
    g2.update_from_tone("a", ["b"], 0.5, {"blame": "c"}, 1)
    assert g2.get("b", "c")["affinity"] == b


def test_values_clamped():
    g = init()
    for t in range(100):
        g.update_from_tone("a", ["b"], -1.0, {"blame": "c", "support_offer": False}, t)
    assert g.get("b", "a")["affinity"] == -1.0
    assert g.get("b", "a")["trust"] == 0.0
    assert g.get("b", "c")["affinity"] == -1.0
    for t in range(100):
        g.update_from_tone("a", ["b"], 1.0, {"support_offer": True}, t)
    assert g.get("b", "a")["affinity"] == 1.0
    assert g.get("b", "a")["trust"] == 1.0


def test_snapshot_roundtrip():
    g = init()
    g.update_from_tone("a", ["b", "e"], 0.37, {}, 4)
    s = g.snapshot()
    assert s["nodes"] == sorted(IDS)
    keys = [(e["source"], e["target"]) for e in s["edges"]]
    assert keys == sorted(keys)
    assert set(s["edges"][0]) == {"source", "target", "affinity", "trust", "familiarity", "last_tick"}
    g2 = RelationshipGraph.from_snapshot(s)
    assert g2.snapshot() == s
    assert [e[:2] for e in g2.edges()] == keys


def test_familiar_to_order():
    g = RelationshipGraph(IDS)
    g.update_from_tone("b", ["a"], 0.5, {}, 1)
    g.update_from_tone("c", ["a"], 0.9, {}, 1)
    g.update_from_tone("d", ["a"], 0.5, {}, 1)
    g.update_from_tone("c", ["a"], 0.9, {}, 2)
    g.update_from_tone("e", ["a"], 0.5, {}, 1)
    g.update_from_tone("e", ["a"], -1.0, {}, 1)
    # a->c fam 2; a->b, a->d fam 1 equal affinity -> id order; a->e fam 2 lower affinity
    assert g.familiar_to("a", 3) == ["c", "e", "b"]
    assert g.familiar_to("a", 10) == ["c", "e", "b", "d"]
    assert g.familiar_to("e", 3) == []


def test_same_target_blame_and_gossip_penalised_once():
    g = init()
    base = g.get("b", "c")["affinity"]
    g.update_from_tone("a", ["b"], -0.5, {"blame": "c", "gossip_about": "c"}, 1)
    assert abs(g.get("b", "c")["affinity"] - (base - 0.04)) < 1e-9


def test_unknown_ids_create_no_nodes():
    g = init()
    nodes = sorted(g.g.nodes)
    g.update_from_tone("a", ["b", "zz"], -0.5, {"blame": "ghost"}, 1)
    g.update_from_tone("nobody", ["b"], 0.5, {}, 1)
    assert sorted(g.g.nodes) == nodes
    assert g.get("b", "a")["familiarity"] == 1
    assert not g.g.has_edge("b", "nobody")
