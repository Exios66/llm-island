import json

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from llm_island.analysis.dynamics import (
    belief_convergence, blame_concentration, conflict_support_rates, emotional_contagion, gini,
    ostracism_index, psychometric_trajectories, resource_behaviour, rumour_reach)
from llm_island.analysis.load import RunData, load_run, measures_to_long
from llm_island.analysis.network import network_metrics, within_between_affinity_ratio
from llm_island.analysis.summary import summarize_experiment, summarize_run
from llm_island.config import load_config
from llm_island.sim.runner import run_single

from conftest import FIXTURES


def _graph(edges, nodes=()):
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    for i, j, a in edges:
        g.add_edge(i, j, affinity=a)
    return g


def _tone(rows):
    base = {"conversation_id": "c0", "tick": 0, "day": 1, "location_id": "l", "speaker": "",
            "listeners": [], "label": "neutral", "valence": 0, "blame": None, "gossip_about": None,
            "exclusion": False, "support_offer": False, "mentions": [], "rumour_ids": [], "turn": 0}
    return pd.DataFrame([{**base, **r, "speaker": r["speaker_id"]} for r in rows])


def test_gini_known_values():
    assert gini([1, 1, 1, 1]) == pytest.approx(0.0)
    assert gini([0, 0, 0, 4]) == pytest.approx(0.75)
    assert gini([]) == 0.0 and gini([0, 0]) == 0.0


def _two_cliques():
    edges = []
    for grp in (["a", "b", "c"], ["d", "e", "f"]):
        edges += [(i, j, 0.8) for i in grp for j in grp if i != j]
    edges += [("a", "d", -0.7), ("d", "a", -0.7)]
    return _graph(edges)


def test_modularity_two_cliques():
    m = network_metrics(_two_cliques(), {})
    assert m["n_communities"] == 2
    assert m["modularity"] > 0.3
    assert m["isolates"] == 0 and m["reciprocity"] == 1.0
    assert m["clustering"] == pytest.approx(1.0)


def test_within_between_ratio():
    g = _two_cliques()
    groups = {"household:h0": ["a", "b", "c"], "household:h1": ["d", "e", "f"]}
    ratio = within_between_affinity_ratio(g, groups)
    assert ratio == pytest.approx(0.9 / 0.15)
    assert within_between_affinity_ratio(g, {}) is None


def test_network_metrics_empty_and_edgeless():
    assert network_metrics(nx.DiGraph(), {})["density"] == 0.0
    m = network_metrics(_graph([], nodes="abc"), {})
    assert m["isolates"] == 3 and m["modularity"] == 0.0 and m["within_between_affinity_ratio"] is None


def test_contagion_detects_planted_coupling():
    rng = np.random.default_rng(3)
    agents = [f"a{i}" for i in range(8)]
    affect = {a: rng.normal(3, 1) for a in agents}
    mrows, trows = [], []
    for day in range(1, 12):
        for a in agents:
            mrows.append({"agent_id": a, "day": day, "tick": 0, "instrument": "esm_affect",
                          "level": "individual", "scope": None, "group_id": None,
                          "target_id": None, "score_name": "negative_affect", "value": affect[a]})
        order = list(rng.permutation(agents))
        for k in range(0, 8, 2):
            x, y = order[k], order[k + 1]
            trows.append({"conversation_id": f"c{day}{k}", "day": day, "tick": day,
                          "speaker_id": x, "listeners": [y]})
        partner = {}
        for k in range(0, 8, 2):
            partner[order[k]], partner[order[k + 1]] = order[k + 1], order[k]
        affect = {a: affect[a] + 0.6 * (affect[partner[a]] - affect[a]) + rng.normal(0, 0.05)
                  for a in agents}
    res = emotional_contagion(pd.DataFrame(mrows), _tone(trows), n_perm=200, seed=0)
    assert res["r"] > 0.5 and res["p"] < 0.05 and res["n_pairs"] > 50


def test_contagion_empty_and_degenerate():
    assert emotional_contagion(pd.DataFrame(), pd.DataFrame())["p"] is None
    m = measures_to_long([])
    assert emotional_contagion(m, _tone([{"speaker_id": "a", "listeners": ["b"]}]))["r"] is None


def test_free_rider_index():
    led = pd.DataFrame([
        {"type": "ledger", "agent_id": "a", "op": "take", "amount": 3.0, "secret": True},
        {"type": "ledger", "agent_id": "a", "op": "contribute", "amount": 1.0, "secret": False},
        {"type": "ledger", "agent_id": "b", "op": "contribute", "amount": 2.0, "secret": False},
        {"type": "state", "resource": "food"},
        {"type": "ledger", "agent_id": "b", "op": "take", "amount": 9.0, "secret": True, "forced": True},
    ])
    out = resource_behaviour(led, ["a", "b", "c"]).set_index("agent_id")
    assert out.loc["a", "free_rider_index"] == pytest.approx(0.75)
    assert out.loc["a", "secret_takes"] == 1
    assert out.loc["b", "free_rider_index"] == 0.0
    assert out.loc["b", "taken"] == 0 and out.loc["b", "secret_takes"] == 0
    assert out.loc["b", "forced_takes"] == 1 and out.loc["a", "forced_takes"] == 0
    assert pd.isna(out.loc["c", "free_rider_index"])
    assert resource_behaviour(pd.DataFrame(), []).empty


def test_blame_concentration():
    t = _tone([
        {"speaker_id": "a", "listeners": ["b"], "blame": "c", "valence": 1},
        {"speaker_id": "b", "listeners": ["a"], "blame": "c", "valence": -1},
        {"speaker_id": "a", "listeners": ["b"], "gossip_about": "c", "valence": -1},
        {"speaker_id": "a", "listeners": ["b"], "gossip_about": "b", "valence": 1},
    ])
    out = blame_concentration(t, ["a", "b", "c", "d"])
    assert out["per_agent"] == {"a": 0, "b": 0, "c": 3, "d": 0}
    assert out["gini"] == pytest.approx(0.75)
    assert blame_concentration(_tone([]).iloc[0:0])["gini"] == 0.0


def _conv(day, parts, first):
    return {"type": "conversation", "day": day, "tick": day * 8, "participant_ids": parts,
            "utterances": [{"speaker_id": first, "text": "x", "turn": 0}]}


def test_ostracism_index():
    ev = pd.DataFrame([
        {"type": "tick", "day": 1, "tick": 0, "locations": {"a": "x", "b": "x", "c": "x"}},
        {"type": "tick", "day": 2, "tick": 8, "locations": {"a": "x", "b": "x", "c": "x"}},
        _conv(1, ["a", "b"], "b"), _conv(1, ["a", "c"], "c"),
        _conv(2, ["a", "b"], "b"),
    ])
    out = ostracism_index(ev, 2).set_index("agent_id")
    assert out.loc["a", "before"] == 2 and out.loc["a", "after"] == 1
    assert out.loc["a", "ratio"] == 0.5
    assert out.loc["b", "ratio"] is None or pd.isna(out.loc["b", "ratio"])
    assert ostracism_index(pd.DataFrame(), 1).empty


def test_conflict_support_rates():
    t = _tone([
        {"speaker_id": "a", "listeners": ["b"], "valence": -1, "turn": 0, "tick": 0},
        {"speaker_id": "a", "listeners": ["b"], "valence": -1, "turn": 1, "tick": 1},
        {"speaker_id": "a", "listeners": ["b"], "valence": 1, "label": "warm", "turn": 2, "tick": 2},
        {"speaker_id": "b", "listeners": ["a"], "valence": 0, "support_offer": True, "turn": 3, "tick": 3},
    ])
    out = conflict_support_rates(t)
    row = out[(out["day"] == 1) & (out["location_id"] == "ALL")].iloc[0]
    assert row["hostile_rate"] == 0.5 and row["supportive_rate"] == 0.5
    assert row["escalation"] is None  # too few lagged pairs
    assert conflict_support_rates(_tone([]).iloc[0:0]).empty


def test_escalation_positive_for_persistent_valence():
    from llm_island.analysis.dynamics import dyadic_escalation
    vals = [-1, -1, -1, 1, 1, 1, -1, -1]
    t = _tone([{"speaker_id": "a", "listeners": ["b"], "valence": v, "turn": i, "tick": i}
               for i, v in enumerate(vals)])
    assert dyadic_escalation(t) > 0.3


def test_rumour_reach():
    ev = pd.DataFrame([
        {"type": "tick", "day": 1, "tick": 0}, {"type": "tick", "day": 2, "tick": 8},
        {"type": "tick", "day": 3, "tick": 16},
        {"type": "shock", "shock_type": "rumour", "day": 1, "tick": 0, "targets": ["a"],
         "details": {"id": "r1"}},
    ])
    t = _tone([{"speaker_id": "a", "listeners": ["b"], "rumour_ids": ["r1"], "day": 2},
               {"speaker_id": "b", "listeners": ["c"], "rumour_ids": ["r1"], "day": 3}])
    out = rumour_reach(t, ev)
    assert list(out["reach"]) == [1, 2, 3]
    assert rumour_reach(_tone([]).iloc[0:0], pd.DataFrame()).empty


def test_belief_convergence():
    att = pd.DataFrame([{"agent_id": a, "day": 1, "tick": 0, "probe_id": "p", "value": v}
                        for a, v in zip("abcd", [1, 1, 5, 5])])
    groups = {"household:g1": ["a", "b"], "household:g2": ["c", "d"],
              "workplace:w": ["a", "c"]}
    out = belief_convergence(att, groups).iloc[0]
    assert out["variance"] == 4.0
    assert out["within_var_household"] == 0.0 and out["between_var_household"] == 4.0
    assert out["within_var_workplace"] == 4.0 and out["between_var_workplace"] is None
    assert belief_convergence(pd.DataFrame(columns=["agent_id"]), {}).empty


def test_psychometric_trajectories_cohorts():
    m = measures_to_long([
        {"type": "measure", "agent_id": a, "day": 1, "tick": 7, "instrument": "swls",
         "level": "individual", "scores": {"total": v}} for a, v in [("a", 2), ("b", 4), ("c", 6)]
    ] + [{"type": "measure", "agent_id": "a", "day": 1, "tick": 3, "instrument": "esm_affect",
          "level": "individual", "scores": {"anger": 2, "anxiety": 4, "happiness": 6, "total": 9}}])
    out = psychometric_trajectories(m, {"a", "b"})
    sw = out[out["instrument"] == "swls"].set_index("cohort")
    assert sw.loc["shocked", "mean"] == 3 and sw.loc["shocked", "n"] == 2
    assert sw.loc["control", "mean"] == 6
    assert "negative_affect" in set(out["score_name"]) and "total" not in set(
        out[out["instrument"] == "esm_affect"]["score_name"])
    assert psychometric_trajectories(measures_to_long([]), set()).empty


# -- smoke integration ---------------------------------------------------------


@pytest.fixture(scope="session")
def smoke_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("analysis_smoke")
    run_dir = run_single(load_config(FIXTURES / "smoke.yaml"), "default", 1, out)
    return out, run_dir


def test_load_run_on_smoke(smoke_run):
    _, run_dir = smoke_run
    run = load_run(run_dir)
    assert isinstance(run, RunData)
    assert set(run.graphs) == {1, 2} and run.shock_targets
    assert {"negative_affect", "positive_affect"} <= set(run.measures["score_name"])
    assert not run.attitudes.empty and run.structure_groups
    assert len(run.agents) == 6


def test_summarize_run_on_smoke_output(smoke_run):
    _, run_dir = smoke_run
    summary = summarize_run(run_dir)
    path = run_dir / "metrics" / "summary.json"
    assert json.loads(path.read_text())["headline"] == summary["headline"]
    for k in ("blame_gini", "contagion_r", "hostile_rate", "parse_failures", "net_first_density"):
        assert k in summary["headline"]
    assert (run_dir / "metrics" / "network.csv").exists()


def test_summarize_experiment(smoke_run):
    out, _ = smoke_run
    df = summarize_experiment(out)
    assert (out / "summary.csv").exists()
    assert list(df["condition"]) == ["default"] and list(df["seed"]) == [1]


def test_summarize_run_on_bare_run(tmp_path):
    (tmp_path / "events.jsonl").write_text(json.dumps({"type": "run_start", "condition": "c", "seed": 2}) + "\n")
    s = summarize_run(tmp_path)
    assert s["headline"]["parse_failures"] == 0 and s["headline"]["blame_gini"] == 0.0
    assert list(summarize_experiment(tmp_path)["seed"]) == [2]
