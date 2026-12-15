import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import FIXTURES, write_run

from llm_island.analysis.dynamics import (
    _pearson,
    _residualise,
    belief_convergence,
    blame_concentration,
    conflict_support_rates,
    emotional_contagion,
    gini,
    ostracism_index,
    psychometric_trajectories,
    resource_behaviour,
    rumour_reach,
)
from llm_island.analysis.load import (
    RunData,
    load_run,
    measures_to_long,
    read_jsonl,
    shock_cohort,
)
from llm_island.analysis.network import (
    modularity,
    network_metrics,
    weighted_average_clustering,
    within_between_affinity_ratio,
)
from llm_island.analysis.summary import (
    ANALYZER_VERSION,
    METRIC_TABLES,
    RUN_COLUMNS,
    config_sha,
    experiment_warnings,
    summarize_experiment,
    summarize_run,
)
from llm_island.config import ExperimentConfig, load_config
from llm_island.sim.runner import run_experiment, run_single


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
    assert network_metrics(nx.DiGraph(), {})["density"] is None
    m = network_metrics(_graph([], nodes="abc"), {})
    assert m["isolates"] == 3 and m["modularity"] is None and m["within_between_affinity_ratio"] is None


def _random_weighted(seed, n, p, self_loops=False):
    rng = np.random.default_rng(seed)
    u = nx.Graph()
    u.add_nodes_from(f"n{i:02d}" for i in range(n))
    for i in range(n):
        for j in range(i if self_loops else i + 1, n):
            if rng.random() < p:
                u.add_edge(f"n{i:02d}", f"n{j:02d}", weight=float(rng.uniform(0.01, 1.0)))
    return u


_RANDOM_GRAPHS = [(seed, n, p, loops) for seed, (n, p, loops) in enumerate(
    [(2, 1.0, False), (3, 1.0, False), (8, 0.5, False), (12, 0.3, True), (20, 0.6, False), (30, 0.15, True),
     (40, 0.9, False), (25, 0.0, False)])]  # fmt: skip


@pytest.mark.parametrize(("seed", "n", "p", "loops"), _RANDOM_GRAPHS)
def test_weighted_average_clustering_matches_networkx(seed, n, p, loops):
    u = _random_weighted(seed, n, p, loops)
    assert abs(weighted_average_clustering(u) - nx.average_clustering(u, weight="weight")) <= 1e-12


@pytest.mark.parametrize(("seed", "n", "p", "loops"), _RANDOM_GRAPHS)
def test_modularity_matches_networkx(seed, n, p, loops):
    u = _random_weighted(seed, n, p, loops)
    if not u.number_of_edges():
        return
    comms = nx.community.greedy_modularity_communities(u, weight="weight")
    expected = nx.community.modularity(u, comms, weight="weight")
    assert abs(modularity(u, comms) - expected) <= 1e-12
    whole = [set(u)]  # one community: Q = 1 - 1 = 0 up to rounding
    assert abs(modularity(u, whole) - nx.community.modularity(u, whole, weight="weight")) <= 1e-12


def test_modularity_is_zero_without_edge_weight_as_in_networkx():
    u = nx.Graph()
    u.add_edge("a", "b", weight=0.0)
    u.add_edge("b", "c", weight=0.0)
    u.add_node("d")
    for comms in ([set(u)], [{"a", "b"}, {"c", "d"}]):
        assert modularity(u, comms) == nx.community.modularity(u, comms, weight="weight") == 0
    assert modularity(nx.empty_graph(3), [{0, 1, 2}]) == 0.0


def test_network_metrics_do_not_depend_on_insertion_order():
    """Nodes and edges added in another order (as hash-ordered sets would give) change no metric,
    in any bit: the in-process counterpart of the cross-process test below."""
    rng = np.random.default_rng(3)
    nodes = [f"a{i:02d}" for i in range(16)]
    edges = [(i, j, float(rng.uniform(-1, 1))) for i in nodes for j in nodes if i != j and rng.random() < 0.6]
    groups = {"household:h0": nodes[:8], "household:h1": nodes[8:]}
    ref = network_metrics(_graph(edges, nodes), groups)
    for k in range(5):
        order = np.random.default_rng(k).permutation(len(edges))
        shuffled = _graph([edges[i] for i in order], [nodes[i] for i in np.random.default_rng(k).permutation(16)])
        assert network_metrics(shuffled, groups) == ref


def _contagion_data(seed, coupling=None, n=20, days=10):
    """Random conversation pairs each day; affect independent uniform, or planted contagion:
    own(d+1) = 0.5 * own(d) + 0.5 * partner(d) + noise."""
    rng = np.random.default_rng(seed)
    agents = [f"a{i:02d}" for i in range(n)]
    aff = {a: rng.uniform(1, 7) for a in agents}
    mrows, trows = [], []
    for day in range(1, days + 1):
        for a in agents:
            mrows.append({"agent_id": a, "day": day, "instrument": "esm_affect",
                          "score_name": "negative_affect", "value": aff[a]})
        order = list(rng.permutation(agents))
        partner = {}
        for k in range(0, n, 2):
            x, y = order[k], order[k + 1]
            partner[x], partner[y] = y, x
            trows.append({"conversation_id": f"c{day}_{k}", "day": day, "tick": day,
                          "speaker_id": x, "listeners": [y]})
        if coupling is None:
            aff = {a: rng.uniform(1, 7) for a in agents}
        else:
            aff = {a: 0.5 * aff[a] + 0.5 * aff[partner[a]] + rng.normal(0, coupling)
                   for a in agents}
    return pd.DataFrame(mrows), _tone(trows)


def test_contagion_deterministic_and_keys():
    a = emotional_contagion(*_contagion_data(4), n_perm=100, seed=7)
    b = emotional_contagion(*_contagion_data(4), n_perm=100, seed=7)
    assert a == b and set(a) == {"r", "p", "null_mean", "n_pairs"}
    assert 1 / 101 <= a["p"] <= 1


def test_residualise_and_pearson_match_least_squares_and_corrcoef():
    """The closed forms used instead of BLAS give OLS residuals on [1, z] and np.corrcoef's r."""
    rng = np.random.default_rng(5)
    z = rng.uniform(1, 7, 50)
    v = rng.uniform(1, 7, (30, 50)) + 0.3 * z
    design = np.column_stack([np.ones_like(z), z])
    expected = v - (design @ np.linalg.lstsq(design, v.T, rcond=None)[0]).T
    assert np.abs(_residualise(v, z) - expected).max() <= 1e-12
    assert np.abs(_residualise(v[3], z) - expected[3]).max() <= 1e-12
    assert np.array_equal(_residualise(v, np.full(50, 2.5)), v - v.mean(axis=1, keepdims=True))
    for row in v[:5]:
        assert abs(_pearson(row, z) - np.corrcoef(row, z)[0, 1]) <= 1e-12
    assert _pearson(z, z) == 1.0 and _pearson(z, -z) == -1.0
    assert _pearson([1, 2], [3, 4]) is None and _pearson([1, 1, 1], [1, 2, 3]) is None


def _staging_residualise(v, z):
    """The residuals as computed before (pinv of the design, whose cutoff treats a z constant up to
    rounding as constant)."""
    design = np.column_stack([np.ones_like(z), z])
    return v - v @ (design @ np.linalg.pinv(design)).T


def test_residualise_treats_a_z_constant_up_to_rounding_as_constant():
    """z equal to 3.0 but for an ulp either way has no slope to fit (it would fit rounding noise):
    as pinv's cutoff did, z counts as constant while sqrt(sum((z - mean)^2)) <= n eps max|z|."""
    z = np.array([3.0, np.nextafter(3.0, 4), 3.0, 3.0, np.nextafter(3.0, 2), 3.0, 3.0, 3.0])
    v = np.random.default_rng(0).uniform(1, 7, (3, z.size))
    expected = _staging_residualise(v, z)
    assert np.abs(expected - (v - v.mean(axis=1, keepdims=True))).max() <= 1e-12  # what pinv gave
    assert np.abs(_residualise(v, z) - expected).max() <= 1e-12
    assert np.array_equal(_residualise(v, z), v - v.mean(axis=1, keepdims=True))
    big = z * 1e6  # the cutoff scales with |z|
    assert np.array_equal(_residualise(v, big), v - v.mean(axis=1, keepdims=True))
    spread = np.array([3.0, 3.0 + 1e-4, 3.0, 3.0])  # far above rounding: a slope is fitted
    w = v[:, :4]
    assert np.abs(_residualise(w, spread) - _staging_residualise(w, spread)).max() <= 1e-8
    assert not np.allclose(_residualise(w, spread), w - w.mean(axis=1, keepdims=True))


def test_contagion_empty_and_degenerate():
    assert emotional_contagion(pd.DataFrame(), pd.DataFrame())["p"] is None
    m = measures_to_long([])
    assert emotional_contagion(m, _tone([{"speaker_id": "a", "listeners": ["b"]}]))["r"] is None
    flat, tone = _contagion_data(1)
    flat["value"] = 3.0  # no variance at all
    res = emotional_contagion(flat, tone, n_perm=10)
    assert res["r"] is None and res["p"] is None and res["n_pairs"] == 180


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
    assert blame_concentration(_tone([]).iloc[0:0])["gini"] is None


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


def test_ostracism_normalised_by_co_presence():
    together = {"a": "x", "b": "x", "c": "y"}
    apart = {"a": "z", "b": "x", "c": "y"}
    ev = pd.DataFrame([
        # day 1: a is with b at two ticks and gets two invitations (rate 1.0)
        {"type": "tick", "day": 1, "tick": 0, "locations": together},
        {"type": "tick", "day": 1, "tick": 1, "locations": together},
        {"type": "tick", "day": 1, "tick": 2, "locations": apart},
        _conv(1, ["a", "b"], "b"), _conv(1, ["a", "b"], "b"),
        # day 2: a is alone most of the time; one invitation in one chance (rate 1.0)
        {"type": "tick", "day": 2, "tick": 8, "locations": together},
        {"type": "tick", "day": 2, "tick": 9, "locations": apart},
        {"type": "tick", "day": 2, "tick": 10, "locations": apart},
        _conv(2, ["a", "b"], "b"),
    ])
    out = ostracism_index(ev, 2).set_index("agent_id")
    assert out.loc["a", "opportunities_before"] == 2 and out.loc["a", "opportunities_after"] == 1
    assert out.loc["a", "before"] == 1.0 and out.loc["a", "after"] == 1.0
    assert out.loc["a", "ratio"] == 1.0  # fewer invitations, but only because a was rarely found
    assert out.loc["c", "opportunities_before"] == 0 and pd.isna(out.loc["c", "before"])


def test_conflict_support_rates():
    t = _tone([
        {"speaker_id": "a", "listeners": ["b"], "valence": -2, "label": "hostile", "turn": 0, "tick": 0},
        {"speaker_id": "a", "listeners": ["b"], "valence": -1, "label": "dismissive", "turn": 1, "tick": 1},
        {"speaker_id": "a", "listeners": ["b"], "valence": 1, "label": "warm", "turn": 2, "tick": 2},
        {"speaker_id": "b", "listeners": ["a"], "valence": 0, "support_offer": True, "turn": 3, "tick": 3},
    ])
    out = conflict_support_rates(t)
    row = out[(out["day"] == 1) & (out["location_id"] == "ALL")].iloc[0]
    assert row["hostile_rate"] == 0.25  # labelled hostile only
    assert row["negative_rate"] == 0.5  # any negative valence
    assert row["supportive_rate"] == 0.5
    assert row["escalation"] is None  # too few lagged pairs
    assert conflict_support_rates(_tone([]).iloc[0:0]).empty


def test_escalation_positive_for_persistent_valence():
    from llm_island.analysis.dynamics import dyadic_escalation
    vals = [-1, -1, -1, 1, 1, 1, -1, -1]
    t = _tone([{"speaker_id": "a", "listeners": ["b"], "valence": v, "turn": i, "tick": i}
               for i, v in enumerate(vals)])
    assert dyadic_escalation(t) > 0.3


def test_escalation_pairs_each_dyad_in_conversation_order_and_skips_missing_valence():
    """Lag-1 pairs are taken within each (speaker, listener) dyad, in (tick, conversation, turn)
    order whatever the row order, and an utterance with no valence is left out."""
    from llm_island.analysis.dynamics import dyadic_escalation
    rows = [  # (tick, conversation, turn, speaker, listeners, valence)
        (0, "c0", 0, "a", ["b"], -2), (0, "c0", 1, "b", ["a"], 1), (0, "c1", 0, "a", ["c"], 2),
        (1, "c0", 0, "a", ["b", "c"], -1), (1, "c0", 1, "b", ["a"], float("nan")), (1, "c0", 2, "b", ["a"], 2),
        (2, "c0", 0, "a", ["b"], 1), (2, "c1", 0, "a", ["c"], -2), (2, "c1", 1, "b", ["a"], -1),
        (3, "c0", 0, "a", ["b", "c"], 2), (3, "c0", 1, "b", ["a"], 1), (4, "c0", 0, "a", ["c"], 0),
    ]
    seqs: dict[tuple[str, str], list[float]] = {}
    for _tick, _conv, _turn, speaker, listeners, v in sorted(rows):
        if not math.isnan(v):
            for listener in listeners:
                seqs.setdefault((speaker, listener), []).append(float(v))
    pairs = np.array([(s[i], s[i + 1]) for s in seqs.values() for i in range(len(s) - 1)])
    expected = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])
    shuffled = [rows[i] for i in (7, 2, 11, 0, 9, 4, 1, 10, 5, 3, 8, 6)]
    t = _tone([{"tick": tick, "conversation_id": conv, "turn": turn, "speaker_id": speaker,
                "listeners": listeners, "valence": v} for tick, conv, turn, speaker, listeners, v in shuffled])
    assert dyadic_escalation(t) == pytest.approx(expected)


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
          "level": "individual", "scores": {"anger": 2, "anxiety": 4, "happiness": 6}}]
      + [{"type": "measure", "agent_id": "a", "day": 1, "tick": 7, "instrument": "bfi2s",
          "level": "individual", "scores": {"extraversion": 3.0}}])
    out = psychometric_trajectories(m, {"a", "b"}, {"c"})
    sw = out[out["instrument"] == "swls"].set_index("cohort")
    assert sw.loc["shocked", "mean"] == 3 and sw.loc["shocked", "n"] == 2
    assert sw.loc["control", "mean"] == 6
    assert "negative_affect" in set(out["score_name"]) and "total" not in set(
        out[out["instrument"] == "esm_affect"]["score_name"])
    assert set(out[out["instrument"] == "bfi2s"]["score_name"]) == {"extraversion"}
    assert psychometric_trajectories(measures_to_long([]), set(), set()).empty
    # agents in neither cohort are left out
    out = psychometric_trajectories(m, {"a"}, {"c"})
    sw = out[out["instrument"] == "swls"].set_index("cohort")
    assert sw.loc["shocked", "n"] == 1 and sw.loc["control", "n"] == 1 and sw.loc["control", "mean"] == 6


def _shock(kind, targets=("t1", "t2"), **details):
    return {"type": "shock", "shock_type": kind, "targets": list(targets), "details": details}


def test_shock_cohort_per_type():
    assert shock_cohort(_shock("exclusion", agent="x")) == ["x"]
    assert shock_cohort(_shock("leader_change", agent="lead")) == ["lead"]
    assert shock_cohort(_shock("betrayal", agent="traitor")) == ["traitor"]
    assert shock_cohort(_shock("betrayal", agent="traitor", ok=True)) == ["traitor"]
    # A betrayal that took nothing (details.ok false) told nobody and changed nothing.
    assert shock_cohort(_shock("betrayal", targets=(), agent="traitor", ok=False)) == []
    assert shock_cohort(_shock("rumour", about="subj", id="r1")) == ["subj"]
    assert shock_cohort(_shock("rumour", about=None, id="r1")) == []
    for kind in ("job_loss", "mugging", "resource_scarcity", "custom"):
        assert shock_cohort(_shock(kind, targets=("b", "a"))) == ["a", "b"]


def test_former_member_measured_after_exclusion(tmp_path):
    d = yaml.safe_load((FIXTURES / "smoke.yaml").read_text())
    d["structure"]["groups"][0]["members"] = ["a00", "a01", "a02", "a03"]
    d["shocks"] = [{"type": "exclusion", "day": 1, "tick": 0,
                    "params": {"agent": "a00", "scope": {"kind": "group", "id": "g00"}}}]
    d["measurement"] = {"group": {"cohesion": "daily"}}
    run_dir = run_single(ExperimentConfig.model_validate(d), "default", 1, tmp_path)
    recs = [json.loads(x) for x in (run_dir / "measures.jsonl").read_text().splitlines()]
    a00 = [r for r in recs if r["agent_id"] == "a00" and r["day"] == 1]
    assert [(r["group_id"], r["former_member"]) for r in a00 if r["group_id"] == "g00"] == [
        ("g00", True)]
    assert all(not r["former_member"] for r in recs if r["agent_id"] != "a00")
    m = load_run(run_dir).measures
    assert set(m[m["agent_id"] == "a00"]["former_member"]) == {True, False}
    summary = summarize_run(run_dir)
    assert summary["shocked_cohort"] == ["a00"]
    assert set(summary["shock_targets"]) == {"a00", "a01", "a02", "a03"}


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
    for k in ("blame_gini", "contagion_r", "hostile_rate", "negative_rate", "parse_failures",
              "net_first_density"):
        assert k in summary["headline"]
    assert (run_dir / "metrics" / "network.csv").exists()


def test_summarize_experiment(smoke_run):
    out, _ = smoke_run
    df = summarize_experiment(out)
    assert (out / "summary.csv").exists()
    assert list(df["condition"]) == ["default"] and list(df["seed"]) == [1]


def _write_dense_run(run_dir: Path) -> Path:
    """A hand-made run big enough for the summation orders that depend on the hash seed (weighted
    clustering and modularity over triangles of 20 agents) and on the BLAS thread count (the
    contagion null over 220 pairs, as in the example runs) to show. On staging's code, with
    OpenBLAS 0.3.34 on x86-64, the affect drawn from seed 0 gave a null_mean differing in its last
    digit between 1 and 4 threads, and the graphs drawn from seed 1 a clustering differing between
    hash seeds 0 and 1 (most seeds show neither: summation order seldom changes a rounding)."""
    rng, other, graphs = np.random.default_rng(0), np.random.default_rng(11), np.random.default_rng(1)
    agents = [f"a{i:02d}" for i in range(20)]
    measures, tone = [], []
    for day in range(1, 13):
        for a in agents:
            measures.append({"type": "measure", "agent_id": a, "day": day, "tick": day * 8, "level": "individual",
                             "instrument": "esm_affect", "scores": {"anger": float(rng.uniform(1, 7))}})
        order = rng.permutation(agents)
        for k in range(0, len(agents), 2):
            tone.append({"conversation_id": f"c{day}_{k}", "tick": day * 8, "day": day, "location_id": "l",
                         "speaker_id": str(order[k]), "listeners": [str(order[k + 1])], "label": "warm",
                         "valence": float(other.uniform(-1, 1)), "turn": 0})
    write_run(run_dir, end=_END, config=_config(), measures="".join(json.dumps(m) + "\n" for m in measures))
    (run_dir / "tone.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tone))
    (run_dir / "assignment.json").write_text(json.dumps(dict.fromkeys(agents, "x")))
    (run_dir / "graph").mkdir()
    for day in (1, 2, 3):
        edges = []
        for i in agents:
            for j in agents:
                if i != j:
                    affinity = float(graphs.uniform(-0.5, 1))
                    if graphs.random() < 0.5:
                        edges.append({"source": i, "target": j, "affinity": affinity})
        (run_dir / "graph" / f"day_{day:02d}.json").write_text(json.dumps({"nodes": agents, "edges": edges}))
    return run_dir


_SUMMARISE = "import sys; from llm_island.analysis.summary import summarize_run; summarize_run(sys.argv[1])"


def test_metrics_are_identical_across_hash_seeds_and_blas_threads(tmp_path):
    """Every metrics/ file of a run is byte for byte the same whatever PYTHONHASHSEED (the order
    of sets of agent ids) and BLAS thread count (how a matrix product splits its sums) the
    analysing process has. The three processes run at once."""
    src = Path(__import__("llm_island").__file__).resolve().parents[1]
    base = _write_dense_run(tmp_path / "base" / "default" / "seed_1")
    variants = {"hash0-threads1": ("0", "1"), "hash1-threads1": ("1", "1"), "hash0-threads4": ("0", "4")}
    procs = {}
    for name, (hash_seed, threads) in variants.items():
        run_dir = tmp_path / name
        shutil.copytree(base, run_dir)  # mtimes kept, so the cache fingerprints agree too
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "OPENBLAS_NUM_THREADS": threads,
               "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads,
               "PYTHONPATH": os.pathsep.join([str(src), *filter(None, [os.environ.get("PYTHONPATH")])])}
        procs[name] = (run_dir, subprocess.Popen([sys.executable, "-c", _SUMMARISE, str(run_dir)], env=env,
                                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
    files = {}
    for name, (run_dir, proc) in procs.items():
        out = proc.communicate(timeout=120)[0]
        assert proc.returncode == 0, out.decode()
        files[name] = {p.name: p.read_bytes() for p in sorted((run_dir / "metrics").iterdir())}
    ref = files["hash0-threads1"]
    assert set(ref) == {*(f"{t}.csv" for t in METRIC_TABLES), "summary.json"}
    contagion = json.loads(ref["summary.json"])["contagion"]
    assert contagion["n_pairs"] == 220 and contagion["null_mean"] is not None
    others = ("hash1-threads1", "hash0-threads4")
    assert {name: [f for f in ref if files[name].get(f) != ref[f]] for name in others} == {name: [] for name in others}


def test_summarize_run_on_bare_run(tmp_path):
    (tmp_path / "events.jsonl").write_text(json.dumps({"type": "run_start", "condition": "c", "seed": 2}) + "\n")
    s = summarize_run(tmp_path)
    assert s["headline"]["parse_failures"] == 0 and s["headline"]["blame_gini"] is None
    assert list(summarize_experiment(tmp_path)["seed"]) == [2]


def _write_bare_run(run_dir, shock, swls):
    """events.jsonl with one shock on day 2, assignment.json and swls totals for days 1-2."""
    run_dir.mkdir(parents=True, exist_ok=True)
    events = [{"type": "run_start", "condition": "c", "seed": 1},
              {"type": "shock", "day": 2, "tick": 0, **shock}]
    (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (run_dir / "assignment.json").write_text(json.dumps({a: {} for a in swls}))
    rows = [{"type": "measure", "agent_id": a, "day": d, "tick": 7, "instrument": "swls",
             "level": "individual", "scores": {"total": v}} for a, v in swls.items() for d in (1, 2)]
    (run_dir / "measures.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_control_cohort_is_the_logged_controls(tmp_path):
    # a laid off; b employed and not targeted (control); c never employed (neither)
    _write_bare_run(tmp_path, {"shock_type": "job_loss", "targets": ["a"], "controls": ["b"],
                               "details": {}}, {"a": 2.0, "b": 4.0, "c": 7.0})  # fmt: skip
    run = load_run(tmp_path)
    assert run.shocked_cohort == {"a"} and run.control_cohort == {"b"}
    s = summarize_run(tmp_path)
    assert s["control_cohort"] == ["b"]
    assert s["headline"]["swls_control_pre"] == 4.0 and s["headline"]["swls_control_post"] == 4.0
    assert s["headline"]["swls_shocked_post"] == 2.0
    traj = pd.read_csv(tmp_path / "metrics" / "trajectories.csv")
    assert set(traj["cohort"]) == {"shocked", "control"}
    assert traj[traj["cohort"] == "control"]["mean"].tolist() == [4.0, 4.0]


def test_control_cohort_excludes_agents_shocked_by_another_shock(tmp_path):
    _write_bare_run(tmp_path, {"shock_type": "mugging", "targets": ["a"], "controls": ["b", "c"],
                               "details": {}}, {"a": 2.0, "b": 4.0, "c": 7.0})  # fmt: skip
    ev = tmp_path / "events.jsonl"
    ev.write_text(ev.read_text() + json.dumps({"type": "shock", "day": 2, "tick": 1, "shock_type": "mugging",
                                               "targets": ["c"], "controls": ["a", "b"], "details": {}}) + "\n")
    run = load_run(tmp_path)
    assert run.shocked_cohort == {"a", "c"} and run.control_cohort == {"b"}


@pytest.mark.parametrize("kind, details", [
    ("leader_change", {"agent": "a00", "scope": {"kind": "group", "id": "g00"}, "left": []}),
    ("exclusion", {"agent": "a00"}),
    ("betrayal", {"agent": "a00"}),
    ("rumour", {"about": "a00", "id": "r"}),
])
def test_agents_told_by_a_focal_shock_are_not_controls_of_a_later_shock(tmp_path, kind, details):
    # a00 is the focal agent; a01 and a02 were targeted and told, so they were exposed.
    events = [{"type": "run_start", "condition": "c", "seed": 1},
              {"type": "shock", "shock_type": kind, "day": 2, "tick": 8, "targets": ["a01", "a02"],
               "controls": ["a03"], "details": details},
              {"type": "shock", "shock_type": "mugging", "day": 3, "tick": 16, "targets": ["a04"],
               "controls": ["a00", "a01", "a02", "a03", "a05"], "details": {"item": "phone", "place": None}}]
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (tmp_path / "assignment.json").write_text(json.dumps({f"a0{i}": {} for i in range(6)}))
    run = load_run(tmp_path)
    assert run.shocked_cohort == {"a00", "a04"}
    assert run.control_cohort == {"a03", "a05"}
    assert summarize_run(tmp_path)["control_cohort"] == ["a03", "a05"]


def test_control_cohort_emptied_by_the_target_subtraction(tmp_path):
    # a01 is told by the leader_change and later logged as the mugging's only control; removing
    # exposed agents leaves no control at all, which must degrade to None, not raise.
    _write_bare_run(tmp_path, {"shock_type": "leader_change", "targets": ["a01"], "controls": [],
                               "details": {"agent": "a00", "scope": {"kind": "group", "id": "g"}}},
                    {"a00": 2.0, "a01": 4.0})  # fmt: skip
    ev = tmp_path / "events.jsonl"
    ev.write_text(ev.read_text() + json.dumps({"type": "shock", "day": 2, "tick": 1, "shock_type": "mugging",
                                               "targets": ["a00"], "controls": ["a01"], "details": {}}) + "\n")
    run = load_run(tmp_path)
    assert run.shocked_cohort == {"a00"} and run.control_cohort == set()
    s = summarize_run(tmp_path)
    assert s["control_cohort"] == []
    assert s["headline"]["swls_control_pre"] is None and s["headline"]["swls_control_post"] is None
    assert s["headline"]["swls_shocked_pre"] == 2.0
    assert summarize_experiment(tmp_path)["seed"].tolist() == [1]


def test_without_shocks_everyone_is_a_control(tmp_path):
    (tmp_path / "events.jsonl").write_text(json.dumps({"type": "run_start"}) + "\n")
    (tmp_path / "assignment.json").write_text(json.dumps({"a": {}, "b": {}}))
    assert load_run(tmp_path).control_cohort == {"a", "b"}


def test_rumour_reach_keeps_every_seed_of_a_repeated_id():
    ev = pd.DataFrame([
        {"type": "shock", "shock_type": "rumour", "day": 2, "tick": 0, "targets": ["a", "b"],
         "details": {"id": "r"}},
        {"type": "shock", "shock_type": "rumour", "day": 4, "tick": 0, "targets": ["c"],
         "details": {"id": "r"}},
        *({"type": "tick", "day": d, "tick": 8 * (d - 1)} for d in (1, 2, 3, 4)),
    ])
    out = rumour_reach(_tone([]).iloc[0:0], ev)
    assert out.to_dict("records") == [{"rumour_id": "r", "day": 2, "reach": 2},
                                      {"rumour_id": "r", "day": 3, "reach": 2},
                                      {"rumour_id": "r", "day": 4, "reach": 3}]


def test_ostracism_ignores_conversations_without_utterances():
    ev = pd.DataFrame([
        {"type": "tick", "day": 1, "tick": 0, "locations": {"a": "p", "b": "p"}},
        {"type": "conversation", "day": 1, "tick": 0, "participant_ids": ["a", "b"], "utterances": []},
    ])
    out = ostracism_index(ev, 5).set_index("agent_id")
    assert out.loc["a", "incoming_before"] == 0 and out.loc["b", "incoming_before"] == 0


def test_summary_records_analyzer_version(smoke_run):
    from llm_island.analysis.summary import ANALYZER_VERSION

    _, run_dir = smoke_run
    assert summarize_run(run_dir)["analyzer_version"] == ANALYZER_VERSION


def _summarised_run(tmp_path):
    """A one-line run summarised once (a sound cache), and its summary.json as a dict."""
    run = tmp_path / "exp" / "c" / "seed_1"
    run.mkdir(parents=True)
    (run / "events.jsonl").write_text(json.dumps({"type": "run_start", "condition": "c", "seed": 1}) + "\n")
    summarize_run(run)
    sj = run / "metrics" / "summary.json"
    return sj, json.loads(sj.read_text())


@pytest.mark.parametrize("version", [None, -1, 6])  # 6: before unrated tone was left out
def test_summary_from_another_analyzer_is_recomputed(tmp_path, version):
    sj, stale = _summarised_run(tmp_path)  # sound but for its version
    stale["headline"]["blame_gini"] = 0.99
    if version is None:
        del stale["analyzer_version"]
    else:
        stale["analyzer_version"] = version
    sj.write_text(json.dumps(stale))
    df = summarize_experiment(tmp_path / "exp")
    assert df["blame_gini"].isna().all()  # recomputed: no tone, no blame
    assert json.loads(sj.read_text())["analyzer_version"] == ANALYZER_VERSION


@pytest.mark.parametrize("text", ['{"analyzer_version": 4, "headl', "[]", "", "no_headline"],
                         ids=["truncated", "non_object_root", "empty", "no_headline"])
def test_unreadable_cached_summary_is_recomputed(tmp_path, text):
    sj, cached = _summarised_run(tmp_path)
    if text == "no_headline":
        text = json.dumps({k: v for k, v in cached.items() if k != "headline"})
    sj.write_text(text)  # e.g. an interrupted earlier write
    df = summarize_experiment(tmp_path / "exp")
    assert df["seed"].tolist() == [1] and df["blame_gini"].isna().all()  # recomputed: no tone, no blame
    assert isinstance(json.loads(sj.read_text()), dict)


@pytest.mark.parametrize("raw", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_cached_summary_with_non_finite_number_is_recomputed(tmp_path, raw):
    # summarize_run writes non-finite values as null, so a cache holding one was not written by it.
    sj, cached = _summarised_run(tmp_path)
    cached["headline"]["parse_failures"] = "@"
    sj.write_text(json.dumps(cached).replace('"@"', raw))
    df = summarize_experiment(tmp_path / "exp")
    assert df["parse_failures"].tolist() == [0]  # recomputed, not the cached non-finite value
    assert json.loads(sj.read_text())["headline"]["parse_failures"] == 0


def test_summary_json_is_written_atomically(tmp_path, monkeypatch):
    """A failed write leaves no partial summary.json: the old one is removed before the tables
    are rewritten (so it cannot vouch for them), and the new one is put in place whole, last."""
    import os

    (tmp_path / "events.jsonl").write_text(json.dumps({"type": "run_start", "condition": "c", "seed": 1}) + "\n")
    summarize_run(tmp_path)
    sj = tmp_path / "metrics" / "summary.json"
    before = sj.read_text()
    real = os.replace

    def crash(src, dst, *a, **k):
        if Path(dst).name == "summary.json":
            raise OSError("interrupted before the new summary was in place")
        return real(src, dst, *a, **k)

    monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(OSError, match="interrupted"):
        summarize_run(tmp_path)
    assert not sj.exists()
    assert not [p.name for p in sj.parent.iterdir() if p.name.endswith(".tmp")]
    monkeypatch.setattr(os, "replace", real)
    summarize_run(tmp_path)
    assert sj.read_text() == before


def test_a_recompute_cut_short_while_writing_tables_is_redone(cached_exp, monkeypatch):
    """A table write that fails half way (an exception, a full disk) must not leave the old
    summary.json vouching for a damaged table: the next call summarises the run again."""
    import errno

    exp, run_dir, calls = cached_exp
    good = {p.name: p.read_bytes() for p in sorted((run_dir / "metrics").glob("*.csv"))}
    real = pd.DataFrame.to_csv
    seen = []

    def full_disk(self, path_or_buf=None, *a, **k):
        seen.append(1)
        if len(seen) == 5:  # conflict_support.csv
            if path_or_buf is not None:  # written in place: leave half a file, as a crash would
                Path(path_or_buf).write_text("day,loc")
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, path_or_buf, *a, **k)

    monkeypatch.setattr(pd.DataFrame, "to_csv", full_disk)
    df = summarize_experiment(exp, force=True)
    assert df["error"].str.contains("No space left").all()
    monkeypatch.setattr(pd.DataFrame, "to_csv", real)
    calls.clear()
    summarize_experiment(exp)
    assert calls == [run_dir]
    assert {p.name: p.read_bytes() for p in sorted((run_dir / "metrics").glob("*.csv"))} == good


def test_a_recompute_removes_its_own_leftover_temp_files(cached_exp):
    """A kill or power loss mid-write can leave `_write_text_atomic`'s temp files behind; the next
    recompute removes those (tables and summary.json) once older than TEMP_SWEEP_AGE_S, and
    nothing else in metrics/."""
    from llm_island.analysis.summary import TEMP_SWEEP_AGE_S

    exp, run_dir, _ = cached_exp
    metrics = run_dir / "metrics"
    stale = [metrics / "conflict_support.csv.0123456789abcdef0123456789abcdef.tmp",
             metrics / "summary.json.fedcba9876543210fedcba9876543210.tmp"]
    kept = [metrics / "notes.txt", metrics / "other.csv.0123456789abcdef0123456789abcdef.tmp",
            metrics / "network.csv.not-a-uuid.tmp", metrics / "network.csv.bak"]
    fresh = metrics / "blame.csv.00112233445566778899aabbccddeeff.tmp"  # another analyze, mid-write
    old = time.time() - TEMP_SWEEP_AGE_S - 5
    for path in stale + kept + [fresh]:
        path.write_text("x")
        if path is not fresh:
            os.utime(path, (old, old))
    summarize_experiment(exp, force=True)
    assert not any(p.exists() for p in stale)
    assert all(p.read_text() == "x" for p in kept)
    assert fresh.read_text() == "x"  # younger than TEMP_SWEEP_AGE_S: not ours to remove


def test_metrics_tables_are_written_atomically(cached_exp, monkeypatch):
    import os

    _, run_dir, _ = cached_exp
    table = run_dir / "metrics" / "conflict_support.csv"
    before = table.read_bytes()
    assert before.endswith(b"\n") and b"\r" not in before
    real = os.replace

    def crash(src, dst, *a, **k):
        if Path(dst).name == "conflict_support.csv":
            raise OSError("interrupted before the new table was in place")
        return real(src, dst, *a, **k)

    monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(OSError, match="interrupted"):
        summarize_run(run_dir)
    assert table.read_bytes() == before
    assert not [p.name for p in table.parent.iterdir() if p.name.endswith(".tmp")]


def test_fresh_summary_of_this_analyzer_is_reused(tmp_path):
    run = tmp_path / "exp" / "c" / "seed_1"
    run.mkdir(parents=True)
    (run / "events.jsonl").write_text(json.dumps({"type": "run_start", "condition": "c", "seed": 1}) + "\n")
    summarize_run(run)
    sj = run / "metrics" / "summary.json"
    cached = json.loads(sj.read_text())
    assert cached["analyzer_version"] == ANALYZER_VERSION
    cached["headline"]["blame_gini"] = 0.5
    sj.write_text(json.dumps(cached))
    assert summarize_experiment(tmp_path / "exp")["blame_gini"].tolist() == [0.5]


def test_summary_lists_each_shock_and_counts_failed_ones(tmp_path):
    rows = [{"type": "run_start", "condition": "c", "seed": 1},
            {"type": "shock", "shock_type": "betrayal", "day": 5, "tick": 32, "targets": [],
             "controls": [], "details": {"agent": "a0", "resource": "fund", "requested": 40,
                                         "taken": 0.0, "ok": False, "reason": "empty"}},
            {"type": "shock", "shock_type": "mugging", "day": 6, "tick": 40, "targets": ["a1"],
             "controls": ["a2"], "details": {"items": {"a1": "phone"}}}]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    s = summarize_run(tmp_path)
    assert s["shocks"] == [
        {"shock_type": "betrayal", "day": 5, "tick": 32, "n_targets": 0, "ok": False, "taken": 0.0},
        {"shock_type": "mugging", "day": 6, "tick": 40, "n_targets": 1, "ok": True}]
    assert s["headline"]["shocks_failed"] == 1


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("umask", [0o022, 0o027])
def test_summary_json_gets_the_umask_default_mode(tmp_path, umask):
    import os
    import stat

    (tmp_path / "events.jsonl").write_text(json.dumps({"type": "run_start", "condition": "c", "seed": 1}) + "\n")
    old = os.umask(umask)
    try:
        summarize_run(tmp_path)
    finally:
        os.umask(old)
    mode = stat.S_IMODE((tmp_path / "metrics" / "summary.json").stat().st_mode)
    assert mode == 0o666 & ~umask  # as a plain write gives, not mkstemp's 0600


def test_summary_json_refuses_non_finite_numbers(tmp_path, monkeypatch):
    # `_clean` turns NaN and inf into null, so summary.json is written with allow_nan=False: a
    # value that slipped past it fails the write instead of producing invalid JSON.
    from llm_island.analysis import summary as summary_mod

    (tmp_path / "events.jsonl").write_text(json.dumps({"type": "run_start", "condition": "c", "seed": 2}) + "\n")
    monkeypatch.setattr(summary_mod, "_clean", lambda v: {**v, "planted": float("inf")})
    with pytest.raises(ValueError, match="JSON compliant"):
        summary_mod.summarize_run(tmp_path)
    assert not (tmp_path / "metrics" / "summary.json").exists()  # where summarize_run writes it


def _bare_run(path, **start):
    path.mkdir(parents=True)
    (path / "events.jsonl").write_text(json.dumps({"type": "run_start", **start}) + "\n")


def test_summary_rows_name_experiment_and_run(tmp_path):
    for exp in ("rumour", "exclusion"):
        _bare_run(tmp_path / exp / "default" / "seed_1", experiment=exp, condition="default", seed=1)
    df = summarize_experiment(tmp_path)
    assert list(df.columns[:4]) == ["experiment", "run", "condition", "seed"]
    assert df["experiment"].tolist() == ["exclusion", "rumour"]
    assert df["run"].tolist() == ["exclusion/default/seed_1", "rumour/default/seed_1"]
    assert df["condition"].tolist() == ["default", "default"] and df["seed"].tolist() == [1, 1]
    assert pd.read_csv(tmp_path / "summary.csv").columns[:4].tolist() == ["experiment", "run", "condition", "seed"]


def test_summary_experiment_falls_back_to_directory_name(tmp_path):
    _bare_run(tmp_path / "town" / "default" / "seed_3", condition="default", seed=3)
    _bare_run(tmp_path / "flat", seed=4)  # one level deep: no grand-parent inside the analysed dir
    df = summarize_experiment(tmp_path).fillna({"experiment": ""})
    assert dict(zip(df["run"], df["experiment"])) == {"town/default/seed_3": "town", "flat": ""}


def test_summary_rows_sorted_deterministically(tmp_path):
    for exp, cond, seed in (("b", "x", 2), ("a", "y", 1), ("a", "x", 10), ("a", "x", 2)):
        _bare_run(tmp_path / exp / cond / f"seed_{seed}", experiment=exp, condition=cond, seed=seed)
    df = summarize_experiment(tmp_path)
    assert list(zip(df["experiment"], df["condition"], df["seed"])) == [
        ("a", "x", 2), ("a", "x", 10), ("a", "y", 1), ("b", "x", 2)]


def test_summary_empty_directory_has_new_header(tmp_path):
    df = summarize_experiment(tmp_path)
    header = ["experiment", "run", "condition", "seed", "run_end_reason", "ticks_completed", "config_sha", "error"]
    assert list(df.columns) == header
    assert (tmp_path / "summary.csv").read_text().strip() == ",".join(header)


def test_summary_empty_logged_experiment_uses_directory_name(tmp_path):
    _bare_run(tmp_path / "town" / "default" / "seed_1", experiment="", condition="default", seed=1)
    assert summarize_experiment(tmp_path)["experiment"].tolist() == ["town"]


def test_summary_depth_two_boundary_and_single_run(tmp_path, monkeypatch):
    _bare_run(tmp_path / "default" / "seed_1", condition="default", seed=1)
    df = summarize_experiment(tmp_path)  # exactly two levels below: grand-parent is the analysed dir
    assert df["experiment"].tolist() == [tmp_path.name] and df["run"].tolist() == ["default/seed_1"]
    monkeypatch.chdir(tmp_path / "default")
    df = summarize_experiment(".")  # `.` is resolved; one level below: no experiment name
    assert df["run"].tolist() == ["seed_1"] and df["experiment"].tolist() == [""]
    monkeypatch.chdir(tmp_path / "default" / "seed_1")
    df = summarize_experiment(".")  # a run directory analysed directly
    assert df["run"].tolist() == ["."] and df["experiment"].tolist() == [""]


# -- damaged logs, run status and stale configs -------------------------------------------------

_END = {"type": "run_end", "reason": "completed", "ticks_completed": 1}


@pytest.mark.parametrize("tail", ['{"type": "tick", "ti', '{"type": "ti\n', '{"type": "ti\n\n \n'],
                         ids=["no-newline", "newline", "trailing-blank-lines"])
def test_read_jsonl_skips_a_cut_short_last_line_with_a_warning(tmp_path, capsys, tail):
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps({"type": "a"}) + "\n\n" + json.dumps({"type": "b"}) + "\n" + tail)
    assert read_jsonl(path) == [{"type": "a"}, {"type": "b"}]
    err = capsys.readouterr().err
    assert err.startswith("warning: ") and f"{path} line 4" in err and err.count("\n") == 1


@pytest.mark.parametrize("bad", ["garbage", "[1, 2]", '{"x": NaN}', "\udcff"], ids=["garbage", "not-object", "nan", "utf8"])
def test_read_jsonl_refuses_a_bad_line_before_the_last_naming_file_and_line(tmp_path, bad):
    path = tmp_path / "measures.jsonl"
    raw = (json.dumps({"type": "a"}) + "\n" + bad + "\n" + json.dumps({"type": "b"}) + "\n").encode(
        "utf-8", "surrogateescape")
    path.write_bytes(raw)
    with pytest.raises(ValueError, match=rf"^{re.escape(str(path))} line 2: ") as info:
        read_jsonl(path)
    assert not isinstance(info.value, json.JSONDecodeError)


def test_read_jsonl_of_good_files_is_unchanged(tmp_path, capsys):
    path = tmp_path / "x.jsonl"
    assert read_jsonl(path) == []  # missing
    path.write_text("")
    assert read_jsonl(path) == []
    path.write_text('{"a": 1}\n{"b": [1, 2.5, null, "\u00e9"]}')  # whole last line, no newline
    assert read_jsonl(path) == [{"a": 1}, {"b": [1, 2.5, None, "\u00e9"]}]
    assert capsys.readouterr().err == ""


def test_summarize_run_with_a_truncated_last_event(smoke_run, tmp_path):
    run_dir = tmp_path / "run"
    shutil.copytree(smoke_run[1], run_dir)
    events = run_dir / "events.jsonl"
    events.write_bytes(events.read_bytes()[:-25])  # the run_end line cut short mid-write
    cut, whole = summarize_run(run_dir)["headline"], summarize_run(smoke_run[1])["headline"]
    assert cut.pop("cut_off_calls") is None and whole.pop("cut_off_calls") == 0  # no run_end: unknown
    assert cut == whole


def _config(days=1, seeds=(1,), **extra):
    return {"name": "town", "days": days, "seeds": list(seeds), "population": {"size": 4}, **extra}


def test_summary_reports_run_status_and_isolates_a_broken_run(smoke_dict, tmp_path, capsys):
    exp = tmp_path / "town"
    write_run(exp / "default" / "seed_1", seed=1, end=_END, config=_valid(smoke_dict, [1, 2]))
    write_run(exp / "default" / "seed_2", seed=2, config=_valid(smoke_dict, [1, 2, 6]),  # seed 6 never ran
              end={"type": "run_end", "reason": "interrupted", "ticks_completed": 0, "error": "interrupted (SIGINT)"})
    write_run(exp / "default" / "seed_3", seed=3, config=_valid(smoke_dict, [3]))  # killed: no run_end
    write_run(exp / "default" / "seed_4", seed=4, end=_END, config=_valid(smoke_dict, [1, 2]),
              measures='{"type": "measure"}\ngarbage\n{"type": "measure"}\n')
    write_run(exp / "default" / "seed_5", seed=5, end=_END,
              config={**_valid(smoke_dict, [1]), "days": smoke_dict["days"] + 1})  # an edited config
    write_run(exp / "other" / "seed_1", condition="other", seed=1, tail='{"type": "run_e')  # cut short; no config
    df = summarize_experiment(exp, force=True)
    assert (exp / "summary.csv").exists()
    assert list(df.columns[-4:]) == list(RUN_COLUMNS)
    csv = pd.read_csv(exp / "summary.csv", dtype=str, keep_default_na=False)  # the text as written
    rows = {r["run"]: r for r in csv.to_dict("records")}
    assert {k: r["run_end_reason"] for k, r in rows.items()} == {
        "default/seed_1": "completed", "default/seed_2": "interrupted", "default/seed_3": "missing",
        "default/seed_4": "completed", "default/seed_5": "completed", "other/seed_1": "missing"}
    assert {k: r["ticks_completed"] for k, r in rows.items()} == {
        "default/seed_1": "1", "default/seed_2": "0", "default/seed_3": "", "default/seed_4": "1",
        "default/seed_5": "1", "other/seed_1": ""}
    sha = {k: r["config_sha"] for k, r in rows.items()}
    assert re.fullmatch(r"[0-9a-f]{12}", sha["default/seed_1"])
    assert sha["default/seed_1"] == sha["default/seed_2"] == sha["default/seed_3"] == sha["default/seed_4"]
    assert sha["default/seed_5"] != sha["default/seed_1"] and sha["other/seed_1"] == ""
    broken = rows["default/seed_4"]
    assert broken["condition"] == "default" and broken["seed"] == "4" and broken["blame_gini"] == ""
    assert broken["error"].startswith("ValueError: ") and f"{exp / 'default' / 'seed_4' / 'measures.jsonl'} line 2" in broken["error"]
    assert all(r["error"] == "" for k, r in rows.items() if k != "default/seed_4")
    assert rows["default/seed_1"]["unrated_utterances"] == "0" and rows["default/seed_1"]["parse_failures"] == "0"
    assert "parse_failures" in df.columns and str(df["parse_failures"].dtype) == "Int64"  # no 0.0 for a failed row
    assert f"{exp / 'other' / 'seed_1' / 'events.jsonl'} line 3" in capsys.readouterr().err
    assert experiment_warnings(df) == [
        "warning: run default/seed_4 could not be summarised: " + broken["error"],
        ("warning: 3 of 6 runs did not complete: 1 interrupted (default/seed_2), "
         "2 missing (default/seed_3, other/seed_1)"),
        (f"warning: condition default has runs from 2 different configs (config_sha {sha['default/seed_1']}, "
         f"{sha['default/seed_5']}); rerun or move the stale runs"),
        "warning: condition default: no run for seed(s) [6] named in its runs' saved configs (seeds [1, 2, 3, 6])",
    ]


def test_summary_status_of_an_unreadable_run(tmp_path):
    (tmp_path / "town" / "default" / "seed_1" / "events.jsonl").mkdir(parents=True)  # cannot be read
    df = summarize_experiment(tmp_path / "town")
    assert df["run_end_reason"].tolist() == ["unreadable"] and df["error"].str.startswith("IsADirectoryError").all()
    assert df["condition"].tolist() == ["default"] and df["seed"].tolist() == [1]


def test_summary_column_order_is_unchanged(smoke_run, tmp_path):
    """The new columns come after every existing one, whichever row comes first."""
    exp = tmp_path / "exp"
    shutil.copytree(smoke_run[1], exp / "b" / "seed_1")
    headline = list(summarize_run(exp / "b" / "seed_1")["headline"])
    base = ["experiment", "run", "condition", "seed"]
    assert list(summarize_experiment(exp, force=True).columns) == base + headline + list(RUN_COLUMNS)
    write_run(exp / "a" / "seed_1", condition="a", end=_END, measures="garbage\n{}\n")  # fails; sorted first
    df = summarize_experiment(exp, force=True)
    assert df["condition"].tolist() == ["a", "default"] and df["error"].iloc[0]
    assert list(df.columns) == base + headline + list(RUN_COLUMNS)


def test_summary_column_order_follows_the_sorted_rows_as_before(smoke_run, tmp_path):
    """Headline keys are taken in the order of the sorted rows, as staging did, not in directory
    order: a run without graph snapshots sorted first puts the net_* keys after its own."""
    exp = tmp_path / "exp"
    shutil.copytree(smoke_run[1], exp / "default" / "seed_1")  # logged seed 1, net_* keys
    write_run(exp / "default" / "zz", experiment="smoke", seed=0,  # sorted first, listed last
              end={"type": "run_end", "reason": "error", "ticks_completed": 0, "error": "X: y"})
    df = summarize_experiment(exp, force=True)
    assert df["run"].tolist() == ["default/zz", "default/seed_1"]
    bare = summarize_run(exp / "default" / "zz")["headline"]
    full = summarize_run(exp / "default" / "seed_1")["headline"]
    staging = list(pd.DataFrame([{"experiment": 0, "run": 0, "condition": 0, "seed": 0, **h} for h in (bare, full)]).columns)
    assert list(df.columns) == staging + list(RUN_COLUMNS)
    assert list(df.columns).index("blame_gini") < list(df.columns).index("net_first_density")


def test_viz_and_analysis_read_json_lines_with_one_helper():
    from llm_island.analysis import load
    from llm_island.viz import digest

    assert digest._loads is load.strict_loads and digest._record is load.parse_record


def test_config_sha_ignores_seeds_and_follows_edits(smoke_dict, tmp_path, monkeypatch):
    """Equal for every run of one config, whether its seeds come from the config or `--seed`
    (`seeds=`); different once the config is edited. Runs stop at once (no simulation)."""
    from llm_island.sim import runner

    def boom(*a, **k):
        raise RuntimeError("stop")

    monkeypatch.setattr(runner, "build_clients", boom)
    smoke_dict["seeds"] = [1, 2]
    runs = run_experiment(ExperimentConfig.model_validate(smoke_dict), tmp_path)
    runs += run_experiment(ExperimentConfig.model_validate(smoke_dict), tmp_path, seeds=[3])
    smoke_dict["seeds"] = [4, 5]  # more seeds: the same configuration
    runs += run_experiment(ExperimentConfig.model_validate(smoke_dict), tmp_path, seeds=[4])
    smoke_dict["days"] = 3
    runs += run_experiment(ExperimentConfig.model_validate(smoke_dict), tmp_path, seeds=[6])
    shas = [config_sha(d) for d in runs]
    assert len(set(shas[:4])) == 1 and shas[4] != shas[0] and re.fullmatch(r"[0-9a-f]{12}", shas[0])
    df = summarize_experiment(tmp_path / "smoke")
    assert df["config_sha"].tolist() == shas and set(df["run_end_reason"]) == {"error"}
    (runs[0] / "config.resolved.yaml").write_text("[unclosed")
    (runs[1] / "config.resolved.yaml").unlink()
    assert config_sha(runs[0]) == config_sha(runs[1]) == ""


# -- the summary cache, one-pass conflict/support rates, run_start from the first line --------


def _old_conflict_support_rates(tone_df):
    """conflict_support_rates as it was before it went one pass (staging 2ac429e): the reference."""
    from llm_island.analysis.dynamics import SUPPORT_LABELS, _truthy, dyadic_escalation

    def rates(df):
        n = len(df)
        hostile = int((df["label"] == "hostile").sum())
        negative = int((pd.to_numeric(df["valence"], errors="coerce") < 0).sum())
        supportive = sum(1 for label, offer in zip(df["label"], df["support_offer"], strict=True)
                         if label in SUPPORT_LABELS or _truthy(offer))
        return {"n_utterances": n, "hostile_rate": hostile / n if n else None,
                "negative_rate": negative / n if n else None,
                "supportive_rate": supportive / n if n else None,
                "escalation": dyadic_escalation(df)}

    cols = ["day", "location_id", "n_utterances", "hostile_rate", "negative_rate",
            "supportive_rate", "escalation"]
    rows = []
    if not tone_df.empty:
        for day, g in tone_df.groupby("day"):
            rows.append({"day": int(day), "location_id": "ALL", **rates(g)})
            for loc, gl in g.groupby("location_id"):
                rows.append({"day": int(day), "location_id": loc, **rates(gl)})
    return pd.DataFrame(rows, columns=cols)


def _random_tone(n, days, locations, seed=0, n_agents=6):
    """Utterances over several days and locations, out of order, with ties in tick, missing
    valences and locations, support offers and listener lists of every length."""
    rng = np.random.default_rng(seed)
    agents = [f"a{i}" for i in range(n_agents)]
    labels = ["hostile", "warm", "supportive", "neutral", "dismissive"]
    rows = []
    for k in range(n):
        speaker = agents[rng.integers(len(agents))]
        others = [a for a in agents if a != speaker]
        listeners = [others[i] for i in rng.permutation(len(others))[:rng.integers(0, 4)]]
        valence = float("nan") if rng.random() < 0.1 else float(rng.integers(-2, 3))
        loc = None if rng.random() < 0.05 else locations[rng.integers(len(locations))]
        tick = int(rng.integers(0, 40))
        rows.append({"conversation_id": f"c{rng.integers(5)}", "tick": tick, "day": days[tick % len(days)],
                     "location_id": loc, "speaker_id": speaker, "listeners": listeners,
                     "label": labels[rng.integers(len(labels))], "valence": valence,
                     "support_offer": bool(rng.random() < 0.2), "turn": k % 7})
    return _tone(rows)


@pytest.mark.parametrize("case", ["days_and_locations", "one_location", "one_row", "empty"])
def test_one_pass_conflict_support_rates_equal_the_old_ones(case):
    tone = {"days_and_locations": lambda: _random_tone(400, [1, 2, 3, 5], ["park", "cafe", "home_1", "work"]),
            "one_location": lambda: _random_tone(150, [1, 2], ["park"], seed=1),
            "one_row": lambda: _random_tone(1, [4], ["park"], seed=2),
            "empty": lambda: _tone([]).iloc[0:0]}[case]()
    new, old = conflict_support_rates(tone), _old_conflict_support_rates(tone)
    pd.testing.assert_frame_equal(new, old)
    assert new.to_csv(index=False) == old.to_csv(index=False)
    if case == "days_and_locations":
        assert len(new) > 12 and new["escalation"].notna().any()


def test_contagion_partners_grouped_by_position_give_the_old_results():
    """Golden values from staging 2ac429e, which grouped conversations with a frame per group.
    Within 1e-12: the null's mean moves in its last digit with the number of BLAS threads."""
    tone = _random_tone(120, [1, 2, 3, 4, 5], ["park", "cafe"], seed=3, n_agents=14)
    rng = np.random.default_rng(5)
    m = pd.DataFrame([{"agent_id": f"a{i}", "day": d, "instrument": "esm_affect", "score_name": "negative_affect",
                       "value": float(rng.uniform(1, 7))} for d in range(1, 7) for i in range(14)])
    assert emotional_contagion(m, tone, n_perm=200, seed=1) == pytest.approx({
        "r": -0.023582141147435107, "null_mean": -0.04744144349843083, "p": 1.0, "n_pairs": 70}, rel=1e-12, abs=0)
    assert emotional_contagion(*_contagion_data(4), n_perm=100, seed=7) == pytest.approx({
        "r": 0.015911652474408608, "null_mean": -0.00870025231204647, "p": 0.7722772277227723, "n_pairs": 180},
        rel=1e-12, abs=0)


def _counting_summarize_run(monkeypatch):
    from llm_island.analysis import summary as summary_mod

    calls = []
    real = summary_mod.summarize_run

    def counting(run_dir):
        calls.append(Path(run_dir))
        return real(run_dir)

    monkeypatch.setattr(summary_mod, "summarize_run", counting)
    return calls


@pytest.fixture(scope="module")
def _summarised_exp(tmp_path_factory):
    """A small run with every input file, summarised."""
    exp = tmp_path_factory.mktemp("summarised") / "exp"
    run_dir = write_run(exp / "default" / "seed_1", end=_END, config=_config(), measures="")
    for name, data in (("assignment.json", {"a0": "x", "a1": "y"}), ("structure.json", {}), ("personas.json", [])):
        (run_dir / name).write_text(json.dumps(data))
    utterance = {"conversation_id": "c0", "tick": 0, "day": 1, "location_id": "l", "speaker_id": "a0",
                 "listeners": ["a1"], "label": "warm", "valence": 1}
    (run_dir / "tone.jsonl").write_text(json.dumps(utterance) + "\n")
    (run_dir / "resources.jsonl").write_text("")
    (run_dir / "graph").mkdir()
    for day in (1, 2):
        snapshot = {"nodes": ["a0", "a1"], "edges": [{"source": "a0", "target": "a1", "affinity": 0.5}]}
        (run_dir / "graph" / f"day_{day:02d}.json").write_text(json.dumps(snapshot))
    summarize_experiment(exp)
    return exp


@pytest.fixture
def cached_exp(_summarised_exp, tmp_path, monkeypatch):
    """An experiment of one smoke run with a current summary (copied with its mtimes, so the
    cache holds); summarize_run calls are counted."""
    exp = tmp_path / "exp"
    shutil.copytree(_summarised_exp, exp)
    return exp, exp / "default" / "seed_1", _counting_summarize_run(monkeypatch)


def _metrics_state(run_dir):
    return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in sorted((run_dir / "metrics").iterdir())}


def test_summary_cache_is_reused_without_rewriting_metrics(cached_exp):
    exp, run_dir, calls = cached_exp
    before, text = _metrics_state(run_dir), (exp / "summary.csv").read_text()
    df = summarize_experiment(exp)
    assert calls == [] and _metrics_state(run_dir) == before
    assert (exp / "summary.csv").read_text() == text and df["error"].tolist() == [""]
    summarize_experiment(exp, force=True)
    assert calls == [run_dir] and (exp / "summary.csv").read_text() == text


def _append_newline(path):
    st = path.stat()
    with path.open("a") as f:
        f.write("\n")  # still valid JSON, YAML or JSON lines
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))  # the same mtime: only the size tells


INPUTS = ["events.jsonl", "measures.jsonl", "tone.jsonl", "resources.jsonl", "structure.json",
          "personas.json", "assignment.json", "config.resolved.yaml", "graph/day_01.json"]


@pytest.mark.parametrize("name", INPUTS)
def test_summary_cache_notices_each_input_file(cached_exp, name):
    exp, run_dir, calls = cached_exp
    path = run_dir / name
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns - 1_000_000_000))  # touched (not into the future)
    summarize_experiment(exp)
    assert calls == [run_dir]
    summarize_experiment(exp)
    assert calls == [run_dir]  # then fresh again
    _append_newline(path)  # edited, its mtime kept
    summarize_experiment(exp)
    assert calls == [run_dir, run_dir]


@pytest.mark.parametrize("change", ["new_snapshot", "removed_snapshot", "new_log", "removed_log",
                                    "missing_metrics_csv"])
def test_summary_cache_notices_files_that_come_and_go(cached_exp, change):
    exp, run_dir, calls = cached_exp
    if change == "new_snapshot":
        shutil.copy(run_dir / "graph" / "day_02.json", run_dir / "graph" / "day_03.json")
    elif change == "removed_snapshot":
        (run_dir / "graph" / "day_02.json").unlink()
    elif change == "new_log":
        (run_dir / "resources.jsonl").rename(run_dir / "kept")
        summarize_experiment(exp)
        calls.clear()
        (run_dir / "kept").rename(run_dir / "resources.jsonl")
    elif change == "removed_log":
        (run_dir / "tone.jsonl").unlink()
    else:
        (run_dir / "metrics" / "network.csv").unlink()
    summarize_experiment(exp)
    assert calls == [run_dir]
    assert (run_dir / "metrics" / "network.csv").exists()


def test_staging_summary_without_fingerprint_is_recomputed_once(cached_exp):
    from llm_island.analysis.summary import CACHE_KEY

    exp, run_dir, calls = cached_exp
    sj = run_dir / "metrics" / "summary.json"
    current = json.loads(sj.read_text())
    staging = {k: v for k, v in current.items() if k != CACHE_KEY}
    sj.write_text(json.dumps(staging, indent=2, sort_keys=True))  # as staging wrote it
    summarize_experiment(exp)
    assert calls == [run_dir] and json.loads(sj.read_text()) == current
    summarize_experiment(exp)
    assert calls == [run_dir]


@pytest.mark.parametrize("change", [
    lambda c: {**c, "inputs": "x"}, lambda c: {k: v for k, v in c.items() if k != "inputs"},
    lambda c: {**c, "headline_keys": c["headline_keys"][1:]},
    lambda c: {**c, "headline_keys": c["headline_keys"][1:] + c["headline_keys"][:1] * 2},
    lambda c: {**c, "warnings": [["events.jsonl", True, "x"]]}, lambda c: {**c, "warnings": None},
    lambda c: list(c), lambda c: None,
    lambda c: {**c, "headline_keys": [[k] for k in c["headline_keys"]]},
    lambda c: {**c, "headline_keys": {k: 1 for k in c["headline_keys"]}},
    lambda c: {**c, "inputs": {**c["inputs"], "events.jsonl": {"a": 1}}},
    lambda c: {**c, "inputs": [[k, v] for k, v in c["inputs"].items()]},
    lambda c: {**c, "warnings": [[["events.jsonl"], 1, "x"]]},
    lambda c: {**c, "warnings": [{"events.jsonl": 1}]},
], ids=["inputs", "no_inputs", "key_missing", "key_twice", "warning", "no_warnings", "list", "null",
        "keys_unhashable", "keys_mapping", "input_unhashable", "inputs_list", "warning_name_list", "warning_mapping"])
def test_summary_with_a_malformed_fingerprint_is_recomputed(cached_exp, change):
    from llm_island.analysis.summary import CACHE_KEY

    exp, run_dir, calls = cached_exp
    sj = run_dir / "metrics" / "summary.json"
    cached = json.loads(sj.read_text())
    sj.write_text(json.dumps({**cached, CACHE_KEY: change(cached[CACHE_KEY])}))
    df = summarize_experiment(exp)
    assert calls == [run_dir] and df["error"].tolist() == [""]
    summarize_experiment(exp)
    assert calls == [run_dir]  # the recompute wrote a sound cache


def test_summary_cache_survives_an_events_log_dated_in_the_future(cached_exp):
    """Clock skew (a log copied from a machine whose clock runs ahead): the fingerprint holds
    events.jsonl's size and mtime, so the summary is reused, not recomputed on every call."""
    exp, run_dir, calls = cached_exp
    ev = run_dir / "events.jsonl"
    future = ev.stat().st_mtime_ns + 3600 * 10**9
    os.utime(ev, ns=(future, future))
    summarize_experiment(exp)
    assert calls == [run_dir]  # changed: summarised once
    summarize_experiment(exp)
    summarize_experiment(exp)
    assert calls == [run_dir]


def test_a_reuse_check_that_raises_means_recompute(cached_exp, monkeypatch):
    from llm_island.analysis import summary as summary_mod

    _, run_dir, calls = cached_exp

    def broken(run_dir):
        raise RuntimeError("cannot fingerprint")

    monkeypatch.setattr(summary_mod, "input_fingerprint", broken)
    with pytest.raises(RuntimeError):  # summarize_run fingerprints too: the run's error, not the check's
        summary_mod._cached_or_new_summary(run_dir, False)
    assert calls == [run_dir]


def test_summary_cache_replays_the_cut_short_warnings(tmp_path, capsys, monkeypatch):
    exp = tmp_path / "town"
    write_run(exp / "default" / "seed_1", end=_END, tail='{"type": "x', measures='{"type": "measure"}\n{"ty')
    write_run(exp / "default" / "seed_2", seed=2, end=_END)
    summarize_experiment(exp)
    first = capsys.readouterr().err
    assert first.count("skipped as cut short") == 2 and "line 4" in first and "measures.jsonl line 2" in first
    text = (exp / "summary.csv").read_text()
    calls = _counting_summarize_run(monkeypatch)
    summarize_experiment(exp)
    assert calls == [] and capsys.readouterr().err == first
    assert (exp / "summary.csv").read_text() == text


def test_summary_status_columns_are_not_cached(tmp_path, monkeypatch):
    """A run resumed or cut short after it was summarised is reported as it is now: config_sha
    and run_end come from the files each time, even with a cached summary."""
    from llm_island.analysis.summary import CACHE_KEY, input_fingerprint

    run_dir = write_run(tmp_path / "town" / "default" / "seed_1", end=_END, config=_config())
    assert summarize_experiment(tmp_path / "town")["run_end_reason"].tolist() == ["completed"]
    events = run_dir / "events.jsonl"
    events.write_text("\n".join(events.read_text().splitlines()[:-1]) + "\n")
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(_config(days=2)))
    sj = run_dir / "metrics" / "summary.json"
    cached = json.loads(sj.read_text())
    cached[CACHE_KEY]["inputs"] = input_fingerprint(run_dir)  # as if the cache were still fresh
    sj.write_text(json.dumps(cached))
    calls = _counting_summarize_run(monkeypatch)
    df = summarize_experiment(tmp_path / "town")
    assert calls == [] and df["run_end_reason"].tolist() == ["missing"]
    assert df["config_sha"].tolist() == [config_sha(run_dir)] != [""]


class _CountingPath(type(Path())):
    """A path whose binary reads count the bytes taken from the file."""

    read = 0

    def open(self, mode="r", *args, **kwargs):
        f = super().open("rb", buffering=0)
        outer = self

        class Raw(io.RawIOBase):
            def readable(self):
                return True

            def readinto(self, b):
                k = f.readinto(b)
                _CountingPath.read += k
                return k

            def close(self):
                f.close()
                super().close()

        assert mode == "rb", outer
        return io.BufferedReader(Raw())


def test_run_start_is_read_from_the_first_line(tmp_path):
    from llm_island.analysis.summary import _run_start

    start = {"type": "run_start", "condition": "c", "seed": 3, "experiment": "town"}
    ev = tmp_path / "events.jsonl"
    filler = json.dumps({"type": "tick", "pad": "x" * 1000}) + "\n"
    ev.write_text("\n" + json.dumps(start) + "\n" + filler * 2000)  # about 2 MB
    _CountingPath.read = 0
    assert _run_start(_CountingPath(ev)) == start
    assert _CountingPath.read <= 256 * 1024  # one buffer, not the 2 MB


@pytest.mark.parametrize("first", ["{oops", '{"type": "tick", "tick": 0}', "[1, 2]", '{"type": "run_start", "x": NaN}'],
                         ids=["garbage", "another_record", "not_an_object", "nan"])
def test_run_start_falls_back_to_a_scan(tmp_path, first):
    from llm_island.analysis.summary import _run_start

    start = {"type": "run_start", "condition": "c", "seed": 3}
    ev = tmp_path / "events.jsonl"
    ev.write_text(first + "\n" + json.dumps({"type": "tick"}) + "\n" + json.dumps(start) + "\n")
    got = _run_start(ev)
    if first.endswith("NaN}"):  # json.loads takes NaN, as staging's scan did
        assert got["type"] == "run_start" and math.isnan(got["x"])
    else:
        assert got == start
    assert _run_start(tmp_path / "missing.jsonl") == {}


# -- edge inputs: planned runs never started, unrated tone, no talk, int columns -----------------


def _stopped_runs(monkeypatch):
    """Make `run_experiment` stop each run at once (no simulation), after it has written its
    run_start and config.resolved.yaml."""
    from llm_island.sim import runner

    def boom(*a, **k):
        raise RuntimeError("stop")

    monkeypatch.setattr(runner, "build_clients", boom)


def _valid(smoke_dict, seeds):
    """A config that validates (the smoke config) with these `seeds`, as config.resolved.yaml."""
    return {**smoke_dict, "seeds": list(seeds)}


def test_a_planned_seed_without_a_run_warns(smoke_dict, tmp_path):
    exp = tmp_path / "town"
    for seed in (1, 2):
        write_run(exp / "default" / f"seed_{seed}", seed=seed, end=_END, config=_valid(smoke_dict, [1, 2, 3]))
    write_run(exp / "other" / "seed_1", condition="other", seed=1, end=_END, config=_valid(smoke_dict, [1]))
    df = summarize_experiment(exp)
    warning = "warning: condition default: no run for seed(s) [3] named in its runs' saved configs (seeds [1, 2, 3])"
    assert experiment_warnings(df) == [warning]
    assert experiment_warnings(df, exp) == [warning]  # the old signature still works
    plain = pd.DataFrame(df.to_dict("records"))  # a frame without what summarize_experiment recorded
    assert experiment_warnings(plain) == [] and experiment_warnings(plain, exp) == [warning]
    assert pd.read_csv(exp / "summary.csv")["run"].tolist() == ["default/seed_1", "default/seed_2", "other/seed_1"]


def test_missing_seeds_are_taken_over_the_union_of_a_conditions_configs(smoke_dict, tmp_path):
    exp = tmp_path / "town"
    write_run(exp / "default" / "seed_2", seed=2, end=_END, config=_valid(smoke_dict, [1, 2]))
    write_run(exp / "default" / "seed_5", seed=5, end=_END, config=_valid(smoke_dict, [4, 5, 10]))
    for name in ("a", "b"):
        write_run(exp / name / "seed_1", experiment="other", condition="default", seed=1, end=_END,
                  config=_valid(smoke_dict, [1, 9]))
    df = summarize_experiment(exp)
    assert experiment_warnings(df) == [
        "warning: condition other/default: no run for seed(s) [9] named in its runs' saved configs (seeds [1, 9])",
        "warning: condition town/default: no run for seed(s) [1, 4, 10] named in its runs' saved configs (seeds [1, 2, 4, 5, 10])"]


def test_no_missing_seed_warning_for_a_complete_experiment(smoke_dict, tmp_path):
    exp = tmp_path / "town"
    for seed in (1, 2, 3):
        write_run(exp / "default" / f"seed_{seed}", seed=seed, end=_END, config=_valid(smoke_dict, [1, 2, 3]))
    df = summarize_experiment(exp)
    assert experiment_warnings(df) == []


def test_unreadable_or_invalid_configs_are_skipped_for_missing_seeds(smoke_dict, tmp_path):
    exp = tmp_path / "town"
    write_run(exp / "default" / "seed_1", seed=1, end=_END, config=_valid(smoke_dict, [1]))
    write_run(exp / "default" / "seed_2", seed=2, end=_END)
    (exp / "default" / "seed_2" / "config.resolved.yaml").write_text("[unclosed")
    write_run(exp / "default" / "seed_3", seed=3, end=_END, config=_config(seeds=[1, 2, 3, 4, 5]))  # invalid
    write_run(exp / "default" / "seed_4", seed=4, end=_END)  # no config at all
    write_run(exp / "default" / "seed_5", seed=5, end=_END, config=_valid(smoke_dict, [5, 6]))
    (exp / "default" / "seed_5" / "config.resolved.yaml").write_text("- not\n- a mapping\n")
    df = summarize_experiment(exp)
    assert not [w for w in experiment_warnings(df) if "no run for seed" in w]


def test_a_seed_logged_oddly_counts_as_no_seed(smoke_dict, tmp_path):
    exp = tmp_path / "town"
    write_run(exp / "default" / "seed_1", seed=1, end=_END, config=_valid(smoke_dict, [1, 2]))
    for name, seed in (("odd_str", "2"), ("odd_bool", True), ("odd_list", [2]), ("odd_float", 2.5)):
        write_run(exp / "default" / name, seed=seed, end=_END, config=_valid(smoke_dict, [1, 2]))
    df = summarize_experiment(exp)
    assert experiment_warnings(df) == [
        "warning: condition default: no run for seed(s) [2] named in its runs' saved configs (seeds [1, 2])"]


def test_a_seed_rerun_records_every_seed_and_warns_only_when_others_are_missing(smoke_dict, tmp_path, monkeypatch):
    """`--seed` (`seeds=`) runs the seeds given but config.resolved.yaml keeps the config's full
    `seeds`: rerunning one seed of a complete experiment gives no warning; one seed run on its own
    is reported as missing the others."""
    _stopped_runs(monkeypatch)
    smoke_dict["seeds"] = [1, 2, 3]
    cfg = ExperimentConfig.model_validate(smoke_dict)
    run_experiment(cfg, tmp_path / "full")
    rerun = run_experiment(cfg, tmp_path / "full", seeds=[2])
    assert yaml.safe_load((rerun[0] / "config.resolved.yaml").read_text())["seeds"] == [1, 2, 3]
    exp = tmp_path / "full" / "smoke"
    assert not [w for w in experiment_warnings(summarize_experiment(exp)) if "no run for seed" in w]
    run_experiment(cfg, tmp_path / "one", seeds=[2])
    exp = tmp_path / "one" / "smoke"
    assert [w for w in experiment_warnings(summarize_experiment(exp)) if "no run for seed" in w] == [
        "warning: condition default: no run for seed(s) [1, 3] named in its runs' saved configs (seeds [1, 2, 3])"]


def test_cli_analyze_warns_about_a_missing_seed_with_exit_code_unchanged(smoke_dict, tmp_path):
    from click.testing import CliRunner

    from llm_island.cli import main

    exp = tmp_path / "town"
    for seed in (1, 3):
        write_run(exp / "default" / f"seed_{seed}", seed=seed, end=_END, config=_valid(smoke_dict, [1, 2, 3]))
    result = CliRunner().invoke(main, ["analyze", str(exp)])
    assert result.exit_code == 0
    assert result.stderr == "warning: condition default: no run for seed(s) [2] named in its runs' saved configs (seeds [1, 2, 3])\n"


def _write_tone_run(run_dir: Path, utterances, failures=(), *, assignment=("a0", "a1")) -> Path:
    """A run of one conversation `c0` (day 1, tick 0, at `l`) whose utterances are
    (speaker, label, valence, extra tone fields) in turn order, with a tone row for each turn
    and the `parse_failure` events `failures`."""
    run_dir.mkdir(parents=True, exist_ok=True)
    people = sorted({s for s, *_ in utterances} | set(assignment))
    conv = {"type": "conversation", "id": "c0", "day": 1, "tick": 0, "location_id": "l", "participant_ids": people,
            "ended_by": "max_turns",
            "utterances": [{"speaker_id": s, "text": f"t{i}", "turn": i} for i, (s, *_) in enumerate(utterances)]}
    events = [{"type": "run_start", "condition": "c", "seed": 1},
              {"type": "tick", "tick": 0, "day": 1, "time": "Day 1, 07:00", "locations": {p: "l" for p in people}},
              conv, *failures]
    (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    rows = []
    for i, (s, label, valence, *extra) in enumerate(utterances):
        rows.append({"conversation_id": "c0", "tick": 0, "day": 1, "location_id": "l", "speaker": s,
                     "listeners": [p for p in people if p != s], "turn": i, "speaker_id": s, "label": label,
                     "valence": valence, "blame": None, "gossip_about": None, "exclusion": False,
                     "support_offer": False, "mentions": [], "rumour_ids": [], **(extra[0] if extra else {})})
    (run_dir / "tone.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run_dir / "assignment.json").write_text(json.dumps({a: {} for a in assignment}))
    return run_dir


def _tone_failure(partial, turns=None, cid="c0"):
    f = {"type": "parse_failure", "purpose": "tone", "tick": 0, "day": 1, "conversation_id": cid, "partial": partial}
    return {**f, "unrated_turns": turns} if turns is not None else f


def test_unrated_tone_turns_reads_the_tone_parse_failures():
    from llm_island.analysis.load import unrated_tone_turns

    unrated = unrated_tone_turns([
        _tone_failure(True, [1, 3]), _tone_failure(False, cid="c9"),
        {"type": "parse_failure", "purpose": "intent", "conversation_id": "c5", "partial": False},
        {"type": "parse_failure", "purpose": "tone", "conversation_id": ["c1"], "partial": True, "unrated_turns": [0]},
        _tone_failure(True, [[0], "x"], cid="c2"), _tone_failure("yes", [0], cid="c3"),
        {"type": "conversation", "id": "c0"}])
    assert ("c0", 1) in unrated and ("c0", 3) in unrated and ("c0", 2) not in unrated
    assert ("c9", 0) in unrated and ("c9", 7) in unrated and ("c5", 0) not in unrated
    assert ("c2", "x") in unrated and ("c2", 0) not in unrated
    assert ("c3", 5) in unrated  # partial not `true`: every turn, as the viewer reads it
    assert (["c0"], 1) not in unrated and ("c0", [1]) not in unrated  # unhashable: never unrated


@pytest.mark.parametrize("failures", [
    [_tone_failure(True, [1])], [_tone_failure(False)], [_tone_failure(True, [0, 2]), _tone_failure(True, [3])], []],
    ids=["partial", "total", "two_partial", "none"])
def test_analysis_and_viewer_find_the_same_unrated_turns(tmp_path, failures):
    from llm_island.viz.digest import build_digest
    from llm_island.viz.digest import load_run as viz_load_run

    utts = [("a0", "hostile", -2), ("a1", "neutral", 0), ("a0", "warm", 2), ("a1", "neutral", 0)]
    run_dir = _write_tone_run(tmp_path / "r", utts, failures)
    shown = [u["tone"] for u in build_digest(viz_load_run(run_dir))["conversations"][0]["u"]]
    run = load_run(run_dir)
    rated_turns = set(run.rated_tone["turn"])
    assert [i in rated_turns for i in range(4)] == [t is not None for t in shown]
    assert run.unrated_utterances == shown.count(None) and len(run.tone) == 4


def test_unrated_rows_are_left_out_of_the_rates_escalation_and_blame(tmp_path):
    # a0 and a1 alternate; turns 1, 4 and 7 are the sim's neutral fallbacks (turn 4 blames a0)
    vals = [-2, 0, -1, 1, 0, 2, -2, 0, -1]
    unrated = {1, 4, 7}
    utts = [(["a0", "a1"][i % 2], {-2: "hostile", -1: "dismissive", 0: "neutral", 1: "warm", 2: "supportive"}[v], v,
             {"blame": "a0"} if i == 4 else ({"blame": "a1"} if i == 2 else {}))
            for i, v in enumerate(vals)]
    run_dir = _write_tone_run(tmp_path / "r", utts, [_tone_failure(True, sorted(unrated))])
    s = summarize_run(run_dir)
    h = s["headline"]
    rated = [v for i, v in enumerate(vals) if i not in unrated]
    assert h["unrated_utterances"] == 3
    assert h["hostile_rate"] == pytest.approx(rated.count(-2) / 6)
    assert h["negative_rate"] == pytest.approx(sum(v < 0 for v in rated) / 6)
    assert h["supportive_rate"] == pytest.approx(sum(v > 0 for v in rated) / 6)
    cs = pd.read_csv(run_dir / "metrics" / "conflict_support.csv")
    all_row = cs[cs["location_id"] == "ALL"].iloc[0]
    assert all_row["n_utterances"] == 6
    from llm_island.analysis.dynamics import dyadic_escalation
    run = load_run(run_dir)
    assert all_row["escalation"] == pytest.approx(dyadic_escalation(run.rated_tone))
    assert dyadic_escalation(run.rated_tone) != pytest.approx(dyadic_escalation(run.tone))
    blame = pd.read_csv(run_dir / "metrics" / "blame.csv").set_index("agent_id")["blame_count"].to_dict()
    assert blame == {"a0": 0, "a1": 1}  # the fallback's blame of a0 is not a rating
    assert h["blame_gini"] == pytest.approx(0.5)


def test_unrated_utterances_sits_after_parse_failures_and_is_zero_without_failures(tmp_path):
    run_dir = _write_tone_run(tmp_path / "r", [("a0", "warm", 1), ("a1", "hostile", -2)])
    keys = list(summarize_run(run_dir)["headline"])
    assert keys[keys.index("parse_failures") + 1] == "unrated_utterances"
    assert summarize_run(run_dir)["headline"]["unrated_utterances"] == 0


def test_a_conversation_left_wholly_unrated_has_no_rates(tmp_path):
    run_dir = _write_tone_run(tmp_path / "r", [("a0", "neutral", 0), ("a1", "neutral", 0)], [_tone_failure(False)])
    h = summarize_run(run_dir)["headline"]
    assert h["unrated_utterances"] == 2
    assert h["hostile_rate"] is None and h["negative_rate"] is None and h["supportive_rate"] is None
    assert h["blame_gini"] is None
    assert pd.read_csv(run_dir / "metrics" / "conflict_support.csv").empty


def test_blame_gini_is_null_without_tone_or_without_blame(tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "events.jsonl").write_text(json.dumps({"type": "run_start", "condition": "c", "seed": 1}) + "\n")
    assert summarize_run(bare)["headline"]["blame_gini"] is None
    calm = _write_tone_run(tmp_path / "calm", [("a0", "warm", 1), ("a1", "neutral", 0)])
    assert summarize_run(calm)["headline"]["blame_gini"] is None
    assert blame_concentration(_tone([]).iloc[0:0], ["a", "b"]) == {"per_agent": {"a": 0, "b": 0}, "gini": None}


def test_network_ratios_of_nothing_are_null():
    one = network_metrics(_graph([], nodes="a"), {})
    assert one["density"] is None and one["reciprocity"] is None  # no pair, no tie: 0 of 0
    assert one["n_nodes"] == 1 and one["isolates"] == 1 and one["mean_weighted_degree"] == 0.0
    edgeless = network_metrics(_graph([("a", "b", -0.5)], nodes="abc"), {})
    assert edgeless["density"] == 0.0 and edgeless["reciprocity"] is None  # no positive tie to return
    assert network_metrics(_graph([("a", "b", 0.5)], nodes="ab"), {})["reciprocity"] == 0.0


_COUNT_KEYS = ("n_nodes", "n_communities", "isolates")


def test_network_counts_stay_ints_in_summary_json(smoke_run, tmp_path):
    run_dir = tmp_path / "run"
    shutil.copytree(smoke_run[1], run_dir)
    h = summarize_run(run_dir)["headline"]
    assert isinstance(h["net_first_within_between_affinity_ratio"], float)  # the float that upcast the row
    for tag in ("first", "last"):
        for k in _COUNT_KEYS:
            assert type(h[f"net_{tag}_{k}"]) is int, k
    text = (run_dir / "metrics" / "summary.json").read_text()
    assert re.search(r'"net_first_n_nodes": 6,', text)


def test_count_columns_stay_ints_in_summary_csv_with_missing_values(smoke_run, tmp_path):
    exp = tmp_path / "exp"
    shutil.copytree(smoke_run[1], exp / "default" / "seed_1")
    write_run(exp / "default" / "zz", seed=0, end={"type": "run_end", "reason": "error", "ticks_completed": 0,
                                                   "error": "X: y"})  # no snapshots, no rumour: empty values
    df = summarize_experiment(exp, force=True)
    csv = pd.read_csv(exp / "summary.csv", dtype=str, keep_default_na=False).set_index("run")
    counts = [f"net_{t}_{k}" for t in ("first", "last") for k in _COUNT_KEYS]
    counts += ["first_shock_day", "parse_failures", "shocks_failed", "unrated_utterances"]  # smoke: no rumour
    for key in counts:
        assert str(df[key].dtype) == "Int64", key
        assert re.fullmatch(r"\d*", csv.loc["default/zz", key]) and re.fullmatch(r"\d+", csv.loc["default/seed_1", key]), key
    assert csv.loc["default/zz", "net_first_n_nodes"] == "" and csv.loc["default/seed_1", "net_first_n_nodes"] == "6"
    assert "." in csv.loc["default/seed_1", "net_first_density"]  # float columns are left alone



# -- round 1: seeds cut after runs completed, one config read, RunData's ratings, modularity ------


def test_seeds_cut_after_runs_completed_still_count_as_planned(smoke_dict, tmp_path):
    """Runs of seeds [1..5] that completed seeds 1-3, the config then cut to [1, 2, 3] and resumed
    with --skip-completed: their config.resolved.yaml still names 4 and 5 (the README says so)."""
    exp = tmp_path / "town"
    for seed in (1, 2, 3):
        write_run(exp / "default" / f"seed_{seed}", seed=seed, end=_END, config=_valid(smoke_dict, [1, 2, 3, 4, 5]))
    assert experiment_warnings(summarize_experiment(exp)) == [
        "warning: condition default: no run for seed(s) [4, 5] named in its runs' saved configs (seeds [1, 2, 3, 4, 5])"]


def test_a_string_seed_is_recovered_from_the_directory_name(smoke_dict, tmp_path):
    exp = tmp_path / "town"
    write_run(exp / "default" / "seed_1", seed=1, end=_END, config=_valid(smoke_dict, [1, 2]))
    write_run(exp / "default" / "seed_2", seed="2", end=_END, config=_valid(smoke_dict, [1, 2]))
    write_run(exp / "default" / "odd", seed="3", end=_END, config=_valid(smoke_dict, [1, 2]))  # no number to recover
    df = summarize_experiment(exp)
    assert dict(zip(df["run"], df["seed"])) == {"default/seed_1": 1, "default/seed_2": 2, "default/odd": "3"}
    assert experiment_warnings(df) == []


def test_each_runs_config_is_read_and_validated_once_per_analyze(smoke_dict, tmp_path, monkeypatch):
    from llm_island import config as config_mod

    exp = tmp_path / "town"
    for seed in (1, 2, 3):
        write_run(exp / "default" / f"seed_{seed}", seed=seed, end=_END, config=_valid(smoke_dict, [1, 2, 3, 4]))
    reads, validations = [], []
    real_read, real_identity = config_mod._saved_config_data, config_mod._identity_and_config

    def read(run_dir):
        reads.append(run_dir)
        return real_read(run_dir)

    def identity(data):
        validations.append(1)
        return real_identity(data)

    monkeypatch.setattr(config_mod, "_saved_config_data", read)
    monkeypatch.setattr(config_mod, "_identity_and_config", identity)
    df = summarize_experiment(exp)
    assert experiment_warnings(df) == [
        "warning: condition default: no run for seed(s) [4] named in its runs' saved configs (seeds [1, 2, 3, 4])"]
    assert len(reads) == len(validations) == 3


def test_run_data_derives_its_ratings_from_tone_and_the_unrated_turns(tmp_path):
    from llm_island.analysis.load import UnratedTurns

    tone = _tone([{"speaker_id": "a", "listeners": ["b"], "turn": t, "label": "warm", "valence": 1} for t in range(3)])
    common = {"run_dir": tmp_path, "events": pd.DataFrame(), "measures": pd.DataFrame(), "attitudes": pd.DataFrame(),
              "tone": tone, "resources": pd.DataFrame(), "assignment": {}, "graphs": {}, "structure_groups": {},
              "shock_events": [], "shock_targets": set(), "excluded_agents": set()}
    plain = RunData(**common)
    assert plain.rated_tone["turn"].tolist() == [0, 1, 2] and plain.unrated_utterances == 0
    run = RunData(**common, unrated_turns=UnratedTurns(turns=frozenset({("c0", 1)})))
    assert run.rated_tone["turn"].tolist() == [0, 2] and run.rated_tone.index.tolist() == [0, 1]
    assert run.unrated_utterances == 1 and len(run.tone) == 3


def test_modularity_of_no_positive_tie_is_null():
    one = network_metrics(_graph([], nodes="a"), {})
    assert one["modularity"] is None and one["n_communities"] == 1
    assert network_metrics(_graph([("a", "b", -0.5)], nodes="ab"), {})["modularity"] is None
    assert network_metrics(_graph([("a", "b", 0.5)], nodes="ab"), {})["modularity"] == pytest.approx(0.0)


def test_frames_derived_from_the_summary_share_the_planned_seeds_without_copying(smoke_dict, tmp_path):
    """pandas deep-copies `attrs` into every derived frame and column: the planned seeds are held
    so that copy is the same object, not a copy of every run's seed list."""
    import copy

    from llm_island.analysis.summary import PLANNED_SEEDS

    exp = tmp_path / "town"
    for seed in (1, 2):
        write_run(exp / "default" / f"seed_{seed}", seed=seed, end=_END, config=_valid(smoke_dict, [1, 2, 3]))
    df = summarize_experiment(exp)
    held = df.attrs[PLANNED_SEEDS]
    for derived in (df["seed"], df[df["seed"] > 1], df.copy(), next(iter(df.groupby("condition")))[1]):
        assert derived.attrs[PLANNED_SEEDS] is held
    assert copy.deepcopy(held) is held and copy.copy(held) is held
    assert dict(held) == {"default/seed_1": (1, 2, 3), "default/seed_2": (1, 2, 3)}
    with pytest.raises(TypeError):
        held["default/seed_1"] = []  # read-only: shared by every derived frame
    import pickle

    assert dict(pickle.loads(pickle.dumps(df)).attrs[PLANNED_SEEDS]) == dict(held)  # a frame still pickles
    assert experiment_warnings(df) == [
        "warning: condition default: no run for seed(s) [3] named in its runs' saved configs (seeds [1, 2, 3])"]


# -- model calls cut off at max_tokens, at the context window, or refused (run_end cut_off) --------------


def _ending(run_dir: Path, end: dict) -> Path:
    with (run_dir / "events.jsonl").open("a") as f:
        f.write(json.dumps(end) + "\n")
    return run_dir


def test_cut_off_calls_counts_every_kind_of_the_run_ends_cut_off(tmp_path):
    run_dir = _write_tone_run(tmp_path / "r", [("a0", "warm", 1), ("a1", "hostile", -2)])
    _ending(run_dir, {"type": "run_end", "reason": "completed", "ticks_completed": 1,
                      "cut_off": {"calls": 20, "max_tokens": {"intent": {"a": 3, "b": 1}, "tone": {"i": 2}},
                                  "context_window": {"narration": {"i": 4}}, "refusal": {"utterance": {"a": 1}}}})
    h = summarize_run(run_dir)["headline"]
    assert h["cut_off_calls"] == 11
    keys = list(h)
    assert keys[keys.index("unrated_utterances") + 1] == "cut_off_calls"  # with the other diagnostic counts


def test_cut_off_calls_is_zero_with_a_run_end_without_cut_off(tmp_path):
    run_dir = _ending(_write_tone_run(tmp_path / "r", [("a0", "warm", 1)]),
                      {"type": "run_end", "reason": "completed", "ticks_completed": 1})
    assert summarize_run(run_dir)["headline"]["cut_off_calls"] == 0


@pytest.mark.parametrize("end", [None, {"type": "run_end", "reason": "completed", "ticks_completed": 1, "cut_off": "x"}],
                         ids=["no_run_end", "malformed"])
def test_cut_off_calls_is_unknown_without_a_run_end_or_with_a_malformed_cut_off(tmp_path, end):
    """A killed run logged no run_end, so its calls cut off are unknown: null, an empty cell in
    summary.csv, as other values a run cannot give are; not 0, which would read as none."""
    run_dir = _write_tone_run(tmp_path / "r", [("a0", "warm", 1)])
    if end is not None:
        _ending(run_dir, end)
    assert summarize_run(run_dir)["headline"]["cut_off_calls"] is None


def test_cut_off_calls_is_a_whole_number_column_of_summary_csv(smoke_run, tmp_path):
    exp = tmp_path / "exp"
    shutil.copytree(smoke_run[1], exp / "default" / "seed_1")
    killed = exp / "default" / "seed_2"
    shutil.copytree(smoke_run[1], killed)
    events = killed / "events.jsonl"
    events.write_text("".join(events.read_text().splitlines(keepends=True)[:-1]))  # no run_end
    df = summarize_experiment(exp, force=True)
    assert str(df["cut_off_calls"].dtype) == "Int64"
    csv = pd.read_csv(exp / "summary.csv", dtype=str, keep_default_na=False).set_index("run")
    assert csv.loc["default/seed_1", "cut_off_calls"] == "0" and csv.loc["default/seed_2", "cut_off_calls"] == ""
    assert ANALYZER_VERSION == 8  # summary.json gained the key: cached summaries are recomputed
