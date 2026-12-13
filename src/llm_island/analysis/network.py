"""Network metrics over a relationship-graph snapshot."""

from __future__ import annotations

import networkx as nx


def _positive_digraph(g: nx.DiGraph) -> nx.DiGraph:
    p = nx.DiGraph()
    p.add_nodes_from(g.nodes)
    for i, j, d in g.edges(data=True):
        if d.get("affinity", 0.0) > 0:
            p.add_edge(i, j, weight=float(d["affinity"]))
    return p


def _positive_undirected(p: nx.DiGraph) -> nx.Graph:
    u = nx.Graph()
    u.add_nodes_from(p.nodes)
    for i, j, d in p.edges(data=True):
        w = d["weight"]
        if u.has_edge(i, j):
            u[i][j]["weight"] = (u[i][j]["weight"] + w) / 2  # mean of both directions
        else:
            u.add_edge(i, j, weight=w)
    return u


def within_between_affinity_ratio(g: nx.DiGraph, structure_groups: dict[str, list[str]]) -> float | None:
    """Mean positive-scaled affinity within shared structure groups / across none."""
    member_of: dict[str, set[str]] = {}
    for key, members in structure_groups.items():
        for m in members:
            member_of.setdefault(m, set()).add(key)
    within, between = [], []
    for i, j, d in g.edges(data=True):
        v = (float(d.get("affinity", 0.0)) + 1.0) / 2.0
        (within if member_of.get(i, set()) & member_of.get(j, set()) else between).append(v)
    if not within or not between:
        return None
    mb = sum(between) / len(between)
    return (sum(within) / len(within)) / mb if mb > 0 else None


def network_metrics(g: nx.DiGraph, structure_groups: dict[str, list[str]] | None = None) -> dict:
    structure_groups = structure_groups or {}
    n = g.number_of_nodes()
    out = {"n_nodes": n, "density": 0.0, "mean_weighted_degree": 0.0, "clustering": 0.0,
           "modularity": 0.0, "n_communities": 0, "within_between_affinity_ratio": None,
           "isolates": 0, "reciprocity": 0.0}
    if n == 0:
        return out
    p = _positive_digraph(g)
    u = _positive_undirected(p)
    out["density"] = float(nx.density(p)) if n > 1 else 0.0
    out["mean_weighted_degree"] = float(sum(d for _, d in u.degree(weight="weight")) / n)
    out["clustering"] = float(nx.average_clustering(u, weight="weight"))
    out["isolates"] = int(sum(1 for v in u.nodes if u.degree(v) == 0))
    if p.number_of_edges():
        out["reciprocity"] = float(nx.reciprocity(p))
    if u.number_of_edges():
        comms = nx.community.greedy_modularity_communities(u, weight="weight")
        out["n_communities"] = len(comms)
        out["modularity"] = float(nx.community.modularity(u, comms, weight="weight"))
    else:
        out["n_communities"] = n
    out["within_between_affinity_ratio"] = within_between_affinity_ratio(g, structure_groups)
    return out
