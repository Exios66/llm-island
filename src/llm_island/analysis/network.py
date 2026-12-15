"""Network metrics over a relationship-graph snapshot.

Every value is the same in every process: nodes and neighbours are visited in sorted order and
floats are summed with `math.fsum` (exact, so the same in any order), never in the order of a
set of agent ids, which changes with PYTHONHASHSEED. Weighted clustering and modularity are
computed here for that reason, by networkx's definitions. The communities are networkx's greedy
ones: it breaks ties by node id and sums nothing in set order, so given the graph built in sorted
order they do not depend on the hash seed.
"""

from __future__ import annotations

import math

import networkx as nx


def _positive_digraph(g: nx.DiGraph) -> nx.DiGraph:
    p = nx.DiGraph()
    p.add_nodes_from(sorted(g.nodes))
    for i, j in sorted(g.edges):
        a = g[i][j].get("affinity", 0.0)
        if a > 0:
            p.add_edge(i, j, weight=float(a))
    return p


def _positive_undirected(p: nx.DiGraph) -> nx.Graph:
    u = nx.Graph()
    u.add_nodes_from(p.nodes)  # sorted, and so are p's edges
    for i, j, d in p.edges(data=True):
        w = d["weight"]
        if u.has_edge(i, j):
            u[i][j]["weight"] = (u[i][j]["weight"] + w) / 2  # mean of both directions
        else:
            u.add_edge(i, j, weight=w)
    return u


def _weighted_degrees(u: nx.Graph, weight: str) -> dict:
    """Each node's weighted degree as networkx counts it (a self-loop twice), summed exactly."""
    return {n: math.fsum(d.get(weight, 1) * (2 if v == n else 1) for v, d in u[n].items())
            for n in sorted(u.nodes)}  # fmt: skip


def weighted_average_clustering(u: nx.Graph, weight: str = "weight") -> float:
    """`nx.average_clustering(u, weight=weight)`, computed in sorted order with exact sums.

    A node's clustering is 2 / (d (d - 1)) times the sum, over the triangles through it, of the
    cube root of the product of the triangle's three edge weights, each divided by the largest
    weight in the graph (self-loops count for that maximum only; d is the degree without them);
    0 without triangles. The average is over all nodes.
    """
    nodes = sorted(u.nodes)
    if not nodes:
        raise ZeroDivisionError("average clustering of a graph without nodes")  # as networkx
    if u.number_of_edges() == 0:
        return 0.0
    top = max(d.get(weight, 1) for _, _, d in u.edges(data=True))

    def wt(a, b):
        return u[a][b].get(weight, 1) / top

    per_node = []
    for i in nodes:
        nbrs = sorted(n for n in u[i] if n != i)
        terms = []
        for x, j in enumerate(nbrs):
            wij = wt(i, j)
            terms.extend(math.cbrt(wij * wt(j, k) * wt(k, i)) for k in nbrs[x + 1:] if k in u[j])
        t, d = 2 * math.fsum(terms), len(nbrs)
        per_node.append(0.0 if t == 0 else t / (d * (d - 1)))
    return math.fsum(per_node) / len(nodes)


def modularity(u: nx.Graph, communities, weight: str = "weight") -> float:
    """`nx.community.modularity(u, communities, weight=weight)` (resolution 1), computed with
    exact sums: over the communities, the weight of the edges inside one (each once) over the
    total weight m, less (the community's summed weighted degree / 2m) squared; 0 when m is 0."""
    deg = _weighted_degrees(u, weight)
    deg_sum = math.fsum(deg.values())
    m = deg_sum / 2
    if m == 0:  # no edge weight at all: 0, as networkx gives
        return 0.0
    terms = []
    for community in communities:
        members = sorted(community)
        inside = set(members)
        within = math.fsum(d.get(weight, 1) for a in members for b, d in u[a].items() if b in inside and a <= b)
        degrees = math.fsum(deg[a] for a in members)
        terms.append(within / m - degrees * degrees / deg_sum**2)
    return math.fsum(terms)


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
    mb = math.fsum(between) / len(between)
    return (math.fsum(within) / len(within)) / mb if mb > 0 else None


def network_metrics(g: nx.DiGraph, structure_groups: dict[str, list[str]] | None = None) -> dict:
    """Metrics of the positive-affinity ties. A ratio with nothing to divide by is None, not 0:
    `density` below two nodes (no pair that could be tied: 0 ties of 0 possible; networkx's
    `density` returns 0 there), and `reciprocity` and `modularity` without a positive tie (no tie
    to return, no edge weight to divide into communities; networkx's `reciprocity` raises there,
    its `modularity` returns 0). Clustering stays 0 (a node with fewer than two neighbours has
    clustering 0 by definition), as do the counts and the mean weighted degree."""
    structure_groups = structure_groups or {}
    n = g.number_of_nodes()
    out = {"n_nodes": n, "density": None, "mean_weighted_degree": 0.0, "clustering": 0.0,
           "modularity": None, "n_communities": 0, "within_between_affinity_ratio": None,
           "isolates": 0, "reciprocity": None}
    if n == 0:
        return out
    p = _positive_digraph(g)
    u = _positive_undirected(p)
    out["density"] = float(nx.density(p)) if n > 1 else None
    out["mean_weighted_degree"] = math.fsum(_weighted_degrees(u, "weight").values()) / n
    out["clustering"] = weighted_average_clustering(u)
    out["isolates"] = int(sum(1 for v in u.nodes if u.degree(v) == 0))
    if p.number_of_edges():
        out["reciprocity"] = float(nx.reciprocity(p))
    if u.number_of_edges():
        comms = nx.community.greedy_modularity_communities(u, weight="weight")
        out["n_communities"] = len(comms)
        out["modularity"] = modularity(u, comms)
    else:
        out["n_communities"] = n
    out["within_between_affinity_ratio"] = within_between_affinity_ratio(g, structure_groups)
    return out
