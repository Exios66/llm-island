"""Directed relationship graph: how agent i feels about agent j."""
from __future__ import annotations

from itertools import permutations

import networkx as nx
import numpy as np

from llm_island.world.structure import SocialStructure

# (affinity, trust) base per scope kind; max over shared scopes is used.
_BASE = {"household": (0.5, 0.7), "workplace": (0.2, 0.5), "group": (0.2, 0.5)}
_DEFAULTS = {"affinity": 0.0, "trust": 0.3, "familiarity": 0, "last_tick": -1}
_NEG_TARGET_AFFINITY = 0.04
_SUPPORT_TRUST = 0.05


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class RelationshipGraph:
    def __init__(self, agent_ids: list[str]):
        self.g = nx.DiGraph()
        self.g.add_nodes_from(sorted(agent_ids))

    def init_from_structure(self, structure: SocialStructure,
                            traits: dict[str, dict[str, float]],
                            rng: np.random.Generator) -> None:
        base: dict[tuple[str, str], tuple[float, float]] = {}
        scopes = ([("household", s) for s in structure.households]
                  + [("workplace", s) for s in structure.workplaces]
                  + [("group", s) for s in structure.groups])
        for kind, scope in scopes:
            aff, trust = _BASE[kind]
            members = [m for m in scope.member_ids if m in self.g]
            for i, j in permutations(members, 2):
                a0, t0 = base.get((i, j), (aff, trust))
                base[(i, j)] = (max(a0, aff), max(t0, trust))
        for (i, j) in sorted(base):
            aff, trust = base[(i, j)]
            agr = (traits.get(i, {}).get("agreeableness", 0.0)
                   + traits.get(j, {}).get("agreeableness", 0.0)) / 2
            aff += 0.1 * agr + float(rng.normal(0.0, 0.05))
            self.g.add_edge(i, j, affinity=_clamp(aff, -1.0, 1.0),
                            trust=_clamp(trust, 0.0, 1.0), familiarity=0, last_tick=-1)

    def get(self, i: str, j: str) -> dict:
        if self.g.has_edge(i, j):
            return dict(self.g[i][j])
        return dict(_DEFAULTS)

    def _edge(self, i: str, j: str) -> dict:
        if not self.g.has_edge(i, j):
            self.g.add_edge(i, j, **_DEFAULTS)
        return self.g[i][j]

    def update_from_tone(self, speaker: str, listeners: list[str], valence: float,
                         flags: dict, tick: int) -> None:
        if speaker not in self.g:
            return
        targets = (sorted({t for t in (flags.get("blame"), flags.get("gossip_about"))
                           if t and t in self.g}) if valence < 0 else [])
        support = bool(flags.get("support_offer"))
        for listener in listeners:
            if listener == speaker or listener not in self.g:
                continue
            e = self._edge(listener, speaker)
            e["affinity"] = _clamp(e["affinity"] + 0.08 * valence, -1.0, 1.0)
            dt = 0.04 * valence + (_SUPPORT_TRUST if support else 0.0)
            e["trust"] = _clamp(e["trust"] + dt, 0.0, 1.0)
            e["familiarity"] += 1
            e["last_tick"] = tick
            for t in targets:
                if t == listener:
                    continue
                et = self._edge(listener, t)
                et["affinity"] = _clamp(et["affinity"] - _NEG_TARGET_AFFINITY, -1.0, 1.0)

    def edges(self) -> list[tuple[str, str, dict]]:
        return [(i, j, dict(self.g[i][j])) for i, j in sorted(self.g.edges)]

    def snapshot(self) -> dict:
        return {
            "nodes": sorted(self.g.nodes),
            "edges": [
                {"source": i, "target": j,
                 "affinity": round(d["affinity"], 6), "trust": round(d["trust"], 6),
                 "familiarity": int(d["familiarity"]), "last_tick": int(d["last_tick"])}
                for i, j, d in self.edges()
            ],
        }

    @classmethod
    def from_snapshot(cls, d: dict) -> "RelationshipGraph":
        rg = cls(list(d["nodes"]))
        for e in d["edges"]:
            rg.g.add_edge(e["source"], e["target"], affinity=e["affinity"], trust=e["trust"],
                          familiarity=e["familiarity"], last_tick=e["last_tick"])
        return rg

    def familiar_to(self, i: str, k: int) -> list[str]:
        if i not in self.g:
            return []
        cands = [(j, d) for _, j, d in self.g.out_edges(i, data=True) if d["familiarity"] > 0]
        cands.sort(key=lambda c: (-c[1]["familiarity"], -c[1]["affinity"], c[0]))
        return [j for j, _ in cands[:k]]
