"""Mutable world container shared by shocks and the game master."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from llm_island.agents.agent import Agent
from llm_island.world.clock import Clock
from llm_island.world.map import TownMap
from llm_island.world.relationships import RelationshipGraph
from llm_island.world.resources import ResourceSystem
from llm_island.world.structure import SocialStructure


@dataclass
class World:
    clock: Clock
    town: TownMap
    structure: SocialStructure
    resources: ResourceSystem
    graph: RelationshipGraph
    agents: dict[str, Agent]
    rumours: list[dict] = field(default_factory=list)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def name(self, agent_id: str) -> str:
        a = self.agents.get(agent_id)
        return a.persona.name if a is not None else agent_id

    def scope_name(self, kind: str, id: str) -> str:
        if kind == "household":
            return "your household"
        if kind == "town":
            return "the town"
        return self.structure._scope(kind, id).name
