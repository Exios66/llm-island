"""An island resident: persona, memory, decision logic and its own LLM client."""

from __future__ import annotations

from llm_island.agents.intent import Intent
from llm_island.agents.logics import DecisionContext, DecisionLogic
from llm_island.agents.memory import AssociativeMemory
from llm_island.agents.persona import _AXIS_LABELS, Persona
from llm_island.llm.base import LLMClient


class Agent:
    def __init__(
        self,
        persona: Persona,
        memory: AssociativeMemory,
        logic: DecisionLogic,
        client: LLMClient,
        model_name: str,
    ):
        self.persona = persona
        self.memory = memory
        self.logic = logic
        self.client = client
        self.model_name = model_name
        self.location_id: str | None = None
        self.affect: dict | None = None
        self.employed: bool = True
        self.possessions: set[str] = {"phone"}
        self.pending_observations: list[str] = []
        self.last_parse_failure: bool = False
        self.last_trace: dict = {}

    @property
    def id(self) -> str:
        return self.persona.id

    @property
    def logic_name(self) -> str:
        return self.logic.name

    def observe(self, tick: int, text: str, importance: float = 0.5) -> None:
        self.memory.add(tick, text, importance=importance, kind="observation")
        self.pending_observations.append(text)

    def drain_observations(self) -> list[str]:
        out, self.pending_observations = self.pending_observations, []
        return out

    def decide(self, ctx: DecisionContext) -> Intent:
        self.last_parse_failure = False
        self.last_trace = {}
        return self.logic.decide(self, ctx)

    def end_of_day(self, day: int, tick: int) -> str | None:
        """The logic's end-of-day work; returns the day's reflection text, if any."""
        return self.logic.end_of_day(self, day, tick)

    def describe(self) -> str:
        p = self.persona
        head = f"{p.name}, age {p.age}"
        if p.occupation:
            head += f", {p.occupation}"
        parts = [head + "."]
        if p.worldview:
            parts.append(f"Worldview: {p.worldview}")
        if p.reaction_style:
            parts.append(f"Reacts in a {p.reaction_style} way.")
        strongest = sorted(p.traits.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:4]
        words = [_AXIS_LABELS[k][1 if v >= 0 else 0] for k, v in strongest if k in _AXIS_LABELS]
        if words:
            parts.append("Personality: " + "; ".join(words) + ".")
        return " ".join(parts)
