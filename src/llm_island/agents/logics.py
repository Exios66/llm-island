"""Decision logics: Minimal, Rational Choice and Enacted Self Agent (ESA)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from llm_island.agents.intent import Intent
from llm_island.llm.base import complete_json
from llm_island.prompts import render

if TYPE_CHECKING:
    from llm_island.agents.agent import Agent


@dataclass
class DecisionContext:
    tick: int
    time_str: str
    location_id: str
    location_desc: str
    present: list[tuple[str, str]] = field(default_factory=list)  # (id, name)
    observations: list[str] = field(default_factory=list)
    options: list[str] = field(default_factory=list)  # full "- option: {...}" lines
    groups_desc: str = ""


def _bullets(lines: list[str], empty: str = "(nothing)") -> str:
    return "\n".join(f"- {t}" for t in lines) if lines else empty


def _present_line(ctx: DecisionContext) -> str:
    if not ctx.present:
        return "Nobody else is here."
    return "Also here: " + ", ".join(name for _, name in ctx.present) + "."


def _query(ctx: DecisionContext) -> str:
    return " ".join(ctx.observations) if ctx.observations else ctx.location_desc


def _memories(agent: Agent, ctx: DecisionContext) -> str:
    found = agent.memory.retrieve(_query(ctx), k=5, now_tick=ctx.tick)
    return _bullets([e.text for e in found])


def _feeling(agent: Agent) -> str:
    a = agent.affect
    if not a:
        return "No particular feeling."
    return f"{a['emotion']} (valence {a['valence']:+.2f}, arousal {a['arousal']:.2f})"


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _finite(value):
    """`value` with every NaN or infinite float replaced by None, so it serialises as strict JSON.

    A model's reply is parsed by `json`, which accepts NaN and Infinity; written back into a
    log they would make the line invalid JSON.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return value


def _text(data: dict | None) -> str:
    return str(data["text"]) if data and "text" in data else ""


def _finish_intent(agent: Agent, data: dict | None) -> Intent:
    intent = Intent.from_dict(data) if data is not None else None
    if intent is None:
        agent.last_parse_failure = True
        intent = Intent.rest("parse_failure")
    agent.last_trace["intent"] = intent.model_dump()
    return intent


def _call(agent: Agent, prompt: str, purpose: str, required: tuple[str, ...]) -> dict | None:
    return complete_json(
        agent.client, prompt, purpose=purpose, agent_id=agent.id, required=required
    )


class DecisionLogic(ABC):
    name: str

    @abstractmethod
    def decide(self, agent: Agent, ctx: DecisionContext) -> Intent: ...

    def end_of_day(self, agent: Agent, day: int, tick: int) -> str | None:
        """End-of-day work; returns the day's reflection text if one was written."""
        return None


class MinimalLogic(DecisionLogic):
    name = "minimal"

    def __init__(self, window: int = 3):
        self.window = window

    def decide(self, agent: Agent, ctx: DecisionContext) -> Intent:
        recent = [e.text for e in agent.memory.recent(self.window)]
        prompt = render(
            "intent_minimal",
            persona=agent.describe(),
            time_str=ctx.time_str,
            location_desc=ctx.location_desc,
            present_line=_present_line(ctx),
            observations=_bullets(recent),
            options="\n".join(ctx.options),
        )
        return _finish_intent(agent, _call(agent, prompt, "intent", ("kind",)))


class RationalLogic(DecisionLogic):
    name = "rational"

    def decide(self, agent: Agent, ctx: DecisionContext) -> Intent:
        base = {
            "persona": agent.describe(),
            "time_str": ctx.time_str,
            "location_desc": ctx.location_desc,
            "present_line": _present_line(ctx),
        }
        assess = _text(
            _call(
                agent,
                render(
                    "rational_assess",
                    groups_desc=ctx.groups_desc,
                    observations=_bullets(ctx.observations),
                    memories=_memories(agent, ctx),
                    **base,
                ),
                "appraisal",
                ("text",),
            )
        )
        agent.last_trace["assessment"] = assess
        data = _call(
            agent,
            render(
                "rational_options",
                assessment=assess or "(none)",
                options="\n".join(ctx.options),
                **base,
            ),
            "options",
            ("options",),
        )
        raw = data["options"] if data and isinstance(data["options"], list) else []
        considered = [str(o) for o in raw]
        agent.last_trace["options"] = considered
        prompt = render(
            "intent_rational",
            assessment=assess or "(none)",
            considered=_bullets(considered, "(none listed)"),
            options="\n".join(ctx.options),
            **base,
        )
        return _finish_intent(agent, _call(agent, prompt, "intent", ("kind",)))


class ESALogic(DecisionLogic):
    name = "esa"

    def decide(self, agent: Agent, ctx: DecisionContext) -> Intent:
        persona = agent.describe()
        observations = _bullets(ctx.observations)
        memories = _memories(agent, ctx)
        present = _present_line(ctx)

        # 1. emotion experience
        appraisal = _call(
            agent,
            render(
                "esa_appraisal",
                persona=persona,
                time_str=ctx.time_str,
                location_desc=ctx.location_desc,
                present_line=present,
                observations=observations,
                memories=memories,
                previous_affect=_feeling(agent),
            ),
            "appraisal",
            ("emotion", "valence", "arousal"),
        )
        if appraisal is not None:
            try:
                valence, arousal = float(appraisal["valence"]), float(appraisal["arousal"])
            except (TypeError, ValueError, OverflowError):  # OverflowError: a huge JSON integer
                valence = arousal = math.nan
            if math.isfinite(valence) and math.isfinite(arousal):
                agent.affect = {
                    "emotion": str(appraisal["emotion"]),
                    "valence": _clamp(valence, -1.0, 1.0),
                    "arousal": _clamp(arousal, 0.0, 1.0),
                }
            # otherwise keep the previous affect
        agent.last_trace["appraisal"] = _finite(appraisal)
        feeling = _feeling(agent)

        # 2. self-perception: "What kind of person is X?"
        self_perception = _text(
            _call(
                agent,
                render(
                    "esa_self",
                    persona=persona,
                    name=agent.persona.name,
                    time_str=ctx.time_str,
                    location_desc=ctx.location_desc,
                    observations=observations,
                    memories=memories,
                    feeling=feeling,
                ),
                "self_perception",
                ("text",),
            )
        )
        agent.last_trace["self_perception"] = self_perception

        # 3. situation perception: "What kind of situation is this?"
        situation = _text(
            _call(
                agent,
                render(
                    "esa_situation",
                    persona=persona,
                    time_str=ctx.time_str,
                    location_desc=ctx.location_desc,
                    present_line=present,
                    groups_desc=ctx.groups_desc,
                    observations=observations,
                    self_perception=self_perception or "(unclear)",
                ),
                "situation_perception",
                ("text",),
            )
        )
        agent.last_trace["situation_perception"] = situation

        # 4. act appropriately
        prompt = render(
            "intent_esa",
            persona=persona,
            time_str=ctx.time_str,
            location_desc=ctx.location_desc,
            present_line=present,
            feeling=feeling,
            self_perception=self_perception or "(unclear)",
            situation_perception=situation or "(unclear)",
            options="\n".join(ctx.options),
        )
        return _finish_intent(agent, _call(agent, prompt, "intent", ("kind",)))

    def end_of_day(self, agent: Agent, day: int, tick: int) -> str | None:
        entries = [e.text for e in agent.memory.recent(12)]
        data = _call(
            agent,
            render(
                "reflection",
                persona=agent.describe(),
                day=day,
                entries=_bullets(entries),
                feeling=_feeling(agent),
            ),
            "reflection",
            ("text",),
        )
        text = _text(data)
        if not text:
            return None
        agent.memory.add(tick, f"Journal (day {day}): {text}", importance=0.8, kind="reflection")
        return text


_LOGICS = {"minimal": MinimalLogic, "rational": RationalLogic, "esa": ESALogic}


def make_logic(name: str) -> DecisionLogic:
    try:
        return _LOGICS[name]()
    except KeyError:
        raise ValueError(f"unknown decision logic {name!r}; expected one of {sorted(_LOGICS)}") from None
