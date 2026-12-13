"""Questionnaire instruments, their scoring, schedules and out-of-world administration.

Answers are recorded only in the returned measure records; administering an
instrument never writes to the agent's memory or observations.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib import resources
from string import Template
from types import MappingProxyType

import yaml

from llm_island.agents.agent import Agent
from llm_island.config import AttitudeProbe
from llm_island.llm.base import LLMClient, complete_json
from llm_island.prompts import render
from llm_island.world.relationships import RelationshipGraph
from llm_island.world.structure import SocialStructure

# The instruments by the `measurement` section they are documented under (README, configs): the
# individual questionnaires, and the social ones about the agent's groups and ties. Either section
# accepts any instrument; how one is administered follows its own `level`.
INDIVIDUAL_INSTRUMENTS = ("swls", "ghq12", "esm_affect", "bfi2s", "mems")
GROUP_INSTRUMENTS = ("cohesion", "belonging", "intragroup_trust", "perceived_support", "sociometric")
INSTRUMENT_NAMES = INDIVIDUAL_INSTRUMENTS + GROUP_INSTRUMENTS
MEMORY_K = 5
_INSTRUCTIONS = {
    "individual": (
        "Thinking about yourself and your life right now, "
        "rate how much each statement applies to you."
    ),
    "group": (
        "Each statement is about one of the groups you belong to; "
        "the group is named in the statement."
    ),
    "dyadic": "Each question is about one person you know; the person is named in the question.",
    "attitude": "Give your own honest opinion.",
}
_PROBE_ANCHORS = ("not at all", "completely")
_PLACEHOLDER = {"group": "$group", "dyadic": "$target"}
LEVELS = ("individual", "group", "dyadic")
_FIELDS = ("id", "name", "construct", "source", "scale", "anchors", "level", "items")


@dataclass(frozen=True)
class Item:
    id: str
    text: str
    keyed: str  # "+" or "-"
    subscale: str | None = None


@dataclass(frozen=True)
class Instrument:
    """One questionnaire. Immutable all the way down (tuples, frozen items, a read-only
    `anchors` mapping): `load` caches it, so every caller shares the same object."""

    id: str
    name: str
    construct: str
    source: str
    scale: tuple[int, int]
    anchors: Mapping[str, str]  # read-only {"lo": ..., "hi": ...}
    level: str  # "individual" | "group" | "dyadic"
    items: tuple[Item, ...]
    # False for instruments whose subscales are distinct constructs (no meaningful overall mean)
    has_total: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> Instrument:
        """Build and validate an instrument from its item-file mapping."""
        iid = d.get("id", "?")
        missing = [k for k in _FIELDS if k not in d]
        if missing:
            raise ValueError(f"{iid}: missing fields {missing}")
        lo, hi = (int(x) for x in d["scale"])
        if lo >= hi:
            raise ValueError(f"{iid}: scale must be [lo, hi] with lo < hi")
        anchors = {k: str(v) for k, v in d["anchors"].items()}
        if set(anchors) != {"lo", "hi"}:
            raise ValueError(f"{iid}: anchors need exactly 'lo' and 'hi'")
        level = d["level"]
        if level not in LEVELS:
            raise ValueError(f"{iid}: level must be one of {LEVELS}")
        items = tuple(Item(str(it["id"]), str(it["text"]), it["keyed"], it.get("subscale"))
                      for it in d["items"])  # fmt: skip
        ids = [it.id for it in items]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"{iid}: item ids must be non-empty and unique")
        placeholder = _PLACEHOLDER.get(level)
        for it in items:
            if it.keyed not in ("+", "-"):
                raise ValueError(f"{iid}: item {it.id!r} keyed must be '+' or '-'")
            if "@" in it.id or "]" in it.id:
                raise ValueError(f"{iid}: item id {it.id!r} may not contain '@' or ']'")
            if placeholder and placeholder not in it.text:
                raise ValueError(f"{iid}: {level} item {it.id!r} must mention {placeholder}")
        has_total = d.get("total", True)
        if not isinstance(has_total, bool):
            raise TypeError(f"{iid}: total must be true or false, got {has_total!r}")
        return cls(str(d["id"]), str(d["name"]), str(d["construct"]), str(d["source"]),
                   (lo, hi), MappingProxyType(anchors), level, items, has_total)  # fmt: skip

    @classmethod
    def load(cls, name: str) -> Instrument:
        return _load(name)

    def score(self, answers: dict[str, int | None]) -> dict[str, float | None]:
        """Mean of reverse-keyed (lo + hi - x for '-') answers: total (unless the instrument
        has none) and per subscale."""
        lo, hi = self.scale
        total: list[int] = []
        subs: dict[str, list[int]] = {}
        for it in self.items:
            if it.subscale is not None:
                subs.setdefault(it.subscale, [])
            x = answers.get(it.id)
            if x is None:
                continue
            v = lo + hi - x if it.keyed == "-" else x
            total.append(v)
            if it.subscale is not None:
                subs[it.subscale].append(v)
        out: dict[str, float | None] = {"total": _mean(total)} if self.has_total else {}
        out.update({name: _mean(vals) for name, vals in subs.items()})
        return out


@cache
def _load(name: str) -> Instrument:
    path = resources.files(__package__).joinpath("data", f"{name}.yaml")
    if not path.is_file():
        raise KeyError(f"unknown instrument {name!r}")
    return Instrument.from_dict(yaml.safe_load(path.read_text(encoding="utf-8")))


def _mean(values: list[int]) -> float | None:
    return sum(values) / len(values) if values else None


# --- administration -----------------------------------------------------------------------


def _feeling(agent: Agent) -> str:
    a = agent.affect
    if not a:
        return ""
    return (
        f"\n## How you feel\n{a['emotion']} "
        f"(valence {a['valence']:+.2f}, arousal {a['arousal']:.2f})\n"
    )


def _prompt(agent: Agent, *, tick: int, title: str, query: str, instructions: str,
            scale: tuple[int, int], anchors: tuple[str, str],
            items: list[tuple[str, str]]) -> str:  # fmt: skip
    found = agent.memory.retrieve(query, k=MEMORY_K, now_tick=tick)
    memories = "\n".join(f"- {e.text}" for e in found) or "Nothing in particular."
    return render(
        "questionnaire",
        persona=agent.describe(),
        feeling=_feeling(agent),
        memories=memories,
        title=title,
        instructions=instructions,
        lo=scale[0],
        hi=scale[1],
        lo_anchor=anchors[0],
        hi_anchor=anchors[1],
        items="\n".join(f"- [{iid}] {text}" for iid, text in items),
    )


def _key(key: object) -> str:
    """An answer key as the item id: surrounding whitespace and square brackets removed."""
    return str(key).strip().strip("[]").strip()


def _ask(client: LLMClient, agent: Agent, prompt: str, max_tokens: int | None = None) -> dict | None:
    """The raw answers object (keys normalised), or None if the reply could not be parsed."""
    data = complete_json(client, prompt, purpose="questionnaire", agent_id=agent.id,
                         required=("answers",), max_tokens=max_tokens)  # fmt: skip
    answers = data.get("answers") if data is not None else None
    if not isinstance(answers, dict):
        return None
    out: dict[str, object] = {}
    for k, v in answers.items():
        out.setdefault(_key(k), v)
    return out


def _valid(value: object, scale: tuple[int, int]) -> int | None:
    """A whole number on the scale (ints, int-valued floats, numeric strings), else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if isinstance(value, float):
        if not math.isfinite(value) or value != int(value):
            return None
        value = int(value)
    if not isinstance(value, int):
        return None
    return value if scale[0] <= value <= scale[1] else None


def administer(
    agent: Agent,
    instrument: Instrument,
    *,
    tick: int,
    day: int,
    client: LLMClient,
    groups: list[tuple[str, str, str]] | None = None,
    targets: list[tuple[str, str]] | None = None,
    max_tokens: int | None = None,
    former_groups: list[tuple[str, str, str]] | None = None,
) -> list[dict]:
    """Ask `agent` one instrument in a single questionnaire call; one record per unit.

    Individual instruments yield one record. Group instruments are asked about each
    `(scope_kind, scope_id, group_name)` in `groups` and then in `former_groups` (groups the
    agent was excluded from; records carry `former_member`), dyadic ones about each
    `(agent_id, name)` in `targets`; items are expanded per unit as `<item_id>@<unit_id>`
    and each unit gets its own record. No units means no call and no records.

    Answers are coerced to whole numbers where unambiguous; anything missing, non-numeric
    or off the scale becomes None and is listed in the record's `missing_items`.
    """
    if instrument.level == "group":
        units = [(sid, {"group_scope": kind, "group_id": sid, "former_member": former},
                  {"group": gname})
                 for former, unit_groups in ((False, groups), (True, former_groups))
                 for kind, sid, gname in unit_groups or []]  # fmt: skip
    elif instrument.level == "dyadic":
        units = [(tid, {"target_id": tid}, {"target": tname}) for tid, tname in targets or []]
    else:
        units = [(None, {}, None)]
    if not units:
        return []

    items: list[tuple[str, str]] = []
    for uid, _, subst in units:
        for it in instrument.items:
            if uid is None:
                items.append((it.id, it.text))
            else:
                items.append((f"{it.id}@{uid}", Template(it.text).substitute(subst)))

    prompt = _prompt(
        agent, tick=tick, title=instrument.name,
        query=f"{instrument.name} {instrument.construct}",
        instructions=_INSTRUCTIONS[instrument.level], scale=instrument.scale,
        anchors=(instrument.anchors["lo"], instrument.anchors["hi"]), items=items,
    )  # fmt: skip
    raw = _ask(client, agent, prompt, max_tokens)

    records = []
    for uid, fields, _ in units:
        answers = {}
        for it in instrument.items:
            key = it.id if uid is None else f"{it.id}@{uid}"
            answers[it.id] = _valid(raw.get(key), instrument.scale) if raw is not None else None
        rec = {
            "type": "measure",
            "instrument": instrument.id,
            "level": instrument.level,
            "agent_id": agent.id,
            "tick": tick,
            "day": day,
            **fields,
            "answers": answers,
            "missing_items": [k for k, v in answers.items() if v is None],
            "scores": instrument.score(answers),
        }
        if raw is None:
            rec["parse_failure"] = True
        records.append(rec)
    return records


def administer_attitude_probe(agent: Agent, probe: AttitudeProbe, *, tick: int, day: int,
                              client: LLMClient, max_tokens: int | None = None) -> dict:  # fmt: skip
    """Ask one configured attitude question as a one-item out-of-world survey."""
    scale = (int(probe.scale[0]), int(probe.scale[1]))
    prompt = _prompt(
        agent, tick=tick, title="Opinion question", query=f"{probe.id} {probe.question}",
        instructions=_INSTRUCTIONS["attitude"], scale=scale, anchors=_PROBE_ANCHORS,
        items=[(probe.id, probe.question)],
    )  # fmt: skip
    raw = _ask(client, agent, prompt, max_tokens)
    value = _valid(raw.get(probe.id), scale) if raw is not None else None
    rec = {
        "type": "attitude",
        "probe_id": probe.id,
        "agent_id": agent.id,
        "tick": tick,
        "day": day,
        "value": value,
        "missing_items": [probe.id] if value is None else [],
    }
    if raw is None:
        rec["parse_failure"] = True
    return rec


# --- whom and when to ask -----------------------------------------------------------------


def sociometric_targets(agent_id: str, structure: SocialStructure, graph: RelationshipGraph,
                        k: int, max_targets: int) -> list[str]:  # fmt: skip
    """Agents to rate: the top-`k` most familiar first, then fellow members by id.

    Self is excluded; the selection is capped at `max_targets` and returned sorted.
    """
    fellows = sorted({
        m for kind, sid in structure.groups_of(agent_id) for m in structure.members(kind, sid)
    })  # fmt: skip
    chosen: list[str] = []
    for j in graph.familiar_to(agent_id, k) + fellows:
        if j != agent_id and j not in chosen:
            chosen.append(j)
    return sorted(chosen[: max(max_targets, 0)])


def due_instruments(schedules: dict[str, str | list[int]], day: int, tick_of_day: int,
                    ticks_per_day: int, first_shock_day: int | None,
                    last_day: int) -> list[str]:  # fmt: skip
    """Names in `schedules` due at this (1-based) day and tick of day, sorted.

    `daily`: last tick of each day. `twice_daily`: ticks `ticks_per_day // 2 - 1` and the
    last. `pre_post`: last tick of the day before `first_shock_day` (if any) and of
    `last_day`. A list of days: last tick of each listed day.
    """
    last_tick = ticks_per_day - 1
    is_last = tick_of_day == last_tick
    due = []
    for name, sched in schedules.items():
        if sched == "daily":
            hit = is_last
        elif sched == "twice_daily":
            hit = tick_of_day in (ticks_per_day // 2 - 1, last_tick)
        elif sched == "pre_post":
            pre = first_shock_day is not None and day == first_shock_day - 1
            hit = is_last and (pre or day == last_day)
        elif isinstance(sched, list):
            hit = is_last and day in sched
        else:
            raise ValueError(f"unknown schedule {sched!r} for {name!r}")
        if hit:
            due.append(name)
    return sorted(due)
