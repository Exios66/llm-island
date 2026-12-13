"""Tolerant reading of a run directory and its compact digest for the voxel viewer.

The digest holds only what the run's files contain. Missing data stays missing (`None`,
empty list), free text is only ever clipped (ending in an ellipsis) or, at the `no_text`
level, omitted as `""`.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from llm_island.analysis.load import shock_cohort
from llm_island.sim.tone import LABELS

DIGEST_VERSION = 1
DETAIL_LEVELS = ("full", "short_text", "no_thoughts", "no_text")
MAX_TEXT = {"full": 400, "short_text": 120, "no_thoughts": 120, "no_text": 0}
NAME_MAX = 80
ERROR_MAX = 400
DETAILS_MIN = 120
DETAILS_MAX_DEPTH = 32

_FREE_TEXT_KEYS = ("text", "claim", "item", "place")
_TIME_RE = re.compile(r"(\d{1,2}):(\d{2})")
_DAY_FILE_RE = re.compile(r"^day_(\d+)\.json$")


class NotARunError(ValueError):
    """The directory has no `events.jsonl`."""


@dataclass
class RunFiles:
    run_dir: Path
    events: list[dict] = field(default_factory=list)
    tone: list[dict] = field(default_factory=list)
    resources: list[dict] = field(default_factory=list)
    measures: list[dict] = field(default_factory=list)
    structure: dict | None = None
    personas: list[dict] = field(default_factory=list)
    assignment: dict = field(default_factory=dict)
    config: dict | None = None
    graphs: dict[int, dict] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    skipped_lines: int = 0


def _reject_constant(token: str) -> object:
    """Run logs are written with `allow_nan=False`: NaN and infinities mean a corrupt record."""
    raise ValueError(f"non-standard JSON constant {token}")


def _loads(text: str | bytes) -> object:
    return json.loads(text, parse_constant=_reject_constant)


def read_jsonl_tolerant(path: Path) -> tuple[list[dict], int]:
    """Records in file order and the number of skipped lines.

    Blank lines are ignored; undecodable lines and non-dict values are skipped and counted.
    """
    records: list[dict] = []
    skipped = 0
    with Path(path).open("rb") as f:
        for raw in f:
            if not raw.strip():
                continue
            try:
                value = _loads(raw.decode("utf-8"))
            except (ValueError, RecursionError):  # bad JSON, bad UTF-8, absurd nesting
                skipped += 1
                continue
            if isinstance(value, dict):
                records.append(value)
            else:
                skipped += 1
    return records, skipped


def _read_json(path: Path) -> object | None:
    try:
        return _loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None


def load_run(run_dir: Path) -> RunFiles:
    run_dir = Path(run_dir)
    events_path = run_dir / "events.jsonl"
    if not events_path.is_file():
        raise NotARunError(f"{run_dir} has no events.jsonl")
    run = RunFiles(run_dir=run_dir)
    run.events, run.skipped_lines = read_jsonl_tolerant(events_path)
    missing: list[str] = []

    for name, attr in (
        ("tone.jsonl", "tone"),
        ("resources.jsonl", "resources"),
        ("measures.jsonl", "measures"),
    ):
        path = run_dir / name
        if path.is_file():
            records, skipped = read_jsonl_tolerant(path)
            setattr(run, attr, records)
            run.skipped_lines += skipped
        else:
            missing.append(name)

    structure = _read_json(run_dir / "structure.json")
    if isinstance(structure, dict):
        run.structure = structure
    else:
        missing.append("structure.json")
    personas = _read_json(run_dir / "personas.json")
    if isinstance(personas, list):
        run.personas = [p for p in personas if isinstance(p, dict) and isinstance(p.get("id"), str) and p["id"]]
    else:
        missing.append("personas.json")
    assignment = _read_json(run_dir / "assignment.json")
    if isinstance(assignment, dict):
        run.assignment = assignment
    else:
        missing.append("assignment.json")
    try:
        config = yaml.safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError, yaml.YAMLError):
        config = None
    if isinstance(config, dict):
        run.config = config
    else:
        missing.append("config.resolved.yaml")

    for path in sorted((run_dir / "graph").glob("day_*.json")):
        m = _DAY_FILE_RE.match(path.name)
        snap = _read_json(path)
        if m and isinstance(snap, dict):
            run.graphs[int(m.group(1))] = snap
    if not run.graphs:
        missing.append("graph/")
    run.missing = sorted(missing)
    return run


def clip(text: object, limit: int) -> str:
    """Clip to `limit` code points, ending in an ellipsis. `limit == 0` omits (returns "")."""
    if text is None or limit <= 0:
        return ""
    s = text if isinstance(text, str) else str(text)
    return s if len(s) <= limit else s[:limit] + "…"


def clip_details(shock_type: str, details: object, detail: str) -> object:
    """Clip the free-text strings of shock details recursively; never blank them."""
    limit = max(MAX_TEXT[detail], DETAILS_MIN)
    keys = _FREE_TEXT_KEYS + (("reason",) if shock_type == "job_loss" else ())

    def walk(value: object, free: bool, depth: int) -> object:
        if isinstance(value, (dict, list)) and depth >= DETAILS_MAX_DEPTH:
            return "…"  # too deep to show: a visible clip marker, not the value
        if isinstance(value, dict):
            return {k: walk(v, k in keys, depth + 1) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v, free, depth + 1) for v in value]
        if free and isinstance(value, str):
            return clip(value, limit)
        return value

    return walk(details, False, 0)


def _as_list(x: object) -> list:
    """`x` if it is a list, else `[]`: log data of the wrong shape counts as absent."""
    return x if isinstance(x, list) else []


def _key(*parts: object) -> tuple | None:
    """A dict key from log values, or `None` when one of them is unhashable."""
    try:
        hash(parts)
    except TypeError:
        return None
    return parts


def _text(x: object, limit: int) -> str | None:
    """Clipped free text; missing text stays `None`, present text is `""` only at limit 0."""
    return None if x is None else clip(x, limit)


def _name(x: object) -> str | None:
    """A clipped name; a missing name stays `None`."""
    return None if x is None else clip(x, NAME_MAX)


def _locations(tick_event: dict) -> dict:
    locs = tick_event.get("locations")
    return locs if isinstance(locs, dict) else {}


def _hour(time: object) -> float | None:
    m = _TIME_RE.search(time) if isinstance(time, str) else None
    return int(m.group(1)) + int(m.group(2)) / 60 if m else None


def _finite(x: object) -> object:
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        return None
    try:
        return x if math.isfinite(x) else None
    except (OverflowError, TypeError, ValueError):  # an int too large for a float
        return None


def build_digest(run: RunFiles, detail: str = "full", *, layout: dict | None = None) -> dict:
    if detail not in MAX_TEXT:
        raise ValueError(f"unknown detail level {detail!r}")
    limit = MAX_TEXT[detail]
    events = run.events
    tick_events = [e for e in events if e.get("type") == "tick"]

    ids = {str(p["id"]) for p in run.personas}
    for e in tick_events:
        ids.update(str(k) for k in _locations(e))
    agent_ids = sorted(ids)
    index = {a: i for i, a in enumerate(agent_ids)}
    personas = {str(p["id"]): p for p in run.personas}

    def idx(items: object) -> list[int]:
        if not isinstance(items, (list, tuple)):
            return []
        return [index[x] for x in items if isinstance(x, str) and x in index]

    structure = run.structure or {}
    households = [h for h in _as_list(structure.get("households")) if isinstance(h, dict)]
    def members(entry: dict) -> list[str]:
        raw = entry.get("member_ids")
        return [m for m in raw if isinstance(m, str)] if isinstance(raw, list) else []

    household_of: dict[str, int] = {}
    for hi, h in enumerate(households):
        for m in members(h):
            household_of.setdefault(m, hi)
    workplace_of: dict[str, str] = {}
    for w in _as_list(structure.get("workplaces")):
        if isinstance(w, dict):
            for m in members(w):
                workplace_of.setdefault(m, _name(w.get("name")))
    groups_of: dict[str, list[str]] = {}
    for g in _as_list(structure.get("groups")):
        if isinstance(g, dict) and g.get("name") is not None:  # an unnamed group has nothing to show
            for m in members(g):
                groups_of.setdefault(m, []).append(_name(g.get("name")))

    agents = []
    for aid in agent_ids:
        p = personas.get(aid, {})
        asg = run.assignment.get(aid) if isinstance(run.assignment.get(aid), dict) else {}
        agents.append(
            {
                "id": aid,
                "name": clip(p["name"], NAME_MAX) if p.get("name") not in (None, "") else aid,
                "age": p.get("age"),
                "occupation": _text(p.get("occupation"), limit),
                "worldview": _text(p.get("worldview"), limit),
                "reaction_style": _text(p.get("reaction_style"), limit),
                "household": household_of.get(aid, -1),
                "workplace": workplace_of.get(aid),
                "groups": groups_of.get(aid, []),
                "model": asg.get("model"),
                "logic": asg.get("logic"),
            }
        )

    ticks = []
    for e in tick_events:
        locs = _locations(e)
        ticks.append(
            {
                "t": e.get("tick"),
                "day": e.get("day"),
                "time": e.get("time"),
                "hour": _hour(e.get("time")),
                "loc": [locs.get(a) for a in agent_ids],
            }
        )

    tone = {}
    for r in run.tone:
        k = _key(r.get("conversation_id"), r.get("turn"))
        if k is not None and r.get("label") in LABELS:
            tone[k] = r
    # The sim logs neutral fallback tone rows for turns the rating reply did not rate and
    # names them in a `parse_failure` (purpose "tone"): `unrated_turns` for a partial reply,
    # every turn of the conversation otherwise (sim/game_master.py `_converse`).
    unrated_all: set = set()
    unrated_turns: set = set()
    for e in events:
        if e.get("type") != "parse_failure" or e.get("purpose") != "tone":
            continue
        cid = e.get("conversation_id")
        if not isinstance(cid, str):
            continue
        if e.get("partial") is True:
            unrated_turns.update(
                k for t in _as_list(e.get("unrated_turns")) if (k := _key(cid, t)) is not None
            )
        else:
            unrated_all.add(cid)

    conversations = []
    for e in events:
        if e.get("type") != "conversation":
            continue
        utterances = []
        for u in _as_list(e.get("utterances")):
            if not isinstance(u, dict):
                continue
            sid = u.get("speaker_id")
            speaker = index.get(sid) if isinstance(sid, str) else None
            if speaker is None:
                continue
            k = _key(e.get("id"), u.get("turn"))
            row = tone.get(k) if k is not None else None
            if row and (e.get("id") in unrated_all or k in unrated_turns):
                row = None  # a fallback row, not a rating
            utterances.append(
                {
                    "s": speaker,
                    "text": _text(u.get("text"), limit),
                    "tone": row["label"] if row else None,
                    "val": _finite(row.get("valence")) if row else None,
                }
            )
        conversations.append(
            {
                "id": e.get("id"),
                "t": e.get("tick"),
                "loc": e.get("location_id"),
                "p": idx(e.get("participant_ids")),
                "ended_by": e.get("ended_by"),
                "u": utterances,
            }
        )

    shocks = []
    for e in events:
        if e.get("type") != "shock":
            continue
        try:
            about = idx(shock_cohort(e))
        except (KeyError, TypeError, AttributeError):
            about = []
        shock_type = e.get("shock_type")
        shocks.append(
            {
                "t": e.get("tick"),
                "day": e.get("day"),
                "type": shock_type,
                "targets": idx(e.get("targets")),
                "controls": idx(e.get("controls")),
                "about": about,
                "details": clip_details(str(shock_type), e.get("details"), detail),
            }
        )

    start = next((e for e in events if e.get("type") == "run_start"), {})
    end_event = next((e for e in reversed(events) if e.get("type") == "run_end"), None)
    end = (
        {
            "reason": end_event.get("reason"),
            "ticks_completed": end_event.get("ticks_completed"),
            "error": clip(end_event["error"], ERROR_MAX) if end_event.get("error") is not None else None,
        }
        if end_event
        else None
    )
    digest = {
        "v": DIGEST_VERSION,
        "meta": {
            "experiment": start.get("experiment"),
            "condition": start.get("condition"),
            "seed": start.get("seed"),
            "factor_values": start.get("factor_values"),
            "end": end,
            "n_ticks": len(tick_events),
            "detail": detail,
            "missing": list(run.missing),
            "skipped_lines": run.skipped_lines,
            "parse_failures": sum(e.get("type") == "parse_failure" for e in events),
        },
        "agents": agents,
        "households": [{"id": h.get("id"), "home": h.get("home_id")} for h in households],
        "ticks": ticks,
        "conversations": conversations,
        "shocks": shocks,
    }
    if layout is not None:
        digest["layout"] = layout
    return digest
