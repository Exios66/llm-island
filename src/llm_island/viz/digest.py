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

from llm_island.analysis.load import NEGATIVE_AFFECT, POSITIVE_AFFECT, shock_cohort
from llm_island.sim.tone import LABELS
from llm_island.viz.layout import NAME_MAX, build_layout, clip

DIGEST_VERSION = 1
DETAIL_LEVELS = ("full", "short_text", "no_thoughts", "no_text")
MAX_TEXT = {"full": 400, "short_text": 120, "no_thoughts": 120, "no_text": 0}
ERROR_MAX = 400
DETAILS_MIN = 120
DETAILS_MAX_DEPTH = 32
DEEP_MARKER = f"… (nested deeper than {DETAILS_MAX_DEPTH} levels)"
# run_start factor_values: a structured value is clipped like a flat one, within these bounds.
FACTOR_DEPTH_MAX = 6
FACTOR_ITEMS_MAX = 32
DEEP_FACTOR_MARKER = f"… (nested deeper than {FACTOR_DEPTH_MAX} levels)"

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


def clip_details(shock_type: str, details: object, detail: str) -> object:
    """Clip the strings of shock details recursively (free text at its limit, never blanked;
    other strings, such as ids, at NAME_MAX). Dict keys are clipped at NAME_MAX too: a job_loss
    `workplaces` dict is keyed by agent id."""
    limit = max(MAX_TEXT[detail], DETAILS_MIN)
    keys = _FREE_TEXT_KEYS + (("reason",) if shock_type == "job_loss" else ())

    def walk(value: object, free: bool, depth: int) -> object:
        if isinstance(value, (dict, list)) and depth >= DETAILS_MAX_DEPTH:
            return DEEP_MARKER  # too deep to show: a visible clip marker, not the value
        if isinstance(value, dict):
            return {_clipped(k): walk(v, k in keys, depth + 1) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v, free, depth + 1) for v in value]
        if isinstance(value, str):  # free text at its level's limit; ids and labels like names
            return clip(value, limit if free else NAME_MAX)
        return _safe_number(value)  # NaN/Infinity and overflowing ints must not reach the embedded JSON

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


def _factor_values(x: object) -> object:
    """run_start `factor_values` ({factor path: value}) with every string clipped at NAME_MAX,
    dict keys included, at any depth: a structured factor value (a dict or list of config
    choices) is walked like a flat one. Containers are bounded too: at most FACTOR_ITEMS_MAX
    entries each, the top-level dict excepted (then one marker naming how many more there are) and FACTOR_DEPTH_MAX levels
    (then DEEP_FACTOR_MARKER). Numbers and anything else as logged."""
    if not isinstance(x, dict):
        return x

    def walk(value: object, depth: int) -> object:
        if isinstance(value, (dict, list)) and depth >= FACTOR_DEPTH_MAX:
            return DEEP_FACTOR_MARKER
        if isinstance(value, dict):
            items = list(value.items())
            if depth == 0:  # the top level is the factor table itself: every factor is kept
                return {_clipped(k): walk(v, depth + 1) for k, v in items}
            out = {_clipped(k): walk(v, depth + 1) for k, v in items[:FACTOR_ITEMS_MAX]}
            if len(items) > FACTOR_ITEMS_MAX:
                key = "…"
                while key in out:  # never overwrite a real key
                    key = "…" + str(int(key[1:] or 1) + 1)
                out[key] = f"{len(items) - FACTOR_ITEMS_MAX} more"
            return out
        if isinstance(value, list):
            out = [walk(v, depth + 1) for v in value[:FACTOR_ITEMS_MAX]]
            if len(value) > FACTOR_ITEMS_MAX:
                out.append(f"… ({len(value) - FACTOR_ITEMS_MAX} more)")
            return out
        return _clipped(value)

    return walk(x, 0)


def _named(entries: object) -> list[dict]:
    """`[{id, name}]` of the structure entries (groups, workplaces), ids and names clipped."""
    return [{"id": _clipped(x.get("id")), "name": _name(x.get("name"))} for x in _as_list(entries) if isinstance(x, dict)]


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


def _safe_number(x: object) -> object:
    """Numbers as the browser's `JSON.parse` will read them: NaN, infinities and ints too large
    for a float (JS gives Infinity) become `None`. Large finite ints stay: they only lose
    precision beyond 2**53, and clipping them would invent a value."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return x
    try:
        return x if math.isfinite(x) else None
    except OverflowError:
        return None


def _num(x: object) -> float | None:
    """A finite number as a float, else `None`."""
    v = _finite(x)
    return None if v is None else float(v)


def _str(x: object, limit: int = NAME_MAX) -> str | None:
    """A clipped string; anything that is not a string counts as absent."""
    return clip(x, limit) if isinstance(x, str) else None


def _clipped(x: object) -> object:
    """A logged label or id clipped like a name when it is a string; any other value as logged."""
    return clip(x, NAME_MAX) if isinstance(x, str) else x


def _scrub(root: object) -> object:
    """A copy with non-finite floats as `None`, so `allow_nan=False` embedding cannot fail.

    Iterative, so a deep raw value cannot overflow the stack. It never cuts depth: that is
    `clip_details`' job, and its marker reports the true cut depth.
    """
    def fresh(v: object) -> object:
        return {} if isinstance(v, dict) else [] if isinstance(v, list) else v

    result = [fresh(root)]
    stack = [(root, result[0])] if isinstance(root, (dict, list)) else []
    while stack:
        src, dst = stack.pop()
        items = src.items() if isinstance(src, dict) else enumerate(src)
        for k, v in items:
            if isinstance(v, (dict, list)):
                child = fresh(v)
                stack.append((v, child))
            else:
                child = _safe_number(v)
            if isinstance(dst, dict):
                dst[k] = child
            else:
                dst.append(child)
    if isinstance(root, (dict, list)):
        return result[0]
    return _safe_number(root)


def _thought(trace: object, limit: int) -> dict:
    """The typed, clipped inner-state keys of a decision trace that are present and valid."""
    if not isinstance(trace, dict):
        return {}
    out: dict = {}
    appraisal = trace.get("appraisal")
    if isinstance(appraisal, dict):
        emotion = appraisal.get("emotion")
        if isinstance(emotion, str) and emotion:
            out["emotion"] = clip(emotion, limit)
        valence = _num(appraisal.get("valence"))
        if valence is not None:
            out["valence"] = valence
    for src, dst in (
        ("self_perception", "self"),
        ("situation_perception", "situation"),
        ("assessment", "assessment"),
    ):
        text = trace.get(src)
        if isinstance(text, str) and text:
            out[dst] = clip(text, limit)
    return out


def _mood(scores: object) -> float | None:
    """Positive minus negative affect on the 1-7 scale, scaled to [-1, 1]; `None` if unscorable."""
    if not isinstance(scores, dict):
        return None
    means = []
    for names in (POSITIVE_AFFECT, NEGATIVE_AFFECT):
        vals = [v for v in (_num(scores.get(n)) for n in names) if v is not None]
        if not vals:
            return None
        means.append(sum(vals) / len(vals))
    m = (means[0] - means[1]) / 6
    return round(m, 3) if math.isfinite(m) else None


def _tick(x: object) -> int | None:
    """A valid tick (a non-negative int) or `None`: a record without one cannot be placed in time."""
    return x if isinstance(x, int) and not isinstance(x, bool) and 0 <= x and _finite(x) is not None else None


def _agent(index: dict[str, int], x: object) -> int | None:
    return index.get(x) if isinstance(x, str) else None


def _decisions(events: list[dict], index: dict[str, int], limit: int, keep_thoughts: bool) -> list[dict]:
    actions: dict = {}
    parse_failed: set = set()
    for e in events:
        if e.get("type") == "action":
            k = _key(e.get("agent_id"), _tick(e.get("tick")))
            if k is not None:
                actions.setdefault(k, e)
        elif e.get("type") == "parse_failure" and e.get("purpose") == "intent":
            k = _key(e.get("agent_id"), _tick(e.get("tick")))
            if k is not None:
                parse_failed.add(k)

    out = []
    for e in events:
        a, t = _agent(index, e.get("agent_id")), _tick(e.get("tick"))
        if e.get("type") != "decision" or a is None or t is None:
            continue
        intent = e.get("intent") if isinstance(e.get("intent"), dict) else {}
        k = _key(e["agent_id"], t)
        action = actions.get(k) if k is not None else None
        vote = intent.get("vote")
        ok = action.get("ok") if action else None
        out.append(
            {
                "t": t,
                "a": a,
                "kind": _str(intent.get("kind")),
                "text": _text(intent.get("text"), limit),
                "dest": _str(intent.get("destination")),
                "target": _agent(index, intent.get("target")),
                "res": _str(intent.get("resource")),
                "amt": _num(intent.get("amount")),
                "cap": _num(intent.get("cap")),
                "rule": _str(intent.get("rule_id")),
                "vote": vote if isinstance(vote, bool) else None,
                "pf": k in parse_failed,
                "ok": ok if isinstance(ok, bool) else None,
                "reason": _str(action.get("reason")) if action else None,
                "thought": _thought(e.get("trace"), limit) if keep_thoughts else {},
            }
        )
    return out


def _reflections(events: list[dict], index: dict[str, int], limit: int) -> list[dict]:
    out = []
    for e in events:
        a, t = _agent(index, e.get("agent_id")), _tick(e.get("tick"))
        if e.get("type") == "reflection" and a is not None and t is not None:
            out.append({"t": t, "a": a, "text": _text(e.get("text"), limit)})
    return out


def _mood_records(measures: list[dict], index: dict[str, int]) -> list[list]:
    out = []
    for r in measures:
        a, t = _agent(index, r.get("agent_id")), _tick(r.get("tick"))
        if r.get("instrument") != "esm_affect" or a is None or t is None:
            continue
        m = _mood(r.get("scores"))
        if m is not None:
            out.append([t, a, m])
    return out


def _graph(graphs: dict[int, dict], tick_events: list[dict], index: dict[str, int]) -> list[dict]:
    last_tick: dict[int, int] = {}
    for e in tick_events:
        day, t = e.get("day"), _tick(e.get("tick"))
        if isinstance(day, int) and not isinstance(day, bool) and t is not None:
            last_tick[day] = max(t, last_tick.get(day, t))
    out = []
    for day in sorted(graphs):
        if day not in last_tick:
            continue
        edges = []
        for edge in _as_list(graphs[day].get("edges")):
            if not isinstance(edge, dict):
                continue
            src, dst = _agent(index, edge.get("source")), _agent(index, edge.get("target"))
            aff, trust = _num(edge.get("affinity")), _num(edge.get("trust"))
            # the sim clamps affinity to [-1, 1] and trust to [0, 1]: anything else is not a logged value
            if src is None or dst is None or aff is None or trust is None:
                continue
            if not (-1.0 <= aff <= 1.0 and 0.0 <= trust <= 1.0):
                continue
            edges.append([src, dst, round(aff * 100), round(trust * 100), _finite(edge.get("familiarity"))])
        out.append({"day": day, "from_t": last_tick[day], "edges": edges})
    return out


def _rules(events: list[dict], index: dict[str, int]) -> list[dict]:
    out = []
    for e in events:
        t = _tick(e.get("tick"))
        if e.get("type") != "rule" or t is None:
            continue
        if not isinstance(e.get("event"), str) or not isinstance(e.get("rule_id"), str):
            continue
        out.append(
            {
                "t": t,
                "event": _str(e["event"]),
                "loc": _str(e.get("location_id")),
                "id": _str(e["rule_id"]),
                "resource": _str(e.get("resource")),
                "cap": _num(e.get("max_take_per_agent_per_day")),
                "proposer": _agent(index, e.get("proposer_id")),
            }
        )
    return out


def _votes(events: list[dict], index: dict[str, int]) -> list[dict]:
    out = []
    for e in events:
        if e.get("type") != "action" or e.get("kind") != "vote" or e.get("ok") is not True:
            continue
        intent = e.get("intent") if isinstance(e.get("intent"), dict) else {}
        a, t = _agent(index, e.get("agent_id")), _tick(e.get("tick"))
        rule_id = e.get("rule_id") if isinstance(e.get("rule_id"), str) else intent.get("rule_id")
        if a is not None and t is not None and isinstance(rule_id, str) and isinstance(intent.get("vote"), bool):
            out.append(
                {"t": t, "a": a, "rule": _str(rule_id), "yes": intent["vote"], "loc": _str(e.get("location_id"))}
            )
    return out


def build_digest(run: RunFiles, detail: str = "full", *, layout: dict | None = None) -> dict:
    if detail not in MAX_TEXT:
        raise ValueError(f"unknown detail level {detail!r}")
    limit = MAX_TEXT[detail]
    events = run.events
    tick_events = [e for e in events if e.get("type") == "tick" and _tick(e.get("tick")) is not None]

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
                "id": clip(aid, NAME_MAX),
                "name": clip(p["name"] if p.get("name") not in (None, "") else aid, NAME_MAX),
                "age": p.get("age"),
                "occupation": _text(p.get("occupation"), limit),
                "worldview": _text(p.get("worldview"), limit),
                "reaction_style": _text(p.get("reaction_style"), limit),
                "household": household_of.get(aid, -1),
                "workplace": workplace_of.get(aid),
                "groups": groups_of.get(aid, []),
                "model": _clipped(asg.get("model")),
                "logic": _clipped(asg.get("logic")),
            }
        )

    ticks = []
    for e in tick_events:
        locs = _locations(e)
        ticks.append(
            {
                "t": e["tick"],
                "day": e.get("day"),
                "time": _clipped(e.get("time")),
                "hour": _hour(e.get("time")),
                "loc": [_clipped(locs.get(a)) for a in agent_ids],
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
        if e.get("type") != "conversation" or _tick(e.get("tick")) is None:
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
                "id": _clipped(e.get("id")),
                "t": e["tick"],
                "loc": _clipped(e.get("location_id")),
                "p": idx(e.get("participant_ids")),
                "ended_by": _clipped(e.get("ended_by")),
                "u": utterances,
            }
        )

    shocks = []
    for e in events:
        if e.get("type") != "shock" or _tick(e.get("tick")) is None:
            continue
        try:
            about = idx(shock_cohort(e))
        except (KeyError, TypeError, AttributeError):
            about = []
        shock_type = e.get("shock_type")
        shocks.append(
            {
                "t": e["tick"],
                "day": e.get("day"),
                "type": _clipped(shock_type),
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
            "ticks_completed": _tick(end_event.get("ticks_completed")),
            "error": clip(end_event["error"], ERROR_MAX) if end_event.get("error") is not None else None,
        }
        if end_event
        else None
    )
    keep_thoughts = detail in ("full", "short_text")
    resources = _resources(run, events, index)
    digest = {
        "v": DIGEST_VERSION,
        "meta": {
            "experiment": _clipped(start.get("experiment")),
            "condition": _clipped(start.get("condition")),
            "seed": start.get("seed"),
            "factor_values": _factor_values(start.get("factor_values")),
            "end": end,
            "n_ticks": len(tick_events),
            "detail": detail,
            "missing": list(run.missing),
            "skipped_lines": run.skipped_lines,
            "parse_failures": sum(e.get("type") == "parse_failure" for e in events),
        },
        "agents": agents,
        "households": [{"id": _clipped(h.get("id")), "home": _clipped(h.get("home_id"))} for h in households],
        # names by scope id, for the shock banner's scopes ("group Garden Club (g00)")
        "groups": _named(structure.get("groups")),
        "workplaces": _named(structure.get("workplaces")),
        "ticks": ticks,
        "conversations": conversations,
        "shocks": shocks,
        "decisions": _decisions(events, index, limit, keep_thoughts),
        "reflections": _reflections(events, index, limit) if keep_thoughts else [],
        "mood": _mood_records(run.measures, index),
        "graph": _graph(run.graphs, tick_events, index),
        "resources": resources,
        "rules": _rules(events, index),
        "votes": _votes(events, index),
    }
    scrubbed = _scrub(digest)
    if layout is None:  # the size ladder builds it once and passes it for every detail level
        seen = [x for t in ticks for x in t["loc"]]
        seen += [c["loc"] for c in conversations] + [r["loc"] for r in digest["rules"]]
        seen += [v["loc"] for v in digest["votes"]]
        layout = build_layout(run.structure, resources, seen)
    scrubbed["layout"] = layout  # attached after the scrub so a passed-in layout is the same object
    return scrubbed


def _resources(run: RunFiles, events: list[dict], index: dict[str, int]) -> list[dict]:
    """Per-resource stock history: logged states, shock-reported stock, ledger, configured initial.

    Resources are keyed by their full name (`id`); `name` is the clipped display label.
    """
    out: dict[str, dict] = {}

    def entry(name: str) -> dict:
        return out.setdefault(
            name,
            {
                "id": name,
                "name": clip(name, NAME_MAX),
                "scope": None,
                "scope_id": None,
                "initial": None,
                "init_capacity": None,
                "states": [],
                "shock_stock": [],
                "ledger": [],
            },
        )

    for r in _as_list(run.config.get("resources") if run.config else None):
        if isinstance(r, dict) and isinstance(r.get("name"), str):
            e = entry(r["name"])
            e["scope"], e["scope_id"] = _str(r.get("scope")), _str(r.get("scope_id"))
            e["initial"], e["init_capacity"] = _num(r.get("quantity")), _num(r.get("capacity"))

    for r in run.resources:
        name, t = r.get("resource"), _tick(r.get("tick"))
        if not isinstance(name, str) or t is None:
            continue
        if r.get("type") == "state":
            quantity = _num(r.get("quantity"))
            if quantity is None:
                continue
            e = entry(name)
            if e["scope"] is None:
                e["scope"], e["scope_id"] = _str(r.get("scope")), _str(r.get("scope_id"))
            e["states"].append([t, quantity, _num(r.get("capacity")), _num(r.get("cap"))])
        elif r.get("type") == "ledger":
            agent, amount = r.get("agent_id"), _num(r.get("amount"))
            if isinstance(agent, str) and agent in index and amount is not None and isinstance(r.get("op"), str):
                entry(name)["ledger"].append([t, index[agent], _str(r["op"]), amount, r.get("secret") is True])

    # Timeline per resource, ordered (tick, phase, n): a tick's shocks run at its start
    # (sim/game_master.py:146-148), in event then effect order (sim/shocks.py:363-366); the
    # day-end state rows are written at its end (game_master.py:660-663).
    stock_pts: dict[str, list[tuple]] = {}
    cap_pts: dict[str, list[tuple]] = {}
    for name, e in out.items():
        stock_pts[name] = [((s[0], 1, 0), s[1]) for s in e["states"]]
        cap_pts[name] = [((s[0], 1, 0), s[2]) for s in e["states"]]
        if e["init_capacity"] is not None:
            cap_pts[name].append(((-1, 0, 0), e["init_capacity"]))

    def before(points: list[tuple], key: tuple) -> object:
        earlier = [p for p in points if p[0] < key]
        return max(earlier, key=lambda p: p[0])[1] if earlier else None

    n = 0
    for ev in events:
        if ev.get("type") != "shock" or not isinstance(ev.get("details"), dict):
            continue
        t, details = _tick(ev.get("tick")), ev["details"]
        if t is None:
            continue
        logged = ev.get("shock_type") == "resource_scarcity"  # its quantity is already the clamped stock
        effects = [{"resource": details.get("resource"), "quantity": details.get("quantity")}] if logged else []
        if ev.get("shock_type") == "custom":
            effects = [x for x in _as_list(details.get("effects")) if isinstance(x, dict) and x.get("op") == "set_param"]
        for x in effects:
            if not isinstance(x.get("resource"), str):
                continue
            n += 1
            key = (t, 0, n)
            name = x["resource"]
            e = entry(name)
            stock_pts.setdefault(name, [])
            cap_pts.setdefault(name, [])
            quantity, capacity = _num(x.get("quantity")), _num(x.get("capacity"))
            if capacity is not None:
                effective = capacity
            else:
                known = before(cap_pts[name], key)
                effective = known if isinstance(known, float) else None
            if quantity is not None:
                point = quantity if effective is None else min(quantity, effective)
                e["shock_stock"].append([t, point, point != quantity and not logged])
                stock_pts[name].append((key, point))
            elif capacity is not None:
                latest = before(stock_pts[name], key)
                if isinstance(latest, float) and latest > capacity:
                    e["shock_stock"].append([t, capacity, True])
                    stock_pts[name].append((key, capacity))
            if capacity is not None:
                cap_pts[name].append((key, capacity))
    return [out[name] for name in sorted(out)]
