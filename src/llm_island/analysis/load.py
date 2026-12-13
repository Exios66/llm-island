"""Load a run directory into pandas frames and a derived-data container."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import pandas as pd

NEGATIVE_AFFECT = ("anger", "disgust", "fear", "anxiety", "sadness", "loneliness")
POSITIVE_AFFECT = ("relaxation", "happiness", "desire")

MEASURE_COLUMNS = ["agent_id", "day", "tick", "instrument", "level", "scope", "group_id",
                   "former_member", "target_id", "score_name", "value"]
ATTITUDE_COLUMNS = ["agent_id", "day", "tick", "probe_id", "value"]
TONE_COLUMNS = ["conversation_id", "tick", "day", "location_id", "speaker", "speaker_id",
                "listeners", "label", "valence", "blame", "gossip_about", "exclusion",
                "support_offer", "mentions", "rumour_ids", "turn"]


@dataclass
class RunData:
    run_dir: Path
    events: pd.DataFrame
    measures: pd.DataFrame
    attitudes: pd.DataFrame
    tone: pd.DataFrame
    resources: pd.DataFrame
    assignment: dict
    graphs: dict[int, nx.DiGraph]
    structure_groups: dict[str, list[str]]
    shock_events: list[dict]
    shock_targets: set[str]
    excluded_agents: set[str]
    shocked_cohort: set[str] = field(default_factory=set)
    agents: list[str] = field(default_factory=list)
    # Agents logged as controls by any shock (eligible but not targeted), minus the shocked
    # cohort and minus every agent any shock targeted; everyone when the run had no shock.
    control_cohort: set[str] = field(default_factory=set)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _frame(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(rows)
    for c in columns:
        if c not in df.columns:
            df[c] = None
    return df


def _read_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def measures_to_long(records: list[dict]) -> pd.DataFrame:
    """One row per instrument score, plus derived negative/positive affect composites."""
    rows: list[dict] = []
    for r in records:
        if r.get("type") != "measure":
            continue
        base = {"agent_id": r.get("agent_id"), "day": r.get("day"), "tick": r.get("tick"),
                "instrument": r.get("instrument"), "level": r.get("level"),
                "scope": r.get("group_scope"), "group_id": r.get("group_id"),
                "former_member": r.get("former_member"), "target_id": r.get("target_id")}
        scores = r.get("scores") or {}
        for name, value in scores.items():
            if value is None:
                continue
            rows.append({**base, "score_name": name, "value": float(value)})
        if r.get("instrument") == "esm_affect":
            for label, parts in (("negative_affect", NEGATIVE_AFFECT),
                                 ("positive_affect", POSITIVE_AFFECT)):
                vals = [scores[p] for p in parts if scores.get(p) is not None]
                if vals:
                    rows.append({**base, "score_name": label, "value": float(sum(vals) / len(vals))})
    df = _frame(rows, MEASURE_COLUMNS)
    df["value"] = pd.to_numeric(df["value"])
    return df


_FOCAL_AGENT = ("exclusion", "leader_change", "betrayal")


def shock_cohort(event: dict) -> list[str]:
    """The agents a shock event is about: the "shocked" cohort compared with controls.

    exclusion: the excluded agent; leader_change: the new leader; betrayal: the betrayer
    (nobody if the take failed, `details.ok` false: nothing happened and nobody was told);
    rumour: its subject (`details.about`; nobody if it has none); job_loss, mugging,
    resource_scarcity and custom: the targeted agents.
    """
    kind = event.get("shock_type")
    details = event.get("details") or {}
    if kind == "betrayal" and details.get("ok") is False:
        return []
    if kind in _FOCAL_AGENT:
        return [details["agent"]] if details.get("agent") else []
    if kind == "rumour":
        return [details["about"]] if details.get("about") else []
    return sorted(event.get("targets") or [])


def _structure_groups(structure: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for key, kind in (("households", "household"), ("workplaces", "workplace"), ("groups", None)):
        for entry in structure.get(key, []) or []:
            k = kind or entry.get("kind") or "group"
            out[f"{k}:{entry['id']}"] = list(entry.get("member_ids", []))
    return out


def _graph_from_snapshot(snap: dict) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(snap.get("nodes", []))
    for e in snap.get("edges", []):
        g.add_edge(e["source"], e["target"], affinity=e["affinity"], trust=e.get("trust"),
                   familiarity=e.get("familiarity"), last_tick=e.get("last_tick"))
    return g


def load_run(run_dir: str | Path) -> RunData:
    run_dir = Path(run_dir)
    events_rows = read_jsonl(run_dir / "events.jsonl")
    measure_rows = read_jsonl(run_dir / "measures.jsonl")
    attitude_rows = [{**r, "value": r.get("value")} for r in measure_rows
                     if r.get("type") == "attitude"]
    assignment = _read_json(run_dir / "assignment.json", {})

    graphs: dict[int, nx.DiGraph] = {}
    for p in sorted((run_dir / "graph").glob("day_*.json")):
        m = re.search(r"day_(\d+)", p.name)
        if m:
            graphs[int(m.group(1))] = _graph_from_snapshot(json.loads(p.read_text()))

    shock_events = [e for e in events_rows if e.get("type") == "shock"]
    shock_targets: set[str] = set()
    cohort: set[str] = set()
    controls: set[str] = set()
    excluded: set[str] = set()
    for e in shock_events:
        shock_targets |= set(e.get("targets") or [])
        cohort |= set(shock_cohort(e))
        controls |= set(e.get("controls") or [])
        if e.get("shock_type") == "exclusion" and (e.get("details") or {}).get("agent"):
            excluded.add(e["details"]["agent"])

    attitudes = _frame(attitude_rows, ATTITUDE_COLUMNS)[ATTITUDE_COLUMNS]
    attitudes["value"] = pd.to_numeric(attitudes["value"])
    return RunData(
        run_dir=run_dir,
        events=_frame(events_rows, ["type", "day", "tick"]),
        measures=measures_to_long(measure_rows),
        attitudes=attitudes,
        tone=_frame(read_jsonl(run_dir / "tone.jsonl"), TONE_COLUMNS),
        resources=_frame(read_jsonl(run_dir / "resources.jsonl"), ["type"]),
        assignment=assignment,
        graphs=graphs,
        structure_groups=_structure_groups(_read_json(run_dir / "structure.json", {})),
        shock_events=shock_events,
        shock_targets=shock_targets,
        excluded_agents=excluded,
        shocked_cohort=cohort,
        agents=sorted(assignment),
        # A focal shock's told targets are not in the shocked cohort, but they were exposed, so a
        # later shock that logs them as controls must not make them controls.
        control_cohort=(controls - cohort - shock_targets) if shock_events else set(assignment),
    )
