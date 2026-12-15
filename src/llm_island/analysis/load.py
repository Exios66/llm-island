"""Load a run directory into pandas frames and a derived-data container."""

from __future__ import annotations

import contextlib
import json
import re
import sys
from collections.abc import Iterable, Iterator
from contextvars import ContextVar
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


@dataclass(frozen=True)
class UnratedTurns:
    """The utterances whose tone row is the sim's neutral fallback, not a rating
    (`unrated_tone_turns`): `conversations` all of whose turns are unrated, and (conversation id,
    turn) `turns` unrated in a partial reply. `(conversation_id, turn) in unrated` asks for one;
    a key that cannot be hashed is never unrated."""

    conversations: frozenset = frozenset()
    turns: frozenset = frozenset()

    def __contains__(self, key: object) -> bool:
        try:
            return key[0] in self.conversations or key in self.turns  # type: ignore[index]
        except TypeError:  # unhashable: not a key a failure can name
            return False


def unrated_tone_turns(events: Iterable[dict]) -> UnratedTurns:
    """The turns the sim rated with its neutral fallback, from the run's `parse_failure` events
    (purpose `tone`, a string `conversation_id`): with `partial: true`, the turns listed in
    `unrated_turns` (a list; unhashable entries left out); otherwise every turn of the
    conversation (sim/game_master.py `_converse`). tone.jsonl does not mark these rows. Shared by
    analysis, which leaves them out of the tone metrics, and the viewer, which shows them unrated."""
    whole: set = set()
    turns: set = set()
    for e in events:
        if e.get("type") != "parse_failure" or e.get("purpose") != "tone":
            continue
        cid = e.get("conversation_id")
        if not isinstance(cid, str):
            continue
        if e.get("partial") is True:
            listed = e.get("unrated_turns")
            for t in listed if isinstance(listed, list) else []:
                try:
                    hash(t)
                except TypeError:
                    continue
                turns.add((cid, t))
        else:
            whole.add(cid)
    return UnratedTurns(frozenset(whole), frozenset(turns))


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
    # The turns whose tone row is the sim's neutral fallback (`unrated_tone_turns`). `tone` keeps
    # every row (who spoke to whom); `rated_tone`, derived from both, is `tone` without those
    # rows, index renumbered: the ratings; `unrated_utterances` counts the rows left out.
    unrated_turns: UnratedTurns = field(default_factory=UnratedTurns)
    rated_tone: pd.DataFrame = field(init=False)
    unrated_utterances: int = field(init=False)

    def __post_init__(self) -> None:
        tone = self.tone
        if tone.empty or "conversation_id" not in tone or "turn" not in tone:
            is_unrated = [False] * len(tone)
        else:
            is_unrated = [(cid, turn) in self.unrated_turns
                          for cid, turn in zip(tone["conversation_id"], tone["turn"], strict=True)]
        self.unrated_utterances = sum(is_unrated)
        self.rated_tone = (tone[[not u for u in is_unrated]].reset_index(drop=True) if self.unrated_utterances
                           else tone)


def _reject_constant(token: str) -> object:
    """Run logs are written with `allow_nan=False`: NaN and infinities mean a corrupt record."""
    raise ValueError(f"non-standard JSON constant {token}")


def strict_loads(text: str | bytes) -> object:
    """`json.loads` of a run file's text, refusing NaN and infinities (ValueError). Shared with
    the viewer (`viz.digest`), so analysis and the viewer read a run's files alike."""
    return json.loads(text, parse_constant=_reject_constant)


def parse_record(raw: bytes) -> dict:
    """One JSONL line as a JSON object: UTF-8, no NaN or infinities. ValueError if it is not one
    (bad JSON, bad UTF-8, absurd nesting, not an object). The viewer skips such lines;
    `read_jsonl` skips only a last one."""
    try:
        value = strict_loads(raw.decode("utf-8"))
    except RecursionError:
        raise ValueError("nested too deeply") from None
    except ValueError as e:  # bad JSON, bad UTF-8, NaN
        raise ValueError(f"not valid JSON ({e})") from None
    if not isinstance(value, dict):
        raise ValueError(f"not a JSON object but {type(value).__name__}")  # noqa: TRY004 - a bad line
    return value


# Where `read_jsonl` also records each last line it skips as cut short, inside `cut_short_lines`.
_CUT_SHORT: ContextVar[list[tuple[Path, int, str]] | None] = ContextVar("_CUT_SHORT", default=None)


def cut_short_warning(path: Path | str, line: int, reason: str) -> str:
    """The `warning:` line `read_jsonl` prints for a last line it skips as cut short."""
    return (f"warning: {path} line {line}: the last line is {reason}; skipped as cut short "
            "(the run was killed or is still writing)")


@contextlib.contextmanager
def cut_short_lines() -> Iterator[list[tuple[Path, int, str]]]:
    """Inside the block, each last line `read_jsonl` skips as cut short is also appended to the
    list yielded, as (path, line number, reason), so a cached summary can print the same
    warnings again (`summary.summarize_experiment`)."""
    lines: list[tuple[Path, int, str]] = []
    token = _CUT_SHORT.set(lines)
    try:
        yield lines
    finally:
        _CUT_SHORT.reset(token)


def read_jsonl(path: Path) -> list[dict]:
    """The records of a JSONL run log, in order; [] if the file does not exist. Blank lines are
    ignored.

    The last line may be a write cut short (a run killed or still writing): if it is not a JSON
    object it is skipped, with a warning on stderr naming the file and line. Any other line that
    is not raises ValueError naming the file and line number.
    """
    path = Path(path)
    if not path.exists():
        return []
    records: list[dict] = []
    bad: tuple[int, ValueError] | None = None  # a bad line, kept until a later line shows it is not the last
    with path.open("rb") as fh:
        for no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            if bad is not None:
                raise ValueError(f"{path} line {bad[0]}: {bad[1]}")
            try:
                records.append(parse_record(raw))
            except ValueError as e:
                bad = (no, e)
    if bad is not None:
        print(cut_short_warning(path, bad[0], str(bad[1])), file=sys.stderr)
        sink = _CUT_SHORT.get()
        if sink is not None:
            sink.append((path, bad[0], str(bad[1])))
    return records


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
        unrated_turns=unrated_tone_turns(events_rows),
    )
