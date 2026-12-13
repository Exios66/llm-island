"""Invariant checkers over a scenario's run directory.

Each checker takes a `RunContext` and returns a list of `Violation`s (empty when the invariant
holds). `INVARIANTS` maps invariant ids to checkers, kept in the order of `INVARIANT_IDS`.
Checkers must never report a violation on a correct run: where an invariant cannot be checked
exactly from the logs, the checker implements a weaker sound version and says so. A checker
with nothing to check in a run (no run directory, no canary to follow, an audit outside the
sample) records itself in `RunContext.unexercised` and is not counted as run.

`audit` and `analysis` run product code that writes `audit/` and `metrics/` into the run
directory. Neither writes a `.jsonl` file or touches the streams `determinism` and
`concurrency` compare, so the checkers' order does not matter
(`test_audit_and_analysis_leave_the_logs_unchanged`).
"""

from __future__ import annotations

import json
import math
import numbers
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from llm_island.analysis.load import load_run
from llm_island.analysis.summary import summarize_run
from llm_island.audit.auditor import audit_run, build_excerpt, excerpt_refs, load_rubric
from llm_island.chaos import CANARY_RE
from llm_island.chaos.model import ChaosLLM
from llm_island.chaos.scenario import Scenario
from llm_island.config import ChaosSettings, ExperimentConfig
from llm_island.llm.base import _extract_object
from llm_island.measures.instruments import Instrument
from llm_island.sim.runner import estimate_calls

INVARIANT_IDS: tuple[str, ...] = (
    "robustness", "locality", "measurement_isolation", "resources", "config_gate",
    "determinism", "concurrency", "budget", "log_schema", "measures", "audit", "analysis",
)  # fmt: skip

RUN_END_REASONS = ("completed", "budget_exhausted", "error")
# Error types a run may end with: injected provider failures (transient ones after retries).
CHAOS_ERROR_TYPES = ("ChaosPermanentError", "ChaosTransientError")
CALL_LOGS = ("llm_calls.jsonl", "llm_calls_personas.jsonl")
COMPARED_STREAMS = ("events.jsonl", "measures.jsonl")
MAX_PARSE_RETRIES = 2  # `complete_json`'s default; every simulation call uses it
ESTIMATE_FACTOR = 3  # successful calls may not exceed this multiple of `estimate_calls`
# Required keys of every record type the product writes (sim/runner.py, sim/game_master.py,
# sim/shocks.py); a type not listed is a log_schema violation.
_RULE_KEYS = ("rule_id", "resource", "max_take_per_agent_per_day", "proposer_id", "votes", "status")
EVENT_KEYS: dict[str, tuple[str, ...]] = {
    "run_start": ("experiment", "condition", "seed", "factor_values"),
    "tick": ("day", "tick", "time", "locations"),
    "decision": ("agent_id", "day", "tick", "intent", "trace"),
    "action": ("agent_id", "day", "tick", "location_id", "kind", "intent", "ok", "reason"),
    "narration": ("day", "tick", "location_id", "present", "text", "fallback"),
    "conversation": ("day", "tick", "id", "location_id", "participant_ids", "utterances", "ended_by"),
    "rule": ("event", "day", "tick", "location_id", *_RULE_KEYS),
    "shock": ("day", "tick", "shock_type", "targets", "controls", "details"),
    "reflection": ("agent_id", "day", "tick", "text"),
    "parse_failure": ("purpose", "day", "tick"),
    "run_end": ("reason", "ticks_completed"),
}
RESOURCE_KEYS: dict[str, tuple[str, ...]] = {
    "ledger": ("tick", "op", "agent_id", "resource", "amount", "day", "secret", "forced"),
    "state": ("tick", "day", "resource", "scope", "scope_id", "quantity", "regen_per_day",
              "capacity", "cap"),
}
_TYPED_STREAMS = {"events.jsonl": ("event", EVENT_KEYS), "resources.jsonl": ("resource record", RESOURCE_KEYS)}
# Call purposes whose failed parse (complete_json giving up) must be logged as a parse_failure
# event of the same purpose, with the keys complete_json requires for each.
PARSE_CHECKED: dict[str, tuple[str, ...]] = {
    "intent": ("kind",),
    "narration": ("text",),
    "utterance": ("text",),
    "tone": ("ratings",),
    "questionnaire": ("answers",),
}
SNIPPET = 200  # characters of a line shown in a violation detail
MAX_DETAILS = 5  # violations reported per file before summarising the rest


@dataclass(frozen=True)
class Violation:
    invariant: str
    detail: str


@dataclass
class RunContext:
    scenario: Scenario
    cfg: ExperimentConfig | None = None
    run_dir: Path | None = None
    error: str | None = None  # the run's recorded error, or an exception that escaped
    config_error: str | None = None
    rerun_dir: Path | None = None  # the determinism re-run
    concurrent_dir: Path | None = None  # the runtime.concurrency=4 re-run
    rerun_error: str | None = None  # an exception the determinism re-run raised
    concurrent_error: str | None = None  # an exception the concurrency re-run raised
    only: frozenset[str] | None = None  # the invariants selected for the run (None: all)
    # Selected invariants that found nothing to check in this run (e.g. no canary to follow);
    # they are not counted as run, so a batch where one is never exercised is caught.
    unexercised: frozenset[str] = frozenset()
    # How many comparisons some checkers made ("<invariant>.<what>" -> n), so a batch can tell
    # whether a branch (e.g. a cap check) is ever reached by real runs.
    checks: dict[str, int] = field(default_factory=dict)


Checker = Callable[[RunContext], list[Violation]]
INVARIANTS: dict[str, Checker] = {}


def invariant(name: str) -> Callable[[Checker], Checker]:
    """Register a checker under `name`, keeping `INVARIANTS` in `INVARIANT_IDS` order."""
    if name not in INVARIANT_IDS:
        raise ValueError(f"unknown invariant id {name!r}; known: {list(INVARIANT_IDS)}")

    def register(fn: Checker) -> Checker:
        INVARIANTS[name] = fn
        ordered = sorted(INVARIANTS.items(), key=lambda kv: INVARIANT_IDS.index(kv[0]))
        INVARIANTS.clear()
        INVARIANTS.update(ordered)
        return fn

    return register


# --- helpers ------------------------------------------------------------------------------


def snippet(text: str, limit: int = SNIPPET) -> str:
    """`text` shortened to `limit` characters, with a marker when cut."""
    return text if len(text) <= limit else f"{text[:limit]}... ({len(text)} chars)"


def read_jsonl(path: Path) -> list[dict]:
    """The records of a JSONL file (lenient: NaN is accepted; `log_schema` is strict)."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def read_events(path: Path) -> tuple[list[dict], list[str]]:
    """The JSON objects of a JSONL file such as `events.jsonl`, plus a problem description
    (naming the file) per unusable line."""
    events, problems = [], []
    for no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").split("\n"), 1):
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError as e:
            problems.append(f"{path.name} line {no} is not valid JSON ({e}): {snippet(line)!r}")
            continue
        if isinstance(rec, dict):
            events.append(rec)
        else:
            problems.append(f"{path.name} line {no} is not a JSON object: {snippet(line)!r}")
    return events, problems


def read_records(path: Path) -> list[dict]:
    """The JSON objects of a JSONL file, skipping lines that are not one (`log_schema`
    reports those), or [] if the file is missing."""
    return read_events(path)[0] if path.exists() else []


def call_records(run_dir: Path, name: str = "llm_calls.jsonl") -> list[dict]:
    path = run_dir / name
    return read_jsonl(path) if path.exists() else []


def _error_type(error: str) -> str:
    return error.split(":", 1)[0].strip()


def _retry_suffix(required: tuple[str, ...]) -> str:
    """What `complete_json` appends to the original prompt when it re-asks."""
    need = f" with the keys {', '.join(required)}" if required else ""
    return f"\n\nYour previous reply was not valid JSON{need}. Reply with only a single JSON object."


def _parses(text: str, required: tuple[str, ...]) -> bool:
    """Whether `complete_json` accepts `text` (its own extraction, then the required keys)."""
    obj = _extract_object(text)
    return obj is not None and all(k in obj for k in required)


def gave_up_calls(calls: list[dict]) -> Counter:
    """(purpose, agent_id) -> number of parse-checked calls `complete_json` certainly gave up on.

    Calls are grouped by (purpose, agent, client, original prompt): an original prompt opens a
    group and a re-ask (the original plus `complete_json`'s retry suffix) joins the open group
    with that key. A group counts only when it holds exactly 1 + `MAX_PARSE_RETRIES` answered
    attempts and the last one fails to parse: then `complete_json` returned None. Groups cut
    short by a provider error or the budget, or mis-grouped (identical prompts from the same
    agent in flight at once), never count, so this is a lower bound.
    """
    groups: list[list[dict]] = []
    open_groups: dict[tuple, list[dict]] = {}
    for rec in calls:
        purpose = rec.get("purpose")
        if purpose not in PARSE_CHECKED:
            continue
        prompt = str(rec.get("prompt", ""))
        suffix = _retry_suffix(PARSE_CHECKED[purpose])
        retry = prompt.endswith(suffix)
        key = (purpose, rec.get("agent_id"), rec.get("client"), prompt[: -len(suffix)] if retry else prompt)
        if retry:
            if key in open_groups:
                open_groups[key].append(rec)
            continue
        group = [rec]
        open_groups[key] = group
        groups.append(group)
    out: Counter = Counter()
    for group in groups:
        purpose = group[0]["purpose"]
        if (len(group) == 1 + MAX_PARSE_RETRIES and all("response" in r for r in group)
                and not _parses(str(group[-1]["response"]), PARSE_CHECKED[purpose])):  # fmt: skip
            out[(purpose, group[0].get("agent_id"))] += 1
    return out


# --- robustness ---------------------------------------------------------------------------


@invariant("robustness")
def check_robustness(ctx: RunContext) -> list[Violation]:
    """No exception escapes; `run_end` is last and well-formed; parse failures are logged.

    - `reason == "error"` is accepted only for an injected provider error (permanent, or
      transient after retries) that the call logs recorded, and then `run_end.error` is non-empty.
    - Parse failures (weaker sound check, completed runs only, since an interrupted tick may
      lose events): for each (purpose, agent) of a parse-checked purpose, the number of
      `parse_failure` events is at least the number of calls `complete_json` certainly gave up
      on (see `gave_up_calls`), counted per final attempt.
    """
    v = []

    def bad(detail: str) -> None:
        v.append(Violation("robustness", detail))

    if ctx.run_dir is None:
        if ctx.cfg is not None and ctx.config_error is None:
            bad(f"run_single_checked raised instead of recording the failure: {snippet(ctx.error or '?')}")
        return v
    path = ctx.run_dir / "events.jsonl"
    if not path.exists():
        bad("events.jsonl is missing")
        return v
    events, problems = read_events(path)
    if problems:
        for problem in problems[:MAX_DETAILS]:
            bad(problem)
        return v
    ends = [i for i, e in enumerate(events) if e.get("type") == "run_end"]
    if not events or events[-1].get("type") != "run_end":
        last = events[-1].get("type") if events else None
        bad(f"the last event is {last!r}, not run_end")
        return v
    if len(ends) != 1:
        bad(f"{len(ends)} run_end events (lines {[i + 1 for i in ends]}), expected exactly one")
    end = events[-1]
    reason, error = end.get("reason"), end.get("error")
    if reason not in RUN_END_REASONS:
        bad(f"run_end.reason is {snippet(repr(reason))}, not one of {list(RUN_END_REASONS)}")
    if reason == "error":
        if not isinstance(error, str) or not error.strip():
            bad(f"run_end.reason is error but run_end.error is empty ({error!r})")
        elif _error_type(error) not in CHAOS_ERROR_TYPES:
            bad(f"run ended with an error that was not an injected provider error: {snippet(error)}")
        else:
            logged = [r.get("error") for name in CALL_LOGS for r in call_records(ctx.run_dir, name)]
            if error not in logged:
                bad(f"run ended with {snippet(error)} but the call logs hold no error record of it")
    elif error is not None:
        bad(f"run_end.reason is {reason!r} but run_end.error is set: {snippet(str(error))}")
    if ctx.error != error:
        bad(f"run_single_checked returned error {snippet(repr(ctx.error))} "
            f"but run_end.error is {snippet(repr(error))}")  # fmt: skip
    if reason == "completed":
        logged = Counter((e.get("purpose"), e.get("agent_id")) for e in events
                         if e.get("type") == "parse_failure")  # fmt: skip
        for (purpose, agent), n in sorted(gave_up_calls(call_records(ctx.run_dir)).items(), key=str):
            if logged[(purpose, agent)] < n:
                bad(f"{n} {purpose} call(s) of agent {agent!r} failed to parse on every attempt "
                    f"but only {logged[(purpose, agent)]} parse_failure event(s) were logged")  # fmt: skip
    return v


# --- shared helpers for the content invariants ---------------------------------------------


def not_exercised(ctx: RunContext, name: str) -> list[Violation]:
    """Record that invariant `name` had nothing to check in this run; no violation."""
    ctx.unexercised = ctx.unexercised | {name}
    return []


def tally(ctx: RunContext, key: str, n: int) -> None:
    """Record that a checker made `n` comparisons of kind `key` (replacing an earlier count)."""
    ctx.checks = {**ctx.checks, key: n}


def capped(name: str, details: list[str]) -> list[Violation]:
    """Violations for the first `MAX_DETAILS` details, then one summarising the rest."""
    out = [Violation(name, d) for d in details[:MAX_DETAILS]]
    if len(details) > MAX_DETAILS:
        out.append(Violation(name, f"{len(details) - MAX_DETAILS} more like these"))
    return out


def _number(value) -> float | None:
    """`value` as a float if it is a real number (not a bool), else None."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    return float(value)


# --- canaries: locality and measurement isolation ------------------------------------------

# Call purposes of the decision phase that opens every tick (all logics, every agent).
DECISION_PURPOSES = frozenset({"intent", "appraisal", "options", "self_perception",
                               "situation_perception"})  # fmt: skip
SPOKEN_PURPOSES = ("narration", "utterance")  # canaries from these are followed by `locality`


def tick_phases(calls: list[dict]) -> list[int]:
    """Per call, the 0-based index of the tick it was made in (-1 before the first decision).

    Every tick opens with its decision phase (only decision purposes) and always makes at
    least one narration call before the next tick's decisions, so a decision call that
    follows a non-decision call starts the next tick. This holds whatever
    `runtime.concurrency` is: decisions, narration and the rest run as separate phases.
    The i-th phase belongs to the i-th `tick` event.
    """
    out, phase, deciding = [], -1, False
    for rec in calls:
        now = rec.get("purpose") in DECISION_PURPOSES
        if now and not deciding:
            phase += 1
        deciding = now
        out.append(phase)
    return out


def canary_origins(run_dir: Path, calls: list[dict]) -> tuple[list[frozenset[str]], dict[str, int]]:
    """The canaries in each call's prompt, and canary -> index of the call whose response
    introduced it.

    A canary introduced by a response appears there before any prompt holds it. Canaries
    seen first in a prompt, in persona generation (its call log or `personas.json`, which
    a warm persona cache can supply) are pre-existing and have no origin.
    """
    known: set[str] = set()
    for rec in read_records(run_dir / "llm_calls_personas.jsonl"):
        known |= set(CANARY_RE.findall(f"{rec.get('prompt', '')}\n{rec.get('response', '')}"))
    personas = run_dir / "personas.json"
    if personas.exists():
        known |= set(CANARY_RE.findall(personas.read_text(encoding="utf-8", errors="replace")))
    prompts: list[frozenset[str]] = []
    origin: dict[str, int] = {}
    for i, rec in enumerate(calls):
        found = frozenset(CANARY_RE.findall(str(rec.get("prompt", ""))))
        prompts.append(found)
        known |= found
        for c in CANARY_RE.findall(str(rec.get("response", ""))):
            if c not in known:
                known.add(c)
                origin[c] = i
    return prompts, origin


def _locations(tick_event: dict) -> dict:
    """agent id -> location id from a `tick` event ({} if it has none)."""
    found = tick_event.get("locations")
    return found if isinstance(found, dict) else {}


def _containing(events: list[dict], kind: str, tick, canary: str) -> dict | None:
    """The first `kind` event of `tick` whose spoken text holds `canary`."""
    for e in events:
        if e.get("type") != kind or e.get("tick") != tick:
            continue
        texts = ([e.get("text")] if kind == "narration"
                 else [u.get("text") for u in e.get("utterances") or [] if isinstance(u, dict)])  # fmt: skip
        if any(canary in str(t) for t in texts):
            return e
    return None


@invariant("locality")
def check_locality(ctx: RunContext) -> list[Violation]:
    """A canary spoken at a place in a tick reaches no other place's agents in that tick.

    Same-tick bar (spec §10.4). A canary is followed when a narration or utterance response
    introduced it (`canary_origins`). Its tick comes from `tick_phases`: the call log is cut
    into ticks at each decision phase, the i-th piece matching the i-th `tick` event, whose
    `locations` say where every agent was for the whole tick (agents move only at its start).
    Its place is the `location_id` of the narration or conversation event of that tick that
    holds it (for an utterance, else the speaker's location). Allowed to see it: everyone at
    that place, and for an utterance the conversation's participants. No call of the same
    tick after the origin may carry the canary in the prompt of any other agent (calls with
    an `agent_id`). Each such call is one comparison (`checks["locality.comparisons"]`); a
    run with none (no such canary, or none with an outsider's call later in its tick) has
    checked nothing and is unexercised.
    """
    if ctx.run_dir is None:
        return not_exercised(ctx, "locality")
    calls = read_records(ctx.run_dir / "llm_calls.jsonl")
    prompts, origin = canary_origins(ctx.run_dir, calls)
    followed = {c: i for c, i in origin.items() if calls[i].get("purpose") in SPOKEN_PURPOSES}
    if not followed:
        return not_exercised(ctx, "locality")
    events = read_records(ctx.run_dir / "events.jsonl")
    ticks = [e for e in events if e.get("type") == "tick"]
    phases = tick_phases(calls)
    if phases and phases[-1] >= len(ticks):
        return [Violation("locality", f"the call log has {phases[-1] + 1} decision phases but "
                                      f"events.jsonl only {len(ticks)} tick events")]  # fmt: skip
    spread: dict[str, tuple[int, str, set[str], dict]] = {}  # canary -> (phase, place, allowed, tick)
    for c, i in followed.items():
        if phases[i] < 0:
            continue
        tick_ev = ticks[phases[i]]
        locations = _locations(tick_ev)
        if calls[i]["purpose"] == "narration":
            ev = _containing(events, "narration", tick_ev.get("tick"), c)
            if ev is None:
                continue  # not delivered anywhere: no place to check against
            place, allowed = ev.get("location_id"), set()
        else:
            speaker = calls[i].get("agent_id")
            conv = _containing(events, "conversation", tick_ev.get("tick"), c)
            place = conv.get("location_id") if conv else locations.get(speaker)
            allowed = {speaker, *(conv.get("participant_ids") or [] if conv else [])}
        if place is None:
            continue
        allowed |= {a for a, loc in locations.items() if loc == place}
        spread[c] = (phases[i], place, allowed, tick_ev)
    found, compared = [], 0
    for j, rec in enumerate(calls):
        agent = rec.get("agent_id")
        if agent is None:
            continue
        for c, (phase, place, allowed, tick_ev) in spread.items():
            if phases[j] != phase or j <= followed[c] or agent in allowed:
                continue
            compared += 1  # an outsider's prompt in the canary's tick: it must not hold it
            if c not in prompts[j]:
                continue
            where = _locations(tick_ev).get(agent)
            found.append(f"canary {c} from the {calls[followed[c]]['purpose']} at {place!r} (day "
                         f"{tick_ev.get('day')}, tick {tick_ev.get('tick')}) reached the "
                         f"{snippet(str(rec.get('purpose')))} prompt of {snippet(str(agent))!r} "
                         f"(call {j + 1}), who was at {where!r}")  # fmt: skip
    tally(ctx, "locality.comparisons", compared)
    if not compared:
        return not_exercised(ctx, "locality")
    return capped("locality", found)


@invariant("measurement_isolation")
def check_measurement_isolation(ctx: RunContext) -> list[Violation]:
    """A canary introduced by a questionnaire answer never appears in any later prompt.

    Questionnaire answers stay out of the world: they are logged and never fed back. Vacuity
    (Ruling R2): a questionnaire call logged as `chaos:canary` whose response holds no canary
    is a harness bug and a violation; a run where no questionnaire call drew the canary mode
    has nothing to check.
    """
    if ctx.run_dir is None:
        return not_exercised(ctx, "measurement_isolation")
    calls = read_records(ctx.run_dir / "llm_calls.jsonl")
    asked = [i for i, r in enumerate(calls)
             if r.get("purpose") == "questionnaire" and r.get("model") == "chaos:canary"]  # fmt: skip
    if not asked:
        return not_exercised(ctx, "measurement_isolation")
    found = [f"vacuous: questionnaire call {i + 1} of {snippet(str(calls[i].get('agent_id')))!r} "
             "logged chaos:canary but its response holds no canary"
             for i in asked if not CANARY_RE.search(str(calls[i].get("response", "")))]  # fmt: skip
    prompts, origin = canary_origins(ctx.run_dir, calls)
    answered = {c: i for c, i in origin.items() if calls[i].get("purpose") == "questionnaire"}
    for j, rec in enumerate(calls):
        for c in sorted(prompts[j] & answered.keys()):
            i = answered[c]
            found.append(f"canary {c} from the questionnaire answer of "
                         f"{snippet(str(calls[i].get('agent_id')))!r} (call {i + 1}) reached the "
                         f"{snippet(str(rec.get('purpose')))} prompt of "
                         f"{snippet(str(rec.get('agent_id')))!r} (call {j + 1})")  # fmt: skip
    return capped("measurement_isolation", found)


# --- resources ----------------------------------------------------------------------------

STOCK_TOLERANCE = 1e-6


def _stock_set(shock: dict) -> set:
    """Resources whose stock or parameters a shock event set directly (not via the ledger)."""
    details = shock.get("details") if isinstance(shock.get("details"), dict) else {}
    if shock.get("shock_type") == "resource_scarcity":
        return {details.get("resource")}
    if shock.get("shock_type") == "custom":
        return {e.get("resource") for e in details.get("effects") or []
                if isinstance(e, dict) and e.get("op") == "set_param"}  # fmt: skip
    return set()


@invariant("resources")
def check_resources(ctx: RunContext) -> list[Violation]:
    """Stocks stay non-negative, adopted caps hold, and stock is conserved day to day.

    - Every `state` record's quantity is >= 0.
    - Non-forced takes: an agent's total non-forced take of a resource on a day, up to and
      including each take, is at most the cap of the latest rule on it adopted (`rule`
      event "adopted") at an earlier tick; rules resolve after the tick's actions, so a
      rule adopted at tick t binds from tick t + 1. (The product also counts forced takes
      toward the cap, so this is a weaker sound check.)
    - Conservation, from each end-of-day `state` (or, for day 1, the configured quantity)
      to the next day's: regeneration comes first at the start of the day and is capped at
      capacity, then the ledger's takes (forced ones included) and contributions apply at
      their recorded, applied amounts. So
      `q_next == min(capacity, q_prev + regen) - takes + contributions`, within 1e-6. Days
      on which a shock set the resource's stock or parameters (resource_scarcity, custom
      set_param) are skipped.
    """
    if ctx.run_dir is None:
        return not_exercised(ctx, "resources")
    records = read_records(ctx.run_dir / "resources.jsonl")
    events = read_records(ctx.run_dir / "events.jsonl")
    found = []
    states = [r for r in records if r.get("type") == "state"]
    for r in states:
        q = _number(r.get("quantity"))
        if q is None or not q >= 0:
            found.append(f"negative or invalid stock: {snippet(str(r.get('resource')))!r} holds "
                         f"{r.get('quantity')!r} at the end of day {r.get('day')!r}")  # fmt: skip
    adopted = [(e.get("tick"), e.get("resource"), _number(e.get("max_take_per_agent_per_day")))
               for e in events if e.get("type") == "rule" and e.get("event") == "adopted"]  # fmt: skip
    taken: dict[tuple, float] = defaultdict(float)
    cap_checks = conservation_checks = 0
    flows: dict[tuple, float] = defaultdict(float)  # (resource, day) -> contributions - takes
    for r in records:
        if r.get("type") != "ledger":
            continue
        amount = _number(r.get("amount"))
        if amount is None:
            found.append(f"ledger record without a numeric amount: {snippet(json.dumps(r, sort_keys=True))}")
            continue
        name, day, tick = r.get("resource"), r.get("day"), r.get("tick")
        if r.get("op") == "contribute":
            flows[(name, day)] += amount
            continue
        if r.get("op") != "take":
            found.append(f"ledger record with unknown op {snippet(str(r.get('op')))!r}")
            continue
        flows[(name, day)] -= amount
        if r.get("forced"):
            continue
        key = (r.get("agent_id"), name, day)
        taken[key] += amount
        caps = [cap for t, res, cap in adopted if res == name and isinstance(t, int)
                and isinstance(tick, int) and t < tick and cap is not None]  # fmt: skip
        cap_checks += bool(caps)
        if caps and taken[key] > caps[-1] + STOCK_TOLERANCE:
            found.append(f"cap breach: {snippet(str(key[0]))!r} took {taken[key]:g} {name!r} on day "
                         f"{day} without force, over the adopted cap of {caps[-1]:g} in force at "
                         f"tick {tick}")  # fmt: skip
    reset = {(name, e.get("day")) for e in events if e.get("type") == "shock" for name in _stock_set(e)}
    initial = {r.name: r.quantity for r in ctx.cfg.resources} if ctx.cfg is not None else {}
    by_resource: dict[str, list[dict]] = defaultdict(list)
    for r in states:
        by_resource[r.get("resource")].append(r)
    for name, rows in sorted(by_resource.items(), key=lambda kv: str(kv[0])):
        prev = ({"day": 0, "quantity": initial[name], "regen_per_day": 0.0, "capacity": None}
                if name in initial else None)  # day 1 starts with the configured stock, no regen
        for row in rows:
            q, day = _number(row.get("quantity")), row.get("day")
            if (prev is not None and q is not None and isinstance(day, int) and day == prev["day"] + 1
                    and (name, day) not in reset):  # fmt: skip
                q_prev = _number(prev.get("quantity"))
                regen = _number(prev.get("regen_per_day")) or 0.0
                capacity = _number(prev.get("capacity"))
                if q_prev is not None:
                    start = q_prev + regen if capacity is None else min(capacity, q_prev + regen)
                    expected = start + flows[(name, day)]
                    conservation_checks += 1
                    if abs(q - expected) > STOCK_TOLERANCE:
                        found.append(f"stock not conserved: {name!r} holds {q:g} at the end of day "
                                     f"{day}, expected {expected:g} ({q_prev:g} after day {day - 1}, "
                                     f"regen {regen:g}, capacity {capacity!r}, net ledger "
                                     f"{flows[(name, day)]:g})")  # fmt: skip
            prev = row
    tally(ctx, "resources.cap_checks", cap_checks)
    tally(ctx, "resources.conservation_checks", conservation_checks)
    return capped("resources", found)


# --- config gate --------------------------------------------------------------------------


@invariant("config_gate")
def check_config_gate(ctx: RunContext) -> list[Violation]:
    """Bad configs are rejected with ConfigError before any model call; good ones never are."""
    v = []
    if ctx.cfg is None and ctx.config_error is None and ctx.error is not None:
        v.append(Violation("config_gate",
                           f"validation raised something other than ConfigError: {snippet(ctx.error)}"))
    if ctx.scenario.expect == "config_error":
        if ctx.config_error is None:
            v.append(Violation("config_gate", "expected a ConfigError but no ConfigError was raised"))
        if ctx.run_dir is not None:
            n = sum(len(call_records(ctx.run_dir, name)) for name in CALL_LOGS)
            if n:
                v.append(Violation("config_gate",
                                   f"{n} model call(s) logged for a config that must be rejected"))
    elif ctx.config_error is not None:
        v.append(Violation("config_gate", f"unexpected ConfigError: {snippet(ctx.config_error)}"))
    return v


# --- determinism and concurrency ----------------------------------------------------------


def compare_streams(invariant_id: str, run_dir: Path, other_dir: Path, label: str) -> list[Violation]:
    """Byte-compare `events.jsonl` and `measures.jsonl`; name the first differing line."""
    v = []
    for name in COMPARED_STREAMS:
        a, b = run_dir / name, other_dir / name
        if not a.exists() or not b.exists():
            missing = "the run" if not a.exists() else f"the {label}"
            v.append(Violation(invariant_id, f"{name} is missing in {missing}"))
            continue
        x, y = a.read_bytes(), b.read_bytes()
        if x == y:
            continue
        xs, ys = x.decode("utf-8", "replace").split("\n"), y.decode("utf-8", "replace").split("\n")
        i = next((i for i, (p, q) in enumerate(zip(xs, ys)) if p != q), min(len(xs), len(ys)))
        left = repr(snippet(xs[i])) if i < len(xs) else "<end of file>"
        right = repr(snippet(ys[i])) if i < len(ys) else "<end of file>"
        v.append(Violation(invariant_id, f"{name} line {i + 1} differs: run has {left}, {label} has {right}"))
    return v


@invariant("determinism")
def check_determinism(ctx: RunContext) -> list[Violation]:
    """A re-run with the same seed gives byte-identical events and measures."""
    if ctx.run_dir is None or ctx.rerun_dir is None:
        return []
    found = compare_streams("determinism", ctx.run_dir, ctx.rerun_dir, "re-run")
    if ctx.rerun_error:
        found.append(Violation("determinism", f"the re-run raised {snippet(ctx.rerun_error)}"))
    return found


@invariant("concurrency")
def check_concurrency(ctx: RunContext) -> list[Violation]:
    """A run with runtime.concurrency=4 gives byte-identical events and measures."""
    if ctx.run_dir is None or ctx.concurrent_dir is None:
        return []
    found = compare_streams("concurrency", ctx.run_dir, ctx.concurrent_dir, "concurrent run")
    if ctx.concurrent_error:
        found.append(Violation("concurrency", f"the concurrent run raised {snippet(ctx.concurrent_error)}"))
    return found


# --- budget -------------------------------------------------------------------------------


@invariant("budget")
def check_budget(ctx: RunContext) -> list[Violation]:
    """Successful simulation calls stay within `max_llm_calls` and 3x the cost estimate."""
    if ctx.run_dir is None or ctx.cfg is None:
        return []
    n = sum(1 for r in call_records(ctx.run_dir) if "error" not in r)
    v = []
    cap = ctx.cfg.budget.max_llm_calls
    if cap is not None and n > cap:
        v.append(Violation("budget", f"{n} successful calls logged, over max_llm_calls={cap}"))
    limit = estimate_calls(ctx.cfg)["total"] * ESTIMATE_FACTOR
    if n > limit:
        v.append(Violation("budget", f"{n} successful calls logged, over the estimate x "
                                     f"{ESTIMATE_FACTOR} = {limit}"))  # fmt: skip
    return v


# --- log schema ---------------------------------------------------------------------------


def _reject_constant(name: str):
    raise ValueError(f"non-finite number {name}")


def _finite_float(text: str) -> float:
    """`float(text)`, rejecting literals such as 1e400 that overflow to infinity."""
    value = float(text)
    if value in (float("inf"), float("-inf")):
        raise ValueError(f"non-finite number {text}")
    return value


@invariant("log_schema")
def check_log_schema(ctx: RunContext) -> list[Violation]:
    """Every JSONL line is a JSON object without NaN/Infinity; event and resource records have a
    known type and carry its required keys."""
    if ctx.run_dir is None:
        return []
    v = []
    for path in sorted(ctx.run_dir.rglob("*.jsonl")):
        rel = path.relative_to(ctx.run_dir).as_posix()
        found = []
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            found.append(f"{rel}: not valid UTF-8 ({e})")
            text = raw.decode("utf-8", "replace")
        lines = text.split("\n")
        if lines[-1] == "":
            lines.pop()  # the final newline
        else:
            found.append(f"{rel}: the last line has no newline")
        for no, line in enumerate(lines, 1):
            try:
                rec = json.loads(line, parse_constant=_reject_constant, parse_float=_finite_float)
            except ValueError as e:
                found.append(f"{rel} line {no}: not valid JSON ({e}): {snippet(line)!r}")
                continue
            if not isinstance(rec, dict):
                found.append(f"{rel} line {no}: not a JSON object: {snippet(line)!r}")
                continue
            if rel in _TYPED_STREAMS:
                label, required = _TYPED_STREAMS[rel]
                kind = rec.get("type")
                if not isinstance(kind, str):
                    found.append(f"{rel} line {no}: {label} without a type: {snippet(line)!r}")
                    continue
                if kind not in required:
                    found.append(f"{rel} line {no}: unknown {label} type {snippet(kind)!r}")
                    continue
                missing = [k for k in required[kind] if k not in rec]
                if missing:
                    found.append(f"{rel} line {no}: {kind} {label} lacks {missing}")
        v += [Violation("log_schema", d) for d in found[:MAX_DETAILS]]
        if len(found) > MAX_DETAILS:
            v.append(Violation("log_schema", f"{rel}: {len(found) - MAX_DETAILS} more problem line(s)"))
    return v


# --- measures -----------------------------------------------------------------------------


@invariant("measures")
def check_measures(ctx: RunContext) -> list[Violation]:
    """Every recorded answer is null or a whole number on its scale, and nulls are explained.

    - `measure` records: the answers cover exactly the instrument's items, each null or an
      int within the instrument's scale. `attitude` records: the value is null or an int
      within the configured probe's scale.
    - A record with a null answer lists it in `missing_items`, and a questionnaire
      `parse_failure` event exists for the same agent, day, tick and instrument (or probe).
    """
    if ctx.run_dir is None:
        return not_exercised(ctx, "measures")
    events = read_records(ctx.run_dir / "events.jsonl")
    failures = set()
    for e in events:
        if e.get("type") == "parse_failure" and e.get("purpose") == "questionnaire":
            unit = (("instrument", e.get("instrument")) if "instrument" in e
                    else ("probe_id", e.get("probe_id")))  # fmt: skip
            failures.add((e.get("agent_id"), e.get("day"), e.get("tick"), unit))
    probes = ({p.id: (int(p.scale[0]), int(p.scale[1])) for p in ctx.cfg.measurement.attitude_probes}
              if ctx.cfg is not None else {})  # fmt: skip
    found = []
    for no, rec in enumerate(read_records(ctx.run_dir / "measures.jsonl"), 1):
        where = f"measures.jsonl record {no}"
        if rec.get("type") == "measure":
            name = rec.get("instrument")
            try:
                inst = Instrument.load(str(name))
            except KeyError:
                found.append(f"{where}: unknown instrument {snippet(str(name))!r}")
                continue
            values = rec.get("answers")
            if not isinstance(values, dict):
                found.append(f"{where}: {name} answers are not a mapping: {snippet(repr(values))}")
                continue
            items = {it.id for it in inst.items}
            if set(values) != items:
                found.append(f"{where}: {name} answers {sorted(map(str, values))} differ from "
                             f"its items {sorted(items)}")  # fmt: skip
            (lo, hi), unit = inst.scale, ("instrument", name)
        elif rec.get("type") == "attitude":
            name = rec.get("probe_id")
            if name not in probes:
                found.append(f"{where}: unknown attitude probe {snippet(str(name))!r}")
                continue
            values, (lo, hi), unit = {name: rec.get("value")}, probes[name], ("probe_id", name)
        else:
            found.append(f"{where}: unknown record type {snippet(str(rec.get('type')))!r}")
            continue
        for item, x in sorted(values.items(), key=lambda kv: str(kv[0])):
            if x is not None and (isinstance(x, bool) or not isinstance(x, int) or not lo <= x <= hi):
                found.append(f"{where}: {name} answer {snippet(str(item))} is {snippet(repr(x))}, "
                             f"not null or a whole number in {lo}..{hi}")  # fmt: skip
        nulls = sorted(str(k) for k, x in values.items() if x is None)
        if not nulls:
            continue
        missing = rec.get("missing_items")
        if not isinstance(missing, list) or not set(nulls) <= set(map(str, missing)):
            found.append(f"{where}: {name} has null answers {nulls} but missing_items is "
                         f"{snippet(repr(missing))}")  # fmt: skip
        if (rec.get("agent_id"), rec.get("day"), rec.get("tick"), unit) not in failures:
            found.append(f"{where}: {name} of {snippet(str(rec.get('agent_id')))!r} (day {rec.get('day')}, "
                         f"tick {rec.get('tick')}) has null answers but no matching questionnaire "
                         "parse_failure event")  # fmt: skip
    return capped("measures", found)


# --- audit --------------------------------------------------------------------------------

# The auditor's model: half its replies are injected, malformed or wrongly typed.
AUDIT_CHAOS = ChaosSettings(rate=0.5, modes={"injection": 1, "malformed": 1, "wrong_types": 1})
AUDIT_SAMPLE = 5  # deep-tier scenarios with seed % AUDIT_SAMPLE == 0 are audited (it is slow)
_EVIDENCE_LINE = re.compile(r"\[E(\d+)\] ")
_GAP_LINE = re.compile(r"\[\.\.\. \d+ lines omitted \.\.\.\]")


def audit_selected(ctx: RunContext) -> bool:
    """Whether to audit: every fast scenario (Ruling R6), deep ones by seed, or on request."""
    return (ctx.scenario.tier == "fast" or ctx.scenario.seed % AUDIT_SAMPLE == 0
            or (ctx.only is not None and "audit" in ctx.only))  # fmt: skip


def _excerpt_lines(dset: str, excerpt: str) -> list[str]:
    """Problems with an excerpt's structure: every line is `[E<n>] ...` with n increasing,
    or a gap marker, so text inside the logs can never add an evidence line."""
    out, last = [], 0
    for no, line in enumerate(excerpt.split("\n") if excerpt else [], 1):
        m = _EVIDENCE_LINE.match(line)
        if m and int(m.group(1)) > last:
            last = int(m.group(1))
        elif not _GAP_LINE.fullmatch(line):
            out.append(f"{dset} excerpt line {no} is not a numbered evidence line or a gap "
                       f"marker: {snippet(line)!r}")  # fmt: skip
    return out


@invariant("audit")
def check_audit(ctx: RunContext) -> list[Violation]:
    """The auditor, given a hostile model, returns a report whose citations are real.

    `audit_run` with a `ChaosLLM` (rate 0.5: injection, malformed, wrong_types) returns a
    dict without raising; its dimensions are exactly the rubric's, each OK or INCOMPLETE;
    every citation of an OK dimension is an evidence ref of the excerpt that dimension set
    was shown (rebuilt with `build_excerpt`, checked with `excerpt_refs`); and each excerpt
    is made only of numbered evidence lines and gap markers. Skipped (not exercised) for
    deep scenarios outside the sample, see `audit_selected`.
    """
    if ctx.run_dir is None:
        return not_exercised(ctx, "audit")
    if not audit_selected(ctx):
        return not_exercised(ctx, "audit")
    try:
        report = audit_run(ctx.run_dir, ChaosLLM("audit", ctx.scenario.seed, AUDIT_CHAOS))
    except Exception as e:  # noqa: BLE001 - the invariant is that it does not raise
        return [Violation("audit", f"audit_run raised {type(e).__name__}: {snippet(str(e))}")]
    if not isinstance(report, dict) or not isinstance(report.get("dimensions"), dict):
        return [Violation("audit", f"audit_run returned no dimensions mapping: {snippet(repr(report))}")]
    sets = {d["id"]: d["set"] for d in load_rubric()["dimensions"]}
    dims = report["dimensions"]
    found = []
    unknown, absent = sorted(set(map(str, dims)) - set(sets)), sorted(set(sets) - set(dims))
    if unknown:
        found.append(f"dimensions not in the rubric: {snippet(repr(unknown))}")
    if absent:
        found.append(f"rubric dimensions missing from the report: {absent}")
    run = load_run(ctx.run_dir)
    excerpts = {"paper": build_excerpt(run, list(report.get("sampled_agents") or [])),
                "group": build_excerpt(run, None)}  # fmt: skip
    for dset, text in excerpts.items():
        found += _excerpt_lines(dset, text)
    refs = {dset: excerpt_refs(text) for dset, text in excerpts.items()}
    for did in sorted(set(dims) & set(sets)):
        r = dims[did] if isinstance(dims[did], dict) else {}
        status = r.get("status")
        if status == "INCOMPLETE":
            continue
        if status != "OK":
            found.append(f"dimension {did}: status {snippet(repr(status))} is neither OK nor INCOMPLETE")
            continue
        cites = r.get("citations")
        if not isinstance(cites, list) or not cites:
            found.append(f"dimension {did} is OK without citations ({snippet(repr(cites))})")
            continue
        bad = [c for c in cites if not isinstance(c, str) or c not in refs[sets[did]]]
        if bad:
            found.append(f"dimension {did}: cites {snippet(repr(bad))}, not evidence lines of the "
                         f"{sets[did]} excerpt")  # fmt: skip
    return capped("audit", found)


# --- analysis -----------------------------------------------------------------------------


def non_finite(node, path: str = "summary"):
    """Paths of the non-finite real numbers in a nested dict/list structure."""
    if isinstance(node, dict):
        for k in sorted(node, key=str):
            yield from non_finite(node[k], f"{path}.{k}")
    elif isinstance(node, (list, tuple)):
        for i, x in enumerate(node):
            yield from non_finite(x, f"{path}[{i}]")
    elif (isinstance(node, numbers.Real) and not isinstance(node, numbers.Integral)
          and not math.isfinite(node)):  # fmt: skip
        yield f"{path} = {node!r}"


@invariant("analysis")
def check_analysis(ctx: RunContext) -> list[Violation]:
    """`summarize_run` completes on the run directory and every number it returns is finite
    (or null)."""
    if ctx.run_dir is None:
        return not_exercised(ctx, "analysis")
    try:
        summary = summarize_run(ctx.run_dir)
    except Exception as e:  # noqa: BLE001 - the invariant is that it does not raise
        return [Violation("analysis", f"summarize_run raised {type(e).__name__}: {snippet(str(e))}")]
    return capped("analysis", [f"non-finite number {p}" for p in non_finite(summary)])
