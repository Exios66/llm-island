"""Invariant checkers over a scenario's run directory.

Each checker takes a `RunContext` and returns a list of `Violation`s (empty when the invariant
holds). `INVARIANTS` maps invariant ids to checkers, kept in the order of `INVARIANT_IDS`.
Checkers must never report a violation on a correct run: where an invariant cannot be checked
exactly from the logs, the checker implements a weaker sound version and says so.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from llm_island.chaos.scenario import Scenario
from llm_island.config import ExperimentConfig
from llm_island.llm.base import _extract_object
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
    """The event objects of `events.jsonl`, plus a problem description per unusable line."""
    events, problems = [], []
    for no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").split("\n"), 1):
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError as e:
            problems.append(f"events.jsonl line {no} is not valid JSON ({e}): {snippet(line)!r}")
            continue
        if isinstance(rec, dict):
            events.append(rec)
        else:
            problems.append(f"events.jsonl line {no} is not a JSON object: {snippet(line)!r}")
    return events, problems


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
