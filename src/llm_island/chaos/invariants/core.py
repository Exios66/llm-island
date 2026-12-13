"""The invariant registry, the run context and helpers shared by the checkers."""

from __future__ import annotations

import json
import numbers
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from llm_island.chaos.scenario import Scenario
from llm_island.config import ExperimentConfig

INVARIANT_IDS: tuple[str, ...] = (
    "robustness", "locality", "measurement_isolation", "resources", "config_gate",
    "determinism", "concurrency", "budget", "log_schema", "measures", "audit", "analysis",
)  # fmt: skip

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


def as_number(value) -> float | None:
    """`value` as a float if it is a real number (not a bool), else None."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    return float(value)
