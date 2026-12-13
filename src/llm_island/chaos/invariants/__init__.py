"""Invariant checkers over a scenario's run directory.

Each checker takes a `RunContext` and returns a list of `Violation`s (empty when the invariant
holds). `INVARIANTS` maps invariant ids to checkers, kept in the order of `INVARIANT_IDS`.
Checkers must never report a violation on a correct run: where an invariant cannot be checked
exactly from the logs, the checker implements a weaker sound version and says so. A checker
with nothing to check in a run (no run directory, no re-run to compare, no resource or measure
record, no canary to follow, an audit outside the sample) records itself in
`RunContext.unexercised` and is not counted as run.

`audit` and `analysis` run product code that writes `audit/` and `metrics/` into the run
directory. Neither writes a `.jsonl` file or touches the streams `determinism` and
`concurrency` compare, so the checkers' order does not matter
(`test_audit_and_analysis_leave_the_logs_unchanged`).

The checkers live in one module per group (`outcome`, `schema`, `canary`, `resources`,
`measures`, `audit`, `analysis`); importing this package registers all of them.
"""

from __future__ import annotations

from llm_island.chaos.invariants import (
    analysis,
    audit,
    canary,
    measures,
    outcome,
    resources,
    schema,
)
from llm_island.chaos.invariants.analysis import check_analysis, non_finite
from llm_island.chaos.invariants.audit import (
    AUDIT_CHAOS,
    AUDIT_SAMPLE,
    audit_selected,
    check_audit,
)
from llm_island.chaos.invariants.canary import (
    DECISION_PURPOSES,
    SPOKEN_PURPOSES,
    canary_origins,
    check_locality,
    check_measurement_isolation,
    tick_phases,
)
from llm_island.chaos.invariants.core import (
    INVARIANT_IDS,
    INVARIANTS,
    MAX_DETAILS,
    SNIPPET,
    Checker,
    RunContext,
    Violation,
    as_number,
    call_records,
    capped,
    invariant,
    not_exercised,
    read_events,
    read_jsonl,
    read_records,
    snippet,
    tally,
)
from llm_island.chaos.invariants.measures import check_measures
from llm_island.chaos.invariants.outcome import (
    CALL_LOGS,
    CHAOS_ERROR_TYPES,
    COMPARED_STREAMS,
    ESTIMATE_FACTOR,
    MAX_PARSE_RETRIES,
    PARSE_CHECKED,
    RUN_END_REASONS,
    check_budget,
    check_concurrency,
    check_config_gate,
    check_determinism,
    check_robustness,
    compare_streams,
    gave_up_calls,
)
from llm_island.chaos.invariants.resources import STOCK_TOLERANCE, check_resources
from llm_island.chaos.invariants.schema import (
    EVENT_KEYS,
    RESOURCE_KEYS,
    check_log_schema,
)

__all__ = [
    "AUDIT_CHAOS", "AUDIT_SAMPLE", "CALL_LOGS", "CHAOS_ERROR_TYPES", "COMPARED_STREAMS",
    "DECISION_PURPOSES", "ESTIMATE_FACTOR", "EVENT_KEYS", "INVARIANTS", "INVARIANT_IDS",
    "MAX_DETAILS", "MAX_PARSE_RETRIES", "PARSE_CHECKED", "RESOURCE_KEYS", "RUN_END_REASONS",
    "SNIPPET", "SPOKEN_PURPOSES", "STOCK_TOLERANCE", "Checker", "RunContext", "Violation",
    "analysis", "as_number", "audit", "audit_selected", "call_records", "canary",
    "canary_origins", "capped", "check_analysis", "check_audit", "check_budget",
    "check_concurrency", "check_config_gate", "check_determinism", "check_locality",
    "check_log_schema", "check_measurement_isolation", "check_measures", "check_resources",
    "check_robustness", "compare_streams", "gave_up_calls", "invariant", "measures",
    "non_finite", "not_exercised", "outcome", "read_events", "read_jsonl", "read_records",
    "resources", "schema", "snippet", "tally", "tick_phases",
]  # fmt: skip
