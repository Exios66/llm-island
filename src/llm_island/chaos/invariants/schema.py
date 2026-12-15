"""The log_schema invariant: every JSONL line is a JSON object with its type's keys."""

from __future__ import annotations

import json

from llm_island.chaos.invariants.core import (
    MAX_DETAILS,
    RunContext,
    Violation,
    invariant,
    not_exercised,
    snippet,
)
from llm_island.llm.base import valid_cut_off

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
    "rules_pending": ("day", "tick", "rules"),
    "shock": ("day", "tick", "shock_type", "targets", "controls", "details"),
    "reflection": ("agent_id", "day", "tick", "text"),
    "parse_failure": ("purpose", "day", "tick"),
    "run_end": ("reason", "ticks_completed"),  # and `cut_off`, optional, checked by its shape
}
RESOURCE_KEYS: dict[str, tuple[str, ...]] = {
    "ledger": ("tick", "op", "agent_id", "resource", "amount", "day", "secret", "forced"),
    "state": ("tick", "day", "resource", "scope", "scope_id", "quantity", "regen_per_day",
              "capacity", "cap"),
}
_TYPED_STREAMS = {"events.jsonl": ("event", EVENT_KEYS), "resources.jsonl": ("resource record", RESOURCE_KEYS)}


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
        return not_exercised(ctx, "log_schema")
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
                if kind == "run_end" and "cut_off" in rec and not valid_cut_off(rec["cut_off"]):
                    found.append(f"{rel} line {no}: run_end cut_off is not as CallLog.cut_off writes it: "
                                 f"{snippet(json.dumps(rec['cut_off']))!r}")
        v += [Violation("log_schema", d) for d in found[:MAX_DETAILS]]
        if len(found) > MAX_DETAILS:
            v.append(Violation("log_schema", f"{rel}: {len(found) - MAX_DETAILS} more problem line(s)"))
    return v
