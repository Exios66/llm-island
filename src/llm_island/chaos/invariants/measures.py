"""The measures invariant: answers on their scale, and null answers explained."""

from __future__ import annotations

from llm_island.chaos.invariants.core import (
    RunContext,
    Violation,
    capped,
    invariant,
    not_exercised,
    read_records,
    snippet,
)
from llm_island.measures.instruments import Instrument

# --- measures -----------------------------------------------------------------------------


@invariant("measures")
def check_measures(ctx: RunContext) -> list[Violation]:
    """Every recorded answer is null or a whole number on its scale, and nulls are explained.

    - `measure` records: the answers cover exactly the instrument's items, each null or an
      int within the instrument's scale. `attitude` records: the value is null or an int
      within the configured probe's scale.
    - A record with a null answer lists it in `missing_items`, and a questionnaire
      `parse_failure` event exists for the same agent, day, tick and instrument (or probe).

    A run without any measure or attitude record has nothing to check and is unexercised.
    """
    if ctx.run_dir is None:
        return not_exercised(ctx, "measures")
    records = read_records(ctx.run_dir / "measures.jsonl")
    if not records:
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
    for no, rec in enumerate(records, 1):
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
