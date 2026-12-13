"""The resources invariant: non-negative stock, adopted caps and conservation."""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict

from llm_island.chaos.invariants.core import (
    RunContext,
    Violation,
    as_number,
    capped,
    invariant,
    not_exercised,
    read_records,
    snippet,
    tally,
)

# --- resources ----------------------------------------------------------------------------

STOCK_TOLERANCE = 1e-6
_EPS = sys.float_info.epsilon


def _rounding(sizes: list[float], operations: int) -> float:
    """A bound on the rounding error of `operations` float additions of operands of the given
    sizes: no partial sum exceeds the sum of the sizes (same-sign flows stack, so it can be far
    larger than any one operand), and each addition rounds by at most half an ulp of its result.
    Each size is scaled by epsilon before summing, so two sizes of 1e308 do not overflow."""
    bound = operations * sum(_EPS * size for size in sizes)
    return bound if math.isfinite(bound) else math.inf  # unbounded, never stricter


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
      `q_next == min(capacity, q_prev + regen) - takes + contributions`, within 1e-6 plus
      the rounding of those float additions, bounded by the sum of their operands' sizes (a
      gift of 1e308 to a stock of 2 rounds the 2 away; exact arithmetic is not the
      product's). An uncapped stock whose regrowth would overflow skips it, as in the
      product. Days on which a shock set the resource's stock or parameters
      (resource_scarcity, custom set_param) are skipped.

    A run without any resource record has nothing to check and is unexercised.
    """
    if ctx.run_dir is None:
        return not_exercised(ctx, "resources")
    records = read_records(ctx.run_dir / "resources.jsonl")
    if not records:
        return not_exercised(ctx, "resources")  # no resource, or the run ended before day 1 did
    events = read_records(ctx.run_dir / "events.jsonl")
    found = []
    states = [r for r in records if r.get("type") == "state"]
    for r in states:
        q = as_number(r.get("quantity"))
        if q is None or not q >= 0:
            found.append(f"negative or invalid stock: {snippet(str(r.get('resource')))!r} holds "
                         f"{r.get('quantity')!r} at the end of day {r.get('day')!r}")  # fmt: skip
    adopted = [(e.get("tick"), e.get("resource"), as_number(e.get("max_take_per_agent_per_day")))
               for e in events if e.get("type") == "rule" and e.get("event") == "adopted"]  # fmt: skip
    taken: dict[tuple, float] = defaultdict(float)
    cap_checks = conservation_checks = 0
    flows: dict[tuple, float] = defaultdict(float)  # (resource, day) -> contributions - takes
    sizes: dict[tuple, list[float]] = defaultdict(list)  # (resource, day) -> |amount| of each flow
    for r in records:
        if r.get("type") != "ledger":
            continue
        amount = as_number(r.get("amount"))
        if amount is None:
            found.append(f"ledger record without a numeric amount: {snippet(json.dumps(r, sort_keys=True))}")
            continue
        name, day, tick = r.get("resource"), r.get("day"), r.get("tick")
        if r.get("op") in ("contribute", "take"):
            sizes[(name, day)].append(abs(amount))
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
            q, day = as_number(row.get("quantity")), row.get("day")
            if (prev is not None and q is not None and isinstance(day, int) and day == prev["day"] + 1
                    and (name, day) not in reset):  # fmt: skip
                q_prev = as_number(prev.get("quantity"))
                regen = as_number(prev.get("regen_per_day")) or 0.0
                capacity = as_number(prev.get("capacity"))
                if q_prev is not None:
                    start = q_prev + regen if capacity is None else min(capacity, q_prev + regen)
                    if capacity is None and not math.isfinite(start):
                        start = q_prev  # the product skips regrowth that would overflow
                    expected = start + flows[(name, day)]
                    conservation_checks += 1
                    steps = sizes[(name, day)]
                    slack = _rounding([abs(q_prev), abs(regen), *steps], len(steps) + 2)
                    if not abs(q - expected) <= STOCK_TOLERANCE + slack:
                        found.append(f"stock not conserved: {name!r} holds {q:g} at the end of day "
                                     f"{day}, expected {expected:g} ({q_prev:g} after day {day - 1}, "
                                     f"regen {regen:g}, capacity {capacity!r}, net ledger "
                                     f"{flows[(name, day)]:g})")  # fmt: skip
            prev = row
    tally(ctx, "resources.cap_checks", cap_checks)
    tally(ctx, "resources.conservation_checks", conservation_checks)
    return capped("resources", found)
