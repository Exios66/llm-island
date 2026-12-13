"""Canary invariants: locality and measurement isolation."""

from __future__ import annotations

from pathlib import Path

from llm_island.chaos import CANARY_RE
from llm_island.chaos.invariants.core import (
    RunContext,
    Violation,
    capped,
    invariant,
    not_exercised,
    read_records,
    snippet,
    tally,
)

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
