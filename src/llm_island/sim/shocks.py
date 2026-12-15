"""Shock library: experimental manipulations that change the situation, never behaviour."""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from llm_island.config import ConfigError, ShockConfig, target_count
from llm_island.sim.world_state import World

IMPORTANCE = {
    "job_loss": 0.9, "mugging": 0.9, "resource_scarcity": 0.7, "rumour": 0.7,
    "betrayal": 0.85, "exclusion": 0.8, "leader_change": 0.8, "custom": 0.7,
}


def _scope_of(world: World, spec: Any, where: str) -> tuple[str, str]:
    if not isinstance(spec, dict) or "kind" not in spec or "id" not in spec:
        raise ConfigError(f"{where}: expected {{kind, id}}")
    kind, sid = spec["kind"], spec["id"]
    try:
        world.structure.members(kind, sid)
    except KeyError as e:
        raise ConfigError(f"{where}: {e.args[0]}") from e
    return kind, sid


TARGET_KEYS = ("scope", "agents", "exclude", "fraction")
PARAM_KEYS = {
    "job_loss": ("reason",),
    "mugging": ("item", "place"),
    "resource_scarcity": ("resource", "quantity", "regen_per_day"),
    "rumour": ("claim", "about", "id"),
    "exclusion": ("agent", "scope", "text"),
    "leader_change": ("agent", "scope"),
    "betrayal": ("agent", "resource", "amount"),
    "custom": ("text", "effects"),
}
# Params that are text by meaning (a reason, an item or place, an id, a resource name, an
# announcement): any other value is a ConfigError, checked once in `apply_shock` for every
# shock. Agent params are checked by `_agent`; scopes by `_scope_of`.
TEXT_PARAMS = {
    "job_loss": ("reason",),
    "mugging": ("item", "place"),
    "resource_scarcity": ("resource",),
    "rumour": ("claim", "id"),
    "exclusion": ("text",),
    "betrayal": ("resource",),
    "custom": ("text",),
}
EFFECT_KEYS = {
    "set_param": ("op", "resource", "quantity", "regen_per_day", "capacity"),
    "remove_member": ("op", "scope", "agent"),
    "set_leader": ("op", "scope", "agent"),
}


def _number(value: Any, where: str, *, positive: bool = False) -> float:
    """A finite number >= 0 (> 0 with `positive`), else a ConfigError naming `where`."""
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):  # OverflowError: an int too large for a float
        v = math.nan
    if isinstance(value, bool) or not math.isfinite(v) or v < 0 or (positive and v == 0):
        bound = "> 0" if positive else ">= 0"
        raise ConfigError(f"{where}: expected a finite number {bound}, got {value!r}")
    return v


def _check_targets(world: World, targets: Any) -> None:
    if not isinstance(targets, dict):
        raise ConfigError(f"targets: expected a mapping, got {targets!r}")
    unknown = sorted(set(targets) - set(TARGET_KEYS))
    if unknown:
        raise ConfigError(f"targets: unknown key(s) {unknown}; known: {list(TARGET_KEYS)}")
    for key in ("agents", "exclude"):
        ids = targets.get(key)
        # `agents` given at all replaces the pool (`select_targets`), so null is not "omitted";
        # `exclude` is read only when it holds something, so null there removes no one.
        if ids is None and not (key == "agents" and key in targets):
            continue
        if not isinstance(ids, list) or not all(isinstance(a, str) for a in ids):
            raise ConfigError(f"targets.{key}: expected a list of agent ids (text), got {ids!r}")
        bad = sorted({a for a in ids if a not in world.agents})
        if bad:
            raise ConfigError(f"targets.{key}: unknown agent id(s) {bad}")
    if "scope" in targets:
        _scope_of(world, targets["scope"], "targets.scope")
    if targets.get("fraction") is not None:
        frac = _number(targets["fraction"], "targets.fraction")
        if frac > 1.0:
            raise ConfigError(f"targets.fraction: {frac} is outside 0..1")


def select_targets(world: World, targets: dict, rng: np.random.Generator,
                   pool: list[str] | None = None) -> list[str]:
    targets = targets or {}
    chosen = sorted(world.agents) if pool is None else sorted(pool)
    if "scope" in targets:
        kind, sid = _scope_of(world, targets["scope"], "targets.scope")
        members = set(world.structure.members(kind, sid))
        chosen = [a for a in chosen if a in members]
    if "agents" in targets:
        chosen = sorted(a for a in set(targets["agents"]) if a in world.agents)
    if targets.get("exclude"):
        gone = set(targets["exclude"])
        chosen = [a for a in chosen if a not in gone]
    if targets.get("fraction") is not None:
        frac = float(targets["fraction"])
        if not 0.0 <= frac <= 1.0:
            raise ConfigError(f"targets.fraction: {frac} is outside 0..1")
        k = target_count(frac, len(chosen))
        if k >= len(chosen):
            return sorted(chosen)
        if k <= 0:
            return []
        idx = rng.choice(len(chosen), size=k, replace=False)
        chosen = [chosen[int(i)] for i in idx]
    return sorted(chosen)


# -- helpers ---------------------------------------------------------------
def _req(params: dict, key: str, shock: str) -> Any:
    if params.get(key) is None:
        raise ConfigError(f"shock {shock!r}: missing required param {key!r}")
    return params[key]


def _agent(world: World, params: dict, key: str, shock: str) -> str:
    aid = _req(params, key, shock)
    if not isinstance(aid, str):
        raise ConfigError(f"shock {shock!r}: params.{key}: expected an agent id (text), got {aid!r}")
    if aid not in world.agents:
        raise ConfigError(f"shock {shock!r}: params.{key}: unknown agent {aid!r}")
    return aid


def _resource(world: World, params: dict, shock: str) -> str:
    name = _req(params, "resource", shock)
    try:
        world.resources.state(name)
    except KeyError:
        raise ConfigError(f"shock {shock!r}: params.resource: unknown resource {name!r}") from None
    return name


def _scope(world: World, params: dict, shock: str) -> tuple[str, str]:
    return _scope_of(world, _req(params, "scope", shock), f"shock {shock!r}: params.scope")


def _install_leader(world: World, kind: str, sid: str, who: str, tick: int) -> list[dict]:
    """Make `who` the leader of the scope; returns the workplaces they left, with their leaders.

    A workplace leader is transferred from any other workplace (membership is exclusive) and
    works at the new one, so someone laid off earlier is employed again. This never depends on
    who is employed where at that moment, which can differ by run seed (random `job_loss`).
    Each workplace left is `{"id", "leader"}` with its leader afterwards (None if nobody is left);
    when `who` led it, the member who takes over is told.
    """
    before = {w.id: w.leader_id for w in world.structure.workplaces}
    left_ids = world.structure.set_leader(kind, sid, who)
    if kind == "workplace":
        world.agents[who].employed = True
    left = []
    for wid in left_ids:
        leader = next(w.leader_id for w in world.structure.workplaces if w.id == wid)
        left.append({"id": wid, "leader": leader})
        if before[wid] == who and leader is not None:
            world.agents[leader].observe(
                tick, f"You are now the leader of {world.scope_name('workplace', wid)}.",
                IMPORTANCE["leader_change"])
    return left


def _tell(world: World, ids: list[str], tick: int, text: str, importance: float) -> None:
    for a in ids:
        world.agents[a].observe(tick, text, importance)



# -- handlers: (world, shock, tick, rng) -> (targets, details, pool) ---------
# `pool` is who was eligible for the shock (None: everyone); `apply_shock` logs as controls the
# pool minus the targets and minus the agent the shock is about.
def _job_loss(world: World, shock: ShockConfig, tick: int, rng):
    reason = shock.params.get("reason", "workplace automation")
    employer = {}
    for w in world.structure.workplaces:
        for a in w.member_ids:
            employer.setdefault(a, w)
    pool = [a for a in sorted(world.agents) if world.agents[a].employed and a in employer]
    # `targets.agents` replaces the pool, but only the employed can be laid off. A named agent
    # without a job is skipped and listed, not an error: whether they still have one can depend
    # on the run seed (an earlier random job_loss), which validation's dry run cannot know.
    selector = dict(shock.targets or {})
    not_employed = sorted({a for a in selector.get("agents") or [] if a not in pool})
    if not_employed:
        selector["agents"] = [a for a in selector["agents"] if a in pool]
    targets = select_targets(world, selector, rng, pool)
    for a in targets:
        w = employer[a]
        world.agents[a].employed = False
        world.structure.remove_member("workplace", w.id, a)
        world.agents[a].observe(
            tick, f"You received a termination notice from {w.name}: you have been laid off "
                  f"and your role has been replaced by {reason}. You no longer work there.",
            IMPORTANCE["job_loss"])
    details: dict[str, Any] = {"reason": reason, "workplaces": {a: employer[a].id for a in targets}}
    if not_employed:
        details["not_employed"] = not_employed
    return targets, details, pool


def _mugging(world: World, shock: ShockConfig, tick: int, rng):
    item = shock.params.get("item", "phone")
    place = shock.params.get("place")
    if place is not None and place in world.town:
        place = world.town.get(place).name
    where = f" near {place}" if place else ""
    targets = select_targets(world, shock.targets, rng)
    for a in targets:
        world.agents[a].possessions.discard(item)
        world.agents[a].observe(
            tick, f"You were mugged{where}: a stranger took your {item} and ran off.",
            IMPORTANCE["mugging"])
    return targets, {"item": item, "place": place}, None


def _resource_scarcity(world: World, shock: ShockConfig, tick: int, rng):
    name = _resource(world, shock.params, "resource_scarcity")
    changes = {k: _number(shock.params[k], f"params.{k}") for k in ("quantity", "regen_per_day")
               if shock.params.get(k) is not None}
    if changes:
        world.resources.set_param(name, **changes)
    st = world.resources.state(name)
    details: dict[str, Any] = {"resource": name, **changes}
    if "quantity" in changes and st["quantity"] != changes["quantity"]:  # clamped to capacity
        details["quantity"] = st["quantity"]
        details["requested_quantity"] = changes["quantity"]
    pool = [a for a in sorted(world.agents) if world.resources.eligible(a, name)]
    targets = select_targets(world, shock.targets, rng, pool)
    text = (f"Word has spread that the {name} supply is running short: only "
            f"{st['quantity']:g} remain, and it refills by {st['regen_per_day']:g} per day.")
    _tell(world, targets, tick, text, IMPORTANCE["resource_scarcity"])
    return targets, details, pool


def _rumour(world: World, shock: ShockConfig, tick: int, rng):
    p = shock.params
    claim = _req(p, "claim", "rumour")  # text: checked in apply_shock (TEXT_PARAMS)
    about = _agent(world, p, "about", "rumour") if p.get("about") is not None else None
    rid = str(p.get("id") or f"rum{len(world.rumours):02d}")
    world.rumours.append({"id": rid, "claim": claim, "about": about})
    targets = select_targets(world, shock.targets, rng)
    subject = f" about {world.name(about)}" if about else ""
    _tell(world, targets, tick, f"You heard a rumour{subject}: {claim}", IMPORTANCE["rumour"])
    return targets, {"id": rid, "claim": claim, "about": about}, None


def _exclusion(world: World, shock: ShockConfig, tick: int, rng):
    p = shock.params
    who = _agent(world, p, "agent", "exclusion")
    kind, sid = _scope(world, p, "exclusion")
    if kind == "household":
        # Homes follow household membership only at the start of a run, so excluding someone
        # from a household would leave them sleeping there; groups and workplaces only.
        raise ConfigError("shock 'exclusion': params.scope: households cannot exclude members; "
                          "use a group or workplace")
    # Someone who never belonged cannot be excluded (a config mistake, independent of the run
    # seed, so the dry run catches it). Someone who left earlier (e.g. laid off by a random
    # job_loss) is still announced as excluded, but nothing is removed or recorded.
    if not world.structure.was_member(kind, sid, who):
        raise ConfigError(f"shock 'exclusion': params.agent: {who!r} is not a member of {kind} {sid!r}")
    sname = world.scope_name(kind, sid)
    world.structure.exclude_member(kind, sid, who)
    remaining = world.structure.members(kind, sid)
    targets = select_targets(world, shock.targets, rng, remaining)
    text = p.get("text") or f"{sname.capitalize()} has decided to exclude {world.name(who)}."
    _tell(world, targets, tick, text, IMPORTANCE["exclusion"])
    world.agents[who].observe(
        tick, p.get("text") or f"You have been excluded from {sname}.", IMPORTANCE["exclusion"])
    return sorted(set(targets) | {who}), {"agent": who, "scope": {"kind": kind, "id": sid}}, remaining


def _leader_change(world: World, shock: ShockConfig, tick: int, rng):
    p = shock.params
    who = _agent(world, p, "agent", "leader_change")
    kind, sid = _scope(world, p, "leader_change")
    if kind == "household":
        raise ConfigError("shock 'leader_change': params.scope: households have no leader")
    left = _install_leader(world, kind, sid, who, tick)
    members = world.structure.members(kind, sid)
    targets = select_targets(world, shock.targets, rng, members)
    sname = world.scope_name(kind, sid)
    _tell(world, targets, tick,
          f"{world.name(who)} is now the leader of {sname}.", IMPORTANCE["leader_change"])
    return targets, {"agent": who, "scope": {"kind": kind, "id": sid}, "left": left}, members


def _betrayal(world: World, shock: ShockConfig, tick: int, rng):
    p = shock.params
    who = _agent(world, p, "agent", "betrayal")
    name = _resource(world, p, "betrayal")
    amount = _number(_req(p, "amount", "betrayal"), "shock 'betrayal': params.amount", positive=True)
    out = world.resources.take(who, name, amount, world.clock.day(tick), secret=True, force=True)
    details = {"agent": who, "resource": name, "requested": amount,
               "taken": out.amount if out.ok else 0.0, "ok": out.ok, "reason": out.reason}
    pool = [a for a in world.resources._members(name) if a != who]
    if not out.ok:
        return [], details, pool
    targets = select_targets(world, shock.targets, rng, pool)
    _tell(world, targets, tick,
          f"You discovered that {world.name(who)} secretly took {out.amount:g} of the shared "
          f"{name} without telling anyone.", IMPORTANCE["betrayal"])
    return targets, details, pool


def _custom_effect(world: World, i: int, e: Any) -> tuple:
    """One validated custom effect as (op, *args); a ConfigError names the bad field."""
    where = f"shock 'custom': params.effects[{i}]"
    if not isinstance(e, dict):
        raise ConfigError(f"{where}: expected a mapping like {{op: set_param, ...}}, got {e!r}")
    op = e.get("op")
    if op not in EFFECT_KEYS:
        raise ConfigError(f"{where}.op: unknown op {op!r}; known: {list(EFFECT_KEYS)}")
    unknown = sorted(set(e) - set(EFFECT_KEYS[op]))
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown} for op {op!r}; "
                          f"known: {list(EFFECT_KEYS[op])}")
    if op == "set_param":
        name = e.get("resource")
        if not isinstance(name, str):
            raise ConfigError(f"{where}.resource: expected text (a resource name), got {name!r}")
        try:
            world.resources.state(name)
        except KeyError:
            raise ConfigError(f"{where}.resource: unknown resource {name!r}") from None
        vals = {k: _number(e[k], f"{where}.{k}", positive=k == "capacity")
                for k in ("quantity", "regen_per_day", "capacity") if k in e}
        if not vals:
            raise ConfigError(f"{where}: set_param needs quantity, regen_per_day or capacity")
        return op, name, vals
    kind, sid = _scope_of(world, e.get("scope"), f"{where}.scope")
    who = e.get("agent")
    if not isinstance(who, str):
        raise ConfigError(f"{where}.agent: expected an agent id (text), got {who!r}")
    if who not in world.agents:
        raise ConfigError(f"{where}.agent: unknown agent {who!r}")
    if op == "set_leader" and kind == "household":
        raise ConfigError(f"{where}.scope: households have no leader")
    if op == "remove_member" and kind == "household":
        raise ConfigError(f"{where}.scope: households cannot remove members; use a group or workplace")
    return op, kind, sid, who


def _custom(world: World, shock: ShockConfig, tick: int, rng):
    p = shock.params
    text = _req(p, "text", "custom")
    effects = p.get("effects") or []
    if not isinstance(effects, list):
        raise ConfigError("shock 'custom': params.effects: expected a list of effects")
    # Validate every effect before applying any, so a bad effect never half-applies.
    planned = [_custom_effect(world, i, e) for i, e in enumerate(effects)]
    for op, *args in planned:
        if op == "set_param":
            name, vals = args
            world.resources.set_param(name, **vals)
        elif op == "remove_member":
            world.structure.remove_member(*args)
        else:
            _install_leader(world, *args, tick)
    targets = select_targets(world, shock.targets, rng)
    _tell(world, targets, tick, text, IMPORTANCE["custom"])
    return targets, {"text": text, "effects": list(effects)}, None


# The `details` key naming the agent a shock is about (see analysis.load.shock_cohort).
FOCAL_KEY = {"exclusion": "agent", "leader_change": "agent", "betrayal": "agent", "rumour": "about"}

SHOCKS: dict[str, Callable] = {
    "job_loss": _job_loss, "mugging": _mugging, "resource_scarcity": _resource_scarcity,
    "rumour": _rumour, "exclusion": _exclusion, "leader_change": _leader_change,
    "betrayal": _betrayal, "custom": _custom,
}


def apply_shock(world: World, shock: ShockConfig, tick: int, rng: np.random.Generator) -> dict:
    handler = SHOCKS.get(shock.type)
    if handler is None:
        raise ConfigError(f"shock type: unknown shock {shock.type!r}; known: {sorted(SHOCKS)}")
    try:
        unknown = sorted(set(shock.params) - set(PARAM_KEYS[shock.type]))
        if unknown:
            raise ConfigError(f"params: unknown key(s) {unknown}; known: {list(PARAM_KEYS[shock.type])}")
        for key in TEXT_PARAMS.get(shock.type, ()):
            value = shock.params.get(key)
            if value is not None and not isinstance(value, str):
                raise ConfigError(f"shock {shock.type!r}: params.{key}: expected text, got {value!r}")
        _check_targets(world, shock.targets)
        targets, details, pool = handler(world, shock, tick, rng)
    except ConfigError as e:
        msg = str(e)
        if not msg.startswith("shock"):
            msg = f"shock {shock.type!r}: {msg}"
        raise ConfigError(msg) from e
    # Controls: agents eligible for the shock (its pool) who were neither targeted nor its subject.
    focal = details.get(FOCAL_KEY[shock.type]) if shock.type in FOCAL_KEY else None
    eligible = set(world.agents) if pool is None else set(pool)
    controls = sorted(eligible - set(targets) - {focal})
    return {"type": "shock", "shock_type": shock.type, "tick": tick,
            "day": world.clock.day(tick), "targets": targets, "controls": controls,
            "details": details}
