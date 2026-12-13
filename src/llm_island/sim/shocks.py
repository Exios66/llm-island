"""Shock library: experimental manipulations that change the situation, never behaviour."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from llm_island.config import ConfigError, ShockConfig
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
        k = round(frac * len(chosen))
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


def _tell(world: World, ids: list[str], tick: int, text: str, importance: float) -> None:
    for a in ids:
        world.agents[a].observe(tick, text, importance)



# -- handlers: (world, shock, tick, rng) -> (targets, details) ---------------
def _job_loss(world: World, shock: ShockConfig, tick: int, rng):
    reason = shock.params.get("reason", "workplace automation")
    employer = {}
    for w in world.structure.workplaces:
        for a in w.member_ids:
            employer.setdefault(a, w)
    pool = [a for a in sorted(world.agents) if world.agents[a].employed and a in employer]
    targets = select_targets(world, shock.targets, rng, pool)
    for a in targets:
        w = employer[a]
        world.agents[a].employed = False
        world.structure.remove_member("workplace", w.id, a)
        world.agents[a].observe(
            tick, f"You received a termination notice from {w.name}: you have been laid off "
                  f"and your role has been replaced by {reason}. Your workplace access has been "
                  f"revoked.",
            IMPORTANCE["job_loss"])
    return targets, {"reason": reason, "workplaces": {a: employer[a].id for a in targets}}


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
    return targets, {"item": item, "place": place}


def _resource_scarcity(world: World, shock: ShockConfig, tick: int, rng):
    name = _resource(world, shock.params, "resource_scarcity")
    changes = {k: float(shock.params[k]) for k in ("quantity", "regen_per_day")
               if shock.params.get(k) is not None}
    if changes:
        world.resources.set_param(name, **changes)
    st = world.resources.state(name)
    pool = [a for a in sorted(world.agents) if world.resources.eligible(a, name)]
    targets = select_targets(world, shock.targets, rng, pool)
    text = (f"Word has spread that the {name} supply is running short: only "
            f"{st['quantity']:g} remain, and it refills by {st['regen_per_day']:g} per day.")
    _tell(world, targets, tick, text, IMPORTANCE["resource_scarcity"])
    return targets, {"resource": name, **changes}


def _rumour(world: World, shock: ShockConfig, tick: int, rng):
    p = shock.params
    claim = _req(p, "claim", "rumour")
    about = _agent(world, p, "about", "rumour") if p.get("about") is not None else None
    rid = p.get("id") or f"rum{len(world.rumours):02d}"
    world.rumours.append({"id": rid, "claim": claim, "about": about})
    targets = select_targets(world, shock.targets, rng)
    subject = f" about {world.name(about)}" if about else ""
    _tell(world, targets, tick, f"You heard a rumour{subject}: {claim}", IMPORTANCE["rumour"])
    return targets, {"id": rid, "claim": claim, "about": about}


def _exclusion(world: World, shock: ShockConfig, tick: int, rng):
    p = shock.params
    who = _agent(world, p, "agent", "exclusion")
    kind, sid = _scope(world, p, "exclusion")
    sname = world.scope_name(kind, sid)
    world.structure.remove_member(kind, sid, who)
    remaining = world.structure.members(kind, sid)
    targets = select_targets(world, shock.targets, rng, remaining)
    text = p.get("text") or f"{sname.capitalize()} has decided to exclude {world.name(who)}."
    _tell(world, targets, tick, text, IMPORTANCE["exclusion"])
    world.agents[who].observe(
        tick, p.get("text") or f"You have been excluded from {sname}.", IMPORTANCE["exclusion"])
    return sorted(set(targets) | {who}), {"agent": who, "scope": {"kind": kind, "id": sid}}


def _leader_change(world: World, shock: ShockConfig, tick: int, rng):
    p = shock.params
    who = _agent(world, p, "agent", "leader_change")
    kind, sid = _scope(world, p, "leader_change")
    if who not in world.structure.members(kind, sid):
        world.structure.add_member(kind, sid, who)
    try:
        world.structure.set_leader(kind, sid, who)
    except ValueError as e:
        raise ConfigError(f"shock 'leader_change': params.scope: {e}") from e
    targets = select_targets(world, shock.targets, rng, world.structure.members(kind, sid))
    sname = world.scope_name(kind, sid)
    _tell(world, targets, tick,
          f"{world.name(who)} is now the leader of {sname}.", IMPORTANCE["leader_change"])
    return targets, {"agent": who, "scope": {"kind": kind, "id": sid}}


def _betrayal(world: World, shock: ShockConfig, tick: int, rng):
    p = shock.params
    who = _agent(world, p, "agent", "betrayal")
    name = _resource(world, p, "betrayal")
    amount = float(_req(p, "amount", "betrayal"))
    out = world.resources.take(who, name, amount, world.clock.day(tick), secret=True, force=True)
    details = {"agent": who, "resource": name, "requested": amount,
               "taken": out.amount if out.ok else 0.0, "ok": out.ok, "reason": out.reason}
    if not out.ok:
        return [], details
    pool = [a for a in world.resources._members(name) if a != who]
    targets = select_targets(world, shock.targets, rng, pool)
    _tell(world, targets, tick,
          f"You discovered that {world.name(who)} secretly took {out.amount:g} of the shared "
          f"{name} without telling anyone.", IMPORTANCE["betrayal"])
    return targets, details


def _custom(world: World, shock: ShockConfig, tick: int, rng):
    p = shock.params
    text = _req(p, "text", "custom")
    effects = p.get("effects") or []
    for i, e in enumerate(effects):
        where = f"shock 'custom': params.effects[{i}]"
        op = e.get("op")
        if op == "set_param":
            name = e.get("resource")
            try:
                world.resources.state(name)
            except KeyError:
                raise ConfigError(f"{where}.resource: unknown resource {name!r}") from None
            vals = {k: float(e[k]) for k in ("quantity", "regen_per_day", "capacity") if k in e}
            world.resources.set_param(name, **vals)
        elif op in ("remove_member", "set_leader"):
            kind, sid = _scope_of(world, e.get("scope"), f"{where}.scope")
            who = e.get("agent")
            if who not in world.agents:
                raise ConfigError(f"{where}.agent: unknown agent {who!r}")
            if op == "remove_member":
                world.structure.remove_member(kind, sid, who)
            else:
                try:
                    world.structure.set_leader(kind, sid, who)
                except ValueError as err:
                    raise ConfigError(f"{where}.scope: {err}") from err
        else:
            raise ConfigError(f"{where}.op: unknown op {op!r}")
    targets = select_targets(world, shock.targets, rng)
    _tell(world, targets, tick, text, IMPORTANCE["custom"])
    return targets, {"text": text, "effects": list(effects)}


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
        targets, details = handler(world, shock, tick, rng)
    except ConfigError as e:
        msg = str(e)
        if not msg.startswith("shock"):
            msg = f"shock {shock.type!r}: {msg}"
        raise ConfigError(msg) from e
    controls = sorted(set(world.agents) - set(targets))
    return {"type": "shock", "shock_type": shock.type, "tick": tick,
            "day": world.clock.day(tick), "targets": targets, "controls": controls,
            "details": details}
