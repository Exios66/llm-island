"""Greedy scenario shrinker: makes a failing scenario as small as it can while it still fails.

`shrink` tries one simplification at a time and keeps it when `still_fails` holds for the
result. The simplifications come in a fixed order (cheapest to judge and biggest win first):

1. drop a shock;
2. drop a resource;
3. drop a group;
4. halve the population (planted personas, workplace and group sizes and member lists are
   cut to fit);
5. reduce the days, to 1 first, else by one (shocks are moved into the remaining days and
   explicit measurement day lists are cut to them);
6. lower a chaos profile's `rate`, to 0 first, else to half (not below 0.01);
7. disable one chaos mode of a profile (never its last one: an empty mode table means the
   default modes);
8. drop a planted persona;
9. drop an instrument or attitude probe.

Each step repeats until none of its candidates still fails; then the next step runs. The
whole order is run again while a pass changed something. Shrinking stops early after
`max_attempts` calls of `still_fails` or `max_seconds`, returning the smallest failing
scenario found so far. A candidate whose check raises counts as not failing. The scenario's
`seed`, `tier`, `expect` and re-run flags are kept; its `note` is rewritten to describe the
shrunk config (`scenario.describe`) followed by "shrunk from <id>" of the original.
"""

from __future__ import annotations

import copy
import dataclasses
import time
from collections.abc import Callable, Iterator

from llm_island.chaos.scenario import Scenario, describe

Candidates = Callable[[dict], Iterator[dict]]
MIN_HALVED_RATE = 0.01  # below this a rate is only tried at 0


def _agent_index(agent_id) -> int | None:
    if isinstance(agent_id, str) and agent_id[:1] == "a" and agent_id[1:].isdigit():
        return int(agent_id[1:])
    return None


def _without(cfg: dict, key: str, i: int) -> dict:
    out = copy.deepcopy(cfg)
    del out[key][i]
    return out


def _drop_shocks(cfg: dict) -> Iterator[dict]:
    for i in range(len(cfg.get("shocks") or [])):
        yield _without(cfg, "shocks", i)


def _drop_resources(cfg: dict) -> Iterator[dict]:
    for i in range(len(cfg.get("resources") or [])):
        yield _without(cfg, "resources", i)


def _drop_groups(cfg: dict) -> Iterator[dict]:
    groups = (cfg.get("structure") or {}).get("groups") or []
    for i in range(len(groups)):
        out = copy.deepcopy(cfg)
        del out["structure"]["groups"][i]
        yield out


def _halve_population(cfg: dict) -> Iterator[dict]:
    pop = cfg.get("population") or {}
    size = pop.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size < 2:
        return
    n = size // 2
    out = copy.deepcopy(cfg)
    out["population"]["size"] = n
    if isinstance(out["population"].get("personas"), list):
        out["population"]["personas"] = out["population"]["personas"][:n]
    structure = out.get("structure") or {}
    for spec in [*(structure.get("workplaces") or []), *(structure.get("groups") or [])]:
        if isinstance(spec.get("size"), int) and spec["size"] > n:
            spec["size"] = n
        if isinstance(spec.get("members"), list):
            kept = [a for a in spec["members"] if (k := _agent_index(a)) is not None and k < n]
            if kept:
                spec["members"] = kept
            else:
                del spec["members"]
                spec["size"] = 0
    yield out


def _with_days(cfg: dict, days: int) -> dict:
    out = copy.deepcopy(cfg)
    out["days"] = days
    for shock in out.get("shocks") or []:
        if isinstance(shock.get("day"), int) and shock["day"] > days:
            shock["day"] = days
    measurement = out.get("measurement") or {}
    schedules = [measurement.get("individual") or {}, measurement.get("group") or {}]
    for table in schedules:
        for name, when in table.items():
            if isinstance(when, list):
                kept = [d for d in when if not isinstance(d, int) or d <= days]
                table[name] = kept or "daily"
    for probe in measurement.get("attitude_probes") or []:
        if isinstance(probe.get("schedule"), list):
            probe["schedule"] = [d for d in probe["schedule"] if not isinstance(d, int) or d <= days] or "daily"
    return out


def _reduce_days(cfg: dict) -> Iterator[dict]:
    days = cfg.get("days")
    if not isinstance(days, int) or isinstance(days, bool) or days < 2:
        return
    yield _with_days(cfg, 1)
    if days - 1 > 1:
        yield _with_days(cfg, days - 1)


def _chaos_profiles(cfg: dict) -> list[str]:
    models = cfg.get("models") or {}
    return [name for name in sorted(models)
            if isinstance(models[name], dict) and isinstance(models[name].get("chaos"), dict)]  # fmt: skip


def _lower_rate(cfg: dict) -> Iterator[dict]:
    for name in _chaos_profiles(cfg):
        rate = cfg["models"][name]["chaos"].get("rate")
        if not isinstance(rate, (int, float)) or rate <= 0:
            continue
        half = round(rate / 2, 6)
        for lower in (0.0, *([half] if half >= MIN_HALVED_RATE else [])):
            out = copy.deepcopy(cfg)
            out["models"][name]["chaos"]["rate"] = lower
            yield out


def _disable_mode(cfg: dict) -> Iterator[dict]:
    for name in _chaos_profiles(cfg):
        modes = cfg["models"][name]["chaos"].get("modes")
        if not isinstance(modes, dict) or len(modes) < 2:
            continue
        for mode in sorted(modes):
            out = copy.deepcopy(cfg)
            del out["models"][name]["chaos"]["modes"][mode]
            yield out


def _drop_personas(cfg: dict) -> Iterator[dict]:
    personas = (cfg.get("population") or {}).get("personas")
    if not isinstance(personas, list):
        return
    for i in range(len(personas)):
        out = copy.deepcopy(cfg)
        del out["population"]["personas"][i]
        if not out["population"]["personas"]:
            del out["population"]["personas"]
        yield out


def _drop_instruments(cfg: dict) -> Iterator[dict]:
    measurement = cfg.get("measurement") or {}
    for table in ("individual", "group"):
        for name in sorted(measurement.get(table) or {}):
            out = copy.deepcopy(cfg)
            del out["measurement"][table][name]
            yield out
    for i in range(len(measurement.get("attitude_probes") or [])):
        out = copy.deepcopy(cfg)
        del out["measurement"]["attitude_probes"][i]
        yield out


STEPS: tuple[Candidates, ...] = (
    _drop_shocks, _drop_resources, _drop_groups, _halve_population, _reduce_days, _lower_rate,
    _disable_mode, _drop_personas, _drop_instruments,
)  # fmt: skip


def shrink(sc: Scenario, still_fails: Callable[[Scenario], bool], max_attempts: int = 200,
           max_seconds: float = 120) -> Scenario:  # fmt: skip
    """The smallest variant of `sc` found for which `still_fails` holds (`sc` itself if none)."""
    deadline = time.monotonic() + max_seconds
    attempts = 0
    origin = f"shrunk from {sc.id}"
    best = sc

    def budget_left() -> bool:
        return attempts < max_attempts and time.monotonic() < deadline

    def fails(candidate: Scenario) -> bool:
        nonlocal attempts
        attempts += 1
        try:
            return bool(still_fails(candidate))
        except Exception:  # noqa: BLE001 - a candidate that cannot be judged is not kept
            return False

    changed = True
    while changed and budget_left():
        changed = False
        for step in STEPS:
            progress = True
            while progress and budget_left():
                progress = False
                for cfg in step(best.config):
                    if not budget_left():
                        break
                    candidate = dataclasses.replace(best, config=cfg, note=f"{describe(cfg)}; {origin}")
                    if fails(candidate):
                        best, progress, changed = candidate, True, True
                        break
    return best
