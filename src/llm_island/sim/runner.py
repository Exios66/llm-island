"""Building a run (population, structure, agents), running it, and running experiments.

Randomness: `population.persona_seed` drives everything about the population and its
social structure (personas, households/workplaces/groups, initial relationships and
slice assignment), each from its own generator, so they are identical across conditions
and seeds. The run `seed` drives the simulation generator (shock targeting, conversation
randomness) and the mock clients.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np

from llm_island.agents.agent import Agent
from llm_island.agents.logics import make_logic
from llm_island.agents.memory import AssociativeMemory
from llm_island.agents.persona import (
    Persona,
    PersonaFallbacks,
    cache_key,
    load_or_generate_personas,
)
from llm_island.config import (
    ChaosSettings,
    Condition,
    ConfigError,
    ConfigIdentity,
    ExperimentConfig,
    PopulationSlice,
    agent_ids,
    check_seeds,
    current_config_identity,
    expand_conditions,
    first_shock_day,
    ignored_profile_changes,
    read_saved_config,
    resolved_config_yaml,
    select_conditions,
)
from llm_island.llm.base import BudgetExhausted, CallLog, LLMClient, error_text
from llm_island.llm.registry import (
    build_client,
    build_client_checked,
    build_clients,
    run_profiles,
)
from llm_island.measures.instruments import due_instruments
from llm_island.sim.game_master import GameMaster, load_instruments
from llm_island.sim.logging import (
    RunLogger,
    dumps,
    run_end,
)
from llm_island.sim.shocks import apply_shock
from llm_island.sim.world_state import World
from llm_island.world.clock import Clock
from llm_island.world.map import default_island_map
from llm_island.world.relationships import RelationshipGraph
from llm_island.world.resources import ResourceSystem
from llm_island.world.structure import DEFAULT_GROUPS, SocialStructure, build_structure

FORMATIVE_IMPORTANCE = 0.7
# Independent random streams derived from persona_seed.
_PERSONA_STREAM, _STRUCTURE_STREAM, _GRAPH_STREAM, _SLICE_STREAM = range(4)
# LLM calls per decision (first attempts) for each logic.
CALLS_PER_DECISION = {"minimal": 1, "rational": 3, "esa": 4}


def _stream(persona_seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng([persona_seed, stream])


# --- validation ---------------------------------------------------------------------------


RUMOUR_KEYS = ("id", "claim", "about")


def _check_planted_ids(cfg: ExperimentConfig) -> None:
    """A planted persona's `id` must be text and must not repeat another agent's id."""
    explicit = cfg.population.personas
    for i, spec in enumerate(explicit):
        given = spec.get("id")
        if given is not None and (not isinstance(given, str) or not given):
            raise ConfigError(f"population.personas[{i}].id: must be a non-empty string, got {given!r}")
    ids = [(explicit[i].get("id") if i < len(explicit) else None) or f"a{i:02d}"
           for i in range(cfg.population.size)]  # fmt: skip
    # Unplanted ids are unique by position, so a clash always involves a planted `id`.
    for j, spec in enumerate(explicit):
        aid = spec.get("id")
        if aid is not None and ids.count(aid) > 1:
            raise ConfigError(f"population.personas[{j}].id: duplicate agent id {aid!r} "
                              "(agents without an `id` are numbered a00, a01, ... by position)")


def _dry_world(cfg: ExperimentConfig, ids: list[str]) -> World:
    """The run's deterministic structure and resources with stand-in agents (no LLM calls)."""
    town = default_island_map()
    structure = build_structure(cfg.structure, ids, town, _stream(cfg.population.persona_seed, _STRUCTURE_STREAM),
                                ticks_per_day=cfg.ticks_per_day)  # fmt: skip
    resources = ResourceSystem(cfg.resources, structure, ids)
    agents = {}
    for aid in ids:
        agent = Agent(Persona(aid, aid, 0, {}, "", "", []), AssociativeMemory(),
                      make_logic("minimal"), None, "")  # fmt: skip
        agent.employed = any(aid in w.member_ids for w in structure.workplaces)
        agents[aid] = agent
    clock = Clock(cfg.ticks_per_day, cfg.start_hour, cfg.tick_minutes)
    return World(clock, town, structure, resources, RelationshipGraph(ids), agents,
                 [], np.random.default_rng(0))  # fmt: skip


def _check_persona_cache(cfg: ExperimentConfig) -> None:
    """An explicit `population.persona_cache` must name a file: not an existing directory, and
    not a path ending in a separator (which can only be a directory)."""
    given = cfg.population.persona_cache
    if not given:
        return
    if given.endswith(tuple(sep for sep in ("/", os.sep, os.altsep) if sep)):
        raise ConfigError(f"population.persona_cache: {given!r} ends in a path separator; it must name a file, "
                          "e.g. personas/<name>.json")
    if os.path.isdir(given):  # False, not an error, for a path that cannot be stat'ed
        raise ConfigError(f"population.persona_cache: {given!r} is a directory; it must name a file, "
                          "e.g. personas/<name>.json")


def check_persona_cache_path(cfg: ExperimentConfig, out_dir: str | Path) -> None:
    """The persona cache a run of `cfg` under `out_dir` uses (`persona_cache_path`), the default
    `<out_dir>/<name>/personas.json` included, must not be a directory: every run would fail on it.
    An explicit one is also checked by `validate_run_config`, which knows no `out_dir`."""
    _check_persona_cache(cfg)
    cache = persona_cache_path(cfg, out_dir)
    if os.path.isdir(cache):  # a path that cannot be stat'ed is left to the run, as before this check
        which = "" if cfg.population.persona_cache else " (the default, as persona_cache is not set)"
        raise ConfigError(f"population.persona_cache: the persona cache {cache}{which} is a directory; remove it, "
                          "or set population.persona_cache to a file")


def validate_run_config(cfg: ExperimentConfig) -> None:
    """Checks that need more than the schema, all without any LLM call.

    An explicit persona cache that is a directory (`_check_persona_cache`), instrument names,
    group venues, explicit group members and leaders, resource scopes,
    top-level rumours, and every shock: each is dry-applied, in firing order, to a throwaway
    copy of the run's deterministic structure (from `persona_seed`) with stand-in agents.
    """
    load_instruments(cfg)
    _check_persona_cache(cfg)
    _check_planted_ids(cfg)
    town = default_island_map()
    for i, spec in enumerate(cfg.structure.groups or DEFAULT_GROUPS):
        venue = spec.venue
        if venue not in town:
            raise ConfigError(
                f"structure.groups[{i}].venue: unknown location {venue!r}; "
                f"known: {sorted(town.locations)}"
            )
    ids = agent_ids(cfg)
    world = _dry_world(cfg, ids)
    for i, r in enumerate(cfg.resources):
        if r.scope != "town":
            try:
                world.structure.members(r.scope, r.scope_id or "")
            except KeyError as e:
                raise ConfigError(f"resources[{i}].scope_id: {e.args[0]}") from None
    # A run keys rumours by id (reach, tone ratings): one id given again to the same rumour (claim
    # and about) seeds it again (reach counts every seed), but given to another it would merge two
    # rumours. The run registers the top-level ones first, then each rumour shock as it fires; an
    # id-less one gets rum<n>, n counting the rumours before it (`sim.shocks._rumour`).
    first: dict[str, tuple[str, tuple]] = {}  # rumour id -> (where it was first given, (claim, about))

    def different_rumour(rid: str, rumour: tuple, where: str) -> str | None:
        """Why `rid` cannot be given to `rumour` (claim, about) at `where`, or None if it can."""
        if rid not in first or first[rid][1] == rumour:
            first.setdefault(rid, (where, rumour))
            return None
        return (f"rumour id {rid!r} is given to a different rumour (claim or about) at {first[rid][0]}; one id "
                "names one rumour, and may repeat only with the same claim and about (to seed it again)")
    for i, rumour in enumerate(cfg.rumours):
        where = f"rumours[{i}]"
        if not isinstance(rumour, dict):
            raise ConfigError(f"{where}: expected a mapping with id and claim")
        unknown = sorted(set(rumour) - set(RUMOUR_KEYS))
        if unknown:
            raise ConfigError(f"{where}: unknown key(s) {unknown}; known: {list(RUMOUR_KEYS)}")
        for key in ("id", "claim"):
            if not isinstance(rumour.get(key), str) or not rumour[key]:
                raise ConfigError(f"{where}.{key}: required text")
        if rumour.get("about") is not None and rumour["about"] not in world.agents:
            raise ConfigError(f"{where}.about: unknown agent id {rumour['about']!r}")
        why = different_rumour(rumour["id"], (rumour["claim"], rumour.get("about")), where)
        if why:
            raise ConfigError(f"{where}.id: {why}")
    world.rumours.extend(dict(r) for r in cfg.rumours)
    order = sorted(range(len(cfg.shocks)), key=lambda i: (cfg.shocks[i].day, cfg.shocks[i].tick))
    for i in order:
        shock = cfg.shocks[i]
        tick = world.clock.tick_for(shock.day, shock.tick)
        try:
            event = apply_shock(world, shock, tick, world.rng)
        except ConfigError as e:
            raise ConfigError(f"shocks[{i}]: {e}") from e
        if event["shock_type"] == "rumour":
            rid, auto = event["details"]["id"], not shock.params.get("id")
            got = f"has no (or an empty) params.id and gets {rid!r} automatically"
            why = different_rumour(rid, (event["details"]["claim"], event["details"]["about"]),
                                   f"shocks[{i}], which {got}" if auto else f"shocks[{i}].params.id")
            if why and auto:
                raise ConfigError(f"shocks[{i}]: {why}; shocks[{i}] {got} (rum<n>, n counting the rumours "
                                  "before it): give it an id of its own")
            if why:
                raise ConfigError(f"shocks[{i}].params.id: {why}")


# --- building a world ---------------------------------------------------------------------


def slice_sizes(mix: list[PopulationSlice], size: int) -> list[int]:
    """`round(fraction * size)` per slice, the remainder going to the last slice."""
    sizes, left = [], size
    for i, s in enumerate(mix):
        n = left if i == len(mix) - 1 else min(left, round(s.fraction * size))
        sizes.append(n)
        left -= n
    return sizes


def assign_slices(persona_ids: list[str], mix: list[PopulationSlice],
                  persona_seed: int) -> dict[str, dict]:  # fmt: skip
    """agent_id -> {model, logic, slice}; slices shuffled over the id-ordered population."""
    ids = sorted(persona_ids)
    labels = [k for k, n in enumerate(slice_sizes(mix, len(ids))) for _ in range(n)]
    order = _stream(persona_seed, _SLICE_STREAM).permutation(len(labels))
    labels = [labels[int(j)] for j in order]
    return {pid: {"model": mix[k].model, "logic": mix[k].logic, "slice": k}
            for pid, k in zip(ids, labels)}  # fmt: skip


def persona_generator(cfg: ExperimentConfig) -> str:
    """The instrument profile that writes personas (part of the persona cache key).

    Canonical JSON of the profile name and the settings that change what it writes:
    backend, base_url, model, temperature, max_tokens (the output limit of persona calls, which
    can truncate them) and, for a chaos backend, the chaos settings in effect (the defaults when
    the block is absent; other backends ignore the block). Not api_key_env, nor
    structured_max_tokens, which persona generation does not use; nor, for the anthropic backend,
    temperature, which it does not send (`AnthropicClient.complete`). Every other backend's key
    is as it was before that.
    """
    p = cfg.models[cfg.instrument_model]
    chaos = (p.chaos or ChaosSettings()).model_dump(mode="json") if p.backend == "chaos" else None
    key = {"profile": cfg.instrument_model, "backend": p.backend, "base_url": p.base_url, "model": p.model,
           "temperature": p.temperature, "max_tokens": p.max_tokens, "chaos": chaos}
    if p.backend == "anthropic":
        del key["temperature"]
    return json.dumps(key, sort_keys=True, separators=(",", ":"))


def build_world(
    cfg: ExperimentConfig,
    seed: int,
    clients: dict[str, LLMClient],
    *,
    persona_client: LLMClient,
    persona_cache: Path | None = None,
    persona_fallbacks: PersonaFallbacks | None = None,
) -> tuple[World, list[Persona], dict[str, dict]]:
    """Personas, structure, relationships, resources and agents; returns (world, personas, assignment).
    `persona_fallbacks`, if given, counts what persona generation could not get from the model."""
    ps = cfg.population.persona_seed
    personas = load_or_generate_personas(cfg.population, persona_client,
                                         _stream(ps, _PERSONA_STREAM), persona_cache,
                                         generator_model=persona_generator(cfg),
                                         fallbacks=persona_fallbacks)  # fmt: skip
    personas = sorted(personas, key=lambda p: p.id)
    ids = [p.id for p in personas]

    town = default_island_map()
    structure = build_structure(cfg.structure, ids, town, _stream(ps, _STRUCTURE_STREAM),
                                ticks_per_day=cfg.ticks_per_day)
    graph = RelationshipGraph(ids)
    graph.init_from_structure(structure, {p.id: p.traits for p in personas},
                              _stream(ps, _GRAPH_STREAM))  # fmt: skip
    resources = ResourceSystem(cfg.resources, structure, ids)
    assignment = assign_slices(ids, cfg.population.mix, ps)
    homes = {a: h.home_id for h in structure.households for a in h.member_ids}

    agents: dict[str, Agent] = {}
    for p in personas:
        spec = assignment[p.id]
        memory = AssociativeMemory()
        for text in p.formative_memories:
            memory.add(0, text, importance=FORMATIVE_IMPORTANCE, kind="formative")
        agent = Agent(p, memory, make_logic(spec["logic"]), clients[spec["model"]], spec["model"])
        agent.location_id = homes.get(p.id, "town_square")
        agent.employed = any(p.id in w.member_ids for w in structure.workplaces)
        agents[p.id] = agent

    clock = Clock(cfg.ticks_per_day, cfg.start_hour, cfg.tick_minutes)
    world = World(clock, town, structure, resources, graph, agents,
                  copy.deepcopy(cfg.rumours), np.random.default_rng(seed))  # fmt: skip
    return world, personas, assignment


def _structure_dict(s: SocialStructure) -> dict:
    return {
        "households": [asdict(h) for h in s.households],
        "workplaces": [asdict(w) for w in s.workplaces],
        "groups": [asdict(g) for g in s.groups],
    }


def _write_json(path: Path, data) -> None:
    path.write_text(dumps(data, indent=2) + "\n", encoding="utf-8")


# --- running ------------------------------------------------------------------------------

# Per-run files the runner writes besides the RunLogger's streams. A new run in the same
# directory removes them (`_clear_run_artifacts`) right after its RunLogger has truncated the
# streams and graph snapshots and deleted the derived metrics/, audit/ and viz.html, and
# before anything else is written.
RUN_ARTIFACTS = ("config.resolved.yaml", "personas.json", "assignment.json", "structure.json",
                 "llm_calls.jsonl", "llm_calls_personas.jsonl")  # fmt: skip


def _clear_run_artifacts(run_dir: Path, persona_cache: Path) -> None:
    """Remove the `RUN_ARTIFACTS` of an earlier run in `run_dir`, so a run that dies early never
    leaves old files next to new ones. Only files directly in `run_dir`: a symlink is removed,
    never its target; a directory of such a name is not ours and stays; and the persona cache,
    when `population.persona_cache` places it in the run directory, is kept. That is checked by
    path and, for a regular file, by identity (`samefile`), which also catches another spelling of
    its name on a case-insensitive filesystem, or a hard link."""
    cache = persona_cache.parent.resolve() / persona_cache.name
    for name in RUN_ARTIFACTS:
        path = run_dir / name
        if path.parent.resolve() / path.name == cache:
            continue
        if path.is_symlink():
            path.unlink()  # the link, never its target
        elif not path.is_dir() and not (path.exists() and cache.exists() and path.samefile(cache)):
            path.unlink(missing_ok=True)


class Terminated(KeyboardInterrupt):
    """SIGTERM, raised by the handler the `run` command installs while its runs go, so a run
    stops on it as on Ctrl-C (one `except KeyboardInterrupt` covers both)."""


def interrupt_error(exc: KeyboardInterrupt) -> str:
    """The `error` of an interrupted run's `run_end`: "interrupted (SIGINT)" or "(SIGTERM)"."""
    return f"interrupted ({'SIGTERM' if isinstance(exc, Terminated) else 'SIGINT'})"


def _end_run(logger: RunLogger, run_dir: Path, reason: str, done: int, error: str | None,
             unwinding: BaseException | None, cut_off: dict | None = None) -> str | None:
    """Close the run's logs around its `run_end`; return the run's error, which is always the
    `error` its run_end logs. `cut_off` (`CallLog.cut_off`: the simulation's replies cut off at
    max_tokens or refused), if not None, goes in the run_end as is.

    measures, tone and resources are closed and events.jsonl flushed first: if that fails, the
    run ends with reason "error" and "closing the run's logs failed: <type>: <message>" (after
    its own error, if it had one). Then run_end is written; events.jsonl is closed last, and if
    only that fails a `warning:` on stderr names the run and the result stands.
    While an exception is on its way out (`unwinding`: an interrupt, say), it keeps its run_end,
    and an error closing the logs or writing run_end goes with it as a note instead of replacing
    it (`RunLogger.close_while_raising`). An interrupt while the data logs close is the run's
    interrupt: its run_end says so (the exact interrupt text; an error the run had already failed
    with becomes a note on the interrupt), and it is raised once run_end is logged and the logs
    closed. Another BaseException there (SystemExit) ends the run as one from the run's body does,
    reason "error" with no error text, and is raised the same way.

    One window is left: a Ctrl-C while the final close of events.jsonl runs, with nothing else
    unwinding, arrives after run_end is written, so run_end keeps its reason (completed, say)
    while the interrupt reaches the caller (the CLI reports it).
    """
    interrupted: BaseException | None = None  # raised while the logs closed, with nothing else unwinding
    try:
        logger.close_data_streams()
    except Exception as exc:  # noqa: BLE001 - the run's error, logged in its run_end
        if unwinding is not None:
            unwinding.add_note(f"closing the run's logs also failed: {type(exc).__name__}: {exc}")
        else:
            failed = f"closing the run's logs failed: {type(exc).__name__}: {exc}"
            reason, error = "error", failed if error is None else f"{error}; {failed}"
    except BaseException as exc:  # noqa: BLE001 - Ctrl-C, SIGTERM, SystemExit: logged, then raised
        if unwinding is None:
            if isinstance(exc, KeyboardInterrupt):
                if error is not None:  # run_end keeps the exact interrupt text
                    exc.add_note(f"the run had already failed: {error}")
                reason, error = "interrupted", interrupt_error(exc)
            else:  # as one leaving the run's body: reason error, no error text (none is known)
                reason = "error"
            unwinding = interrupted = exc
        # else the exception already unwinding goes on (an interrupt too, as a rule)
    end = {"type": "run_end", "reason": reason, "ticks_completed": done}
    if error is not None:
        end["error"] = error
    if cut_off is not None:  # only then: a run of the mock or chaos never has it
        end["cut_off"] = cut_off
    try:
        logger.event(end)  # line-buffered: written and flushed
    except Exception as exc:
        if unwinding is None:  # a full disk, say: this error leaves the run, the logs closed
            logger.close_while_raising(exc)
            raise
        unwinding.add_note(f"writing the run's run_end failed: {type(exc).__name__}: {exc}")
        logger.close_while_raising(unwinding)
        if interrupted is not None:
            raise interrupted from None
        return error
    except BaseException as exc:  # an interrupt mid-write: still close the logs
        logger.close_while_raising(exc)
        raise
    try:
        logger.close()
    except Exception as exc:  # noqa: BLE001 - run_end is in: the run's result stands
        print(f"warning: run {run_dir}: closing events.jsonl after its run_end failed: {type(exc).__name__}: {exc}",
              file=sys.stderr)  # fmt: skip
        if unwinding is not None:
            unwinding.add_note(f"closing the run's logs also failed: {type(exc).__name__}: {exc}")
    if interrupted is not None:
        raise interrupted
    return error


def run_single(
    cfg: ExperimentConfig,
    condition_name: str,
    seed: int,
    out_dir: Path,
    *,
    factor_values: dict | None = None,
) -> Path:
    """Run one condition with one seed into `<out_dir>/<experiment>/<condition>/seed_<n>`.

    A run that fails part-way is not raised: it ends with a `run_end` event whose `reason`
    is "error" and whose `error` names the exception (see `run_single_checked`). An interrupt
    (KeyboardInterrupt, or `Terminated`) is: the run first ends with reason "interrupted".
    """
    return run_single_checked(cfg, condition_name, seed, out_dir, factor_values=factor_values)[0]


def run_single_checked(
    cfg: ExperimentConfig,
    condition_name: str,
    seed: int,
    out_dir: Path,
    *,
    factor_values: dict | None = None,
    on_personas: Callable[[PersonaFallbacks], None] | None = None,
) -> tuple[Path, str | None]:
    """Like `run_single`, also returning the error ("<type>: <message>") if the run failed.

    `on_personas(fallbacks)` is called once the run's personas are built, if generating them fell
    back (`PersonaFallbacks.degraded`; they are then not cached).

    A KeyboardInterrupt (Ctrl-C) or `Terminated` (SIGTERM under the `run` command) ends the run
    with a `run_end` whose reason is "interrupted" and whose error is `interrupt_error(exc)`, and
    is then raised again, so no further run starts. An interrupt leaving this function carries the
    run directory as `run_dir` and, as `run_started`, whether the run's logger had started (if
    not, the directory still holds whatever an earlier run left there).

    A run that completed or ran out of budget logs its rules still pending, if any, in one
    `rules_pending` event just before its `run_end` (`GameMaster.log_pending_rules`); an error or
    interrupted run does not.

    When any of the simulation's replies was cut off at max_tokens or refused (by the provider's
    stop reason), the run_end counts them in `cut_off` (`CallLog.cut_off`); else it has no
    `cut_off`, so mock and chaos runs log exactly what they did before.

    The returned error is always the one the run's `run_end` logs. An error closing the run's
    measures, tone or resources log (a flush on a full disk) fails the run, appended to its own
    error if it had one; one closing events.jsonl, after run_end, only warns on stderr. Neither
    replaces an exception on its way out: it becomes a note on it (`_end_run`).
    """
    validate_run_config(cfg)
    run_dir = run_dir_of(cfg, condition_name, seed, out_dir)
    cache = persona_cache_path(cfg, out_dir)
    reason, done, error = "error", 0, None
    unwinding: BaseException | None = None  # an exception leaving the run, for the clean-up below
    logger: RunLogger | None = None
    call_log: CallLog | None = None
    gm: GameMaster | None = None
    # Everything from here on is inside the try, setting up the directory included: an OSError
    # there (a directory or a locked file of an artifact's name, a full disk) is this run's
    # recorded error, and the experiment goes on. The RunLogger starts first: if it fails,
    # nothing has been cleared; once it has started, the old logs and derived outputs are gone,
    # so a clearing that fails partway still ends in this run's run_end with reason error,
    # never in the earlier run's `completed`.
    try:
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            logger = RunLogger(run_dir)  # truncates the streams, deletes metrics/, audit/ and viz.html
            logger.event({"type": "run_start", "experiment": cfg.name, "condition": condition_name,
                          "seed": seed, "factor_values": factor_values or {}})  # fmt: skip
            _clear_run_artifacts(run_dir, cache)
            # Written first, so even a run that fails at once records the config it was started with.
            (run_dir / "config.resolved.yaml").write_text(resolved_config_yaml(cfg), encoding="utf-8")
            # The budget covers the simulation only.
            call_log = CallLog(run_dir / "llm_calls.jsonl", cfg.budget.max_llm_calls)
            persona_calls_path = run_dir / "llm_calls_personas.jsonl"
            persona_calls_path.write_text("", encoding="utf-8")
            persona_log = CallLog(persona_calls_path, None)
            clients = build_clients(cfg, seed, call_log)
            # Personas come from the instrument model seeded by persona_seed, so the same
            # population is generated whichever run happens to fill the cache. Their calls are
            # logged apart and not budgeted, so a cold or warm cache leaves the simulation unchanged.
            persona_client = build_client(cfg, cfg.instrument_model, cfg.population.persona_seed,
                                          persona_log)  # fmt: skip
            fallbacks = PersonaFallbacks()
            world, personas, assignment = build_world(cfg, seed, clients, persona_client=persona_client,
                                                      persona_cache=cache, persona_fallbacks=fallbacks)  # fmt: skip
            if fallbacks.degraded and on_personas is not None:
                on_personas(fallbacks)
            _write_json(run_dir / "personas.json", [p.to_dict() for p in personas])
            _write_json(run_dir / "assignment.json", assignment)
            _write_json(run_dir / "structure.json", _structure_dict(world.structure))
            gm = GameMaster(world, cfg, clients, logger, world.rng)
            exhausted = False
            try:
                for tick in range(cfg.days * cfg.ticks_per_day):
                    gm.step(tick)
                    done += 1
            except BudgetExhausted:
                exhausted = True
            # Just before run_end, which stays the last line. A failure writing it (a full disk)
            # fails the run like any other error: reason "error", never a silent budget_exhausted.
            gm.log_pending_rules()
            reason = "budget_exhausted" if exhausted else "completed"
        except BudgetExhausted:  # from the set-up only (the persona build, say): the loop catches its own
            reason = "budget_exhausted"
        except KeyboardInterrupt as exc:  # Ctrl-C, or Terminated: logged below, then raised again
            reason, error, unwinding = "interrupted", interrupt_error(exc), exc
            raise
        except Exception as exc:  # noqa: BLE001 - any failure ends this run, not the experiment
            error = error_text(exc)
        except BaseException as exc:  # SystemExit, say: raised again, after the clean-up
            unwinding = exc
            raise
        finally:
            # run_end first: shutting the pool down waits for calls in flight, and a second Ctrl-C (or
            # a kill) then must not cost the run its run_end. Only this thread writes the logs, and
            # closing the pool writes nothing, so the order changes no file.
            try:
                if logger is not None:  # else the directory could not be set up: nothing to log into
                    cut_off = None if call_log is None else call_log.cut_off()
                    error = _end_run(logger, run_dir, reason, done, error, unwinding, cut_off)
            finally:
                if gm is not None:
                    gm.close()
    except KeyboardInterrupt as exc:  # from the run or from its clean-up: the CLI names the run
        exc.run_dir = run_dir
        exc.run_started = logger is not None  # its logs were reset and its run_end is due
        raise
    return run_dir, error


def preflight_clients(configs) -> None:
    """Build, once, every model client the runs of `configs` will build, before any of them starts.

    A run builds a client for each profile it uses (the registry's `run_profiles`: the mix's
    profiles and `instrument_model`), so a missing SDK or an unset
    `api_key_env` variable would fail every run in turn, each after clearing its directory.
    Building each distinct (name, profile) here first raises that error (one of the registry's
    `CLIENT_SETUP_ERRORS`) while nothing is written; any other error from a client's constructor
    is raised as a ClientSetupError that names the profile (`build_client_checked`). The clients
    are thrown away: building one makes no LLM call and logs nothing.
    """
    seen: set[tuple[str, str]] = set()
    for cfg in configs:
        for name in run_profiles(cfg):
            key = (name, cfg.models[name].model_dump_json())
            if key in seen:
                continue
            seen.add(key)
            build_client_checked(cfg, name, 0, CallLog(None, None))


def run_dir_of(cfg: ExperimentConfig, condition_name: str, seed: int, out_dir: str | Path) -> Path:
    """The directory of the run of condition `condition_name` and `seed` under `out_dir`."""
    return Path(out_dir) / cfg.name / condition_name / f"seed_{seed}"


def completed_check(run_dir: Path, current: ConfigIdentity, cfg: ExperimentConfig) -> tuple[bool, str | None]:
    """For `run --skip-completed`: whether `run_dir` holds a run that completed with the config
    `cfg`, whose identity is `current` (`config.current_config_identity`), so it can be left
    alone; and a note: when it completed with another config (or one that is missing, unreadable
    or no longer valid), saying it runs again; when it is left alone but its saved model profiles
    differ from `cfg`'s (`config.ignored_profile_changes`), saying what differs, since `audit`
    reads the saved file, which is never rewritten.

    Completed means the last line of its events.jsonl is a run_end with reason "completed"
    (`sim.logging.run_end`). Its config.resolved.yaml is compared by `config.config_identity`, as
    analyze's `config_sha` compares runs: read with today's defaults, without `seeds`, `runtime`,
    the profiles a run does not use and `api_key_env`. Any other run (interrupted, error,
    budget_exhausted, cut short, missing) is simply run again: (False, None).
    """
    end = run_end(run_dir)
    if end is None or end.get("reason") != "completed":
        return False, None
    saved = read_saved_config(run_dir)
    if saved.identity is None or not saved.identity.valid:
        return False, (f"note: {run_dir} completed but its config.resolved.yaml is missing, unreadable or no "
                       "longer valid; running it again")  # fmt: skip
    if saved.identity != current:
        return False, f"note: {run_dir} completed with a different config; running it again"
    changes = ignored_profile_changes(saved.config, cfg)
    if not changes:
        return True, None
    return True, (f"note: {run_dir} completed with this config apart from model profiles no run uses or "
                  f"api_key_env ({', '.join(changes)}); left alone, so audit still reads its saved "
                  "config.resolved.yaml")  # fmt: skip


@dataclass
class PlannedRun:
    """One (condition, seed) run of an experiment, and whether `--skip-completed` skips it."""

    condition: Condition
    seed: int
    run_dir: Path
    skip: bool = False
    note: str | None = None  # why a completed run runs again, or how a skipped one differs (`completed_check`)


def plan_runs(cfg: ExperimentConfig, out_dir: str | Path, *, seeds: list[int] | None = None,
              conditions: list[str] | None = None, skip_completed: bool = False) -> list[PlannedRun]:
    """Every (condition, seed) run of `run_experiment`, in order, checked (`validate_run_config`,
    and `check_persona_cache_path` under `out_dir`);
    with `skip_completed`, those that completed with the config they would run with now are
    marked `skip` (`completed_check`). Reads run directories only to check them; writes nothing."""
    check_seeds(seeds)
    conds = _select(cfg, conditions)
    for c in conds:
        validate_run_config(c.config)
        check_persona_cache_path(c.config, out_dir)
    plan = []
    for c in conds:
        current = current_config_identity(c.config) if skip_completed else None
        for seed in (list(seeds) if seeds is not None else c.config.seeds):
            run = PlannedRun(c, seed, run_dir_of(c.config, c.name, seed, out_dir))
            if skip_completed:
                run.skip, run.note = completed_check(run.run_dir, current, c.config)
            plan.append(run)
    return plan


class ExperimentRuns(list):
    """The run directories of an experiment, in order, plus `failed`: (run_dir, error) pairs, and
    `skipped`: the directories `--skip-completed` left alone (also in the list, in order)."""

    def __init__(self, dirs=(), failed=(), skipped=()):
        super().__init__(dirs)
        self.failed: list[tuple[Path, str]] = list(failed)
        self.skipped: list[Path] = list(skipped)


def run_experiment(
    cfg: ExperimentConfig,
    out_dir: Path,
    *,
    seeds: list[int] | None = None,
    conditions: list[str] | None = None,
    skip_completed: bool = False,
    on_run_start: Callable[[PlannedRun, int, int], None] | None = None,
    on_run_end: Callable[[PlannedRun, str | None], None] | None = None,
    on_personas: Callable[[PlannedRun, PersonaFallbacks], None] | None = None,
) -> ExperimentRuns:
    """Every (condition, seed) run in order; `conditions` selects by name, `seeds` replaces the config's.

    Every model client the runs need is built first (`preflight_clients`): a missing
    SDK or API key raises before any run directory is touched. A run that fails later is logged
    as such and the experiment goes on; failures are listed in the result's `failed`. An
    interrupt stops the experiment (see `run_single_checked`).

    With `skip_completed`, a run that completed with the config it would run with now is left
    untouched and listed in `skipped` (`plan_runs`); only the runs that execute need their
    clients. A completed run whose config changed runs again, after a note on stderr.

    Runs go one after another, and the callbacks are called on the calling thread, for the CLI
    to report as it goes: `on_run_start(run, i, n)` just before the `i`-th of the `n` runs that
    execute (skipped ones not counted), and `on_run_end(run, error)` as soon as a run has ended,
    with its error or None (completed, or out of budget), and for a skipped run at its place in
    the order. An interrupted run raises instead (no `on_run_end`). `on_personas(run, fallbacks)` is
    called during a run whose persona generation fell back (`run_single_checked`).
    """
    plan = plan_runs(cfg, out_dir, seeds=seeds, conditions=conditions, skip_completed=skip_completed)
    preflight_clients(run.condition.config for run in plan if not run.skip)
    total = sum(not run.skip for run in plan)
    started = 0
    runs = ExperimentRuns()
    for run in plan:
        runs.append(run.run_dir)
        if run.skip:
            if run.note:
                print(run.note, file=sys.stderr)
            runs.skipped.append(run.run_dir)
            if on_run_end is not None:
                on_run_end(run, None)
            continue
        if run.note:
            print(run.note, file=sys.stderr)
        started += 1
        if on_run_start is not None:
            on_run_start(run, started, total)
        c = run.condition
        personas = None if on_personas is None else partial(on_personas, run)
        run_dir, error = run_single_checked(c.config, c.name, run.seed, out_dir,
                                            factor_values=c.factor_values, on_personas=personas)  # fmt: skip
        if error is not None:
            runs.failed.append((run_dir, error))
        if on_run_end is not None:
            on_run_end(run, error)
    return runs


# --- cost estimate ------------------------------------------------------------------------

# Bytes of llm_calls.jsonl per simulation call that `estimate_calls` counts. It is a rough figure:
# the bytes per call grow with the town (prompts list more people) and the estimate counts more
# calls than a run makes. Measured on the mock backend, one seed each, bytes written per estimated
# call: 4 agents x 3 days 1.2-1.5 KB; the 6-agent smoke config 1.3 KB; 10 x 5 days 1.4-1.7 KB;
# the 20-agent, 10-12-day examples 1.6-2.0 KB; 40 x 20 days 1.8-2.4 KB; 80 x 20 days 2.5-3.6 KB
# (313 MB written by the ESA run); 160 x 10-20 days 3.3-3.7 KB; 240 x 10 days (ESA) 3.8 KB. The
# constant is about their geometric middle, so runs of 4 to 240 agents wrote 0.56 to 1.8 times
# the estimate. Real models write longer replies, so their logs are bigger.
CALL_LOG_BYTES_PER_CALL = 2100


def approx_size(n: int) -> str:
    """`n` bytes for a reader: one decimal below 10 of a unit, whole units from 10 to 999
    (decimal KB, MB, GB). Rounded first, then the unit picked, so 999,600 is 1.0 MB, not 1000 KB."""
    if n == 0:
        return "0 KB"
    for unit, scale in (("KB", 10**3), ("MB", 10**6), ("GB", 10**9)):
        shown = f"{n / scale:.1f}"
        if float(shown) >= 10:
            shown = f"{n / scale:.0f}"
        if float(shown) < 1000 or unit == "GB":
            return f"{shown} {unit}"
    raise AssertionError("unreachable")


def _per_run_calls(e: dict[str, int]) -> int:
    """The simulation calls one run of a condition is estimated to make, from its `estimate_calls`
    (every run of a condition makes the same estimate); 0 without runs."""
    return (e["total"] - e["personas"]) // e["runs"] if e["runs"] else 0


def _capped(calls: int, cap: int | None) -> int:
    """At most `calls`, and at most `cap` (`budget.max_llm_calls`, None for no limit): the budget
    stops a run before its call number cap + 1, so a cap of 0 or less allows none."""
    return calls if cap is None else max(0, min(calls, cap))


def budget_notes(estimates: dict[str, dict[str, int]], caps: dict[str, int | None], factors: bool) -> list[str]:
    """`run --dry-run`'s note for each condition with runs whose `budget.max_llm_calls` (`caps`, by
    condition name) is above 0 and below the simulation calls estimated per run: the budget, not
    the estimate, bounds what a run makes. Persona calls are not budgeted. A budget of 0 or less
    has its config warning instead (`config._budget_warnings`). `factors`: name the conditions."""
    notes = []
    for name, e in estimates.items():
        cap, per_run = caps.get(name), _per_run_calls(e)
        if name == "experiment" or cap is None or not 0 < cap < per_run:
            continue
        notes.append(f"note: budget.max_llm_calls {cap} stops each run" + (f" of {name}" if factors else "")
                     + f" after at most {cap} simulation calls, fewer than the {per_run} estimated per run; "
                     f"at most {cap * e['runs']} in total for {e['runs']} run(s), plus any persona calls")
    return notes


def call_log_note(estimates: dict[str, dict[str, int]], factors: bool,
                  caps: dict[str, int | None] | None = None) -> str:
    """The approximate size of llm_calls.jsonl per run of each condition with runs, and in
    total, from `run --dry-run`'s `estimates` (`estimate_calls` per condition, plus key
    "experiment"); persona calls are logged elsewhere. `caps`: each condition's
    `budget.max_llm_calls`, which, when below the estimate, bounds the calls a run logs
    (`_capped`). `factors`: name the conditions."""
    caps = caps or {}
    capped = {name: _capped(_per_run_calls(e), caps.get(name))
              for name, e in estimates.items() if name != "experiment"}

    def size(calls: int) -> str:
        return approx_size(calls * CALL_LOG_BYTES_PER_CALL)

    per_run = [f"{size(capped[name])} per run" + (f" for {name}" if factors else "")
               for name, e in estimates.items() if name != "experiment" and e["runs"]]
    lead = f"{', '.join(per_run)}; " if per_run else ""
    total = estimates["experiment"]
    # The experiment's calls, less what each condition's budget cuts from its runs.
    calls = total["total"] - total["personas"] - sum(
        (_per_run_calls(e) - capped[name]) * e["runs"] for name, e in estimates.items() if name != "experiment")
    return (f"note: llm_calls.jsonl will take roughly {lead}{size(calls)} in total for {total['runs']} run(s) "
            f"({CALL_LOG_BYTES_PER_CALL / 1000:g} KB per estimated call; mock runs of 4 to 240 agents wrote 0.56 "
            "to 1.8 times that, more in larger towns, and real models' longer replies make it bigger)")


def _estimate_run(cfg: ExperimentConfig) -> dict[str, int]:
    n = cfg.population.size
    ticks = cfg.days * cfg.ticks_per_day
    out = {f"decisions_{logic}": 0 for logic in CALLS_PER_DECISION}
    esa_agents = 0
    for s, k in zip(cfg.population.mix, slice_sizes(cfg.population.mix, n)):
        out[f"decisions_{s.logic}"] += k * ticks * CALLS_PER_DECISION[s.logic]
        esa_agents += k if s.logic == "esa" else 0
    conversations = ticks * (n // 2)  # each conversation needs at least two agents
    out["reflections"] = esa_agents * cfg.days
    out["narration"] = ticks * n  # at most one per occupied location
    out["utterances"] = conversations * cfg.conversation.max_turns
    out["tone"] = conversations
    m = cfg.measurement
    schedules = {**m.individual, **m.group, **{p.id: p.schedule for p in m.attitude_probes}}
    first_shock = first_shock_day(cfg)
    due = sum(
        len(due_instruments(schedules, day, tod, cfg.ticks_per_day, first_shock, cfg.days))
        for day in range(1, cfg.days + 1) for tod in range(cfg.ticks_per_day)
    )  # fmt: skip
    out["measures"] = due * n  # one call per agent per due instrument
    return out


def _persona_calls(cfg: ExperimentConfig) -> int:
    """Persona-generation calls for one population: a worldview and memories per agent,
    except what planted personas already give."""
    explicit = cfg.population.personas
    calls = 0
    for i in range(cfg.population.size):
        spec = explicit[i] if i < len(explicit) else {}
        calls += (spec.get("worldview") is None) + (spec.get("formative_memories") is None)
    return calls


def persona_cache_path(cfg: ExperimentConfig, out_dir: str | Path) -> Path:
    """The persona cache file of a run of `cfg` written under `out_dir`.

    An explicit `population.persona_cache` (relative to the working directory), else
    `personas.json` in the experiment directory `<out_dir>/<name>`.
    """
    if cfg.population.persona_cache:
        return Path(cfg.population.persona_cache)
    return Path(out_dir) / cfg.name / "personas.json"


def _select(cfg: ExperimentConfig, conditions: list[str] | None) -> list[Condition]:
    """The conditions of `cfg`, or those named in `conditions` (see `select_conditions`)."""
    return select_conditions(expand_conditions(cfg), conditions)


def _persona_key(cfg: ExperimentConfig) -> str:
    return json.dumps(cache_key(cfg.population, persona_generator(cfg)), sort_keys=True)


def estimate_calls(cfg: ExperimentConfig, *, out_dir: str | Path = "runs",
                   seeds: list[int] | None = None,
                   conditions: list[str] | None = None,
                   runs: dict[str, list[int]] | None = None) -> dict[str, int]:  # fmt: skip
    """Rough upper bound of LLM calls for the whole experiment, by category.

    `out_dir`, `seeds` and `conditions` are as for `run_experiment` (`out_dir` defaults to the
    CLI's `--out`). Counts first attempts only (parse-failure retries can add up to two calls
    each). Personas are cached in a file and shared by the runs that use that file for the same
    population (persona cache key), so they are counted once per (cache file, population); files
    are compared by resolved path. A file used by more than one population is overwritten as
    they take turns, so any run may regenerate: those conditions count persona calls for every run.

    `runs`, when given, maps each selected condition's name to the seeds that will run (in place
    of `seeds`; `run --dry-run --skip-completed` leaves out the runs it would skip). A condition
    with none counts nothing, its personas included.
    """
    check_seeds(seeds)
    selected = []
    for c in _select(cfg, conditions):
        run_seeds = seeds if runs is None else runs.get(c.name, [])
        selected.append(c.config if run_seeds is None else c.config.model_copy(update={"seeds": list(run_seeds)}))
    caches = [(c, str(persona_cache_path(c, out_dir).resolve()), _persona_key(c)) for c in selected if c.seeds]
    keys_by_file: dict[str, set[str]] = {}
    for _, file, key in caches:
        keys_by_file.setdefault(file, set()).add(key)
    counted: set[tuple[str, str]] = set()
    personas = 0
    for c, file, key in caches:
        if len(keys_by_file[file]) > 1:
            personas += _persona_calls(c) * len(c.seeds)
        elif (file, key) not in counted:
            counted.add((file, key))
            personas += _persona_calls(c)
    totals: dict[str, int] = {"personas": personas}
    runs = 0
    for c in selected:
        per_run = _estimate_run(c)
        n_seeds = len(c.seeds)
        runs += n_seeds
        for k, v in per_run.items():
            totals[k] = totals.get(k, 0) + v * n_seeds
    totals["total"] = sum(totals.values())
    totals["runs"] = runs
    return totals
