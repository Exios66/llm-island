"""Running one scenario through the real simulator and checking its invariants."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from llm_island.chaos import MODES
from llm_island.chaos.invariants import (
    CHAOS_ERROR_TYPES,
    INVARIANTS,
    RunContext,
    Violation,
    snippet,
)
from llm_island.chaos.scenario import Scenario
from llm_island.config import ConfigError, ExperimentConfig, expand_conditions
from llm_island.sim.runner import run_single_checked, validate_run_config

CONCURRENCY = 4  # runtime.concurrency of the concurrency-equivalence run


@dataclass
class ScenarioResult:
    scenario_id: str
    violations: list[Violation] = field(default_factory=list)
    modes_seen: dict[str, int] = field(default_factory=dict)
    invariants_run: list[str] = field(default_factory=list)
    seconds: float = 0.0
    checks: dict[str, int] = field(default_factory=dict)  # comparisons made, see RunContext.checks


def selected(only: set[str] | None) -> list[str]:
    """The invariant ids to apply, in registry order; unknown ids in `only` are an error."""
    if only is None:
        return list(INVARIANTS)
    unknown = sorted(set(only) - set(INVARIANTS))
    if unknown:
        raise ValueError(f"unknown invariant(s) {unknown}; known: {list(INVARIANTS)}")
    return [name for name in INVARIANTS if name in only]


def _run(cfg: ExperimentConfig, out_dir: Path) -> tuple[Path, str | None]:
    """One run of the config's (single) condition and first seed; exceptions propagate."""
    cond = expand_conditions(cfg)[0]
    return run_single_checked(cond.config, cond.name, cfg.seeds[0], out_dir,
                              factor_values=cond.factor_values)  # fmt: skip


def _rerun(cfg: ExperimentConfig, out_dir: Path) -> tuple[Path, str | None]:
    """A comparison run's directory and the exception text if it raised.

    The directory is returned even then (its files show the damage), and the caller records
    the exception so the checker can report it.
    """
    try:
        return _run(cfg, out_dir)[0], None
    except Exception as e:  # noqa: BLE001 - reported by the determinism/concurrency checkers
        path = out_dir / cfg.name / expand_conditions(cfg)[0].name / f"seed_{cfg.seeds[0]}"
        return path, f"{type(e).__name__}: {e}"


def build_context(sc: Scenario, workdir: Path, only: set[str] | None = None) -> RunContext:
    """Validate the scenario's config and run it (plus any re-runs) under `workdir`.

    Re-runs happen only for `expect == "runs"` scenarios with their flag set, and only when
    the invariant that needs them is selected.
    """
    names = selected(only)
    workdir = Path(workdir)
    ctx = RunContext(scenario=sc, only=None if only is None else frozenset(only))
    try:
        ctx.cfg = ExperimentConfig.model_validate(copy.deepcopy(sc.config))
        validate_run_config(ctx.cfg)
    except ConfigError as e:
        ctx.config_error = str(e)
    except Exception as e:  # noqa: BLE001 - config_gate reports a gate that crashes
        ctx.cfg, ctx.error = None, f"{type(e).__name__}: {e}"
    if ctx.cfg is None or ctx.config_error is not None:
        return ctx
    try:
        ctx.run_dir, ctx.error = _run(ctx.cfg, workdir / "run")
    except ConfigError as e:
        ctx.config_error = str(e)
    except Exception as e:  # noqa: BLE001 - robustness reports an exception that escaped
        ctx.error = f"{type(e).__name__}: {e}"
    if ctx.run_dir is None or sc.expect != "runs":
        return ctx
    if sc.check_determinism and "determinism" in names:
        ctx.rerun_dir, ctx.rerun_error = _rerun(ctx.cfg, workdir / "rerun")
    if sc.check_concurrency and "concurrency" in names:
        data = copy.deepcopy(sc.config)
        data.setdefault("runtime", {})["concurrency"] = CONCURRENCY
        try:
            concurrent_cfg = ExperimentConfig.model_validate(data)
        except Exception as e:  # noqa: BLE001 - the concurrency checker reports it
            ctx.concurrent_dir = workdir / "concurrent"  # never created: the streams show as missing
            ctx.concurrent_error = f"{type(e).__name__}: {e}"
        else:
            ctx.concurrent_dir, ctx.concurrent_error = _rerun(concurrent_cfg, workdir / "concurrent")
    return ctx


def modes_seen(run_dir: Path | None) -> dict[str, int]:
    """Chaos modes used by the run's simulation calls, from `llm_calls.jsonl`.

    Answered calls report "chaos:<mode>" as their model. Every injected provider error counts
    as `provider_error`: one a retry absorbed (listed in the answered call's `retried_errors`)
    and one that reached the log as the call's `error` (permanent, or transient after retries).
    Persona-generation calls (`llm_calls_personas.jsonl`) are not counted.
    """
    return _modes_and_problems(run_dir)[0]


def _modes_and_problems(run_dir: Path | None) -> tuple[dict[str, int], list[str]]:
    """`modes_seen` from the readable lines, plus a description of each unreadable one."""
    counts: dict[str, int] = {}
    problems: list[str] = []
    path = None if run_dir is None else run_dir / "llm_calls.jsonl"
    if path is None or not path.exists():
        return counts, problems
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    for no, line in enumerate(lines, 1):
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError as e:
            problems.append(f"llm_calls.jsonl line {no}: not valid JSON ({e}): {snippet(line)!r}")
            continue
        if not isinstance(rec, dict):
            problems.append(f"llm_calls.jsonl line {no}: not a JSON object: {snippet(line)!r}")
            continue
        model, error, retried = rec.get("model"), rec.get("error"), rec.get("retried_errors")
        mode = None
        if isinstance(model, str) and model.startswith("chaos:"):
            mode = model.removeprefix("chaos:")
        elif isinstance(error, str) and error.split(":", 1)[0] in CHAOS_ERROR_TYPES:
            mode = "provider_error"
        if mode is not None:
            counts[mode] = counts.get(mode, 0) + 1
        absorbed = sum(1 for e in (retried if isinstance(retried, list) else [])
                       if isinstance(e, str) and e.split(":", 1)[0] in CHAOS_ERROR_TYPES)  # fmt: skip
        if absorbed:
            counts["provider_error"] = counts.get("provider_error", 0) + absorbed
    rank = {m: i for i, m in enumerate(MODES)}
    return dict(sorted(counts.items(), key=lambda kv: (rank.get(kv[0], len(MODES)), kv[0]))), problems


def check(ctx: RunContext, names: list[str]) -> list[Violation]:
    """Apply the named checkers; a checker that raises is itself a violation."""
    out: list[Violation] = []
    for name in names:
        try:
            out += INVARIANTS[name](ctx)
        except Exception as e:  # noqa: BLE001 - a checker bug must never pass silently
            out.append(Violation(name, f"checker crashed: {type(e).__name__}: {e}"))
    return out


def run_scenario(sc: Scenario, workdir: Path, only: set[str] | None = None) -> ScenarioResult:
    """Run `sc` under `workdir` and apply every invariant, or those in `only`.

    `invariants_run` lists the applied invariants that had something to check (a checker
    marks itself unexercised otherwise, e.g. no canary to follow).
    """
    t0 = time.perf_counter()
    names = selected(only)
    ctx = build_context(sc, workdir, only)
    violations = check(ctx, names)
    modes, problems = _modes_and_problems(ctx.run_dir)
    if "log_schema" not in names:  # log_schema reports these lines itself
        violations += [Violation("log_schema", f"modes_seen: {p}") for p in problems]
    run = [name for name in names if name not in ctx.unexercised]
    return ScenarioResult(scenario_id=sc.id, violations=violations, modes_seen=modes,
                          invariants_run=run, seconds=time.perf_counter() - t0,
                          checks=dict(sorted(ctx.checks.items())))  # fmt: skip
