"""Batches of chaos scenarios: run, shrink and save failures, replay and promote them.

`run_batch` runs `generate(seed + i, tier)` for i = 0, 1, ... through `run_scenario`, in this
process (`workers == 1`) or in a pool of worker processes, until `n` scenarios have run or the
time budget is spent (checked before each scenario after the first starts; a running one
finishes). In a worker, a scenario that runs past the per-scenario time limit (its run, shrink
and failure file together) is stopped and is a harness error of its seed; a worker process that
dies (killed, crashed or exited) is a harness error only of a seed whose worker dies again when
it runs alone. The batch goes on in a fresh pool (see `_run_pool`). It first empties `out/failures`, so that
directory holds only this batch's files. A failing scenario is shrunk against its first
violation and written to `out/failures/<invariant>-<sha8>.json` (`write_failure`). Then the
tier's statistical checks run once. The batch is ok only with no violation, no harness error,
every stat check passed, and every chaos mode and every invariant id exercised at least once
(the spec's anti-goal: no vacuous pass).

Shrinking must keep the regression's meaning: it fails before the fix and passes after it.

- A shrink candidate counts as still failing only when it shows the *same failure*: a
  violation with the same `failure_signature` (invariant id plus the detail with quoted
  text and numbers masked). Otherwise a shrink could hop to a different bug under the same
  invariant id, e.g. a gate that wrongly rejects a valid config shrinking into a crash in
  a shock handler, and the saved file would fail even after the first bug is fixed.
- Scenarios with `expect == "config_error"` are never shrunk. Their defect is a single
  planted mutation (`scenario._mutate`) that the shrinker cannot tell apart from the rest of
  the config; dropping it (a shock, an instrument) leaves a valid config that "fails"
  `config_gate` with the same fixed text whatever the gate does, so the file could never
  pass. They need no shrinking either: a correct gate rejects them before any model call.

A harness error (an exception escaping a scenario's run, its shrink, its failure file or
its worker, a worker process that died again alone, a scenario past the time limit, or a
worker pool that could not start) is recorded in
`BatchReport.harness_errors`, never raised: a long deep batch keeps its other results and its
report.

Failure and regression files hold `{"harness_version", "scenario", "violation"}` as ASCII
JSON, so hostile text in a violation is escaped. The name and `violation` record how the failure
was found; a replay applies every invariant, so after later changes the same scenario may fail
under another invariant and the file still guards its fix. `replay` loads them strictly: a file from
another harness version raises `ScenarioVersionError`, any other bad file
`RegressionFileError`, both naming the file; nothing is skipped.

`promote` moves fixed failures into the regression corpus. Its rules:

- Fix first: every failure file is replayed; if any still has a violation, nothing is
  promoted and `PromoteError` says "fix first".
- Dedupe: a file is skipped when the corpus already holds a file of the same name, or any
  file of the same scenario (the same sha8 under another invariant), since a replay checks
  every invariant of its scenario anyway. Files in one batch with the same sha8 go in once.
- Size: the corpus is replayed on every fast run, so its replay must fit
  `CORPUS_BUDGET_SECONDS` (a sixth of the fast tier's 60 s). `promote` times the replay of
  the existing corpus and of each new file on this machine; if the total would exceed the
  budget, nothing is promoted and `PromoteError` asks to merge or drop redundant cases.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import multiprocessing
import os
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path

from llm_island.chaos import (
    BUDGET_CAP_WHY,
    HARNESS_VERSION,
    MAX_BUDGET_MINUTES,
    MAX_SCENARIO_TIMEOUT_S,
    MODES,
    TIMEOUT_CAP_WHY,
)
from llm_island.chaos.execute import ScenarioResult, run_scenario
from llm_island.chaos.invariants import INVARIANT_IDS, Violation
from llm_island.chaos.scenario import Scenario, ScenarioVersionError, generate
from llm_island.chaos.shrink import shrink
from llm_island.chaos.stats import StatCheck, run_stat_checks
from llm_island.chaos.worker import hang_file, read_hang, run_watched


def _corpus_dir() -> Path:
    """`tests/chaos/regressions` of the source checkout this package runs from, whatever
    the working directory; relative to the working directory for an installed package."""
    root = Path(__file__).resolve().parents[3]  # src/llm_island/chaos/runner.py -> checkout
    if (root / "pyproject.toml").is_file() and (root / "src" / "llm_island").is_dir():
        return root / "tests" / "chaos" / "regressions"
    return Path("tests/chaos/regressions")


CORPUS_DIR = _corpus_dir()
CORPUS_BUDGET_SECONDS = 10.0
"""Seconds the whole corpus replay may take, as timed by `promote` on the machine that runs it.

It is a local guard against obvious growth, a sixth of the fast tier's 60 s; a CI runner
(2 cores) may be slower than the promoting machine. The authority is the fast tier's own
time budget check in `scripts/ci fast` (Task 7), which fails CI when the corpus replay plus
the rest of the fast tier outgrow 60 s.
"""
SCENARIO_TIMEOUT_S = 300.0
"""Default wall-clock limit, in seconds, for one scenario in a worker process: its run, its shrink
(which stops itself after 120 s) and its failure file. A fast scenario takes about 0.2 s and a deep
one a few seconds, so only a hang reaches it; it bounds how far a hung scenario can carry a deep
batch past its budget. Scenarios run in this process (`workers == 1`) cannot have a limit:
`run_batch` refuses one there."""
REPORT_DETAIL = 300  # characters of an escaped violation detail in the terminal report
FILE_KEYS = ("harness_version", "scenario", "violation")
_NAME_RE = re.compile(r"(?P<invariant>[a-z_]+)-(?P<sha8>[0-9a-f]{8})")
_POLL_S = 0.05
BACKSTOP_GRACE_S = 30.0
"""Seconds past its `scenario_timeout` after which the batch kills the workers of a scenario that
gave no result: a worker its own watchdog could not stop (stopped by SIGSTOP, or stuck in the
kernel). Long enough that a live watchdog always fires first (`_run_pool`)."""
POOL_START_TRIES = 3  # pools tried before a batch stops with a harness error (`_start_pool`)
POOL_START_S = 60.0  # the most a worker may take to start
WARM_UP = os.getpid  # the task that starts each worker (`_start_pool`); a test may replace it


class RegressionFileError(ValueError):
    """A failure or regression file that cannot be loaded; the message names the file."""


class PromoteError(RuntimeError):
    """`promote` refused; nothing was copied."""


@dataclass
class BatchReport:
    results: list[ScenarioResult]
    failures: list[Path]
    modes_seen: dict[str, int]  # every chaos mode, in MODES order, with its count
    invariants_run: dict[str, int]  # every invariant id, in order: scenarios that exercised it
    stat_checks: list[StatCheck]
    seconds: float
    ok: bool
    seeds: list[int] = field(default_factory=list)  # results[i] is the scenario of seeds[i]
    checks: dict[str, int] = field(default_factory=dict)  # summed ScenarioResult.checks
    tier: str = "fast"
    harness_errors: list[str] = field(default_factory=list)  # "seed <s>: ..." per harness error

    def problems(self) -> list[str]:
        """Why the batch is not ok (empty when it is)."""
        out = []
        n = sum(len(r.violations) for r in self.results)
        if n:
            out.append(f"{n} violation(s) in {sum(bool(r.violations) for r in self.results)} scenario(s)")
        if self.harness_errors:
            out.append(f"{len(self.harness_errors)} harness error(s)")
        failed = [c for c in self.stat_checks if not c.passed]
        if failed:
            out.append(f"{len(failed)} stat check(s) failed")
        unseen = [m for m in MODES if not self.modes_seen.get(m)]
        if unseen:
            out.append(f"chaos modes never seen: {', '.join(unseen)}")
        unrun = [i for i in INVARIANT_IDS if not self.invariants_run.get(i)]
        if unrun:
            out.append(f"invariants never exercised: {', '.join(unrun)}")
        return out


# --- failure files ------------------------------------------------------------------------


def write_failure(directory: Path, sc: Scenario, violation: Violation) -> Path:
    """Write `<invariant>-<sha8>.json` for `sc` into `directory`; returns its path.

    ASCII JSON with sorted keys: control and non-ASCII characters in the violation (and the
    scenario) are written as escapes, so the file can be shown in any terminal.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{violation.invariant}-{sc.id}.json"
    data = {"harness_version": HARNESS_VERSION, "scenario": dataclasses.asdict(sc),
            "violation": {"invariant": violation.invariant, "detail": violation.detail}}  # fmt: skip
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")  # workers may write the same name
    # Deliberately lenient (allow_nan left on), unlike the run logs: a failure file records a
    # scenario exactly as it was run, and a hand-written one may hold NaN or Infinity (the
    # config gate rejects them) precisely because that is the failure it reproduces. Scenario
    # loading reads them back with json.loads, which accepts them.
    tmp.write_text(json.dumps(data, sort_keys=True, indent=1, ensure_ascii=True) + "\n", encoding="ascii")
    os.replace(tmp, path)
    return path


def load_failure(path: Path) -> tuple[Scenario, Violation]:
    """The scenario and recorded violation of a failure or regression file, checked strictly."""
    path = Path(path)

    def bad(why: str) -> RegressionFileError:
        return RegressionFileError(f"{path}: {why}; fix, migrate or delete this file")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise bad(f"not a readable JSON file ({e})") from e
    if not isinstance(data, dict) or set(data) != set(FILE_KEYS):
        keys = sorted(data) if isinstance(data, dict) else type(data).__name__
        raise bad(f"expected an object with keys {list(FILE_KEYS)}, got {keys}")
    version = data["harness_version"]
    if isinstance(version, bool) or not isinstance(version, int):
        raise bad(f"harness_version must be an integer, got {version!r}")
    if version != HARNESS_VERSION:
        raise ScenarioVersionError(
            f"{path}: written by harness_version {version} but this is harness_version "
            f"{HARNESS_VERSION}; migrate or delete this file")
    try:
        sc = Scenario.from_json(json.dumps(data["scenario"]))
    except ScenarioVersionError as e:
        raise ScenarioVersionError(f"{path}: {e}") from e
    except (TypeError, ValueError) as e:
        raise bad(f"invalid scenario ({e})") from e
    v = data["violation"]
    if (not isinstance(v, dict) or set(v) != {"invariant", "detail"} or v["invariant"] not in INVARIANT_IDS
            or not isinstance(v["detail"], str)):  # fmt: skip
        raise bad(f"violation must be {{'invariant': <one of {list(INVARIANT_IDS)}>, 'detail': <text>}}")
    m = _NAME_RE.fullmatch(path.stem)
    if m is None or m["invariant"] != v["invariant"] or m["sha8"] != sc.id:
        raise bad(f"the file name does not match its content (expected {v['invariant']}-{sc.id}.json)")
    return sc, Violation(v["invariant"], v["detail"])


def replay(paths: list[Path], workdir: Path) -> list[tuple[Path, list[Violation]]]:
    """Run each file's scenario under `workdir` and apply every invariant.

    All files are loaded before any runs, so a stale or invalid one fails at once.
    """
    return [(p, violations) for p, violations, _ in _replay_timed(paths, workdir)]


def _replay_timed(paths: list[Path], workdir: Path) -> list[tuple[Path, list[Violation], float]]:
    loaded = [(Path(p), load_failure(p)[0]) for p in paths]
    out = []
    for i, (path, sc) in enumerate(loaded):
        t0 = time.perf_counter()
        result = run_scenario(sc, Path(workdir) / f"{i:04d}-{path.stem}")
        out.append((path, result.violations, time.perf_counter() - t0))
    return out


# --- promote ------------------------------------------------------------------------------


def promote(failures_dir: Path, corpus_dir: Path = CORPUS_DIR) -> list[Path]:
    """Copy fixed failures into the regression corpus; returns the new corpus files.

    See the module docstring for the fix-first, dedupe and size rules. Raises
    `PromoteError` (nothing copied) when a failure still fails or the corpus would outgrow
    its replay budget, and `ScenarioVersionError` / `RegressionFileError` for a bad file.
    """
    failures_dir, corpus_dir = Path(failures_dir), Path(corpus_dir)
    files = sorted(failures_dir.glob("*.json"))
    existing = sorted(corpus_dir.glob("*.json")) if corpus_dir.is_dir() else []
    with tempfile.TemporaryDirectory(prefix="chaos-promote-") as tmp:
        replays = _replay_timed(files, Path(tmp) / "failures")
        unfixed = [(p, v) for p, v, _ in replays if v]
        if unfixed:
            lines = [f"  {shown_path(p)}: {escape(f'{v[0].invariant}: {v[0].detail}')}" for p, v in unfixed]
            raise PromoteError(f"{len(unfixed)} failure(s) still fail; fix first:\n" + "\n".join(lines))
        seen = {_NAME_RE.fullmatch(p.stem)["sha8"] for p in existing if _NAME_RE.fullmatch(p.stem)}
        names = {p.name for p in existing}
        new = []
        for path, _, seconds in replays:
            sha8 = _NAME_RE.fullmatch(path.stem)["sha8"]  # load_failure checked the name
            if path.name in names or sha8 in seen:
                continue
            seen.add(sha8)
            new.append((path, seconds))
        if not new:
            return []
        corpus_seconds = sum(s for _, _, s in _replay_timed(existing, Path(tmp) / "corpus"))
        total = corpus_seconds + sum(s for _, s in new)
        if total > CORPUS_BUDGET_SECONDS:
            raise PromoteError(
                f"the corpus replay would take {total:.1f} s ({corpus_seconds:.1f} s now, "
                f"{len(new)} new file(s)), over its time budget of {CORPUS_BUDGET_SECONDS:g} s "
                f"in the fast tier; merge or drop redundant cases in {shown_path(corpus_dir)} first")
    corpus_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for path, _ in new:
        shutil.copyfile(path, corpus_dir / path.name)
        out.append(corpus_dir / path.name)
    return out


# --- the batch ----------------------------------------------------------------------------


_QUOTED_RE = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"")
_NUMBER_RE = re.compile(r"\d+")


def failure_signature(v: Violation) -> tuple[str, str]:
    """What makes two violations the same failure: the invariant id and the detail with
    quoted text (names, ids, log snippets) and numbers (counts, days, line numbers) masked."""
    return v.invariant, _NUMBER_RE.sub("#", _QUOTED_RE.sub("?", v.detail))


def _shrink_failure(sc: Scenario, violation: Violation, work: Path) -> tuple[Scenario, Violation]:
    """`sc` shrunk while it shows the same failure as `violation`, and that violation as its
    shrunk form shows it. `expect == "config_error"` scenarios are returned as they are (see
    the module docstring)."""
    if sc.expect == "config_error":
        return sc, violation
    target = failure_signature(violation)
    found: dict[str, Violation] = {}
    counter = itertools.count()

    def still_fails(candidate: Scenario) -> bool:
        d = work / f"shrink-{next(counter)}"
        try:
            result = run_scenario(candidate, d, only={violation.invariant})
        finally:
            shutil.rmtree(d, ignore_errors=True)
        hit = next((v for v in result.violations if failure_signature(v) == target), None)
        if hit is not None:
            found[candidate.id] = hit
        return hit is not None

    small = shrink(sc, still_fails)
    return small, found.get(small.id, violation)


def _error(seed: int, what: str, e: BaseException) -> str:
    return f"seed {seed}: {what}: {type(e).__name__}: {e}"


def run_one(seed: int, tier: str, out: Path) -> tuple[ScenarioResult, list[Path], list[str]]:
    """Run scenario `generate(seed, tier)`; on a violation shrink it and write its failure file.

    Returns the result, the failure files written and the harness errors met (exceptions are
    recorded, not raised). If shrinking fails the unshrunk scenario is saved instead.
    """
    out = Path(out)
    work = out / "work" / f"{tier}-{seed}"
    errors: list[str] = []
    try:
        sc = generate(seed, tier)
        result = run_scenario(sc, work / "run")
    except Exception as e:  # noqa: BLE001 - a harness crash must fail the batch, not kill it
        shutil.rmtree(work, ignore_errors=True)
        return ScenarioResult(scenario_id=f"seed-{seed}"), [], [_error(seed, "the harness could not run it", e)]
    shutil.rmtree(work / "run", ignore_errors=True)
    failures = []
    if result.violations:
        first = result.violations[0]
        try:
            small, violation = _shrink_failure(sc, first, work)
        except Exception as e:  # noqa: BLE001 - keep the unshrunk failure rather than lose it
            errors.append(_error(seed, "shrinking failed, the unshrunk scenario is saved", e))
            small, violation = sc, first
        try:
            failures.append(write_failure(out / "failures", small, violation))
        except Exception as e:  # noqa: BLE001 - reported in the batch, never raised
            errors.append(_error(seed, "the failure file could not be written", e))
    shutil.rmtree(work, ignore_errors=True)
    return result, failures, errors


Outcome = tuple[ScenarioResult, list[Path], list[str]]  # what `run_one` returns


def _collect(seed: int, future) -> Outcome:
    """A finished task's outcome. An exception raised in the worker (or in sending its result
    back) becomes a harness error; a worker process that died is `_run_pool`'s to handle (the
    future then holds BrokenProcessPool)."""
    try:
        return future.result()
    except Exception as e:  # noqa: BLE001 - reported in the batch, never raised
        return ScenarioResult(scenario_id=f"seed-{seed}"), [], [_error(seed, "the worker failed", e)]


def _seeds(seed: int, ks: list[int]) -> str:
    """"seed 5" or "seeds 5, 6": seeds `seed + k` for `ks`, for a note on stderr."""
    return ("seed " if len(ks) == 1 else "seeds ") + ", ".join(str(seed + k) for k in ks)


def _lost(seed: int, why: str) -> Outcome:
    return ScenarioResult(scenario_id=f"seed-{seed}"), [], [f"seed {seed}: {why}"]


class PoolStartError(RuntimeError):
    """The worker pool could not be started; the batch reports it and stops (`_run_pool`)."""


def _start_pool(workers: int, context) -> tuple[ProcessPoolExecutor, set[int]]:
    """A pool whose `workers` processes are all running and watched, and their pids.

    With a spawn context, concurrent.futures starts a worker at each submit, and it wakes its
    manager thread before it adds the new process to the ones whose deaths the manager waits
    on; a worker started that way can die unnoticed until some other task completes (seen on
    Python 3.13: a hung scenario's stopped worker went unnoticed for as long as its neighbour
    ran). Starting every worker with a `WARM_UP` task, and waiting for those, means the manager
    watches them all before any scenario runs; a pool is never refilled, so no worker starts
    later. That holds only if the warm-up started all `workers` processes (a worker that
    finished its task before the next submit would leave one to start later, unwatched), so
    the pool's processes are counted, and a pool short of them is replaced. Tries
    `POOL_START_TRIES` pools, then raises `PoolStartError`.
    """
    why = ""
    for _ in range(POOL_START_TRIES):
        before = {p.pid for p in multiprocessing.active_children()}
        pool = None
        try:  # the pool is made inside the guarded region, so an interrupt anywhere here stops it
            pool = ProcessPoolExecutor(workers, mp_context=context)
            for f in [pool.submit(WARM_UP) for _ in range(workers)]:
                f.result(timeout=POOL_START_S)
        except Exception as e:  # noqa: BLE001 - retried, then reported in the batch
            why = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
        except BaseException:  # Ctrl-C while the workers start: stop them, then raise
            if pool is not None:  # the constructor starts no process; the first submit does
                _kill_workers(pool, _new_children(before))
            raise
        else:
            pids = _new_children(before)
            if len(pids) == workers:
                return pool, pids
            why = f"{len(pids)} of {workers} worker processes started, in each of {POOL_START_TRIES} tries"
        if pool is not None:
            _kill_workers(pool, _new_children(before))
    raise PoolStartError(f"the worker pool could not be started: {why}")


def _new_children(before: set[int]) -> set[int]:
    """The pids of this process's live child processes that are not in `before`: a pool's
    workers, when taken around its start (nothing else here starts processes)."""
    return {p.pid for p in multiprocessing.active_children()} - before


def _kill_workers(pool: ProcessPoolExecutor, pids: set[int]) -> None:
    """Stop `pool` at once: kill all its worker processes, busy, stopped or idle (one left alive
    could wait forever on the pool's task queue), and wait for the pool's threads, which then
    finish promptly; every scenario in flight fails with BrokenProcessPool."""
    for p in multiprocessing.active_children():  # live children only, so never a reused pid
        if p.pid in pids:
            p.kill()
    pool.shutdown(wait=True)


@dataclass
class _Death:
    """Seeds lost together when a worker process died, each run again alone to find the cause."""

    seeds: list[int]
    cause: str  # "died" or "stopped responding"
    left: set[int]
    blamed: bool = False


def _run_pool(seed: int, tier: str, out: Path, workers: int, more,
              timeout: float) -> tuple[dict[int, Outcome], list[str]]:  # fmt: skip
    """Run scenarios `seed + k` (k = 0, 1, ... while `more(k)`) in spawned worker processes, at
    most `workers` at once, each through `run_one` under `worker.run_watched`. Returns k ->
    outcome for every k started, and the batch's own harness errors (the pool could not start).

    A worker process that dies breaks the whole pool (concurrent.futures): every scenario in
    flight is lost, and a new pool takes over. The seed to blame is settled the same way
    whatever the scheduling, so the same seeds give the same report:

    - A lost seed whose `worker.hang_file` holds stacks ran past `timeout` and its watchdog
      stopped its worker: a harness error naming the limit. The seeds lost with it run again.
    - Otherwise a worker died (killed, crashed or exited), and every seed lost with it runs
      again on its own. A seed whose worker dies again alone is a harness error; the others
      get their real results. If none dies again, the death came from outside the batch (a
      signal, an out-of-memory kill): no seed is blamed, and a note goes to stderr.
    - Backstop: a scenario with no result `timeout + BACKSTOP_GRACE_S` seconds after it was
      submitted (its worker stopped, or stuck where its watchdog cannot run) has its pool's
      workers killed, and is settled as a death, so a seed is blamed only if it stalls again
      alone. A pool has at most `workers` scenarios submitted, so each starts when submitted.

    Seeds run again whatever the budget: they started before it ran out. If a pool cannot be
    started (`_start_pool`), the batch stops: the seeds waiting to run again are harness
    errors, and so is the stop. An exception here, KeyboardInterrupt included, kills the
    workers at once and is raised; the scenarios in flight are lost, not waited for.
    """
    done: dict[int, Outcome] = {}
    errors: list[str] = []
    retry: list[int] = []  # lost when another seed's worker was stopped: run again
    alone: list[int] = []  # lost when a worker died: each runs again on its own
    deaths: dict[int, _Death] = {}  # k -> the death it was lost in, until it runs alone
    next_k = 0
    context = multiprocessing.get_context("spawn")

    def settled_alone(k: int, blamed: bool) -> None:
        death = deaths.pop(k, None)
        if death is None:
            return
        death.left.discard(k)
        death.blamed |= blamed
        if not death.left and not death.blamed:
            shown = _seeds(seed, death.seeds)
            again = "run again alone, it" if len(death.seeds) == 1 else "run again one at a time, each"
            print(f"chaos: a worker process {death.cause} while {shown} ran; {again} finished, so no seed "
                  "is blamed (the worker was probably stopped from outside the batch, by a signal or "
                  "an out-of-memory kill)", file=sys.stderr, flush=True)  # fmt: skip

    while retry or alone or more(next_k):
        try:
            pool, pids = _start_pool(workers, context)
        except PoolStartError as e:
            for k in sorted(retry + alone):
                done[k] = _lost(seed + k, f"lost when a worker process died, and not run again: {e}")
            errors.append(f"the batch stopped: {e}")
            break
        running: dict[Future, int] = {}
        due: dict[Future, float] = {}  # when the backstop gives up on a scenario
        solo = False  # the seed in flight is one of `alone`: start nothing beside it
        try:
            while True:
                while not solo and len(running) < workers:
                    if alone:
                        if running:
                            break
                        k, solo = alone.pop(0), True
                    elif retry:
                        k = retry.pop(0)
                    elif more(next_k):
                        k, next_k = next_k, next_k + 1
                    else:
                        break
                    hang_file(out, tier, seed + k).unlink(missing_ok=True)
                    # run_one is looked up here, so a test's stand-in reaches the worker by name
                    f = pool.submit(run_watched, run_one, seed + k, tier, str(out), timeout)
                    running[f], due[f] = k, time.monotonic() + timeout + BACKSTOP_GRACE_S
                if not running:
                    break
                finished, _ = wait(running, timeout=_POLL_S, return_when=FIRST_COMPLETED)
                now = time.monotonic()
                overdue = {running[f] for f in running if f not in finished and now > due[f]}
                if overdue:
                    print(f"chaos: no result for {_seeds(seed, sorted(overdue))} within the limit of "
                          f"{timeout:g} s plus {BACKSTOP_GRACE_S:g} s; killing the worker processes",
                          file=sys.stderr, flush=True)  # fmt: skip
                    _kill_workers(pool, pids)
                if overdue or any(isinstance(f.exception(), BrokenProcessPool) for f in finished):
                    _settle_broken(pool, running, done, retry, alone, deaths, seed, tier, out, timeout,
                                   solo=solo, overdue=bool(overdue), settled_alone=settled_alone)  # fmt: skip
                    break  # a new pool for the rest
                for f in finished:
                    k = running.pop(f)
                    done[k] = _collect(seed + k, f)
                    settled_alone(k, blamed=False)
                    solo = False
        except BaseException:  # an interrupt or a bug: do not wait for the scenarios in flight
            for f in running:
                f.cancel()  # those not started yet
            _kill_workers(pool, pids)
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    return done, errors


def _settle_broken(pool: ProcessPoolExecutor, running: dict[Future, int], done: dict[int, Outcome],
                   retry: list[int], alone: list[int], deaths: dict[int, _Death], seed: int, tier: str,
                   out: Path, timeout: float, *, solo: bool, overdue: bool, settled_alone) -> None:  # fmt: skip
    """Record what a broken pool's scenarios came to, and queue the ones to run again (see
    `_run_pool`). `solo`: the one seed in flight was running alone; `overdue`: the batch killed
    the workers because a scenario was past its backstop."""
    pool.shutdown(wait=True)  # every future in flight is settled once the pool has stopped
    lost = []
    for f, k in sorted(running.items(), key=lambda item: item[1]):
        if isinstance(f.exception(), BrokenProcessPool):
            lost.append(k)
        else:
            done[k] = _collect(seed + k, f)
            settled_alone(k, blamed=False)
    running.clear()
    stacks = {k: read_hang(out, tier, seed + k) for k in lost}
    timed_out = [k for k in lost if stacks[k]]
    died = [k for k in lost if not stacks[k]]
    for k in timed_out:
        print(f"chaos: seed {seed + k} ran past its limit of {timeout:g} s; the stacks when it was "
              f"stopped:\n{stacks[k]}", file=sys.stderr, flush=True)  # fmt: skip
        done[k] = _lost(seed + k, f"did not finish within the per-scenario limit of {timeout:g} s; "
                                  "its worker process was stopped")  # fmt: skip
        settled_alone(k, blamed=True)
    if timed_out:
        retry[:0] = died
    elif solo and died:
        (k,) = died
        if overdue:
            why = (f"did not finish within the per-scenario limit of {timeout:g} s, and its worker process "
                   "stopped responding, also when it ran alone; the batch killed it")  # fmt: skip
        else:
            why = ("its worker process died while running it, and again when it ran alone "
                   "(killed, crashed or exited)")
        done[k] = _lost(seed + k, why)
        settled_alone(k, blamed=True)
    elif died:
        death = _Death(seeds=died, cause="stopped responding" if overdue else "died", left=set(died))
        deaths.update(dict.fromkeys(died, death))
        alone[:0] = died


def run_batch(tier: str, *, n: int | None, budget_minutes: float | None, seed: int, workers: int,
              out: Path, scenario_timeout: float | None = None) -> BatchReport:  # fmt: skip
    """Run scenarios `seed`, `seed + 1`, ... of `tier` until `n` ran or the budget is spent.

    `workers == 1` runs in this process (so a test's monkeypatch reaches it, Ruling R4), where
    a scenario cannot be stopped safely: a `scenario_timeout` with it is a ValueError, not a
    limit silently ignored. More use spawned worker processes with at most `workers` scenarios
    in flight, each stopped after `scenario_timeout` seconds (default `SCENARIO_TIMEOUT_S`); a
    stopped scenario or a worker that dies again when its seed runs alone is a harness error
    of its seed, and a pool that cannot start is a harness error of the batch (`_run_pool`).
    Results are in seed order whatever the order of completion, and a seed's outcome does not
    depend on which seeds shared the pool with it.
    """
    if tier not in ("fast", "deep"):
        raise ValueError(f"tier must be 'fast' or 'deep', got {tier!r}")
    if n is None and budget_minutes is None:
        raise ValueError("run_batch needs n or budget_minutes")
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if budget_minutes is not None and not 0 < budget_minutes <= MAX_BUDGET_MINUTES:  # NaN fails too
        raise ValueError(f"budget_minutes must be > 0 and at most {MAX_BUDGET_MINUTES:g} (one week): "
                         f"{BUDGET_CAP_WHY}; got {budget_minutes!r}")  # fmt: skip
    if scenario_timeout is not None and not 0 < scenario_timeout <= MAX_SCENARIO_TIMEOUT_S:
        raise ValueError(f"scenario_timeout must be > 0 and at most {MAX_SCENARIO_TIMEOUT_S:g} s (one day): "
                         f"{TIMEOUT_CAP_WHY}; got {scenario_timeout!r}")  # fmt: skip
    if scenario_timeout is not None and workers == 1:
        raise ValueError("scenario_timeout needs workers >= 2: with one worker scenarios run in this "
                         "process, where a scenario cannot be stopped safely")  # fmt: skip
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out / "failures", ignore_errors=True)  # only this batch's failures remain
    t0 = time.monotonic()
    deadline = None if budget_minutes is None else t0 + budget_minutes * 60

    def more(i: int) -> bool:  # the first scenario always starts
        return (n is None or i < n) and (i == 0 or deadline is None or time.monotonic() < deadline)

    done: dict[int, Outcome] = {}
    pool_errors: list[str] = []
    if workers == 1:
        i = 0
        while more(i):
            done[i] = run_one(seed + i, tier, out)
            i += 1
    else:
        limit = SCENARIO_TIMEOUT_S if scenario_timeout is None else scenario_timeout
        done, pool_errors = _run_pool(seed, tier, out, workers, more, limit)
    shutil.rmtree(out / "work", ignore_errors=True)
    order = sorted(done)
    results = [done[k][0] for k in order]
    failures = sorted({p for k in order for p in done[k][1]})
    stat_checks = run_stat_checks(tier)
    report = BatchReport(
        results=results, failures=failures,
        modes_seen={m: sum(r.modes_seen.get(m, 0) for r in results) for m in MODES},
        invariants_run={i: sum(i in r.invariants_run for r in results) for i in INVARIANT_IDS},
        stat_checks=stat_checks, seconds=time.monotonic() - t0, ok=False,
        seeds=[seed + k for k in order],
        checks={key: sum(r.checks.get(key, 0) for r in results)
                for key in sorted({key for r in results for key in r.checks})},
        tier=tier, harness_errors=[e for k in order for e in done[k][2]] + pool_errors,
    )  # fmt: skip
    report.ok = not report.problems()
    return report


# --- the terminal report ------------------------------------------------------------------


def escape(text: str, limit: int = REPORT_DETAIL) -> str:
    """`ascii(text)` (control and non-ASCII characters shown as escapes), cut to `limit`."""
    shown = ascii(text)
    return shown if len(shown) <= limit else f"{shown[:limit]} ... ({len(shown)} chars)"


def shown_path(p: Path) -> str:
    """A path as typed when it is printable ASCII, else escaped."""
    s = str(p)
    return s if s.isascii() and s.isprintable() else ascii(s)


def _counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in counts.items()) or "none"


def format_report(report: BatchReport) -> str:
    """A plain-ASCII summary: coverage counts, stat checks, violations and failure files."""
    seeds = (f"seeds {report.seeds[0]}..{report.seeds[-1]}" if report.seeds else "no seeds")
    lines = [f"chaos {report.tier}: {len(report.results)} scenario(s), {seeds}, {report.seconds:.1f} s",
             f"modes:       {_counts(report.modes_seen)}",
             f"invariants:  {_counts(report.invariants_run)}",
             f"checks:      {_counts(report.checks)}"]  # fmt: skip
    passed = sum(c.passed for c in report.stat_checks)
    lines.append(f"stat checks: {passed}/{len(report.stat_checks)} passed")
    for c in report.stat_checks:
        if not c.passed:
            lines.append(f"  FAILED {c.metric} {c.kind}: {escape(c.detail)}")
    bad = [(s, r) for s, r in zip(report.seeds, report.results, strict=False) if r.violations]
    lines.append(f"violations:  {sum(len(r.violations) for _, r in bad) or 'none'}")
    for s, r in bad:
        for v in r.violations:
            lines.append(f"  seed {s} scenario {r.scenario_id}: {v.invariant}: {escape(v.detail)}")
    if report.harness_errors:
        lines.append(f"harness errors: {len(report.harness_errors)}")
        lines += [f"  harness error: {escape(e)}" for e in report.harness_errors]
    lines.append(f"failures:    {len(report.failures) or 'none'}")
    lines += [f"  {shown_path(p)}" for p in report.failures]
    if report.failures:
        lines.append(f"after fixing, run: llm-island chaos promote {shown_path(report.failures[0].parent)}")
    problems = report.problems()
    lines.append("OK" if not problems else "NOT OK: " + "; ".join(problems))
    return "\n".join(lines)
