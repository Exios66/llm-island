"""Batches of chaos scenarios: run, shrink and save failures, replay and promote them.

`run_batch` runs `generate(seed + i, tier)` for i = 0, 1, ... through `run_scenario`, in this
process (`workers == 1`) or in a `multiprocessing` pool, until `n` scenarios have run or the
time budget is spent (checked before each scenario after the first starts; a running one
finishes). It first empties `out/failures`, so that directory holds only this batch's files.
A failing scenario is shrunk against its first violation and written to
`out/failures/<invariant>-<sha8>.json` (`write_failure`). Then the tier's statistical checks
run once. The batch is ok only with no violation, no harness error, every stat check passed,
and every chaos mode and every invariant id exercised at least once (the spec's anti-goal:
no vacuous pass).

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
its worker) is recorded in `BatchReport.harness_errors`, never raised: a long deep batch
keeps its other results and its report.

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
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from llm_island.chaos import HARNESS_VERSION, MODES
from llm_island.chaos.execute import ScenarioResult, run_scenario
from llm_island.chaos.invariants import INVARIANT_IDS, Violation
from llm_island.chaos.scenario import Scenario, ScenarioVersionError, generate
from llm_island.chaos.shrink import shrink
from llm_island.chaos.stats import StatCheck, run_stat_checks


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
REPORT_DETAIL = 300  # characters of an escaped violation detail in the terminal report
FILE_KEYS = ("harness_version", "scenario", "violation")
_NAME_RE = re.compile(r"(?P<invariant>[a-z_]+)-(?P<sha8>[0-9a-f]{8})")
_POLL_S = 0.05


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


def _task(args: tuple[int, str, str]) -> tuple[ScenarioResult, list[Path], list[str]]:
    seed, tier, out = args
    return run_one(seed, tier, Path(out))


def _collect(seed: int, pending) -> tuple[ScenarioResult, list[Path], list[str]]:
    """A finished pool task's outcome; a worker that raised (or died) becomes a harness error."""
    try:
        return pending.get()
    except Exception as e:  # noqa: BLE001 - reported in the batch, never raised
        return ScenarioResult(scenario_id=f"seed-{seed}"), [], [_error(seed, "the worker failed", e)]


def run_batch(tier: str, *, n: int | None, budget_minutes: float | None, seed: int, workers: int,
              out: Path) -> BatchReport:  # fmt: skip
    """Run scenarios `seed`, `seed + 1`, ... of `tier` until `n` ran or the budget is spent.

    `workers == 1` runs in this process (so a test's monkeypatch reaches it, Ruling R4);
    more use a spawn-context `multiprocessing` pool with at most `workers` scenarios in
    flight. Results are in seed order whatever the order of completion.
    """
    if tier not in ("fast", "deep"):
        raise ValueError(f"tier must be 'fast' or 'deep', got {tier!r}")
    if n is None and budget_minutes is None:
        raise ValueError("run_batch needs n or budget_minutes")
    if workers < 1:
        raise ValueError("workers must be >= 1")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out / "failures", ignore_errors=True)  # only this batch's failures remain
    t0 = time.monotonic()
    deadline = None if budget_minutes is None else t0 + budget_minutes * 60

    def more(i: int) -> bool:  # the first scenario always starts
        return (n is None or i < n) and (i == 0 or deadline is None or time.monotonic() < deadline)

    done: dict[int, tuple[ScenarioResult, list[Path], list[str]]] = {}
    if workers == 1:
        i = 0
        while more(i):
            done[i] = run_one(seed + i, tier, out)
            i += 1
    else:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            pending, i = {}, 0
            while True:
                while len(pending) < workers and more(i):
                    pending[i] = pool.apply_async(_task, ((seed + i, tier, str(out)),))
                    i += 1
                if not pending:
                    break
                ready = [k for k, r in pending.items() if r.ready()]
                if not ready:
                    pending[min(pending)].wait(_POLL_S)
                    continue
                for k in ready:
                    done[k] = _collect(seed + k, pending.pop(k))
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
        tier=tier, harness_errors=[e for k in order for e in done[k][2]],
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
