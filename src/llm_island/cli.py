"""Command-line interface: ``llm-island run | personas | analyze | audit | validate | chaos``."""

from __future__ import annotations

import contextlib
import json
import math
import signal
import sys
import threading
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import click

from llm_island.chaos import (
    BUDGET_CAP_WHY,
    MAX_BUDGET_MINUTES,
    MAX_SCENARIO_TIMEOUT_S,
    TIMEOUT_CAP_WHY,
)
from llm_island.config import (
    Condition,
    ConfigError,
    ExperimentConfig,
    config_warnings,
    expand_conditions,
    load_config,
    models_config,
    read_yaml_file,
    seeds_problem,
    select_conditions,
    shortened_lines,
)

EXIT_USAGE = 2
EXIT_RUN_FAILED = 1
EXIT_SIGINT = 130  # 128 + the signal's number, as a shell reports a process the signal killed
EXIT_SIGTERM = 143


def _fail(message: str) -> None:
    click.echo(f"error: {message}", err=True)
    sys.exit(EXIT_USAGE)


def _bounded(most: float, why: str):
    """A click callback: the value must be finite and at most `most` (FloatRange lets NaN
    through), else a usage error that says `why` there is a cap."""

    def check(ctx: click.Context, param: click.Parameter, value: float | None) -> float | None:
        if value is not None and not (math.isfinite(value) and value <= most):
            raise click.BadParameter(f"{value} is not a finite number of at most {most:g}: {why}.")
        return value

    return check


def _unique_seeds(ctx: click.Context, param: click.Parameter, value: tuple[int, ...]) -> tuple[int, ...]:
    """A click callback: repeated `--seed`s are refused (not merged), like repeated `seeds` in a
    config, since both runs would write one directory; so is a seed a run cannot use."""
    problem = seeds_problem(list(value))
    if problem:
        raise click.BadParameter(problem)
    return value


def _warn(cfg: ExperimentConfig, conds: list[Condition]) -> None:
    """`config_warnings` of `cfg`'s conditions `conds`, on stderr: they never stop a run."""
    for message in config_warnings(cfg, conds):
        click.echo(f"warning: {message}", err=True)


def _load(path: str) -> ExperimentConfig:
    try:
        return load_config(path)
    except ConfigError as e:
        _fail(str(e))
        raise  # unreachable


@contextlib.contextmanager
def _sigterm_interrupts():
    """While the block runs, SIGTERM raises `Terminated` (a KeyboardInterrupt), so the run going
    on logs its `run_end` with reason interrupted as on Ctrl-C. Further SIGTERMs are ignored
    while that unwinds. The handler found is restored afterwards (the default one if it was not
    set from Python). Outside the main thread, where no handler can be set, nothing changes."""
    from llm_island.sim.runner import Terminated

    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise Terminated

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL if previous is None else previous)


def _interrupted(exc: KeyboardInterrupt, instrument_model: str | None = None) -> None:
    """Report an interrupted `run` on stderr and exit 130 (SIGINT) or 143 (SIGTERM). A run that had
    started logging then gets its reply tally (`_reply_tally`, with `instrument_model` the run's),
    after the message: a further Ctrl-C while the log is read skips the tally, not the exit code.
    When its logs are too large to read quickly, a note says so instead, followed by what its
    run_end says of the replies cut off at max_tokens or refused, if any."""
    from llm_island.sim.runner import Terminated, interrupt_error

    run_dir = getattr(exc, "run_dir", None)
    started = getattr(exc, "run_started", False)
    if run_dir is None:  # before any run (or between runs)
        where = ""
    elif started:  # its logs were reset; it logged run_end interrupted
        where = f" during run {run_dir}; no further run was started"
    else:  # its directory still holds whatever an earlier run left there
        where = f" before run {run_dir} started logging; no further run was started"
    code = EXIT_SIGTERM if isinstance(exc, Terminated) else EXIT_SIGINT
    # A further Ctrl-C from here on cuts the report short, never the exit code.
    with contextlib.suppress(KeyboardInterrupt):
        click.echo(f"{interrupt_error(exc)}{where}", err=True)
    if run_dir is not None and started:
        with contextlib.suppress(KeyboardInterrupt):
            size = 0
            for name in ("events.jsonl", "measures.jsonl"):
                with contextlib.suppress(OSError):
                    size += (Path(run_dir) / name).stat().st_size
            if size > _TALLY_ON_INTERRUPT_MAX_BYTES:  # reading them could hold up the exit for seconds
                click.echo(f"note: {run_dir}: its logs are too large to count its unusable model replies while it "
                           "stops; `llm-island analyze` counts them (parse_failures)", err=True)  # fmt: skip
                cut = _tally(Path(run_dir), None, parse_failures=False)  # run_end's cut_off: the file's end only
                if cut is not None:
                    click.echo(cut, err=True)
            else:
                _echo_tally(Path(run_dir), instrument_model)
    sys.exit(code)


# The most bytes of events.jsonl and measures.jsonl `_interrupted` reads for its tally. The tally
# reads about 67 MiB/s (32 MiB took 0.5-0.75 s; 406 MiB dense with parse_failures, 6 s), so a stop
# is held up for under a second; larger logs get a note instead.
_TALLY_ON_INTERRUPT_MAX_BYTES = 32 * 2**20


def _end_problem(end: dict | None) -> str | None:
    """What is wrong with a run whose last event is `end` (`sim.logging.run_end`), or None if it
    completed: it has no run_end, or its reason is not "completed" (then with its error)."""
    if end is None:
        return "has no run_end event (still running, killed, or its events.jsonl is cut short)"
    if end.get("reason") == "completed":
        return None
    return (f"did not complete (run_end reason {end.get('reason')!r}"
            + (f": {end['error']}" if end.get("error") else "") + ")")  # fmt: skip


def _run_started(run, i: int, n: int) -> None:
    """`run`'s progress on stderr as the `i`-th of the `n` runs that execute starts."""
    click.echo(f"run {i}/{n}: {run.condition.name} seed {run.seed}", err=True)


def _run_ended(run, error: str | None) -> None:
    """A run's directory on stdout as soon as it has ended (`skipped (completed): <dir>` for one
    `--skip-completed` left alone; click.echo flushes), and on stderr a note when it stopped at
    its LLM call budget, then its tally of model replies that did not parse or were cut off
    (`_reply_tally`).
    A failed run's error is listed at the end."""
    from llm_island.sim.logging import run_end

    if run.skip:
        click.echo(f"skipped (completed): {run.run_dir}")
        return
    click.echo(str(run.run_dir))
    end = run_end(run.run_dir)
    c = run.condition.config
    if error is None and end is not None and end.get("reason") == "budget_exhausted":
        click.echo(f"note: {run.run_dir} stopped at its LLM call budget (max_llm_calls {c.budget.max_llm_calls}) "
                   f"after {end.get('ticks_completed')} tick(s) of {c.days * c.ticks_per_day}", err=True)  # fmt: skip
    # A failed run logs its error in its run_end (`run_single_checked`); without that run_end its
    # logger never started, and events.jsonl is an earlier run's: not tallied.
    if error is None or (end is not None and end.get("error") == error):
        _echo_tally(run.run_dir, c.instrument_model)


def _echo_tally(run_dir: Path, instrument_model: str | None) -> None:
    tally = _reply_tally(run_dir, instrument_model)
    if tally is not None:
        click.echo(tally, err=True)


def _records(path: Path, wanted: tuple[bytes, ...], incomplete: list[str] | None = None) -> Iterator[dict]:
    """The records of the JSONL file `path` on a line holding one of `wanted`; a line that does not
    parse (one cut short) is skipped, and a file that cannot be read gives no more records. Either
    is noted in `incomplete`, if given."""
    from llm_island.analysis.load import parse_record

    try:
        with path.open("rb") as fh:
            for raw in fh:
                if any(w in raw for w in wanted):
                    try:
                        yield parse_record(raw)
                    except ValueError as e:
                        if incomplete is not None:
                            incomplete.append(f"{path}: {e}")
    except OSError as e:
        if incomplete is not None:
            incomplete.append(f"{path}: {e}")


# The purposes of parse_failure events in the order `_reply_tally` names them; any other after them.
_TALLY_ORDER = ("intent", "questionnaire", "narration", "utterance", "tone")
_INSTRUMENT_PURPOSES = ("narration", "tone")  # asked of instrument_model; the others of the agent's model


def _reply_tally(run_dir: Path, instrument_model: str | None) -> str | None:
    """`note: <run dir>: <N> model replies could not be parsed and fell back to defaults (<purpose>
    <k> of <n> by '<profile>', ...)` from the run's parse_failure events, and the replies its
    run_end counts as cut off (`_cut_off_said`), or None if it has neither.

    Each failed reply is counted under what happened to it, in up to four clauses, each after the
    first saying `<M> more`:
    - could not be parsed (complete_json gave up): intent, narration, utterance, and a
      questionnaire reply with no JSON object;
    - `gave nothing usable and fell back to defaults`: a questionnaire reply that parsed but has no
      usable answer, and every failed tone reply (its event does not tell an unparsed reply from
      one that rated no turn, and neither gave a usable rating);
    - `parsed only in part, the rest falling back to defaults`: a questionnaire reply with a usable
      answer and a missing or invalid one (by its records in measures.jsonl), and a tone reply that
      rated some turns but not all;
    - `fell back to defaults in whole or in part`: a questionnaire reply that parsed, when
      measures.jsonl is missing, unreadable or cut short, so neither of the above can be told (the
      questionnaire's `of <n>` is then left out, and so is its warning).

    `<n>`, the replies asked for, comes from the logs: decisions and narrations are logged one per
    reply, utterances are those of the logged conversations plus the one that failed, tone
    replies one per conversation with an utterance, questionnaire replies one per agent, tick and
    instrument or probe in measures.jsonl. It is left out where the logs give fewer than failed
    (a log cut short), and so is a profile when an agent of the failures has no assignment (or,
    for narration and tone, `instrument_model` is None). A `warning:` instead, with a hint, when at
    least half of the decisions could not be parsed, or no questionnaire reply gave a usable
    answer. Reads robustly: a missing file or a line cut short is skipped.

    Replies that stopped at max_tokens make it a warning, ending with a hint to raise the
    profile's max_tokens in place of the one above; so do cut-off replies (refusals too) that are
    more than a quarter of the run's calls, reported even when every reply parsed.
    """
    return _tally(run_dir, instrument_model)


def _tally(run_dir: Path, instrument_model: str | None, parse_failures: bool = True) -> str | None:
    """`_reply_tally`; without `parse_failures`, only what the run_end's `cut_off` says (no log is
    read but the end of events.jsonl)."""
    from llm_island.sim.logging import run_end

    end = run_end(run_dir)
    failed: Counter[str] = Counter()  # could not be parsed
    empty: Counter[str] = Counter()  # nothing usable
    partial: Counter[str] = Counter()  # something usable, something missing or invalid
    asked: Counter[str] = Counter()
    agents: dict[str, set[str]] = {}
    parsed_q: list[tuple[str, ...]] = []  # questionnaire replies that parsed: partial or empty, by measures.jsonl
    kinds = (b'"type": "parse_failure"', b'"type": "decision"', b'"type": "narration"', b'"type": "conversation"')
    for e in _records(run_dir / "events.jsonl", kinds) if parse_failures else ():
        kind = e.get("type")
        if kind == "parse_failure":
            purpose = str(e.get("purpose"))
            agents.setdefault(purpose, set()).add(str(e.get("agent_id")))
            if purpose == "questionnaire" and e.get("partial") is True:
                parsed_q.append(tuple(str(e.get(k)) for k in ("agent_id", "tick", "instrument", "probe_id")))
            elif e.get("partial") is True:
                partial[purpose] += 1
            else:
                (empty if purpose == "tone" else failed)[purpose] += 1
        elif kind == "decision":
            asked["intent"] += 1
        elif kind == "narration":
            asked["narration"] += 1
        elif kind == "conversation":
            said = e.get("utterances")
            said = len(said) if isinstance(said, list) else 0
            asked["utterance"] += said + (e.get("ended_by") == "parse_failure")
            asked["tone"] += said > 0
    if not failed and not empty and not partial and not parsed_q:  # every reply parsed: cut off, though?
        cut = _cut_off_said(end)
        if cut is None:
            return None
        said_cut, stopped, window, many = cut
        return f"{'warning' if many else 'note'}: {run_dir}: {said_cut}" + (_cut_off_hints(stopped, window)
                                                                            if many else "")  # fmt: skip
    unsure: Counter[str] = Counter()  # parsed, but measures.jsonl cannot say how much was usable
    if failed["questionnaire"] or parsed_q:
        replies, usable, incomplete = set(), set(), []
        for m in _records(run_dir / "measures.jsonl", (b'"type": "measure"', b'"type": "attitude"'), incomplete):
            unit = tuple(str(m.get(k)) for k in ("agent_id", "tick", "instrument", "probe_id"))
            replies.add((str(m.get("type")), *unit))
            answers = m.get("answers")  # a measure's; an attitude record has one `value`
            answers = answers.values() if isinstance(answers, dict) else [m.get("value")]
            if any(v is not None for v in answers):
                usable.add(unit)
        # measures.jsonl missing, unreadable or cut short: no count of replies asked for, and a
        # parsed reply is neither called empty nor partial
        asked["questionnaire"] = 0 if incomplete else len(replies)
        for unit in parsed_q:
            (unsure if incomplete else partial if unit in usable else empty)["questionnaire"] += 1
    try:
        assignment = json.loads((run_dir / "assignment.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        assignment = {}
    models = {}
    if isinstance(assignment, dict):
        models = {a: s.get("model") for a, s in assignment.items() if isinstance(s, dict)}

    def profiles(purpose: str) -> list[str]:
        if purpose in _INSTRUMENT_PURPOSES:
            return [] if instrument_model is None else [instrument_model]
        if purpose not in _TALLY_ORDER or not all(isinstance(models.get(a), str) for a in agents[purpose]):
            return []
        return sorted({models[a] for a in agents[purpose]})

    rank = {p: i for i, p in enumerate(_TALLY_ORDER)}

    def listed(counts: Counter[str]) -> str:
        parts = []
        for purpose in sorted(+counts, key=lambda p: (rank.get(p, len(rank)), p)):
            part = f"{purpose} {counts[purpose]}"
            if asked[purpose] >= failed[purpose] + empty[purpose] + partial[purpose] + unsure[purpose]:
                part += f" of {asked[purpose]}"
            by = profiles(purpose)
            parts.append(part + (" by " + "/".join(map(repr, by)) if by else ""))
        return ", ".join(parts)

    useless_q = failed["questionnaire"] + empty["questionnaire"]
    bad = (asked["intent"] >= failed["intent"] > 0 and 2 * failed["intent"] >= asked["intent"]) or (
        asked["questionnaire"] == useless_q > 0)
    said: list[str] = []
    for counts, what in ((failed, "could not be parsed and fell back to defaults"),
                         (empty, "gave nothing usable and fell back to defaults"),
                         (partial, "parsed only in part, the rest falling back to defaults"),
                         (unsure, "fell back to defaults in whole or in part")):  # fmt: skip
        if +counts:
            said.append(f"{sum(counts.values())} {'more' if said else 'model replies'} {what} ({listed(counts)})")
    hints = ""
    cut = _cut_off_said(end)
    if cut is not None:  # a call cut off may be why some replies did not parse: a warning
        said.append(cut[0])
        hints = _cut_off_hints(cut[1], cut[2])
    warn = bad or bool(hints) or (cut is not None and cut[3])
    # The usual hint for the replies that failed stays beside those for the calls cut off (another
    # profile's, maybe); a warning for refusals alone gets it too.
    usual = "; check the model profile and its max_tokens" if bad or (warn and not hints) else ""
    return f"{'warning' if warn else 'note'}: {run_dir}: " + "; ".join(said) + usual + hints


def _profiles(profiles: list[str]) -> str:
    return f"model profile{'s' if len(profiles) > 1 else ''} {'/'.join(map(repr, profiles))}"


def _cut_off_hints(stopped: list[str], window: list[str]) -> str:
    """The hints for calls cut off: to raise max_tokens of the profiles whose calls stopped there
    (`stopped`), and that the prompt plus max_tokens exceed the context window of those whose
    calls stopped at it (`window`)."""
    hints = ""
    if stopped:
        hints += (f"; raise max_tokens of {_profiles(stopped)} (structured_max_tokens for questionnaire and tone "
                  "replies); models that think count their thinking toward it")  # fmt: skip
    if window:
        their = "their models' context windows" if len(window) > 1 else "its model's context window"
        hints += (f"; the prompt plus max_tokens of {_profiles(window)} (structured_max_tokens for questionnaire and "
                  f"tone replies) exceed {their} (raising max_tokens will not help)")
    return hints


def _cut_off_said(end: dict | None) -> tuple[str, list[str], list[str], bool] | None:
    """From a run_end's `cut_off` (`CallLog.cut_off`), or None without one (or with one that is
    malformed, `llm.base.valid_cut_off`): the clause `<k> model calls stopped at max_tokens
    (retries included: <purpose> <n> by '<profile>'[/'<profile>'...], ...), <w> stopped at the
    model's context window (...), <r> were refusals (...)`, any of the three left out when it has
    none; the profiles of the calls that stopped at max_tokens and of those that stopped at the
    context window; and whether the calls cut off are more than a quarter of the run's calls.
    It counts model calls, retries included, so it is not a part of the replies that failed."""
    from llm_island.llm.base import valid_cut_off

    value = None if end is None else end.get("cut_off")
    if not valid_cut_off(value):
        return None
    rank = {p: i for i, p in enumerate(_TALLY_ORDER)}

    def listed(purposes: dict) -> str:
        return ", ".join(f"{p} {sum(purposes[p].values())} by " + "/".join(map(repr, sorted(purposes[p])))
                         for p in sorted(purposes, key=lambda p: (rank.get(p, len(rank)), p)))  # fmt: skip

    said, total = [], 0
    for kind, what in (("max_tokens", "stopped at max_tokens"),
                       ("context_window", "stopped at the model's context window"),
                       ("refusal", "were refusals")):  # fmt: skip
        purposes = value.get(kind)
        if not purposes:
            continue
        n = sum(sum(by.values()) for by in purposes.values())
        total += n
        if n == 1:
            what = what.replace("were refusals", "was a refusal")
        if said:
            said.append(f"{n} {what} ({listed(purposes)})")
        else:
            said.append(f"{n} model {'call' if n == 1 else 'calls'} {what} (retries included: {listed(purposes)})")

    def profiles(kind: str) -> list[str]:
        return sorted({p for by in value.get(kind, {}).values() for p in by})

    return ", ".join(said), profiles("max_tokens"), profiles("context_window"), 4 * total > value["calls"]


def _completed_a_tick(run_dir: Path, end: dict | None) -> bool:
    """Whether the run in `run_dir`, whose last event is `end` (`sim.logging.run_end`), completed
    a tick: by its run_end's `ticks_completed`, or, without one (a killed run), by a `tick` event
    after the first in events.jsonl (a tick is logged as it starts, so the first may be cut short)."""
    from llm_island.analysis.load import parse_record

    ticks = None if end is None else end.get("ticks_completed")
    if isinstance(ticks, int) and not isinstance(ticks, bool):
        return ticks > 0
    try:
        with (run_dir / "events.jsonl").open("rb") as fh:
            for raw in fh:
                if b'"tick"' not in raw:
                    continue
                try:
                    record = parse_record(raw)
                except ValueError:
                    continue  # a line cut short: never a completed tick
                tick = record.get("tick")
                if record.get("type") == "tick" and isinstance(tick, int) and not isinstance(tick, bool) and tick > 0:
                    return True
    except OSError:
        pass
    return False


@click.group()
def main() -> None:
    """LLM Island: LLM agents in a simulated town, for studying group dynamics."""


@main.command()
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
@click.option("--out", default="runs", show_default=True, help="Output directory.")
@click.option("--seed", "seeds", type=int, multiple=True, callback=_unique_seeds,
              help="Run only these seeds (repeatable; each at most once).")
@click.option("--condition", "conditions", multiple=True, help="Run only these conditions (repeatable).")
@click.option("--dry-run", is_flag=True,
              help="Print the LLM-call estimate per condition and for the experiment; write nothing.")
@click.option("--skip-completed", is_flag=True,
              help="Leave alone each run whose events.jsonl ends in run_end reason completed and whose "
                   "config.resolved.yaml matches the config it would run with now; run the others.")
def run(config: str, out: str, seeds: tuple[int, ...], conditions: tuple[str, ...], dry_run: bool,
        skip_completed: bool) -> None:
    """Run every (condition, seed) of an experiment CONFIG."""
    from llm_island.llm.base import one_line
    from llm_island.llm.registry import CLIENT_SETUP_ERRORS
    from llm_island.sim.runner import (
        budget_notes,
        call_log_note,
        check_persona_cache_path,
        estimate_calls,
        persona_cache_path,
        plan_runs,
        run_experiment,
        validate_run_config,
    )

    cfg = _load(config)
    conds: list[Condition] = []
    try:
        conds = select_conditions(expand_conditions(cfg), list(conditions) or None)
        for c in conds:
            validate_run_config(c.config)
            check_persona_cache_path(c.config, out)
        _warn(cfg, conds)
        if dry_run:
            for line in shortened_lines(conds):
                click.echo(f"  {line}", err=True)  # stdout holds the JSON
            runs = None  # the seeds each condition runs, when --skip-completed leaves some out
            if skip_completed:
                plan = plan_runs(cfg, out, seeds=list(seeds) or None, conditions=list(conditions) or None,
                                 skip_completed=True)  # fmt: skip
                for p in plan:
                    if p.note:
                        click.echo(p.note, err=True)
                    if p.skip:
                        click.echo(f"skipped (completed): {p.run_dir}", err=True)
                skipped = sum(p.skip for p in plan)
                if skipped:
                    click.echo(f"skipped {skipped} completed run(s)", err=True)
                runs = {c.name: [p.seed for p in plan if p.condition.name == c.name and not p.skip]
                        for c in conds}  # fmt: skip
            # Each condition on its own, plus the whole run (key "experiment"), where conditions
            # that share a persona cache file share or contend for its population.
            estimates = {}
            for c in conds:
                one = c.config.model_copy(update={"factors": {}})
                if runs is not None:
                    one = one.model_copy(update={"seeds": runs[c.name]})
                elif seeds:
                    one = one.model_copy(update={"seeds": list(seeds)})
                estimates[c.name] = estimate_calls(one, out_dir=out)
            estimates["experiment"] = estimate_calls(cfg, out_dir=out, seeds=list(seeds) or None,
                                                     conditions=list(conditions) or None, runs=runs)  # fmt: skip
            caps = {c.name: c.config.budget.max_llm_calls for c in conds}
            for note in budget_notes(estimates, caps, bool(cfg.factors)):
                click.echo(note, err=True)
            click.echo(call_log_note(estimates, bool(cfg.factors), caps), err=True)
            click.echo(json.dumps(estimates, indent=2, sort_keys=True))
            return

        def personas_fell_back(run, fallbacks) -> None:  # one warning per generation; the run goes on
            c = run.condition.config
            click.echo(fallbacks.warning(persona_cache_path(c, out), c.instrument_model), err=True)

        with _sigterm_interrupts():
            dirs = run_experiment(cfg, Path(out), seeds=list(seeds) or None,
                                  conditions=list(conditions) or None, skip_completed=skip_completed,
                                  on_run_start=_run_started, on_run_end=_run_ended,
                                  on_personas=personas_fell_back)  # fmt: skip
    except ConfigError as e:
        _fail(str(e))
    except CLIENT_SETUP_ERRORS as e:  # from the preflight, before any run directory is touched
        _fail(f"{e}")
    except KeyboardInterrupt as e:  # Ctrl-C, or SIGTERM (Terminated): the run logged it
        run_dir = getattr(e, "run_dir", None)
        cond = next((c for c in conds if run_dir is not None and Path(run_dir).parent == Path(out) / cfg.name / c.name),
                    None)  # fmt: skip
        _interrupted(e, None if cond is None else cond.config.instrument_model)
    skipped = set(dirs.skipped)
    if skipped:
        click.echo(f"skipped {len(skipped)} completed run(s)", err=True)
    if dirs.failed:
        click.echo(f"error: {len(dirs.failed)} run(s) failed:", err=True)
        for d, error in dirs.failed:  # one line each; run_end holds the full error
            click.echo(f"  {d}: {one_line(str(error))}", err=True)
        sys.exit(EXIT_RUN_FAILED)


@main.command()
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
@click.option("--out", default="runs", show_default=True, help="Output directory.")
@click.option("--condition", "conditions", multiple=True,
              help="Only the populations of these conditions (repeatable), named as for run.")
def personas(config: str, out: str, conditions: tuple[str, ...]) -> None:
    """Generate (and cache) the personas of CONFIG's conditions without running a simulation."""
    from llm_island.agents.persona import PersonaFallbacks, load_or_generate_personas
    from llm_island.llm.base import CallLog, error_text
    from llm_island.llm.registry import CLIENT_SETUP_ERRORS, build_client_checked
    from llm_island.sim.runner import (
        _PERSONA_STREAM,
        _persona_key,
        _stream,
        check_persona_cache_path,
        persona_cache_path,
        persona_generator,
        validate_run_config,
    )

    cfg = _load(config)
    try:
        conds = select_conditions(expand_conditions(cfg), list(conditions) or None)
        for c in conds:  # what run would refuse is refused before anything is generated
            validate_run_config(c.config)
            check_persona_cache_path(c.config, out)
    except ConfigError as e:
        _fail(str(e))
    # One population per (cache file, cache key), as runs share them (`estimate_calls`); files
    # compared by resolved path. Conditions in order; each population by its first condition.
    first: dict[tuple[str, str], Condition] = {}
    users: dict[str, list[tuple[Condition, str]]] = {}  # (condition, key) by file
    degraded = False  # a population fell back, so it was not cached: exit 1 after all of them
    held: dict[str, str] = {}  # by file, the key of the last population cached there (read or written)
    for c in conds:
        file, key = str(persona_cache_path(c.config, out).resolve()), _persona_key(c.config)
        first.setdefault((file, key), c)
        users.setdefault(file, []).append((c, key))
    try:
        # Every client first: a setup error writes nothing.
        clients = [build_client_checked(c.config, c.config.instrument_model, c.config.population.persona_seed,
                                        CallLog(None, None)) for c in first.values()]  # fmt: skip
        for c, client in zip(first.values(), clients):
            (Path(out) / c.config.name).mkdir(parents=True, exist_ok=True)
            cache = persona_cache_path(c.config, out)
            pop = c.config.population
            fallbacks = PersonaFallbacks()
            ps = load_or_generate_personas(pop, client, _stream(pop.persona_seed, _PERSONA_STREAM), cache,
                                           generator_model=persona_generator(c.config),
                                           fallbacks=fallbacks)  # fmt: skip
            if fallbacks.degraded:
                click.echo(fallbacks.warning(cache, c.config.instrument_model), err=True)
                degraded = True
            else:
                held[str(cache.resolve())] = _persona_key(c.config)
                click.echo(f"{len(ps)} personas cached at {cache}")
    except CLIENT_SETUP_ERRORS as e:
        _fail(f"{e}")
    except OSError as e:  # an --out that is a file, an unwritable cache directory
        _fail(f"{type(e).__name__}: {e}")
    except Exception as e:  # noqa: BLE001 - a provider error that outlasted the retries, say; not Ctrl-C
        click.echo(f"error: {error_text(e)}", err=True)
        sys.exit(EXIT_RUN_FAILED)
    for file, used in users.items():
        keys = [key for (f, key) in first if f == file]
        if len(keys) > 1:
            stays = held.get(file)  # a degraded population was not cached, so it never stays
            cache = persona_cache_path(first[(file, keys[-1])].config, out)
            shared = (f"note: conditions {', '.join(repr(c.name) for c, _ in used)} share the persona cache "
                      f"{cache} with different populations: ")  # fmt: skip
            if stays is None:
                click.echo(shared + "none of them was cached, and run generates them as their runs need them",
                           err=True)  # fmt: skip
                continue
            kept = [c.name for c, key in used if key == stays]  # every condition of the population that stays
            which = f"condition {kept[0]!r}" if len(kept) == 1 else f"conditions {', '.join(map(repr, kept))}"
            last = "generated" if stays == keys[-1] else "cached"
            click.echo(shared + f"only the last one {last}, that of {which}, stays, and run regenerates the others "
                       "as their runs need them", err=True)  # fmt: skip
    if degraded:
        sys.exit(EXIT_RUN_FAILED)


@main.command()
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--out", type=click.Path(dir_okay=False), default=None, help="Output file (default RUN_DIR/viz.html).")
def viz(run_dir: str, out: str | None) -> None:
    """Write one self-contained HTML file that replays a run on a 3D voxel island."""
    from llm_island.viz import write_html
    from llm_island.viz.build import OutputRefusedError
    from llm_island.viz.digest import NotARunError

    try:
        path = write_html(Path(run_dir), Path(out) if out else None)
    except (NotARunError, OutputRefusedError) as e:
        _fail(str(e))
    except OSError as e:  # e.g. an --out that cannot be created or written
        _fail(str(e))
    click.echo(str(path))


@main.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--force", is_flag=True,
              help="Experiment directory: recompute every run, even one whose metrics/summary.json is "
                   "current (a run directory is always recomputed).")
def analyze(path: str, force: bool) -> None:
    """Compute metrics for a run directory, or summarise every run of an experiment directory
    (reusing each run's metrics/summary.json while the run's files are unchanged)."""
    from llm_island.analysis.summary import (
        experiment_warnings,
        summarize_experiment,
        summarize_run,
    )
    from llm_island.sim.logging import run_end

    p = Path(path)
    if (p / "events.jsonl").exists():
        try:
            summary = summarize_run(p)
        except Exception as e:  # noqa: BLE001 - a bad log line, a record of an odd shape: as summary.csv's error
            click.echo(f"error: {type(e).__name__}: {e}", err=True)
            sys.exit(EXIT_RUN_FAILED)
        problem = _end_problem(run_end(p))
        if problem:
            click.echo(f"warning: {p} {problem}; its metrics cover only what it logged", err=True)
        click.echo(f"metrics written to {p / 'metrics'}")
        click.echo(json.dumps(summary["headline"], indent=2, sort_keys=True))
        return
    if not any(p.rglob("events.jsonl")):
        _fail(f"{p} is neither a run directory nor an experiment directory (no events.jsonl found)")
    df = summarize_experiment(p, force=force)
    click.echo(f"{p / 'summary.csv'} ({len(df)} rows)")
    for line in experiment_warnings(df):
        click.echo(line, err=True)
    if (df["error"] != "").any():  # those runs still have a row, with their error
        sys.exit(EXIT_RUN_FAILED)


@main.command()
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--model", default=None, help="Model profile from the run's config (default: its instrument_model).")
@click.option("--sample-agents", default=10, show_default=True, type=click.IntRange(min=1), help="Agents sampled into the audit excerpt.")
@click.option("--allow-incomplete", is_flag=True,
              help="Audit a run that failed, was killed or is still going (refused otherwise).")
def audit(run_dir: str, model: str | None, sample_agents: int, allow_incomplete: bool) -> None:
    """Score a finished run with the LLM auditor."""
    from llm_island.analysis.load import load_run
    from llm_island.audit.auditor import AUDIT_MAX_TOKENS, audit_run
    from llm_island.llm.base import CallLog, error_text
    from llm_island.llm.registry import CLIENT_SETUP_ERRORS, build_client_checked
    from llm_island.sim.logging import run_end

    rd = Path(run_dir)
    resolved = rd / "config.resolved.yaml"
    if not resolved.exists():
        _fail(f"{rd} has no config.resolved.yaml; is it a run directory?")
    end = run_end(rd)
    budget_stop = end is not None and end.get("reason") == "budget_exhausted"
    why = None if budget_stop else _end_problem(end)
    if why is not None and not allow_incomplete:
        _fail(f"{rd} {why}; its logs are partial. Rerun it, or pass --allow-incomplete to audit it anyway")
    if not _completed_a_tick(rd, end):  # nothing to score: refused before any LLM call
        _fail(f"{rd} completed no tick; nothing to audit")
    if budget_stop:
        # A clean stop (`run` exits 0 for it): scored, with a note that it is shorter than planned.
        click.echo(f"warning: {rd} stopped when its LLM call budget ran out, after "
                   f"{end.get('ticks_completed')} tick(s) (run_end reason 'budget_exhausted'); "
                   "auditing the days it ran", err=True)  # fmt: skip
    elif why is not None:
        click.echo(f"warning: {rd} {why}; auditing its partial logs (--allow-incomplete)", err=True)
    try:  # as `load_config` reads a config
        raw = read_yaml_file(resolved)
    except ConfigError as e:
        _fail(f"cannot read {resolved}: {e}")
    out = rd / "audit"
    # Three stages, so each error says whose it is. The inputs (the saved config, the profile, the
    # run's logs, the client): exit 2, and audit/ is left alone.
    try:
        cfg, note = models_config(raw, resolved, model)  # may predate today's checks
        if note:
            click.echo(note, err=True)
        profile = model or cfg.instrument_model
        if profile not in cfg.models:
            raise ConfigError(f"--model: unknown model profile {profile!r}; known: {sorted(cfg.models)}")
        logs = load_run(rd)
        calls = out / "llm_calls.jsonl"
        client = build_client_checked(cfg, profile, 0, CallLog(calls, None))
    except (ConfigError, ValueError) as e:  # a config or a log line that cannot be used
        _fail(str(e))
    except CLIENT_SETUP_ERRORS as e:
        _fail(f"{e}")
    except OSError as e:  # a log that cannot be read
        _fail(f"{type(e).__name__}: {e}")
    except Exception as e:  # noqa: BLE001 - a log record of an odd shape: as analyze reports it
        click.echo(f"error: {type(e).__name__}: {e}", err=True)
        sys.exit(EXIT_RUN_FAILED)
    # audit/ itself (a file of that name, a read-only directory): exit 2, as for the other inputs.
    # The earlier audit's report goes with its calls, so a failed audit never leaves an old
    # report beside a new calls log; the calls log starts empty.
    try:
        out.mkdir(exist_ok=True)
        for name in ("llm_calls.jsonl", "report.md", "report.json"):
            (out / name).unlink(missing_ok=True)  # never written through: a link keeps its content
        calls.write_text("", encoding="utf-8")
    except OSError as e:
        _fail(f"{type(e).__name__}: {e}")
    # Scoring: any error (a provider error that outlasted the retries, an odd reply) is exit 1.
    tokens = cfg.models[profile].structured_max_tokens
    try:
        report = audit_run(rd, client, sample_agents=sample_agents, run=logs,
                           **({} if tokens is None else {"max_tokens": tokens}))
    except Exception as e:  # noqa: BLE001 - not Ctrl-C, which click reports
        click.echo(f"error: {error_text(e)}", err=True)
        sys.exit(EXIT_RUN_FAILED)

    def shown(value: object) -> str:  # as report.md shows a missing score
        return "n/a" if value is None else str(value)

    click.echo(f"composite: {shown(report['paper_composite'])}  band: {shown(report['band'])}")
    click.echo(f"report: {out / 'report.md'}")
    # Dimensions that could not be scored: a note, or, when none could, a warning and exit 1.
    dims = report.get("dimensions") or {}
    reasons = Counter(str(r.get("reason")) for r in dims.values() if r.get("status") != "OK")
    if reasons:
        n, k = len(dims), sum(reasons.values())
        why = ", ".join(reason if len(reasons) == 1 else f"{reason} {count}"
                        for reason, count in sorted(reasons.items(), key=lambda rc: (-rc[1], rc[0])))  # fmt: skip
        # A reply that stopped at max_tokens: the hint says which limit to raise; one that stopped at
        # the context window: that raising it will not help.
        hints = []
        if "stopped_at_max_tokens" in reasons:
            hints.append(f"raise structured_max_tokens of model profile {profile!r} ({AUDIT_MAX_TOKENS} for the audit "
                         "when unset); models that think count their thinking toward it")  # fmt: skip
        if "stopped_at_context_window" in reasons:
            hints.append(f"the prompt plus structured_max_tokens of model profile {profile!r} exceed its model's "
                         "context window (raising structured_max_tokens will not help)")  # fmt: skip
        hint = "; ".join(hints) or None
        if k == n:
            click.echo(f"warning: no dimension could be scored (all {n} INCOMPLETE: {why}); "
                       + (hint or f"check model profile {profile!r}"), err=True)  # fmt: skip
            sys.exit(EXIT_RUN_FAILED)
        click.echo(f"note: {k} of {n} dimensions INCOMPLETE ({why})" + (f"; {hint}" if hint else ""), err=True)


@main.command()
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
def validate(config: str) -> None:
    """Check CONFIG and list its conditions."""
    from llm_island.sim.runner import validate_run_config

    cfg = _load(config)
    try:
        conds = expand_conditions(cfg)
        for c in conds:
            validate_run_config(c.config)
    except ConfigError as e:
        _fail(str(e))
    _warn(cfg, conds)
    click.echo(f"{config}: OK, {len(conds)} condition(s): {', '.join(c.name for c in conds)}")
    for line in shortened_lines(conds):
        click.echo(f"  {line}")


@main.group()
def chaos() -> None:
    """Chaos test harness: run scenario batches, replay failure files, promote fixed ones."""


@chaos.command("run")
@click.option("--tier", type=click.Choice(["fast", "deep"]), required=True, help="Scenario tier.")
@click.option("--n", "n", type=click.IntRange(min=1), default=None, help="Number of scenarios.")
@click.option("--budget-minutes", type=click.FloatRange(min=0, min_open=True), default=None,
              callback=_bounded(MAX_BUDGET_MINUTES, BUDGET_CAP_WHY),
              help="Start no scenario after this many minutes (a running one finishes).")
@click.option("--seed", type=click.IntRange(min=0), default=0, show_default=True,
              help="First scenario seed; scenario i uses seed + i.")
@click.option("--workers", type=click.IntRange(min=1), default=1, show_default=True,
              help="Worker processes. With 1, scenarios run in this process, with no time limit "
                   "(--scenario-timeout is refused).")
@click.option("--scenario-timeout", type=click.FloatRange(min=0, min_open=True), default=None,
              callback=_bounded(MAX_SCENARIO_TIMEOUT_S, TIMEOUT_CAP_WHY),
              help="Seconds one scenario (run, shrink and failure file) may take in a worker process "
                   "before it is stopped and reported as a harness error; needs --workers 2 or more; "
                   f"at most {MAX_SCENARIO_TIMEOUT_S:g} [default: 300].")
@click.option("--out", default="chaos-out", show_default=True,
              help="Output directory; failures go to OUT/failures.")
def chaos_run(tier: str, n: int | None, budget_minutes: float | None, seed: int, workers: int,
              scenario_timeout: float | None, out: str) -> None:
    """Run a batch of generated scenarios and check every invariant; exit 1 if not ok."""
    from llm_island.chaos.runner import format_report, run_batch

    if n is None and budget_minutes is None:
        _fail("give --n or --budget-minutes (or both)")
    if scenario_timeout is not None and workers == 1:
        raise click.UsageError("--scenario-timeout needs --workers 2 or more: with --workers 1 scenarios "
                               "run in this process, where one cannot be stopped safely")  # fmt: skip
    report = run_batch(tier, n=n, budget_minutes=budget_minutes, seed=seed, workers=workers, out=Path(out),
                       scenario_timeout=scenario_timeout)
    click.echo(format_report(report))
    if not report.ok:
        sys.exit(EXIT_RUN_FAILED)


@chaos.command("replay")
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True))
def chaos_replay(paths: tuple[str, ...]) -> None:
    """Replay failure or regression files; exit 1 on a violation.

    A directory means its *.json files; an empty one (the corpus starts with only .gitkeep)
    replays nothing and passes."""
    import tempfile

    from llm_island.chaos.runner import RegressionFileError, escape, replay, shown_path
    from llm_island.chaos.scenario import ScenarioVersionError

    files = [f for p in map(Path, paths) for f in (sorted(p.glob("*.json")) if p.is_dir() else [p])]
    try:
        with tempfile.TemporaryDirectory(prefix="chaos-replay-") as tmp:
            results = replay(files, Path(tmp))
    except (ScenarioVersionError, RegressionFileError) as e:
        _fail(escape(str(e), limit=1000))
    failed = 0
    for path, violations in results:
        click.echo(f"{'FAIL' if violations else 'PASS'} {shown_path(path)}")
        for v in violations:
            click.echo(f"  {v.invariant}: {escape(v.detail)}")
        failed += bool(violations)
    click.echo(f"{len(results)} file(s) replayed, {failed} failed")
    if failed:
        click.echo(f"error: {failed} of {len(results)} file(s) failed", err=True)
        sys.exit(EXIT_RUN_FAILED)


@chaos.command("promote")
@click.argument("failures_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--corpus", default=None,
              help="Regression corpus directory [default: tests/chaos/regressions of this checkout].")
def chaos_promote(failures_dir: str, corpus: str | None) -> None:
    """Copy fixed failures from FAILURES_DIR into the regression corpus; exit 1 if refused."""
    from llm_island.chaos.runner import (
        CORPUS_DIR,
        PromoteError,
        RegressionFileError,
        escape,
        promote,
        shown_path,
    )
    from llm_island.chaos.scenario import ScenarioVersionError

    corpus_dir = CORPUS_DIR if corpus is None else Path(corpus)
    try:
        added = promote(Path(failures_dir), corpus_dir)
    except PromoteError as e:
        click.echo(f"error: {e}", err=True)
        sys.exit(EXIT_RUN_FAILED)
    except (ScenarioVersionError, RegressionFileError) as e:
        _fail(escape(str(e), limit=1000))
    for p in added:
        click.echo(shown_path(p))
    click.echo(f"{len(added)} file(s) promoted to {shown_path(corpus_dir)}")


if __name__ == "__main__":
    main()
