"""Run-level and experiment-level metric summaries."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sys
import time
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from llm_island.config import (
    SavedConfig,
    read_saved_config,
    saved_config_identity,
    saved_config_seeds,
)
from llm_island.llm.base import CUT_OFF_KINDS, valid_cut_off
from llm_island.sim.logging import run_end

from . import dynamics as dyn
from .load import RunData, cut_short_lines, cut_short_warning, load_run
from .network import network_metrics

# Bump when summary.json's content changes, so cached summaries are recomputed.
ANALYZER_VERSION = 8
# summary.csv: the leading columns, then the headline keys, then these (computed afresh each time,
# never cached: a run resumed or cut short since its last summary is reported as it is now).
LEAD_COLUMNS = ("experiment", "run", "condition", "seed")
RUN_COLUMNS = ("run_end_reason", "ticks_completed", "config_sha", "error")
LISTED_RUNS = 3  # runs named per reason in the "did not complete" warning
# `summarize_experiment` frame's `attrs` key for each run's saved `seeds` (`experiment_warnings`).
PLANNED_SEEDS = "planned_seeds"


class _PlannedSeeds(Mapping):
    """Each run's saved `seeds` (a tuple, or None), by `run`: read-only, and its copies are itself.

    pandas deep-copies a frame's `attrs` into every frame and column derived from it (each
    `groupby` group, each column read), so a plain dict of every run's seeds there made each of
    those copy them all: `experiment_warnings` went quadratic in runs x conditions."""

    __slots__ = ("_seeds",)

    def __init__(self, seeds: dict[str, list[int] | None]) -> None:
        self._seeds = {run: None if s is None else tuple(s) for run, s in seeds.items()}

    def __getitem__(self, run: str) -> tuple[int, ...] | None:
        return self._seeds[run]

    def __iter__(self) -> Iterator[str]:
        return iter(self._seeds)

    def __len__(self) -> int:
        return len(self._seeds)

    def __copy__(self) -> _PlannedSeeds:
        return self

    def __deepcopy__(self, memo: dict) -> _PlannedSeeds:
        return self
# The tables `summarize_run` writes to metrics/<name>.csv, in the order it writes them.
METRIC_TABLES = ("network", "blame", "ostracism", "contagion", "conflict_support", "rumour_reach",
                 "belief_convergence", "resource_behaviour", "trajectories")
# The run files a summary depends on: those `load_run` reads, and personas.json and
# config.resolved.yaml too (unread today, but a summary should not outlive an edit of them),
# plus every graph snapshot (GRAPH_SNAPSHOTS). Their sizes and mtimes are kept in summary.json.
INPUT_FILES = ("events.jsonl", "measures.jsonl", "tone.jsonl", "resources.jsonl", "assignment.json",
               "structure.json", "personas.json", "config.resolved.yaml")
GRAPH_SNAPSHOTS = "graph/day_*.json"
# summary.json's key for what decides whether it can be reused (not part of the summary itself):
# `inputs` (`input_fingerprint`), `headline_keys` (the headline's order, which sort_keys loses)
# and `warnings` (the cut-short lines skipped while reading, printed again on reuse).
CACHE_KEY = "cache"
# The temp files `_write_text_atomic` makes in metrics/ (`<file>.<uuid hex>.tmp`), for the tables
# and summary.json: a recompute removes any a killed earlier write left behind, once older than
# TEMP_SWEEP_AGE_S, so a temp file another analyze of the same run is still writing is left alone.
TEMP_SWEEP_AGE_S = 60.0
_METRICS_TEMP = re.compile(
    rf"(?:{'|'.join(re.escape(f'{t}.csv') for t in METRIC_TABLES)}|summary\.json)\.[0-9a-f]{{32}}\.tmp")


def _clean(v):
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_clean(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _write_text_atomic(path: Path, text: str) -> None:
    """Write via a temp file and `os.replace`, so an interrupted write leaves the old file whole.

    The temp file is created with mode 0o666 less the umask, as a plain write would be (mkstemp
    would make it 0600), so other users and tools can read the result as before.
    """
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _finite_float(text: str) -> float:
    v = float(text)
    if not math.isfinite(v):  # e.g. 1e400, which float() turns into inf
        raise ValueError(f"non-finite number {text}")
    return v


def _reject_constant(name: str):
    raise ValueError(f"non-finite number {name}")


def _read_cached_summary(path: Path) -> dict | None:
    """The parsed summary.json, or None if it cannot be read, is not a JSON object, or holds a
    non-finite number. `summarize_run` writes NaN and infinities as null, so a cache holding
    NaN, Infinity or an overflowing literal was not written by it and is recomputed."""
    try:
        cached = json.loads(path.read_text(), parse_constant=_reject_constant, parse_float=_finite_float)
    except (OSError, ValueError):
        return None
    return cached if isinstance(cached, dict) else None


def input_fingerprint(run_dir: str | Path) -> dict[str, list[int] | None]:
    """[size, mtime in ns] of each of the run's INPUT_FILES and graph snapshots, by path relative
    to the run directory (POSIX); None for a file that is missing or cannot be stat'ed. A file
    edited, replaced, touched, added or removed changes it."""
    run_dir = Path(run_dir)
    snapshots = sorted(p.relative_to(run_dir).as_posix() for p in run_dir.glob(GRAPH_SNAPSHOTS))
    out: dict[str, list[int] | None] = {}
    for name in (*INPUT_FILES, *snapshots):
        try:
            st = (run_dir / name).stat()
        except OSError:
            out[name] = None
        else:
            out[name] = [st.st_size, st.st_mtime_ns]
    return out


def _mean_or_none(s: pd.Series) -> float | None:
    s = s.dropna()
    return float(s.mean()) if len(s) else None


def _network_frame(run: RunData) -> pd.DataFrame:
    rows = [{"day": d, **network_metrics(g, run.structure_groups)} for d, g in sorted(run.graphs.items())]
    return pd.DataFrame(rows, columns=["day", *network_metrics(nx.DiGraph()).keys()])


def _swls_means(run: RunData, first_shock_day: int | None) -> dict:
    m = run.measures
    out = {}
    if m.empty:
        sw = m
    else:
        sw = m[(m["instrument"] == "swls") & (m["score_name"] == "total")]
    for cohort, members in (("shocked", run.shocked_cohort), ("control", run.control_cohort)):
        sel = sw[sw["agent_id"].isin(members)] if not sw.empty else sw
        pre = sel[sel["day"] < first_shock_day] if first_shock_day is not None and not sel.empty else sel
        post = sel[sel["day"] >= first_shock_day] if first_shock_day is not None and not sel.empty else sel.iloc[0:0]
        out[f"swls_{cohort}_pre"] = _mean_or_none(pre["value"]) if not pre.empty else None
        out[f"swls_{cohort}_post"] = _mean_or_none(post["value"]) if not post.empty else None
    return out


def _shock_outcomes(run: RunData) -> list[dict]:
    """Each shock's type, time, target count and whether it took effect (`details.ok`, else
    true); a betrayal adds what it actually `taken`, which a spent resource can cap or zero."""
    out = []
    for e in run.shock_events:
        details = e.get("details") or {}
        row = {"shock_type": e.get("shock_type"), "day": e.get("day"), "tick": e.get("tick"),
               "n_targets": len(e.get("targets") or []), "ok": bool(details.get("ok", True))}
        if "taken" in details:
            row["taken"] = details["taken"]
        out.append(row)
    return out


def summarize_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    inputs = input_fingerprint(run_dir)  # before reading: a file changed meanwhile shows next time
    with cut_short_lines() as cut_short:
        run = load_run(run_dir)
    out_dir = run_dir / "metrics"
    out_dir.mkdir(exist_ok=True)
    cutoff = time.time() - TEMP_SWEEP_AGE_S
    for leftover in out_dir.iterdir():
        if _METRICS_TEMP.fullmatch(leftover.name):
            with contextlib.suppress(OSError):  # gone meanwhile, or not ours to remove
                if leftover.stat().st_mtime < cutoff:
                    leftover.unlink()

    shock_days = [int(e["day"]) for e in run.shock_events]
    first_shock = min(shock_days) if shock_days else None

    net = _network_frame(run)
    # Ratings only (`run.rated_tone`) for what reads a tone row's label, valence, blame or gossip;
    # every row for who talked with whom (contagion partners, the agents listed, rumour reach:
    # the sim's neutral fallback carries no rumour ids).
    blame = dyn.blame_concentration(run.rated_tone, run.agents or sorted(dyn._tone_agents(run.tone)))
    ost = (dyn.ostracism_index(run.events, first_shock) if first_shock is not None
           else dyn.ostracism_index(pd.DataFrame(), 1))
    cont = dyn.emotional_contagion(run.measures, run.tone)
    rates = dyn.conflict_support_rates(run.rated_tone)
    rum = dyn.rumour_reach(run.tone, run.events)
    belief = dyn.belief_convergence(run.attitudes, run.structure_groups)
    res = dyn.resource_behaviour(run.resources, run.agents)
    traj = dyn.psychometric_trajectories(run.measures, run.shocked_cohort, run.control_cohort)

    blame_df = pd.DataFrame([{"agent_id": a, "blame_count": c} for a, c in blame["per_agent"].items()],
                            columns=["agent_id", "blame_count"])
    tables = {"network": net, "blame": blame_df, "ostracism": ost, "contagion": pd.DataFrame([cont]),
              "conflict_support": rates, "rumour_reach": rum, "belief_convergence": belief,
              "resource_behaviour": res, "trajectories": traj}
    # The old summary.json goes first: until the new one is in place (last, below), no summary
    # vouches for tables a failed write may have left half-rewritten. Each table is put in place
    # whole (the same bytes as to_csv on the path wrote).
    (out_dir / "summary.json").unlink(missing_ok=True)
    for name in METRIC_TABLES:
        _write_text_atomic(out_dir / f"{name}.csv", tables[name].to_csv(index=False, lineterminator="\n"))

    headline: dict = {}
    if not net.empty:
        # Per column: a row (`net.iloc[0]`) of an all-numeric frame upcasts the counts to floats.
        for tag, pos in (("first", 0), ("last", -1)):
            for k in net.columns:
                if k != "day":
                    headline[f"net_{tag}_{k}"] = net[k].iloc[pos]
    headline["blame_gini"] = blame["gini"]
    headline["contagion_r"] = cont["r"]
    headline["contagion_p"] = cont["p"]
    overall = rates[rates["location_id"] == "ALL"] if not rates.empty else rates
    total_n = overall["n_utterances"].sum() if not overall.empty else 0
    for key in ("hostile_rate", "negative_rate", "supportive_rate"):
        headline[key] = (float((overall[key] * overall["n_utterances"]).sum() / total_n)
                         if total_n else None)
    headline.update(_swls_means(run, first_shock))
    headline["rumour_max_reach"] = int(rum["reach"].max()) if not rum.empty else None
    headline["free_rider_index_mean"] = _mean_or_none(res["free_rider_index"]) if not res.empty else None
    headline["ostracism_ratio_mean"] = _mean_or_none(ost["ratio"].astype(float)) if not ost.empty else None
    headline["first_shock_day"] = first_shock
    headline["parse_failures"] = (int((run.events["type"] == "parse_failure").sum())
                                  if not run.events.empty else 0)
    headline["unrated_utterances"] = run.unrated_utterances
    headline["cut_off_calls"] = _cut_off_calls(run_end(run_dir))
    shocks = _shock_outcomes(run)
    headline["shocks_failed"] = sum(not x["ok"] for x in shocks)

    summary = {"analyzer_version": ANALYZER_VERSION, "n_agents": len(run.agents),
               "shocks": shocks, "shock_targets": sorted(run.shock_targets),
               "shocked_cohort": sorted(run.shocked_cohort),
               "control_cohort": sorted(run.control_cohort),
               "excluded_agents": sorted(run.excluded_agents), "contagion": cont,
               "headline": headline}
    summary = _clean(summary)
    summary[CACHE_KEY] = {
        "inputs": inputs, "headline_keys": list(summary["headline"]),
        "warnings": [[path.relative_to(run_dir).as_posix(), line, reason] for path, line, reason in cut_short]}
    # `_clean` nulls every NaN and inf, so a non-finite number here is a bug: fail, not write it.
    _write_text_atomic(out_dir / "summary.json",
                       json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return summary


def _cut_off_calls(end: dict | None) -> int | None:
    """The simulation's model calls (retries included) that the provider cut off, at max_tokens,
    at the context window or by a refusal, as the run's run_end counts them (`cut_off`,
    `CallLog.cut_off`): 0 for a run_end without one; None (unknown) without a run_end (a killed
    run), or with a `cut_off` that is malformed."""
    if end is None:
        return None
    if "cut_off" not in end:
        return 0
    value = end["cut_off"]
    if not valid_cut_off(value):
        return None
    return sum(n for kind in CUT_OFF_KINDS for by in value.get(kind, {}).values() for n in by.values())


def config_sha(run_dir: str | Path) -> str:
    """The first 12 hex digits of the run's config digest (`config.saved_config_identity`, the
    notion `run --skip-completed` uses): its config.resolved.yaml read with today's defaults,
    without `seeds`, `runtime`, the model profiles a run does not use and `api_key_env`, so equal
    for every run of one condition of one config even across those and updates that add config
    fields, and different once anything else in the config is edited. A saved config that no
    longer validates is digested as written, without `seeds`. Empty if the file is missing or not
    YAML (or not a mapping)."""
    return _sha_of(saved_config_identity(run_dir))


def _sha_of(identity) -> str:
    return "" if identity is None else identity.digest[:12]


def run_status(run_dir: str | Path, saved: SavedConfig | None = None) -> dict:
    """`run_end_reason` and `ticks_completed` from the last line of the run's events.jsonl, read
    afresh (`sim.logging.run_end`), and its `config_sha` (from `saved`, the run's config read
    already, if given).

    The reason is `missing` when that line is not a complete run_end (the run was killed or is
    still going), `unreadable` when the file cannot be opened or the run_end has no reason.
    """
    try:
        with (Path(run_dir) / "events.jsonl").open("rb"):
            pass
    except OSError:
        end, reason = None, "unreadable"
    else:
        end = run_end(run_dir)
        reason = "missing" if end is None else end.get("reason")
        if not isinstance(reason, str) or not reason:
            reason = "unreadable"
    ticks = end.get("ticks_completed") if end is not None else None
    return {"run_end_reason": reason,
            "ticks_completed": ticks if isinstance(ticks, int) and not isinstance(ticks, bool) else None,
            "config_sha": config_sha(run_dir) if saved is None else _sha_of(saved.identity)}  # fmt: skip


def _run_start(events: Path) -> dict:
    """The first `run_start` record of an events.jsonl; lines that do not parse are passed over
    (summarising the run reports them), and {} if there is none or the file cannot be read.

    The run logs it on its first line, where the scan stops: only the file's first buffer is read.
    """
    try:
        with events.open("rb") as fh:
            for raw in fh:
                try:
                    record = json.loads(raw)
                except (ValueError, RecursionError):
                    continue
                if isinstance(record, dict) and record.get("type") == "run_start":
                    return record
    except OSError:
        pass
    return {}


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_warning(w) -> bool:
    return (isinstance(w, list) and len(w) == 3 and isinstance(w[0], str) and _is_int(w[1])
            and isinstance(w[2], str))


def _is_fingerprint(inputs) -> bool:
    return isinstance(inputs, dict) and all(
        isinstance(k, str) and (v is None or (isinstance(v, list) and len(v) == 2 and all(_is_int(x) for x in v)))
        for k, v in inputs.items())  # fmt: skip


def _reusable(cached: dict, run_dir: Path) -> bool:
    """Whether a summary.json read back may stand for the run as its files are now: written by
    this ANALYZER_VERSION, with a well-formed `cache` whose `inputs` equal the run's
    `input_fingerprint`, and with every metrics table present."""
    headline, cache = cached.get("headline"), cached.get(CACHE_KEY)
    if cached.get("analyzer_version") != ANALYZER_VERSION or not isinstance(headline, dict):
        return False
    if not isinstance(cache, dict):
        return False
    inputs, keys, warnings = cache.get("inputs"), cache.get("headline_keys"), cache.get("warnings")
    if not (_is_fingerprint(inputs) and isinstance(keys, list) and all(isinstance(k, str) for k in keys)
            and len(keys) == len(headline) and set(keys) == set(headline)
            and isinstance(warnings, list) and all(_is_warning(w) for w in warnings)):
        return False
    if inputs != input_fingerprint(run_dir):
        return False
    return all((run_dir / "metrics" / f"{name}.csv").is_file() for name in METRIC_TABLES)


def _reused_summary(run_dir: Path) -> dict | None:
    """The run's cached summary when `_reusable`, its headline in the order `summarize_run`
    returns it; else None. Anything that goes wrong while checking means None (recompute)."""
    try:
        sj = run_dir / "metrics" / "summary.json"
        if not sj.exists():
            return None
        cached = _read_cached_summary(sj)
        if cached is None or not _reusable(cached, run_dir):
            return None
        return {**cached, "headline": {k: cached["headline"][k] for k in cached[CACHE_KEY]["headline_keys"]}}
    except Exception:  # noqa: BLE001 - a cache that cannot be checked is not used
        return None


def _cached_or_new_summary(run_dir: Path, force: bool) -> dict:
    """The run's cached summary (`_reused_summary`), its cut-short warnings printed again as
    reading the files would; with `force`, or when there is none, `summarize_run`."""
    cached = None if force else _reused_summary(run_dir)
    if cached is None:
        return summarize_run(run_dir)
    for name, line, reason in cached[CACHE_KEY]["warnings"]:
        print(cut_short_warning(run_dir / name, line, reason), file=sys.stderr)
    return cached


def summarize_experiment(exp_dir: str | Path, *, force: bool = False) -> pd.DataFrame:
    """One row per run below `exp_dir`, written to `summary.csv`.

    Rows lead with `experiment` (logged in `run_start`, else the run directory's grand-parent
    name, else empty) and `run` (the run directory relative to `exp_dir`, POSIX), then
    `condition`, `seed`, the headline keys and `RUN_COLUMNS`: `run_end_reason`,
    `ticks_completed` and `config_sha` (`run_status`) and `error`. They are sorted by
    experiment, condition, seed, run.

    Unless `force` is set, a run's `metrics/summary.json` is reused when its key matches: its
    `analyzer_version` is ANALYZER_VERSION, its `cache.inputs` equals the run's
    `input_fingerprint` (size and mtime_ns of each of INPUT_FILES and graph snapshots, none
    added or removed), and every metrics table (METRIC_TABLES) is present. Otherwise (missing,
    unreadable or malformed, as is a summary.json written before the record existed) the run is
    summarised again.
    Reused or not, the row is the same. A run that cannot be summarised (a log line that does not parse,
    say) still gets a row: its condition and seed as far as known, empty headline values and
    the exception in `error` ("<type>: <message>"; empty for the other runs). The other runs
    are summarised as usual and summary.csv is always written.
    """
    exp_dir = Path(exp_dir).resolve()  # so `.` and `..` still give real directory names
    rows = []
    planned: dict[str, list[int] | None] = {}
    for ev in sorted(exp_dir.rglob("events.jsonl")):
        run_dir = ev.parent
        error, headline = "", {}
        try:
            headline = _cached_or_new_summary(run_dir, force)["headline"]
        except Exception as e:  # noqa: BLE001 - this run's row says why; the others go on
            error = f"{type(e).__name__}: {e}"
        start = _run_start(ev)
        condition = start.get("condition", run_dir.parent.name)
        seed = start.get("seed")
        if not _is_int(seed):  # missing, or logged as something else: the directory's number
            tail = run_dir.name.replace("seed_", "")
            seed = int(tail) if tail.isdigit() else seed
        rel = run_dir.relative_to(exp_dir)
        saved = read_saved_config(run_dir)  # read once: config_sha and the planned seeds
        planned[rel.as_posix()] = saved.seeds
        experiment = start.get("experiment")
        if not isinstance(experiment, str) or not experiment:
            # Runner layout `<out>/<experiment>/<condition>/seed_<n>`; no name when the run sits
            # too shallow for a grand-parent inside the analysed directory.
            experiment = run_dir.parent.parent.name if len(rel.parts) >= 2 else ""
        rows.append({"experiment": experiment, "run": rel.as_posix(), "condition": condition,
                     "seed": seed, **headline, **run_status(run_dir, saved), "error": error})
    rows.sort(key=lambda r: (r["experiment"], str(r["condition"]),
                             (r["seed"] is None, r["seed"] if isinstance(r["seed"], int) else 0),
                             r["run"]))
    # Headline keys in order of first appearance over the sorted rows, as the frame built from
    # those rows always had them.
    fixed = {*LEAD_COLUMNS, *RUN_COLUMNS}
    headline_keys = list(dict.fromkeys(k for r in rows for k in r if k not in fixed))
    columns = [*LEAD_COLUMNS, *headline_keys, *RUN_COLUMNS]
    df = pd.DataFrame(rows, columns=columns)
    # A headline count stays a whole number whatever the other rows hold: a failed row's empty
    # values, or a key another run leaves out or null (no graph snapshots, no rumour), must not
    # turn the others' ints into floats.
    for key in [*headline_keys, "ticks_completed"]:
        values = [r[key] for r in rows if not r["error"] and r.get(key) is not None]
        if key == "ticks_completed" or (values and all(_is_int(v) for v in values)):
            df[key] = df[key].astype("Int64")
    df.to_csv(exp_dir / "summary.csv", index=False)
    # Not a column: the `seeds` each run's config.resolved.yaml names (None when it is missing,
    # unreadable or invalid), by `run`, for `experiment_warnings`.
    df.attrs[PLANNED_SEEDS] = _PlannedSeeds(planned)
    return df


def _clipped(items: list[str]) -> str:
    shown = items[:LISTED_RUNS]
    return ", ".join(shown + ([f"+{len(items) - len(shown)} more"] if len(items) > len(shown) else []))


def _seed_of(v) -> int | None:
    """A `seed` cell of the summary frame as an int, or None: a column with a missing seed holds
    floats, and a run_start may log anything (a string, a bool, a list is no seed)."""
    if isinstance(v, (bool, np.bool_)):
        return None
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)) and math.isfinite(v) and float(v).is_integer():
        return int(v)
    return None


def _missing_seeds(planned: dict, runs: list[str], seeds) -> tuple[list[int], list[int]] | None:
    """For one condition's runs (`run` paths) and their seeds: the seeds named in the union of
    their saved configs' `seeds` (`planned`, by run; None for a config left out) with no run, and
    that union; None if none is missing."""
    union: set[int] = set()
    for run in runs:
        union.update(planned.get(run) or [])
    missing = sorted(union - {s for s in map(_seed_of, seeds) if s is not None})
    return (missing, sorted(union)) if missing else None


def experiment_warnings(df: pd.DataFrame, exp_dir: str | Path | None = None) -> list[str]:
    """The `warning:` lines for a `summarize_experiment` frame: one per run that could not be
    summarised; one counting the runs whose `run_end_reason` is not `completed`, by reason (runs
    listed, clipped); one per condition whose runs come from more than one config; and one per
    condition with no run for some seed named in its runs' saved configs (the union of the
    `seeds` in their config.resolved.yaml, which `--seed` runs record in full; missing,
    unreadable or invalid files left out).

    The saved seeds are those `summarize_experiment` recorded in the frame's `attrs`; for a frame
    without them (built otherwise), they are read below `exp_dir` if it is given (the directory
    the frame's `run` paths are relative to), and the check is skipped if it is not.

    A condition with no run at all cannot be noticed: factors are not in the resolved configs.
    Seeds cut from a config after some of its runs completed are still reported as missing:
    `run --skip-completed` leaves those runs' config.resolved.yaml as written, naming the old
    seeds, so the warning fires even when the experiment is complete for the config as it is now."""
    lines = [f"warning: run {r['run']} could not be summarised: {r['error']}"
             for r in df.to_dict("records") if r["error"]]  # fmt: skip
    unfinished = df[df["run_end_reason"] != "completed"]
    if len(unfinished):
        by_reason = unfinished.groupby("run_end_reason", sort=True)["run"]
        parts = [f"{len(runs)} {reason} ({_clipped(list(runs))})" for reason, runs in by_reason]
        lines.append(f"warning: {len(unfinished)} of {len(df)} runs did not complete: {', '.join(parts)}")
    planned = df.attrs.get(PLANNED_SEEDS)
    if planned is None and exp_dir is not None:
        planned = {run: saved_config_seeds(Path(exp_dir) / run) for run in df["run"]}
    several = df["experiment"].nunique() > 1
    for (experiment, condition), group in df.groupby(["experiment", "condition"], sort=True):
        name = f"{experiment}/{condition}" if several else condition
        distinct = list(dict.fromkeys(x for x in group["config_sha"] if x))
        if len(distinct) > 1:
            lines.append(f"warning: condition {name} has runs from {len(distinct)} different configs "
                         f"(config_sha {', '.join(distinct)}); rerun or move the stale runs")
        gap = _missing_seeds(planned, list(group["run"]), group["seed"]) if planned is not None else None
        if gap is not None:
            lines.append(f"warning: condition {name}: no run for seed(s) {gap[0]} named in its runs' saved "
                         f"configs (seeds {gap[1]})")
    return lines
