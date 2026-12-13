"""Run-level and experiment-level metric summaries."""

from __future__ import annotations

import contextlib
import json
import math
import os
import uuid
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from . import dynamics as dyn
from .load import RunData, load_run, read_jsonl
from .network import network_metrics

# Bump when summary.json's content changes, so cached summaries are recomputed.
ANALYZER_VERSION = 5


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
    run = load_run(run_dir)
    out_dir = run_dir / "metrics"
    out_dir.mkdir(exist_ok=True)

    shock_days = [int(e["day"]) for e in run.shock_events]
    first_shock = min(shock_days) if shock_days else None

    net = _network_frame(run)
    blame = dyn.blame_concentration(run.tone, run.agents or None)
    ost = (dyn.ostracism_index(run.events, first_shock) if first_shock is not None
           else dyn.ostracism_index(pd.DataFrame(), 1))
    cont = dyn.emotional_contagion(run.measures, run.tone)
    rates = dyn.conflict_support_rates(run.tone)
    rum = dyn.rumour_reach(run.tone, run.events)
    belief = dyn.belief_convergence(run.attitudes, run.structure_groups)
    res = dyn.resource_behaviour(run.resources, run.agents)
    traj = dyn.psychometric_trajectories(run.measures, run.shocked_cohort, run.control_cohort)

    blame_df = pd.DataFrame([{"agent_id": a, "blame_count": c} for a, c in blame["per_agent"].items()],
                            columns=["agent_id", "blame_count"])
    for name, df in (("network", net), ("blame", blame_df), ("ostracism", ost),
                     ("contagion", pd.DataFrame([cont])), ("conflict_support", rates),
                     ("rumour_reach", rum), ("belief_convergence", belief),
                     ("resource_behaviour", res), ("trajectories", traj)):
        df.to_csv(out_dir / f"{name}.csv", index=False)

    headline: dict = {}
    if not net.empty:
        for tag, row in (("first", net.iloc[0]), ("last", net.iloc[-1])):
            for k, v in row.items():
                if k != "day":
                    headline[f"net_{tag}_{k}"] = v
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
    shocks = _shock_outcomes(run)
    headline["shocks_failed"] = sum(not x["ok"] for x in shocks)

    summary = {"analyzer_version": ANALYZER_VERSION, "n_agents": len(run.agents),
               "shocks": shocks, "shock_targets": sorted(run.shock_targets),
               "shocked_cohort": sorted(run.shocked_cohort),
               "control_cohort": sorted(run.control_cohort),
               "excluded_agents": sorted(run.excluded_agents), "contagion": cont,
               "headline": headline}
    summary = _clean(summary)
    # `_clean` nulls every NaN and inf, so a non-finite number here is a bug: fail, not write it.
    _write_text_atomic(out_dir / "summary.json",
                       json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return summary


def summarize_experiment(exp_dir: str | Path, *, force: bool = False) -> pd.DataFrame:
    """One row per run below `exp_dir`, written to `summary.csv`.

    Rows lead with `experiment` (logged in `run_start`, else the run directory's grand-parent
    name, else empty) and `run` (the run directory relative to `exp_dir`, POSIX), then
    `condition`, `seed` and the headline keys; they are sorted by experiment, condition, seed, run.

    A run's `metrics/summary.json` is reused unless it is missing, unreadable, older than the
    run's `events.jsonl`, written by another `ANALYZER_VERSION`, or `force` is set; then the
    run is summarised again.
    """
    exp_dir = Path(exp_dir).resolve()  # so `.` and `..` still give real directory names
    rows = []
    for ev in sorted(exp_dir.rglob("events.jsonl")):
        run_dir = ev.parent
        sj = run_dir / "metrics" / "summary.json"
        summary = None
        if not force and sj.exists() and sj.stat().st_mtime >= ev.stat().st_mtime:
            cached = _read_cached_summary(sj)
            if (cached is not None and cached.get("analyzer_version") == ANALYZER_VERSION
                    and isinstance(cached.get("headline"), dict)):
                summary = cached
        if summary is None:
            summary = summarize_run(run_dir)
        start = next((r for r in read_jsonl(ev) if r.get("type") == "run_start"), {})
        condition = start.get("condition", run_dir.parent.name)
        seed = start.get("seed")
        if seed is None:
            tail = run_dir.name.replace("seed_", "")
            seed = int(tail) if tail.isdigit() else None
        rel = run_dir.relative_to(exp_dir)
        experiment = start.get("experiment")
        if not isinstance(experiment, str) or not experiment:
            # Runner layout `<out>/<experiment>/<condition>/seed_<n>`; no name when the run sits
            # too shallow for a grand-parent inside the analysed directory.
            experiment = run_dir.parent.parent.name if len(rel.parts) >= 2 else ""
        rows.append({"experiment": experiment, "run": rel.as_posix(), "condition": condition,
                     "seed": seed, **summary["headline"]})
    rows.sort(key=lambda r: (r["experiment"], str(r["condition"]),
                             (r["seed"] is None, r["seed"] if isinstance(r["seed"], int) else 0),
                             r["run"]))
    df = pd.DataFrame(rows, columns=["experiment", "run", "condition", "seed"] if not rows else None)
    df.to_csv(exp_dir / "summary.csv", index=False)
    return df
