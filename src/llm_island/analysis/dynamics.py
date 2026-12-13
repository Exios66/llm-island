"""Group-dynamics metrics computed from long-format run frames."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

SUPPORT_LABELS = {"supportive", "warm"}


# -- small helpers ---------------------------------------------------------


def gini(values) -> float:
    v = np.sort(np.asarray(list(values), dtype=float))
    n = v.size
    if n == 0 or v.sum() <= 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2 * (idx * v).sum()) / (n * v.sum()) - (n + 1) / n)


def _pearson(x, y) -> float | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _listeners(v) -> list[str]:
    return list(v) if isinstance(v, (list, tuple, np.ndarray)) else []


def _truthy(v) -> bool:
    return bool(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else False


def _is_set(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v)) and v != ""


def _tone_agents(tone_df: pd.DataFrame) -> set[str]:
    agents: set[str] = set()
    for _, r in tone_df.iterrows():
        agents.add(r["speaker_id"])
        agents.update(_listeners(r["listeners"]))
        for c in ("blame", "gossip_about"):
            if _is_set(r[c]):
                agents.add(r[c])
    return agents


def _conversations(events_df: pd.DataFrame) -> list[dict]:
    if events_df.empty or "type" not in events_df:
        return []
    return events_df[events_df["type"] == "conversation"].to_dict("records")


def _event_days(events_df: pd.DataFrame) -> list[int]:
    if events_df.empty or "day" not in events_df:
        return []
    return sorted(int(d) for d in events_df["day"].dropna().unique())


# -- blame / ostracism -----------------------------------------------------


def blame_concentration(tone_df: pd.DataFrame, agents: list[str] | None = None) -> dict:
    """Per-agent blame in-counts and their Gini (zeros included for all agents).

    A row counts against an agent if it names them in ``blame`` (any valence) or
    names them in ``gossip_about`` while the valence is negative.
    """
    counts = {a: 0 for a in (agents if agents is not None else sorted(_tone_agents(tone_df)))}
    for _, r in tone_df.iterrows():
        hit = set()
        if _is_set(r["blame"]):
            hit.add(r["blame"])
        if _is_set(r["gossip_about"]) and r["valence"] is not None and r["valence"] < 0:
            hit.add(r["gossip_about"])
        for a in hit:
            counts[a] = counts.get(a, 0) + 1
    return {"per_agent": counts, "gini": gini(counts.values())}


def ostracism_index(events_df: pd.DataFrame, day_split: int) -> pd.DataFrame:
    """Daily mean of conversations someone else initiated, before vs from day_split."""
    convs = _conversations(events_df)
    days = _event_days(events_df)
    before_days = [d for d in days if d < day_split]
    after_days = [d for d in days if d >= day_split]
    agents: set[str] = set()
    if not events_df.empty and "locations" in events_df:
        for loc in events_df["locations"].dropna():
            agents.update(loc)
    incoming: dict[tuple[str, int], int] = {}
    for c in convs:
        agents.update(c["participant_ids"])
        utts = c.get("utterances") or []
        first = utts[0]["speaker_id"] if utts else None
        for a in c["participant_ids"]:
            if a != first:
                incoming[(a, int(c["day"]))] = incoming.get((a, int(c["day"])), 0) + 1
    rows = []
    for a in sorted(agents):
        b = sum(incoming.get((a, d), 0) for d in before_days) / len(before_days) if before_days else 0.0
        f = sum(incoming.get((a, d), 0) for d in after_days) / len(after_days) if after_days else 0.0
        rows.append({"agent_id": a, "before": b, "after": f, "ratio": (f / b) if b > 0 else None})
    return pd.DataFrame(rows, columns=["agent_id", "before", "after", "ratio"])


# -- emotional contagion ---------------------------------------------------


def emotional_contagion(measures_df: pd.DataFrame, tone_df: pd.DataFrame,
                        n_perm: int = 200, seed: int = 0) -> dict:
    """Lagged coupling of an agent's next-day change in negative affect with partner affect."""
    result = {"r": None, "null_mean": None, "p": None, "n_pairs": 0}
    if measures_df.empty or tone_df.empty:
        return result
    na = measures_df[(measures_df["instrument"] == "esm_affect")
                     & (measures_df["score_name"] == "negative_affect")]
    affect = na.groupby(["agent_id", "day"])["value"].mean().to_dict()
    partners: dict[tuple[str, int], set[str]] = {}
    for _, grp in tone_df.groupby(["conversation_id", "day"]):
        people = set(grp["speaker_id"])
        for ls in grp["listeners"]:
            people.update(_listeners(ls))
        for a in people:
            partners.setdefault((a, int(grp["day"].iloc[0])), set()).update(people - {a})
    xs, ys, ds = [], [], []
    for (a, d), ps in sorted(partners.items()):
        vals = [affect[(p, d)] for p in ps if (p, d) in affect]
        if not vals or (a, d) not in affect or (a, d + 1) not in affect:
            continue
        xs.append(float(np.mean(vals)) - affect[(a, d)])
        ys.append(affect[(a, d + 1)] - affect[(a, d)])
        ds.append(d)
    result["n_pairs"] = len(xs)
    r = _pearson(xs, ys)
    if r is None:
        return result
    rng = np.random.default_rng(seed)
    xs, ys, ds = np.array(xs), np.array(ys), np.array(ds)
    null = np.empty(n_perm)
    for k in range(n_perm):
        xp = xs.copy()
        for d in np.unique(ds):
            idx = np.where(ds == d)[0]
            xp[idx] = xs[rng.permutation(idx)]
        rk = _pearson(xp, ys)
        null[k] = rk if rk is not None else 0.0
    result.update(r=r, null_mean=float(null.mean()), p=float(((null >= r).sum() + 1) / (n_perm + 1)))
    return result


# -- conflict / support ----------------------------------------------------


def _dyad_sequences(tone_df: pd.DataFrame) -> list[list[float]]:
    seqs: dict[tuple[str, str], list[float]] = {}
    ordered = tone_df.sort_values(["tick", "conversation_id", "turn"], kind="stable")
    for _, r in ordered.iterrows():
        if r["valence"] is None or (isinstance(r["valence"], float) and math.isnan(r["valence"])):
            continue
        for l in _listeners(r["listeners"]):
            seqs.setdefault((r["speaker_id"], l), []).append(float(r["valence"]))
    return list(seqs.values())


def dyadic_escalation(tone_df: pd.DataFrame) -> float | None:
    """Pooled lag-1 autocorrelation of valence within ordered (speaker, listener) dyads."""
    if tone_df.empty:
        return None
    pairs = [(s[i], s[i + 1]) for s in _dyad_sequences(tone_df) for i in range(len(s) - 1)]
    if not pairs:
        return None
    a = np.array(pairs)
    return _pearson(a[:, 0], a[:, 1])


def _rates(df: pd.DataFrame) -> dict:
    n = len(df)
    hostile = (df["valence"].astype(float) < 0).sum()
    supportive = sum(1 for _, r in df.iterrows()
                     if r["label"] in SUPPORT_LABELS or _truthy(r["support_offer"]))
    return {"n_utterances": n, "hostile_rate": hostile / n if n else None,
            "supportive_rate": supportive / n if n else None,
            "escalation": dyadic_escalation(df)}


def conflict_support_rates(tone_df: pd.DataFrame) -> pd.DataFrame:
    cols = ["day", "location_id", "n_utterances", "hostile_rate", "supportive_rate", "escalation"]
    rows = []
    if not tone_df.empty:
        for day, g in tone_df.groupby("day"):
            rows.append({"day": int(day), "location_id": "ALL", **_rates(g)})
            for loc, gl in g.groupby("location_id"):
                rows.append({"day": int(day), "location_id": loc, **_rates(gl)})
    return pd.DataFrame(rows, columns=cols)


# -- rumours ---------------------------------------------------------------


def rumour_reach(tone_df: pd.DataFrame, events_df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative distinct agents (speakers, listeners, seeded targets) per rumour per day."""
    cols = ["rumour_id", "day", "reach"]
    seeds: dict[str, tuple[int, set[str]]] = {}
    if not events_df.empty and "shock_type" in events_df:
        for e in events_df[events_df["type"] == "shock"].to_dict("records"):
            if e.get("shock_type") == "rumour":
                rid = (e.get("details") or {}).get("id")
                if rid:
                    seeds[rid] = (int(e["day"]), set(e.get("targets") or []))
    touched: dict[str, dict[int, set[str]]] = {}
    for _, r in tone_df.iterrows():
        for rid in (r["rumour_ids"] if isinstance(r["rumour_ids"], (list, tuple)) else []):
            s = touched.setdefault(rid, {}).setdefault(int(r["day"]), set())
            s.add(r["speaker_id"])
            s.update(_listeners(r["listeners"]))
    all_days = sorted(set(_event_days(events_df))
                      | (set(int(d) for d in tone_df["day"].dropna()) if not tone_df.empty else set()))
    rows = []
    for rid in sorted(set(seeds) | set(touched)):
        start_candidates = list(touched.get(rid, {})) + ([seeds[rid][0]] if rid in seeds else [])
        start = min(start_candidates)
        seen: set[str] = set()
        for d in [x for x in all_days if x >= start]:
            if rid in seeds and seeds[rid][0] <= d:
                seen |= seeds[rid][1]
            seen |= touched.get(rid, {}).get(d, set())
            rows.append({"rumour_id": rid, "day": d, "reach": len(seen)})
    return pd.DataFrame(rows, columns=cols)


# -- beliefs ---------------------------------------------------------------


def belief_convergence(attitudes_df: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    """Per probe per day: overall variance plus within/between-group variance per group kind.

    Kinds are the key prefix before ":" (household, workplace, club, ...), so each
    statistic is computed over one partition only. Groups with under two respondents
    are skipped; variances use ddof=0.
    """
    kinds = sorted({k.split(":", 1)[0] for k in groups})
    cols = ["probe_id", "day", "n", "variance"]
    for k in kinds:
        cols += [f"within_var_{k}", f"between_var_{k}"]
    rows = []
    if not attitudes_df.empty:
        df = attitudes_df.dropna(subset=["value"]).sort_values("tick")
        df = df.groupby(["probe_id", "day", "agent_id"], as_index=False).last()
        for (probe, day), g in df.groupby(["probe_id", "day"]):
            vals = dict(zip(g["agent_id"], g["value"].astype(float)))
            row = {"probe_id": probe, "day": int(day), "n": len(vals),
                   "variance": float(np.var(list(vals.values())))}
            for kind in kinds:
                within, means = [], []
                for key, members in groups.items():
                    if key.split(":", 1)[0] != kind:
                        continue
                    v = [vals[m] for m in members if m in vals]
                    if len(v) >= 2:
                        within.append(float(np.var(v)))
                        means.append(float(np.mean(v)))
                row[f"within_var_{kind}"] = float(np.mean(within)) if within else None
                row[f"between_var_{kind}"] = float(np.var(means)) if len(means) >= 2 else None
            rows.append(row)
    return pd.DataFrame(rows, columns=cols)


# -- resources / psychometrics ---------------------------------------------


def resource_behaviour(resources_df: pd.DataFrame, agents: list[str] | None = None) -> pd.DataFrame:
    cols = ["agent_id", "taken", "contributed", "free_rider_index", "secret_takes", "forced_takes"]
    ledger = resources_df[resources_df["type"] == "ledger"] if "type" in resources_df and not resources_df.empty else resources_df
    forced_mask = (ledger["forced"].fillna(False).astype(bool) if "forced" in ledger and not ledger.empty
                   else pd.Series(False, index=ledger.index))
    forced = ledger[forced_mask]
    ledger = ledger[~forced_mask]  # shock-forced rows are not agent behaviour
    ids = set(agents or [])
    if not ledger.empty:
        ids |= set(ledger["agent_id"])
    rows = []
    for a in sorted(ids):
        g = ledger[ledger["agent_id"] == a] if not ledger.empty else ledger
        took = g[g["op"] == "take"] if not g.empty else g
        taken = float(took["amount"].sum()) if not took.empty else 0.0
        contributed = float(g[g["op"] == "contribute"]["amount"].sum()) if not g.empty else 0.0
        total = taken + contributed
        rows.append({"agent_id": a, "taken": taken, "contributed": contributed,
                     "free_rider_index": taken / total if total > 0 else None,
                     "secret_takes": int(took["secret"].astype(bool).sum()) if not took.empty else 0,
                     "forced_takes": int((forced["agent_id"] == a).sum()) if not forced.empty else 0})
    return pd.DataFrame(rows, columns=cols)


def psychometric_trajectories(measures_df: pd.DataFrame, shock_targets: set[str]) -> pd.DataFrame:
    cols = ["day", "instrument", "score_name", "cohort", "mean", "sd", "n"]
    if measures_df.empty:
        return pd.DataFrame(columns=cols)
    df = measures_df[(measures_df["level"] == "individual")
                     & ~((measures_df["instrument"] == "esm_affect")
                         & (measures_df["score_name"] == "total"))].copy()
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["cohort"] = np.where(df["agent_id"].isin(shock_targets), "shocked", "control")
    out = (df.groupby(["day", "instrument", "score_name", "cohort"])["value"]
           .agg(["mean", "std", "count"]).reset_index()
           .rename(columns={"std": "sd", "count": "n"}))
    return out[cols]
