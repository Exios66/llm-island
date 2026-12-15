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
    """Pearson r (as np.corrcoef: clipped to [-1, 1]), None for fewer than three values or none
    varying. Computed elementwise, without BLAS, whose sums split by thread count and CPU."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    xc, yc = x - x.mean(), y - y.mean()
    return float(np.clip((xc * yc).sum() / np.sqrt((xc * xc).sum() * (yc * yc).sum()), -1.0, 1.0))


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


def _group_rows(tone_df: pd.DataFrame, keys: str | list[str]) -> list[tuple[object, np.ndarray]]:
    """Each group of `tone_df.groupby(keys)`, in its order (missing keys left out, as groupby
    does), as (key, the group's row positions in ascending order)."""
    grouped = tone_df.groupby(keys)
    codes = grouped.ngroup().to_numpy(dtype=float)  # NaN for a row with a missing key
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    bounds = np.searchsorted(sorted_codes, np.arange(grouped.ngroups + 1))
    return [(key, order[bounds[i]:bounds[i + 1]]) for i, key in enumerate(grouped.size().index)]


# -- blame / ostracism -----------------------------------------------------


def blame_concentration(tone_df: pd.DataFrame, agents: list[str] | None = None) -> dict:
    """Per-agent blame in-counts and their Gini (zeros included for all agents); the Gini is
    None when nobody was blamed (no rows, or none naming anyone): 0 would read as blame spread
    evenly.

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
    return {"per_agent": counts, "gini": gini(counts.values()) if sum(counts.values()) > 0 else None}


def ostracism_index(events_df: pd.DataFrame, day_split: int) -> pd.DataFrame:
    """Conversations others started with an agent per chance to be approached, before vs after.

    For days before `day_split` and from it: incoming = conversations the agent took part in
    but did not open (first speaker; a conversation without utterances is not counted);
    opportunities = ticks at which the agent shared a
    location with at least one other agent (from the per-tick `locations` events). `before`
    and `after` are incoming / opportunities (None without opportunities); `ratio` is
    after / before (None unless before > 0). Below 1 means being approached less often
    than before, given the same chance of being found.
    """
    cols = ["agent_id", "before", "after", "ratio", "incoming_before", "incoming_after",
            "opportunities_before", "opportunities_after"]
    agents: set[str] = set()
    chances: dict[tuple[str, bool], int] = {}
    if not events_df.empty and "locations" in events_df:
        ticks = events_df[events_df["type"] == "tick"] if "type" in events_df else events_df
        for _, row in ticks.iterrows():
            locs = row["locations"]
            if not isinstance(locs, dict):
                continue
            agents.update(locs)
            here: dict[str, int] = {}
            for loc in locs.values():
                here[loc] = here.get(loc, 0) + 1
            after = int(row["day"]) >= day_split
            for a, loc in locs.items():
                if here[loc] > 1:
                    chances[(a, after)] = chances.get((a, after), 0) + 1
    incoming: dict[tuple[str, bool], int] = {}
    for c in _conversations(events_df):
        agents.update(c["participant_ids"])
        utts = c.get("utterances") or []
        if not utts:  # nobody spoke, so nobody was approached
            continue
        first = utts[0]["speaker_id"]
        after = int(c["day"]) >= day_split
        for a in c["participant_ids"]:
            if a != first:
                incoming[(a, after)] = incoming.get((a, after), 0) + 1
    rows = []
    for a in sorted(agents):
        rate = {}
        for after in (False, True):
            n = chances.get((a, after), 0)
            rate[after] = incoming.get((a, after), 0) / n if n else None
        b, f = rate[False], rate[True]
        rows.append({"agent_id": a, "before": b, "after": f,
                     "ratio": f / b if b and f is not None else None,
                     "incoming_before": incoming.get((a, False), 0),
                     "incoming_after": incoming.get((a, True), 0),
                     "opportunities_before": chances.get((a, False), 0),
                     "opportunities_after": chances.get((a, True), 0)})
    return pd.DataFrame(rows, columns=cols)


# -- emotional contagion ---------------------------------------------------


def _residualise(v: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Residuals of each row of `v` after OLS on [1, z] (works on 1-D or 2-D `v`): v - mean(v)
    - b (z - mean(z)), b = cov(v, z) / var(z), and b = 0 for a z constant up to rounding:
    sqrt(sum((z - mean(z))^2)) <= n eps max|z|, as the pinv cutoff used before (relative to the
    largest singular value) treated it, so no slope is fitted to rounding noise.

    Closed form, elementwise: a matrix product would go through BLAS, whose sums split with the
    number of threads (and the CPU), changing the last digits from one process to the next.
    """
    zc = z - z.mean()
    vc = v - v.mean(axis=-1, keepdims=True)
    szz = (zc * zc).sum()
    if math.sqrt(szz) <= z.size * np.finfo(float).eps * np.abs(z).max():
        return vc
    return vc - ((vc * zc).sum(axis=-1, keepdims=True) / szz) * zc


def _row_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson r of each row of `a` with the vector `b`; nan where a row has no variance."""
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean()
    den = np.sqrt((a * a).sum(axis=-1) * (b * b).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-12, (a * b).sum(axis=-1) / np.where(den > 0, den, 1), np.nan)


def emotional_contagion(measures_df: pd.DataFrame, tone_df: pd.DataFrame,
                        n_perm: int = 1000, seed: int = 0) -> dict:
    """Does an agent's next-day negative affect follow that of the people they talked with?

    One row per (agent, day d) with conversation partners on day d: own(d), own(d+1) and
    partner(d), the mean negative affect of the partners measured that day. The statistic
    is the partial correlation of own(d+1) with partner(d) controlling for own(d) (both
    residualised on own(d) by OLS, then Pearson r). Null: every agent's own series is kept;
    each row's partner mean is replaced by the mean affect of an equally sized random set of
    agents measured that day who were not its partners (all of them if fewer; the observed
    value if none). p = (1 + #(|r_null| >= |r|)) / (1 + n_perm). `r` is None with fewer than
    four rows or no residual variance.
    """
    result = {"r": None, "null_mean": None, "p": None, "n_pairs": 0}
    if measures_df.empty or tone_df.empty:
        return result
    na = measures_df[(measures_df["instrument"] == "esm_affect")
                     & (measures_df["score_name"] == "negative_affect")]
    affect = na.groupby(["agent_id", "day"])["value"].mean().to_dict()
    by_day: dict[int, dict[str, float]] = {}
    for (a, d), v in affect.items():
        by_day.setdefault(int(d), {})[a] = float(v)
    partners: dict[tuple[str, int], set[str]] = {}
    # Per conversation and day (rows read by position, column-wise: no frame per group).
    speakers, listeners, days = tone_df["speaker_id"].tolist(), tone_df["listeners"].tolist(), tone_df["day"].tolist()
    for _, pos in _group_rows(tone_df, ["conversation_id", "day"]):
        people = {speakers[i] for i in pos}
        for i in pos:
            people.update(_listeners(listeners[i]))
        for a in people:
            partners.setdefault((a, int(days[pos[0]])), set()).update(people - {a})
    xs, ys, zs, pools, sizes = [], [], [], [], []
    for (a, d), ps in sorted(partners.items()):
        today = by_day.get(d, {})
        vals = [today[p] for p in sorted(ps) if p in today]
        if not vals or a not in today or (a, d + 1) not in affect:
            continue
        xs.append(float(np.mean(vals)))
        ys.append(float(affect[(a, d + 1)]))
        zs.append(today[a])
        pools.append(np.array([v for o, v in sorted(today.items()) if o != a and o not in ps]))
        sizes.append(len(vals))
    result["n_pairs"] = len(xs)
    if len(xs) < 4:
        return result
    x, y, z = np.array(xs), np.array(ys), np.array(zs)
    ry = _residualise(y, z)
    r = float(_row_corr(_residualise(x, z)[None, :], ry)[0])
    if not math.isfinite(r):
        return result
    rng = np.random.default_rng(seed)
    null_x = np.empty((n_perm, len(xs)))
    for i, (pool, k) in enumerate(zip(pools, sizes)):
        if pool.size == 0:
            null_x[:, i] = x[i]
            continue
        k = min(k, pool.size)
        picks = np.argsort(rng.random((n_perm, pool.size)), axis=1)[:, :k]
        null_x[:, i] = pool[picks].mean(axis=1)
    null = np.nan_to_num(_row_corr(_residualise(null_x, z), ry), nan=0.0)
    p = (1 + int((np.abs(null) >= abs(r) - 1e-12).sum())) / (1 + n_perm)
    result.update(r=r, null_mean=float(null.mean()), p=float(p))
    return result


# -- conflict / support ----------------------------------------------------


def _escalation_of(speakers, listeners, valences) -> float | None:
    """Pooled lag-1 autocorrelation of valence within each (speaker, listener) dyad, over
    utterances given in (tick, conversation, turn) order; an utterance without valence is left out."""
    seqs: dict[tuple[str, str], list[float]] = {}
    for speaker, heard, valence in zip(speakers, listeners, valences, strict=True):
        if valence is None or (isinstance(valence, float) and math.isnan(valence)):
            continue
        for l in _listeners(heard):
            seqs.setdefault((speaker, l), []).append(float(valence))
    pairs = [(s[i], s[i + 1]) for s in seqs.values() for i in range(len(s) - 1)]
    if not pairs:
        return None
    a = np.array(pairs)
    return _pearson(a[:, 0], a[:, 1])


_UTTERANCE_ORDER = ["tick", "conversation_id", "turn"]


def dyadic_escalation(tone_df: pd.DataFrame) -> float | None:
    """Pooled lag-1 autocorrelation of valence within ordered (speaker, listener) dyads."""
    if tone_df.empty:
        return None
    ordered = tone_df.sort_values(_UTTERANCE_ORDER, kind="stable")
    # Column-wise rather than iterrows (a Series per row): the same values, many times faster.
    return _escalation_of(ordered["speaker_id"], ordered["listeners"], ordered["valence"])


def conflict_support_rates(tone_df: pd.DataFrame) -> pd.DataFrame:
    """Per day, over all its utterances (location_id `ALL`) and per location (sorted): their
    count, the shares labelled hostile, with negative valence and warm/supportive or offering
    help, and the dyadic escalation (`dyadic_escalation`) among them.

    One pass: each row's flags are computed once, the rows sorted once in utterance order, and
    each group reads its rows by position, giving what grouping and sorting each group did.
    """
    cols = ["day", "location_id", "n_utterances", "hostile_rate", "negative_rate",
            "supportive_rate", "escalation"]
    rows = []
    if not tone_df.empty:
        hostile = (tone_df["label"] == "hostile").to_numpy(dtype=bool, na_value=False)
        negative = (pd.to_numeric(tone_df["valence"], errors="coerce") < 0).to_numpy(dtype=bool, na_value=False)
        supportive = np.array([label in SUPPORT_LABELS or _truthy(offer)
                               for label, offer in zip(tone_df["label"], tone_df["support_offer"], strict=True)],
                              dtype=bool)  # fmt: skip
        # Each row's place in utterance order: a group's rows taken in that order are the group
        # sorted on its own (a stable sort keeps tied rows in row order either way).
        order = tone_df.reset_index(drop=True).sort_values(_UTTERANCE_ORDER, kind="stable").index.to_numpy()
        rank = np.empty(len(tone_df), dtype=np.int64)
        rank[order] = np.arange(len(tone_df))
        speakers, listeners = tone_df["speaker_id"].tolist(), tone_df["listeners"].tolist()
        valences = tone_df["valence"].tolist()

        def rates(pos: np.ndarray) -> dict:
            n = len(pos)
            ordered = pos[np.argsort(rank[pos], kind="stable")]
            return {"n_utterances": n, "hostile_rate": int(hostile[pos].sum()) / n,
                    "negative_rate": int(negative[pos].sum()) / n,
                    "supportive_rate": int(supportive[pos].sum()) / n,
                    "escalation": _escalation_of([speakers[i] for i in ordered], [listeners[i] for i in ordered],
                                                 [valences[i] for i in ordered])}  # fmt: skip

        by_place: dict[object, list[tuple[object, np.ndarray]]] = {}
        for (day, loc), pos in _group_rows(tone_df, ["day", "location_id"]):
            by_place.setdefault(day, []).append((loc, pos))
        for day, pos in _group_rows(tone_df, "day"):
            rows.append({"day": int(day), "location_id": "ALL", **rates(pos)})
            for loc, lpos in by_place.get(day, []):
                rows.append({"day": int(day), "location_id": loc, **rates(lpos)})
    return pd.DataFrame(rows, columns=cols)


# -- rumours ---------------------------------------------------------------


def rumour_reach(tone_df: pd.DataFrame, events_df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative distinct agents (speakers, listeners, seeded targets) per rumour per day.

    A rumour id seeded more than once counts each seeding's targets from that seeding's day.
    """
    cols = ["rumour_id", "day", "reach"]
    seeds: dict[str, list[tuple[int, set[str]]]] = {}
    if not events_df.empty and "shock_type" in events_df:
        for e in events_df[events_df["type"] == "shock"].to_dict("records"):
            if e.get("shock_type") == "rumour":
                rid = (e.get("details") or {}).get("id")
                if rid:
                    seeds.setdefault(rid, []).append((int(e["day"]), set(e.get("targets") or [])))
    touched: dict[str, dict[int, set[str]]] = {}
    for _, r in tone_df.iterrows():
        for rid in (r["rumour_ids"] if isinstance(r["rumour_ids"], (list, tuple)) else []):
            s = touched.setdefault(rid, {}).setdefault(int(r["day"]), set())
            s.add(r["speaker_id"])
            s.update(_listeners(r["listeners"]))
    all_days = sorted(set(_event_days(events_df))
                      | ({int(d) for d in tone_df["day"].dropna()} if not tone_df.empty else set()))
    rows = []
    for rid in sorted(set(seeds) | set(touched)):
        start = min(list(touched.get(rid, {})) + [day for day, _ in seeds.get(rid, [])])
        seen: set[str] = set()
        for d in [x for x in all_days if x >= start]:
            for day, targets in seeds.get(rid, []):  # a repeated id seeds again on its own day
                if day <= d:
                    seen |= targets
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


def psychometric_trajectories(measures_df: pd.DataFrame, shocked: set[str],
                              controls: set[str]) -> pd.DataFrame:  # fmt: skip
    """Per-day mean/sd/n of each individual score, shocked vs control cohort (others left out)."""
    cols = ["day", "instrument", "score_name", "cohort", "mean", "sd", "n"]
    if measures_df.empty:
        return pd.DataFrame(columns=cols)
    df = measures_df[(measures_df["level"] == "individual")
                     & measures_df["agent_id"].isin(shocked | controls)].copy()
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["cohort"] = np.where(df["agent_id"].isin(shocked), "shocked", "control")
    out = (df.groupby(["day", "instrument", "score_name", "cohort"])["value"]
           .agg(["mean", "std", "count"]).reset_index()
           .rename(columns={"std": "sd", "count": "n"}))
    return out[cols]
