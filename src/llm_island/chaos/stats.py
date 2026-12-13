"""Statistical null and planted-effect checks for the group-dynamics metrics.

Each metric in `analysis/dynamics.py` that a study draws conclusions from gets a generator of
synthetic run frames, `synth_<metric>(seed, effect)`, returning the arguments that metric takes
(always as a tuple). `effect=0` is the null case: the data hold no effect at all. A positive
`effect` plants one of known size, documented with each generator and listed in
`PLANTED_EFFECTS`. A generator draws the same random numbers whatever `effect` is, so the null
and planted frames of one seed differ only in the planted part.

Metrics
- contagion (`emotional_contagion`, p-value). Affect follows an AR(1) process, so it persists
  from day to day: this is the case the pre-fix statistic got wrong. Planted: next-day affect
  moves toward the conversation partners' affect with weight `effect`.
- ostracism (`ostracism_index`): mean before/after ratio of the agents in `OSTRACISED`.
- conflict_support (`conflict_support_rates`): pooled hostile rate minus supportive rate.
- free_rider (`resource_behaviour`): free-rider index of `FREE_RIDER` minus the others' mean.
- belief_convergence (`belief_convergence`): relative fall in within-household variance from
  the first to the last day, 1 - W_last / W_first.
- shocked_control (`psychometric_trajectories`): difference-in-differences of the cohorts'
  mean SWLS total, (shocked - control) after `SHOCK_DAY` minus the same before it.

Rules (spec §6 and §10.1)
- contagion. Null: p > 0.05; planted: p < 0.05. The fast tier needs both on each of its fixed
  seeds. The deep tier needs a false-positive rate of at most 0.05 + 2.576·√(0.05·0.95/n) over
  n = 200 null seeds (the binomial 99% margin) and power of at least 0.8 over 100 planted seeds.
- Descriptive metrics. Null: within `TOLERANCES[m]` of `NO_EFFECT[m]`. Planted: moves from
  `NO_EFFECT[m]` in direction `DIRECTIONS[m]` by at least 0.5 × `PLANTED_EFFECTS[m]`. The fast
  tier needs both on each fixed seed. The deep tier applies the contagion rates to them: a null
  seed outside the tolerance counts as a false positive, a planted seed that moves far enough
  counts towards power.
- Every number a metric returns is finite or missing (None, or NaN in a frame column, which is
  how pandas stores None and what the run summary writes as null), on every seed of every tier.
  An infinite value fails the check outright; it is not counted against a rate.

Each tolerance is at most half the planted size, so a null value never clears the bar a
planted value has to clear.

Tolerances and planted sizes were fixed before measuring and were not changed afterwards.

Measured over null seeds 0-199 and planted seeds 0-99 (value mean ± sd; rate of seeds that
fail the per-seed rule):
- contagion: null p median 0.488, rate p < 0.05 = 13/200 = 0.065 (bound 0.0897; p < 0.01 on
  1/200, p < 0.1 on 21/200, so the p-values are calibrated); planted p median 0.001, power
  92/100 = 0.92. The pre-fix statistic gives p < 0.05 on 20 of null seeds 0-19
  (`test_old_contagion_formula_would_fail`).
- ostracism: null 1.008 ± 0.094, out of tolerance 2/200 = 0.010; planted 0.500 ± 0.056,
  power 100/100.
- conflict_support: null -0.001 ± 0.031, out 0/200; planted 0.302 ± 0.024, power 100/100.
- free_rider: null -0.004 ± 0.071, out 7/200 = 0.035; planted 0.291 ± 0.047, power 100/100.
- belief_convergence: null -0.001 ± 0.054, out 10/200 = 0.050; planted 0.463 ± 0.036,
  power 100/100.
- shocked_control: null -0.012 ± 0.541, out 0/200; planted -3.050 ± 0.519, power 100/100.
No metric returned a non-finite number on any seed.

Fast seeds (`FAST_SEEDS`): per metric, the first three seeds whose null and planted values both
lie between the 10th and 90th percentiles of the values above. Contagion's null seed 2 has
p = 0.002, the most extreme of the 200, and seed 1 has p = 0.970, so neither is representative.
The fast tier takes about 1 s, the deep tier about 50 s (single process).
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from llm_island.analysis import dynamics as dyn
from llm_island.analysis.load import MEASURE_COLUMNS, TONE_COLUMNS

DESCRIPTIVE: tuple[str, ...] = (
    "ostracism", "conflict_support", "free_rider", "belief_convergence", "shocked_control",
)  # fmt: skip
METRICS: tuple[str, ...] = ("contagion", *DESCRIPTIVE)

ALPHA = 0.05
Z99 = 2.576  # two-sided 99% normal quantile, for the binomial margin on the false-positive rate
MIN_POWER = 0.8
DEEP_NULL_SEEDS = list(range(200))
DEEP_PLANTED_SEEDS = list(range(100))

# The planted size per metric, in the metric's own units (the expected move of its value).
PLANTED_EFFECTS: dict[str, float] = {
    "contagion": 0.3,  # weight of the partners' affect in the next day's own affect
    "ostracism": 0.5,  # share of approaches to an ostracised agent dropped after the split
    "conflict_support": 0.3,  # hostile minus supportive rate
    "free_rider": 0.3,  # free-rider index of FREE_RIDER above the others'
    "belief_convergence": 0.5,  # share of within-household variance gone by the last day
    "shocked_control": 3.0,  # SWLS points the shocked cohort loses after SHOCK_DAY
}
# The no-effect value of each descriptive metric and the null tolerance around it.
NO_EFFECT: dict[str, float] = {
    "ostracism": 1.0, "conflict_support": 0.0, "free_rider": 0.0,
    "belief_convergence": 0.0, "shocked_control": 0.0,
}  # fmt: skip
TOLERANCES: dict[str, float] = {
    "ostracism": 0.25, "conflict_support": 0.1, "free_rider": 0.15,
    "belief_convergence": 0.1, "shocked_control": 1.5,
}  # fmt: skip
DIRECTIONS: dict[str, int] = {
    "ostracism": -1, "conflict_support": 1, "free_rider": 1,
    "belief_convergence": 1, "shocked_control": -1,
}  # fmt: skip
# Per metric, the first three seeds whose null and planted values both fall between the 10th
# and 90th percentiles measured over the deep seeds (see the module docstring).
FAST_SEEDS: dict[str, list[int]] = {
    "contagion": [0, 3, 4], "ostracism": [0, 4, 5], "conflict_support": [2, 4, 5],
    "free_rider": [0, 1, 2], "belief_convergence": [0, 2, 6], "shocked_control": [0, 1, 2],
}  # fmt: skip

OSTRACISED = ("a00", "a01", "a02")
FREE_RIDER = "a00"
SHOCK_DAY = 5  # shocked_control
OSTRACISM_SPLIT = 11  # ostracism: first day after the shock


@dataclass
class StatCheck:
    metric: str
    kind: Literal["null", "planted"]
    passed: bool
    detail: str


def _rng(metric: str, seed: int) -> np.random.Generator:
    return np.random.default_rng([zlib.crc32(metric.encode()), seed])


def _ids(n: int) -> list[str]:
    return [f"a{i:02d}" for i in range(n)]


def _measure(agent: str, day: int, tick: int, instrument: str, score: str, value,
             level: str = "individual") -> dict:  # fmt: skip
    row = dict.fromkeys(MEASURE_COLUMNS)
    row.update(agent_id=agent, day=day, tick=tick, instrument=instrument, level=level,
               score_name=score, value=value)
    return row


def _utterance(conv: str, day: int, tick: int, loc: str, turn: int, speaker: str,
               listeners: list[str], label: str = "neutral", valence: int = 0,
               support_offer: bool = False) -> dict:  # fmt: skip
    row = dict.fromkeys(TONE_COLUMNS)
    row.update(conversation_id=conv, tick=tick, day=day, location_id=loc, speaker=speaker,
               speaker_id=speaker, listeners=listeners, label=label, valence=valence,
               exclusion=False, support_offer=support_offer, mentions=[], rumour_ids=[],
               turn=turn)
    return row


def _check_effect(metric: str, effect: float, upper: float) -> None:
    if not 0 <= effect <= upper:
        raise ValueError(f"{metric}: effect must be in [0, {upper}], got {effect}")


# --- generators -------------------------------------------------------------------------------


def synth_contagion(seed: int, effect: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """20 agents over 10 days, paired at random each day for a two-turn conversation.

    Negative affect (1-7 scale) is AR(1) around 4: own(d+1) = 4 + 0.5·(own(d) - 4)
    + effect·(partner(d) - own(d)) + N(0, 0.8), clipped to [1, 7]. About 5% of the daily
    measurements are missing. Returns (measures_df, tone_df).
    """
    _check_effect("contagion", effect, 1.0)
    rng = _rng("contagion", seed)
    agents = _ids(20)
    n = len(agents)
    own = rng.uniform(2.5, 5.5, n)
    mrows, trows = [], []
    for day in range(1, 11):
        keep = rng.random(n) >= 0.05
        for i, a in enumerate(agents):
            if keep[i]:
                mrows.append(_measure(a, day, day * 10 + 9, "esm_affect", "negative_affect",
                                      float(own[i])))
        order = rng.permutation(n)
        partner = np.empty(n, dtype=int)
        for k in range(0, n, 2):
            x, y = int(order[k]), int(order[k + 1])
            partner[x], partner[y] = y, x
            conv = f"d{day}c{k // 2}"
            trows.append(_utterance(conv, day, day * 10 + 2, "L0", 0, agents[x], [agents[y]]))
            trows.append(_utterance(conv, day, day * 10 + 2, "L0", 1, agents[y], [agents[x]]))
        noise = rng.normal(0, 0.8, n)
        own = np.clip(4 + 0.5 * (own - 4) + effect * (own[partner] - own) + noise, 1, 7)
    return pd.DataFrame(mrows, columns=MEASURE_COLUMNS), pd.DataFrame(trows, columns=TONE_COLUMNS)


def synth_ostracism(seed: int, effect: float) -> tuple[pd.DataFrame, int]:
    """12 agents over 20 days of 10 ticks; each tick every agent is at one of 3 places.

    An agent with company opens a two-turn conversation with a random one of them with
    probability 0.6. From day `OSTRACISM_SPLIT` on, an approach to an agent in `OSTRACISED`
    is dropped with probability `effect`, so their after/before ratio is about 1 - effect.
    Each ostracised agent is also in one silent conversation (no utterances) on each later
    day, which must not count. Returns (events_df, OSTRACISM_SPLIT).
    """
    _check_effect("ostracism", effect, 1.0)
    rng = _rng("ostracism", seed)
    agents = _ids(12)
    n = len(agents)
    rows: list[dict] = []
    for day in range(1, 21):
        for t in range(10):
            tick = day * 10 + t
            where = rng.integers(0, 3, n)
            u_open, u_pick, u_drop = rng.random(n), rng.random(n), rng.random(n)
            rows.append({"type": "tick", "day": day, "tick": tick,
                         "locations": {a: f"L{int(where[i])}" for i, a in enumerate(agents)}})
            for i, a in enumerate(agents):
                others = [j for j in range(n) if j != i and where[j] == where[i]]
                if not others or u_open[i] >= 0.6:
                    continue
                b = agents[others[int(u_pick[i] * len(others))]]
                if b in OSTRACISED and day >= OSTRACISM_SPLIT and u_drop[i] < effect:
                    continue
                rows.append({"type": "conversation", "day": day, "tick": tick,
                             "participant_ids": [a, b],
                             "utterances": [{"speaker_id": a, "turn": 0},
                                            {"speaker_id": b, "turn": 1}]})
        if day >= OSTRACISM_SPLIT:
            for k, target in enumerate(OSTRACISED):
                rows.append({"type": "conversation", "day": day, "tick": day * 10 + 9,
                             "participant_ids": [agents[-1 - k], target], "utterances": []})
    return pd.DataFrame(rows), OSTRACISM_SPLIT


_VALENCE = {"hostile": -2, "dismissive": -1, "neutral": 0, "warm": 1, "supportive": 2}


def synth_conflict_support(seed: int, effect: float) -> tuple[pd.DataFrame]:
    """8 days x 3 places x 4 conversations of 3 of 12 agents, 6 turns each (576 utterances).

    Labels without an effect: hostile 0.25, dismissive 0.15, neutral 0.40 (one in eight
    offering support), warm 0.10, supportive 0.10, so the hostile and supportive rates are both
    0.25. `effect` moves effect/2 of the probability from warm/supportive to hostile, raising
    hostile minus supportive by `effect` (at most 0.4). Valence follows the label. Returns
    (tone_df,).
    """
    _check_effect("conflict_support", effect, 0.4)
    rng = _rng("conflict_support", seed)
    agents = _ids(12)
    h = 0.25 + effect / 2
    bands = [(h, "hostile"), (h + 0.15, "dismissive"), (h + 0.55, "neutral")]
    rest = 1 - (h + 0.55)
    bands += [(h + 0.55 + rest / 2, "warm"), (math.inf, "supportive")]
    rows = []
    for day in range(1, 9):
        for loc in range(3):
            for c in range(4):
                people = [agents[int(j)] for j in rng.permutation(len(agents))[:3]]
                u, v = rng.random(6), rng.random(6)
                conv = f"d{day}l{loc}c{c}"
                tick = day * 10 + c
                for turn in range(6):
                    label = next(lab for top, lab in bands if u[turn] < top)
                    speaker = people[turn % 3]
                    rows.append(_utterance(
                        conv, day, tick, f"L{loc}", turn, speaker,
                        [p for p in people if p != speaker], label, _VALENCE[label],
                        support_offer=bool(label == "neutral" and v[turn] < 0.125)))
    return (pd.DataFrame(rows, columns=TONE_COLUMNS),)


def synth_free_rider(seed: int, effect: float) -> tuple[pd.DataFrame, list[str]]:
    """10 agents, 60 ledger operations each, take or contribute with even odds, amounts
    U(0.5, 1.5). `FREE_RIDER` takes `1 + 2·effect` times and contributes `1 - 2·effect` times
    as much, so its index is about 0.5 + effect against 0.5 for the others (effect < 0.5).
    `FREE_RIDER` also has five shock-forced takes of 10, which are not behaviour and must not
    count (counted, they would raise its index by about 0.2), and the frame holds resource
    state rows. Returns (resources_df, agents).
    """
    _check_effect("free_rider", effect, 0.49)
    rng = _rng("free_rider", seed)
    agents = _ids(10)
    rows: list[dict] = []
    for k in range(60):
        take, amount, secret = rng.random(10) < 0.5, rng.uniform(0.5, 1.5, 10), rng.random(10)
        for i, a in enumerate(agents):
            scale = 1.0
            if a == FREE_RIDER:
                scale = 1 + 2 * effect if take[i] else 1 - 2 * effect
            rows.append({"type": "ledger", "tick": k, "agent_id": a, "resource": "food",
                         "op": "take" if take[i] else "contribute",
                         "amount": float(amount[i] * scale),
                         "secret": bool(take[i] and secret[i] < 0.2), "forced": False})
        if k % 12 == 0:
            rows.append({"type": "ledger", "tick": k, "agent_id": FREE_RIDER, "resource": "food",
                         "op": "take", "amount": 10.0, "secret": False, "forced": True})
            rows.append({"type": "state", "tick": k, "resource": "food", "quantity": 50.0})
    return pd.DataFrame(rows), agents


def synth_belief_convergence(seed: int, effect: float) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """48 agents in 12 households of 4 and 8 workplaces of 6, 3 probes, days 1-5.

    A probe answer is household mean N(4, 1) + scale·own deviation N(0, 1) + N(0, 0.2) noise,
    clipped to [1, 7]. The scale is √(1 - effect·(d - 1)/4) on day d, so the within-household
    variance falls by a share `effect` by day 5. Each answer also has an earlier answer that
    day, drawn at random, which the last one supersedes. Returns (attitudes_df, groups).
    """
    _check_effect("belief_convergence", effect, 1.0)
    rng = _rng("belief_convergence", seed)
    agents = _ids(48)
    groups = {f"household:h{h:02d}": agents[h * 4:(h + 1) * 4] for h in range(12)}
    shuffled = [agents[int(j)] for j in rng.permutation(len(agents))]
    groups.update({f"workplace:w{w}": sorted(shuffled[w * 6:(w + 1) * 6]) for w in range(8)})
    probes = ("p0", "p1", "p2")
    home_mean = rng.normal(4, 1, (12, len(probes)))
    deviation = rng.normal(0, 1, (len(agents), len(probes)))
    rows = []
    for day in range(1, 6):
        scale = math.sqrt(1 - effect * (day - 1) / 4)
        noise = rng.normal(0, 0.2, (len(agents), len(probes)))
        early = rng.uniform(1, 7, (len(agents), len(probes)))
        for i, a in enumerate(agents):
            for p, probe in enumerate(probes):
                value = home_mean[i // 4, p] + scale * deviation[i, p] + noise[i, p]
                rows.append({"agent_id": a, "day": day, "tick": day * 10 + 1, "probe_id": probe,
                             "value": float(early[i, p])})
                rows.append({"agent_id": a, "day": day, "tick": day * 10 + 8, "probe_id": probe,
                             "value": float(np.clip(value, 1, 7))})
    return pd.DataFrame(rows, columns=["agent_id", "day", "tick", "probe_id", "value"]), groups


def synth_shocked_control(seed: int, effect: float) -> tuple[pd.DataFrame, set[str], set[str]]:
    """36 agents: 10 shocked, 20 controls and 6 in neither cohort, days 1-8.

    Daily SWLS total = own baseline N(20, 4) + N(0, 2). From `SHOCK_DAY` on, the shocked
    cohort scores `effect` lower. Agents in neither cohort score 10 higher, group-level rows
    score 0 and an ESM affect score rides along: none of them may enter the comparison.
    Returns (measures_df, shocked, controls).
    """
    _check_effect("shocked_control", effect, 10.0)
    rng = _rng("shocked_control", seed)
    agents = _ids(36)
    shocked, controls, others = set(agents[:10]), set(agents[10:30]), set(agents[30:])
    baseline = rng.normal(20, 4, len(agents))
    rows = []
    for day in range(1, 9):
        noise, affect = rng.normal(0, 2, len(agents)), rng.uniform(1, 7, len(agents))
        for i, a in enumerate(agents):
            value = baseline[i] + noise[i] + (10 if a in others else 0)
            if a in shocked and day >= SHOCK_DAY:
                value -= effect
            rows.append(_measure(a, day, day * 10 + 9, "swls", "total", float(value)))
            rows.append(_measure(a, day, day * 10 + 9, "swls", "total", 0.0, level="group"))
            rows.append(_measure(a, day, day * 10 + 3, "esm_affect", "negative_affect",
                                 float(affect[i])))
    return pd.DataFrame(rows, columns=MEASURE_COLUMNS), shocked, controls


SYNTH: dict[str, Callable[[int, float], tuple]] = {
    "contagion": synth_contagion,
    "ostracism": synth_ostracism,
    "conflict_support": synth_conflict_support,
    "free_rider": synth_free_rider,
    "belief_convergence": synth_belief_convergence,
    "shocked_control": synth_shocked_control,
}
_FUNCTIONS = {
    "contagion": "emotional_contagion",
    "ostracism": "ostracism_index",
    "conflict_support": "conflict_support_rates",
    "free_rider": "resource_behaviour",
    "belief_convergence": "belief_convergence",
    "shocked_control": "psychometric_trajectories",
}


# --- metric values ----------------------------------------------------------------------------


def compute(metric: str, frames: tuple):
    """Run the metric's analysis function (looked up on `dynamics` at call time) on `frames`."""
    return getattr(dyn, _FUNCTIONS[metric])(*frames)


def _mean(values) -> float | None:
    vals = [float(v) for v in values if v is not None and not pd.isna(v)]
    return float(np.mean(vals)) if vals else None


def metric_value(metric: str, out) -> float | None:
    """The scalar each check judges: the p-value for contagion, otherwise the value described
    in the module docstring. None when the output does not determine it."""
    if metric == "contagion":
        return out["p"]
    if out is None or out.empty:
        return None
    if metric == "ostracism":
        return _mean(out[out["agent_id"].isin(OSTRACISED)]["ratio"])
    if metric == "conflict_support":
        rows = out[out["location_id"] == "ALL"]
        n = rows["n_utterances"].sum()
        if not n:
            return None
        return float(((rows["hostile_rate"] - rows["supportive_rate"]) * rows["n_utterances"])
                     .sum() / n)
    if metric == "free_rider":
        idx = out.set_index("agent_id")["free_rider_index"]
        own, rest = _mean([idx.get(FREE_RIDER)]), _mean(idx.drop(FREE_RIDER, errors="ignore"))
        return None if own is None or rest is None else own - rest
    if metric == "belief_convergence":
        first, last = out["day"].min(), out["day"].max()
        w_first = _mean(out[out["day"] == first]["within_var_household"])
        w_last = _mean(out[out["day"] == last]["within_var_household"])
        return None if not w_first or w_last is None else 1 - w_last / w_first
    if metric == "shocked_control":
        sw = out[(out["instrument"] == "swls") & (out["score_name"] == "total")]
        gaps = []
        for after in (False, True):
            part = sw[(sw["day"] >= SHOCK_DAY) == after]
            means = {c: _mean(part[part["cohort"] == c]["mean"]) for c in ("shocked", "control")}
            if None in means.values():
                return None
            gaps.append(means["shocked"] - means["control"])
        return gaps[1] - gaps[0]
    raise ValueError(f"unknown metric {metric!r}")


def non_finite(out) -> list[str]:
    """Where `out` holds an infinite number, or NaN outside a frame (where NaN means missing)."""
    bad = []
    if isinstance(out, dict):
        for k in sorted(out):
            v = out[k]
            if isinstance(v, float) and not math.isfinite(v):
                bad.append(f"{k}={v!r}")
        return bad
    for col in out.columns:
        vals = pd.to_numeric(out[col], errors="coerce") if out[col].dtype == object else out[col]
        if pd.api.types.is_numeric_dtype(vals):
            for i in np.flatnonzero(np.isinf(vals.to_numpy(dtype=float))):
                bad.append(f"{col}[{i}]={vals.iloc[i]!r}")
    return bad


# --- checks -----------------------------------------------------------------------------------


@dataclass
class _Trial:
    seed: int
    value: float | None
    ok: bool
    bad: list[str]


def _trial(metric: str, kind: str, seed: int) -> _Trial:
    effect = 0.0 if kind == "null" else PLANTED_EFFECTS[metric]
    out = compute(metric, SYNTH[metric](seed, effect))
    value, bad = metric_value(metric, out), non_finite(out)
    if value is None:
        ok = False
    elif metric == "contagion":
        ok = value > ALPHA if kind == "null" else value < ALPHA
    else:
        move = value - NO_EFFECT[metric]
        ok = (abs(move) <= TOLERANCES[metric] if kind == "null"
              else DIRECTIONS[metric] * move >= 0.5 * PLANTED_EFFECTS[metric])
    return _Trial(seed, value, ok, bad)


def _fmt(v: float | None) -> str:
    return "None" if v is None else f"{v:.4g}"


def _rule(metric: str, kind: str) -> str:
    if metric == "contagion":
        return f"p > {ALPHA}" if kind == "null" else f"p < {ALPHA}"
    if kind == "null":
        return f"|value - {NO_EFFECT[metric]}| <= {TOLERANCES[metric]}"
    sign = "+" if DIRECTIONS[metric] > 0 else "-"
    return f"value moves {sign}{0.5 * PLANTED_EFFECTS[metric]:.4g} from {NO_EFFECT[metric]}"


def false_positive_bound(n: int) -> float:
    """The largest acceptable false-positive rate over n null seeds: alpha plus the binomial
    99% margin."""
    return ALPHA + Z99 * math.sqrt(ALPHA * (1 - ALPHA) / n)


def rate_check(metric: str, kind: Literal["null", "planted"], *, hits: int, n: int, bound: float,
               upper: bool, extra: str) -> StatCheck:  # fmt: skip
    """A rate rule: hits/n at most `bound` when `upper`, else at least `bound`."""
    rate = hits / n if n else math.nan
    passed = n > 0 and (rate <= bound if upper else rate >= bound)
    what = "false-positive rate" if upper else "power"
    op = "<=" if upper else ">="
    return StatCheck(metric, kind, passed,
                     f"{what} {hits}/{n} = {rate:.3f} (needs {op} {bound:.4f}){extra}")


def _fast(metric: str, kind: Literal["null", "planted"], seeds: list[int]) -> StatCheck:
    trials = [_trial(metric, kind, s) for s in seeds]
    parts = [f"seed {t.seed}: {_fmt(t.value)}" + ("" if t.ok else " FAIL")
             + (f" non-finite {', '.join(t.bad)}" if t.bad else "") for t in trials]
    passed = bool(trials) and all(t.ok and not t.bad for t in trials)
    return StatCheck(metric, kind, passed, f"{_rule(metric, kind)}; " + "; ".join(parts))


def _deep(metric: str, kind: Literal["null", "planted"], seeds: list[int]) -> StatCheck:
    trials = [_trial(metric, kind, s) for s in seeds]
    values = sorted(t.value for t in trials if t.value is not None)
    spread = (f"; values min {_fmt(values[0])} median {_fmt(values[len(values) // 2])} "
              f"max {_fmt(values[-1])}") if values else ""
    bad = [f"seed {t.seed}: {', '.join(t.bad)}" for t in trials if t.bad]
    extra = f"; rule {_rule(metric, kind)}{spread}"
    if kind == "null":
        fails = [t.seed for t in trials if not t.ok]
        check = rate_check(metric, kind, hits=len(fails), n=len(trials),
                           bound=false_positive_bound(len(trials)), upper=True,
                           extra=f"{extra}; failing seeds {fails[:20]}")
    else:
        misses = [t.seed for t in trials if not t.ok]
        check = rate_check(metric, kind, hits=len(trials) - len(misses), n=len(trials),
                           bound=MIN_POWER, upper=False,
                           extra=f"{extra}; missed seeds {misses[:20]}")
    if bad:
        check.passed = False
        check.detail += "; non-finite " + "; ".join(bad[:5])
    return check


def run_stat_checks(tier: str, seeds: list[int] | None = None) -> list[StatCheck]:
    """Null and planted checks for every metric, in `METRICS` order, null before planted.

    `tier` is "fast" (the fixed `FAST_SEEDS`, every seed must pass) or "deep" (rates over
    `DEEP_NULL_SEEDS` and `DEEP_PLANTED_SEEDS`). `seeds`, if given, replaces the seed lists
    of both kinds.
    """
    if tier not in ("fast", "deep"):
        raise ValueError(f"unknown tier {tier!r}; expected 'fast' or 'deep'")
    checks = []
    for metric in METRICS:
        for kind in ("null", "planted"):
            if tier == "fast":
                checks.append(_fast(metric, kind, FAST_SEEDS[metric] if seeds is None else seeds))
            else:
                default = DEEP_NULL_SEEDS if kind == "null" else DEEP_PLANTED_SEEDS
                checks.append(_deep(metric, kind, default if seeds is None else list(seeds)))
    return checks
