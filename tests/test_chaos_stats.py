import math

import numpy as np
import pandas as pd
import pytest

from llm_island.analysis import dynamics as dyn
from llm_island.chaos import stats


def _old_contagion_p(measures_df, tone_df, n_perm=200, seed=0) -> float | None:
    """The contagion statistic before the fix (a7279fc): x = partner(d) - own(d),
    y = own(d+1) - own(d), Pearson r, null by shuffling x within each day, one-sided p."""
    na = measures_df[(measures_df["instrument"] == "esm_affect")
                     & (measures_df["score_name"] == "negative_affect")]
    affect = na.groupby(["agent_id", "day"])["value"].mean().to_dict()
    partners: dict[tuple[str, int], set[str]] = {}
    for _, grp in tone_df.groupby(["conversation_id", "day"]):
        people = set(grp["speaker_id"])
        for ls in grp["listeners"]:
            people.update(ls)
        for a in people:
            partners.setdefault((a, int(grp["day"].iloc[0])), set()).update(people - {a})
    xs, ys, ds = [], [], []
    for (a, d), ps in sorted(partners.items()):
        vals = [affect[(p, d)] for p in sorted(ps) if (p, d) in affect]
        if not vals or (a, d) not in affect or (a, d + 1) not in affect:
            continue
        xs.append(float(np.mean(vals)) - affect[(a, d)])
        ys.append(affect[(a, d + 1)] - affect[(a, d)])
        ds.append(d)
    xs, ys, ds = np.array(xs), np.array(ys), np.array(ds)
    if xs.size < 3 or xs.std() == 0 or ys.std() == 0:
        return None
    r = float(np.corrcoef(xs, ys)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for k in range(n_perm):
        xp = xs.copy()
        for d in np.unique(ds):
            idx = np.where(ds == d)[0]
            xp[idx] = xs[rng.permutation(idx)]
        null[k] = np.corrcoef(xp, ys)[0, 1]
    return float(((null >= r).sum() + 1) / (n_perm + 1))


def _old_emotional_contagion(measures_df, tone_df, n_perm=1000, seed=0) -> dict:
    p = _old_contagion_p(measures_df, tone_df, n_perm=200, seed=seed)
    return {"r": None, "null_mean": None, "p": p, "n_pairs": 0}


def test_fast_stat_checks_pass():
    checks = stats.run_stat_checks("fast")
    assert [c for c in checks if not c.passed] == []
    assert [(c.metric, c.kind) for c in checks] == [
        (m, k) for m in stats.METRICS for k in ("null", "planted")]


def test_old_contagion_formula_would_fail():
    ps = [_old_contagion_p(*stats.synth_contagion(s, 0.0), seed=s) for s in range(20)]
    assert all(p is not None for p in ps)
    assert sum(p < 0.05 for p in ps) >= 15, ps


def test_planted_detects_direction():
    for m in stats.DESCRIPTIVE:
        for s in stats.FAST_SEEDS[m]:
            null = stats.metric_value(m, stats.compute(m, stats.SYNTH[m](s, 0.0)))
            planted = stats.metric_value(
                m, stats.compute(m, stats.SYNTH[m](s, stats.PLANTED_EFFECTS[m])))
            assert null is not None and planted is not None, (m, s)
            assert math.copysign(1, planted - null) == stats.DIRECTIONS[m], (m, s, null, planted)


def test_tables_cover_every_metric():
    assert stats.METRICS == ("contagion", *stats.DESCRIPTIVE)
    assert set(stats.PLANTED_EFFECTS) == set(stats.METRICS) == set(stats.SYNTH)
    assert set(stats.TOLERANCES) == set(stats.DESCRIPTIVE) == set(stats.DIRECTIONS)
    assert set(stats.NO_EFFECT) == set(stats.DESCRIPTIVE)
    assert set(stats.FAST_SEEDS) == set(stats.METRICS)
    assert all(len(stats.FAST_SEEDS[m]) == 3 for m in stats.METRICS)
    for m in stats.DESCRIPTIVE:  # null must stay below the bar a planted effect has to clear
        assert 0 < stats.TOLERANCES[m] <= 0.5 * stats.PLANTED_EFFECTS[m]


@pytest.mark.parametrize("metric", ["contagion", "ostracism", "conflict_support", "free_rider",
                                    "belief_convergence", "shocked_control"])
def test_synth_is_deterministic(metric):
    a, b = stats.SYNTH[metric](5, 0.0), stats.SYNTH[metric](5, 0.0)
    for x, y in zip(a, b):
        if isinstance(x, pd.DataFrame):
            pd.testing.assert_frame_equal(x, y)
        else:
            assert x == y
    assert stats.metric_value(metric, stats.compute(metric, a)) is not None


def test_the_old_contagion_formula_fails_the_null_check(monkeypatch):
    monkeypatch.setattr(dyn, "emotional_contagion", _old_emotional_contagion)
    checks = {(c.metric, c.kind): c for c in stats.run_stat_checks("fast")}
    assert not checks[("contagion", "null")].passed


def test_counting_forced_takes_fails_the_free_rider_null_check(monkeypatch):
    real = dyn.resource_behaviour

    def counts_forced(resources_df, agents=None):
        return real(resources_df.assign(forced=False), agents)

    monkeypatch.setattr(dyn, "resource_behaviour", counts_forced)
    checks = {(c.metric, c.kind): c for c in stats.run_stat_checks("fast")}
    assert not checks[("free_rider", "null")].passed


def test_non_finite_output_fails_the_check(monkeypatch):
    real = dyn.belief_convergence

    def with_inf(attitudes_df, groups):
        out = real(attitudes_df, groups)
        out.loc[out.index[0], "variance"] = math.inf
        return out

    monkeypatch.setattr(dyn, "belief_convergence", with_inf)
    checks = {(c.metric, c.kind): c for c in stats.run_stat_checks("fast")}
    assert not checks[("belief_convergence", "null")].passed
    assert "non-finite" in checks[("belief_convergence", "null")].detail


def test_deep_rule_uses_the_binomial_margin():
    assert stats.false_positive_bound(200) == pytest.approx(0.05 + 2.576 * math.sqrt(0.0475 / 200))
    ok = stats.rate_check("x", "null", hits=17, n=200, bound=stats.false_positive_bound(200),
                          upper=True, extra="")
    bad = stats.rate_check("x", "null", hits=18, n=200, bound=stats.false_positive_bound(200),
                           upper=True, extra="")
    assert ok.passed and not bad.passed
    assert stats.rate_check("x", "planted", hits=80, n=100, bound=0.8, upper=False, extra="").passed
    assert not stats.rate_check("x", "planted", hits=79, n=100, bound=0.8, upper=False,
                                extra="").passed


def test_unknown_tier_is_rejected():
    with pytest.raises(ValueError, match="tier"):
        stats.run_stat_checks("medium")


def test_seeds_override_runs_only_those_seeds():
    checks = stats.run_stat_checks("fast", seeds=[4])
    assert len(checks) == 2 * len(stats.METRICS)
    assert all("seed 4:" in c.detail and "seed 0:" not in c.detail for c in checks)
