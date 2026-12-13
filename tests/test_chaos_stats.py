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
            assert stats.DIRECTIONS[m] * (planted - null) > 0, (m, s, null, planted)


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
    assert not _fast_null("contagion").passed


def test_counting_forced_takes_fails_the_free_rider_null_check(monkeypatch):
    real = dyn.resource_behaviour

    def counts_forced(resources_df, agents=None):
        return real(resources_df.assign(forced=False), agents)

    monkeypatch.setattr(dyn, "resource_behaviour", counts_forced)
    assert not _fast_null("free_rider").passed


def test_non_finite_output_fails_the_check(monkeypatch):
    real = dyn.belief_convergence

    def with_inf(attitudes_df, groups):
        out = real(attitudes_df, groups)
        out.loc[out.index[0], "variance"] = math.inf
        return out

    monkeypatch.setattr(dyn, "belief_convergence", with_inf)
    check = _fast_null("belief_convergence")
    assert not check.passed and "non-finite" in check.detail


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


def test_no_value_passes_both_the_null_and_the_planted_rule():
    for m in stats.DESCRIPTIVE:
        base, sign = stats.NO_EFFECT[m], stats.DIRECTIONS[m]
        bar = 0.5 * stats.PLANTED_EFFECTS[m]
        for move in (0.0, stats.TOLERANCES[m], bar, bar * (1 + 1e-9), 2 * bar):
            value = base + sign * move
            assert not (stats.passes(m, "null", value) and stats.passes(m, "planted", value)), (
                m, value)
        assert not stats.passes(m, "null", base + sign * stats.TOLERANCES[m])  # strict
        assert stats.passes(m, "planted", base + sign * bar)  # inclusive


def _checks_with(monkeypatch, name, fn):
    monkeypatch.setattr(dyn, name, fn)
    return {(c.metric, c.kind): c for c in stats.run_stat_checks("fast")}


def _fast_null(metric):
    """The fast null check of one metric alone (what `run_stat_checks("fast")` runs for it)."""
    return stats._fast(metric, "null", stats.FAST_SEEDS[metric])


def test_counting_neither_cohort_as_controls_fails_the_shocked_control_null_check(monkeypatch):
    real = dyn.psychometric_trajectories
    everyone = set(stats.synth_shocked_control(0, 0.0)[0]["agent_id"])

    def neither_as_controls(measures_df, shocked, controls):
        return real(measures_df, shocked, everyone - shocked)

    monkeypatch.setattr(dyn, "psychometric_trajectories", neither_as_controls)
    assert not _fast_null("shocked_control").passed


def test_counting_group_rows_fails_the_shocked_control_null_check(monkeypatch):
    real = dyn.psychometric_trajectories

    def counts_group_rows(measures_df, shocked, controls):
        return real(measures_df.assign(level="individual"), shocked, controls)

    monkeypatch.setattr(dyn, "psychometric_trajectories", counts_group_rows)
    assert not _fast_null("shocked_control").passed


def test_a_metric_returning_none_fails_its_checks_only(monkeypatch):
    checks = _checks_with(monkeypatch, "ostracism_index", lambda events_df, day_split: None)
    for kind in ("null", "planted"):
        assert not checks[("ostracism", kind)].passed
        assert "seed 0: None FAIL" in checks[("ostracism", kind)].detail
    assert all(c.passed for (m, _), c in checks.items() if m != "ostracism")
    monkeypatch.setattr(dyn, "emotional_contagion", lambda *a, **k: None)
    assert not _fast_null("contagion").passed


def test_pick_fast_seeds_uses_inclusive_linear_percentile_bounds():
    null = {s: float(s) for s in range(11)}  # 10th/90th percentiles are exactly 1.0 and 9.0
    planted = dict(null)
    assert stats.pick_fast_seeds(null, planted) == [1, 2, 3]  # 1.0 is on the bound: kept
    planted[2] = None  # a seed without a value is never picked
    assert stats.pick_fast_seeds(null, planted) == [1, 3, 4]
    ties = {s: 0.001 if s < 6 else 0.5 for s in range(10)}  # p-values tied at the floor
    assert stats.pick_fast_seeds(null, ties) == [1, 2, 3]
    assert stats.pick_fast_seeds({}, planted) == []


def test_select_fast_seeds_matches_fast_seeds_from_given_trials():
    trials = {k: [stats._Trial(s, float(s % 7), True, []) for s in range(20)]
              for k in ("null", "planted")}
    picked = stats.select_fast_seeds("free_rider", trials["null"], trials["planted"])
    assert picked == stats.pick_fast_seeds({s: float(s % 7) for s in range(20)},
                                           {s: float(s % 7) for s in range(20)})
    check = stats._fast_seed_check("free_rider", trials["null"], trials["planted"])
    assert check.kind == "fast_seeds" and check.passed == (picked == stats.FAST_SEEDS["free_rider"])


def test_false_positive_bound_rejects_nonpositive_n():
    for n in (0, -1):
        with pytest.raises(ValueError, match="n"):
            stats.false_positive_bound(n)


@pytest.mark.parametrize("tier", ["fast", "deep"])
def test_run_stat_checks_rejects_empty_seeds(tier):
    with pytest.raises(ValueError, match="seeds"):
        stats.run_stat_checks(tier, seeds=[])


def test_pick_fast_seeds_k_zero_is_empty():
    vals = {s: float(s) for s in range(10)}
    assert stats.pick_fast_seeds(vals, vals, k=0) == []


def test_pick_fast_seeds_rejects_negative_k():
    vals = {s: float(s) for s in range(10)}
    with pytest.raises(ValueError, match="k"):
        stats.pick_fast_seeds(vals, vals, k=-1)
