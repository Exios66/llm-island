import copy
import dataclasses
import json
import math
import multiprocessing
import os
import shutil
import signal
import time
from pathlib import Path

import chaos_pool_tasks
import pytest
from click.testing import CliRunner

from llm_island.chaos import HARNESS_VERSION, MODES
from llm_island.chaos import runner as chaos_runner
from llm_island.chaos.invariants import INVARIANT_IDS, Violation
from llm_island.chaos.runner import (
    BatchReport,
    PromoteError,
    RegressionFileError,
    escape,
    format_report,
    promote,
    replay,
    run_batch,
    write_failure,
)
from llm_island.chaos.scenario import Scenario, ScenarioVersionError, describe, generate
from llm_island.chaos.shrink import shrink
from llm_island.cli import main
from llm_island.config import ConfigError, ExperimentConfig
from llm_island.sim import shocks
from llm_island.sim.runner import _dry_world, agent_ids
from llm_island.world.resources import Outcome, ResourceSystem

BIG_SEED = 65  # deep: 9 agents, 4 days, shocks rumour + exclusion + job_loss, 3 resources, 8 personas
BUG_SEED = 1  # fast: with the planted take bug a resource goes negative on day 1
GATE_SEED = 153  # fast, expect == "config_error": mutation=unknown_resource


def _take_without_stock_check(self, agent_id, name, amount, day, secret=False, force=False):
    """`ResourceSystem.take` with the planted bug: a take larger than the stock succeeds."""
    if name not in self._cfg:
        return Outcome(False, "unknown_resource")
    if amount <= 0:
        return Outcome(False, "invalid_amount")
    c = self._cfg[name]
    if not force and not self.eligible(agent_id, name):
        return Outcome(False, "not_eligible")
    c.quantity -= amount  # the bug: no `amount > c.quantity` check, so stock can go negative
    key = (agent_id, name, day)
    self._taken[key] = self._taken.get(key, 0.0) + amount
    self._record("take", agent_id, name, amount, day, secret, force)
    return Outcome(True, "ok", amount)


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    """A one-scenario batch run with the planted take bug, and the failure file it wrote."""
    out = tmp_path_factory.mktemp("planted")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ResourceSystem, "take", _take_without_stock_check)
        report = run_batch("fast", n=1, budget_minutes=None, seed=BUG_SEED, workers=1, out=out)
    return report, out


@pytest.fixture
def no_stats(monkeypatch):
    """Skip the batch's stat checks (about 1 s) where a test does not look at them."""
    monkeypatch.setattr(chaos_runner, "run_stat_checks", lambda tier: [])


def _failures(planted, tmp_path):
    """A private copy of the planted batch's failures directory."""
    return shutil.copytree(planted[1] / "failures", tmp_path / "failures")


# --- shrink -------------------------------------------------------------------------------


def test_shrink_reduces():
    big = generate(BIG_SEED, "deep")
    cfg = big.config
    assert len(cfg["shocks"]) == 3 and cfg["population"]["size"] == 9 and cfg["days"] == 4

    def still_fails(sc):
        return any(s["type"] == "rumour" for s in sc.config["shocks"])

    small = shrink(big, still_fails)
    assert [s["type"] for s in small.config["shocks"]] == ["rumour"]
    assert small.config["population"]["size"] < 9 and small.config["days"] < 4
    assert small.config["resources"] == [] and "personas" not in small.config["population"]
    assert small.config["measurement"]["individual"] == {} and small.config["measurement"]["group"] == {}
    assert small.seed == big.seed and small.tier == big.tier and small.expect == big.expect
    assert big.id in small.note  # names the scenario it was shrunk from
    # and describes the shrunk scenario, not the original one
    assert small.note == f"{describe(small.config)}; shrunk from {big.id}"
    c = small.config
    assert small.note.startswith(f"agents={c['population']['size']}; days={c['days']}; ")
    assert "shocks=rumour;" in small.note and "hostile_personas" not in small.note


def test_shrink_disables_modes_and_lowers_the_rate():
    big = generate(7, "fast")
    profiles = {n: m["chaos"] for n, m in big.config["models"].items() if m["backend"] == "chaos"}
    assert any(len(c["modes"]) > 1 for c in profiles.values())

    def still_fails(sc):  # some chaos profile still draws canaries at all
        return any(m["backend"] == "chaos" and m["chaos"]["rate"] > 0 and "canary" in m["chaos"]["modes"]
                   for m in sc.config["models"].values())  # fmt: skip

    small = shrink(big, still_fails)
    chaotic = [m["chaos"] for m in small.config["models"].values()
               if m["backend"] == "chaos" and m["chaos"]["rate"] > 0]  # fmt: skip
    assert len(chaotic) == 1 and list(chaotic[0]["modes"]) == ["canary"]
    assert chaotic[0]["rate"] < max(c["rate"] for c in profiles.values())


def test_shrink_keeps_the_scenario_when_nothing_smaller_fails():
    sc = generate(BIG_SEED, "deep")
    assert shrink(sc, lambda c: c == sc) is sc


def test_shrink_stops_at_its_attempt_budget():
    calls = []

    def still_fails(sc):
        calls.append(sc)
        return True

    shrink(generate(BIG_SEED, "deep"), still_fails, max_attempts=3)
    assert len(calls) == 3


def test_shrink_treats_a_raising_predicate_as_not_failing():
    def still_fails(sc):
        raise RuntimeError("boom")

    sc = generate(BIG_SEED, "deep")
    assert shrink(sc, still_fails) is sc


# --- batch, failure files and replay ------------------------------------------------------


def test_batch_writes_failure_and_replays(planted, tmp_path, monkeypatch):
    report, out = planted
    assert not report.ok and report.results[0].violations
    files = sorted((out / "failures").glob("*.json"))
    assert [p.name.split("-")[0] for p in files] == ["resources"] and report.failures == files
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert set(data) == {"harness_version", "scenario", "violation"}
    assert data["harness_version"] == HARNESS_VERSION
    assert data["violation"]["invariant"] == "resources"
    shrunk = Scenario.from_json(json.dumps(data["scenario"]))
    assert files[0].name == f"resources-{shrunk.id}.json"
    assert shrunk.note.endswith(f"shrunk from {generate(BUG_SEED, 'fast').id}")
    assert not (out / "work").exists()  # run directories are cleaned up

    monkeypatch.setattr(ResourceSystem, "take", _take_without_stock_check)
    [(path, violations)] = replay(files, tmp_path / "before")
    assert path == files[0]
    assert "resources" in {v.invariant for v in violations}
    monkeypatch.undo()
    assert replay(files, tmp_path / "after") == [(files[0], [])]


def test_failure_is_shrunk(planted):
    report, _ = planted
    [path] = report.failures
    small = json.loads(path.read_text(encoding="utf-8"))["scenario"]["config"]
    big = generate(BUG_SEED, "fast").config
    assert len(small["shocks"]) <= len(big["shocks"]) and len(small["resources"]) <= len(big["resources"])
    assert (small["population"]["size"], small["days"]) < (big["population"]["size"], big["days"]) or (
        len(small["resources"]) < len(big["resources"]))


def test_report_counts_every_mode_and_invariant(planted):
    report, _ = planted
    assert list(report.modes_seen) == list(MODES)
    assert list(report.invariants_run) == list(INVARIANT_IDS)
    assert report.seeds == [BUG_SEED] and len(report.results) == 1
    assert report.stat_checks and all(c.passed for c in report.stat_checks)
    assert report.seconds > 0


def test_promote_refuses_unfixed(planted, tmp_path, monkeypatch):
    failures = _failures(planted, tmp_path)
    corpus = tmp_path / "corpus"
    monkeypatch.setattr(ResourceSystem, "take", _take_without_stock_check)
    with pytest.raises(PromoteError, match="fix first"):
        promote(failures, corpus)
    assert not corpus.exists() or not any(corpus.iterdir())


def test_promote_copies_fixed(planted, tmp_path):
    failures = _failures(planted, tmp_path)
    corpus = tmp_path / "corpus"
    [src] = sorted(failures.glob("*.json"))
    assert promote(failures, corpus) == [corpus / src.name]
    assert (corpus / src.name).read_bytes() == src.read_bytes()
    assert promote(failures, corpus) == []  # already in the corpus: a no-op
    assert sorted(p.name for p in corpus.iterdir()) == [src.name]


def test_promote_skips_a_scenario_already_in_the_corpus_under_another_invariant(planted, tmp_path):
    failures = _failures(planted, tmp_path)
    corpus = tmp_path / "corpus"
    [src] = sorted(failures.glob("*.json"))
    corpus.mkdir()
    shutil.copy(src, corpus / src.name.replace("resources-", "analysis-"))
    assert promote(failures, corpus) == []


def test_promote_refuses_past_the_corpus_budget(planted, tmp_path, monkeypatch):
    failures = _failures(planted, tmp_path)
    corpus = tmp_path / "corpus"
    monkeypatch.setattr(chaos_runner, "CORPUS_BUDGET_SECONDS", 0.0)
    with pytest.raises(PromoteError, match="time budget"):
        promote(failures, corpus)
    assert not corpus.exists() or not any(corpus.iterdir())


def _failure_file(tmp_path, **changes):
    sc = generate(BUG_SEED, "fast")
    path = write_failure(tmp_path, sc, Violation("resources", "planted"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    return path


def test_stale_regression_fails_loudly(tmp_path):
    path = _failure_file(tmp_path, harness_version=HARNESS_VERSION - 1)
    with pytest.raises(ScenarioVersionError, match=str(path.name)) as e:
        replay([path], tmp_path / "work")
    assert str(path) in str(e.value)


def test_stale_scenario_inside_a_current_file_fails_loudly(tmp_path):
    path = _failure_file(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["scenario"]["harness_version"] = HARNESS_VERSION + 1
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ScenarioVersionError, match=str(path.name)):
        replay([path], tmp_path / "work")


@pytest.mark.parametrize("damage", ["not json", "[]", "missing", "renamed", "bad_violation"])
def test_invalid_regression_fails_loudly(tmp_path, damage):
    path = _failure_file(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if damage == "not json":
        path.write_text("{oops", encoding="utf-8")
    elif damage == "[]":
        path.write_text("[]", encoding="utf-8")
    elif damage == "missing":
        del data["violation"]
        path.write_text(json.dumps(data), encoding="utf-8")
    elif damage == "renamed":
        path = path.rename(path.with_name("resources-00000000.json"))
    else:
        data["violation"] = {"invariant": "no_such_invariant", "detail": "x"}
        path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RegressionFileError, match=path.name):
        replay([path], tmp_path / "work")


def test_failure_file_is_ascii_with_hostile_text_escaped(tmp_path):
    hostile = "\x1b[31mred\u202eevil\x00 \U0001f600"
    path = write_failure(tmp_path, generate(BUG_SEED, "fast"), Violation("resources", hostile))
    raw = path.read_bytes()
    assert raw.isascii() and b"\x1b" not in raw and b"\x00" not in raw
    assert json.loads(raw)["violation"]["detail"] == hostile  # escaped, not lost


def test_vacuous_batch_not_ok(tmp_path, monkeypatch, no_stats):
    real = chaos_runner.generate

    def no_chaos(seed, tier):
        sc = real(seed, tier)
        models = {name: ({**m, "chaos": {**m["chaos"], "rate": 0.0}} if m["backend"] == "chaos" else m)
                  for name, m in sc.config["models"].items()}  # fmt: skip
        return dataclasses.replace(sc, config={**sc.config, "models": models})

    monkeypatch.setattr(chaos_runner, "generate", no_chaos)
    report = run_batch("fast", n=2, budget_minutes=None, seed=2, workers=1, out=tmp_path)
    assert all(not r.violations for r in report.results)
    assert not report.ok
    assert report.modes_seen["ok"] > 0
    assert all(report.modes_seen[m] == 0 for m in MODES if m != "ok")
    text = format_report(report)
    assert "chaos modes never seen: " + ", ".join(m for m in MODES if m != "ok") in text
    assert report.invariants_run["locality"] == report.invariants_run["measurement_isolation"] == 0
    assert "invariants never exercised: locality, measurement_isolation" in text  # no canary to follow


def test_budget_stops_between_scenarios(tmp_path, no_stats):
    report = run_batch("fast", n=None, budget_minutes=1e-9, seed=0, workers=1, out=tmp_path)
    assert report.seeds == [0]  # the first scenario starts, then the budget is spent


def test_batch_needs_a_count_or_a_budget(tmp_path):
    with pytest.raises(ValueError, match="n or budget_minutes"):
        run_batch("fast", n=None, budget_minutes=None, seed=0, workers=1, out=tmp_path)


def test_pool_gives_the_same_results_as_in_process(tmp_path, no_stats):
    one = run_batch("fast", n=2, budget_minutes=None, seed=2, workers=1, out=tmp_path / "one")
    two = run_batch("fast", n=2, budget_minutes=None, seed=2, workers=2, out=tmp_path / "two")
    assert two.seeds == one.seeds == [2, 3]
    key = [(r.scenario_id, r.violations, r.modes_seen, r.invariants_run, r.checks) for r in one.results]
    assert [(r.scenario_id, r.violations, r.modes_seen, r.invariants_run, r.checks)
            for r in two.results] == key  # fmt: skip


# --- the terminal report ------------------------------------------------------------------


def test_report_escapes_hostile_text():
    hostile = "\x1b[31mred\u202eevil\r\n\x00"
    line = escape(hostile)
    assert line.isascii() and "\x1b" not in line and "\u202e" not in line and "\n" not in line
    assert "\\x1b[31m" in line and "\\u202e" in line
    long = escape("x" * 1000)
    assert len(long) <= 300 + len(" ... (1002 chars)") and long.startswith("'xxx")

    report = BatchReport(results=[], failures=[], modes_seen={m: 1 for m in MODES},
                         invariants_run={i: 1 for i in INVARIANT_IDS}, stat_checks=[], seconds=1.0,
                         ok=False)  # fmt: skip
    from llm_island.chaos.execute import ScenarioResult

    report.results.append(ScenarioResult("abcd1234", [Violation("robustness", hostile)]))
    report.seeds.append(5)
    text = format_report(report)
    assert text.isascii() and "\x1b" not in text and "\x00" not in text
    assert "seed 5" in text and "\\x1b[31m" in text


# --- the CLI ------------------------------------------------------------------------------


def test_cli_run_prints_the_report_and_exits_by_ok(tmp_path, no_stats):
    """Seeds 0..1 make no chaos call, so the batch is not ok; the report still lists every count."""
    result = CliRunner().invoke(main, ["chaos", "run", "--tier", "fast", "--n", "2", "--out", str(tmp_path)])
    assert result.exit_code == 1, result.output
    for name in (*MODES, *INVARIANT_IDS):
        assert name in result.output
    assert "NOT OK: chaos modes never seen" in result.output


def test_cli_run_passes_its_options_and_exits_zero_when_ok(tmp_path, monkeypatch):
    seen = {}

    def fake(tier, **kw):
        seen.update(tier=tier, **kw)
        return BatchReport(results=[], failures=[], modes_seen={m: 1 for m in MODES},
                           invariants_run={i: 1 for i in INVARIANT_IDS}, stat_checks=[], seconds=0.0,
                           ok=True)  # fmt: skip

    monkeypatch.setattr(chaos_runner, "run_batch", fake)
    args = ["chaos", "run", "--tier", "deep", "--budget-minutes", "2.5", "--seed", "7", "--workers", "3",
            "--scenario-timeout", "90", "--out", str(tmp_path)]  # fmt: skip
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert seen == {"tier": "deep", "n": None, "budget_minutes": 2.5, "seed": 7, "workers": 3, "out": tmp_path,
                    "scenario_timeout": 90.0}  # fmt: skip
    assert result.output.rstrip().endswith("OK")
    seen.clear()
    result = CliRunner().invoke(main, ["chaos", "run", "--tier", "fast", "--n", "1", "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert seen["scenario_timeout"] is None  # run_batch's default; with --workers 1 none applies


def test_cli_run_help_states_the_scenario_timeout_default():
    result = CliRunner().invoke(main, ["chaos", "run", "--help"])
    assert f"[default: {chaos_runner.SCENARIO_TIMEOUT_S:g}]" in " ".join(result.output.split())


def test_cli_run_needs_n_or_budget(tmp_path):
    result = CliRunner().invoke(main, ["chaos", "run", "--tier", "fast", "--out", str(tmp_path)])
    assert result.exit_code != 0 and "--n" in result.output


def test_cli_replay_and_promote(planted, tmp_path, monkeypatch):
    failures = _failures(planted, tmp_path)
    [path] = sorted(failures.glob("*.json"))
    corpus = tmp_path / "corpus"
    monkeypatch.setattr(ResourceSystem, "take", _take_without_stock_check)
    result = CliRunner().invoke(main, ["chaos", "replay", str(path)])
    assert result.exit_code == 1 and "FAIL" in result.output and "resources" in result.output
    result = CliRunner().invoke(main, ["chaos", "promote", str(failures), "--corpus", str(corpus)])
    assert result.exit_code == 1 and "fix first" in result.output
    monkeypatch.undo()
    result = CliRunner().invoke(main, ["chaos", "replay", str(failures)])  # a directory: its files
    assert result.exit_code == 0 and "PASS" in result.output
    result = CliRunner().invoke(main, ["chaos", "promote", str(failures), "--corpus", str(corpus)])
    assert result.exit_code == 0 and (corpus / path.name).exists()


def test_cli_promote_budget_error_escapes_the_corpus_path(planted, tmp_path, monkeypatch):
    failures = _failures(planted, tmp_path)
    corpus = tmp_path / "corpus\x1b[31m"
    monkeypatch.setattr(chaos_runner, "CORPUS_BUDGET_SECONDS", 0.0)
    result = CliRunner().invoke(main, ["chaos", "promote", str(failures), "--corpus", str(corpus)])
    assert result.exit_code == 1 and "time budget" in result.output
    assert "\x1b" not in result.output and "\\x1b[31m" in result.output


def test_cli_replay_stale_file_exits_nonzero(tmp_path):
    path = _failure_file(tmp_path, harness_version=HARNESS_VERSION - 1)
    result = CliRunner().invoke(main, ["chaos", "replay", str(path)])
    assert result.exit_code != 0 and path.name in result.output


def test_cli_replay_of_an_empty_corpus_exits_zero(tmp_path):
    corpus = tmp_path / "regressions"
    corpus.mkdir()
    (corpus / ".gitkeep").touch()
    result = CliRunner().invoke(main, ["chaos", "replay", str(corpus)])
    assert result.exit_code == 0, result.output
    assert "0 file(s) replayed" in result.output


def test_corpus_dir_is_the_checkout_corpus_whatever_the_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert chaos_runner.CORPUS_DIR == Path(__file__).resolve().parent / "chaos" / "regressions"
    assert chaos_runner.CORPUS_DIR.is_dir()


# --- shrink drift (review C1, M1) ---------------------------------------------------------


def _lenient_scarcity(world, shock, tick, rng):
    """The planted gate bug: a resource_scarcity shock naming an unknown resource is accepted."""
    try:
        return REAL_SCARCITY(world, shock, tick, rng)
    except ConfigError:
        return [], {"resource": shock.params.get("resource")}, []


REAL_SCARCITY = shocks.SHOCKS["resource_scarcity"]


def test_config_error_failure_keeps_its_mutation(tmp_path, monkeypatch, no_stats):
    """A gate that accepts a bad config: the saved file still holds the bad shock, fails
    with the bug and passes once the bug is removed."""
    original = generate(GATE_SEED, "fast")
    assert original.expect == "config_error" and "mutation=unknown_resource" in original.note
    monkeypatch.setitem(shocks.SHOCKS, "resource_scarcity", _lenient_scarcity)
    report = run_batch("fast", n=1, budget_minutes=None, seed=GATE_SEED, workers=1, out=tmp_path / "out")
    [path] = report.failures
    assert path.name.startswith("config_gate-")
    saved = json.loads(path.read_text(encoding="utf-8"))["scenario"]
    assert saved == dataclasses.asdict(original)  # not shrunk: the mutation is still there
    assert any(s["params"].get("resource") == "no_such_resource" for s in saved["config"]["shocks"])
    [(_, before)] = replay([path], tmp_path / "before")
    assert "config_gate" in {v.invariant for v in before}
    monkeypatch.undo()
    assert replay([path], tmp_path / "after") == [(path, [])]


def _two_job_losses() -> Scenario:
    """Fast seed 0 over 3 days with two job losses: an employed agent on day 2, then everyone on
    day 3. Valid; but squeezed into fewer days the second one fires first, and the first then
    names an unemployed agent, which the test plants as a second bug (a KeyError, as `_job_loss`
    raised before Task 8)."""
    sc = generate(0, "fast")
    cfg = copy.deepcopy(sc.config)
    exp = ExperimentConfig.model_validate(cfg)
    world = _dry_world(exp, agent_ids(exp))
    employed = sorted(a for a in world.agents if world.agents[a].employed)
    tpd = cfg["ticks_per_day"]
    cfg["days"] = 3
    cfg["shocks"] = [
        {"type": "job_loss", "day": 2, "tick": tpd - 1, "targets": {"agents": [employed[0]]}, "params": {}},
        {"type": "job_loss", "day": 3, "tick": 0, "targets": {}, "params": {}},
    ]
    return dataclasses.replace(sc, config=cfg)


def test_shrink_does_not_hop_to_another_bug(tmp_path, monkeypatch, no_stats):
    """A planted gate bug (two job losses rejected) must not shrink into a second planted bug
    (the pre-Task-8 `_job_loss` KeyError): that file would still fail after the first is fixed."""
    from llm_island.chaos import execute

    real_gate = execute.validate_run_config
    real_job_loss = shocks.SHOCKS["job_loss"]

    def planted_job_loss(world, shock, tick, rng):
        targets, details, pool = real_job_loss(world, shock, tick, rng)
        if details.get("not_employed"):
            raise KeyError(details["not_employed"][0])
        return targets, details, pool

    def planted_gate(cfg):
        real_gate(cfg)
        if sum(s.type == "job_loss" for s in cfg.shocks) >= 2:
            raise ConfigError("planted: two job losses are rejected")

    big = _two_job_losses()
    monkeypatch.setattr(chaos_runner, "generate", lambda seed, tier: big)
    monkeypatch.setattr(execute, "validate_run_config", planted_gate)
    monkeypatch.setitem(shocks.SHOCKS, "job_loss", planted_job_loss)
    report = run_batch("fast", n=1, budget_minutes=None, seed=0, workers=1, out=tmp_path / "out")
    [path] = report.failures
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["violation"]["detail"] == "unexpected ConfigError: planted: two job losses are rejected"
    assert data["scenario"]["config"]["days"] == 3  # fewer days would hit the KeyError instead
    assert {v.invariant for _, vs in replay([path], tmp_path / "before") for v in vs} == {"config_gate"}
    monkeypatch.undo()
    assert replay([path], tmp_path / "after") == [(path, [])]


def test_failure_signature_ignores_numbers_and_quoted_text():
    from llm_island.chaos.runner import failure_signature

    a = Violation("resources", "negative or invalid stock: 'r0' holds -2.0 at the end of day 1")
    b = Violation("resources", "negative or invalid stock: 'r1' holds -7.5 at the end of day 2")
    c = Violation("resources", "stock not conserved: 'r0' holds 1 at the end of day 1")
    d = Violation("config_gate", "validation raised something other than ConfigError: KeyError: 'a00'")
    e = Violation("config_gate", "unexpected ConfigError: planted: two job losses are rejected")
    assert failure_signature(a) == failure_signature(b)
    assert len({failure_signature(x) for x in (a, c, d, e)}) == 4


# --- harness errors (review M4, M6) -------------------------------------------------------


def test_batch_clears_old_failures(planted, tmp_path, no_stats):
    out = tmp_path / "out"
    shutil.copytree(planted[1] / "failures", out / "failures")
    report = run_batch("fast", n=1, budget_minutes=None, seed=2, workers=1, out=out)
    assert report.failures == [] and list((out / "failures").glob("*.json")) == []


def test_unwritable_failure_is_reported_not_raised(tmp_path, monkeypatch, no_stats):
    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(ResourceSystem, "take", _take_without_stock_check)
    monkeypatch.setattr(chaos_runner, "write_failure", broken)
    report = run_batch("fast", n=2, budget_minutes=None, seed=BUG_SEED, workers=1, out=tmp_path)
    assert report.seeds == [BUG_SEED, BUG_SEED + 1] and not report.ok and report.failures == []
    assert report.harness_errors and all("disk full" in e for e in report.harness_errors)
    assert report.harness_errors[0].startswith(f"seed {BUG_SEED}:")
    assert "harness error" in format_report(report)


def test_failing_shrink_saves_the_unshrunk_scenario(tmp_path, monkeypatch, no_stats):
    def broken(*args, **kwargs):
        raise RuntimeError("shrinker bug")

    monkeypatch.setattr(ResourceSystem, "take", _take_without_stock_check)
    monkeypatch.setattr(chaos_runner, "shrink", broken)
    report = run_batch("fast", n=1, budget_minutes=None, seed=BUG_SEED, workers=1, out=tmp_path)
    assert [p.name for p in report.failures] == [f"resources-{generate(BUG_SEED, 'fast').id}.json"]
    assert len(report.harness_errors) == 1 and "shrinker bug" in report.harness_errors[0]


def test_a_worker_exception_is_reported_not_raised():
    class Failed:
        def result(self):
            raise EOFError("the result could not be read back")

    result, failures, errors = chaos_runner._collect(5, Failed())
    assert result.scenario_id == "seed-5" and result.violations == [] and failures == []
    assert errors == ["seed 5: the worker failed: EOFError: the result could not be read back"]


DIED = ("seed {seed}: its worker process died while running it, and again when it ran alone "
        "(killed, crashed or exited)")


def test_a_worker_that_dies_is_a_harness_error_of_its_seed_only(tmp_path, monkeypatch, no_stats):
    """Seed 1's worker calls os._exit while seed 0 runs beside it: the pool loses both, each
    runs again on its own, and only seed 1 is a harness error; the batch completes."""
    monkeypatch.setattr(chaos_runner, "run_one", chaos_pool_tasks.dies_on_seed_1)
    report = run_batch("fast", n=2, budget_minutes=None, seed=0, workers=2, out=tmp_path)
    assert report.seeds == [0, 1]
    assert [r.scenario_id for r in report.results] == ["stub-0", "seed-1"]
    assert report.harness_errors == [DIED.format(seed=1)]
    assert not report.ok and "harness error" in format_report(report)


def test_a_scenario_past_the_time_limit_is_stopped_and_a_harness_error(tmp_path, monkeypatch, no_stats, capfd):
    """Seed 0 hangs: its worker is stopped after the limit, and seed 1, lost with the pool
    while it ran, runs again and keeps its real result; the batch completes promptly."""
    monkeypatch.setattr(chaos_runner, "run_one", chaos_pool_tasks.hangs_on_seed_0)
    report = run_batch("fast", n=2, budget_minutes=None, seed=0, workers=2, out=tmp_path, scenario_timeout=0.5)
    assert report.seeds == [0, 1]
    assert [r.scenario_id for r in report.results] == ["seed-0", "stub-1"]
    assert report.harness_errors == [
        "seed 0: did not finish within the per-scenario limit of 0.5 s; its worker process was stopped"]
    assert not (tmp_path / "seed-1-was-not-stopped").exists()  # stopped with the pool, not waited for
    err = capfd.readouterr().err
    assert "seed 0 ran past its limit of 0.5 s" in err and "hangs_on_seed_0" in err  # where it hung


def test_scenario_timeout_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="scenario_timeout"):
        run_batch("fast", n=1, budget_minutes=None, seed=0, workers=2, out=tmp_path, scenario_timeout=0)


def _runs(out: Path, seed: int) -> int:
    runs = out / f"seed-{seed}-runs"
    return len(runs.read_text()) if runs.exists() else 0


def test_a_lone_lost_seed_is_blamed_only_when_it_dies_again_alone(tmp_path, monkeypatch, no_stats):
    """With one seed in flight its worker's death is not yet its fault: it runs once more on
    its own, and only a second death makes it a harness error."""
    monkeypatch.setattr(chaos_runner, "run_one", chaos_pool_tasks.seed_0_dies_every_time)
    report = run_batch("fast", n=1, budget_minutes=None, seed=0, workers=2, out=tmp_path)
    assert report.harness_errors == [DIED.format(seed=0)]
    assert _runs(tmp_path, 0) == 2


def test_a_worker_killed_from_outside_blames_no_seed(tmp_path, monkeypatch, no_stats, capfd):
    """A death that does not recur when the seed runs alone (a signal, an out-of-memory kill)
    leaves the report as if it never happened, and is noted on stderr."""
    monkeypatch.setattr(chaos_runner, "run_one", chaos_pool_tasks.seed_0_dies_the_first_time)
    report = run_batch("fast", n=1, budget_minutes=None, seed=0, workers=2, out=tmp_path)
    assert report.harness_errors == [] and [r.scenario_id for r in report.results] == ["stub-0"]
    assert _runs(tmp_path, 0) == 2
    err = capfd.readouterr().err
    assert "seed 0" in err and "no seed is blamed" in err


def test_a_frozen_worker_is_killed_after_the_limit_and_its_grace(tmp_path, monkeypatch, no_stats):
    """Workers that stop (SIGSTOP), so their own watchdogs cannot fire, are killed from the batch
    once a scenario is `scenario_timeout` plus a grace period overdue. Run alone, seed 0 freezes
    again, so it is a harness error; seed 1 does not, so it keeps its result."""
    monkeypatch.setattr(chaos_runner, "run_one", chaos_pool_tasks.seed_0_freezes_and_seed_1_once)
    monkeypatch.setattr(chaos_runner, "BACKSTOP_GRACE_S", 0.3)
    report = run_batch("fast", n=2, budget_minutes=None, seed=0, workers=2, out=tmp_path, scenario_timeout=0.3)
    assert [r.scenario_id for r in report.results] == ["seed-0", "stub-1"]
    assert report.harness_errors == [
        ("seed 0: did not finish within the per-scenario limit of 0.3 s, and its worker process stopped "
         "responding, also when it ran alone; the batch killed it")]  # fmt: skip
    assert _runs(tmp_path, 0) == 2 and _runs(tmp_path, 1) == 2


def test_the_warm_up_must_start_every_worker(tmp_path, monkeypatch, no_stats):
    """Workers that do not all start (fewer distinct processes than `workers`) are retried, then
    reported as a harness error of the batch; nothing is raised."""
    monkeypatch.setattr(chaos_runner, "_new_children", lambda before: set())  # none seen to start
    report = run_batch("fast", n=2, budget_minutes=None, seed=0, workers=2, out=tmp_path)
    assert report.results == [] and not report.ok
    assert report.harness_errors == [
        ("the batch stopped: the worker pool could not be started: 0 of 2 worker processes started, "
         f"in each of {chaos_runner.POOL_START_TRIES} tries")]  # fmt: skip


def test_a_pool_that_cannot_start_is_a_harness_error(tmp_path, monkeypatch, no_stats):
    monkeypatch.setattr(chaos_runner, "WARM_UP", chaos_pool_tasks.exit_at_once)
    report = run_batch("fast", n=2, budget_minutes=None, seed=0, workers=2, out=tmp_path)
    assert report.results == [] and len(report.harness_errors) == 1
    assert report.harness_errors[0].startswith(
        "the batch stopped: the worker pool could not be started: BrokenProcessPool")


def test_seeds_waiting_for_a_new_pool_are_reported_when_it_cannot_start(tmp_path, monkeypatch, no_stats):
    """The pool breaks (seed 1 dies), and the next one cannot start: both seeds lost with the
    first pool are harness errors, not missing from the report."""
    starts = []
    real = chaos_runner._start_pool

    def first_only(workers, context):
        starts.append(1)
        if len(starts) > 1:
            raise chaos_runner.PoolStartError("no more processes")
        return real(workers, context)

    monkeypatch.setattr(chaos_runner, "run_one", chaos_pool_tasks.dies_on_seed_1)
    monkeypatch.setattr(chaos_runner, "_start_pool", first_only)
    report = run_batch("fast", n=2, budget_minutes=None, seed=0, workers=2, out=tmp_path)
    assert report.seeds == [0, 1]
    assert report.harness_errors == [
        "seed 0: lost when a worker process died, and not run again: no more processes",
        "seed 1: lost when a worker process died, and not run again: no more processes",
        "the batch stopped: no more processes"]  # fmt: skip


def test_an_interrupt_kills_the_workers_without_waiting_for_their_scenarios(tmp_path, monkeypatch):
    """Ctrl-C (here raised by the budget check) cancels what has not started and kills the
    worker processes, rather than waiting up to the time limit for the scenarios in flight."""
    monkeypatch.setattr(chaos_runner, "run_one", chaos_pool_tasks.seed_0_sleeps)

    def more(k):
        if k == 2:
            raise KeyboardInterrupt
        return True

    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        chaos_runner._run_pool(0, "fast", tmp_path, 2, more, 3600.0)
    assert time.monotonic() - t0 < 10
    pid = int((tmp_path / "seed-0-pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_an_interrupt_during_pool_start_kills_its_workers(monkeypatch):
    """Ctrl-C while the workers start (here a timer's KeyboardInterrupt during a warm-up task
    that never finishes) stops them and is raised; no worker outlives it (CodeAnt #29, 1)."""
    monkeypatch.setattr(chaos_runner, "WARM_UP", chaos_pool_tasks.sleep_an_hour)
    before = {p.pid for p in multiprocessing.active_children()}

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    old = signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, 0.3)
    try:
        t0 = time.monotonic()
        with pytest.raises(KeyboardInterrupt):
            chaos_runner._start_pool(2, multiprocessing.get_context("spawn"))
        assert time.monotonic() - t0 < 10
        assert {p.pid for p in multiprocessing.active_children()} - before == set()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
        for p in multiprocessing.active_children():  # so a failing run does not hang pytest's exit
            if p.pid not in before:
                p.kill()


@pytest.mark.parametrize("value", [math.inf, math.nan, 1e300, 86400.5, 0, -1])
def test_scenario_timeout_must_be_a_finite_time_the_watchdog_can_take(tmp_path, monkeypatch, value):
    """faulthandler cannot schedule inf, NaN or a huge timeout: every worker would fail
    (CodeAnt #29, 2), so the batch refuses them up front."""
    monkeypatch.setattr(chaos_runner, "_run_pool", lambda *a: pytest.fail("the batch ran"))
    with pytest.raises(ValueError, match="scenario_timeout"):
        run_batch("fast", n=1, budget_minutes=None, seed=0, workers=2, out=tmp_path, scenario_timeout=value)


def test_the_longest_scenario_timeout_is_accepted(tmp_path, monkeypatch, no_stats):
    seen = []
    monkeypatch.setattr(chaos_runner, "_run_pool", lambda *args: seen.append(args[-1]) or ({}, []))
    limit = chaos_runner.MAX_SCENARIO_TIMEOUT_S
    run_batch("fast", n=1, budget_minutes=None, seed=0, workers=2, out=tmp_path, scenario_timeout=limit)
    assert seen == [limit]


@pytest.mark.parametrize("value", [math.inf, math.nan, 0, -1])
def test_budget_minutes_must_be_finite_and_positive(tmp_path, monkeypatch, value):
    """An infinite budget never stops a budget-only batch; NaN stops it after one scenario."""
    monkeypatch.setattr(chaos_runner, "run_one", lambda *a: pytest.fail("the batch ran"))
    with pytest.raises(ValueError, match="budget_minutes"):
        run_batch("fast", n=None, budget_minutes=value, seed=0, workers=1, out=tmp_path)


@pytest.mark.parametrize("value", [1e300, 10080.5])
def test_budget_minutes_has_a_cap_and_says_why(tmp_path, monkeypatch, value):
    """A finite but absurd budget would keep a budget-only batch running practically forever
    (and past about 3e306 minutes its deadline overflows to inf)."""
    monkeypatch.setattr(chaos_runner, "run_one", lambda *a: pytest.fail("the batch ran"))
    with pytest.raises(ValueError, match="budget_minutes must be .* at most 10080 .*would never stop"):
        run_batch("fast", n=None, budget_minutes=value, seed=0, workers=1, out=tmp_path)


def test_the_longest_budget_is_accepted(tmp_path, monkeypatch, no_stats):
    seen = []
    monkeypatch.setattr(chaos_runner, "_run_pool", lambda *args: seen.append(args) or ({}, []))
    run_batch("fast", n=None, budget_minutes=chaos_runner.MAX_BUDGET_MINUTES, seed=0, workers=2, out=tmp_path)
    assert len(seen) == 1


def test_scenario_timeout_error_says_why_it_has_a_cap(tmp_path):
    with pytest.raises(ValueError, match="faulthandler watchdog"):
        run_batch("fast", n=1, budget_minutes=None, seed=0, workers=2, out=tmp_path, scenario_timeout=1e300)


@pytest.mark.parametrize(("option", "why"), [(["--budget-minutes", "1e300"], "would never stop"),
                                             (["--budget-minutes", "10080.5"], "would never stop"),
                                             (["--scenario-timeout", "1e300"], "faulthandler watchdog")])  # fmt: skip
def test_cli_run_refuses_times_past_their_caps_and_says_why(tmp_path, option, why, monkeypatch):
    monkeypatch.setattr(chaos_runner, "run_batch", lambda *a, **kw: pytest.fail("run_batch was called"))
    args = ["chaos", "run", "--tier", "fast", "--n", "1", "--workers", "2", *option, "--out", str(tmp_path)]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 2, result.output
    assert option[0] in result.output and why in " ".join(result.output.split())


@pytest.mark.parametrize("option", [["--scenario-timeout", "inf"], ["--scenario-timeout", "nan"],
                                    ["--scenario-timeout", "1e300"], ["--budget-minutes", "inf"],
                                    ["--budget-minutes", "nan"]])  # fmt: skip
def test_cli_run_refuses_non_finite_or_out_of_range_times(tmp_path, option, monkeypatch):
    monkeypatch.setattr(chaos_runner, "run_batch", lambda *a, **kw: pytest.fail("run_batch was called"))
    args = ["chaos", "run", "--tier", "fast", "--n", "1", "--workers", "2", *option, "--out", str(tmp_path)]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 2, result.output
    assert option[0] in result.output


def test_a_scenario_timeout_with_one_worker_is_refused(tmp_path):
    """In this process a scenario cannot be stopped safely, so a limit there would be a lie."""
    with pytest.raises(ValueError, match="needs workers >= 2"):
        run_batch("fast", n=1, budget_minutes=None, seed=0, workers=1, out=tmp_path, scenario_timeout=5)


def test_a_pool_uses_the_default_scenario_timeout(tmp_path, monkeypatch, no_stats):
    seen = []
    monkeypatch.setattr(chaos_runner, "_run_pool", lambda *args: seen.append(args[-1]) or ({}, []))
    run_batch("fast", n=1, budget_minutes=None, seed=0, workers=2, out=tmp_path)
    assert seen == [chaos_runner.SCENARIO_TIMEOUT_S]


def test_cli_run_refuses_a_scenario_timeout_with_one_worker(tmp_path):
    result = CliRunner().invoke(main, ["chaos", "run", "--tier", "fast", "--n", "1", "--scenario-timeout", "5",
                                       "--out", str(tmp_path)])  # fmt: skip
    assert result.exit_code == 2 and "--scenario-timeout needs --workers 2 or more" in result.output


def test_a_scenario_that_cannot_run_is_reported_not_raised(tmp_path, monkeypatch, no_stats):
    def broken(seed, tier):
        raise KeyError("generator bug")

    monkeypatch.setattr(chaos_runner, "generate", broken)
    report = run_batch("fast", n=2, budget_minutes=None, seed=0, workers=1, out=tmp_path)
    assert report.seeds == [0, 1] and not report.ok
    assert report.harness_errors == [f"seed {s}: the harness could not run it: KeyError: 'generator bug'"
                                     for s in (0, 1)]  # fmt: skip
