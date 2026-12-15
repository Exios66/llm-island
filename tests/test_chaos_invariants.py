import dataclasses
import json
import random
import shutil

import pytest

from llm_island.chaos import CANARY_RE
from llm_island.chaos import invariants as inv
from llm_island.chaos.execute import build_context, modes_seen, run_scenario
from llm_island.chaos.invariants import INVARIANTS, RunContext, Violation
from llm_island.chaos.scenario import Scenario, generate
from llm_island.config import ExperimentConfig
from llm_island.llm.base import _extract_object

ALL_IDS = ["robustness", "locality", "measurement_isolation", "resources", "config_gate",
           "determinism", "concurrency", "budget", "log_schema", "measures", "audit", "analysis"]  # fmt: skip
CANARY_FREE = ("locality", "measurement_isolation")  # nothing to follow without chaos canaries
MOCK_SEED = 0  # fast, completed, mock profiles only: no canaries
AUDIT_SEED = 5  # fast, hostile personas; its audit has both OK and INCOMPLETE dimensions
# Fixed fast seeds with expect == "runs": a completed run, one ended by an injected permanent
# provider error (during persona generation), and one ended by its call budget.
CLEAN_SEEDS = (7, 4, 11)
BASE_SEED = 7  # completed, many chaos modes, with determinism and concurrency re-runs
# Deep seed 12 completes with a narration call whose every attempt failed to parse.
PARSE_SEED, PARSE_PURPOSE = 12, "narration"
# Fast seeds whose completed run holds a gave-up group for each parse-checked purpose.
PARSE_SEEDS = {"intent": 13, "narration": 13, "utterance": 97, "tone": 68, "questionnaire": 7}
PROVIDER_ERROR_SEED = 1  # deep: ends with an injected permanent error on a simulation call
CONFIG_ERROR_SEED = 10  # expect == "config_error"


@pytest.fixture(scope="module")
def base(tmp_path_factory) -> RunContext:
    sc = generate(BASE_SEED, "fast")
    assert sc.expect == "runs" and sc.check_determinism and sc.check_concurrency
    ctx = build_context(sc, tmp_path_factory.mktemp("base"))
    assert ctx.run_dir is not None and ctx.rerun_dir is not None and ctx.concurrent_dir is not None
    return ctx


def _copy(ctx: RunContext, tmp_path, **changes) -> RunContext:
    """A copy of `ctx` whose run directory (and re-run directories) can be corrupted freely."""
    fields = dict(ctx.__dict__)
    for name in ("run_dir", "rerun_dir", "concurrent_dir"):
        if fields[name] is not None:
            fields[name] = shutil.copytree(fields[name], tmp_path / name)
    fields.update(changes)
    return RunContext(**fields)


def _lines(path):
    return path.read_text(encoding="utf-8").splitlines(keepends=True)


def _rewrite_run_end(run_dir, **fields):
    path = run_dir / "events.jsonl"
    lines = _lines(path)
    end = json.loads(lines[-1])
    end.update(fields)
    lines[-1] = json.dumps(end, sort_keys=True) + "\n"
    path.write_text("".join(lines), encoding="utf-8")


def _ids(violations):
    return {v.invariant for v in violations}


# --- the whole pipeline ------------------------------------------------------------------


# Invariants each clean seed cannot exercise besides the canary ones: seeds 4 and 11 get no
# concurrency re-run (permanent errors are possible), and seed 4 ends before any resource or
# measure record is written.
CLEAN_UNEXERCISED = {7: set(), 4: {"concurrency", "resources", "measures"}, 11: {"concurrency"}}


@pytest.mark.parametrize("seed", CLEAN_SEEDS)
def test_clean_scenario_has_no_violations(seed, tmp_path):
    sc = generate(seed, "fast")
    assert sc.expect == "runs"
    result = run_scenario(sc, tmp_path)
    assert result.violations == []
    assert set(ALL_IDS) - set(CANARY_FREE) - CLEAN_UNEXERCISED[seed] <= set(result.invariants_run)
    assert not CLEAN_UNEXERCISED[seed] & set(result.invariants_run)
    assert result.scenario_id == sc.id
    assert result.seconds > 0


def test_base_scenario_exercises_every_invariant(base, tmp_path):
    from llm_island.chaos.execute import check

    ctx = _copy(base, tmp_path)
    assert check(ctx, ALL_IDS) == []
    assert ctx.unexercised == frozenset()
    assert ctx.checks["locality.comparisons"] > 0
    assert ctx.checks["resources.conservation_checks"] > 0
    assert ctx.checks["resources.pending_rule_checks"] > 0  # its run ends with a rule pending


def test_scenario_result_reports_check_counts(tmp_path):
    result = run_scenario(generate(BASE_SEED, "fast"), tmp_path, only={"locality", "resources"})
    assert set(result.checks) == {"locality.comparisons", "resources.cap_checks",
                                  "resources.conservation_checks", "resources.pending_rule_checks"}  # fmt: skip
    assert result.checks["locality.comparisons"] > 0
    assert result.checks["resources.cap_checks"] == 0  # no rule is ever adopted in this run


def test_read_events_names_the_file_and_read_records_skips_bad_lines(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n{broken\n\n[1, 2]\n{"b": NaN}\n', encoding="utf-8")
    records, problems = inv.read_events(path)
    assert len(records) == 2 and len(problems) == 2
    assert problems[0].startswith("x.jsonl line 2 is not valid JSON")
    assert problems[1].startswith("x.jsonl line 4 is not a JSON object")
    assert inv.read_records(path) == records
    assert inv.read_records(tmp_path / "missing.jsonl") == []


def test_audit_and_analysis_leave_the_logs_unchanged(base, tmp_path):
    """They write only `audit/` and `metrics/`, so no other checker sees their output."""
    ctx = _copy(base, tmp_path)

    def snapshot():
        return {p.relative_to(ctx.run_dir).as_posix(): p.read_bytes()
                for p in sorted(ctx.run_dir.rglob("*")) if p.is_file()}  # fmt: skip

    before = snapshot()
    assert inv.check_audit(ctx) == [] and inv.check_analysis(ctx) == []
    after = snapshot()
    assert {k: v for k, v in after.items() if k in before} == before
    assert {k.split("/")[0] for k in set(after) - set(before)} == {"audit", "metrics"}


def test_unexercised_invariants_are_not_counted_as_run(tmp_path):
    result = run_scenario(generate(MOCK_SEED, "fast"), tmp_path)
    assert result.violations == []
    assert result.invariants_run == [i for i in ALL_IDS if i not in CANARY_FREE]


def test_only_the_config_gate_exercised_without_a_run(tmp_path):
    result = run_scenario(generate(CONFIG_ERROR_SEED, "fast"), tmp_path)
    assert result.violations == []
    assert result.invariants_run == ["config_gate"]


def test_modes_seen_counted_from_call_log(base):
    sc = generate(BASE_SEED, "fast")
    result = run_scenario(sc, base.run_dir.parents[3] / "again", only={"log_schema"})
    assert result.modes_seen.get("ok", 0) > 0
    assert sum(result.modes_seen.values()) > result.modes_seen["ok"]  # chaos modes too
    assert result.invariants_run == ["log_schema"]


def test_provider_error_counted_as_mode(tmp_path):
    result = run_scenario(generate(PROVIDER_ERROR_SEED, "deep"), tmp_path, only={"robustness"})
    assert result.modes_seen.get("provider_error") == 1
    assert result.violations == []


def test_persona_calls_not_counted_as_modes(tmp_path):
    result = run_scenario(generate(4, "fast"), tmp_path, only={"robustness"})
    assert result.modes_seen == {}  # the permanent error hit persona generation, logged apart
    assert result.violations == []


def test_registry_order():
    order = ["robustness", "locality", "measurement_isolation", "resources", "config_gate",
             "determinism", "concurrency", "budget", "log_schema", "measures", "audit", "analysis"]  # fmt: skip
    assert list(INVARIANTS) == order == ALL_IDS


def test_unknown_invariant_rejected(tmp_path):
    with pytest.raises(ValueError, match="no_such"):
        run_scenario(generate(BASE_SEED, "fast"), tmp_path, only={"no_such"})


# --- robustness ----------------------------------------------------------------------------


def test_robustness_detects_missing_run_end(base, tmp_path):
    ctx = _copy(base, tmp_path)
    path = ctx.run_dir / "events.jsonl"
    path.write_text("".join(_lines(path)[:-1]), encoding="utf-8")
    found = inv.check_robustness(ctx)
    assert found and _ids(found) == {"robustness"}
    assert any("run_end" in v.detail for v in found)


def test_robustness_detects_bad_reason(base, tmp_path):
    ctx = _copy(base, tmp_path)
    _rewrite_run_end(ctx.run_dir, reason="gave_up")
    assert any("gave_up" in v.detail for v in inv.check_robustness(ctx))


@pytest.mark.parametrize("error, says", [
    ("interrupted (SIGINT)", "run_single_checked returned error None but run_end.error is 'interrupted (SIGINT)'"),
    ("KeyboardInterrupt", "run_end.reason is interrupted but run_end.error is 'KeyboardInterrupt'"),
])
def test_robustness_knows_the_interrupted_reason(base, tmp_path, error, says):
    """A known reason, with its own error; logged in a scenario it means an interrupt was
    swallowed (run_single_checked raises it), which robustness reports."""
    ctx = _copy(base, tmp_path)
    _rewrite_run_end(ctx.run_dir, reason="interrupted", error=error)
    details = [v.detail for v in inv.check_robustness(ctx)]
    assert any(says in d for d in details), details
    assert not any("not one of" in d and "reason is 'interrupted'" in d for d in details)


def test_robustness_detects_unexplained_error(base, tmp_path):
    # Everything else agrees (ctx.error equals run_end.error, and the call log records the
    # error), so only the type filter can reject it.
    error = "KeyError: 'a03'"
    ctx = _copy(base, tmp_path, error=error)
    _rewrite_run_end(ctx.run_dir, reason="error", error=error)
    with (ctx.run_dir / "llm_calls.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"error": error}) + "\n")
    found = inv.check_robustness(ctx)
    assert [v.invariant for v in found] == ["robustness"]
    assert "not an injected provider error" in found[0].detail and "KeyError" in found[0].detail


def test_robustness_detects_non_json_events_line(base, tmp_path):
    ctx = _copy(base, tmp_path)
    path = ctx.run_dir / "events.jsonl"
    lines = _lines(path)
    lines[1] = "{broken\n"
    path.write_text("".join(lines), encoding="utf-8")
    found = inv.check_robustness(ctx)  # must report directly, not raise
    assert len(found) == 1 and "events.jsonl line 2 is not valid JSON" in found[0].detail


def test_robustness_detects_chaos_error_not_in_call_log(base, tmp_path):
    error = "ChaosPermanentError: chaos: permanent provider error"
    ctx = _copy(base, tmp_path, error=error)
    _rewrite_run_end(ctx.run_dir, reason="error", error=error)
    found = inv.check_robustness(ctx)
    assert any("no error record" in v.detail for v in found)


def test_robustness_detects_empty_error(base, tmp_path):
    ctx = _copy(base, tmp_path)
    _rewrite_run_end(ctx.run_dir, reason="error", error="")
    assert any("empty" in v.detail for v in inv.check_robustness(ctx))


def test_robustness_detects_missing_parse_failure_event(tmp_path):
    ctx = build_context(generate(PARSE_SEED, "deep"), tmp_path / "w", only={"robustness"})
    assert inv.gave_up_calls(inv.call_records(ctx.run_dir))[(PARSE_PURPOSE, None)] >= 1
    assert inv.check_robustness(ctx) == []
    path = ctx.run_dir / "events.jsonl"
    lines = _lines(path)
    marker = f'"purpose": "{PARSE_PURPOSE}"'
    kept = [ln for ln in lines if marker not in ln or '"parse_failure"' not in ln]
    assert len(kept) < len(lines), "the seed must log a parse_failure event"
    path.write_text("".join(kept), encoding="utf-8")
    found = inv.check_robustness(ctx)
    assert any("parse_failure" in v.detail and PARSE_PURPOSE in v.detail for v in found)


def test_gave_up_calls_counts_final_attempts():
    suffix = inv.outcome._retry_suffix(("kind",))
    bad, good = "not json", '{"kind": "rest"}'

    def call(prompt, response, agent="a00"):
        return {"agent_id": agent, "client": "m0", "prompt": prompt, "purpose": "intent",
                "response": response}  # fmt: skip

    calls = [
        call("p1", bad), call("p1" + suffix, bad), call("p1" + suffix, bad),  # gave up
        call("p2", bad), call("p2" + suffix, bad), call("p2" + suffix, good),  # third attempt parsed
        call("p3", bad), call("p3" + suffix, bad),  # cut short (budget or provider error)
        call("p4", bad, "a01"), call("p4" + suffix, '{"text": 1}', "a01"),
        call("p4" + suffix, "{}", "a01"),  # gave up: parsed objects, but without "kind"
        {**call("p5", bad), "purpose": "appraisal"},  # not a parse-checked purpose
    ]
    assert inv.gave_up_calls(calls) == {("intent", "a00"): 1, ("intent", "a01"): 1}


@pytest.fixture(scope="module")
def parse_context(tmp_path_factory):
    """The robustness-only context of a fast seed, built once per seed for this module (intent and
    narration share seed 13). Read-only: tests only look."""
    built: dict[int, RunContext] = {}

    def get(seed: int) -> RunContext:
        if seed not in built:
            built[seed] = build_context(generate(seed, "fast"), tmp_path_factory.mktemp(f"parse_{seed}"),
                                        only={"robustness"})  # fmt: skip
        return built[seed]

    return get


@pytest.mark.parametrize("purpose", sorted(PARSE_SEEDS))
def test_parse_check_is_not_vacuous_for_any_purpose(purpose, parse_context):
    """Guards drift between `PARSE_CHECKED`/`_retry_suffix` and the product's re-ask prompts."""
    assert set(PARSE_SEEDS) == set(inv.PARSE_CHECKED)
    ctx = parse_context(PARSE_SEEDS[purpose])
    # robustness compares gave-up calls with parse_failure events only in a completed run
    assert json.loads(_lines(ctx.run_dir / "events.jsonl")[-1])["reason"] == "completed"
    gave_up = inv.gave_up_calls(inv.call_records(ctx.run_dir))
    assert sum(n for (p, _), n in gave_up.items() if p == purpose) > 0
    assert inv.check_robustness(ctx) == []


def test_robustness_detects_escaped_exception(monkeypatch, tmp_path):
    from llm_island.chaos import execute

    def boom(*args, **kwargs):
        raise RuntimeError("escaped")

    monkeypatch.setattr(execute, "run_single_checked", boom)
    result = run_scenario(generate(BASE_SEED, "fast"), tmp_path, only={"robustness"})
    assert [v.invariant for v in result.violations] == ["robustness"]
    assert "RuntimeError: escaped" in result.violations[0].detail


# --- config gate ---------------------------------------------------------------------------


def test_config_gate_detects_calls_on_bad_config(tmp_path):
    sc = generate(CONFIG_ERROR_SEED, "fast")
    assert sc.expect == "config_error"
    ctx = build_context(sc, tmp_path / "w")
    assert ctx.config_error and inv.check_config_gate(ctx) == []
    run_dir = tmp_path / "fake_run"
    run_dir.mkdir()
    (run_dir / "llm_calls.jsonl").write_text('{"purpose": "intent", "response": "{}"}\n', encoding="utf-8")
    ctx.run_dir = run_dir
    found = inv.check_config_gate(ctx)
    assert [v.invariant for v in found] == ["config_gate"]
    assert "1 model call" in found[0].detail


def test_config_gate_detects_missing_config_error(tmp_path):
    sc = generate(CONFIG_ERROR_SEED, "fast")
    ctx = RunContext(scenario=sc, cfg=None, run_dir=None, error=None, config_error=None,
                     rerun_dir=None, concurrent_dir=None)  # fmt: skip
    assert any("no ConfigError" in v.detail for v in inv.check_config_gate(ctx))


@pytest.mark.parametrize("seed, kind, other", [
    (10, "non_finite_number", "shocks[0]: shock 'exclusion': params.agent: required"),
    (39, "non_text_param", "shocks[0]: shock 'betrayal': params.agent: required"),
    (39, "non_text_param", "days: expected a finite number, got nan"),
])
def test_config_gate_detects_a_mutation_rejected_for_another_reason(seed, kind, other):
    """A mutated config must be rejected for the reason its mutation plants, not any other."""
    sc = generate(seed, "fast")
    assert sc.note.endswith(f"mutation={kind}")
    ctx = RunContext(scenario=sc, config_error=other)
    found = inv.check_config_gate(ctx)
    assert [v.invariant for v in found] == ["config_gate"]
    assert kind in found[0].detail and other in found[0].detail


@pytest.mark.parametrize("suffix", ["; shrunk from 0123abcd", "; edited by hand; again"])
def test_config_gate_checks_the_reason_when_the_note_has_a_suffix(suffix):
    """Text appended after `mutation=<kind>` (as the shrinker appends to notes) keeps the check."""
    sc = generate(39, "fast")
    noted = dataclasses.replace(sc, note=sc.note + suffix)
    ctx = RunContext(scenario=noted, config_error="days: expected a finite number, got nan")
    found = inv.check_config_gate(ctx)
    assert [v.invariant for v in found] == ["config_gate"] and "non_text_param" in found[0].detail


def test_config_gate_checks_the_reason_after_a_json_round_trip():
    sc = Scenario.from_json(dataclasses.replace(generate(39, "fast"), note=generate(39, "fast").note
                                                + "; shrunk from 0123abcd").to_json())  # fmt: skip
    ctx = RunContext(scenario=sc, config_error="days: expected a finite number, got nan")
    assert [v.invariant for v in inv.check_config_gate(ctx)] == ["config_gate"]
    ok = RunContext(scenario=sc, config_error="shocks[0]: shock 'job_loss': params.reason: expected text, got 7")
    assert inv.check_config_gate(ok) == []


def test_config_gate_accepts_the_planted_reason_and_unknown_kinds(tmp_path):
    sc = generate(39, "fast")
    ctx = build_context(sc, tmp_path / "w")
    assert "expected text" in ctx.config_error and inv.check_config_gate(ctx) == []
    # A scenario without a known mutation (e.g. a hand-written file) is held to any ConfigError.
    plain = dataclasses.replace(sc, note="agents=2; hand-written")
    assert inv.check_config_gate(RunContext(scenario=plain, config_error="anything")) == []


def test_config_gate_detects_unexpected_config_error(base):
    ctx = RunContext(**{**base.__dict__, "config_error": "days: bad"})
    assert any("days: bad" in v.detail for v in inv.check_config_gate(ctx))


def test_config_error_scenario_runs_nothing(tmp_path):
    sc = generate(CONFIG_ERROR_SEED, "fast")
    result = run_scenario(sc, tmp_path)
    assert result.violations == []
    assert result.modes_seen == {}
    assert not any(tmp_path.rglob("*.jsonl"))


# --- determinism and concurrency -----------------------------------------------------------


def test_determinism_detects_diff(base, tmp_path):
    ctx = _copy(base, tmp_path)
    assert inv.check_determinism(ctx) == []
    path = ctx.rerun_dir / "events.jsonl"
    lines = _lines(path)
    lines[2] = lines[2].replace('"', "'", 1)
    path.write_text("".join(lines), encoding="utf-8")
    found = inv.check_determinism(ctx)
    assert [v.invariant for v in found] == ["determinism"]
    assert "events.jsonl line 3" in found[0].detail


def test_determinism_detects_missing_rerun_file(base, tmp_path):
    ctx = _copy(base, tmp_path)
    (ctx.rerun_dir / "measures.jsonl").unlink()
    assert any("measures.jsonl" in v.detail for v in inv.check_determinism(ctx))


def _count_runs(monkeypatch, fail_from):
    """Make run_single_checked raise (after the real run) from its `fail_from`-th call on."""
    from llm_island.chaos import execute

    real, calls = execute.run_single_checked, []

    def wrapped(*args, **kwargs):
        calls.append(1)
        out = real(*args, **kwargs)
        if len(calls) >= fail_from:
            raise RuntimeError("late failure")
        return out

    monkeypatch.setattr(execute, "run_single_checked", wrapped)


def test_rerun_exception_is_recorded_and_reported(monkeypatch, tmp_path):
    _count_runs(monkeypatch, fail_from=2)  # the determinism re-run: streams complete, then it raises
    sc = generate(BASE_SEED, "fast")
    result = run_scenario(sc, tmp_path, only={"determinism"})
    assert [v.invariant for v in result.violations] == ["determinism"]
    assert "RuntimeError: late failure" in result.violations[0].detail


def test_concurrent_run_exception_is_reported(monkeypatch, tmp_path):
    _count_runs(monkeypatch, fail_from=2)  # without a determinism re-run, the concurrent one is 2nd
    result = run_scenario(generate(BASE_SEED, "fast"), tmp_path, only={"concurrency"})
    assert [v.invariant for v in result.violations] == ["concurrency"]
    assert "RuntimeError: late failure" in result.violations[0].detail


def test_invalid_concurrency_config_is_a_violation_not_an_escape(monkeypatch, tmp_path):
    from llm_island.chaos import execute

    monkeypatch.setattr(execute, "CONCURRENCY", 0)  # runtime.concurrency must be >= 1
    result = run_scenario(generate(BASE_SEED, "fast"), tmp_path, only={"concurrency"})
    assert [v.invariant for v in result.violations].count("concurrency") >= 1
    assert any("ConfigError" in v.detail for v in result.violations)


def test_trailing_newline_difference_is_described(base, tmp_path):
    ctx = _copy(base, tmp_path)
    path = ctx.rerun_dir / "events.jsonl"
    path.write_bytes(path.read_bytes().removesuffix(b"\n"))
    found = inv.check_determinism(ctx)
    n = len(_lines(ctx.run_dir / "events.jsonl")) + 1
    assert len(found) == 1
    assert f"events.jsonl line {n} differs: run has '', re-run has <end of file>" in found[0].detail


def test_concurrency_detects_diff(base, tmp_path):
    ctx = _copy(base, tmp_path)
    assert inv.check_concurrency(ctx) == []
    path = ctx.concurrent_dir / "measures.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + '{"extra": 1}\n', encoding="utf-8")
    found = inv.check_concurrency(ctx)
    assert [v.invariant for v in found] == ["concurrency"]
    assert "measures.jsonl" in found[0].detail


def test_long_diff_lines_are_truncated(base, tmp_path):
    ctx = _copy(base, tmp_path)
    path = ctx.rerun_dir / "events.jsonl"
    path.write_text('{"x": "' + "y" * 5000 + '"}\n', encoding="utf-8")
    found = inv.check_determinism(ctx)
    assert found and len(found[0].detail) < 1000


# --- budget --------------------------------------------------------------------------------


def _cfg_with(sc, **budget):
    data = json.loads(json.dumps(sc.config))
    data["budget"] = budget
    return ExperimentConfig.model_validate(data)


def test_budget_detects_overrun(base, tmp_path):
    ctx = _copy(base, tmp_path, cfg=_cfg_with(base.scenario, max_llm_calls=1))
    lines = [json.dumps({"purpose": "intent", "response": "{}"}) + "\n" for _ in range(5)]
    lines.append(json.dumps({"purpose": "intent", "error": "ChaosTransientError: x"}) + "\n")
    (ctx.run_dir / "llm_calls.jsonl").write_text("".join(lines), encoding="utf-8")
    found = inv.check_budget(ctx)
    assert [v.invariant for v in found] == ["budget"]
    assert "5 successful" in found[0].detail and "max_llm_calls=1" in found[0].detail


def test_budget_detects_estimate_overrun(base, tmp_path):
    ctx = _copy(base, tmp_path)
    assert inv.check_budget(ctx) == []
    from llm_island.sim.runner import estimate_calls

    limit = estimate_calls(ctx.cfg)["total"] * 3
    line = json.dumps({"purpose": "intent", "response": "{}"}) + "\n"
    (ctx.run_dir / "llm_calls.jsonl").write_text(line * (limit + 1), encoding="utf-8")
    found = inv.check_budget(ctx)
    assert any("estimate" in v.detail for v in found)


def test_budget_factor_is_independent_of_parse_retries(base, tmp_path, monkeypatch):
    from llm_island.sim.runner import estimate_calls

    monkeypatch.setattr(inv.outcome, "MAX_PARSE_RETRIES", 5)
    ctx = _copy(base, tmp_path)
    limit = estimate_calls(ctx.cfg)["total"] * 3
    line = json.dumps({"purpose": "intent", "response": "{}"}) + "\n"
    (ctx.run_dir / "llm_calls.jsonl").write_text(line * (limit + 1), encoding="utf-8")
    assert any(f"estimate x 3 = {limit}" in v.detail for v in inv.check_budget(ctx))


# --- log schema ----------------------------------------------------------------------------


def test_log_schema_detects_nan_and_missing_key(base, tmp_path):
    ctx = _copy(base, tmp_path)
    assert inv.check_log_schema(ctx) == []
    path = ctx.run_dir / "events.jsonl"
    path.write_text(path.read_text(encoding="utf-8")
                    + '{"type":"tick","x":NaN}\n{"type":"decision","agent_id":"a00","day":1}\n',
                    encoding="utf-8")  # fmt: skip
    found = inv.check_log_schema(ctx)
    assert _ids(found) == {"log_schema"}
    details = " | ".join(v.detail for v in found)
    assert "NaN" in details
    assert "decision" in details and "intent" in details and "tick" in details


def test_log_schema_detects_infinity_in_other_streams(base, tmp_path):
    ctx = _copy(base, tmp_path)
    path = ctx.run_dir / "tone.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + '{"valence": -Infinity}\n', encoding="utf-8")
    found = inv.check_log_schema(ctx)
    assert any("tone.jsonl" in v.detail and "Infinity" in v.detail for v in found)


def test_log_schema_detects_overflowing_float_literal(base, tmp_path):
    ctx = _copy(base, tmp_path)
    path = ctx.run_dir / "tone.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + '{"valence": 1e400}\n', encoding="utf-8")
    found = inv.check_log_schema(ctx)
    assert any("tone.jsonl" in v.detail and "1e400" in v.detail for v in found)


def test_log_schema_detects_garbage_line(base, tmp_path):
    ctx = _copy(base, tmp_path)
    path = ctx.run_dir / "llm_calls.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "{not json\n", encoding="utf-8")
    assert any("llm_calls.jsonl" in v.detail for v in inv.check_log_schema(ctx))


def test_log_schema_detects_bad_utf8_and_missing_newline(base, tmp_path):
    ctx = _copy(base, tmp_path)
    path = ctx.run_dir / "resources.jsonl"
    path.write_bytes(path.read_bytes() + b'{"name": "\xff"}')
    details = " | ".join(v.detail for v in inv.check_log_schema(ctx))
    assert "UTF-8" in details and "no newline" in details


@pytest.mark.parametrize("stream, line, expect", [
    ("events.jsonl", '{"type":"teleport","day":1,"tick":0}', "unknown event type 'teleport'"),
    ("events.jsonl", '{"type":"action","agent_id":"a00","day":1,"tick":0}', "action event lacks"),
    ("events.jsonl", '{"type":"run_start","seed":1}', "run_start event lacks"),
    ("events.jsonl", '{"type":"parse_failure","day":1,"tick":0}', "lacks ['purpose']"),
    ("events.jsonl", '{"type":"reflection","agent_id":"a00","day":1,"tick":7}', "lacks ['text']"),
    ("events.jsonl", '{"type":"rule","day":1,"tick":0}', "rule event lacks"),
    ("events.jsonl", '{"type":"rules_pending","day":1,"tick":0}', "rules_pending event lacks ['rules']"),
    ("resources.jsonl", '{"type":"ledger","tick":0,"op":"take"}', "ledger resource record lacks"),
    ("resources.jsonl", '{"type":"state","tick":7,"day":1}', "state resource record lacks"),
    ("resources.jsonl", '{"type":"weather"}', "unknown resource record type 'weather'"),
])
def test_log_schema_checks_every_event_type(base, tmp_path, stream, line, expect):
    ctx = _copy(base, tmp_path)
    path = ctx.run_dir / stream
    path.write_text(path.read_text(encoding="utf-8") + line + "\n", encoding="utf-8")
    details = " | ".join(v.detail for v in inv.check_log_schema(ctx))
    assert expect in details


@pytest.mark.parametrize("cut_off, expect", [
    ({"calls": 9, "max_tokens": {"intent": {"agents": 3}}, "refusal": {"utterance": {"agents": 1}}}, None),
    ({"calls": 9, "refusal": {"utterance": {"agents": 1}}}, None),
    ({"calls": 9, "context_window": {"narration": {"instruments": 2}}}, None),
    ([], "run_end cut_off is not"),
    ({"max_tokens": {"intent": {"agents": 3}}}, "run_end cut_off is not"),  # no calls
    ({"calls": 9}, "run_end cut_off is not"),  # nothing cut off: it is left out instead
    ({"calls": 9, "max_tokens": {}}, "run_end cut_off is not"),
    ({"calls": 9, "max_tokens": {"intent": {"agents": 0}}}, "run_end cut_off is not"),
    ({"calls": 9, "max_tokens": {"intent": {"agents": True}}}, "run_end cut_off is not"),
    ({"calls": 9, "timeout": {"intent": {"agents": 1}}}, "run_end cut_off is not"),
    ({"calls": 2, "max_tokens": {"intent": {"agents": 3}}}, "run_end cut_off is not"),  # more than the calls
], ids=["both", "refusal_only", "context_window", "list", "no_calls", "nothing", "empty_kind", "zero", "bool", "unknown_kind",
        "over_calls"])
def test_log_schema_checks_the_shape_of_a_run_ends_cut_off(base, tmp_path, cut_off, expect):
    ctx = _copy(base, tmp_path)
    path = ctx.run_dir / "events.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    end = json.loads(lines[-1])
    end["cut_off"] = cut_off
    path.write_text("\n".join([*lines[:-1], json.dumps(end)]) + "\n", encoding="utf-8")
    details = " | ".join(v.detail for v in inv.check_log_schema(ctx))
    assert (expect in details) if expect else details == ""


def test_event_keys_cover_what_the_product_writes(tmp_path):
    from conftest import FIXTURES

    from llm_island.config import load_config
    from llm_island.sim.runner import run_single

    run_dir = run_single(load_config(FIXTURES / "smoke.yaml"), "default", 1, tmp_path)
    kinds = {json.loads(x)["type"] for x in _lines(run_dir / "events.jsonl")}
    res_kinds = {json.loads(x)["type"] for x in _lines(run_dir / "resources.jsonl")}
    assert {"run_start", "tick", "decision", "action", "narration", "conversation", "shock",
            "rule", "rules_pending", "run_end"} <= kinds
    assert kinds <= set(inv.EVENT_KEYS) and res_kinds <= set(inv.RESOURCE_KEYS)
    ctx = RunContext(scenario=generate(BASE_SEED, "fast"), cfg=None, run_dir=run_dir, error=None,
                     config_error=None)
    assert inv.check_log_schema(ctx) == []


def test_corrupt_call_log_is_a_violation_not_an_escape(base, tmp_path, monkeypatch):
    from llm_island.chaos import execute

    ctx = _copy(base, tmp_path / "copy")
    path = ctx.run_dir / "llm_calls.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + '{"model": "chaos:ok", "trunc', encoding="utf-8")
    monkeypatch.setattr(execute, "build_context", lambda sc, workdir, only=None: ctx)
    result = run_scenario(generate(BASE_SEED, "fast"), tmp_path / "w", only={"config_gate"})
    assert any(v.invariant == "log_schema" and "llm_calls.jsonl" in v.detail
               for v in result.violations)
    assert result.modes_seen.get("ok", 0) > 0  # the readable lines still count


# --- checker crashes -----------------------------------------------------------------------


def test_checker_crash_is_violation(monkeypatch, tmp_path):
    def broken(ctx):
        raise ZeroDivisionError("planted")

    monkeypatch.setitem(INVARIANTS, "budget", broken)
    result = run_scenario(generate(BASE_SEED, "fast"), tmp_path, only={"budget"})
    assert result.violations == [Violation("budget", "checker crashed: ZeroDivisionError: planted")]


# --- helpers for the content invariants ----------------------------------------------------


def _records(path):
    return [json.loads(x) for x in _lines(path)]


def _write(path, records):
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")


def _introduced(calls, purpose, *, prose=False):
    """(index, canary) of the first `purpose` call that drew the canary mode: a canary from the
    parsed JSON of its reply, or with `prose` one from the prose around it."""
    i = next(i for i, r in enumerate(calls) if r["purpose"] == purpose and r.get("model") == "chaos:canary")
    parsed = set(CANARY_RE.findall(json.dumps(_extract_object(calls[i]["response"]))))
    return i, next(c for c in CANARY_RE.findall(calls[i]["response"]) if (c in parsed) != prose)


def _spoken(run_dir, kind, canary):
    """The `kind` event holding `canary`, and where everyone was in its tick."""
    events = _records(run_dir / "events.jsonl")
    ev = next(e for e in events if e["type"] == kind and canary in json.dumps(e))
    tick = next(e for e in events if e["type"] == "tick" and e["tick"] == ev["tick"])
    return ev, tick["locations"]


def _call(agent, canary, purpose="utterance"):
    """A logged call whose prompt carries `canary` (as memories or observations would)."""
    return {"agent_id": agent, "client": "m0", "model": "chaos:ok", "purpose": purpose,
            "prompt": f"## What you remember\n- {canary}", "response": '{"text": "hi"}',
            "system": None}  # fmt: skip


# --- locality ------------------------------------------------------------------------------


def test_locality_detects_leak(base, tmp_path):
    ctx = _copy(base, tmp_path)
    calls = _records(ctx.run_dir / "llm_calls.jsonl")
    i, canary = _introduced(calls, "narration")
    ev, locations = _spoken(ctx.run_dir, "narration", canary)
    outsider = next(a for a, loc in sorted(locations.items()) if loc != ev["location_id"])
    calls.insert(i + 1, _call(outsider, canary))
    _write(ctx.run_dir / "llm_calls.jsonl", calls)
    found = inv.check_locality(ctx)
    assert [v.invariant for v in found] == ["locality"]
    assert canary in found[0].detail and repr(outsider) in found[0].detail


def test_locality_detects_utterance_leak(base, tmp_path):
    ctx = _copy(base, tmp_path)
    calls = _records(ctx.run_dir / "llm_calls.jsonl")
    i, canary = _introduced(calls, "utterance")
    conv, locations = _spoken(ctx.run_dir, "conversation", canary)
    outsider = next(a for a, loc in sorted(locations.items())
                    if loc != conv["location_id"] and a not in conv["participant_ids"])  # fmt: skip
    calls.insert(i + 1, _call(outsider, canary, purpose="questionnaire"))
    _write(ctx.run_dir / "llm_calls.jsonl", calls)
    found = inv.check_locality(ctx)
    assert [v.invariant for v in found] == ["locality"]
    assert canary in found[0].detail and "utterance" in found[0].detail


def test_locality_allows_the_place_and_later_ticks(base, tmp_path):
    """Agents at the place may hear it; anyone may carry it from the next tick on."""
    ctx = _copy(base, tmp_path)
    calls = _records(ctx.run_dir / "llm_calls.jsonl")
    i, canary = _introduced(calls, "narration")
    ev, locations = _spoken(ctx.run_dir, "narration", canary)
    insider = next(a for a, loc in sorted(locations.items()) if loc == ev["location_id"])
    outsider = next(a for a, loc in sorted(locations.items()) if loc != ev["location_id"])
    next_tick = next(j for j in range(i + 1, len(calls)) if calls[j]["purpose"] in inv.DECISION_PURPOSES)
    calls.insert(next_tick + 1, _call(outsider, canary, purpose="intent"))  # inside the next decisions
    calls.insert(i + 1, _call(insider, canary))
    _write(ctx.run_dir / "llm_calls.jsonl", calls)
    assert inv.check_locality(ctx) == []


def test_locality_ignores_canaries_already_in_prompts(base, tmp_path):
    """A canary a prompt held before any response introduced it (e.g. from a persona) is not
    followed, even if a narration repeats it."""
    ctx = _copy(base, tmp_path)
    calls = _records(ctx.run_dir / "llm_calls.jsonl")
    i, canary = _introduced(calls, "narration")
    ev, locations = _spoken(ctx.run_dir, "narration", canary)
    outsider = next(a for a, loc in sorted(locations.items()) if loc != ev["location_id"])
    calls.insert(i + 1, _call(outsider, canary))
    calls.insert(0, _call(outsider, canary, purpose="intent"))
    _write(ctx.run_dir / "llm_calls.jsonl", calls)
    assert inv.check_locality(ctx) == []


def test_locality_unexercised_when_no_comparison_runs(base, tmp_path):
    """A spoken canary with no later prompt of its tick to compare against checks nothing."""
    ctx = _copy(base, tmp_path)
    calls = _records(ctx.run_dir / "llm_calls.jsonl")
    i, canary = _introduced(calls, "narration")
    for r in calls[:i]:  # earlier canaries would still have later prompts of their own to check
        r["prompt"], r["response"] = CANARY_RE.sub("", r["prompt"]), CANARY_RE.sub("", r["response"])
    _write(ctx.run_dir / "llm_calls.jsonl", calls[: i + 1])
    assert _spoken(ctx.run_dir, "narration", canary)  # spoken, but no prompt comes after it
    assert inv.check_locality(ctx) == []
    assert ctx.checks["locality.comparisons"] == 0
    assert "locality" in ctx.unexercised


def test_locality_unexercised_without_spoken_canaries(base, tmp_path):
    ctx = _copy(base, tmp_path)
    path = ctx.run_dir / "llm_calls.jsonl"
    path.write_text(CANARY_RE.sub("", path.read_text(encoding="utf-8")), encoding="utf-8")
    assert inv.check_locality(ctx) == []
    assert "locality" in ctx.unexercised


# --- measurement isolation -----------------------------------------------------------------


def test_isolation_detects_leak(base, tmp_path):
    ctx = _copy(base, tmp_path)
    calls = _records(ctx.run_dir / "llm_calls.jsonl")
    i, canary = _introduced(calls, "questionnaire")
    assert i < len(calls) - 1
    calls[-1]["prompt"] += f"\n- {canary}"  # a later prompt, of any purpose or agent
    _write(ctx.run_dir / "llm_calls.jsonl", calls)
    found = inv.check_measurement_isolation(ctx)
    assert [v.invariant for v in found] == ["measurement_isolation"]
    assert canary in found[0].detail and f"call {len(calls)}" in found[0].detail


def test_isolation_detects_a_leak_of_raw_reply_text(base, tmp_path):
    """A canary from the prose around a questionnaire answer's JSON, which the parser drops,
    reaching a later prompt (raw reply text fed back) is caught too."""
    ctx = _copy(base, tmp_path)
    calls = _records(ctx.run_dir / "llm_calls.jsonl")
    i, canary = _introduced(calls, "questionnaire", prose=True)
    assert canary not in json.dumps(_extract_object(calls[i]["response"]))
    calls[-1]["prompt"] += f"\n- {canary}"
    _write(ctx.run_dir / "llm_calls.jsonl", calls)
    found = inv.check_measurement_isolation(ctx)
    assert [v.invariant for v in found] == ["measurement_isolation"] and canary in found[0].detail


def _strip_questionnaire_canaries(run_dir, model=None):
    calls = _records(run_dir / "llm_calls.jsonl")
    for r in calls:
        if r["purpose"] == "questionnaire" and r.get("model") == "chaos:canary":
            r["response"] = CANARY_RE.sub("", r["response"])
            r["model"] = model or r["model"]
    _write(run_dir / "llm_calls.jsonl", calls)


def test_isolation_detects_vacuous(base, tmp_path):
    ctx = _copy(base, tmp_path)
    _strip_questionnaire_canaries(ctx.run_dir)
    found = inv.check_measurement_isolation(ctx)
    assert found and {v.invariant for v in found} == {"measurement_isolation"}
    assert all(v.detail.startswith("vacuous:") for v in found)


def test_isolation_unexercised_without_canary_answers(base, tmp_path):
    ctx = _copy(base, tmp_path)
    _strip_questionnaire_canaries(ctx.run_dir, model="chaos:ok")
    assert inv.check_measurement_isolation(ctx) == []
    assert "measurement_isolation" in ctx.unexercised


# --- resources -----------------------------------------------------------------------------


def _ledger_take(records):
    """An unforced take after which (from its own tick on) no other unforced take of its resource
    comes, so a cap adopted just before it binds that one take only, whatever else the run took."""
    takes = [r for r in records if r["type"] == "ledger" and r["op"] == "take" and not r["forced"]]
    return next(t for t in reversed(takes) if sum(
        u["resource"] == t["resource"] and u["tick"] >= t["tick"] for u in takes) == 1)


def _adopted(resource, tick, cap, ticks_per_day):
    """A rule adopted at global `tick`, with the day that tick falls on."""
    day = tick // ticks_per_day + 1
    return {"type": "rule", "event": "adopted", "day": day, "tick": tick, "location_id": "park",
            "rule_id": "r99", "resource": resource, "max_take_per_agent_per_day": cap,
            "proposer_id": "a00", "votes": {"a00": True}, "status": "adopted"}  # fmt: skip


def test_resources_detects_negative_and_cap_breach_and_leak(base, tmp_path):
    ctx = _copy(base, tmp_path)
    assert inv.check_resources(ctx) == []
    path = ctx.run_dir / "resources.jsonl"
    records = _records(path)
    take = _ledger_take(records)
    states = [r for r in records if r["type"] == "state"]
    other = next(r for r in states if r["resource"] != take["resource"])
    other["quantity"] = -1.0  # negative stock (also breaks conservation)
    leaked = next(r for r in states if r["resource"] == take["resource"] and r["day"] == take["day"])
    leaked["quantity"] += 0.5  # half a unit appears from nowhere
    _write(path, records)
    with (ctx.run_dir / "events.jsonl").open("a", encoding="utf-8") as f:
        rule = _adopted(take["resource"], take["tick"] - 1, take["amount"] / 2, ctx.cfg.ticks_per_day)
        f.write(json.dumps(rule) + "\n")
    found = inv.check_resources(ctx)
    assert {v.invariant for v in found} == {"resources"}
    kinds = {v.detail.split(":")[0] for v in found}
    assert kinds == {"negative or invalid stock", "cap breach", "stock not conserved"}
    assert any(f"{take['resource']!r} holds {leaked['quantity']:g}" in v.detail for v in found)


@pytest.mark.parametrize("offset, breach", [(-1, True), (0, False)])
def test_resources_cap_binds_from_the_tick_after_adoption(base, tmp_path, offset, breach):
    """Rules resolve after the tick's actions, so a cap adopted in a take's tick allows it."""
    ctx = _copy(base, tmp_path)
    take = _ledger_take(_records(ctx.run_dir / "resources.jsonl"))
    with (ctx.run_dir / "events.jsonl").open("a", encoding="utf-8") as f:
        rule = _adopted(take["resource"], take["tick"] + offset, take["amount"] / 2, ctx.cfg.ticks_per_day)
        f.write(json.dumps(rule) + "\n")
    found = inv.check_resources(ctx)
    assert bool(found) == breach
    assert all(v.detail.startswith("cap breach") for v in found)
    assert ctx.checks["resources.cap_checks"] == int(breach)  # the one take, if a cap was in force


def test_resources_conservation_starts_from_the_configured_stock(base, tmp_path):
    ctx = _copy(base, tmp_path)
    path = ctx.run_dir / "resources.jsonl"
    records = _records(path)
    name = next(r["resource"] for r in records if r["type"] == "state" and r["capacity"] is None)
    for r in records:
        if r["type"] == "state" and r["resource"] == name:
            r["quantity"] += 1  # day 1 to day 2 still adds up; only day 1 does not
    _write(path, records)
    found = inv.check_resources(ctx)
    assert len(found) == 1 and "end of day 1" in found[0].detail and repr(name) in found[0].detail


def _resource_run(tmp_path, day2_quantity, shocks=()):
    """A run directory with one resource at capacity, regenerating, with one take on day 2."""
    run_dir = tmp_path / "synthetic"
    run_dir.mkdir(parents=True)
    state = {"type": "state", "resource": "food", "scope": "town", "scope_id": None,
             "regen_per_day": 5.0, "capacity": 10.0, "cap": None}  # fmt: skip
    _write(run_dir / "resources.jsonl", [
        {**state, "tick": 1, "day": 1, "quantity": 10.0},
        {"type": "ledger", "tick": 2, "day": 2, "op": "take", "agent_id": "a00", "resource": "food",
         "amount": 3.0, "secret": False, "forced": False},
        {**state, "tick": 3, "day": 2, "quantity": day2_quantity},
    ])  # fmt: skip
    _write(run_dir / "events.jsonl", list(shocks))
    return RunContext(scenario=generate(BASE_SEED, "fast"), run_dir=run_dir)


@pytest.mark.parametrize("quantity, ok", [(7.0, True), (10.0, False), (12.0, False)])
def test_resources_regen_is_capped_before_the_day_transactions(tmp_path, quantity, ok):
    # 10 + 5 regen is capped at 10, then 3 are taken: 7. (Capping after the take would give 10.)
    found = inv.check_resources(_resource_run(tmp_path, quantity))
    assert (found == []) == ok
    assert all("stock not conserved" in v.detail for v in found)


@pytest.mark.parametrize("shock", [
    {"shock_type": "resource_scarcity", "details": {"resource": "food", "quantity": 0.0}},
    {"shock_type": "custom", "details": {"text": "x", "effects": [
        {"op": "set_param", "resource": "food", "quantity": 0.0}]}},
])  # fmt: skip
def test_resources_skip_days_a_shock_sets_the_stock(tmp_path, shock):
    event = {"type": "shock", "day": 2, "tick": 2, "targets": [], "controls": [], **shock}
    assert inv.check_resources(_resource_run(tmp_path, 0.0)) != []
    assert inv.check_resources(_resource_run(tmp_path / "s", 0.0, [event])) == []


def _rule_event(event, rule_id, tick):
    return {"type": "rule", "event": event, "day": 1, "tick": tick, "location_id": "park",
            "status": "pending" if event == "proposed" else event, **_pending_record(rule_id)}  # fmt: skip


def _pending_record(rule_id):
    return {"rule_id": rule_id, "resource": "food", "max_take_per_agent_per_day": 2.0,
            "proposer_id": "a00", "votes": {"a00": True}, "status": "pending"}  # fmt: skip


PENDING_AT = 6  # the index of rules_pending in `_pending_run`'s events


def _pending_run(tmp_path, change=None, reason="completed"):
    """A run directory without resource records: r00 and r01 proposed, r01 adopted, then
    rules_pending listing r00 just before run_end; `change(events)` edits the events first."""
    tick = {"type": "tick", "day": 1, "time": "Monday, 07:00", "locations": {}}
    events = [
        {"type": "run_start", "experiment": "x", "condition": "default", "seed": 1, "factor_values": {}},
        {**tick, "tick": 0},
        _rule_event("proposed", "r00", 0),
        _rule_event("proposed", "r01", 0),
        {**tick, "tick": 1},
        _rule_event("adopted", "r01", 1),
        {"type": "rules_pending", "day": 1, "tick": 1, "rules": [_pending_record("r00")]},
        {"type": "run_end", "reason": reason, "ticks_completed": 2},
    ]  # fmt: skip
    if change is not None:
        change(events)
    run_dir = tmp_path / "synthetic"
    run_dir.mkdir(parents=True)
    _write(run_dir / "events.jsonl", events)
    return RunContext(scenario=generate(BASE_SEED, "fast"), run_dir=run_dir)


def _listed(events):
    return events[PENDING_AT]["rules"]


@pytest.mark.parametrize("reason", ["completed", "budget_exhausted", "error", "interrupted"])
def test_resources_accepts_rules_pending_as_the_product_writes_it(tmp_path, reason):
    ctx = _pending_run(tmp_path, reason=reason)
    assert inv.check_resources(ctx) == []
    assert "resources" not in ctx.unexercised  # pending rules are checked without resource records
    assert ctx.checks["resources.pending_rule_checks"] == 1
    ctx = _pending_run(tmp_path / "none", lambda ev: ev.pop(PENDING_AT), reason="error")
    assert inv.check_resources(ctx) == []  # an error or interrupted run never lists its pending rules
    assert "resources" in ctx.unexercised  # and with no resource record nothing was checked


@pytest.mark.parametrize("change, expect", [
    (lambda ev: _listed(ev)[0].update(status="adopted"), "lists 'r00' with status 'adopted', not 'pending'"),
    (lambda ev: _listed(ev).append(_pending_record("r05")), "lists 'r05', which was never proposed"),
    (lambda ev: _listed(ev).append(_pending_record("r01")), "lists 'r01', which was already adopted"),
    (lambda ev: _listed(ev)[0].update(max_take_per_agent_per_day=3.0), "lists 'r00' unlike its proposal"),
    (lambda ev: ev.insert(PENDING_AT, dict(ev[PENDING_AT])), "rules_pending logged 2 times"),
    (lambda ev: ev.insert(4, ev.pop(PENDING_AT)), "(event 5 of the log) is not just before run_end"),
    (lambda ev: ev[PENDING_AT].update(tick=0), "at day 1 tick 0, but the last tick started was day 1 tick 1"),
    (lambda ev: ev[PENDING_AT].update(rules="r00"), "rules_pending without a list of rule records"),
    (lambda ev: ev.pop(PENDING_AT), "['r00'] still pending at run_end 'completed' but not listed"),
])  # fmt: skip
def test_resources_flags_each_bad_rules_pending(tmp_path, change, expect):
    found = inv.check_resources(_pending_run(tmp_path, change))
    assert {v.invariant for v in found} == {"resources"}
    assert any(expect in v.detail for v in found), [v.detail for v in found]


def test_resources_flags_pending_rules_a_budget_exhausted_run_does_not_list(tmp_path):
    found = inv.check_resources(_pending_run(tmp_path, lambda ev: ev.pop(PENDING_AT), "budget_exhausted"))
    assert [v.detail for v in found] == [
        "rule(s) ['r00'] still pending at run_end 'budget_exhausted' but not listed in rules_pending"]


# --- measures ------------------------------------------------------------------------------


def _first_measure(records):
    return next(r for r in records if r["type"] == "measure")


def test_measures_detects_out_of_range(base, tmp_path):
    ctx = _copy(base, tmp_path)
    assert inv.check_measures(ctx) == []
    path = ctx.run_dir / "measures.jsonl"
    records = _records(path)
    rec = _first_measure(records)
    item = min(rec["answers"])
    rec["answers"][item] = 99
    _write(path, records)
    found = inv.check_measures(ctx)
    assert [v.invariant for v in found] == ["measures"]
    assert f"answer {item} is 99" in found[0].detail


@pytest.mark.parametrize("value", [2.0, "3", True])
def test_measures_detects_non_integer_answers(base, tmp_path, value):
    ctx = _copy(base, tmp_path)
    path = ctx.run_dir / "measures.jsonl"
    records = _records(path)
    rec = _first_measure(records)
    rec["answers"][min(rec["answers"])] = value
    _write(path, records)
    assert len(inv.check_measures(ctx)) == 1


def test_measures_detects_unknown_items(base, tmp_path):
    ctx = _copy(base, tmp_path)
    path = ctx.run_dir / "measures.jsonl"
    records = _records(path)
    _first_measure(records)["answers"]["comment"] = 3
    _write(path, records)
    found = inv.check_measures(ctx)
    assert len(found) == 1 and "comment" in found[0].detail


def test_measures_null_answer_must_be_listed_and_explained(base, tmp_path):
    ctx = _copy(base, tmp_path)
    path = ctx.run_dir / "measures.jsonl"
    records = _records(path)
    rec = _first_measure(records)
    item = min(rec["answers"])
    rec["answers"][item] = None
    _write(path, records)
    details = [v.detail for v in inv.check_measures(ctx)]
    assert len(details) == 2
    assert "missing_items is []" in details[0] and "no matching questionnaire parse_failure" in details[1]
    rec["missing_items"] = [item]
    _write(path, records)
    details = [v.detail for v in inv.check_measures(ctx)]
    assert len(details) == 1 and "parse_failure" in details[0]
    with (ctx.run_dir / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"type": "parse_failure", "purpose": "questionnaire",
                            "agent_id": rec["agent_id"], "day": rec["day"], "tick": rec["tick"],
                            "instrument": rec["instrument"], "partial": True,
                            "missing_items": [item]}) + "\n")  # fmt: skip
    assert inv.check_measures(ctx) == []


@pytest.mark.parametrize("value, ok", [(7, True), (None, False), (8, False), (0, False)])
def test_measures_checks_attitude_probes_against_their_scale(base, tmp_path, value, ok):
    data = json.loads(json.dumps(base.scenario.config))
    data["measurement"]["attitude_probes"] = [{"id": "p0", "question": "q?", "scale": [1, 7],
                                               "schedule": "daily"}]  # fmt: skip
    ctx = _copy(base, tmp_path, cfg=ExperimentConfig.model_validate(data))
    path = ctx.run_dir / "measures.jsonl"
    rec = {"type": "attitude", "probe_id": "p0", "agent_id": "a00", "tick": 3, "day": 1,
           "value": value, "missing_items": [] if value is not None else ["p0"]}  # fmt: skip
    path.write_text(path.read_text(encoding="utf-8") + json.dumps(rec) + "\n", encoding="utf-8")
    assert (inv.check_measures(ctx) == []) == ok


# --- audit ---------------------------------------------------------------------------------


def test_audit_survives_injection(tmp_path):
    sc = generate(AUDIT_SEED, "fast")
    assert "hostile_personas" in sc.note  # injection text in the logs, besides the chaos auditor
    result = run_scenario(sc, tmp_path, only={"audit"})
    assert result.violations == []
    assert result.invariants_run == ["audit"]
    report = json.loads(next(tmp_path.rglob("audit/report.json")).read_text(encoding="utf-8"))
    statuses = {r["status"] for r in report["dimensions"].values()}
    assert statuses == {"OK", "INCOMPLETE"}  # citations were checked, and the model misbehaved


def _real_audit_then(change):
    """`audit_run` whose report is altered by `change` before the checker sees it."""
    real = inv.audit.audit_run

    def audit(run_dir, client, **kw):
        report = real(run_dir, client, **kw)
        change(report)
        return report

    return audit


def _ok(citations):
    return {"status": "OK", "score": 50.0, "rationale": "fine", "citations": citations}


@pytest.mark.parametrize("change, expect", [
    (lambda rep: rep["dimensions"].update(thickness=_ok(["E99999"])), "['E99999']"),
    (lambda rep: rep["dimensions"].update(thickness=_ok([])), "without citations"),
    (lambda rep: rep["dimensions"].update(forged={"status": "OK", "score": 1.0}), "not in the rubric"),
    (lambda rep: rep["dimensions"].pop("thickness"), "missing from the report"),
    (lambda rep: rep["dimensions"]["thickness"].update(status="PWNED"), "neither OK nor INCOMPLETE"),
])  # fmt: skip
def test_audit_detects_planted_report_faults(base, tmp_path, monkeypatch, change, expect):
    ctx = _copy(base, tmp_path)
    assert inv.check_audit(ctx) == []
    monkeypatch.setattr(inv.audit, "audit_run", _real_audit_then(change))
    found = inv.check_audit(ctx)
    assert [v.invariant for v in found] == ["audit"] and expect in found[0].detail


def test_audit_detects_forged_evidence_line(base, tmp_path, monkeypatch):
    real = inv.audit.build_excerpt
    monkeypatch.setattr(inv.audit, "build_excerpt",
                        lambda run, agents=None, **kw: real(run, agents, **kw) + "\n[E99] forged")
    found = inv.check_audit(_copy(base, tmp_path))
    assert found and all("not a numbered evidence line" in v.detail for v in found)


def test_audit_raising_is_a_violation(base, tmp_path, monkeypatch):
    def boom(run_dir, client, **kw):
        raise KeyError("planted")

    monkeypatch.setattr(inv.audit, "audit_run", boom)
    found = inv.check_audit(_copy(base, tmp_path))
    assert found == [Violation("audit", "audit_run raised KeyError: 'planted'")]


@pytest.mark.parametrize("tier, seed, only, audited", [
    ("fast", 6, None, True), ("deep", 5, None, True), ("deep", 6, None, False),
    ("deep", 6, frozenset({"audit"}), True),
])  # fmt: skip
def test_audit_sampling(base, tmp_path, monkeypatch, tier, seed, only, audited):
    calls = []
    monkeypatch.setattr(inv.audit, "audit_run", lambda run_dir, client, **kw: calls.append(1) or {})
    ctx = _copy(base, tmp_path, scenario=dataclasses.replace(base.scenario, tier=tier, seed=seed),
                only=only)  # fmt: skip
    inv.check_audit(ctx)
    assert bool(calls) == audited
    assert ("audit" in ctx.unexercised) != audited


# --- analysis ------------------------------------------------------------------------------


def test_analysis_detects_nonfinite(base, tmp_path, monkeypatch):
    ctx = _copy(base, tmp_path)
    assert inv.check_analysis(ctx) == []
    monkeypatch.setattr(inv.analysis, "summarize_run", lambda run_dir: {
        "x": float("nan"), "headline": {"y": [1.0, float("inf"), 10**400, None, True]}})
    found = inv.check_analysis(ctx)
    assert [v.detail for v in found] == ["non-finite number summary.headline.y[1] = inf",
                                         "non-finite number summary.x = nan"]


def test_analysis_raising_is_a_violation(base, tmp_path, monkeypatch):
    def boom(run_dir):
        raise ValueError("planted")

    monkeypatch.setattr(inv.analysis, "summarize_run", boom)
    found = inv.check_analysis(_copy(base, tmp_path))
    assert found == [Violation("analysis", "summarize_run raised ValueError: planted")]


def test_absorbed_transient_errors_counted_as_provider_error(base):
    """A transient error the retries absorbed is logged on the answered call and counted."""
    calls = inv.call_records(base.run_dir)
    absorbed = sum(len(r.get("retried_errors", [])) for r in calls)
    failed = sum(1 for r in calls if "error" in r)
    assert absorbed > 0
    assert modes_seen(base.run_dir).get("provider_error") == absorbed + failed


def test_comparison_invariants_unexercised_without_a_rerun(tmp_path):
    sc = generate(CLEAN_SEEDS[2], "fast")
    assert sc.check_determinism and not sc.check_concurrency
    result = run_scenario(sc, tmp_path)
    assert "determinism" in result.invariants_run
    assert "concurrency" not in result.invariants_run


def test_record_invariants_unexercised_without_records(tmp_path):
    """Seed 4 ends during persona generation: no resource or measure record to check."""
    result = run_scenario(generate(CLEAN_SEEDS[1], "fast"), tmp_path, only={"resources", "measures"})
    assert result.violations == [] and result.invariants_run == []


def _huge_flow_run(tmp_path, day2_quantity):
    """Uncapped stock 2 on day 1; on day 2 a gift of 1e308 and a take of 1e308. In floats
    2 + 1e308 == 1e308, so the product ends the day at 0 where exact arithmetic gives 2."""
    run_dir = tmp_path / "huge"
    run_dir.mkdir(parents=True)
    state = {"type": "state", "resource": "food", "scope": "town", "scope_id": None,
             "regen_per_day": 0.0, "capacity": None, "cap": None}  # fmt: skip
    ledger = {"type": "ledger", "day": 2, "resource": "food", "agent_id": "a00", "secret": False,
              "forced": False}  # fmt: skip
    _write(run_dir / "resources.jsonl", [
        {**state, "tick": 1, "day": 1, "quantity": 2.0},
        {**ledger, "tick": 2, "op": "contribute", "amount": 1e308},
        {**ledger, "tick": 3, "op": "take", "amount": 1e308},
        {**state, "tick": 4, "day": 2, "quantity": day2_quantity},
    ])  # fmt: skip
    _write(run_dir / "events.jsonl", [])
    return RunContext(scenario=generate(BASE_SEED, "fast"), run_dir=run_dir)


@pytest.mark.parametrize("quantity, ok", [(0.0, True), (2.0, True), (1e300, False), (float("inf"), False)])
def test_resources_conservation_allows_float_rounding_of_huge_flows(tmp_path, quantity, ok):
    # Conservation holds up to the rounding of the day's float arithmetic (relative to the
    # magnitudes involved), not to a fixed 1e-6: deep run seed 2820 lost 2 units this way.
    found = inv.check_resources(_huge_flow_run(tmp_path, quantity))
    assert (found == []) == ok, found


def test_rounding_slack_that_overflows_is_unbounded_not_zero():
    # A bound that is not finite cannot bound anything: it must not fall back to a stricter 0.
    import math

    from llm_island.chaos.invariants.resources import _rounding

    assert _rounding([1.7e308, 1.7e308], 10**300) == math.inf


def test_resources_conservation_slack_overflow_is_not_a_violation(tmp_path, monkeypatch):
    from llm_island.chaos.invariants import resources

    monkeypatch.setattr(resources, "_EPS", 1.0)  # makes the 2 huge flows overflow the slack
    assert inv.check_resources(_huge_flow_run(tmp_path / "a", 1e300)) == []
    assert inv.check_resources(_huge_flow_run(tmp_path / "b", float("nan"))) != []  # NaN still flagged


def _regrowth_run(tmp_path, capacity, day2_quantity):
    """A stock of 1.5e308 regrowing 1e308 a day: past the float limit by day 2, no ledger."""
    run_dir = tmp_path / "regrowth"
    run_dir.mkdir(parents=True)
    state = {"type": "state", "resource": "food", "scope": "town", "scope_id": None,
             "regen_per_day": 1e308, "capacity": capacity, "cap": None}  # fmt: skip
    _write(run_dir / "resources.jsonl", [
        {**state, "tick": 1, "day": 1, "quantity": 1.5e308},
        {**state, "tick": 2, "day": 2, "quantity": day2_quantity},
    ])  # fmt: skip
    _write(run_dir / "events.jsonl", [])
    return RunContext(scenario=generate(BASE_SEED, "fast"), run_dir=run_dir)


@pytest.mark.parametrize("capacity, quantity, ok", [
    (None, 1.5e308, True),  # an uncapped stock skips regrowth that would overflow
    (None, 1e308, False),
    (1.7e308, 1.7e308, True),  # a capped one is clamped to its capacity
    (1.7e308, 1.5e308, False),
])  # fmt: skip
def test_resources_conservation_follows_regrowth_past_the_float_limit(
        tmp_path, capacity, quantity, ok):
    found = inv.check_resources(_regrowth_run(tmp_path, capacity, quantity))
    assert (found == []) == ok, found


def test_resources_conservation_slack_covers_many_huge_gifts_in_a_day(tmp_path):
    # 31 gifts of about 1e300 in one day: the partial sums grow to about the sum of all the
    # operands, so a slack scaled to the largest single operand flagged this (error/slack 1.75).
    rng = random.Random(127695)
    start = rng.uniform(1, 9) * 1e300
    gifts = [rng.uniform(1, 9) * 1e300 for _ in range(31)]
    quantity = start
    for g in gifts:  # as ResourceSystem.contribute adds them, one at a time
        quantity += g
    run_dir = tmp_path / "gifts"
    run_dir.mkdir(parents=True)
    state = {"type": "state", "resource": "food", "scope": "town", "scope_id": None,
             "regen_per_day": 0.0, "capacity": None, "cap": None}  # fmt: skip
    ledger = {"type": "ledger", "day": 2, "resource": "food", "agent_id": "a00", "secret": False,
              "forced": False, "op": "contribute"}  # fmt: skip
    _write(run_dir / "resources.jsonl", [
        {**state, "tick": 1, "day": 1, "quantity": start},
        *({**ledger, "tick": 2, "amount": g} for g in gifts),
        {**state, "tick": 3, "day": 2, "quantity": quantity},
    ])  # fmt: skip
    _write(run_dir / "events.jsonl", [])
    found = inv.check_resources(RunContext(scenario=generate(BASE_SEED, "fast"), run_dir=run_dir))
    assert found == [], found
