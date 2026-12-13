import json
import shutil

import pytest

from llm_island.chaos import invariants as inv
from llm_island.chaos.execute import build_context, run_scenario
from llm_island.chaos.invariants import INVARIANTS, RunContext, Violation
from llm_island.chaos.scenario import generate
from llm_island.config import ExperimentConfig

TASK3_IDS = ["robustness", "config_gate", "determinism", "concurrency", "budget", "log_schema"]
# Fixed fast seeds with expect == "runs": a completed run, one ended by an injected permanent
# provider error (during persona generation), and one ended by its call budget.
CLEAN_SEEDS = (7, 4, 11)
BASE_SEED = 7  # completed, many chaos modes, with determinism and concurrency re-runs
# Deep seed 11 completes with a narration call whose every attempt failed to parse.
PARSE_SEED, PARSE_PURPOSE = 11, "narration"
# Deep seeds whose completed run holds a gave-up group for each parse-checked purpose.
PARSE_SEEDS = {"intent": 218, "narration": 11, "utterance": 155, "tone": 30, "questionnaire": 30}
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


@pytest.mark.parametrize("seed", CLEAN_SEEDS)
def test_clean_scenario_has_no_violations(seed, tmp_path):
    sc = generate(seed, "fast")
    assert sc.expect == "runs"
    result = run_scenario(sc, tmp_path)
    assert result.violations == []
    assert result.invariants_run == TASK3_IDS
    assert result.scenario_id == sc.id
    assert result.seconds > 0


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
    assert list(INVARIANTS) == [i for i in order if i in INVARIANTS]
    assert set(TASK3_IDS) <= set(INVARIANTS)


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
    suffix = inv._retry_suffix(("kind",))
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


@pytest.mark.parametrize("purpose", sorted(PARSE_SEEDS))
def test_parse_check_is_not_vacuous_for_any_purpose(purpose, tmp_path):
    """Guards drift between `PARSE_CHECKED`/`_retry_suffix` and the product's re-ask prompts."""
    assert set(PARSE_SEEDS) == set(inv.PARSE_CHECKED)
    ctx = build_context(generate(PARSE_SEEDS[purpose], "deep"), tmp_path, only={"robustness"})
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

    monkeypatch.setattr(inv, "MAX_PARSE_RETRIES", 5)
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


def test_event_keys_cover_what_the_product_writes(tmp_path):
    from conftest import FIXTURES

    from llm_island.config import load_config
    from llm_island.sim.runner import run_single

    run_dir = run_single(load_config(FIXTURES / "smoke.yaml"), "default", 1, tmp_path)
    kinds = {json.loads(x)["type"] for x in _lines(run_dir / "events.jsonl")}
    res_kinds = {json.loads(x)["type"] for x in _lines(run_dir / "resources.jsonl")}
    assert {"run_start", "tick", "decision", "action", "narration", "conversation", "shock",
            "run_end"} <= kinds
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
