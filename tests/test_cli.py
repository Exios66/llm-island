import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from llm_island.cli import main
from llm_island.config import ExperimentConfig, expand_conditions, load_config
from llm_island.sim.runner import run_single, validate_run_config

CONFIGS = Path(__file__).parent.parent / "configs"
EXAMPLES = sorted(CONFIGS.glob("*.yaml"))
EXPECTED = {"smoke_mock", "smoke_real", "baseline", "paper_job_loss", "paper_mugging", "scarcity", "rumour",
            "exclusion", "leader_change", "betrayal", "mixed_models"}


def test_all_expected_examples_exist():
    assert {p.stem for p in EXAMPLES} == EXPECTED


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_validate_all_example_configs(path):
    cfg = load_config(path)
    assert cfg.name == path.stem
    assert expand_conditions(cfg)


def _scheduled_ticks(schedule, days: int, tpd: int, first_shock_day: int | None) -> set[int]:
    """The ticks a schedule names within a run of `days` days, worked out from the documented
    rules (README, Measures) rather than from `due_instruments`, which the run itself uses."""
    last = tpd - 1
    if schedule == "daily":
        picks = {(d, last) for d in range(1, days + 1)}
    elif schedule == "twice_daily":
        picks = {(d, t) for d in range(1, days + 1) for t in (tpd // 2 - 1, last)}
    elif schedule == "pre_post":
        # the day before the first shock, if there is such a day: a shock on day 1 has none
        picks = {(days, last)} | ({(first_shock_day - 1, last)} if first_shock_day and first_shock_day > 1 else set())
    else:
        picks = {(d, last) for d in schedule if d <= days}
    return {(d - 1) * tpd + t for d, t in picks}


def _first_scheduled_day(schedule, first_shock_day: int | None) -> int:
    if schedule in ("daily", "twice_daily"):
        return 1
    if schedule == "pre_post":  # with no shock before day 2, only the run's last day, however long it is
        return first_shock_day - 1 if first_shock_day and first_shock_day > 1 else 1
    return min(schedule, default=1)  # an empty list of days is valid: never given


SCHEDULES = ["daily", "twice_daily", "pre_post", [2], [1, 3], []]  # [] is valid: never given


@pytest.mark.parametrize("schedule", SCHEDULES, ids=str)
@pytest.mark.parametrize("first_shock_day", [None, 1, 2, 3])
def test_the_schedule_helpers_agree_with_the_run(schedule, first_shock_day):
    """The two helpers above follow the documented rules independently of the run's
    `due_instruments`; here they must agree with it in every corner, a shock on day 1 (nothing
    is due on day 0) and an empty list of days included (CodeAnt #29, 5 and 6)."""
    from llm_island.measures.instruments import due_instruments

    tpd = 4

    def due(days):  # the ticks the run itself gives the schedule at, in a run of `days` days
        return {(d - 1) * tpd + t for d in range(1, days + 1) for t in range(tpd)
                if due_instruments({"x": schedule}, d, t, tpd, first_shock_day, days)}  # fmt: skip

    lengths = range(first_shock_day or 1, 5)  # a run reaches its shocks
    for days in lengths:
        assert _scheduled_ticks(schedule, days, tpd, first_shock_day) == due(days)
    # the example test runs max(shock days, first scheduled days) days: the shortest run that
    # reaches the shocks and gives the schedule, if it is ever given
    shortest = min((days for days in lengths if due(days)), default=lengths[0])
    assert max(lengths[0], _first_scheduled_day(schedule, first_shock_day)) == shortest


@pytest.mark.parametrize("path", [p for p in EXAMPLES if p.stem != "smoke_mock"], ids=lambda p: p.stem)
def test_example_configs_build_with_mock(path, tmp_path):
    """Planted personas, shocks, structure and measurement in each example are valid: run it on
    the mock backend, with the example's own measurement schedules.

    The run is cut short, to the last shock and each instrument's and probe's first scheduled
    day, whichever is later; every questionnaire must be given at exactly the ticks its
    schedule names within that run, no more and no fewer (CodeAnt #28, E)."""
    raw = yaml.safe_load(path.read_text())
    raw["models"] = {name: {"backend": "mock"} for name in raw["models"]}
    raw["seeds"] = [1]
    raw["population"].pop("persona_cache", None)
    from llm_island.config import ExperimentConfig

    validate_run_config(ExperimentConfig.model_validate(raw))  # the whole example, as written
    m = raw.get("measurement", {})
    schedules = {**m.get("individual", {}), **m.get("group", {})}
    probes = {p["id"]: p["schedule"] for p in m.get("attitude_probes", [])}
    shock_days = [s["day"] for s in raw.get("shocks", [])]
    first_shock = min(shock_days, default=None)
    raw["days"] = max([1, *shock_days, *(_first_scheduled_day(s, first_shock)
                                         for s in [*schedules.values(), *probes.values()])])  # fmt: skip
    cfg = ExperimentConfig.model_validate(raw)
    cond = expand_conditions(cfg)[0]
    run_dir = run_single(cond.config, cond.name, 1, tmp_path, factor_values=cond.factor_values)
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    assert events[-1]["type"] == "run_end" and events[-1]["reason"] == "completed"
    records = [json.loads(line) for line in (run_dir / "measures.jsonl").read_text().splitlines()]
    tpd = cfg.ticks_per_day
    given: dict[str, set[int]] = {}
    for r in records:
        name = r.get("instrument") if r["type"] == "measure" else r.get("probe_id")
        given.setdefault(name, set()).add(r["tick"])
    expected = {name: _scheduled_ticks(s, cfg.days, tpd, first_shock)
                for name, s in [*schedules.items(), *probes.items()]}  # fmt: skip
    assert given == expected
    # every instrument and probe was given at least once, unless its schedule is an empty list
    assert all(expected[name] for name, s in [*schedules.items(), *probes.items()] if s != [])
    shocks = [e for e in events if e["type"] == "shock"]
    assert len(shocks) == len(cfg.shocks)
    for shock in shocks:
        assert shock["targets"], shock  # every example manipulation reaches somebody


def test_cli_run_smoke_then_analyze_then_audit(tmp_path):
    runner = CliRunner()
    r = runner.invoke(main, ["run", str(CONFIGS / "smoke_mock.yaml"), "--out", str(tmp_path)])
    assert r.exit_code == 0, r.output
    run_dir = Path(r.output.strip().splitlines()[-1])
    assert (run_dir / "events.jsonl").exists()

    r = runner.invoke(main, ["analyze", str(run_dir)])
    assert r.exit_code == 0, r.output
    assert (run_dir / "metrics" / "summary.json").exists()

    r = runner.invoke(main, ["analyze", str(tmp_path / "smoke_mock")])
    assert r.exit_code == 0, r.output
    assert "1 rows" in r.output
    assert (tmp_path / "smoke_mock" / "summary.csv").exists()

    r = runner.invoke(main, ["audit", str(run_dir), "--sample-agents", "3"])
    assert r.exit_code == 0, r.output
    assert "band" in r.output
    assert (run_dir / "audit" / "report.md").exists()
    assert (run_dir / "audit" / "llm_calls.jsonl").exists()


def test_cli_validate_ok_lists_conditions():
    r = CliRunner().invoke(main, ["validate", str(CONFIGS / "paper_job_loss.yaml")])
    assert r.exit_code == 0, r.output
    assert "3 condition(s)" in r.output and "logic=esa" in r.output


def test_cli_validate_bad_config_exit_2(tmp_path):
    bad = yaml.safe_load((CONFIGS / "smoke_mock.yaml").read_text())
    bad["shocks"][0]["day"] = 99
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(bad))
    r = CliRunner().invoke(main, ["validate", str(p)])
    assert r.exit_code == 2
    assert "shocks[0].day" in r.output  # click mixes stderr into output


def test_dry_run_prints_estimate_no_files(tmp_path):
    out = tmp_path / "runs"
    r = CliRunner().invoke(main, ["run", str(CONFIGS / "paper_job_loss.yaml"), "--out", str(out), "--dry-run"])
    assert r.exit_code == 0, r.output
    est = json.loads(r.stdout)
    conds = {"logic=minimal", "logic=rational", "logic=esa"}
    assert set(est) == conds | {"experiment"}
    assert est["logic=esa"]["total"] > est["logic=minimal"]["total"] > 0
    # The experiment estimate generates the shared population once, not once per condition.
    personas = est["logic=esa"]["personas"]
    assert est["experiment"]["personas"] == personas > 0
    assert est["experiment"]["total"] == sum(est[c]["total"] for c in conds) - 2 * personas
    assert not out.exists()


def test_dry_run_experiment_estimate_counts_a_shared_cache_file_per_run(tmp_path, smoke_dict):
    smoke_dict["seeds"] = [1, 2]
    smoke_dict["factors"] = {"population.size": [4, 8]}  # two populations, one default file
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(smoke_dict))
    args = ["run", str(path), "--out", str(tmp_path / "runs"), "--dry-run"]
    est = json.loads(CliRunner().invoke(main, args).stdout)
    assert est["size=4"]["personas"] == 2 * 4 and est["size=8"]["personas"] == 2 * 8
    assert est["experiment"]["personas"] == 2 * 2 * (4 + 8) and est["experiment"]["runs"] == 4
    sel = json.loads(CliRunner().invoke(main, args + ["--condition", "size=8", "--seed", "3"]).stdout)
    assert set(sel) == {"size=8", "experiment"} and sel["experiment"]["runs"] == 1
    assert sel["experiment"]["personas"] == 2 * 8


def test_run_unknown_condition_exit_2(tmp_path):
    r = CliRunner().invoke(main, ["run", str(CONFIGS / "smoke_mock.yaml"), "--out", str(tmp_path),
                                  "--condition", "nope"])
    assert r.exit_code == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("profile, expected", [
    ({"backend": "mock", "structured_max_tokens": 512}, 512),
    ({"backend": "mock"}, 4096),
])
def test_audit_uses_structured_max_tokens(tmp_path, monkeypatch, profile, expected):
    from llm_island.audit import auditor
    from llm_island.config import ExperimentConfig

    cfg = yaml.safe_load((CONFIGS / "smoke_mock.yaml").read_text())
    cfg["days"] = 1
    cfg["shocks"] = []
    run_dir = run_single(ExperimentConfig.model_validate(cfg), "default", 1, tmp_path)
    resolved = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
    resolved["models"][resolved["instrument_model"]] = profile
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(resolved))
    seen = []
    real = auditor.complete_json

    def spy(*args, **kwargs):
        seen.append(kwargs.get("max_tokens"))
        return real(*args, **kwargs)

    monkeypatch.setattr(auditor, "complete_json", spy)
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "3"])
    assert r.exit_code == 0, r.output
    assert seen and set(seen) == {expected}


def test_audit_rejects_zero_sample_agents_before_touching_old_logs(tmp_path):
    from llm_island.config import ExperimentConfig

    cfg = yaml.safe_load((CONFIGS / "smoke_mock.yaml").read_text())
    cfg["days"] = 1
    cfg["shocks"] = []
    run_dir = run_single(ExperimentConfig.model_validate(cfg), "default", 1, tmp_path)
    (run_dir / "audit").mkdir()
    old = run_dir / "audit" / "llm_calls.jsonl"
    old.write_text('{"old": true}\n')
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "0"])
    assert r.exit_code == 2
    assert "--sample-agents" in r.output
    assert old.read_text() == '{"old": true}\n'


_UNUSED_LOCAL_PROFILE = """
name: t
seeds: [1]
days: 1
models:
  agents: {backend: mock}
  local: {backend: openai_compatible, base_url: "http://localhost:1/v1", model: x}
  instruments: {backend: mock}
instrument_model: instruments
population:
  size: 3
  mix: [{fraction: 1.0, model: agents, logic: minimal}]
"""


@pytest.fixture
def no_openai(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *args, **kwargs):
        if name == "openai" or name.startswith("openai."):
            raise ImportError("no openai")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)


def test_personas_builds_only_the_instrument_profile(tmp_path, no_openai):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(_UNUSED_LOCAL_PROFILE)
    r = CliRunner().invoke(main, ["personas", str(cfg), "--out", str(tmp_path / "runs")])
    assert r.exit_code == 0, r.output
    assert "3 personas cached" in r.output


def test_audit_builds_only_the_audit_profile(tmp_path, no_openai):
    from llm_island.config import ExperimentConfig

    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    run_dir = run_single(ExperimentConfig.model_validate(cfg), "default", 1, tmp_path)
    resolved = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
    resolved["models"]["local"] = {"backend": "openai_compatible",
                                   "base_url": "http://localhost:1/v1", "model": "x"}
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(resolved))
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 0, r.output
    assert "composite:" in r.output


# --- client setup errors: a missing SDK or key is exit 2 ---------------------------------


@pytest.fixture
def fake_anthropic(monkeypatch):
    """A stand-in anthropic SDK whose client records how it was built (no network) and, like the
    real one, takes only the real SDK's keyword names (`conftest.fake_anthropic`)."""
    import sys

    from conftest import fake_anthropic as fake_sdk

    built = []
    monkeypatch.setitem(sys.modules, "anthropic", fake_sdk(built))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "personal-key")
    monkeypatch.delenv("TEAM_B_KEY", raising=False)
    return built


def _keyenv_config(tmp_path) -> Path:
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    cfg["models"]["instruments"] = {"backend": "anthropic", "model": "m", "api_key_env": "TEAM_B_KEY"}
    path = tmp_path / "keyenv.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_personas_api_key_env_unset_exit_2(tmp_path, fake_anthropic):
    r = CliRunner().invoke(main, ["personas", str(_keyenv_config(tmp_path)), "--out", str(tmp_path / "runs")])
    assert r.exit_code == 2, r.output
    assert "TEAM_B_KEY" in r.output and r.output.startswith("error:")
    assert fake_anthropic == [] and not (tmp_path / "runs").exists()


def test_audit_api_key_env_unset_exit_2_before_touching_old_logs(tmp_path, fake_anthropic):
    from llm_island.config import ExperimentConfig

    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    run_dir = run_single(ExperimentConfig.model_validate(cfg), "default", 1, tmp_path)
    resolved = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
    resolved["models"]["team_b"] = {"backend": "anthropic", "model": "m", "api_key_env": "TEAM_B_KEY"}
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(resolved))
    (run_dir / "audit").mkdir()
    old = run_dir / "audit" / "llm_calls.jsonl"
    old.write_text('{"old": true}\n')
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--model", "team_b"])
    assert r.exit_code == 2, r.output
    assert "TEAM_B_KEY" in r.output
    assert fake_anthropic == [] and old.read_text() == '{"old": true}\n'



def _snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    """Every file below `root`: its bytes and mtime (ns), to prove a command left it untouched."""
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file()}  # fmt: skip


@pytest.fixture
def no_anthropic(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "anthropic", None)  # `import anthropic` raises ImportError


def _good_run_then(tmp_path, change) -> tuple[Path, Path]:
    """A completed mock run of a small config under tmp_path/runs, and the path of a copy of
    that config edited by `change` (the same experiment name, so the same run directory)."""
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    good = tmp_path / "good.yaml"
    good.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "runs"
    r = CliRunner().invoke(main, ["run", str(good), "--out", str(out)])
    assert r.exit_code == 0, r.output
    change(cfg)
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    return out, bad


def test_run_missing_sdk_exit_2_and_leaves_earlier_runs_untouched(tmp_path, no_anthropic):
    """The README promises exit 2 for a backend whose SDK is missing. All clients are built
    once before any run directory is touched, so an earlier good run survives byte for byte."""
    def to_anthropic(cfg):
        cfg["models"]["agents"] = {"backend": "anthropic", "model": "m"}
        cfg["seeds"] = [1, 2, 3]

    out, bad = _good_run_then(tmp_path, to_anthropic)
    before = _snapshot(out)
    r = CliRunner().invoke(main, ["run", str(bad), "--out", str(out)])
    assert r.exit_code == 2, r.output
    assert r.output.count("\n") == 1 and r.output.startswith("error: ")
    assert "anthropic SDK is required" in r.output
    assert _snapshot(out) == before
    assert sorted(p.name for p in (out / "t" / "default").iterdir()) == ["seed_1"]


def test_run_api_key_env_unset_exit_2_names_the_variable(tmp_path, fake_anthropic):
    def to_team_key(cfg):
        cfg["models"]["agents"] = {"backend": "anthropic", "model": "m", "api_key_env": "TEAM_B_KEY"}

    out, bad = _good_run_then(tmp_path, to_team_key)
    before = _snapshot(out)
    r = CliRunner().invoke(main, ["run", str(bad), "--out", str(out)])
    assert r.exit_code == 2, r.output
    assert r.output.count("\n") == 1 and "TEAM_B_KEY" in r.output and "'agents'" in r.output
    assert _snapshot(out) == before and fake_anthropic == []
    fresh = tmp_path / "fresh"
    r = CliRunner().invoke(main, ["run", str(bad), "--out", str(fresh)])
    assert r.exit_code == 2 and not fresh.exists()


def test_run_preflight_checks_only_the_selected_conditions(tmp_path, no_anthropic):
    """A condition that needs a missing SDK blocks the command only when it is selected."""
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    cfg["models"]["agents"]["model"] = "m"  # required once the backend is anthropic
    cfg["factors"] = {"models.agents.backend": ["mock", "anthropic"]}
    path = tmp_path / "f.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "runs"
    conds = [c.name for c in expand_conditions(load_config(path))]
    mock_cond = next(c for c in conds if c.endswith("=mock"))
    r = CliRunner().invoke(main, ["run", str(path), "--out", str(out), "--condition", mock_cond])
    assert r.exit_code == 0, r.output
    before = _snapshot(out)
    r = CliRunner().invoke(main, ["run", str(path), "--out", str(out)])
    assert r.exit_code == 2 and "anthropic SDK is required" in r.output
    assert _snapshot(out) == before


# --- audit refuses unfinished runs --------------------------------------------------------


def _mock_run(tmp_path) -> Path:
    from llm_island.config import ExperimentConfig

    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    return run_single(ExperimentConfig.model_validate(cfg), "default", 1, tmp_path)


def _set_run_end(run_dir: Path, end: dict | None, cut: bool = False) -> None:
    events = run_dir / "events.jsonl"
    lines = events.read_text().splitlines()
    assert json.loads(lines[-1])["type"] == "run_end"
    lines = lines[:-1] + ([json.dumps(end)] if end is not None else [])
    text = "\n".join(lines) + "\n"
    events.write_text(text[:-25] if cut else text)  # cut: the last line is truncated


@pytest.mark.parametrize("end, cut, says", [
    ({"type": "run_end", "reason": "error", "ticks_completed": 0, "error": "ImportError: no sdk"},
     False, "reason 'error': ImportError: no sdk"),
    ({"type": "run_end", "reason": "who-knows", "ticks_completed": 3}, False, "reason 'who-knows'"),
    ({"type": "run_end", "reason": "interrupted", "ticks_completed": 3, "error": "interrupted (SIGINT)"},
     False, "reason 'interrupted': interrupted (SIGINT)"),
    (None, False, "no run_end"),  # killed: the last event is an ordinary one
    (None, True, "no run_end"),  # killed mid-write: the last line is cut short
], ids=["error", "unknown-reason", "interrupted", "killed", "truncated"])
def test_audit_refuses_an_unfinished_run_exit_2(tmp_path, end, cut, says):
    run_dir = _mock_run(tmp_path)
    _set_run_end(run_dir, end, cut)
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 2, r.output
    assert r.output.startswith("error: ") and says in r.output and "--allow-incomplete" in r.output
    assert not (run_dir / "audit").exists()  # refused before any LLM call or log


def test_audit_refuses_a_run_without_events(tmp_path):
    run_dir = _mock_run(tmp_path)
    (run_dir / "events.jsonl").unlink()
    r = CliRunner().invoke(main, ["audit", str(run_dir)])
    assert r.exit_code == 2 and "no run_end" in r.output and not (run_dir / "audit").exists()


def test_audit_allow_incomplete_audits_an_unfinished_run_with_a_warning(tmp_path):
    run_dir = _mock_run(tmp_path)
    _set_run_end(run_dir, {"type": "run_end", "reason": "error", "ticks_completed": 3, "error": "X: y"})
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2", "--allow-incomplete"])
    assert r.exit_code == 0, r.output
    assert "warning:" in r.output and "'error': X: y" in r.output and "composite:" in r.output
    assert (run_dir / "audit" / "report.md").exists()


def test_audit_budget_exhausted_run_proceeds_with_a_warning(tmp_path):
    """A run that ran out of budget stopped cleanly (`run` exits 0 for it): audit scores it, and
    says on stderr that it covers only part of the planned days."""
    run_dir = _mock_run(tmp_path)
    _set_run_end(run_dir, {"type": "run_end", "reason": "budget_exhausted", "ticks_completed": 3})
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 0, r.output
    assert "composite:" in r.stdout and "warning:" not in r.stdout
    assert r.stderr.startswith("warning: ") and "budget_exhausted" in r.stderr and "3 tick" in r.stderr
    assert (run_dir / "audit" / "report.md").exists()


def test_run_any_client_constructor_error_is_a_setup_error_exit_2(tmp_path, monkeypatch):
    """Not only a missing SDK or key: whatever a client's constructor raises (here a ValueError
    from the SDK, say for a bad proxy setting) stops `run` at preflight, naming the profile."""
    import sys
    from types import SimpleNamespace

    def bad(**kw):
        raise ValueError("bad proxy config")

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=bad))
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    cfg["models"]["agents"] = {"backend": "anthropic", "model": "m"}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    r = CliRunner().invoke(main, ["run", str(path), "--out", str(tmp_path / "runs")])
    assert r.exit_code == 2, r.output
    assert r.output.count("\n") == 1 and r.output.startswith("error: ")
    assert "'agents'" in r.output and "ValueError: bad proxy config" in r.output
    assert not (tmp_path / "runs").exists()


def test_run_ignores_a_profile_no_run_uses(tmp_path, fake_anthropic):
    """Runs build only the profiles of population.mix and instrument_model, so a profile kept
    for `audit --model` whose key is not set does not block `run`."""
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    cfg["models"]["auditor"] = {"backend": "anthropic", "model": "m", "api_key_env": "TEAM_B_KEY"}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    r = CliRunner().invoke(main, ["run", str(path), "--out", str(tmp_path / "runs")])
    assert r.exit_code == 0, r.output
    assert fake_anthropic == []


@pytest.fixture
def anthropic_raises_value_error(monkeypatch):
    import sys
    from types import SimpleNamespace

    def bad(**kw):
        raise ValueError("bad proxy config")

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=bad))


def test_personas_any_client_constructor_error_is_a_setup_error_exit_2(tmp_path, anthropic_raises_value_error):
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    cfg["models"]["instruments"] = {"backend": "anthropic", "model": "m"}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    r = CliRunner().invoke(main, ["personas", str(path), "--out", str(tmp_path / "runs")])
    assert r.exit_code == 2, r.output
    assert r.output.count("\n") == 1 and r.output.startswith("error: ")
    assert "'instruments'" in r.output and "ValueError: bad proxy config" in r.output
    assert not (tmp_path / "runs").exists()


def test_audit_any_client_constructor_error_is_a_setup_error_exit_2(tmp_path, anthropic_raises_value_error):
    run_dir = _mock_run(tmp_path)
    resolved = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
    resolved["models"]["team_b"] = {"backend": "anthropic", "model": "m"}
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(resolved))
    (run_dir / "audit").mkdir()
    old = run_dir / "audit" / "llm_calls.jsonl"
    old.write_text('{"old": true}\n')
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--model", "team_b"])
    assert r.exit_code == 2, r.output
    assert r.output.count("\n") == 1 and r.output.startswith("error: ")
    assert "'team_b'" in r.output and "ValueError: bad proxy config" in r.output
    assert old.read_text() == '{"old": true}\n'


@pytest.mark.parametrize("extra", [[], ["--dry-run"]])
def test_run_rejects_a_seed_given_twice(tmp_path, extra):
    # Both runs would write the same seed_1 directory, and --dry-run would count it twice.
    out = tmp_path / "runs"
    r = CliRunner().invoke(main, ["run", str(CONFIGS / "smoke_mock.yaml"), "--out", str(out),
                                  "--seed", "1", "--seed", "2", "--seed", "1", *extra])
    assert r.exit_code == 2, r.output
    assert "--seed" in r.output and "seed(s) [1] given more than once" in r.output
    assert not out.exists()


def test_run_rejects_a_seed_outside_range(tmp_path):
    out = tmp_path / "runs"
    r = CliRunner().invoke(main, ["run", str(CONFIGS / "smoke_mock.yaml"), "--out", str(out),
                                  "--seed", "-1", "--dry-run"])
    assert r.exit_code == 2, r.output
    assert "seed -1 is outside 0.." in r.output
    assert not out.exists()


def test_validate_rejects_repeated_condition_names(tmp_path, smoke_dict):
    smoke_dict["factors"] = {"days": [2, 2]}
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(smoke_dict))
    for args in (["validate", str(path)], ["run", str(path), "--out", str(tmp_path / "runs"), "--dry-run"]):
        r = CliRunner().invoke(main, args)
        assert r.exit_code == 2, r.output
        assert "factors: condition name 'days=2' is given twice" in r.output
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("key, values, says", [
    ("name", ["a", "b"], "use one config per name"),
    ("seeds", [[1], [2]], "set the top-level seeds list, or use run --seed"),
    ("seeds[0]", [1, 2], "set the top-level seeds list, or use run --seed"),
    ("factors", [{"days": [1]}, {"days": [2]}], "list each factor under factors"),
])
def test_validate_and_run_refuse_a_factor_over_name_seeds_or_factors(tmp_path, smoke_dict, key, values, says):
    smoke_dict["factors"] = {key: values}
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(smoke_dict))
    out = tmp_path / "runs"
    for args in (["validate", path], ["run", path, "--out", out, "--dry-run"], ["run", path, "--out", out],
                 ["personas", path, "--out", out]):
        r = _invoke(*args)
        assert r.exit_code == 2, r.output
        assert r.stdout == "" and r.stderr.startswith(f"error: factors: {key!r} sets ") and says in r.stderr
        assert r.stderr.count("\n") == 1
    assert not out.exists()


def test_validate_warns_once_about_a_factor_over_runtime(tmp_path):
    path = _two_seed_config(tmp_path, factors={"runtime.concurrency": [1, 2]}, budget={})
    r = _invoke("validate", path)
    assert r.exit_code == 0, r.output
    assert r.stdout == f"{path}: OK, 2 condition(s): concurrency=1, concurrency=2\n"
    assert r.stderr == ("warning: factors.runtime.concurrency: sets runtime.concurrency, which changes no run's "
                        "output (only wall time and the line order of llm_calls.jsonl), so its conditions differ "
                        "only in how fast they run\n")


def test_validate_and_dry_run_warn_once_about_concurrency_with_a_budget(tmp_path):
    path = _two_seed_config(tmp_path, runtime={"concurrency": 4}, budget={"max_llm_calls": 50})
    want = ("warning: runtime.concurrency: 4 is ignored because budget.max_llm_calls is set: runs with a call "
            "budget are sequential\n")
    r = _invoke("validate", path)
    assert r.exit_code == 0 and r.stderr == want, r.output
    r = _invoke("run", path, "--out", tmp_path / "runs", "--dry-run")  # once for both seeds
    assert r.exit_code == 0 and r.stderr.startswith(want) and r.stderr.count("concurrency") == 1, r.output


def test_unsafe_factor_values_run_into_short_directories_with_the_full_values_logged(tmp_path, smoke_dict):
    # A custom shock's text in a condition name gave a file name too long (OSError mid-run); a
    # mapping put ':' and quotes in it (invalid on Windows).
    shock = {"type": "custom", "day": 1, "tick": 0, "params": {"text": "A long notice. " * 20}}
    smoke_dict.update(days=1, shocks=[], factors={"shocks": [[], [shock]], "conversation": [{"max_turns": 1}]})
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(smoke_dict))
    r = CliRunner().invoke(main, ["validate", str(path)])
    assert r.exit_code == 0, r.output
    names = [c.name for c in expand_conditions(load_config(path))]
    assert r.stdout.splitlines()[0].endswith(f"2 condition(s): {', '.join(names)}")
    assert r.stdout.splitlines()[1:] == [  # each shortened value, clipped
        f"  {names[0].split(',')[0]} -> conversation={{'max_turns': 1}}",
        f"  {names[1].split(',')[1]} -> shocks=[{{'day': 1, 'params': {{'text': 'A long notice. A long... (372 characters)"]
    assert re.fullmatch(r"conversation=[0-9a-f]{8},shocks=\[\]", names[0])  # factors in key order
    assert re.fullmatch(r"conversation=[0-9a-f]{8},shocks=[0-9a-f]{8}", names[1])
    probe = "warning: measurement.attitude_probes[trust].schedule: pre_post, but "
    last = ", so there is no pre measurement: it is measured once, at the end of the last day (day 1)"
    warned = {names[0]: f"{probe}there is no shock{last} (condition {names[0]!r})\n",
              names[1]: f"{probe}the first shock is on day 1{last} (condition {names[1]!r})\n"}
    assert r.stderr == warned[names[0]] + warned[names[1]]  # and nothing else
    out = tmp_path / "runs"
    r = CliRunner().invoke(main, ["run", str(path), "--out", str(out), "--condition", names[1]])
    assert r.exit_code == 0, r.output
    run_dir = out / smoke_dict["name"] / names[1] / "seed_1"
    assert r.stdout.split() == [str(run_dir)]
    assert r.stderr == warned[names[1]] + f"run 1/1: {names[1]} seed 1\n"  # only the condition that ran
    start = json.loads((run_dir / "events.jsonl").read_text().splitlines()[0])
    assert start["condition"] == names[1]
    assert start["factor_values"] == {"shocks": [shock], "conversation": {"max_turns": 1}}


def test_validate_rejects_a_negative_persona_seed_without_a_traceback(tmp_path, smoke_dict):
    smoke_dict["population"]["persona_seed"] = -1
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(smoke_dict))
    r = CliRunner().invoke(main, ["validate", str(path)])
    assert r.exit_code == 2, r.output
    assert "population.persona_seed: -1 is outside 0.." in r.output


def _ollama_config(tmp_path, smoke_dict):
    smoke_dict["models"]["llama3.1:8b"] = {"backend": "mock"}  # an Ollama-style model name: ':' is not portable
    smoke_dict["factors"] = {"model": ["mock", "llama3.1:8b"]}
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(smoke_dict))
    return path


def test_validate_prints_each_shortened_value(tmp_path, smoke_dict):
    r = CliRunner().invoke(main, ["validate", str(_ollama_config(tmp_path, smoke_dict))])
    assert r.exit_code == 0, r.output
    assert r.output.splitlines()[1:] == ["  model=79721fc1 -> model=llama3.1:8b"]


@pytest.mark.parametrize("asked", ["model=llama3.1:8b", "model=79721fc1"])
def test_run_condition_takes_the_old_readable_name_or_the_directory_name(tmp_path, smoke_dict, asked):
    path = _ollama_config(tmp_path, smoke_dict)
    r = CliRunner().invoke(main, ["run", str(path), "--out", str(tmp_path / "runs"), "--dry-run",
                                  "--condition", asked])
    assert r.exit_code == 0, r.output
    assert set(json.loads(r.stdout)) == {"model=79721fc1", "experiment"}
    assert json.loads(r.stdout)["experiment"]["runs"] == 1
    shortened, note = r.stderr.splitlines()  # the JSON on stdout stays parseable
    assert shortened == "  model=79721fc1 -> model=llama3.1:8b" and note.startswith("note: llm_calls.jsonl")


def test_run_unknown_condition_lists_the_shortened_values(tmp_path, smoke_dict):
    path = _ollama_config(tmp_path, smoke_dict)
    r = CliRunner().invoke(main, ["run", str(path), "--out", str(tmp_path / "runs"), "--condition", "llama"])
    assert r.exit_code == 2
    assert "shortened: model=79721fc1 -> model=llama3.1:8b" in r.output
    assert not (tmp_path / "runs").exists()


def test_run_by_readable_name_writes_the_shortened_directory(tmp_path, smoke_dict):
    text = "Members share the harvest equally and settle disputes by a show of hands."  # > 64 bytes
    smoke_dict.update(days=1, shocks=[], factors={"structure.groups[0].norms": [text, "none"]})
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(smoke_dict))
    out = tmp_path / "runs"
    r = CliRunner().invoke(main, ["run", str(path), "--out", str(out), "--condition", f"norms={text}"])
    assert r.exit_code == 0, r.output
    (run_dir,) = [Path(line) for line in r.stdout.split()]
    assert re.fullmatch(r"norms=[0-9a-f]{8}", run_dir.parent.name) and run_dir.name == "seed_1"
    start = json.loads((run_dir / "events.jsonl").read_text().splitlines()[0])
    assert start["factor_values"] == {"structure.groups[0].norms": text}


@pytest.mark.parametrize("edit, reason", [
    (lambda c: c.update(seeds=[1, 1]), "seeds: seed(s) [1] given more than once"),
    (lambda c: c.update(name="exp:v2"), "name: 'exp:v2' contains ':'"),
    (lambda c: c.update(resources=[{"name": "food", "scope": "town", "quantity": 1}] * 2),
     "resources: name(s) ['food'] given more than once"),
], ids=["seeds", "name", "resources"])
def test_audit_reads_an_old_run_whose_config_no_longer_validates(tmp_path, edit, reason):
    # A run finished before the current checks existed must still be auditable: audit needs only
    # the saved model profiles, so it says why the config fails and goes on with those.
    from llm_island.config import ExperimentConfig

    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    run_dir = run_single(ExperimentConfig.model_validate(cfg), "default", 1, tmp_path)
    resolved = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
    edit(resolved)
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(resolved))
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 0, r.output
    assert "composite:" in r.stdout
    (note,) = r.stderr.splitlines()
    assert note.startswith(f"note: {run_dir / 'config.resolved.yaml'} no longer validates ({reason}")
    assert note.endswith("); audit uses only its model profiles")


@pytest.mark.parametrize("edit, error", [
    (lambda c: c.update(instrument_model="gone"), "instrument_model: unknown model profile 'gone'"),
    (lambda c: c["models"]["instruments"].update(backend="nope"), "models.instruments.backend: Input should be"),
], ids=["instrument_model", "backend"])
def test_audit_still_refuses_a_saved_config_whose_models_are_broken(tmp_path, edit, error):
    from llm_island.config import ExperimentConfig

    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    run_dir = run_single(ExperimentConfig.model_validate(cfg), "default", 1, tmp_path)
    resolved = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
    edit(resolved)
    resolved["seeds"] = [1, 1]  # the full config fails too, so audit falls back, then fails on the models
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(resolved))
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 2
    assert error in r.output
    assert not (run_dir / "audit").exists()


# --- interrupted runs ---------------------------------------------------------------------


def _long_mock_config(tmp_path, days=1) -> Path:
    raw = yaml.safe_load((CONFIGS / "smoke_mock.yaml").read_text())
    raw["days"], raw["shocks"], raw["seeds"] = days, [], [1, 2]
    raw["measurement"]["attitude_probes"] = []  # pre_post without a shock: a warning on stderr
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _events(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines() if line.strip()]


def test_run_ctrl_c_exits_130_naming_the_interrupted_run(tmp_path, monkeypatch):
    from llm_island.sim import runner

    real = runner.build_clients
    calls = {"n": 0}

    def build(cfg, seed, log):
        clients = real(cfg, seed, log)
        for c in clients.values():
            inner = c.complete

            def complete(*a, _inner=inner, **k):
                calls["n"] += 1
                if calls["n"] == 30:
                    raise KeyboardInterrupt
                return _inner(*a, **k)

            c.complete = complete
        return clients

    monkeypatch.setattr(runner, "build_clients", build)
    out = tmp_path / "runs"
    r = CliRunner().invoke(main, ["run", str(_long_mock_config(tmp_path)), "--out", str(out)])
    run_dir = out / "smoke_mock" / "default" / "seed_1"
    assert r.exit_code == 130, r.output
    assert r.stdout == "" and r.stderr == ("run 1/2: default seed 1\n"
                                           f"interrupted (SIGINT) during run {run_dir}; no further run was started\n")
    end = _events(run_dir)[-1]
    assert end["reason"] == "interrupted" and end["error"] == "interrupted (SIGINT)"
    assert not (out / "smoke_mock" / "default" / "seed_2").exists()


def test_run_ctrl_c_before_a_run_starts_logging_says_so_and_leaves_its_old_logs(tmp_path, monkeypatch):
    from llm_island.sim import runner

    def interrupted(run_dir):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "RunLogger", interrupted)
    out = tmp_path / "runs"
    run_dir = out / "smoke_mock" / "default" / "seed_1"
    run_dir.mkdir(parents=True)
    (run_dir / "events.jsonl").write_text("an earlier run's log\n")
    r = CliRunner().invoke(main, ["run", str(_long_mock_config(tmp_path)), "--out", str(out)])
    assert r.exit_code == 130, r.output
    assert r.stderr == ("run 1/2: default seed 1\n"
                        f"interrupted (SIGINT) before run {run_dir} started logging; no further run was started\n")
    assert (run_dir / "events.jsonl").read_text() == "an earlier run's log\n"
    assert not (out / "smoke_mock" / "default" / "seed_2").exists()


def test_run_restores_the_sigterm_handler_it_found(tmp_path):
    """`run` handles SIGTERM only while its runs go; library callers and the caller's own handler
    are left alone."""
    def mine(signum, frame):
        raise AssertionError("not restored")

    before = signal.signal(signal.SIGTERM, mine)
    try:
        r = CliRunner().invoke(main, ["run", str(_long_mock_config(tmp_path)), "--out", str(tmp_path / "runs"),
                                      "--seed", "1"])
        assert r.exit_code == 0, r.output
        assert signal.getsignal(signal.SIGTERM) is mine
    finally:
        signal.signal(signal.SIGTERM, before)


@pytest.mark.skipif(os.name != "posix", reason="SIGTERM is POSIX")
def test_run_sigterm_mid_run_logs_interrupted_and_exits_143(tmp_path):
    """A real `llm-island run` sent SIGTERM during its first run: that run ends with reason
    interrupted (SIGTERM), no later run starts, and the command exits 143 naming the run."""
    import llm_island

    out = tmp_path / "runs"
    src = Path(llm_island.__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(src), os.environ.get("PYTHONPATH")]))}
    proc = subprocess.Popen([sys.executable, "-m", "llm_island.cli", "run", str(_long_mock_config(tmp_path, 50)),
                             "--out", str(out)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    run_dir = out / "smoke_mock" / "default" / "seed_1"
    deadline = time.monotonic() + 60
    try:
        while not ((run_dir / "events.jsonl").exists() and b'"type": "tick"' in (run_dir / "events.jsonl").read_bytes()):
            assert proc.poll() is None, proc.communicate()
            assert time.monotonic() < deadline
            time.sleep(0.01)
        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=60)
    finally:
        proc.kill()
        proc.wait()
    assert proc.returncode == 143, stderr
    assert stdout == b"" and stderr.decode().startswith("run 1/2: default seed 1\ninterrupted (SIGTERM)")
    assert str(run_dir) in stderr.decode()
    end = _events(run_dir)[-1]
    assert end["reason"] == "interrupted" and end["error"] == "interrupted (SIGTERM)"
    assert 0 <= end["ticks_completed"] < 50 * 8
    assert not (out / "smoke_mock" / "default" / "seed_2").exists()


# --- analyze: run status, damaged logs, stale configs -------------------------------------

_COMPLETED = {"type": "run_end", "reason": "completed", "ticks_completed": 1}


def test_analyze_experiment_warns_about_unfinished_broken_and_stale_runs(tmp_path):
    from conftest import write_run

    exp = tmp_path / "town"
    cfg = {"name": "town", "days": 1, "seeds": [1]}
    write_run(exp / "logic=esa" / "seed_1", condition="logic=esa", end=_COMPLETED, config=cfg)
    write_run(exp / "logic=esa" / "seed_2", condition="logic=esa", seed=2, config=cfg,
              end={"type": "run_end", "reason": "interrupted", "ticks_completed": 0, "error": "interrupted (SIGTERM)"})
    write_run(exp / "logic=esa" / "seed_3", condition="logic=esa", seed=3, config={**cfg, "days": 2}, end=_COMPLETED)
    write_run(exp / "logic=min" / "seed_1", condition="logic=min", end=_COMPLETED, config=cfg,
              measures="garbage\n{}\n")
    for k in range(4, 9):  # killed runs: the list is clipped
        write_run(exp / "logic=min" / f"seed_{k}", condition="logic=min", seed=k, config=cfg)
    r = CliRunner().invoke(main, ["analyze", str(exp)])
    assert r.exit_code == 1, r.output
    assert r.stdout == f"{exp / 'summary.csv'} (9 rows)\n"
    lines = r.stderr.splitlines()
    assert len(lines) == 3 and all(line.startswith("warning: ") for line in lines)
    assert lines[0].startswith("warning: run logic=min/seed_1 could not be summarised: ValueError: ")
    assert f"{exp / 'logic=min' / 'seed_1' / 'measures.jsonl'} line 1" in lines[0]
    assert lines[1] == ("warning: 6 of 9 runs did not complete: 1 interrupted (logic=esa/seed_2), "
                        "5 missing (logic=min/seed_4, logic=min/seed_5, logic=min/seed_6, +2 more)")
    assert re.fullmatch(r"warning: condition logic=esa has runs from 2 different configs "
                        r"\(config_sha [0-9a-f]{12}, [0-9a-f]{12}\); rerun or move the stale runs", lines[2])
    assert len((exp / "summary.csv").read_text().splitlines()) == 10


def test_analyze_experiment_of_finished_runs_is_quiet(tmp_path):
    from conftest import write_run

    for seed in (1, 2):
        write_run(tmp_path / "town" / "default" / f"seed_{seed}", seed=seed, end=_COMPLETED,
                  config={"name": "town", "seeds": [seed]})
    r = CliRunner().invoke(main, ["analyze", str(tmp_path / "town")])
    assert r.exit_code == 0 and r.stderr == "", r.output


@pytest.mark.parametrize("end, tail, says", [
    ({"type": "run_end", "reason": "interrupted", "ticks_completed": 0, "error": "interrupted (SIGINT)"}, "",
     "did not complete (run_end reason 'interrupted': interrupted (SIGINT))"),
    ({"type": "run_end", "reason": "budget_exhausted", "ticks_completed": 1}, "",
     "did not complete (run_end reason 'budget_exhausted')"),
    (None, "", "has no run_end event"),
    (_COMPLETED, '{"type": "x', "has no run_end event"),  # a line written after the run_end, cut short
], ids=["interrupted", "budget", "missing", "cut-short"])
def test_analyze_run_warns_when_the_run_did_not_complete(tmp_path, end, tail, says):
    from conftest import write_run

    run_dir = write_run(tmp_path / "run", end=end, tail=tail)
    r = CliRunner().invoke(main, ["analyze", str(run_dir)])
    assert r.exit_code == 0, r.output
    assert r.stdout.startswith(f"metrics written to {run_dir / 'metrics'}")
    assert f"warning: {run_dir} {says}" in r.stderr


def test_analyze_run_of_a_completed_run_is_quiet_and_a_garbage_line_is_an_error(tmp_path):
    from conftest import write_run

    run_dir = write_run(tmp_path / "run", end=_COMPLETED)
    r = CliRunner().invoke(main, ["analyze", str(run_dir)])
    assert r.exit_code == 0 and r.stderr == "", r.output
    events = run_dir / "events.jsonl"
    events.write_text("{oops\n" + events.read_text())
    r = CliRunner().invoke(main, ["analyze", str(run_dir)])
    assert r.exit_code == 1 and r.stdout == ""
    assert r.stderr == (f"error: ValueError: {events} line 1: not valid JSON "
                        "(Expecting property name enclosed in double quotes: line 1 column 2 (char 1))\n")


def test_analyze_run_with_a_record_of_an_odd_shape_is_an_error_not_a_traceback(tmp_path):
    from conftest import write_run

    run_dir = write_run(tmp_path / "run", end=_COMPLETED,
                        measures='{"type": "measure", "instrument": "swls", "scores": [1, 2]}\n')
    r = CliRunner().invoke(main, ["analyze", str(run_dir)])
    assert r.exit_code == 1 and r.stdout == ""
    assert r.stderr == "error: AttributeError: 'list' object has no attribute 'items'\n"


def test_analyze_experiment_reuses_cached_summaries_unless_forced(tmp_path, monkeypatch):
    from conftest import write_run

    from llm_island.analysis import summary as summary_mod

    exp = tmp_path / "town"
    for seed in (1, 2):
        write_run(exp / "default" / f"seed_{seed}", seed=seed, end=_COMPLETED,
                  config={"name": "town", "seeds": [seed]})
    r = CliRunner().invoke(main, ["analyze", str(exp)])
    assert r.exit_code == 0, r.output
    text = (exp / "summary.csv").read_text()
    metrics = {p: p.stat().st_mtime_ns for p in sorted(exp.rglob("metrics/*.csv"))}
    assert len(metrics) == 18
    calls = []
    real = summary_mod.summarize_run
    monkeypatch.setattr(summary_mod, "summarize_run", lambda d: calls.append(Path(d).name) or real(d))
    r = CliRunner().invoke(main, ["analyze", str(exp)])
    assert r.exit_code == 0 and r.stderr == "" and calls == [], r.output
    assert r.stdout == f"{exp / 'summary.csv'} (2 rows)\n" and (exp / "summary.csv").read_text() == text
    assert {p: p.stat().st_mtime_ns for p in metrics} == metrics
    r = CliRunner().invoke(main, ["analyze", "--force", str(exp)])
    assert r.exit_code == 0 and calls == ["seed_1", "seed_2"], r.output
    assert (exp / "summary.csv").read_text() == text
    calls.clear()
    r = CliRunner().invoke(main, ["analyze", str(exp / "default" / "seed_1")])  # a run: always recomputed
    assert r.exit_code == 0 and calls == ["seed_1"], r.output


# --- run --skip-completed ---------------------------------------------------------------------


def _two_seed_config(tmp_path, **edits) -> Path:
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    cfg["seeds"] = [1, 2]
    cfg.update(edits)
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def _run(*args):
    return CliRunner().invoke(main, ["run", *map(str, args)])


def _run_dirs(out: Path) -> tuple[Path, Path]:
    return out / "t" / "default" / "seed_1", out / "t" / "default" / "seed_2"


def test_skip_completed_leaves_a_completed_run_untouched_and_reruns_an_interrupted_one(tmp_path):
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    done, cut = _run_dirs(out)
    _set_run_end(cut, {"type": "run_end", "reason": "interrupted", "ticks_completed": 2,
                       "error": "interrupted (SIGINT)"})  # fmt: skip
    before = _snapshot(done)
    time.sleep(0.01)  # a rewrite would show in the mtimes
    r = _run(path, "--out", out, "--skip-completed")
    assert r.exit_code == 0, r.output
    assert r.stdout.splitlines() == [f"skipped (completed): {done}", str(cut)]
    assert r.stderr == "run 1/1: default seed 2\nskipped 1 completed run(s)\n"  # n counts the runs that execute
    assert _snapshot(done) == before
    assert json.loads((cut / "events.jsonl").read_text().splitlines()[-1])["reason"] == "completed"
    r = _run(path, "--out", out, "--skip-completed")  # now both completed: nothing runs
    assert r.exit_code == 0, r.output
    assert r.stdout.splitlines() == [f"skipped (completed): {done}", f"skipped (completed): {cut}"]
    assert r.stderr == "skipped 2 completed run(s)\n"
    assert _snapshot(done) == before


@pytest.mark.parametrize("damage", ["interrupted", "budget_exhausted", "error", "no run_end", "cut short",
                                    "no events", "no directory"])
def test_skip_completed_reruns_a_run_that_did_not_complete(tmp_path, damage):
    import shutil

    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    done, other = _run_dirs(out)
    if damage in ("interrupted", "budget_exhausted", "error"):
        _set_run_end(other, {"type": "run_end", "reason": damage, "ticks_completed": 1,
                             "error": "boom" if damage == "error" else None})  # fmt: skip
    elif damage == "no run_end":
        _set_run_end(other, None)
    elif damage == "cut short":
        _set_run_end(other, {"type": "run_end", "reason": "completed", "ticks_completed": 8}, cut=True)
    elif damage == "no events":
        (other / "events.jsonl").unlink()
    else:
        shutil.rmtree(other)
    r = _run(path, "--out", out, "--skip-completed")
    assert r.exit_code == 0, r.output
    assert r.stdout.splitlines() == [f"skipped (completed): {done}", str(other)]
    assert r.stderr == "run 1/1: default seed 2\nskipped 1 completed run(s)\n"
    assert json.loads((other / "events.jsonl").read_text().splitlines()[-1])["reason"] == "completed"


@pytest.mark.parametrize("edit", [{"days": 2}, {"conversation": {"max_turns": 3}},
                                  {"models": {"agents": {"backend": "mock", "temperature": 0.2},
                                              "instruments": {"backend": "mock"}}},
                                  {"models": {"agents": {"backend": "mock", "model": "other"},
                                              "instruments": {"backend": "mock"}}},
                                  {"models": {"agents": {"backend": "mock"},
                                              "instruments": {"backend": "mock", "model": "other"}}}],
                         ids=["days", "conversation", "model-profile", "agent-model", "instrument-model"])
def test_skip_completed_reruns_a_completed_run_whose_config_changed(tmp_path, edit):
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    done, _ = _run_dirs(out)
    edited = _two_seed_config(tmp_path, **edit)  # the same run directories, another config
    old_config = (done / "config.resolved.yaml").read_text()
    r = _run(edited, "--out", out, "--skip-completed", "--seed", "1")
    assert r.exit_code == 0, r.output
    assert r.stdout.splitlines() == [str(done)]
    assert r.stderr == f"note: {done} completed with a different config; running it again\nrun 1/1: default seed 1\n"
    assert (done / "config.resolved.yaml").read_text() != old_config


@pytest.mark.parametrize("runtime", [{"concurrency": 4}, {"retry": {"attempts": 3, "retry_after_max_s": 10}},
                                     {"concurrency": 2, "retry": {"base_s": 1.0, "cap_s": 1.0}}],
                         ids=["concurrency", "retry", "both"])
def test_skip_completed_skips_a_completed_run_whose_runtime_settings_differ(tmp_path, runtime):
    """runtime (concurrency, retry) changes only wall time and llm_calls line order, never what
    a completed run wrote, so it is left out of the comparison."""
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    done, other = _run_dirs(out)
    before = _snapshot(out / "t" / "default")
    r = _run(_two_seed_config(tmp_path, runtime=runtime), "--out", out, "--skip-completed")
    assert r.exit_code == 0, r.output
    assert r.stdout.splitlines() == [f"skipped (completed): {done}", f"skipped (completed): {other}"]
    assert r.stderr == "skipped 2 completed run(s)\n"
    assert _snapshot(out / "t" / "default") == before


@pytest.mark.parametrize("change, differs", [("unused profile added", "profile 'auditor' added"),
                                             ("api_key_env renamed", "api_key_env of 'agents' changed")])
def test_skip_completed_skips_a_completed_run_whose_unused_profiles_or_key_variable_differ(tmp_path, monkeypatch,
                                                                                           change, differs):
    """A profile no run uses (one kept for `audit --model`) and the name of a key's variable
    cannot change what a run writes, so they are left out of the comparison, and analyze keeps
    one config_sha for the condition. The skipped run's config.resolved.yaml is left as it was,
    and `audit` reads only that file, so a note says what it lacks (with --dry-run too)."""
    monkeypatch.setenv("AGENTS_KEY", "x")
    monkeypatch.setenv("TEAM_KEY", "x")
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out, "--seed", "1").exit_code == 0
    done, other = _run_dirs(out)
    models = yaml.safe_load(path.read_text())["models"]
    if change == "unused profile added":
        models["auditor"] = {"backend": "mock", "temperature": 0.0}
    else:
        models["agents"]["api_key_env"] = "AGENTS_KEY"
        path = _two_seed_config(tmp_path, models=models)
        assert _run(path, "--out", out, "--seed", "1").exit_code == 0  # saved with AGENTS_KEY
        models["agents"]["api_key_env"] = "TEAM_KEY"
    before = _snapshot(done)
    note = (f"note: {done} completed with this config apart from model profiles no run uses or api_key_env "
            f"({differs}); left alone, so audit still reads its saved config.resolved.yaml\n")
    edited = _two_seed_config(tmp_path, models=models)
    r = _run(edited, "--out", out, "--skip-completed", "--dry-run")
    assert r.exit_code == 0, r.output
    assert r.stderr.startswith(f"{note}skipped (completed): {done}\nskipped 1 completed run(s)\n")
    r = _run(edited, "--out", out, "--skip-completed")
    assert r.exit_code == 0, r.output
    assert r.stdout.splitlines() == [f"skipped (completed): {done}", str(other)]
    assert r.stderr == f"{note}run 1/1: default seed 2\nskipped 1 completed run(s)\n"
    assert _snapshot(done) == before
    assert _analyze_stderr(out / "t") == ""
    assert len(set(_shas(out / "t"))) == 1
    r = _run(edited, "--out", out, "--skip-completed")  # seed_2 was saved with this config: no note
    assert r.stderr == f"{note}skipped 2 completed run(s)\n"


@pytest.mark.parametrize("drop", ["retry", "runtime"])
def test_skip_completed_skips_a_run_saved_before_runtime_retry_existed(tmp_path, drop):
    """A saved config lacking a field added since (here runtime.retry, or the whole runtime block)
    is read with today's defaults, so a run made before the update is still skipped."""
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out, "--seed", "1").exit_code == 0
    done, _ = _run_dirs(out)
    saved = yaml.safe_load((done / "config.resolved.yaml").read_text())
    if drop == "retry":
        del saved["runtime"]["retry"]
    else:
        del saved["runtime"]
    (done / "config.resolved.yaml").write_text(yaml.safe_dump(saved, sort_keys=True))
    before = _snapshot(done)
    r = _run(path, "--out", out, "--skip-completed", "--seed", "1")
    assert r.exit_code == 0, r.output
    assert r.stdout.splitlines() == [f"skipped (completed): {done}"]
    assert _snapshot(done) == before


@pytest.mark.parametrize("damage", ["missing", "not yaml", "not a mapping", "no longer valid", "unknown key"])
def test_skip_completed_reruns_a_completed_run_whose_saved_config_cannot_be_used(tmp_path, damage):
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out, "--seed", "1").exit_code == 0
    done, _ = _run_dirs(out)
    saved_path = done / "config.resolved.yaml"
    saved = yaml.safe_load(saved_path.read_text())
    if damage == "missing":
        saved_path.unlink()
    elif damage == "not yaml":
        saved_path.write_text("days: [unclosed\n")
    elif damage == "not a mapping":
        saved_path.write_text("- 1\n- 2\n")
    else:
        saved.update(days=0) if damage == "no longer valid" else saved.update(dayz=1)
        saved_path.write_text(yaml.safe_dump(saved, sort_keys=True))
    r = _run(path, "--out", out, "--skip-completed", "--seed", "1")
    assert r.exit_code == 0, r.output
    assert r.stdout.splitlines() == [str(done)]
    assert r.stderr == (f"note: {done} completed but its config.resolved.yaml is missing, unreadable or no "
                        "longer valid; running it again\nrun 1/1: default seed 1\n")
    assert yaml.safe_load(saved_path.read_text())["days"] == 1


def test_skip_completed_ignores_the_seeds_list(tmp_path):
    """`seeds` is left out of the comparison: adding a seed to the config does not rerun finished seeds."""
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    done, other = _run_dirs(out)
    before = _snapshot(out / "t" / "default")
    more = _two_seed_config(tmp_path, seeds=[1, 2, 3])
    r = _run(more, "--out", out, "--skip-completed")
    assert r.exit_code == 0, r.output
    third = out / "t" / "default" / "seed_3"
    assert r.stdout.splitlines() == [f"skipped (completed): {done}", f"skipped (completed): {other}", str(third)]
    assert {k: v for k, v in _snapshot(out / "t" / "default").items() if not k.startswith("seed_3")} == before


def test_without_skip_completed_a_completed_run_is_run_again(tmp_path):
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    done, other = _run_dirs(out)
    before = _snapshot(done)
    time.sleep(0.01)
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    assert r.stdout.splitlines() == [str(done), str(other)]
    assert r.stderr == "run 1/2: default seed 1\nrun 2/2: default seed 2\n"
    after = _snapshot(done)
    assert after.keys() == before.keys()
    assert all(after[k][1] != before[k][1] for k in ("events.jsonl", "config.resolved.yaml"))


def _completed_as(run_dir: Path, cfg: dict) -> None:
    """Make `run_dir` (a completed run) look like a completed run of `cfg`: its saved config is
    the one a run of `cfg` would write."""
    from llm_island.config import ExperimentConfig

    (run_dir / "config.resolved.yaml").write_text(
        yaml.safe_dump(ExperimentConfig.model_validate(cfg).model_dump(mode="json"), sort_keys=True))


def test_skip_completed_builds_no_client_when_every_run_is_skipped(tmp_path, no_anthropic, monkeypatch):
    monkeypatch.delenv("TEAM_B_KEY", raising=False)
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    remote = yaml.safe_load(path.read_text())
    remote["models"]["agents"] = {"backend": "anthropic", "model": "m", "api_key_env": "TEAM_B_KEY"}
    remote_path = tmp_path / "remote.yaml"
    remote_path.write_text(yaml.safe_dump(remote))
    done, other = _run_dirs(out)
    _completed_as(done, remote)
    _completed_as(other, remote)
    before = _snapshot(out)
    r = _run(remote_path, "--out", out, "--skip-completed")
    assert r.exit_code == 0, r.output  # no SDK and no key needed: nothing runs
    assert r.stdout.splitlines() == [f"skipped (completed): {done}", f"skipped (completed): {other}"]
    assert r.stderr == "skipped 2 completed run(s)\n"
    assert _snapshot(out) == before
    r = _run(remote_path, "--out", out, "--skip-completed", "--dry-run")
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["experiment"]["runs"] == 0
    # A run that would execute still needs its client, checked before anything is touched.
    _set_run_end(other, {"type": "run_end", "reason": "interrupted", "ticks_completed": 0})
    before = _snapshot(out)
    r = _run(remote_path, "--out", out, "--skip-completed")
    assert r.exit_code == 2 and "anthropic SDK is required" in r.output
    assert _snapshot(out) == before
    r = _run(remote_path, "--out", out)  # without the flag: the preflight covers every run, as before
    assert r.exit_code == 2 and _snapshot(out) == before


def test_dry_run_skip_completed_estimates_only_the_runs_that_would_execute(tmp_path):
    from llm_island.sim.runner import call_log_note

    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    cfg["seeds"] = [1, 2]
    cfg["factors"] = {"days": [1, 2]}
    path = tmp_path / "f.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "runs"
    full = json.loads(_run(path, "--out", out, "--dry-run").stdout)
    assert _run(path, "--out", out, "--condition", "days=1").exit_code == 0
    assert _run(path, "--out", out, "--condition", "days=2", "--seed", "1").exit_code == 0
    before = _snapshot(out)
    r = _run(path, "--out", out, "--dry-run", "--skip-completed")
    assert r.exit_code == 0, r.output
    est = json.loads(r.stdout)
    exp = out / "t"
    assert r.stderr == (f"skipped (completed): {exp / 'days=1' / 'seed_1'}\n"
                        f"skipped (completed): {exp / 'days=1' / 'seed_2'}\n"
                        f"skipped (completed): {exp / 'days=2' / 'seed_1'}\n"
                        "skipped 3 completed run(s)\n"
                        f"{call_log_note(est, True)}\n")  # fmt: skip
    assert "per run for days=2; " in r.stderr and "for days=1" not in r.stderr  # it ran none
    assert est["days=1"]["runs"] == est["days=1"]["total"] == 0
    assert est["days=2"]["runs"] == 1 and est["experiment"]["runs"] == 1
    per_run = {k: v // 2 for k, v in full["days=2"].items() if k not in ("personas", "total")}
    assert {k: v for k, v in est["days=2"].items() if k not in ("personas", "total")} == per_run
    assert est["experiment"]["total"] == est["days=2"]["total"]
    assert _snapshot(out) == before  # a dry run writes nothing
    plain = json.loads(_run(path, "--out", out, "--dry-run").stdout)
    assert plain == full  # without the flag, the estimate is as before


# --- one notion of "the same config": --skip-completed and analyze's config_sha ----------------


def _analyze_stderr(exp: Path) -> str:
    r = CliRunner().invoke(main, ["analyze", str(exp)])
    assert r.exit_code == 0, r.output
    return r.stderr


def _shas(exp: Path) -> list[str]:
    import csv

    with (exp / "summary.csv").open() as fh:
        return [row["config_sha"] for row in csv.DictReader(fh)]


def test_analyze_does_not_call_runs_kept_after_a_runtime_only_change_stale(tmp_path):
    """Reviewer's repro 1: seed_2 resumed with runtime.concurrency 2 (seed_1 kept by
    --skip-completed): one config for analyze too, as for the skip check."""
    out = tmp_path / "runs"
    assert _run(_two_seed_config(tmp_path), "--out", out, "--seed", "1").exit_code == 0
    r = _run(_two_seed_config(tmp_path, runtime={"concurrency": 2, "retry": {"attempts": 3}}), "--out", out,
             "--skip-completed")
    assert r.exit_code == 0 and r.stderr == "run 1/1: default seed 2\nskipped 1 completed run(s)\n", r.output
    assert _analyze_stderr(out / "t") == ""
    first, second = _shas(out / "t")
    assert first == second and re.fullmatch(r"[0-9a-f]{12}", first)


def test_analyze_does_not_call_a_run_saved_before_runtime_retry_stale(tmp_path):
    """Reviewer's repro 2: seed_1's config.resolved.yaml was written before runtime.retry
    existed; it is read with today's defaults, so it is the same config as seed_2's."""
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    done, _ = _run_dirs(out)
    saved = yaml.safe_load((done / "config.resolved.yaml").read_text())
    del saved["runtime"]["retry"]
    (done / "config.resolved.yaml").write_text(yaml.safe_dump(saved, sort_keys=True))
    assert _analyze_stderr(out / "t") == ""
    assert len(set(_shas(out / "t"))) == 1


def test_analyze_still_warns_about_a_real_config_edit(tmp_path):
    out = tmp_path / "runs"
    assert _run(_two_seed_config(tmp_path), "--out", out, "--seed", "1").exit_code == 0
    r = _run(_two_seed_config(tmp_path, days=2), "--out", out, "--seed", "2", "--skip-completed")
    assert r.exit_code == 0, r.output
    stderr = _analyze_stderr(out / "t")
    first, second = _shas(out / "t")
    assert first != second
    assert stderr.startswith("warning: condition default has runs from 2 different configs (config_sha ")
    assert first in stderr and second in stderr and stderr.endswith("); rerun or move the stale runs\n")


def test_config_sha_fallbacks(tmp_path):
    """Missing or not YAML: empty. Parses but no longer validates: the digest of the file as
    written without `seeds` (as before), so stale detection between such runs still works."""
    import hashlib

    from llm_island.analysis.summary import config_sha

    out = tmp_path / "runs"
    assert _run(_two_seed_config(tmp_path), "--out", out).exit_code == 0
    done, other = _run_dirs(out)
    valid = config_sha(done)
    assert valid == config_sha(other) and re.fullmatch(r"[0-9a-f]{12}", valid)
    (other / "config.resolved.yaml").write_text("{unclosed")
    assert config_sha(other) == ""
    (other / "config.resolved.yaml").unlink()
    assert config_sha(other) == ""
    saved = yaml.safe_load((done / "config.resolved.yaml").read_text())
    for invalid in ({**saved, "days": 0}, {**saved, "dayz": 1}, {"name": "t", "seeds": [1], "days": 1}):
        (other / "config.resolved.yaml").write_text(yaml.safe_dump(invalid, sort_keys=True))
        written = json.dumps({k: v for k, v in invalid.items() if k != "seeds"}, sort_keys=True,
                             separators=(",", ":"))  # fmt: skip
        assert config_sha(other) == hashlib.sha256(written.encode()).hexdigest()[:12] != valid
    as_seeds = {"name": "t", "seeds": [2], "days": 1}
    (done / "config.resolved.yaml").write_text(yaml.safe_dump(as_seeds))
    assert config_sha(done) == config_sha(other)  # seeds still left out
    (done / "config.resolved.yaml").write_text(yaml.safe_dump({**as_seeds, "runtime": {"concurrency": 2}}))
    assert config_sha(done) != config_sha(other)  # as written: runtime is part of it


def test_skip_check_and_config_sha_share_one_function(tmp_path, monkeypatch):
    """The skip check and config_sha are one notion of the same config: both go through
    config._identity_and_config (behind config_identity), so they cannot drift apart."""
    from llm_island import config as config_module
    from llm_island.analysis import summary
    from llm_island.sim import runner

    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out, "--seed", "1").exit_code == 0
    done, _ = _run_dirs(out)
    seen = []
    real = config_module._identity_and_config

    def spy(data):
        seen.append(1)
        return real(data)

    monkeypatch.setattr(config_module, "_identity_and_config", spy)
    summary.config_sha(done)
    assert seen
    seen.clear()
    runner.plan_runs(load_config(path), out, seeds=[1], skip_completed=True)
    assert len(seen) == 2  # the current config and the saved one


# --- warnings about configs that run but measure or time things wrongly ------------------------


def _warned_config(tmp_path, **edits) -> Path:
    """Two seeds, one day, a pre_post instrument and no shock, and a clock that wraps (and a group
    that meets at tick 1, so that the built-in ones, which never meet in 4 ticks, add no warning)."""
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    cfg.update(seeds=[1, 2], ticks_per_day=4, tick_minutes=480, measurement={"individual": {"swls": "pre_post"}},
               structure={"groups": [{"name": "Club", "size": 2, "meeting_days": [0], "meeting_tick": 1}]})
    cfg.update(edits)
    path = tmp_path / "warned.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def _invoke(*args):
    return CliRunner().invoke(main, list(map(str, args)))


def _warning_lines(path: Path) -> str:
    from llm_island.config import config_warnings

    lines = "".join(f"warning: {w}\n" for w in config_warnings(load_config(path)))
    assert lines.count("warning: ") == 2  # the clock and the pre_post instrument
    return lines


def test_validate_prints_warnings_on_stderr_and_exits_0(tmp_path):
    path = _warned_config(tmp_path)
    r = _invoke("validate", path)
    assert r.exit_code == 0, r.output
    assert r.stdout == f"{path}: OK, 1 condition(s): default\n"  # as without warnings
    assert r.stderr == _warning_lines(path)


def test_validate_prints_warnings_about_settings_that_never_take_effect(tmp_path):
    path = _warned_config(
        tmp_path, ticks_per_day=8, tick_minutes=120, measurement={"group": {"sociometric": "daily"},
                                                                  "sociometric_max_targets": 0},
        structure={"workplaces": [], "groups": [{"name": "Club", "size": 2, "meeting_days": [0, 9],
                                                 "meeting_tick": 0}]},
        shocks=[{"type": "mugging", "day": 1, "targets": {"fraction": 0.1}}])
    r = _invoke("validate", path)
    assert r.exit_code == 0, r.output
    assert r.stdout == f"{path}: OK, 1 condition(s): default\n"
    assert r.stderr == (
        "warning: structure.workplaces: an empty list means the built-in defaults, not none: the run has the "
        'workplaces "Harbour Logistics", "Island Clinic" and "Island Market Co-op"\n'
        "warning: structure.groups[Club].meeting_days: entries [9] are outside 0..6 (0 is Monday, 6 is Sunday) "
        "and never match a day, so the meeting never happens on them, though its members are told it meets on "
        "Wednesday\n"
        "warning: structure.groups[Club].meeting_tick: 0 is the first tick of the day, when the schedule sends "
        "agents home, so the meeting never happens, though its members are told it meets on Monday, Wednesday at "
        "07:00; a meeting needs a tick in 1..6\n"
        "warning: shocks[0].targets: fraction 0.1 of 3 agents rounds to 0, so the mugging shock on day 1 targets "
        "nobody: nobody is mugged\n"
        "warning: measurement.sociometric_max_targets: 0, so no agent has anyone to rate: sociometric "
        "(measurement.group.sociometric, daily) records nothing\n")


def test_validate_prints_no_warnings_for_a_clean_config():
    r = _invoke("validate", CONFIGS / "smoke_mock.yaml")
    assert r.exit_code == 0 and r.stderr == ""


def test_validate_a_config_that_is_not_utf8_is_exit_2(tmp_path):
    path = tmp_path / "latin1.yaml"
    path.write_bytes((CONFIGS / "smoke_mock.yaml").read_bytes() + "# Café\n".encode("latin-1"))
    r = _invoke("validate", path)
    assert r.exit_code == 2 and r.stdout == ""
    assert r.stderr.startswith(f"error: cannot read config {path}: not UTF-8 ('utf-8' codec can't decode byte 0xe9")


@pytest.mark.parametrize("line, reason", [
    ("date: 2024-13-45", "a value YAML cannot build: month must be in 1..12"),
    ("name: !!bool foo", "a value YAML cannot build: KeyError: 'foo'"),
    ("name: !!timestamp foo", "a value YAML cannot build: AttributeError: 'NoneType' object has no attribute 'groupdict'"),
    ("seeds: " + "[" * 500 + "]" * 500, "the nesting is too deep to read"),  # as 3000 deep (test_config), 15x faster
], ids=["bad-date", "bool-tag", "timestamp-tag", "deep-nesting"])
@pytest.mark.parametrize("command", ["validate", "run", "personas"])
def test_a_config_yaml_cannot_build_or_nests_too_deep_is_exit_2(tmp_path, line, reason, command):
    path = tmp_path / "bad.yaml"
    path.write_bytes((CONFIGS / "smoke_mock.yaml").read_bytes() + line.encode() + b"\n")
    r = _invoke(command, path, *(["--out", tmp_path / "runs"] if command != "validate" else []))
    assert r.exit_code == 2 and r.stdout == "" and isinstance(r.exception, SystemExit)
    assert r.stderr == f"error: cannot read config {path}: {reason}\n"
    assert not (tmp_path / "runs").exists()


def test_run_prints_warnings_once_before_any_run_starts(tmp_path, monkeypatch):
    from llm_island.sim import runner

    real = runner.run_single_checked

    def announced(*args, **kwargs):
        print("run starts", file=sys.stderr)
        return real(*args, **kwargs)

    monkeypatch.setattr(runner, "run_single_checked", announced)
    path, out = _warned_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    assert r.stderr == _warning_lines(path) + "run 1/2: default seed 1\nrun starts\nrun 2/2: default seed 2\nrun starts\n"
    assert r.stdout == "".join(f"{d}\n" for d in _run_dirs(out))


def test_dry_run_prints_warnings_once_and_its_json_unchanged(tmp_path):
    from llm_island.sim.runner import estimate_calls

    path, out = _warned_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out, "--dry-run")
    assert r.exit_code == 0, r.output
    cfg = load_config(path)
    expected = {"default": estimate_calls(cfg, out_dir=out), "experiment": estimate_calls(cfg, out_dir=out)}
    assert r.stdout == json.dumps(expected, indent=2, sort_keys=True) + "\n"
    warnings = _warning_lines(path)
    assert r.stderr.startswith(warnings) and r.stderr.count("warning: ") == 2
    assert r.stderr[len(warnings):].startswith("note: llm_calls.jsonl will take roughly ")
    assert not out.exists()


def test_run_warns_only_about_the_selected_conditions(tmp_path):
    path = _warned_config(tmp_path, ticks_per_day=3, factors={"days": [1, 2]})
    r = _run(path, "--out", tmp_path / "runs", "--dry-run", "--condition", "days=2")
    assert r.exit_code == 0, r.output
    assert [x for x in r.stderr.splitlines() if x.startswith("warning: ")] == [
        ("warning: measurement.individual.swls: pre_post, but there is no shock, so there is no pre "
         "measurement: it is measured once, at the end of the last day (day 2) (condition 'days=2')")]


def test_approx_size():
    from llm_island.sim.runner import approx_size

    assert [approx_size(n) for n in (0, 2_500, 81_000, 4_140_000, 313_310_541, 1_234_000_000)] == [
        "0 KB", "2.5 KB", "81 KB", "4.1 MB", "313 MB", "1.2 GB"]
    # Rounded first, then the unit picked: never "1000 KB" or "10.0 MB".
    assert [approx_size(n) for n in (949, 999_499, 999_600, 9_940_000, 9_960_000, 99_960_000, 999_600_000)] == [
        "0.9 KB", "999 KB", "1.0 MB", "9.9 MB", "10 MB", "100 MB", "1.0 GB"]


def test_dry_run_estimates_the_size_of_llm_calls_jsonl_from_the_calls(tmp_path, smoke_dict):
    from llm_island.sim.runner import CALL_LOG_BYTES_PER_CALL, approx_size

    smoke_dict["seeds"] = [1, 2]
    smoke_dict["factors"] = {"population.size": [4, 8]}
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(smoke_dict))
    r = _run(path, "--out", tmp_path / "runs", "--dry-run")
    assert r.exit_code == 0, r.output
    est = json.loads(r.stdout)
    calls = {k: e["total"] - e["personas"] for k, e in est.items()}  # persona calls have their own log
    assert calls["size=8"] > 1.5 * calls["size=4"] > 0
    per_run = {k: approx_size(calls[k] * CALL_LOG_BYTES_PER_CALL // est[k]["runs"]) for k in ("size=4", "size=8")}
    total = approx_size(calls["experiment"] * CALL_LOG_BYTES_PER_CALL)
    assert per_run["size=8"] != per_run["size=4"]
    assert CALL_LOG_BYTES_PER_CALL == 2100
    assert r.stderr == (f"note: llm_calls.jsonl will take roughly {per_run['size=4']} per run for size=4, "
                        f"{per_run['size=8']} per run for size=8; {total} in total for 4 run(s) (2.1 KB per "
                        "estimated call; mock runs of 4 to 240 agents wrote 0.56 to 1.8 times that, more in "
                        "larger towns, and real models' longer replies make it bigger)\n")  # fmt: skip


def _size_note(per_run: str, total: str, runs: int) -> str:
    return (f"note: llm_calls.jsonl will take roughly {per_run}; {total} in total for {runs} run(s) (2.1 KB per "
            "estimated call; mock runs of 4 to 240 agents wrote 0.56 to 1.8 times that, more in larger towns, and "
            "real models' longer replies make it bigger)\n")


def test_dry_run_notes_a_budget_below_the_estimate_per_condition(tmp_path, smoke_dict):
    from llm_island.sim.runner import (
        CALL_LOG_BYTES_PER_CALL,
        approx_size,
        estimate_calls,
    )

    smoke_dict["seeds"] = [1, 2]
    smoke_dict["factors"] = {"budget.max_llm_calls": [None, 50, 10**9, 60]}
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(smoke_dict))
    out = tmp_path / "runs"
    r = _run(path, "--out", out, "--dry-run")
    assert r.exit_code == 0, r.output
    cfg = load_config(path)
    expected = {c.name: estimate_calls(c.config.model_copy(update={"factors": {}}), out_dir=out)
                for c in expand_conditions(cfg)}
    expected["experiment"] = estimate_calls(cfg, out_dir=out)
    assert r.stdout == json.dumps(expected, indent=2, sort_keys=True) + "\n"  # uncapped, as before
    per_run = (expected["max_llm_calls=None"]["total"] - expected["max_llm_calls=None"]["personas"]) // 2
    assert per_run > 60
    size = {n: approx_size(n * CALL_LOG_BYTES_PER_CALL) for n in (per_run, 50, 60)}
    total = approx_size((2 * per_run + 50 + 60) * 2 * CALL_LOG_BYTES_PER_CALL)
    assert r.stderr == (
        f"note: budget.max_llm_calls 50 stops each run of max_llm_calls=50 after at most 50 simulation calls, "
        f"fewer than the {per_run} estimated per run; at most 100 in total for 2 run(s), plus any persona calls\n"
        f"note: budget.max_llm_calls 60 stops each run of max_llm_calls=60 after at most 60 simulation calls, "
        f"fewer than the {per_run} estimated per run; at most 120 in total for 2 run(s), plus any persona calls\n"
        + _size_note(f"{size[per_run]} per run for max_llm_calls=None, {size[50]} per run for max_llm_calls=50, "
                     f"{size[per_run]} per run for max_llm_calls=1000000000, {size[60]} per run for "
                     f"max_llm_calls=60", total, 8))
    r = _run(path, "--out", out, "--dry-run", "--condition", "max_llm_calls=50", "--seed", "1")
    assert r.exit_code == 0, r.output
    assert r.stderr == (
        f"note: budget.max_llm_calls 50 stops each run of max_llm_calls=50 after at most 50 simulation calls, "
        f"fewer than the {per_run} estimated per run; at most 50 in total for 1 run(s), plus any persona calls\n"
        + _size_note(f"{size[50]} per run for max_llm_calls=50", size[50], 1))
    assert not out.exists()


@pytest.mark.parametrize("budget", [None, 10**9, "estimate", "estimate - 1", 50])
def test_dry_run_budget_note_without_factors(tmp_path, smoke_dict, budget):
    """A note only for a budget below the estimate: none for no budget, one above or equal to it."""
    from llm_island.sim.runner import (
        CALL_LOG_BYTES_PER_CALL,
        approx_size,
        estimate_calls,
    )

    smoke_dict["seeds"] = [1, 2, 3]
    plain = estimate_calls(ExperimentConfig.model_validate(smoke_dict), out_dir=tmp_path / "runs")
    per_run = (plain["total"] - plain["personas"]) // 3
    cap = {"estimate": per_run, "estimate - 1": per_run - 1}.get(budget, budget)
    smoke_dict["budget"] = {"max_llm_calls": cap}
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(smoke_dict))
    r = _run(path, "--out", tmp_path / "runs", "--dry-run")
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["default"] == plain  # the JSON is the estimate, whatever the budget
    calls = per_run if cap is None else min(cap, per_run)
    size = _size_note(f"{approx_size(calls * CALL_LOG_BYTES_PER_CALL)} per run",
                      approx_size(3 * calls * CALL_LOG_BYTES_PER_CALL), 3)
    note = (f"note: budget.max_llm_calls {cap} stops each run after at most {cap} simulation calls, fewer than "
            f"the {per_run} estimated per run; at most {3 * calls} in total for 3 run(s), plus any persona calls\n")
    assert r.stderr == (note if calls < per_run else "") + size


def test_dry_run_skip_completed_notes_the_budget_of_the_runs_that_would_execute(tmp_path, smoke_dict):
    from llm_island.sim.runner import CALL_LOG_BYTES_PER_CALL, approx_size

    smoke_dict["budget"] = {"max_llm_calls": 600}  # above what a mock run makes, below the estimate
    smoke_dict["seeds"] = [1, 2, 3]
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(smoke_dict))
    out = tmp_path / "runs"
    done = _run(path, "--out", out, "--seed", "1")
    assert done.exit_code == 0 and "stopped at its LLM call budget" not in done.stderr, done.output
    r = _run(path, "--out", out, "--dry-run", "--skip-completed")
    assert r.exit_code == 0, r.output
    est = json.loads(r.stdout)["default"]
    assert est["runs"] == 2 and (est["total"] - est["personas"]) // 2 > 600
    run_dir = out / smoke_dict["name"] / "default" / "seed_1"
    assert r.stderr == (f"skipped (completed): {run_dir}\nskipped 1 completed run(s)\n"
                        f"note: budget.max_llm_calls 600 stops each run after at most 600 simulation calls, fewer "
                        f"than the {(est['total'] - est['personas']) // 2} estimated per run; at most 1200 in total "
                        "for 2 run(s), plus any persona calls\n"
                        + _size_note(f"{approx_size(600 * CALL_LOG_BYTES_PER_CALL)} per run",
                                     approx_size(1200 * CALL_LOG_BYTES_PER_CALL), 2))
    smoke_dict["seeds"] = [1]  # every run skipped: no budget note
    path.write_text(yaml.safe_dump(smoke_dict))
    r = _run(path, "--out", out, "--dry-run", "--skip-completed")
    assert r.exit_code == 0, r.output
    assert r.stderr == (f"skipped (completed): {run_dir}\nskipped 1 completed run(s)\n"
                        "note: llm_calls.jsonl will take roughly 0 KB in total for 0 run(s) (2.1 KB per estimated "
                        "call; mock runs of 4 to 240 agents wrote 0.56 to 1.8 times that, more in larger towns, and "
                        "real models' longer replies make it bigger)\n")


@pytest.mark.parametrize("n", [0, -3])
def test_dry_run_a_budget_that_allows_no_call_gives_its_warning_and_no_budget_note(tmp_path, smoke_dict, n):
    smoke_dict["budget"] = {"max_llm_calls": n}
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(smoke_dict))
    r = _run(path, "--out", tmp_path / "runs", "--dry-run")
    assert r.exit_code == 0, r.output
    assert r.stderr == (f"warning: budget.max_llm_calls: {n} allows no LLM call, so every run stops at its first "
                        "decision, with run_end reason budget_exhausted after 0 ticks (persona generation is not "
                        "budgeted); leave budget out for no limit\n" + _size_note("0 KB per run", "0 KB", 1))


# --- run reports as it goes -------------------------------------------------------------------


def test_run_prints_each_run_directory_as_it_ends_with_progress_on_stderr(tmp_path):
    """stdout is as before (each run directory, in order); stderr adds `run i/n` as each run
    starts. In the interleaved output, a run's directory comes before the next run starts."""
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    one, two = _run_dirs(out)
    assert r.stdout == f"{one}\n{two}\n"
    assert r.stderr == "run 1/2: default seed 1\nrun 2/2: default seed 2\n"
    assert r.output.splitlines() == ["run 1/2: default seed 1", str(one), "run 2/2: default seed 2", str(two)]


def test_run_progress_names_the_condition_and_counts_the_selected_runs(tmp_path, smoke_dict):
    smoke_dict.update(days=1, shocks=[], seeds=[1, 2], factors={"logic": ["minimal", "esa"]})
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(smoke_dict))
    r = _run(path, "--out", tmp_path / "runs", "--condition", "logic=esa", "--seed", 2)
    assert r.exit_code == 0, r.output
    assert [line for line in r.stderr.splitlines() if line.startswith("run ")] == ["run 1/1: logic=esa seed 2"]
    assert r.stdout == f"{tmp_path / 'runs' / 'smoke' / 'logic=esa' / 'seed_2'}\n"


@pytest.mark.parametrize("budget", [20, 0])
def test_run_notes_a_run_stopped_by_its_budget(tmp_path, budget):
    path, out = _two_seed_config(tmp_path, seeds=[1], budget={"max_llm_calls": budget}), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    end = json.loads((run_dir / "events.jsonl").read_text().splitlines()[-1])
    assert end["reason"] == "budget_exhausted"
    assert end["ticks_completed"] == (3 if budget else 0)
    total = load_config(path).days * load_config(path).ticks_per_day
    note = (f"note: {run_dir} stopped at its LLM call budget (max_llm_calls {budget}) after "
            f"{end['ticks_completed']} tick(s) of {total}\n")
    warning = "warning: budget.max_llm_calls: 0 allows no LLM call" if budget == 0 else None
    assert r.stdout == f"{run_dir}\n"
    assert r.stderr.endswith(f"run 1/1: default seed 1\n{note}")
    assert (warning in r.stderr) if warning else "warning:" not in r.stderr


def test_run_reports_a_failed_run_only_in_the_final_list(tmp_path, monkeypatch):
    """A failed run's directory is printed as it ends, as before; its error only in the list at
    the end (exit 1), not twice."""
    from llm_island.sim import runner

    real = runner.build_world

    def build_world(cfg, seed, *args, **kwargs):
        if seed == 1:
            raise RuntimeError("boom")
        return real(cfg, seed, *args, **kwargs)

    monkeypatch.setattr(runner, "build_world", build_world)
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    one, two = _run_dirs(out)
    assert r.exit_code == 1
    assert r.stdout == f"{one}\n{two}\n"
    assert r.stderr == ("run 1/2: default seed 1\nrun 2/2: default seed 2\n"
                        f"error: 1 run(s) failed:\n  {one}: RuntimeError: boom\n")  # fmt: skip


# --- audit robustness ---------------------------------------------------------------------------

_FAILING = {"backend": "chaos", "chaos": {"rate": 1.0, "modes": {"provider_error": 1.0}, "permanent_error_share": 1.0}}


def _with_profile(run_dir: Path, name: str, profile: dict) -> None:
    resolved = run_dir / "config.resolved.yaml"
    raw = yaml.safe_load(resolved.read_text())
    raw["models"][name] = profile
    resolved.write_text(yaml.safe_dump(raw))


def test_audit_provider_error_is_an_error_line_exit_1_and_leaves_no_stale_report(tmp_path):
    run_dir = _mock_run(tmp_path)
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 0 and (run_dir / "audit" / "report.md").exists()
    _with_profile(run_dir, "bad", _FAILING)
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2", "--model", "bad"])
    assert r.exit_code == 1, r.output
    assert r.stdout == ""
    assert r.stderr.startswith("error: ChaosPermanentError: ") and r.stderr.count("\n") == 1
    assert isinstance(r.exception, SystemExit)  # not a traceback
    audit = run_dir / "audit"
    assert not (audit / "report.md").exists() and not (audit / "report.json").exists()
    assert (audit / "llm_calls.jsonl").exists()  # the failed audit's own calls


def test_audit_does_not_catch_an_interrupt(tmp_path, monkeypatch):
    from llm_island.audit import auditor

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(auditor, "audit_run", interrupted)
    r = CliRunner().invoke(main, ["audit", str(_mock_run(tmp_path)), "--sample-agents", "2"])
    # click's own handling of Ctrl-C: "Aborted!" and exit 1, not the error path
    assert r.exit_code == 1 and isinstance(r.exception, SystemExit)
    assert r.stdout == "" and r.stderr == "\nAborted!\n"


BUILD = {  # a line yaml cannot build (or parse, nested too deep), and the reason audit gives
    "date": ("date: 2024-13-45", "a value YAML cannot build: month must be in 1..12"),
    "bool": ("name: !!bool foo", "a value YAML cannot build: KeyError: 'foo'"),
    "timestamp": ("name: !!timestamp foo",
                  "a value YAML cannot build: AttributeError: 'NoneType' object has no attribute 'groupdict'"),
    "nesting": ("seeds: " + "[" * 500 + "]" * 500, "the nesting is too deep to read"),
}


@pytest.mark.parametrize("damage", ["yaml", "latin-1", "date", "bool", "timestamp", "nesting", "directory"])
def test_audit_unreadable_saved_config_is_exit_2(tmp_path, damage):
    run_dir = _mock_run(tmp_path)
    resolved = run_dir / "config.resolved.yaml"
    if damage == "yaml":
        resolved.write_text("models: [unclosed\n")
    elif damage == "latin-1":  # an edited saved config, in a locale that is not UTF-8
        resolved.write_bytes(resolved.read_bytes() + "# Zoë\n".encode("latin-1"))
    elif damage in BUILD:  # a value YAML cannot build, or nesting too deep
        resolved.write_bytes(resolved.read_bytes() + BUILD[damage][0].encode() + b"\n")
    else:
        resolved.unlink()
        resolved.mkdir()
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 2, r.output
    assert r.stderr.startswith(f"error: cannot read {resolved}: ")
    if damage == "latin-1":
        assert r.stderr.startswith(f"error: cannot read {resolved}: not UTF-8 ('utf-8' codec can't decode byte 0xeb")
    if damage in BUILD:
        assert r.stderr == f"error: cannot read {resolved}: {BUILD[damage][1]}\n"
    assert isinstance(r.exception, SystemExit)
    assert not (run_dir / "audit").exists()


def test_audit_reads_its_saved_config_as_utf8_whatever_the_locale(tmp_path, monkeypatch):
    import io

    from llm_island.audit import auditor

    run_dir = _mock_run(tmp_path)
    resolved = run_dir / "config.resolved.yaml"
    resolved.write_bytes(resolved.read_bytes() + "# Zoë\n".encode())  # edited by hand
    monkeypatch.setattr(io, "text_encoding", lambda encoding, stacklevel=2: encoding or "ascii")

    def reached(*args, **kwargs):  # the saved config was read: stop there, before any scoring
        raise KeyboardInterrupt

    monkeypatch.setattr(auditor, "audit_run", reached)
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 1 and r.stderr == "\nAborted!\n", r.output


def test_audit_missing_run_dir_is_exit_2(tmp_path):
    r = CliRunner().invoke(main, ["audit", str(tmp_path / "nope")])
    assert r.exit_code == 2


def test_audit_refuses_a_run_that_completed_no_tick_before_any_call(tmp_path):
    path, out = _two_seed_config(tmp_path, seeds=[1], budget={"max_llm_calls": 0}), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    run_dir = _run_dirs(out)[0]
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 2, r.output
    assert r.stderr == f"error: {run_dir} completed no tick; nothing to audit\n"
    assert not (run_dir / "audit").exists()  # no client call, no log


@pytest.mark.parametrize("keep_ticks, audited", [(0, False), (1, True)])
def test_audit_allow_incomplete_needs_a_completed_tick_in_the_events(tmp_path, keep_ticks, audited):
    """A run without run_end (killed) has completed a tick when the events show the next one
    started: tick 0 alone may be cut short."""
    run_dir = _mock_run(tmp_path)
    events = run_dir / "events.jsonl"
    lines = events.read_text().splitlines()
    stop = next(i for i, line in enumerate(lines)
                if json.loads(line)["type"] == "tick" and json.loads(line)["tick"] == keep_ticks + 1)
    events.write_text("\n".join(lines[:stop]) + "\n")
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2", "--allow-incomplete"])
    if audited:
        assert r.exit_code == 0, r.output
        assert "composite:" in r.stdout
    else:
        assert r.exit_code == 2, r.output
        assert r.stderr == f"error: {run_dir} completed no tick; nothing to audit\n"
        assert not (run_dir / "audit").exists()


def test_audit_prints_n_a_for_a_missing_composite_and_band(tmp_path, monkeypatch):
    from llm_island.audit import auditor

    monkeypatch.setattr(auditor, "audit_run", lambda *a, **k: {"paper_composite": None, "band": None})
    run_dir = _mock_run(tmp_path)
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 0, r.output
    assert r.stdout == f"composite: n/a  band: n/a\nreport: {run_dir / 'audit' / 'report.md'}\n"


# --- personas -----------------------------------------------------------------------------------


def _personas_config(tmp_path, **edits) -> Path:
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    del cfg["models"]["local"]
    cfg.update(edits)
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def _cached_size(cache: Path) -> int:
    blob = json.loads(cache.read_text())
    assert blob["size"] == len(blob["personas"])
    return blob["size"]


def test_personas_generates_each_conditions_cache(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    path = _personas_config(tmp_path, factors={"population": [
        {"size": 2, "persona_cache": str(a), "mix": [{"fraction": 1.0, "model": "agents", "logic": "minimal"}]},
        {"size": 4, "persona_cache": str(b), "mix": [{"fraction": 1.0, "model": "agents", "logic": "minimal"}]},
    ]})
    r = _invoke("personas", path, "--out", tmp_path / "runs")
    assert r.exit_code == 0, r.output
    assert r.stdout == f"2 personas cached at {a}\n4 personas cached at {b}\n"
    assert r.stderr == ""
    assert (_cached_size(a), _cached_size(b)) == (2, 4)


def test_personas_generates_a_population_shared_by_conditions_once(tmp_path):
    path = _personas_config(tmp_path, factors={"logic": ["minimal", "rational"]})
    r = _invoke("personas", path, "--out", tmp_path / "runs")
    assert r.exit_code == 0, r.output
    assert r.stdout == f"3 personas cached at {tmp_path / 'runs' / 't' / 'personas.json'}\n"
    assert r.stderr == ""


def test_personas_notes_conditions_that_share_a_cache_file_with_different_populations(tmp_path):
    path = _personas_config(tmp_path, factors={"population.size": [2, 4]})
    cache = tmp_path / "runs" / "t" / "personas.json"
    r = _invoke("personas", path, "--out", tmp_path / "runs")
    assert r.exit_code == 0, r.output
    assert r.stdout == f"2 personas cached at {cache}\n4 personas cached at {cache}\n"
    assert r.stderr == (f"note: conditions 'size=2', 'size=4' share the persona cache {cache} with different "
                        "populations: only the last one generated, that of condition 'size=4', stays, and run "
                        "regenerates the others as their runs need them\n")
    assert _cached_size(cache) == 4


def test_personas_note_names_every_condition_holding_the_population_that_stays(tmp_path):
    path = _personas_config(tmp_path, factors={"logic": ["minimal", "esa"], "population.size": [2, 4]})
    names = [c.name for c in expand_conditions(load_config(path))]
    big = [n for n in names if n.endswith("size=4")]
    assert len(big) == 2
    r = _invoke("personas", path, "--out", tmp_path / "runs")
    assert r.exit_code == 0, r.output
    assert r.stdout.count("personas cached at") == 2  # one per population
    assert (f"only the last one generated, that of conditions {', '.join(map(repr, big))}, stays"
            in r.stderr), r.stderr


def test_personas_condition_selects_like_run(tmp_path):
    path = _personas_config(tmp_path, factors={"population.size": [2, 4]})
    r = _invoke("personas", path, "--out", tmp_path / "runs", "--condition", "size=2")
    assert r.exit_code == 0, r.output
    assert r.stdout == f"2 personas cached at {tmp_path / 'runs' / 't' / 'personas.json'}\n" and r.stderr == ""
    r = _invoke("personas", path, "--out", tmp_path / "runs2", "--condition", "size=3")
    assert r.exit_code == 2 and r.output.startswith("error: ") and not (tmp_path / "runs2").exists()


def test_personas_refuses_a_config_run_would_refuse_before_generating(tmp_path):
    path = _personas_config(tmp_path, structure={"groups": [{"name": "Club", "size": 2, "venue": "moon"}]})
    r = _invoke("personas", path, "--out", tmp_path / "runs")
    assert r.exit_code == 2, r.output
    assert r.stderr.startswith("error: structure.groups[0].venue: unknown location 'moon'")
    assert not (tmp_path / "runs").exists()


def test_personas_refuses_a_directory_as_persona_cache(tmp_path):
    path = _personas_config(tmp_path, population={"size": 3, "persona_cache": str(tmp_path),
                                                  "mix": [{"fraction": 1.0, "model": "agents", "logic": "minimal"}]})
    r = _invoke("personas", path, "--out", tmp_path / "runs")
    assert r.exit_code == 2, r.output
    assert r.stderr.startswith("error: population.persona_cache: ") and "is a directory" in r.stderr
    assert isinstance(r.exception, SystemExit) and not (tmp_path / "runs").exists()
    r = _invoke("validate", path)
    assert r.exit_code == 2 and "population.persona_cache: " in r.stderr


def test_personas_file_system_error_is_an_error_line_exit_2(tmp_path):
    afile = tmp_path / "afile"
    afile.write_text("")
    r = _invoke("personas", _personas_config(tmp_path), "--out", afile)
    assert r.exit_code == 2, r.output
    assert r.stderr.startswith("error: NotADirectoryError: ") and r.stderr.count("\n") == 1
    assert isinstance(r.exception, SystemExit)


# --- review round 1 -----------------------------------------------------------------------------


def test_run_interrupted_after_a_finished_run_lists_that_run_on_stdout(tmp_path, monkeypatch):
    """Each run's directory is printed as it ends, so an interrupt in the second run leaves the
    first one's directory on stdout (staging printed nothing)."""
    from llm_island.sim import runner

    real = runner.build_clients

    def build(cfg, seed, log):
        if seed == 2:
            raise KeyboardInterrupt
        return real(cfg, seed, log)

    monkeypatch.setattr(runner, "build_clients", build)
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    one, two = _run_dirs(out)
    assert r.exit_code == 130, r.output
    assert r.stdout == f"{one}\n"
    assert r.stderr == ("run 1/2: default seed 1\nrun 2/2: default seed 2\n"
                        f"interrupted (SIGINT) during run {two}; no further run was started\n")


def test_audit_file_system_error_on_its_directory_is_exit_2(tmp_path):
    run_dir = _mock_run(tmp_path)
    (run_dir / "audit").write_text("not a directory")
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 2, r.output
    assert r.stderr.startswith("error: FileExistsError: ") and r.stderr.count("\n") == 1
    assert isinstance(r.exception, SystemExit)
    assert (run_dir / "audit").read_text() == "not a directory"


def test_audit_value_error_while_scoring_is_exit_1(tmp_path, monkeypatch):
    from llm_island.audit import auditor

    def bad(*args, **kwargs):
        raise ValueError("odd reply")

    monkeypatch.setattr(auditor, "_score_set", bad)
    r = CliRunner().invoke(main, ["audit", str(_mock_run(tmp_path)), "--sample-agents", "2"])
    assert r.exit_code == 1, r.output
    assert r.stderr == "error: ValueError: odd reply\n"


def test_audit_unreadable_run_log_is_exit_2_before_touching_audit(tmp_path):
    run_dir = _mock_run(tmp_path)
    old = run_dir / "audit" / "llm_calls.jsonl"
    old.parent.mkdir()
    old.write_text('{"old": true}\n')
    events = run_dir / "events.jsonl"
    lines = events.read_text().splitlines()
    lines[1] = "{not json"
    events.write_text("\n".join(lines) + "\n")
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 2, r.output
    assert r.stderr.startswith(f"error: {events} line 2: not valid JSON")
    assert old.read_text() == '{"old": true}\n'  # refused before any client call or clearing


def test_personas_provider_error_is_an_error_line_exit_1(tmp_path):
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    cfg["models"] = {"agents": {"backend": "mock"}, "instruments": _FAILING}
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(cfg))
    r = _invoke("personas", path, "--out", tmp_path / "runs")
    assert r.exit_code == 1, r.output
    assert r.stdout == "" and r.stderr.startswith("error: ChaosPermanentError: ") and r.stderr.count("\n") == 1
    assert isinstance(r.exception, SystemExit)


def test_personas_does_not_catch_an_interrupt(tmp_path, monkeypatch):
    from llm_island.agents import persona

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(persona, "load_or_generate_personas", interrupted)
    r = _invoke("personas", _personas_config(tmp_path), "--out", tmp_path / "runs")
    assert r.exit_code == 1 and isinstance(r.exception, SystemExit)
    assert r.stdout == "" and r.stderr == "\nAborted!\n"


@pytest.mark.parametrize("command", ["run", "dry-run", "personas"])
def test_a_default_persona_cache_that_is_a_directory_is_refused(tmp_path, command):
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    cache = out / "t" / "personas.json"
    cache.mkdir(parents=True)
    args = ["personas", path, "--out", out] if command == "personas" else ["run", path, "--out", out]
    r = _invoke(*args, *(["--dry-run"] if command == "dry-run" else []))
    assert r.exit_code == 2, r.output
    assert r.stderr.endswith(f"error: population.persona_cache: the persona cache {cache} (the default, "
                             "as persona_cache is not set) is a directory; remove it, or set "
                             "population.persona_cache to a file\n")
    assert sorted(p.name for p in (out / "t").iterdir()) == ["personas.json"]  # no run started


def test_dry_run_with_a_persona_cache_that_cannot_be_statted_still_estimates(tmp_path, monkeypatch):
    path, out = _two_seed_config(tmp_path), tmp_path / "runs"
    cache = str(out / "t" / "personas.json")
    real = os.stat

    def stat(p, *args, **kwargs):
        if os.fspath(p) == cache:
            raise PermissionError(13, "Permission denied", cache)
        return real(p, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)
    r = _run(path, "--out", out, "--dry-run")
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["experiment"]["runs"] == 2


def test_audit_replaces_a_linked_calls_log_without_writing_through_the_link(tmp_path):
    """The old calls log is unlinked, not truncated: a hard link to it (a backup, say) keeps the
    old audit's calls."""
    run_dir = _mock_run(tmp_path)
    assert CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"]).exit_code == 0
    calls = run_dir / "audit" / "llm_calls.jsonl"
    backup = tmp_path / "backup.jsonl"
    os.link(calls, backup)
    before = backup.read_bytes()
    assert before
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 0, r.output
    assert backup.read_bytes() == before
    assert not os.path.samefile(calls, backup) and calls.read_bytes()


# --- unusable model replies: run, audit and personas say so -----------------------------------------


def _unusable(monkeypatch, purposes=None, agents=None):
    """Mock replies of `purposes` (all if None), for `agents` (all if None), are empty, as a reply
    with `content: null` (a reasoning model out of max_tokens) is."""
    _unusable_if(monkeypatch, lambda purpose, agent_id, prompt: (purposes is None or purpose in purposes)
                 and (agents is None or agent_id in agents))  # fmt: skip


def _unusable_if(monkeypatch, empty):
    """Mock replies are empty where `empty(purpose, agent_id, prompt)` is true."""
    from llm_island.llm.base import LLMResponse
    from llm_island.llm.mock import MockLLM

    real = MockLLM.complete

    def complete(self, prompt, *, purpose, agent_id=None, **kw):
        if empty(purpose, agent_id, prompt):
            return LLMResponse(text="", model="m", input_tokens=1, output_tokens=1, latency_s=0.0)
        return real(self, prompt, purpose=purpose, agent_id=agent_id, **kw)

    monkeypatch.setattr(MockLLM, "complete", complete)


def _first_calls(run_dir: Path, purpose: str) -> int:
    """The replies asked for with `purpose`, counted independently of the tally: the calls in
    llm_calls.jsonl that are not re-prompts after an unusable reply."""
    calls = [json.loads(x) for x in (run_dir / "llm_calls.jsonl").read_text().splitlines()]
    return sum(c["purpose"] == purpose and "Your previous reply was not valid JSON" not in c["prompt"] for c in calls)


def _measured_config(tmp_path, **edits) -> Path:
    """3 agents ('agents'), 1 day of 8 ticks, instruments 'instruments', with questionnaires
    (unless `measurement` is given)."""
    measurement = {"individual": {"swls": "daily"},
                   "attitude_probes": [{"id": "trust", "question": "Trust?", "scale": [1, 7], "schedule": "daily"}]}
    return _two_seed_config(tmp_path, **{"seeds": [1], "measurement": measurement, **edits})


def _persona_warning(cache: Path, worldviews: int = 3, memories: int = 3) -> str:
    return (f"warning: personas for {cache}: {worldviews} of 3 got the fallback worldview, {memories} of 3 have "
            "fewer than 3 formative memories (model profile 'instruments'); not cached, so the next run "
            "generates them again\n")  # fmt: skip


_HINT = "; check the model profile and its max_tokens"


@pytest.mark.parametrize("concurrency", [1, 2])
def test_run_warns_when_no_model_reply_parses_and_exits_0(tmp_path, monkeypatch, concurrency):
    """Every reply unusable: the personas are not cached, and the run's tally is a warning (every
    decision fell back); the run completes and exits 0. Under runtime.concurrency 2 too."""
    _unusable(monkeypatch)
    path, out = _measured_config(tmp_path, runtime={"concurrency": concurrency}), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir, cache = _run_dirs(out)[0], out / "t" / "personas.json"
    assert r.stdout == f"{run_dir}\n"
    # 3 agents x 8 ticks decide; swls and the probe are asked once each, of every agent; each
    # conversation ends at its first utterance, so no tone rating is asked for
    tally = (f"warning: {run_dir}: 52 model replies could not be parsed and fell back to defaults (intent 24 of 24 "
             "by 'agents', questionnaire 6 of 6 by 'agents', narration 20 of 20 by 'instruments', utterance 2 "
             f"of 2 by 'agents'){_HINT}\n")  # fmt: skip
    assert r.stderr == "run 1/1: default seed 1\n" + _persona_warning(cache) + tally
    assert not cache.exists()
    assert json.loads((run_dir / "events.jsonl").read_text().splitlines()[-1])["reason"] == "completed"


def test_run_of_usable_replies_adds_nothing_to_stderr(tmp_path):
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    assert r.stderr == "run 1/1: default seed 1\n"
    assert (out / "t" / "personas.json").exists()


_UNPARSED = "could not be parsed and fell back to defaults"
_NOTHING_USABLE = "gave nothing usable and fell back to defaults"


@pytest.mark.parametrize("purposes, agents, level, failed, parts", [
    (["narration"], None, "note", 21, "narration 21 of 21 by 'instruments'"),
    (["tone"], None, "note", 2, "tone 2 of 2 by 'instruments'"),  # a failed tone reply gave nothing usable
    (["questionnaire"], None, "warning", 6, "questionnaire 6 of 6 by 'agents'"),
    (["intent"], ["a00"], "note", 8, "intent 8 of 24 by 'agents'"),
    (["intent"], ["a00", "a01"], "warning", 16, "intent 16 of 24 by 'agents'"),
], ids=["narration", "tone", "questionnaire", "intent_third", "intent_two_thirds"])
def test_run_tally_is_a_note_below_half_the_decisions_and_some_questionnaires(tmp_path, monkeypatch, purposes,
                                                                              agents, level, failed, parts):
    """A warning, with a hint, when at least half of the decisions, or every questionnaire reply,
    failed; else a note. The personas were generated cleanly, so they are cached and not mentioned."""
    _unusable(monkeypatch, purposes, agents)
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    what = _NOTHING_USABLE if purposes == ["tone"] else _UNPARSED
    tally = f"{level}: {run_dir}: {failed} model replies {what} ({parts})"
    assert r.stderr == f"run 1/1: default seed 1\n{tally}{_HINT if level == 'warning' else ''}\n"
    assert (out / "t" / "personas.json").exists()


def test_run_tally_follows_the_budget_note(tmp_path, monkeypatch):
    _unusable(monkeypatch)
    path, out = _measured_config(tmp_path, budget={"max_llm_calls": 20}), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    lines = r.stderr.splitlines()
    assert lines[2].startswith(f"note: {run_dir} stopped at its LLM call budget (max_llm_calls 20) after ")
    # tick 0's three decisions and tick 1's first; the call the budget cut has no logged outcome, so
    # it is in neither count
    assert lines[3] == (f"warning: {run_dir}: 6 model replies could not be parsed and fell back to defaults (intent 4 "
                        "of 4 by 'agents', narration 1 of 1 by 'instruments', utterance 1 of 1 by 'agents')" + _HINT)
    assert len(lines) == 4


def test_run_tally_of_a_failed_run_does_not_hide_its_error(tmp_path, monkeypatch):
    from llm_island.sim.game_master import GameMaster

    def boom(self, tick, day):
        raise RuntimeError("boom")

    _unusable(monkeypatch)
    monkeypatch.setattr(GameMaster, "_end_of_day", boom)
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 1, r.output
    run_dir = _run_dirs(out)[0]
    lines = r.stderr.splitlines()
    assert lines[2].startswith(f"warning: {run_dir}: ") and "(intent 24 of 24 by 'agents'" in lines[2]
    assert lines[3:] == ["error: 1 run(s) failed:", f"  {run_dir}: RuntimeError: boom"]


def test_run_tally_reads_a_cut_short_or_missing_events_log_without_crashing(tmp_path, monkeypatch):
    from llm_island.cli import _reply_tally

    _unusable(monkeypatch, ["narration"])
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    run_dir = _run_dirs(out)[0]
    events = run_dir / "events.jsonl"
    lines = events.read_text().splitlines()
    last = max(i for i, line in enumerate(lines) if '"narration"' in line)
    events.write_text("\n".join(lines[:last + 1])[:-10])  # the last narration event cut short
    # 21 failures, 20 narrations left in the log: the count asked for is left out, not guessed
    tally = _reply_tally(run_dir, "instruments")
    assert tally == (f"note: {run_dir}: 21 model replies could not be parsed and fell back to defaults "
                     "(narration 21 by 'instruments')")
    events.write_bytes(b'{"type": "parse_failure", "purpose": "intent"}\n\xff\xfe not json\n[1]\n')
    tally = _reply_tally(run_dir, "instruments")
    assert tally == f"note: {run_dir}: 1 model replies could not be parsed and fell back to defaults (intent 1)"
    events.unlink()
    assert _reply_tally(run_dir, "instruments") is None
    (run_dir / "assignment.json").unlink()
    events.write_text('{"type": "parse_failure", "purpose": "intent", "agent_id": "a00"}\n')
    assert _reply_tally(run_dir, "instruments").endswith("(intent 1)")  # no decisions, no assignment: no guess
    events.write_text('{"type": "parse_failure", "purpose": "narration"}\n')
    assert _reply_tally(run_dir, None).endswith("(narration 1)")  # instrument profile unknown: not named


def test_audit_with_no_dimension_scored_warns_and_exits_1_after_writing_its_reports(tmp_path, monkeypatch):
    run_dir = _mock_run(tmp_path)
    _unusable(monkeypatch)
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 1, r.output
    assert r.stdout == f"composite: n/a  band: n/a\nreport: {run_dir / 'audit' / 'report.md'}\n"
    assert r.stderr == ("warning: no dimension could be scored (all 19 INCOMPLETE: parse_failure); "
                        "check model profile 'instruments'\n")  # fmt: skip
    assert (run_dir / "audit" / "report.md").exists()
    assert json.loads((run_dir / "audit" / "report.json").read_text())["n_incomplete"] == 19


def test_audit_with_some_dimensions_incomplete_notes_them_and_exits_0(tmp_path, monkeypatch):
    from llm_island.llm.base import LLMResponse
    from llm_island.llm.mock import MockLLM

    run_dir = _mock_run(tmp_path)
    real, sets = MockLLM.complete, []

    def complete(self, prompt, *, purpose, **kw):  # the paper set is scored, the group set never parses
        if purpose == "audit" and ("cohesion:" in prompt or sets.count("group") > 0):
            sets.append("group")
            return LLMResponse(text="", model="m", input_tokens=1, output_tokens=1, latency_s=0.0)
        return real(self, prompt, purpose=purpose, **kw)

    monkeypatch.setattr(MockLLM, "complete", complete)
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 0, r.output
    assert r.stdout.startswith("composite: ") and "n/a" not in r.stdout
    assert r.stderr == "note: 7 of 19 dimensions INCOMPLETE (parse_failure)\n"


def test_audit_note_counts_each_reason(tmp_path, monkeypatch):
    from llm_island.audit import auditor

    dims = {f"d{i}": {"status": "OK", "score": 50.0} for i in range(16)}
    dims |= {"x": {"status": "INCOMPLETE", "reason": "no_citations"},
             "y": {"status": "INCOMPLETE", "reason": "parse_failure"},
             "z": {"status": "INCOMPLETE", "reason": "parse_failure"}}  # fmt: skip
    report = {"paper_composite": 50.0, "band": "Performed", "dimensions": dims}
    monkeypatch.setattr(auditor, "audit_run", lambda *a, **k: report)
    r = CliRunner().invoke(main, ["audit", str(_mock_run(tmp_path)), "--sample-agents", "2"])
    assert r.exit_code == 0, r.output
    assert r.stderr == "note: 3 of 19 dimensions INCOMPLETE (parse_failure 2, no_citations 1)\n"


def test_personas_of_unusable_replies_warns_caches_nothing_and_exits_1_each_time(tmp_path, monkeypatch):
    from llm_island.llm.mock import MockLLM

    _unusable(monkeypatch)
    calls = []
    unusable = MockLLM.complete
    monkeypatch.setattr(MockLLM, "complete", lambda self, *a, **k: calls.append(1) or unusable(self, *a, **k))
    path, out = _personas_config(tmp_path), tmp_path / "runs"
    cache = out / "t" / "personas.json"
    for _ in range(2):  # not cached, so the second call generates again
        before = len(calls)
        r = _invoke("personas", path, "--out", out)
        assert r.exit_code == 1, r.output
        assert r.stdout == "" and r.stderr == _persona_warning(cache)
        assert not cache.exists() and len(calls) > before


def test_personas_exits_1_after_every_population_when_one_is_degraded(tmp_path, monkeypatch):
    from llm_island.agents import persona
    from llm_island.llm.base import LLMResponse

    class Unusable:
        name = "unusable"

        def complete(self, prompt, **kw):
            return LLMResponse(text="", model="u", input_tokens=1, output_tokens=1, latency_s=0.0)

    real = persona.generate_personas

    def generate(pop, client, rng, fallbacks=None):  # the 2-agent population's replies never parse
        return real(pop, Unusable() if pop.size == 2 else client, rng, fallbacks)

    monkeypatch.setattr(persona, "generate_personas", generate)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    path = _personas_config(tmp_path, factors={"population": [
        {"size": 2, "persona_cache": str(a), "mix": [{"fraction": 1.0, "model": "agents", "logic": "minimal"}]},
        {"size": 3, "persona_cache": str(b), "mix": [{"fraction": 1.0, "model": "agents", "logic": "minimal"}]},
    ]})  # fmt: skip
    r = _invoke("personas", path, "--out", tmp_path / "runs")
    assert r.exit_code == 1, r.output
    assert r.stdout == f"3 personas cached at {b}\n"
    assert r.stderr == (f"warning: personas for {a}: 2 of 2 got the fallback worldview, 2 of 2 have fewer than 3 "
                        "formative memories (model profile 'instruments'); not cached, so the next run generates "
                        "them again\n")  # fmt: skip
    assert not a.exists() and _cached_size(b) == 3


# --- round 1: partial replies, stale and interrupted runs, pinned counts ----------------------------


def _off_scale(monkeypatch, item="swls_1"):
    """Every questionnaire reply parses, but `item` is answered off the scale (8 on 1-7)."""
    from llm_island.measures import instruments

    real = instruments._ask

    def ask(client, agent, prompt, max_tokens=None):
        out = real(client, agent, prompt, max_tokens)
        if out is not None and item in out:
            out[item] = 8
        return out

    monkeypatch.setattr(instruments, "_ask", ask)


def test_run_counts_a_reply_that_parsed_in_part_apart_and_never_warns_for_it(tmp_path, monkeypatch):
    """A questionnaire reply with one answer off the scale parsed: it is not "could not be parsed"
    and does not count toward the every-questionnaire-failed warning."""
    _off_scale(monkeypatch)
    path, out = _measured_config(tmp_path, measurement={"individual": {"swls": "daily"}}), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    assert r.stderr == (f"run 1/1: default seed 1\nnote: {run_dir}: 3 model replies parsed only in part, the rest "
                        "falling back to defaults (questionnaire 3 of 3 by 'agents')\n")  # fmt: skip


def test_run_lists_replies_that_parsed_in_part_after_those_that_did_not_parse(tmp_path, monkeypatch):
    _off_scale(monkeypatch)
    _unusable(monkeypatch, ["narration"])
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    assert r.stderr == (f"run 1/1: default seed 1\nnote: {run_dir}: 21 model replies could not be parsed and fell back "
                        "to defaults (narration 21 of 21 by 'instruments'); 3 more parsed only in part, the rest "
                        "falling back to defaults (questionnaire 3 of 6 by 'agents')\n")  # fmt: skip


def test_run_counts_a_group_or_dyadic_questionnaire_once_per_reply_not_per_record(tmp_path, monkeypatch):
    _unusable(monkeypatch, ["questionnaire"])
    measurement = {"group": {"cohesion": "daily", "sociometric": "daily"}}
    path, out = _measured_config(tmp_path, measurement=measurement), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    replies = _first_calls(run_dir, "questionnaire")
    records = (run_dir / "measures.jsonl").read_text().count("\n")
    assert replies == 6 and records > replies  # one reply covers each group, or each rated person
    assert r.stderr.splitlines()[1] == (f"warning: {run_dir}: 6 model replies could not be parsed and fell back to "
                                        f"defaults (questionnaire 6 of {replies} by 'agents'){_HINT}")  # fmt: skip


def test_run_counts_a_tone_reply_only_for_a_conversation_with_an_utterance(tmp_path, monkeypatch):
    """The first utterance of the run never parses, so its conversation has no utterance and asks for
    no tone rating; every tone reply is unusable."""
    utterances = []

    def empty(purpose, agent_id, prompt):
        if purpose == "utterance":
            utterances.append(1)
            return len(utterances) <= 3  # the first utterance and its 2 retries
        return purpose == "tone"

    _unusable_if(monkeypatch, empty)
    path, out = _measured_config(tmp_path, measurement={}), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    convs = [e for e in _events(run_dir) if e["type"] == "conversation"]
    assert [len(c["utterances"]) for c in convs].count(0) == 1 and len(convs) > 1
    tone = _first_calls(run_dir, "tone")
    assert tone == len(convs) - 1
    utterances = _first_calls(run_dir, "utterance")
    assert r.stderr.splitlines()[1] == (f"note: {run_dir}: 1 model replies {_UNPARSED} (utterance 1 of {utterances} "
                                        f"by 'agents'); {tone} more {_NOTHING_USABLE} (tone {tone} of {tone} by "
                                        "'instruments')")  # fmt: skip


def test_run_warns_when_exactly_half_of_the_decisions_fail(tmp_path, monkeypatch):
    _unusable(monkeypatch, ["intent"], ["a00", "a01"])
    path = _measured_config(tmp_path, population={"size": 4, "mix": [{"fraction": 1.0, "model": "agents",
                                                                      "logic": "minimal"}]})  # fmt: skip
    out = tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    assert r.stderr.splitlines()[1] == (f"warning: {run_dir}: 16 model replies could not be parsed and fell back to "
                                        f"defaults (intent 16 of 32 by 'agents'){_HINT}")  # fmt: skip


def test_run_does_not_tally_an_earlier_runs_events_when_its_logger_cannot_start(tmp_path, monkeypatch):
    from llm_island.sim import runner

    path, out = _measured_config(tmp_path), tmp_path / "runs"
    with monkeypatch.context() as m:
        _unusable(m, ["intent"])
        assert "warning: " in _run(path, "--out", out).stderr  # the first run's decisions all failed

    def no_logger(run_dir):
        raise PermissionError(13, "Permission denied", str(run_dir / "events.jsonl"))

    monkeypatch.setattr(runner, "RunLogger", no_logger)
    r = _run(path, "--out", out)
    run_dir = _run_dirs(out)[0]
    assert r.exit_code == 1, r.output
    denied = f"PermissionError: [Errno 13] Permission denied: '{run_dir / 'events.jsonl'}'"
    assert r.stderr == f"run 1/1: default seed 1\nerror: 1 run(s) failed:\n  {run_dir}: {denied}\n"


def _interrupt_at_end_of_day(monkeypatch):
    from llm_island.sim.game_master import GameMaster

    def interrupted(self, tick, day):
        raise KeyboardInterrupt

    monkeypatch.setattr(GameMaster, "_end_of_day", interrupted)


def test_run_interrupted_gets_its_tally_after_the_interrupt_message(tmp_path, monkeypatch):
    _unusable(monkeypatch, ["intent"])
    _interrupt_at_end_of_day(monkeypatch)
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    run_dir = _run_dirs(out)[0]
    assert r.exit_code == 130, r.output
    assert r.stdout == ""
    assert r.stderr == ("run 1/1: default seed 1\n"
                        f"interrupted (SIGINT) during run {run_dir}; no further run was started\n"
                        f"warning: {run_dir}: 24 model replies could not be parsed and fell back to defaults "
                        f"(intent 24 of 24 by 'agents'){_HINT}\n")  # fmt: skip


def test_run_interrupted_again_while_tallying_still_exits_130(tmp_path, monkeypatch):
    from llm_island import cli

    def interrupted_again(*args):
        raise KeyboardInterrupt

    _interrupt_at_end_of_day(monkeypatch)
    monkeypatch.setattr(cli, "_reply_tally", interrupted_again)
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 130, r.output
    assert r.stderr.endswith(f"interrupted (SIGINT) during run {_run_dirs(out)[0]}; no further run was started\n")


@pytest.mark.parametrize("degraded, says", [
    ({3}, ("only the last one cached, that of condition 'population={a}', stays, and run regenerates the others "
           "as their runs need them")),
    ({2, 3}, "none of them was cached, and run generates them as their runs need them"),
], ids=["last_degraded", "both_degraded"])
def test_personas_shared_cache_note_names_only_a_population_that_was_cached(tmp_path, monkeypatch, degraded, says):
    from llm_island.agents import persona
    from llm_island.llm.base import LLMResponse

    class Unusable:
        name = "unusable"

        def complete(self, prompt, **kw):
            return LLMResponse(text="", model="u", input_tokens=1, output_tokens=1, latency_s=0.0)

    real = persona.generate_personas

    def generate(pop, client, rng, fallbacks=None):
        return real(pop, Unusable() if pop.size in degraded else client, rng, fallbacks)

    monkeypatch.setattr(persona, "generate_personas", generate)
    mix = [{"fraction": 1.0, "model": "agents", "logic": "minimal"}]
    path = _personas_config(tmp_path, factors={"population": [{"size": 2, "mix": mix}, {"size": 3, "mix": mix}]})
    out = tmp_path / "runs"
    r = _invoke("personas", path, "--out", out)
    assert r.exit_code == 1, r.output
    names = [c.name for c in expand_conditions(load_config(path))]
    cache = out / "t" / "personas.json"
    note = r.stderr.splitlines()[-1]
    assert note == (f"note: conditions {names[0]!r}, {names[1]!r} share the persona cache {cache} with different "
                    "populations: " + says.format(a=names[0].split("=", 1)[1]))  # fmt: skip
    assert (_cached_size(cache) == 2) if 2 not in degraded else not cache.exists()


# --- round 2: replies with nothing usable, a bounded tally on interrupt ---------------------------------


def _questionnaire_replies(monkeypatch, reply):
    """Each questionnaire reply that parses becomes `reply(agent_id, parsed)`."""
    from llm_island.measures import instruments

    real = instruments._ask

    def ask(client, agent, prompt, max_tokens=None):
        out = real(client, agent, prompt, max_tokens)
        return None if out is None else reply(agent.id, out)

    monkeypatch.setattr(instruments, "_ask", ask)


def test_run_warns_when_every_questionnaire_reply_parsed_but_gave_nothing_usable(tmp_path, monkeypatch):
    """`{}` parses, but answers nothing: not "parsed only in part", and every questionnaire
    reply failing that way is the every-questionnaire warning."""
    _questionnaire_replies(monkeypatch, lambda agent, out: {})
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    assert r.stderr == (f"run 1/1: default seed 1\nwarning: {run_dir}: 6 model replies {_NOTHING_USABLE} "
                        f"(questionnaire 6 of 6 by 'agents'){_HINT}\n")  # fmt: skip


def test_run_tells_a_reply_with_nothing_usable_from_one_parsed_in_part(tmp_path, monkeypatch):
    """a00 answers nothing; a01 and a02 answer swls_1 off the scale (their probe answers are fine)."""
    def reply(agent, out):
        if agent == "a00":
            return {}
        return {**out, "swls_1": 8} if "swls_1" in out else out

    _questionnaire_replies(monkeypatch, reply)
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    assert r.stderr == (f"run 1/1: default seed 1\nnote: {run_dir}: 2 model replies {_NOTHING_USABLE} (questionnaire "
                        "2 of 6 by 'agents'); 2 more parsed only in part, the rest falling back to defaults "
                        "(questionnaire 2 of 6 by 'agents')\n")  # fmt: skip


def test_run_says_a_tone_reply_that_rated_no_turn_gave_nothing_usable(tmp_path, monkeypatch):
    from llm_island.llm.base import LLMResponse
    from llm_island.llm.mock import MockLLM

    real = MockLLM.complete

    def complete(self, prompt, *, purpose, **kw):
        if purpose == "tone":  # parses, with a rating of a turn nobody spoke
            text = json.dumps({"ratings": [{"turn": 99, "label": "warm", "valence": 1}]})
            return LLMResponse(text=text, model="m", input_tokens=1, output_tokens=1, latency_s=0.0)
        return real(self, prompt, purpose=purpose, **kw)

    monkeypatch.setattr(MockLLM, "complete", complete)
    path, out = _measured_config(tmp_path, measurement={}), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    tone = _first_calls(run_dir, "tone")
    assert tone > 0
    assert r.stderr == (f"run 1/1: default seed 1\nnote: {run_dir}: {tone} model replies {_NOTHING_USABLE} "
                        f"(tone {tone} of {tone} by 'instruments')\n")  # fmt: skip


def test_run_interrupted_with_logs_too_large_to_read_quickly_notes_it_instead(tmp_path, monkeypatch):
    from llm_island import cli

    def no_tally(*args):
        raise AssertionError("the logs are over the bound: not read")

    _unusable(monkeypatch, ["intent"])
    _interrupt_at_end_of_day(monkeypatch)
    monkeypatch.setattr(cli, "_reply_tally", no_tally)
    monkeypatch.setattr(cli, "_TALLY_ON_INTERRUPT_MAX_BYTES", 1000)
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    run_dir = _run_dirs(out)[0]
    assert r.exit_code == 130, r.output
    assert r.stderr == ("run 1/1: default seed 1\n"
                        f"interrupted (SIGINT) during run {run_dir}; no further run was started\n"
                        f"note: {run_dir}: its logs are too large to count its unusable model replies while it "
                        "stops; `llm-island analyze` counts them (parse_failures)\n")  # fmt: skip


# --- round 3: an incomplete measures.jsonl, a second Ctrl-C anywhere in the report ----------------------


@pytest.mark.parametrize("reply", ["partial", "nothing"])
@pytest.mark.parametrize("damage", ["missing", "cut_short"])
def test_tally_without_all_of_measures_jsonl_claims_neither_nothing_usable_nor_part(tmp_path, monkeypatch, reply,
                                                                                     damage):
    """Without all of measures.jsonl a parsed questionnaire reply cannot be told empty or partial:
    neutral wording, no `of <n>` and no every-questionnaire warning."""
    from llm_island.cli import _reply_tally

    _questionnaire_replies(monkeypatch, (lambda agent, out: {**out, "swls_1": 8} if "swls_1" in out else out)
                           if reply == "partial" else (lambda agent, out: {}))  # fmt: skip
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    run_dir = _run_dirs(out)[0]
    measures = run_dir / "measures.jsonl"
    if damage == "missing":
        measures.unlink()
    else:
        measures.write_text(measures.read_text()[:-10])  # the last record cut short
    n = 3 if reply == "partial" else 6
    assert _reply_tally(run_dir, "instruments") == (f"note: {run_dir}: {n} model replies fell back to defaults in "
                                                    f"whole or in part (questionnaire {n} by 'agents')")  # fmt: skip


def test_tally_without_all_of_measures_jsonl_keeps_unparsed_questionnaires_apart(tmp_path, monkeypatch):
    from llm_island.cli import _reply_tally

    _unusable(monkeypatch, ["questionnaire"])
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    run_dir = _run_dirs(out)[0]
    (run_dir / "measures.jsonl").unlink()
    assert _reply_tally(run_dir, "instruments") == (f"note: {run_dir}: 6 model replies {_UNPARSED} "
                                                    "(questionnaire 6 by 'agents')")  # fmt: skip


class _InterruptOnCompare:
    """A bound whose comparison is interrupted: a second Ctrl-C during the size check."""

    def __lt__(self, other):
        raise KeyboardInterrupt

    __gt__ = __le__ = __ge__ = __lt__


@pytest.mark.parametrize("where", ["message", "size_check", "note"])
def test_run_interrupted_again_anywhere_in_its_report_still_exits_130(tmp_path, monkeypatch, where):
    from llm_island import cli

    _interrupt_at_end_of_day(monkeypatch)
    if where == "size_check":
        monkeypatch.setattr(cli, "_TALLY_ON_INTERRUPT_MAX_BYTES", _InterruptOnCompare())
    else:
        monkeypatch.setattr(cli, "_TALLY_ON_INTERRUPT_MAX_BYTES", 1000)  # the note, not the tally
        real = cli.click.echo
        starts = "interrupted (SIGINT)" if where == "message" else "note: "

        def echo(message=None, *args, **kwargs):
            if isinstance(message, str) and message.startswith(starts):
                raise KeyboardInterrupt
            return real(message, *args, **kwargs)

        monkeypatch.setattr(cli.click, "echo", echo)
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 130, r.output
    assert "Aborted!" not in r.output and "Traceback" not in r.output


# --- model profile checks and provider errors --------------------------------------------------

SECRET = "sk-abc123secretkey"
KEY_NOT_SHOWN = ("models.{name}.api_key_env must name an environment variable (letters, digits and _, not "
                 "starting with a digit), not hold the key itself; the value given is not shown")


def test_a_key_pasted_into_api_key_env_is_refused_and_never_shown(tmp_path):
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    cfg["models"]["local"]["api_key_env"] = SECRET
    path = tmp_path / "pasted.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "runs"
    for args in (["validate", path], ["run", path, "--out", out], ["run", path, "--out", out, "--dry-run"],
                 ["personas", path, "--out", out]):
        r = _invoke(*args)
        assert r.exit_code == 2, r.output
        assert r.stdout == "" and r.stderr == f"error: {KEY_NOT_SHOWN.format(name='local')}\n"
        assert SECRET not in r.stdout + r.stderr
    assert not out.exists()  # so no config.resolved.yaml can hold it
    run_dir = _mock_run(tmp_path)  # a saved config written before the check: audit refuses it too
    _with_profile(run_dir, "pasted", {"backend": "anthropic", "model": "m", "api_key_env": SECRET})
    r = _invoke("audit", run_dir, "--sample-agents", "2", "--model", "pasted")
    assert r.exit_code == 2 and r.stderr.endswith(f"error: {KEY_NOT_SHOWN.format(name='pasted')}\n"), r.output
    assert SECRET not in r.stdout + r.stderr


def _factor_config(tmp_path, factor) -> Path:
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    cfg["factors"] = factor
    path = tmp_path / "factor.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.parametrize("factor", [
    {"models.local.api_key_env": [SECRET, SECRET]},  # "condition name ... is given twice"
    {"models.local.api_key_env": [SECRET, SECRET.upper()]},  # "... differ only in letter case"
    {"models.local": [{"backend": "mock", "api_key_env": SECRET}] * 2},  # a repeated profile
])
def test_a_key_in_a_factor_is_never_shown(tmp_path, factor):
    path = _factor_config(tmp_path, factor)
    out = tmp_path / "runs"
    for args in (["validate", path], ["run", path, "--out", out], ["run", path, "--out", out, "--dry-run"],
                 ["personas", path, "--out", out]):
        r = _invoke(*args)
        assert r.exit_code == 2, r.output
        assert r.stderr == f"error: {KEY_NOT_SHOWN.format(name='local')}\n"
        assert SECRET not in r.stdout + r.stderr and SECRET.upper() not in r.stdout + r.stderr
    assert not out.exists()


PASTED = "sk-ant-FAKEFAKEFAKEFAKEFAKE0000"
PASTED_ADVICE = "Put the key in an environment variable and name that variable in the profile's api_key_env"


def _pasted_config(tmp_path, where: str) -> tuple[Path, str]:
    """A config with PASTED at `where`, and the error `validate`, `run` and `personas` give."""
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    said = "looks like an API key (starts with 'sk-ant-'); its value is not shown"
    if where == "base_url":
        cfg["models"]["local"]["base_url"], path = PASTED, "models.local.base_url"
    elif where == "model":
        cfg["models"]["local"]["model"], path = PASTED, "models.local.model"
    elif where == "factor":
        cfg["factors"], path = {"models.agents.model": [PASTED, "b"]}, "factors.models.agents.model[0]"
    elif where == "rumour":
        cfg["rumours"], path = [{"id": "r1", "claim": PASTED}], "rumours[0].claim"
    else:  # a mapping key: a profile named with the key
        cfg["models"][PASTED] = {"backend": "mock"}
        path, said = "models", "has a key that looks like an API key (starts with 'sk-ant-'); it is not shown"
    file = tmp_path / f"{where}.yaml"
    file.write_text(yaml.safe_dump(cfg))
    return file, f"error: {path} {said}. {PASTED_ADVICE}\n"


@pytest.mark.parametrize("where", ["base_url", "model", "factor", "rumour", "mapping_key"])
def test_a_key_pasted_anywhere_is_refused_by_every_command_and_never_shown(tmp_path, where):
    path, error = _pasted_config(tmp_path, where)
    out = tmp_path / "runs"
    for args in (["validate", path], ["run", path, "--out", out], ["run", path, "--out", out, "--dry-run"],
                 ["personas", path, "--out", out]):
        r = _invoke(*args)
        assert r.exit_code == 2, r.output
        assert r.stdout == "" and r.stderr == error
        assert "FAKE" not in r.stdout + r.stderr
    assert not out.exists()  # so no config.resolved.yaml, run directory or log can hold it


def test_audit_refuses_a_saved_config_holding_a_key_anywhere_and_never_shows_it(tmp_path):
    run_dir = _mock_run(tmp_path)
    resolved = run_dir / "config.resolved.yaml"
    raw = yaml.safe_load(resolved.read_text())
    raw["rumours"] = [{"id": "r1", "claim": PASTED}]  # a run made before the check
    resolved.write_text(yaml.safe_dump(raw))
    before = _snapshot(run_dir)
    r = _invoke("audit", run_dir, "--sample-agents", "2")
    assert r.exit_code == 2, r.output
    assert r.stderr == (f"error: rumours[0].claim looks like an API key (starts with 'sk-ant-'); its value is not "
                        f"shown. {PASTED_ADVICE}\n")
    assert "FAKE" not in r.stdout + r.stderr and _snapshot(run_dir) == before


@pytest.mark.parametrize("name, profile", [
    ("unused", {"backend": "openai_compatible", "model": "gemma", "base_url": "localhost:8000/v1"}),
    ("unused", {"backend": "mock", "api_key_env": SECRET}),
    ("instruments", {"backend": "mock", "temperature": 2.5}),  # the audit's own profile, mock
])
def test_audit_scores_a_run_whose_saved_config_fails_only_unused_or_unread_checks(tmp_path, name, profile):
    """A run that completed before the profile checks is still audited: they apply only to the
    profile the audit builds, and only to the network backends, which read those fields."""
    run_dir = _mock_run(tmp_path)
    _with_profile(run_dir, name, profile)
    r = _invoke("audit", run_dir, "--sample-agents", "2")
    assert r.exit_code == 0, r.output
    assert "no longer validates" in r.stderr and "composite:" in r.stdout
    assert SECRET not in r.stdout + r.stderr


def test_audit_refuses_a_broken_profile_it_would_build(tmp_path):
    run_dir = _mock_run(tmp_path)
    _with_profile(run_dir, "net", {"backend": "anthropic", "model": "m", "base_url": "localhost:1",
                                   "api_key_env": SECRET})
    before = _snapshot(run_dir)
    r = _invoke("audit", run_dir, "--sample-agents", "2", "--model", "net")
    assert r.exit_code == 2, r.output
    assert r.stderr == "error: models.net.base_url must start with http:// or https://, got 'localhost:1'\n"
    assert SECRET not in r.stdout + r.stderr and _snapshot(run_dir) == before


@pytest.mark.parametrize("profile, error", [
    ({"backend": "openai_compatible", "base_url": "http://localhost:1/v1"},
     ("models.agents.model is required for backend openai_compatible (the model name the server expects, "
      "e.g. gemma-3-27b)")),
    ({"backend": "openai_compatible", "model": "m", "base_url": "127.0.0.1:18001/v1"},
     "models.agents.base_url must start with http:// or https://, got '127.0.0.1:18001/v1'"),
    ({"backend": "mock", "api_key_env": "9KEY"}, KEY_NOT_SHOWN.format(name="agents")),
    ({"backend": "mock", "temperature": 7}, "models.agents.temperature must be in [0, 2], got 7.0"),
], ids=["no-model", "no-scheme", "bad-key-env", "temperature-7"])
def test_validate_and_run_refuse_a_broken_profile_exit_2(tmp_path, profile, error):
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    cfg["models"]["agents"] = profile
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg))
    for args in (["validate", path], ["run", path, "--out", tmp_path / "runs"]):
        r = _invoke(*args)
        assert r.exit_code == 2 and r.stderr == f"error: {error}\n", r.output
    assert not (tmp_path / "runs").exists()


def test_validate_accepts_a_saved_config_resolved_yaml(tmp_path):
    run_dir = _mock_run(tmp_path)
    r = _invoke("validate", run_dir / "config.resolved.yaml")
    assert r.exit_code == 0 and "error" not in r.stderr and ": OK, 1 condition(s)" in r.stdout, r.output


def _closed_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _closed_port_config(tmp_path, backend: str, **top) -> tuple[Path, str]:
    """A config whose agents use profile `ins` of `backend` at a closed local port (dummy key in
    DUMMY_KEY), with retries of a few milliseconds; the instruments are mock. Returns it and the URL."""
    url = f"http://127.0.0.1:{_closed_port()}" + ("/v1" if backend == "openai_compatible" else "")
    cfg = yaml.safe_load(_UNUSED_LOCAL_PROFILE)
    cfg["models"] = {"ins": {"backend": backend, "model": "m", "base_url": url, "api_key_env": "DUMMY_KEY"},
                     "instruments": {"backend": "mock"}}
    cfg["population"]["mix"][0]["model"] = "ins"
    cfg["runtime"] = {"retry": {"attempts": 2, "base_s": 0.01, "cap_s": 0.01, "retry_after_max_s": 0.01}}
    cfg.update(top)
    path = tmp_path / "closed.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path, url


@pytest.mark.parametrize("sdk, backend", [("anthropic", "anthropic"), ("openai", "openai_compatible")])
@pytest.mark.parametrize("concurrency", [1, 2])
def test_run_against_a_closed_port_names_the_profile_and_endpoint(tmp_path, monkeypatch, sdk, backend, concurrency):
    """A provider error that ends a run names the profile, backend and URL in run_end and on stderr;
    the first retry of each run (one client per run and profile) is noted once on stderr, also
    when two calls retry at once. The real SDK, skipped where it is not installed."""
    pytest.importorskip(sdk)
    monkeypatch.setenv("DUMMY_KEY", "dummy-key")
    path, url = _closed_port_config(tmp_path, backend, seeds=[1, 2])
    cfg = yaml.safe_load(path.read_text())
    cfg["runtime"]["concurrency"] = concurrency
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "runs"
    r = _invoke("run", path, "--out", out)
    assert r.exit_code == 1, r.output
    prefix = f"model profile 'ins' ({backend}, {url}): APIConnectionError: "
    for seed in (1, 2):
        run_dir = out / "t" / "default" / f"seed_{seed}"
        end = json.loads((run_dir / "events.jsonl").read_text().splitlines()[-1])
        assert end["reason"] == "error" and end["error"].startswith(prefix), end
        assert f"  {run_dir}: {end['error']}\n" in r.stderr
        logged = [json.loads(line) for line in (run_dir / "llm_calls.jsonl").read_text().splitlines()]
        assert logged and all(rec["error"].startswith(prefix) for rec in logged)
    lines = r.stderr.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("run ")]
    assert len(starts) == 2
    for begin, stop in zip(starts, [starts[1], len(lines)]):  # exactly one note per run
        notes = [line for line in lines[begin:stop] if line.startswith("note: ")]
        assert len(notes) == 1, r.stderr
        assert notes[0].startswith(f"note: model profile 'ins' ({url}): APIConnectionError: ")
        assert notes[0].endswith("; retrying (attempt 2 of 2)")


def test_personas_provider_error_names_the_profile_and_endpoint(tmp_path, monkeypatch):
    pytest.importorskip("anthropic")
    monkeypatch.setenv("DUMMY_KEY", "dummy-key")
    path, url = _closed_port_config(tmp_path, "anthropic", instrument_model="ins")
    r = _invoke("personas", path, "--out", tmp_path / "runs")
    assert r.exit_code == 1, r.output
    last = r.stderr.splitlines()[-1]
    assert last.startswith(f"error: model profile 'ins' (anthropic, {url}): APIConnectionError: "), r.stderr


@pytest.mark.parametrize("factor", [
    {"models.local.api_key_env[0]": [SECRET, SECRET]},
    {"models.local[0]": [{"backend": "mock", "api_key_env": SECRET}] * 2},
    {"models[*]": [{"local": {"backend": "mock", "api_key_env": SECRET}}] * 2},
    {"population.mix[0]": [{"fraction": 1.0, "model": "agents", "logic": "minimal", "api_key_env": SECRET}] * 2},
])
def test_a_key_in_a_factor_at_any_path_is_never_shown(tmp_path, factor):
    path = _factor_config(tmp_path, factor)
    out = tmp_path / "runs"
    for args in (["validate", path], ["run", path, "--out", out], ["run", path, "--out", out, "--dry-run"],
                 ["personas", path, "--out", out]):
        r = _invoke(*args)
        assert r.exit_code == 2, r.output
        assert r.stderr.startswith("error: ") and r.stderr.endswith("; the value given is not shown\n")
        assert SECRET not in r.stdout + r.stderr
    assert not out.exists()


def test_the_failure_list_shows_each_error_on_one_line_and_run_end_keeps_it_whole(tmp_path, monkeypatch):
    """A provider's error may hold a whole HTML page: stderr lists it collapsed and cut to 200
    characters; run_end and llm_calls.jsonl keep the full text."""
    from types import SimpleNamespace

    page = "502 <html>\r\n<head><title>502 Bad Gateway</title></head>\r\n<body>\n" + "x " * 300 + "</body></html>"

    class InternalServerError(Exception):
        pass

    def create(**kw):
        raise InternalServerError(page)

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda **kw: SimpleNamespace(
        messages=SimpleNamespace(create=create), base_url=kw.get("base_url"))))
    path, url = _closed_port_config(tmp_path, "anthropic")
    cfg = yaml.safe_load(path.read_text())
    cfg["runtime"]["retry"]["attempts"] = 1
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("DUMMY_KEY", "dummy-key")
    out = tmp_path / "runs"
    r = _invoke("run", path, "--out", out)
    assert r.exit_code == 1, r.output
    run_dir = out / "t" / "default" / "seed_1"
    full = f"model profile 'ins' (anthropic, {url}): InternalServerError: {page}"
    end = json.loads((run_dir / "events.jsonl").read_text().splitlines()[-1])
    assert end["error"] == full
    shown = " ".join(full.split())[:200] + "…"
    assert r.stderr.endswith(f"error: 1 run(s) failed:\n  {run_dir}: {shown}\n")


# --- replies cut off at max_tokens or refused (run_end cut_off) -----------------------------------------


def _cut_off_calls(monkeypatch, cut):
    """Mock replies of `cut[purpose] = (stop_reason, empty)` carry that stop reason, and are empty
    (a reply that stopped before its JSON) when `empty`; the others are the mock's own."""
    import dataclasses

    from llm_island.llm.mock import MockLLM

    real = MockLLM.complete

    def complete(self, prompt, *, purpose, agent_id=None, **kw):
        resp = real(self, prompt, purpose=purpose, agent_id=agent_id, **kw)
        if purpose not in cut:
            return resp
        reason, empty = cut[purpose]
        return dataclasses.replace(resp, stop_reason=reason, text="" if empty else resp.text)

    monkeypatch.setattr(MockLLM, "complete", complete)


def _stopped(run_dir: Path, *reasons: str) -> dict[str, int]:
    """Calls in llm_calls.jsonl whose stop_reason is one of `reasons`, by purpose: counted
    independently of run_end's cut_off."""
    calls = [json.loads(x) for x in (run_dir / "llm_calls.jsonl").read_text().splitlines()]
    out: dict[str, int] = {}
    for c in calls:
        if c.get("stop_reason") in reasons:
            out[c["purpose"]] = out.get(c["purpose"], 0) + 1
    return out


def _all_calls(run_dir: Path) -> int:
    return len((run_dir / "llm_calls.jsonl").read_text().splitlines())


_RAISE = ("; raise max_tokens of model profile {} (structured_max_tokens for questionnaire and tone replies); "
          "models that think count their thinking toward it")
_WINDOW = ("; the prompt plus max_tokens of model profile {} (structured_max_tokens for questionnaire and tone "
           "replies) exceed its model's context window (raising max_tokens will not help)")


def test_run_says_its_unparsed_replies_stopped_at_max_tokens_and_warns_to_raise_it(tmp_path, monkeypatch):
    """Every questionnaire reply stopped at max_tokens before its JSON: the tally adds how many model
    calls stopped there (retries included), and its warning keeps the usual hint and adds one to
    raise the profile's max_tokens."""
    _cut_off_calls(monkeypatch, {"questionnaire": ("max_tokens", True)})
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    stopped = _stopped(run_dir, "max_tokens")
    assert stopped == {"questionnaire": 18}  # 6 replies asked for, each tried 3 times
    assert r.stderr == (f"run 1/1: default seed 1\nwarning: {run_dir}: 6 model replies {_UNPARSED} "
                        "(questionnaire 6 of 6 by 'agents'); 18 model calls stopped at max_tokens (retries included: "
                        f"questionnaire 18 by 'agents'){_HINT}{_RAISE.format(repr('agents'))}\n")  # fmt: skip


def test_run_with_a_few_unparsed_replies_cut_off_at_max_tokens_warns_too(tmp_path, monkeypatch):
    """Narration alone failing is a note; once its replies stopped at max_tokens, a warning, with only
    the hint to raise max_tokens (the parse failures alone would not have warned)."""
    _cut_off_calls(monkeypatch, {"narration": ("length", True), "utterance": ("content_filter", False)})
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    n, u = _stopped(run_dir, "length")["narration"], _stopped(run_dir, "content_filter")["utterance"]
    assert n == 3 * 21 and u > 0
    assert r.stderr == (f"run 1/1: default seed 1\nwarning: {run_dir}: 21 model replies {_UNPARSED} "
                        f"(narration 21 of 21 by 'instruments'); {n} model calls stopped at max_tokens (retries "
                        f"included: narration {n} by 'instruments'), {u} were refusals (utterance {u} by 'agents')"
                        f"{_RAISE.format(repr('instruments'))}\n")  # fmt: skip


def test_run_notes_calls_cut_off_whose_replies_still_parsed(tmp_path, monkeypatch):
    """A refused or cut-off reply that still parsed is reported, as a note while they are at most
    a quarter of the run's calls."""
    _cut_off_calls(monkeypatch, {"utterance": ("refusal", False), "tone": ("max_tokens", False)})
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    t, u = _stopped(run_dir, "max_tokens")["tone"], _stopped(run_dir, "refusal")["utterance"]
    assert t > 1 and u > 1 and 4 * (t + u) <= _all_calls(run_dir)
    assert r.stderr == (f"run 1/1: default seed 1\nnote: {run_dir}: {t} model calls stopped at max_tokens (retries "
                        f"included: tone {t} by 'instruments'), {u} were refusals (utterance {u} by 'agents')\n")


def test_run_warns_when_more_than_a_quarter_of_its_calls_were_cut_off_though_they_parsed(tmp_path, monkeypatch):
    _cut_off_calls(monkeypatch, {"intent": ("max_tokens", False)})
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    assert 4 * 24 > _all_calls(run_dir)
    assert r.stderr == (f"run 1/1: default seed 1\nwarning: {run_dir}: 24 model calls stopped at max_tokens "
                        f"(retries included: intent 24 by 'agents'){_RAISE.format(repr('agents'))}\n")  # fmt: skip


def test_run_refusals_alone_over_a_quarter_of_the_calls_warn_without_the_max_tokens_hint(tmp_path, monkeypatch):
    _cut_off_calls(monkeypatch, {"intent": ("refusal", False)})
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    assert r.stderr == (f"run 1/1: default seed 1\nwarning: {run_dir}: 24 model calls were refusals "
                        "(retries included: intent 24 by 'agents')\n")  # fmt: skip


def test_run_refusals_over_a_quarter_make_a_parse_failure_note_a_warning_with_the_usual_hint(tmp_path, monkeypatch):
    """Tone failing alone is a note; refusals of more than a quarter of the calls (intents that still
    parsed) make it a warning, which ends with the usual hint (no max_tokens one)."""
    _cut_off_calls(monkeypatch, {"tone": ("end_turn", True), "intent": ("refusal", False)})
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    assert 4 * 24 > _all_calls(run_dir)
    assert r.stderr == (f"run 1/1: default seed 1\nwarning: {run_dir}: 2 model replies {_NOTHING_USABLE} (tone 2 "
                        "of 2 by 'instruments'); 24 model calls were refusals (retries included: intent 24 by "
                        f"'agents'){_HINT}\n")  # fmt: skip


def test_run_says_calls_stopped_at_the_context_window_and_that_more_max_tokens_will_not_help(tmp_path,
                                                                                            monkeypatch):
    _cut_off_calls(monkeypatch, {"narration": ("model_context_window_exceeded", True)})
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    assert r.exit_code == 0, r.output
    run_dir = _run_dirs(out)[0]
    assert r.stderr == (f"run 1/1: default seed 1\nwarning: {run_dir}: 21 model replies {_UNPARSED} (narration 21 "
                        "of 21 by 'instruments'); 63 model calls stopped at the model's context window (retries "
                        f"included: narration 63 by 'instruments'){_WINDOW.format(repr('instruments'))}\n")


def test_run_interrupted_says_its_calls_cut_off(tmp_path, monkeypatch):
    _cut_off_calls(monkeypatch, {"intent": ("max_tokens", True)})
    _interrupt_at_end_of_day(monkeypatch)
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    run_dir = _run_dirs(out)[0]
    assert r.exit_code == 130, r.output
    assert r.stderr == ("run 1/1: default seed 1\n"
                        f"interrupted (SIGINT) during run {run_dir}; no further run was started\n"
                        f"warning: {run_dir}: 24 model replies {_UNPARSED} (intent 24 of 24 by 'agents'); "
                        "72 model calls stopped at max_tokens (retries included: intent 72 by 'agents')"
                        f"{_HINT}{_RAISE.format(repr('agents'))}\n")


def test_run_interrupted_with_logs_too_large_still_says_its_calls_cut_off(tmp_path, monkeypatch):
    """The too-large note stands for the parse-failure tally; run_end's cut_off is read anyway (only
    the end of events.jsonl is read)."""
    from llm_island import cli

    def no_tally(*args):
        raise AssertionError("the logs are over the bound: not read")

    _cut_off_calls(monkeypatch, {"intent": ("max_tokens", True)})
    _interrupt_at_end_of_day(monkeypatch)
    monkeypatch.setattr(cli, "_reply_tally", no_tally)
    monkeypatch.setattr(cli, "_TALLY_ON_INTERRUPT_MAX_BYTES", 1000)
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    r = _run(path, "--out", out)
    run_dir = _run_dirs(out)[0]
    assert r.exit_code == 130, r.output
    assert r.stderr.splitlines()[2:] == [
        (f"note: {run_dir}: its logs are too large to count its unusable model replies while it stops; "
         "`llm-island analyze` counts them (parse_failures)"),
        f"warning: {run_dir}: 72 model calls stopped at max_tokens (retries included: intent 72 by 'agents')"
        + _RAISE.format(repr("agents"))]


def _with_cut_off(run_dir: Path, cut_off) -> None:
    """Replace the run_end of `run_dir` by one with `cut_off`."""
    events = run_dir / "events.jsonl"
    lines = events.read_text().splitlines()
    end = json.loads(lines[-1])
    end["cut_off"] = cut_off
    events.write_text("\n".join([*lines[:-1], json.dumps(end)]) + "\n")


def test_tally_names_every_profile_and_purpose_of_a_cut_off_in_order(tmp_path):
    from llm_island.cli import _reply_tally

    path, out = _measured_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    run_dir = _run_dirs(out)[0]
    assert _reply_tally(run_dir, "instruments") is None
    _with_cut_off(run_dir, {"calls": 100, "max_tokens": {"zeta": {"b": 1}, "tone": {"i": 2},
                                                        "intent": {"b": 3, "a": 1}}})
    assert _reply_tally(run_dir, "instruments") == (
        f"note: {run_dir}: 7 model calls stopped at max_tokens (retries included: intent 4 by 'a'/'b', tone 2 by 'i', "
        "zeta 1 by 'b')")
    _with_cut_off(run_dir, {"calls": 4, "refusal": {"intent": {"a": 1}}})
    assert _reply_tally(run_dir, "instruments") == (f"note: {run_dir}: 1 model call was a refusal (retries included: "
                                                    "intent 1 by 'a')")
    _with_cut_off(run_dir, {"calls": 3, "max_tokens": {"intent": {"a": 1}}})
    assert _reply_tally(run_dir, "instruments") == (f"warning: {run_dir}: 1 model call stopped at max_tokens "
                                                    f"(retries included: intent 1 by 'a'){_RAISE.format(repr('a'))}")
    _with_cut_off(run_dir, {"calls": 3, "max_tokens": {"intent": {"a": 1, "b": 1}}})
    assert _reply_tally(run_dir, "instruments").endswith(
        "; raise max_tokens of model profiles 'a'/'b' (structured_max_tokens for questionnaire and tone replies); "
        "models that think count their thinking toward it")
    _with_cut_off(run_dir, {"calls": 40, "max_tokens": {"intent": {"a": 1}}, "context_window": {"narration": {"i": 2}},
                            "refusal": {"utterance": {"a": 3}}})
    assert _reply_tally(run_dir, "instruments") == (
        f"note: {run_dir}: 1 model call stopped at max_tokens (retries included: intent 1 by 'a'), 2 stopped at the "
        "model's context window (narration 2 by 'i'), 3 were refusals (utterance 3 by 'a')")
    _with_cut_off(run_dir, {"calls": 4, "context_window": {"narration": {"i": 1}, "tone": {"j": 1}}})
    assert _reply_tally(run_dir, "instruments") == (
        f"warning: {run_dir}: 2 model calls stopped at the model's context window (retries included: narration 1 by "
        "'i', tone 1 by 'j'); the prompt plus max_tokens of model profiles 'i'/'j' (structured_max_tokens for "
        "questionnaire and tone replies) exceed their models' context windows (raising max_tokens will not help)")


def test_tally_keeps_the_hint_for_the_profile_that_failed_beside_the_one_for_another_cut_off(tmp_path, monkeypatch):
    """Every intent of 'agents' failed (a warning with the usual hint); one tone call of 'instruments'
    stopped at max_tokens: both hints are given, so the broken profile is still pointed at."""
    from llm_island.cli import _reply_tally

    _unusable(monkeypatch, ["intent"])
    path, out = _measured_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    run_dir = _run_dirs(out)[0]
    _with_cut_off(run_dir, {"calls": 1000, "max_tokens": {"tone": {"instruments": 1}}})
    assert _reply_tally(run_dir, "instruments") == (
        f"warning: {run_dir}: 24 model replies {_UNPARSED} (intent 24 of 24 by 'agents'); 1 model call stopped at "
        f"max_tokens (retries included: tone 1 by 'instruments'){_HINT}{_RAISE.format(repr('instruments'))}")


@pytest.mark.parametrize("cut_off", [{"calls": 3}, {"calls": 1, "max_tokens": {"intent": {"a": 2}}}, "x",
                                     {"calls": 3, "max_tokens": {"intent": {"a": -1}}}])
def test_tally_passes_over_a_malformed_cut_off(tmp_path, cut_off):
    from llm_island.cli import _reply_tally

    path, out = _measured_config(tmp_path), tmp_path / "runs"
    assert _run(path, "--out", out).exit_code == 0
    run_dir = _run_dirs(out)[0]
    _with_cut_off(run_dir, cut_off)
    assert _reply_tally(run_dir, "instruments") is None


_AUDIT_RAISE = ("raise structured_max_tokens of model profile 'instruments' (4096 for the audit when unset); "
                "models that think count their thinking toward it")


def test_audit_says_to_raise_structured_max_tokens_when_its_replies_stopped_at_max_tokens(tmp_path, monkeypatch):
    run_dir = _mock_run(tmp_path)
    _cut_off_calls(monkeypatch, {"audit": ("max_tokens", True)})
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 1, r.output
    assert r.stderr == f"warning: no dimension could be scored (all 19 INCOMPLETE: stopped_at_max_tokens); {_AUDIT_RAISE}\n"
    calls = [json.loads(x) for x in (run_dir / "audit" / "llm_calls.jsonl").read_text().splitlines()]
    assert calls and all(c["stop_reason"] == "max_tokens" for c in calls)


def test_audit_note_of_replies_cut_off_at_max_tokens_says_to_raise_it(tmp_path, monkeypatch):
    from llm_island.audit import auditor

    dims = {f"d{i}": {"status": "OK", "score": 50.0} for i in range(12)}
    dims |= {f"g{i}": {"status": "INCOMPLETE", "reason": "stopped_at_max_tokens"} for i in range(7)}
    report = {"paper_composite": 50.0, "band": "Performed", "dimensions": dims}
    monkeypatch.setattr(auditor, "audit_run", lambda *a, **k: report)
    r = CliRunner().invoke(main, ["audit", str(_mock_run(tmp_path)), "--sample-agents", "2"])
    assert r.exit_code == 0, r.output
    assert r.stderr == f"note: 7 of 19 dimensions INCOMPLETE (stopped_at_max_tokens); {_AUDIT_RAISE}\n"


_AUDIT_WINDOW = ("the prompt plus structured_max_tokens of model profile 'instruments' exceed its model's context "
                 "window (raising structured_max_tokens will not help)")


def test_audit_says_when_its_replies_stopped_at_the_context_window(tmp_path, monkeypatch):
    run_dir = _mock_run(tmp_path)
    _cut_off_calls(monkeypatch, {"audit": ("model_context_window_exceeded", True)})
    r = CliRunner().invoke(main, ["audit", str(run_dir), "--sample-agents", "2"])
    assert r.exit_code == 1, r.output
    assert r.stderr == ("warning: no dimension could be scored (all 19 INCOMPLETE: stopped_at_context_window); "
                        f"{_AUDIT_WINDOW}\n")


def test_audit_note_gives_a_hint_for_each_kind_of_stop(tmp_path, monkeypatch):
    from llm_island.audit import auditor

    dims = {f"d{i}": {"status": "OK", "score": 50.0} for i in range(7)}
    dims |= {f"p{i}": {"status": "INCOMPLETE", "reason": "stopped_at_context_window"} for i in range(5)}
    dims |= {f"g{i}": {"status": "INCOMPLETE", "reason": "stopped_at_max_tokens"} for i in range(7)}
    report = {"paper_composite": None, "band": None, "dimensions": dims}
    monkeypatch.setattr(auditor, "audit_run", lambda *a, **k: report)
    r = CliRunner().invoke(main, ["audit", str(_mock_run(tmp_path)), "--sample-agents", "2"])
    assert r.exit_code == 0, r.output
    assert r.stderr == ("note: 12 of 19 dimensions INCOMPLETE (stopped_at_max_tokens 7, stopped_at_context_window 5); "
                        f"{_AUDIT_RAISE}; {_AUDIT_WINDOW}\n")
