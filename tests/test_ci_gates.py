"""scripts/ci: process count, `full` (the browser file in two shards), `identity`, and the probe."""

from __future__ import annotations

import ast
import importlib.machinery
import importlib.util
import json
import os
import shutil
import subprocess
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


ci = _load("scripts_ci_gates", ROOT / "scripts" / "ci")
probe = _load("identity_probe", ROOT / "scripts" / "identity_probe.py")


def _capture(seen, outputs=None, codes=None):
    def run_processes(cmds, budget_s, grace_s):
        seen.append((cmds, budget_s))
        n = len(cmds)
        return {"outputs": outputs or ["3 passed in 1.0s"] * n, "codes": codes or [0] * n,
                "seconds": [1.0] * n, "wall": 1.0, "stopped": []}  # fmt: skip

    return run_processes


@pytest.fixture(autouse=True)
def _tmp_in_tmp_path(monkeypatch, tmp_path):
    """The tmp roots scripts/ci makes go under the test's tmp_path, not /tmp."""
    made = iter(range(1000))

    def mkdtemp(prefix=""):
        path = tmp_path / f"{prefix}{next(made)}"
        path.mkdir()
        return str(path)

    monkeypatch.setattr(ci, "tempfile", types.SimpleNamespace(mkdtemp=mkdtemp))


def _browser_tests() -> list[str]:
    tree = ast.parse((ROOT / ci.VIZ_BROWSER_FILE).read_text(encoding="utf-8"))
    return [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test")]


# --- process count ---------------------------------------------------------------------------


@pytest.mark.parametrize("cores, jobs", [(1, 1), (2, 2), (3, 3), (4, 4), (8, 4)])
def test_jobs_default_to_one_per_core_up_to_the_cap(monkeypatch, cores, jobs):
    monkeypatch.setattr(ci, "_cpus", lambda: cores)
    assert ci.FAST_MAX_JOBS == 4
    assert ci._jobs(None) == jobs
    assert ci._jobs(3) == 3  # --jobs as given


@pytest.mark.parametrize("command", ["fast", "full"])
def test_jobs_option_sets_the_process_count(monkeypatch, capsys, command):
    seen = []
    monkeypatch.setattr(ci, "_cpus", lambda: 8)
    monkeypatch.setattr(ci, "_changed_files", lambda base: ["docs/x.md"])
    monkeypatch.setattr(ci, "run_processes", _capture(seen))
    assert ci.main([command, "--jobs", "3"]) == 0
    assert len(seen[0][0]) == 3
    with pytest.raises(SystemExit) as e:
        ci.main([command, "--jobs", "0"])
    assert e.value.code == 2


def test_processes_get_this_trees_src_first_on_pythonpath(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/elsewhere")
    env = ci._env()
    assert env["PYTHONPATH"].split(os.pathsep) == [str(ci.ROOT / "src"), "/elsewhere"]
    assert env["PYTHONUNBUFFERED"] == "1"


def test_tests_import_this_trees_package():
    import llm_island

    assert Path(llm_island.__file__).resolve().is_relative_to(ROOT / "src")


# --- full: the browser file in two shards ---------------------------------------------------------

SOURCE = '''
import pytest

@pytest.fixture(scope="module")
def page(tmp_path_factory):
    return 1

@pytest.fixture
def clicked(page):
    return page

@pytest.fixture(scope="session")
def shared():
    return 2

def helper(page):
    return page

def test_direct(page):
    pass

def test_through_a_fixture(clicked):
    pass

def test_session(shared, tmp_path):
    pass

def test_alone(tmp_path):
    pass
'''


def test_page_tests_are_those_using_a_module_scoped_fixture_directly_or_not():
    assert ci._browser_page_tests(SOURCE) == ["test_direct", "test_through_a_fixture", "test_session"]


def test_the_real_browser_file_splits_into_two_shards():
    tests = _browser_tests()
    pages = ci._browser_page_tests((ROOT / ci.VIZ_BROWSER_FILE).read_text(encoding="utf-8"))
    assert pages and len(pages) < len(tests) and set(pages) <= set(tests)


def test_shard_args_select_and_deselect_the_same_tests():
    pages = ci._browser_page_tests((ROOT / ci.VIZ_BROWSER_FILE).read_text(encoding="utf-8"))
    ids = [f"{ci.VIZ_BROWSER_FILE}::{n}" for n in pages]
    first, rest = ci.BROWSER_SHARDS
    assert ci._shard_args(["tests/test_a.py", first]) == ["tests/test_a.py", *ids]
    args = ci._shard_args(["tests/test_b.py", rest])
    assert args[:2] == ["tests/test_b.py", ci.VIZ_BROWSER_FILE]
    assert args[2::2] == ["--deselect"] * len(ids) and args[3::2] == ids
    assert ci._shard_args(["tests/test_a.py", first, rest]) == ["tests/test_a.py", ci.VIZ_BROWSER_FILE]
    assert ci._shard_args(["tests/test_a.py"]) == ["tests/test_a.py"]


def _browser_args(cmds):
    return [[a for a in cmd if ci.VIZ_BROWSER_FILE in a] for cmd in cmds]


def test_full_splits_the_browser_file_over_two_processes_from_three_jobs(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(ci, "_cpus", lambda: 4)
    monkeypatch.setattr(ci, "run_processes", _capture(seen))
    assert ci.main(["full"]) == 0
    (cmds, budget), = seen
    assert budget == ci.FULL_BUDGET_S and len(cmds) == 4
    files = [a for cmd in cmds for a in cmd if a.startswith("tests/") and "::" not in a]
    assert sorted(set(files)) == ci._test_files()  # every file, the browser file once (the rest shard)
    holding = [args for args in _browser_args(cmds) if args]
    assert len(holding) == 2  # one process selects the page tests, another runs the rest
    assert all(ci.SMOKE_SELECT not in cmd for cmd in cmds)  # the whole browser file, not the smoke subset
    out = capsys.readouterr().out
    assert "===== full suite: 12 passed in all =====" in out and out.rstrip().endswith("OK")


def test_full_keeps_the_browser_file_whole_with_two_jobs(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(ci, "_cpus", lambda: 2)
    monkeypatch.setattr(ci, "run_processes", _capture(seen))
    assert ci.main(["full"]) == 0
    holding = [args for args in _browser_args(seen[0][0]) if args]
    assert holding == [[ci.VIZ_BROWSER_FILE]]


def test_full_fails_when_a_process_fails(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(ci, "_cpus", lambda: 2)
    monkeypatch.setattr(ci, "run_processes", _capture(seen, ["1 failed, 2 passed in 3.0s", "4 passed in 1.0s"], [1, 0]))
    assert ci.main(["full"]) == 1
    out = capsys.readouterr().out
    assert "FAIL: pytest failed in process(es) 1" in out and "6 passed, 1 failed in all" in out


@pytest.mark.parametrize("outputs, total", [
    (["2534 passed, 7 skipped in 137.57s (0:02:17)"], "2534 passed, 7 skipped"),
    (["x\n1 failed, 2 passed, 3 warnings in 0.5s\n", "5 passed, 1 deselected in 1s"],
     "7 passed, 1 failed, 1 deselected, 3 warnings"),
    (["3 errors in 0.2s", "1 error in 0.1s"], "3 errors, 1 error"),
    (["no result line", ""], ""),
], ids=["one", "two", "errors", "none"])
def test_totals_sum_the_result_lines(outputs, total):
    assert ci._totals(outputs) == total


def test_full_leaves_the_shards_deselection_out_of_its_total(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(ci, "_cpus", lambda: 4)
    outputs = ["5 passed in 1.0s", "2 passed, 1 skipped in 1.0s", "3 passed in 1s", "1 passed, 44 deselected in 1s"]
    monkeypatch.setattr(ci, "run_processes", _capture(seen, outputs))
    assert ci.main(["full"]) == 0
    assert "===== full suite: 11 passed, 1 skipped in all =====" in capsys.readouterr().out


# --- identity --------------------------------------------------------------------------------------


def test_identity_report_names_the_items_that_differ():
    base = ["examples aaa  x/a.json", "chaos fast 0 {}", "chaos fast 1 {}", "gate fast 0 runs OK"]
    same, report = ci.identity_report(base, list(base))
    assert same and report == ["examples: identical, 1 items", "chaos fast: identical, 2 items",
                               "gate fast: identical, 1 items"]  # fmt: skip
    head = ["examples bbb  x/a.json", "chaos fast 0 {}", "gate fast 0 runs OK", "gate fast 1 runs OK"]
    same, report = ci.identity_report(base, head)
    assert not same
    assert report == ["examples: 1 of 1 items differ", "  - base: examples aaa  x/a.json",
                      "  + head: examples bbb  x/a.json", "chaos fast: 1 of 2 items differ",
                      "  - base: chaos fast 1 {}", "  + head: (missing)", "gate fast: 1 of 2 items differ",
                      "  - base: (missing)", "  + head: gate fast 1 runs OK"]  # fmt: skip


def _git(root: Path, *args: str) -> None:
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@example.invalid", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    subprocess.run(["git", *args], cwd=root, env=env, check=True, capture_output=True)


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A git repository with src/, configs/ and the probe, as ROOT; the probe faked by one that
    reports src/a.py's text, counting its calls."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    root = tmp_path / "repo"
    for rel, text in (("src/a.py", "v1\n"), ("configs/c.yaml", "x: 1\n"), ("scripts/identity_probe.py", "#\n")):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "one")
    calls = []

    def fake_probe(tree_dir, options, work):
        calls.append(tree_dir)
        assert work.is_dir() and not any(work.iterdir())
        return [f"gate fast 0 {(tree_dir / 'src' / 'a.py').read_text().strip()}"], ""

    monkeypatch.setattr(ci, "ROOT", root)
    monkeypatch.setattr(ci, "_libraries", lambda: "3.x libs")
    monkeypatch.setattr(ci, "_probe", fake_probe)
    return root, calls


def test_identity_caches_a_tree_once_for_every_later_run(tree, capsys):
    root, calls = tree
    assert ci.main(["identity", "--base", "HEAD"]) == 0
    assert len(calls) == 1  # a clean working tree is HEAD's trees: one probe serves both sides
    out = capsys.readouterr().out
    assert "head: the working tree: cached digest" in out and "OK: the outputs are byte-identical" in out
    assert ci.main(["identity", "--base", "HEAD"]) == 0
    assert len(calls) == 1
    assert len(list((root / ".git" / ci.IDENTITY_CACHE).glob("*.txt"))) == 1


def test_identity_probes_a_changed_working_tree_and_reports_the_difference(tree, capsys):
    root, calls = tree
    (root / "src" / "a.py").write_text("v2\n")
    assert ci.main(["identity", "--base", "HEAD"]) == 1
    assert calls[0] != root and calls[1] == root  # base from git archive, head the working tree
    out = capsys.readouterr().out
    assert "  - base: gate fast 0 v1\n  + head: gate fast 0 v2" in out and "DIFFERENT" in out
    assert ci.main(["identity", "--base", "HEAD"]) == 1
    assert len(calls) == 3  # base cached; the changed working tree probed again, never cached
    assert len(list((root / ".git" / ci.IDENTITY_CACHE).glob("*.txt"))) == 1


def test_identity_keys_on_the_probe_options(tree, capsys):
    _, calls = tree
    assert ci.main(["identity", "--base", "HEAD", "--fast", "3"]) == 0
    assert ci.main(["identity", "--base", "HEAD", "--fast", "4"]) == 0
    assert len(calls) == 2


def test_identity_no_cache_probes_both_and_stores_nothing(tree, capsys):
    root, calls = tree
    assert ci.main(["identity", "--base", "HEAD", "--no-cache"]) == 0
    assert len(calls) == 2 and not (root / ".git" / ci.IDENTITY_CACHE).exists()


def test_identity_refuses_an_unknown_base(tree, capsys):
    assert ci.main(["identity", "--base", "no-such-ref"]) == 2
    assert "is not a commit" in capsys.readouterr().err


# --- the probe ---------------------------------------------------------------------------------------


def test_probe_digests_llm_calls_without_latency(tmp_path):
    a, b = tmp_path / "a" / "llm_calls.jsonl", tmp_path / "b" / "llm_calls.jsonl"
    for path, latency in ((a, 0.1), (b, 9.9)):
        path.parent.mkdir()
        path.write_text(json.dumps({"latency": latency, "prompt": "p"}) + "\n")
    assert probe._digest(a) == probe._digest(b) != probe._digest(tmp_path / "missing") == "-"


def test_probe_gate_and_chaos_lines(tmp_path):
    lines = probe.gate("fast", 0, 2)
    assert [line.split(" ", 3)[:3] for line in lines] == [["gate", "fast", "0"], ["gate", "fast", "1"]]
    (line,) = probe.chaos("fast", 0, str(tmp_path))
    kind, tier, seed, record = line.split(" ", 3)
    assert (kind, tier, seed) == ("chaos", "fast", "0")
    assert {"validation", "violations", "modes", "runs"} <= set(json.loads(record))
    assert not (tmp_path / "chaos" / "fast_0").exists()  # its run removed


def test_probe_failed_example_line_holds_no_work_path(tmp_path, monkeypatch):
    """A failed example's line names its runs relative to the work directory, which differs
    between the base's probe and the head's: the same failure must read the same in both."""
    from llm_island.sim import runner

    def fail(cfg, out):
        return types.SimpleNamespace(failed=[(out / cfg.name / "default" / "seed_1", f"OSError: cannot write {out}/x")])

    monkeypatch.setattr(runner, "run_experiment", fail)
    lines = [probe.example(str(ROOT / "configs" / "smoke_mock.yaml"), str(work))[0]
             for work in (tmp_path / "base", tmp_path / "head")]
    assert lines[0] == lines[1] and str(tmp_path) not in lines[0]
    assert lines[0].startswith("examples FAILED  smoke_mock.yaml: ") and "smoke_mock/default/seed_1" in lines[0]


def test_probe_chaos_digests_every_log_of_a_run():
    assert probe.RUN_LOGS == ("events", "measures", "tone", "resources", "llm_calls", "llm_calls_personas")
