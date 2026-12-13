"""scripts/ci: the fast tier's budget report and the changed / should-deep triggers."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci"


def _load_ci():
    loader = importlib.machinery.SourceFileLoader("scripts_ci", str(SCRIPT))
    spec = importlib.util.spec_from_loader("scripts_ci", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


ci = _load_ci()

DURATIONS = """\
============================= slowest 15 durations =============================
4.05s call     tests/test_a.py::test_slow[x]
0.20s setup    tests/test_a.py::test_mid
1 passed in 4.3s
"""


def test_slowest_merges_the_processes_reports():
    other = "2.50s call     tests/test_b.py::test_other\n0.01s teardown tests/test_b.py::test_quick\n"
    assert ci._slowest([DURATIONS, other], k=3) == [
        "4.05s call     tests/test_a.py::test_slow[x]",
        "2.50s call     tests/test_b.py::test_other",
        "0.20s setup    tests/test_a.py::test_mid",
    ]


class _FakePytest:
    """Stands in for one pytest process: passes at once, with a --durations report."""

    def __init__(self, cmd, **kwargs):
        self.returncode = 0

    def communicate(self):
        return DURATIONS, None


def test_fast_fails_over_budget_and_lists_the_slowest_tests(monkeypatch, capsys):
    monkeypatch.setattr(ci.subprocess, "Popen", _FakePytest)
    monkeypatch.setattr(ci, "FAST_BUDGET_S", -1)
    assert ci.main(["fast"]) == 1
    out = capsys.readouterr().out
    assert "over its budget of -1 s. Slowest:" in out
    assert "  4.05s call     tests/test_a.py::test_slow[x]" in out


def test_fast_passes_within_budget(monkeypatch, capsys):
    monkeypatch.setattr(ci.subprocess, "Popen", _FakePytest)
    assert ci.main(["fast"]) == 0
    assert capsys.readouterr().out.rstrip().endswith("OK")


# --- changed / should-deep on a scratch repository ----------------------------------------


@pytest.fixture
def repo(tmp_path):
    """A git repository holding a copy of scripts/ci, whose files were all committed 30 days ago."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    root = tmp_path / "repo"
    for rel in ("scripts/ci", "src/pkg.py", "tests/chaos/regressions/.gitkeep", "tests/test_x.py",
                "docs/notes.md", "README.md"):  # fmt: skip
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(SCRIPT.read_text() if rel == "scripts/ci" else "v1\n")
    _git(root, "init", "-q")
    _commit(root, "old", days_ago=30)
    return root


def _git(root: Path, *args: str, days_ago: int = 0) -> None:
    date = f"{int(time.time()) - days_ago * 86400} +0000"
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid",
               GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date,
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")  # fmt: skip
    subprocess.run(["git", *args], cwd=root, env=env, check=True, capture_output=True)


def _commit(root: Path, message: str, days_ago: int = 0) -> None:
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", message, days_ago=days_ago)


def _run(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(root / "scripts" / "ci"), *args], cwd=root,
                          capture_output=True, text=True)  # fmt: skip


def test_should_deep_is_no_on_an_idle_repo(repo):
    r = _run(repo, "should-deep", "--since", "7d")
    assert r.returncode == 1 and r.stdout.startswith("no:"), r.stdout + r.stderr


@pytest.mark.parametrize("rel", ["src/pkg.py", "tests/chaos/regressions/a.json", "scripts/ci"])
def test_should_deep_counts_src_chaos_tests_and_the_runner_itself(repo, rel):
    path = repo / rel
    path.write_text(path.read_text() + "\n# changed\n" if path.exists() else "{}\n")
    _commit(repo, f"change {rel}")
    r = _run(repo, "should-deep", "--since", "7d")
    assert r.returncode == 0 and r.stdout.startswith("yes:"), r.stdout + r.stderr


@pytest.mark.parametrize("rel", ["docs/notes.md", "README.md", "tests/test_x.py"])
def test_should_deep_ignores_other_paths(repo, rel):
    (repo / rel).write_text("v2\n")
    _commit(repo, f"change {rel}")
    r = _run(repo, "should-deep", "--since", "7d")
    assert r.returncode == 1, r.stdout + r.stderr


def test_should_deep_rejects_a_bad_window(repo):
    r = _run(repo, "should-deep", "--since", "seven days")
    assert r.returncode == 2 and "expected a number" in r.stderr


def test_changed_says_no_for_docs_and_yes_for_code(repo):
    assert _run(repo, "changed", "--base", "HEAD").stdout == "no\n"
    (repo / "docs" / "notes.md").write_text("v2\n")
    _commit(repo, "docs")
    r = _run(repo, "changed", "--base", "HEAD~1")
    assert (r.returncode, r.stdout) == (0, "no\n")
    (repo / "tests" / "test_x.py").write_text("v2\n")  # uncommitted counts too
    r = _run(repo, "changed", "--base", "HEAD~1")
    assert (r.returncode, r.stdout) == (0, "yes\n")


def test_changed_assumes_yes_for_an_unknown_ref(repo):
    r = _run(repo, "changed", "--base", "no-such-ref")
    assert (r.returncode, r.stdout) == (0, "yes\n") and "assuming a change" in r.stderr
