"""scripts/ci: the fast tier's budget and split, and the changed / should-deep triggers."""

from __future__ import annotations

import ast
import importlib.machinery
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import types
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

def test_header_states_the_fast_sample_size_and_seeds_that_test_chaos_runs():
    from llm_island.chaos import FAST_N, FAST_SEED

    assert (f"FAST_N = {FAST_N} scenarios, fast seeds {FAST_SEED}..{FAST_SEED + FAST_N - 1}\n"
            f"  (FAST_SEED = {FAST_SEED};") in ci.__doc__  # fmt: skip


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


# --- fast: the budget, enforced while the processes run ------------------------------------
#
# These tests drive `run_processes` with stand-in children, and what they prove (output kept, the
# exit codes, the kill after the grace period, the group reaped) holds only if each child is
# *running its script* when the budget ends. On a loaded machine a fresh Python interpreter can
# take longer than a sub-second budget to start; SIGINT then lands before the script's own
# handler exists (exit 1, not 2, no output), or a "quick" child is still starting and is
# stopped. So the budget is measured from readiness: each child calls `ready()` once it is in its
# try block (or, for a finishing child, as its last statement), and `_run_staged` moves the
# clock the run sees past the budget only then. The grace period is likewise generous (a child
# that exits on SIGINT ends the wait at once; only SIGINT-ignoring ones cost the whole of it).

_PRELUDE = """
import os, sys
def ready():
    tmp = sys.argv[1] + ".tmp"
    with open(tmp, "w") as f:
        f.write(str(os.getpid()))
    os.replace(tmp, sys.argv[1])
"""
# A pytest stand-in that runs until stopped; on SIGINT it prints a durations line and exits 2.
_HANGS = """
import time
print("collected", flush=True)
try:
    ready()
    time.sleep(60)
except KeyboardInterrupt:
    print("4.05s call     tests/test_a.py::test_hangs", flush=True)
    sys.exit(2)
"""
# One that ignores SIGINT, so only the kill after the grace period stops it.
_IGNORES_SIGINT = """
import signal, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
print("collected", flush=True)
ready()
time.sleep(60)
"""
_QUICK = 'print("0.20s setup    tests/test_b.py::test_quick")'
_QUICK_READY = _QUICK + "\nready()\n"  # reports ready as its last statement, then exits

_START_LIMIT_S = 60  # a child that is not ready by then is a failure to see, not a hang
_GRACE_S = 10  # for children that exit on SIGINT: the wait ends when they have, so this is a cap
_BUDGET_S = 0.3  # counted in `_Clock` time, which starts once the children are ready


class _Clock:
    """Stands in for `time` in scripts/ci. Its clock is frozen until every child is ready (and
    the finishing ones have exited), then advances by exactly what `sleep` sleeps, so the budget
    is spent only after the stand-ins run their scripts, and the reading at which a process is
    interrupted is exact, whatever the load. `fired_at` is the real time the clock started;
    `interrupted_at` the clock readings at which `_interrupt` was called."""

    def __init__(self, files, finishing, exiting=()):
        self.files, self.finishing, self.exiting = files, set(finishing), set(exiting)
        self.interrupted_real = None
        self.started, self.fired_at, self.now = time.monotonic(), None, 0.0
        self.interrupted_at: list[float] = []
        self.after = None  # real seconds from the clock's start to the return of the run

    def _ready(self):
        for i, path in enumerate(self.files):
            if not path.exists():
                return False
            if i in self.finishing and _alive(int(path.read_text())):
                return False
        return True

    def _start_if_ready(self):
        real = time.monotonic()
        if self.fired_at is None and (self._ready() or real - self.started > _START_LIMIT_S):
            self.fired_at = real

    def monotonic(self):
        self._start_if_ready()
        return self.now

    def sleep(self, seconds):
        time.sleep(seconds)  # looked up at call time, so patching `time.sleep` is seen
        self._start_if_ready()
        if self.fired_at is not None and not self._waiting_for_exits():
            self.now += seconds

    def _waiting_for_exits(self):
        """After the interrupt, the grace period is not counted while a child that exits on
        SIGINT has not yet (capped, so a child that never exits fails rather than hangs)."""
        if self.interrupted_real is None or time.monotonic() - self.interrupted_real > _START_LIMIT_S:
            return False
        return any(_alive(int(self.files[i].read_text())) for i in self.exiting)


def _run_staged(monkeypatch, tmp_path, scripts, finishing=(), exiting=(), grace_s=_GRACE_S):
    """`run_processes` over the stand-in `scripts` (indices in `finishing` end on their own).
    Returns the result and the `_Clock` of the run."""
    files = [tmp_path / f"ready-{i}" for i in range(len(scripts))]
    cmds = [[sys.executable, "-c", _PRELUDE + code, str(f)] for code, f in zip(scripts, files)]
    clock = _Clock(files, finishing, exiting)
    real_interrupt = ci._interrupt

    def interrupt(proc):
        clock.interrupted_at.append(clock.now)
        clock.interrupted_real = time.monotonic()
        real_interrupt(proc)

    with monkeypatch.context() as m:
        m.setattr(ci, "time", clock)
        m.setattr(ci, "_interrupt", interrupt)
        res = ci.run_processes(cmds, budget_s=_BUDGET_S, grace_s=grace_s)
    assert clock.fired_at is not None, f"every process ended before all were ready: {res}"
    clock.after = time.monotonic() - clock.fired_at
    return res, clock


@pytest.mark.skipif(os.name != "posix", reason="SIGINT and process groups are POSIX")
def test_processes_past_the_budget_are_stopped_with_their_output_kept(monkeypatch, tmp_path, capsys):
    res, clock = _run_staged(monkeypatch, tmp_path, [_HANGS, _QUICK_READY], finishing=[1])
    assert res["stopped"] == [1]
    assert res["codes"] == [2, 0]
    assert "tests/test_a.py::test_hangs" in res["outputs"][0]
    assert ci._slowest(res["outputs"])[0] == "4.05s call     tests/test_a.py::test_hangs"
    streamed = capsys.readouterr().out
    assert "[1] collected" in streamed and "[2] 0.20s setup" in streamed
    # The stop comes at the budget: not before it, and within one poll of it (not, say, 1.5x).
    (at,) = clock.interrupted_at
    assert _BUDGET_S - 1e-9 <= at <= _BUDGET_S + ci._POLL_S + 0.01


@pytest.mark.skipif(os.name != "posix", reason="SIGINT and process groups are POSIX")
def test_a_process_that_ignores_sigint_is_killed_after_the_grace_period(monkeypatch, tmp_path):
    res, clock = _run_staged(monkeypatch, tmp_path, [_IGNORES_SIGINT, _QUICK_READY], finishing=[1], grace_s=0.2)
    assert res["stopped"] == [1]
    assert res["codes"][0] < 0 and res["codes"][1] == 0  # killed by a signal; the quick one untouched
    assert res["outputs"][0] == "collected\n"
    assert clock.after < 30  # not the 60 s the child would sleep


@pytest.mark.skipif(os.name != "posix", reason="SIGINT and process groups are POSIX")
def test_exiting_ignoring_and_finished_processes_are_told_apart_in_one_run(monkeypatch, tmp_path):
    """One child exits on SIGINT inside the grace period while another ignores it and is killed
    at its end, and a third has finished before the budget."""
    res, _ = _run_staged(monkeypatch, tmp_path, [_HANGS, _IGNORES_SIGINT, _QUICK_READY],
                         finishing=[2], exiting=[0], grace_s=0.2)  # fmt: skip
    assert res["stopped"] == [1, 2]
    assert res["codes"][0] == 2 and res["codes"][1] < 0 and res["codes"][2] == 0
    assert "tests/test_a.py::test_hangs" in res["outputs"][0]
    assert res["outputs"][1] == "collected\n"
    assert res["seconds"][0] < res["seconds"][1]  # the exiting one was seen to exit, not killed with the rest


# A pytest stand-in with a worker: it starts a `sleep 60` grandchild (which shares its output
# pipe), prints the grandchild's pid, and exits 2 at once on SIGINT, leaving the grandchild.
_LEAVES_A_GRANDCHILD = """
import subprocess, time
worker = subprocess.Popen(["sleep", "60"])
print("worker", worker.pid, flush=True)
try:
    ready()
    time.sleep(60)
except KeyboardInterrupt:
    sys.exit(2)
"""


def _alive(pid: int) -> bool:
    """Whether `pid` is a live (not zombie) process."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return False
    return state != "Z"


def _worker_pid(output: str) -> int:
    return int(next(line.split()[1] for line in output.splitlines() if line.startswith("worker")))


def _gone(pid: int) -> bool:
    deadline = time.monotonic() + 30  # returns as soon as it is gone; the cap is for a starved machine
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.02)
    return not _alive(pid)


_needs_proc = pytest.mark.skipif(not Path("/proc/self/stat").exists() or shutil.which("sleep") is None,
                                 reason="reads /proc and runs sleep")  # fmt: skip

# The reader must not wait on the grandchild's pipe: after the budget the run takes well under
# what a blocked reader costs, the join of the readers (`grace_s + 1`, see the test below), and
# far under the grandchild's 60 s.
_JOIN_S = _GRACE_S + 1
_READER_FREE_S = _JOIN_S - 3


def test_the_reader_bound_matches_the_readers_join_in_run_processes(monkeypatch):
    """run_processes joins each reader for `grace_s + 1` s (what a blocked reader costs); a join
    of 0 would also lose output still in the pipe."""
    timeouts, readers = [], set()
    real_start, real_join = threading.Thread.start, threading.Thread.join

    def start(self):
        if getattr(self._target, "__name__", "") == "pump":  # `_target` is gone once it has run
            readers.add(self)
        return real_start(self)

    def join(self, *args, **kwargs):
        if self in readers:
            timeouts.append(kwargs.get("timeout", args[0] if args else None))
        return real_join(self, *args, **kwargs)

    monkeypatch.setattr(threading.Thread, "start", start)
    monkeypatch.setattr(threading.Thread, "join", join)
    cmd = [sys.executable, "-c", _QUICK]
    ci.run_processes([cmd, cmd], budget_s=60, grace_s=_GRACE_S)
    assert timeouts == [_JOIN_S, _JOIN_S]
    assert _BUDGET_S + 1 < _READER_FREE_S < _JOIN_S - 1


@_needs_proc
def test_stopping_a_process_also_stops_its_children(monkeypatch, tmp_path):
    res, clock = _run_staged(monkeypatch, tmp_path, [_LEAVES_A_GRANDCHILD])
    assert res["stopped"] == [1] and res["codes"] == [2]
    assert clock.after < _READER_FREE_S  # the reader did not wait on the grandchild's pipe
    assert _gone(_worker_pid(res["outputs"][0]))


@_needs_proc
def test_without_waitid_the_stop_path_still_reaps_the_group(monkeypatch, tmp_path):
    """macOS has no os.waitid: exits are seen with poll(), and the group is still killed."""
    monkeypatch.delattr(ci.os, "waitid", raising=False)
    res, clock = _run_staged(monkeypatch, tmp_path, [_LEAVES_A_GRANDCHILD, _QUICK_READY], finishing=[1])
    assert res["stopped"] == [1] and res["codes"] == [2, 0]
    assert clock.after < _READER_FREE_S
    monkeypatch.undo()
    assert _gone(_worker_pid(res["outputs"][0]))


@_needs_proc
def test_an_interrupted_run_leaves_no_process_behind(monkeypatch, tmp_path):
    printed = []
    real_print, real_sleep = print, time.sleep

    def interrupt_once_a_worker_started(seconds):
        if printed:
            raise KeyboardInterrupt
        real_sleep(seconds)

    def keep(*args, **kwargs):
        printed.append(" ".join(map(str, args)))
        real_print(*args, **kwargs)

    monkeypatch.setattr(ci, "print", keep, raising=False)
    monkeypatch.setattr(ci.time, "sleep", interrupt_once_a_worker_started)
    cmd = [sys.executable, "-c", _PRELUDE + _LEAVES_A_GRANDCHILD, str(tmp_path / "ready")]
    with pytest.raises(KeyboardInterrupt):
        ci.run_processes([cmd], budget_s=600, grace_s=1)
    monkeypatch.undo()
    assert _gone(_worker_pid("\n".join(p.removeprefix("[1] ") for p in printed)))


def test_processes_within_the_budget_finish_normally():
    res = ci.run_processes([[sys.executable, "-c", _QUICK], [sys.executable, "-c", "raise SystemExit(3)"]],
                           budget_s=30, grace_s=1)  # fmt: skip
    assert res["stopped"] == [] and res["codes"] == [0, 3] and res["wall"] < 30


@pytest.fixture(autouse=True)
def _fast_tmp_in_tmp_path(monkeypatch, tmp_path):
    """`cmd_fast` makes its processes' tmp root with `tempfile.mkdtemp`; here it goes under the
    test's tmp_path, so a root kept after a (stubbed) failing run does not pile up in /tmp."""
    made = iter(range(1000))

    def mkdtemp(prefix=""):
        path = tmp_path / f"{prefix}{next(made)}"
        path.mkdir()
        return str(path)

    monkeypatch.setattr(ci, "tempfile", types.SimpleNamespace(mkdtemp=mkdtemp))


def _fake_run(outputs, codes, stopped=(), wall=40.0):
    def run_processes(cmds, budget_s, grace_s):
        assert len(cmds) == len(outputs)
        return {"outputs": list(outputs), "codes": list(codes), "seconds": [wall] * len(cmds),
                "wall": wall, "stopped": list(stopped)}  # fmt: skip

    return run_processes


@pytest.fixture
def two_cores(monkeypatch):
    monkeypatch.setattr(ci, "_cpus", lambda: 2)


def test_fast_reports_the_slowest_tests_when_stopped_at_the_budget(monkeypatch, capsys, two_cores):
    monkeypatch.setattr(ci, "run_processes", _fake_run([DURATIONS, "..."], [2, 0], stopped=[1], wall=70.0))
    assert ci.main(["fast"]) == 1
    out = capsys.readouterr().out
    assert "FAIL: over the budget of 60 s; stopped process(es) 1. Slowest tests known:" in out
    assert "  4.05s call     tests/test_a.py::test_slow[x]" in out
    assert "pytest failed" not in out  # the stopped process's exit code is not a test failure


def test_fast_reports_both_an_overrun_and_a_failing_process(monkeypatch, capsys, two_cores):
    monkeypatch.setattr(ci, "run_processes", _fake_run([DURATIONS, "1 failed"], [0, 1], wall=61.0))
    assert ci.main(["fast"]) == 1
    out = capsys.readouterr().out
    assert "took 61.0 s, over its budget of 60 s. Slowest:" in out
    assert "FAIL: pytest failed in process(es) 2" in out


def test_fast_fails_when_one_process_fails(monkeypatch, capsys, two_cores):
    monkeypatch.setattr(ci, "run_processes", _fake_run([DURATIONS, "1 failed"], [0, 1]))
    assert ci.main(["fast"]) == 1
    out = capsys.readouterr().out
    assert "FAIL: pytest failed in process(es) 2" in out and "budget of 60 s." not in out
    assert not out.rstrip().endswith("OK")


def test_fast_passes_within_budget(monkeypatch, capsys, two_cores):
    monkeypatch.setattr(ci, "run_processes", _fake_run([DURATIONS, DURATIONS], [0, 0]))
    assert ci.main(["fast"]) == 0
    assert capsys.readouterr().out.rstrip().endswith("OK")


# --- fast: splitting the suite over processes ----------------------------------------------


def test_test_files_are_every_test_module():
    files = ci._test_files()
    assert files == sorted(p.relative_to(SCRIPT.parents[1]).as_posix()
                           for p in (SCRIPT.parents[1] / "tests").rglob("test_*.py"))  # fmt: skip
    assert "tests/test_chaos.py" in files and "tests/conftest.py" not in files


@pytest.mark.parametrize("jobs", [1, 2, 3])
def test_partition_runs_every_file_exactly_once(jobs):
    files = ci._test_files()
    parts = ci._partition(files, jobs)
    assert len(parts) == jobs
    assert sorted(f for part in parts for f in part) == files


def test_file_seconds_names_only_existing_files():
    assert set(ci.FILE_SECONDS) <= set(ci._test_files())


def test_partition_balances_by_recorded_seconds(monkeypatch):
    files = ["tests/test_a.py", "tests/test_b.py", "tests/test_c.py", "tests/test_d.py"]
    monkeypatch.setattr(ci, "FILE_SECONDS", {"tests/test_a.py": 10.0, "tests/test_b.py": 6.0, "tests/test_c.py": 5.0})
    assert ci._partition(files, 2) == [["tests/test_a.py", "tests/test_d.py"],
                                       ["tests/test_b.py", "tests/test_c.py"]]  # fmt: skip


def test_partition_counts_a_shared_cost_once_per_process(monkeypatch):
    """The table counts a once-per-process cost (a session fixture, a heavy import) in each file
    that pays it, as a fresh process does; `_partition` counts it once per process, so files that
    share it weigh less beside each other and the split evens out the real cost."""
    seconds = {"tests/test_a.py": 10.0, "tests/test_s1.py": 6.0, "tests/test_s2.py": 5.0, "tests/test_b.py": 4.0}
    monkeypatch.setattr(ci, "FILE_SECONDS", seconds)
    monkeypatch.setattr(ci, "SHARED_SECONDS", ())
    # without it: 10 | 6, then 5 to the second (11), then 4 to the first (14 | 11)
    assert ci._partition(sorted(seconds), 2) == [["tests/test_a.py", "tests/test_b.py"],
                                                 ["tests/test_s1.py", "tests/test_s2.py"]]  # fmt: skip
    # sharing 3 s: s2 weighs 2 beside s1 (10 | 8), and b goes to the second too (10 | 12)
    shared = ((3.0, frozenset({"tests/test_s1.py", "tests/test_s2.py"})),)
    monkeypatch.setattr(ci, "SHARED_SECONDS", shared)
    assert ci._partition(sorted(seconds), 2) == [
        ["tests/test_a.py"], ["tests/test_b.py", "tests/test_s1.py", "tests/test_s2.py"]]  # fmt: skip
    assert ci.FILE_SECONDS == seconds  # the table is not changed
    # The choice of process counts the discount, not only the load it adds: s1 11 | a 10, then s2
    # weighs 2 beside s1 (13) against 5 beside a (15), so it joins s1. Choosing by load alone would
    # put it beside a (11 | 15).
    three = {"tests/test_a.py": 10.0, "tests/test_s1.py": 11.0, "tests/test_s2.py": 5.0}
    monkeypatch.setattr(ci, "FILE_SECONDS", three)
    assert ci._partition(sorted(three), 2) == [["tests/test_s1.py", "tests/test_s2.py"], ["tests/test_a.py"]]


def _paying(pattern: re.Pattern) -> set[str]:
    """The test files whose source matches `pattern`, this file left out (it names them)."""
    return {f for f in ci._test_files()
            if f != "tests/test_ci_script.py" and pattern.search((ci.ROOT / f).read_text())}


# How a file is found to pay each shared cost: a search of its source (no collection, which would start
# a pytest). The town run: the session fixture's name, `viz_town_run`, which a test can only reach by
# naming it. The anthropic SDK: a real import of the package, as `import anthropic`, `from anthropic ...`
# or `importorskip("anthropic")` (the real-SDK fixture in test_llm.py, the closed-port tests in
# test_cli.py). conftest.fake_anthropic puts a fake module in its place and costs nothing, so a file using
# only it does not pay. Not found: an import only through a variable (`importorskip(sdk)` with "anthropic"
# as a parameter); test_cli.py and test_llm.py have those beside a direct one.
_TOWN_RUN = re.compile(r"\bviz_town_run\b")
_ANTHROPIC = re.compile(r"^\s*(import anthropic|from anthropic)\b"
                        r"|importorskip\(\s*[\"']anthropic[\"']\s*\)", re.MULTILINE)


def test_shared_seconds_name_exactly_the_files_that_pay_the_cost():
    """Each SHARED_SECONDS group has a positive cost and names exactly the test files that pay it,
    both ways: a listed file that stopped paying it fails, and so does a new file that pays it
    unlisted (the split would overweight its process by the cost)."""
    assert len(ci.SHARED_SECONDS) == 2 and all(cost > 0 for cost, _ in ci.SHARED_SECONDS)
    (_, viz), (_, sdk) = ci.SHARED_SECONDS
    assert viz == _paying(_TOWN_RUN) and len(viz) >= 2
    assert sdk == _paying(_ANTHROPIC) and len(sdk) >= 2


def test_shared_cost_search_finds_each_way_of_paying():
    """The source search behind the test above, on stand-in sources."""
    town, sdk = _TOWN_RUN, _ANTHROPIC
    assert town.search("def test_x(viz_town_run, tmp_path):") and not town.search("viz_town_runs = 1")
    for text in ("import anthropic\n", "    from anthropic import Anthropic\n", 'pytest.importorskip("anthropic")',
                 "anthropic = pytest.importorskip('anthropic')"):
        assert sdk.search(text), text
    for text in ("def test(fake_anthropic):", 'backend: "anthropic"', "import anthropic_tools\n", "# anthropic\n"):
        assert not sdk.search(text), text


def test_partition_spreads_files_that_run_their_own_worker_processes(monkeypatch):
    """Balancing by seconds alone put both multi-process chaos files in one process (Task 9:
    fast --browser 60.8-65.2 s); such files go first, each to the process with the fewest of
    them, and only then is the rest balanced."""
    seconds = {"tests/test_runner_pool.py": 13.5, "tests/test_cli.py": 10.5, "tests/test_viz.py": 9.5,
               "tests/test_pool.py": 8.0, "tests/test_small.py": 1.0}  # fmt: skip
    monkeypatch.setattr(ci, "FILE_SECONDS", seconds)
    monkeypatch.setattr(ci, "PARALLEL_FILES", frozenset({"tests/test_runner_pool.py", "tests/test_pool.py"}))
    parts = ci._partition(sorted(seconds), 2)
    # By seconds alone: 13.5 | 10.5, then 9.5 to the second and 8.0 back to the first, beside
    # the other pool file. Now: 13.5 | 8.0 first, then 10.5, 9.5 and 1.0 balanced around them.
    assert parts == [["tests/test_runner_pool.py", "tests/test_viz.py"],
                     ["tests/test_cli.py", "tests/test_pool.py", "tests/test_small.py"]]  # fmt: skip
    # More of them than processes: none gets two before each has one; the third goes to the
    # less loaded of the two (by seconds alone: 13.5 + 8.0 | 10.5 + 9.5, the pool files paired).
    three = frozenset({"tests/test_runner_pool.py", "tests/test_pool.py", "tests/test_viz.py"})
    monkeypatch.setattr(ci, "PARALLEL_FILES", three)
    assert ci._partition(sorted(seconds), 2) == [["tests/test_cli.py", "tests/test_runner_pool.py"],
                                                 ["tests/test_pool.py", "tests/test_small.py", "tests/test_viz.py"]]  # fmt: skip
    # Three processes: one each (by seconds alone 8.0 joins 9.5, and 10.5 has none).
    assert sorted(len(three & set(p)) for p in ci._partition(sorted(seconds), 3)) == [1, 1, 1]


@pytest.mark.parametrize("include", [False, True])
def test_the_chaos_files_never_share_a_process(monkeypatch, include):
    """The two files that start worker pools land apart, with or without the browser file, with
    the recorded table and with any one entry of it re-measured 2 or 3 times higher or lower (the
    Task 9 situation: one raised entry paired them). Every PARALLEL_FILES entry is a test file."""
    assert {"tests/test_chaos.py", "tests/test_chaos_runner.py"} <= ci.PARALLEL_FILES <= set(ci._test_files())
    files = ci.fast_files(ci._test_files(), include)
    recorded = dict(ci.FILE_SECONDS)
    tables = [recorded] + [{**recorded, f: recorded.get(f, ci.DEFAULT_FILE_SECONDS) * k}
                           for f in files for k in (1 / 3, 1 / 2, 2, 3)]  # fmt: skip
    paired = []
    for table in tables:
        monkeypatch.setattr(ci, "FILE_SECONDS", table)
        parts = ci._partition(files, 2)
        if any("tests/test_chaos.py" in p and "tests/test_chaos_runner.py" in p for p in parts):
            paired.append({f: v for f, v in table.items() if v != recorded.get(f)})
    assert paired == []


def test_partition_weighs_the_whole_browser_file_with_browser_full(monkeypatch):
    """--browser-full runs the whole browser file: the partition weighs it with
    BROWSER_FULL_SECONDS (measured on the whole file), not the smoke subset's FILE_SECONDS."""
    browser = ci.VIZ_BROWSER_FILE
    assert ci.BROWSER_FULL_SECONDS > ci.FILE_SECONDS[browser]
    files = [browser, "tests/test_a.py", "tests/test_b.py"]
    monkeypatch.setattr(ci, "FILE_SECONDS", {browser: 7.0, "tests/test_a.py": 10.0, "tests/test_b.py": 6.0})
    monkeypatch.setattr(ci, "BROWSER_FULL_SECONDS", 20.0)
    monkeypatch.setattr(ci, "BROWSER_CONTENTION_S", 0.0)  # its own test below
    # smoke: 10 | 7 + 6; whole file: 20 | 10 + 6
    assert ci._partition(files, 2) == [["tests/test_a.py"], ["tests/test_b.py", browser]]
    assert ci._partition(files, 2, full=True) == [[browser], ["tests/test_a.py", "tests/test_b.py"]]


def test_partition_adds_the_browser_contention_allowance_to_the_smoke_subset(monkeypatch):
    """The split weighs the browser smoke subset at its measured seconds plus
    BROWSER_CONTENTION_S, 2.0 s, for the browser process ending 3.2-5.0 s after the other in the
    H4 tree's fast --browser runs (15 runs, median 4.0; likely Chromium using more than its
    process's core). 2.0 is fitted: the observed skew moved by about twice the split's table
    difference, and with 2.0 the processes ended within 0.8 s (4.0 overshot: 2.5-4.6 s the other
    way). Re-measuring FILE_SECONDS means re-fitting it. The table itself stays as measured; the
    whole file (--browser-full) gets no allowance."""
    assert ci.BROWSER_CONTENTION_S == 2.0
    browser = ci.VIZ_BROWSER_FILE
    files = [browser, "tests/test_a.py", "tests/test_b.py"]
    monkeypatch.setattr(ci, "FILE_SECONDS", {browser: 9.0, "tests/test_a.py": 10.0, "tests/test_b.py": 6.0})
    monkeypatch.setattr(ci, "BROWSER_FULL_SECONDS", 20.0)
    # smoke: 9 + 2 = 11 | 10 + 6 (without the allowance: 10 | 9 + 6)
    assert ci._partition(files, 2) == [[browser], ["tests/test_a.py", "tests/test_b.py"]]
    assert ci.FILE_SECONDS[browser] == 9.0  # the table is not changed
    # whole file: 20 + 0 | 10 + 6, the same as without the allowance
    assert ci._partition(files, 2, full=True) == [[browser], ["tests/test_a.py", "tests/test_b.py"]]
    monkeypatch.setattr(ci, "BROWSER_FULL_SECONDS", 9.0)  # 10 | 9 + 6; with 2 more it would be 11 | 10 + 6
    assert ci._partition(files, 2, full=True) == [["tests/test_a.py"], ["tests/test_b.py", browser]]
    monkeypatch.setattr(ci, "BROWSER_CONTENTION_S", 0.0)
    assert ci._partition(files, 2) == [["tests/test_a.py"], ["tests/test_b.py", browser]]


@pytest.mark.parametrize(("flag", "full"), [("--browser", False), ("--browser-full", True)])
def test_fast_partitions_with_the_whole_file_weight_only_for_browser_full(monkeypatch, capsys, two_cores, flag, full):
    seen = []
    real = ci._partition
    monkeypatch.setattr(ci, "_partition", lambda files, jobs, full=False: seen.append(full) or real(files, jobs, full=full))
    monkeypatch.setattr(ci, "run_processes", _fake_run([DURATIONS, DURATIONS], [0, 0]))
    assert ci.main(["fast", flag]) == 0
    assert seen == [full]


def test_deep_runs_at_least_two_workers_and_passes_the_scenario_timeout(monkeypatch, tmp_path, capsys):
    seen = []
    monkeypatch.setattr(ci, "_cpus", lambda: 1)
    monkeypatch.setattr(ci.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    assert ci.main(["deep", "--seed", "5", "--out", str(tmp_path), "--scenario-timeout", "90"]) == 0
    assert ci.main(["deep", "--seed", "5", "--out", str(tmp_path), "--workers", "1"]) == 0
    timed, untimed = [cmd for cmd in seen if "chaos" in cmd]
    assert timed[timed.index("--workers") + 1] == "2"  # auto on one core: still a worker process
    assert timed[timed.index("--scenario-timeout") + 1] == "90"
    assert untimed[untimed.index("--workers") + 1] == "1" and "--scenario-timeout" not in untimed
    assert "--workers 2 --scenario-timeout 90 --seed 5 --out" in capsys.readouterr().out


def test_deep_rejects_a_scenario_timeout_that_is_not_positive():
    with pytest.raises(SystemExit):
        ci.main(["deep", "--scenario-timeout", "0"])


@pytest.mark.parametrize("option", [["--budget-minutes", "inf"], ["--budget-minutes", "nan"],
                                    ["--scenario-timeout", "inf"], ["--scenario-timeout", "nan"],
                                    ["--scenario-timeout", "1e300"]])  # fmt: skip
def test_deep_refuses_non_finite_or_out_of_range_times(monkeypatch, option, capsys):
    """inf would let the deep tier run forever (CodeAnt #29, 3); NaN and a timeout past the
    watchdog's range fail later, in chaos run. They are refused before anything runs."""
    monkeypatch.setattr(ci.subprocess, "run", lambda cmd, **kw: pytest.fail(f"ran {cmd}"))
    with pytest.raises(SystemExit) as e:
        ci.main(["deep", *option])
    assert e.value.code == 2 and option[0] in capsys.readouterr().err


def test_deep_refuses_a_scenario_timeout_with_one_worker_however_it_is_written(monkeypatch, capsys):
    """`--workers 01` is one worker too (CodeAnt #29, 4)."""
    monkeypatch.setattr(ci.subprocess, "run", lambda cmd, **kw: pytest.fail(f"ran {cmd}"))
    with pytest.raises(SystemExit):
        ci.main(["deep", "--workers", "01", "--scenario-timeout", "60"])
    assert "--scenario-timeout needs --workers auto or 2 or more" in capsys.readouterr().err


@pytest.mark.parametrize(("option", "why"), [(["--budget-minutes", "1e300"], "would never stop"),
                                             (["--budget-minutes", "10080.5"], "would never stop"),
                                             (["--scenario-timeout", "1e300"], "faulthandler watchdog")])  # fmt: skip
def test_deep_refuses_times_past_their_caps_and_says_why(monkeypatch, option, why, capsys):
    monkeypatch.setattr(ci.subprocess, "run", lambda cmd, **kw: pytest.fail(f"ran {cmd}"))
    with pytest.raises(SystemExit) as e:
        ci.main(["deep", *option])
    err = " ".join(capsys.readouterr().err.split())
    assert e.value.code == 2 and option[0] in err and why in err


def test_deep_and_chaos_run_share_the_longest_budget_and_why_the_caps_exist():
    from llm_island import chaos

    assert ci.MAX_BUDGET_MINUTES == chaos.MAX_BUDGET_MINUTES
    assert (ci.BUDGET_CAP_WHY, ci.TIMEOUT_CAP_WHY) == (chaos.BUDGET_CAP_WHY, chaos.TIMEOUT_CAP_WHY)


def test_deep_and_chaos_run_share_the_longest_scenario_timeout():
    from llm_island.chaos.runner import MAX_SCENARIO_TIMEOUT_S

    assert ci.MAX_SCENARIO_TIMEOUT_S == MAX_SCENARIO_TIMEOUT_S


def test_deep_refuses_a_scenario_timeout_with_one_worker(capsys):
    with pytest.raises(SystemExit):
        ci.main(["deep", "--workers", "1", "--scenario-timeout", "60"])
    assert "--scenario-timeout needs --workers auto or 2 or more" in capsys.readouterr().err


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
                          capture_output=True, text=True, check=False)  # fmt: skip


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


@pytest.mark.parametrize("rel", ["tests/test_viz_browser.py", "tests/viz_drive.js", "tests/viz_support.py",
                                 "tests/viz_constants.py", "tests/conftest.py", "tests/fixtures/viz_town.yaml"])
def test_should_deep_counts_the_viz_test_paths(repo, rel):
    """Most browser tests run only in deep, so a change to them (or to their driver, support,
    conftest or fixtures) alone must make a scheduled deep run happen."""
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("changed\n")
    _commit(repo, f"change {rel}")
    r = _run(repo, "should-deep", "--since", "7d")
    assert r.returncode == 0 and r.stdout.startswith("yes:"), r.stdout + r.stderr


@pytest.mark.parametrize("rel", ["docs/notes.md", "README.md", "tests/test_x.py", "tests/fixtures/smoke.yaml"])
def test_should_deep_ignores_other_paths(repo, rel):
    (repo / rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel).write_text("v2\n")
    _commit(repo, f"change {rel}")
    r = _run(repo, "should-deep", "--since", "7d")
    assert r.returncode == 1, r.stdout + r.stderr


@pytest.mark.parametrize(("rel", "expected"), [("src/pkg.py", 0), ("docs/notes.md", 1)])
def test_should_deep_counts_an_old_branch_merged_inside_the_window(repo, rel, expected):
    """A --no-ff merge today of a branch whose commits are 10 days old is a change today."""
    _git(repo, "checkout", "-q", "-b", "feat")
    (repo / rel).write_text("v2\n")
    _commit(repo, f"change {rel}", days_ago=10)
    _git(repo, "checkout", "-q", "-")
    (repo / "README.md").write_text("v2\n")  # the default branch moved on meanwhile
    _commit(repo, "readme", days_ago=9)
    _git(repo, "merge", "--no-ff", "-q", "-m", "merge feat", "feat")
    r = _run(repo, "should-deep", "--since", "7d")
    assert r.returncode == expected, r.stdout + r.stderr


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


def test_changed_counts_an_untracked_code_file(repo):
    (repo / "src" / "new_module.py").write_text("x = 1\n")  # never added to git
    r = _run(repo, "changed", "--base", "HEAD")
    assert (r.returncode, r.stdout) == (0, "yes\n")


def test_changed_ignores_an_untracked_docs_file(repo):
    (repo / "docs" / "new.md").write_text("x\n")
    r = _run(repo, "changed", "--base", "HEAD")
    assert (r.returncode, r.stdout) == (0, "no\n")


def test_changed_assumes_yes_for_an_unknown_ref(repo):
    r = _run(repo, "changed", "--base", "no-such-ref")
    assert (r.returncode, r.stdout) == (0, "yes\n") and "assuming a change" in r.stderr


def test_no_github_actions_workflows():
    """The project does not use GitHub Actions: no workflow may be added (scripts/ci is run locally)."""
    workflows = Path(__file__).resolve().parents[1] / ".github" / "workflows"
    assert not workflows.exists() or not any(workflows.iterdir())


# --- browser-test tiering ------------------------------------------------------------------


def _load_ci_at(script: Path):
    """scripts/ci loaded from `script`, so its ROOT is that copy's repository. No bytecode is
    written (it would be an untracked file in that repository)."""
    loader = importlib.machinery.SourceFileLoader("scripts_ci_copy", str(script))
    spec = importlib.util.spec_from_loader("scripts_ci_copy", loader)
    module = importlib.util.module_from_spec(spec)
    saved, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = saved
    return module


def test_changed_files_matches_cmd_changed(repo, capsys):
    copy = _load_ci_at(repo / "scripts" / "ci")
    assert copy._changed_files(None) == [] == copy._changed_files("HEAD")
    assert _run(repo, "changed", "--base", "HEAD").stdout == "no\n"
    (repo / "src" / "pkg.py").write_text("v2\n")
    (repo / "src" / "new_module.py").write_text("x = 1\n")  # untracked
    (repo / "docs" / "notes.md").write_text("v2\n")  # not a code path
    assert copy._changed_files("HEAD") == ["src/new_module.py", "src/pkg.py"] == copy._changed_files(None)
    assert _run(repo, "changed", "--base", "HEAD").stdout == "yes\n"
    assert copy._changed_files("no-such-ref") is None
    assert "assuming a change" in capsys.readouterr().err


def test_include_browser(monkeypatch):
    def changed(files):
        monkeypatch.setattr(ci, "_changed_files", lambda base: files)

    changed(["src/llm_island/cli.py"])
    assert ci.include_browser("HEAD", force=True) is True
    for files in (["src/llm_island/viz/x.js"], ["tests/test_viz_build.py"], ["tests/viz_support.py"],
                  ["tests/viz_constants.py"], ["tests/conftest.py"], ["tests/fixtures/viz_town.yaml"], ["tests/fixtures/viz_hostile.yaml"],
                  ["README.md", "src/llm_island/viz/app/scene.js"]):  # fmt: skip
        changed(files)
        assert ci.include_browser("HEAD", force=False) is True, files
    for files in (["src/llm_island/cli.py"], ["README.md"], [], ["src/llm_island/vizier.py"],
                  ["tests/fixtures/smoke.yaml"], ["tests/chaos/conftest.py"]):
        changed(files)
        assert ci.include_browser("HEAD", force=False) is False, files
    changed(None)  # git failed: when in doubt, run
    assert ci.include_browser("HEAD", force=False) is True


def test_fast_files_drops_browser_file_unless_included():
    files = ["tests/test_a.py", ci.VIZ_BROWSER_FILE, "tests/test_viz_build.py"]
    assert ci.fast_files(files, include=False) == ["tests/test_a.py", "tests/test_viz_build.py"]
    assert ci.fast_files(files, include=True) == files
    assert ci.VIZ_BROWSER_FILE == "tests/test_viz_browser.py" and ci.VIZ_BROWSER_FILE in ci._test_files()


def _capture_run(seen):
    def run_processes(cmds, budget_s, grace_s):
        seen.extend(cmds)
        return {"outputs": ["1 passed"] * len(cmds), "codes": [0] * len(cmds), "seconds": [1.0] * len(cmds),
                "wall": 1.0, "stopped": []}  # fmt: skip

    return run_processes


def test_fast_skips_browser_tests_for_unrelated_changes(monkeypatch, capsys, two_cores):
    seen = []
    monkeypatch.setattr(ci, "_changed_files", lambda base: ["README.md", "src/llm_island/cli.py"])
    monkeypatch.setattr(ci, "run_processes", _capture_run(seen))
    assert ci.main(["fast", "--base", "origin/staging"]) == 0
    assert len(seen) == 2 and not any(ci.VIZ_BROWSER_FILE in cmd for cmd in seen)
    assert "tests/test_viz_build.py" in [arg for cmd in seen for arg in cmd]
    assert "browser tests: skipped (no viz path changed; use --browser or --browser-full to force)" in capsys.readouterr().out


def test_fast_runs_browser_tests_when_viz_changed(monkeypatch, capsys, two_cores):
    bases, seen = [], []
    monkeypatch.setattr(ci, "_changed_files", lambda base: bases.append(base) or ["src/llm_island/viz/app/scene.js"])
    monkeypatch.setattr(ci, "run_processes", _capture_run(seen))
    assert ci.main(["fast", "--base", "abc123"]) == 0
    assert bases == ["abc123"]
    assert sum(cmd.count(ci.VIZ_BROWSER_FILE) for cmd in seen) == 1
    out = capsys.readouterr().out
    assert "browser tests: included, smoke subset (" in out and "src/llm_island/viz/app/scene.js" in out
    monkeypatch.setattr(ci, "_changed_files", lambda base: ["README.md"])
    seen.clear()
    assert ci.main(["fast", "--browser"]) == 0
    assert sum(cmd.count(ci.VIZ_BROWSER_FILE) for cmd in seen) == 1
    assert "browser tests: included, smoke subset (--browser)" in capsys.readouterr().out


def _basetemps(cmd):
    """The `--basetemp` directories a pytest command names."""
    return [Path(arg.removeprefix("--basetemp=")) for arg in cmd if arg.startswith("--basetemp=")]


@pytest.mark.parametrize("cores", [1, 2])
def test_fast_gives_each_process_its_own_basetemp(monkeypatch, cores):
    """Pytest processes sharing the default tmp root race in its cleanup (a PytestWarning from
    rm_rf in the fast --browser log): each process gets a --basetemp of its own, apart from the
    others', in a directory that exists while they run and is removed afterwards."""
    seen, roots_during = [], []

    def run_processes(cmds, budget_s, grace_s):
        roots_during.extend(t.parent.is_dir() for cmd in cmds for t in _basetemps(cmd))
        return _capture_run(seen)(cmds, budget_s, grace_s)

    monkeypatch.setattr(ci, "_cpus", lambda: cores)
    monkeypatch.setattr(ci, "_changed_files", lambda base: ["docs/x.md"])
    monkeypatch.setattr(ci, "run_processes", run_processes)
    assert ci.main(["fast", "--browser"]) == 0
    temps = [_basetemps(cmd) for cmd in seen]
    assert len(seen) == cores and all(len(t) == 1 for t in temps), seen
    temps = [t for [t] in temps]
    assert len(set(temps)) == cores
    assert not any(a != b and (a.is_relative_to(b) or b.is_relative_to(a)) for a in temps for b in temps)
    assert roots_during == [True] * cores
    assert not any(t.parent.exists() for t in temps)  # removed after the run


@pytest.mark.parametrize("cores", [1, 2])
def test_fast_command_line_carries_the_tmp_retention_ini_key(monkeypatch, pytestconfig, cores):
    """Every fast-tier pytest command carries `-o tmp_path_retention_policy=failed`, so each
    process deletes a test's tmp_path at its teardown unless its call failed, as it goes, not all
    at the end (Task H4); and tmp_path_retention_policy is an ini key this pytest knows."""
    seen = []
    monkeypatch.setattr(ci, "_cpus", lambda: cores)
    monkeypatch.setattr(ci, "_changed_files", lambda base: ["docs/x.md"])
    monkeypatch.setattr(ci, "run_processes", _capture_run(seen))
    assert ci.main(["fast"]) == 0
    assert len(seen) == cores
    assert ci.TMP_RETENTION == "tmp_path_retention_policy=failed"
    for cmd in seen:
        assert any(cmd[k:k + 2] == ["-o", ci.TMP_RETENTION] for k in range(len(cmd) - 1)), cmd
    key = ci.TMP_RETENTION.split("=")[0]
    assert pytestconfig.getini(key) in {"all", "failed", "none"}  # getini raises on an unknown key


def _tmp_roots(cmds):
    """The one directory that holds every `--basetemp` of the commands."""
    (root,) = {t.parent for cmd in cmds for t in _basetemps(cmd)}
    return root


def test_fast_counts_the_tmp_cleanup_in_its_budget(monkeypatch, capsys, two_cores):
    """The tmp roots are removed inside the timed window: a slow cleanup after processes that
    passed well within the budget pushes the printed wall-clock over it, and the run fails."""
    seen, events = [], []
    real_rmtree = ci.shutil.rmtree

    def run_processes(cmds, budget_s, grace_s):
        events.append("run")
        seen.extend(cmds)
        return {"outputs": ["1 passed"] * len(cmds), "codes": [0] * len(cmds), "seconds": [0.0] * len(cmds),
                "wall": 0.0, "stopped": []}  # fmt: skip

    def slow_rmtree(path, **kw):
        events.append("rmtree")
        time.sleep(0.2)
        real_rmtree(path, **kw)

    monkeypatch.setattr(ci, "FAST_BUDGET_S", 0.1)
    monkeypatch.setattr(ci, "run_processes", run_processes)
    monkeypatch.setattr(ci.shutil, "rmtree", slow_rmtree)
    monkeypatch.setattr(ci, "_changed_files", lambda base: ["docs/x.md"])
    assert ci.main(["fast"]) == 1
    out = capsys.readouterr().out
    assert events == ["run", "rmtree"] and not _tmp_roots(seen).exists()
    wall = float(out.split("===== fast tier: ")[1].split(" s wall-clock")[0])
    assert wall >= 0.2  # the processes (stubbed) took no time: the cleanup is what is counted
    assert f"FAIL: the fast tier took {wall:.1f} s, over its budget of 0.1 s." in out


@pytest.mark.parametrize("codes, stopped", [([0, 1], []), ([2, 0], [1])])
def test_fast_keeps_the_tmp_root_of_a_failing_run(monkeypatch, capsys, two_cores, codes, stopped):
    seen = []

    def run_processes(cmds, budget_s, grace_s):
        seen.extend(cmds)
        return _fake_run(["1 failed", "1 passed"], codes, stopped=stopped, wall=1.0)(cmds, budget_s, grace_s)

    monkeypatch.setattr(ci, "run_processes", run_processes)
    monkeypatch.setattr(ci, "_changed_files", lambda base: ["docs/x.md"])
    assert ci.main(["fast"]) == 1
    root = _tmp_roots(seen)
    assert root.is_dir()
    assert f"tmp files kept in {root} (each process's --basetemp; delete it when done)" in capsys.readouterr().out


def _marker_args(cmd):
    """The `-m` expression of a pytest command, or None."""
    rest = cmd[3:]  # after `python -m pytest`
    return rest[rest.index("-m") + 1] if "-m" in rest else None


def test_fast_selects_the_smoke_subset_only_for_the_browser_part(monkeypatch, capsys, two_cores):
    seen = []
    monkeypatch.setattr(ci, "_changed_files", lambda base: ["README.md"])
    monkeypatch.setattr(ci, "run_processes", _capture_run(seen))
    assert ci.main(["fast"]) == 0  # no browser tests: no marker selection at all
    assert all(_marker_args(cmd) is None for cmd in seen)
    for argv in (["fast", "--browser"], ["fast", "--browser-full"]):
        seen.clear()
        assert ci.main(argv) == 0
        assert sum(cmd.count(ci.VIZ_BROWSER_FILE) for cmd in seen) == 1, argv  # --browser-full implies it
    out = capsys.readouterr().out
    assert "included, smoke subset (--browser)" in out and "included, full file (--browser-full)" in out
    seen.clear()
    assert ci.main(["fast", "--browser"]) == 0
    expr = {_marker_args(cmd) for cmd in seen}
    # every process gets the same expression, which keeps all tests that are not browser tests
    assert expr == {ci.SMOKE_SELECT} == {f"{ci.SMOKE_MARK} or not {ci.BROWSER_MARK}"}
    seen.clear()
    assert ci.main(["fast", "--browser-full"]) == 0
    assert {_marker_args(cmd) for cmd in seen} == {None}  # the whole file, unfiltered


def test_fast_single_process_selects_smoke_subset(monkeypatch, one_core):
    seen = []
    monkeypatch.setattr(ci, "_changed_files", lambda base: ["docs/x.md"])
    monkeypatch.setattr(ci, "run_processes", _capture_run(seen))
    assert ci.main(["fast", "--browser"]) == 0
    assert _marker_args(seen[0]) == ci.SMOKE_SELECT
    seen.clear()
    assert ci.main(["fast", "--browser-full"]) == 0
    assert _marker_args(seen[0]) is None


def _browser_tests():
    """(all test names, smoke test names, module-wide markers) of the browser file, read from its
    source (no collection: starting a pytest to collect costs about 8 s of the fast tier)."""
    tree = ast.parse((ci.ROOT / ci.VIZ_BROWSER_FILE).read_text())

    def marks(node):
        return {ast.unparse(d) for d in node.decorator_list}

    tests = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    smoke = {n.name for n in tests if f"pytest.mark.{ci.SMOKE_MARK}" in marks(n)}
    module = {ast.unparse(n.value) for n in tree.body if isinstance(n, ast.Assign)
              and any(getattr(t, "id", "") == "pytestmark" for t in n.targets)}  # fmt: skip
    return {n.name for n in tests}, smoke, module


def test_browser_smoke_subset_is_deliberate():
    """New browser tests are full-tier unless someone marks them browser_smoke on purpose: the
    smoke subset must keep the availability gate and the page-load test. Only top-level `def`s
    with a direct `@pytest.mark.browser_smoke` decorator count (no lists, aliases or classes)."""
    every, smoke, module = _browser_tests()
    assert smoke, "the browser smoke subset is empty"
    assert {"test_browser_available_when_required", "test_page_loads_clean"} <= smoke
    assert smoke < every, "deep runs more than the smoke subset"
    # the fast tier's -m expression keeps everything that is not a browser test: that needs the
    # module-wide marker on this file, and the markers registered (strict markers)
    assert module == {f"pytest.mark.{ci.BROWSER_MARK}"}
    registered = (ci.ROOT / "pyproject.toml").read_text()
    assert f'"{ci.BROWSER_MARK}:' in registered and f'"{ci.SMOKE_MARK}:' in registered


def test_deep_does_not_filter_the_browser_tests(monkeypatch, tmp_path):
    calls = []
    _fake_deep(monkeypatch, 0, 0, calls)
    assert ci.main(["deep", "--out", str(tmp_path / "o")]) == 0
    browser_cmd = calls[1][0]
    assert browser_cmd == [sys.executable, "-m", "pytest", "-q", ci.VIZ_BROWSER_FILE]
    assert _marker_args(browser_cmd) is None and "--browser-full" not in browser_cmd


@pytest.fixture
def one_core(monkeypatch):
    monkeypatch.setattr(ci, "_cpus", lambda: 1)


def test_fast_single_process_ignores_browser_file(monkeypatch, one_core):
    seen = []
    monkeypatch.setattr(ci, "_changed_files", lambda base: ["docs/x.md"])
    monkeypatch.setattr(ci, "run_processes", _capture_run(seen))
    assert ci.main(["fast"]) == 0
    assert len(seen) == 1 and f"--ignore={ci.VIZ_BROWSER_FILE}" in seen[0]
    seen.clear()
    assert ci.main(["fast", "--browser"]) == 0
    assert len(seen) == 1 and not any(arg.startswith("--ignore") for arg in seen[0])


def _fake_deep(monkeypatch, chaos_code, browser_code, calls):
    def run(cmd, **kw):
        calls.append((cmd, kw))
        code = browser_code if ci.VIZ_BROWSER_FILE in cmd else chaos_code
        return subprocess.CompletedProcess(cmd, code)

    monkeypatch.setattr(ci.subprocess, "run", run)


@pytest.mark.parametrize(("chaos_code", "browser_code", "expected"), [(0, 0, 0), (1, 0, 1), (0, 1, 1), (3, 1, 3)])
def test_deep_runs_browser_tests_after_chaos(monkeypatch, tmp_path, chaos_code, browser_code, expected):
    calls = []
    _fake_deep(monkeypatch, chaos_code, browser_code, calls)
    assert ci.main(["deep", "--seed", "5", "--out", str(tmp_path)]) == expected
    assert len(calls) == 2  # the browser tests run even after a failing chaos run
    (chaos_cmd, _), (browser_cmd, browser_kw) = calls
    assert "chaos" in chaos_cmd
    assert browser_cmd == [sys.executable, "-m", "pytest", "-q", ci.VIZ_BROWSER_FILE]
    assert browser_kw["cwd"] == ci.ROOT


@pytest.mark.parametrize("caller", [None, "0"])
def test_deep_requires_browser(monkeypatch, tmp_path, caller):
    if caller is None:
        monkeypatch.delenv("VIZ_REQUIRE_BROWSER", raising=False)
    else:
        monkeypatch.setenv("VIZ_REQUIRE_BROWSER", caller)
    calls, browser_runs = [], []
    real_run = subprocess.run
    no_node = tmp_path / "empty-bin"
    no_node.mkdir()

    def run(cmd, **kw):
        calls.append((cmd, kw))
        if ci.VIZ_BROWSER_FILE not in cmd:
            return subprocess.CompletedProcess(cmd, 0)  # the chaos run passes
        if caller is None:  # the environment is checked below; one real run (caller "0") is enough
            return subprocess.CompletedProcess(cmd, 0)
        # The real browser run, on a PATH without node, so browser_available() is False there;
        # only the availability test, to keep this cheap.
        env = {**kw["env"], "PATH": str(no_node)}
        result = real_run([*cmd, "-p", "no:cacheprovider", "-k", "test_browser_available_when_required"],
                          cwd=kw.get("cwd"), env=env, capture_output=True, text=True, check=False)  # fmt: skip
        browser_runs.append(result)
        return result

    monkeypatch.setattr(ci.subprocess, "run", run)
    code = ci.main(["deep", "--seed", "5", "--out", str(tmp_path / "out")])
    ((_cmd, kw),) = [c for c in calls if ci.VIZ_BROWSER_FILE in c[0]]
    assert kw["env"]["VIZ_REQUIRE_BROWSER"] == "1"
    if caller is None:
        return
    assert code == 1  # the browser run failed, so deep fails though the chaos run passed
    (result,) = browser_runs
    assert "1 failed" in result.stdout and "skipped" not in result.stdout, result.stdout + result.stderr
    assert "test_browser_available_when_required" in result.stdout


def test_a_node_id_over_200_characters_fails_collection():
    """tests/conftest.py fails collection if a node id is over MAX_NODE_ID characters, naming it."""
    import conftest

    items = [types.SimpleNamespace(nodeid="tests/test_x.py::test_y[" + "[" * 175 + "]")]
    assert len(items[0].nodeid) == conftest.MAX_NODE_ID == 200
    conftest.pytest_collection_modifyitems(items)  # passes
    items.append(types.SimpleNamespace(nodeid=items[0].nodeid + "]"))
    with pytest.raises(pytest.UsageError, match=r"(?s)over 200 characters.*\n  tests/test_x\.py::test_y\[{127}\.\.\. "
                                                r"\(201 characters\)$"):
        conftest.pytest_collection_modifyitems(items)


LONG_IDS = """
import pytest

LONG = "x" * 200


@pytest.mark.skip(reason="a skip mark")
@pytest.mark.parametrize("v", [LONG])
def test_skipped(v):
    pass


@pytest.mark.slow
@pytest.mark.parametrize("v", [LONG])
def test_deselected_by_mark(v):
    pass


@pytest.mark.parametrize("v", [LONG])
def test_deselected_by_keyword(v):
    pass


@pytest.mark.parametrize("v", [LONG], ids=["short"])
def test_short(v):
    pass
"""


def test_a_skip_mark_or_deselection_hides_no_long_node_id(tmp_path):
    """The check runs before -m and -k deselect, and skip marks apply only later, at setup: a run of
    only test_short still fails on the three long ids it does not run."""
    shutil.copy(Path(__file__).parent / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    slow: deselected below\n")
    (tmp_path / "test_long_ids.py").write_text(LONG_IDS)
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-m", "not slow",
                        "-k", "not by_keyword", str(tmp_path)],
                       cwd=tmp_path, check=False, capture_output=True, text=True, timeout=60)
    assert r.returncode == pytest.ExitCode.USAGE_ERROR, r.stdout + r.stderr
    assert "node ids over 200 characters" in r.stderr and "passed" not in r.stdout
    for name in ("test_skipped", "test_deselected_by_mark", "test_deselected_by_keyword"):
        assert f"\n  test_long_ids.py::{name}[xxx" in r.stderr, r.stderr
    assert "test_short" not in r.stderr
