"""Stand-ins for `runner.run_one` in spawned pool workers, for tests/test_chaos_runner.py.

A monkeypatch in the test process does not reach a spawned worker, but `run_one` is pickled by
reference when a scenario is submitted: a test that sets `runner.run_one` to one of these has
each worker import this module and call it, under the real watchdog (`worker.run_watched`).
They import nothing heavy, so the workers start quickly, and return a stand-in result with
the fields the batch report reads. Markers in the batch's output directory order the seeds
across workers.
"""

from __future__ import annotations

import faulthandler
import os
import signal
import time
from pathlib import Path
from types import SimpleNamespace

from llm_island.chaos.worker import read_hang

WAIT_S = 10.0  # the most a stand-in waits for another worker


def _result(seed: int):
    result = SimpleNamespace(scenario_id=f"stub-{seed}", violations=[], modes_seen={}, invariants_run=[],
                             seconds=0.0, checks={})  # fmt: skip
    return result, [], []


def _wait_for(path: Path) -> None:
    deadline = time.monotonic() + WAIT_S
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)


def dies_on_seed_1(seed: int, tier: str, out: Path):
    """Seed 1's worker exits abruptly. Seed 0 is still running then (it waits for seed 1 to
    start, then for longer than the death takes to notice), so the pool loses both."""
    started = Path(out) / "seed-1-started"
    if seed == 1:
        started.touch()
        os._exit(3)
    if seed == 0:
        _wait_for(started)
        time.sleep(0.5)
    return _result(seed)


def hangs_on_seed_0(seed: int, tier: str, out: Path):
    """Seed 0 hangs until its watchdog stops it. Seed 1 is running then, with no watchdog of
    its own, so it is lost only because the pool broke; run again, it returns at once."""
    started = Path(out) / "seed-1-started"
    if seed == 0:
        _wait_for(started)
        time.sleep(3600)
    if seed == 1 and not read_hang(Path(out), tier, 0):  # seed 0 has not timed out yet
        faulthandler.cancel_dump_traceback_later()
        started.touch()
        time.sleep(WAIT_S)  # until the broken pool's workers are terminated
        (Path(out) / "seed-1-was-not-stopped").touch()
    return _result(seed)


def _count_run(out: Path, seed: int) -> int:
    """Record one more run of `seed` in this batch; returns how many runs that makes."""
    runs = Path(out) / f"seed-{seed}-runs"
    with runs.open("a", encoding="utf-8") as fh:
        fh.write("x")
    return len(runs.read_text(encoding="utf-8"))


def seed_0_dies_every_time(seed: int, tier: str, out: Path):
    """Seed 0's worker exits abruptly each time seed 0 runs."""
    if seed == 0:
        _count_run(out, seed)
        os._exit(3)
    return _result(seed)


def seed_0_dies_the_first_time(seed: int, tier: str, out: Path):
    """Seed 0's worker exits abruptly the first time only, as if killed from outside."""
    if seed == 0 and _count_run(out, seed) == 1:
        os._exit(3)
    return _result(seed)


def seed_0_freezes_and_seed_1_once(seed: int, tier: str, out: Path):
    """Seed 0's worker stops itself (SIGSTOP, so its own watchdog cannot fire either) each time
    seed 0 runs; seed 1's does the first time only."""
    if seed in (0, 1):
        runs = _count_run(out, seed)
        if seed == 0 or runs == 1:
            os.kill(os.getpid(), signal.SIGSTOP)
    return _result(seed)


def seed_0_sleeps(seed: int, tier: str, out: Path):
    """Seed 0 writes its worker's pid and sleeps for an hour; other seeds return once it has."""
    pid = Path(out) / "seed-0-pid"
    if seed == 0:
        tmp = pid.with_suffix(".tmp")
        tmp.write_text(str(os.getpid()), encoding="utf-8")
        tmp.replace(pid)  # whole, never half written
        time.sleep(3600)
    _wait_for(pid)
    return _result(seed)


def exit_at_once() -> int:
    """A warm-up task whose worker exits, so the pool cannot start."""
    os._exit(3)


def sleep_an_hour() -> int:
    """A warm-up task that does not finish, so a pool start can be interrupted while it waits."""
    time.sleep(3600)
    return os.getpid()
