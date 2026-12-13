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
