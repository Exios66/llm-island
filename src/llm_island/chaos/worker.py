"""What a chaos batch's worker process runs: one scenario under a watchdog.

Kept apart from `runner`, and importing nothing heavy, so that this part of a worker loads in
milliseconds; the scenario function it is given brings in what it needs (`runner.run_one`
imports the whole harness). `runner._run_pool` submits `run_watched` and reads `hang_file`.
"""

from __future__ import annotations

import faulthandler
from collections.abc import Callable
from pathlib import Path


def hang_file(out: Path, tier: str, seed: int) -> Path:
    """Where the watchdog writes the stacks of a scenario it stops (see `run_watched`)."""
    return Path(out) / "work" / f"{tier}-{seed}.hang"


def read_hang(out: Path, tier: str, seed: int) -> str:
    """The stacks `run_watched` wrote for this scenario, or "" if it was not stopped."""
    try:
        return hang_file(out, tier, seed).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def run_watched(run: Callable, seed: int, tier: str, out: str, timeout: float):
    """`run(seed, tier, Path(out))` in this worker process, stopped after `timeout` seconds.

    faulthandler's watchdog thread, which does not need the GIL and so also fires inside a C
    call that holds it, writes every thread's stack to `hang_file` and exits the process when
    the scenario outlasts `timeout`. The pool then breaks, and the batch reads the file to tell
    this seed's timeout from a crash.
    """
    hang = hang_file(Path(out), tier, seed)
    hang.parent.mkdir(parents=True, exist_ok=True)
    with hang.open("w", encoding="utf-8") as fh:
        faulthandler.dump_traceback_later(timeout, exit=True, file=fh)
        try:
            return run(seed, tier, Path(out))
        finally:
            faulthandler.cancel_dump_traceback_later()
