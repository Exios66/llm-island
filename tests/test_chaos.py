"""The fast chaos tier: the regression corpus replay and a fixed-seed sample batch.

Both run on every `scripts/ci fast`; their cost is part of its 60 s budget (spec §7, §10.7).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_island.chaos import MODES
from llm_island.chaos.invariants import INVARIANT_IDS
from llm_island.chaos.runner import CORPUS_DIR, escape, format_report, replay, run_batch

# Fast seeds 0..42. Every chaos mode and every invariant is hit by seed 7 (seed 3 hits every
# invariant but concurrency); locality is exercised on seeds 3, 7, 13, 17 and 21; the resources
# cap check is reached on seeds 37 and 42 (the only fast seeds below 100 where it is); seeds 176
# and 270 (outside the range) are avoided. Cost and headroom are recorded in scripts/ci.
FAST_SEED = 0
FAST_N = 43

pytestmark = pytest.mark.chaos_fast


def test_regression_corpus(tmp_path):
    """Every promoted regression file replays without a violation (none fail; none skipped)."""
    files = sorted(Path(CORPUS_DIR).glob("*.json"))
    failed = [(p, v) for p, v in replay(files, tmp_path) if v]
    assert not failed, "\n".join(
        f"{p.name}: {escape(f'{v.invariant}: {v.detail}')}" for p, vs in failed for v in vs)  # fmt: skip


def test_fast_sample(tmp_path):
    """A fixed-seed fast batch is ok: no violation, every mode and invariant seen, stats pass."""
    report = run_batch("fast", n=FAST_N, budget_minutes=None, seed=FAST_SEED, workers=2, out=tmp_path)
    shown = format_report(report)
    assert report.ok, shown
    assert len(report.results) == FAST_N, shown
    assert all(report.modes_seen[m] for m in MODES), shown
    assert all(report.invariants_run[i] for i in INVARIANT_IDS), shown
    assert report.stat_checks and all(c.passed for c in report.stat_checks), shown
    assert report.checks.get("resources.cap_checks"), shown


@pytest.mark.parametrize("seed", [37, 42])
def test_documented_seeds_reach_the_resources_cap_check(tmp_path, seed):
    """Seeds 37 and 42 are the fast seeds that hit the cap check; losing a hit must fail."""
    assert FAST_SEED <= seed < FAST_SEED + FAST_N
    report = run_batch("fast", n=1, budget_minutes=None, seed=seed, workers=1, out=tmp_path)
    assert report.checks.get("resources.cap_checks"), format_report(report)
