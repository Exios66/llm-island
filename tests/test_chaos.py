"""The fast chaos tier: the regression corpus replay and a fixed-seed sample batch.

Both run on every `scripts/ci fast`; their cost is part of its 60 s budget (spec §7, §10.7).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_island.chaos import FAST_N, FAST_SEED, MODES
from llm_island.chaos.invariants import INVARIANT_IDS
from llm_island.chaos.runner import CORPUS_DIR, escape, format_report, replay, run_batch

# The seeds and what each covers: FAST_SEED and FAST_N in llm_island/chaos/__init__.py.
CORPUS_MIN_FILES = 4  # the corpus files committed so far; a wrong CORPUS_DIR must not pass empty

pytestmark = pytest.mark.chaos_fast


def test_regression_corpus(tmp_path):
    """Every promoted regression file replays without a violation (none fail; none skipped)."""
    files = sorted(Path(CORPUS_DIR).glob("*.json"))
    assert len(files) >= CORPUS_MIN_FILES, f"{CORPUS_DIR}: {len(files)} regression file(s)"
    failed = [(p, v) for p, v in replay(files, tmp_path) if v]
    assert not failed, "\n".join(
        f"{p.name}: {escape(f'{v.invariant}: {v.detail}')}" for p, vs in failed for v in vs)  # fmt: skip


@pytest.fixture(scope="module")
def fast_sample(tmp_path_factory):
    """The fast tier's fixed-seed batch, run once for this module. Read-only: tests only look."""
    out = tmp_path_factory.mktemp("fast_sample")
    return run_batch("fast", n=FAST_N, budget_minutes=None, seed=FAST_SEED, workers=2, out=out)


def test_fast_sample(fast_sample):
    """A fixed-seed fast batch is ok: no violation, every mode and invariant seen, stats pass."""
    report = fast_sample
    shown = format_report(report)
    assert report.ok, shown
    assert len(report.results) == FAST_N, shown
    assert all(report.modes_seen[m] for m in MODES), shown
    assert all(report.invariants_run[i] for i in INVARIANT_IDS), shown
    assert report.stat_checks and all(c.passed for c in report.stat_checks), shown
    assert report.checks.get("resources.cap_checks"), shown


@pytest.mark.parametrize("seed", [11, 42])
def test_documented_seeds_reach_the_resources_cap_check(fast_sample, seed):
    """Seeds 11 and 42 are the fast seeds that hit the cap check; losing a hit must fail.

    Read from the fast sample's own result for the seed (a seed's outcome does not depend on
    the seeds that ran beside it, `run_batch`), rather than from a batch of its own."""
    assert FAST_SEED <= seed < FAST_SEED + FAST_N
    result = fast_sample.results[fast_sample.seeds.index(seed)]
    assert result.checks.get("resources.cap_checks"), (result.scenario_id, result.checks)
