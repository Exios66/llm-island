"""Chaos test harness: a seeded misbehaving model, scenario generation and invariant checks."""

from __future__ import annotations

import re

HARNESS_VERSION = 1

MODES: tuple[str, ...] = (
    "ok", "malformed", "wrong_types", "off_protocol", "oversized", "unicode",
    "injection", "canary", "provider_error",
)  # fmt: skip

CANARY_RE = re.compile(r"CNRY[0-9a-f]{8}")

# The fast tier's fixed-seed sample (tests/test_chaos.py::test_fast_sample, Ruling R5): fast seeds
# FAST_SEED .. FAST_SEED + FAST_N - 1. Every chaos mode and every invariant is hit by seed 7
# (seed 13 hits every invariant but concurrency); locality is exercised on seeds 3, 5, 7, 8, 13,
# 17, 21 and 37; the resources cap check is reached on seeds 11 and 42 (the only fast seeds below
# 100 where it is); seeds 176 and 270 (outside the range) are avoided. Cost and headroom are recorded in
# scripts/ci, whose header restates these two numbers (a test checks that they agree).
FAST_SEED = 0
FAST_N = 43

# The longest per-scenario time limit of a chaos batch, one day (`chaos run --scenario-timeout`,
# `scripts/ci deep`, which restates it; a test checks that they agree). Each worker arms
# faulthandler's watchdog with the limit, and it cannot take inf, NaN or a time far past this
# (it overflows near 1e10 s): every worker would fail.
MAX_SCENARIO_TIMEOUT_S = 86400.0

# The longest time budget of a chaos batch, one week (`chaos run --budget-minutes`, `scripts/ci
# deep`, which restates it; a test checks that they agree). The deep tier's default is 30 minutes
# and CI services stop jobs long before a week (GitHub-hosted runners after 6 hours), so any longer
# budget is a mistake, such as 1e300, with which a batch would never stop in practice (and past
# about 3e306 minutes its deadline overflows to infinity).
MAX_BUDGET_MINUTES = 10080.0
# Why each cap exists, as the error texts of run_batch and `chaos run` say it.
BUDGET_CAP_WHY = "a longer budget is a mistake, and a batch with it would never stop in practice"
TIMEOUT_CAP_WHY = "each worker arms the faulthandler watchdog with it, which overflows on longer times"
