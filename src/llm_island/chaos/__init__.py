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
# (seed 3 hits every invariant but concurrency); locality is exercised on seeds 3, 7, 13, 17 and
# 21; the resources cap check is reached on seeds 37 and 42 (the only fast seeds below 100 where
# it is); seeds 176 and 270 (outside the range) are avoided. Cost and headroom are recorded in
# scripts/ci, whose header restates these two numbers (a test checks that they agree).
FAST_SEED = 0
FAST_N = 43

# The longest per-scenario time limit of a chaos batch, one day (`chaos run --scenario-timeout`,
# `scripts/ci deep`, which restates it; a test checks that they agree). Each worker arms
# faulthandler's watchdog with the limit, and it cannot take inf, NaN or a time far past this
# (it overflows near 1e10 s): every worker would fail.
MAX_SCENARIO_TIMEOUT_S = 86400.0
