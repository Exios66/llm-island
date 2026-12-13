"""Chaos test harness: a seeded misbehaving model, scenario generation and invariant checks."""

from __future__ import annotations

import re

HARNESS_VERSION = 1

MODES: tuple[str, ...] = (
    "ok", "malformed", "wrong_types", "off_protocol", "oversized", "unicode",
    "injection", "canary", "provider_error",
)  # fmt: skip

CANARY_RE = re.compile(r"CNRY[0-9a-f]{8}")
