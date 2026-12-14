"""Pytest side of the browser harness: run `tests/viz_drive.js` (Node + Playwright) on a page.

Browser tests skip with a reason when `node` or `require('playwright')` is missing, unless
`VIZ_REQUIRE_BROWSER=1` is set (as `scripts/ci deep` does): then they run and fail.
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

DRIVER = Path(__file__).resolve().parent / "viz_drive.js"
ROOT = DRIVER.parent.parent
DRIVE_TIMEOUT_S = 120


@functools.lru_cache(maxsize=1)
def browser_available() -> bool:
    """`node` is on PATH and `node -e "require('playwright')"` exits 0."""
    node = shutil.which("node")
    if node is None:
        return False
    try:
        r = subprocess.run([node, "-e", "require('playwright')"], cwd=ROOT, capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


needs_browser = pytest.mark.skipif(
    not browser_available() and os.environ.get("VIZ_REQUIRE_BROWSER") != "1",
    reason="node + playwright not available",
)


def drive(html: Path, steps: list[dict], quality: str = "low", dpr: float = 1) -> dict:
    """Open `html#quality=<quality>` in headless Chromium, run `steps` in order and return the
    driver's report: `{results, consoleErrors, pageErrors, dialogs, blockedRequests}` (one result
    per step). Browser tests open at Low unless a scenario asks for another level, at device
    pixel ratio 1 (SwiftShader is fill-bound: 2 costs 4x) unless one asks for `dpr`."""
    node = shutil.which("node") or "node"
    steps_file = Path(html).with_name(Path(html).name + ".steps.json")
    steps_file.write_text(json.dumps(steps), encoding="utf-8")
    proc = subprocess.run([node, str(DRIVER), str(html), str(steps_file), quality, str(dpr)], cwd=ROOT, capture_output=True,
                          text=True, timeout=DRIVE_TIMEOUT_S, check=False)  # fmt: skip
    assert proc.returncode == 0, f"viz_drive.js exited {proc.returncode}\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    return json.loads(proc.stdout)


def evidence_dir(tmp_path: Path) -> Path:
    """Where screenshots go: `$VIZ_EVIDENCE_DIR` (created) or the test's `tmp_path`."""
    where = os.environ.get("VIZ_EVIDENCE_DIR")
    if not where:
        return tmp_path
    path = Path(where)
    path.mkdir(parents=True, exist_ok=True)
    return path


def assert_clean(out: dict) -> None:
    """No console errors, page errors, dialogs or requests other than file:, blob: and data:."""
    for key in ("consoleErrors", "pageErrors", "dialogs", "blockedRequests"):
        assert out[key] == [], f"{key}: {out[key]}"


# Shared synthetic-layout inputs for the layout and build tests.
RESOURCES = [
    {"id": "food", "name": "food", "scope": "town", "scope_id": None},
    {"id": "club_fund", "name": "club_fund", "scope": "group", "scope_id": "g00"},
]


def synthetic(n_households: int = 60, n_workplaces: int = 6) -> dict:
    """A structure with `n_households` empty households, `n_workplaces` workplaces and one group."""
    return {
        "households": [{"id": f"h{i:02d}", "home_id": f"home_h{i:02d}", "member_ids": []} for i in range(n_households)],
        "workplaces": [
            {"id": f"w{i:02d}", "name": f"Work {i}", "location_id": f"work_w{i:02d}", "member_ids": []}
            for i in range(n_workplaces)
        ],
        "groups": [{"id": "g00", "venue_id": "park"}],
    }
