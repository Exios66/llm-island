"""The viewer in headless Chromium, under its own CSP: one browser launch per scenario."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml
from viz_support import assert_clean, browser_available, drive, evidence_dir, needs_browser

from llm_island.viz.build import write_html

KINDS = {"home", "workplace", "civic", "commercial", "group_venue"}
WEBGL_MESSAGE = "WebGL is not available in this browser; the replay needs WebGL."
NO_WEBGL = """
(() => {
  const real = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (type, ...rest) {
    if (/^(webgl2?|experimental-webgl)$/i.test(String(type))) return null;
    return real.call(this, type, ...rest);
  };
})();
"""


def _layout(html: Path) -> dict:
    text = html.read_text(encoding="utf-8")
    return json.loads(text.split('id="viz-digest">', 1)[1].split("</script>", 1)[0])["layout"]


def test_browser_available_when_required():
    if os.environ.get("VIZ_REQUIRE_BROWSER") != "1":
        pytest.skip("VIZ_REQUIRE_BROWSER is not 1")
    assert browser_available(), "VIZ_REQUIRE_BROWSER=1 but node + require('playwright') is not available"


@needs_browser
def test_page_loads_clean(viz_town_run, tmp_path):
    """Under the enforced CSP: the app script's hash is accepted (else vizTest never exists and
    wait_ready fails), three.js loads from its blob: URL (revision), and a frame is rendered."""
    html = write_html(viz_town_run, tmp_path / "town.html")
    out = drive(html, [{"do": "wait_ready"},
                       {"do": "eval", "js": "vizTest.revision"},
                       {"do": "eval", "js": "vizTest.triangles()"},
                       {"do": "eval", "js": "document.getElementById('run-end').textContent"},
                       {"do": "eval", "js": "VIZ.setSky(23); vizTest.skyLuminance()"},
                       {"do": "eval", "js": "VIZ.setSky(12); vizTest.skyLuminance()"},
                       {"do": "screenshot", "path": str(evidence_dir(tmp_path) / "viz-overview.png")},
                       {"do": "eval", "js": "document.getElementById('fatal').hidden"},
                       {"do": "eval", "js": "document.querySelectorAll('#stage canvas').length"},
                       {"do": "eval", "js": "document.querySelector('meta[http-equiv=\"Content-Security-Policy\"]').content"}])  # fmt: skip
    assert_clean(out)
    r = out["results"]
    assert r[0] is True
    assert r[1] == "170" and r[2] > 1000 and "completed" in r[3]
    assert r[4] < r[5]  # night is darker than noon (the sky follows setSky)
    assert r[7] is True and r[8] == 1
    assert "script-src 'sha256-" in r[9] and "unsafe-inline" not in r[9].split("script-src", 1)[1].split(";")[0]


@needs_browser
def test_no_webgl_fallback(viz_town_run, tmp_path):
    html = write_html(viz_town_run, tmp_path / "town.html")
    out = drive(html, [{"do": "init_script", "js": NO_WEBGL},
                       {"do": "wait_ready"},
                       {"do": "wait", "ms": 300},
                       {"do": "eval", "js": "(() => { const f = document.getElementById('fatal');"
                                            " return [f.hidden, getComputedStyle(f).display, f.textContent]; })()"}])  # fmt: skip
    # consoleErrors are not asserted: three.js may log one before it throws.
    assert out["pageErrors"] == [] and out["dialogs"] == [] and out["blockedRequests"] == []
    hidden, display, text = out["results"][3]
    assert hidden is False and display != "none"
    assert "WebGL" in text and text == WEBGL_MESSAGE


@needs_browser
def test_budget_run_header(tmp_path, smoke_dict):
    from llm_island.config import expand_conditions, load_config
    from llm_island.sim.runner import run_single

    smoke_dict["budget"] = {"max_llm_calls": 60}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(smoke_dict))
    cfg = load_config(cfg_path)
    cond = expand_conditions(cfg)[0]
    run = run_single(cond.config, cond.name, cfg.seeds[0], tmp_path / "runs", factor_values=cond.factor_values)
    html = write_html(run, tmp_path / "budget.html")
    out = drive(html, [{"do": "wait_ready"},
                       {"do": "eval", "js": "document.getElementById('run-end').textContent"},
                       {"do": "eval", "js": "document.getElementById('fatal').hidden"}])  # fmt: skip
    assert_clean(out)
    assert "budget_exhausted" in out["results"][1] and "ticks logged" in out["results"][1]
    assert out["results"][2] is True


@needs_browser
def test_five_building_kinds_distinct(viz_town_run, tmp_path):
    html = write_html(viz_town_run, tmp_path / "town.html")
    present = sorted({loc["kind"] for loc in _layout(html)["locations"].values()})
    assert set(present) == KINDS  # the reference town has every kind
    out = drive(html, [{"do": "wait_ready"},
                       {"do": "eval", "js": "JSON.stringify(vizTest.buildingKinds())"},
                       {"do": "eval", "js": "JSON.stringify(vizTest.buildingKinds().map((k) => [k, vizTest.kindSignature(k)]))"}])  # fmt: skip
    assert_clean(out)
    assert sorted(json.loads(out["results"][1])) == present
    signatures = dict(json.loads(out["results"][2]))
    assert set(signatures) == KINDS
    triangles = [s["triangles"] for s in signatures.values()]
    colours = [s["color"] for s in signatures.values()]
    assert all(t > 0 for t in triangles)
    assert len(set(triangles)) == len(KINDS), signatures  # distinct silhouettes
    assert len(set(colours)) == len(KINDS), signatures  # distinct palettes
