"""The viewer in headless Chromium, under its own CSP: one browser launch per scenario."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml
from viz_support import (
    assert_clean,
    browser_available,
    drive,
    evidence_dir,
    needs_browser,
)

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


# The orbit controls through VIZ.orbit and synthetic canvas events: zoom clamp, wheel, rotate,
# pan and the pan clamp (1.2 x the island radius).
ORBIT_CHECK = """
(() => {
  const o = VIZ.orbit, c = document.querySelector("#stage canvas"), out = {};
  const ptr = (type, x, y, button) =>
    c.dispatchEvent(new PointerEvent(type, { clientX: x, clientY: y, button, pointerId: 7, bubbles: true }));
  const drag = (x0, y0, x1, y1, button) => { ptr("pointerdown", x0, y0, button); ptr("pointermove", x1, y1, button); ptr("pointerup", x1, y1, button); o.update(); };
  const wheel = (dy, n) => { for (let i = 0; i < n; i++) c.dispatchEvent(new WheelEvent("wheel", { deltaY: dy, cancelable: true, bubbles: true })); o.update(); return o.distance; };
  o.distance = 1e6; o.update(); const far = o.distance;
  o.distance = 1; o.update(); out.zoom = [far, o.distance];
  out.wheel = [wheel(200, 30), wheel(-200, 60)];
  o.distance = 60; o.update();
  out.distance = o.distance; out.camera = VIZ.world.camera.position.distanceTo(o.target);
  const az = o.azimuth, pol = o.polar;
  drag(100, 100, 150, 130, 0); out.rotated = [o.azimuth - az, o.polar - pol];
  const tx = o.target.x, tz = o.target.z;
  drag(100, 100, 160, 100, 2); out.panned = Math.hypot(o.target.x - tx, o.target.z - tz);
  drag(0, 0, 100000, 100000, 2); out.panFar = [o.target.x, o.target.z];
  out.clamp = 1.2 * VIZ.digest.layout.radius;
  return JSON.stringify(out);
})()
"""

# Wait for two animation frames, so the frame hooks have run after a change.
_FRAMES = "await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));"
_SCRUB = "const scrub = async (t) => { const s = document.getElementById('scrub'); s.value = String(t);" \
         " s.dispatchEvent(new Event('input')); " + _FRAMES + " };"

# The sky follows the shown tick's logged hour: a 21:00 tick is darker than a 13:00 one; a tick
# whose hour is null leaves the sky at noon. Night and noon ticks are found in the digest.
SKY_CHECK = """
(async () => {
  __SCRUB__
  const ticks = VIZ.digest.ticks, out = {};
  VIZ.setSky(12); out.noonRef = vizTest.skyLuminance();
  const night = ticks.findIndex((r) => r.hour >= 21 || r.hour <= 5);
  const noon = ticks.findIndex((r) => r.hour >= 12 && r.hour <= 14);
  await scrub(night); out.night = [ticks[night].hour, vizTest.skyLuminance()];
  await scrub(noon); out.noon = [ticks[noon].hour, vizTest.skyLuminance()];
  await scrub(night);
  const blank = ticks.findIndex((r, i) => i !== night && i !== noon);
  ticks[blank].hour = null;
  await scrub(blank); out.nullHour = vizTest.skyLuminance();
  return JSON.stringify(out);
})()
""".replace("__SCRUB__", _SCRUB)

# Keyboard: only while the canvas has focus. Arrows rotate, Shift+arrows pan (clamped), + / = / -
# zoom (clamped); other keys and Ctrl/Meta/Alt chords are left to the browser.
KEY_CHECK = """
(() => {
  const o = VIZ.orbit, c = document.querySelector("#stage canvas"), out = {};
  const key = (k, opts) => { const e = new KeyboardEvent("keydown", Object.assign({ key: k, bubbles: true, cancelable: true }, opts || {}));
    (document.activeElement || document.body).dispatchEvent(e); o.update(); return e.defaultPrevented; };
  out.tabindex = c.getAttribute("tabindex");
  c.blur(); const d0 = o.distance; key("+"); out.unfocused = o.distance === d0;
  c.focus(); out.focused = document.activeElement === c;
  o.distance = 60; o.update();
  out.plus = key("+"); out.zoomIn = o.distance < 60; key("="); for (let i = 0; i < 60; i++) key("+"); out.zoomMin = o.distance;
  out.minus = key("-"); for (let i = 0; i < 60; i++) key("-"); out.zoomMax = o.distance;
  out.ctrlPlus = key("+", { ctrlKey: true }); out.ctrlPlusKept = o.distance === 200;
  const az = o.azimuth, pol = o.polar;
  out.left = key("ArrowLeft"); out.up = key("ArrowUp"); out.rotated = [o.azimuth !== az, o.polar !== pol];
  const tx = o.target.x, tz = o.target.z, az2 = o.azimuth;
  out.shift = key("ArrowRight", { shiftKey: true }); out.panned = Math.hypot(o.target.x - tx, o.target.z - tz) > 0;
  out.panKeepsAzimuth = o.azimuth === az2;
  for (let i = 0; i < 2000; i++) key("ArrowUp", { shiftKey: true });
  out.panFar = Math.max(Math.abs(o.target.x), Math.abs(o.target.z)); out.clamp = 1.2 * VIZ.digest.layout.radius;
  out.other = [key("a"), key("Tab"), key(" ")];
  c.blur();
  return JSON.stringify(out);
})()
"""

# The canvas's accessible name, and its text summary (digest data only) that follows the tick.
A11Y_CHECK = """
(async () => {
  __SCRUB__
  const c = document.querySelector("#stage canvas"), out = {};
  out.role = c.getAttribute("role"); out.label = c.getAttribute("aria-label");
  const summary = document.getElementById(c.getAttribute("aria-describedby"));
  out.cls = summary && summary.className;
  const cs = summary && getComputedStyle(summary);
  out.hidden = cs ? [cs.position, cs.width, cs.height, cs.overflow] : null;
  await scrub(0); out.at0 = summary.textContent;
  await scrub(9); out.at9 = summary.textContent;
  return JSON.stringify(out);
})()
""".replace("__SCRUB__", _SCRUB)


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
                       {"do": "eval", "js": "document.querySelector('meta[http-equiv=\"Content-Security-Policy\"]').content"},
                       {"do": "eval", "js": ORBIT_CHECK},
                       {"do": "eval", "js": SKY_CHECK},
                       {"do": "eval", "js": KEY_CHECK},
                       {"do": "eval", "js": A11Y_CHECK}])  # fmt: skip
    assert_clean(out)
    r = out["results"]
    assert r[0] is True
    assert r[1] == "170" and r[2] > 1000 and "completed" in r[3]
    assert r[4] < r[5]  # night is darker than noon (the sky follows setSky)
    assert r[7] is True and r[8] == 1
    assert "script-src 'sha256-" in r[9] and "unsafe-inline" not in r[9].split("script-src", 1)[1].split(";")[0]
    orbit = json.loads(r[10])
    assert orbit["zoom"] == [200, 15] and orbit["wheel"] == [200, 15]  # the zoom is clamped to 15..200
    assert orbit["camera"] == pytest.approx(orbit["distance"])  # update() places the camera
    assert orbit["rotated"] == pytest.approx([50 * 0.008, -30 * 0.006])
    assert orbit["panned"] > 0
    assert max(abs(v) for v in orbit["panFar"]) == pytest.approx(orbit["clamp"])
    sky = json.loads(r[11])
    assert sky["night"][0] >= 21 or sky["night"][0] <= 5
    assert sky["night"][1] < sky["noon"][1]  # scrubbing to a night tick darkens the sky
    assert sky["noon"][1] == pytest.approx(sky["noonRef"])
    assert sky["nullHour"] == pytest.approx(sky["noonRef"])  # no logged hour: noon, nothing invented
    keys = json.loads(r[12])
    assert keys["tabindex"] == "0" and keys["focused"] is True and keys["unfocused"] is True
    assert keys["plus"] is True and keys["zoomIn"] is True and keys["zoomMin"] == 15
    assert keys["minus"] is True and keys["zoomMax"] == 200
    assert keys["ctrlPlus"] is False and keys["ctrlPlusKept"] is True  # browser zoom is not taken
    assert keys["left"] is True and keys["up"] is True and keys["rotated"] == [True, True]
    assert keys["shift"] is True and keys["panned"] is True and keys["panKeepsAzimuth"] is True
    assert keys["panFar"] == pytest.approx(keys["clamp"])
    assert keys["other"] == [False, False, False]  # Tab, space and letters keep their default
    a11y = json.loads(r[13])
    assert a11y["role"] == "img" and "island" in a11y["label"]
    assert a11y["cls"] == "sr-only" and a11y["hidden"] == ["absolute", "1px", "1px", "hidden"]
    layout = _layout(html)
    for kind in {loc["kind"] for loc in layout["locations"].values()}:
        n = sum(1 for loc in layout["locations"].values() if loc["kind"] == kind)
        assert f"{n} {kind}" in a11y["at0"]
    assert "12 agents" in a11y["at0"] and "32 ticks" in a11y["at0"]
    assert "Day 1, 07:00" in a11y["at0"] and "Day 2, 09:00" in a11y["at9"] and "Day 1, 07:00" not in a11y["at9"]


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
