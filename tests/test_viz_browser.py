"""The viewer in headless Chromium, under its own CSP: one browser launch per scenario."""

from __future__ import annotations

import json
import math
import os
import shutil
from collections import Counter
from itertools import pairwise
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

from llm_island.viz.build import embed_json, write_html

# Every test here is a viz_browser test. The ones also marked browser_smoke are all the fast tier
# runs (scripts/ci fast); deep, and fast --browser-full, run the whole file.
pytestmark = pytest.mark.viz_browser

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


def _digest(html: Path) -> dict:
    text = html.read_text(encoding="utf-8")
    return json.loads(text.split('id="viz-digest">', 1)[1].split("</script>", 1)[0])


def _layout(html: Path) -> dict:
    return _digest(html)["layout"]


def _run_steps(html: Path, named: list[tuple[str, dict]]) -> tuple[dict, dict]:
    """`drive` with named steps: (the driver's report, {name: result})."""
    out = drive(html, [step for _, step in named])
    return out, dict(zip((name for name, _ in named), out["results"], strict=True))


def _eval(js: str) -> dict:
    return {"do": "eval", "js": js}


def _expected_slot(k: int, n: int) -> tuple[float, float]:
    """The slot formula of the plan, restated: rings of radius 1.2 + 1.1 i holding
    floor(pi / asin(0.55 / r)) slots, odd rings offset by half a slot, centred c(n) in front."""

    def ring(index: int) -> tuple[int, int, float, int]:
        i, start = 0, 0
        while True:
            r = 1.2 + 1.1 * i
            m = math.floor(math.pi / math.asin(0.55 / r))
            if index < start + m:
                return i, index - start, r, m
            start, i = start + m, i + 1

    i, j, r, m = ring(k)
    c = ring(n - 1)[2] + 0.6
    a = 2 * math.pi * j / m + (math.pi / m) * (i % 2)
    return r * math.cos(a), c + r * math.sin(a)


@pytest.mark.browser_smoke
def test_browser_available_when_required():
    if os.environ.get("VIZ_REQUIRE_BROWSER") != "1":
        pytest.skip("VIZ_REQUIRE_BROWSER is not 1")
    assert browser_available(), "VIZ_REQUIRE_BROWSER=1 but node + require('playwright') is not available"


@needs_browser
@pytest.mark.browser_smoke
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
    # the agents at the shown tick, from the tick's logged locations
    ticks = _digest(html)["ticks"]
    for key, row in (("at0", ticks[0]), ("at9", ticks[9])):
        counts = Counter(x for x in row["loc"] if x is not None)
        busiest, most = max(sorted(counts.items()), key=lambda kv: kv[1])
        name = layout["locations"][busiest]["name"]
        expected = f"{sum(counts.values())} agents at {len(counts)} locations, most at {name} ({most})."
        assert expected in a11y[key], (expected, a11y[key])
        # and, place by place, who is there (12 agents: all named)
        agents = _digest(html)["agents"]
        for loc_id in counts:
            here = ", ".join(agents[a]["name"] for a, x in enumerate(row["loc"]) if x == loc_id)
            assert f"At {layout['locations'][loc_id]['name']}: {here}." in a11y[key], (loc_id, a11y[key])
        assert "more." not in a11y[key]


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
def test_budget_run_last_tick_partial(tmp_path, smoke_dict):
    """A budget-exhausted run: the header says so, every logged tick (the last one is partial)
    can be selected, and playing into the last tick pauses there."""
    from llm_island.config import expand_conditions, load_config
    from llm_island.sim.runner import run_single

    smoke_dict["budget"] = {"max_llm_calls": 60}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(smoke_dict))
    cfg = load_config(cfg_path)
    cond = expand_conditions(cfg)[0]
    run = run_single(cond.config, cond.name, cfg.seeds[0], tmp_path / "runs", factor_values=cond.factor_values)
    html = write_html(run, tmp_path / "budget.html")
    digest = _digest(html)
    n = digest["meta"]["n_ticks"]
    assert n == 3 and len(digest["ticks"]) == n
    out, r = _run_steps(html, [
        ("ready", {"do": "wait_ready"}),
        ("end", _eval("document.getElementById('run-end').textContent")),
        ("fatal", _eval("document.getElementById('fatal').hidden")),
        ("n", _eval("vizTest.nTicks()")),
        ("last", _eval(f"vizTest.setTick({n - 1}); [vizTest.tick(), document.getElementById('tick-label').textContent]")),
        ("clamped", _eval("vizTest.setTick(99); vizTest.tick()")),
        ("start", _eval(f"vizTest.setTick({n - 2}); vizTest.setSpeed(8); vizTest.play(); VIZ.state.playing")),
        ("wait", _eval(f"(async () => {{ {_UNTIL} return await until(() => !VIZ.state.playing, 5000); }})()")),
        ("stopped", _eval("[vizTest.tick(), VIZ.state.playing, VIZ.state.phase, document.getElementById('play').textContent]")),
    ])  # fmt: skip
    assert_clean(out)
    assert "budget_exhausted" in r["end"] and "ticks logged" in r["end"]
    assert r["fatal"] is True
    assert r["n"] == n
    last = digest["ticks"][n - 1]
    assert r["last"][0] == n - 1 and last["time"] in r["last"][1] and r["last"][1].startswith(f"tick {last['t']} ")
    assert r["clamped"] == n - 1
    assert r["start"] is True
    assert r["stopped"] == [n - 1, False, 1, "Play"]  # playing past the last tick pauses there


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


# --- agents and playback ------------------------------------------------------------------------

# One animation frame is enough here: the frame loop's callback for that frame was requested
# before this one, so it runs first (frame hooks, then the render).
_AWAIT_FRAMES = "await new Promise((r) => requestAnimationFrame(r));"
# Poll a condition every 50 ms for up to `ms`; resolves to its last value.
_UNTIL = ("const until = async (f, ms) => { const end = performance.now() + ms;"
          " while (!f() && performance.now() < end) await new Promise((r) => setTimeout(r, 50)); return f(); };")
_POSITIONS = "JSON.stringify(Array.from({ length: vizTest.agentCount() }, (_, a) => vizTest.agentWorld(a)))"

# Walking into tick T: for each agent that changed location, its position over the tick's phase;
# for each agent that stayed, phase 0.2 against phase 1. Route samples show the walk crosses the square.
WALK_CHECK = """
(() => {
  const t = __T__, ticks = VIZ.digest.ticks, out = { moved: [], stayed: [], first: [] };
  for (let a = 0; a < ticks[t].loc.length; a++) {
    const from = ticks[t - 1].loc[a], to = ticks[t].loc[a];
    if (from === null || to === null) continue;
    const at = (p) => VIZ.agentPositionAt(a, t, p);
    if (from === to) { out.stayed.push([at(0.2), at(1)]); continue; }
    const samples = [];
    for (let k = 0; k <= 200; k++) samples.push(at((0.4 * k) / 200));
    const inSquare = Math.min(...samples.map((p) => Math.max(Math.abs(p[0]), Math.abs(p[2]))));
    out.moved.push({ a, fromLoc: from, toLoc: to, from: VIZ.agentPositionAt(a, t - 1, 1), p0: at(0), p1: at(0.1), p2: at(0.2),
                     p3: at(0.3), p4: at(0.4), p7: at(0.7), to: at(1), inSquare });
  }
  for (let a = 0; a < ticks[0].loc.length; a++) out.first.push([VIZ.agentPositionAt(a, 0, 0.1), VIZ.agentPositionAt(a, 0, 1)]);
  return JSON.stringify(out);
})()
"""

# Slot offsets: every n from 1 to 80 (pairwise distances, distance in front of the facade) and the
# offsets themselves for a few n.
SLOT_CHECK = """
(() => {
  const out = { minDist: Infinity, minDz: Infinity, n40: null, offsets: {} };
  for (let n = 1; n <= 80; n++) {
    const s = Array.from({ length: n }, (_, k) => VIZ.slotOffset(k, n));
    let md = Infinity;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) md = Math.min(md, Math.hypot(s[i][0] - s[j][0], s[i][1] - s[j][1]));
    const dz = Math.min(...s.map((p) => p[1]));
    out.minDist = Math.min(out.minDist, md);
    out.minDz = Math.min(out.minDz, dz);
    if (n === 40) out.n40 = [md, dz];
    if ([1, 6, 7, 40, 80].includes(n)) out.offsets[n] = s;
  }
  return JSON.stringify(out);
})()
"""

# For every location: the world position of slot (0, 6) against the door, both from the island centre.
TOWARD_CHECK = """
JSON.stringify(Object.keys(VIZ.digest.layout.locations).sort().map((id) => {
  const loc = VIZ.digest.layout.locations[id], s = VIZ.slotWorld(id, 0, 6);
  return [id, Math.hypot(s[0], s[2]), Math.hypot(loc.door[0], loc.door[1]), s[1]];
}))
"""

# At each listed tick [t, frame]: per agent its mood tint and, after the next frame (when `frame`),
# the sky's luminance and the colour the agent's sprite carries (a frame costs a render).
TICKS_CHECK = """
(async () => {
  const out = {};
  for (const [t, frame] of __TICKS__) {
    vizTest.setTick(t);
    if (frame) { __FRAMES__ }
    const colour = (a) => frame ? VIZ.world.scene.getObjectByName("agent:" + VIZ.digest.agents[a].id).material.color.getHexString() : null;
    out[t] = { lum: frame ? vizTest.skyLuminance() : null,
               tints: Array.from({ length: vizTest.agentCount() }, (_, a) => [VIZ.agentTint(a), colour(a)]) };
  }
  return JSON.stringify(out);
})()
""".replace("__FRAMES__", _AWAIT_FRAMES)

# Pause mid-walk at tick T (phase 0.2): the paused view is phase 1 (positions and, after a frame,
# sprites at the tick's slots); the next play resumes at 0.2.
PAUSE_MID_CHECK = """
(async () => {
  const t = __T__, n = vizTest.agentCount();
  const at = (p) => Array.from({ length: n }, (_, a) => VIZ.agentPositionAt(a, t, p));
  vizTest.setTick(t); vizTest.play(); VIZ.state.phase = 0.2; vizTest.pause();
  const out = { phase: VIZ.state.phase, saved: VIZ.state.resumePhase, world: Array.from({ length: n }, (_, a) => vizTest.agentWorld(a)),
                slots: at(1), walking: at(0.2) };
  __FRAMES__
  out.sprites = VIZ.digest.agents.map((g) => { const s = VIZ.world.scene.getObjectByName("agent:" + g.id);
    return s.visible ? [s.position.x, s.position.y, s.position.z] : null; });
  vizTest.play(); out.resumed = [VIZ.state.phase, VIZ.state.resumePhase, VIZ.state.playing]; vizTest.pause();
  out.after = [VIZ.state.phase, VIZ.state.playing];
  return JSON.stringify(out);
})()
""".replace("__FRAMES__", _AWAIT_FRAMES)

# agentScreen for agent 0 with the camera turned away from it, then beyond the far plane (1200),
# then looking at it from 100 units; the orbit camera is restored afterwards.
BEHIND_CHECK = """
(() => {
  const cam = VIZ.world.camera, p = vizTest.agentWorld(0), y = p[1] + 0.55, out = {};
  cam.position.set(p[0], y, p[2] + 10); cam.lookAt(p[0], y, p[2] + 20); out.behind = vizTest.agentScreen(0);
  cam.position.set(p[0], y, p[2] + 2000); cam.lookAt(p[0], y, p[2]); out.far = vizTest.agentScreen(0);
  cam.position.set(p[0], y, p[2] + 100); cam.lookAt(p[0], y, p[2]); out.ahead = vizTest.agentScreen(0);
  const c = document.querySelector("#stage canvas").getBoundingClientRect();
  out.centre = [c.left + c.width / 2, c.top + c.height / 2];
  VIZ.orbit.update();
  return JSON.stringify(out);
})()
"""

# Per agent: its point on screen, and whether its sprite is drawn (after the frames before this
# step): visible with every ancestor, an opaque material with a texture, a non-zero scale, and
# placed at agentWorld. Checked against the pixels the sprites cover, not only the positions.
SCREEN_CHECK = """
(() => {
  const c = document.querySelector("#stage canvas").getBoundingClientRect();
  const drawn = (s) => { let o = s; while (o) { if (!o.visible) return false; o = o.parent; }
    const m = s.material; return m.visible && m.opacity > 0 && Boolean(m.map) && s.scale.x > 0 && s.scale.y > 0; };
  return JSON.stringify({ rect: [c.left, c.top, c.right, c.bottom],
    pts: Array.from({ length: vizTest.agentCount() }, (_, a) => vizTest.agentScreen(a)),
    sprites: VIZ.digest.agents.map((g, a) => { const s = VIZ.world.scene.getObjectByName("agent:" + g.id);
      return s ? [drawn(s), [s.position.x, s.position.y, s.position.z], vizTest.agentWorld(a)] : null; }) });
})()
"""


def _approach(layout: dict, loc_id: str) -> list[list[float]]:
    """The layout path to a location's door (square edge first, door last)."""
    door = layout["locations"][loc_id]["door"]
    paths = [path for path in layout["paths"] if math.dist(path[-1], door) < 1e-6]
    assert paths, loc_id
    return [list(q) for q in paths[0]]


def _along(route: list[list[float]], s: float) -> tuple[float, float]:
    """The point at fraction s of the polyline's length."""
    lengths = [math.dist(a, b) for a, b in pairwise(route)]
    left = s * sum(lengths)
    for k, d in enumerate(lengths):
        if left <= d or k == len(lengths) - 1:
            f = min(left / d, 1) if d > 0 else 1
            return route[k][0] + (route[k + 1][0] - route[k][0]) * f, route[k][1] + (route[k + 1][1] - route[k][1]) * f
        left -= d
    return route[-1][0], route[-1][1]


def _latest_moods(digest: dict, t_value: int) -> dict[int, float]:
    """Each agent's latest mood logged at a tick <= t_value (file order breaks ties)."""
    latest = {}
    for t, a, m in sorted(digest["mood"], key=lambda rec: rec[0]):  # stable: file order within a tick
        if t <= t_value:
            latest[a] = m
    return latest


def _hex(rgb: str) -> tuple[int, int, int]:
    return int(rgb[0:2], 16), int(rgb[2:4], 16), int(rgb[4:6], 16)


def _extra_evidence(ev: Path, busy: int) -> list[tuple[str, dict]]:
    """Two more screenshots for PR evidence (mid-walk, and the busiest tick zoomed in), taken only
    when $VIZ_EVIDENCE_DIR is set: each costs a render, and they assert nothing."""
    if not os.environ.get("VIZ_EVIDENCE_DIR"):
        return []
    return [
        ("walk_frames", _eval(f"(async () => {{ VIZ.state.phase = 0.2; VIZ.requestRender(); {_AWAIT_FRAMES} return true; }})()")),
        ("walk_shot", {"do": "screenshot", "path": str(ev / "viz-agents-walk.png")}),
        ("busy_frames", _eval(f"(async () => {{ vizTest.setTick({busy}); VIZ.orbit.distance = 45; {_AWAIT_FRAMES} return true; }})()")),
        ("busy_shot", {"do": "screenshot", "path": str(ev / "viz-agents-busy.png")}),
    ]  # fmt: skip


@pytest.fixture(scope="module")
def agents_page(viz_town_run, tmp_path_factory):
    """One Chromium launch on the reference town for the agent, slot, sky and playback checks."""
    tmp = tmp_path_factory.mktemp("agents")
    html = write_html(viz_town_run, tmp / "town.html")
    digest = _digest(html)
    ticks = digest["ticks"]
    t_move = next(t for t in range(1, len(ticks)) if ticks[t]["loc"] != ticks[t - 1]["loc"])
    busy = max(range(len(ticks)), key=lambda t: (max(Counter(ticks[t]["loc"]).values()), -t))
    night = next(i for i, r in enumerate(ticks) if r["hour"] is not None and (r["hour"] >= 21 or r["hour"] < 5))
    noon = next(i for i, r in enumerate(ticks) if r["hour"] == 13)
    first_mood = min(m[0] for m in digest["mood"])
    first = next(i for i, r in enumerate(ticks) if r["t"] >= first_mood)
    mixed = next(i for i, r in enumerate(ticks) if {m > 0 for m in _latest_moods(digest, r["t"]).values()} == {True, False})
    ev = evidence_dir(tmp)
    out, r = _run_steps(html, [
        ("ready", {"do": "wait_ready"}),
        ("tick0", _eval("vizTest.tick()")),
        ("counts", _eval("[vizTest.agentCount(), vizTest.nTicks(), vizTest.spriteWidth()]")),
        ("speed", _eval("vizTest.setSpeed(8); vizTest.play(); [VIZ.state.speed, document.getElementById('speed').value]")),
        ("advanced", _eval(f"(async () => {{ {_UNTIL} await until(() => vizTest.tick() > 0, 5000); return vizTest.tick(); }})()")),
        ("paused", _eval("vizTest.pause(); [vizTest.tick(), VIZ.state.phase]")),
        ("wait_paused", {"do": "wait", "ms": 400}),
        ("still", _eval("[vizTest.tick(), VIZ.state.playing, document.getElementById('play').textContent]")),
        ("bad_speed", _eval("[vizTest.setSpeed(3), VIZ.state.speed]")),
        ("pause_mid", _eval(PAUSE_MID_CHECK.replace("__T__", str(t_move)))),
        ("pos0", _eval("vizTest.setTick(0); " + _POSITIONS)),
        ("scrub", _eval(f"document.getElementById('scrub').value = {t_move};"
                        " document.getElementById('scrub').dispatchEvent(new Event('input'));"
                        " [vizTest.tick(), VIZ.state.phase, VIZ.state.playing]")),
        ("pos_move", _eval(_POSITIONS)),
        ("label", _eval("document.getElementById('tick-label').textContent")),
        ("frames", _eval(f"(async () => {{ {_AWAIT_FRAMES} return true; }})()")),
        ("shot", {"do": "screenshot", "path": str(ev / "viz-agents.png")}),
        ("screen", _eval(SCREEN_CHECK)),
        ("behind", _eval(BEHIND_CHECK)),
        ("walk", _eval(WALK_CHECK.replace("__T__", str(t_move)))),
        *_extra_evidence(ev, busy),
        ("slots", _eval(SLOT_CHECK)),
        ("toward", _eval(TOWARD_CHECK)),
        ("ticks", _eval(TICKS_CHECK.replace("__TICKS__", json.dumps([[t, t in (0, first, night, noon)] for t in sorted({0, first - 1, first, night, noon, mixed})])))),
    ])  # fmt: skip
    return {"out": out, "r": r, "digest": digest, "t_move": t_move, "first": first, "mixed": mixed, "night": night,
            "noon": noon, "ticks": {int(k): v for k, v in json.loads(r["ticks"]).items()}}


@needs_browser
@pytest.mark.browser_smoke
def test_agent_count(agents_page):
    assert_clean(agents_page["out"])
    r = agents_page["r"]
    assert r["ready"] is True
    assert r["counts"][0] == 12 == len(agents_page["digest"]["agents"])
    assert r["counts"][1] == len(agents_page["digest"]["ticks"])


@needs_browser
def test_sprite_width_fits_slot_spacing(agents_page):
    assert_clean(agents_page["out"])
    assert 0 < agents_page["r"]["counts"][2] <= 0.95


@needs_browser
@pytest.mark.browser_smoke
def test_play_pause_scrub(agents_page):
    assert_clean(agents_page["out"])
    r, digest, t_move = agents_page["r"], agents_page["digest"], agents_page["t_move"]
    row = digest["ticks"][t_move]
    assert r["tick0"] == 0
    assert r["speed"] == [8, "8"]
    assert r["advanced"] > 0
    assert r["paused"][1] == 1  # a paused view is phase 1
    assert r["still"][0] == r["paused"][0] and r["still"][1:] == [False, "Play"]  # paused: the tick holds
    assert r["bad_speed"] == [False, 8]  # a speed that is not offered is refused
    assert r["scrub"] == [t_move, 1, False]  # a scrub sets the tick with phase 1
    before, after = json.loads(r["pos0"]), json.loads(r["pos_move"])
    moved = [a for a in range(12) if digest["ticks"][0]["loc"][a] != row["loc"][a]]
    assert moved and all(before[a] != after[a] for a in moved)
    assert row["time"] in r["label"] and r["label"].startswith(f"tick {row['t']} ")
    # agentScreen: CSS px inside the canvas for every placed agent
    screen = json.loads(r["screen"])
    left, top, right, bottom = screen["rect"]
    for a, pt in enumerate(screen["pts"]):
        assert (pt is None) == (row["loc"][a] is None)
        if pt is not None:
            assert left <= pt[0] <= right and top <= pt[1] <= bottom, (a, pt, screen["rect"])
    # and each located agent's sprite is drawn there (a regression hiding the sprites fails here)
    for a, sprite in enumerate(screen["sprites"]):
        assert sprite is not None, a
        drawn, at, world = sprite
        assert drawn is (row["loc"][a] is not None), (a, sprite)
        if drawn:
            assert at == pytest.approx(world), (a, at, world)
    # agentScreen is null behind the camera and past the far plane, not a mirrored point
    behind = json.loads(r["behind"])
    assert row["loc"][0] is not None
    assert behind["behind"] is None and behind["far"] is None
    assert behind["ahead"] == pytest.approx(behind["centre"], abs=1.0)


@needs_browser
def test_pause_mid_walk_shows_slots(agents_page):
    """A pause mid-walk shows phase 1 (everyone at the shown tick's slots); play resumes the walk."""
    assert_clean(agents_page["out"])
    mid = json.loads(agents_page["r"]["pause_mid"])
    assert mid["phase"] == 1 and mid["saved"] == pytest.approx(0.2)
    assert mid["world"] == mid["slots"]
    assert mid["sprites"] == [None if s is None else pytest.approx(s) for s in mid["slots"]]
    assert any(w != s for w, s in zip(mid["walking"], mid["slots"], strict=True))  # someone was mid-walk
    assert mid["resumed"] == [pytest.approx(0.2), None, True]
    assert mid["after"] == [1, False]


@needs_browser
def test_walk_via_square(agents_page):
    """During phase < 0.4 an agent that changed location walks, eased, from its previous slot
    through the square; from 0.4 on, and at tick 0 or when its location is unchanged, it stands."""
    assert_clean(agents_page["out"])
    walk = json.loads(agents_page["r"]["walk"])
    assert walk["moved"] and walk["stayed"]
    layout = agents_page["digest"]["layout"]
    for m in walk["moved"]:
        # mid-walk positions lie where the eased walk along the layout paths puts them
        route = ([m["from"][0::2]] + _approach(layout, m["fromLoc"])[::-1] + _approach(layout, m["toLoc"])
                 + [m["to"][0::2]])
        for key, phase in (("p1", 0.1), ("p2", 0.2), ("p3", 0.3)):
            u = phase / 0.4
            x, z = _along(route, u * u * (3 - 2 * u))
            assert m[key] == pytest.approx([x, m["to"][1], z], abs=1e-6), (m["a"], key)
        assert m["p0"] == pytest.approx(m["from"]) and m["p4"] == pytest.approx(m["to"])
        assert m["p7"] == pytest.approx(m["to"])
        assert m["p2"] != pytest.approx(m["from"]) and m["p2"] != pytest.approx(m["to"])
        assert m["inSquare"] <= 4.5  # the square is 8 x 8 around the origin
    for mid, end in walk["stayed"] + walk["first"]:
        assert mid == pytest.approx(end)


@needs_browser
def test_slots_distinct_for_crowds(agents_page):
    """Review Focus 5: distinct slots at least 1.1 apart for 1..80 agents, all in front of the facade."""
    assert_clean(agents_page["out"])
    slots = json.loads(agents_page["r"]["slots"])
    assert slots["n40"][0] >= 1.1 - 1e-9 and slots["n40"][1] >= 0.6
    assert slots["minDist"] >= 1.1 - 1e-9 and slots["minDz"] >= 0.6 - 1e-9
    for n, offsets in slots["offsets"].items():
        expected = [_expected_slot(k, int(n)) for k in range(int(n))]
        assert offsets == [pytest.approx(list(e)) for e in expected], n


@needs_browser
def test_slots_point_toward_square(agents_page):
    assert_clean(agents_page["out"])
    rows = json.loads(agents_page["r"]["toward"])
    assert len(rows) == len(agents_page["digest"]["layout"]["locations"])
    for loc_id, slot_r, door_r, _y in rows:
        assert slot_r < door_r, loc_id


@needs_browser
def test_sky_follows_tick_clock(agents_page):
    assert_clean(agents_page["out"])
    ticks, seen = agents_page["digest"]["ticks"], agents_page["ticks"]
    night, noon = agents_page["night"], agents_page["noon"]
    assert ticks[0]["hour"] == 7 and ticks[noon]["hour"] == 13 and ticks[night]["hour"] >= 21
    assert seen[night]["lum"] < seen[0]["lum"] and seen[night]["lum"] < seen[noon]["lum"]


@needs_browser
def test_mood_tint(agents_page):
    """No esm_affect record yet: no tint. Positive mood tints warm (red over blue), negative cool."""
    assert_clean(agents_page["out"])
    digest = agents_page["digest"]
    seen, first = agents_page["ticks"], agents_page["first"]
    assert first > 1  # tick first - 1 is not tick 0
    assert all(t is None and c == "ffffff" for t, c in seen[0]["tints"])
    assert all(t is None for t, _ in seen[first - 1]["tints"])  # a record is not shown before its tick
    signs = set()
    for key in ("first", "mixed"):
        latest = _latest_moods(digest, digest["ticks"][agents_page[key]]["t"])
        assert latest
        for a, (t, colour) in enumerate(seen[agents_page[key]]["tints"]):
            if a not in latest:
                assert t is None and colour in ("ffffff", None)
                continue
            assert colour in (t[1:], None)  # the sprite carries the tint (read after a frame)
            r, g, b = _hex(t[1:])
            m = latest[a]
            signs.add(m > 0)
            if m > 0:
                assert r > b
            elif m < 0:
                assert b > r
            else:
                assert (r, g, b) == (255, 255, 255)
    assert signs == {True, False}  # the reference run has both signs at the mixed tick
    assert seen[agents_page["first"]]["tints"][0][1] is not None  # sprite colours were read at that tick


@needs_browser
def test_zero_tick_run_page(tmp_path):
    """Review Focus 1: a run that errored before its first tick (only run_start and run_end)."""
    run = tmp_path / "run"
    (run / "graph").mkdir(parents=True)
    events = [
        {"type": "run_start", "experiment": "zero", "condition": "c0", "seed": 1, "factor_values": {}},
        {"type": "run_end", "reason": "error", "ticks_completed": 0, "error": "RuntimeError: persona generation failed"},
    ]
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    for name in ("tone.jsonl", "measures.jsonl", "resources.jsonl"):
        (run / name).write_text("", encoding="utf-8")
    html = write_html(run, tmp_path / "zero.html")
    out, r = _run_steps(html, [
        ("ready", {"do": "wait_ready"}),
        ("end", _eval("document.getElementById('run-end').textContent")),
        ("disabled", _eval("['play', 'speed', 'scrub'].map((id) => document.getElementById(id).disabled)")),
        ("label", _eval("document.getElementById('tick-label').textContent")),
        ("counts", _eval("[vizTest.agentCount(), vizTest.nTicks(), vizTest.tick(), document.getElementById('fatal').hidden]")),
        ("calls", _eval("vizTest.setTick(3); vizTest.play(); [vizTest.tick(), VIZ.state.playing, vizTest.agentWorld(0), vizTest.agentScreen(0)]")),
    ])  # fmt: skip
    assert_clean(out)
    assert "error" in r["end"] and "persona generation failed" in r["end"]
    assert r["disabled"] == [True, True, True]
    assert r["label"] == "no ticks logged"
    assert r["counts"] == [0, 0, 0, True]
    assert r["calls"] == [0, False, None, None]


@needs_browser
def test_hidden_when_location_missing(viz_town_run, tmp_path):
    from llm_island.viz.digest import build_digest, load_run

    run = tmp_path / "run"
    shutil.copytree(viz_town_run, run)
    path = run / "events.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for e in events:
        if e.get("type") == "tick" and e.get("tick") == 5:
            del e["locations"]["a01"]
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    ticks = build_digest(load_run(run))["ticks"]
    assert ticks[5]["loc"][1] is None and ticks[6]["loc"][1] is not None and ticks[4]["loc"][1] is not None
    html = write_html(run, tmp_path / "hidden.html")
    # Hand-edit the embedded digest (the CSP hash covers only the app script): at tick 10, a02 is
    # at a location the layout does not have; a03 has a null name.
    page = html.read_text(encoding="utf-8")
    head, rest = page.split('id="viz-digest">', 1)
    _old, tail = rest.split("</script>", 1)
    digest = _digest(html)
    assert "not_in_layout" not in digest["layout"]["locations"] and digest["ticks"][10]["loc"][2] is not None
    digest["ticks"][10]["loc"][2] = "not_in_layout"
    digest["agents"][3]["name"] = None
    html.write_text(head + 'id="viz-digest">' + embed_json(digest) + "</script>" + tail, encoding="utf-8")
    sprite = "VIZ.world.scene.getObjectByName('agent:a01').visible"
    out, r = _run_steps(html, [
        ("ready", {"do": "wait_ready"}),
        ("at5", _eval(f"(async () => {{ vizTest.setTick(5); {_AWAIT_FRAMES}"
                      f" return [vizTest.agentWorld(1), vizTest.agentScreen(1), {sprite}, vizTest.agentWorld(0) !== null,"
                      " VIZ.agentPositionAt(1, 5, 0.2), document.getElementById('scene-summary').textContent]; })()")),
        ("at6", _eval(f"(async () => {{ vizTest.setTick(6); {_AWAIT_FRAMES}"
                      f" return [vizTest.agentWorld(1), vizTest.agentScreen(1) !== null, {sprite},"
                      " VIZ.agentPositionAt(1, 6, 0), VIZ.agentPositionAt(1, 6, 0.2)]; })()")),
        ("at10", _eval("(() => { vizTest.setTick(10); return [vizTest.agentWorld(2), vizTest.agentScreen(2), VIZ.describeAgents(10),"
                       " vizTest.agentCount()]; })()")),
    ])  # fmt: skip
    assert_clean(out)
    assert r["at5"][:5] == [None, None, False, True, None]
    world, screen, visible, p0, p2 = r["at6"]
    assert world is not None and screen is True and visible is True
    assert p0 == pytest.approx(world) and p2 == pytest.approx(world)  # it appears at its slot; no walk is invented
    assert "1 agent without a logged location" in r["at5"][5]
    # a logged location the layout lacks: hidden, and not counted as "without a logged location"
    world2, screen2, sentence, count = r["at10"]
    assert world2 is None and screen2 is None and count == 12
    assert "11 agents at" in sentence and "1 agent at a logged location the layout does not have (not shown)." in sentence
    assert "without a logged location" not in sentence
