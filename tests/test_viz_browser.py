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
from viz_constants import (
    ACES_FILMIC,
    MOON_SPRITE_HASH,
    ROOF_TEXTURE_HASH,
    SUN_SPRITE_HASH,
)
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
# whose hour is null leaves the sky at noon. Night and noon ticks are found in the digest. It
# starts from tick 0, as a fresh page does: the sky is set when the shown tick changes.
SKY_CHECK = """
(async () => {
  __SCRUB__
  const ticks = VIZ.digest.ticks, out = {};
  await scrub(0);
  VIZ.setSky(12); out.noonRef = vizTest.skyLuminance();
  const night = ticks.findIndex((r) => r.hour >= 21 || r.hour <= 5);
  const noon = ticks.findIndex((r) => r.hour >= 12 && r.hour <= 14);
  await scrub(night); out.night = [ticks[night].hour, vizTest.skyLuminance()];
  await scrub(noon); out.noon = [ticks[noon].hour, vizTest.skyLuminance()];
  await scrub(night);
  const blank = ticks.findIndex((r, i) => i !== night && i !== noon);
  const hour = ticks[blank].hour;
  ticks[blank].hour = null;
  await scrub(blank); out.nullHour = vizTest.skyLuminance();
  // the digest as loaded again, and the shown tick's sky and summary recomputed with it (they
  // follow a change of the shown tick), for the steps after this one
  ticks[blank].hour = hour;
  await scrub(night); await scrub(blank);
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
  out.hidden = cs ? [cs.position, cs.width, cs.height, cs.overflow, cs.whiteSpace] : null;
  await scrub(0); out.at0 = summary.textContent;
  await scrub(9); out.at9 = summary.textContent;
  return JSON.stringify(out);
})()
""".replace("__SCRUB__", _SCRUB)


# True once the camera target is at the followed agent (a_ is replaced by its index).
NEAR = ("const near = () => { const c = vizTest.cameraTarget(), w = vizTest.agentWorld(__A__);"
        " return Math.hypot(c[0] - w[0], c[1] - w[1], c[2] - w[2]) < 0.05; };")

# The quality control: a <select> labelled "Quality" in the footer controls, showing the level.
QUALITY_CONTROL = """
(() => {
  const s = document.getElementById("quality-select");
  if (!s) return null;
  const label = s.labels.length === 1 ? s.labels[0].firstChild.textContent.trim() : null;
  return { label, value: s.value, options: [...s.options].map((o) => o.value), inControls: Boolean(s.closest("footer#controls")) };
})()
"""


def _digest(html: Path) -> dict:
    text = html.read_text(encoding="utf-8")
    return json.loads(text.split('id="viz-digest">', 1)[1].split("</script>", 1)[0])


def _layout(html: Path) -> dict:
    return _digest(html)["layout"]


def _run_steps(html: Path, named: list[tuple[str, dict]], quality: str = "low") -> tuple[dict, dict]:
    """`drive` with named steps: (the driver's report, {name: result})."""
    out = drive(html, [step for _, step in named], quality)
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


DPR_CHECK = """(() => { const c = document.querySelector('#stage canvas');
  return { dpr: window.devicePixelRatio, cssW: c.clientWidth, cssH: c.clientHeight,
           bufferW: c.width, bufferH: c.height }; })()"""


@needs_browser
@pytest.mark.browser_smoke
def test_page_loads_clean(viz_town_run, tmp_path):
    """Under the enforced CSP: the app script's hash is accepted (else vizTest never exists and
    wait_ready fails), three.js loads from its blob: URL (revision), a frame is rendered, and the
    social layer and the panel are loaded (the only smoke checks that notice them missing)."""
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
                       {"do": "eval", "js": KEY_CHECK},
                       {"do": "eval", "js": "[typeof VIZ.renderSocial, document.getElementById('fatal').hidden, typeof VIZ.openPanel]"},
                       {"do": "eval", "js": "vizTest.look()"},
                       {"do": "eval", "js": QUALITY_CONTROL},
                       {"do": "eval", "js": "vizTest.textureHash('roof')"},
                       {"do": "eval", "js": "[VIZ.look.spriteHash('sun'), VIZ.look.spriteHash('moon')]"},
                       {"do": "eval", "js": DPR_CHECK},
                       {"do": "eval", "js": f"(async () => {{ vizTest.setTick(10); {_AWAIT_FRAMES} {_AWAIT_FRAMES} return true; }})()"},
                       {"do": "click", "js": "vizTest.agentScreen(3)"},
                       {"do": "eval", "js": "vizTest.panelAgent()"}], dpr=2)  # fmt: skip
    assert_clean(out)
    r = out["results"]
    # the one smoke check at device pixel ratio 2 (the other browser tests run at 1): the drawing
    # buffer is twice the canvas's CSS size, so a DPR-dependent bug still shows up in fast
    assert r[-4]["dpr"] == 2 and r[-4]["bufferW"] == 2 * r[-4]["cssW"] and r[-4]["bufferH"] == 2 * r[-4]["cssH"] > 0
    assert r[-1] == 3  # and a click on an agent's screen position (CSS px) picks it at dpr 2
    # opened at #quality=low (the driver's default): no shadows, no scatter
    assert r[13] == {"quality": "low", "shadows": False, "textured": True, "scatterCount": 0}
    assert r[14] == {"label": "Quality", "value": "low", "options": ["low", "medium", "high"], "inControls": True}
    assert r[15] == ROOF_TEXTURE_HASH  # the generated pixels are the same in the browser as in node
    assert r[-5] == [SUN_SPRITE_HASH, MOON_SPRITE_HASH]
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
    keys = json.loads(r[11])
    assert keys["tabindex"] == "0" and keys["focused"] is True and keys["unfocused"] is True
    assert keys["plus"] is True and keys["zoomIn"] is True and keys["zoomMin"] == 15
    assert keys["minus"] is True and keys["zoomMax"] == 200
    assert keys["ctrlPlus"] is False and keys["ctrlPlusKept"] is True  # browser zoom is not taken
    assert keys["left"] is True and keys["up"] is True and keys["rotated"] == [True, True]
    assert keys["shift"] is True and keys["panned"] is True and keys["panKeepsAzimuth"] is True
    assert keys["panFar"] == pytest.approx(keys["clamp"])
    assert keys["other"] == [False, False, False]  # Tab, space and letters keep their default
    # the social layer and the panel loaded, and the viewer is still running
    assert r[12] == ["function", True, "function"]


# One quality switch while playing, then two frames drawn at the new level: what it reports.
_SWITCH = """
(async () => {
  const ok = VIZ.setQuality(__LEVEL__);
  __FRAMES__
  const sun = VIZ.world.lights.sun;
  return [ok, vizTest.look().shadows, VIZ.world.renderer.shadowMap.enabled, sun.shadow.mapSize.x,
          VIZ.quality(), document.getElementById("quality-select").value];
})()
""".replace("__FRAMES__", _FRAMES)


@needs_browser
def test_quality_switch(viz_town_run, tmp_path):
    """VIZ.setQuality switches shadows and the sun's shadow map in place, while playing, and keeps
    the control in step; an unknown level changes nothing; the control switches it too."""
    html = write_html(viz_town_run, tmp_path / "town.html")
    switches = [(f"to_{level}", _eval(_SWITCH.replace("__LEVEL__", json.dumps(level))))
                for level in ("high", "medium", "low", "ultra")]  # fmt: skip
    out, r = _run_steps(html, [
        ("ready", {"do": "wait_ready"}),
        ("play", _eval("vizTest.play(); VIZ.state.playing")),
        *switches,
        ("pause", _eval("vizTest.pause(); VIZ.state.playing")),
        ("select", {"do": "select", "selector": "#quality-select", "value": "high"}),
        ("chosen", _eval(f"(async () => {{ {_FRAMES} return [VIZ.quality(), vizTest.look().shadows, VIZ.world.renderer.shadowMap.enabled]; }})()")),
    ])  # fmt: skip
    assert_clean(out)
    assert r["play"] is True and r["pause"] is False
    assert r["to_high"] == [True, True, True, 2048, "high", "high"]
    assert r["to_medium"] == [True, True, True, 1024, "medium", "medium"]
    assert r["to_low"][:3] == [True, False, False] and r["to_low"][4:] == ["low", "low"]
    assert r["to_ultra"][:3] == [False, False, False] and r["to_ultra"][4:] == ["low", "low"]  # refused: still low
    assert r["select"] == ["high"]
    assert r["chosen"] == ["high", True, True]


# At tick index __TICK__ (one with a rule sign, a vote and a conversation): the renderer's tone
# mapping, and the toneMapped flag of every sprite (by kind: agent, vote glyph, sign board) and of
# every ring, pile and tone-arc mesh drawn.
TONE_CHECK = """
(async () => {
  vizTest.setTick(__TICK__);
  __FRAMES__
  const sprites = [], marks = [];
  VIZ.world.scene.traverse((o) => {
    if (o.isSprite) {
      const kind = /^(agent|vote):/.test(o.name) ? o.name.split(":")[0] : /^signs?(-more)?:/.test(o.parent.name) ? "board" : o.name;
      sprites.push([kind, o.material.toneMapped]);
    }
    if (o.isMesh && (/^(target-ring|about-ring|pile):/.test(o.name) || (o.name === "arcs" && o.count > 0))) {
      marks.push([o.name.split(":")[0], o.material.toneMapped]);
    }
  });
  return { look: vizTest.look(), toneMapping: VIZ.world.renderer.toneMapping, sprites, marks };
})()
""".replace("__FRAMES__", _FRAMES)


@needs_browser
def test_quality_hash_and_sprites_not_tone_mapped(viz_town_run, tmp_path):
    """Opened at #quality=high: High is used, with shadows. The scene is tone mapped (ACES
    filmic), but agent sprites, sign boards, vote glyphs, rings, piles and tone arcs are not, so
    their colours are exactly as logged."""
    html = write_html(viz_town_run, tmp_path / "town.html")
    digest = _digest(html)
    # a tick that shows every kind checked: a rule sign, a vote glyph and a conversation's arcs
    i = next((i for i, row in enumerate(digest["ticks"])
              if _signs(digest, i) and any(v["t"] == row["t"] for v in digest["votes"])
              and any(c["t"] == row["t"] for c in digest["conversations"])), None)  # fmt: skip
    assert i is not None, "the town run has no tick with a rule sign, a vote and a conversation"
    check = TONE_CHECK.replace("__TICK__", str(i))
    out, r = _run_steps(html, [("ready", {"do": "wait_ready"}), ("tone", _eval(check))], quality="high")
    assert_clean(out)
    tone = r["tone"]
    assert tone["look"]["quality"] == "high" and tone["look"]["shadows"] is True
    assert tone["toneMapping"] == ACES_FILMIC
    kinds = Counter(kind for kind, _ in tone["sprites"])
    assert kinds["agent"] == len(digest["agents"]) and kinds["vote"] >= 1 and kinds["board"] >= 1, kinds
    assert set(kinds) == {"agent", "vote", "board", "sun-disc", "moon-disc"}, kinds  # no sprite of another, unchecked kind (the sky discs are unlit scenery)
    assert all(flag is False for _, flag in tone["sprites"]), tone["sprites"]
    meshes = Counter(kind for kind, _ in tone["marks"])
    assert meshes["pile"] >= 1 and meshes["arcs"] == 1, meshes
    assert all(flag is False for _, flag in tone["marks"]), tone["marks"]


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


# The draw calls of one frame of the reference town at the default camera (at Low, the test
# default), the buildings and the meshes all of them are drawn with.
DRAW_CALLS = """(() => {
  const w = VIZ.world;
  VIZ.orbit.update(); w.dirty = true; VIZ.render();
  const group = w.root.getObjectByName("buildings");
  return { calls: w.renderer.info.render.calls, buildings: Object.keys(group.userData.places).length, meshes: group.children.filter((c) => c.isMesh).length };
})()"""


@needs_browser
def test_five_building_kinds_distinct(viz_town_run, tmp_path):
    html = write_html(viz_town_run, tmp_path / "town.html")
    present = sorted({loc["kind"] for loc in _layout(html)["locations"].values()})
    assert set(present) == KINDS  # the reference town has every kind
    out = drive(html, [{"do": "wait_ready"},
                       {"do": "eval", "js": "JSON.stringify(vizTest.buildingKinds())"},
                       {"do": "eval", "js": "JSON.stringify(vizTest.buildingKinds().map((k) => [k, vizTest.kindSignature(k)]))"},
                       {"do": "eval", "js": DRAW_CALLS}])  # fmt: skip
    assert_clean(out)
    # every building's parts are merged per texture across the town, and every window into one
    # mesh: 7 meshes for all 15 buildings (about 6 each when each building was merged on its own,
    # 11.5 each when every part was a mesh), and the whole frame 40 calls (113, and 204 before that)
    calls = out["results"][3]
    assert calls["buildings"] == 15 and calls["meshes"] <= 7, calls
    assert calls["calls"] <= 50, calls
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

# The animated sky at a night tick and a noon tick (after two frames each), the drift between
# them, two paused reads of the clouds, and the clouds' quality switch low -> medium -> low.
ANIMATED_SKY_CHECK = """
(async () => {
  const frames = async () => { __FRAMES__ __FRAMES__ };
  const out = {};
  out.quality = [VIZ.quality()];
  out.lowClouds = vizTest.sky().cloudsVisible;
  VIZ.setQuality("medium"); await frames(); out.quality.push(VIZ.quality()); out.mediumClouds = vizTest.sky().cloudsVisible;
  // the sky at the DEFAULT camera: a band above the horizon, the whole island in view, and the
  // sun by day or some stars by night inside the viewport
  const view = () => {
    const cam = VIZ.world.camera, V = cam.position.constructor, o = VIZ.world.sky.objects, v = new V();
    VIZ.orbit.update(); cam.updateMatrixWorld();
    const inside = (p) => { v.copy(p).project(cam); return Math.abs(v.x) < 1 && Math.abs(v.y) < 1 && v.z < 1; };
    // the stars and discs are placed in the sky group, which follows the camera (a skybox)
    const insideSky = (p) => inside(new V().copy(p).add(cam.position));
    const pos = o.stars.geometry.attributes.position, p = new V();
    let stars = 0;
    for (let i = 0; i < pos.count; i++) if (insideSky(p.fromBufferAttribute(pos, i))) stars += 1;
    const r = VIZ.world.layout.radius;
    let island = true;
    for (let k = 0; k < 16; k++) for (const y of [0, 12]) island = island && inside(p.set(Math.cos(k * Math.PI / 8) * r, y, Math.sin(k * Math.PI / 8) * r));
    const c = cam.position, len = Math.hypot(c.x, c.z);
    v.set(c.x - (c.x / len) * 1000, c.y, c.z - (c.z / len) * 1000).project(cam); // the horizon, straight ahead
    return { stars, island, horizon: (1 - v.y) / 2, sun: o.sun.visible && insideSky(o.sun.position), moon: o.moon.visible && insideSky(o.moon.position) };
  };
  out.defaultOrbit = [VIZ.orbit.polar, VIZ.world.camera.fov];
  // clouds after low -> tick change -> medium: the first frame draws them at the new time's position
  // (the offset of cell 0 from its cluster centre is the same at every time)
  const clouds = VIZ.world.sky.objects.clouds;
  const offset = () => vizTest.sky().cloudX - clouds.centres(VIZ.playbackTime())[0][0];
  // hidden by hand, so the level switch (which re-runs the animation) is not involved: only the
  // sync() that render() makes before drawing can bring the shown clouds to the new time
  vizTest.setTick(__NOON__); await frames(); const offA = offset(), tA = VIZ.playbackTime();
  clouds.mesh.visible = false; vizTest.setTick(__NOON__ + 5); await frames();
  clouds.mesh.visible = true; VIZ.requestRender(); await new Promise((r) => requestAnimationFrame(r));
  out.cloudSync = [offA, offset(), tA, VIZ.playbackTime()];
  const sunAt = (h) => { VIZ.setSky(h); return VIZ.world.sky.objects.sun.position.clone(); };
  out.sunClamp = [sunAt(6), sunAt(20)].map((v) => { const c = VIZ.world.camera.position.clone(); VIZ.orbit.update(); VIZ.world.camera.updateMatrixWorld(); v.add(VIZ.world.camera.position).project(VIZ.world.camera); return v.x; });
  VIZ.setSky(12);
  vizTest.setTick(__NIGHT__); await frames(); out.night = vizTest.sky(); out.nightView = view();
  vizTest.setTick(__NOON__); await frames(); out.noon = vizTest.sky(); out.noonView = view();
  await frames(); out.noonAgain = vizTest.sky().cloudX;
  VIZ.setQuality("low"); await frames(); out.backLow = vizTest.sky().cloudsVisible;
  return JSON.stringify(out);
})()
""".replace("__FRAMES__", _AWAIT_FRAMES)

# Clouds and the camera at Medium, noon: at the default view every cube is whole; then at every
# extreme of the orbit (zoomed all the way out, each polar limit and the tilts between where the
# camera reaches the band, 32 azimuths, the target at the pan corners, edges and centre) the cloud
# matrices synced for that camera position; then the camera where the most cubes were faded, drawn
# by render() itself (its sync); the camera and Low are restored. A cube's distance is to its drawn box.
CLOUDS_NEAR_CHECK = """
(async () => {
  const frames = async () => { __FRAMES__ __FRAMES__ };
  const o = VIZ.orbit, w = VIZ.world, cam = w.camera, clouds = w.sky.objects.clouds, mesh = clouds.mesh;
  const saved = [o.target.clone(), o.distance, o.polar, o.azimuth];
  const m = new cam.matrix.constructor();
  const scan = () => {
    const c = cam.position;
    let nearest = Infinity, gone = 0, shrunk = 0;
    for (let i = 0; i < mesh.count; i++) {
      mesh.getMatrixAt(i, m);
      const e = m.elements; // no rotation: the diagonal is the drawn size
      if (e[0] === 0) { gone += 1; continue; }
      if (e[0] < 12) shrunk += 1;
      nearest = Math.min(nearest, Math.hypot(Math.max(Math.abs(c.x - e[12]) - e[0] / 2, 0), Math.max(Math.abs(c.y - e[13]) - e[5] / 2, 0), Math.max(Math.abs(c.z - e[14]) - e[10] / 2, 0)));
    }
    return { nearest, gone, shrunk, count: mesh.count };
  };
  VIZ.setQuality("medium"); vizTest.setTick(__NOON__); await frames();
  // the orbit the scan below sees, against the page's opening one
  const want = VIZ.defaultOrbit(VIZ.digest.layout.radius);
  const orbitNow = { target: o.target.toArray(), distance: o.distance, polar: o.polar, azimuth: o.azimuth };
  const out = { gap: clouds.gap, visible: mesh.visible, orbit: [orbitNow, want], atDefault: scan() };
  const lim = 1.2 * VIZ.digest.layout.radius, pans = [-lim, 0, lim].flatMap((x) => [-lim, 0, lim].map((z) => [x, z]));
  let nearest = Infinity, cases = 0, faded = 0, worst = null;
  for (const polar of [0.12, 1.0, 1.15, 1.2, 1.25, 1.31, 1.45]) {
    for (let k = 0; k < 32; k++) {
      for (const [x, z] of pans) {
        o.target.set(x, 0, z); o.distance = 200; o.polar = polar; o.azimuth = (k * Math.PI) / 16; o.update();
        clouds.sync(cam.position);
        const s = scan();
        cases += 1; nearest = Math.min(nearest, s.nearest);
        if (s.gone + s.shrunk > 0) faded += 1;
        if (!worst || s.gone > worst.gone) worst = { gone: s.gone, polar, azimuth: o.azimuth, x, z };
      }
    }
  }
  out.sweep = { cases, nearest, faded, worst, distance: o.distance };
  // render() fades them itself, before it draws
  o.target.set(worst.x, 0, worst.z); o.polar = worst.polar; o.azimuth = worst.azimuth; o.update();
  clouds.sync({ x: 0, y: 30, z: 0 }); // a far camera position first: every cube whole again
  out.whole = scan().gone;
  w.dirty = true; VIZ.render();
  out.rendered = scan();
  o.target.copy(saved[0]); o.distance = saved[1]; o.polar = saved[2]; o.azimuth = saved[3]; o.update();
  VIZ.setQuality("low"); await frames();
  return JSON.stringify(out);
})()
""".replace("__FRAMES__", _AWAIT_FRAMES)

# The water and foam: still at low (also across a tick change), moving at medium only when the
# time changes, unchanged while paused, and tinted by the sky (dark at night).
WATER_CHECK = """
(async () => {
  const frames = async () => { __FRAMES__ __FRAMES__ };
  const read = () => JSON.stringify(vizTest.water().heights) + JSON.stringify(vizTest.water().foam);
  const out = {};
  VIZ.setQuality("low"); vizTest.setTick(__NOON__); await frames();
  const low = read(), poses = vizTest.water().poses;
  vizTest.setTick(__NOON__ + 1); await frames();
  out.lowStill = read() === low && vizTest.water().poses === poses; // and no vertex work at all
  VIZ.setQuality("medium"); await frames();
  const first = read();
  out.mediumMoves = first !== low; // switching on the waves at once, without a tick change
  await frames();
  out.pausedStill = read() === first;
  vizTest.setTick(__NOON__ + 2); await frames();
  out.tickMoves = read() !== first;
  const noon = vizTest.water();
  vizTest.setTick(__NIGHT__); await frames();
  const night = vizTest.water();
  out.noonColour = noon.colour; out.nightColour = night.colour;
  out.raycast = noon.raycast; out.names = noon.names; out.count = noon.count; out.visible = noon.visible;
  VIZ.setQuality("low"); await frames();
  return JSON.stringify(out);
})()
""".replace("__FRAMES__", _AWAIT_FRAMES)

# Windows, lamps and smoke: the glow follows the daylight (0 at noon, 0.9 at night), the smoke shows
# at night and from medium up, and catches up after being hidden; the yard props keep off the
# agents' slots and cannot be picked.
BUILDINGS_CHECK = """
(async () => {
  const frames = async () => { __FRAMES__ __FRAMES__ };
  const out = {};
  const M = VIZ.world.drawn.matrix.constructor;
  VIZ.setQuality("medium");
  vizTest.setTick(__NOON__); await frames();
  out.noon = vizTest.nightLights();
  vizTest.setTick(__NIGHT__); await frames();
  out.night = vizTest.nightLights();
  const smoke = VIZ.world.smoke, m = new M();
  const y0 = () => { smoke.mesh.getMatrixAt(0, m); return m.elements[13]; };
  out.shown = [smoke.group.visible, smoke.mesh.visible, VIZ.world.optional.get("smoke").minLevel];
  // hidden by hand while the time moves, then shown: only render()'s sync() can bring it to the new time
  smoke.group.visible = false; vizTest.setTick(__NIGHT2__); await frames();
  const stale = y0();
  smoke.group.visible = true; VIZ.requestRender(); await new Promise((r) => requestAnimationFrame(r));
  out.smokeSync = [stale, y0(), smoke.positions(VIZ.playbackTime())[0][1]];
  VIZ.setQuality("low"); await frames();
  out.low = vizTest.nightLights();
  vizTest.setTick(__NOON__); await frames();
  const props = VIZ.world.props, clear = VIZ.agentClearPoints();
  // a bed beside the door of every home and shop, with the real agent slots in the way
  const soil = props.children.find((c) => c.name === "soil"), spots = Array.from({ length: soil.count }, (_, i) => (soil.getMatrixAt(i, m), [m.elements[12], m.elements[14]]));
  out.beds = Object.entries(VIZ.digest.layout.locations).filter(([, l]) => l.kind === "home" || l.kind === "commercial")
    .map(([id, l]) => [id, Math.min(...spots.map((p) => Math.hypot(p[0] - l.door[0], p[1] - l.door[1])))]);
  // from each slot to the nearest bed's box (a unit cube scaled and turned by the instance matrix)
  const boxDist = (i, px, pz) => {
    soil.getMatrixAt(i, m);
    const e = m.elements, s = [0, 4, 8].map((k) => Math.hypot(e[k], e[k + 1], e[k + 2])), inv = m.clone().invert().elements;
    const ux = inv[0] * px + inv[8] * pz + inv[12] + inv[4] * 0.09, uz = inv[2] * px + inv[10] * pz + inv[14] + inv[6] * 0.09;
    return Math.hypot(Math.max(Math.abs(ux) * s[0] - s[0] / 2, 0), Math.max(Math.abs(uz) * s[2] - s[2] / 2, 0));
  };
  out.bedClear = Math.min(...Array.from({ length: soil.count }, (_, i) => Math.min(...clear.map((c) => boxDist(i, c[0], c[1])))));
  const points2 = props.children.filter((c) => c.name !== "soil" && c.name !== "flowers").flatMap((c) => Array.from({ length: c.count }, (_, i) => (c.getMatrixAt(i, m), [m.elements[12], m.elements[14]])));
  // lamps: 2.2 from every slot point, and 3.0 from the door of every place an agent ever stands at
  const lampPosts = props.children.find((c) => c.name === "lamp-posts");
  const lampAt = Array.from({ length: lampPosts.count }, (_, i) => (lampPosts.getMatrixAt(i, m), [m.elements[12], m.elements[14]]));
  const used = new Set(VIZ.digest.ticks.flatMap((t) => Array.isArray(t.loc) ? t.loc : []).filter((id) => typeof id === "string"));
  const usedDoors = Object.entries(VIZ.digest.layout.locations).filter(([id, l]) => used.has(id) && Array.isArray(l.door)).map(([, l]) => l.door);
  const placed = props.userData, firstPath = placed.lamps.length - placed.pathLamps;
  out.lamps = {
    count: lampAt.length, doors: usedDoors.length, pathLamps: placed.pathLamps, spaced: placed.spacedLamps,
    // each path lamp's nearest other lamp (the square's corner lamps come first)
    spacing: Math.min(...lampAt.slice(firstPath).map((p, i) => Math.min(...lampAt.filter((_, j) => j !== firstPath + i).map((q) => Math.hypot(q[0] - p[0], q[1] - p[1]))))),
    clear: Math.min(...lampAt.flatMap((p) => clear.map((c) => Math.hypot(c[0] - p[0], c[1] - p[1])))),
    door: Math.min(...lampAt.flatMap((p) => usedDoors.map((d) => Math.hypot(d[0] - p[0], d[1] - p[1])))),
  };
  out.props = {
    names: props.children.map((c) => c.name), counts: props.children.map((c) => c.count), inScene: props.parent === VIZ.world.root,
    visibleAtLow: props.visible && props.children.every((c) => c.visible),
    clear: clear.length, near: points2.filter((p) => clear.some((c) => Math.hypot(c[0] - p[0], c[1] - p[1]) < 1.0)).length,
    raycast: props.children.concat([smoke.mesh]).every((c) => c.raycast.length === 0 && c.raycast() === undefined),
  };
  return JSON.stringify(out);
})()
""".replace("__FRAMES__", _AWAIT_FRAMES)

SCENERY_CHECK = """
(async () => {
  const frames = async () => { __FRAMES__ __FRAMES__ };
  const out = {};
  const placed = () => Array.from({ length: vizTest.agentCount() }, (_, a) => vizTest.agentWorld(a)).filter((p) => p).length;
  VIZ.setQuality("low");
  vizTest.setTick(__BUSY__); await frames();
  const blobs = VIZ.world.blobs, scatter = VIZ.world.optional.get("scatter");
  out.busy = [vizTest.blobCount(), placed()];
  vizTest.setTick(0); await frames();
  out.first = [vizTest.blobCount(), placed()];
  vizTest.setTick(__BUSY__); await frames();
  out.low = [vizTest.look().scatterCount, vizTest.look().quality];
  VIZ.setQuality("high"); await frames();
  const high = vizTest.look();
  out.high = [high.scatterCount, high.quality, scatter.minLevel, scatter.object.children.reduce((n, c) => n + c.count, 0), vizTest.blobCount()];
  out.blob = {
    depthWrite: blobs.material.depthWrite, opacity: blobs.material.opacity, transparent: blobs.material.transparent, colour: blobs.material.color.getHex(),
    order: blobs.renderOrder, raycast: blobs.raycast.length === 0 && blobs.raycast() === undefined, inScene: Boolean(blobs.parent), visible: blobs.visible,
    spriteOrder: VIZ.world.scene.getObjectByName("agents").children[0].renderOrder, count: blobs.count,
  };
  out.scatter = {
    raycast: scatter.object.children.every((c) => c.raycast.length === 0 && c.raycast() === undefined),
    shadows: scatter.object.children.map((c) => [c.castShadow, c.receiveShadow]),
    inScene: scatter.object.parent === VIZ.world.root,
  };
  // each blob sits under its agent
  const M = blobs.instanceMatrix.constructor, m = new (VIZ.world.drawn.matrix.constructor)();
  const under = [];
  for (let a = 0; a < vizTest.agentCount(); a++) {
    const p = vizTest.agentWorld(a);
    blobs.getMatrixAt(a, m);
    under.push(p ? [Math.hypot(m.elements[12] - p[0], m.elements[14] - p[2]) < 1e-6, m.elements[13] >= 0.03 - 1e-9 && m.elements[13] < 0.2, m.elements[0] > 0] : [m.elements[0] === 0]);
  }
  out.under = under;
  VIZ.setQuality("low"); await frames();
  out.backLow = [vizTest.look().scatterCount, vizTest.blobCount()];
  return JSON.stringify(out);
})()
""".replace("__FRAMES__", _AWAIT_FRAMES)

# Always run, smoke run included (Task H4): the page at High, the only level that shows everything
# (shadows from a 2048 map, scatter, clouds, smoke), drawn for two frames, then back at the level
# before and drawn again, with one call each into the clouds, water, night lights and people. It
# reads little: the point is that a throw or console error at High fails every smoke test of the
# page (assert_clean), now that the scene checks that drew at High run only in the full tier.
HIGH_FRAME_CHECK = """
(async () => {
  const frames = async () => { __FRAMES__ __FRAMES__ };
  const before = VIZ.quality(), w = VIZ.world;
  VIZ.setQuality("high"); await frames();
  const high = vizTest.look();
  w.sky.objects.clouds.sync(w.camera.position);
  const water = vizTest.water(), lights = vizTest.nightLights(), look = vizTest.appearance(0);
  VIZ.setQuality(before); await frames();
  return JSON.stringify({ before, high: [high.quality, high.shadows, high.scatterCount > 0], after: [VIZ.quality(), vizTest.look().shadows],
                          water: water.count > 0, glows: lights.glows.length > 0, look: typeof look === "object" && look !== null });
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


# People: seeded looks; the shirt keeps the household colour. Pixels are read from each sprite's
# canvas in drawing units (x 0-127, y 0-255); the shirt's body is x 34-94, y 128-204.
PEOPLE_CHECK = """
(() => {
  const out = { looks: [], shirt: [], head: [], freckle: [] };
  for (let a = 0; a < vizTest.agentCount(); a++) {
    out.looks.push(vizTest.appearance(a));
    out.freckle.push(vizTest.texturePixel(a, 49, 107)); // inside the first freckle, when there are freckles
    const shirt = [];
    for (let y = 134; y <= 198; y += 4) for (let x = 38; x <= 90; x += 4) shirt.push(vizTest.texturePixel(a, x, y));
    out.shirt.push(shirt);
    const head = [];
    for (let y = 60; y <= 124; y += 2) for (let x = 36; x <= 92; x += 2) head.push(vizTest.texturePixel(a, x, y));
    out.head.push(head.join(""));
  }
  return JSON.stringify(out);
})()
"""

HOUSEHOLD_COLOURS = [0xD9483B, 0x2F7FD6, 0x3AA55D, 0xE39B2D, 0x8E5BD1, 0x1FB3B3, 0xD6589F, 0x7A8F2A, 0xA4642F, 0x4A5BD6, 0xC9B324, 0x2E8F77]


def _full_tier_test_selected(request: pytest.FixtureRequest, fixture: str) -> bool:
    """Whether this session runs a test that uses `fixture` and is not in the smoke subset (a test
    deep and --browser-full run, or one picked by hand); never in the fast tier's smoke run."""
    return any(fixture in getattr(item, "fixturenames", ()) and item.get_closest_marker("browser_smoke") is None
               for item in request.session.items)  # fmt: skip


@pytest.fixture(scope="module")
def agents_page(viz_town_run, tmp_path_factory, request):
    """One Chromium launch on the reference town for the agent, slot, sky and playback checks.

    The scene checks that only full-tier tests read (the cloud sweep, the water, the buildings at
    night, the scenery at High and the people: about 2.9 s of the page on 2 cores) come after
    every other step, in the same launch, and run only when a selected test needs them (Task H4):
    deep and --browser-full run them and their assertions; the smoke run (scripts/ci fast) does
    not. The smoke run still draws the page at High and back (high_frame, about 0.3 s), with one
    call into the clouds, water, night lights and people, under every smoke test's assert_clean,
    but it no longer checks what the scene checks assert. The steps before them see the same page
    either way."""
    tmp = tmp_path_factory.mktemp("agents")
    html = write_html(viz_town_run, tmp / "town.html")
    digest = _digest(html)
    ticks = digest["ticks"]
    t_move = next(t for t in range(1, len(ticks)) if ticks[t]["loc"] != ticks[t - 1]["loc"])
    busy = max(range(len(ticks)), key=lambda t: (max(Counter(ticks[t]["loc"]).values()), -t))
    night = next(i for i, r in enumerate(ticks) if r["hour"] is not None and (r["hour"] >= 21 or r["hour"] < 5))
    night2 = next(i for i, r in enumerate(ticks) if i > night and r["hour"] is not None and (r["hour"] >= 21 or r["hour"] < 5))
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
        ("stable", _eval("JSON.stringify(VIZ.digest.ticks.map((_, i) => Array.from({ length: vizTest.agentCount() },"
                         " (_, a) => VIZ.agentPositionAt(a, i, 1))))")),
        ("toward", _eval(TOWARD_CHECK)),
        ("sky", _eval(ANIMATED_SKY_CHECK.replace("__NIGHT__", str(night)).replace("__NOON__", str(noon)))),
        ("ticks", _eval(TICKS_CHECK.replace("__TICKS__", json.dumps([[t, t in (0, first, night, noon)] for t in sorted({0, first - 1, first, night, noon, mixed})])))),
        ("scrub_sky", _eval(SKY_CHECK)),
        ("a11y", _eval(A11Y_CHECK)),
        ("high_frame", _eval(HIGH_FRAME_CHECK)),
        *([
            ("clouds_near", _eval(CLOUDS_NEAR_CHECK.replace("__NOON__", str(noon)))),
            ("water", _eval(WATER_CHECK.replace("__NIGHT__", str(night)).replace("__NOON__", str(noon)))),
            ("buildings", _eval(BUILDINGS_CHECK.replace("__NIGHT__", str(night)).replace("__NIGHT2__", str(night2)).replace("__NOON__", str(noon)))),
            ("scenery", _eval(SCENERY_CHECK.replace("__BUSY__", str(busy)))),
            ("people", _eval(PEOPLE_CHECK)),
        ] if _full_tier_test_selected(request, request.fixturename) else []),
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
    # the page drew at High and came back to Low without a throw or console error (assert_clean)
    assert json.loads(r["high_frame"]) == {"before": "low", "high": ["high", True, True], "after": ["low", False],
                                           "water": True, "glows": True, "look": True}  # fmt: skip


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


def _stable_slots(ticks: list[dict], locations: dict) -> tuple[list[list], dict]:
    """The slot rule restated: per tick each agent's slot index (None when not placed). A stayer
    keeps its slot; arrivals, in agent index order, take the lowest free one; leavers free theirs.
    Also the slots each place's rings are laid out for: the most it uses at any tick."""
    out, count, before, before_loc = [], {}, [], []
    for row in ticks:
        locs = [x if x in locations else None for x in row["loc"]]
        index = [None] * len(locs)
        used: dict[str, set] = {}
        for a, loc in enumerate(locs):
            if loc is not None and a < len(before_loc) and before_loc[a] == loc:
                index[a] = before[a]
                used.setdefault(loc, set()).add(before[a])
        for a, loc in enumerate(locs):
            if loc is not None and index[a] is None:
                index[a] = min(set(range(len(locs) + 1)) - used.get(loc, set()))
                used.setdefault(loc, set()).add(index[a])
        for a, loc in enumerate(locs):
            if loc is not None:
                count[loc] = max(count.get(loc, 0), index[a] + 1)
        out.append(index)
        before, before_loc = index, locs
    return out, count


@needs_browser
def test_stayers_keep_their_slots(agents_page):
    """An agent who stays at a place stands still while others arrive or leave (it keeps its slot,
    the place's rings are laid out for its largest crowd); every position is the restated rule."""
    assert_clean(agents_page["out"])
    digest = agents_page["digest"]
    ticks, locations = digest["ticks"], digest["layout"]["locations"]
    seen = json.loads(agents_page["r"]["stable"])
    index, count = _stable_slots(ticks, locations)
    crowd_changed = 0
    for i, row in enumerate(ticks):
        for a, loc in enumerate(row["loc"]):
            if loc not in locations:
                assert seen[i][a] is None
                continue
            door, phi = locations[loc]["door"], math.radians(locations[loc]["angle"] + 180)
            nx, nz = math.cos(phi), math.sin(phi)
            dx, dz = _expected_slot(index[i][a], count[loc])
            assert seen[i][a] == pytest.approx([door[0] + dx * -nz + dz * nx, 0.05, door[1] + dx * nx + dz * nz]), (i, a)
            if i and ticks[i - 1]["loc"][a] == loc:
                assert seen[i][a] == seen[i - 1][a], (i, a)  # a stayer never jumps
                crowd_changed += Counter(ticks[i - 1]["loc"])[loc] != Counter(row["loc"])[loc]
        placed = [tuple(p) for p in seen[i] if p is not None]
        assert len(placed) == len(set(placed)), i  # distinct slots
    assert crowd_changed  # the reference run has stayers whose crowd changed around them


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
@pytest.mark.browser_smoke
def test_animated_sky(agents_page):
    assert_clean(agents_page["out"])
    sky = json.loads(agents_page["r"]["sky"])
    night, noon = sky["night"], sky["noon"]
    assert night["starsOpacity"] > 0.5 and night["starsVisible"]
    assert night["sunVisible"] is False and night["moonVisible"] is True
    assert noon["starsOpacity"] == 0 and noon["sunVisible"] is True and noon["moonVisible"] is False
    assert noon["cloudX"] == sky["noonAgain"]  # paused: nothing drifts
    assert night["cloudX"] != noon["cloudX"]  # a different tick is a different playback time
    assert sky["quality"] == ["low", "medium"] and sky["lowClouds"] is False and noon["cloudsVisible"] is True
    assert sky["mediumClouds"] is True and sky["backLow"] is False  # the optional group follows the level
    # the default camera: the horizon 10-22% down from the top, the whole island in view, and the
    # sun by day, the moon and some stars by night, inside the viewport
    for key in ("nightView", "noonView"):
        assert sky[key]["island"] is True and 0.10 <= sky[key]["horizon"] <= 0.22, sky[key]
    assert sky["nightView"]["stars"] >= 5 and sky["nightView"]["moon"] is True, sky["nightView"]
    assert sky["noonView"]["sun"] is True and sky["noonView"]["moon"] is False, sky["noonView"]
    assert sky["defaultOrbit"][0] == pytest.approx(1.31) and sky["defaultOrbit"][1] == 45
    off_before, off_after, t_before, t_after = sky["cloudSync"]
    assert t_after > t_before and off_after == pytest.approx(off_before, abs=1e-6)  # the first frame shows the new time
    assert all(abs(x) < 1 for x in sky["sunClamp"]), sky["sunClamp"]  # the sun's whole sweep is inside the view
    assert 10 <= noon["cloudCount"]
    assert noon["raycast"] is True  # sky scenery is excluded from picking


@needs_browser
def test_clouds_keep_away_from_the_camera(agents_page):
    """No cloud cube is drawn within the gap (30) of the camera anywhere the orbit can put it:
    zoomed all the way out at either polar limit or a tilt that reaches the band, at every pan
    corner; the cubes there shrink away instead. render() fades them itself, and the default view
    keeps every cube whole."""
    assert_clean(agents_page["out"])
    c = json.loads(agents_page["r"]["clouds_near"])
    assert c["visible"] is True and c["gap"] == 30
    now, want = c["orbit"]
    assert now["target"] == want["target"] and now["distance"] == pytest.approx(want["distance"]), c["orbit"]  # the scan is at the default view
    assert now["polar"] == pytest.approx(want["polar"]) and now["azimuth"] == pytest.approx(want["azimuth"]), c["orbit"]
    d = c["atDefault"]
    assert d["count"] >= 10 and d["gone"] == 0 and d["shrunk"] == 0, d  # clouds still show, whole, from the default view
    sweep = c["sweep"]
    assert sweep["cases"] == 7 * 32 * 9 and sweep["distance"] == 200, sweep
    assert sweep["nearest"] >= 30 - 1e-6, sweep  # no drawn cube within the gap of any extreme camera
    assert sweep["faded"] > 0 and sweep["worst"]["gone"] > 0, sweep  # the sweep did reach the band
    assert c["whole"] == 0, c
    r = c["rendered"]
    assert r["gone"] == sweep["worst"]["gone"] and r["nearest"] >= 30 - 1e-6, (r, sweep["worst"])


@needs_browser
@pytest.mark.browser_smoke
def test_dome_matches_fog_seam(agents_page):
    """Fog mixes in after tone mapping, so fully fogged terrain is exactly the fog colour. The
    dome therefore is not tone mapped either, replaces the raw background, and its horizon
    vertices are exactly the fog colour: no seam where far terrain meets the sky."""
    assert_clean(agents_page["out"])
    noon = json.loads(agents_page["r"]["sky"])["noon"]
    assert noon["domeToneMapped"] is False and noon["background"] is None
    assert noon["bottom"] == pytest.approx(noon["fog"], abs=1e-6)


# The sky on a big island, seen from as far as the camera can get: zoomed all the way out and
# panned to the corner of the pan limit, looking back across the island (the dome's far side is
# then furthest away). The clear colour is set to the page's background first, so a dome cut by
# the far plane would show the page through it; then the canvas's centre column is read back over
# the top sixth of the view (the sky above the horizon, which is about 18% down). setSky also clears to the horizon colour (a fallback for any gap).
BIG_SKY_CHECK = """
(async () => {
  __FRAMES__ __FRAMES__
  const out = {}, w = VIZ.world, o = VIZ.orbit, gl = w.renderer.getContext();
  VIZ.setSky(12);
  const C = w.renderer.getClearColor(new w.sky.colour.constructor());
  out.clear = C.getHex() === w.sky.colour.getHex();
  out.radius = w.layout.radius;
  o.distance = 1e6; o.target.set(1e6, 0, 1e6); o.pan(0, 0); o.update();
  out.camera = [o.distance, o.target.x, o.target.z, w.camera.position.length()];
  w.renderer.setClearColor(0x10161c); // the page's own background
  w.dirty = true; VIZ.render();
  const px = new Uint8Array(4), column = [];
  for (let k = 1; k <= 10; k++) {
    gl.readPixels(gl.drawingBufferWidth >> 1, Math.round(gl.drawingBufferHeight * (1 - k / 60)), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    column.push(Array.from(px.slice(0, 3)));
  }
  out.column = column;
  out.follows = w.sky.objects.group.position.distanceTo(w.camera.position);
  VIZ.setSky(12);
  return JSON.stringify(out);
})()
""".replace("__FRAMES__", _AWAIT_FRAMES)


@needs_browser
def test_sky_covers_big_island_at_max_zoom(viz_town_run, tmp_path):
    """Important 1 of the final review: on a big island (radius 130) the camera can sit about 2R
    + 200 from the origin. The dome, stars and discs follow the camera (a skybox), so the far plane
    never cuts them: zoomed out and panned to a corner, the upper sky down the centre of the view
    is the dome, never the page background showing through a hole."""
    html = write_html(viz_town_run, tmp_path / "town.html")
    digest = _digest(html)
    digest["layout"]["radius"] = 130.0  # the same town on a much bigger island
    big = tmp_path / "big.html"
    big.write_text(html.read_text(encoding="utf-8"), encoding="utf-8")
    _rewrite_digest(big, digest)
    out, r = _run_steps(big, [("ready", {"do": "wait_ready"}), ("sky", _eval(BIG_SKY_CHECK))])
    assert_clean(out)
    sky = json.loads(r["sky"])
    assert sky["radius"] == 130 and sky["clear"] is True, sky
    distance, tx, tz, from_origin = sky["camera"]
    assert distance == 200 and tx == pytest.approx(156) and tz == pytest.approx(156), sky["camera"]
    assert from_origin > 400, sky["camera"]  # the old dome's far side (radius 900) was then past the far plane (1200)
    assert sky["follows"] == pytest.approx(0, abs=1e-6)
    page = (0x10, 0x16, 0x1C)
    for rgb in sky["column"]:
        assert sum(abs(a - b) for a, b in zip(rgb, page, strict=True)) > 60, sky["column"]  # sky, not the page


@needs_browser
@pytest.mark.browser_smoke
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
@pytest.mark.browser_smoke
def test_scrub_moves_the_sky_and_the_text_summary(agents_page):
    """Scrubbing to a night tick darkens the sky, a tick with no logged hour shows noon, and the
    canvas's accessible name and text summary (digest data only) follow the shown tick. On this
    DPR 1 page since Task H4: in the page-load test, at DPR 2, its frames cost about 1 s more."""
    assert_clean(agents_page["out"])
    r = agents_page["r"]
    sky = json.loads(r["scrub_sky"])
    assert sky["night"][0] >= 21 or sky["night"][0] <= 5
    assert sky["night"][1] < sky["noon"][1]  # scrubbing to a night tick darkens the sky
    assert sky["noon"][1] == pytest.approx(sky["noonRef"])
    assert sky["nullHour"] == pytest.approx(sky["noonRef"])  # no logged hour: noon, nothing invented
    a11y = json.loads(r["a11y"])
    assert a11y["role"] == "img" and "island" in a11y["label"]
    # visually hidden: one clipped 1px box, kept on one line (.logtext must not make it wrap)
    assert a11y["cls"] == "sr-only logtext" and a11y["hidden"] == ["absolute", "1px", "1px", "hidden", "nowrap"]
    digest = agents_page["digest"]
    layout = digest["layout"]
    for kind in {loc["kind"] for loc in layout["locations"].values()}:
        n = sum(1 for loc in layout["locations"].values() if loc["kind"] == kind)
        assert f"{n} {kind}" in a11y["at0"]
    assert "12 agents" in a11y["at0"] and "32 ticks" in a11y["at0"]
    assert "Day 1, 07:00" in a11y["at0"] and "Day 2, 09:00" in a11y["at9"] and "Day 1, 07:00" not in a11y["at9"]
    # the agents at the shown tick, from the tick's logged locations
    ticks = digest["ticks"]
    for key, row in (("at0", ticks[0]), ("at9", ticks[9])):
        counts = Counter(x for x in row["loc"] if x is not None)
        busiest, most = max(sorted(counts.items()), key=lambda kv: kv[1])
        name = layout["locations"][busiest]["name"]
        expected = f"{sum(counts.values())} agents at {len(counts)} locations, most at {name} ({most})."
        assert expected in a11y[key], (expected, a11y[key])
        # and, place by place, who is there (12 agents: all named)
        agents = digest["agents"]
        for loc_id in counts:
            here = ", ".join(agents[a]["name"] for a, x in enumerate(row["loc"]) if x == loc_id)
            assert f"At {layout['locations'][loc_id]['name']}: {here}." in a11y[key], (loc_id, a11y[key])
        assert "more." not in a11y[key]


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
        ("toggle", _eval("(() => { const b = document.getElementById('overlay-toggle'); b.click();"
                         " return [b.hidden, b.disabled, b.title, b.getAttribute('aria-label'), b.getAttribute('aria-pressed')]; })()")),
        ("look", _eval("[vizTest.look().quality, document.getElementById('quality-select').disabled]")),
    ])  # fmt: skip
    assert_clean(out)
    assert r["look"] == ["low", False]  # the quality control works without ticks
    # no graph snapshot logged: the overlay toggle is shown but disabled, and says why
    hidden, disabled, title, label, pressed = r["toggle"]
    assert hidden is False and disabled is True and pressed == "false"
    assert "No relationship data in this run" in title and "no relationship data in this run" in label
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


# --- social replay: bubbles, arcs, shocks, piles, rules ----------------------------------------
# Ticks are indices into digest.ticks; records are matched on ticks[i]["t"]. Expected values are
# computed here from the digest (and, for votes, from the sim's own logged rule events).

OMITTED = "(text omitted: run too large)"
STATUS = {"proposed": "pending", "adopted": "adopted", "rejected": "rejected"}

# Everything the social layer shows at the current tick and phase, as JSON.
SOCIAL_RECORD = """JSON.stringify({
  visible: vizTest.visibleBubbles(), bubbles: vizTest.bubbleTexts(), arcs: vizTest.arcCount(), banner: vizTest.bannerText(),
  marked: vizTest.markedAgents(), about: vizTest.aboutAgents(),
  piles: VIZ.digest.resources.map((r) => [r.id, vizTest.pileStock(r.id), vizTest.pileHeight(r.id), vizTest.pileTitle(r.id)]),
  signs: vizTest.signCount(), info: Object.fromEntries(VIZ.digest.rules.map((r) => [r.id, vizTest.signInfo(r.id)])),
  floaters: vizTest.floaterTexts().sort(), votes: vizTest.voteMarks().sort(),
  dom: ["#bubbles", "#banner", "#floaters"].map((s) => document.querySelector(s).children.length),
  objects: VIZ.world.scene.getObjectByName("social").children.filter((c) => c.visible && (c.count === undefined || c.count > 0)).length,
  positions: Array.from({ length: vizTest.agentCount() }, (_, a) => vizTest.agentWorld(a)) })"""


# At tick __I__ (paused), pan the camera so the speakers sweep across the view, past its edges;
# after each move record every shown bubble's anchor and box (vizTest.bubbleBoxes). The orbit
# target is restored afterwards.
EDGE_BUBBLES = """(async () => {
  vizTest.setTick(__I__);
  const o = VIZ.orbit, keep = o.target.clone(), cam = VIZ.world.camera, out = [];
  const right = new THREE_V(), fwd = new THREE_V();
  for (const dx of [-36, -27, -18, -9, 0, 9, 18, 27, 36]) for (const dz of [-24, 0, 24]) {
    o.target.copy(keep); o.update(); cam.updateMatrixWorld();
    right.setFromMatrixColumn(cam.matrixWorld, 0).setY(0).normalize();
    fwd.setFromMatrixColumn(cam.matrixWorld, 2).setY(0).normalize();
    o.target.addScaledVector(right, dx).addScaledVector(fwd, dz); o.update();
    __FRAMES__
    out.push(vizTest.bubbleBoxes());
  }
  o.target.copy(keep); o.update(); __FRAMES__
  return JSON.stringify(out);
})()""".replace("THREE_V", "VIZ.world.camera.position.constructor").replace("__FRAMES__", _FRAMES)


def _at(i: int, phase: float | None = None) -> str:
    """JS: show tick index i (paused, phase 1, or the given phase) and record the social layer."""
    set_phase = "" if phase is None else f" VIZ.state.phase = {phase};"
    return f"(() => {{ vizTest.setTick({i});{set_phase} return {SOCIAL_RECORD}; }})()"


def _js_round(x: float) -> int:
    """JS Math.round (halves round up), not Python's round (halves to even)."""
    return math.floor(x + 0.5)


def _index(digest: dict, t: int) -> int:
    return next(i for i, row in enumerate(digest["ticks"]) if row["t"] == t)


def _shocks(digest: dict, kind: str) -> list[dict]:
    return [s for s in digest["shocks"] if s["type"] == kind]


def _rings(digest: dict, i: int) -> tuple[list[int], list[int]]:
    """Target and about rings at tick index i: shocks from their tick through their day's last tick."""
    ticks, t_value = digest["ticks"], digest["ticks"][i]["t"]
    last = {}
    for row in ticks:
        last[row["day"]] = max(row["t"], last.get(row["day"], row["t"]))
    targets, about = set(), set()
    for s in digest["shocks"]:
        if s["t"] <= t_value <= last.get(s["day"], s["t"]):
            targets.update(s["targets"])
            about.update(s["about"])
    return sorted(targets), sorted(about)


def _signs(digest: dict, i: int) -> dict[str, dict]:
    """The rule signs at tick index i: {id: {loc, status, yes, no}}, the votes replayed like the
    sim's `rule.votes` (proposer seeded yes, each later vote replaces the agent's earlier one)."""
    t_value, last = digest["ticks"][i]["t"], digest["ticks"][-1]["t"]
    rules, out = digest["rules"], {}
    for r in rules:
        if r["event"] != "proposed" or r["id"] in out:
            continue
        close = next((x for x in rules if x["id"] == r["id"] and x["event"] in ("adopted", "rejected") and x["t"] >= r["t"]), None)
        if not r["t"] <= t_value <= (close["t"] if close else last):
            continue
        status = None
        for x in rules:
            if x["id"] == r["id"] and x["t"] <= t_value:
                status = STATUS[x["event"]]
        votes = {} if r["proposer"] is None else {r["proposer"]: True}
        for v in digest["votes"]:
            if v["rule"] == r["id"] and v["t"] <= t_value:
                votes[v["a"]] = v["yes"]
        yes = sum(votes.values())
        out[r["id"]] = {"loc": r["loc"], "status": status, "yes": yes, "no": len(votes) - yes}
    return out


PENDING_SIGNS = 3
# Hidden-rule id lists for the "+k more pending" board text: one id, a few that fit, many that do
# not, and ids longer than the per-id clip.
MORE_CASES = [["r07"], ["r1", "r2", "r3", "r4"], [f"r{k:02d}" for k in range(40)], ["x" * 30, "y" * 30, "z" * 30, "w" * 30]]


def _more_lines(ids: list[str]) -> list[str]:
    """The board's lines restated: the count, then the ids (clipped to 12 code points) joined by
    commas, at most 20 code points a line on 3 lines, the last ending in "…" when not all fit."""
    tokens = [i if len(i) <= 12 else i[:12] + "…" for i in ids]
    lines, k = [], 0
    while k < len(tokens) and len(lines) < 3:
        line = tokens[k]
        k += 1
        while k < len(tokens) and len(line + ", " + tokens[k]) <= 20:
            line += ", " + tokens[k]
            k += 1
        lines.append(line)
    if k < len(tokens):
        last = lines.pop().split(", ")
        while last and len(", ".join(last) + ", …") > 20:
            last.pop()
        lines.append(", ".join(last) + ", …" if last else "…")
    return [f"+{len(ids)} more pending", *lines]


def _boards(digest: dict, i: int) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """The signs drawn at tick index i ({id: info}) and the pending rules counted on each
    location's "+k more pending" board ({loc: [ids]}): per location every decided sign, and the
    PENDING_SIGNS most recent pending ones (latest proposal first, later record first on a tie)."""
    signs = _signs(digest, i)
    first = {}
    for k, r in enumerate(digest["rules"]):
        if r["event"] == "proposed":
            first.setdefault(r["id"], (r["t"], k))
    by_loc: dict[str, list[str]] = {}
    for rid, info in signs.items():
        by_loc.setdefault(info["loc"], []).append(rid)
    drawn, hidden = {}, {}
    for loc, ids in by_loc.items():
        pending = sorted((x for x in ids if signs[x]["status"] == "pending"), key=lambda x: first[x], reverse=True)
        for rid in [x for x in ids if signs[x]["status"] != "pending"] + pending[:PENDING_SIGNS]:
            drawn[rid] = signs[rid]
        if pending[PENDING_SIGNS:]:
            hidden[loc] = pending[PENDING_SIGNS:]
    return drawn, hidden


def _floaters(digest: dict, i: int) -> list[str]:
    t_value = digest["ticks"][i]["t"]
    out = []
    for res in digest["resources"]:
        for t, _a, op, amount, secret in res["ledger"]:
            if t == t_value:
                sign = {"contribute": "+", "take": "−"}[op]
                out.append(f"{sign}{amount:g} {res['name']}" + (" \U0001f512" if secret else ""))
    return sorted(out)


def _events(run: Path) -> list[dict]:
    path = run / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_events(run: Path, events: list[dict]) -> None:
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def _insert_at_tick(events: list[dict], tick: int, new: dict) -> None:
    """Insert `new` right after the tick event of `tick`."""
    k = next(k for k, e in enumerate(events) if e.get("type") == "tick" and e.get("tick") == tick)
    events.insert(k + 1, new)


# Where a pile label and a speech bubble overlap (the first tick where they do, default camera):
# which one is on top there. Both are click-through, so for the probe only the two nodes'
# pointer-events are switched on, and restored after.
STACK_CHECK = """(async () => {
  const visible = (sel) => [...document.querySelectorAll(sel)].filter((n) => !n.hidden);
  for (let i = 0; i < vizTest.nTicks(); i++) {
    vizTest.setTick(i); __FRAMES__
    for (const label of visible('#pile-labels .pile-label')) for (const bubble of visible('#bubbles .bubble')) {
      const p = label.getBoundingClientRect(), q = bubble.getBoundingClientRect();
      const left = Math.max(p.left, q.left), right = Math.min(p.right, q.right), top = Math.max(p.top, q.top), bottom = Math.min(p.bottom, q.bottom);
      if (left >= right || top >= bottom) continue;
      const nodes = [label, bubble];  // their layers stay click-through
      nodes.forEach((n) => { n.style.pointerEvents = 'auto'; });
      const hit = document.elementFromPoint((left + right) / 2, (top + bottom) / 2);
      nodes.forEach((n) => { n.style.pointerEvents = ''; });
      return JSON.stringify({ tick: i, label: label.textContent, top: hit === label ? 'label' : hit === bubble ? 'bubble' : String(hit && hit.id),
        after: !!(document.getElementById('bubbles').compareDocumentPosition(document.getElementById('pile-labels')) & Node.DOCUMENT_POSITION_FOLLOWING),
        pe: getComputedStyle(label).pointerEvents });
    }
  }
  return JSON.stringify(null);
})()""".replace("__FRAMES__", _FRAMES)


def _evidence_shot(ev: Path, digest: dict, i: int) -> list[tuple[str, dict]]:
    """viz-social.png: the exclusion tick, the camera close over the shock's targets."""
    targets = _shocks(digest, "exclusion")[0]["targets"]
    js = f"""(async () => {{
      vizTest.setTick({i}); const pts = {json.dumps(targets)}.map((a) => vizTest.agentWorld(a)).filter((p) => p);
      VIZ.orbit.target.set(pts.reduce((s, p) => s + p[0], 0) / pts.length, 0, pts.reduce((s, p) => s + p[2], 0) / pts.length);
      VIZ.orbit.distance = 34; VIZ.orbit.update(); {_FRAMES} return document.getElementById('scene-summary').textContent; }})()"""
    return [("shot_frames", _eval(js)), ("shot", {"do": "screenshot", "path": str(ev / "viz-social.png")})]


def _signs_shot(ev: Path, digest: dict) -> list[tuple[str, dict]]:
    """viz-signs-capped.png: close on the place with the most pending rules not drawn, at that tick."""
    i, loc = max(((i, loc) for i in range(len(digest["ticks"])) for loc in _boards(digest, i)[1]),
                 key=lambda x: (len(_boards(digest, x[0])[1][x[1]]), -x[0]))
    js = f"""(async () => {{ vizTest.setTick({i}); const f = VIZ.doorFrame({json.dumps(loc)});
      VIZ.orbit.target.set(f.door[0] - 4 * f.tx + 2 * f.nx, 1, f.door[1] - 4 * f.tz + 2 * f.nz); VIZ.orbit.distance = 16;
      VIZ.orbit.update(); {_FRAMES} return true; }})()"""
    return [("signs_frames", _eval(js)), ("signs_shot", {"do": "screenshot", "path": str(ev / "viz-signs-capped.png")})]


@pytest.fixture(scope="module")
def social_page(viz_town_run, tmp_path_factory):
    """One Chromium launch on the reference town for the bubble, shock, pile, rule and scrub checks."""
    tmp = tmp_path_factory.mktemp("social")
    html = write_html(viz_town_run, tmp / "town.html")
    digest = _digest(html)
    ticks = digest["ticks"]
    busy = max(range(len(ticks)), key=lambda i: (sum(c["t"] == ticks[i]["t"] for c in digest["conversations"]), -i))
    long_conv = next(c for c in digest["conversations"] if len(c["u"]) >= 3)
    excl, rumour = _shocks(digest, "exclusion")[0], _shocks(digest, "rumour")[0]
    i_excl, i_rumour = _index(digest, excl["t"]), _index(digest, rumour["t"])
    i_next_day = next(i for i, row in enumerate(ticks) if row["day"] == excl["day"] + 1)
    food = next(r for r in digest["resources"] if r["id"] == "food")
    pile_ticks = sorted({0, food["states"][0][0], food["shock_stock"][0][0], food["states"][1][0] - 1, food["states"][1][0]})
    i_ledger = max(range(len(ticks)), key=lambda i: (len(_floaters(digest, i)), -i))
    i_vote = _index(digest, digest["votes"][0]["t"])
    out, r = _run_steps(html, [
        ("ready", {"do": "wait_ready"}),
        ("busy", _eval(_at(busy))),
        ("walking", _eval(_at(busy, 0.2))),
        ("spread", _eval(f"JSON.stringify([0.4, 0.4 + 0.6 * 1.5 / {len(long_conv['u'])}, 0.999, 1].map((p) => "
                         f"(vizTest.setTick({_index(digest, long_conv['t'])}), VIZ.state.phase = p, vizTest.bubbleTexts())))")),
        ("excl", _eval(_at(i_excl))),
        ("excl_next", _eval(_at(i_excl + 1))),
        ("next_day", _eval(_at(i_next_day))),
        ("rumour", _eval(_at(i_rumour))),
        ("piles", _eval("JSON.stringify(" + json.dumps(pile_ticks) + ".map((i) => (vizTest.setTick(i),"
                        " [vizTest.pileStock('food'), vizTest.pileHeight('food'), vizTest.pileTitle('food'), vizTest.pileLabel('food')])))")),
        ("ledger", _eval(_at(i_ledger))),
        ("vote", _eval(_at(i_vote))),
        ("signs", _eval("JSON.stringify(VIZ.digest.ticks.map((_, i) => (vizTest.setTick(i), [vizTest.signCount(),"
                        " Object.fromEntries(VIZ.digest.rules.map((r) => [r.id, vizTest.signInfo(r.id)])), vizTest.moreSigns(),"
                        " VIZ.describeSocial(i)])))")),
        ("marks", _eval("JSON.stringify([...document.querySelectorAll('#shock-ticks option')].map((o) => [o.value, o.label]))"
                        " + '|' + document.getElementById('scrub').getAttribute('list')")),
        ("summary", _eval(f"(async () => {{ vizTest.setTick({i_excl}); {_FRAMES}"
                          " return document.getElementById('scene-summary').textContent; })()")),
        ("logtext", _eval("JSON.stringify(['#tick-label', '#scene-summary', '#shock-ticks option'].map((s) =>"
                          " [s, document.querySelector(s).classList.contains('logtext'),"
                          " getComputedStyle(document.querySelector(s)).unicodeBidi]))")),
        ("layers", _eval("""(async () => { vizTest.setTick(__I__); __FRAMES__
            const b = [...document.querySelectorAll('#bubbles .bubble')].find((n) => !n.hidden).getBoundingClientRect();
            const canvas = document.querySelector('#stage canvas'), view = canvas.getBoundingClientRect();
            const hit = document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2);
            const labels = [...document.querySelectorAll('#pile-labels .pile-label')].filter((n) => !n.hidden).map((n) => {
              const r = n.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;
              const inside = x > view.left && x < view.right && y > view.top && y < view.bottom;
              return [getComputedStyle(n).pointerEvents, inside, inside && document.elementFromPoint(x, y) === canvas]; });
            return JSON.stringify({ pe: ['#bubbles', '#banner', '#floaters', '#pile-labels'].map((s) => getComputedStyle(document.querySelector(s)).pointerEvents),
              bubblePe: getComputedStyle(document.querySelector('#bubbles .bubble')).pointerEvents,
              hit: hit === canvas, labels }); })()""".replace("__I__", str(i_excl))
                         .replace("__FRAMES__", _FRAMES))),
        ("edges", _eval(EDGE_BUBBLES.replace("__I__", str(busy)))),
        ("more_lines", _eval("JSON.stringify(" + json.dumps(MORE_CASES) + ".map((ids) => vizTest.moreLines(ids)))")),
        ("stack", _eval(STACK_CHECK)),  # leaves the page at that tick: the evidence of the stacking
        ("stack_shot", {"do": "screenshot", "path": str(evidence_dir(tmp) / "viz-labels-over-bubbles.png")}),
        ("textures", _eval(f"""(async () => {{ const count = () => VIZ.world.renderer.info.memory.textures, out = [];
            for (const i of [0, {i_excl}, 0, {i_excl}, 0]) {{ vizTest.setTick(i); {_FRAMES} out.push([vizTest.signCount(), count()]); }}
            return out; }})()""")),
        ("scrub0", _eval(_at(0))),
        ("play", _eval("vizTest.setSpeed(8); vizTest.play(); VIZ.state.playing")),
        ("wait", {"do": "wait", "ms": 2000}),
        ("paused", _eval("vizTest.pause(); vizTest.tick()")),
        ("scrub0_again", _eval(_at(0))),
        *_evidence_shot(evidence_dir(tmp), digest, i_excl),
        *_signs_shot(evidence_dir(tmp), digest),
    ])  # fmt: skip
    return {"out": out, "r": r, "digest": digest, "busy": busy, "long_conv": long_conv, "excl": excl, "rumour": rumour,
            "i_excl": i_excl, "i_rumour": i_rumour, "i_next_day": i_next_day, "food": food, "pile_ticks": pile_ticks,
            "i_ledger": i_ledger, "i_vote": i_vote, "html": html}


@needs_browser
def test_bubbles_match_conversations(social_page):
    assert_clean(social_page["out"])
    r, digest, busy = social_page["r"], social_page["digest"], social_page["busy"]
    convs = [c for c in digest["conversations"] if c["t"] == digest["ticks"][busy]["t"]]
    assert len(convs) >= 3
    rec = json.loads(r["busy"])
    assert rec["visible"] == len(convs) == rec["dom"][0]
    assert rec["bubbles"] == [c["u"][-1]["text"] for c in convs]  # paused: the last utterance, in digest order
    assert rec["arcs"] == sum(len(c["p"]) - 1 for c in convs)
    walking = json.loads(r["walking"])  # phase 0.2: agents still walking, nobody speaks yet
    assert walking["visible"] == 0 and walking["bubbles"] == [] and walking["arcs"] == 0
    # utterances are spread over phase 0.4..1: the first at 0.4, the second after 1/n of it, the last at the end
    conv = social_page["long_conv"]
    first, second, late, end = (texts[[c["id"] for c in digest["conversations"] if c["t"] == conv["t"]].index(conv["id"])]
                                for texts in json.loads(r["spread"]))
    assert [first, second, late, end] == [conv["u"][0]["text"], conv["u"][1]["text"], conv["u"][-1]["text"], conv["u"][-1]["text"]]


@needs_browser
def test_bubbles_stay_inside_the_view_near_its_edges(social_page):
    """A speaker near an edge of the view gets its whole bubble on screen (clamped 4 px inside
    the layer); a speaker off screen keeps its bubble out of view."""
    assert_clean(social_page["out"])
    clamped = 0
    for shot in json.loads(social_page["r"]["edges"]):
        width, height = shot["size"]
        for b in shot["boxes"]:
            (x, y), (left, top, right, bottom) = b["anchor"], b["box"]
            w, h = right - left, bottom - top
            if not (0 <= x <= width and 0 <= y <= height):
                continue
            assert left >= 4 - 0.6 and top >= 4 - 0.6 and right <= width - 4 + 0.6 and bottom <= height - 4 + 0.6, (b, shot["size"])
            if x - w / 2 < 4 or x + w / 2 > width - 4 or y - h < 4:
                clamped += 1
    assert clamped >= 1  # the sweep did bring speakers to an edge, where an unclamped box would be cut


@needs_browser
def test_shock_banner_and_marks(social_page):
    assert_clean(social_page["out"])
    r, digest, excl, rumour = social_page["r"], social_page["digest"], social_page["excl"], social_page["rumour"]
    a00, a03 = (next(k for k, g in enumerate(digest["agents"]) if g["id"] == x) for x in ("a00", "a03"))
    at = json.loads(r["excl"])
    assert at["banner"].startswith("exclusion · " + digest["ticks"][social_page["i_excl"]]["time"])
    # nested details read as names from the digest with the logged ids, never as JSON
    g00 = next(g["name"] for g in digest["groups"] if g["id"] == "g00")
    assert f"\nagent: {digest['agents'][a00]['name']} (a00)\n" in at["banner"] + "\n"
    assert f"\nscope: group {g00} (g00)" in at["banner"] and "{" not in at["banner"]
    assert at["marked"] == sorted(excl["targets"]) and at["about"] == excl["about"] == [a00]
    after = json.loads(r["excl_next"])
    assert after["banner"] is None and after["dom"][1] == 0  # the banner shows only at the shock's tick
    assert after["marked"] == sorted(excl["targets"]) and after["about"] == [a00]  # marks last the day
    next_day = json.loads(r["next_day"])
    assert next_day["marked"] == [] and next_day["about"] == [] and next_day["banner"] is None
    # the rumour (same day as the exclusion): its banner, and its rings next to the exclusion's
    ru = json.loads(r["rumour"])
    assert "rumour · " in ru["banner"] and "claim: a03 took the food" in ru["banner"] and "exclusion" not in ru["banner"]
    assert set(rumour["targets"]) <= set(ru["marked"]) and rumour["about"] == [a03] and a03 in ru["about"]
    assert (ru["marked"], ru["about"]) == _rings(digest, social_page["i_rumour"])
    assert sorted(set(rumour["targets"]) | set(excl["targets"])) == ru["marked"]
    # one scrubber mark per shock, at its tick
    marks, listed = r["marks"].split("|")
    assert listed == "shock-ticks"
    assert json.loads(marks) == [[str(_index(digest, s["t"])), s["type"]] for s in digest["shocks"]]
    # the text alternative names the shock and the conversations of the shown tick
    n_conv = sum(c["t"] == excl["t"] for c in digest["conversations"])
    assert f"{n_conv} conversations." in r["summary"] and "Shock: exclusion." in r["summary"]


@needs_browser
def test_log_text_surfaces_are_isolated(social_page):
    """The tick label (logged time), the scene summary (location names) and the shock marks
    (shock types) show log text, so they carry the logtext class."""
    assert_clean(social_page["out"])
    seen = json.loads(social_page["r"]["logtext"])
    assert [cls for _, cls, _ in seen] == [True, True, True], seen
    assert seen[0][2] == "isolate"


@needs_browser
def test_piles_follow_logged_stock(social_page):
    assert_clean(social_page["out"])
    food, ticks = social_page["food"], social_page["pile_ticks"]
    seen = dict(zip(ticks, json.loads(social_page["r"]["piles"]), strict=True))
    (s0_t, s0_q), (s1_t, s1_q) = food["states"][0][:2], food["states"][1][:2]
    shock_t, shock_q, derived = food["shock_stock"][0]
    assert derived is False and s0_t < shock_t < s1_t
    assert seen[0][0] == food["initial"] and seen[0][2] == "initial stock from config"
    assert seen[s0_t][0] == s0_q and seen[s0_t][2] == f"stock as of tick {s0_t}"
    assert seen[shock_t][0] == shock_q and "set by a shock" in seen[shock_t][2]
    assert seen[s1_t - 1][0] == shock_q  # the shock's stock holds until the next logged point
    assert seen[s1_t][0] == s1_q
    scale = max(v for v in [food["initial"], food["init_capacity"]] + [x for s in food["states"] for x in s[1:3]]
                + [s[1] for s in food["shock_stock"]] if v is not None)
    notes = {0: "config", s0_t: f"tick {s0_t}", shock_t: f"shock, tick {shock_t}", s1_t - 1: f"shock, tick {shock_t}",
             s1_t: f"tick {s1_t}"}  # the provenance is in the visible label, not only in its title
    for t, (stock, height, _title, label) in seen.items():
        assert label == f"food {stock:g} · {notes[t]}", t
        assert height == _js_round(8 * stock / scale), t
    assert seen[0][1] > seen[shock_t][1]
    # floaters: this tick's ledger rows over the agents; vote marks over this tick's voters
    digest = social_page["digest"]
    ledger = json.loads(social_page["r"]["ledger"])
    assert ledger["floaters"] == _floaters(digest, social_page["i_ledger"]) and len(ledger["floaters"]) >= 3
    vote = json.loads(social_page["r"]["vote"])
    t_vote = digest["ticks"][social_page["i_vote"]]["t"]
    assert vote["votes"] == sorted([v["a"], v["yes"]] for v in digest["votes"] if v["t"] == t_vote)


@needs_browser
def test_rule_signs(social_page, viz_town_run):
    assert_clean(social_page["out"])
    digest = social_page["digest"]
    seen = json.loads(social_page["r"]["signs"])
    first = min(r["t"] for r in digest["rules"])
    capped = 0
    for i, (count, info, more, summary) in enumerate(seen):
        expected = _signs(digest, i)
        drawn, hidden = _boards(digest, i)
        assert count == len(drawn), i
        assert {k: v for k, v in info.items() if v is not None} == drawn, i
        # at most PENDING_SIGNS pending boards per place; the rest are counted on its "+k more" board
        assert {loc: m["ids"] for loc, m in more.items()} == hidden, i
        assert all(m["more"] == len(m["ids"]) and m["loc"] == loc for loc, m in more.items()), i
        assert all(m["lines"] == _more_lines(m["ids"]) for m in more.values()), i  # the board names them
        assert len(drawn) + sum(map(len, hidden.values())) == len(expected), i  # every rule counted once
        if expected:
            assert f"{len(expected)} rule sign" in summary, i  # the summary counts every rule
        for ids in hidden.values():
            assert f"“+{len(ids)} more pending” board" in summary and ", ".join(ids) in summary, i  # and names the hidden
        capped += bool(hidden)
        if digest["ticks"][i]["t"] < first:
            assert count == 0
    i_first = _index(digest, first)
    proposed = next(r for r in digest["rules"] if r["t"] == first and r["event"] == "proposed")
    assert seen[i_first][1][proposed["id"]]["loc"] == proposed["loc"]
    closing = {r["id"]: r for r in digest["rules"] if r["event"] in ("adopted", "rejected")}
    open_rules = {r["id"] for r in digest["rules"] if r["event"] == "proposed"} - set(closing)
    hidden_last = {rid for m in seen[-1][2].values() for rid in m["ids"]}
    assert open_rules and all(seen[-1][1][rid] is not None or rid in hidden_last for rid in open_rules)  # unclosed: shown at the last tick
    assert capped  # the reference run has a place with more pending rules than it draws
    for rid, close in closing.items():
        i = _index(digest, close["t"])
        assert seen[i][1][rid]["status"] == STATUS[close["event"]]
        if i + 1 < len(seen):
            assert seen[i + 1][1][rid] is None  # gone the tick after its closing tick
    # at its closing tick the counts equal the sim's own logged map
    for e in _events(viz_town_run):
        if e.get("type") == "rule" and e.get("event") in ("adopted", "rejected"):
            info = seen[_index(digest, e["tick"])][1][e["rule_id"]]
            yes = sum(e["votes"].values())
            assert [info["yes"], info["no"]] == [yes, len(e["votes"]) - yes], e["rule_id"]


@needs_browser
def test_more_pending_board_names_the_rules(social_page):
    """The "+k more pending" board lists the hidden rules' ids, clipped, as far as they fit, then "…"."""
    assert_clean(social_page["out"])
    seen = json.loads(social_page["r"]["more_lines"])
    assert seen == [_more_lines(ids) for ids in MORE_CASES]
    assert seen[0] == ["+1 more pending", "r07"] and seen[1] == ["+4 more pending", "r1, r2, r3, r4"]
    assert seen[2][0] == "+40 more pending" and len(seen[2]) == 4 and seen[2][-1].endswith(", …")
    assert seen[3] == ["+4 more pending", "x" * 12 + "…", "y" * 12 + "…", "z" * 12 + "…, …"]  # w… did not fit
    assert all(len(line) <= 20 for lines in seen for line in lines[1:])


@needs_browser
def test_scrub_back_clears_transients(social_page):
    """Review Focus 2: back at tick 0 after playing, the page shows exactly the fresh tick-0 state."""
    assert_clean(social_page["out"])
    r = social_page["r"]
    assert r["play"] is True and r["paused"] > 0  # playing got past tick 0
    fresh, again = json.loads(r["scrub0"]), json.loads(r["scrub0_again"])
    # scrubbing into the signs' lifetimes and back out frees each sign board's texture
    (s0, t0), (s1, t1), (s2, t2), (s3, t3), (s4, t4) = r["textures"]
    assert s0 == s2 == s4 == 0 and s1 == s3 > 0
    assert t1 == t3 >= t0 + s1 and t0 == t2 == t4
    assert fresh["visible"] > 0 and fresh["piles"]  # tick 0 has bubbles and piles to compare
    assert again == fresh


@needs_browser
def test_overlay_layers_do_not_eat_clicks(social_page):
    assert_clean(social_page["out"])
    layers = json.loads(social_page["r"]["layers"])
    assert layers["pe"] == ["none"] * 4 and layers["bubblePe"] == "none"
    assert layers["hit"] is True  # a click at a bubble's centre reaches the canvas
    # pile labels are overlay marks too (F18): they never take a click from the canvas
    assert layers["labels"] and all(pe == "none" for pe, _, _ in layers["labels"])
    assert any(inside for _, inside, _ in layers["labels"])
    assert all(hit for _, inside, hit in layers["labels"] if inside)


@needs_browser
def test_pile_labels_stay_above_bubbles(social_page):
    """A speech bubble never hides a pile's stock label: where they overlap the label is on top."""
    assert_clean(social_page["out"])
    stack = json.loads(social_page["r"]["stack"])
    assert stack is not None  # the reference run has a tick where a bubble meets a pile label
    assert stack["top"] == "label" and stack["after"] is True, stack
    assert stack["pe"] == "none"  # restored after the probe: still click-through


# Edits to a copy of the reference run, all checked in one launch: a failed betrayal (tick 4), no
# conversation at tick 11, pile cases (club_fund with nothing logged or configured, two configured
# resources without capacity, capacity-only and quantity+capacity set_param shocks) and a proposer
# who re-votes against their own rule.
FAILED_BETRAYAL = {"agent": "a00", "ok": False, "reason": "insufficient", "taken": 0.0, "requested": 1.0, "resource": "food"}
# Nested custom details: a scope with no name in the digest, a named one, an unknown agent, and
# plain nesting.
NESTED_DETAILS = {"text": "edit", "effects": [{"op": "remove_member", "scope": {"kind": "group", "id": "g99"}, "agent": "a01"},
                                              {"op": "set_leader", "scope": {"kind": "workplace", "id": "w01"}, "agent": "nobody"}],
                  "nested": {"deep": {"x": [1, None, True]}}}  # fmt: skip


def _edited_run(viz_town_run: Path, tmp: Path) -> tuple[Path, dict]:
    run = tmp / "run"
    shutil.copytree(viz_town_run, run)
    events = [e for e in _events(run) if not (e.get("type") == "conversation" and e.get("tick") == 11)]
    custom = {"type": "shock", "shock_type": "custom", "targets": [], "controls": []}
    _insert_at_tick(events, 4, {"type": "shock", "shock_type": "betrayal", "tick": 4, "day": 1, "targets": [], "controls": [],
                                "details": FAILED_BETRAYAL})  # fmt: skip
    for tick, day, effects in ((12, 2, [{"op": "set_param", "resource": "club_fund", "capacity": 1}]),
                               (13, 2, [{"op": "set_param", "resource": "food", "capacity": 500}]),
                               (21, 3, [{"op": "set_param", "resource": "food", "capacity": 10}]),
                               (24, 4, [{"op": "set_param", "resource": "extra40", "quantity": 5, "capacity": 3}])):
        _insert_at_tick(events, tick, dict(custom, tick=tick, day=day, details={"text": "edit", "effects": effects}))
    _insert_at_tick(events, 11, dict(custom, tick=11, day=2, details=NESTED_DETAILS))
    # the proposer of a rule that closes later votes against it before the close
    rules = [e for e in events if e.get("type") == "rule"]
    closes = {e["rule_id"]: e for e in rules if e["event"] in ("adopted", "rejected")}
    rule = next(e for e in rules if e["event"] == "proposed" and e["rule_id"] in closes
                and closes[e["rule_id"]]["tick"] > e["tick"] + 1)
    close = closes[rule["rule_id"]]
    t_revote = rule["tick"] + 1
    action = {"type": "action", "agent_id": rule["proposer_id"], "tick": t_revote, "location_id": rule["location_id"],
              "kind": "vote", "ok": True, "reason": "ok", "rule_id": rule["rule_id"],
              "intent": {"kind": "vote", "rule_id": rule["rule_id"], "vote": False}}
    k = max(k for k, e in enumerate(events) if e.get("tick") == t_revote)
    events.insert(k + 1, action)
    close["votes"] = dict(close["votes"], **{rule["proposer_id"]: False})  # the sim's map: the re-vote replaced the seed
    _write_events(run, events)
    # resources: club_fund loses its config and state rows; two unbounded resources are configured
    config = yaml.safe_load((run / "config.resolved.yaml").read_text(encoding="utf-8"))
    config["resources"] = [r for r in config["resources"] if r["name"] != "club_fund"] + [
        {"name": "extra40", "quantity": 40.0, "scope": "town", "scope_id": None, "regen_per_day": 0.0},
        {"name": "zero", "quantity": 0.0, "scope": "town", "scope_id": None, "regen_per_day": 0.0},
    ]
    (run / "config.resolved.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    rows = (run / "resources.jsonl").read_text(encoding="utf-8").splitlines()
    kept = [line for line in rows if not (json.loads(line).get("type") == "state" and json.loads(line).get("resource") == "club_fund")]
    (run / "resources.jsonl").write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    return run, {"rule": rule["rule_id"], "proposer": rule["proposer_id"], "t_revote": t_revote, "t_close": close["tick"],
                 "close_votes": close["votes"]}


def _rewrite_digest(html: Path, digest: dict) -> None:
    """Replace the page's embedded digest (the CSP hash covers only the app script)."""
    page = html.read_text(encoding="utf-8")
    head, rest = page.split('id="viz-digest">', 1)
    tail = rest.split("</script>", 1)[1]
    html.write_text(head + 'id="viz-digest">' + embed_json(digest) + "</script>" + tail, encoding="utf-8")


def _hand_resource(rid: object, ledger: list) -> dict:
    return {"id": rid, "name": "orphan" if rid == "orphan" else "noid", "scope": None, "scope_id": None, "initial": 5.0,
            "init_capacity": None, "states": [[0, 5.0, None, None]], "shock_stock": [], "ledger": ledger}


@pytest.fixture(scope="module")
def edited_page(viz_town_run, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("social_edited")
    run, edits = _edited_run(viz_town_run, tmp)
    html = write_html(run, tmp / "edited.html")
    # Hand-built digest entries: a resource the layout has no anchor for, and one without a string id.
    digest = _digest(html)
    assert "orphan" not in digest["layout"]["anchors"]
    digest["resources"] += [_hand_resource("orphan", [[0, 0, "take", 1.0, False]]),
                            _hand_resource(7, [[0, 1, "contribute", 2.0, False]])]
    _rewrite_digest(html, digest)
    digest = _digest(html)
    pile_ticks = [0, 12, 13, 20, 21, 22, 24, 31]
    piles = f"JSON.stringify({json.dumps(pile_ticks)}.map((i) => (vizTest.setTick(i), ['food', 'club_fund', 'extra40', 'zero']" \
            ".map((n) => [vizTest.pileStock(n), vizTest.pileHeight(n), vizTest.pileTitle(n), vizTest.pileLabel(n)]))))"
    revote = [_index(digest, t) for t in range(edits["t_revote"] - 1, edits["t_close"] + 1)]
    out, r = _run_steps(html, [
        ("ready", {"do": "wait_ready"}),
        ("betrayal", _eval(_at(_index(digest, 4)))),
        ("quiet", _eval(_at(_index(digest, 11)))),
        ("piles", _eval(piles)),
        ("orphans", _eval("""(() => { vizTest.setTick(0); return JSON.stringify({ stock: vizTest.pileStock('orphan'),
            labels: [...document.querySelectorAll('#pile-labels .pile-label')].map((n) => n.textContent),
            meshes: VIZ.world.scene.getObjectByName('social').children.filter((c) => c.name.startsWith('pile:')).map((c) => c.name),
            floaters: vizTest.floaterTexts() }); })()""")),
        ("revote", _eval(f"JSON.stringify({json.dumps(revote)}.map((i) => (vizTest.setTick(i),"
                         f" vizTest.signInfo({json.dumps(edits['rule'])}))))")),
    ])  # fmt: skip
    return {"out": out, "r": r, "digest": digest, "edits": edits, "pile_ticks": pile_ticks, "revote": revote}


@needs_browser
def test_failed_betrayal_banner_has_no_marks(edited_page):
    assert_clean(edited_page["out"])
    at = json.loads(edited_page["r"]["betrayal"])
    assert at["banner"].startswith("betrayal · ")
    assert "ok: false" in at["banner"] and "reason: insufficient" in at["banner"] and "taken: 0" in at["banner"]
    assert at["marked"] == [] and at["about"] == []  # nothing happened, so nobody is marked
    quiet = json.loads(edited_page["r"]["quiet"])  # a tick without a conversation
    assert quiet["visible"] == 0 and quiet["bubbles"] == [] and quiet["arcs"] == 0 and quiet["dom"][0] == 0


@needs_browser
def test_nested_shock_details_readable(edited_page):
    """Nested shock details read as text: scopes and agents by their digest names with the id
    (the id alone when the digest names nothing), other objects as key: value pairs, never JSON."""
    assert_clean(edited_page["out"])
    digest = edited_page["digest"]
    a01 = next(g["name"] for g in digest["agents"] if g["id"] == "a01")
    w01 = next(w["name"] for w in digest["workplaces"] if w["id"] == "w01")
    banner = json.loads(edited_page["r"]["quiet"])["banner"]
    assert banner.split("\n")[1:] == [  # the log writes keys sorted
        f"effects: (agent: {a01} (a01), op: remove_member, scope: group g99), (agent: nobody, op: set_leader, scope: workplace {w01} (w01))",
        "nested: deep: (x: 1, none, true)",
        "text: edit",
    ]  # fmt: skip


@needs_browser
def test_piles_edge_cases(edited_page):
    """Missing stock stays missing, a configured initial stock scales an unbounded pile, a zero
    scale gives 0 layers, and capacity-only shocks clamp (derived) only a larger logged stock."""
    assert_clean(edited_page["out"])
    seen = dict(zip(edited_page["pile_ticks"], json.loads(edited_page["r"]["piles"]), strict=True))
    digest = edited_page["digest"]
    food = next(r for r in digest["resources"] if r["id"] == "food")
    extra = next(r for r in digest["resources"] if r["id"] == "extra40")
    for t, (f, club, x40, zero) in seen.items():
        assert club == [None, None, None, None], t  # neither a stock point nor an initial stock: no pile
        assert zero == [0, 0, "initial stock from config", "zero 0 · config"], t  # S = 0: 0 layers, never NaN
        if t < 24:
            assert x40 == [40, 8, "initial stock from config", "extra40 40 · config"], t  # unbounded, initial only: S = 40
    assert seen[12][0][0] == seen[13][0][0] == food["shock_stock"][0][1]  # capacity 500 above the stock: unchanged
    assert seen[20][0][0] == food["states"][1][1] > 10
    assert seen[21][0][0] == 10 and "derived" in seen[21][0][2] and "capacity 10" in seen[21][0][2]
    assert seen[21][0][3] == "food 10 · derived, tick 21"
    assert seen[22][0][0] == 10  # until the next logged point (the day-end state row at 23)
    assert extra["shock_stock"] == [[24, 3.0, True]]  # the digest: set_param quantity 5, capacity 3 -> min
    assert seen[24][2] == [3, _js_round(8 * 3 / 40), "clamped to capacity 3 by a shock (derived)", "extra40 3 · derived, tick 24"]


@needs_browser
def test_piles_never_invented(edited_page):
    """A resource without an anchor gets no pile (its logged ledger rows still float), and a
    resource without a string id is skipped: no pile, label or floater is made up for it."""
    assert_clean(edited_page["out"])
    digest = edited_page["digest"]
    got = json.loads(edited_page["r"]["orphans"])
    placed = [r["id"] for r in digest["resources"] if isinstance(r["id"], str) and r["id"] in digest["layout"]["anchors"]]
    assert "orphan" not in placed and len(placed) == 4
    assert got["stock"] is None
    assert got["meshes"] == [f"pile:{rid}" for rid in placed]
    assert len(got["labels"]) == len(placed)
    assert not any("orphan" in text or "noid" in text or text.startswith("resource") for text in got["labels"])
    assert "\u22121 orphan" in got["floaters"]  # the take is logged, so it still floats over the agent
    assert not any("noid" in text or "resource" in text for text in got["floaters"])


@needs_browser
def test_rule_proposer_revote_counted_once(edited_page):
    assert_clean(edited_page["out"])
    digest, edits = edited_page["digest"], edited_page["edits"]
    proposer = next(k for k, g in enumerate(digest["agents"]) if g["id"] == edits["proposer"])
    seen = json.loads(edited_page["r"]["revote"])
    for i, info in zip(edited_page["revote"], seen, strict=True):
        expected = _signs(digest, i)[edits["rule"]]
        assert info == expected, i
        votes = {proposer: True}
        for v in digest["votes"]:
            if v["rule"] == edits["rule"] and v["t"] <= digest["ticks"][i]["t"]:
                votes[v["a"]] = v["yes"]
        assert info["yes"] + info["no"] == len(votes)  # one entry per agent: never yes and no for one
    assert seen[0]["yes"] >= 1  # before the re-vote the proposer's seed counts yes
    yes = sum(edits["close_votes"].values())
    assert [seen[-1]["yes"], seen[-1]["no"]] == [yes, len(edits["close_votes"]) - yes]  # the sim's map at close


@needs_browser
def test_no_text_detail_shows_omitted(viz_town_run, tmp_path, monkeypatch):
    from llm_island.viz import build

    monkeypatch.setattr(build, "DIGEST_BUDGET_BYTES", 1)
    html = write_html(viz_town_run, tmp_path / "no_text.html")
    digest = _digest(html)
    assert digest["meta"]["detail"] == "no_text"
    excl, rumour = _shocks(digest, "exclusion")[0], _shocks(digest, "rumour")[0]
    out, r = _run_steps(html, [
        ("ready", {"do": "wait_ready"}),
        ("excl", _eval(_at(_index(digest, excl["t"])))),
        ("rumour", _eval(_at(_index(digest, rumour["t"])))),
        ("note", _eval("(() => { const n = document.getElementById('detail-note'); return [n.textContent, getComputedStyle(n).display]; })()")),
    ])  # fmt: skip
    assert_clean(out)
    for key in ("excl", "rumour"):
        rec = json.loads(r[key])
        assert rec["bubbles"] and all(text == OMITTED for text in rec["bubbles"])
    banner = json.loads(r["excl"])["banner"]
    a00 = next(g["name"] for g in digest["agents"] if g["id"] == "a00")
    assert f"agent: {a00} (a00)" in banner and "scope: group Garden Club (g00)" in banner  # non-text details stay
    assert "resource" not in banner and "claim: a03 took the food" in json.loads(r["rumour"])["banner"]
    assert "no_text" in r["note"][0] and r["note"][1] != "none"


@pytest.fixture(scope="module")
def hostile_page(viz_hostile_run, tmp_path_factory):
    from llm_island.chaos.scenario import HOSTILE_TEXT

    tmp = tmp_path_factory.mktemp("social_hostile")
    html = write_html(viz_hostile_run, tmp / "hostile.html")
    digest = _digest(html)
    events = _events(viz_hostile_run)
    convs = [e for e in events if e.get("type") == "conversation" and e.get("utterances")]
    t_text0 = next(c["tick"] for c in convs if c["utterances"][-1]["text"] == HOSTILE_TEXT[0])
    t_long = next(c["tick"] for c in convs if c["utterances"][-1]["text"] == HOSTILE_TEXT[7])
    # the RTL utterance: show it at the phase where it is due
    rtl = next(c for c in convs if any(u["text"] == HOSTILE_TEXT[4] for u in c["utterances"]))
    k = next(k for k, u in enumerate(rtl["utterances"]) if u["text"] == HOSTILE_TEXT[4])
    phase = 0.4 + 0.6 * (k + 0.5) / len(rtl["utterances"])
    t_custom = next(s["t"] for s in digest["shocks"] if s["type"] == "custom")
    label = "document.getElementById('tick-label').textContent"
    widths = "JSON.stringify([...document.querySelectorAll('#bubbles .bubble')].map((b) => [b.getBoundingClientRect().width," \
             " getComputedStyle(b).unicodeBidi, b.textContent.length]))"
    out, r = _run_steps(html, [
        ("ready", {"do": "wait_ready"}),
        ("custom", _eval(_at(_index(digest, t_custom)))),
        ("text0", _eval(_at(_index(digest, t_text0)))),
        ("injected", _eval("document.querySelectorAll('#bubbles img, #bubbles script, #banner img, #banner script,"
                           " #floaters img, #floaters script, #pile-labels img, #pile-labels script').length")),
        ("long", _eval(_at(_index(digest, t_long)))),
        ("widths", _eval(f"(async () => {{ {_FRAMES} return {widths}; }})()")),
        ("rtl", _eval(f"(async () => {{ vizTest.setTick({_index(digest, rtl['tick'])}); const before = {label};"
                      f" VIZ.state.phase = {phase}; {_FRAMES}"
                      f" return JSON.stringify([before, {label}, vizTest.bubbleTexts(), JSON.parse({widths})]); }})()")),
    ])  # fmt: skip
    return {"out": out, "r": r, "digest": digest, "rtl_tick": rtl["tick"], "HOSTILE_TEXT": HOSTILE_TEXT}


@needs_browser
def test_hostile_text_inert_in_page(hostile_page):
    assert_clean(hostile_page["out"])  # a CSP-blocked handler would show as a console error
    r, hostile = hostile_page["r"], hostile_page["HOSTILE_TEXT"]
    assert r["injected"] == 0
    assert "<script>alert(3)</script> the bank failed" in json.loads(r["custom"])["banner"]
    assert hostile[0] in json.loads(r["text0"])["bubbles"]


@needs_browser
def test_long_and_bidi_text_contained(hostile_page):
    """Review Focus 3: a 3000-character word wraps inside a bubble at most 320 px wide; an RTL
    override in an utterance does not flip the tick label."""
    assert_clean(hostile_page["out"])
    r, hostile, digest = hostile_page["r"], hostile_page["HOSTILE_TEXT"], hostile_page["digest"]
    long_text = "A" * 400 + "…"
    assert long_text in json.loads(r["long"])["bubbles"]
    widths = json.loads(r["widths"])
    assert any(n == len(long_text) for _, _, n in widths)
    assert all(0 < w <= 320 and bidi == "isolate" for w, bidi, _ in widths), widths
    before, after, texts, rtl_widths = json.loads(r["rtl"])
    assert hostile[4] in texts
    assert all(bidi == "isolate" for _, bidi, _ in rtl_widths)
    i = _index(digest, hostile_page["rtl_tick"])
    row = digest["ticks"][i]
    assert before == after == f"tick {row['t']} ({i + 1} of {len(digest['ticks'])}) · {row['time']}"


# --- Task 9: the agent panel, follow camera and relationship overlay ------------------------------

THOUGHT_OMITTED = "omitted (run too large)"
NO_SNAPSHOT = "no snapshot until end of day 1"
NO_MOOD = "no affect measure yet"

# What the panel shows now, as JSON (vizTest.panelAgent() first: it brings the panel up to the tick).
PANEL = """JSON.stringify((() => {
  const agent = vizTest.panelAgent(), p = document.getElementById('panel'), q = (s) => p.querySelector(s);
  const txt = (s) => (q(s) ? q(s).innerText : null);
  return { agent, shown: getComputedStyle(p).display !== 'none', name: q('#panel-name') && q('#panel-name').textContent,
    persona: txt('#panel-persona'), now: txt('#panel-now'), thought: txt('#panel-thought'), rel: txt('#panel-rel'),
    mood: txt('#panel-mood'), ties: [...p.querySelectorAll('#panel-rel [data-agent]')].map((n) => Number(n.getAttribute('data-agent'))),
    points: p.querySelectorAll('#panel-mood svg circle').length, follow: q('#follow') && q('#follow').getAttribute('aria-pressed') };
})())"""


def _panel_at(a: int, i: int) -> str:
    """JS: open the panel on agent a at tick index i and record it."""
    return f"(() => {{ VIZ.openPanel({a}); vizTest.setTick({i}); return {PANEL}; }})()"


def _latest_decision(digest: dict, a: int, t_value: int) -> dict | None:
    rows = sorted((d for d in digest["decisions"] if d["a"] == a and d["t"] <= t_value), key=lambda d: d["t"])
    return rows[-1] if rows else None


def _snapshot(digest: dict, t_value: int) -> dict | None:
    shown = [g for g in digest["graph"] if g["from_t"] <= t_value]
    return max(shown, key=lambda g: g["from_t"]) if shown else None


def _ties(digest: dict, a: int, t_value: int) -> list[int] | None:
    """The panel's relationship rows for agent a: top 3 then bottom 3 outgoing affinity (each
    edge once when there are 6 or fewer, highest first); None before any snapshot."""
    snap = _snapshot(digest, t_value)
    if snap is None:
        return None
    order = sorted((e for e in snap["edges"] if e[0] == a), key=lambda e: (-e[2], e[1]))
    rows = order if len(order) <= 6 else order[:3] + list(reversed(order[-3:]))
    return [e[1] for e in rows]


def _overlay_count(digest: dict, i: int) -> int:
    """Unordered pairs of the visible snapshot with max(|aff_ij|, |aff_ji|) >= 20 and a non-zero mean of
    the logged directions, both agents placed."""
    snap = _snapshot(digest, digest["ticks"][i]["t"])
    if snap is None:
        return 0
    placed = {a for a, loc in enumerate(digest["ticks"][i]["loc"]) if loc in digest["layout"]["locations"]}
    pairs: dict[frozenset, list[int]] = {}
    for src, dst, aff, _trust, _fam in snap["edges"]:
        if src != dst:
            pairs.setdefault(frozenset((src, dst)), []).append(aff)
    # a pair whose logged directions average exactly 0 would be fully transparent: not drawn
    return sum(1 for pair, affs in pairs.items() if pair <= placed and max(abs(x) for x in affs) >= 20 and sum(affs) != 0)


# Every tick with the panel on agent __A__: what the time-dependent sections show.
TIMELINE_CHECK = """JSON.stringify(VIZ.digest.ticks.map((_, i) => { VIZ.openPanel(__A__); vizTest.setTick(i); return JSON.parse(__PANEL__); }))"""

# At tick __T__ (an agent walks into it), phases 0.2 and 1: each agent's VIZ.agentPositionAt
# against its drawn sprite (after two frames), and, with the overlay on, each tie's ends.
POSITIONS_CHECK = """(async () => {
  const t = __T__, out = [], toggle = document.getElementById('overlay-toggle');
  vizTest.setTick(t); toggle.click();
  for (const p of [0.2, 1]) {
    VIZ.state.phase = p; await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const sprites = VIZ.digest.agents.map((g, a) => { const s = VIZ.world.scene.getObjectByName('agent:' + g.id);
      return [VIZ.agentPositionAt(a, t, p), s.visible ? [s.position.x, s.position.y, s.position.z] : null]; });
    const ties = vizTest.overlayPairs().map((x) => [x.ends, VIZ.agentPositionAt(x.i, t, p), VIZ.agentPositionAt(x.j, t, p)]);
    out.push({ p, sprites, ties });
  }
  toggle.click(); VIZ.state.phase = 1;
  return JSON.stringify(out);
})()"""

# At tick __T__: the first placed agent that a building hides when the camera looks at it from the
# far side of its place (low, 22 units away): the island's first hit along the ray to the middle
# of its figure is a building, nearer than the agent. Sets window.__behind = {a, xy, building}.
BEHIND_BUILDING = """(async () => {
  vizTest.setTick(__T__); VIZ.closePanel();
  const o = VIZ.orbit, cam = VIZ.world.camera;
  const dir = new (cam.position.constructor)();
  const loc = VIZ.digest.ticks[__T__].loc;
  for (let a = 0; a < loc.length; a++) {
    const w = vizTest.agentWorld(a), f = loc[a] && VIZ.doorFrame(loc[a]);
    if (!w || !f) continue;
    o.target.set(w[0], w[1], w[2]); o.azimuth = Math.atan2(-f.nz, -f.nx); o.polar = 1.3; o.distance = 22; o.update();
    cam.updateMatrixWorld();
    const mid = [w[0], w[1] + 0.55, w[2]];
    dir.set(mid[0] - cam.position.x, mid[1] - cam.position.y, mid[2] - cam.position.z);
    const dist = dir.length(); dir.normalize();
    const hit = vizTest.raycastIsland([cam.position.x, cam.position.y, cam.position.z], [dir.x, dir.y, dir.z]);
    if (hit && hit.distance < dist - 0.5 && hit.building) {
      __FRAMES__
      const xy = vizTest.agentScreen(a);
      window.__behind = { a, xy, building: hit.building };
      return JSON.stringify({ a, xy, building: hit.building, hit: hit.distance, dist,
        canvas: document.elementFromPoint(xy[0], xy[1]) === document.querySelector('#stage canvas') });
    }
  }
  throw new Error('no agent behind a building at tick __T__');
})()""".replace("__FRAMES__", _FRAMES)

# The first candidate agent (one alone at its place) with the camera close on it: its screen point.
_SELECT_SINGLE = """(() => { const canvas = document.querySelector('#stage canvas');
  for (const a of __CANDIDATES__) { const w = vizTest.agentWorld(a); if (!w) continue;
    VIZ.orbit.target.set(w[0], w[1], w[2]); VIZ.orbit.distance = 30; VIZ.orbit.update(); const p = vizTest.agentScreen(a);
    if (p && document.elementFromPoint(p[0], p[1]) === canvas) { window.__pick = a; return p; } }
  throw new Error('no single agent on screen'); })()"""

# The middle of agent a's name plate on screen (1.68 above the feet: inside a one- or two-line plate).
_PLATE = "(() => { const w = vizTest.agentWorld(__A__); return VIZ.project(w[0], w[1] + 1.68, w[2]); })()"
# A canvas point away from every agent: the top-left corner of the canvas (sea and sky).
_CORNER = "(() => { const r = document.querySelector('#stage canvas').getBoundingClientRect(); return [r.left + 30, r.top + 30]; })()"


@pytest.fixture(scope="module")
def panel_page(viz_town_run, tmp_path_factory):
    """One Chromium launch on the reference town for picking, the panel over time, follow,
    the overlay and the keyboard path."""
    tmp = tmp_path_factory.mktemp("panel")
    html = write_html(viz_town_run, tmp / "town.html")
    digest = _digest(html)
    ticks = digest["ticks"]
    crowd_i = next(i for i, row in enumerate(ticks) if max(Counter(x for x in row["loc"] if x).values()) >= 4)
    crowd_loc = max(sorted(Counter(x for x in ticks[crowd_i]["loc"] if x).items()), key=lambda kv: kv[1])[0]
    crowd = [a for a, loc in enumerate(ticks[crowd_i]["loc"]) if loc == crowd_loc]
    follow_a = 3
    t_move = next(i for i in range(1, len(ticks)) if ticks[i]["loc"][follow_a] != ticks[i - 1]["loc"][follow_a])
    # someone walks into this tick, and a snapshot (day 1's, from tick 7) is visible
    t_walk = next(i for i in range(1, len(ticks)) if ticks[i]["t"] > digest["graph"][0]["from_t"] and ticks[i]["loc"] != ticks[i - 1]["loc"])
    counts = Counter(ticks[t_move - 1]["loc"])
    single = [a for a, loc in enumerate(ticks[t_move - 1]["loc"]) if a != follow_a and loc and counts[loc] == 1]
    # The crowd checks keep the old steeper view (polar 0.9): from the new, flatter default (1.31) trees
    # and houses hide the back of a crowd, and they test picking, not the framing.
    crowd_steps = []
    for a in crowd:
        crowd_steps += [
            (f"crowd_prep_{a}", _eval(f"(async () => {{ VIZ.closePanel(); VIZ.orbit.polar = 0.9; vizTest.setTick({crowd_i}); {_FRAMES} return true; }})()")),
            (f"crowd_mid_click_{a}", {"do": "click", "js": f"vizTest.agentScreen({a})"}),
            (f"crowd_mid_{a}", _eval("vizTest.panelAgent()")),
            (f"crowd_click_{a}", {"do": "click", "js": _PLATE.replace("__A__", str(a))}),
            (f"crowd_{a}", _eval("vizTest.panelAgent()")),
            (f"crowd_esc_{a}", {"do": "key", "key": "Escape"}),
            (f"crowd_closed_{a}", _eval("[vizTest.panelAgent(), getComputedStyle(document.getElementById('panel')).display]")),
        ]  # fmt: skip
    crowd_steps.append(("crowd_camera_back", _eval(f"(async () => {{ VIZ.orbit.polar = 1.31; VIZ.closePanel(); vizTest.setTick({crowd_i}); {_FRAMES} return true; }})()")))
    # and at the default camera (polar 1.31) a name plate still opens its agent, for at least one of the
    # tick's placed agents (the crowd's own are behind their house from there, so the whole tick is tried)
    placed = [a for a, loc in enumerate(ticks[crowd_i]["loc"]) if loc]
    for a in placed:
        crowd_steps += [
            (f"crowd_default_click_{a}", {"do": "click", "js": _PLATE.replace("__A__", str(a))}),
            (f"crowd_default_{a}", _eval("vizTest.panelAgent()")),
            (f"crowd_default_esc_{a}", {"do": "key", "key": "Escape"}),
        ]  # fmt: skip
    ev = evidence_dir(tmp)
    toggle = "document.getElementById('overlay-toggle')"
    out, r = _run_steps(html, [
        ("ready", {"do": "wait_ready"}),
        ("at10", _eval(f"(async () => {{ vizTest.setTick(10); {_FRAMES} return vizTest.panelAgent(); }})()")),
        ("click", {"do": "click", "js": "vizTest.agentScreen(3)"}),
        ("clicked", _eval(PANEL)),
        ("shot_frames", _eval(f"(async () => {{ {_FRAMES} return true; }})()")),
        ("shot", {"do": "screenshot", "path": str(ev / "viz-panel.png")}),
        ("miss", {"do": "click", "js": _CORNER}),
        ("missed", _eval(f"(() => {{ const p = {_CORNER}; return [vizTest.panelAgent(),"
                         " document.elementFromPoint(p[0], p[1]) === document.querySelector('#stage canvas')]; })()")),
        *crowd_steps,
        ("timeline", _eval(TIMELINE_CHECK.replace("__A__", "3").replace("__PANEL__", PANEL))),
        # follow: on, then the agent walks to its next place
        ("follow_on", _eval(f"(async () => {{ vizTest.setTick({t_move - 1}); VIZ.openPanel({follow_a}); document.getElementById('follow').click(); {_FRAMES}"
                            " return [document.getElementById('follow').getAttribute('aria-pressed'), vizTest.followAgent()]; })()")),
        # the camera eases by wall-clock time: poll until it has reached the agent
        ("follow_settle", _eval(f"(async () => {{ {_UNTIL} {NEAR} return await until(near, 8000); }})()".replace("__A__", str(follow_a)))),
        ("follow_move", _eval(f"(() => {{ const before = vizTest.cameraTarget(); vizTest.setTick({t_move}); return [before, vizTest.agentWorld({follow_a})]; }})()")),
        ("follow_wait", _eval(f"(async () => {{ {_UNTIL} {NEAR} return await until(near, 8000); }})()".replace("__A__", str(follow_a)))),
        ("followed", _eval(f"[vizTest.cameraTarget(), vizTest.agentWorld({follow_a}), vizTest.followAgent()]")),
        # an orbit key ends it, and the camera then stays where it is
        ("key_focus", _eval("document.querySelector('#stage canvas').focus(); document.activeElement.tagName")),
        ("key_left", {"do": "key", "key": "ArrowLeft"}),
        ("key_ended", _eval(f"(async () => {{ const f = [vizTest.followAgent(), document.getElementById('follow').getAttribute('aria-pressed')];"
                            f" const before = vizTest.cameraTarget(); vizTest.setTick({t_move - 1}); await new Promise((r) => setTimeout(r, 400));"
                            " return [f, before, vizTest.cameraTarget(), vizTest.panelAgent()]; })()")),
        # a drag ends it too, and neither opens nor closes the panel (Chromium fires a click after it)
        ("drag_on", _eval(f"(async () => {{ document.getElementById('follow').click(); vizTest.setTick({t_move}); {_FRAMES}"
                          " return [vizTest.followAgent(), VIZ.orbit.azimuth]; })()")),
        ("drag", {"do": "drag", "js": f"vizTest.agentScreen({follow_a})", "dx": -120, "dy": 0}),
        ("dragged", _eval("[vizTest.followAgent(), vizTest.panelAgent(), VIZ.orbit.azimuth, VIZ.orbit.dragged]")),
        # a click with 2 px of jitter is still a click: it opens the agent under it
        ("jitter", {"do": "drag", "js": _SELECT_SINGLE.replace("__CANDIDATES__", json.dumps(single)), "dx": 2, "dy": 1}),
        ("jittered", _eval("[vizTest.panelAgent(), window.__pick, VIZ.orbit.dragged]")),
        # the wheel, and closing the panel, end it
        ("wheel", _eval(f"(() => {{ VIZ.openPanel({follow_a}); document.getElementById('follow').click(); const on = vizTest.followAgent();"
                        " document.querySelector('#stage canvas').dispatchEvent(new WheelEvent('wheel', { deltaY: 50, cancelable: true, bubbles: true }));"
                        " return [on, vizTest.followAgent()]; })()")),
        ("close", _eval("(() => { document.getElementById('follow').click(); const on = vizTest.followAgent(); VIZ.closePanel();"
                        " return [on, vizTest.followAgent(), vizTest.panelAgent()]; })()")),
        # the overlay
        ("overlay_0", _eval(f"(() => {{ vizTest.setTick(0); {toggle}.click(); return [vizTest.overlayLines(), {toggle}.getAttribute('aria-pressed'), {toggle}.hidden]; }})()")),
        ("overlay_all", _eval("JSON.stringify(VIZ.digest.ticks.map((_, i) => (vizTest.setTick(i), vizTest.overlayLines())))")),
        ("overlay_walk", _eval(f"(() => {{ vizTest.setTick({len(ticks) - 1}); VIZ.state.phase = 0.2; const n = vizTest.overlayLines(); VIZ.state.phase = 1; return n; }})()")),
        ("overlay_off", _eval(f"(() => {{ vizTest.setTick({len(ticks) - 1}); const on = vizTest.overlayLines(); {toggle}.click();"
                              f" return [on, vizTest.overlayLines(), {toggle}.getAttribute('aria-pressed')]; }})()")),
        # the keyboard path: the agent list opens the panel, Escape closes it and focus goes back
        ("select", _eval("(() => { const s = document.getElementById('agent-select'); s.focus(); s.value = '5'; s.dispatchEvent(new Event('change'));"
                         " return [vizTest.panelAgent(), [...s.options].map((o) => o.textContent), s.getAttribute('aria-label')]; })()")),
        ("focus_follow", _eval("document.getElementById('follow').focus(); document.activeElement.id")),
        ("escape", {"do": "key", "key": "Escape"}),
        ("escaped", _eval("[vizTest.panelAgent(), document.activeElement.id, document.getElementById('agent-select').value]")),
        ("switch_focus", _eval("(() => { VIZ.openPanel(1); document.getElementById('follow').focus(); VIZ.openPanel(2);"
                               " const a = [vizTest.panelAgent(), document.activeElement.id];"
                               " document.getElementById('panel-close').focus(); VIZ.openPanel(3);"
                               " const b = [vizTest.panelAgent(), document.activeElement.id]; VIZ.closePanel(); return [a, b]; })()")),
        ("positions", _eval(POSITIONS_CHECK.replace("__T__", str(t_walk)))),
        # an agent behind a building: the camera on the far side of its place, looking at it
        ("behind_setup", _eval(BEHIND_BUILDING.replace("__T__", "10"))),
        ("behind_click", {"do": "click", "js": "window.__behind.xy"}),
        ("behind_picked", _eval("(async () => { const got = vizTest.panelAgent(); VIZ.closePanel();"
                                f" VIZ.orbit.target.set(0, 0, 0); VIZ.orbit.update(); {_FRAMES} return got; }})()")),
        # prefers-reduced-motion: the follow snaps to the agent instead of easing
        ("reduced", {"do": "emulate", "media": {"reducedMotion": "reduce"}}),
        ("reduced_follow", _eval(f"(async () => {{ vizTest.setTick({t_move - 1}); VIZ.openPanel({follow_a}); document.getElementById('follow').click(); {_FRAMES}"
                                 f" vizTest.setTick({t_move}); {_FRAMES} const got = [vizTest.cameraTarget(), vizTest.agentWorld({follow_a}),"
                                 " document.getElementById('follow').getAttribute('aria-pressed'), matchMedia('(prefers-reduced-motion: reduce)').matches];"
                                 " VIZ.closePanel(); return got; })()")),
        ("motion", {"do": "emulate", "media": {"reducedMotion": "no-preference"}}),
        ("controls", _eval("(() => { VIZ.openPanel(1); const r = ['panel-close', 'follow', 'overlay-toggle'].map((id) => document.getElementById(id).tagName);"
                           " const p = document.getElementById('panel'); r.push(p.getAttribute('aria-label')); VIZ.closePanel(); return r; })()")),
    ])  # fmt: skip
    return {"out": out, "r": r, "digest": digest, "crowd_i": crowd_i, "crowd": crowd, "t_move": t_move, "follow_a": follow_a,
            "single": single}


@needs_browser
def test_click_agent_shows_details(panel_page):
    assert_clean(panel_page["out"])
    r, digest = panel_page["r"], panel_page["digest"]
    assert r["at10"] is None  # no panel before the click
    got = r["clicked"]
    got = json.loads(got)
    agent = digest["agents"][3]
    assert got["agent"] == 3 and got["shown"] is True
    assert got["name"].startswith(agent["name"]) and agent["id"] in got["name"]
    assert agent["occupation"] in got["persona"] and agent["worldview"] in got["persona"]
    assert "at run start" in got["persona"] and agent["workplace"] in got["persona"]
    assert all(g in got["persona"] for g in agent["groups"])
    assert digest["households"][agent["household"]]["id"] in got["persona"]
    assert f"{agent['model']} / {agent['logic']}" in got["persona"]
    latest = _latest_decision(digest, 3, digest["ticks"][10]["t"])
    assert latest["kind"] in got["now"] and latest["text"] in got["now"]
    assert got["points"] >= 1 and got["ties"]  # the evidence screenshot has a sparkline and relationships
    # a click that hits no agent closes the panel
    assert r["missed"] == [None, True]


@needs_browser
def test_crowd_agents_are_clickable(panel_page):
    """Review Focus 5: every agent of the busiest place at the first crowded tick can be clicked.
    A click picks the agent drawn at that point: the transparent pixels around a front figure do
    not take it, its opaque pixels do. At the default camera a back agent's body can sit behind
    a front agent's body, but its name plate stays above the front sprite, and a click there
    opens it."""
    assert_clean(panel_page["out"])
    r, crowd = panel_page["r"], panel_page["crowd"]
    assert len(crowd) >= 4
    assert [r[f"crowd_{a}"] for a in crowd] == crowd  # a click on each name plate opened that agent
    # a click at each figure's middle opens an agent of the crowd (the one drawn there): 3+ distinct
    middles = [r[f"crowd_mid_{a}"] for a in crowd]
    assert set(middles) <= set(crowd) and len(set(middles)) >= 3, middles
    for a in crowd:
        assert r[f"crowd_closed_{a}"] == [None, "none"]  # Escape closed it
    placed = [a for a, loc in enumerate(panel_page["digest"]["ticks"][panel_page["crowd_i"]]["loc"]) if loc]
    assert any(r[f"crowd_default_{a}"] == a for a in placed), [r[f"crowd_default_{a}"] for a in placed]  # at the default camera too


@needs_browser
def test_panel_is_time_faithful(panel_page):
    assert_clean(panel_page["out"])
    digest = panel_page["digest"]
    seen = json.loads(panel_page["r"]["timeline"])
    mood = [m for m in digest["mood"] if m[1] == 3]
    for i, (row, got) in enumerate(zip(digest["ticks"], seen, strict=True)):
        t_value = row["t"]
        assert got["agent"] == 3, i
        points = sum(1 for m in mood if m[0] <= t_value)
        assert got["points"] == points, i
        assert (NO_MOOD in got["mood"]) == (points == 0), i
        ties = _ties(digest, 3, t_value)
        assert got["ties"] == (ties or []), i
        assert (NO_SNAPSHOT in got["rel"]) == (ties is None), i
        latest = _latest_decision(digest, 3, t_value)
        assert f"tick {latest['t']}" in got["now"] and latest["kind"] in got["now"], i
    assert NO_MOOD in seen[0]["mood"] and NO_SNAPSHOT in seen[0]["rel"]
    assert seen[7]["points"] >= 1 and seen[7]["ties"]  # day 1 ends at tick 7: its snapshot and a mood point
    # the rows name each tie, with its affinity and trust as logged (x 100 in the digest)
    snap = _snapshot(digest, 7)
    dst, aff, trust = next((e[1], e[2], e[3]) for e in snap["edges"] if e[0] == 3 and e[1] == seen[7]["ties"][0])
    assert digest["agents"][dst]["name"] in seen[7]["rel"]
    assert f"affinity {aff / 100:.2f}" in seen[7]["rel"] and f"trust {trust / 100:.2f}" in seen[7]["rel"]


@needs_browser
def test_follow_moves_camera(panel_page):
    assert_clean(panel_page["out"])
    r, a = panel_page["r"], panel_page["follow_a"]
    assert r["follow_settle"] is True and r["follow_wait"] is True, "camera did not settle in 8 s"
    assert r["follow_on"] == ["true", a]
    before, there = r["follow_move"]
    assert math.dist(before, there) > 4  # the agent walks somewhere else
    target, world, following = r["followed"]
    assert following == a and math.dist(target, world) < 2
    # an orbit key ends the follow; the camera then stays put while the agent moves
    assert r["key_focus"] == "CANVAS"
    (f, kept_before, kept_after, still) = r["key_ended"]
    assert f == [None, "false"] and math.dist(kept_before, kept_after) < 1e-9 and still == a
    # a drag ends it, rotates the camera, and keeps the panel on the same agent
    on, azimuth = r["drag_on"]
    following, panel_agent, azimuth_after, dragged = r["dragged"]
    assert on == a and following is None and panel_agent == a and dragged is True
    assert azimuth_after != pytest.approx(azimuth)
    # a click with 2 px of jitter is a click
    picked, expected, dragged = r["jittered"]
    assert picked == expected and expected in panel_page["single"] and dragged is False
    assert r["wheel"] == [a, None]
    assert r["close"] == [a, None, None]


@needs_browser
def test_overlay_toggle(panel_page):
    assert_clean(panel_page["out"])
    r, digest = panel_page["r"], panel_page["digest"]
    assert r["overlay_0"] == [0, "true", False]  # on, but no snapshot is visible at tick 0
    expected = [_overlay_count(digest, i) for i in range(len(digest["ticks"]))]
    assert json.loads(r["overlay_all"]) == expected
    last = len(digest["ticks"]) - 1
    assert expected[last] > 0 and digest["ticks"][last]["day"] == 4
    assert r["overlay_walk"] == expected[last]  # mid-walk the lines follow the sprites
    assert r["overlay_off"] == [expected[last], 0, "false"]


@needs_browser
def test_click_on_building_hiding_an_agent_picks_nothing(panel_page):
    """A sprite behind a building is not picked by a click where the building is drawn over it."""
    assert_clean(panel_page["out"])
    r = panel_page["r"]
    setup = json.loads(r["behind_setup"])
    assert setup["building"].startswith("building:") and setup["hit"] < setup["dist"] and setup["canvas"] is True
    assert r["behind_click"] == setup["xy"]
    assert r["behind_picked"] is None  # the building is nearer: no agent, the panel stays closed


@needs_browser
def test_follow_snaps_with_reduced_motion(panel_page):
    """With prefers-reduced-motion: reduce, the follow puts the camera on the agent at once (one
    frame after the tick change), instead of easing; the Follow button still shows it is on."""
    assert_clean(panel_page["out"])
    target, world, pressed, reduced = panel_page["r"]["reduced_follow"]
    assert reduced is True and pressed == "true"
    assert target == pytest.approx(world, abs=1e-6)


@needs_browser
def test_panel_keyboard_path(panel_page):
    assert_clean(panel_page["out"])
    r, digest = panel_page["r"], panel_page["digest"]
    agent, options, label = r["select"]
    assert agent == 5 and label
    assert all(any(o.startswith(g["name"]) for o in options) for g in digest["agents"])
    assert r["focus_follow"] == "follow"
    assert r["escaped"] == [None, "agent-select", ""]  # Escape closed it; focus is back on the list
    assert r["controls"] == ["BUTTON", "BUTTON", "BUTTON", "Agent details"]
    # switching agents rebuilds the panel; focus on Follow or Close stays on the same control
    assert r["switch_focus"] == [[2, "follow"], [3, "panel-close"]]


@needs_browser
def test_sprites_and_ties_drawn_at_agent_positions(panel_page):
    """The overlay and the follow aim at VIZ.agentPositionAt: it is where each sprite is drawn,
    mid-walk and at rest, and each tie runs between those points (1.0 above the feet)."""
    assert_clean(panel_page["out"])
    seen = json.loads(panel_page["r"]["positions"])
    assert [x["p"] for x in seen] == [0.2, 1]
    walking = 0
    for x in seen:
        for a, (world, sprite) in enumerate(x["sprites"]):
            assert (world is None) == (sprite is None), (x["p"], a)
            if world is not None:
                assert all(abs(u - v) < 1e-6 for u, v in zip(world, sprite, strict=True)), (x["p"], a, world, sprite)
        assert x["ties"]
        for ends, a, b in x["ties"]:
            for end, at in zip(ends, (a, b), strict=True):
                assert all(abs(u - v) < 1e-6 for u, v in zip(end, (at[0], at[1] + 1.0, at[2]), strict=True))
    for (w02, _), (w1, _) in zip(seen[0]["sprites"], seen[1]["sprites"], strict=True):
        walking += w02 is not None and w1 is not None and math.dist(w02, w1) > 0.5
    assert walking >= 1  # phase 0.2 really is mid-walk for someone


def _decision_edits(viz_town_run: Path, tmp: Path) -> tuple[Path, dict]:
    """A copy of the reference run with four decisions edited: a failed target, a take with no
    amount, one whose action line is dropped, and one whose reply failed to parse (its
    destination not in the layout)."""
    run = tmp / "run"
    shutil.copytree(viz_town_run, run)
    events = _events(run)

    def pair(agent: str, tick: int) -> tuple[dict, dict]:
        d = next(e for e in events if e.get("type") == "decision" and e["agent_id"] == agent and e["tick"] == tick)
        a = next(e for e in events if e.get("type") == "action" and e["agent_id"] == agent and e["tick"] == tick)
        return d, a

    _, act = pair("a01", 5)
    act.update(ok=False, reason="target_not_present")
    dec, act = pair("a02", 6)
    dec["intent"].update(kind="take", amount=None, resource="food")
    act.update(kind="take", ok=False, reason="invalid_amount")
    _, act = pair("a04", 9)
    events.remove(act)
    dec, _ = pair("a05", 12)
    dec["intent"].update(kind="rest", text="parse_failure", destination="nowhere_land")
    k = events.index(dec)
    events.insert(k + 1, {"type": "parse_failure", "purpose": "intent", "agent_id": "a05", "tick": 12, "day": 2, "fallback": "rest"})
    _write_events(run, events)
    return run, {"target": ("a01", 5), "amount": ("a02", 6), "dropped": ("a04", 9), "parse": ("a05", 12)}


@needs_browser
def test_panel_outcomes_verbatim(viz_town_run, tmp_path):
    run, edits = _decision_edits(viz_town_run, tmp_path)
    html = write_html(run, tmp_path / "outcomes.html")
    digest = _digest(html)
    index = {g["id"]: k for k, g in enumerate(digest["agents"])}
    out, r = _run_steps(html, [
        ("ready", {"do": "wait_ready"}),
        *[(name, _eval(_panel_at(index[aid], _index(digest, t)))) for name, (aid, t) in edits.items()],
    ])  # fmt: skip
    assert_clean(out)
    now = {name: json.loads(r[name])["now"] for name in edits}
    assert "failed: target_not_present" in now["target"]
    assert "failed: invalid_amount" in now["amount"] and "take" in now["amount"] and "food" in now["amount"]
    assert "no outcome logged" in now["dropped"] and "failed" not in now["dropped"]
    assert "(reply could not be parsed: fell back to rest)" in now["parse"]
    assert "nowhere_land" in now["parse"]  # a destination the layout does not have, as logged


@needs_browser
def test_panel_no_text_detail(viz_town_run, tmp_path, monkeypatch):
    from llm_island.viz import build

    monkeypatch.setattr(build, "DIGEST_BUDGET_BYTES", 1)
    html = write_html(viz_town_run, tmp_path / "no_text.html")
    digest = _digest(html)
    assert digest["meta"]["detail"] == "no_text"
    out, r = _run_steps(html, [("ready", {"do": "wait_ready"}), ("panel", _eval(_panel_at(0, 10)))])
    assert_clean(out)
    got = json.loads(r["panel"])
    assert OMITTED in got["now"] and THOUGHT_OMITTED in got["thought"]
    assert OMITTED in got["persona"]  # occupation, worldview, reaction style
    assert got["name"].startswith(digest["agents"][0]["name"])  # a name is clipped, never omitted


@needs_browser
def test_panel_hostile_name_isolated(viz_hostile_run, tmp_path):
    """Review Focus 3: hostile names and intents stay text in the panel and the agent list."""
    html = write_html(viz_hostile_run, tmp_path / "hostile.html")
    digest = _digest(html)
    name = "<img src=x onerror=alert(1)>"
    a = next(k for k, g in enumerate(digest["agents"]) if g["name"] == name)
    label = "document.getElementById('tick-label').textContent"
    out, r = _run_steps(html, [
        ("ready", {"do": "wait_ready"}),
        ("panel", _eval(_panel_at(a, 0))),
        ("isolated", _eval("[getComputedStyle(document.getElementById('panel-name')).unicodeBidi,"
                           " document.querySelectorAll('#panel img, #panel script, #agent-select img').length]")),
        ("each", _eval(f"JSON.stringify(VIZ.digest.agents.map((_, k) => {{ const before = {label}; VIZ.openPanel(k); vizTest.panelAgent();"
                       f" return [document.getElementById('panel-name').textContent, document.querySelectorAll('#panel img, #panel script').length,"
                       f" before === {label}]; }}))")),
        ("options", _eval("[...document.querySelectorAll('#agent-select option')].map((o) => o.textContent)")),
        ("select_bidi", _eval(f"(() => {{ const s = document.getElementById('agent-select'), before = {label};"
                              " const out = []; for (let k = 0; k < VIZ.digest.agents.length; k++) { s.value = String(k);"
                              f" s.dispatchEvent(new Event('change')); out.push(before === {label}); }}"
                              " return [getComputedStyle(s).unicodeBidi, [...s.options].slice(1).map((o) => o.getAttribute('dir')), out]; })()")),
    ])  # fmt: skip
    assert_clean(out)  # a CSP-blocked onerror handler would show as a console error
    got = json.loads(r["panel"])
    assert got["name"].startswith(name)
    assert "]]></script><!--" in got["now"]  # a00's tick-0 intent text, verbatim
    assert r["isolated"] == ["isolate", 0]
    for k, (shown, injected, same_label) in enumerate(json.loads(r["each"])):
        assert shown.startswith(digest["agents"][k]["name"]) and injected == 0 and same_label, k
    assert all(any(o.startswith(g["name"]) for o in r["options"]) for g in digest["agents"])
    # the closed agent list shows a hostile name: it is bidi-isolated, each option takes its own direction
    bidi, dirs, same_label = r["select_bidi"]
    assert bidi == "isolate" and dirs == ["auto"] * len(digest["agents"]) and all(same_label)


# A copy of the reference run whose day-1 snapshot has known ties between agents standing apart at a
# day-2 noon tick: positive both ways, negative both ways (twice more for the evidence image), one
# direction only, and +40/-40 (mean 0).
TIES = {"positive": (90, 70), "negative": (-90, -70), "one_way": (60, None), "mean_zero": (40, -40),
        "negative_2": (-60, -50), "negative_3": (-80, None)}  # fmt: skip


def _ties_run(viz_town_run: Path, tmp: Path) -> tuple[Path, int, dict]:
    run = tmp / "run"
    shutil.copytree(viz_town_run, run)
    ticks = [e for e in _events(run) if e.get("type") == "tick"]
    i = next(k for k, e in enumerate(ticks) if e["day"] == 2 and int(e["time"].split(", ")[1][:2]) >= 12)
    locs = ticks[i]["locations"]
    ids = sorted(locs)
    pairs, used = {}, set()
    for name in TIES:
        disjoint = name in ("positive", "negative", "one_way", "mean_zero")
        pair = next((x, y) for x in ids for y in ids if x < y and locs[x] != locs[y] and (x, y) not in pairs.values()
                    and not (disjoint and ({x, y} & used)))  # fmt: skip
        pairs[name] = pair
        used |= set(pair)
    path = run / "graph" / "day_01.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    chosen = {frozenset(pair) for pair in pairs.values()}
    graph["edges"] = [e for e in graph["edges"] if frozenset((e["source"], e["target"])) not in chosen]
    for name, (x, y) in pairs.items():
        for src, dst, aff in ((x, y, TIES[name][0]), (y, x, TIES[name][1])):
            if aff is not None:
                graph["edges"].append({"source": src, "target": dst, "affinity": aff / 100, "trust": 0.5, "familiarity": 1, "last_tick": 7})
    path.write_text(json.dumps(graph), encoding="utf-8")
    return run, i, pairs


@needs_browser
def test_overlay_colour_and_opacity(viz_town_run, tmp_path):
    """Colour by the sign of the mean of the logged directions, opacity |mean| / 100: a missing
    direction is left out of the mean (never taken as 0), and a mean of 0 is neither drawn nor
    counted. The ties are drawn over the scenery on a dark under-stroke."""
    run, i, pairs = _ties_run(viz_town_run, tmp_path)
    html = write_html(run, tmp_path / "ties.html")
    digest = _digest(html)
    index = {g["id"]: k for k, g in enumerate(digest["agents"])}
    shot = []
    if os.environ.get("VIZ_EVIDENCE_DIR"):  # viz-overlay.png: the whole island at that noon tick
        shot = [("shot_frames", _eval(f"(async () => {{ VIZ.orbit.target.set(0, 0, 0); VIZ.orbit.distance = 70; VIZ.orbit.update(); {_FRAMES} return true; }})()")),
                ("shot", {"do": "screenshot", "path": str(evidence_dir(tmp_path) / "viz-overlay.png")})]  # fmt: skip
    out, r = _run_steps(html, [
        ("ready", {"do": "wait_ready"}),
        ("ties", _eval(f"(() => {{ document.getElementById('overlay-toggle').click(); vizTest.setTick({i});"
                       " return JSON.stringify([vizTest.overlayLines(), vizTest.overlayPairs()]); })()")),
        ("meshes", _eval("['relationships-under', 'relationships'].map((n) => { const m = VIZ.world.scene.getObjectByName(n);"
                         " return [m.visible, m.renderOrder, m.material.depthTest, m.material.transparent]; })")),
        *shot,
    ])  # fmt: skip
    assert_clean(out)
    count, drawn = json.loads(r["ties"])
    assert count == len(drawn) == _overlay_count(digest, i)
    by_pair = {(x["i"], x["j"]): x["rgba"] for x in drawn}
    green, red = [0x6B / 255, 1.0, 0x8A / 255], [1.0, 0x3B / 255, 0x30 / 255]
    expected = {"positive": green + [0.8], "negative": red + [0.8], "one_way": green + [0.6],
                "negative_2": red + [0.55], "negative_3": red + [0.8]}  # fmt: skip
    for name, (x, y) in pairs.items():
        key = tuple(sorted((index[x], index[y])))
        if name == "mean_zero":
            assert key not in by_pair  # +40 and -40: mean 0, not drawn
        else:
            assert by_pair[key] == pytest.approx(expected[name], abs=1e-6), name
    assert r["meshes"] == [[True, 10, False, True], [True, 11, False, True]]  # under-stroke, then colour, over the scenery


@needs_browser
def test_windows_lamps_and_smoke_follow_the_hour(agents_page):
    assert_clean(agents_page["out"])
    b = json.loads(agents_page["r"]["buildings"])
    assert b["noon"] == {"daylight": 1, "glows": [0, 0], "smoke": False}, b["noon"]  # windows and lamp heads dark by day
    assert b["night"]["daylight"] == 0 and all(g > 0.6 for g in b["night"]["glows"]) and len(b["night"]["glows"]) == 2, b["night"]
    assert b["night"]["smoke"] is True and b["shown"] == [True, True, "medium"], b
    stale, caught_up, wanted = b["smokeSync"]
    assert caught_up == pytest.approx(wanted, abs=1e-4) and stale != pytest.approx(wanted, abs=1e-4), b["smokeSync"]
    assert b["low"]["smoke"] is False and all(g > 0.6 for g in b["low"]["glows"])  # no smoke at low, the lights still glow
    p = b["props"]
    assert p["inScene"] and p["visibleAtLow"], p  # props are shown at every level
    assert len(p["names"]) <= 8 and sum(p["counts"]) > 100, p  # a few instanced meshes
    assert p["clear"] > 0 and p["near"] == 0, p  # nothing within 1.0 of an agent's slot (beds are checked by their box, 0.45 below)
    lp = b["lamps"]
    assert lp["count"] > 4 and lp["doors"] > 0, lp
    assert lp["pathLamps"] >= 4 and lp["spaced"] > 0 and lp["spacing"] >= 6.0 - 1e-9, lp  # street lighting, not a fence of posts
    assert lp["clear"] >= 2.2 - 1e-9 and lp["door"] >= 3.0 - 1e-9, lp  # no lamp head stands over an agent crowd or at a busy door
    assert b["beds"] and all(d <= 3.0 for _, d in b["beds"]), b["beds"]  # a bed beside every home's and shop's door
    assert b["bedClear"] >= 0.45 - 1e-9, b["bedClear"]  # and no agent (a sprite 0.9 wide) stands in one
    assert p["raycast"] is True, p  # props and smoke cannot be picked


@needs_browser
def test_people_vary_and_shirts_keep_the_household_colour(agents_page):
    assert_clean(agents_page["out"])
    people = json.loads(agents_page["r"]["people"])
    agents = agents_page["digest"]["agents"]
    looks = people["looks"]
    assert len(looks) == len(agents) >= 6
    assert len({json.dumps(look, sort_keys=True) for look in looks}) >= len(agents) - 1, looks  # people look different
    assert len(set(people["head"])) >= len(agents) - 1, "heads are drawn differently"  # in the pixels too
    for a, agent in enumerate(agents):
        household = HOUSEHOLD_COLOURS[agent["household"] % 12] if isinstance(agent.get("household"), int) and agent["household"] >= 0 else 0x9A9A9A
        want = (household >> 16 & 255, household >> 8 & 255, household & 255)
        px = [tuple(int(c[i : i + 2], 16) for i in (1, 3, 5)) for c in people["shirt"][a]]
        main = sum(1 for p in px if p == want)
        # the household colour is the shirt's main colour: at least 40% of the samples (a striped
        # shirt's stripes cover about a quarter of the sample rows, buttons a seventh of its columns)
        assert main >= 0.4 * len(px), (a, want, main, len(px))
        assert all(p == want or all(p[k] <= want[k] for k in range(3)) for p in px), (a, want, set(px))  # a pattern is a darker shade of it only
    # freckles are a darker shade (75%) of each face's own skin, so they show on every skin tone
    freckled = [a for a, look in enumerate(looks) if look["extra"] == "freckles"]
    assert freckled, looks  # the reference town has someone with freckles
    for a in freckled:
        skin = _hex(looks[a]["skin"][1:])
        got = _hex(people["freckle"][a][1:])
        assert all(abs(g - round(c * 0.75)) <= 2 for g, c in zip(got, skin, strict=True)), (a, looks[a]["skin"], people["freckle"][a])


@needs_browser
def test_scatter_and_blob_shadows(agents_page):
    assert_clean(agents_page["out"])
    s = json.loads(agents_page["r"]["scenery"])
    assert s["busy"][0] == s["busy"][1] > 0 and s["first"][0] == s["first"][1], s  # one blob per placed agent
    assert s["low"] == [0, "low"], s["low"]  # no scatter at low
    count, quality, minimum, total, blobs = s["high"]
    assert count > 0 and count == total and quality == "high" and minimum == "high" and blobs == s["busy"][0], s["high"]
    b = s["blob"]
    assert b["depthWrite"] is False and b["transparent"] is True and b["opacity"] == pytest.approx(0.28) and b["colour"] == 0, b
    assert b["order"] < b["spriteOrder"] and b["raycast"] and b["inScene"] and b["visible"], b  # drawn before the sprites, never picked
    assert b["count"] == agents_page["r"]["counts"][0], b
    assert s["scatter"]["raycast"] is True and s["scatter"]["inScene"] is True, s["scatter"]
    assert all(sh == [False, True] for sh in s["scatter"]["shadows"]), s["scatter"]
    assert all(u == [True] * 3 or u == [True] for u in s["under"]), s["under"]  # each blob follows its agent; hidden ones scale to 0
    assert s["backLow"] == [0, s["busy"][0]], s["backLow"]


@needs_browser
def test_water_and_foam_move_with_playback_time(agents_page):
    assert_clean(agents_page["out"])
    w = json.loads(agents_page["r"]["water"])
    assert w["lowStill"] and w["mediumMoves"] and w["pausedStill"] and w["tickMoves"], w
    assert w["raycast"] is True and w["names"] == ["water", "foam"] and w["count"] > 20 and w["visible"] == [True, True]
    assert w["noonColour"] == 0x2B7BB9
    lum = lambda c: 0.2126 * (c >> 16 & 255) + 0.7152 * (c >> 8 & 255) + 0.0722 * (c & 255)
    assert lum(w["nightColour"]) < lum(w["noonColour"]), w
