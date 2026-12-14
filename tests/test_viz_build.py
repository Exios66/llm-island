import base64
import hashlib
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner
from viz_constants import (
    ACES_FILMIC,
    GRASS_SIDE_TEXTURE_HASH,
    MOON_SPRITE_HASH,
    ROOF_TEXTURE_HASH,
    SUN_SPRITE_HASH,
)

from llm_island.chaos.scenario import HOSTILE_TEXT
from llm_island.cli import main
from llm_island.viz import build
from llm_island.viz.build import (
    APP_FILES,
    REFERENCE_HTML_BYTES,
    build_html,
    embed_json,
    fit_digest,
    write_html,
)
from llm_island.viz.digest import DETAIL_LEVELS, build_digest, load_run
from llm_island.viz.vendored import read_three

APP_DIR = Path(build.__file__).parent / "app"


def _copy(run: Path, tmp_path: Path, name: str = "run") -> Path:
    dst = tmp_path / name
    shutil.copytree(run, dst)
    return dst


def _digest_part(html: str) -> str:
    return html.split('id="viz-digest">', 1)[1].split("</script>", 1)[0]


def _rewrite_events(run: Path, fn) -> None:
    path = run / "events.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for e in events:
        fn(e)
    path.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in events), encoding="utf-8")


def test_deterministic_bytes(viz_town_run, tmp_path):
    first = build_html(viz_town_run)
    assert build_html(viz_town_run) == first
    other = _copy(viz_town_run, tmp_path, "elsewhere")
    assert build_html(other) == first


def test_reference_size(viz_town_run):
    html = build_html(viz_town_run).encode()
    assert len(html) <= REFERENCE_HTML_BYTES and '"detail":"full"' in html.decode()


def test_ladder_picks_first_level_that_fits(viz_town_run, tmp_path, monkeypatch, capsys):
    run = load_run(viz_town_run)
    full, full_text = fit_digest(run)
    assert full["meta"]["detail"] == "full"
    monkeypatch.setattr(build, "DIGEST_BUDGET_BYTES", len(full_text) - 1)
    reduced, _ = fit_digest(run)
    assert reduced["meta"]["detail"] in DETAIL_LEVELS[1:]
    for level in DETAIL_LEVELS[1:]:
        if len(embed_json(build_digest(run, level))) <= len(full_text) - 1:
            assert reduced["meta"]["detail"] == level
            break
    monkeypatch.setattr(build, "DIGEST_BUDGET_BYTES", 1)
    lowest, _ = fit_digest(run)
    assert lowest["meta"]["detail"] == "no_text"
    for key in ("agents", "ticks", "conversations"):
        assert len(lowest[key]) == len(full[key])
    out = write_html(viz_town_run, tmp_path / "small.html")
    assert out.exists()
    err = capsys.readouterr().err
    assert "warning: viz digest is" in err and "no_text" in err and "budget 1)" in err
    # a separate warning for the HTML budget: the file is still written
    monkeypatch.setattr(build, "DIGEST_BUDGET_BYTES", 2_500_000)
    monkeypatch.setattr(build, "HTML_BUDGET_BYTES", 1)
    out = write_html(viz_town_run, tmp_path / "small2.html")
    err = capsys.readouterr().err
    assert out.exists() and "warning: viz.html is" in err and "digest" not in err


def test_large_run_degrades_within_budget(viz_town_run, tmp_path, monkeypatch):
    run = _copy(viz_town_run, tmp_path)
    big = "x" * 5000

    def fat(e):
        for u in e.get("utterances") or []:
            u["text"] = big
        if isinstance(e.get("intent"), dict):
            e["intent"]["text"] = big
        if isinstance(e.get("trace"), dict):
            for k, v in list(e["trace"].items()):
                if isinstance(v, str):
                    e["trace"][k] = big

    _rewrite_events(run, fat)
    full_conversations = len(fit_digest(load_run(run))[0]["conversations"])
    # A scaled-down page budget: what the page holds besides the digest (three.js, the app, its
    # CSS and the template, measured from the files, so app growth moves it), the patched 250 KB
    # digest budget, and 4 KB for the CSP hash, the title and the template's own placeholders.
    digest_budget = 250_000
    fixed = len(read_three().encode()) + len(build._read_app().encode())
    fixed += sum(len((build._VIZ_DIR / name).read_bytes()) for name in ("app/viz.css", "template.html"))
    html_budget = fixed + digest_budget + 4_000
    monkeypatch.setattr(build, "DIGEST_BUDGET_BYTES", digest_budget)
    monkeypatch.setattr(build, "HTML_BUDGET_BYTES", html_budget)
    # Without the ladder the run would not fit: its full-detail digest alone is over the budget.
    assert len(embed_json(build_digest(load_run(run), "full"))) > html_budget - fixed
    html = build_html(run)
    digest = json.loads(_digest_part(html))
    assert digest["meta"]["detail"] != "full"
    assert len(html.encode()) <= html_budget
    assert len(digest["conversations"]) == full_conversations


def test_template_fill_is_literal(viz_hostile_run):
    html = build_html(viz_hostile_run)
    digest = json.loads(_digest_part(html))
    assert "{{APP}}" in {a["name"] for a in digest["agents"]}
    # the placeholder inside log data was not expanded: exactly one app script element
    assert html.count('<script type="text/plain" id="three-src">') == 1
    assert "\\u003c" in _digest_part(html)
    assert html.count("const VIZ = ") == 1


def test_hostile_text_is_inert_in_html(viz_hostile_run):
    html = build_html(viz_hostile_run)
    part = _digest_part(html)
    assert "<" not in part and ">" not in part and "&" not in part
    assert html.count("<script") == 3 and "<img" not in html
    names = {a["name"] for a in json.loads(part)["agents"]}
    assert "{{APP}}" in names and "<img src=x onerror=alert(1)>" in names


def test_title_escaped(viz_hostile_run, tmp_path):
    run = _copy(viz_hostile_run, tmp_path)
    _rewrite_events(run, lambda e: e.update(experiment="<x>") if e.get("type") == "run_start" else None)
    title = re.search(r"<title>(.*?)</title>", build_html(run)).group(1)
    assert "&lt;x&gt;" in title and "<x>" not in title


def _app_sources():
    files = sorted(APP_DIR.glob("*.js"))
    assert files
    return {f.name: f.read_text(encoding="utf-8") for f in files}


def test_no_unsafe_dom_sinks():
    for name, src in _app_sources().items():
        for token in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
            assert token not in src, f"{token} in {name}"


def test_no_unsafe_attribute_names():
    bad = {"href", "src", "srcdoc", "style", "formaction"}
    for name, src in _app_sources().items():
        for m in re.finditer(r"setAttribute\(\s*([\"'])([^\"']*)\1", src):
            attr = m.group(2).lower()
            assert attr not in bad and not attr.startswith("on"), f"setAttribute({attr}) in {name}"
    util = (APP_DIR / "util.js").read_text(encoding="utf-8")
    for attr in bad:
        assert f'"{attr}"' in util
    assert 'startsWith("on")' in util


def test_csp_hash_matches_app(viz_town_run):
    html = build_html(viz_town_run)
    csp = re.search(r'http-equiv="Content-Security-Policy" content="([^"]*)"', html).group(1)
    app = html.rsplit("<script>", 1)[1].rsplit("</script>", 1)[0]
    expected = base64.b64encode(hashlib.sha256(app.encode("utf-8")).digest()).decode()
    assert f"'sha256-{expected}'" in csp
    assert "unsafe-eval" not in csp
    assert "default-src 'none'" in csp


def test_app_files_load_order():
    assert APP_FILES[0] == "util.js" and APP_FILES[-1] == "main.js"
    assert APP_FILES[:6] == ("util.js", "look.js", "scene.js", "sky.js", "water.js", "quality.js")
    util = (APP_DIR / "util.js").read_text(encoding="utf-8")
    assert "VIZ.modules" in util and "VIZ.frameHooks" in util
    assert util.index("VIZ.modules") < util.index("VIZ.frameHooks")


def test_cli_viz(viz_town_run, tmp_path):
    run = _copy(viz_town_run, tmp_path)
    target = tmp_path / "sub" / "v.html"
    res = CliRunner().invoke(main, ["viz", str(run), "--out", str(target)])
    assert res.exit_code == 0, res.output
    assert target.exists() and str(target) in res.output
    res = CliRunner().invoke(main, ["viz", str(run)])
    assert res.exit_code == 0 and (run / "viz.html").exists() and str(run / "viz.html") in res.output


def test_cli_viz_not_a_run(tmp_path):
    res = CliRunner().invoke(main, ["viz", str(tmp_path)])
    assert res.exit_code == 2
    assert "error:" in res.stderr


def test_cli_viz_unwritable_out(viz_town_run, tmp_path):
    """An --out that cannot be written is a usage error (exit 2, `error:`), not a traceback."""
    run = _copy(viz_town_run, tmp_path)
    blocker = tmp_path / "file"
    blocker.write_text("x")
    res = CliRunner().invoke(main, ["viz", str(run), "--out", str(blocker / "sub" / "v.html")])  # a parent is a file
    assert res.exit_code == 2, res.output
    assert res.stderr.startswith("error: ") and "Traceback" not in res.output, res.output
    assert isinstance(res.exception, SystemExit)


def test_logger_leaves_a_viz_html_directory_alone(tmp_path):
    """The stale-viz.html cleanup ignores a directory of that name, as rmtree(ignore_errors=True)
    ignores a file named like a derived directory: nothing is raised and nothing is deleted."""
    from llm_island.sim.logging import RunLogger

    run = tmp_path / "run"
    (run / "viz.html").mkdir(parents=True)
    (run / "viz.html" / "keep.txt").write_text("x")
    (run / "metrics").write_text("a file, not the derived directory")
    RunLogger(run).close()
    assert (run / "viz.html" / "keep.txt").read_text() == "x" and (run / "metrics").is_file()


def test_rerun_deletes_viz(tmp_path, smoke_dict):
    from llm_island.config import expand_conditions, load_config
    from llm_island.sim.runner import run_single

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(smoke_dict))
    cfg = load_config(cfg_path)
    cond = expand_conditions(cfg)[0]
    out = tmp_path / "runs"
    run = run_single(cond.config, cond.name, cfg.seeds[0], out, factor_values=cond.factor_values)
    write_html(run)
    assert (run / "viz.html").exists()
    run2 = run_single(cond.config, cond.name, cfg.seeds[0], out, factor_values=cond.factor_values)
    assert run2 == run and not (run / "viz.html").exists()


def test_hostile_run_has_visible_planted_text(viz_hostile_run):
    events = [json.loads(line) for line in (viz_hostile_run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    last = [e["utterances"][-1]["text"] for e in events if e.get("type") == "conversation" and e.get("utterances")]
    assert len(last) >= 2
    assert HOSTILE_TEXT[0] in last and HOSTILE_TEXT[7] in last


def test_frame_loop_failure_reaches_fatal():
    main = (APP_DIR / "main.js").read_text(encoding="utf-8")
    loop = main[main.index("function frame("):]
    try_block = loop[loop.index("try {") : loop.index("test.ready = true")]
    assert "VIZ.frameHooks" in try_block and "VIZ.render" in try_block
    assert "catch (err)" in try_block and "VIZ.fatal(" in try_block and "return;" in try_block


def test_missing_run_start_wording(viz_town_run, tmp_path):
    run = _copy(viz_town_run, tmp_path)
    path = run / "events.jsonl"
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if '"type": "run_start"' not in ln and '"type":"run_start"' not in ln]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    title = re.search(r"<title>(.*?)</title>", build_html(run)).group(1)
    assert "no run_start logged" in title
    assert "None" not in title and "null" not in title


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_viz_el_refuses_forbidden_attributes(tmp_path):
    script = tmp_path / "el.js"
    script.write_text(
        """
const fs = require("fs");
global.window = {};
global.document = { createElement: (tag) => ({ tag, attrs: {}, setAttribute(k, v) { this.attrs[k] = v; } }) };
eval(fs.readFileSync(process.argv[2], "utf8") + "; global.VIZ = VIZ;");
const out = {};
for (const name of ["onclick", "ONERROR", "href", "src", "srcdoc", "style", "formaction"]) {
  try { VIZ.el("div", { attrs: { [name]: "x" } }); out[name] = "allowed"; } catch (e) { out[name] = "refused"; }
}
const ok = VIZ.el("div", { cls: "a", attrs: { title: "t" } }, "<b>");
out.ok = ok.attrs.title === "t" && ok.textContent === "<b>";
let frozen = true;
try { VIZ.FORBIDDEN_ATTRS.push("x"); frozen = false; } catch (e) {}
out.frozen = frozen;
console.log(JSON.stringify(out));
""",
        encoding="utf-8",
    )
    proc = subprocess.run(["node", str(script), str(APP_DIR / "util.js")], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    for name in ("onclick", "ONERROR", "href", "src", "srcdoc", "style", "formaction"):
        assert result[name] == "refused", name
    assert result["ok"] is True and result["frozen"] is True


@pytest.mark.parametrize("name", ["events.jsonl", "structure.json", "personas.json"])
def test_cli_viz_refuses_to_overwrite_run_files(viz_town_run, tmp_path, name):
    run = _copy(viz_town_run, tmp_path)
    target = run / name
    before = target.read_bytes()
    for out in (target, run / "graph" / ".." / name):
        res = CliRunner().invoke(main, ["viz", str(run), "--out", str(out)])
        assert res.exit_code == 2 and "error:" in res.stderr
        assert target.read_bytes() == before


def test_cli_viz_refuses_symlink_to_run_file(viz_town_run, tmp_path):
    run = _copy(viz_town_run, tmp_path)
    link = tmp_path / "link.html"
    link.symlink_to(run / "events.jsonl")
    before = (run / "events.jsonl").read_bytes()
    res = CliRunner().invoke(main, ["viz", str(run), "--out", str(link)])
    assert res.exit_code == 2 and "error:" in res.stderr
    assert (run / "events.jsonl").read_bytes() == before


def test_write_html_controls_still_work(viz_town_run, tmp_path):
    run = _copy(viz_town_run, tmp_path)
    (run / "viz.html").write_text("old")
    assert write_html(run) == run / "viz.html" and (run / "viz.html").read_text().startswith("<!DOCTYPE")
    outside = write_html(run, tmp_path / "elsewhere" / "events.jsonl")
    assert outside.exists()
    fresh = write_html(run, run / "other.html")  # a new file in the run dir is not an overwrite
    assert fresh.exists()


def test_viewer_nits_in_source():
    template = (Path(build.__file__).parent / "template.html").read_text(encoding="utf-8")
    assert re.search(r'<input id="scrub"[^>]*aria-label="[^"]+"', template)
    main_js = (APP_DIR / "main.js").read_text(encoding="utf-8")
    assert "row.t" in main_js and '"tick " + state.tick' not in main_js
    assert "if (state.playing) state.phase = 0" not in main_js and "state.phase >= 1) state.phase = 0" in main_js
    assert "@media" in (APP_DIR / "viz.css").read_text(encoding="utf-8")


def test_look_helpers_written_once():
    """mixHex and the scenery raycast stub are written once (look.js and util.js, both loaded
    before scene, sky, water and agents), the jitter steps read VIZ.look.JITTER, and the smoke
    fades from the sky's own SKY_DAY constant, not a copy of it."""
    src = {name: (APP_DIR / name).read_text(encoding="utf-8") for name in APP_FILES}
    defs = {name: len(re.findall(r"function mixHex|mixHex = \(", text)) for name, text in src.items()}
    assert defs == {name: int(name == "look.js") for name in APP_FILES}, defs
    stubs = {name: len(re.findall(r"raycast = \(\) => \{\}|noRaycast = \(\) => \{\}|noRaycast = function", text)) for name, text in src.items()}
    assert stubs == {name: int(name == "util.js") for name in APP_FILES}, stubs
    scene = src["scene.js"]
    assert "0.94" not in scene.replace("c.len * 0.94", "") and "/ 0.12)" not in scene  # the jitter range is VIZ.look.JITTER
    assert "VIZ.look.JITTER" in scene and "JITTER," in src["look.js"]
    assert "0x8fd0f0" not in scene and "VIZ.SKY_DAY" in scene
    assert scene.count("isObject(sq) && finite(sq.x)") == 1 and scene.count("bucketPoints(clearPoints)") == 2


_SCENE_CHECK = r"""
const fs = require("fs");
const { pathToFileURL } = require("url");
const [util, look, scene, sky, water, three] = process.argv.slice(2);
global.window = {};
const fatal = { textContent: "", hidden: true };
let context = null; // what canvas.getContext("webgl2") returns
global.document = {
  createElement: () => ({ getContext: () => context, addEventListener() {} }),
  getElementById: (id) => (id === "fatal" ? fatal : null),
};
eval([util, look, scene, sky, water].map((f) => fs.readFileSync(f, "utf8")).join("\n") + "; global.VIZ = VIZ;");

const box = (kind, extra) => Object.assign({ kind, x: 8, z: 0, angle: 0, w: 4, d: 4 }, extra);
const hostile = {
  radius: 12,
  square: { x: 0, z: 0, size: 4 },
  locations: {
    a: box("home"),
    b: box("civic", { x: 0, z: 8, angle: 90, w: 6, d: 6 }),
    c: box("constructor"), d: box("hasOwnProperty"), e: box("toString"), f: box("spaceship"), g: box(null),
    h: box("home", { w: null }), i: box("workplace", { d: "5" }), j: box("commercial", { w: -3 }),
    k: box("group_venue", { angle: null }), l: box("home", { x: NaN }), m: null, n: "x", o: [1, 2],
  },
  paths: [[[0, 4], [0, 8]], [[1, 2], null, "x", [3], { 0: 1, 1: 2 }], "junk", [[NaN, 1], [2, 2]], null, 7],
  trees: [[3, 3], [null, 1], "t", [4]],
};
const run = (fn) => {
  try {
    return { ok: fn() };
  } catch (err) {
    return { error: String(err && err.message) };
  }
};

import(pathToFileURL(three).href).then((THREE) => {
  const out = {};
  const island = VIZ.buildIsland(THREE, hostile);
  out.kinds = Object.keys(island.built).sort();
  out.buildings = Object.keys(island.root.getObjectByName("buildings").userData.places).sort().map((id) => "building:" + id);
  out.paths = island.root.getObjectByName("paths").count;
  out.trunks = island.root.getObjectByName("trunks").count;
  out.square = Boolean(island.root.getObjectByName("square"));
  const noSquare = VIZ.buildIsland(THREE, { radius: 12, square: { x: 0, z: 0, size: "8" }, locations: [], paths: { a: 1 } });
  out.noSquare = [Boolean(noSquare.root.getObjectByName("square")), noSquare.root.getObjectByName("paths").count];
  out.badRadius = [null, -1, "40", Infinity, undefined].map((r) => run(() => VIZ.buildIsland(THREE, { radius: r }).radius));
  out.noLayout = run(() => VIZ.buildIsland(THREE, null));
  // A very large island stays cheap: the terrain is not one object or instance per cell.
  const big = VIZ.buildIsland(THREE, { radius: 2000 });
  out.big = { vertices: 0, instances: 0 };
  big.root.traverse((o) => {
    if (o.isMesh) out.big.vertices += o.geometry.attributes.position.count;
    if (o.isInstancedMesh && o.name !== "foam") out.big.instances += o.count; // the foam has its own cap (water test)
  });
  // Textures: every lit material of the island has a map, except the water; the square's tiles vary.
  const maps = { with: 0, without: [] };
  const square = island.root.getObjectByName("square");
  island.root.traverse((o) => {
    if (!o.isMesh) return;
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
      if (!m.isMeshLambertMaterial || o.name === "water" || o.name === "foam") continue;
      if (m.map) maps.with += 1;
      else maps.without.push(o.name || o.parent.name);
    }
  });
  out.maps = maps;
  const tiles = new Set();
  for (let i = 0; i < square.count; i++) tiles.add(square.instanceColor.getX(i).toFixed(4) + "," + square.instanceColor.getY(i).toFixed(4));
  out.squareColours = tiles.size;
  // The role -> texture mapping, and the jitter steps of the part materials.
  const every = { radius: 40, square: { x: 0, z: 0, size: 4 }, paths: [[[0, 6], [0, 12]]], trees: [[10, 10]], locations: {} };
  ["home", "workplace", "civic", "commercial", "group_venue"].forEach((kind, i) => {
    every.locations["k" + i] = box(kind, { x: 10 + i * 6, z: -14, w: 5, d: 5 });
  });
  for (let i = 0; i < 40; i++) every.locations["h" + i] = box("home", { x: -30 + (i % 8) * 7.3, z: 16 + Math.floor(i / 8) * 3.1, w: 5, d: 5 });
  const full = VIZ.buildIsland(THREE, every);
  const nameOf = (m) => VIZ.look.NAMES.find((n) => m.map === VIZ.look.texture(n)) || null;
  const partTextures = {};
  const mains = new Set();
  const mainSteps = new Set();
  const merged = full.root.getObjectByName("buildings");
  const meshOf = (texture) => merged.getObjectByName("buildings:" + texture);
  for (const place of Object.values(merged.userData.places)) {
    const kind = place.kind;
    if (kind === "home") {
      // the main part is the building's first part in its main texture's mesh: its jitter step is in its vertex colour
      const main = meshOf(place.main), at = place.parts[place.main][2] * 3;
      mains.add(main.material);
      mainSteps.add([0, 1, 2].map((k) => main.geometry.attributes.color.array[at + k].toFixed(4)).join(","));
    }
    if (kind === "commercial") out.commercialPlaster = place.parts.plaster[1];
    partTextures[kind] = partTextures[kind] || new Set();
    partTextures[kind].add("main:" + nameOf(meshOf(place.main).material));
    for (const texture of Object.keys(place.parts)) if (texture !== place.main) partTextures[kind].add(nameOf(meshOf(texture).material));
    if (place.windowRange) partTextures[kind].add(nameOf(merged.getObjectByName("windows").material));
  }
  out.mainTexture = {};
  out.partTextures = {};
  for (const kind of Object.keys(partTextures)) {
    out.partTextures[kind] = [...partTextures[kind]].sort();
    out.mainTexture[kind] = out.partTextures[kind].filter((n) => n.startsWith("main:"));
  }
  out.homeMainMaterials = mains.size;
  out.homeMainSteps = mainSteps.size;
  out.ground = {};
  for (const name of ["square", "paths", "trunks", "leaves", "water"]) {
    const o = full.root.getObjectByName(name);
    out.ground[name] = o.material.map ? nameOf(o.material) : null;
  }
  out.bigMap = big.root.getObjectByName("terrain").children.flatMap((m) => [].concat(m.material)).map((m) => [m.map.image.width, m.map.image.height]);
  out.textured = island.textured;
  // WebGL: a null context, then a context the renderer constructor throws on.
  for (const [key, ctx] of [["nullContext", null], ["rendererThrows", {}]]) {
    context = ctx;
    fatal.textContent = "";
    fatal.hidden = true;
    out[key] = [run(() => VIZ.buildScene(THREE, hostile)), fatal.hidden, fatal.textContent];
  }
  console.log(JSON.stringify(out));
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_scene_skips_malformed_layout_and_reaches_fatal(tmp_path):
    """scene.js with the real three.js in node (no browser): malformed layout entries are
    skipped, never drawn at an invented size; no radius means no island; no WebGL context, or
    a renderer constructor that throws, ends in VIZ.fatal with the WebGL message."""
    from llm_island.viz.vendored import read_three

    three = tmp_path / "three.mjs"
    three.write_text(read_three(), encoding="utf-8")
    script = tmp_path / "scene_check.js"
    script.write_text(_SCENE_CHECK, encoding="utf-8")
    files = [str(APP_DIR / name) for name in ("util.js", "look.js", "scene.js", "sky.js", "water.js")]
    proc = subprocess.run(["node", str(script), *files, str(three)], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["kinds"] == ["civic", "home"]
    assert out["buildings"] == ["building:a", "building:b"]
    assert out["paths"] == 5  # only (0,4)-(0,8): z = 4..8 outside the square; every bad point dropped
    assert out["trunks"] == 1 and out["square"] is True
    assert out["noSquare"] == [False, 0]
    island_error = "The island cannot be drawn: the run's layout has no valid radius."
    assert out["badRadius"] == [{"error": island_error}] * 5 and out["noLayout"] == {"error": island_error}
    # radius 2000 has about 12.6 million cells; the terrain is built per row (linear in radius)
    assert out["big"]["instances"] < 1000 and out["big"]["vertices"] < 300_000, out["big"]
    assert out["maps"]["with"] > 0 and out["maps"]["without"] == [], out["maps"]  # every lit part has a texture
    assert out["squareColours"] >= 6 and out["textured"] is True  # 16 tiles: two shades alone give 2, so jitter is on
    assert out["mainTexture"] == {"home": ["main:plaster"], "workplace": ["main:brick"], "civic": ["main:stone"],
                                  "commercial": ["main:plaster"], "group_venue": ["main:plank"]}, out["mainTexture"]
    parts = out["partTextures"]
    assert {"roof", "plank", "door"} <= set(parts["home"]) and {"roof", "plank", "door"} <= set(parts["commercial"])
    # the awning's two white stripes and the knob share the plaster texture with the main part:
    # one mesh of 4 boxes (12 triangles each)
    assert out["commercialPlaster"] == 4 * 12, out["commercialPlaster"]
    assert all("window" in names for names in parts.values())  # every kind has windows, drawn with the window texture
    assert out["ground"] == {"square": "stone", "paths": "path", "trunks": "bark", "leaves": "leaves", "water": None}
    assert out["homeMainMaterials"] == 1  # 41 homes share one material per texture
    assert 2 <= out["homeMainSteps"] <= 5, out["homeMainSteps"]  # and at most 5 jitter steps, in their vertex colours
    assert all(w <= 1024 and h <= 1024 for w, h in out["bigMap"]), out["bigMap"]  # fixed size, whatever the radius
    webgl = "WebGL is not available in this browser; the replay needs WebGL."
    for key in ("nullContext", "rendererThrows"):
        assert out[key] == [{"error": webgl}, False, webgl], key


# The terrain's walls: only the sides a viewer can see are built. A wall between two cells of the
# same mesh is inside the solid, hidden behind the top face, but a software renderer would still
# shade it (overdraw grew with the radius), so it must not exist.
_TERRAIN_WALLS_CHECK = r"""
const fs = require("fs");
const { pathToFileURL } = require("url");
const [util, look, scene, sky, water, three] = process.argv.slice(2);
global.window = {};
global.document = { createElement: () => ({ getContext: () => null, addEventListener() {} }), getElementById: () => null };
eval([util, look, scene, sky, water].map((f) => fs.readFileSync(f, "utf8")).join("\n") + "; global.VIZ = VIZ;");
import(pathToFileURL(three).href).then((THREE) => {
  const out = [];
  for (const radius of [1, 2, 7, 12, 31]) {
    const island = VIZ.buildIsland(THREE, { radius });
    for (const mesh of island.root.getObjectByName("terrain").children) {
      const pos = mesh.geometry.attributes.position, nor = mesh.geometry.attributes.normal;
      const cells = new Set(), zWalls = [], xWalls = [], spans = [], tops = new Set();
      const quads = pos.count / 4;
      for (let q = 0; q < quads; q++) {
        const v = [0, 1, 2, 3].map((k) => [pos.getX(q * 4 + k), pos.getY(q * 4 + k), pos.getZ(q * 4 + k)]);
        const n = [nor.getX(q * 4), nor.getY(q * 4), nor.getZ(q * 4)];
        const lo = (i) => Math.min(...v.map((p) => p[i])), hi = (i) => Math.max(...v.map((p) => p[i]));
        if (n[1] !== 1) spans.push(lo(1).toFixed(3) + ":" + hi(1).toFixed(3)); // a side quad: its y extent
        if (n[1] === 1) tops.add(lo(1).toFixed(3));
        if (n[1] === 1) for (let x = lo(0) + 0.5; x < hi(0); x++) cells.add(x + "," + (lo(2) + 0.5));
        else if (n[2] !== 0) for (let x = lo(0) + 0.5; x < hi(0); x++) zWalls.push(x + "," + (v[0][2] - 0.5 * n[2]) + "," + n[2]);
        else for (let z = lo(2) + 0.5; z < hi(2); z++) xWalls.push((v[0][0] - 0.5 * n[0]) + "," + z + "," + n[0]);
      }
      const want = { z: [], x: [] };
      for (const key of cells) {
        const [x, z] = key.split(",").map(Number);
        for (const s of [-1, 1]) {
          if (!cells.has(x + "," + (z + s))) want.z.push(x + "," + z + "," + s);
          if (!cells.has(x + s + "," + z)) want.x.push(x + "," + z + "," + s);
        }
      }
      const same = (a, b) => JSON.stringify([...a].sort()) === JSON.stringify([...b].sort());
      // the grass mesh: its tops with the grass atlas, then its sides with grass_side over soil
      const mats = [].concat(mesh.material), T = VIZ.terrainShades;
      const sideMap = mats.length === 2 && mats[1].map === VIZ.look.terrainTexture(T.grass, 64, "grass_side", T.soil);
      const groups = mesh.geometry.groups.map((g) => [g.start, g.count, g.materialIndex]);
      // every side quad's triangles are in the side group, every top quad's in the top group
      const index = mesh.geometry.index.array, inGroup = (g, q) => { for (let k = g[0]; k < g[0] + g[1]; k++) if (index[k] >= q * 4 && index[k] < q * 4 + 4) return true; return false; };
      let grouped = groups.length === 2;
      for (let q = 0; grouped && q < quads; q++) grouped = inGroup(groups[nor.getY(q * 4) === 1 ? 0 : 1], q);
      out.push({ radius, tops: [...tops], cells: cells.size, zWalls: zWalls.length, wantZ: want.z.length,
                 spans: [...new Set(spans)], zOk: same(zWalls, want.z), xOk: same(xWalls, want.x), triangles: mesh.geometry.index.count / 3,
                 materials: mats.length, sideMap, grouped, grass: mesh === island.root.getObjectByName("terrain").children[0], topMap: mats[0].map === VIZ.look.terrainTexture(mats.length === 2 ? T.grass : T.sand, 64, mats.length === 2 ? "grass" : "sand") });
    }
  }
  console.log(JSON.stringify(out));
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_terrain_builds_only_the_visible_walls(tmp_path):
    """scene.js in node with the real three.js: for every terrain mesh the walls built are exactly
    the cell sides that border no cell of the same mesh (an interior wall is never seen but costs
    a software renderer one shaded layer per row), and the z walls come to about the shoreline's length."""
    from llm_island.viz.vendored import read_three

    three = tmp_path / "three.mjs"
    three.write_text(read_three(), encoding="utf-8")
    script = tmp_path / "walls_check.js"
    script.write_text(_TERRAIN_WALLS_CHECK, encoding="utf-8")
    files = [str(APP_DIR / name) for name in ("util.js", "look.js", "scene.js", "sky.js", "water.js")]
    proc = subprocess.run(["node", str(script), *files, str(three)], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    meshes = json.loads(proc.stdout.strip().splitlines()[-1])
    assert len(meshes) == 10
    for m in meshes:
        assert m["zOk"] and m["xOk"], m  # no interior wall, no missing exposed one
    for m in meshes:  # every wall spans its mesh's whole height: grass 0 down to -2, sand -0.35 down to -2.35
        want = {"0.000": "-2.000:0.000", "-0.350": "-2.350:-0.350"}  # the top it has, and the span of its walls
        assert [want[t] for t in m["tops"]] == m["spans"], m
    for m in meshes:  # the grass (top 0) has its sides in grass_side over soil; the sand is one textured material
        grass = m["grass"]
        assert m["topMap"] is True and (m["materials"], m["sideMap"], m["grouped"]) == ((2, True, True) if grass else (1, False, False)), m
    big = [m for m in meshes if m["radius"] == 31]
    # the z walls of both meshes come to about two shore lengths (354 measured), not one wall per row and side
    assert sum(m["zWalls"] for m in big) < 4 * math.pi * 31 + 10, big


_MERGE_CHECK = r"""
const fs = require("fs");
const { pathToFileURL } = require("url");
const [util, look, scene, sky, water, three] = process.argv.slice(2);
global.window = {};
global.document = { createElement: () => ({ getContext: () => null, addEventListener() {} }), getElementById: () => null };
eval([util, look, scene, sky, water].map((f) => fs.readFileSync(f, "utf8")).join("\n") + "; global.VIZ = VIZ;");
import(pathToFileURL(three).href).then((THREE) => {
  // a town of `homes` households on rings round the square, with one of each other kind: 16
  // buildings 4 x 4 a ring, rings 9 apart from 18 out, so no two footprints meet
  const town = (homes) => {
    const radius = 20 + 2 * Math.sqrt(homes) * 4, locations = {};
    const kinds = ["workplace", "civic", "commercial", "group_venue"];
    const n = homes + kinds.length;
    for (let i = 0; i < n; i++) {
      const ring = 18 + 9 * Math.floor(i / 16), a = ((i % 16) + 0.5 * Math.floor(i / 16)) * (360 / 16), r = (a * Math.PI) / 180;
      const x = Math.cos(r) * ring, z = Math.sin(r) * ring;
      locations["p" + String(i).padStart(3, "0")] = { kind: i < kinds.length ? kinds[i] : "home", x, z, angle: a, w: 4, d: 4, door: [x - Math.cos(r) * 2, z - Math.sin(r) * 2] };
    }
    return { radius, square: { x: 0, z: 0, size: 6 }, paths: [], trees: [], locations };
  };
  const out = {};
  const look = (homes) => {
    const island = VIZ.buildIsland(THREE, town(homes));
    const group = island.root.getObjectByName("buildings");
    const places = group.userData.places;
    // draw objects: every mesh (instanced or not) the buildings add to the island
    let draws = 0;
    group.traverse((o) => { if (o.isMesh) draws += 1; });
    let triangles = 0;
    group.traverse((o) => { if (o.isMesh) triangles += o.geometry.index.count / 3; });
    // picking: a ray straight down onto the middle of each building lands on that building
    const ray = new THREE.Raycaster();
    let named = 0;
    for (const [id, p] of Object.entries(places)) {
      ray.set(new THREE.Vector3(p.x, 40, p.z), new THREE.Vector3(0, -1, 0));
      const hit = ray.intersectObject(island.root, true).find((h) => h.object.parent === group);
      if (hit && VIZ.buildingAt(hit) === id) named += 1;
    }
    // world-space vertices: each building's first part (its main body) lands on its box turned into its frame
    let worst = 0;
    const frame = new THREE.Object3D(), v = new THREE.Vector3();
    for (const p of Object.values(places)) {
      const mesh = group.getObjectByName("buildings:" + p.main), [, , vertex] = p.parts[p.main], b = p.boxes[0];
      frame.position.set(p.x, 0, p.z); frame.rotation.set(0, (-p.angle * Math.PI) / 180, 0); frame.updateMatrix();
      const inv = frame.matrix.clone().invert(), pos = mesh.geometry.attributes.position;
      for (let k = 0; k < 24; k++) {
        v.fromBufferAttribute(pos, vertex + k).applyMatrix4(inv);
        worst = Math.max(worst, Math.min(Math.abs(v.x - b[0]), Math.abs(v.x - b[3])), Math.min(Math.abs(v.y - b[1]), Math.abs(v.y - b[4])), Math.min(Math.abs(v.z - b[2]), Math.abs(v.z - b[5])));
      }
    }
    // the closest two buildings' centres (a 4 x 4 footprint reaches 2.83 from its centre)
    const at = Object.values(places);
    let apart = Infinity;
    for (let i = 0; i < at.length; i++) for (let j = 0; j < i; j++) apart = Math.min(apart, Math.hypot(at[i].x - at[j].x, at[i].z - at[j].z));
    return { island, group, out: { buildings: Object.keys(places).length, draws, triangles, named, worst, apart,
      cast: group.children.filter((c) => c.name !== "windows").every((c) => c.castShadow && c.receiveShadow), smoke: island.smoke.count } };
  };
  const small = look(10);
  // building again disposes the last island's merged building meshes and its materials
  let disposed = 0;
  for (const mesh of small.group.children) mesh.geometry.addEventListener("dispose", () => (disposed += 1));
  const materials = new Set(small.group.children.map((c) => c.material));
  for (const name of ["trunks", "paths"]) materials.add(small.island.root.getObjectByName(name).material);
  const freed = new Set();
  for (const m of materials) m.addEventListener("dispose", () => freed.add(m));
  const large = look(60);
  out.small = small.out;
  out.large = large.out;
  out.disposed = [disposed, small.group.children.length];
  out.materials = [freed.size, materials.size, [...large.group.children].every((c) => !materials.has(c.material))];
  out.missHit = VIZ.buildingAt({ object: large.island.root.getObjectByName("trunks") || new THREE.Object3D(), faceIndex: 0 });
  console.log(JSON.stringify(out));
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_building_draw_calls_stay_flat(tmp_path):
    """scene.js in node with the real three.js: the buildings of a 10-household and a 60-household
    town are the same handful of merged meshes (one per texture plus the windows), so the draw
    calls do not grow with the town; a raycast onto any building still names it (each merged
    mesh maps its triangles to buildings), every part keeps its place in its building's frame, the
    merged parts cast and receive shadows, and a rebuild disposes the last island's meshes and
    materials."""
    from llm_island.viz.vendored import read_three

    three = tmp_path / "three.mjs"
    three.write_text(read_three(), encoding="utf-8")
    script = tmp_path / "merge_check.js"
    script.write_text(_MERGE_CHECK, encoding="utf-8")
    files = [str(APP_DIR / name) for name in ("util.js", "look.js", "scene.js", "sky.js", "water.js")]
    proc = subprocess.run(["node", str(script), *files, str(three)], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    small, large = out["small"], out["large"]
    assert small["buildings"] == 14 and large["buildings"] == 64, out
    assert large["triangles"] > 3 * small["triangles"], out  # the large town really draws more
    assert large["draws"] - small["draws"] <= 1 and large["draws"] <= 7, out  # but not with more draw calls
    for town in (small, large):
        assert town["named"] == town["buildings"], town  # picking still identifies each building
        assert town["worst"] < 1e-4 and town["cast"] is True, town
    assert large["smoke"] > small["smoke"] > 0, out  # chimney smoke stays per chimney
    assert out["disposed"][0] == out["disposed"][1] > 0, out["disposed"]
    assert out["materials"][0] == out["materials"][1] >= 8 and out["materials"][2] is True, out["materials"]
    assert small["apart"] >= 6 and large["apart"] >= 6, out  # no two footprints overlap
    assert out["missHit"] is None


_SMALL_LAMPS_CHECK = r"""
const fs = require("fs");
const { pathToFileURL } = require("url");
const [util, look, scene, sky, water, three, layoutsPath] = process.argv.slice(2);
global.window = {};
global.document = { createElement: () => ({ getContext: () => null, addEventListener() {} }), getElementById: () => null };
eval([util, look, scene, sky, water].map((f) => fs.readFileSync(f, "utf8")).join("\n") + "; global.VIZ = VIZ;");
import(pathToFileURL(three).href).then((THREE) => {
  const out = {};
  const layouts = JSON.parse(fs.readFileSync(layoutsPath, "utf8"));
  layouts.none = { radius: 20, square: { x: 0, z: 0, size: 6 }, paths: [], trees: [], locations: {} };
  for (const [name, layout] of Object.entries(layouts)) {
    VIZ.buildIsland(THREE, layout);
    // agents' slots crowd every door, and every place has slots
    const ids = Object.keys(layout.locations);
    const crowd = ids.flatMap((id) => { const l = layout.locations[id], a = (l.angle * Math.PI) / 180, nx = -Math.cos(a), nz = -Math.sin(a); return [-1.6, 0, 1.6].flatMap((t) => [1.2, 3.0].map((n) => [l.door[0] + nx * n - nz * t, l.door[1] + nz * n + nx * t])); });
    const u = VIZ.placeProps(layout, crowd, ids).userData;
    const L = u.lamps, first = L.length - u.pathLamps;
    let spacing = Infinity;
    for (let i = first; i < L.length; i++) for (let j = 0; j < L.length; j++) if (j !== i) spacing = Math.min(spacing, Math.hypot(L[i][0] - L[j][0], L[i][1] - L[j][1]));
    const path = L.slice(first);
    out[name] = {
      lamps: L.length, path: u.pathLamps, fallback: u.fallbackLamp, spacing, candidates: u.lampCandidates,
      clear: Math.min(Infinity, ...path.flatMap(([x, z]) => crowd.map(([cx, cz]) => Math.hypot(cx - x, cz - z)))),
      door: Math.min(Infinity, ...path.flatMap(([x, z]) => ids.map((id) => Math.hypot(layout.locations[id].door[0] - x, layout.locations[id].door[1] - z)))),
    };
  }
  console.log(JSON.stringify(out));
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_small_islands_keep_a_path_lamp(tmp_path):
    """scene.js in node: on the smallest towns, whose short paths' lamp spots all fall near the
    square's corner lamps, the 6.0 spacing does not take every path lamp. With agents' slots at
    every door, a town of 1 or 2 households (0-2 workplaces) keeps at least one path lamp under the
    full spacing rule; with no household the spacing would leave none, so the first spot it turned
    down is placed after all (still clear of slots and busy doors). An island with no paths keeps
    only its four corner lamps."""
    from test_viz_layout import RESOURCES, synthetic

    from llm_island.viz.layout import build_layout

    layouts = {f"{h}h{w}w": build_layout(synthetic(h, w), RESOURCES, ["town_square"]) for h in (0, 1, 2) for w in (0, 1, 2)}
    three = tmp_path / "three.mjs"
    three.write_text(read_three(), encoding="utf-8")
    (tmp_path / "layouts.json").write_text(json.dumps(layouts), encoding="utf-8")
    script = tmp_path / "small_lamps_check.js"
    script.write_text(_SMALL_LAMPS_CHECK, encoding="utf-8")
    files = [str(APP_DIR / name) for name in ("util.js", "look.js", "scene.js", "sky.js", "water.js")]
    proc = subprocess.run(["node", str(script), *files, str(three), str(tmp_path / "layouts.json")], capture_output=True, text=True,
                          timeout=60, check=False)  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    for h in (1, 2):
        for w in (0, 1, 2):
            town = out[f"{h}h{w}w"]
            assert town["path"] >= 1 and town["fallback"] is False and town["spacing"] >= 6.0 - 1e-9, (h, w, town)
    for w in (0, 1, 2):
        town = out[f"0h{w}w"]
        assert town["candidates"] > 0 and town["path"] == 1 and town["fallback"] is True and town["lamps"] == 5, (w, town)
        assert town["clear"] >= 2.2 - 1e-9 and town["door"] >= 3.0 - 1e-9, (w, town)  # the fallback keeps the other rules
    assert out["none"]["lamps"] == 4 and out["none"]["path"] == 0 and out["none"]["fallback"] is False, out["none"]


_PROPS_CHECK = r"""
const fs = require("fs");
const { pathToFileURL } = require("url");
const [util, look, scene, sky, water, three, layoutPath] = process.argv.slice(2);
global.window = {};
global.document = { createElement: () => ({ getContext: () => null, addEventListener() {} }), getElementById: () => null };
eval([util, look, scene, sky, water].map((f) => fs.readFileSync(f, "utf8")).join("\n") + "; global.VIZ = VIZ;");
import(pathToFileURL(three).href).then((THREE) => {
  const out = {};
  const layout = JSON.parse(fs.readFileSync(layoutPath, "utf8"));
  const overlap = (a, b) => [0, 1, 2].every((i) => a[i] < b[i + 3] && b[i] < a[i + 3]);
  // --- the five kinds: windows, doors, distinct silhouettes
  const every = { radius: 40, square: { x: 0, z: 0, size: 4 }, paths: [], trees: [], locations: {} };
  const kinds = ["home", "workplace", "civic", "commercial", "group_venue"];
  kinds.forEach((kind, i) => { every.locations[kind] = { kind, x: 10 + i * 8, z: -14, angle: 0, w: 5, d: 5 }; });
  const island = VIZ.buildIsland(THREE, every);
  out.kinds = {};
  const merged = island.root.getObjectByName("buildings");
  const wm = merged.getObjectByName("windows");
  for (const kind of kinds) {
    const place = merged.userData.places[kind];
    const { windows, door } = place;
    // the building's triangles in the merged meshes, counted from its ranges
    const tri = Object.values(place.parts).reduce((n, r) => n + r[1], 0) + place.windowRange[1];
    out.kinds[kind] = {
      windows: windows.length, doorBox: Boolean(door), clear: windows.every((w) => !overlap(w, door)),
      windowTriangles: place.windowRange[1], triangles: place.triangles, counted: tri, castShadow: wm.castShadow, textures: Object.keys(place.parts).length,
    };
  }
  out.merged = { meshes: merged.children.length, partsCast: merged.children.filter((c) => c.name !== "windows").every((c) => c.castShadow && c.receiveShadow),
                 windowMeshes: merged.children.filter((c) => c.name === "windows").length, receive: wm.receiveShadow };
  out.sharedWindowMaterial = new Set(merged.children.filter((c) => c.material.emissiveMap).map((c) => c.material)).size;
  const wmat = wm.material;
  out.windowMaterial = { lambert: wmat.isMeshLambertMaterial, emissive: wmat.emissive.getHex(), map: Boolean(wmat.map), same: island.windowMaterial === wmat };
  out.triDistinct = new Set(Object.values(out.kinds).map((k) => k.triangles)).size;
  // --- props on the reference layout
  const big = VIZ.buildIsland(THREE, layout);
  // the buildings' meshes (draw calls) on the reference layout, and the materials they use
  const bigBuildings = big.root.getObjectByName("buildings");
  const partMaterials = new Set(bigBuildings.children.filter((c) => c.name.startsWith("buildings:")).map((c) => c.material));
  out.drawCalls = { buildings: Object.keys(bigBuildings.userData.places).length, meshes: bigBuildings.children.length, materials: partMaterials.size };
  const props = VIZ.placeProps(layout, []);
  const at = (mesh) => { const m = new THREE.Matrix4(), v = new THREE.Vector3(); return Array.from({ length: mesh.count }, (_, i) => (mesh.getMatrixAt(i, m), v.setFromMatrixPosition(m).toArray())); };
  const parts = Object.fromEntries(props.children.map((c) => [c.name, at(c)]));
  out.partCounts = Object.fromEntries(Object.entries(parts).map(([k, v]) => [k, v.length]));
  out.children = props.children.length;
  const pathCells = new Set(at(big.root.getObjectByName("paths")).map(([x, , z]) => Math.round(x) + "," + Math.round(z)));
  const sq = layout.square, half = sq.size / 2;
  const locs = Object.values(layout.locations).filter((l) => l.door);
  const frame = (l) => { const a = (l.angle * Math.PI) / 180; return { nx: -Math.cos(a), nz: -Math.sin(a), door: l.door }; };
  const bad = { path: 0, square: 0, strip: 0 };
  const every_prop = Object.entries(parts).flatMap(([name, list]) => list.map((p) => [name, p]));
  for (const [, [x, , z]] of every_prop) {
    if (pathCells.has(Math.round(x) + "," + Math.round(z))) bad.path += 1;
    if (Math.max(Math.abs(x - sq.x), Math.abs(z - sq.z)) <= half) bad.square += 1;
    for (const l of locs) {
      const f = frame(l);
      const u = (x - f.door[0]) * f.nx + (z - f.door[1]) * f.nz, v = -(x - f.door[0]) * f.nz + (z - f.door[1]) * f.nx;
      if (u >= 0 && u <= 2 && Math.abs(v) <= 0.5) bad.strip += 1;
    }
  }
  out.bad = bad;
  out.total = every_prop.length;
  // every home has fence instances (boards or posts in its yard)
  const toLocal = (l, x, z) => { const a = (l.angle * Math.PI) / 180; return [(x - l.x) * Math.cos(a) + (z - l.z) * Math.sin(a), -(x - l.x) * Math.sin(a) + (z - l.z) * Math.cos(a)]; };
  out.homes = Object.values(layout.locations).filter((l) => l.kind === "home").map((l) =>
    ["fence", "fence-posts"].reduce((n, name) => n + parts[name].filter(([x, , z]) => { const [lx, lz] = toLocal(l, x, z); return lx > -l.d / 2 && lx < l.d / 2 + 1.5 && Math.abs(lz) < l.w / 2 + 1.5; }).length, 0));
  // lamp posts at all four corners of the square, and along the paths
  const lamps = parts["lamp-posts"];
  out.corners = [-1, 1].flatMap((sx) => [-1, 1].map((sz) => lamps.some(([x, , z]) => Math.sign(x - sq.x) === sx && Math.sign(z - sq.z) === sz && Math.max(Math.abs(x - sq.x), Math.abs(z - sq.z)) < half + 3 && Math.min(Math.abs(x - sq.x), Math.abs(z - sq.z)) > half)));
  out.lamps = lamps.length;
  out.pathLamps = [props.userData.pathLamps, props.userData.lampCandidates, props.userData.spacedLamps];
  // the corner lamps come first; each path lamp's nearest other lamp (any lamp)
  const lampSpacing = (u) => { const L = u.lamps, first = L.length - u.pathLamps; let least = Infinity;
    for (let i = first; i < L.length; i++) for (let j = 0; j < L.length; j++) if (j !== i) least = Math.min(least, Math.hypot(L[i][0] - L[j][0], L[i][1] - L[j][1]));
    return least; };
  out.lampSpacing = lampSpacing(props.userData);
  out.cornerFirst = props.userData.lamps.slice(0, 4).every(([x, z]) => Math.max(Math.abs(x - sq.x), Math.abs(z - sq.z)) < half + 3);
  out.heads = parts["lamp-heads"].length;
  // beds beside doors (homes and shops), flowers seeded
  out.beds = parts.soil.length;
  out.flowers = parts.flowers.length;
  // every home and shop has a bed within 3 of its door; the soil's length is the bed's
  const bedAt = (list, pl) => Math.min(...list.map(([x, , z]) => Math.hypot(x - pl.door[0], z - pl.door[1])));
  const bedPlaces = Object.entries(layout.locations).filter(([, l]) => l.kind === "home" || l.kind === "commercial").map(([id, l]) => ({ id, ...l }));
  out.bedDist = bedPlaces.map((l) => [l.id, bedAt(parts.soil, l)]);
  // clear points that crowd both sides of every door (half + 0.2 and half + 2.6 along the facade): no 1 x 2 bed fits, a 1 x 1 bed does
  const face = { home: (l) => -(l.d - 0.6) / 2, commercial: (l) => 0.2 - (l.d - 0.8) / 2 };
  const halfOf = { home: 0.9, commercial: 1.0 };
  const world = (l, lx, lz) => { const a = (l.angle * Math.PI) / 180; return [l.x + lx * Math.cos(a) - lz * Math.sin(a), l.z + lx * Math.sin(a) + lz * Math.cos(a)]; };
  const crowd = bedPlaces.flatMap((l) => [-1, 1].flatMap((sg) => [0, 2.4].map((off) => world(l, face[l.kind](l) - 0.55, sg * (halfOf[l.kind] + 0.2 + off)))));
  const crowded = VIZ.placeProps(layout, crowd);
  // distance from a point to instance i's box (a unit cube scaled and turned by its matrix), on the ground plane
  const boxDist = (mesh, i, px, pz) => {
    mesh.getMatrixAt(i, m4);
    const s = [0, 1, 2].map((k) => new THREE.Vector3().setFromMatrixColumn(m4, k).length());
    const u = new THREE.Vector3(px, 0.09, pz).applyMatrix4(m4.clone().invert());
    return Math.hypot(Math.max(Math.abs(u.x) * s[0] - s[0] / 2, 0), Math.max(Math.abs(u.z) * s[2] - s[2] / 2, 0));
  };
  const soil = crowded.children.find((c) => c.name === "soil");
  const m4 = new THREE.Matrix4();
  const lens = Array.from({ length: soil.count }, (_, i) => (soil.getMatrixAt(i, m4), new THREE.Vector3().setFromMatrixColumn(m4, 2).length()));
  const soilAt = at(soil);
  out.crowded = {
    dist: bedPlaces.map((l) => [l.id, bedAt(soilAt, l)]), lens, clearance: Math.min(...Array.from({ length: soil.count }, (_, i) => Math.min(...crowd.map(([cx, cz]) => boxDist(soil, i, cx, cz))))),
    flowersInBeds: crowded.children.find((c) => c.name === "flowers").count > 0,
  };
  // lamp heads keep 0.5 clear of every building part (boxes in the building's own frame)
  const heads = props.children.find((c) => c.name === "lamp-heads");
  const headAt = at(heads);
  let gap = Infinity;
  for (const [hx, , hz] of headAt) {
    for (const [id, l] of Object.entries(layout.locations)) {
      const place = bigBuildings.userData.places[id];
      if (!place) continue;
      const [lx, lz] = toLocal(l, hx, hz);
      for (const b of place.boxes.concat(place.windows)) {
        const dx = Math.max(b[0] - lx, 0, lx - b[3]), dz = Math.max(b[2] - lz, 0, lz - b[5]);
        gap = Math.min(gap, Math.hypot(dx, dz) - 0.18);
      }
    }
  }
  out.lampGap = gap;
  // lamp readability: agents' slots at every door; path lamps keep 2.2 from each slot point and 3.0 from the door of a place with slots
  const ids = Object.keys(layout.locations);
  const doorCrowd = ids.flatMap((id) => { const l = layout.locations[id], a = (l.angle * Math.PI) / 180, nx = -Math.cos(a), nz = -Math.sin(a); return [-1.6, 0, 1.6].flatMap((t) => [1.2, 3.0].map((n) => [l.door[0] + nx * n - nz * t, l.door[1] + nz * n + nx * t])); });
  const readable = VIZ.placeProps(layout, doorCrowd, ids);
  const lampPos = at(readable.children.find((c) => c.name === "lamp-posts")).map(([x, , z]) => [x, z]);
  out.lampRules = {
    clear: Math.min(...lampPos.flatMap(([x, z]) => doorCrowd.map(([cx, cz]) => Math.hypot(cx - x, cz - z)))),
    // the path lamps only (the square's corner lamps are not near a door): every lamp here is checked, none may be within 3.0 of a door
    door: Math.min(...lampPos.flatMap(([x, z]) => ids.map((id) => Math.hypot(layout.locations[id].door[0] - x, layout.locations[id].door[1] - z)))),
    placed: [readable.userData.pathLamps, readable.userData.lampCandidates], slid: readable.userData.slidLamps, lamps: lampPos.length,
    spacing: lampSpacing(readable.userData), spaced: readable.userData.spacedLamps,
    corners: [-1, 1].flatMap((sx) => [-1, 1].map((sz) => lampPos.some(([x, z]) => Math.sign(x - sq.x) === sx && Math.sign(z - sq.z) === sz && Math.max(Math.abs(x - sq.x), Math.abs(z - sq.z)) < half + 4.5))),
    // only the doors of places with slots count: one place without, its door area may hold a lamp
    open: VIZ.placeProps(layout, doorCrowd, []).userData.pathLamps,
  };
  // placing twice keeps one lamp material: the windows' and one lamp's
  VIZ.placeProps(layout, []); VIZ.placeProps(layout, []);
  VIZ.setNightLights(0);
  out.glowCount = VIZ.nightLights().glows.length;
  const again = VIZ.placeProps(layout, []);
  out.deterministic = JSON.stringify(props.children.map((c) => Array.from(c.instanceMatrix.array))) === JSON.stringify(again.children.map((c) => Array.from(c.instanceMatrix.array)));
  // clear points: take some of the props' own places and place again
  const taken = every_prop.filter((_, i) => i % 9 === 0).map(([, [x, , z]]) => [x, z]);
  const cleared = VIZ.placeProps(layout, taken);
  // (beds are checked by their box, not their centre: see the crowded check below)
  const notBed = (c) => c.name !== "soil" && c.name !== "flowers";
  const parts2 = cleared.children.filter(notBed).flatMap((c) => at(c));
  out.nearClear = parts2.filter(([x, , z]) => taken.some(([cx, cz]) => Math.hypot(cx - x, cz - z) < 1.0)).length;
  out.dropped = every_prop.filter(([name]) => name !== "soil" && name !== "flowers").length - parts2.length;
  // raycast: nothing is hit, whatever the ray passes through
  const ray = new THREE.Raycaster();
  out.noRaycast = props.children.every((c) => c.raycast.length === 0 && c.raycast() === undefined);
  const hits = [];
  for (const [, [x, y, z]] of every_prop.slice(0, 60)) { ray.set(new THREE.Vector3(x, y + 5, z), new THREE.Vector3(0, -1, 0)); hits.push(ray.intersectObject(props, true).length); }
  out.hits = hits.reduce((a, b) => a + b, 0);
  // hostile layouts place nothing and do not throw
  out.hostile = [null, {}, { radius: 9, locations: { a: null, b: { kind: "home" } }, paths: [1, [[0, 0]]], square: "x", trees: [[NaN, 1]] }].map((l) => { try { return VIZ.placeProps(l, [[1, 1], null, "x"]).children.map((c) => c.count).reduce((a, b) => a + b, 0); } catch (e) { return "error " + e.message; } });
  // --- night lights and smoke, on the reference island
  const chimneys = Object.values(layout.locations).filter((l) => l.kind === "home" || l.kind === "workplace").length;
  const smoke = big.smoke;
  out.smoke = { chimneys, puffs: smoke.count, name: smoke.group.name, raycast: smoke.mesh.raycast.length === 0 };
  const lampMat = VIZ.placeProps(layout, []).userData.lampMaterial; // the latest placement owns the registry slot
  const glow = (hour) => { VIZ.setNightLights(hour); return [big.windowMaterial.emissiveIntensity, lampMat.emissiveIntensity, smoke.mesh.visible]; };
  out.glow = { noon: glow(12), midnight: glow(0), dusk: glow(20.8), halfLight: glow(20.5), nine: glow(21), dawn: glow(5.2), nullHour: glow(null) };
  const lampColour = lampMat.emissive.getHex();
  out.lampEmissive = lampColour;
  VIZ.setNightLights(0);
  const p1 = JSON.stringify(smoke.positions(1)), p15 = JSON.stringify(smoke.positions(1.5));
  out.smokeMoves = [p1 !== p15, p1 === JSON.stringify(smoke.positions(1))];
  const first = smoke.positions(3);
  const all = Array.from({ length: 150 }, (_, k) => smoke.positions(k * 0.2)).flat();
  out.wrap = { counts: [all.filter((p) => p[4] <= 0.9).length, all.filter((p) => p[4] >= 0.99).length], early: Math.min(...all.filter((p) => p[4] <= 0.9).map((p) => p[3])), near: Math.max(...all.filter((p) => p[4] >= 0.99).map((p) => p[3])) };
  const tops = smoke.positions(0).map((p) => p[1]);
  const ys = Array.from({ length: 80 }, (_, k) => smoke.positions(k * 0.1)[0][1]);
  out.puffs = { sizeMin: Math.min(...first.map((p) => p[3])), sizeMax: Math.max(...first.map((p) => p[3])), rise: Math.max(...ys) - Math.min(...ys) };
  // hidden smoke skips the work, then sync() catches up with the latest time asked for
  const m = new THREE.Matrix4(), v = new THREE.Vector3();
  smoke.mesh.visible = false;
  smoke.update(5);
  smoke.mesh.getMatrixAt(0, m);
  const stale = v.setFromMatrixPosition(m).toArray();
  smoke.mesh.visible = true;
  smoke.sync();
  smoke.mesh.getMatrixAt(0, m);
  const want = smoke.positions(5)[0];
  out.sync = [JSON.stringify(stale) !== JSON.stringify(v.setFromMatrixPosition(m).toArray()), Math.abs(v.y - want[1]) < 1e-5];
  console.log(JSON.stringify(out));
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_buildings_and_props(viz_town_run, tmp_path):
    """scene.js in node with the real three.js: every kind of building has 2+ windows clear of its
    door (one shared glowing material, every window of every building in one merged mesh) and
    distinct triangle counts; on the reference layout the yard props (fences, flower beds, lamp posts) keep off paths, the
    square, agent slots and the strip in front of every door, are seeded, and cannot be picked;
    windows and lamps glow with 0.9 x (1 - daylight); the chimneys' smoke shows only at night and
    moves with the time alone."""
    from llm_island.viz.vendored import read_three

    three = tmp_path / "three.mjs"
    three.write_text(read_three(), encoding="utf-8")
    digest = json.loads(build_html(viz_town_run).split('id="viz-digest">', 1)[1].split("</script>", 1)[0])
    layout = tmp_path / "layout.json"
    layout.write_text(json.dumps(digest["layout"]), encoding="utf-8")
    script = tmp_path / "props_check.js"
    script.write_text(_PROPS_CHECK, encoding="utf-8")
    files = [str(APP_DIR / name) for name in ("util.js", "look.js", "scene.js", "sky.js", "water.js")]
    proc = subprocess.run(["node", str(script), *files, str(three), str(layout)], capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    for kind, k in out["kinds"].items():
        assert k["windows"] >= 2 and k["doorBox"] and k["clear"], (kind, k)  # windows never overlap the door
        assert k["windowTriangles"] == 12 * k["windows"] and k["castShadow"] is False, (kind, k)
    assert out["triDistinct"] == 5, out["kinds"]  # five silhouettes
    assert all(k["triangles"] == k["counted"] and k["textures"] <= 5 for k in out["kinds"].values()), out["kinds"]
    # every building's parts in one mesh per texture (all of them cast and receive shadows) and every
    # window in one mesh (receives only): a few draw calls for all the buildings, not ~6 per building
    m = out["merged"]
    assert m["meshes"] <= 7 and m["partsCast"] and m["windowMeshes"] == 1 and m["receive"] is True, m
    calls = out["drawCalls"]
    assert calls["buildings"] == 15 and calls["meshes"] <= 7, calls
    assert calls["materials"] <= 6, calls  # one vertex-coloured material per texture, shared by every building
    assert out["sharedWindowMaterial"] == 1  # every window of every building shares one material
    assert out["windowMaterial"] == {"lambert": True, "emissive": 0xFFC870, "map": True, "same": True}
    assert out["children"] <= 8 and out["total"] > 100, out  # a handful of instanced meshes, not one mesh per prop
    assert out["bad"] == {"path": 0, "square": 0, "strip": 0}, out["bad"]
    assert out["homes"] and all(n >= 6 for n in out["homes"]), out["homes"]  # every home has a fence
    assert out["corners"] == [True] * 4, out["corners"]  # a lamp post at each corner of the square
    assert out["lamps"] > 4 and out["heads"] == out["lamps"], out  # and some along the paths
    placed, candidates, spaced = out["pathLamps"]
    # with no agents, the 1.4 facade margin drops few path lamps; the 6.0 spacing drops many where
    # paths meet (here 18 of 31 path lamps stay, 11 are spaced out; the reference run with its
    # agents' slots went from 33 lamps, 22 within 16 of the square, to 18, 8 near the square)
    assert candidates >= 24 and placed + spaced >= 0.75 * candidates, out["pathLamps"]
    assert spaced >= 0.3 * candidates and 8 <= placed <= 0.6 * candidates, out["pathLamps"]
    assert out["lampSpacing"] >= 6.0 - 1e-9 and out["cornerFirst"] is True, out  # no path lamp within 6 of another lamp
    assert out["beds"] >= 1 and out["flowers"] >= out["beds"], out
    assert out["bedDist"] and all(d <= 3.0 for _, d in out["bedDist"]), out["bedDist"]  # a bed beside every home's and shop's door
    c = out["crowded"]
    assert c["flowersInBeds"] and all(d <= 3.0 for _, d in c["dist"]), c["dist"]  # still, with slots crowding both sides
    assert c["lens"] and all(round(n, 3) == 1 for n in c["lens"]), c["lens"]  # every bed is 1 x 1 where slots crowd both sides
    assert 1 in [round(n, 3) for n in c["lens"]] and c["clearance"] >= 0.45 - 1e-9, c  # as 1 x 1 beds, their box 0.45 (half a sprite) from every slot
    assert out["lampGap"] >= 0.5, out["lampGap"]  # lamp heads stand clear of every building part
    r = out["lampRules"]
    assert r["clear"] >= 2.2 - 1e-9, r  # a lamp head never stands in front of an agent's torso
    assert r["door"] >= 3.0 - 1e-9, r  # nor near a door that has a crowd
    assert r["slid"] > 0 and r["lamps"] > 4 and r["corners"] == [True] * 4, r  # blocked lamps slide along the path; the square keeps its corners
    assert r["placed"][1] >= 24 and r["placed"][0] >= 8, r["placed"]
    assert r["spacing"] >= 6.0 - 1e-9 and r["spaced"] > 0, r  # the spacing holds whatever slid
    assert r["open"] >= r["placed"][0], r  # a door with no slots does not drop its lamps
    assert out["glowCount"] == 2, out["glowCount"]  # placing props twice does not pile up lamp materials
    assert out["deterministic"] is True
    assert out["nearClear"] == 0 and out["dropped"] > 0, out  # the clear points are kept off, and props moved for them
    assert out["noRaycast"] is True and out["hits"] == 0, out
    assert out["hostile"] == [0, 0, 0], out["hostile"]
    sm = out["smoke"]
    assert sm["name"] == "smoke" and sm["puffs"] == 4 * sm["chimneys"] > 0 and sm["raycast"] is True, sm
    g = out["glow"]
    assert g["noon"] == [0, 0, False] and g["midnight"][0] == pytest.approx(0.9) and g["midnight"][1] == pytest.approx(0.9), g
    assert g["midnight"][2] is True and g["nine"] == [pytest.approx(0.9), pytest.approx(0.9), True] and g["nullHour"] == g["noon"], g
    assert g["dusk"] == [pytest.approx(0.72), pytest.approx(0.72), True] and g["dawn"] == [pytest.approx(0.72), pytest.approx(0.72), True], g  # daylight 0.2: lit, smoking
    assert g["halfLight"] == [pytest.approx(0.45), pytest.approx(0.45), False], g  # daylight 0.5: dimmer, no smoke yet
    assert out["lampEmissive"] == 0xFFD27A
    assert out["smokeMoves"] == [True, True]
    assert out["puffs"]["sizeMax"] <= 0.6 + 1e-9, out["puffs"]
    assert all(n > 0 for n in out["wrap"]["counts"]), out["wrap"]  # the min and max are over real puffs
    assert out["wrap"]["early"] >= 0.3 - 1e-9 and out["wrap"]["near"] < 0.1, out["wrap"]  # shrinks away before the cycle wraps
    assert 2.5 < out["puffs"]["rise"] <= 3.0 + 1e-9, out["puffs"]  # a puff rises up to 3 units
    assert out["sync"] == [True, True]  # shown again after being hidden, the puffs catch up before a frame


_SCENERY_CHECK = r"""
const fs = require("fs");
const { pathToFileURL } = require("url");
const [util, look, scene, sky, water, three, layoutPath] = process.argv.slice(2);
global.window = {};
global.document = { createElement: () => ({ getContext: () => null, addEventListener() {} }), getElementById: () => null };
eval([util, look, scene, sky, water].map((f) => fs.readFileSync(f, "utf8")).join("\n") + "; global.VIZ = VIZ;");
import(pathToFileURL(three).href).then((THREE) => {
  const out = {};
  const layout = JSON.parse(fs.readFileSync(layoutPath, "utf8"));
  const m4 = new THREE.Matrix4(), v3 = new THREE.Vector3(), sc = new THREE.Vector3();
  const at = (mesh) => Array.from({ length: mesh.count }, (_, i) => (mesh.getMatrixAt(i, m4), v3.setFromMatrixPosition(m4).toArray()));
  // --- tree shapes
  const kinds = layout.trees.map(([x, z]) => VIZ.treeKind(x, z));
  out.kinds = [...new Set(kinds)].sort();
  out.kindsAgain = JSON.stringify(kinds) === JSON.stringify(layout.trees.map(([x, z]) => VIZ.treeKind(x, z)));
  out.trees = layout.trees.length;
  const island = VIZ.buildIsland(THREE, layout);
  const trunks = island.root.getObjectByName("trunks"), leaves = island.root.getObjectByName("leaves");
  const perTree = new Map();
  layout.trees.forEach(([x, z], i) => perTree.set(x + "," + z, { kind: kinds[i], top: 0, w: 0 }));
  const off = [];
  for (const mesh of [leaves, trunks]) {
    for (let i = 0; i < mesh.count; i++) {
      mesh.getMatrixAt(i, m4);
      v3.setFromMatrixPosition(m4); sc.setFromMatrixScale(m4);
      const t = perTree.get(v3.x + "," + v3.z);
      if (!t) { off.push([v3.x, v3.z]); continue; }
      t.top = Math.max(t.top, v3.y + sc.y / 2); t.w = Math.max(t.w, sc.x, sc.z);
      if (mesh === trunks) t.trunkTop = v3.y + sc.y / 2;
      else t.leafBase = Math.min(t.leafBase ?? Infinity, v3.y - sc.y / 2);
    }
  }
  const tops = {}, width = {}, joint = {};
  for (const t of perTree.values()) {
    (tops[t.kind] = tops[t.kind] || new Set()).add(t.top.toFixed(3)); width[t.kind] = Math.max(width[t.kind] || 0, t.w);
    (joint[t.kind] = joint[t.kind] || new Set()).add(t.trunkTop.toFixed(3) + ":" + t.leafBase.toFixed(3)); // trunk top : lowest tier's base
  }
  out.shape = { tops: Object.fromEntries(Object.entries(tops).map(([k, s]) => [k, [...s]])), width, off: off.length,
                joint: Object.fromEntries(Object.entries(joint).map(([k, s]) => [k, [...s]])) };
  out.leafCount = [leaves.count, trunks.count];
  // --- scatter on the reference layout
  const props = VIZ.placeProps(layout, []);
  const clear = [];
  for (const l of Object.values(layout.locations)) for (let k = 0; k < 6; k++) clear.push([l.door[0] + 1.2 * Math.cos(k), l.door[1] + 1.2 * Math.sin(k)]);
  const a = VIZ.buildScatter(layout, clear, props), b = VIZ.buildScatter(layout, clear, props);
  const dump = (g) => JSON.stringify(g.children.map((c) => [c.name, c.count, Array.from(c.instanceMatrix.array.slice(0, c.count * 16)), c.instanceColor ? Array.from(c.instanceColor.array.slice(0, c.count * 3)) : null]));
  out.deterministic = dump(a) === dump(b);
  out.names = a.children.map((c) => [c.name, c.count]);
  out.group = [a.name, a.userData.count, a.children.every((c) => c.castShadow === false && c.receiveShadow === true && c.isInstancedMesh)];
  const pts = a.children.flatMap((c) => at(c).map((p) => [c.name, p]));
  const cell = (p) => [Math.round(p[0]), Math.round(p[2])];
  const blocked = new Set();
  const sq = layout.square, half = sq.size / 2;
  for (let x = Math.floor(sq.x - half) - 1; x <= Math.ceil(sq.x + half) + 1; x++) for (let z = Math.floor(sq.z - half) - 1; z <= Math.ceil(sq.z + half) + 1; z++) if (Math.max(Math.abs(x - sq.x), Math.abs(z - sq.z)) <= half + 0.5) blocked.add(x + "," + z);
  at(island.root.getObjectByName("paths")).forEach((p) => blocked.add(Math.round(p[0]) + "," + Math.round(p[2])));
  for (const l of Object.values(layout.locations)) {
    const an = (l.angle * Math.PI) / 180, cs = Math.cos(an), sn = Math.sin(an);
    for (let x = Math.floor(l.x - 8); x <= l.x + 8; x++) for (let z = Math.floor(l.z - 8); z <= l.z + 8; z++) {
      const lx = (x - l.x) * cs + (z - l.z) * sn, lz = -(x - l.x) * sn + (z - l.z) * cs;
      if (Math.abs(lx) <= l.d / 2 + 0.5 && Math.abs(lz) <= l.w / 2 + 0.5) blocked.add(x + "," + z);
    }
  }
  // every cell a prop's box covers, found by walking over the box itself (not the app's bounds of it)
  const cover = new Set();
  let multi = 0;
  const corner = new THREE.Vector3();
  for (const mesh of props.children) {
    for (let i = 0; i < mesh.count; i++) {
      mesh.getMatrixAt(i, m4);
      const mine = new Set();
      for (let u = -0.5; u <= 0.5001; u += 0.1) for (let w = -0.5; w <= 0.5001; w += 0.1) {
        corner.set(u, 0, w).applyMatrix4(m4);
        mine.add(Math.round(corner.x) + "," + Math.round(corner.z));
      }
      if (mine.size > 1) multi++;
      for (const k of mine) cover.add(k);
    }
  }
  for (const k of cover) blocked.add(k);
  out.multiCell = multi;
  layout.trees.forEach(([x, z]) => blocked.add(Math.round(x) + "," + Math.round(z)));
  const near = (cx, cz) => { for (let dx = -1; dx <= 1; dx++) for (let dz = -1; dz <= 1; dz++) if (blocked.has(cx + dx + "," + (cz + dz))) return true; return false; };
  out.bad = {
    near: pts.filter(([, p]) => near(...cell(p))).length,
    edge: pts.filter(([, p]) => { const [cx, cz] = cell(p); return cx * cx + cz * cz > (layout.radius - 3) ** 2; }).length,
    clear: pts.filter(([, p]) => clear.some((c) => Math.hypot(c[0] - p[0], c[1] - p[2]) < 1.0)).length,
  };
  out.total = pts.length;
  const flowers = a.children.find((c) => c.name === "flowers");
  out.flowerColours = new Set(Array.from({ length: flowers.count }, (_, i) => [0, 1, 2].map((k) => flowers.instanceColor.array[i * 3 + k].toFixed(3)).join(","))).size;
  const ray = new THREE.Raycaster();
  let hits = 0;
  for (const [, p] of pts.slice(0, 80)) { ray.set(new THREE.Vector3(p[0], p[1] + 5, p[2]), new THREE.Vector3(0, -1, 0)); hits += ray.intersectObject(a, true).length; }
  out.hits = hits;
  // --- the reference layout: about 1 per 6 eligible cells (grass inside radius - 3, 1 cell from anything in the way, 1.0 from a slot)
  {
    const R = layout.radius - 3;
    let ok = 0;
    for (let x = -R; x <= R; x++) for (let z = -R; z <= R; z++) {
      if (x * x + z * z > R * R || near(x, z)) continue;
      const px = x, pz = z;
      if (clear.some((c) => Math.hypot(c[0] - px, c[1] - pz) < 1.0)) continue;
      ok++;
    }
    out.reference = [a.userData.count, ok];
  }
  // flowers are 0.22 wide; tufts are clearly darker or lighter than the 0x67a649 grass
  out.flowerSize = new THREE.Vector3().setFromMatrixScale((flowers.getMatrixAt(0, m4), m4)).x * flowers.geometry.parameters.width;
  const tufts = a.children.find((c) => c.name === "grass-tufts");
  out.tuftColours = [...new Set(Array.from({ length: tufts.count }, (_, i) => [0, 1, 2].map((k) => tufts.instanceColor.array[i * 3 + k].toFixed(3)).join(",")))];
  // --- a plain island: about 1 per 6 eligible cells
  const plain = { radius: 20, square: { x: 0, z: 0, size: 2 }, paths: [], trees: [], locations: {} };
  let eligible = 0;
  for (let x = -17; x <= 17; x++) for (let z = -17; z <= 17; z++) if (x * x + z * z <= 17 * 17 && !(Math.abs(x) <= 2 && Math.abs(z) <= 2)) eligible++;
  out.plain = [VIZ.buildScatter(plain, []).userData.count, eligible];
  // --- a huge island: capped and cheap (the cells drawn and checked, not the 12.6 million on it);
  // a tiny one and hostile ones do not throw
  const huge = VIZ.buildScatter({ radius: 2000, square: { x: 0, z: 0, size: 4 }, paths: [], trees: [], locations: {} }, []);
  out.huge = [huge.userData.count, huge.children.reduce((n, c) => n + c.count, 0), huge.userData.candidates];
  out.tiny = VIZ.buildScatter({ radius: 3 }, []).userData.count;
  out.hostile = [null, {}, { radius: "x" }, { radius: 9, locations: { a: null }, paths: [1], square: "x", trees: [[NaN, 1]] }].map((l) => { try { return VIZ.buildScatter(l, [[1, 1], null, "x"]).userData.count; } catch (e) { return "error " + e.message; } });
  console.log(JSON.stringify(out));
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_trees_and_scatter(viz_town_run, tmp_path):
    """scene.js in node with the real three.js: the reference layout has all three tree shapes
    (seeded by cell, each within its tree's footprint and of its own height); the scenery scatter
    is seeded, keeps 2 cells off paths, the square, buildings and props, 1.0 off agent slots and
    out of the sand, is about 1 per 6 cells, capped at 2,000 on a huge island, and cannot be hit."""
    three = tmp_path / "three.mjs"
    three.write_text(read_three(), encoding="utf-8")
    digest = json.loads(build_html(viz_town_run).split('id="viz-digest">', 1)[1].split("</script>", 1)[0])
    layout = tmp_path / "layout.json"
    layout.write_text(json.dumps(digest["layout"]), encoding="utf-8")
    script = tmp_path / "scenery_check.js"
    script.write_text(_SCENERY_CHECK, encoding="utf-8")
    files = [str(APP_DIR / name) for name in ("util.js", "look.js", "scene.js", "sky.js", "water.js")]
    proc = subprocess.run(["node", str(script), *files, str(three), str(layout)], capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["kinds"] == ["conifer", "round", "tall"] and out["kindsAgain"] is True, out["kinds"]
    shape = out["shape"]
    assert shape["off"] == 0 and out["leafCount"][1] == out["trees"], shape  # every part is on its tree
    assert all(len(t) == 1 for t in shape["tops"].values()) and len({t[0] for t in shape["tops"].values()}) == 3, shape  # three heights
    assert max(shape["width"].values()) <= 1.9 + 1e-9, shape  # no wider than a round tree used to be
    # the conifer's trunk (1.4 tall) reaches into its lowest tier (base 1.35): no gap under the leaves
    assert shape["joint"]["conifer"] == ["1.400:1.350"], shape["joint"]
    for kind, joints in shape["joint"].items():  # and every shape's trunk meets its leaves
        assert all(float(j.split(":")[0]) >= float(j.split(":")[1]) for j in joints), (kind, joints)
    assert out["deterministic"] is True
    assert [n for n, _ in out["names"]] == ["flowers", "grass-tufts", "rocks"] and all(c > 0 for _, c in out["names"]), out["names"]
    assert out["group"][0] == "scatter" and out["group"][1] == out["total"] and out["group"][2] is True, out["group"]
    assert out["bad"] == {"near": 0, "edge": 0, "clear": 0}, out["bad"]
    assert out["flowerColours"] == 5, out["flowerColours"]
    assert out["flowerSize"] == pytest.approx(0.22), out["flowerSize"]
    srgb = lambda v: 1.055 * v ** (1 / 2.4) - 0.055 if v > 0.0031308 else 12.92 * v  # the instance colours are linear
    lum = lambda c: 0.2126 * srgb(c[0]) + 0.7152 * srgb(c[1]) + 0.0722 * srgb(c[2])
    grass = lum(tuple(((v / 255) / 12.92 if v / 255 <= 0.04045 else (((v / 255) + 0.055) / 1.055) ** 2.4) for v in (0x67, 0xA6, 0x49)))
    tufts = [tuple(float(v) for v in c.split(",")) for c in out["tuftColours"]]
    assert tufts and all(abs(lum(t) - grass) > 0.15 for t in tufts), (grass, out["tuftColours"])  # darker or lighter than the 0x67a649 grass, clearly
    assert out["multiCell"] > 0, out["multiCell"]  # some props (fence boards, beds) cover more than their centre cell
    count, eligible = out["reference"]
    assert eligible / 8 <= count <= eligible / 5, out["reference"]  # about 1 per 6, on the reference layout
    assert out["hits"] == 0
    count, eligible = out["plain"]
    assert eligible / 9 <= count <= eligible / 4, out["plain"]  # about 1 per 6
    # the work is counted, not timed: at most 0.8 x 2,000 cells plus one per row (3,995 rows) are drawn
    assert 0 < out["huge"][0] <= 2000 and out["huge"][1] == out["huge"][0] and out["huge"][2] <= 1600 + 3995, out["huge"]
    assert out["tiny"] == 0 and out["hostile"][:3] == [0, 0, 0], (out["tiny"], out["hostile"])
    assert isinstance(out["hostile"][3], int), out["hostile"]  # a valid radius with junk around it still scatters


_SKY_CHECK = r"""
const fs = require("fs");
const { pathToFileURL } = require("url");
const [util, look, scene, sky, water, three] = process.argv.slice(2);
global.window = {};
global.document = { createElement: () => ({ getContext: () => null, addEventListener() {} }), getElementById: () => null };
eval([util, look, scene, sky, water].map((f) => fs.readFileSync(f, "utf8")).join("\n") + "; global.VIZ = VIZ;");
import(pathToFileURL(three).href).then((THREE) => {
  const out = {};
  const lum = (hex) => {
    const c = new THREE.Color(hex);
    return 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
  };
  const hours = [null, NaN, "x", Infinity, ...Array.from({ length: 49 }, (_, i) => i / 2)];
  out.exposure = hours.map((h) => VIZ.skyColours(h).exposure);
  out.stars = [0, 12, 8, 17, 23, null].map((h) => VIZ.skyColours(h).stars);
  out.duskStars = [18, 19, 20].map((h) => VIZ.skyColours(h).stars);
  out.dawnStars = [6.5, 7].map((h) => VIZ.skyColours(h).stars);
  // the sun's sweep stays inside the horizontal field of view whatever the aspect
  const lateral = (d) => Math.atan2(d[0] * Math.SQRT1_2 - d[2] * Math.SQRT1_2, -d[0] * Math.SQRT1_2 - d[2] * Math.SQRT1_2);
  out.sunReach = [0.5, 0.75, 1, 1.6, 2.5].map((aspect) => {
    const half = Math.atan(Math.tan((22.5 * Math.PI) / 180) * aspect);
    const worst = Math.max(...Array.from({ length: 29 }, (_, i) => Math.abs(lateral(VIZ.skyDiscs(i / 2 + 6, aspect).sun))));
    return worst / half;
  });
  out.sunNoAspect = Math.max(...Array.from({ length: 29 }, (_, i) => Math.abs(lateral(VIZ.skyDiscs(i / 2 + 6).sun)))) > 0.69;
  out.nullIsNoon = JSON.stringify(VIZ.skyColours(null)) === JSON.stringify(VIZ.skyColours(12));
  const noon = VIZ.skyColours(12), night = VIZ.skyColours(0);
  out.noonZenithBelowHorizon = lum(noon.zenith) < lum(noon.horizon);
  out.nightBelowNoon = lum(night.horizon) < lum(noon.horizon);
  out.starsMonotone = [8, 9, 10, 12, 15, 17].every((h) => VIZ.skyColours(h).stars === 0);
  VIZ.state = { tick: 3, phase: 0.5 };
  out.time = VIZ.playbackTime();
  VIZ.state = {};
  out.timeBad = VIZ.playbackTime();
  // clouds: deterministic, +0.6 x per unit time, wrapping
  const a = VIZ.makeClouds(THREE, 12), b = VIZ.makeClouds(THREE, 12);
  out.count = a.centres(0).length;
  out.deterministic = JSON.stringify(a.centres(7.5)) === JSON.stringify(b.centres(7.5));
  const c0 = a.centres(4), c1 = a.centres(14);
  out.shift = c0.map((p, i) => (((c1[i][0] - p[0]) % a.span) + a.span) % a.span);
  out.sameYZ = c0.every((p, i) => p[1] === c1[i][1] && p[2] === c1[i][2]);
  out.heights = c0.map((p) => p[1]);
  out.inside = a.centres(1234.5).every((p) => Math.abs(p[0]) <= a.span / 2);
  a.update(14);
  out.matrixMoved = a.mesh.count > 0 && a.mesh.castShadow === false;
  out.noRaycast = a.mesh.raycast !== THREE.InstancedMesh.prototype.raycast;
  const big = VIZ.makeClouds(THREE, 2000);
  out.bigSpan = big.span;
  // density: clusters per unit of band length, on the smallest islands and on a huge one
  out.density = [a.centres(0).length / a.span, big.centres(0).length / big.span];
  // clouds keep clear of the island and its camera orbit, whatever the radius and the time; the
  // zone grows with the radius (radius + 30, at least 170) and the band is 130 deep
  out.zone = [3, 12, 40, 130, 200, 2000].map((r) => {
    const c = VIZ.makeClouds(THREE, r);
    let least = Infinity, most = 0;
    for (let t = 0; t < 3000; t += 37) for (const p of c.centres(t)) { least = Math.min(least, Math.abs(p[2])); most = Math.max(most, Math.abs(p[2]), Math.abs(p[0])); }
    return [r, least, c.zone, c.span, most, c.reach];
  });
  // the clouds' undersides stay above the camera zoomed all the way out at the default tilt
  const L = VIZ.CAMERA_LIMITS;
  out.cameraTop = L.zoomMax * Math.cos(L.polar);
  out.floor = a.floor;
  out.lowest = Math.min(...[3, 130, 2000].flatMap((r) => VIZ.makeClouds(THREE, r).centres(0).map((p) => p[1] - 12 / 6)));
  // golden hour: warmer horizon (red over blue) and cloud tint at 07:00 and 19:00 than at noon
  const rb = (hex) => ((hex >> 16) & 255) / Math.max(hex & 255, 1);
  out.warm = [7, 19].map((h) => [rb(VIZ.skyColours(h).horizon), rb(VIZ.skyColours(h).cloud), rb(noon.horizon)]);
  out.daylightFlat = [VIZ.daylight(7), VIZ.daylight(12), VIZ.daylight(19), VIZ.skyColours(19).exposure === VIZ.skyColours(12).exposure];
  // stars: a good share 5-35 degrees up, none under the horizon, drawn at least 2 css px
  const sky = VIZ.buildSky(THREE, 12);
  const sp = sky.stars.geometry.attributes.position, deg = [];
  for (let i = 0; i < sp.count; i++) deg.push((Math.asin(sp.getY(i) / Math.hypot(sp.getX(i), sp.getY(i), sp.getZ(i))) * 180) / Math.PI);
  out.starField = { count: sp.count, low: deg.filter((d) => d >= 5 && d <= 35).length, min: Math.min(...deg), size: sky.stars.material.size, attenuation: sky.stars.material.sizeAttenuation };
  // the discs: low enough for a camera tilted to the horizon, the sun sweeping across the view
  const el = (v) => (Math.asin(v[1] / Math.hypot(...v)) * 180) / Math.PI;
  const discs = [6, 8, 10, 13, 16, 20].map((h) => VIZ.skyDiscs(h));
  out.discs = { sun: discs.map((d) => el(d.sun)), moon: discs.map((d) => el(d.moon)), distinctSun: new Set(discs.map((d) => d.sun.map((x) => x.toFixed(3)).join())).size };
  // hidden clouds skip their updates and catch up when drawn again
  const hid = VIZ.makeClouds(THREE, 12), m = new THREE.Matrix4();
  const x0 = (c) => (c.mesh.getMatrixAt(0, m), m.elements[12]);
  const before = x0(hid);
  hid.mesh.visible = false;
  hid.update(20);
  out.hidden = [x0(hid) === before];
  hid.mesh.visible = true;
  hid.sync();
  out.hidden.push(x0(hid) !== before, x0(hid) === x0((() => { const r = VIZ.makeClouds(THREE, 12); r.update(20); r.sync(); return r; })()));
  // the default view of a mid-size to huge island (radius 87 up: zoomed all the way out at the
  // default tilt): whole cubes, after the fade, whose box centre projects inside the frame (about
  // the page's stage in a 1280 x 800 viewport, less its bars), and how many shrank or went
  out.defaultView = [87, 140, 400].map((r) => {
    const view = VIZ.defaultOrbit(r), cam = new THREE.PerspectiveCamera(45, 1280 / 668, 0.5, 1200);
    const s = Math.sin(view.polar) * view.distance;
    cam.position.set(s * Math.cos(view.azimuth), Math.cos(view.polar) * view.distance, s * Math.sin(view.azimuth));
    cam.lookAt(0, 0, 0); cam.updateMatrixWorld();
    const c = VIZ.makeClouds(THREE, r), cm = new THREE.Matrix4(), p = new THREE.Vector3();
    c.sync(cam.position);
    let whole = 0, faded = 0;
    for (let i = 0; i < c.mesh.count; i++) {
      c.mesh.getMatrixAt(i, cm);
      if (cm.elements[0] < 12) { faded += 1; continue; }
      p.setFromMatrixPosition(cm).project(cam);
      if (Math.abs(p.x) < 1 && Math.abs(p.y) < 1 && p.z < 1) whole += 1;
    }
    return { r, distance: view.distance, whole, faded, count: c.mesh.count };
  });
  // update() only records the time: the matrices move at the next sync(), once
  const once = VIZ.makeClouds(THREE, 12), x00 = x0(once);
  let applied = 0;
  const upload = once.mesh.instanceMatrix;
  const version = upload.version;
  once.update(30);
  out.updateOnly = [x0(once) === x00, upload.version === version];
  once.sync(new THREE.Vector3(0, 30, 0));
  applied += upload.version - version;
  out.updateOnly.push(x0(once) !== x00, applied === 1);
  // the cubes near the camera shrink away: none is drawn within the gap, all are full size far off
  const fc = VIZ.makeClouds(THREE, 12), fm = new THREE.Matrix4();
  const sizes = () => Array.from({ length: fc.mesh.count }, (_, i) => (fc.mesh.getMatrixAt(i, fm), fm.elements[0]));
  out.fadeStart = sizes().every((s) => s === 12);
  fc.mesh.getMatrixAt(0, fm);
  const inCloud = new THREE.Vector3().setFromMatrixPosition(fm);
  fc.sync(inCloud);
  const near = sizes();
  out.fade = { first: near[0], smaller: near.filter((s) => s < 12).length, full: near.filter((s) => s === 12).length, gap: fc.gap };
  fc.sync(new THREE.Vector3(0, 30, 0));
  out.fadeFar = sizes().every((s) => s === 12);
  // hidden: the camera move is kept, and applied when the clouds are drawn again
  fc.mesh.visible = false;
  fc.sync(inCloud);
  out.fadeHidden = [sizes().every((s) => s === 12)];
  fc.mesh.visible = true;
  fc.sync();
  out.fadeHidden.push(sizes()[0] === 0);
  // animate registry: runs only when time changed
  let calls = 0;
  VIZ.onAnimate(() => (calls += 1));
  VIZ.animate(5); VIZ.animate(5); VIZ.animate(6);
  out.calls = calls;
  console.log(JSON.stringify(out));
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_sky(tmp_path):
    """The sky in node with the real three.js: skyColours is pure and bounded, the playback
    time is tick plus phase, clouds are seeded and drift +0.6 x per unit time (wrapping), and
    VIZ.animate only runs its groups when the time changed."""
    from llm_island.viz.vendored import read_three

    three = tmp_path / "three.mjs"
    three.write_text(read_three(), encoding="utf-8")
    script = tmp_path / "sky_check.js"
    script.write_text(_SKY_CHECK, encoding="utf-8")
    files = [str(APP_DIR / name) for name in ("util.js", "look.js", "scene.js", "sky.js", "water.js")]
    proc = subprocess.run(["node", str(script), *files, str(three)], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert all(0.85 <= e <= 1.1 for e in out["exposure"]), out["exposure"]
    assert out["stars"] == [1, 0, 0, 0, 1, 0]
    assert out["duskStars"] == [0, 0, 0] and out["dawnStars"] == [0, 0], out  # no stars over the golden sky
    assert all(0.1 < r <= 0.85 for r in out["sunReach"]) and out["sunNoAspect"], out["sunReach"]  # sweeps, but inside the view
    assert out["nullIsNoon"] and out["noonZenithBelowHorizon"] and out["nightBelowNoon"] and out["starsMonotone"]
    assert out["time"] == 3.5 and out["timeBad"] == 0
    assert 10 <= out["count"] <= 16
    assert out["deterministic"] and out["sameYZ"] and out["inside"] and out["matrixMoved"] and out["noRaycast"]
    assert all(56 <= h <= 75 for h in out["heights"]), out["heights"]
    assert out["lowest"] >= out["floor"] >= out["cameraTop"] + 3, out  # no camera at the default tilt reaches a cloud
    assert all(s == pytest.approx(6.0) for s in out["shift"]), out["shift"]
    small, huge = out["density"]
    assert out["bigSpan"] > 1000 and huge == pytest.approx(small, rel=0.2), out["density"]  # a huge island does not spread the clouds thin
    assert out["calls"] == 2
    # a camera inside a cloud: that cube is gone and its neighbours shrink, the far ones stay whole
    assert out["fadeStart"] is True and out["fadeFar"] is True and out["fadeHidden"] == [True, True], out
    assert out["updateOnly"] == [True, True, True, True], out["updateOnly"]  # time and camera together: one recompute
    # a mid-size or huge island's default view is zoomed all the way out, near the band: a few cubes
    # shrink, but plenty of whole ones stay in the frame (53 of 130 at radius 87 and 140, 99 at 400)
    for view in out["defaultView"]:
        assert view["distance"] == 200 and view["whole"] >= 30 and view["whole"] >= 4 * view["faded"], view
    fade = out["fade"]
    assert fade["first"] == 0 and fade["smaller"] >= 2 and fade["full"] >= 10 and fade["gap"] == 30, fade
    for r, least, zone, span, most, reach in out["zone"]:
        assert least >= zone >= 150, (r, least, zone)  # no cluster ever drifts through the camera's orbit
        assert zone == max(170, r + 30) and reach == zone + 130 and span == 2 * reach, (r, zone, reach, span)  # the zone scales with the radius
        assert most <= reach + 1e-9, (r, most, reach)
    assert all(h > 1.15 and c > 1.1 and noon_h < 1 for h, c, noon_h in out["warm"]), out["warm"]  # R > B at dusk and dawn; noon stays blue (B > R)
    assert out["daylightFlat"] == [1, 1, 1, True]  # daylight() and exposure are untouched
    st = out["starField"]
    assert st["count"] == 600 and st["low"] >= 200 and st["min"] >= 2 and st["size"] >= 2 and st["attenuation"] is False, st
    assert all(2 <= e <= 8 for e in out["discs"]["sun"]) and all(4 <= e <= 8 for e in out["discs"]["moon"]), out["discs"]
    assert out["discs"]["distinctSun"] == 6
    assert out["hidden"] == [True, True, True]


def lum_hex(c):
    return 0.2126 * (c >> 16 & 255) + 0.7152 * (c >> 8 & 255) + 0.0722 * (c & 255)


_WATER_CHECK = r"""
const fs = require("fs");
const { pathToFileURL } = require("url");
const [util, look, scene, sky, water, three] = process.argv.slice(2);
global.window = {};
global.document = { createElement: () => ({ getContext: () => null, addEventListener() {} }), getElementById: () => null };
eval([util, look, scene, sky, water].map((f) => fs.readFileSync(f, "utf8")).join("\n") + "; global.VIZ = VIZ;");
import(pathToFileURL(three).href).then((THREE) => {
  const out = {};
  const lum = (hex) => { const c = new THREE.Color(hex); return 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b; };
  const rb = (hex) => ((hex >> 16) & 255) / (hex & 255);
  // waveHeight: pure, bounded
  let worst = 0, same = true, moves = false;
  for (let x = -40; x <= 40; x += 3.7) for (let z = -40; z <= 40; z += 4.1) for (let t = 0; t < 60; t += 1.3) {
    const h = VIZ.waveHeight(x, z, t);
    worst = Math.max(worst, Math.abs(h));
    same = same && h === VIZ.waveHeight(x, z, t);
    moves = moves || h !== VIZ.waveHeight(x, z, t + 0.5);
  }
  out.wave = { worst, same, moves, bad: [NaN, null, "x"].map((v) => VIZ.waveHeight(v, 1, 1)) };
  const R = 14;
  const big = VIZ.buildIsland(THREE, { radius: 2000 });
  const layout = { radius: R, locations: {}, paths: [] };
  const a = VIZ.buildIsland(THREE, layout), b = VIZ.buildIsland(THREE, layout);
  const w = a.root.getObjectByName("water"), foam = a.root.getObjectByName("foam");
  const m = w.material;
  out.material = { phong: m.isMeshPhongMaterial, color: m.color.getHex(), specular: m.specular.getHex(), shininess: m.shininess,
    opacity: m.opacity, vertexColors: m.vertexColors, receive: w.receiveShadow, cast: w.castShadow, vertices: w.geometry.attributes.position.count };
  // shore band lighter than 20 out
  const pos = w.geometry.attributes.position, col = w.geometry.attributes.color;
  const band = [], far = [];
  for (let i = 0; i < pos.count; i++) {
    const r = Math.hypot(pos.getX(i), pos.getZ(i));
    const l = 0.2126 * col.getX(i) + 0.7152 * col.getY(i) + 0.0722 * col.getZ(i);
    if (r >= R - 1 && r <= R + 4) band.push(l);
    else if (r >= R + 20) far.push(l);
  }
  const mean = (v) => v.reduce((p, c) => p + c, 0) / v.length;
  out.band = [band.length, far.length, mean(band), mean(far)];
  // the surface faces up
  const nrm = w.geometry.attributes.normal;
  out.up = Array.from({ length: nrm.count }, (_, i) => nrm.getY(i)).every((y) => y > 0.9);
  // foam on the shoreline
  const mat = new THREE.Matrix4(), p = new THREE.Vector3();
  const spots = (f) => Array.from({ length: f.count }, (_, i) => (f.getMatrixAt(i, mat), p.setFromMatrixPosition(mat).toArray()));
  const s = spots(foam);
  out.foam = { instanced: foam.isInstancedMesh, count: foam.count, maxOff: Math.max(...s.map(([x, , z]) => Math.abs(Math.hypot(x, z) - R))) };
  let shore = 0;
  const half = (z) => (R * R - z * z < 0 ? -1 : Math.floor(Math.sqrt(R * R - z * z) + 1e-9));
  for (let z = -R; z <= R; z++) for (let x = -R; x <= R; x++) {
    if (Math.abs(x) > half(z)) continue;
    if ([[1, 0], [-1, 0], [0, 1], [0, -1]].some(([dx, dz]) => Math.abs(x + dx) > half(z + dz))) shore += 1;
  }
  out.shore = shore;
  out.deterministic = JSON.stringify(s) === JSON.stringify(spots(b.root.getObjectByName("foam")));
  // no cell of foam over land: every piece is outside the land cells
  out.overLand = s.filter(([x, , z]) => Math.abs(Math.round(x)) <= half(Math.round(z)) && Math.abs(x - Math.round(x)) < 0.2 && Math.abs(z - Math.round(z)) < 0.2).length;
  // raycasting ignores both
  out.noRaycast = [w, foam].every((o) => o.raycast.length === 0 && o.raycast() === undefined);
  const ray = new THREE.Raycaster(new THREE.Vector3(R + 0.5, 5, 0), new THREE.Vector3(0, -1, 0));
  out.hits = ray.intersectObject(a.root, true).map((h) => h.object.name);
  // animation: update(time) moves the vertices and foam; the same time is the same state
  const y0 = pos.array.slice(), f0 = spots(foam);
  a.water.update(7);
  const y7 = pos.array.slice(), f7 = spots(foam);
  out.moved = [y0.some((v, i) => v !== y7[i]), JSON.stringify(f0) !== JSON.stringify(f7)];
  out.follows = Math.abs(pos.getY(100) - VIZ.waveHeight(pos.getX(100), pos.getZ(100), 7)) < 1e-5;
  out.foamY = Math.max(...f7.map(([x, y, z]) => Math.abs(y - (-0.6 + VIZ.waveHeight(x, z, 7)))));
  VIZ.quality = () => "low";
  a.water.update(12); // low: back to the still sea (one pose), then no more work at all
  out.lowStill = Array.from(pos.array).every((v, i) => v === y0[i]);
  const posesLow = a.water.poses;
  a.water.update(13); a.water.update(14);
  out.lowNoWork = a.water.poses === posesLow;
  delete VIZ.quality;
  a.water.update(15);
  out.movesAgain = a.water.poses === posesLow + 1;
  // foam: a surf line against the sand, opaque, not tone mapped, 0.85-1.05 of a cell
  out.foamLook = { toneMapped: foam.material.toneMapped, opacity: [], scale: [] };
  for (const time of [0, 1, 2.5, 4, 7.3, 11]) {
    a.water.update(time);
    out.foamLook.opacity.push(foam.material.opacity);
    for (let i = 0; i < foam.count; i += 7) { foam.getMatrixAt(i, mat); out.foamLook.scale.push(mat.elements[0]); }
  }
  const landCells = [];
  for (let z = -R; z <= R; z++) for (let x = -half(z); x <= half(z); x++) landCells.push([x, z]);
  const near = spots(foam).map(([x, , z]) => Math.min(...landCells.map(([lx, lz]) => Math.hypot(x - lx, z - lz))));
  out.foamNear = [mean(near), Math.max(...near)];
  // above the cap the pieces are spread evenly round the shore, not cut off
  const bigFoam = big.root.getObjectByName("foam");
  const bigSpots = spots(bigFoam);
  const quarter = (p) => Math.floor(((Math.atan2(p[2], p[0]) + Math.PI) / (2 * Math.PI)) * 8) % 8;
  out.bigAround = Array.from({ length: 8 }, (_, q) => bigSpots.filter((p) => quarter(p) === q).length);
  const angles = bigSpots.map((p) => Math.atan2(p[2], p[0])).sort((u, v) => u - v);
  const gaps = angles.map((a, i) => (i + 1 < angles.length ? angles[i + 1] - a : angles[0] + 2 * Math.PI - a)); // the last wraps round
  out.bigSpread = { count: bigFoam.count, min: angles[0], max: angles[angles.length - 1], maxGap: Math.max(...gaps), meanGap: 2 * Math.PI / angles.length };
  // colour follows the sky
  const t = (h) => VIZ.waterTint(VIZ.skyColours(h));
  out.sandShades = VIZ.terrainShades.sand;
  out.tint = { noon: t(12), nightDark: lum(t(2)) < lum(t(12)), dusk: rb(t(19)) > rb(t(12)), dusk19: t(19), dusk19Blue: (t(19) & 255) - ((t(19) >> 16) & 255), night: t(2),
    spec: [12, 19, 2].map((h) => VIZ.waterSpecular(VIZ.skyColours(h))), dawn: rb(t(7)) > rb(t(12)), nullHour: t(null) === t(12) };
  a.water.tint(VIZ.skyColours(2));
  out.painted = w.material.color.getHex() === t(2);
  // a huge island stays cheap and capped
  out.big = { vertices: big.root.getObjectByName("water").geometry.attributes.position.count, foam: big.root.getObjectByName("foam").count };
  const tiny = VIZ.buildIsland(THREE, { radius: 3 });
  out.tiny = [tiny.root.getObjectByName("foam").count > 0, Number.isFinite(tiny.root.getObjectByName("water").geometry.attributes.position.getY(5))];
  console.log(JSON.stringify(out));
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_water_and_foam(tmp_path):
    """water.js in node with the real three.js: waveHeight is pure and within 0.08; the water is
    glossy Phong with a lighter shore band and faces up; foam is one InstancedMesh on the real
    land/water boundary cells (about 75% of them, seeded, repeatable, no raycast); both move
    with the time but stay still at low; the colour follows the sky; huge islands stay capped."""
    from llm_island.viz.vendored import read_three

    three = tmp_path / "three.mjs"
    three.write_text(read_three(), encoding="utf-8")
    script = tmp_path / "water_check.js"
    script.write_text(_WATER_CHECK, encoding="utf-8")
    files = [str(APP_DIR / name) for name in ("util.js", "look.js", "scene.js", "sky.js", "water.js")]
    proc = subprocess.run(["node", str(script), *files, str(three)], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["wave"]["worst"] <= 0.08 and out["wave"]["same"] and out["wave"]["moves"] and out["wave"]["bad"] == [0, 0, 0]
    mat = out["material"]
    assert mat["phong"] and mat["color"] == 0x2B7BB9 and mat["specular"] == 0x9FD4FF and mat["shininess"] == 90
    assert mat["opacity"] == 0.9 and mat["vertexColors"] and mat["receive"] is True and mat["cast"] is False
    assert mat["vertices"] < 20000
    n_band, n_far, band, far = out["band"]
    assert n_band > 50 and n_far > 50 and band > far * 1.3, out["band"]
    assert out["up"] is True
    foam = out["foam"]
    assert foam["instanced"] and foam["maxOff"] <= 1.5, foam
    assert 0.5 * out["shore"] <= foam["count"] <= 0.9 * out["shore"], (foam, out["shore"])
    assert out["deterministic"] and out["overLand"] == 0 and out["noRaycast"]
    assert not {"water", "foam"} & set(out["hits"]), out["hits"]
    assert out["moved"] == [True, True] and out["follows"] and out["foamY"] < 0.1 and out["lowStill"]
    tint = out["tint"]
    assert tint["noon"] == 0x2B7BB9 and tint["nightDark"] and tint["dusk"] and tint["dawn"] and tint["nullHour"]
    # dusk: still clearly blue water (not sand-coloured), a dusky blue-violet; the warmth is in the specular light
    assert tint["dusk19Blue"] >= 40 and tint["dusk19"] == 0x3A5080, tint
    assert tint["night"] & 255 > (tint["night"] >> 16) & 255 and lum_hex(tint["night"]) < lum_hex(tint["dusk19"]) < lum_hex(0x2B7BB9)
    noon_spec, dusk_spec, night_spec = tint["spec"]
    rb = lambda c: ((c >> 16) & 255) / (c & 255)
    assert noon_spec == 0x9FD4FF and rb(dusk_spec) > 2 * rb(noon_spec) and rb(night_spec) == rb(noon_spec), tint["spec"]
    # the 19:00 water is clearly bluer than every beach shade (scene.js SAND_SHADES): the water's blue
    # exceeds its red by at least 40 while each sand shade's red exceeds its blue by more
    assert out["sandShades"] and tint["dusk19Blue"] >= 40
    water19 = tint["dusk19"]
    for sand in out["sandShades"]:
        assert (sand >> 16) - (sand & 255) > 40, hex(sand)  # the sand is red-dominant, the water blue-dominant
        assert (sand >> 16) > (tint["dusk19"] >> 16) and (sand & 255) < (water19 & 255) + 40, hex(sand)  # warmer than the water
    assert out["lowNoWork"] and out["movesAgain"]
    look = out["foamLook"]
    assert look["toneMapped"] is False and all(0.85 <= o <= 1.0 for o in look["opacity"]), look
    assert all(0.85 <= v <= 1.05 for v in look["scale"]), (min(look["scale"]), max(look["scale"]))
    assert out["foamNear"][0] < 0.85 and out["foamNear"][1] < 0.95, out["foamNear"]  # the surf line hugs the sand
    assert min(out["bigAround"]) > 0.6 * 6000 / 8, out["bigAround"]  # capped foam spreads all the way round
    spread = out["bigSpread"]
    assert spread["count"] == 6000, spread  # the cap binds exactly
    assert spread["min"] < -math.pi + 0.05 and spread["max"] > math.pi - 0.05, spread  # from one side of the shore to the other
    assert spread["maxGap"] <= 2 * spread["meanGap"], spread  # no hole in the surf line
    assert out["painted"]
    # the work is counted, not timed: a radius-2000 sea stays under 20k vertices and 6,000 foam pieces
    assert out["big"]["vertices"] < 20000 and out["big"]["foam"] <= 6000, out["big"]
    assert out["tiny"] == [True, True]


# look.js in node with the real three.js: the pure pixel-art generator.
_LOOK_CHECK = r"""
const fs = require("fs");
const { pathToFileURL } = require("url");
const [util, look, three] = process.argv.slice(2);
global.window = {};
eval([util, look].map((f) => fs.readFileSync(f, "utf8")).join("\n") + "; global.VIZ = VIZ;");

import(pathToFileURL(three).href).then((THREE) => {
  VIZ.look.use(THREE);
  const lum = (d, i) => 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2];
  const out = { names: VIZ.look.NAMES, faces: {}, hashes: {}, repeat: {} };
  for (const name of VIZ.look.NAMES) {
    const p = VIZ.look.pixels(name);
    const d = p.data;
    let min = 255, alpha = true, all = 0, edge = 0, nEdge = 0, centre = 0, nCentre = 0;
    for (let y = 0; y < 16; y++) {
      for (let x = 0; x < 16; x++) {
        const i = (y * 16 + x) * 4;
        min = Math.min(min, d[i], d[i + 1], d[i + 2]);
        alpha = alpha && d[i + 3] === 255;
        const l = lum(d, i);
        all += l;
        const ring = Math.min(x, y, 15 - x, 15 - y);
        if (ring <= 1) { edge += l; nEdge += 1; }
        if (ring >= 4) { centre += l; nCentre += 1; }
      }
    }
    out.faces[name] = { size: p.size, bytes: d.length, isU8: d instanceof Uint8Array, min, alpha, mean: all / 256, ratio: edge / nEdge / (centre / nCentre) };
    out.hashes[name] = VIZ.look.hash(name);
  }
  out.stable = VIZ.look.pixels("brick").data.every((v, i) => v === VIZ.look.pixels("brick").data[i]);
  out.hashStable = VIZ.look.hash("roof") === VIZ.look.hash("roof");
  out.roof = VIZ.look.hash("roof");
  // the sun and moon sprites: 16x16 RGBA discs, transparent outside the circle
  out.sprites = {};
  for (const name of VIZ.look.SPRITES) {
    const d = VIZ.look.spritePixels(name).data, px = (x, y) => Array.from(d.slice((y * 16 + x) * 4, (y * 16 + x) * 4 + 4));
    const lum = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    const all = [];
    for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) all.push([x, y, px(x, y)]);
    const opaque = all.filter(([, , c]) => c[3] === 255), centre = px(7, 7);
    const rim = all.filter(([x, y, c]) => c[3] > 0 && Math.hypot(x - 7.5, y - 7.5) > 5.3);
    out.sprites[name] = {
      hash: VIZ.look.spriteHash(name), stable: VIZ.look.spriteHash(name) === VIZ.look.spriteHash(name),
      corners: [px(0, 0)[3], px(15, 0)[3], px(0, 15)[3], px(15, 15)[3]], centre: centre,
      transparent: all.filter(([, , c]) => c[3] === 0).length, opaque: opaque.length,
      minChannel: Math.min(...opaque.map(([, , c]) => Math.min(c[0], c[1], c[2]))),
      rimBrighter: rim.some(([, , c]) => lum(c) > lum(centre) + 8),
      darker: opaque.filter(([, , c]) => lum(c) < lum(centre) - 25).length,
    };
    const t = VIZ.look.spriteTexture(name);
    out.sprites[name].texture = [t === VIZ.look.spriteTexture(name), t.magFilter === THREE.NearestFilter, t.minFilter === THREE.NearestFilter, t.generateMipmaps === false, t.colorSpace === THREE.SRGBColorSpace];
  }
  out.sprites.differ = VIZ.look.spriteHash("sun") !== VIZ.look.spriteHash("moon");
  const js = [];
  for (let x = 0; x < 10; x++) for (let z = 0; z < 10; z++) js.push(VIZ.look.jitter(x, 3, z));
  out.jitter = { min: Math.min(...js), max: Math.max(...js), distinct: new Set(js).size, again: js.every((v, i) => v === VIZ.look.jitter(Math.floor(i / 10), 3, i % 10)) };
  out.wild = [VIZ.look.jitter(-1e6, 0.5, 1e9), VIZ.look.jitter(0, 0, 0), VIZ.look.jitter(NaN, 1, 1)];
  const terrain = VIZ.look.terrainPixels([0x6aa84f, 0x5d9b45], 4);
  const gs = VIZ.look.pixels("grass_side").data;
  const rowLum = (y) => { let t = 0; for (let x = 2; x < 14; x++) t += gs[(y * 16 + x) * 4 + 2]; return t / 12; };
  // top of the face is the last row (flipY is false): the band's interior rows (the outermost
  // rows are in the darkened edge ring) against the interior rows at the bottom of the face
  const mean = (rows) => rows.reduce((t, y) => t + rowLum(y), 0) / rows.length;
  out.grassSide = [mean([12, 13]), mean([2, 3, 4, 5, 6, 7, 8, 9])];
  const tt = VIZ.look.terrainTexture([0x6aa84f], 4, "grass");
  out.terrainCached = tt === VIZ.look.terrainTexture([0x6aa84f], 4, "grass");
  out.terrainDistinct = [tt !== VIZ.look.terrainTexture([0x6aa84f, 0x5d9b45], 4, "grass"), tt !== VIZ.look.terrainTexture([0x6aa84f], 8, "grass")];
  out.terrain = { size: terrain.size, bytes: terrain.data.length };
  // grass_side over soil: the earth texels (below the band) take the soil colour, the band the cell's shade
  const plainSide = VIZ.look.terrainPixels([0x6aa84f], 1, "grass_side").data, soilSide = VIZ.look.terrainPixels([0x6aa84f], 1, "grass_side", 0x8f6b46).data;
  const mask = VIZ.look.pixels("grass_side").soil, rgbAt = (d, i) => [d[i * 4], d[i * 4 + 1], d[i * 4 + 2]];
  out.soil = { earth: 0, band: 0, bandSame: true, earthBrown: true };
  for (let i = 0; i < 256; i++) {
    if (mask[i]) { out.soil.earth++; const [r, g, b] = rgbAt(soilSide, i); out.soil.earthBrown = out.soil.earthBrown && r > g && g > b; }
    else { out.soil.band++; out.soil.bandSame = out.soil.bandSame && rgbAt(soilSide, i).join() === rgbAt(plainSide, i).join(); }
  }
  out.soil.topRowsBand = [15, 14, 13].every((y) => Array.from({ length: 16 }, (_, x) => mask[y * 16 + x]).every((v) => v === 0));
  out.soil.otherMasks = VIZ.look.NAMES.filter((n) => n !== "grass_side").every((n) => VIZ.look.pixels(n).soil.every((v) => v === 0));
  out.soilCached = VIZ.look.terrainTexture([0x6aa84f], 4, "grass_side", 0x8f6b46) !== VIZ.look.terrainTexture([0x6aa84f], 4, "grass_side");
  // the terrain atlases of the real shades are pinned byte for byte (the same bytes as before the one-block-per-shade refactor)
  out.terrainHashes = Object.fromEntries(Object.entries({ grass: [0x6fb04f, 0x67a649, 0x77b957], sand: [0xe6d49c, 0xdcc88d] }).map(([n, shades]) => [n, VIZ.look.fnv(VIZ.look.terrainPixels(shades, 64, n).data)]));
  out.emptyShades = [[], null].map((s) => { try { VIZ.look.terrainPixels(s, 4); return "no error"; } catch (err) { return String(err.message); } });
  const g = VIZ.look.texture("grass");
  out.texture = {
    cached: g === VIZ.look.texture("grass"), other: g !== VIZ.look.texture("sand"), mag: g.magFilter === THREE.NearestFilter,
    min: g.minFilter === THREE.NearestMipmapLinearFilter, mips: g.generateMipmaps, wrap: g.wrapS === THREE.RepeatWrapping && g.wrapT === THREE.RepeatWrapping,
    srgb: g.colorSpace === THREE.SRGBColorSpace,
  };
  console.log(JSON.stringify(out));
});
"""

@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_look_textures(tmp_path):
    """look.js in node: 13 near-white 16x16 patterns that multiply the existing colours, each
    with darker edges (the baked corner shading), deterministic, with a seeded block jitter
    in [0.94, 1.06], a terrain atlas of one pattern per cell, and cached nearest-filtered textures."""
    three = tmp_path / "three.mjs"
    three.write_text(read_three(), encoding="utf-8")
    script = tmp_path / "look_check.js"
    script.write_text(_LOOK_CHECK, encoding="utf-8")
    files = [str(APP_DIR / name) for name in ("util.js", "look.js")]
    proc = subprocess.run(["node", str(script), *files, str(three)], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    names = ["grass", "grass_side", "sand", "path", "stone", "plank", "plaster", "brick", "roof", "leaves", "bark", "window", "door"]
    assert out["names"] == names
    for name, f in out["faces"].items():
        assert f["size"] == 16 and f["bytes"] == 1024 and f["isU8"] and f["alpha"], (name, f)
        assert f["min"] >= 120 and f["mean"] >= 190, (name, f)  # near white: it multiplies the colour
        assert f["ratio"] <= 0.9, (name, f)  # darker edge ring than centre
    assert out["stable"] and out["hashStable"]
    assert all(len(h) == 8 and re.fullmatch(r"[0-9a-f]{8}", h) for h in out["hashes"].values())
    assert len(set(out["hashes"].values())) >= 11, out["hashes"]
    assert out["roof"] == ROOF_TEXTURE_HASH
    sun, moon = out["sprites"]["sun"], out["sprites"]["moon"]
    assert out["sprites"]["differ"] and sun["hash"] == SUN_SPRITE_HASH and moon["hash"] == MOON_SPRITE_HASH
    for sprite in (sun, moon):
        assert sprite["stable"] and sprite["corners"] == [0, 0, 0, 0] and sprite["centre"][3] == 255, sprite
        assert sprite["transparent"] >= 40 and sprite["opaque"] >= 80, sprite  # a round disc, not a square
        assert all(sprite["texture"]), sprite["texture"]
    assert sun["centre"][0] > sun["centre"][2] + 80 and sun["rimBrighter"] is True, sun  # warm, with a lighter rim
    assert moon["minChannel"] >= 120 and 2 <= moon["darker"] <= 6, moon  # pale, with a few crater texels
    j = out["jitter"]
    assert 0.94 <= j["min"] and j["max"] <= 1.06 and j["distinct"] >= 3 and j["again"], j
    assert j["min"] <= 0.96 and j["max"] >= 1.04, j  # the grid spans the range, not one value
    assert all(0.94 <= v <= 1.06 for v in out["wild"]), out["wild"]
    assert out["terrain"] == {"size": 64, "bytes": 64 * 64 * 4}
    assert out["terrainHashes"] == {"grass": "8bc193e1", "sand": "3f0a304d"}
    assert out["hashes"]["grass_side"] == GRASS_SIDE_TEXTURE_HASH  # the soil marker does not change its pixels
    soil = out["soil"]
    assert soil["earth"] >= 150 and soil["band"] >= 48 and soil["bandSame"] and soil["earthBrown"], soil  # grass band over brown earth
    assert soil["topRowsBand"] and soil["otherMasks"] and out["soilCached"] is True, soil
    assert all("non-empty array" in m for m in out["emptyShades"]), out["emptyShades"]
    assert all(out["texture"].values()), out["texture"]
    top, bottom = out["grassSide"]
    assert top > bottom + 20, out["grassSide"]  # the pale grass band is at the top of the face
    assert out["terrainCached"] is True
    assert out["terrainDistinct"] == [True, True]  # other shades, or another tile, are another texture


# quality.js in node with the real three.js: the pure level logic (no renderer).
_QUALITY_CHECK = r"""
const fs = require("fs");
const { pathToFileURL } = require("url");
const [util, look, scene, sky, water, quality, three] = process.argv.slice(2);
global.window = {};
global.document = { createElement: () => ({}), getElementById: () => null };
eval([util, look, scene, sky, water, quality].map((f) => fs.readFileSync(f, "utf8")).join("\n") + "; global.VIZ = VIZ;");

import(pathToFileURL(three).href).then((THREE) => {
  const hashes = ["#quality=high", "#Quality=LOW", "#x=1&quality=medium", "#quality=ultra", "#quality=", "", "#qualityx=high"];
  const names = [null, "", "Google SwiftShader", "llvmpipe (LLVM 15)", "NVIDIA GeForce RTX 3060",
    "WebKit WebGL", "webkit", "Mozilla", "GOOGLE INC.", "Apple GPU", "ANGLE (NVIDIA, NVIDIA GeForce RTX 3060 Direct3D11 vs_5_0 ps_5_0, D3D11)"];
  console.log(JSON.stringify({
    levels: VIZ.QUALITY_LEVELS,
    parsed: hashes.map((h) => VIZ.parseQualityHash(h)),
    defaults: names.map((n) => VIZ.defaultQuality(n)),
    aces: THREE.ACESFilmicToneMapping,
    // with no world (no WebGL: scene init reported it) the quality module's init does nothing
    noWorld: (() => { try { VIZ.modules[VIZ.modules.length - 1](THREE, {}); return VIZ.quality(); } catch (err) { return String(err); } })(),
  }));
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_quality_logic(tmp_path):
    """quality.js in node: `#quality=` is read case-insensitively among other hash params, junk
    is ignored; the default is High only for a named hardware renderer, Medium for a software,
    empty or missing one, or for a generic string a browser reports when it masks the real one."""
    three = tmp_path / "three.mjs"
    three.write_text(read_three(), encoding="utf-8")
    script = tmp_path / "quality_check.js"
    script.write_text(_QUALITY_CHECK, encoding="utf-8")
    files = [str(APP_DIR / name) for name in ("util.js", "look.js", "scene.js", "sky.js", "water.js", "quality.js")]
    proc = subprocess.run(["node", str(script), *files, str(three)], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["levels"] == ["low", "medium", "high"]
    assert out["parsed"] == ["high", "low", "medium", None, None, None, None]
    assert out["defaults"] == ["medium"] * 4 + ["high"] + ["medium"] * 5 + ["high"]
    assert out["aces"] == ACES_FILMIC  # the value the browser test reads off the renderer
    assert out["noWorld"] is None  # no throw, no level applied


# agents.js in node with the real three.js (no browser, no WebGL): a fake 2D canvas, a scene
# and a camera are all initAgents needs. Prints one JSON object.
_AGENTS_CHECK = r"""
const fs = require("fs");
const { pathToFileURL } = require("url");
const [util, agentsJs, three] = process.argv.slice(2);
global.window = { vizTest: {} };
const ctx = { font: "10px x", scale() {}, fillRect() {}, fillText() {},
  measureText(t) { return { width: [...t].length * parseFloat(this.font.split(" ")[1]) * 0.6 }; } };
global.document = { createElement: () => ({ width: 300, height: 150, getContext: () => ctx }) };
eval(fs.readFileSync(util, "utf8") + "\n" + fs.readFileSync(agentsJs, "utf8") + "; global.VIZ = VIZ;");

const layout = {
  square: { x: 0, z: 0 },
  locations: {
    p: { name: "Plaza", door: [10, 0], angle: 0 },
    q: { name: "Quay of the very long harbour name indeed", door: [0, 10], angle: 90 },
  },
  paths: [],
};
const agentsOf = (n) => Array.from({ length: n }, (_, a) => ({ id: "a" + a, name: "Agent " + a, household: a % 3 }));

import(pathToFileURL(three).href).then((THREE) => {
  const init = VIZ.modules[0];
  const start = (digest) => {
    VIZ.world = { scene: new THREE.Scene(), camera: new THREE.PerspectiveCamera(45, 1, 0.5, 1200),
                  renderer: { domElement: { getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }) } } };
    VIZ.state = { tick: 0, phase: 1 };
    VIZ.frameHooks = [];
    VIZ.requestRender = () => {};
    init(THREE, digest);
  };
  const out = {};

  // The text alternative: names and places, bounded for a big population.
  const big = agentsOf(500);
  big[3].name = "<b>Bold</b> & a name far longer than the twenty-four code point clip";
  const loc = big.map((_, a) => (a % 50 === 7 ? null : a % 50 === 8 ? "nowhere" : a % 2 ? "p" : "q"));
  start({ agents: big, ticks: [{ t: 0, loc }], layout });
  out.big = VIZ.describeAgents(0);
  out.bigTexture = window.vizTest.labelTextureSize();
  const small = agentsOf(5);
  start({ agents: small, ticks: [{ t: 0, loc: ["p", "q", null, "nowhere", "p"] }], layout });
  out.small = VIZ.describeAgents(0);
  out.smallTexture = window.vizTest.labelTextureSize();
  const longId = "nowhere_" + "x".repeat(60);
  start({ agents: agentsOf(3), ticks: [{ t: 0, loc: ["q", "q", longId] }], layout });
  out.clipped = VIZ.describeAgents(0);
  out.scales = [VIZ.labelScale(100), VIZ.labelScale(101)];

  // The slot cache stays bounded over a scrub across many ticks, and gives the same positions.
  const n = 30, T = 300;
  const ticks = Array.from({ length: T }, (_, t) => ({ t, loc: Array.from({ length: n }, (_, a) => ((a * 7 + t * (a % 5)) % 3 === 0 ? "p" : (a + t) % 4 ? "q" : null)) }));
  start({ agents: agentsOf(n), ticks, layout });
  const forward = [];
  let most = 0;
  for (let t = 0; t < T; t++) {
    for (let a = 0; a < n; a++) forward.push(VIZ.agentPositionAt(a, t, 0.2));
    most = Math.max(most, window.vizTest.slotCacheSize());
  }
  const backward = [];
  for (let t = T - 1; t >= 0; t--) for (let a = n - 1; a >= 0; a--) backward.push(VIZ.agentPositionAt(a, t, 0.2));
  backward.reverse();
  out.cache = { most, after: window.vizTest.slotCacheSize(), same: JSON.stringify(forward) === JSON.stringify(backward) };
  console.log(JSON.stringify(out));
});
"""


def _run_agents_check(tmp_path, script_text=_AGENTS_CHECK) -> dict:
    from llm_island.viz.vendored import read_three

    three = tmp_path / "three.mjs"
    three.write_text(read_three(), encoding="utf-8")
    script = tmp_path / "agents_check.js"
    script.write_text(script_text, encoding="utf-8")
    proc = subprocess.run(["node", str(script), str(APP_DIR / "util.js"), str(APP_DIR / "agents.js"), str(three)],
                          capture_output=True, text=True, timeout=60, check=False)  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_agents_summary_names_textures_and_slot_cache(tmp_path):
    """agents.js in node: the scene's text alternative names each agent and its place (clipped,
    at most 40 names, the rest counted); label textures are half resolution beyond 100 agents;
    the per-tick slot cache stays bounded over a long scrub and changes no position."""
    out = _run_agents_check(tmp_path)
    small = out["small"]
    assert small.startswith("3 agents at 2 locations, most at Plaza (2).")
    assert "At Plaza: Agent 0, Agent 4." in small
    assert "At Quay of the very long h…: Agent 1." in small  # the place clipped as a name is
    assert "At a location the layout does not have: Agent 3 (nowhere)." in small  # with its logged id
    clipped = out["clipped"]  # the busiest place and a long logged id are clipped as names are
    assert clipped.startswith("2 agents at 1 location, most at Quay of the very long h… (2).")
    assert "At a location the layout does not have: Agent 2 (nowhere_" + "x" * 15 + "…)." in clipped
    assert "x" * 30 not in clipped
    assert "No logged location: Agent 2." in small and "more" not in small
    big = out["big"]
    named = [f"Agent {a}" for a in range(500) if f"Agent {a}," in big or f"Agent {a}." in big]
    assert len(named) == 39 and big.endswith("And 460 more.")  # 40 names in all: 39 plain, one clipped
    assert "At Plaza: Agent 1, <b>Bold</b> & a name fa…, Agent 5," in big  # text as logged, clipped to 24 code points
    assert len(big) < 1200
    assert out["smallTexture"] == [128, 256] and out["bigTexture"] == [64, 128]
    assert out["scales"] == [1, 0.5]
    assert out["cache"]["most"] <= 8 and out["cache"]["after"] <= 8
    assert out["cache"]["same"] is True


def _contrast(fg: str, bg: str) -> float:
    """WCAG 2 contrast ratio of two #rrggbb colours."""

    def luminance(hex_colour: str) -> float:
        rgb = [int(hex_colour[k : k + 2], 16) / 255 for k in (1, 3, 5)]
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    hi, lo = sorted((luminance(fg), luminance(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_pressed_buttons_text_contrast():
    """The pressed state of the overlay toggle and Follow (aria-pressed=true): its text colour
    on its background reaches 4.5:1 (WCAG AA for normal text)."""
    css = (APP_DIR / "viz.css").read_text(encoding="utf-8")
    rule = re.search(r'#overlay-toggle\[aria-pressed="true"\], #follow\[aria-pressed="true"\] \{([^}]*)\}', css)
    assert rule, "the pressed-state rule"
    decl = {k: v if len(v) == 7 else "#" + "".join(c * 2 for c in v[1:])
            for k, v in re.findall(r"(?<![-\w])([\w-]+):\s*(#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3})\b", rule.group(1))}  # fmt: skip
    assert _contrast(decl["color"], decl["background"]) >= 4.5, decl
    assert _contrast("#ffffff", "#2e9e4a") < 4.5  # the colour it replaced did not


# 2,000 agents nowhere at tick 0, all arriving at one place at tick 1, then staying at tick 2.
_ARRIVAL_CHECK = _AGENTS_CHECK.split("import(pathToFileURL")[0] + r"""
import(pathToFileURL(three).href).then((THREE) => {
  const n = 2000;
  const ticks = [{ t: 0, loc: new Array(n).fill(null) }, { t: 1, loc: new Array(n).fill("p") }, { t: 2, loc: new Array(n).fill("p") }];
  VIZ.world = { scene: new THREE.Scene(), camera: new THREE.PerspectiveCamera(45, 1, 0.5, 1200),
                renderer: { domElement: { getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }) } } };
  VIZ.state = { tick: 0, phase: 1 };
  VIZ.frameHooks = [];
  VIZ.requestRender = () => {};
  VIZ.modules[0](THREE, { agents: agentsOf(n), ticks, layout });
  const key = (p) => p[0].toFixed(6) + "," + p[2].toFixed(6);
  const slots = new Set(Array.from({ length: n }, (_, k) => key(VIZ.slotWorld("p", k, n))));
  const at = (i) => Array.from({ length: n }, (_, a) => VIZ.agentPositionAt(a, i, 1));
  const one = at(1), two = at(2);
  console.log(JSON.stringify({
    probes: window.vizTest.slotProbes(),
    dense: one.every((p) => p && slots.has(key(p))) && new Set(one.map(key)).size === n,
    kept: one.every((p, a) => key(p) === key(two[a])),
    order: [0, 1, n - 1].map((a) => key(one[a]) === key(VIZ.slotWorld("p", a, n))),
  }));
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_big_simultaneous_arrival_takes_dense_slots_in_linear_time(tmp_path):
    """2,000 agents arriving at one place in one tick take slots 0..1999 (agent a slot a, no gap)
    in one pass: the free-slot search resumes where the last arrival stopped, so the probes are
    linear in the crowd (from slot 0 each time they would be about n^2 / 2 = 2,000,000)."""
    out = _run_agents_check(tmp_path, _ARRIVAL_CHECK)
    assert out["dense"] is True and out["order"] == [True, True, True]
    assert out["kept"] is True  # staying at tick 2: the same slots
    assert out["probes"] <= 2 * 2000, out["probes"]


# VIZ.appearance is pure: it needs util.js and agents.js loaded, and nothing else.
_APPEARANCE_CHECK = r"""
const fs = require("fs");
const [util, agentsJs] = process.argv.slice(2);
global.window = { vizTest: {} };
global.document = { createElement: () => ({}) };
eval(fs.readFileSync(util, "utf8") + "\n" + fs.readFileSync(agentsJs, "utf8") + "; global.VIZ = VIZ;");
const agents = Array.from({ length: 200 }, (_, a) => ({ id: "agent_" + a, name: "Agent " + a, household: a % 5, mood: 0 }));
const looks = agents.map((g, a) => VIZ.appearance(g, a));
const out = { keys: Object.keys(looks[0]).sort() };
out.distinct = Object.fromEntries(out.keys.map((k) => [k, new Set(looks.map((l) => l[k])).size]));
out.values = Object.fromEntries(["skin", "hair", "hairStyle", "extra", "trousers", "pattern"].map((k) => [k, [...new Set(looks.map((l) => l[k]))].sort()]));
out.again = JSON.stringify(looks) === JSON.stringify(agents.map((g, a) => VIZ.appearance(g, a)));
// only id and index count: household, mood and name change nothing
out.independent = agents.every((g, a) => JSON.stringify(VIZ.appearance(Object.assign({}, g, { household: 9, mood: 0.7, name: "Someone else" }), a)) === JSON.stringify(looks[a]));
// the index only stands in for a missing id
out.byIndex = [VIZ.appearance({}, 3), VIZ.appearance({ id: "" }, 3), VIZ.appearance(null, 3), VIZ.appearance({}, 4)].map((l) => JSON.stringify(l));
out.idWins = JSON.stringify(VIZ.appearance({ id: "same" }, 1)) === JSON.stringify(VIZ.appearance({ id: "same" }, 99));
out.hostile = [undefined, 5, "x", [], { id: 7 }].map((g) => { try { return Object.keys(VIZ.appearance(g, 0)).length; } catch (e) { return "error " + e.message; } });
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_people_appearance(tmp_path):
    """VIZ.appearance in node: pure and seeded by the agent's id (the index stands in for a missing
    id), so household, mood and name never change a look; 200 agents vary in every field."""
    script = tmp_path / "appearance_check.js"
    script.write_text(_APPEARANCE_CHECK, encoding="utf-8")
    proc = subprocess.run(["node", str(script), str(APP_DIR / "util.js"), str(APP_DIR / "agents.js")], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["keys"] == sorted(["skin", "hair", "hairStyle", "eyes", "mouth", "extra", "trousers", "pattern", "shoes"]), out["keys"]
    d = out["distinct"]
    assert all(n >= 4 for k, n in d.items() if k != "extra") and d["extra"] >= 2, d
    v = out["values"]
    assert len(v["skin"]) == 6 and len(v["hair"]) == 8 and len(v["trousers"]) == 6, v  # every tone and colour is used
    assert v["hairStyle"] == sorted(["short", "long", "bun", "spiky", "bald", "cap"]), v["hairStyle"]
    assert v["extra"] == sorted(["none", "glasses", "beard", "freckles"]), v["extra"]
    assert v["pattern"] == sorted(["plain", "stripes", "collar", "buttons"]), v["pattern"]
    assert out["again"] is True and out["independent"] is True and out["idWins"] is True
    assert len(set(out["byIndex"])) >= 2 and out["byIndex"][0] == out["byIndex"][1] == out["byIndex"][2], out["byIndex"]  # no id: seeded by the index
    assert out["hostile"] == [9] * 5, out["hostile"]
