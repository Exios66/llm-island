# Viewer Look Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the replay viewer's flat-coloured island into a rich, lit, pixel-textured voxel diorama:
- blocks with varied colours and darker corners;
- soft shadows, and an animated sky with sun, clouds and stars;
- waves with shore foam;
- buildings with windows, doors, fences, flower beds and lamp posts, where windows and lamps light up and chimneys smoke at night;
- people with varied hair, faces and clothes.

All of it sits behind a High/Medium/Low quality control.

**Architecture:** Two new app files carry the new machinery.
- `look.js` holds the pure, seeded pixel-texture generator.
- `quality.js` holds the quality levels and the shadow, scatter and tone-mapping switches.

`scene.js` applies textures and builds the sky, clouds, water and foam, building details and props, trees and scatter, with one playback-time animation hook. `agents.js` adds blob shadows and people's looks, and passes agent slot positions so props and scatter keep clear of them. All randomness comes from layout data through hashing, so one HTML file always looks the same. Render-on-demand is kept.

**Tech Stack:** Vendored three.js r170 (core only), vanilla JS app files concatenated by `src/llm_island/viz/build.py`, pytest, node (with real three) for logic checks, and Playwright/Chromium (SwiftShader) browser tests via `tests/viz_drive.js`.

**Spec:** `docs/superpowers/specs/2026-12-13-viewer-look-design.md`

## Global Constraints

Copied from the spec. They bind every task.

**Offline file and dependencies**
- One offline HTML file. CSP unchanged: the app script's sha256 plus `blob:`. No network.
- No new vendored files, images, fonts or models. Every texture is generated at load time.
- Core `three` only; no add-ons. No post-processing passes.

**Determinism and data**
- No new run data on screen. Scenery never stands for state.
- The same HTML gives an identical look on every opening. All randomness is seeded from layout data, like `cellHash`.

**Agents, signs and picking**
- Agents, speech bubbles, rule signs, banners and ribbons keep their exact colours and stay readable.
- Agent sprites, sign boards, glyphs, target/about rings and resource piles get `toneMapped = false`.
- Scenery (sky dome, stars, scatter, blob shadows) is excluded from raycasting.
- Blob shadows use `depthWrite = false` and a `renderOrder` below the sprites.

**Rendering**
- Render-on-demand stays: a paused page draws nothing new.
- Waves are a function of tick plus playback phase, never the wall clock.

**Budgets**
- `HTML_BUDGET_BYTES` = 3,500,000. The reference run stays under `REFERENCE_HTML_BYTES` = 1,200,000.
- `scripts/ci fast --browser` stays under its 60 s budget.

**Quality levels**
- Levels are `"low" | "medium" | "high"`.
- Low has no shadows, scatter, clouds or smoke. Medium has a 1024 shadow map plus clouds and smoke, but no scatter. High has a 2048 shadow map plus everything.
- The default is decided when the renderer exists:
  - **High** when `WEBGL_debug_renderer_info` reports a hardware renderer.
  - **Medium** for a software renderer (SwiftShader, llvmpipe), or for an unknown or masked renderer string.
- `#quality=` in the URL is read once at load and overrides the default.
- The control is `<select id="quality-select">`, labelled "Quality", in `<footer id="controls">`. There is no persistence.

**Pixel-art style**
- The style is chunky 16×16 pixel art with a warm, cozy palette, in the spirit of the voxel-sandbox and pixel-art life-sim genres.
- Never copy or trace any particular game's textures, palettes, characters or signature look.

**People**
- Appearance is seeded per agent index and id, never from run data.
- The shirt's main colour stays the household colour.
- Mood tint (`material.color`), sprite size, name plate and the texture size rules from #38 are unchanged.

**Animated scenery**
- Clouds, waves, foam and smoke move only with playback time (tick plus phase). They are raycast-disabled.

**Tests**
- Browser tests open at Low (`#quality=low`) unless a scenario asks for another level. Low applies to the whole browser test file.
- `vizTest.skyLuminance()` keeps its meaning: it is computed from the horizon colour `world.sky.colour`.

**Commits**
- Every commit's author AND committer is `Exios66 <exios4@protonmail.com>`.
- No trailers, no noreply address, no AI-session links.
- Never add GitHub Actions workflows.

## Review Focus

1. **A huge or tiny island.** Radius 2000, or radius 3, must still build quickly. The terrain texture size is fixed, scatter has a hard cap and the shadow camera fits the radius. Tests: Task 2 (radius 2000 terrain) and Task 6 (scatter cap at radius 2000).
2. **A run with no agents, no ticks or no locations.** The sky, water and quality control still work, and `vizTest.look()` answers. Test: the zero-tick page test gains a `look()` assertion (Task 1).
3. **A masked or missing renderer string**, as in headless Chromium, gives Medium and does not throw. Test: Task 1 (`defaultQuality(null)` and masked strings).
4. **Junk in `#quality=`**, such as `ultra`, an empty value, mixed case or a value among other hash params. Invalid values are ignored and valid ones are matched without regard to case. Test: Task 1 (`parseQualityHash` table).
5. **Switching quality repeatedly at night while playing** raises no console errors, and the shadow toggle recompiles materials. Test: Task 1 browser scenario low→high→medium→low, with a night tick in Task 3's scenario.

---

### Task 1: Quality levels, shadows and tone mapping (look A)

**Files:**
- Create: `src/llm_island/viz/app/quality.js`
- Modify: `src/llm_island/viz/build.py`
  - `APP_FILES` becomes `("util.js", "look.js", "scene.js", "quality.js", "agents.js", "social.js", "panel.js", "main.js")`.
  - Task 2 creates `look.js`. In this task, add `quality.js` only; Task 2 inserts `look.js`.
- Modify: `src/llm_island/viz/app/scene.js` (renderer, sun shadow camera, castShadow/receiveShadow on island meshes, tone-mapping exposure in `VIZ.setSky`)
- Modify: `src/llm_island/viz/app/agents.js`, `src/llm_island/viz/app/social.js` (`toneMapped = false` on sprites, rings and piles)
- Modify: `src/llm_island/viz/template.html` (add `<label>Quality <select id="quality-select">` with options low, medium, high, after the Speed label)
- Modify: `tests/viz_drive.js` (an optional third argument `quality`, default `"low"`, which appends `#quality=<level>` to the file URL)
- Modify: `tests/viz_support.py` (`drive(html, steps, quality="low")`)
- Modify: `README.md` (one Viewer paragraph on the Quality control and `#quality=`)
- Test: `tests/test_viz_build.py` (node), `tests/test_viz_browser.py`

**Interfaces:**
- Produces:
  - `VIZ.QUALITY_LEVELS = ["low", "medium", "high"]`.
  - `VIZ.parseQualityHash(hash: string) -> "low"|"medium"|"high"|null` reads `quality=` from a `#a=b&c=d` hash, ignoring case.
  - `VIZ.defaultQuality(rendererName: string|null) -> "medium"|"high"`. It returns `"high"` only for a non-empty name that does not match `/swiftshader|llvmpipe|softpipe|software|microsoft basic render/i`.
  - `VIZ.setQuality(level) -> boolean`:
    - `false` and no change for an invalid level.
    - Otherwise it sets `renderer.shadowMap.enabled` (off for low), sets the sun's `shadow.mapSize` (1024 for medium, 2048 for high), disposes the old shadow map, sets `needsUpdate` on every material in the scene when shadows toggle, syncs `#quality-select`, and marks the world dirty.
    - It shows or hides the optional groups in `VIZ.world.optional`, a map of name → `{object: Object3D, minLevel: "medium"|"high"}`. Later tasks register `scatter` (high), `clouds` (medium) and `smoke` (medium).
  - `VIZ.quality() -> string`.
  - `VIZ.world.optional`: a `Map`, empty in this task.
  - `vizTest.look() -> {quality, shadows: boolean, textured: boolean, scatterCount: number}`:
    - `textured` stays `false` until Task 2.
    - `scatterCount` is the number of drawn scatter instances, so 0 when hidden or absent.
  - The initial level is `parseQualityHash(location.hash) ?? defaultQuality(<unmasked renderer string or null>)`. It is applied before `vizTest.ready` becomes true.
- Sun shadow:
  - An orthographic shadow camera with bounds ±(radius × 1.3), and a far plane that covers the sun distance plus the island.
  - `sun.target` is at the origin and is added to the scene.
  - Start from bias −0.0005 and normalBias 0.05, tuned against screenshots.
- Tone mapping: `renderer.toneMapping = THREE.ACESFilmicToneMapping`. `VIZ.setSky` sets `renderer.toneMappingExposure` between 0.85 (night) and 1.1 (noon).

- [ ] **Step 1: Write the failing node test** `test_quality_logic` in `tests/test_viz_build.py`, following the existing node-check pattern.
  - Load `util.js`, `scene.js` and `quality.js` with real three. Assert:
    - `parseQualityHash` over `["#quality=high", "#Quality=LOW", "#x=1&quality=medium", "#quality=ultra", "#quality=", "", "#qualityx=high"]` gives `["high", "low", "medium", null, null, null, null]`.
    - `defaultQuality(null)`, `("")`, `("Google SwiftShader")` and `("llvmpipe (LLVM 15)")` are all `"medium"`.
    - `defaultQuality("NVIDIA GeForce RTX 3060")` is `"high"`.
- [ ] **Step 2: Write the failing browser tests.**
  - In `test_page_loads_clean` (smoke, no new launch):
    - assert `vizTest.look()` equals `{quality: "low", shadows: false, textured: false, scatterCount: 0}`;
    - assert `#quality-select` exists, is labelled "Quality" and has the value `low`.
  - New deep test `test_quality_switch` (one launch, default low):
    - step through `VIZ.setQuality` with `"high"`, `"medium"`, `"low"` and `"ultra"`. Expect `true`, `true`, `true` and `false`;
    - assert that `look().shadows` is `true`, `true`, `false`, `false` and that `renderer.shadowMap.enabled` follows;
    - assert that `sun.shadow.mapSize.x` is 2048 at high and 1024 at medium;
    - choose `high` with the `#quality-select` control (a select step) and assert that `VIZ.quality()` is `"high"`;
    - assert no console or page errors.
  - New deep test `test_quality_hash_and_sprites_not_tone_mapped`, opened with `quality="high"`:
    - assert that `look().quality` is `"high"`;
    - assert that every agent sprite material has `toneMapped === false`;
    - assert that `renderer.toneMapping === THREE.ACESFilmicToneMapping`.
  - `test_zero_tick_run_page`: assert that `vizTest.look().quality` is `"low"` and that there are no errors.
- [ ] **Step 3: Run them and see them fail**: `PYTHONPATH=src VIZ_REQUIRE_BROWSER=1 python -m pytest -q tests/test_viz_build.py::test_quality_logic tests/test_viz_browser.py -k "quality or loads_clean or zero_tick"`. Expected: they FAIL because `parseQualityHash` and `vizTest.look` are not defined.
- [ ] **Step 4: Implement** `quality.js`, the driver argument, the template control, the shadows and tone mapping in `scene.js`, the `toneMapped = false` sprites, rings and piles, and the README paragraph.
- [ ] **Step 5: Run the tests, the full viz files, and fast:**
  - `PYTHONPATH=src VIZ_REQUIRE_BROWSER=1 python -m pytest -q tests/test_viz_build.py tests/test_viz_browser.py`: all pass.
  - `scripts/ci fast --browser`: under 60 s.
  - `ruff check src tests scripts`: clean.
- [ ] **Step 6: Commit**: `git commit -m "Viewer: quality levels, sun shadows and filmic tone mapping"` (identity per Global Constraints).


### Task 2: Pixel textures, block colour variation and corner shading

**Files:**
- Create: `src/llm_island/viz/app/look.js`
- Modify: `src/llm_island/viz/build.py` (insert `look.js` after `util.js`)
- Modify: `src/llm_island/viz/app/scene.js`:
  - terrain, square, paths, trunks, leaves and building parts use textures;
  - each instanced block gets a seeded colour jitter;
  - `vizTest.look().textured` reports the result.
- Test: `tests/test_viz_build.py` (node), `tests/test_viz_browser.py`

**Interfaces:**
- Produces:
  - `VIZ.look.NAMES`: `["grass", "grass_side", "sand", "path", "stone", "plank", "plaster", "brick", "roof", "leaves", "bark", "window", "door"]`.
  - `VIZ.look.pixels(name) -> {size: 16, data: Uint8Array}`:
    - pure and deterministic, RGBA, alpha 255;
    - min(R, G, B) ≥ 120 and mean luminance ≥ 190. These are near-white patterns that multiply the existing colours;
    - the outer 1–2 texel ring and the four corners are darker than the face's centre (mean edge luminance ≤ 0.9 × mean centre luminance). This is the baked corner shading.
  - `VIZ.look.jitter(x: number, y: number, z: number) -> number`: a seeded lightness factor in [0.94, 1.06]. Each block's instance colour or material colour is multiplied by it.
  - `VIZ.look.terrainPixels(shades: number[], tile: number) -> {size: tile*16, data}`:
    - each cell is one existing shade (chosen by `cellHash`, as `shadeTexture` does today) multiplied by the 16×16 `"grass"` or `"sand"` pattern;
    - it replaces `shadeTexture`, with world-unit UVs unchanged so one cell is one 16×16 block.
  - `VIZ.look.texture(name) -> THREE.DataTexture`:
    - cached per name;
    - `SRGBColorSpace`, `RepeatWrapping`;
    - magFilter `NearestFilter`, minFilter `NearestMipmapLinearFilter`, `generateMipmaps` true.
  - `VIZ.look.hash(name) -> string`: an 8-hex-digit FNV-1a hash of `pixels(name).data`. `vizTest.textureHash(name)` returns it.
- Ruling: textures are `DataTexture`s from typed arrays, which gives exact pixels, works in node and needs no canvas.
- Material mapping. The building palette roles map to textures:
  - `main` maps by kind: home → plaster, workplace → brick, civic → stone, commercial → plaster, group_venue → plank;
  - `roof` → roof, `trim` → plank, `door` → door.
  - Square tiles → stone; paths → path; trunks → bark; leaves → leaves.
  - Water, piles and agent materials stay untextured.
  - The material cache key becomes colour + texture name. Per-block jitter on non-instanced parts uses per-part material clones, cached by (colour × jitter bucket, texture), with at most 5 jitter buckets.
- The kind-silhouette test still sees the palette colour, because the test reads the unjittered palette.

- [ ] **Step 1: Write the failing node test** `test_look_textures`. Assert:
  - every name gives size 16, 1024 bytes, min channel ≥ 120, mean luminance ≥ 190, alpha 255, and edge-ring mean luminance ≤ 0.9 × centre mean;
  - `hash` is stable over calls and differs between at least 11 of the 13 names;
  - `jitter` stays in [0.94, 1.06], is deterministic, and takes at least 3 distinct values over a 10×10 grid;
  - `terrainPixels([0x6aa84f, 0x5d9b45], 4).size === 64`;
  - `texture("grass")` is cached and uses `NearestFilter` mag.
- [ ] **Step 2: Node scene check.**
  - After `VIZ.buildIsland`, every `MeshLambertMaterial` under the island except water and piles has a `map`.
  - Instance colours of the square tiles vary.
  - The radius-2000 big case still has fewer than 1000 instances and fewer than 300,000 vertices, and its terrain texture is ≤ 1024×1024.
- [ ] **Step 3: Browser.**
  - `test_page_loads_clean` asserts that `look().textured === true` and that `vizTest.textureHash("roof")` equals a constant committed in the test, which the node test also asserts.
  - `test_five_building_kinds_distinct` still passes. If it reads rendered material colours, compare against the palette after stripping the jitter, and keep distinctness.
- [ ] **Step 4: Run and see them fail.** Then implement.
- [ ] **Step 5: Run:**
  - the viz test files: all pass;
  - `scripts/ci fast --browser`: under 60 s;
  - ruff: clean.
- [ ] **Step 6: Commit**: `"Viewer: seeded pixel textures with corner shading and per-block colour variation"`.

### Task 3: Animated sky: dome, sun, clouds and stars

**Files:**
- Modify: `src/llm_island/viz/app/scene.js` (sky dome, sun disc, clouds, stars, `VIZ.setSky`, the playback-time hook in `render()`)
- Test: `tests/test_viz_build.py` (node), `tests/test_viz_browser.py`

**Interfaces:**
- Produces:
  - `VIZ.skyColours(hour: number|null) -> {zenith: number, horizon: number, stars: number, exposure: number}`. It is pure:
    - `stars` is 1 at 00:00 and 0 from 08:00 to 17:00;
    - `exposure` is in [0.85, 1.1];
    - a null or non-finite hour is treated as 12.
  - `VIZ.playbackTime() -> number`: tick index plus phase, from `VIZ.state`. It is the single time source for clouds, waves, foam and smoke.
  - `VIZ.animate(time: number)` advances every registered animated group only when `time` changed since the last call. It is called from `render()`. Groups register with `VIZ.onAnimate(fn: (time) => void)`.
  - Sky dome:
    - a radius-900 inside-out sphere with vertex colours lerping horizon to zenith;
    - `fog: false`, `depthWrite: false`, raycast disabled;
    - it replaces `scene.background`. `world.sky.colour` stays the horizon colour, and the fog colour = horizon.
  - Sun disc:
    - a camera-facing sprite or billboard on the dome, in the direction of the sun light, with `toneMapped: false`;
    - hidden at night. A paler moon disc appears instead.
  - Clouds:
    - 10–16 seeded flat voxel clusters at heights 45–60, made of white cubes with opacity 0.9;
    - they drift along +x by `0.6 × time`, wrapping around the island;
    - they are tinted by `skyColours` (warm at dusk, dark grey at night);
    - `castShadow` false, raycast disabled;
    - registered in `VIZ.world.optional` as `clouds` (medium).
  - Stars: 600 seeded `Points` on the upper dome, `fog: false`, opacity = `stars`, raycast disabled.

- [ ] **Step 1: Write the failing node test** `test_sky`. Assert:
  - `skyColours(0).stars === 1` and `skyColours(12).stars === 0`;
  - noon zenith luminance < noon horizon luminance, and night horizon luminance < noon horizon luminance;
  - `exposure` is in range for every hour and for null;
  - cloud positions at a given time are deterministic, and `time` → `time + 10` moves every cloud by +6 in x, modulo the wrap.
- [ ] **Step 2: Browser, in the `agents_page` scenario (no new launch).**
  - Night tick: `world.sky.stars.material.opacity > 0.5`, the sun disc is hidden and the moon is visible.
  - Noon: stars opacity 0 and the sun visible.
  - Cloud positions are unchanged across two reads while paused.
  - At low, clouds are hidden; after `setQuality("medium")` they are visible.
  - `test_sky_follows_tick_clock` passes unchanged.
- [ ] **Step 3: Run and see them fail.** Then implement.
- [ ] **Step 4: Run** the viz files, fast --browser (under 60 s) and ruff.
- [ ] **Step 5: Commit**: `"Viewer: animated sky with sun, moon, drifting clouds and stars"`.

### Task 4: Water: waves and shore foam

**Files:**
- Modify: `src/llm_island/viz/app/scene.js` (water mesh and material, foam ring, both registered with `VIZ.onAnimate`)
- Test: `tests/test_viz_build.py` (node), `tests/test_viz_browser.py`

**Interfaces:**
- Consumes: `VIZ.onAnimate` and `VIZ.playbackTime` (Task 3).
- Produces:
  - `VIZ.waveHeight(x: number, z: number, time: number) -> number` is pure, with |h| ≤ 0.08.
  - Water:
    - `MeshPhongMaterial`, colour 0x2b7bb9, specular 0x9fd4ff, shininess 90, opacity 0.9;
    - a segmented plane with vertex colours, lighter in a shallow band from radius−1 to radius+4;
    - vertex heights from `waveHeight`, with no wave motion at low;
    - `receiveShadow` true and `castShadow` false.
  - Foam:
    - an `InstancedMesh` of small flat white boxes along the waterline: one per shore cell where land meets water, seeded gaps leaving about 25% empty;
    - each piece's y follows `waveHeight` and its opacity pulses with `time`;
    - raycast disabled; shown at every level, static at low.

- [ ] **Step 1: Write the failing node test** `test_water_and_foam`. Assert:
  - `waveHeight` is deterministic and |h| ≤ 0.08 over a grid of positions and times;
  - water vertex colours in the shore band are lighter than 20 units out;
  - every foam instance is within 1.5 of the island's shoreline radius;
  - the foam count is between 50% and 90% of the shore cells;
  - the foam layout is identical over two builds.
- [ ] **Step 2: Browser (`agents_page`).** While paused, water vertex positions and foam matrices are unchanged between two reads. After `VIZ.setTick(i + 1)` at medium, they differ.
- [ ] **Step 3: Run and see them fail.** Then implement.
- [ ] **Step 4: Run** the viz files, fast --browser (under 60 s) and ruff.
- [ ] **Step 5: Commit**: `"Viewer: glossy water with waves and foam at the shore"`.

### Task 5: Buildings: windows, doors, fences, flower beds, lamp posts, night glow and chimney smoke

**Files:**
- Modify: `src/llm_island/viz/app/scene.js` (building parts, yard props, night lighting in `VIZ.setSky`, smoke)
- Modify: `src/llm_island/viz/app/agents.js` (pass the slot clear points to `VIZ.placeProps`, the same list Task 6 uses)
- Test: `tests/test_viz_build.py` (node), `tests/test_viz_browser.py`

**Interfaces:**
- Consumes:
  - `VIZ.look.texture("window" | "door" | "plank")` (Task 2);
  - `VIZ.onAnimate` and `VIZ.playbackTime` (Task 3);
  - path cells, square and footprints (`scene.js`);
  - `VIZ.slotWorld(locationId, k, count)` and per-place slot counts (`agents.js`).
- Produces:
  - Building palettes gain `window: 0x9cc8e8`.
  - Every building kind gets:
    - at least 2 window parts on its facades, with none overlapping its door;
    - a detailed door: a frame, a panel and a knob voxel.
  - The window material:
    - one shared `MeshLambertMaterial` with emissive 0xffc870;
    - `emissiveIntensity` = 0.9 × (1 − daylight), so 0 at noon and > 0.6 at 00:00.
  - `VIZ.placeProps(layout, clearPoints) -> THREE.Group` places:
    - **fences:** low plank voxels around each home's yard, on the three sides away from the door face, with a gap at the door;
    - **flower beds:** 1×2 soil beds with seeded flower voxels beside the door on facades of homes and commercial buildings;
    - **lamp posts:** every 8 path cells along paths, and one at each square corner, each a post and a lamp head.
  - Placement rules for props:
    - never on a path or square cell;
    - never within 1.0 of a clear point;
    - never in front of a door: not in the 2-cell-deep strip before the door face.
  - The lamp-head material has emissive 0xffd27a with the same night intensity rule as windows.
  - Every prop mesh has raycast disabled; props are shown at every level.
  - Smoke:
    - every building whose parts include a chimney emits 4 grey puffs (cubes 0.3–0.6) that rise 0–3 units and fade over a cycle of `time`;
    - visible only when daylight < 0.35, i.e. evening and night;
    - raycast disabled; registered in `VIZ.world.optional` as `smoke` (medium).

- [ ] **Step 1: Write the failing node test** `test_buildings_and_props`. Assert:
  - for each of the five kinds: at least 2 windows, no window box intersecting the door box, and triangle counts pairwise distinct;
  - on the reference layout, no prop lies on a path or square cell, within 1.0 of a given clear point, or in a door's front strip;
  - every home has fence instances;
  - there are lamp posts at all 4 square corners;
  - a props raycast hits nothing;
  - smoke is hidden at noon and visible at 00:00;
  - the smoke puff positions differ between `time` 1 and 1.5, and are identical for the same time.
- [ ] **Step 2: Browser (`agents_page`).**
  - The window and lamp material `emissiveIntensity` is 0 at noon and > 0.6 at a night tick.
  - `test_five_building_kinds_distinct` passes. Update only its expected numbers; distinctness must stay.
  - The click-picking tests from #41 pass unchanged.
- [ ] **Step 3: Run and see them fail.** Then implement.
- [ ] **Step 4: Run** the viz files, fast --browser (under 60 s) and ruff.
- [ ] **Step 5: Commit**: `"Viewer: windows, doors, fences, flower beds, lamp posts; lights and chimney smoke at night"`.

### Task 6: Trees, scenery scatter and agent blob shadows

**Files:**
- Modify: `src/llm_island/viz/app/scene.js` (`VIZ.treeKind`, tree shapes, `VIZ.buildScatter`)
- Modify: `src/llm_island/viz/app/agents.js` (call `buildScatter` with the slot clear points; blob shadows)
- Modify: `src/llm_island/viz/app/quality.js` (`scatterCount`)
- Test: `tests/test_viz_build.py` (node), `tests/test_viz_browser.py`

**Interfaces:**
- Consumes:
  - `VIZ.world.optional` and `VIZ.setQuality` (Task 1);
  - `cellHash`, path cells, square, footprints and the props group (Task 5);
  - `VIZ.slotWorld` and the per-place slot counts (`agents.js`).
- Produces:
  - `VIZ.treeKind(x, z) -> "round"|"conifer"|"tall"` is seeded by `cellHash` and pure. Each kind has its own voxel shape.
  - `VIZ.buildScatter(layout, clearPoints) -> THREE.Group`:
    - instanced flowers in 5 seeded colours, grass tufts and rocks;
    - only on grass cells inside radius − 3;
    - Chebyshev distance ≥ 2 from path, square and footprint cells, and from every prop;
    - ≥ 1.0 from every clear point;
    - about 1 per 6 eligible cells, hard cap 2,000;
    - raycast disabled, `castShadow` false, `receiveShadow` true;
    - registered in `VIZ.world.optional` as `scatter` (high).
  - `agents.js` computes `clearPoints` once: for each place and `k < slotCount`, `VIZ.slotWorld(place, k, slotCount)`. It passes them to `placeProps` (Task 5) and `buildScatter`, then calls `VIZ.setQuality(VIZ.quality())`.
  - Blob shadows:
    - one `InstancedMesh` of a flat `CircleGeometry(0.45, 16)`;
    - colour 0x000000, opacity 0.28, `depthWrite` false, `renderOrder` below the sprites, raycast disabled;
    - instance i follows agent i at y = 0.03, with scale 0 while hidden or unplaced;
    - shown at every level.
  - `vizTest.look().scatterCount` is the visible scatter instances. `vizTest.blobCount()` is the number of blobs with non-zero scale.

- [ ] **Step 1: Write the failing node test** `test_trees_and_scatter`. Assert:
  - all three tree kinds occur on the reference layout, and `treeKind` is deterministic;
  - the scatter is identical over two builds;
  - the placement rules hold;
  - the count is > 0 on the small layout and ≤ 2,000 at radius 2000;
  - a raycast hits nothing.
- [ ] **Step 2: Browser (`agents_page`).**
  - At a busy tick, `blobCount()` equals the number of placed agents.
  - At low, `look().scatterCount === 0`; after `setQuality("high")` it is > 0.
  - The picking, hidden-agent and stayer tests pass unchanged.
- [ ] **Step 3: Run and see them fail.** Then implement.
- [ ] **Step 4: Run** the viz files, fast --browser (under 60 s) and ruff.
- [ ] **Step 5: Commit**: `"Viewer: three tree shapes, seeded scenery scatter, agent blob shadows"`.

### Task 7: People: varied hair, faces and clothes

**Files:**
- Modify: `src/llm_island/viz/app/agents.js` (`agentTexture` draws a seeded appearance; `VIZ.appearance`)
- Test: `tests/test_viz_build.py` (node), `tests/test_viz_browser.py`

**Interfaces:**
- Produces:
  - `VIZ.appearance(agent: object, a: number) -> {skin, hair, hairStyle, eyes, mouth, extra, trousers, pattern, shoes}`:
    - seeded by a hash of `agent.id` (falling back to the index `a`), pure;
    - `skin` is one of 6 tones;
    - `hair` is one of 8 colours, and `hairStyle` one of `"short"|"long"|"bun"|"spiky"|"bald"|"cap"`;
    - `extra` is one of `"none"|"glasses"|"beard"|"freckles"`;
    - `trousers` is one of 6 colours, and `pattern` one of `"plain"|"stripes"|"collar"|"buttons"`.
  - The shirt main colour stays the household colour. The pattern uses only a darker shade of that colour.
  - `agentTexture` draws these in the same canvas size (and the same half-size rule above 100 agents from #38), in the chunky pixel style (Global Constraints). The name plate is unchanged.
  - `vizTest.appearance(a)` returns `VIZ.appearance` for agent `a`.

- [ ] **Step 1: Write the failing node test** `test_people_appearance`. Assert:
  - over 200 synthetic agents, each field takes at least 4 distinct values (2 for `extra`);
  - the result is the same over two calls;
  - it depends only on id and index: changing `household`, `mood` or `name` leaves it unchanged.
- [ ] **Step 2: Browser (`agents_page`).**
  - The appearances of at least 2 agents differ.
  - `test_mood_tint`, `test_sprite_width_fits_slot_spacing` and the name-plate tests pass unchanged.
  - A pixel read on the shirt area of one sprite texture (via `vizTest`) equals the household colour.
- [ ] **Step 3: Run and see them fail.** Then implement.
- [ ] **Step 4: Run the full suite:**
  - `PYTHONPATH=src VIZ_REQUIRE_BROWSER=1 python -m pytest -q`: all pass.
  - `scripts/ci fast --browser`: under 60 s. If new browser tests pushed it over, keep them out of the smoke subset and re-measure `FILE_SECONDS` and the browser-full weight.
  - The reference HTML is ≤ 1,200,000 bytes.
  - ruff: clean.
- [ ] **Step 5: Commit**: `"Viewer: people with seeded hair, faces and clothes (shirts keep the household colour)"`.
