# Viewer Look Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the replay viewer's flat-coloured island into a lit, pixel-textured voxel diorama: shadows, tone mapping, an hourly gradient sky with stars, glossy water, windows that glow at night, varied trees, scenery scatter and agent blob shadows, behind a High/Medium/Low quality control.

**Architecture:** Two new app files carry the new machinery.
- `look.js` holds the pure, seeded pixel-texture generator.
- `quality.js` holds the quality levels and the shadow, scatter and tone-mapping switches.

`scene.js` applies textures and builds the sky, water, windows, trees and scatter. `agents.js` adds blob shadows and asks scene for scatter clear of agent slots. All randomness comes from layout data through hashing, so one HTML file always looks the same. Render-on-demand is kept.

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
- Low has no shadows and no scatter. Medium has a 1024 shadow map. High has a 2048 shadow map plus everything.
- The default is decided when the renderer exists:
  - **High** when `WEBGL_debug_renderer_info` reports a hardware renderer.
  - **Medium** for a software renderer (SwiftShader, llvmpipe), or for an unknown or masked renderer string.
- `#quality=` in the URL is read once at load and overrides the default.
- The control is `<select id="quality-select">`, labelled "Quality", in `<footer id="controls">`. There is no persistence.

**Tests**
- Browser tests open at Low (`#quality=low`) unless a scenario asks for another level. Low applies to the whole browser test file.
- `vizTest.skyLuminance()` keeps its meaning: it is computed from the horizon colour `world.sky.colour`.

**Commits**
- Every commit's author AND committer is `Exios66 <exios4@protonmail.com>`.
- No trailers, no noreply address, no AI-session links.
- Never add GitHub Actions workflows.

## Review Focus

1. **A huge or tiny island.** Radius 2000, or radius 3, must still build quickly. The terrain texture size is fixed, scatter has a hard cap and the shadow camera fits the radius. Tests: Task 2 (radius 2000 terrain) and Task 5 (scatter cap at radius 2000).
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
    - Otherwise it sets `renderer.shadowMap.enabled` (off for low), sets the sun's `shadow.mapSize` (1024 for medium, 2048 for high), disposes the old shadow map, sets `needsUpdate` on every material in the scene when shadows toggle, shows or hides `VIZ.world.scatter` if present (hidden at low), syncs `#quality-select`, and marks the world dirty.
  - `VIZ.quality() -> string`.
  - `VIZ.world.scatter`: an `Object3D` or `null`. Task 5 fills it in.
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

### Task 2: Pixel textures (look B)

**Files:**
- Create: `src/llm_island/viz/app/look.js`
- Modify: `src/llm_island/viz/build.py` (insert `look.js` after `util.js`)
- Modify: `src/llm_island/viz/app/scene.js` (terrain, square, paths, trunks, leaves and building parts use textures; `vizTest.look().textured`)
- Test: `tests/test_viz_build.py` (node), `tests/test_viz_browser.py`

**Interfaces:**
- Produces:
  - `VIZ.look.NAMES`: `["grass", "grass_side", "sand", "path", "stone", "plank", "plaster", "brick", "roof", "leaves", "bark", "window"]`.
  - `VIZ.look.pixels(name) -> {size: 16, data: Uint8Array}`. It is pure and deterministic, with RGBA and alpha 255. Every texel has min(R, G, B) ≥ 140, and the mean luminance is ≥ 200. The textures are near-white patterns that multiply the existing material and instance colours.
  - `VIZ.look.terrainPixels(shades: number[], tile: number) -> {size: tile*16, data}`. Each cell is one existing shade (chosen by `cellHash`, as `shadeTexture` does today) multiplied by the 16×16 `"grass"` or `"sand"` pattern. It replaces `shadeTexture` with world-unit UVs unchanged, so one cell is one 16×16 block.
  - `VIZ.look.texture(name) -> THREE.DataTexture`:
    - cached per name;
    - `SRGBColorSpace`, `RepeatWrapping`;
    - magFilter `NearestFilter`, minFilter `NearestMipmapLinearFilter`, `generateMipmaps` true.
  - `VIZ.look.hash(name) -> string`: an 8-hex-digit FNV-1a hash of `pixels(name).data`.
  - `vizTest.textureHash(name)` returns `VIZ.look.hash(name)`.
- Ruling: textures are `DataTexture`s from typed arrays rather than `putImageData`. That gives the same exact pixels, works in node, and needs no canvas.
- Material mapping in `scene.js`. The building palette roles map to textures:
  - `main` maps by kind: home → plaster, workplace → brick, civic → stone, commercial → plaster, group_venue → plank;
  - `roof` → roof, `trim` → plank, `door` → plank.
  - Square tiles → stone; paths → path; trunks → bark; leaves → leaves.
  - Water, piles and agent-related materials stay untextured.
  - The material cache key becomes colour + texture name.

- [ ] **Step 1: Write the failing node test** `test_look_textures`, loading util.js, look.js and three. Assert:
  - every name in `NAMES` gives size 16, 1024 data bytes, min channel ≥ 140, mean luminance ≥ 200 and alpha 255;
  - `hash` is the same on two calls and differs between at least 10 of the 12 names;
  - `terrainPixels([0x6aa84f, 0x5d9b45], 4).size === 64`;
  - `look.texture("grass")` uses `NearestFilter` mag and is the same object on a second call.
- [ ] **Step 2: Extend the existing `_SCENE_CHECK` node script, or add `test_scene_textured`.**
  - After `VIZ.buildIsland` on the small layout, every `MeshLambertMaterial` under the island except water and piles has a `map`.
  - The radius-2000 "big" case still has fewer than 1000 instances and fewer than 300,000 vertices, and its terrain texture is ≤ 1024×1024.
- [ ] **Step 3: Browser.**
  - `test_page_loads_clean` asserts that `look().textured === true`.
  - It also asserts that `vizTest.textureHash("roof")` equals the hash the node test computes. The node test writes it to a file the browser test reads, or both compare to a constant committed in the test.
  - `test_five_building_kinds_distinct` must still pass. Its colour assertions are on `material.color`, which is unchanged.
- [ ] **Step 4: Run and see them fail.** Then implement `look.js` and the material wiring.
- [ ] **Step 5: Run:**
  - `PYTHONPATH=src VIZ_REQUIRE_BROWSER=1 python -m pytest -q tests/test_viz_build.py tests/test_viz_browser.py`: all pass.
  - `scripts/ci fast --browser`: under 60 s.
  - ruff: clean.
- [ ] **Step 6: Commit**: `"Viewer: seeded 16x16 pixel textures on terrain, paths and buildings"`.

### Task 3: Sky dome, stars and water

**Files:**
- Modify: `src/llm_island/viz/app/scene.js` (sky dome, stars, `VIZ.setSky`, water mesh and material, wave update in `render()`)
- Test: `tests/test_viz_build.py` (node), `tests/test_viz_browser.py`

**Interfaces:**
- Produces:
  - `VIZ.skyColours(hour: number|null) -> {zenith: number, horizon: number, stars: number, exposure: number}`. It is pure:
    - `zenith` and `horizon` are hex colours;
    - `stars` is 1 at 00:00 and 0 from 08:00 to 17:00;
    - `exposure` is in [0.85, 1.1];
    - a null or non-finite hour is treated as 12, as `setSky` does today.
  - `VIZ.waveHeight(x: number, z: number, time: number) -> number` is pure, with |h| ≤ 0.08.
  - `VIZ.updateWater(time: number)` updates the water vertices only when `time` changed since the last call. It is called from `render()` with `tick + phase`, and is a no-op at quality low.
  - `VIZ.world.sky` gains `dome` and `stars`.
  - `world.sky.colour` stays the horizon colour, so `skyLuminance` is unchanged.
- The sky dome:
  - a sphere of radius 900 drawn on its inside, with vertex colours lerping horizon to zenith by height;
  - `fog: false`, `depthWrite: false`, excluded from raycast;
  - it replaces `scene.background`; the fog colour = horizon.
- Stars: 600 seeded `Points` on the upper dome, `fog: false`, transparent, opacity = `stars`, raycast disabled.
- Water:
  - `MeshPhongMaterial`, colour 0x2b7bb9, specular 0x9fd4ff, shininess 90, opacity 0.9;
  - a segmented plane with vertex colours, lighter in a shallow band from radius−1 to radius+4 around the shore;
  - `receiveShadow` true and `castShadow` false.

- [ ] **Step 1: Write the failing node test** `test_sky_and_water`. Assert:
  - `skyColours(0).stars === 1` and `skyColours(12).stars === 0`;
  - the zenith luminance at 12 is less than the horizon luminance at 12;
  - the horizon luminance at 0 is less than at 12;
  - `exposure` is within [0.85, 1.1] for each hour 0..23, and for null;
  - `waveHeight(3, 4, 10.25)` is deterministic and |h| ≤ 0.08 over a 50×50 grid of times;
  - after `buildIsland`, the water colour attribute is lighter in the shore band than 20 units out.
- [ ] **Step 2: Browser, in the existing `agents_page` scenario (no new launch).**
  - At a night tick: `VIZ.world.sky.stars.material.opacity > 0.5`.
  - At noon: the opacity is 0.
  - `test_sky_follows_tick_clock` still passes unchanged.
  - Water vertex positions are unchanged between two reads while paused.
- [ ] **Step 3: Run and see them fail.** Then implement.
- [ ] **Step 4: Run** the viz test files, fast --browser (under 60 s) and ruff.
- [ ] **Step 5: Commit**: `"Viewer: hourly gradient sky, stars, glossy water with shore band and waves"`.

### Task 4: Windows, night glow and tree variety

**Files:**
- Modify: `src/llm_island/viz/app/scene.js` (building parts gain a `window` role; `setSky` drives window emissive; trees get three seeded shapes)
- Test: `tests/test_viz_build.py` (node), `tests/test_viz_browser.py`

**Interfaces:**
- Produces:
  - Building palettes gain `window: 0x9cc8e8`.
  - Window parts use the `"window"` texture and one shared `MeshLambertMaterial` with `emissive` 0xffc870.
  - `emissiveIntensity` = 0.9 × (1 − daylight). It is 0 at noon and > 0.6 at 00:00, and is set in `VIZ.setSky`.
  - `VIZ.treeKind(x: number, z: number) -> "round"|"conifer"|"tall"` is seeded by `cellHash` and pure.
  - Every building kind has at least 2 windows on its facade faces and none overlapping its door part.
  - The kinds keep distinct triangle counts.

- [ ] **Step 1: Write the failing node test** `test_buildings_and_trees`. Assert:
  - for each of the five kinds, at least 2 window parts, and no window box intersecting the door box;
  - triangle counts per kind are pairwise distinct;
  - over the reference layout's trees, all three `treeKind` values occur and repeated calls agree.
- [ ] **Step 2: Browser, extending `agents_page`.**
  - Window material `emissiveIntensity` is 0 at noon and > 0.6 at a night tick.
  - `test_five_building_kinds_distinct` passes. Update only its expected numbers if they change; distinctness must stay.
- [ ] **Step 3: Run and see them fail.** Then implement.
- [ ] **Step 4: Run** the viz files, fast --browser (under 60 s) and ruff.
- [ ] **Step 5: Commit**: `"Viewer: windows that glow at night and three seeded tree shapes"`.

### Task 5: Scenery scatter and agent blob shadows

**Files:**
- Modify: `src/llm_island/viz/app/scene.js` (`VIZ.buildScatter`)
- Modify: `src/llm_island/viz/app/agents.js` (call `buildScatter` with slot clear points; blob shadows)
- Modify: `src/llm_island/viz/app/quality.js` (`scatterCount`; hide at low)
- Test: `tests/test_viz_build.py` (node), `tests/test_viz_browser.py`

**Interfaces:**
- Consumes:
  - `VIZ.world.scatter` and `VIZ.setQuality` (Task 1);
  - `cellHash`, path cells, square and building footprints (`scene.js`);
  - `VIZ.slotWorld(locationId, k, count)` and the per-place slot counts (`agents.js`).
- Produces:
  - `VIZ.buildScatter(layout: object, clearPoints: [number, number][]) -> THREE.Group`. It is stored as `VIZ.world.scatter` and is seeded and deterministic. It holds instanced flowers (5 seeded colours), grass tufts and rocks, and keeps to these rules:
    - only on grass cells (inside radius − 3);
    - Chebyshev distance ≥ 2 from every path cell, square cell and building footprint cell;
    - Euclidean distance ≥ 1.0 from every clear point;
    - about 1 item per 6 eligible cells, hard cap 2,000;
    - every mesh has `raycast` disabled, `castShadow` false and `receiveShadow` true.
  - `agents.js` passes, as `clearPoints`, every slot position any agent uses at any tick: for each place and `k < slotCount`, `VIZ.slotWorld(place, k, slotCount)`. It then calls `VIZ.setQuality(VIZ.quality())` so visibility follows the level.
  - Blob shadows:
    - one `InstancedMesh` of a `CircleGeometry(0.45, 16)` lying flat;
    - colour 0x000000, opacity 0.28, transparent, `depthWrite` false, `renderOrder` below the sprites, raycast disabled;
    - instance i follows agent i's position at y = 0.03, with scale 0 while the agent is hidden or unplaced;
    - visible at every quality level.
  - `vizTest.look().scatterCount` is the instance count when visible, else 0. `vizTest.blobCount()` is the number of blobs with non-zero scale.

- [ ] **Step 1: Write the failing node test** `test_scatter_rules`. Using the small layout plus a radius-2000 layout, assert:
  - the scatter is identical over two builds (same instance matrices);
  - no instance is within Chebyshev distance 2 of a path, square or footprint cell, or within 1.0 of a given clear point;
  - the count is > 0 on the small layout and ≤ 2,000 on the big one;
  - raycasting the scatter group hits nothing.
- [ ] **Step 2: Browser.**
  - In `agents_page`, at a busy tick, `vizTest.blobCount()` equals the number of placed agents. At low, `look().scatterCount === 0`; after `VIZ.setQuality("high")` it is > 0.
  - The existing click-picking, hidden-agent and stayers tests pass unchanged.
- [ ] **Step 3: Run and see them fail.** Then implement.
- [ ] **Step 4: Run** the full suite:
  - `PYTHONPATH=src VIZ_REQUIRE_BROWSER=1 python -m pytest -q`: all pass.
  - `scripts/ci fast --browser`: under 60 s. If new browser tests pushed it over, keep them out of the smoke subset and re-measure `FILE_SECONDS` / the browser-full weight in `scripts/ci`.
  - The reference HTML is ≤ 1,200,000 bytes (existing test).
  - ruff: clean.
- [ ] **Step 5: Commit**: `"Viewer: seeded scenery scatter clear of paths and agent slots; agent blob shadows"`.
