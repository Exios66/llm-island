# Viewer look upgrade: lit, textured voxel diorama (design)

Status: approved by the owner on 2026-12-13. Look chosen by the owner: **A+B** (lighting and shadows plus pixel textures), from the side-by-side mockups of 2026-12-13.

## Intent

The replay viewer (`llm-island viz RUN_DIR`) works, but the island looks flat: one colour per block, no shadows, a plain sky. The owner asked for a big improvement in "textures and design detail". The viewer is the main way people look at a run, so it should read as a living place. Better looks must never change what it shows about the run.

Success looks like the A+B mockup, improved further. Blocks get crisp pixel-art surfaces and soft sun shadows. There is a graded sky, glossy water, varied trees, and windows that light up at night. It still opens offline from one file, and the agents, bubbles and signs stay as readable as they are now.

## Goals

1. **Lighting.**
   - Soft sun shadows from buildings, trees and piles.
   - Filmic tone mapping and a warmer daylight.
   - All of it keeps following the hour of the shown tick, as `VIZ.setSky` does now.
2. **Sky.** A gradient sky (zenith to horizon) that changes with the hour, with stars at night. The fog colour matches the horizon.
3. **Water.**
   - Glossy water with a sun highlight.
   - A lighter shallow band near the shore.
   - Gentle waves that move only while playback moves.
4. **Pixel textures.**
   - Every scenery surface gets a 16×16 pixel texture drawn in the browser: grass, grass side, sand, dirt path, stone tile, wood plank, brick/plaster wall, roof tile, leaves, bark.
   - The textures are near-white patterns multiplied by today's colours, so each building keeps its colour and kind.
5. **Detail.**
   - Windows and doors on buildings, with window glow at night.
   - Seeded tree variety: round, conifer and tall.
   - Scattered flowers, grass tufts and rocks on open grass, away from paths, the square and buildings.
   - A soft round shadow under each agent (sprites cannot cast real shadows).
6. **Quality menu.**
   - A High / Medium / Low control in the toolbar. Low skips shadows and scatter, Medium has smaller shadows, High is everything.
   - The page can also be opened with `#quality=low|medium|high`.
   - `VIZ.setQuality(level)` switches it without a reload.

## Non-goals

- No new run data on screen. The scenery is decoration and never stands for state.
- No image files, fonts or models shipped. Every texture is drawn at load time.
- No post-processing passes (bloom, SSAO, depth of field). The `three` add-ons are not vendored, and the gain is small for this style.
- No change to playback, the panel, the overlay, the digest or the CLI.

## Anti-goals: these would make it a failure even if it "works"

- Scenery that hides or competes with agents, speech bubbles, rule signs, banners or ribbons.
- A look that differs between two openings of the same file. All randomness is seeded from layout data, as with today's `cellHash`.
- Breaking offline use or the CSP. Everything stays in the one HTML file, with the vendored `three` r170 and no network.
- Making the tests slower so the fast CI tier goes over its 60 s budget, or the viewer going over the HTML budget (3,500,000 bytes; the reference run stays under 1,200,000).
- A paused page that keeps redrawing. Render-on-demand stays.

## Constraints from the current viewer

- One offline HTML file built by `src/llm_island/viz/build.py`.
  - Its CSP allows only the app script's sha256 hash and `blob:`.
  - `three` r170 (pinned sha256) is imported from a blob URL.
  - App files load in a fixed order: util, scene, agents, social, panel, main.
- `scene.js` builds the island and owns the renderer, lights (`VIZ.world.lights.{hemi,sun}`), `VIZ.setSky(hour)`, fog and render-on-demand (`VIZ.requestRender`).
  - Materials are `MeshLambertMaterial`: terrain uses a shade texture, and buildings and piles use per-colour materials.
  - Geometry is `BoxGeometry` and instanced meshes.
- Browser tests run in headless Chromium with SwiftShader (software WebGL), launched by `tests/viz_drive.js`.
  - A smoke subset runs in the fast tier. The full file runs in the deep tier with `VIZ_REQUIRE_BROWSER=1`.
- Labels, bubbles and the overlay are HTML/CSS or sprites above the canvas, so they are not touched.

## Approaches considered

- **A only (lighting).** Shadows, tone mapping and sky. The cheapest change and the biggest gain in depth, but surfaces stay flat in close-up.
- **B only (pixel textures).** Rich surfaces, but without shadows the scene still looks flat and the blocks blend together.
- **C (smooth low-poly).** A different style: bevelled shapes, flat shading, soft gradients. It moves away from the voxel identity and is the most new geometry for the least gain.
- **A+B (chosen by the owner).** The mockup showed the biggest jump. This design adds the detail items (windows, tree variety, scatter, night glow) and the quality menu that A+B needs to stay fast.

How it gets built (my calls, open to correction):

- **Core `three` only.** No vendored add-ons. Sky, water and stars are a few dozen lines each with core materials, and an add-on would add bytes and CSP entries for little gain.
- **Textures drawn on `<canvas>`.** A seeded generator per surface type uses `NearestFilter` and mipmaps. This adds no bytes to the HTML, and canvas is already allowed by the CSP.
- **Lighting materials.**
  - Scenery moves to `MeshLambertMaterial` with maps, which is cheaper than PBR on SwiftShader.
  - Water uses `MeshPhongMaterial` for the specular highlight.
  - Night window glow uses `emissive` driven from `setSky`.
- **Shadows.** One shadow-casting sun with its shadow camera fitted to the island radius. Map size by quality: High 2048, Medium 1024, Low off. The shadow map is redrawn only when a frame is drawn, which render-on-demand already limits.
- **Waves.** Driven by playback time (tick plus phase), not the wall clock, so a paused page stays still and screenshots are repeatable.
- **Tests.**
  - The browser tests open Low quality by default, so SwiftShader time stays as it is.
  - One deep-tier test opens High and checks shadows and the full look.
  - One smoke test checks the quality switch.

## Behaviour details

- **Default quality.** High when the WebGL renderer reports hardware. Medium when it reports a software renderer (SwiftShader, llvmpipe), detected through `WEBGL_debug_renderer_info` where available. Then `#quality=` overrides it.
  - The control shows the active level.
  - Changing it re-applies shadows and scatter in place, without rebuilding the island.
- **Night.**
  - The sky darkens to the night colour and stars fade in.
  - Windows glow warm, with emissive strength proportional to darkness.
  - A dim moonlight still casts soft shadows on High.
- **Scatter.**
  - Seeded by cell, on grass cells only.
  - At least 1 cell from paths, the square and building footprints, and never within an agent slot ring.
  - Density is capped per island radius.
  - Built with instanced meshes, so its cost does not grow per item drawn.
- **Agent blob shadows.** A dark, semi-transparent disc under each agent sprite that moves with it. Hidden when the agent is unplaced.
- **Accessibility and readability.**
  - Contrast of labels and bubbles is unchanged, since they are DOM.
  - The scene's text summary does not mention scenery.
  - The quality control is a labelled `<select>`.

## Interfaces the build adds

- `VIZ.setQuality(level)` with `"low" | "medium" | "high"`, and `VIZ.quality()`, which returns the active level.
- `#quality-select` in the toolbar.
- Test hooks:
  - `vizTest.look()` returns `{quality, shadows, textured, scatterCount}`.
  - `vizTest.textureHash(name)` returns a hash of a generated texture's pixels, for the determinism check.

## Verification the build must show

- The same HTML opened twice gives identical texture hashes and an identical scatter count.
- Low quality: shadows off and textures on. High: shadows on and `scatterCount > 0`.
- No console errors at any quality, at noon and at night.
- The reference HTML stays under 1,200,000 bytes, and the fast tier with `--browser` stays under 60 s.
- Before and after screenshots, in the PR evidence, of the overview, a close-up and night.

## Left to the builder

The exact texture patterns and palettes, tree shapes, scatter density, the shadow bias and the exposure values. These should be tuned against screenshots of the bundled mock runs, keeping the anti-goals.

## Calls made after the builder check (my calls, open to correction)

1. **Tests open at Low.**
   - `tests/viz_drive.js` appends `#quality=low` to the page URL unless a scenario asks for another level, so no test pays for a first frame at Medium.
   - Low applies to the whole browser file. Only the dedicated High test(s) and the quality-switch smoke test ask for other levels.
2. **Existing test meanings stay.**
   - `vizTest.skyLuminance()` keeps its meaning, computed from the horizon colour (`world.sky.colour`), so the night < noon assertions and the null-hour assertion still hold.
   - Agent sprites, sign boards and glyphs get `toneMapped = false`, so their tints and colours are exactly as today. Fog on them stays as today.
   - Windows and doors are part of each building's geometry. The kind-silhouette test still requires distinct triangle counts and colours per kind; its expected numbers may be updated, but distinctness may not be lost.
   - Tests that read `renderer.info` run at Low, which has no shadow pass.
3. **Scenery never wins a pick or hides a figure.**
   - The sky dome, stars, scatter and blob shadows are excluded from raycasting.
   - Blob shadows use `depthWrite = false` and a `renderOrder` below the sprites.
   - The click picking from #41, where buildings occlude sprites, treats only the island and buildings as occluders, not the scatter.
4. **Timing of setup.**
   - Textures (canvas only) and scatter are built with the island.
   - The default quality is decided when the renderer exists. An unknown or masked renderer string counts as software, so the default is Medium.
   - `vizTest.look()` is valid once `vizTest.ready` is true.
5. **Shadows and waves.**
   - The shadow map uses `three`'s default `autoUpdate`, so it is redrawn with every drawn frame. Render-on-demand already limits frames to changes, and `setSky` marks the world dirty, so shadows follow scrubbing.
   - Waves are a function of tick plus playback phase: they move smoothly while playing and hold still when paused or scrubbed.
6. **Quality control.**
   - A labelled `<select id="quality-select">` in `<footer id="controls">`, wrapping like the other controls.
   - No persistence. `#quality=` is read once at load; after that the control or `VIZ.setQuality` changes it.
7. **Textures are written with `putImageData`.** Exact pixels with no antialiasing, so `textureHash` is the same on every machine.
8. **Evidence screenshots.**
   - Taken with SwiftShader at High, plus Low for comparison.
   - The "before" images come from a worktree at the base commit.

## Amendment, 2026-12-13: the owner's full A+B list

The owner restated the look as A+B: a rich voxel diorama (A) with pixel-textured blocks (B). Where this list goes further than the sections above, it wins.

**A: keep the blocks, but make each one detailed**
- **Blocks.**
  - Each block's colour varies slightly, seeded per block (±6% lightness), so walls, roofs and ground are not one flat colour.
  - Corners and edges are shaded darker, with the shading baked into the textures (ambient-occlusion-style corner darkening).
- **Light and sky.**
  - Soft shadows.
  - An animated sky with a visible sun disc that follows the hour.
  - Drifting voxel clouds.
  - Stars at night.
  - Clouds drift with playback time (tick plus phase), like the waves, so a paused page stays still.
- **Water.** Waves, plus foam at the shore: a broken white edge along the waterline that moves with the waves.
- **Buildings.**
  - Windows and detailed doors.
  - Fences around home yards.
  - Flower beds beside facades.
  - Lamp posts along the paths and at the square's corners.
  - At night, windows and lamps light up and chimneys smoke: a few grey voxel puffs rise and fade, moving with playback time.
  - Fences, beds and lamps never cover a door, a path or any spot an agent stands on, and they are never clickable.
- **People.**
  - Hair style and colour, skin tone, face (eyes, mouth, some glasses or beards) and clothes vary, all seeded per agent so each person looks the same every time.
  - The shirt's main colour stays the household colour (data), with patterns only in its own darker shade.
  - Mood tint, size, name plate and readability stay as they are today.

**B: pixel textures**

Small textures on every face (grass, brick, plank, roof tile, stone and the others listed above), drawn in the browser.

- **Style.** Chunky 16×16 pixel art with a warm, cozy palette, in the spirit of the voxel-sandbox and pixel-art life-sim genres.
- **What it does not copy.** It is not a copy of any particular game: no textures, palettes, characters or signature looks are copied or traced from an existing title. The aim is the genre's feel, drawn from scratch.

All earlier constraints still hold: offline single file, core `three` only, seeded determinism, render-on-demand, budgets, and tests at Low.

**Quality levels**
- Low turns off shadows, scatter, clouds and smoke.
- Medium keeps clouds and smoke with smaller shadows.
- High is everything.
