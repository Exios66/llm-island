"use strict";
// Quality levels: Low has no shadows (and no clouds, smoke or scatter), Medium a 1024 sun shadow
// map, High a 2048 one and everything. The default is decided once the renderer exists: High for
// a hardware WebGL renderer, Medium for a software, unknown or masked one; `#quality=` in the
// URL, read once at load, overrides it. Nothing is persisted.
(function () {
  const LEVELS = ["low", "medium", "high"];
  const SHADOW_MAP = { medium: 1024, high: 2048 };
  const SOFTWARE = /swiftshader|llvmpipe|softpipe|software|microsoft basic render/i;
  // Generic strings browsers report in place of the real renderer when they mask it.
  const MASKED = ["webkit webgl", "webkit", "mozilla", "google inc.", "apple gpu"];

  VIZ.QUALITY_LEVELS = LEVELS;

  // The level named by `quality=` in a `#a=b&c=d` hash (key and value in any case), or null.
  VIZ.parseQualityHash = function (hash) {
    const text = typeof hash === "string" ? hash.replace(/^#/, "") : "";
    for (const pair of text.split("&")) {
      const eq = pair.indexOf("=");
      if (eq < 0 || pair.slice(0, eq).toLowerCase() !== "quality") continue;
      const level = pair.slice(eq + 1).toLowerCase();
      if (LEVELS.includes(level)) return level;
    }
    return null;
  };

  // High only for a named renderer that is neither masked (empty or generic) nor a software one.
  VIZ.defaultQuality = function (rendererName) {
    if (typeof rendererName !== "string" || rendererName === "") return "medium";
    if (MASKED.includes(rendererName.toLowerCase()) || SOFTWARE.test(rendererName)) return "medium";
    return "high";
  };

  // The unmasked WebGL renderer string, or null when the browser does not offer it.
  function rendererName(renderer) {
    try {
      const gl = renderer.getContext();
      const ext = gl.getExtension("WEBGL_debug_renderer_info");
      if (!ext) return null;
      const name = gl.getParameter(ext.UNMASKED_RENDERER_WEBGL);
      return typeof name === "string" ? name : null;
    } catch (err) {
      return null;
    }
  }

  let current = null;

  VIZ.quality = () => current;

  // Switch to `level` in place: shadows and the sun's shadow map, then the optional scenery of
  // VIZ.world.optional (name -> {object, minLevel}), each shown from its minLevel up. Returns
  // false, changing nothing, for anything but a level.
  VIZ.setQuality = function (level) {
    if (!LEVELS.includes(level)) return false;
    current = level;
    const world = VIZ.world;
    if (!world) return true;
    const { renderer, scene } = world;
    const sun = world.lights.sun;
    const shadows = level !== "low";
    const size = shadows ? SHADOW_MAP[level] : sun.shadow.mapSize.x;
    if (sun.shadow.map && (!shadows || sun.shadow.mapSize.x !== size)) {
      sun.shadow.map.dispose();
      sun.shadow.map = null;
    }
    sun.shadow.mapSize.set(size, size);
    if (renderer.shadowMap.enabled !== shadows) {
      renderer.shadowMap.enabled = shadows;
      // the shaders of every material are rebuilt with or without shadow sampling
      scene.traverse((o) => {
        for (const m of Array.isArray(o.material) ? o.material : o.material ? [o.material] : []) m.needsUpdate = true;
      });
    }
    const rank = LEVELS.indexOf(level);
    for (const { object, minLevel } of world.optional.values()) object.visible = rank >= LEVELS.indexOf(minLevel);
    const select = document.getElementById("quality-select");
    if (select) select.value = level;
    VIZ.animateAgain(); // waves and foam still at low, moving above it
    world.dirty = true;
    return true;
  };

  VIZ.modules.push(function initQuality() {
    const world = VIZ.world;
    if (!world || !world.renderer) return; // no scene to apply a level to (it reported why)
    const select = document.getElementById("quality-select");
    if (select) select.addEventListener("change", () => VIZ.setQuality(select.value));
    VIZ.setQuality(VIZ.parseQualityHash(location.hash) ?? VIZ.defaultQuality(rendererName(world.renderer)));

    // the scatter instances being drawn: none while the group is hidden (below High)
    const visibleScatter = () => {
      const scatter = world.optional.get("scatter");
      return scatter && scatter.object.visible ? scatter.object.userData.count : 0;
    };

    window.vizTest.look = () => ({
      quality: current,
      shadows: world.renderer.shadowMap.enabled,
      textured: world.textured === true,
      scatterCount: visibleScatter(),
    });
  });
})();
