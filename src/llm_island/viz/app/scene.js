"use strict";
// The island: voxel terrain, water, paths, trees, the square and one blocky building per
// location, plus the sky (VIZ.setSky) and the orbit camera (VIZ.orbit). Everything is drawn from
// digest.layout; nothing here reads the clock or Math.random, so a frame is reproducible.
(function () {
  const WEBGL_MESSAGE = "WebGL is not available in this browser; the replay needs WebGL.";
  const ISLAND_MESSAGE = "The island cannot be drawn: the run's layout has no valid radius.";
  const ZOOM_MIN = 15;
  const ZOOM_MAX = 200;
  const SKY_NIGHT = 0x0b1230;
  const SKY_DAY = 0x8fd0f0;
  const SKY_TWILIGHT = 0xf2a65a;

  let THREE = null;
  let world = null; // {scene, camera, renderer, root, layout, built, lights, dirty, drawn, sky}
  VIZ.world = null;

  // --- helpers -----------------------------------------------------------------------------

  // A small integer hash of a cell, for deterministic colour variation.
  function cellHash(x, z) {
    let h = (Math.imul(x | 0, 374761393) + Math.imul(z | 0, 668265263)) | 0;
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }

  function finite(v) {
    return typeof v === "number" && Number.isFinite(v);
  }

  function positive(v) {
    return finite(v) && v > 0;
  }

  // A layout point [x, z] with finite coordinates.
  function point(p) {
    return Array.isArray(p) && finite(p[0]) && finite(p[1]);
  }

  function isObject(v) {
    return v !== null && typeof v === "object" && !Array.isArray(v);
  }

  // Boxes are drawn as instances of one unit cube, one InstancedMesh per material.
  function instanced(geometry, material, cells, place) {
    const mesh = new THREE.InstancedMesh(geometry, material, Math.max(cells.length, 1));
    mesh.count = cells.length;
    const m = new THREE.Matrix4();
    const colour = new THREE.Color();
    cells.forEach((cell, i) => {
      place(cell, m);
      mesh.setMatrixAt(i, m);
      if (cell.colour !== undefined) mesh.setColorAt(i, colour.setHex(cell.colour));
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    return mesh;
  }

  // --- buildings ---------------------------------------------------------------------------
  // Local frame of a building: +x points away from the island centre (the radial, depth d),
  // z runs along the facade (width w), y is up; the door is on the -x face, toward the square.
  // Each part is [colour, sx, sy, sz, cx, cy, cz] (size and centre). The first part is the
  // building's main colour.

  const PALETTES = {
    home: { main: 0xdcb98a, roof: 0xb5462f, trim: 0x7a4a2a, door: 0x5b3a22 },
    workplace: { main: 0x6d8199, roof: 0x3d4b5c, trim: 0xe08a2c, door: 0x2b2f36 },
    civic: { main: 0xe9e6dc, roof: 0x4b6a8f, trim: 0xc9c2ad, door: 0x3a3f4a },
    commercial: { main: 0xe8c14a, roof: 0x9a3b2f, trim: 0xd8453c, door: 0x47332a },
    group_venue: { main: 0x2f9e8f, roof: 0x1f6f66, trim: 0xa8743f, door: 0x6b4a2b },
  };

  const BUILDERS = {
    // A cottage with a stepped gable roof and a chimney.
    home(w, d, p) {
      const W = w - 0.6;
      const D = d - 0.6;
      return [
        [p.main, D, 2.2, W, 0, 1.1, 0],
        [p.roof, D + 0.4, 0.5, W + 0.4, 0, 2.45, 0],
        [p.roof, D - 0.6, 0.5, W + 0.4, 0, 2.95, 0],
        [p.roof, D - 1.8, 0.5, W + 0.4, 0, 3.45, 0],
        [p.trim, 0.5, 1.4, 0.5, D / 4, 3.4, W / 4],
        [p.door, 0.12, 1.4, 0.8, -D / 2 - 0.02, 0.7, 0],
        [p.trim, 0.12, 0.6, 0.6, -D / 2 - 0.02, 1.4, W / 3],
      ];
    },
    // A long shed with a sawtooth roof and a tall smokestack.
    workplace(w, d, p) {
      const W = w - 0.4;
      const D = d - 0.6;
      const parts = [[p.main, D, 3.0, W, 0, 1.5, 0]];
      for (let k = 0; k < 3; k++) {
        const z = -W / 2 + (W / 3) * (k + 0.5);
        parts.push([p.roof, D, 0.8, W / 3 - 0.3, 0.2, 3.4, z]);
      }
      parts.push([p.trim, 1.0, 6.5, 1.0, D / 2 - 0.9, 3.25, W / 2 - 0.9]);
      parts.push([p.roof, 1.2, 0.4, 1.2, D / 2 - 0.9, 6.7, W / 2 - 0.9]);
      parts.push([p.trim, 0.12, 2.2, 2.2, -D / 2 - 0.02, 1.1, 0]);
      parts.push([p.roof, 0.12, 0.5, W - 1.0, -D / 2 - 0.02, 2.55, 0]);
      return parts;
    },
    // A hall on a stepped plinth with a colonnade and a clock tower.
    civic(w, d, p) {
      const W = w - 0.4;
      const D = d - 0.4;
      const parts = [
        [p.main, D - 1.4, 3.0, W - 1.0, 0.6, 1.9, 0],
        [p.trim, D, 0.4, W, 0, 0.2, 0],
        [p.trim, D - 0.8, 0.4, W - 0.6, 0.2, 0.6, 0],
        [p.roof, D - 0.6, 0.6, W - 0.2, 0.2, 3.7, 0],
      ];
      for (let k = 0; k < 4; k++) {
        const z = -(W - 1.6) / 2 + ((W - 1.6) / 3) * k;
        parts.push([p.main, 0.5, 2.6, 0.5, -D / 2 + 0.9, 2.1, z]);
      }
      parts.push([p.main, 1.6, 2.4, 1.6, 1.0, 5.2, 0]);
      parts.push([p.roof, 1.0, 1.0, 1.0, 1.0, 6.9, 0]);
      const front = 0.6 - (D - 1.4) / 2;
      parts.push([p.door, 0.12, 1.8, 1.2, front - 0.04, 1.7, 0]);
      return parts;
    },
    // A shop with a striped awning over the front and a sign on the roof.
    commercial(w, d, p) {
      const W = w - 0.6;
      const D = d - 0.8;
      const parts = [
        [p.main, D, 2.8, W, 0.2, 1.4, 0],
        [p.roof, D + 0.2, 0.3, W + 0.2, 0.2, 2.95, 0],
      ];
      for (let k = 0; k < 5; k++) {
        const z = -W / 2 + (W / 5) * (k + 0.5);
        parts.push([k % 2 ? 0xf7f3ea : p.trim, 1.2, 0.2, W / 5, -D / 2 - 0.4, 2.2, z]);
      }
      parts.push([p.roof, 0.3, 1.0, W - 1.0, -D / 2 + 0.4, 3.6, 0]);
      parts.push([p.door, 0.12, 1.6, 1.0, -D / 2 + 0.18, 0.8, 0]);
      return parts;
    },
    // An open pavilion: a deck, corner posts and a wide stepped pyramid roof.
    group_venue(w, d, p) {
      const W = w - 0.4;
      const D = d - 0.4;
      const parts = [[p.main, D + 0.4, 0.5, W + 0.4, 0, 2.9, 0]];
      parts.push([p.trim, D, 0.3, W, 0, 0.15, 0]);
      for (const sx of [-1, 1]) {
        for (const sz of [-1, 1]) parts.push([p.trim, 0.4, 2.5, 0.4, sx * (D / 2 - 0.4), 1.55, sz * (W / 2 - 0.4)]);
      }
      parts.push([p.roof, D - 1.2, 0.5, W - 1.2, 0, 3.4, 0]);
      parts.push([p.main, D - 2.8, 0.5, W - 2.8, 0, 3.9, 0]);
      parts.push([p.roof, 0.6, 0.8, 0.6, 0, 4.55, 0]);
      parts.push([p.door, 1.2, 0.5, 2.0, 0, 0.55, 0]);
      return parts;
    },
  };

  function triangleCount(object) {
    let n = 0;
    object.traverse((o) => {
      if (!o.isMesh) return;
      const g = o.geometry;
      n += (g.index ? g.index.count : g.attributes.position.count) / 3;
    });
    return n;
  }

  // One building per location. A location of a kind this viewer does not know, or without a
  // finite position, angle and positive width and depth, is skipped: nothing is drawn at a
  // made-up size or place.
  function buildBuildings(root, layout, cube, material) {
    const built = {}; // kind -> {group, colour}
    const locations = isObject(layout.locations) ? layout.locations : {};
    for (const id of Object.keys(locations).sort()) {
      const loc = locations[id];
      if (!isObject(loc) || !finite(loc.x) || !finite(loc.z) || !finite(loc.angle)) continue;
      if (!positive(loc.w) || !positive(loc.d)) continue;
      const kind = loc.kind;
      if (typeof kind !== "string" || !Object.hasOwn(BUILDERS, kind) || !Object.hasOwn(PALETTES, kind)) continue;
      const builder = BUILDERS[kind];
      const palette = PALETTES[kind];
      const w = loc.w;
      const d = loc.d;
      const group = new THREE.Group();
      group.name = "building:" + id;
      group.userData = { locationId: id, kind };
      for (const [colour, sx, sy, sz, cx, cy, cz] of builder(w, d, palette)) {
        const mesh = new THREE.Mesh(cube, material(colour));
        mesh.scale.set(sx, sy, sz);
        mesh.position.set(cx, cy, cz);
        group.add(mesh);
      }
      group.position.set(loc.x, 0, loc.z);
      group.rotation.y = -THREE.MathUtils.degToRad(loc.angle);
      root.add(group);
      if (!built[kind]) built[kind] = { group, colour: palette.main };
    }
    return built;
  }

  // --- ground ------------------------------------------------------------------------------

  function pathCells(layout) {
    const cells = new Map();
    for (const line of Array.isArray(layout.paths) ? layout.paths : []) {
      if (!Array.isArray(line)) continue;
      for (let i = 0; i + 1 < line.length; i++) {
        if (!point(line[i]) || !point(line[i + 1])) continue; // a malformed point drops its segments
        const [ax, az] = line[i];
        const [bx, bz] = line[i + 1];
        const steps = Math.max(1, Math.ceil(Math.hypot(bx - ax, bz - az) / 0.4));
        for (let s = 0; s <= steps; s++) {
          const x = Math.round(ax + ((bx - ax) * s) / steps);
          const z = Math.round(az + ((bz - az) * s) / steps);
          cells.set(x + "," + z, [x, z]);
        }
      }
    }
    return [...cells.values()];
  }

  // Terrain, square, paths, trees and water. `radius` was checked by buildIsland; a square
  // without a finite position and a positive size is not drawn.
  function buildGround(root, layout, cube, radius) {
    const sq = layout.square;
    const square = isObject(sq) && finite(sq.x) && finite(sq.z) && positive(sq.size) ? sq : null;
    const half = square ? square.size / 2 : 0;
    const onSquare = (x, z) => square !== null && Math.max(Math.abs(x - square.x), Math.abs(z - square.z)) <= half;
    const lambert = new THREE.MeshLambertMaterial({ color: 0xffffff });

    // Terrain: one voxel column per cell of the disk; a sandy, lower rim near the water.
    const land = [];
    const r = Math.ceil(radius);
    for (let x = -r; x <= r; x++) {
      for (let z = -r; z <= r; z++) {
        const dist = Math.hypot(x, z);
        if (dist > radius) continue;
        const v = cellHash(x, z);
        const beach = dist > radius - 3;
        const colour = beach ? (v < 0.5 ? 0xe6d49c : 0xdcc88d) : v < 0.33 ? 0x6fb04f : v < 0.66 ? 0x67a649 : 0x77b957;
        land.push({ x, z, top: beach ? -0.35 : 0, colour });
      }
    }
    named("terrain", instanced(cube, lambert, land, (c, m) => m.makeScale(1, 2, 1).setPosition(c.x, c.top - 1, c.z)));

    // The square: stone tiles; then the paths: dirt tiles (not over the square).
    if (square) {
      const tiles = [];
      for (let x = -half + 0.5; x < half; x++) {
        for (let z = -half + 0.5; z < half; z++) {
          tiles.push({ x: square.x + x, z: square.z + z, colour: cellHash(x * 2, z * 2) < 0.5 ? 0xb9b4a8 : 0xa9a397 });
        }
      }
      named("square", instanced(cube, lambert, tiles, (c, m) => m.makeScale(1, 0.12, 1).setPosition(c.x, 0.06, c.z)));
    }
    const dirt = pathCells(layout)
      .filter(([x, z]) => !onSquare(x, z) && Math.hypot(x, z) <= radius - 1)
      .map(([x, z]) => ({ x, z, colour: cellHash(x, z) < 0.5 ? 0xc9a46b : 0xbf9a62 }));
    named("paths", instanced(cube, lambert, dirt, (c, m) => m.makeScale(1, 0.08, 1).setPosition(c.x, 0.04, c.z)));

    // Trees: a trunk and two stacked leaf blocks each.
    const trees = (Array.isArray(layout.trees) ? layout.trees : []).filter(point);
    const trunk = new THREE.MeshLambertMaterial({ color: 0x7a5232 });
    named("trunks", instanced(cube, trunk, trees, ([x, z], m) => m.makeScale(0.5, 1.6, 0.5).setPosition(x, 0.8, z)));
    const leaves = [];
    for (const [x, z] of trees) {
      const v = cellHash(x + 101, z - 57);
      const colour = v < 0.5 ? 0x2f7d3a : 0x3b8f45;
      leaves.push({ x, z, y: 2.1, s: 1.9, colour }, { x, z, y: 3.2, s: 1.1, colour });
    }
    named("leaves", instanced(cube, lambert, leaves, (c, m) => m.makeScale(c.s, c.s * 0.6 + 0.4, c.s).setPosition(c.x, c.y, c.z)));

    // Water: a wide flat sheet below the beach.
    const water = new THREE.Mesh(
      new THREE.CircleGeometry(radius * 6, 64),
      new THREE.MeshLambertMaterial({ color: 0x2b7bb9 })
    );
    water.rotation.x = -Math.PI / 2;
    water.position.y = -0.6;
    named("water", water);

    function named(name, object) {
      object.name = name;
      root.add(object);
    }
  }

  // The island's geometry (no renderer): terrain, square, paths, trees, water and buildings.
  // Throws when the layout has no positive finite radius: then there is no island to draw.
  VIZ.buildIsland = function (three, layout) {
    THREE = three;
    const lay = isObject(layout) ? layout : {};
    if (!positive(lay.radius)) throw new Error(ISLAND_MESSAGE);
    const root = new THREE.Group();
    root.name = "island";
    const cube = new THREE.BoxGeometry(1, 1, 1);
    const materials = new Map();
    const material = (colour) => {
      if (!materials.has(colour)) materials.set(colour, new THREE.MeshLambertMaterial({ color: colour }));
      return materials.get(colour);
    };
    buildGround(root, lay, cube, lay.radius);
    const built = buildBuildings(root, lay, cube, material);
    return { root, built, radius: lay.radius, layout: lay };
  };

  // --- sky ---------------------------------------------------------------------------------

  // 1 by day (06:00-20:00), 0 at night (21:00-05:00), linear over the dawn and dusk hours.
  function daylight(hour) {
    if (hour >= 6 && hour <= 20) return 1;
    if (hour >= 21 || hour <= 5) return 0;
    return hour < 12 ? hour - 5 : 21 - hour;
  }

  VIZ.setSky = function (hour) {
    if (!world) return;
    const h = finite(hour) ? ((hour % 24) + 24) % 24 : 12;
    const f = daylight(h);
    const twilight = 1 - Math.abs(2 * f - 1); // 1 halfway through dawn or dusk
    const sky = world.sky.colour;
    sky.lerpColors(world.sky.night, world.sky.day, f).lerp(world.sky.twilight, 0.45 * twilight);
    world.scene.background = sky;
    world.scene.fog.color.copy(sky);
    // The sun climbs from the east at 06:00 to overhead at 13:00 and sets in the west at 20:00;
    // at night a dim moonlight comes from high in the sky.
    const lights = world.lights;
    if (f > 0) {
      const a = (Math.PI * Math.min(Math.max(h - 6, 0), 14)) / 14;
      lights.sun.position.set(Math.cos(a) * 80, 15 + Math.sin(a) * 80, 30);
    } else {
      lights.sun.position.set(-30, 90, -40);
    }
    lights.sun.intensity = 0.35 + 1.75 * f;
    lights.sun.color.setHex(twilight > 0.3 ? 0xffc48a : f > 0 ? 0xfff4e0 : 0x9fb4ff);
    lights.hemi.intensity = 0.35 + 0.9 * f;
    world.sky.hour = h;
    world.dirty = true;
  };

  function skyLuminance() {
    if (!world) return null;
    const c = world.sky.colour; // linear components
    return 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
  }

  // --- orbit camera ------------------------------------------------------------------------

  function makeOrbit(camera, element, radius) {
    const orbit = {
      target: new THREE.Vector3(0, 0, 0),
      distance: Math.min(Math.max(radius * 2.3, ZOOM_MIN), ZOOM_MAX),
      azimuth: Math.PI / 4,
      polar: 0.9,
      update() {
        orbit.distance = Math.min(Math.max(orbit.distance, ZOOM_MIN), ZOOM_MAX);
        orbit.polar = Math.min(Math.max(orbit.polar, 0.12), 1.45);
        const s = Math.sin(orbit.polar) * orbit.distance;
        camera.position.set(
          orbit.target.x + s * Math.cos(orbit.azimuth),
          orbit.target.y + Math.cos(orbit.polar) * orbit.distance,
          orbit.target.z + s * Math.sin(orbit.azimuth)
        );
        camera.lookAt(orbit.target);
      },
    };
    let drag = null; // {mode: "rotate"|"pan", x, y}
    element.addEventListener("contextmenu", (e) => e.preventDefault());
    element.addEventListener("pointerdown", (e) => {
      drag = { mode: e.button === 2 || e.shiftKey ? "pan" : "rotate", x: e.clientX, y: e.clientY };
      try {
        element.setPointerCapture(e.pointerId);
      } catch (err) {
        // not an active pointer (e.g. a synthetic event): dragging still works without capture
      }
    });
    element.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x;
      const dy = e.clientY - drag.y;
      drag.x = e.clientX;
      drag.y = e.clientY;
      if (drag.mode === "rotate") {
        orbit.azimuth += dx * 0.008;
        orbit.polar -= dy * 0.006;
      } else {
        // Move the target over the ground, along the screen's right and forward directions.
        const k = orbit.distance * 0.0018;
        const sin = Math.sin(orbit.azimuth);
        const cos = Math.cos(orbit.azimuth);
        orbit.target.x += (-sin * dx - cos * dy) * k;
        orbit.target.z += (cos * dx - sin * dy) * k;
        const lim = radius * 1.2;
        orbit.target.x = Math.min(Math.max(orbit.target.x, -lim), lim);
        orbit.target.z = Math.min(Math.max(orbit.target.z, -lim), lim);
      }
    });
    const end = () => {
      drag = null;
    };
    element.addEventListener("pointerup", end);
    element.addEventListener("pointercancel", end);
    element.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        orbit.distance *= Math.exp(Math.max(Math.min(e.deltaY, 200), -200) * 0.0015);
      },
      { passive: false }
    );
    orbit.update();
    return orbit;
  }

  // --- the scene ---------------------------------------------------------------------------

  function webglContext(canvas) {
    try {
      return canvas.getContext("webgl2") || null;
    } catch (err) {
      return null;
    }
  }

  // Build the whole island into a new renderer. Without WebGL it shows the fatal message and
  // throws; with a layout that has no island (see buildIsland) it throws, and boot reports it.
  VIZ.buildScene = function (three, layout) {
    THREE = three;
    const canvas = document.createElement("canvas");
    const context = webglContext(canvas);
    let renderer = null;
    if (context) {
      try {
        renderer = new THREE.WebGLRenderer({ canvas, context, antialias: true });
      } catch (err) {
        renderer = null;
      }
    }
    if (!renderer) {
      VIZ.fatal(WEBGL_MESSAGE);
      throw new Error(WEBGL_MESSAGE);
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    const scene = new THREE.Scene();
    scene.fog = new THREE.Fog(SKY_DAY, 160, 420);
    const camera = new THREE.PerspectiveCamera(45, 1, 0.5, 1200);
    const { root, built, radius, layout: lay } = VIZ.buildIsland(THREE, layout);
    scene.add(root);

    const hemi = new THREE.HemisphereLight(0xdff1ff, 0x5a6b3a, 1);
    const sun = new THREE.DirectionalLight(0xffffff, 1);
    scene.add(hemi, sun);

    world = {
      scene,
      camera,
      renderer,
      root,
      layout: lay,
      built,
      lights: { hemi, sun },
      dirty: true,
      drawn: { matrix: new THREE.Matrix4(), tick: null, phase: null },
      sky: {
        hour: 12,
        colour: new THREE.Color(SKY_DAY),
        day: new THREE.Color(SKY_DAY),
        night: new THREE.Color(SKY_NIGHT),
        twilight: new THREE.Color(SKY_TWILIGHT),
      },
    };
    VIZ.world = world;
    VIZ.orbit = makeOrbit(camera, renderer.domElement, radius);
    VIZ.setSky(12); // until playback sets the hour of a tick
    return { scene, camera, renderer, root };
  };

  let stageSize = null;

  function fitToStage(stage) {
    stageSize = stageSize || new THREE.Vector2();
    const { renderer, camera } = world;
    const w = Math.max(stage.clientWidth, 1);
    const h = Math.max(stage.clientHeight, 1);
    const size = renderer.getSize(stageSize);
    if (size.x !== w || size.y !== h) {
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      world.dirty = true;
    }
  }

  // Draw a frame only when something on screen can have changed: the camera moved, the tick or
  // its phase advanced, the sky or the canvas size changed, or a module called
  // VIZ.requestRender(). A paused page then costs (almost) nothing.
  VIZ.requestRender = function () {
    if (world) world.dirty = true;
  };

  function render() {
    const { renderer, scene, camera, drawn } = world;
    const state = VIZ.state || {};
    camera.updateMatrixWorld();
    const same = drawn.matrix.equals(camera.matrixWorld) && drawn.tick === state.tick && drawn.phase === state.phase;
    if (same && !world.dirty) return;
    renderer.render(scene, camera);
    world.dirty = false;
    drawn.matrix.copy(camera.matrixWorld);
    drawn.tick = state.tick;
    drawn.phase = state.phase;
  }

  VIZ.modules.push(function initScene(three, digest) {
    const test = window.vizTest;
    test.revision = three.REVISION;
    test.triangles = () => (world ? world.renderer.info.render.triangles : 0);
    test.skyLuminance = skyLuminance;
    test.buildingKinds = () => (world ? Object.keys(world.built).sort() : []);
    test.kindSignature = (kind) => {
      const b = world && world.built[kind];
      if (!b) return null;
      return { triangles: triangleCount(b.group), color: "#" + b.colour.toString(16).padStart(6, "0") };
    };

    const stage = document.getElementById("stage");
    const { renderer } = VIZ.buildScene(three, digest.layout);
    stage.appendChild(renderer.domElement);
    fitToStage(stage);
    VIZ.frameHooks.push(() => {
      fitToStage(stage);
      VIZ.orbit.update();
    });
    VIZ.render = render;
  });
})();
