"use strict";
// The island: voxel terrain, water, paths, trees, the square and one blocky building per
// location, plus the sky (VIZ.setSky) and the orbit camera (VIZ.orbit). Everything is drawn from
// digest.layout; nothing here reads the clock or Math.random, so a frame is reproducible.
(function () {
  const WEBGL_MESSAGE = "WebGL is not available in this browser; the replay needs WebGL.";
  const ISLAND_MESSAGE = "The island cannot be drawn: the run's layout has no valid radius.";
  const ZOOM_MIN = 15;
  const ZOOM_MAX = 200;
  const DRAG_SLOP = 5; // CSS px a pointer must move from where it went down before it drags the camera
  const SKY_NIGHT = 0x0b1230;
  const SKY_DAY = 0x8fd0f0;
  const SKY_TWILIGHT = 0xf2a65a;
  const SUN_REACH = 110; // the sun light is placed at most this far from the origin (see setSky)
  const EXPOSURE_NIGHT = 0.85;
  const EXPOSURE_DAY = 1.1;
  const ZENITH_NIGHT = 0x04071a;
  const ZENITH_DAY = 0x3d86d0;
  const ZENITH_TWILIGHT = 0x5a5a9a;
  const CLOUD_NIGHT = 0x2e3550;
  const CLOUD_DAY = 0xffffff;
  const CLOUD_TWILIGHT = 0xffc9a0;
  const DOME_RADIUS = 900;
  const SKY_DISC_DISTANCE = 850; // the sun and moon discs sit on the dome, a little inside it
  const CLOUD_SPEED = 0.6; // x units per unit of playback time (one tick)
  const STAR_COUNT = 600;

  let THREE = null;
  let world = null; // {scene, camera, renderer, root, layout, built, lights, dirty, drawn, sky, optional}
  VIZ.world = null;

  // --- helpers -----------------------------------------------------------------------------

  // A small integer hash of a cell, for deterministic colour variation (look.js).
  const cellHash = VIZ.look.cellHash;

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
      if (cell.colour !== undefined) {
        colour.setHex(cell.colour);
        if (cell.jitter !== undefined) {
          colour.multiplyScalar(cell.jitter);
          colour.set(Math.min(colour.r, 1), Math.min(colour.g, 1), Math.min(colour.b, 1));
        }
        mesh.setColorAt(i, colour);
      }
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    return mesh;
  }

  // --- buildings ---------------------------------------------------------------------------
  // Local frame of a building: +x points away from the island centre (the radial, depth d),
  // z runs along the facade (width w), y is up; the door is on the -x face, toward the square.
  // Each part is [role, sx, sy, sz, cx, cy, cz] (size and centre); a role is "main", "roof",
  // "trim", "door" (a palette colour) or "awning". The first part is the main colour.

  const PALETTES = {
    home: { main: 0xdcb98a, roof: 0xb5462f, trim: 0x7a4a2a, door: 0x5b3a22 },
    workplace: { main: 0x6d8199, roof: 0x3d4b5c, trim: 0xe08a2c, door: 0x2b2f36 },
    civic: { main: 0xe9e6dc, roof: 0x4b6a8f, trim: 0xc9c2ad, door: 0x3a3f4a },
    commercial: { main: 0xe8c14a, roof: 0x9a3b2f, trim: 0xd8453c, door: 0x47332a },
    group_venue: { main: 0x2f9e8f, roof: 0x1f6f66, trim: 0xa8743f, door: 0x6b4a2b },
  };

  const ROLES = Object.freeze({ main: "main", roof: "roof", trim: "trim", door: "door" });
  const AWNING_COLOUR = 0xf7f3ea;
  // The texture of a part by its role; the main role depends on the kind of building.
  const MAIN_TEXTURE = { home: "plaster", workplace: "brick", civic: "stone", commercial: "plaster", group_venue: "plank" };
  const ROLE_TEXTURE = { roof: "roof", trim: "plank", door: "door", awning: "plaster" };
  const UNTILED = new Set(["door", "window"]); // drawn once over a face, not once per unit
  const JITTER_BUCKETS = 5;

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
        parts.push([k % 2 ? "awning" : p.trim, 1.2, 0.2, W / 5, -D / 2 - 0.4, 2.2, z]);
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
  function buildBuildings(root, layout, partMaterial, partGeometry) {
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
      for (const [role, sx, sy, sz, cx, cy, cz] of builder(w, d, ROLES)) {
        const texture = role === "main" ? MAIN_TEXTURE[kind] : ROLE_TEXTURE[role];
        const colour = role === "awning" ? AWNING_COLOUR : palette[role];
        // a seeded lightness per part, in a few steps so that materials are shared
        const bucket = Math.round(((VIZ.look.jitter(loc.x + cx, cy, loc.z + cz) - 0.94) / 0.12) * (JITTER_BUCKETS - 1));
        const mesh = new THREE.Mesh(partGeometry(sx, sy, sz, !UNTILED.has(texture)), partMaterial(colour, bucket, texture));
        mesh.castShadow = mesh.receiveShadow = true;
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

  const GRASS_SHADES = [0x6fb04f, 0x67a649, 0x77b957];
  const SAND_SHADES = [0xe6d49c, 0xdcc88d];
  const SHADE_TILE = 64; // cells per repeat of the terrain texture (64 x 16 = 1024 texels square)

  // Largest |x| with x*x + z*z <= r*r (integers), or -1 when row z is outside the disk.
  function halfWidth(r, z) {
    const v = r * r - z * z;
    return r < 0 || v < 0 ? -1 : Math.floor(Math.sqrt(v) + 1e-9);
  }

  // One mesh of boxes ("slabs") [x0, x1, z]: cells x0..x1 of row z, from `bottom` to `top`.
  // The top and the four sides are drawn (the bottom is under water); texture coordinates are
  // world units / SHADE_TILE, so one cell is one 16 x 16 block.
  function slabMesh(slabs, top, bottom, shades, name) {
    const pos = [];
    const nor = [];
    const uv = [];
    const idx = [];
    const t = SHADE_TILE;
    function quad(corners, normal, uvs) {
      const base = pos.length / 3;
      const [a, b, c] = corners;
      const cross = [
        (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
        (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]),
      ];
      const front = cross[0] * normal[0] + cross[1] * normal[1] + cross[2] * normal[2] > 0;
      corners.forEach((p, k) => {
        pos.push(p[0], p[1], p[2]);
        nor.push(normal[0], normal[1], normal[2]);
        uv.push(uvs[k][0] / t, uvs[k][1] / t);
      });
      if (front) idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
      else idx.push(base, base + 2, base + 1, base, base + 3, base + 2);
    }
    for (const [x0, x1, z] of slabs) {
      const xa = x0 - 0.5;
      const xb = x1 + 0.5;
      const za = z - 0.5;
      const zb = z + 0.5;
      const T = top;
      const B = bottom;
      quad([[xa, T, za], [xa, T, zb], [xb, T, zb], [xb, T, za]], [0, 1, 0], [[xa + 0.5, za + 0.5], [xa + 0.5, zb + 0.5], [xb + 0.5, zb + 0.5], [xb + 0.5, za + 0.5]]);
      quad([[xb, B, za], [xb, T, za], [xb, T, zb], [xb, B, zb]], [1, 0, 0], [[za, B], [za, T], [zb, T], [zb, B]]);
      quad([[xa, B, za], [xa, T, za], [xa, T, zb], [xa, B, zb]], [-1, 0, 0], [[za, B], [za, T], [zb, T], [zb, B]]);
      quad([[xa, B, zb], [xb, B, zb], [xb, T, zb], [xa, T, zb]], [0, 0, 1], [[xa, B], [xb, B], [xb, T], [xa, T]]);
      quad([[xa, B, za], [xb, B, za], [xb, T, za], [xa, T, za]], [0, 0, -1], [[xa, B], [xb, B], [xb, T], [xa, T]]);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geometry.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3));
    geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    geometry.setIndex(idx);
    return new THREE.Mesh(geometry, new THREE.MeshLambertMaterial({ map: VIZ.look.terrainTexture(shades, SHADE_TILE, name) }));
  }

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
  function buildGround(root, layout, cube, radius, lit) {
    const sq = layout.square;
    const square = isObject(sq) && finite(sq.x) && finite(sq.z) && positive(sq.size) ? sq : null;
    const half = square ? square.size / 2 : 0;
    const onSquare = (x, z) => square !== null && Math.max(Math.abs(x - square.x), Math.abs(z - square.z)) <= half;

    // Terrain: the cells of the disk, grass inside and a lower sandy rim (the last 3 units).
    // Each row of cells is one slab, so the cost is linear in the radius (at most 3 slabs per
    // row), not quadratic; a repeating texture gives each cell its own shade.
    const grass = [];
    const sand = [];
    const r = Math.floor(radius);
    for (let z = -r; z <= r; z++) {
      const land = halfWidth(radius, z);
      const inner = halfWidth(radius - 3, z);
      if (land < 0) continue;
      if (inner < 0) {
        sand.push([-land, land, z]);
        continue;
      }
      grass.push([-inner, inner, z]);
      if (land > inner) sand.push([-land, -inner - 1, z], [inner + 1, land, z]);
    }
    const terrain = new THREE.Group();
    terrain.add(slabMesh(grass, 0, -2, GRASS_SHADES, "grass"), slabMesh(sand, -0.35, -2.35, SAND_SHADES, "sand"));
    named("terrain", terrain);

    // The square: stone tiles; then the paths: dirt tiles (not over the square).
    if (square) {
      const tiles = [];
      for (let x = -half + 0.5; x < half; x++) {
        for (let z = -half + 0.5; z < half; z++) {
          const tx = square.x + x;
          const tz = square.z + z;
          tiles.push({ x: tx, z: tz, colour: cellHash(x * 2, z * 2) < 0.5 ? 0xb9b4a8 : 0xa9a397, jitter: VIZ.look.jitter(tx, 0, tz) });
        }
      }
      named("square", instanced(cube, lit("stone"), tiles, (c, m) => m.makeScale(1, 0.12, 1).setPosition(c.x, 0.06, c.z)));
    }
    const dirt = pathCells(layout)
      .filter(([x, z]) => !onSquare(x, z) && Math.hypot(x, z) <= radius - 1)
      .map(([x, z]) => ({ x, z, colour: cellHash(x, z) < 0.5 ? 0xc9a46b : 0xbf9a62, jitter: VIZ.look.jitter(x, 0, z) }));
    named("paths", instanced(cube, lit("path"), dirt, (c, m) => m.makeScale(1, 0.08, 1).setPosition(c.x, 0.04, c.z)));

    // Trees: a trunk and two stacked leaf blocks each.
    const trees = (Array.isArray(layout.trees) ? layout.trees : []).filter(point);
    const trunks = trees.map(([x, z]) => ({ x, z, colour: 0x7a5232, jitter: VIZ.look.jitter(x, 0.8, z) }));
    named("trunks", instanced(cube, lit("bark"), trunks, (c, m) => m.makeScale(0.5, 1.6, 0.5).setPosition(c.x, 0.8, c.z))).castShadow = true;
    const leaves = [];
    for (const [x, z] of trees) {
      const v = cellHash(x + 101, z - 57);
      const colour = v < 0.5 ? 0x2f7d3a : 0x3b8f45;
      leaves.push(
        { x, z, y: 2.1, s: 1.9, colour, jitter: VIZ.look.jitter(x, 2.1, z) },
        { x, z, y: 3.2, s: 1.1, colour, jitter: VIZ.look.jitter(x, 3.2, z) }
      );
    }
    named("leaves", instanced(cube, lit("leaves"), leaves, (c, m) => m.makeScale(c.s, c.s * 0.6 + 0.4, c.s).setPosition(c.x, c.y, c.z))).castShadow = true;

    // Water: a wide flat sheet below the beach.
    const water = new THREE.Mesh(
      new THREE.CircleGeometry(radius * 6, 64),
      new THREE.MeshLambertMaterial({ color: 0x2b7bb9 })
    );
    water.rotation.x = -Math.PI / 2;
    water.position.y = -0.6;
    named("water", water);

    // Every ground object receives shadows; trees and buildings also cast them.
    function named(name, object) {
      object.name = name;
      object.traverse((o) => {
        if (o.isMesh) o.receiveShadow = true;
      });
      root.add(object);
      return object;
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
    VIZ.look.use(THREE);
    const cube = new THREE.BoxGeometry(1, 1, 1);
    // White textured materials for the instanced blocks (their colour is per instance), one per texture.
    const lits = new Map();
    const lit = (name) => {
      if (!lits.has(name)) lits.set(name, new THREE.MeshLambertMaterial({ color: 0xffffff, map: VIZ.look.texture(name) }));
      return lits.get(name);
    };
    // Building parts: one material per (colour, jitter step, texture), so at most JITTER_BUCKETS per colour.
    const materials = new Map();
    const partMaterial = (colour, bucket, texture) => {
      const step = Math.min(Math.max(bucket, 0), JITTER_BUCKETS - 1);
      const key = colour + "|" + step + "|" + texture;
      if (!materials.has(key)) {
        const c = new THREE.Color(colour).multiplyScalar(0.94 + (0.12 * step) / (JITTER_BUCKETS - 1));
        c.set(Math.min(c.r, 1), Math.min(c.g, 1), Math.min(c.b, 1));
        materials.set(key, new THREE.MeshLambertMaterial({ color: c, map: VIZ.look.texture(texture) }));
      }
      return materials.get(key);
    };
    // A box of the part's size; its texture repeats once per world unit (whole tiles), unless untiled.
    const geometries = new Map();
    const partGeometry = (sx, sy, sz, tiled) => {
      const key = [sx, sy, sz, tiled].join("|");
      if (!geometries.has(key)) {
        const g = new THREE.BoxGeometry(sx, sy, sz);
        if (tiled) {
          const faces = [[sz, sy], [sz, sy], [sx, sz], [sx, sz], [sx, sy], [sx, sy]]; // +x -x +y -y +z -z
          const uv = g.attributes.uv;
          for (let i = 0; i < uv.count; i++) {
            const [u, v] = faces[Math.floor(i / 4)];
            // whole tiles only (at least 1), so the baked edge shading always lands on the part's edges
            uv.setXY(i, uv.getX(i) * Math.max(1, Math.round(u)), uv.getY(i) * Math.max(1, Math.round(v)));
          }
        }
        geometries.set(key, g);
      }
      return geometries.get(key);
    };
    buildGround(root, lay, cube, lay.radius, lit);
    const built = buildBuildings(root, lay, partMaterial, partGeometry);
    // Every lit surface but the water has a texture.
    let textured = true;
    root.traverse((o) => {
      if (o.isMesh && o.name !== "water" && !(o.material && o.material.map)) textured = false;
    });
    return { root, built, radius: lay.radius, layout: lay, textured };
  };

  // --- sky ---------------------------------------------------------------------------------

  // 1 by day (06:00-20:00), 0 at night (21:00-05:00), linear over the dawn and dusk hours.
  function daylight(hour) {
    if (hour >= 6 && hour <= 20) return 1;
    if (hour >= 21 || hour <= 5) return 0;
    return hour < 12 ? hour - 5 : 21 - hour;
  }

  // sRGB hex mix of two colours (t in [0, 1]).
  function mixHex(a, b, t) {
    const ch = (shift) => Math.round(((a >> shift) & 255) * (1 - t) + ((b >> shift) & 255) * t);
    return (ch(16) << 16) | (ch(8) << 8) | ch(0);
  }

  // The sky at an hour: zenith, horizon (also the fog colour), cloud tint (hex), the stars'
  // opacity (1 at midnight, 0 from 08:00 to 17:00) and the exposure. Pure; no hour means noon.
  VIZ.skyColours = function (hour) {
    const h = finite(hour) ? ((hour % 24) + 24) % 24 : 12;
    const f = daylight(h);
    const twilight = 1 - Math.abs(2 * f - 1); // 1 halfway through dawn or dusk
    let stars = 1;
    if (h > 4 && h < 8) stars = (8 - h) / 4;
    else if (h >= 8 && h <= 17) stars = 0;
    else if (h > 17 && h < 22) stars = (h - 17) / 5;
    return {
      zenith: mixHex(mixHex(ZENITH_NIGHT, ZENITH_DAY, f), ZENITH_TWILIGHT, 0.35 * twilight),
      horizon: mixHex(mixHex(SKY_NIGHT, SKY_DAY, f), SKY_TWILIGHT, 0.45 * twilight),
      cloud: mixHex(mixHex(CLOUD_NIGHT, CLOUD_DAY, f), CLOUD_TWILIGHT, 0.6 * twilight),
      stars,
      exposure: EXPOSURE_NIGHT + (EXPOSURE_DAY - EXPOSURE_NIGHT) * f,
    };
  };

  // The one time source for animated scenery: the tick index plus its phase.
  VIZ.playbackTime = function () {
    const s = VIZ.state || {};
    return (finite(s.tick) ? s.tick : 0) + (finite(s.phase) ? s.phase : 0);
  };

  // Animated groups: VIZ.onAnimate(fn(time)) registers one; VIZ.animate(time), called by render(),
  // runs them only when the time differs from the last call.
  let animGroups = [];
  let animTime = null;
  VIZ.onAnimate = (fn) => animGroups.push(fn);
  VIZ.animate = function (time) {
    if (time === animTime) return;
    animTime = time;
    for (const fn of animGroups) fn(time);
  };

  const noRaycast = () => {};

  // Seeded flat voxel clouds in one InstancedMesh. centres(time) is each cluster's centre;
  // clusters drift along +x and wrap over `span`.
  VIZ.makeClouds = function (three, radius) {
    const ext = Math.min((finite(radius) ? radius : 0) * 1.5 + 40, 300);
    const span = 2 * ext;
    const rnd = (i, k) => cellHash(i * 31 + k, 7919 + k * 13);
    const count = 10 + Math.floor(rnd(0, 1) * 7);
    const clusters = [];
    const cells = [];
    for (let i = 0; i < count; i++) {
      const c = { x: (rnd(i, 2) - 0.5) * span, y: 45 + rnd(i, 3) * 15, z: (rnd(i, 4) - 0.5) * span };
      const nx = 3 + Math.floor(rnd(i, 5) * 3);
      const nz = 2 + Math.floor(rnd(i, 6) * 2);
      c.cells = [];
      for (let a = 0; a < nx; a++)
        for (let b = 0; b < nz; b++)
          if ((a === nx >> 1 && b === nz >> 1) || rnd(i, 10 + a * 4 + b) < 0.75) c.cells.push([(a - (nx - 1) / 2) * 5, (b - (nz - 1) / 2) * 5]);
      clusters.push(c);
      cells.push(...c.cells.map((p) => [i, p]));
    }
    const material = new three.MeshBasicMaterial({ color: CLOUD_DAY, transparent: true, opacity: 0.9, fog: false, toneMapped: false });
    const mesh = new three.InstancedMesh(new three.BoxGeometry(1, 1, 1), material, cells.length);
    mesh.name = "clouds";
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.frustumCulled = false;
    mesh.raycast = noRaycast;
    const wrap = (x) => ((((x + ext) % span) + span) % span) - ext;
    const centres = (time) => clusters.map((c) => [wrap(c.x + CLOUD_SPEED * time), c.y, c.z]);
    const m = new three.Matrix4();
    const scale = new three.Vector3(5, 2, 5);
    const quat = new three.Quaternion();
    const pos = new three.Vector3();
    const update = (time) => {
      const at = centres(time);
      cells.forEach(([i, p], n) => {
        pos.set(at[i][0] + p[0], at[i][1], at[i][2] + p[1]);
        mesh.setMatrixAt(n, m.compose(pos, quat, scale));
      });
      mesh.instanceMatrix.needsUpdate = true;
    };
    update(0);
    return { mesh, centres, update, span };
  };

  // The sky objects: an inside-out vertex-coloured dome (replacing scene.background), sun and
  // moon discs, 600 stars. All of it is scenery: no fog, no raycast, drawn before the island.
  function buildSky(three, radius) {
    const geometry = new three.SphereGeometry(DOME_RADIUS, 24, 12);
    geometry.setAttribute("color", new three.BufferAttribute(new Float32Array(geometry.attributes.position.count * 3), 3));
    // Not tone mapped, like the fog it must meet: fog mixes in after tone mapping, so a fully
    // fogged surface is exactly the fog colour and the dome's horizon must be exactly it too.
    const domeMaterial = new three.MeshBasicMaterial({ vertexColors: true, side: three.BackSide, fog: false, depthWrite: false, toneMapped: false });
    const dome = new three.Mesh(geometry, domeMaterial);
    dome.name = "sky-dome";
    dome.renderOrder = -100;
    dome.frustumCulled = false;
    dome.raycast = noRaycast;
    const disc = (name, colour, size) => {
      const sprite = new three.Sprite(new three.SpriteMaterial({ color: colour, fog: false, depthWrite: false, toneMapped: false }));
      sprite.name = name;
      sprite.scale.set(size, size, 1);
      sprite.renderOrder = -90;
      sprite.raycast = noRaycast;
      return sprite;
    };
    const sun = disc("sun-disc", 0xfff4e0, 80);
    const moon = disc("moon-disc", 0xdfe8ff, 55);
    const positions = new Float32Array(STAR_COUNT * 3);
    for (let i = 0; i < STAR_COUNT; i++) {
      const az = cellHash(i, 101) * Math.PI * 2;
      const y = 0.08 + 0.92 * cellHash(i, 202); // sin of the elevation: upper dome only
      const r = Math.sqrt(1 - y * y);
      positions.set([Math.cos(az) * r * 880, y * 880, Math.sin(az) * r * 880], i * 3);
    }
    const starGeometry = new three.BufferGeometry();
    starGeometry.setAttribute("position", new three.BufferAttribute(positions, 3));
    const stars = new three.Points(
      starGeometry,
      new three.PointsMaterial({ color: 0xffffff, size: 2.5, sizeAttenuation: false, fog: false, transparent: true, opacity: 0, depthWrite: false, toneMapped: false })
    );
    stars.name = "stars";
    stars.renderOrder = -95;
    stars.frustumCulled = false;
    stars.raycast = noRaycast;
    const clouds = VIZ.makeClouds(three, radius);
    VIZ.onAnimate(clouds.update);
    return { dome, sun, moon, stars, clouds };
  }

  // Dome vertex colours: the horizon colour at and below the horizon, rising to the zenith.
  function paintDome(dome, horizon, zenith) {
    const pos = dome.geometry.attributes.position;
    const col = dome.geometry.attributes.color;
    const h = new THREE.Color(horizon);
    const z = new THREE.Color(zenith);
    const c = new THREE.Color();
    for (let i = 0; i < pos.count; i++) {
      const t = Math.pow(Math.min(Math.max(pos.getY(i) / DOME_RADIUS, 0), 1), 0.6);
      c.copy(h).lerp(z, t);
      col.setXYZ(i, c.r, c.g, c.b);
    }
    col.needsUpdate = true;
  }

  VIZ.setSky = function (hour) {
    if (!world) return;
    const h = finite(hour) ? ((hour % 24) + 24) % 24 : 12;
    const f = daylight(h);
    const twilight = 1 - Math.abs(2 * f - 1);
    const colours = VIZ.skyColours(h);
    const sky = world.sky.colour; // the horizon colour, also the fog's
    sky.setHex(colours.horizon);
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
    world.renderer.toneMappingExposure = colours.exposure;
    const objs = world.sky.objects;
    if (objs) {
      paintDome(objs.dome, colours.horizon, colours.zenith);
      // the discs sit on the dome in the direction of their light
      objs.sun.position.copy(lights.sun.position).normalize().multiplyScalar(SKY_DISC_DISTANCE);
      objs.sun.material.color.copy(lights.sun.color);
      objs.sun.visible = f > 0;
      objs.moon.position.set(-30, 90, -40).normalize().multiplyScalar(SKY_DISC_DISTANCE);
      objs.moon.visible = f < 0.5;
      objs.stars.material.opacity = colours.stars;
      objs.stars.visible = colours.stars > 0;
      objs.clouds.mesh.material.color.setHex(colours.cloud);
    }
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
    // Pan: move the target over the ground by a screen offset in pixels (along the screen's right
    // and forward directions), within 1.2 x the island radius.
    orbit.pan = (dx, dy) => {
      const k = orbit.distance * 0.0018;
      const sin = Math.sin(orbit.azimuth);
      const cos = Math.cos(orbit.azimuth);
      const lim = radius * 1.2;
      orbit.target.x = Math.min(Math.max(orbit.target.x + (-sin * dx - cos * dy) * k, -lim), lim);
      orbit.target.z = Math.min(Math.max(orbit.target.z + (cos * dx - sin * dy) * k, -lim), lim);
    };
    orbit.rotate = (dAzimuth, dPolar) => {
      orbit.azimuth += dAzimuth;
      orbit.polar = Math.min(Math.max(orbit.polar + dPolar, 0.12), 1.45);
    };
    orbit.zoom = (factor) => {
      orbit.distance = Math.min(Math.max(orbit.distance * factor, ZOOM_MIN), ZOOM_MAX);
    };

    // Orbit input (a drag past DRAG_SLOP, the wheel, an orbit key) calls every function in
    // orbit.inputHooks, e.g. to end a follow. orbit.dragged says whether the last pointer gesture
    // moved past DRAG_SLOP: such a gesture is a drag, not a click (its click event is ignored).
    orbit.inputHooks = [];
    orbit.dragged = false;
    const input = () => {
      for (const hook of orbit.inputHooks) hook();
    };

    let drag = null; // {mode: "rotate"|"pan", x, y, x0, y0, moving}
    element.addEventListener("contextmenu", (e) => e.preventDefault());
    element.addEventListener("pointerdown", (e) => {
      drag = { mode: e.button === 2 || e.shiftKey ? "pan" : "rotate", x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, moving: false };
      orbit.dragged = false;
      try {
        element.setPointerCapture(e.pointerId);
      } catch (err) {
        // not an active pointer (e.g. a synthetic event): dragging still works without capture
      }
    });
    element.addEventListener("pointermove", (e) => {
      if (!drag) return;
      // Until the pointer is DRAG_SLOP px from where it went down, the camera stays put: a click
      // with a little jitter does not move it. Past that, the drag moves it from the start.
      if (!drag.moving) {
        if (Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < DRAG_SLOP) return;
        drag.moving = true;
        orbit.dragged = true;
      }
      const dx = e.clientX - drag.x;
      const dy = e.clientY - drag.y;
      drag.x = e.clientX;
      drag.y = e.clientY;
      if (drag.mode === "rotate") orbit.rotate(dx * 0.008, -dy * 0.006);
      else orbit.pan(dx, dy);
      input();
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
        orbit.zoom(Math.exp(Math.max(Math.min(e.deltaY, 200), -200) * 0.0015));
        input();
      },
      { passive: false }
    );
    // Keyboard, only while the canvas has focus: arrows rotate, Shift+arrows pan, + / = / - zoom.
    // Other keys, and chords with Ctrl, Meta or Alt (browser zoom), keep their default.
    const KEYS = {
      ArrowLeft: [() => orbit.rotate(-0.1, 0), () => orbit.pan(40, 0)],
      ArrowRight: [() => orbit.rotate(0.1, 0), () => orbit.pan(-40, 0)],
      ArrowUp: [() => orbit.rotate(0, -0.08), () => orbit.pan(0, 40)],
      ArrowDown: [() => orbit.rotate(0, 0.08), () => orbit.pan(0, -40)],
      "+": [() => orbit.zoom(1 / 1.15)],
      "=": [() => orbit.zoom(1 / 1.15)],
      "-": [() => orbit.zoom(1.15)],
      _: [() => orbit.zoom(1.15)],
    };
    element.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey || !Object.hasOwn(KEYS, e.key)) return;
      const actions = KEYS[e.key];
      (e.shiftKey && actions[1] ? actions[1] : actions[0])();
      e.preventDefault();
      input();
    });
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
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap; // enabled by VIZ.setQuality (quality.js)
    const scene = new THREE.Scene();
    scene.fog = new THREE.Fog(SKY_DAY, 160, 420);
    const camera = new THREE.PerspectiveCamera(45, 1, 0.5, 1200);
    const { root, built, radius, layout: lay, textured } = VIZ.buildIsland(THREE, layout);
    scene.add(root);

    const hemi = new THREE.HemisphereLight(0xdff1ff, 0x5a6b3a, 1);
    const sun = new THREE.DirectionalLight(0xffffff, 1);
    // The sun's shadow camera covers the island (x 1.3) from wherever setSky puts the sun: within
    // SUN_REACH of the origin, aimed at the origin. Its near plane is behind the light, so a big
    // island's far side still casts. The map size is set by the quality level.
    const extent = radius * 1.3;
    sun.castShadow = true;
    Object.assign(sun.shadow.camera, { left: -extent, right: extent, top: extent, bottom: -extent, near: -extent, far: SUN_REACH + extent });
    sun.shadow.camera.updateProjectionMatrix();
    sun.shadow.bias = -0.0005;
    sun.shadow.normalBias = 0.05;
    sun.target.position.set(0, 0, 0);
    scene.add(hemi, sun, sun.target);

    world = {
      scene,
      camera,
      renderer,
      root,
      layout: lay,
      built,
      textured,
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
      optional: new Map(), // name -> {object, minLevel}: scenery VIZ.setQuality shows or hides
    };
    VIZ.world = world;
    VIZ.orbit = makeOrbit(camera, renderer.domElement, radius);
    animGroups = [];
    animTime = null;
    const objects = buildSky(THREE, radius);
    scene.add(objects.dome, objects.sun, objects.moon, objects.stars, objects.clouds.mesh);
    world.sky.objects = objects;
    world.optional.set("clouds", { object: objects.clouds.mesh, minLevel: "medium" });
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
    VIZ.animate(VIZ.playbackTime()); // clouds drift with playback time, never the wall clock
    renderer.render(scene, camera);
    world.dirty = false;
    drawn.matrix.copy(camera.matrixWorld);
    drawn.tick = state.tick;
    drawn.phase = state.phase;
  }

  function plural(n, word) {
    return n + " " + word + (n === 1 ? "" : "s");
  }

  // A text alternative to the canvas, from digest data only: locations by kind, agents, ticks
  // and the tick shown.
  function describe(digest, row) {
    const layout = isObject(digest.layout) ? digest.layout : {};
    const locations = isObject(layout.locations) ? Object.values(layout.locations) : [];
    const kinds = new Map();
    for (const loc of locations) {
      const kind = isObject(loc) && typeof loc.kind === "string" ? loc.kind : "unknown kind";
      kinds.set(kind, (kinds.get(kind) || 0) + 1);
    }
    const byKind = [...kinds.keys()].sort().map((k) => kinds.get(k) + " " + k);
    const agents = Array.isArray(digest.agents) ? digest.agents.length : 0;
    const ticks = Array.isArray(digest.ticks) ? digest.ticks.length : 0;
    let now = "No tick logged.";
    if (row) now = "Shown: tick " + row.t + (typeof row.time === "string" ? ", " + row.time : "") + ".";
    return (
      "Island with " + plural(locations.length, "location") + (byKind.length ? " (" + byKind.join(", ") + ")" : "") + ". " +
      plural(agents, "agent") + ", " + plural(ticks, "tick") + ". " + now
    );
  }

  VIZ.modules.push(function initScene(three, digest) {
    const test = window.vizTest;
    test.revision = three.REVISION;
    test.triangles = () => (world ? world.renderer.info.render.triangles : 0);
    test.skyLuminance = skyLuminance;
    test.sky = () => {
      const o = world && world.sky.objects;
      if (!o) return null;
      const m = new THREE.Matrix4();
      o.clouds.mesh.getMatrixAt(0, m);
      const fog = world.scene.fog.color;
      const c = o.dome.geometry.attributes.color; // vertex 0 is the dome's top, the last is its bottom
      const low = c.count - 1;
      return {
        starsOpacity: o.stars.material.opacity, starsVisible: o.stars.visible,
        sunVisible: o.sun.visible, moonVisible: o.moon.visible,
        cloudsVisible: o.clouds.mesh.visible, cloudX: m.elements[12], cloudCount: o.clouds.mesh.count,
        domeToneMapped: o.dome.material.toneMapped, background: world.scene.background,
        fog: [fog.r, fog.g, fog.b], bottom: [c.getX(low), c.getY(low), c.getZ(low)],
        raycast: [o.dome, o.sun, o.moon, o.stars, o.clouds.mesh].every((x) => x.raycast.length === 0 && x.raycast() === undefined),
      };
    };
    test.textureHash = (name) => VIZ.look.hash(name);
    test.buildingKinds = () => (world ? Object.keys(world.built).sort() : []);
    test.kindSignature = (kind) => {
      const b = world && world.built[kind];
      if (!b) return null;
      return { triangles: triangleCount(b.group), color: "#" + b.colour.toString(16).padStart(6, "0") };
    };

    const stage = document.getElementById("stage");
    const { renderer } = VIZ.buildScene(three, digest.layout);
    const canvas = renderer.domElement;
    canvas.setAttribute("tabindex", "0");
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "3D voxel replay of the run's island");
    const summary = VIZ.el("p", { cls: "sr-only logtext", attrs: { id: "scene-summary" } });
    canvas.setAttribute("aria-describedby", "scene-summary");
    stage.appendChild(canvas);
    stage.appendChild(summary);
    fitToStage(stage);

    // When the shown tick changes: the sky takes that tick's logged hour (noon when it has none,
    // as before any tick), and the text summary names the tick and, once the agents and social
    // modules are loaded, where the agents are and the conversations, shocks and rule signs.
    const ticks = Array.isArray(digest.ticks) ? digest.ticks : [];
    let shown = null;
    VIZ.frameHooks.push((t) => {
      fitToStage(stage);
      if (t !== shown) {
        shown = t;
        const row = ticks[t];
        VIZ.setSky(row && finite(row.hour) ? row.hour : 12);
        const agents = typeof VIZ.describeAgents === "function" ? VIZ.describeAgents(t) : "";
        const social = typeof VIZ.describeSocial === "function" ? VIZ.describeSocial(t) : "";
        summary.textContent = [describe(digest, row), agents, social].filter((x) => x).join(" ");
      }
      VIZ.orbit.update();
    });
    VIZ.render = render;
  });
})();
