"use strict";
// The island: voxel terrain, water, paths, trees, the square and one blocky building per
// location, plus the sky (VIZ.setSky) and the orbit camera (VIZ.orbit). Everything is drawn from
// digest.layout; nothing here reads the clock or Math.random, so a frame is reproducible.
(function () {
  const WEBGL_MESSAGE = "WebGL is not available in this browser; the replay needs WebGL.";
  const ISLAND_MESSAGE = "The island cannot be drawn: the run's layout has no valid radius.";
  const ZOOM_MIN = 15;
  const ZOOM_MAX = 200;
  const DEFAULT_POLAR = 1.31; // 75 degrees from vertical: the horizon about 17% down from the top, the sky a band above it
  // The camera's reach, for scenery that must keep out of its way (the clouds in sky.js).
  VIZ.CAMERA_LIMITS = Object.freeze({ zoomMax: ZOOM_MAX, polar: DEFAULT_POLAR });
  // The camera a page opens with on an island of `radius`: aimed at the centre from 2.3 x the
  // radius (within the zoom limits), at the default tilt, from the south-east.
  VIZ.defaultOrbit = (radius) => ({ target: [0, 0, 0], distance: Math.min(Math.max(radius * 2.3, ZOOM_MIN), ZOOM_MAX), polar: DEFAULT_POLAR, azimuth: Math.PI / 4 });
  const DRAG_SLOP = 5; // CSS px a pointer must move from where it went down before it drags the camera
  const SUN_REACH = 110; // the sun light is placed at most this far from the origin (see setSky)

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

  const noRaycast = VIZ.noRaycast;

  // The layout's square when it has a finite position and a positive size, else null (not drawn).
  function squareOf(layout) {
    const sq = isObject(layout) ? layout.square : null;
    return isObject(sq) && finite(sq.x) && finite(sq.z) && positive(sq.size) ? sq : null;
  }

  // The valid [x, z] points of a list in 1 x 1 buckets: "floor(x),floor(z)" -> [points].
  function bucketPoints(points) {
    const buckets = new Map();
    for (const c of Array.isArray(points) ? points : []) {
      if (!point(c)) continue;
      const key = Math.floor(c[0]) + "," + Math.floor(c[1]);
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key).push(c);
    }
    return buckets;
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
  // "trim", "door", "window" (a palette colour), "awning" or "knob". The first part is the main
  // colour. A part may end with a tag: "chimney" (smoke rises from its top) or "doorframe" (the
  // box a window must keep clear of). Windows are merged into one mesh per building.

  const PALETTES = {
    home: { main: 0xdcb98a, roof: 0xb5462f, trim: 0x7a4a2a, door: 0x5b3a22, window: 0x9cc8e8 },
    workplace: { main: 0x6d8199, roof: 0x3d4b5c, trim: 0xe08a2c, door: 0x2b2f36, window: 0x9cc8e8 },
    civic: { main: 0xe9e6dc, roof: 0x4b6a8f, trim: 0xc9c2ad, door: 0x3a3f4a, window: 0x9cc8e8 },
    commercial: { main: 0xe8c14a, roof: 0x9a3b2f, trim: 0xd8453c, door: 0x47332a, window: 0x9cc8e8 },
    group_venue: { main: 0x2f9e8f, roof: 0x1f6f66, trim: 0xa8743f, door: 0x6b4a2b, window: 0x9cc8e8 },
  };

  const ROLES = Object.freeze({ main: "main", roof: "roof", trim: "trim", door: "door", window: "window" });
  const AWNING_COLOUR = 0xf7f3ea;
  const KNOB_COLOUR = 0xe3b84a;
  const WINDOW_GLOW = 0xffc870; // the lit windows' emissive colour
  const LAMP_GLOW = 0xffd27a;
  // The texture of a part by its role; the main role depends on the kind of building.
  const MAIN_TEXTURE = { home: "plaster", workplace: "brick", civic: "stone", commercial: "plaster", group_venue: "plank" };
  const ROLE_TEXTURE = { roof: "roof", trim: "plank", door: "door", awning: "plaster", window: "window", knob: "plaster" };
  const UNTILED = new Set(["door", "window"]); // drawn once over a face, not once per unit
  const JITTER_BUCKETS = 5;

  // Building parts take their colour's jitter (VIZ.look.jitter, 1 +- JITTER) in JITTER_BUCKETS
  // steps: the step of a jitter factor, and the factor of a step.
  const JITTER = VIZ.look.JITTER;
  const jitterStep = (factor) => Math.round(((factor - (1 - JITTER)) / (2 * JITTER)) * (JITTER_BUCKETS - 1));
  const stepFactor = (step) => 1 - JITTER + (2 * JITTER * step) / (JITTER_BUCKETS - 1);

  // A detailed door on the -x face at x = f (z = 0): a frame, a panel in front of it and a knob.
  function doorSet(p, f, w, h, y0 = 0) {
    return [
      [p.trim, 0.16, h + 0.2, w + 0.2, f - 0.02, y0 + (h + 0.2) / 2, 0, "doorframe"],
      [p.door, 0.12, h, w, f - 0.1, y0 + h / 2, 0],
      ["knob", 0.1, 0.12, 0.12, f - 0.19, y0 + h / 2, w / 2 - 0.16],
    ];
  }

  // Front windows (on the -x face at x = f) at z = +-dz, and side windows (on the +-z faces at
  // z = +-fz) at x = cx; a window is [role, sx, sy, sz, cx, cy, cz] with sx or sz its thin side.
  function frontWindows(p, f, y, size, dz) {
    return [-1, 1].map((s) => [p.window, 0.1, size[1], size[0], f - 0.03, y, s * dz]);
  }
  function sideWindows(p, cx, y, size, fz) {
    return [-1, 1].map((s) => [p.window, size[0], size[1], 0.1, cx, y, s * (fz + 0.03)]);
  }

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
        [p.trim, 0.5, 1.4, 0.5, D / 4, 3.4, W / 4, "chimney"],
        ...doorSet(p, -D / 2, 0.76, 1.4),
        ...frontWindows(p, -D / 2, 1.4, [0.7, 0.7], Math.max(W / 3, 1.0)),
        ...sideWindows(p, 0, 1.4, [0.7, 0.7], W / 2),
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
      parts.push([p.roof, 1.2, 0.4, 1.2, D / 2 - 0.9, 6.7, W / 2 - 0.9, "chimney"]);
      parts.push(...doorSet(p, -D / 2, 2.0, 2.2));
      parts.push([p.roof, 0.12, 0.5, W - 1.0, -D / 2 - 0.02, 2.55, 0]);
      parts.push(...frontWindows(p, -D / 2, 1.7, [0.8, 0.8], Math.max(W / 2 - 0.6, 1.8)));
      parts.push(...sideWindows(p, -D / 4, 1.8, [0.9, 0.8], W / 2));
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
      parts.push(...doorSet(p, front, 1.2, 1.8, 0.8)); // on the plinth, 0.8 up
      parts.push(...frontWindows(p, front, 2.1, [0.8, 1.2], 1.6));
      parts.push(...sideWindows(p, 0.6, 2.1, [0.8, 1.2], (W - 1.0) / 2));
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
      parts.push(...doorSet(p, 0.2 - D / 2, 0.9, 1.6));
      parts.push(...frontWindows(p, 0.2 - D / 2, 1.3, [1.0, 0.9], 1.3));
      parts.push(...sideWindows(p, 0.2, 1.4, [1.0, 0.9], W / 2));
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
      // a back wall behind the open front, with the door and two windows facing the square
      const wallX = D / 2 - 0.4;
      parts.push([p.main, 0.3, 2.3, W - 0.8, wallX, 1.45, 0]);
      parts.push(...doorSet(p, wallX - 0.15, 1.0, 1.6));
      parts.push(...frontWindows(p, wallX - 0.15, 1.6, [0.8, 0.8], 1.5));
      return parts;
    },
  };

  // One building per location. A location of a kind this viewer does not know, or without a
  // finite position, angle and positive width and depth, is skipped: nothing is drawn at a
  // made-up size or place. Every building's parts are merged, in world space, into one mesh per
  // texture for the whole island (each part's colour, with its jitter step, in the vertex colours),
  // and every window into one mesh with the glowing material all windows share: the buildings cost
  // a handful of draw calls (one per texture, at most 6, plus the windows) however many there are.
  // Group "buildings" holds them; its userData.places has a record per building: {id, kind, x, z,
  // angle, main (its main part's texture), parts (texture -> [first triangle, triangles, first
  // vertex] in that mesh), windowRange, windows and door (boxes [x0, y0, z0, x1, y1, z1] in the
  // building's frame), boxes (every part's box there), triangles}. Each merged mesh's
  // userData.placeStarts / placeIds map a triangle to its building (VIZ.buildingAt).
  function buildBuildings(root, layout, partColour, partMaterial, partGeometry, windowMaterial) {
    const built = {}; // kind -> {id, colour, triangles}: the first building of each kind
    const places = {};
    const smokeSources = []; // world positions of the chimney tops
    const byTexture = new Map(); // texture -> the parts of every building that use it
    const windows = [];
    const frame = new THREE.Object3D();
    const locations = isObject(layout.locations) ? layout.locations : {};
    for (const id of Object.keys(locations).sort()) {
      const loc = locations[id];
      if (!isObject(loc) || !finite(loc.x) || !finite(loc.z) || !finite(loc.angle)) continue;
      if (!positive(loc.w) || !positive(loc.d)) continue;
      const kind = loc.kind;
      if (typeof kind !== "string" || !Object.hasOwn(BUILDERS, kind) || !Object.hasOwn(PALETTES, kind)) continue;
      const palette = PALETTES[kind];
      // the building's frame: +x away from the island's centre (rotation.y = -angle)
      frame.position.set(loc.x, 0, loc.z);
      frame.rotation.set(0, -THREE.MathUtils.degToRad(loc.angle), 0);
      frame.updateMatrix();
      const matrix = frame.matrix.clone();
      const place = { id, kind, x: loc.x, z: loc.z, angle: loc.angle, main: null, parts: {}, windowRange: null, windows: [], door: null, boxes: [], triangles: 0 };
      for (const [role, sx, sy, sz, cx, cy, cz, tag] of BUILDERS[kind](loc.w, loc.d, ROLES)) {
        const box = [cx - sx / 2, cy - sy / 2, cz - sz / 2, cx + sx / 2, cy + sy / 2, cz + sz / 2];
        if (tag === "doorframe") place.door = box.slice();
        if (tag === "chimney") smokeSources.push(new THREE.Vector3(cx, cy + sy / 2, cz).applyMatrix4(matrix));
        if (role === "window") {
          windows.push({ geometry: new THREE.BoxGeometry(sx, sy, sz), at: [cx, cy, cz], matrix, place });
          place.windows.push(box);
          continue;
        }
        place.boxes.push(box);
        const texture = role === "main" ? MAIN_TEXTURE[kind] : ROLE_TEXTURE[role];
        if (role === "main" && place.main === null) place.main = texture;
        const colour = role === "awning" ? AWNING_COLOUR : role === "knob" ? KNOB_COLOUR : palette[role];
        // a seeded lightness per part, in a few steps (as when each step had a material of its own)
        const bucket = jitterStep(VIZ.look.jitter(loc.x + cx, cy, loc.z + cz));
        if (!byTexture.has(texture)) byTexture.set(texture, []);
        byTexture.get(texture).push({ geometry: partGeometry(sx, sy, sz, !UNTILED.has(texture)), at: [cx, cy, cz], colour: partColour(colour, bucket), matrix, place });
      }
      places[id] = place;
      if (!built[kind]) built[kind] = { id, colour: palette.main, place };
    }
    const group = new THREE.Group();
    group.name = "buildings";
    group.userData.places = places;
    // A merged mesh of `parts` (in building order); `range(place, first, triangles, vertex)` records
    // where a building's parts landed in it.
    const merged = (name, parts, material, range) => {
      const mesh = new THREE.Mesh(mergeParts(parts), material);
      mesh.name = name;
      const starts = [];
      const ids = [];
      let tri = 0;
      let vertex = 0;
      for (let k = 0; k < parts.length; ) {
        const place = parts[k].place;
        const first = tri;
        const firstVertex = vertex;
        for (; k < parts.length && parts[k].place === place; k++) {
          tri += parts[k].geometry.index.count / 3;
          vertex += parts[k].geometry.attributes.position.count;
        }
        starts.push(first);
        ids.push(place.id);
        range(place, first, tri - first, firstVertex);
        place.triangles += tri - first;
      }
      mesh.userData.placeStarts = starts;
      mesh.userData.placeIds = ids;
      group.add(mesh);
      return mesh;
    };
    for (const [texture, parts] of byTexture) {
      // every part casts and receives shadows
      const mesh = merged("buildings:" + texture, parts, partMaterial(texture), (place, first, n, vertex) => {
        place.parts[texture] = [first, n, vertex];
      });
      mesh.castShadow = mesh.receiveShadow = true;
    }
    if (windows.length) {
      const mesh = merged("windows", windows, windowMaterial, (place, first, n) => {
        place.windowRange = [first, n];
      });
      mesh.receiveShadow = true;
      for (const w of windows) w.geometry.dispose();
    }
    root.add(group);
    for (const b of Object.values(built)) b.triangles = b.place.triangles;
    return { built, smokeSources, group };
  }

  // The id of the building a raycast hit on a merged building mesh landed on, or null (a hit on
  // anything else). The building whose first triangle is the last at or before the hit's.
  VIZ.buildingAt = function (hit) {
    const data = hit && hit.object && hit.object.userData;
    if (!data || !Array.isArray(data.placeStarts) || !finite(hit.faceIndex)) return null;
    const starts = data.placeStarts;
    let lo = 0;
    let hi = starts.length - 1;
    if (hi < 0 || hit.faceIndex < starts[0]) return null;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (starts[mid] <= hit.faceIndex) lo = mid;
      else hi = mid - 1;
    }
    return data.placeIds[lo];
  };

  // Indexed geometries (boxes), each moved by `at` = [x, y, z] and then, when it has one, by its
  // `matrix` (a building's frame: normals turned with it), merged into one geometry: position,
  // normal, uv, index, and a vertex colour when every part has a `colour` (a THREE.Color). Only
  // core three: no BufferGeometryUtils.
  function mergeParts(parts) {
    let vertices = 0;
    let indices = 0;
    for (const { geometry } of parts) {
      vertices += geometry.attributes.position.count;
      indices += geometry.index.count;
    }
    const position = new Float32Array(vertices * 3);
    const normal = new Float32Array(vertices * 3);
    const uv = new Float32Array(vertices * 2);
    const coloured = parts.length > 0 && parts.every((p) => p.colour);
    const color = coloured ? new Float32Array(vertices * 3) : null;
    const index = new Uint32Array(indices);
    const p = new THREE.Vector3();
    const turn = new THREE.Matrix3();
    let v = 0;
    let n = 0;
    for (const { geometry, at, colour, matrix } of parts) {
      const pos = geometry.attributes.position;
      const nor = geometry.attributes.normal;
      if (matrix) turn.getNormalMatrix(matrix);
      for (let i = 0; i < pos.count; i++) {
        p.set(pos.getX(i) + at[0], pos.getY(i) + at[1], pos.getZ(i) + at[2]);
        if (matrix) p.applyMatrix4(matrix);
        position.set([p.x, p.y, p.z], (v + i) * 3);
        p.set(nor.getX(i), nor.getY(i), nor.getZ(i));
        if (matrix) p.applyMatrix3(turn).normalize();
        normal.set([p.x, p.y, p.z], (v + i) * 3);
        if (color) color.set([colour.r, colour.g, colour.b], (v + i) * 3);
      }
      uv.set(geometry.attributes.uv.array, v * 2);
      for (const i of geometry.index.array) index[n++] = v + i;
      v += pos.count;
    }
    const merged = new THREE.BufferGeometry();
    merged.setAttribute("position", new THREE.BufferAttribute(position, 3));
    merged.setAttribute("normal", new THREE.BufferAttribute(normal, 3));
    merged.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
    if (color) merged.setAttribute("color", new THREE.BufferAttribute(color, 3));
    merged.setIndex(new THREE.BufferAttribute(index, 1));
    return merged;
  }

  // --- night lights and chimney smoke --------------------------------------------------------
  // Windows and lamp heads glow with 0.9 x (1 - daylight) and the smoke shows when daylight < 0.35:
  // VIZ.setSky calls VIZ.setNightLights with the hour. The state is that of the island built last.

  const night = { daylight: 1, glows: new Set(), smoke: null, lamp: null };
  let liveIsland = null; // the island built last (buildIsland): {buildings group, materials}

  function applyNight() {
    for (const m of night.glows) m.emissiveIntensity = 0.9 * (1 - night.daylight);
    if (night.smoke) night.smoke.mesh.visible = night.daylight < 0.35;
  }

  VIZ.setNightLights = function (hour) {
    const h = finite(hour) ? ((hour % 24) + 24) % 24 : 12;
    night.daylight = VIZ.daylight(h);
    applyNight();
  };

  // The glow of the windows and the lamps, and whether the smoke shows, for the tests.
  VIZ.nightLights = () => ({
    daylight: night.daylight,
    glows: [...night.glows].map((m) => m.emissiveIntensity),
    smoke: night.smoke ? night.smoke.mesh.visible && night.smoke.group.visible : false,
  });

  const PUFFS = 4; // per chimney
  const SMOKE_RISE = 3;
  const SMOKE_PERIOD = 7.5; // playback time units for a puff to rise and fade

  // Four grey puffs per chimney in one InstancedMesh: seeded by the chimney's place, positioned
  // from the playback time alone. They rise 0-3 units, drift, swell from 0.3 to 0.6 and fade
  // into the sky colour (tint()). Hidden puffs skip the work; sync() catches up before a frame
  // (three uploads the matrices before onBeforeRender runs, as for the clouds).
  function makeSmoke(sources) {
    const count = sources.length * PUFFS;
    const material = new THREE.MeshLambertMaterial({ color: 0xffffff, map: VIZ.look.texture("plaster"), transparent: true, opacity: 0.8, depthWrite: false });
    const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), material, Math.max(count, 1));
    mesh.count = count;
    mesh.name = "smoke-puffs";
    mesh.frustumCulled = false;
    mesh.raycast = noRaycast;
    mesh.castShadow = mesh.receiveShadow = false;
    const group = new THREE.Group();
    group.name = "smoke";
    group.add(mesh);
    const seeds = sources.map((v) => cellHash(Math.round(v.x * 10) + 17, Math.round(v.z * 10) - 29));
    // [x, y, z, size, shade] of every puff at a time
    const positions = (time) => {
      const out = [];
      sources.forEach((v, c) => {
        for (let k = 0; k < PUFFS; k++) {
          const t = time / SMOKE_PERIOD + k / PUFFS + seeds[c];
          const phase = t - Math.floor(t);
          const sway = Math.sin(2 * Math.PI * (phase + seeds[c])) * 0.25;
          // swells 0.3 -> 0.6, then shrinks away over the last 10% of the cycle so the wrap does not pop
          const size = (0.3 + 0.3 * phase) * Math.min(1, (1 - phase) * 10);
          out.push([v.x + sway + 0.6 * phase, v.y + 0.2 + SMOKE_RISE * phase, v.z + 0.3 * phase, size, phase]);
        }
      });
      return out;
    };
    const m = new THREE.Matrix4();
    const scale = new THREE.Vector3();
    const place = new THREE.Vector3();
    const none = new THREE.Quaternion();
    const colour = new THREE.Color();
    const fade = new THREE.Color(VIZ.SKY_DAY); // until tint() gives it the hour's horizon
    let applied = null;
    let wanted = 0;
    const apply = (time) => {
      applied = time;
      positions(time).forEach(([x, y, z, size, phase], i) => {
        mesh.setMatrixAt(i, m.compose(place.set(x, y, z), none, scale.set(size, size, size)));
        mesh.setColorAt(i, colour.setScalar(0.85).lerp(fade, Math.min(1, Math.max(phase * phase, (phase - 0.9) * 10)))); // light grey, fading into the sky
      });
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    };
    const shown = () => mesh.visible && group.visible;
    const update = (time) => {
      wanted = time;
      if (shown() && count > 0) apply(time);
    };
    const sync = () => {
      if (shown() && count > 0 && applied !== wanted) apply(wanted);
    };
    // The colour the puffs fade into (the sky's horizon); they are redrawn at the next sync().
    const tint = (hex) => {
      fade.setHex(hex);
      applied = null;
    };
    if (count > 0) apply(0);
    return { group, mesh, positions, update, sync, tint, count };
  }

  // --- yard props: fences, flower beds, lamp posts ------------------------------------------
  // VIZ.placeProps(layout, clearPoints) -> Group. Seeded from the layout alone. A prop is never on
  // a path or square cell, within 1.0 of a clear point (agents' slots), in the 2-deep strip in
  // front of a door, over another building, a tree or the sand rim. All of it raycast-disabled.

  const FLOWER_COLOURS = [0xe86a92, 0xf2c94c, 0xf4f0e6, 0xd9453b, 0x9a6bd1];
  // Half the width of the strip kept clear in front of a kind's door, and where its door face is
  // (x in the building's frame) for the flower beds that stand beside it.
  const ENTRY_HALF = { home: 0.9, workplace: 1.6, civic: 1.1, commercial: 1.0, group_venue: 1.6 };
  const BED_FACE = { home: (w, d) => -(d - 0.6) / 2, commercial: (w, d) => 0.2 - (d - 0.8) / 2 };
  const LAMP_EVERY = 8;
  const LAMP_SPACING = 6; // a path lamp stands at least this far from every other lamp: street lighting, not a fence of posts
  const CLEAR_RADIUS = 1.0;
  const BED_CLEAR = 0.45; // a flower bed's box stays this far from a slot point: half the sprite's width
  const LAMP_CLEAR = 2.2; // a lamp stands this far from every slot point: its head would cover an agent's torso and name plate
  const LAMP_DOOR = 3.0; // and this far from the door of a place that has slots
  const LAMP_MARGIN = 1.4; // a lamp stands this far outside any building's footprint (awnings reach 0.6, the head is 0.36 wide)
  const CORNER_SPOTS = [0.6, 1.0, 1.4, 1.8, 2.2, 2.6]
    .flatMap((ox) => [0.6, 1.0, 1.4, 1.8, 2.2, 2.6].map((oz) => [ox, oz]))
    .sort((p, q) => p[0] * p[0] + p[1] * p[1] - (q[0] * q[0] + q[1] * q[1]) || p[0] - q[0]);

  // One live props group per build: placing again replaces the night-light registry's lamp material,
  // so an older group's lamp heads stop glowing (the app places once, after the slots are known).
  // `slotted` lists the ids of the places that have agent slots (their doors keep lamps away); left out,
  // every place counts.
  VIZ.placeProps = function (layout, clearPoints, slotted) {
    const lay = isObject(layout) ? layout : {};
    const radius = positive(lay.radius) ? lay.radius : 0;
    const group = new THREE.Group();
    group.name = "props";
    const quat = new THREE.Quaternion();
    const up = new THREE.Vector3(0, 1, 0);
    const m = new THREE.Matrix4();
    const place = new THREE.Vector3();
    const scale = new THREE.Vector3();

    // The things a prop must keep off.
    const square = squareOf(lay);
    const pathSet = new Set(pathCells(lay).map(([x, z]) => x + "," + z));
    const clear = bucketPoints(clearPoints); // 1 x 1 buckets of the clear points
    const trees = (Array.isArray(lay.trees) ? lay.trees : []).filter(point);
    const places = []; // the valid locations: {id, loc, cos, sin, door frame}
    const locations = isObject(lay.locations) ? lay.locations : {};
    for (const id of Object.keys(locations).sort()) {
      const loc = locations[id];
      if (!isObject(loc) || !finite(loc.x) || !finite(loc.z) || !finite(loc.angle) || !positive(loc.w) || !positive(loc.d)) continue;
      if (typeof loc.kind !== "string" || !Object.hasOwn(BUILDERS, loc.kind)) continue;
      const a = THREE.MathUtils.degToRad(loc.angle);
      const cos = Math.cos(a);
      const sin = Math.sin(a);
      // the door (world) and the unit normal pointing out of it (toward the island's centre)
      const door = Array.isArray(loc.door) && point(loc.door) ? loc.door : [loc.x - cos * (loc.d / 2), loc.z - sin * (loc.d / 2)];
      places.push({ id, loc, cos, sin, door, nx: -cos, nz: -sin, half: ENTRY_HALF[loc.kind] });
    }

    // building frame <-> world: +x of the frame points away from the centre (rotation.y = -angle)
    const toWorld = (pl, lx, lz) => [pl.loc.x + lx * pl.cos - lz * pl.sin, pl.loc.z + lx * pl.sin + lz * pl.cos];
    const toLocal = (pl, x, z) => [(x - pl.loc.x) * pl.cos + (z - pl.loc.z) * pl.sin, -(x - pl.loc.x) * pl.sin + (z - pl.loc.z) * pl.cos];

    // Is (x, z) a bad spot for a prop? `own` is a place whose footprint does not count; `clearR` is
    // the distance kept from agent slots and `margin` the distance kept from other buildings.
    function blocked(x, z, own, clearR = CLEAR_RADIUS + 0.05, margin = 0.3) {
      if (!finite(x) || !finite(z) || Math.hypot(x, z) > radius - 3.2) return true;
      const cx = Math.round(x);
      const cz = Math.round(z);
      for (let dx = -1; dx <= 1; dx++) {
        for (let dz = -1; dz <= 1; dz++) {
          if (pathSet.has(cx + dx + "," + (cz + dz)) && Math.abs(cx + dx - x) < 0.75 && Math.abs(cz + dz - z) < 0.75) return true;
        }
      }
      if (square && Math.max(Math.abs(x - square.x), Math.abs(z - square.z)) <= square.size / 2 + 0.5) return true;
      const reach = Math.ceil(clearR);
      for (let dx = -reach; dx <= reach; dx++) {
        for (let dz = -reach; dz <= reach; dz++) {
          const list = clear.get(Math.floor(x) + dx + "," + (Math.floor(z) + dz));
          if (list && list.some((c) => Math.hypot(c[0] - x, c[1] - z) < clearR)) return true;
        }
      }
      for (const [tx, tz] of trees) if (Math.hypot(tx - x, tz - z) < 0.9) return true;
      for (const pl of places) {
        const u = (x - pl.door[0]) * pl.nx + (z - pl.door[1]) * pl.nz; // in front of the door
        const v = -(x - pl.door[0]) * pl.nz + (z - pl.door[1]) * pl.nx; // along the facade
        if (u > -0.6 && u < 2.4 && Math.abs(v) < pl.half) return true;
        if (pl === own) continue;
        const [lx, lz] = toLocal(pl, x, z);
        if (Math.abs(lx) < pl.loc.d / 2 + margin && Math.abs(lz) < pl.loc.w / 2 + margin) return true;
      }
      return false;
    }

    // Fences: boards and posts round the three sides of each home's yard that face away from the door.
    const boards = [];
    const posts = [];
    for (const pl of places) {
      if (pl.loc.kind !== "home") continue;
      const { d, w } = pl.loc;
      const x0 = -d / 2 + 0.3; // the yard starts at the front face and has no fence there: the gate is open
      const x1 = d / 2 + 1.0;
      const z1 = w / 2 + 1.0;
      const side = (ax, az, bx, bz, alongX) => {
        const n = Math.max(1, Math.round(Math.hypot(bx - ax, bz - az)));
        for (let i = 0; i <= n; i++) {
          const lx = ax + ((bx - ax) * i) / n;
          const lz = az + ((bz - az) * i) / n;
          const [x, z] = toWorld(pl, lx, lz);
          if (!blocked(x, z, pl)) posts.push({ x, z, angle: pl.loc.angle, colour: 0x8a6238, jitter: VIZ.look.jitter(x, 0.3, z) });
          if (i < n) {
            const [mx, mz] = toWorld(pl, (lx + ax + ((bx - ax) * (i + 1)) / n) / 2, (lz + az + ((bz - az) * (i + 1)) / n) / 2);
            if (!blocked(mx, mz, pl)) boards.push({ x: mx, z: mz, angle: pl.loc.angle, alongX, len: Math.hypot(bx - ax, bz - az) / n, colour: 0xb88b53, jitter: VIZ.look.jitter(mx, 0.4, mz) });
          }
        }
      };
      side(x0, -z1, x1, -z1, true);
      side(x1, -z1, x1, z1, false);
      side(x1, z1, x0, z1, true);
    }

    // Flower beds: a soil bed beside the door of each home and shop, with seeded flowers. Tried in
    // order: a 1 x 2 bed on either side of the door at three offsets along the facade; then,
    // where agent slots crowd the door, a 1 x 1 bed at four. Either way the bed's box keeps at least
    // BED_CLEAR (half a sprite's width) from every slot point, so no agent stands on a bed. A
    // building where nothing fits gets no bed, the same way on every run.
    const soil = [];
    const flowers = [];
    // Is the bed box (1 deep, `len` along the facade, centred at (lx, lz) in the building's frame)
    // at least BED_CLEAR from every clear point? Distance from the point to the box, not the centre.
    const bedClear = (pl, lx, lz, len) => {
      const reach = Math.hypot(0.5, len / 2) + BED_CLEAR;
      const [cx, cz] = toWorld(pl, lx, lz);
      for (let dx = -2; dx <= 2; dx++) {
        for (let dz = -2; dz <= 2; dz++) {
          for (const c of clear.get(Math.floor(cx) + dx + "," + (Math.floor(cz) + dz)) || []) {
            if (Math.hypot(c[0] - cx, c[1] - cz) > reach) continue;
            const [px, pz] = toLocal(pl, c[0], c[1]);
            if (Math.hypot(Math.max(Math.abs(px - lx) - 0.5, 0), Math.max(Math.abs(pz - lz) - len / 2, 0)) < BED_CLEAR) return false;
          }
        }
      }
      return true;
    };
    const BED_TRIES = [
      { len: 2, offsets: [1.0, 1.3, 1.6] },
      { len: 1, offsets: [0.5, 0.9, 1.3, 1.7] },
    ];
    for (const pl of places) {
      const face = BED_FACE[pl.loc.kind];
      if (!face) continue;
      const lx = face(pl.loc.w, pl.loc.d) - 0.55;
      const first = cellHash(Math.round(pl.loc.x * 4), Math.round(pl.loc.z * 4)) < 0.5 ? -1 : 1;
      let bed = null;
      for (const { len, offsets } of BED_TRIES) {
        for (const off of offsets) {
          for (const sgn of [first, -first]) {
            const lz = sgn * (pl.half + 0.2 + off);
            const samples = len === 2 ? [-0.9, 0, 0.9] : [0];
            if (samples.some((e) => blocked(...toWorld(pl, lx, lz + e), pl, 0)) || !bedClear(pl, lx, lz, len)) continue;
            bed = { len, lz };
            break;
          }
          if (bed) break;
        }
        if (bed) break;
      }
      if (!bed) continue;
      const { len, lz } = bed;
      const [x, z] = toWorld(pl, lx, lz);
      soil.push({ x, z, len, angle: pl.loc.angle, colour: 0x6b4a2e, jitter: VIZ.look.jitter(x, 0.05, z) });
      for (let i = 0; i < 2; i++) {
        for (let j = 0; j < len * 2; j++) {
          const hv = cellHash(Math.round(x * 8) + i * 5 + 3, Math.round(z * 8) + j * 7 + 1);
          if (hv < 0.2) continue;
          const [fx2, fz2] = toWorld(pl, lx - 0.25 + 0.5 * i + (hv - 0.6) * 0.2, lz - len / 2 + 0.25 + 0.5 * j + (cellHash(j + 11, Math.round(x * 8) + i) - 0.5) * 0.2);
          const pick = cellHash(Math.round(fx2 * 8), Math.round(fz2 * 8) + 41);
          flowers.push({ x: fx2, z: fz2, angle: pl.loc.angle, size: 0.2 + 0.08 * hv, colour: FLOWER_COLOURS[Math.min(Math.floor(pick * FLOWER_COLOURS.length), FLOWER_COLOURS.length - 1)] });
        }
      }
    }

    // Lamp posts: one at each corner of the square, then every 8th path cell (beside the path). A lamp
    // keeps LAMP_CLEAR from every slot point (its head would cover agents from the oblique camera) and,
    // on a path, LAMP_DOOR from the door of any place with slots and LAMP_SPACING from every lamp
    // already placed (where paths meet, as round the square, their lamps would crowd). A blocked
    // candidate slides along the path (one cell either way, then two) before it is dropped.
    // On a small island every path is short and its one candidate can fall within LAMP_SPACING of a
    // corner lamp at every slide: when the spacing alone would leave the island with no path lamp,
    // the first spot it turned down (in path order) is placed after all, so a town of one or two
    // households keeps a path lamp. Only an island where no spot passes the other rules (no paths,
    // as with no places at all, or every spot blocked) keeps just the corner lamps.
    // The placed lamps sit in LAMP_SPACING x LAMP_SPACING buckets: the spacing check reads the 3 x 3
    // buckets around a spot, not every lamp, so a big island's lamps cost linear time.
    const doors = places.filter((pl) => slotted === undefined || (slotted !== null && typeof slotted[Symbol.iterator] === "function" && new Set(slotted).has(pl.id))).map((pl) => pl.door);
    const lamps = [];
    const lampGrid = new Map(); // "floor(x / LAMP_SPACING),floor(z / LAMP_SPACING)" -> the lamps there
    const cellOf = (v) => Math.floor(v / LAMP_SPACING);
    const addLamp = (x, z) => {
      lamps.push([x, z]);
      const key = cellOf(x) + "," + cellOf(z);
      if (!lampGrid.has(key)) lampGrid.set(key, []);
      lampGrid.get(key).push([x, z]);
    };
    const crowds = (x, z) => {
      const cx = cellOf(x);
      const cz = cellOf(z);
      for (let dx = -1; dx <= 1; dx++) {
        for (let dz = -1; dz <= 1; dz++) {
          const list = lampGrid.get(cx + dx + "," + (cz + dz));
          if (list && list.some((l) => Math.hypot(l[0] - x, l[1] - z) < LAMP_SPACING)) return true;
        }
      }
      return false;
    };
    let firstSpaced = null; // the first spot turned down for its spacing alone
    let lampCandidates = 0;
    let pathLamps = 0;
    let slidLamps = 0;
    let spacedLamps = 0; // path candidates dropped (after sliding) for standing within LAMP_SPACING of a lamp
    // The square's corner lamps first: the path lamps keep their spacing from them too.
    if (square) {
      const h = square.size / 2;
      for (const sx of [-1, 1]) {
        for (const sz of [-1, 1]) {
          // the nearest free spot to the corner outside the square (a path may leave through it)
          const spot = CORNER_SPOTS.find(([ox, oz]) => !blocked(square.x + sx * (h + ox), square.z + sz * (h + oz), null, LAMP_CLEAR, LAMP_MARGIN));
          if (spot) addLamp(square.x + sx * (h + spot[0]), square.z + sz * (h + spot[1]));
        }
      }
    }
    for (const line of pathLines(lay)) {
      const cells = line.filter(([x, z]) => !(square && Math.max(Math.abs(x - square.x), Math.abs(z - square.z)) <= square.size / 2) && Math.hypot(x, z) <= radius - 1);
      for (let i0 = LAMP_EVERY / 2; i0 < cells.length; i0 += LAMP_EVERY) {
        lampCandidates++;
        let found = false;
        let crowded = false;
        for (const shift of [0, -1, 1, -2, 2]) {
          const i = i0 + shift;
          if (i < 0 || i >= cells.length) continue;
          const [x, z] = cells[i];
          const [px, pz] = cells[Math.max(i - 1, 0)];
          const [qx, qz] = cells[Math.min(i + 1, cells.length - 1)];
          const len = Math.hypot(qx - px, qz - pz) || 1;
          const nx = -(qz - pz) / len;
          const nz = (qx - px) / len;
          const flip = cellHash(x + 5, z + 3) < 0.5 ? 1 : -1;
          for (const sgn of [flip, -flip]) {
            const lx = x + sgn * nx * 1.3;
            const lz = z + sgn * nz * 1.3;
            // the spacing first (cheap): a crowded spot only needs the other rules while it could
            // still mark this candidate as spaced out, or be the island's fallback lamp
            const near = crowds(lx, lz);
            if (near && crowded && firstSpaced) continue;
            if (blocked(lx, lz, null, LAMP_CLEAR, LAMP_MARGIN) || doors.some((d) => Math.hypot(d[0] - lx, d[1] - lz) < LAMP_DOOR)) continue;
            if (near) {
              crowded = true;
              if (!firstSpaced) firstSpaced = { at: [lx, lz], slid: shift !== 0 };
              continue;
            }
            addLamp(lx, lz);
            pathLamps++;
            if (shift !== 0) slidLamps++;
            found = true;
            break;
          }
          if (found) break;
        }
        if (!found && crowded) spacedLamps++;
      }
    }
    const fallbackLamp = pathLamps === 0 && firstSpaced !== null;
    if (fallbackLamp) {
      addLamp(firstSpaced.at[0], firstSpaced.at[1]);
      pathLamps++;
      spacedLamps--;
      if (firstSpaced.slid) slidLamps++;
    }

    // Meshes: one InstancedMesh per prop part; none can be picked.
    const cube = new THREE.BoxGeometry(1, 1, 1);
    const lit = (colour, map) => new THREE.MeshLambertMaterial({ color: colour, map: map || null });
    const spin = (angle) => quat.setFromAxisAngle(up, -THREE.MathUtils.degToRad(angle));
    const add = (name, material, cells, fn) => {
      const mesh = instanced(cube, material, cells, (c, mat) => fn(c, mat));
      mesh.name = name;
      mesh.raycast = noRaycast;
      mesh.castShadow = false;
      mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      group.add(mesh);
      return mesh;
    };
    const plank = VIZ.look.texture("plank");
    add("fence", lit(0xffffff, plank), boards, (c, mat) => {
      mat.compose(place.set(c.x, 0.3, c.z), spin(c.angle), scale.set(c.alongX ? c.len * 0.94 : 0.16, 0.5, c.alongX ? 0.16 : c.len * 0.94));
    });
    add("fence-posts", lit(0xffffff, plank), posts, (c, mat) => {
      mat.compose(place.set(c.x, 0.4, c.z), spin(c.angle), scale.set(0.2, 0.8, 0.2));
    });
    add("soil", lit(0xffffff, VIZ.look.texture("path")), soil, (c, mat) => {
      mat.compose(place.set(c.x, 0.09, c.z), spin(c.angle), scale.set(1.0, 0.18, c.len));
    });
    add("flowers", lit(0xffffff), flowers, (c, mat) => {
      mat.compose(place.set(c.x, 0.18 + c.size / 2, c.z), spin(c.angle), scale.set(c.size, c.size, c.size));
    });
    const lampCells = lamps.map(([x, z]) => ({ x, z, colour: 0x4a4038 }));
    add("lamp-posts", lit(0xffffff, plank), lampCells, (c, mat) => {
      mat.compose(place.set(c.x, 1.1, c.z), quat.identity(), scale.set(0.14, 2.2, 0.14));
    });
    const lampMaterial = new THREE.MeshLambertMaterial({ color: 0xfff0c0, emissive: LAMP_GLOW, emissiveIntensity: 0 });
    const heads = add("lamp-heads", lampMaterial, lamps.map(([x, z]) => ({ x, z })), (c, mat) => {
      mat.compose(place.set(c.x, 2.4, c.z), quat.identity(), scale.set(0.36, 0.36, 0.36));
    });
    if (night.lamp) night.glows.delete(night.lamp); // placing twice keeps one lamp material
    night.lamp = lampMaterial;
    night.glows.add(lampMaterial);
    applyNight();
    group.userData = { fences: boards.length, posts: posts.length, beds: soil.length, flowers: flowers.length, lamps: lamps.map((l) => l.slice()), pathLamps, lampCandidates, slidLamps, spacedLamps, fallbackLamp, lampMaterial, heads };
    return group;
  };

  // Tree shapes: trunk [width, height]; tiers [centre y, width, height] of leaf blocks; two greens.
  const TREE_SHAPES = {
    round: { trunk: [0.5, 1.6], tiers: [[2.1, 1.9, 1.54], [3.2, 1.1, 1.06]], colours: [0x2f7d3a, 0x3b8f45] },
    conifer: { trunk: [0.4, 1.4], tiers: [[1.6, 1.7, 0.5], [2.2, 1.2, 0.5], [2.8, 0.7, 0.5], [3.25, 0.35, 0.4]], colours: [0x24663a, 0x2b7240] },
    tall: { trunk: [0.4, 2.4], tiers: [[3.0, 1.3, 1.2], [3.95, 0.9, 0.9]], colours: [0x3f8f3a, 0x4a9a3e] },
  };
  const TREE_KINDS = ["round", "conifer", "tall"];

  // The shape of the tree at (x, z): "round" | "conifer" | "tall", seeded by the cell alone.
  VIZ.treeKind = (x, z) => TREE_KINDS[Math.min(Math.floor(cellHash(Math.floor(x) + 211, Math.floor(z) - 97) * 3), 2)];

  // VIZ.groundTops(layout) -> (x, z) -> the height of the ground an agent's blob shadow rests on:
  // grass 0.03, a path tile 0.10, the square 0.14 (so the disc is not hidden under the tile).
  VIZ.groundTops = function (layout) {
    const lay = isObject(layout) ? layout : {};
    const square = squareOf(lay);
    const cells = new Set(pathCells(lay).map(([x, z]) => x + "," + z));
    return (x, z) => {
      if (square && Math.max(Math.abs(x - square.x), Math.abs(z - square.z)) <= square.size / 2) return 0.14;
      return cells.has(Math.round(x) + "," + Math.round(z)) ? 0.1 : 0.03;
    };
  };

  // --- scenery scatter: flowers, grass tufts, rocks -----------------------------------------
  // VIZ.buildScatter(layout, clearPoints, props) -> Group "scatter" (shown from High up). Seeded
  // from the layout alone. Only on grass cells inside radius - 3, at least 2 cells (Chebyshev) from
  // paths, the square, building footprints, trees and every prop (`props`: the group placeProps
  // returned, default the world's), at least 1.0 from every clear point; about 1 per 6 eligible
  // cells, at most SCATTER_MAX. The cells are drawn per row, so a huge island costs about the cap.
  const SCATTER_MAX = 2000;
  const ROCK_SHADES = [0x8d8a84, 0x9a968e, 0x7c7a75];

  VIZ.buildScatter = function (layout, clearPoints, props) {
    const lay = isObject(layout) ? layout : {};
    const radius = positive(lay.radius) ? lay.radius : 0;
    const group = new THREE.Group();
    group.name = "scatter";
    const square = squareOf(lay);
    const pathSet = new Set(pathCells(lay).map(([x, z]) => x + "," + z));
    const treeSet = new Set((Array.isArray(lay.trees) ? lay.trees : []).filter(point).map(([x, z]) => Math.round(x) + "," + Math.round(z)));
    const propSet = new Set();
    const source = props || (world && world.props) || null;
    const m4 = new THREE.Matrix4();
    if (source) {
      for (const mesh of source.children) {
        if (!mesh.isInstancedMesh) continue;
        for (let i = 0; i < mesh.count; i++) {
          mesh.getMatrixAt(i, m4);
          // every cell the instance's box covers (its unit cube, scaled and turned): the bounds of
          // the box on the ground, so a long fence board blocks every cell it passes over
          const e = m4.elements;
          const hx = (Math.abs(e[0]) + Math.abs(e[4]) + Math.abs(e[8])) / 2;
          const hz = (Math.abs(e[2]) + Math.abs(e[6]) + Math.abs(e[10])) / 2;
          for (let cx = Math.round(e[12] - hx); cx <= Math.round(e[12] + hx); cx++) {
            for (let cz = Math.round(e[14] - hz); cz <= Math.round(e[14] + hz); cz++) propSet.add(cx + "," + cz);
          }
        }
      }
    }
    const feet = [];
    const locations = isObject(lay.locations) ? lay.locations : {};
    for (const id of Object.keys(locations).sort()) {
      const loc = locations[id];
      if (!isObject(loc) || !finite(loc.x) || !finite(loc.z) || !finite(loc.angle) || !positive(loc.w) || !positive(loc.d)) continue;
      const a = THREE.MathUtils.degToRad(loc.angle);
      feet.push({ loc, cos: Math.cos(a), sin: Math.sin(a), reach: Math.hypot(loc.w, loc.d) / 2 + 2 });
    }
    const blockedCell = (cx, cz) => {
      const key = cx + "," + cz;
      if (pathSet.has(key) || propSet.has(key) || treeSet.has(key)) return true;
      if (square && Math.max(Math.abs(cx - square.x), Math.abs(cz - square.z)) <= square.size / 2 + 0.5) return true;
      for (const f of feet) {
        if (Math.abs(cx - f.loc.x) > f.reach || Math.abs(cz - f.loc.z) > f.reach) continue;
        const lx = (cx - f.loc.x) * f.cos + (cz - f.loc.z) * f.sin;
        const lz = -(cx - f.loc.x) * f.sin + (cz - f.loc.z) * f.cos;
        if (Math.abs(lx) <= f.loc.d / 2 + 0.5 && Math.abs(lz) <= f.loc.w / 2 + 0.5) return true;
      }
      return false;
    };
    const clear = bucketPoints(clearPoints);
    const nearClear = (x, z) => {
      for (let dx = -1; dx <= 1; dx++) {
        for (let dz = -1; dz <= 1; dz++) {
          const list = clear.get(Math.floor(x) + dx + "," + (Math.floor(z) + dz));
          if (list && list.some((c) => Math.hypot(c[0] - x, c[1] - z) < 1.0)) return true;
        }
      }
      return false;
    };

    // Candidate cells: per row, about 1 in 6 of the grass cells (fewer on a huge island).
    const r = Math.floor(radius);
    const inner = [];
    let total = 0;
    for (let z = -r; z <= r; z++) {
      const w = radius > 3 ? halfWidth(radius - 3, z) : -1;
      inner.push(w);
      if (w >= 0) total += 2 * w + 1;
    }
    const rate = total > 0 ? Math.min(1 / 6, (SCATTER_MAX * 0.8) / total) : 0;
    const seen = new Set();
    let picks = [];
    let candidates = 0; // the cells drawn and checked: the work, about the cap plus a row count
    for (let row = 0; row < inner.length; row++) {
      const w = inner[row];
      if (w < 0) continue;
      const z = row - r;
      const width = 2 * w + 1;
      const k = Math.floor(width * rate + cellHash(z * 7 + 1, 13));
      candidates += k;
      for (let j = 0; j < k; j++) {
        const x = -w + Math.min(Math.floor(cellHash(j * 131 + z, z * 17 + j + 5) * width), width - 1);
        const key = x + "," + z;
        if (seen.has(key)) continue;
        seen.add(key);
        let bad = false;
        for (let dx = -1; dx <= 1 && !bad; dx++) for (let dz = -1; dz <= 1 && !bad; dz++) bad = blockedCell(x + dx, z + dz);
        if (bad) continue;
        const px = x + (cellHash(x * 3 + 1, z * 5 + 2) - 0.5) * 0.6;
        const pz = z + (cellHash(x * 5 + 3, z * 3 + 4) - 0.5) * 0.6;
        if (nearClear(px, pz)) continue;
        picks.push([x, z, px, pz]);
      }
    }
    if (picks.length > SCATTER_MAX) {
      const step = picks.length / SCATTER_MAX;
      picks = Array.from({ length: SCATTER_MAX }, (_, i) => picks[Math.floor(i * step)]);
    }

    const kinds = { flowers: [], "grass-tufts": [], rocks: [] };
    for (const [x, z, px, pz] of picks) {
      const h = cellHash(x * 3 + 7, z * 5 - 11);
      const spin = cellHash(x + 31, z + 17) * Math.PI;
      if (h < 0.4) {
        const pick = cellHash(x * 11 + 5, z * 7 + 3);
        kinds.flowers.push({ x: px, z: pz, spin, colour: FLOWER_COLOURS[Math.min(Math.floor(pick * FLOWER_COLOURS.length), FLOWER_COLOURS.length - 1)] });
      } else if (h < 0.8) {
        kinds["grass-tufts"].push({ x: px, z: pz, spin, colour: cellHash(x + 9, z + 2) < 0.5 ? 0x2a6b34 : 0xb8d95c, jitter: VIZ.look.jitter(x, 0.2, z) });
      } else {
        kinds.rocks.push({ x: px, z: pz, spin, s: 0.8 + 0.5 * cellHash(x - 4, z + 6), colour: ROCK_SHADES[Math.min(Math.floor(cellHash(x + 2, z - 8) * 3), 2)], jitter: VIZ.look.jitter(x, 0.4, z) });
      }
    }
    const up = new THREE.Vector3(0, 1, 0);
    const quat = new THREE.Quaternion();
    const place = new THREE.Vector3();
    const scale = new THREE.Vector3();
    const material = new THREE.MeshLambertMaterial({ color: 0xffffff });
    const box = (w, h, d) => new THREE.BoxGeometry(w, h, d);
    const parts = [
      ["flowers", box(0.22, 0.34, 0.22), 0.17, () => 1],
      ["grass-tufts", box(0.3, 0.2, 0.3), 0.1, () => 1],
      ["rocks", box(0.34, 0.2, 0.28), 0.1, (c) => c.s],
    ];
    let count = 0;
    for (const [name, geometry, lift, size] of parts) {
      const mesh = instanced(geometry, material, kinds[name], (c, mat) => {
        const k = size(c);
        mat.compose(place.set(c.x, lift * k, c.z), quat.setFromAxisAngle(up, c.spin), scale.set(k, k, k));
      });
      mesh.name = name;
      mesh.raycast = noRaycast;
      mesh.castShadow = false;
      mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      count += mesh.count;
      group.add(mesh);
    }
    group.userData = { count, candidates };
    return group;
  };

  // --- ground ------------------------------------------------------------------------------

  const GRASS_SHADES = [0x6fb04f, 0x67a649, 0x77b957];
  const SOIL_COLOUR = 0x8f6b46; // the earth under the grass band on the grass cells' sides
  const SAND_SHADES = [0xe6d49c, 0xdcc88d];
  const SHADE_TILE = 64; // cells per repeat of the terrain texture (64 x 16 = 1024 texels square)

  // Largest |x| with x*x + z*z <= r*r (integers), or -1 when row z is outside the disk.
  function halfWidth(r, z) {
    const v = r * r - z * z;
    return r < 0 || v < 0 ? -1 : Math.floor(Math.sqrt(v) + 1e-9);
  }

  VIZ.terrainShades = { grass: GRASS_SHADES, sand: SAND_SHADES, soil: SOIL_COLOUR };

  // One mesh of boxes ("slabs") [x0, x1, z]: cells x0..x1 of row z, from `bottom` to `top`.
  // The top and the +x/-x ends are drawn, and the +z/-z sides only where no cell of the same mesh
  // borders them (an interior side is never seen); the bottom is under water; texture coordinates are
  // world units / SHADE_TILE, so one cell is one 16 x 16 block. With `side` ({name, soil}) the sides
  // have a texture of their own (the mesh then has two groups: the tops, then the sides).
  function slabMesh(slabs, top, bottom, shades, name, side) {
    const pos = [];
    const nor = [];
    const uv = [];
    const topIdx = [];
    const sideIdx = [];
    const t = SHADE_TILE;
    function quad(corners, normal, uvs) {
      const idx = normal[1] === 1 ? topIdx : sideIdx;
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
    // The cells of each row, to leave out the walls between neighbouring rows: such a wall is inside
    // the solid, never seen, yet a software renderer shades it once per row it overlaps on screen.
    const rows = new Map();
    for (const [x0, x1, z] of slabs) {
      if (!rows.has(z)) rows.set(z, []);
      rows.get(z).push([x0, x1]);
    }
    // The parts of x0..x1 not covered by the slabs of row `z`, as [from, to] cell ranges.
    function uncovered(x0, x1, z) {
      let open = [[x0, x1]];
      for (const [c0, c1] of rows.get(z) || []) {
        open = open.flatMap(([a, b]) => (c1 < a || c0 > b ? [[a, b]] : [...(a < c0 ? [[a, c0 - 1]] : []), ...(b > c1 ? [[c1 + 1, b]] : [])]));
      }
      return open;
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
      for (const [a, b] of uncovered(x0, x1, z + 1)) {
        const ya = a - 0.5;
        const yb = b + 0.5;
        quad([[ya, B, zb], [yb, B, zb], [yb, T, zb], [ya, T, zb]], [0, 0, 1], [[ya, B], [yb, B], [yb, T], [ya, T]]);
      }
      for (const [a, b] of uncovered(x0, x1, z - 1)) {
        const ya = a - 0.5;
        const yb = b + 0.5;
        quad([[ya, B, za], [yb, B, za], [yb, T, za], [ya, T, za]], [0, 0, -1], [[ya, B], [yb, B], [yb, T], [ya, T]]);
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geometry.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3));
    geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    geometry.setIndex(topIdx.concat(sideIdx));
    const material = new THREE.MeshLambertMaterial({ map: VIZ.look.terrainTexture(shades, SHADE_TILE, name) });
    if (!side) return new THREE.Mesh(geometry, material);
    geometry.addGroup(0, topIdx.length, 0);
    geometry.addGroup(topIdx.length, sideIdx.length, 1);
    const sides = new THREE.MeshLambertMaterial({ map: VIZ.look.terrainTexture(shades, SHADE_TILE, side.name, side.soil) });
    return new THREE.Mesh(geometry, [material, sides]);
  }

  function pathCells(layout) {
    const cells = new Map();
    for (const line of pathLines(layout)) for (const c of line) cells.set(c[0] + "," + c[1], c);
    return [...cells.values()];
  }

  // The cells of each path line, in order along it (no cell twice within a line).
  function pathLines(layout) {
    const lines = [];
    for (const line of Array.isArray(layout.paths) ? layout.paths : []) {
      if (!Array.isArray(line)) continue;
      const cells = new Map();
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
      lines.push([...cells.values()]);
    }
    return lines;
  }

  // Terrain, square, paths, trees and water. `radius` was checked by buildIsland; a square
  // without a finite position and a positive size is not drawn.
  function buildGround(root, layout, cube, radius, lit) {
    const square = squareOf(layout);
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
    // The grass cells' sides (seen above the lower sand rim) are grass_side: a band of grass over earth.
    const grassSide = { name: "grass_side", soil: SOIL_COLOUR };
    terrain.add(slabMesh(grass, 0, -2, GRASS_SHADES, "grass", grassSide), slabMesh(sand, -0.35, -2.35, SAND_SHADES, "sand"));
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

    // Trees: three shapes by VIZ.treeKind, each inside its tree's cell (no leaf block wider than 1.9):
    // round (trunk and two stacked blocks), conifer (short trunk, four narrowing tiers) and tall
    // (a long thin trunk under two small blocks).
    const trees = (Array.isArray(layout.trees) ? layout.trees : []).filter(point);
    const trunks = [];
    const leaves = [];
    for (const [x, z] of trees) {
      const kind = VIZ.treeKind(x, z);
      const shape = TREE_SHAPES[kind];
      const v = cellHash(x + 101, z - 57);
      const colour = shape.colours[v < 0.5 ? 0 : 1];
      trunks.push({ x, z, w: shape.trunk[0], h: shape.trunk[1], colour: 0x7a5232, jitter: VIZ.look.jitter(x, 0.8, z) });
      for (const [y, s, sy] of shape.tiers) leaves.push({ x, z, y, s, sy, colour, jitter: VIZ.look.jitter(x, y, z) });
    }
    named("trunks", instanced(cube, lit("bark"), trunks, (c, m) => m.makeScale(c.w, c.h, c.w).setPosition(c.x, c.h / 2, c.z))).castShadow = true;
    named("leaves", instanced(cube, lit("leaves"), leaves, (c, m) => m.makeScale(c.s, c.sy, c.s).setPosition(c.x, c.y, c.z))).castShadow = true;

    // Water and shore foam (water.js), on the terrain's own land/water boundary.
    const sea = VIZ.buildWater(THREE, radius, (z) => halfWidth(radius, z));
    named("water", sea.mesh);
    named("foam", sea.foam);
    return sea;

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
    // Building parts: a colour per (colour, jitter step), so at most JITTER_BUCKETS shades of a
    // colour, carried as vertex colours; one white vertex-coloured material per texture, shared by
    // every building (white times the vertex colour is the colour the part's own material had).
    const colours = new Map();
    const partColour = (colour, bucket) => {
      const step = Math.min(Math.max(bucket, 0), JITTER_BUCKETS - 1);
      const key = colour + "|" + step;
      if (!colours.has(key)) {
        const c = new THREE.Color(colour).multiplyScalar(stepFactor(step));
        colours.set(key, c.set(Math.min(c.r, 1), Math.min(c.g, 1), Math.min(c.b, 1)));
      }
      return colours.get(key);
    };
    const materials = new Map();
    const partMaterial = (texture) => {
      if (!materials.has(texture)) materials.set(texture, new THREE.MeshLambertMaterial({ color: 0xffffff, map: VIZ.look.texture(texture), vertexColors: true }));
      return materials.get(texture);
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
    const water = buildGround(root, lay, cube, lay.radius, lit);
    // The one material all windows share: glass by day, a warm glow at night (setNightLights).
    const windowTexture = VIZ.look.texture("window");
    const windowMaterial = new THREE.MeshLambertMaterial({
      color: PALETTES.home.window, map: windowTexture, emissive: WINDOW_GLOW, emissiveMap: windowTexture, emissiveIntensity: 0,
    });
    const { built, smokeSources, group: buildings } = buildBuildings(root, lay, partColour, partMaterial, partGeometry, windowMaterial);
    for (const g of geometries.values()) g.dispose(); // the part boxes live on in the merged meshes only
    // One live island: building one again frees the last one's merged building geometry and the
    // materials it made (part, window and instanced-block materials; the textures are look.js's
    // shared cache and stay).
    if (liveIsland) {
      for (const mesh of liveIsland.buildings.children) mesh.geometry.dispose();
      for (const material of liveIsland.materials) material.dispose();
    }
    liveIsland = { buildings, materials: [...materials.values(), windowMaterial, ...lits.values()] };
    const smoke = makeSmoke(smokeSources);
    root.add(smoke.group);
    night.glows = new Set([windowMaterial]);
    night.lamp = null;
    night.smoke = smoke;
    applyNight();
    // Every lit surface but the water has a texture.
    let textured = true;
    root.traverse((o) => {
      if (!o.isMesh || o.name === "water" || o.name === "foam") return;
      if (!(Array.isArray(o.material) ? o.material : [o.material]).every((m) => m && m.map)) textured = false;
    });
    return { root, built, radius: lay.radius, layout: lay, textured, water, smoke, windowMaterial };
  };

  VIZ.setSky = function (hour) {
    if (!world) return;
    const h = finite(hour) ? ((hour % 24) + 24) % 24 : 12;
    const f = VIZ.daylight(h);
    const twilight = 1 - Math.abs(2 * f - 1);
    const colours = VIZ.skyColours(h);
    const sky = world.sky.colour; // the horizon colour, also the fog's
    sky.setHex(colours.horizon);
    world.scene.fog.color.copy(sky);
    world.renderer.setClearColor(sky); // behind the dome, should anything ever leave a gap in it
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
    world.water.tint(colours); // the water takes the sky's light
    VIZ.setNightLights(h); // lit windows and lamps, chimney smoke
    world.smoke.tint(colours.horizon);
    if (world.sky.objects) VIZ.paintSky(THREE, world.sky.objects, colours, lights, f, h, world.camera.aspect);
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
    const start = VIZ.defaultOrbit(radius);
    const orbit = {
      target: new THREE.Vector3(...start.target),
      distance: start.distance,
      azimuth: start.azimuth,
      polar: start.polar,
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
    scene.fog = new THREE.Fog(VIZ.skyColours(12).horizon, 160, 420);
    const camera = new THREE.PerspectiveCamera(45, 1, 0.5, 1200);
    const { root, built, radius, layout: lay, textured, water, smoke } = VIZ.buildIsland(THREE, layout);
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
      water,
      smoke,
      lights: { hemi, sun },
      dirty: true,
      drawn: { matrix: new THREE.Matrix4(), tick: null, phase: null },
      sky: {
        hour: 12,
        colour: new THREE.Color(VIZ.skyColours(12).horizon),
      },
      optional: new Map(), // name -> {object, minLevel}: scenery VIZ.setQuality shows or hides
    };
    VIZ.world = world;
    VIZ.orbit = makeOrbit(camera, renderer.domElement, radius);
    VIZ.resetAnimate();
    const objects = VIZ.buildSky(THREE, radius);
    scene.add(objects.group, objects.clouds.mesh);
    world.sky.objects = objects;
    VIZ.onAnimate(water.update); // waves and foam move with playback time
    VIZ.onAnimate(smoke.update); // chimney smoke too (hidden by day and at low)
    world.optional.set("smoke", { object: smoke.group, minLevel: "medium" });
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
      VIZ.setSky(world.sky.hour); // the sun's sweep depends on the aspect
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
    if (world.sky.objects) {
      world.sky.objects.group.position.copy(camera.position); // the dome, discs and stars follow the camera
      world.sky.objects.clouds.sync(camera.position); // shown again after low: catch up, and fade the cubes near the camera, before the upload
    }
    world.smoke.sync(); // and the smoke, shown again after low or by night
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
    test.nightLights = VIZ.nightLights;
    test.buildingKinds = () => (world ? Object.keys(world.built).sort() : []);
    test.kindSignature = (kind) => {
      const b = world && world.built[kind];
      if (!b) return null;
      return { triangles: b.triangles, color: "#" + b.colour.toString(16).padStart(6, "0") };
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
