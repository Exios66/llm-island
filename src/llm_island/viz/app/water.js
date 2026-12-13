"use strict";
// The water: a glossy, gently waving sheet around the island and foam along the real shoreline
// (the land/water boundary cells of the terrain). Waves are a pure function of playback time
// (VIZ.waveHeight), applied through VIZ.onAnimate, so a paused page never moves. At low quality
// nothing moves. The water's colour follows the sky (VIZ.waterTint), the noon blue exactly
// 0x2b7bb9. All of it is scenery: raycast disabled, no randomness beyond cellHash.
(function () {
  const WATER_Y = -0.6; // the water level, below the sand's top (-0.35)
  const WATER_NOON = 0x2b7bb9;
  const SEGMENTS = 128; // vertices around each ring
  const MAX_RINGS_NEAR = 90; // rings out to radius + 8, so the vertex count stays near 14k
  const MAX_FOAM = 6000;
  const cellHash = VIZ.look.cellHash;
  const finite = (v) => typeof v === "number" && Number.isFinite(v);
  const noRaycast = () => {};

  // Three travelling sines: [amplitude, x frequency, z frequency, speed, phase]. The amplitudes
  // sum to 0.08.
  const WAVES = [
    [0.04, 0.55, 0.3, 0.9, 0],
    [0.025, -0.35, 0.62, 1.3, 1.7],
    [0.015, 0.9, -0.2, 1.9, 4.1],
  ];

  // The height of the water at (x, z) and playback time: |h| <= 0.08.
  VIZ.waveHeight = function (x, z, time) {
    if (!finite(x) || !finite(z) || !finite(time)) return 0;
    let h = 0;
    for (const [amp, kx, kz, speed, phase] of WAVES) h += amp * Math.sin(kx * x + kz * z + speed * time + phase);
    return h;
  };

  // The water's colour (a hex) for the sky colours of an hour: exactly the noon blue while the sky is
  // at its noon colour, then mixed, as the sky departs from it, toward a dusky blue-violet while the
  // horizon is still bright (dusk and dawn) and a dark blue once it is dark. The water stays blue: the
  // warmth of the golden hours comes from the light, in the specular colour (VIZ.waterSpecular).
  const WATER_DUSK = 0x3a5080;
  const WATER_NIGHT = 0x0f1b3d;
  const SPECULAR_NOON = 0x9fd4ff;
  const SPECULAR_GOLD = 0xffb070;
  const ch = (hex, shift) => (hex >> shift) & 255;
  const mixHex = (a, b, t) => {
    const c = (shift) => Math.round(ch(a, shift) * (1 - t) + ch(b, shift) * t);
    return (c(16) << 16) | (c(8) << 8) | c(0);
  };
  const clamp01 = (v) => Math.min(Math.max(v, 0), 1);
  VIZ.waterTint = function (colours) {
    const noon = VIZ.skyColours(12).horizon;
    const h = colours && finite(colours.horizon) ? colours.horizon : noon;
    const d = Math.hypot(ch(h, 16) - ch(noon, 16), ch(h, 8) - ch(noon, 8), ch(h, 0) - ch(noon, 0));
    const bright = (ch(h, 16) + ch(h, 8) + ch(h, 0)) / (ch(noon, 16) + ch(noon, 8) + ch(noon, 0));
    const target = mixHex(WATER_NIGHT, WATER_DUSK, clamp01((bright - 0.2) / 0.4));
    return mixHex(WATER_NOON, target, clamp01(d / 100));
  };

  // The specular colour: the noon sky's light, turning warm gold while the horizon is red (the golden hours).
  VIZ.waterSpecular = function (colours) {
    const h = colours && finite(colours.horizon) ? colours.horizon : 0;
    return mixHex(SPECULAR_NOON, SPECULAR_GOLD, clamp01((ch(h, 16) - ch(h, 0)) / 100));
  };

  // Ring radii: fine out to radius + 8 (the shallow band and the shore), then widening out to
  // `outer` (the old sheet's reach, radius * 6).
  function ringRadii(radius, outer) {
    const step = Math.max(0.75, (radius + 8) / MAX_RINGS_NEAR);
    const radii = [];
    for (let r = 0; r < radius + 8; r += step) radii.push(r);
    let r = radius + 8;
    while (r < outer) {
      radii.push(r);
      r *= 1.35;
    }
    radii.push(Math.max(outer, radius + 8));
    return radii;
  }

  // The cells of open water that touch land (4-neighbours), in row order. `rowHalf(z)` is the
  // largest |x| of land in row z, or -1.
  function shoreCells(radius, rowHalf) {
    const cells = [];
    const r = Math.floor(radius);
    for (let z = -r - 1; z <= r + 1; z++) {
      const own = rowHalf(z);
      const near = Math.max(rowHalf(z - 1), rowHalf(z + 1));
      const lo = own + 1;
      const hi = own >= 0 ? Math.max(own + 1, near) : near;
      for (let x = lo; x <= hi; x++) {
        cells.push([x, z]);
        if (x > 0) cells.push([-x, z]);
      }
    }
    return cells;
  }

  // -> {mesh, foam, update(time), tint(colours), cells}
  VIZ.buildWater = function (three, radius, rowHalf) {
    const outer = radius * 6;
    const radii = ringRadii(radius, outer);
    const rings = radii.length;
    const count = rings * SEGMENTS;
    const rx = new Float32Array(count);
    const rz = new Float32Array(count);
    const position = new Float32Array(count * 3);
    const colour = new Float32Array(count * 3);
    const normal = new Float32Array(count * 3);
    for (let i = 0; i < rings; i++) {
      // 1 in the shallow band (radius - 1 to radius + 4, fading out to radius + 7), a darker blue beyond
      const shallow = Math.min(Math.max((radius + 7 - radii[i]) / 3, 0), 1);
      for (let j = 0; j < SEGMENTS; j++) {
        const k = i * SEGMENTS + j;
        const a = (2 * Math.PI * j) / SEGMENTS;
        rx[k] = Math.cos(a) * radii[i];
        rz[k] = Math.sin(a) * radii[i];
        position[k * 3] = rx[k]; // only y changes with the waves
        position[k * 3 + 2] = rz[k];
        colour.set([0.8 + 0.7 * shallow, 0.86 + 0.6 * shallow, 0.98 + 0.17 * shallow], k * 3);
      }
    }
    const index = new Uint32Array((rings - 1) * SEGMENTS * 6);
    let n = 0;
    for (let i = 0; i < rings - 1; i++) {
      for (let j = 0; j < SEGMENTS; j++) {
        const a = i * SEGMENTS + j;
        const b = i * SEGMENTS + ((j + 1) % SEGMENTS);
        const c = (i + 1) * SEGMENTS + j;
        const d = (i + 1) * SEGMENTS + ((j + 1) % SEGMENTS);
        index.set([a, b, c, b, d, c], n);
        n += 6;
      }
    }
    const geometry = new three.BufferGeometry();
    geometry.setAttribute("position", new three.BufferAttribute(position, 3));
    geometry.setAttribute("normal", new three.BufferAttribute(normal, 3));
    geometry.setAttribute("color", new three.BufferAttribute(colour, 3));
    geometry.setIndex(new three.BufferAttribute(index, 1));
    const mesh = new three.Mesh(
      geometry,
      new three.MeshPhongMaterial({
        color: WATER_NOON, specular: 0x9fd4ff, shininess: 90, vertexColors: true, transparent: true, opacity: 0.9,
      })
    );
    mesh.name = "water";
    mesh.position.y = WATER_Y;
    mesh.receiveShadow = true;
    mesh.castShadow = false;
    mesh.renderOrder = -2; // before the sprites, which draw over it
    mesh.frustumCulled = false;
    mesh.raycast = noRaycast;

    // Foam: one flat white piece on each water cell that touches land, about a quarter left out
    // (so 50-90% of the shore cells), moved 0.3 toward the land so it hugs the sand's edge. Past
    // MAX_FOAM pieces (a radius above about 1400) they are spread evenly round the whole shore
    // instead of cut off, and the 50-90% rule holds only up to that cap.
    const isLand = (x, z) => Math.abs(x) <= rowHalf(z);
    const shore = shoreCells(radius, rowHalf);
    let cells = shore.filter(([x, z]) => cellHash(x + 211, z + 433) >= 0.25);
    if (cells.length > MAX_FOAM) {
      // Taken in order round the shore (by angle), from every shore cell: the hash's holes would
      // leave gaps, and row order would thin some stretches of the shore more than others.
      const total = shore.length;
      const round = shore.map((c, i) => [Math.atan2(c[1], c[0]), i, c]).sort((u, v) => u[0] - v[0] || u[1] - v[1]);
      cells = round.filter((_, i) => Math.floor(((i + 1) * MAX_FOAM) / total) !== Math.floor((i * MAX_FOAM) / total)).map((e) => e[2]);
    }
    const foamMaterial = new three.MeshLambertMaterial({ color: 0xffffff, transparent: true, opacity: 0.9, depthWrite: false, toneMapped: false });
    const foam = new three.InstancedMesh(new three.BoxGeometry(1, 0.06, 1), foamMaterial, cells.length);
    foam.name = "foam";
    foam.renderOrder = -1;
    foam.frustumCulled = false;
    foam.raycast = noRaycast;
    foam.receiveShadow = true;
    const pieces = cells.map(([x, z]) => {
      let sx = 0;
      let sz = 0;
      for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) if (isLand(x + dx, z + dz)) (sx += dx), (sz += dz);
      return {
        x: x + 0.3 * sx + (cellHash(x + 5, z + 9) - 0.5) * 0.1,
        z: z + 0.3 * sz + (cellHash(x + 9, z + 5) - 0.5) * 0.1,
        size: 0.9 + 0.1 * cellHash(x + 17, z + 3), // 0.9-1.0 of a cell; the pulse makes it 0.85-1.05
        phase: cellHash(x + 31, z + 77) * Math.PI * 2,
      };
    });
    const m = new three.Matrix4();
    const scale = new three.Vector3();
    const place = new three.Vector3();
    const noRotation = new three.Quaternion();

    // Vertex heights (only y changes), their analytic normals and the foam's pieces for a time.
    let posed = 0; // how many times pose() has run
    let at = null; // the time of the last pose
    function pose(time) {
      posed += 1;
      at = time;
      for (let k = 0; k < count; k++) {
        let h = 0;
        let hx = 0;
        let hz = 0;
        for (let w = 0; w < WAVES.length; w++) {
          const [amp, kx, kz, speed, phase] = WAVES[w];
          const arg = kx * rx[k] + kz * rz[k] + speed * time + phase;
          h += amp * Math.sin(arg);
          const c = amp * Math.cos(arg);
          hx += c * kx;
          hz += c * kz;
        }
        const inv = 1 / Math.sqrt(hx * hx + 1 + hz * hz);
        position[k * 3 + 1] = h;
        normal[k * 3] = -hx * inv;
        normal[k * 3 + 1] = inv;
        normal[k * 3 + 2] = -hz * inv;
      }
      geometry.attributes.position.needsUpdate = true;
      geometry.attributes.normal.needsUpdate = true;
      pieces.forEach((p, i) => {
        const s = p.size * (1 + 0.05 * Math.sin(time * 1.3 + p.phase));
        place.set(p.x, WATER_Y + 0.035 + VIZ.waveHeight(p.x, p.z, time), p.z);
        foam.setMatrixAt(i, m.compose(place, noRotation, scale.set(s, 1, s)));
      });
      foam.instanceMatrix.needsUpdate = true;
      foamMaterial.opacity = 0.925 + 0.075 * Math.sin(time * 1.1);
    }
    // At low quality the sea is still (time 0), and once it is, a time change does no vertex work.
    const still = () => typeof VIZ.quality === "function" && VIZ.quality() === "low";
    pose(0);
    return {
      mesh,
      foam,
      cells,
      get poses() {
        return posed;
      },
      update: (time) => {
        const t = still() ? 0 : time;
        if (t !== at) pose(t);
      },
      tint: (colours) => {
        mesh.material.color.setHex(VIZ.waterTint(colours));
        mesh.material.specular.setHex(VIZ.waterSpecular(colours));
      },
    };
  };

  // vizTest.water(): a sample of the water's heights and the foam's matrices, for the browser tests.
  VIZ.modules.push(function initWater() {
    window.vizTest.water = () => {
      const w = VIZ.world && VIZ.world.water;
      if (!w) return null;
      const y = w.mesh.geometry.attributes.position.array;
      const heights = [];
      for (let k = 1; k < y.length; k += 150) heights.push(y[k]);
      const foam = Array.from(w.foam.instanceMatrix.array.slice(0, 160));
      return {
        heights, foam, count: w.foam.count, colour: w.mesh.material.color.getHex(), opacity: w.foam.material.opacity,
        raycast: [w.mesh, w.foam].every((o) => o.raycast.length === 0 && o.raycast() === undefined),
        specular: w.mesh.material.specular.getHex(), poses: w.poses, names: [w.mesh.name, w.foam.name], visible: [w.mesh.visible, w.foam.visible],
      };
    };
  });
})();
