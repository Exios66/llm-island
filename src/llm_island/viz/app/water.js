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

  // The height of the water at (x, z) and playback time: three travelling sines, |h| <= 0.08.
  VIZ.waveHeight = function (x, z, time) {
    if (!finite(x) || !finite(z) || !finite(time)) return 0;
    return (
      0.04 * Math.sin(0.55 * x + 0.3 * z + 0.9 * time) +
      0.025 * Math.sin(-0.35 * x + 0.62 * z + 1.3 * time + 1.7) +
      0.015 * Math.sin(0.9 * x - 0.2 * z + 1.9 * time + 4.1)
    );
  };

  // The water's colour (a hex) for the sky colours of an hour: exactly the noon blue while the
  // sky is at its noon colour, then mixed towards the horizon colour as the sky departs from it
  // (dark at night, warm at the golden hours).
  const ch = (hex, shift) => (hex >> shift) & 255;
  VIZ.waterTint = function (colours) {
    const noon = VIZ.skyColours(12).horizon;
    const h = colours && finite(colours.horizon) ? colours.horizon : noon;
    const d = Math.hypot(ch(h, 16) - ch(noon, 16), ch(h, 8) - ch(noon, 8), ch(h, 0) - ch(noon, 0));
    const w = 0.55 * Math.min(d / 200, 1);
    const mix = (shift) => Math.round(ch(WATER_NOON, shift) * (1 - w) + ch(h, shift) * w);
    return (mix(16) << 16) | (mix(8) << 8) | mix(0);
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
    for (let i = 0; i < rings; i++) {
      // 1 in the shallow band (radius - 1 to radius + 4, fading out to radius + 7), a darker blue beyond
      const shallow = Math.min(Math.max((radius + 7 - radii[i]) / 3, 0), 1);
      for (let j = 0; j < SEGMENTS; j++) {
        const k = i * SEGMENTS + j;
        const a = (2 * Math.PI * j) / SEGMENTS;
        rx[k] = Math.cos(a) * radii[i];
        rz[k] = Math.sin(a) * radii[i];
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

    // Foam: one flat white piece on each water cell that touches land, about a quarter left out.
    let cells = shoreCells(radius, rowHalf).filter(([x, z]) => cellHash(x + 211, z + 433) >= 0.25);
    const stride = Math.ceil(cells.length / MAX_FOAM);
    if (stride > 1) cells = cells.filter((_, i) => i % stride === 0);
    const foamMaterial = new three.MeshLambertMaterial({ color: 0xffffff, transparent: true, opacity: 0.8, depthWrite: false });
    const foam = new three.InstancedMesh(new three.BoxGeometry(1, 0.06, 1), foamMaterial, cells.length);
    foam.name = "foam";
    foam.renderOrder = -1;
    foam.frustumCulled = false;
    foam.raycast = noRaycast;
    foam.receiveShadow = true;
    const pieces = cells.map(([x, z]) => ({
      x: x + (cellHash(x + 5, z + 9) - 0.5) * 0.3,
      z: z + (cellHash(x + 9, z + 5) - 0.5) * 0.3,
      size: 0.6 + 0.3 * cellHash(x + 17, z + 3),
      phase: cellHash(x + 31, z + 77) * Math.PI * 2,
    }));
    const m = new three.Matrix4();
    const scale = new three.Vector3();
    const place = new three.Vector3();
    const noRotation = new three.Quaternion();

    // Vertex heights and the foam's pieces for a time; at low quality the sea is still (time 0).
    function pose(time) {
      for (let k = 0; k < count; k++) position.set([rx[k], VIZ.waveHeight(rx[k], rz[k], time), rz[k]], k * 3);
      geometry.attributes.position.needsUpdate = true;
      geometry.computeVertexNormals();
      pieces.forEach((p, i) => {
        const s = p.size * (0.88 + 0.12 * Math.sin(time * 1.3 + p.phase));
        place.set(p.x, WATER_Y + 0.035 + VIZ.waveHeight(p.x, p.z, time), p.z);
        foam.setMatrixAt(i, m.compose(place, noRotation, scale.set(s, 1, s)));
      });
      foam.instanceMatrix.needsUpdate = true;
      foamMaterial.opacity = 0.62 + 0.2 * Math.sin(time * 1.1);
    }
    const still = () => typeof VIZ.quality === "function" && VIZ.quality() === "low";
    pose(0);
    return {
      mesh,
      foam,
      cells,
      update: (time) => pose(still() ? 0 : time),
      tint: (colours) => mesh.material.color.setHex(VIZ.waterTint(colours)),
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
        names: [w.mesh.name, w.foam.name], visible: [w.mesh.visible, w.foam.visible],
      };
    };
  });
})();
