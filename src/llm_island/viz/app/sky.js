"use strict";
// The sky: colours by hour (VIZ.skyColours), the dome, sun and moon discs, stars and seeded voxel
// clouds (VIZ.buildSky, VIZ.paintSky), and the playback-time animation registry every moving
// bit of scenery hangs off (VIZ.playbackTime, VIZ.onAnimate, VIZ.animate). Nothing here reads the
// clock or Math.random. scene.js builds it into the scene and calls VIZ.setSky.
(function () {
  const cellHash = VIZ.look.cellHash;
  const finite = (v) => typeof v === "number" && Number.isFinite(v);
  const SKY_NIGHT = 0x0b1230;
  const SKY_DAY = 0x8fd0f0;
  const SKY_TWILIGHT = 0xf2a65a;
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

  // 1 by day (06:00-20:00), 0 at night (21:00-05:00), linear over the dawn and dusk hours.
  const daylight = (VIZ.daylight = function (hour) {
    if (hour >= 6 && hour <= 20) return 1;
    if (hour >= 21 || hour <= 5) return 0;
    return hour < 12 ? hour - 5 : 21 - hour;
  });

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
  VIZ.resetAnimate = function () {
    animGroups = [];
    animTime = null;
  };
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
  VIZ.buildSky = function (three, radius) {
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
  };

  // Dome vertex colours: the horizon colour at and below the horizon, rising to the zenith.
  function paintDome(three, dome, horizon, zenith) {
    const pos = dome.geometry.attributes.position;
    const col = dome.geometry.attributes.color;
    const h = new three.Color(horizon);
    const z = new three.Color(zenith);
    const c = new three.Color();
    for (let i = 0; i < pos.count; i++) {
      const t = Math.pow(Math.min(Math.max(pos.getY(i) / DOME_RADIUS, 0), 1), 0.6);
      c.copy(h).lerp(z, t);
      col.setXYZ(i, c.r, c.g, c.b);
    }
    col.needsUpdate = true;
  }

  // Colour the sky objects for an hour: the dome, the discs (in the direction of their light),
  // the stars' opacity and the clouds' tint. `f` is the daylight of the hour.
  VIZ.paintSky = function (three, objs, colours, lights, f) {
    paintDome(three, objs.dome, colours.horizon, colours.zenith);
    objs.sun.position.copy(lights.sun.position).normalize().multiplyScalar(SKY_DISC_DISTANCE);
    objs.sun.material.color.copy(lights.sun.color);
    objs.sun.visible = f > 0;
    objs.moon.position.set(-30, 90, -40).normalize().multiplyScalar(SKY_DISC_DISTANCE);
    objs.moon.visible = f < 0.5;
    objs.stars.material.opacity = colours.stars;
    objs.stars.visible = colours.stars > 0;
    objs.clouds.mesh.material.color.setHex(colours.cloud);
  };
})();
