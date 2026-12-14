"use strict";
// The sky: colours by hour (VIZ.skyColours), the dome, sun and moon discs, stars and seeded voxel
// clouds (VIZ.buildSky, VIZ.paintSky), and the playback-time animation registry every moving
// bit of scenery hangs off (VIZ.playbackTime, VIZ.onAnimate, VIZ.animate). Nothing here reads the
// clock or Math.random. scene.js builds it into the scene and calls VIZ.setSky.
(function () {
  const cellHash = VIZ.look.cellHash;
  const mixHex = VIZ.look.mixHex;
  const noRaycast = VIZ.noRaycast;
  const finite = (v) => typeof v === "number" && Number.isFinite(v);
  const SKY_NIGHT = 0x0b1230;
  const SKY_DAY = 0x8fd0f0;
  VIZ.SKY_DAY = SKY_DAY; // the noon horizon (and fog) colour: chimney smoke fades into it
  const SKY_TWILIGHT = 0xf2a65a;
  const EXPOSURE_NIGHT = 0.85;
  const EXPOSURE_DAY = 1.1;
  const ZENITH_NIGHT = 0x04071a;
  const ZENITH_DAY = 0x3d86d0;
  const ZENITH_TWILIGHT = 0x5a5a9a;
  const CLOUD_NIGHT = 0x2e3550;
  const CLOUD_DAY = 0xffffff;
  const CLOUD_TWILIGHT = 0xffc9a0;
  const HORIZON_GOLD = 0xf08a50; // the golden hour's orange horizon band, at both ends of the day
  const ZENITH_GOLD = 0x6a5aa0; // and a little rose-violet higher up
  const CLOUD_GOLD = 0xffae88;
  const CLOUD_CELL = 12; // a cloud is a flat cluster of CLOUD_CELL x (CLOUD_CELL / 3) x CLOUD_CELL cubes
  // Clouds drift along x in two bands, zone <= |z| <= zone + CLOUD_DEPTH, where zone =
  // max(MIN_CLOUD_ZONE, radius + CLOUD_MARGIN): off the island whatever its size, so no cloud
  // covers the homes. Each band reaches as far along x as it lies out in z, and the number
  // of clusters grows with that length, so a big island's clouds are as dense as a small one's.
  const MIN_CLOUD_ZONE = 170;
  const CLOUD_MARGIN = 30;
  const CLOUD_DEPTH = 130;
  const BASE_SPAN = 2 * (MIN_CLOUD_ZONE + CLOUD_DEPTH); // the x span of the smallest islands' bands (600)
  const CLOUD_RISE = 15; // cluster centres are CLOUD_FLOOR + CLOUD_CELL / 6 + [0, CLOUD_RISE) up
  const CLOUD_CLEARANCE = 4; // the clouds' undersides stay this far above the highest default camera
  // The camera can still reach the band (zoomed out, tilted lower than the default, panned to an
  // edge), so the cubes near it shrink away: a cube whose full box is within CLOUD_GAP + CLOUD_FADE
  // of the camera is drawn smaller, down to nothing at CLOUD_GAP. No cloud is ever drawn nearer.
  const CLOUD_GAP = 30;
  const CLOUD_FADE = 40;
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


  // Golden-hour weight: 1 from 05:00 to 06:30 and 19:30 to 21:00, easing to 0 by 08:30 and 17:30
  // (0.75 at 07:00 and 19:00).
  function golden(h) {
    if (h >= 5 && h < 8.5) return Math.min((8.5 - h) / 2, 1);
    if (h > 17.5 && h <= 20) return Math.min((h - 17.5) / 2, 1);
    return h > 20 && h <= 21 ? 1 : 0;
  }

  // The sky at an hour: zenith, horizon (also the fog colour), cloud tint (hex), the stars'
  // opacity (1 at night, 0 while there is daylight: 06:00 to 20:00) and the exposure. Pure; no hour means noon.
  VIZ.skyColours = function (hour) {
    const h = finite(hour) ? ((hour % 24) + 24) % 24 : 12;
    const f = daylight(h);
    const twilight = 1 - Math.abs(2 * f - 1); // 1 halfway through dawn or dusk
    const stars = 1 - f; // none until the light has gone (the golden hours stay starless), all of them at night
    const gold = golden(h) * f; // warmth fades with the light, daylight() itself is untouched
    return {
      zenith: mixHex(mixHex(mixHex(ZENITH_NIGHT, ZENITH_DAY, f), ZENITH_GOLD, 0.35 * gold), ZENITH_TWILIGHT, 0.35 * twilight),
      horizon: mixHex(mixHex(mixHex(SKY_NIGHT, SKY_DAY, f), HORIZON_GOLD, gold), SKY_TWILIGHT, 0.45 * twilight),
      cloud: mixHex(mixHex(mixHex(CLOUD_NIGHT, CLOUD_DAY, f), CLOUD_GOLD, gold), CLOUD_TWILIGHT, 0.6 * twilight),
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
  // Run the groups again at the next VIZ.animate, even for the same time (a level was switched).
  VIZ.animateAgain = function () {
    animTime = null;
  };
  VIZ.animate = function (time) {
    if (time === animTime) return;
    animTime = time;
    for (const fn of animGroups) fn(time);
  };


  // Where the sun and moon discs sit (unit vectors from the camera: the sky group follows it). They
  // are scenery, not the lights: the default orbit, tilted 15 degrees down, sees only the lowest 7.5
  // degrees of sky, so the discs stay low (sun 2-4.5 degrees, moon 4, each disc under 3 degrees
  // across its radius) and sweep across that view, from the east side at 06:00 to the west side
  // at 20:00. The lights keep their own direction.
  const FORWARD = [-Math.SQRT1_2, -Math.SQRT1_2]; // x, z the default orbit (azimuth pi/4) looks along
  const SIDE = [Math.SQRT1_2, -Math.SQRT1_2];
  function direction(lateral, elevation) {
    const c = Math.cos(elevation);
    return [(FORWARD[0] * Math.cos(lateral) + SIDE[0] * Math.sin(lateral)) * c, Math.sin(elevation), (FORWARD[1] * Math.cos(lateral) + SIDE[1] * Math.sin(lateral)) * c];
  }
  const RAD = Math.PI / 180;
  // `aspect` (the canvas's width over height) keeps the sun's sweep inside the horizontal field of
  // view of the 45 degree camera: at most 80% of the half-angle, or the full 40 degrees when the
  // view is wide enough (or no aspect is given).
  VIZ.skyDiscs = function (hour, aspect) {
    const h = finite(hour) ? ((hour % 24) + 24) % 24 : 12;
    const a = (Math.PI * Math.min(Math.max(h - 6, 0), 14)) / 14; // 0 at sunrise, pi at sunset
    const reach = finite(aspect) && aspect > 0 ? Math.min(40 * RAD, 0.8 * Math.atan(Math.tan(22.5 * RAD) * aspect)) : 40 * RAD;
    return {
      sun: direction((0.5 - a / Math.PI) * 2 * reach, (2 + 2.5 * Math.sin(a)) * RAD),
      moon: direction(-12 * RAD, 4 * RAD),
    };
  };

  // The height the clouds' undersides keep above: the camera zoomed all the way out at the default
  // tilt (about 52) plus CLOUD_CLEARANCE, so that camera never sits inside a cloud. A lower tilt
  // lifts the camera into the band: the cubes near it shrink away (CLOUD_GAP, CLOUD_FADE).
  function cloudFloor() {
    const limits = VIZ.CAMERA_LIMITS || { zoomMax: 200, polar: 1.31 };
    return Math.ceil(limits.zoomMax * Math.cos(limits.polar) + CLOUD_CLEARANCE);
  }

  // Seeded flat voxel clouds in one InstancedMesh for an island of `radius`. centres(time) is each
  // cluster's centre; clusters drift along +x and wrap over `span`.
  VIZ.makeClouds = function (three, radius) {
    const zone = Math.max(MIN_CLOUD_ZONE, (finite(radius) && radius > 0 ? radius : 0) + CLOUD_MARGIN);
    const reach = zone + CLOUD_DEPTH; // the furthest a cluster centre is from the island's centre, in x and z
    const ext = reach;
    const span = 2 * ext;
    const floor = cloudFloor();
    const rnd = (i, k) => cellHash(i * 31 + k, 7919 + k * 13);
    const count = Math.round((10 + Math.floor(rnd(0, 1) * 7)) * (span / BASE_SPAN));
    const clusters = [];
    const cells = [];
    for (let i = 0; i < count; i++) {
      const side = rnd(i, 4) < 0.5 ? -1 : 1;
      const c = { x: (rnd(i, 2) - 0.5) * span, y: floor + CLOUD_CELL / 6 + rnd(i, 3) * CLOUD_RISE, z: side * (zone + rnd(i, 7) * CLOUD_DEPTH) };
      const nx = 3 + Math.floor(rnd(i, 5) * 3);
      const nz = 2 + Math.floor(rnd(i, 6) * 2);
      c.cells = [];
      for (let a = 0; a < nx; a++)
        for (let b = 0; b < nz; b++)
          if ((a === nx >> 1 && b === nz >> 1) || rnd(i, 10 + a * 4 + b) < 0.75) c.cells.push([(a - (nx - 1) / 2) * CLOUD_CELL, (b - (nz - 1) / 2) * CLOUD_CELL]);
      clusters.push(c);
      cells.push(...c.cells.map((p) => [i, p]));
    }
    // The undersides are shaded (and so warmer-looking at dusk, when the tint is orange).
    const box = new three.BoxGeometry(1, 1, 1);
    const shade = new Float32Array(box.attributes.position.count * 3);
    for (let v = 0; v < box.attributes.position.count; v++) {
      const y = box.attributes.position.getY(v);
      const f = box.attributes.normal.getY(v) < -0.5 ? 0.74 : box.attributes.normal.getY(v) > 0.5 ? 1 : 0.9 + 0.04 * (y > 0 ? 1 : 0);
      shade.set(box.attributes.normal.getY(v) < -0.5 ? [f, f * 0.93, f * 0.95] : [f, f, f], v * 3);
    }
    box.setAttribute("color", new three.BufferAttribute(shade, 3));
    const material = new three.MeshBasicMaterial({ color: CLOUD_DAY, vertexColors: true, transparent: true, opacity: 0.9, fog: false, toneMapped: false });
    const mesh = new three.InstancedMesh(box, material, cells.length);
    mesh.name = "clouds";
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.frustumCulled = false;
    mesh.raycast = noRaycast;
    const wrap = (x) => ((((x + ext) % span) + span) % span) - ext;
    const centres = (time) => clusters.map((c) => [wrap(c.x + CLOUD_SPEED * time), c.y, c.z]);
    const m = new three.Matrix4();
    const size = [CLOUD_CELL, CLOUD_CELL / 3, CLOUD_CELL];
    const scale = new three.Vector3();
    const quat = new three.Quaternion();
    const pos = new three.Vector3();
    let applied = null; // the time the instance matrices show
    let wanted = 0; // the latest time asked for
    const eye = new three.Vector3(); // the camera position the matrices were faded for
    let seen = false; // whether there is one (none before the first frame: nothing fades)
    let stale = false; // the camera moved since the matrices were set
    // The size factor of a cube centred at pos: 1 beyond CLOUD_GAP + CLOUD_FADE from the camera
    // (measured to its full box), 0 within CLOUD_GAP, linear between.
    const fade = () => {
      if (!seen) return 1;
      const d = Math.hypot(
        Math.max(Math.abs(eye.x - pos.x) - size[0] / 2, 0),
        Math.max(Math.abs(eye.y - pos.y) - size[1] / 2, 0),
        Math.max(Math.abs(eye.z - pos.z) - size[2] / 2, 0)
      );
      return Math.min(Math.max((d - CLOUD_GAP) / CLOUD_FADE, 0), 1);
    };
    const apply = (time) => {
      applied = time;
      stale = false;
      const at = centres(time);
      cells.forEach(([i, p], n) => {
        pos.set(at[i][0] + p[0], at[i][1], at[i][2] + p[1]);
        const f = fade();
        mesh.setMatrixAt(n, m.compose(pos, quat, scale.set(size[0] * f, size[1] * f, size[2] * f)));
      });
      mesh.instanceMatrix.needsUpdate = true;
    };
    // update(time) only records the time (VIZ.animate calls it); sync(camera) brings the shown
    // clouds to the latest time asked for, faded for that camera position, so a frame where both
    // changed computes the matrices once. render() calls it before drawing (three uploads the
    // matrices before onBeforeRender runs), and it only redraws when the frame is drawn anyway
    // (render on demand): the matrices change only if the time or the camera did. Hidden clouds
    // (low quality) skip the work until they are shown.
    const update = (time) => {
      wanted = time;
    };
    const sync = (camera) => {
      if (camera && Number.isFinite(camera.x) && Number.isFinite(camera.y) && Number.isFinite(camera.z) && (!seen || !eye.equals(camera))) {
        eye.copy(camera);
        seen = true;
        stale = true;
      }
      if (mesh.visible && (applied !== wanted || stale)) apply(wanted);
    };
    apply(0);
    return { mesh, centres, update, sync, span, zone, reach, floor, gap: CLOUD_GAP };
  };

  // The sky objects: an inside-out vertex-coloured dome (replacing scene.background), sun and
  // moon discs, 600 stars. All of it is scenery: no fog, no raycast, drawn before the island.
  // The dome, discs and stars sit in one group, `sky`, that render() moves to the camera before
  // every frame (a skybox): they are always DOME_RADIUS away, inside the camera's far plane, however
  // far a big island lets the camera pan and zoom out. The clouds stay anchored to the world.
  VIZ.buildSky = function (three, radius) {
    VIZ.look.use(three); // the discs are look.js sprites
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
    const disc = (name, size) => {
      const map = VIZ.look.spriteTexture(name.split("-")[0]); // pixel-art sun and moon (look.js)
      const sprite = new three.Sprite(new three.SpriteMaterial({ map, transparent: true, fog: false, depthWrite: false, toneMapped: false }));
      sprite.name = name;
      sprite.scale.set(size, size, 1);
      sprite.renderOrder = -90;
      sprite.raycast = noRaycast;
      return sprite;
    };
    const sun = disc("sun-disc", 80);
    const moon = disc("moon-disc", 55);
    const positions = new Float32Array(STAR_COUNT * 3);
    for (let i = 0; i < STAR_COUNT; i++) {
      const az = cellHash(i, 101) * Math.PI * 2;
      // 60% of the stars 3-20 degrees up, where the default camera (it sees the lowest 8) can; the
      // rest spread over the whole upper dome (sin of the elevation uniform)
      const y = cellHash(i, 303) < 0.6 ? Math.sin((3 + 17 * cellHash(i, 202)) * RAD) : 0.08 + 0.92 * cellHash(i, 202);
      const r = Math.sqrt(1 - y * y);
      positions.set([Math.cos(az) * r * 880, y * 880, Math.sin(az) * r * 880], i * 3);
    }
    const starGeometry = new three.BufferGeometry();
    starGeometry.setAttribute("position", new three.BufferAttribute(positions, 3));
    const stars = new three.Points(
      starGeometry,
      new three.PointsMaterial({ color: 0xffffff, size: 3, sizeAttenuation: false, fog: false, transparent: true, opacity: 0, depthWrite: false, toneMapped: false })
    );
    stars.name = "stars";
    stars.renderOrder = -95;
    stars.frustumCulled = false;
    stars.raycast = noRaycast;
    const group = new three.Group();
    group.name = "sky";
    group.add(dome, sun, moon, stars);
    const clouds = VIZ.makeClouds(three, radius);
    VIZ.onAnimate(clouds.update);
    return { group, dome, sun, moon, stars, clouds };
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

  // Colour the sky objects for an hour: the dome, the discs (VIZ.skyDiscs),
  // the stars' opacity and the clouds' tint. `f` is the daylight of the hour.
  VIZ.paintSky = function (three, objs, colours, lights, f, hour, aspect) {
    paintDome(three, objs.dome, colours.horizon, colours.zenith);
    const discs = VIZ.skyDiscs(hour, aspect);
    objs.sun.position.set(...discs.sun).multiplyScalar(SKY_DISC_DISTANCE);
    objs.sun.material.color.copy(lights.sun.color);
    objs.sun.visible = f > 0;
    objs.moon.position.set(...discs.moon).multiplyScalar(SKY_DISC_DISTANCE);
    objs.moon.visible = f < 0.5;
    objs.stars.material.opacity = colours.stars;
    objs.stars.visible = colours.stars > 0;
    objs.clouds.mesh.material.color.setHex(colours.cloud);
  };
})();
