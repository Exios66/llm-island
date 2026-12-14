"use strict";
// Agents: one billboard sprite per agent, standing at a slot in front of the door of its logged
// location, walking between locations via the square, tinted by its latest logged mood.
// Ticks here are indices into digest.ticks (as VIZ.state.tick is); a tick's logged value is
// ticks[i].t. Nothing is placed where the log does not put it: an agent without a logged location
// at a tick, or at a location the layout does not have, is hidden.
(function () {
  const SPRITE_W = 0.9; // world units: less than the 1.1 between slots, so sprites never overlap
  const SPRITE_H = 1.8;
  const TEX_W = 128; // texture drawing units (CSS px of the 2D context); the same 1:2 aspect as the sprite
  const TEX_H = 256;
  // Each agent's texture (figure and name plate) is a canvas of its own, kept for the GPU upload:
  // at full resolution 128 x 256 x 4 = 128 KiB of canvas plus about 171 KiB on the GPU (with
  // mipmaps). Beyond FULL_RES_AGENTS agents it is drawn at half resolution (64 x 128: 32 KiB
  // plus about 43 KiB), so a large population costs a quarter of the memory.
  const FULL_RES_AGENTS = 100;
  const FIGURE_MID = 0.55; // height of the figure's middle above the feet (world units)
  const FEET_Y = 0.05; // just above the ground, the square and the paths
  const WALK_END = 0.4; // the walk takes the first 40% of a tick
  const NAME_MAX = 24; // code points, the clip included
  const SUMMARY_NAMES = 40; // agents named in the scene's text alternative; the rest are counted
  const SLOT_CACHE_TICKS = 8; // ticks whose slots are kept (the shown one, the one before, a scrub's neighbours)
  const SLOT_SPACING = 1.1; // distance between ring radii, and the chord between slots of a ring
  const SLOT_RADIUS0 = 1.2;
  const SLOT_FRONT = 0.6; // the nearest slot is this far in front of the facade
  const HOUSEHOLD_COLOURS = [
    0xd9483b, 0x2f7fd6, 0x3aa55d, 0xe39b2d, 0x8e5bd1, 0x1fb3b3,
    0xd6589f, 0x7a8f2a, 0xa4642f, 0x4a5bd6, 0xc9b324, 0x2e8f77,
  ];
  const NO_HOUSEHOLD = 0x9a9a9a;
  const MOOD_WARM = 0xffd23f; // positive mood
  const MOOD_COOL = 0x4f86ff; // negative mood

  let THREE = null;

  function finite(v) {
    return typeof v === "number" && Number.isFinite(v);
  }

  // --- people ------------------------------------------------------------------------------

  const SKIN_TONES = ["#f6d3b3", "#f0c79a", "#e0a878", "#c58c5e", "#9a6a43", "#6b4429"];
  const HAIR_COLOURS = ["#1f1a17", "#43291a", "#6b4226", "#8e3b1f", "#c4622d", "#e0b45a", "#9a9aa0", "#d8d4cc"];
  const HAIR_STYLES = ["short", "long", "bun", "spiky", "bald", "cap"];
  const EYE_COLOURS = ["#1b1f24", "#5a3a22", "#2f5fa8", "#2f7a4a"];
  const MOUTHS = ["smile", "flat", "open", "smirk"];
  const EXTRAS = ["none", "glasses", "beard", "freckles"];
  const TROUSER_COLOURS = ["#3b3f4a", "#2c4a6e", "#5a4632", "#6f6a5c", "#4a5a3a", "#7a3f4a"];
  const PATTERNS = ["plain", "stripes", "collar", "buttons"];
  const SHOE_COLOURS = ["#2a2420", "#6b4a2e", "#e8e4da", "#a63d2f"];

  // A 32-bit hash of the agent's id (its index stands in when it has none), mixed per field.
  function appearanceSeed(agent, a) {
    let h = 0x811c9dc5;
    const id = agent && typeof agent === "object" && typeof agent.id === "string" && agent.id !== "" ? agent.id : null;
    const text = id === null ? "#" + (Number.isInteger(a) ? a : 0) : id;
    for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
    return h >>> 0;
  }

  function mixed(seed, salt) {
    let h = (seed ^ Math.imul(salt + 1, 0x9e3779b1)) | 0;
    h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
    h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }

  // How an agent looks: {skin, hair, hairStyle, eyes, mouth, extra, trousers, pattern, shoes}.
  // Pure, and from the id (or the index) alone: never from the household, mood or name, so the
  // shirt's colour stays the one datum a person's clothes carry.
  VIZ.appearance = function (agent, a) {
    const seed = appearanceSeed(agent, a);
    const pick = (list, salt) => list[Math.min(Math.floor(mixed(seed, salt) * list.length), list.length - 1)];
    return {
      skin: pick(SKIN_TONES, 0),
      hair: pick(HAIR_COLOURS, 1),
      hairStyle: pick(HAIR_STYLES, 2),
      eyes: pick(EYE_COLOURS, 3),
      mouth: pick(MOUTHS, 4),
      extra: pick(EXTRAS, 5),
      trousers: pick(TROUSER_COLOURS, 6),
      pattern: pick(PATTERNS, 7),
      shoes: pick(SHOE_COLOURS, 8),
    };
  };

  // A darker shade of an 0xrrggbb colour, as "#rrggbb": every channel at 75%.
  function darker(hex) {
    const ch = (shift) => Math.round(((hex >> shift) & 255) * 0.75);
    return "#" + ((ch(16) << 16) | (ch(8) << 8) | ch(0)).toString(16).padStart(6, "0");
  }

  // --- slots -------------------------------------------------------------------------------

  // Ring i has radius 1.2 + 1.1 i and holds floor(pi / asin(0.55 / r)) slots (6, 13, 19, 25, ...):
  // neighbours on a ring are then at least 1.1 apart, and so are neighbouring rings.
  function ringOf(k) {
    let start = 0;
    for (let i = 0; ; i++) {
      const r = SLOT_RADIUS0 + SLOT_SPACING * i;
      const m = Math.floor(Math.PI / Math.asin(SLOT_SPACING / 2 / r));
      if (k < start + m) return { i, j: k - start, r, m };
      start += m;
    }
  }

  // Slot k of n agents at one place, as [dx, dz] from the door in the door's frame: dz along the
  // outward normal (away from the building, toward the square), dx along the facade. The rings
  // are centred r_outer(n) + 0.6 in front of the door, so every slot has dz >= 0.6.
  VIZ.slotOffset = function (k, n) {
    if (!Number.isInteger(k) || !Number.isInteger(n) || k < 0 || k >= n) {
      throw new RangeError("VIZ.slotOffset: need integers 0 <= k < n, got " + k + ", " + n);
    }
    const { i, j, r, m } = ringOf(k);
    const centre = ringOf(n - 1).r + SLOT_FRONT;
    const a = (2 * Math.PI * j) / m + (Math.PI / m) * (i % 2);
    return [r * Math.cos(a), centre + r * Math.sin(a)];
  };

  // The texture resolution for a population of n agents, as a scale of TEX_W x TEX_H: 1, or 0.5
  // beyond FULL_RES_AGENTS agents.
  VIZ.labelScale = function (n) {
    return n > FULL_RES_AGENTS ? 0.5 : 1;
  };

  VIZ.modules.push(function initAgents(three, digest) {
    THREE = three;
    const world = VIZ.world;
    const test = window.vizTest;
    const ticks = Array.isArray(digest.ticks) ? digest.ticks : [];
    const agents = Array.isArray(digest.agents) ? digest.agents : [];
    const layout = digest.layout && typeof digest.layout === "object" ? digest.layout : {};
    const n = agents.length;

    // Door frames by location id: the door, the outward normal N (polar angle + 180 degrees)
    // and the facade direction T (N turned 90 degrees).
    const frames = new Map();
    const locations = layout.locations && typeof layout.locations === "object" ? layout.locations : {};
    for (const id of Object.keys(locations)) {
      const loc = locations[id];
      if (!loc || !Array.isArray(loc.door) || !finite(loc.door[0]) || !finite(loc.door[1]) || !finite(loc.angle)) continue;
      const phi = ((loc.angle + 180) * Math.PI) / 180;
      const nx = Math.cos(phi);
      const nz = Math.sin(phi);
      frames.set(id, { door: [loc.door[0], loc.door[1]], nx, nz, tx: -nz, tz: nx, name: typeof loc.name === "string" ? loc.name : id });
    }

    function slotIn(frame, k, count) {
      const [dx, dz] = VIZ.slotOffset(k, count);
      return [frame.door[0] + dx * frame.tx + dz * frame.nx, frame.door[1] + dx * frame.tz + dz * frame.nz];
    }

    // The door frame of a location, or null when the layout does not have it: {door: [x, z],
    // nx, nz (outward normal), tx, tz (along the facade), name}. A copy, so callers cannot move it.
    VIZ.doorFrame = function (locationId) {
      const frame = frames.get(locationId);
      return frame ? Object.assign({}, frame, { door: frame.door.slice() }) : null;
    };

    VIZ.slotWorld = function (locationId, k, count) {
      const frame = frames.get(locationId);
      if (!frame) return null;
      const [x, z] = slotIn(frame, k, count);
      return [x, FEET_Y, z];
    };

    // Where agents can stand: every slot of every place, as [x, z] (the places the run uses, with
    // the rings laid out for them). Props and scatter keep clear of these.
    VIZ.agentClearPoints = function () {
      const points = [];
      for (const [id, count] of slotCount) {
        const frame = frames.get(id);
        if (!frame) continue;
        for (let k = 0; k < count; k++) points.push(slotIn(frame, k, count));
      }
      return points;
    };

    // The way from the square to each door: its layout path (square edge ... door), or straight
    // from the square's centre when the layout has no path to that door.
    const square = layout.square && finite(layout.square.x) && finite(layout.square.z) ? [layout.square.x, layout.square.z] : [0, 0];
    const paths = Array.isArray(layout.paths) ? layout.paths : [];
    const approach = new Map();
    for (const [id, frame] of frames) {
      const [dx, dz] = frame.door;
      const path = paths.find(
        (p) => Array.isArray(p) && p.length >= 2 && p.every((q) => Array.isArray(q) && finite(q[0]) && finite(q[1])) &&
          Math.hypot(p[p.length - 1][0] - dx, p[p.length - 1][1] - dz) < 1e-6
      );
      approach.set(id, path ? path.map((q) => [q[0], q[1]]) : [square, [dx, dz]]);
    }

    // Slots. An agent who stays at a place keeps its slot; at each tick the agents who arrive
    // there (in agent index order) take the lowest free slots, and those who left free theirs.
    // A place's rings are laid out for the most slots it uses at any tick of the run, so nobody
    // standing there moves when others come or go. All of it from the digest alone, once.
    const slotIndex = []; // per tick: each agent's slot index at its location, or null
    const slotCount = new Map(); // location id -> the slots its rings are laid out for
    let slotProbes = 0; // free-slot checks made by the pass (for the tests)
    {
      let before = new Array(n).fill(null);
      let beforeLoc = new Array(n).fill(null);
      for (let i = 0; i < ticks.length; i++) {
        const locs = Array.from({ length: n }, (_, a) => locAt(i, a));
        const index = new Array(n).fill(null);
        const used = new Map();
        const take = (a, k) => {
          index[a] = k;
          if (!used.has(locs[a])) used.set(locs[a], new Set());
          used.get(locs[a]).add(k);
          slotCount.set(locs[a], Math.max(slotCount.get(locs[a]) || 0, k + 1));
        };
        for (let a = 0; a < n; a++) if (locs[a] !== null && locs[a] === beforeLoc[a]) take(a, before[a]);
        // Arrivals in index order: each takes the lowest free slot. Every slot below the last one
        // given out at a place is taken by then, so the search there resumes from the slot after
        // it (a per-place cursor): linear in the crowd per tick, not quadratic.
        const cursor = new Map(); // location id -> the lowest slot not yet known to be taken
        for (let a = 0; a < n; a++) {
          if (locs[a] === null || index[a] !== null) continue;
          const taken = used.get(locs[a]) || new Set();
          let k = cursor.get(locs[a]) || 0;
          slotProbes++;
          while (taken.has(k)) {
            k++;
            slotProbes++;
          }
          take(a, k);
          cursor.set(locs[a], k + 1);
        }
        slotIndex.push(index);
        before = index;
        beforeLoc = locs;
      }
    }

    // Yard props (fences, flower beds, lamp posts), placed once the slots are known so none stands
    // where an agent can.
    if (world && world.root && typeof VIZ.placeProps === "function") {
      const clearPoints = VIZ.agentClearPoints();
      world.props = VIZ.placeProps(layout, clearPoints, Array.from(slotCount.keys()));
      world.root.add(world.props);
      // Scenery scatter (High only), clear of the same slots and of the props just placed.
      if (typeof VIZ.buildScatter === "function" && world.optional) {
        world.scatter = VIZ.buildScatter(layout, clearPoints, world.props);
        world.root.add(world.scatter);
        world.optional.set("scatter", { object: world.scatter, minLevel: "high" });
        VIZ.setQuality(VIZ.quality());
      }
    }

    // Each agent's slot at tick i ([x, z] or null). Kept for the last SLOT_CACHE_TICKS ticks
    // asked for (the oldest goes first), so a long scrub does not keep population x ticks of slots.
    const slotCache = new Map();
    function slotsAt(i) {
      const hit = slotCache.get(i);
      if (hit) return hit;
      const out = slotIndex[i].map((k, a) => {
        const id = locAt(i, a);
        return k === null ? null : slotIn(frames.get(id), k, slotCount.get(id));
      });
      slotCache.set(i, out);
      if (slotCache.size > SLOT_CACHE_TICKS) slotCache.delete(slotCache.keys().next().value);
      return out;
    }

    function locAt(i, a) {
      const row = ticks[i];
      const id = row && Array.isArray(row.loc) ? row.loc[a] : null;
      return typeof id === "string" && frames.has(id) ? id : null;
    }

    function along(route, s) {
      const lengths = [];
      let total = 0;
      for (let k = 0; k + 1 < route.length; k++) {
        const d = Math.hypot(route[k + 1][0] - route[k][0], route[k + 1][1] - route[k][1]);
        lengths.push(d);
        total += d;
      }
      let left = s * total;
      for (let k = 0; k < lengths.length; k++) {
        if (left <= lengths[k] || k === lengths.length - 1) {
          const f = lengths[k] > 0 ? Math.min(left / lengths[k], 1) : 1;
          return [route[k][0] + (route[k + 1][0] - route[k][0]) * f, route[k][1] + (route[k + 1][1] - route[k][1]) * f];
        }
        left -= lengths[k];
      }
      return route[route.length - 1];
    }

    // Agent a at tick i and phase p in [0, 1]: [x, y, z], or null while hidden. During p < 0.4
    // an agent whose location changed walks, eased, from its tick i-1 slot out along its old
    // path, across the square and in along its new path; otherwise it stands at its tick i slot.
    VIZ.agentPositionAt = function (a, i, phase) {
      if (!Number.isInteger(a) || a < 0 || a >= n || !Number.isInteger(i) || i < 0 || i >= ticks.length) return null;
      const here = slotsAt(i)[a];
      if (!here) return null;
      const p = finite(phase) ? Math.min(Math.max(phase, 0), 1) : 1;
      const from = i > 0 ? locAt(i - 1, a) : null;
      const to = locAt(i, a);
      if (p >= WALK_END || from === null || from === to) return [here[0], FEET_Y, here[1]];
      const there = slotsAt(i - 1)[a];
      const route = [there, ...approach.get(from).slice().reverse(), ...approach.get(to), here];
      const u = p / WALK_END;
      const [x, z] = along(route, u * u * (3 - 2 * u));
      return [x, FEET_Y, z];
    };

    // --- mood --------------------------------------------------------------------------------
    // Per agent: [tick value, mood] in file order, sorted by tick (stable: a later record of the
    // same tick wins).
    const moods = Array.from({ length: n }, () => []);
    for (const rec of Array.isArray(digest.mood) ? digest.mood : []) {
      if (!Array.isArray(rec)) continue;
      const [t, a, m] = rec;
      if (finite(t) && Number.isInteger(a) && a >= 0 && a < n && finite(m)) moods[a].push([t, m]);
    }
    for (const list of moods) list.sort((x, y) => x[0] - y[0]);

    const WHITE = new THREE.Color(0xffffff);
    const WARM = new THREE.Color(MOOD_WARM);
    const COOL = new THREE.Color(MOOD_COOL);
    // The tint for agent a at tick index i: null without an esm_affect record at a tick <= the
    // tick's logged value; else white moved toward warm (m > 0) or cool (m < 0) by |m|.
    function tintAt(a, i) {
      const row = ticks[i];
      if (!row || !finite(row.t) || a < 0 || a >= n) return null;
      const rec = VIZ.latestAt(moods[a], row.t, (r) => r[0]);
      if (!rec) return null;
      const m = Math.max(-1, Math.min(1, rec[1]));
      return WHITE.clone().lerp(m >= 0 ? WARM : COOL, Math.abs(m));
    }

    // --- sprites -----------------------------------------------------------------------------

    // The label of agent a: its name, else its id, else "agent <index>" (never "undefined").
    function label(agent, a) {
      if (typeof agent.name === "string" && agent.name !== "") return agent.name;
      if (typeof agent.id === "string" && agent.id !== "") return agent.id;
      return "agent " + a;
    }

    function clipName(name) {
      const cps = [...name];
      return cps.length > NAME_MAX ? cps.slice(0, NAME_MAX - 1).join("") + "…" : cps.join("");
    }

    // The name in one or two lines (split at the space nearest the middle, else at the middle),
    // in the largest font from 30 px down to 14 px that fits the texture's width.
    function nameLines(ctx, name) {
      const cps = [...name];
      const fits = (lines, px) => {
        ctx.font = "bold " + px + "px system-ui, sans-serif";
        return lines.every((l) => ctx.measureText(l).width <= TEX_W - 8);
      };
      let lines = [name];
      if (cps.length > 8) {
        const mid = Math.floor(cps.length / 2);
        let cut = mid;
        for (let d = 0; d <= mid; d++) {
          if (cps[mid - d] === " ") { cut = mid - d; break; }
          if (cps[mid + d] === " ") { cut = mid + d; break; }
        }
        const two = [cps.slice(0, cut).join("").trim(), cps.slice(cut).join("").trim()].filter((l) => l);
        if (!fits(lines, 22)) lines = two;
      }
      let px = 30;
      while (px > 14 && !fits(lines, px)) px -= 2;
      fits(lines, px);
      return { lines, px };
    }

    const texScale = VIZ.labelScale(n);
    function agentTexture(agent, a) {
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(TEX_W * texScale);
      canvas.height = Math.round(TEX_H * texScale);
      const ctx = canvas.getContext("2d");
      ctx.scale(texScale, texScale); // drawn in TEX_W x TEX_H units at any resolution
      const hh = Number.isInteger(agent.household) && agent.household >= 0 ? HOUSEHOLD_COLOURS[agent.household % HOUSEHOLD_COLOURS.length] : NO_HOUSEHOLD;
      const body = "#" + hh.toString(16).padStart(6, "0");
      const box = (colour, x, y, w, h) => {
        ctx.fillStyle = "#1b1f24";
        ctx.fillRect(x - 3, y - 3, w + 6, h + 6);
        ctx.fillStyle = colour;
        ctx.fillRect(x, y, w, h);
      };
      // The figure fills the lower 60% (feet at the bottom edge). Everything is drawn on a 2-unit
      // grid in flat colours with a dark outline: chunky pixels, a different person per agent.
      const look = VIZ.appearance(agent, a);
      const rect = (colour, x, y, w, h) => {
        ctx.fillStyle = colour;
        ctx.fillRect(x, y, w, h);
      };
      const INK = "#1b1f24";
      // hair behind the head: long hair falls past the shoulders
      if (look.hairStyle === "long") box(look.hair, 38, 84, 52, 56);
      // legs: trousers and shoes
      box(look.trousers, 42, 200, 18, 56);
      box(look.trousers, 68, 200, 18, 56);
      rect(look.shoes, 42, 244, 18, 12);
      rect(look.shoes, 68, 244, 18, 12);
      // shirt and sleeves in the household colour; a pattern is only a darker shade of it
      box(body, 34, 128, 60, 76);
      box(body, 14, 132, 16, 58);
      box(body, 98, 132, 16, 58);
      const shade = darker(hh);
      if (look.pattern === "stripes") {
        for (let y = 140; y < 200; y += 16) rect(shade, 37, y, 54, 6);
      } else if (look.pattern === "collar") {
        rect(shade, 37, 128, 54, 6);
        rect(shade, 46, 134, 10, 8);
        rect(shade, 72, 134, 10, 8);
      } else if (look.pattern === "buttons") {
        for (let y = 140; y < 200; y += 16) rect(shade, 61, y, 6, 6);
      }
      // hands
      rect(look.skin, 14, 178, 16, 12);
      rect(look.skin, 98, 178, 16, 12);
      // head
      box(look.skin, 42, 82, 44, 42);
      if (look.extra === "beard") {
        rect(look.hair, 42, 110, 44, 14);
        rect(look.skin, 54, 112, 20, 2);
      }
      if (look.extra === "freckles") {
        // a darker shade of this face's own skin, so they show on every skin tone
        const freckle = darker(parseInt(look.skin.slice(1), 16));
        for (const [fx, fy] of [[48, 106], [52, 110], [56, 106], [68, 106], [72, 110], [76, 106]]) rect(freckle, fx, fy, 2, 2);
      }
      // eyes: a coloured pupil with a white glint
      for (const ex of [52, 70]) {
        rect(look.eyes, ex, 98, 6, 6);
        rect("#ffffff", ex + 4, 98, 2, 2);
      }
      if (look.extra === "glasses") {
        for (const ex of [48, 66]) {
          rect(INK, ex, 94, 14, 2);
          rect(INK, ex, 106, 14, 2);
          rect(INK, ex, 94, 2, 14);
          rect(INK, ex + 12, 94, 2, 14);
        }
        rect(INK, 62, 98, 4, 2);
      }
      // mouth
      const mouth = look.extra === "beard" ? "#f2d9c4" : INK;
      if (look.mouth === "smile") {
        rect(mouth, 56, 114, 16, 2);
        rect(mouth, 52, 112, 4, 2);
        rect(mouth, 72, 112, 4, 2);
      } else if (look.mouth === "flat") {
        rect(mouth, 56, 114, 16, 2);
      } else if (look.mouth === "open") {
        rect(mouth, 58, 112, 12, 8);
        rect("#d9483b", 60, 116, 8, 4);
      } else {
        rect(mouth, 56, 114, 12, 2);
        rect(mouth, 68, 112, 6, 2);
      }
      // hair on top
      if (look.hairStyle === "short" || look.hairStyle === "long" || look.hairStyle === "bun") {
        box(look.hair, 40, 72, 48, 18);
        rect(look.hair, 40, 88, 8, 14);
        rect(look.hair, 80, 88, 8, 14);
        if (look.hairStyle === "bun") box(look.hair, 56, 62, 16, 12);
      } else if (look.hairStyle === "spiky") {
        box(look.hair, 40, 76, 48, 14);
        for (const [sx, sh] of [[42, 8], [52, 14], [62, 10], [72, 14], [80, 8]]) box(look.hair, sx, 76 - sh, 8, sh + 2);
      } else if (look.hairStyle === "cap") {
        box(look.hair, 40, 72, 48, 18);
        box(look.hair, 40, 86, 60, 6);
      }
      // The name above it, on a dark plate.
      const { lines, px } = nameLines(ctx, clipName(label(agent, a)));
      const lineH = px + 4;
      const plateH = lines.length * lineH + 6;
      ctx.fillStyle = "rgba(16, 22, 28, 0.9)";
      ctx.fillRect(0, 2, TEX_W, plateH);
      ctx.fillStyle = "#ffffff";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.direction = "ltr";
      lines.forEach((line, k) => ctx.fillText(line, TEX_W / 2, 6 + k * lineH, TEX_W - 6));
      const texture = new THREE.CanvasTexture(canvas);
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.anisotropy = 4;
      return texture;
    }

    const group = new THREE.Group();
    group.name = "agents";
    const sprites = agents.map((raw, a) => {
      const agent = raw && typeof raw === "object" ? raw : {};
      // not tone mapped: the figure and its mood tint keep their exact colours
      const material = new THREE.SpriteMaterial({ map: agentTexture(agent, a), alphaTest: 0.5, toneMapped: false });
      const sprite = new THREE.Sprite(material);
      sprite.name = "agent:" + (typeof agent.id === "string" ? agent.id : a);
      sprite.userData = { agent: a };
      sprite.center.set(0.5, 0);
      sprite.scale.set(SPRITE_W, SPRITE_H, 1);
      sprite.visible = false;
      group.add(sprite);
      return sprite;
    });
    world.scene.add(group);

    // One soft dark disc under each agent (instance a follows agent a), at every quality level: it
    // keeps a figure readable where there are no sun shadows. Scale 0 while hidden or unplaced.
    // Transparent, no depth write, drawn before the sprites, never picked.
    const groundTop = typeof VIZ.groundTops === "function" ? VIZ.groundTops(layout) : () => 0.03;
    const blobGeometry = new THREE.CircleGeometry(0.45, 16);
    blobGeometry.rotateX(-Math.PI / 2);
    const blobs = new THREE.InstancedMesh(
      blobGeometry,
      new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.28, depthWrite: false, toneMapped: false }),
      Math.max(n, 1)
    );
    blobs.name = "blob-shadows";
    blobs.count = n;
    blobs.renderOrder = -1;
    blobs.raycast = VIZ.noRaycast;
    blobs.frustumCulled = false;
    const blobAt = new Array(n).fill(null); // the [x, y, z] each blob was last set to, or null (scale 0)
    let blobOn = 0;
    const blobMatrix = new THREE.Matrix4();
    for (let a = 0; a < n; a++) blobs.setMatrixAt(a, blobMatrix.makeScale(0, 0, 0));
    world.scene.add(blobs);
    world.blobs = blobs;

    // --- production accessors ----------------------------------------------------------------

    VIZ.agentWorld = function (a) {
      const state = VIZ.state;
      return VIZ.agentPositionAt(a, state.tick, state.phase);
    };

    // A world point on screen, in CSS px relative to the viewport; null when it is behind the
    // camera or outside the near..far range (projected depth outside [-1, 1]), where the
    // projection would give a meaningless point. A point beside the view (x or y off screen)
    // gives coordinates outside the canvas rect. `rect` is the canvas's bounding rect when the
    // caller already has it (read once per frame), else it is read here.
    const projected = new THREE.Vector3();
    VIZ.project = function (x, y, z, rect) {
      const { camera, renderer } = world;
      camera.updateMatrixWorld();
      projected.set(x, y, z).project(camera);
      if (!(projected.z >= -1 && projected.z <= 1)) return null;
      const r = rect || renderer.domElement.getBoundingClientRect();
      return [r.left + ((projected.x + 1) / 2) * r.width, r.top + ((1 - projected.y) / 2) * r.height];
    };

    // The middle of agent a's figure on screen (VIZ.project); null while hidden or off the clip volume.
    VIZ.agentScreen = function (a) {
      const p = VIZ.agentWorld(a);
      return p ? VIZ.project(p[0], p[1] + FIGURE_MID, p[2]) : null;
    };

    // The mood tint shown for agent a at the shown tick, "#rrggbb", or null when it has none.
    VIZ.agentTint = function (a) {
      const c = tintAt(a, VIZ.state.tick);
      return c ? "#" + c.getHexString() : null;
    };

    // A sentence for the scene's text alternative: where the agents are at tick index i, then,
    // place by place, who is there (display names and location names clipped as on screen), at
    // most SUMMARY_NAMES names in all, the rest counted ("and k more"). Plain text: the caller
    // sets it as textContent.
    VIZ.describeAgents = function (i) {
      if (!ticks[i]) return "";
      const counts = new Map();
      let missing = 0; // no logged location
      let unplaced = 0; // a logged location the layout does not have
      for (let a = 0; a < n; a++) {
        const logged = Array.isArray(ticks[i].loc) ? ticks[i].loc[a] : null;
        const id = locAt(i, a);
        if (id !== null) counts.set(id, (counts.get(id) || 0) + 1);
        else if (typeof logged === "string") unplaced++;
        else missing++;
      }
      const plural = (k, word) => k + " " + word + (k === 1 ? "" : "s");
      const parts = [];
      if (counts.size) {
        let busiest = null;
        for (const id of [...counts.keys()].sort()) if (busiest === null || counts.get(id) > counts.get(busiest)) busiest = id;
        const placed = n - missing - unplaced;
        parts.push(plural(placed, "agent") + " at " + plural(counts.size, "location") + ", most at " + clipName(frames.get(busiest).name) + " (" + counts.get(busiest) + ").");
      }
      if (missing) parts.push(plural(missing, "agent") + " without a logged location.");
      if (unplaced) parts.push(plural(unplaced, "agent") + " at a logged location the layout does not have (not shown).");
      parts.push(...whoIsWhere(i));
      return parts.join(" ");
    };

    // "At <place>: <name>, <name>." per location (by name, agents in index order), then the
    // agents at a location the layout lacks and those without one; SUMMARY_NAMES names at most.
    function whoIsWhere(i) {
      const byPlace = new Map(); // location id -> agent indices (two places may share a name)
      const unplaced = []; // agent indices, each listed with its logged location id
      const missing = [];
      for (let a = 0; a < n; a++) {
        const logged = Array.isArray(ticks[i].loc) ? ticks[i].loc[a] : null;
        const id = locAt(i, a);
        if (id !== null) {
          if (!byPlace.has(id)) byPlace.set(id, []);
          byPlace.get(id).push(a);
        } else if (typeof logged === "string") unplaced.push(a);
        else missing.push(a);
      }
      const cmp = (x, y) => (x < y ? -1 : x > y ? 1 : 0);
      const places = [...byPlace.keys()].sort((x, y) => cmp(frames.get(x).name, frames.get(y).name) || cmp(x, y));
      const groups = places.map((id) => ["At " + clipName(frames.get(id).name), byPlace.get(id)]);
      if (unplaced.length) groups.push(["At a location the layout does not have", unplaced]);
      if (missing.length) groups.push(["No logged location", missing]);
      const out = [];
      let named = 0;
      for (const [heading, list] of groups) {
        if (named >= SUMMARY_NAMES) break;
        const shown = list.slice(0, SUMMARY_NAMES - named);
        named += shown.length;
        const withId = heading.startsWith("At a location the layout");
        out.push(heading + ": " + shown.map((a) => displayName(a) + (withId ? " (" + clipName(ticks[i].loc[a]) + ")" : "")).join(", ") + ".");
      }
      if (named < n) out.push("And " + (n - named) + " more.");
      return out;
    }

    function displayName(a) {
      const raw = agents[a];
      return clipName(label(raw && typeof raw === "object" ? raw : {}, a));
    }

    test.agentCount = () => sprites.length;
    test.spriteWidth = () => sprites.reduce((w, s) => Math.max(w, s.scale.x), 0);
    test.agentWorld = (a) => VIZ.agentWorld(a);
    test.agentScreen = (a) => VIZ.agentScreen(a);
    test.labelTextureSize = () => (sprites.length ? [sprites[0].material.map.image.width, sprites[0].material.map.image.height] : null);
    test.slotCacheSize = () => slotCache.size;
    test.slotProbes = () => slotProbes;
    test.blobCount = () => blobOn;
    test.appearance = (a) => VIZ.appearance(agents[a], a);
    // A pixel of agent a's sprite texture, as "#rrggbb", at (x, y) in drawing units (0-127, 0-255).
    test.texturePixel = (a, x, y) => {
      const image = sprites[a].material.map.image;
      const d = image.getContext("2d").getImageData(Math.floor(x * texScale), Math.floor(y * texScale), 1, 1).data;
      return "#" + [d[0], d[1], d[2]].map((v) => v.toString(16).padStart(2, "0")).join("");
    };

    // Each frame: place every sprite; on a tick change, re-tint. Ask for a render when anything moved.
    let tinted = null;
    VIZ.frameHooks.push((i, phase) => {
      let changed = false;
      let blobsMoved = false;
      sprites.forEach((sprite, a) => {
        const p = VIZ.agentPositionAt(a, i, phase);
        const visible = p !== null;
        const was = blobAt[a];
        if (p === null ? was !== null : was === null || was[0] !== p[0] || was[2] !== p[2]) {
          if (p === null) blobMatrix.makeScale(0, 0, 0);
          else blobMatrix.makeTranslation(p[0], groundTop(p[0], p[2]), p[2]);
          blobs.setMatrixAt(a, blobMatrix);
          blobOn += (p === null ? 0 : 1) - (was === null ? 0 : 1);
          blobAt[a] = p === null ? null : [p[0], p[1], p[2]];
          blobsMoved = true;
        }
        if (sprite.visible !== visible) {
          sprite.visible = visible;
          changed = true;
        }
        if (visible && (sprite.position.x !== p[0] || sprite.position.y !== p[1] || sprite.position.z !== p[2])) {
          sprite.position.set(p[0], p[1], p[2]);
          changed = true;
        }
      });
      if (blobsMoved) {
        blobs.instanceMatrix.needsUpdate = true;
        changed = true;
      }
      if (tinted !== i) {
        tinted = i;
        sprites.forEach((sprite, a) => {
          const c = tintAt(a, i);
          sprite.material.color.copy(c || WHITE);
        });
        changed = true;
      }
      if (changed) VIZ.requestRender();
    });
  });
})();
