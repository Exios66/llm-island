"use strict";
// Social replay: speech bubbles and tone arcs for the conversations of the shown tick, the shock
// banner and the rings under the agents a shock targets or is about, resource piles with ledger
// floaters, and rule signs with vote marks.
//
// VIZ.renderSocial(t, phase) recomputes everything it shows from the digest for (t, phase) on
// every call; it keeps no model state between calls, so scrubbing anywhere shows exactly what a
// fresh load would. Only the DOM nodes and 3D objects are kept, reconciled by key (conversation,
// shock, agent, resource, rule), and text is rewritten only when it changed.
// t is an index into digest.ticks (as VIZ.state.tick is); records are matched on ticks[t].t.
// Log text reaches the page through textContent, a title attribute or canvas fillText only.
(function () {
  const UTTER_START = 0.4; // utterances are spread over phase 0.4..1 (agents walk before that)
  const HEAD_Y = 1.95; // world height just above an agent's name plate
  const ARC_Y = 1.0; // arcs leave and reach the agents at this height
  const ARC_STEP = 0.17; // distance between arc voxels
  const ARC_VOXEL = 0.15;
  const RING_RADIUS = 0.45; // < half the 1.1 slot spacing, so neighbouring rings never touch
  const RING_VOXELS = 14;
  const ABOUT_Y = 2.15; // the "about" ring floats above the head
  const MAX_LAYERS = 8;
  const PILE_VOXEL = 0.42;
  const PILE_LAYER = 0.3;
  const OMITTED = "(text omitted: run too large)";
  const NO_TEXT = "(no text logged)";
  // warm, supportive, neutral, dismissive, hostile: green -> grey-blue -> red.
  const TONE_COLOURS = { warm: 0x2e9e4a, supportive: 0x63ae8c, neutral: 0x7d93aa, dismissive: 0xd9784a, hostile: 0xd6342c };
  const UNRATED = 0x9a9a9a;
  const TARGET_RING = 0xd62828;
  const ABOUT_RING = 0xff8c1a;
  const PILE_COLOURS = [0xc98b3c, 0x8a6bd1, 0x3f9fc4, 0x6fae3f, 0xc4508a, 0xb7a33a];
  const STATUS = { proposed: "pending", adopted: "adopted", rejected: "rejected" };
  const PENDING_SIGNS = 3; // pending rule signs drawn per location, the most recent; the rest share one "+k more pending" board

  function finite(v) {
    return typeof v === "number" && Number.isFinite(v);
  }

  function agentIndex(a, n) {
    return Number.isInteger(a) && a >= 0 && a < n;
  }

  // A logged value as text: strings as they are, anything else as JSON.
  function display(v) {
    if (typeof v === "string") return v;
    return v === undefined ? "(not logged)" : JSON.stringify(v);
  }

  // Shock details as readable text, never JSON. Agents and scopes are named from the digest
  // with the logged id kept ("Ann Lee (a00)", "group Garden Club (g00)"; the id alone when the
  // digest has no name for it), lists are joined by commas, any other object is shown as
  // "key: value" pairs (in parentheses when nested). `role` says what a string holds: an agent
  // id, a workplace id, or plain text; job_loss `workplaces` maps agent ids to workplace ids, and
  // each leader_change `left` entry is a workplace id with its leader.
  const AGENT_KEYS = new Set(["agent", "about", "leader", "not_employed"]);
  function isScope(v) {
    return v !== null && typeof v === "object" && !Array.isArray(v) && Object.keys(v).length === 2 &&
      typeof v.kind === "string" && typeof v.id === "string";
  }
  function roleOf(key, parent) {
    if (AGENT_KEYS.has(key)) return "agent";
    if (key === "workplaces" || key === "left") return key;
    if (key === "id" && parent === "left") return "workplace";
    return null;
  }
  function detailText(v, role, names) {
    if (typeof v === "string") return role === "agent" ? names.agent(v) : role === "workplace" ? names.scope("workplace", v) : v;
    if (v === null || v === undefined) return "none";
    if (typeof v !== "object") return String(v);
    if (Array.isArray(v)) return v.length ? v.map((x) => nestedText(x, role, names)).join(", ") : "none";
    if (isScope(v)) return names.scope(v.kind, v.id);
    const keys = Object.keys(v);
    if (!keys.length) return "none";
    if (role === "workplaces") return keys.map((k) => names.agent(k) + ": " + nestedText(v[k], "workplace", names)).join(", ");
    return keys.map((k) => k + ": " + nestedText(v[k], roleOf(k, role), names)).join(", ");
  }
  function nestedText(v, role, names) {
    const text = detailText(v, role, names);
    const pairs = v !== null && typeof v === "object" && !Array.isArray(v) && !isScope(v) && Object.keys(v).length > 0;
    return pairs ? "(" + text + ")" : text;
  }

  // What a text field shows: omitted at no_text, a marker when the log has none, else the text.
  function shownText(text, detail) {
    if (typeof text !== "string") return NO_TEXT;
    if (text === "" && detail === "no_text") return OMITTED;
    return text;
  }

  // --- pure functions of the digest -----------------------------------------------------------

  function indexDigest(digest) {
    const n = Array.isArray(digest.agents) ? digest.agents.length : 0;
    const ticks = Array.isArray(digest.ticks) ? digest.ticks : [];
    const byT = (rows, keyOf) => {
      const map = new Map();
      rows.forEach((row, i) => {
        const t = keyOf(row);
        if (!finite(t)) return;
        if (!map.has(t)) map.set(t, []);
        map.get(t).push([i, row]);
      });
      return map;
    };
    const obj = (x) => x !== null && typeof x === "object" && !Array.isArray(x);
    const conversations = (Array.isArray(digest.conversations) ? digest.conversations : []).filter(obj);
    const shocks = (Array.isArray(digest.shocks) ? digest.shocks : []).filter(obj);
    const resources = (Array.isArray(digest.resources) ? digest.resources : []).filter(obj);
    const rules = (Array.isArray(digest.rules) ? digest.rules : []).filter(obj);
    const votes = (Array.isArray(digest.votes) ? digest.votes : []).filter(
      (v) => obj(v) && finite(v.t) && agentIndex(v.a, n) && typeof v.rule === "string" && typeof v.yes === "boolean"
    );
    const lastTickOfDay = new Map();
    for (const row of ticks) {
      if (row && finite(row.t) && row.day !== null && row.day !== undefined) {
        lastTickOfDay.set(row.day, Math.max(row.t, lastTickOfDay.has(row.day) ? lastTickOfDay.get(row.day) : row.t));
      }
    }
    const lastT = ticks.length && ticks[ticks.length - 1] && finite(ticks[ticks.length - 1].t) ? ticks[ticks.length - 1].t : null;

    // Names for the shock details: agents by id, groups and workplaces by scope id.
    const agentNames = new Map();
    for (const g of Array.isArray(digest.agents) ? digest.agents : []) {
      if (obj(g) && typeof g.id === "string" && typeof g.name === "string" && g.name !== "" && !agentNames.has(g.id)) agentNames.set(g.id, g.name);
    }
    const scopeNames = { group: new Map(), workplace: new Map() };
    for (const kind of Object.keys(scopeNames)) {
      for (const x of Array.isArray(digest[kind + "s"]) ? digest[kind + "s"] : []) {
        if (obj(x) && typeof x.id === "string" && typeof x.name === "string" && x.name !== "" && !scopeNames[kind].has(x.id)) {
          scopeNames[kind].set(x.id, x.name);
        }
      }
    }
    const named = (name, id) => (name !== undefined && name !== id ? name + " (" + id + ")" : id);
    const names = {
      agent: (id) => named(agentNames.get(id), id),
      scope: (kind, id) => kind + " " + named(Object.prototype.hasOwnProperty.call(scopeNames, kind) ? scopeNames[kind].get(id) : undefined, id),
    };

    // Rule signs: one per rule id that has a `proposed` record, at that record's location, from
    // its tick through the tick of the first closing record after it (else the last tick).
    const signs = [];
    const seen = new Set();
    for (const r of rules) {
      if (r.event !== "proposed" || typeof r.id !== "string" || !finite(r.t) || seen.has(r.id)) continue;
      seen.add(r.id);
      const records = rules.filter((x) => x.id === r.id && finite(x.t));
      const close = records.find((x) => (x.event === "adopted" || x.event === "rejected") && x.t >= r.t);
      signs.push({
        id: r.id,
        loc: typeof r.loc === "string" ? r.loc : null,
        from: r.t,
        to: close ? close.t : lastT,
        resource: r.resource,
        cap: r.cap,
        proposer: agentIndex(r.proposer, n) ? r.proposer : null,
        records,
        votes: votes.filter((v) => v.rule === r.id),
      });
    }

    // Piles: the logged stock points of each resource, shock points before state rows of the
    // same tick (a tick's shocks run at its start, its state rows are written at its end).
    // A resource without a string id cannot be named or anchored: it is skipped, not labelled.
    const piles = [];
    resources.forEach((res, k) => {
      if (typeof res.id !== "string") return;
      const points = [];
      (Array.isArray(res.shock_stock) ? res.shock_stock : []).forEach((s, i) => {
        if (Array.isArray(s) && finite(s[0]) && finite(s[1])) points.push({ t: s[0], q: s[1], order: [0, i], derived: s[2] === true, kind: "shock" });
      });
      (Array.isArray(res.states) ? res.states : []).forEach((s, i) => {
        if (Array.isArray(s) && finite(s[0]) && finite(s[1])) points.push({ t: s[0], q: s[1], order: [1, i], derived: false, kind: "state" });
      });
      points.sort((a, b) => a.t - b.t || a.order[0] - b.order[0] || a.order[1] - b.order[1]);
      const values = [res.init_capacity, res.initial];
      for (const s of Array.isArray(res.states) ? res.states : []) if (Array.isArray(s)) values.push(s[1], s[2]);
      for (const s of Array.isArray(res.shock_stock) ? res.shock_stock : []) if (Array.isArray(s)) values.push(s[1]);
      const scale = values.filter(finite).reduce((m, v) => Math.max(m, v), -Infinity);
      const ledger = (Array.isArray(res.ledger) ? res.ledger : []).filter(
        (l) => Array.isArray(l) && finite(l[0]) && agentIndex(l[1], n) && finite(l[3])
      );
      piles.push({
        id: res.id,
        name: typeof res.name === "string" ? res.name : res.id,
        colour: PILE_COLOURS[k % PILE_COLOURS.length],
        points,
        initial: finite(res.initial) ? res.initial : null,
        scale: Number.isFinite(scale) ? scale : null,
        ledger: byT(ledger, (l) => l[0]),
      });
    });

    return {
      n,
      ticks,
      detail: digest.meta && typeof digest.meta.detail === "string" ? digest.meta.detail : "full",
      names,
      conversations: byT(conversations, (c) => c.t),
      shocks,
      shocksAt: byT(shocks, (s) => s.t),
      lastTickOfDay,
      piles,
      signs,
      votesAt: byT(votes, (v) => v.t),
    };
  }

  // The stock a pile shows at tick value T: the latest logged point at <= T, else the configured
  // initial stock, else none. With its provenance (`note`, shown in the label; `title`, the long
  // form kept as the label's title attribute) and voxel layers.
  function pileAt(pile, T) {
    let point = null;
    for (const p of pile.points) if (p.t <= T) point = p;
    let stock = null;
    let title = null;
    let note = null;
    if (point) {
      stock = point.q;
      if (point.derived) {
        title = "clamped to capacity " + String(point.q) + " by a shock (derived)";
        note = "derived, tick " + point.t;
      } else if (point.kind === "shock") {
        title = "stock as of tick " + point.t + " (set by a shock)";
        note = "shock, tick " + point.t;
      } else {
        title = "stock as of tick " + point.t;
        note = "tick " + point.t;
      }
    } else if (pile.initial !== null) {
      stock = pile.initial;
      title = "initial stock from config";
      note = "config";
    }
    if (stock === null) return null;
    const layers = pile.scale !== null && pile.scale > 0 ? Math.min(MAX_LAYERS, Math.max(0, Math.round((MAX_LAYERS * stock) / pile.scale))) : 0;
    return { stock, layers, title, note };
  }

  // Which utterance of a conversation is due at `phase`: none while agents walk (phase < 0.4),
  // then each in turn over 0.4..1, the last one at phase 1.
  function dueUtterance(count, phase) {
    if (!count) return -1;
    const p = finite(phase) ? Math.min(Math.max(phase, 0), 1) : 1;
    if (p >= 1) return count - 1;
    if (p < UTTER_START) return -1;
    return Math.min(count - 1, Math.floor(((p - UTTER_START) / (1 - UTTER_START)) * count));
  }

  // The sign boards per location, in order of first appearance: every decided sign (shown at its
  // closing tick, as before), then the PENDING_SIGNS most recent pending ones (latest proposal
  // first; a later record first on a tie); the other pending rules are not drawn but counted, by
  // id, on one "+k more pending" board after them (and named in the scene summary).
  function signBoards(signs) {
    const byLoc = new Map();
    signs.forEach((s, k) => {
      if (!byLoc.has(s.loc)) byLoc.set(s.loc, []);
      byLoc.get(s.loc).push([k, s]);
    });
    const boards = [];
    for (const [loc, list] of byLoc) {
      const pending = list.filter(([, s]) => s.status === "pending").sort((x, y) => y[1].from - x[1].from || y[0] - x[0]);
      const decided = list.filter(([, s]) => s.status !== "pending");
      boards.push({
        loc,
        shown: decided.concat(pending.slice(0, PENDING_SIGNS)).map(([, s]) => s),
        hidden: pending.slice(PENDING_SIGNS).map(([, s]) => s.id),
      });
    }
    return boards;
  }

  // The lines of a "+k more pending" board: the count, then the hidden rules' ids (latest first,
  // each clipped to MORE_ID code points) joined by commas, at most MORE_CHARS code points a line
  // on MORE_LINES lines; when they do not all fit, the last line ends in "…".
  const MORE_LINES = 3;
  const MORE_CHARS = 20;
  const MORE_ID = 12;
  function moreLines(ids) {
    const cps = (x) => [...x].length;
    const clipId = (id) => (cps(id) > MORE_ID ? [...id].slice(0, MORE_ID).join("") + "…" : id);
    const tokens = ids.map((id) => clipId(String(id)));
    const lines = [];
    let k = 0;
    while (k < tokens.length && lines.length < MORE_LINES) {
      let line = tokens[k++];
      while (k < tokens.length && cps(line + ", " + tokens[k]) <= MORE_CHARS) line += ", " + tokens[k++];
      lines.push(line);
    }
    if (k < tokens.length) {
      const last = lines.pop().split(", ");
      while (last.length && cps(last.join(", ") + ", …") > MORE_CHARS) last.pop();
      lines.push(last.length ? last.join(", ") + ", …" : "…");
    }
    return ["+" + ids.length + " more pending"].concat(lines);
  }

  // Everything shown at tick index i that does not depend on the phase.
  function tickView(ix, i) {
    const row = ix.ticks[i];
    const T = row && finite(row.t) ? row.t : null;
    const view = { T, time: row && typeof row.time === "string" ? row.time : null, banner: [], targets: new Set(), about: new Set(),
                   piles: [], floaters: [], votes: [], signs: [], boards: [] };
    const inRange = (list) => (Array.isArray(list) ? list.filter((a) => agentIndex(a, ix.n)) : []);
    if (T !== null) {
      for (const [k, s] of ix.shocksAt.get(T) || []) {
        const lines = [display(s.type) + (view.time ? " · " + view.time : "")];
        if (s.details !== null && typeof s.details === "object" && !Array.isArray(s.details)) {
          for (const key of Object.keys(s.details)) lines.push(key + ": " + detailText(s.details[key], roleOf(key, null), ix.names));
        } else if (s.details !== null && s.details !== undefined) {
          lines.push("details: " + detailText(s.details, null, ix.names));
        }
        view.banner.push({ key: "s" + k, lines });
      }
      // Rings: from the shock's tick through the last tick of its day (only its tick when the
      // day is not logged).
      for (const s of ix.shocks) {
        if (!finite(s.t) || s.t > T) continue;
        const end = ix.lastTickOfDay.has(s.day) ? ix.lastTickOfDay.get(s.day) : s.t;
        if (T > end) continue;
        for (const a of inRange(s.targets)) view.targets.add(a);
        for (const a of inRange(s.about)) view.about.add(a);
      }
      for (const pile of ix.piles) {
        for (const [k, l] of pile.ledger.get(T) || []) {
          const sign = l[2] === "contribute" ? "+" : l[2] === "take" ? "−" : display(l[2]) + " ";
          view.floaters.push({ key: pile.id + "\u0000" + k, a: l[1], text: sign + String(l[3]) + " " + pile.name + (l[4] === true ? " 🔒" : "") });
        }
      }
      for (const [k, v] of ix.votesAt.get(T) || []) view.votes.push({ key: "v" + k, a: v.a, yes: v.yes });
      for (const sign of ix.signs) {
        if (sign.loc === null || T < sign.from || (sign.to !== null && T > sign.to)) continue;
        let status = null;
        for (const r of sign.records) if (r.t <= T) status = STATUS[r.event] || display(r.event);
        const map = new Map();
        if (sign.proposer !== null) map.set(sign.proposer, true);
        for (const v of sign.votes) if (v.t <= T) map.set(v.a, v.yes);
        let yes = 0;
        for (const value of map.values()) if (value) yes++;
        view.signs.push({ id: sign.id, loc: sign.loc, from: sign.from, status, yes, no: map.size - yes, resource: sign.resource, cap: sign.cap });
      }
    }
    view.boards = signBoards(view.signs);
    // A pile shows its configured initial stock at any tick, even when no tick is logged.
    for (const pile of ix.piles) {
      const shown = pileAt(pile, T === null ? -Infinity : T);
      if (shown) view.piles.push(Object.assign({ id: pile.id }, shown));
    }
    return view;
  }

  VIZ.modules.push(function initSocial(THREE, digest) {
    const test = window.vizTest;
    const ix = indexDigest(digest);
    const world = VIZ.world;
    const layout = digest.layout && typeof digest.layout === "object" ? digest.layout : {};
    const group = new THREE.Group();
    group.name = "social";
    world.scene.add(group);
    const cube = new THREE.BoxGeometry(1, 1, 1);
    // Tone arcs keep their exact tone colours: their material is not tone mapped.
    const arcMaterial = new THREE.MeshLambertMaterial({ color: 0xffffff, toneMapped: false });
    const matrix = new THREE.Matrix4();
    const colour = new THREE.Color();

    const layers = {
      bubbles: document.getElementById("bubbles"),
      banner: document.getElementById("banner"),
      floaters: VIZ.el("div", { attrs: { id: "floaters" } }),
      piles: VIZ.el("div", { attrs: { id: "pile-labels" } }),
    };
    layers.banner.hidden = true;
    const main = document.getElementById("main");
    // Over the bubbles, so a bubble never hides a pile's stock label (both are click-through).
    main.insertBefore(layers.piles, layers.banner);
    main.insertBefore(layers.floaters, layers.banner);

    // One scrubber mark per shock (a datalist the range input draws as tick marks).
    const marks = VIZ.el("datalist", { attrs: { id: "shock-ticks" } });
    ix.shocks.forEach((s) => {
      const i = ix.ticks.findIndex((row) => row && row.t === s.t);
      if (i >= 0) marks.appendChild(VIZ.el("option", { cls: "logtext", attrs: { value: i, label: display(s.type) } }));
    });
    const scrub = document.getElementById("scrub");
    scrub.parentNode.insertBefore(marks, scrub.nextSibling);
    if (marks.childElementCount) scrub.setAttribute("list", "shock-ticks");

    // World point -> CSS px in the overlay layers (VIZ.project, relative to #main); null behind
    // the camera or outside the clip volume. The rects are read once per renderSocial call,
    // before any node is moved.
    let origin = null;
    let rect = null;
    function screen(x, y, z) {
      const xy = VIZ.project(x, y, z, rect);
      return xy ? [xy[0] - origin.left, xy[1] - origin.top] : null;
    }

    function placeNode(node, xy) {
      if (!xy) {
        if (!node.hidden) node.hidden = true;
        return;
      }
      if (node.hidden) node.hidden = false;
      const transform = "translate(" + xy[0].toFixed(1) + "px, " + xy[1].toFixed(1) + "px)";
      if (node.style.transform !== transform) node.style.transform = transform;
    }

    // A bubble sits centred above its anchor (CSS translate -50% -100%). When the anchor is on
    // screen the box is kept inside the layer, BUBBLE_MARGIN px from its edges, so a speaker near
    // an edge does not get a clipped bubble: the anchor moves only as far as that needs (a box
    // wider or taller than the layer is centred, or put at the top). An anchor off screen is left
    // where it is (its bubble stays out of view, as its speaker is).
    const BUBBLE_MARGIN = 4;
    const bubbleAnchors = new WeakMap(); // node -> the anchor it was given, for the tests
    function clampBubble(xy, w, h, W, H) {
      const lo = (size, span) => Math.min(size + BUBBLE_MARGIN, span);
      const x = w + 2 * BUBBLE_MARGIN > W ? W / 2 : Math.min(Math.max(xy[0], w / 2 + BUBBLE_MARGIN), W - w / 2 - BUBBLE_MARGIN);
      const y = h + 2 * BUBBLE_MARGIN > H ? lo(h, H) : Math.min(Math.max(xy[1], h + BUBBLE_MARGIN), H - BUBBLE_MARGIN);
      return [x, y];
    }
    function placeBubble(node, xy) {
      bubbleAnchors.set(node, xy);
      placeNode(node, xy);
      if (!xy) return;
      const W = layers.bubbles.clientWidth;
      const H = layers.bubbles.clientHeight;
      if (!(xy[0] >= 0 && xy[0] <= W && xy[1] >= 0 && xy[1] <= H)) return;
      const clamped = clampBubble(xy, node.offsetWidth, node.offsetHeight, W, H);
      if (clamped[0] !== xy[0] || clamped[1] !== xy[1]) placeNode(node, clamped);
    }

    // Reconcile keyed DOM nodes in a layer: create, update text, remove stale.
    function reconcile(map, layer, items, make) {
      const keep = new Set();
      for (const item of items) {
        keep.add(item.key);
        let node = map.get(item.key);
        if (!node) {
          node = make(item);
          map.set(item.key, node);
          layer.appendChild(node);
        }
        item.node = node;
      }
      for (const [key, node] of map) {
        if (!keep.has(key)) {
          node.remove();
          map.delete(key);
        }
      }
    }

    function setText(node, text) {
      if (node.textContent !== text) node.textContent = text;
    }

    // Where a location puts things beside its door: dx along the facade, dz out from it.
    function besideDoor(loc, dx, dz) {
      const f = typeof VIZ.doorFrame === "function" ? VIZ.doorFrame(loc) : null;
      if (f) return [f.door[0] + dx * f.tx + dz * f.nx, f.door[1] + dx * f.tz + dz * f.nz];
      return null;
    }

    // --- bubbles and arcs ---------------------------------------------------------------------
    const bubbleNodes = new Map();
    let arcMesh = null;
    let arcKey = null;
    let arcCount = 0;

    function arcVoxels(from, to, dashed) {
      const a = new THREE.Vector3(from[0], ARC_Y, from[2]);
      const b = new THREE.Vector3(to[0], ARC_Y, to[2]);
      const dist = a.distanceTo(b);
      const mid = a.clone().add(b).multiplyScalar(0.5);
      mid.y += 0.6 + 0.3 * dist;
      const curve = new THREE.QuadraticBezierCurve3(a, mid, b);
      const steps = Math.max(4, Math.ceil(curve.getLength() / ARC_STEP));
      const out = [];
      for (let k = 1; k < steps; k++) if (!dashed || k % 4 < 2) out.push(curve.getPointAt(k / steps));
      return out;
    }

    function drawArcs(arcs, t, phase) {
      const voxels = [];
      let count = 0;
      for (const arc of arcs) {
        const from = VIZ.agentPositionAt(arc.from, t, phase);
        const to = VIZ.agentPositionAt(arc.to, t, phase);
        if (!from || !to) continue;
        count++;
        const hex = Object.prototype.hasOwnProperty.call(TONE_COLOURS, arc.tone) ? TONE_COLOURS[arc.tone] : UNRATED;
        for (const p of arcVoxels(from, to, hex === UNRATED)) voxels.push([p, hex]);
      }
      if (!arcMesh || arcMesh.instanceMatrix.count < voxels.length) {
        if (arcMesh) {
          group.remove(arcMesh);
          arcMesh.dispose();
        }
        arcMesh = new THREE.InstancedMesh(cube, arcMaterial, Math.max(64, voxels.length * 2));
        arcMesh.name = "arcs";
        group.add(arcMesh);
      }
      voxels.forEach(([p, hex], k) => {
        matrix.makeScale(ARC_VOXEL, ARC_VOXEL, ARC_VOXEL).setPosition(p);
        arcMesh.setMatrixAt(k, matrix);
        arcMesh.setColorAt(k, colour.setHex(hex));
      });
      arcMesh.count = voxels.length;
      arcMesh.instanceMatrix.needsUpdate = true;
      if (arcMesh.instanceColor) arcMesh.instanceColor.needsUpdate = true;
      arcCount = count;
    }

    // --- rings --------------------------------------------------------------------------------
    // Rings, piles, vote glyphs and sign boards are not tone mapped: they keep their exact colours.
    const rings = { target: new Map(), about: new Map() };
    function ringMesh(kind, a) {
      let mesh = rings[kind].get(a);
      if (mesh) return mesh;
      const ringColour = kind === "target" ? TARGET_RING : ABOUT_RING;
      mesh = new THREE.InstancedMesh(cube, new THREE.MeshLambertMaterial({ color: ringColour, toneMapped: false }), RING_VOXELS);
      for (let k = 0; k < RING_VOXELS; k++) {
        const angle = (2 * Math.PI * k) / RING_VOXELS;
        matrix.makeScale(0.13, 0.08, 0.13).setPosition(RING_RADIUS * Math.cos(angle), 0, RING_RADIUS * Math.sin(angle));
        mesh.setMatrixAt(k, matrix);
      }
      mesh.instanceMatrix.needsUpdate = true;
      mesh.name = kind + "-ring:" + a;
      mesh.visible = false;
      group.add(mesh);
      rings[kind].set(a, mesh);
      return mesh;
    }

    // --- piles --------------------------------------------------------------------------------
    const piles = new Map(); // id -> {mesh, label, base: [x, z]}
    const anchors = layout.anchors && typeof layout.anchors === "object" ? layout.anchors : {};
    const perAnchor = new Map();
    for (const pile of ix.piles) {
      // No anchor, or an anchor the layout cannot place: no pile (its ledger floaters still show).
      const loc = Object.prototype.hasOwnProperty.call(anchors, pile.id) && typeof anchors[pile.id] === "string" ? anchors[pile.id] : null;
      const k = perAnchor.get(loc) || 0;
      const base = loc === null ? null : besideDoor(loc, 3.6 + 1.4 * k, 1.0);
      if (!base) continue;
      perAnchor.set(loc, k + 1);
      const mesh = new THREE.InstancedMesh(cube, new THREE.MeshLambertMaterial({ color: pile.colour, toneMapped: false }), MAX_LAYERS * 4);
      mesh.castShadow = true;
      for (let layer = 0; layer < MAX_LAYERS; layer++) {
        for (let c = 0; c < 4; c++) {
          const dx = (c % 2 ? 0.5 : -0.5) * PILE_VOXEL * 1.05;
          const dz = (c < 2 ? 0.5 : -0.5) * PILE_VOXEL * 1.05;
          matrix.makeScale(PILE_VOXEL, PILE_LAYER * 0.96, PILE_VOXEL).setPosition(dx, PILE_LAYER * (layer + 0.5), dz);
          mesh.setMatrixAt(layer * 4 + c, matrix);
          mesh.setColorAt(layer * 4 + c, colour.setHex(0xffffff).multiplyScalar(c === 1 || c === 2 ? 0.88 : 1));
        }
      }
      mesh.instanceMatrix.needsUpdate = true;
      mesh.position.set(base[0], 0.05, base[1]);
      mesh.count = 0;
      mesh.visible = false;
      mesh.name = "pile:" + pile.id;
      group.add(mesh);
      const label = VIZ.el("div", { cls: "pile-label logtext" });
      label.hidden = true;
      layers.piles.appendChild(label);
      piles.set(pile.id, { mesh, label, base, name: pile.name, shown: null });
    }

    // --- vote marks and signs -----------------------------------------------------------------
    function glyphTexture(glyph, bg) {
      const canvas = document.createElement("canvas");
      canvas.width = 64;
      canvas.height = 64;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#1b1f24";
      ctx.fillRect(0, 0, 64, 64);
      ctx.fillStyle = bg;
      ctx.fillRect(4, 4, 56, 56);
      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 44px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(glyph, 32, 35);
      const texture = new THREE.CanvasTexture(canvas);
      texture.colorSpace = THREE.SRGBColorSpace;
      return texture;
    }
    const voteMaterials = {
      yes: new THREE.SpriteMaterial({ map: glyphTexture("✓", "#2e9e4a"), toneMapped: false }),
      no: new THREE.SpriteMaterial({ map: glyphTexture("✗", "#d6342c"), toneMapped: false }),
    };
    const voteSprites = new Map(); // key -> sprite

    // Per sign only the board's material, canvas and texture are created (the post shares one
    // geometry and material); removeSign disposes them, so scrubbing across signs leaks nothing.
    const postMaterial = new THREE.MeshLambertMaterial({ color: 0x6b4a2b });
    const signs = new Map(); // rule id -> {group, board, canvas, texture, text, info}
    const moreSigns = new Map(); // location id -> the same, for its "+k more pending" board
    function makeSign(name) {
      const g = new THREE.Group();
      g.name = name;
      const post = new THREE.Mesh(cube, postMaterial);
      post.scale.set(0.16, 1.9, 0.16);
      post.position.y = 0.95;
      const canvas = document.createElement("canvas");
      canvas.width = 256;
      canvas.height = 160;
      const texture = new THREE.CanvasTexture(canvas);
      texture.colorSpace = THREE.SRGBColorSpace;
      const board = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, toneMapped: false }));
      board.center.set(0.5, 0);
      board.scale.set(2.4, 1.5, 1);
      board.position.y = 1.7;
      g.add(post, board);
      group.add(g);
      return { group: g, board, canvas, texture, text: null };
    }
    function drawSign(sign, lines) {
      const text = lines.join("\n");
      if (sign.text === text) return false;
      sign.text = text;
      const ctx = sign.canvas.getContext("2d");
      ctx.clearRect(0, 0, 256, 160);
      ctx.fillStyle = "#4a3320";
      ctx.fillRect(0, 0, 256, 160);
      ctx.fillStyle = "#f3e6c8";
      ctx.fillRect(6, 6, 244, 148);
      ctx.fillStyle = "#1b1f24";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.direction = "ltr";
      lines.forEach((line, k) => {
        ctx.font = (k === 0 ? "bold 30px" : "24px") + " system-ui, sans-serif";
        ctx.fillText(line, 128, 12 + k * 35, 232);
      });
      sign.texture.needsUpdate = true;
      return true;
    }

    // --- the frame hook -----------------------------------------------------------------------
    let tickKey = null;
    let memo = null; // tickView(ix, t) for the last t: a pure function of the digest, cached
    let current = null; // what the last call showed, read by vizTest
    const floaterNodes = new Map();
    const bannerNodes = new Map();
    let ringPositions = new Map();

    VIZ.renderSocial = function (t, phase) {
      let dirty = false;
      const p = finite(phase) ? Math.min(Math.max(phase, 0), 1) : 1;
      if (!memo || memo.t !== t) memo = { t, view: tickView(ix, t) };
      const view = memo.view;
      origin = main.getBoundingClientRect();
      rect = world.renderer.domElement.getBoundingClientRect();

      // Bubbles: the due utterance of each conversation at this tick, in digest order.
      const items = [];
      const arcs = [];
      const due = [];
      for (const [k, c] of view.T === null ? [] : ix.conversations.get(view.T) || []) {
        const utterances = Array.isArray(c.u) ? c.u : [];
        const u = dueUtterance(utterances.length, p);
        due.push(u);
        if (u < 0 || !utterances[u] || !agentIndex(utterances[u].s, ix.n)) continue;
        const speaker = utterances[u].s;
        items.push({ key: "c" + k, a: speaker, text: shownText(utterances[u].text, ix.detail) });
        for (const other of Array.isArray(c.p) ? c.p : []) {
          if (other !== speaker && agentIndex(other, ix.n)) arcs.push({ from: speaker, to: other, tone: utterances[u].tone });
        }
      }
      reconcile(bubbleNodes, layers.bubbles, items, () => VIZ.el("div", { cls: "bubble logtext" }));
      for (const item of items) {
        setText(item.node, item.text);
        const at = VIZ.agentPositionAt(item.a, t, p);
        placeBubble(item.node, at ? screen(at[0], at[1] + HEAD_Y, at[2]) : null);
      }
      const key = t + "|" + due.join(",");
      if (key !== arcKey) {
        arcKey = key;
        drawArcs(arcs, t, p);
        dirty = true;
      }

      // Banner: every shock logged at this tick.
      reconcile(bannerNodes, layers.banner, view.banner, (item) => {
        const box = VIZ.el("div", { cls: "shock" });
        item.lines.forEach((_, k) => box.appendChild(VIZ.el("div", { cls: "line logtext" + (k === 0 ? " title" : "") })));
        return box;
      });
      for (const item of view.banner) item.lines.forEach((line, k) => setText(item.node.children[k], line));
      const bannerShown = view.banner.length > 0;
      if (layers.banner.hidden === bannerShown) layers.banner.hidden = !bannerShown;

      // Rings follow their agents (who walk during phase < 0.4).
      const positions = new Map();
      for (const kind of ["target", "about"]) {
        const set = kind === "target" ? view.targets : view.about;
        for (const a of set) ringMesh(kind, a);
        for (const [a, mesh] of rings[kind]) {
          const at = set.has(a) ? VIZ.agentPositionAt(a, t, p) : null;
          const visible = at !== null;
          if (mesh.visible !== visible) {
            mesh.visible = visible;
            dirty = true;
          }
          if (visible) {
            const y = kind === "target" ? at[1] + 0.04 : at[1] + ABOUT_Y;
            positions.set(kind + a, at[0] + "," + y + "," + at[2]);
            if (ringPositions.get(kind + a) !== positions.get(kind + a)) {
              mesh.position.set(at[0], y, at[2]);
              dirty = true;
            }
          }
        }
      }
      ringPositions = positions;

      // Floaters: this tick's ledger rows, stacked over each agent, rising with the phase.
      reconcile(floaterNodes, layers.floaters, view.floaters, (item) =>
        VIZ.el("div", { cls: "floater logtext " + (item.text.startsWith("+") ? "gain" : "loss") }));
      const stack = new Map();
      for (const item of view.floaters) {
        setText(item.node, item.text);
        const k = stack.get(item.a) || 0;
        stack.set(item.a, k + 1);
        const at = VIZ.agentPositionAt(item.a, t, p);
        const xy = at ? screen(at[0], at[1] + HEAD_Y + 0.5, at[2]) : null;
        placeNode(item.node, xy ? [xy[0], xy[1] - 18 * k - 14 * p] : null);
      }

      if (t !== tickKey) {
        // Piles: the stock shown at this tick.
        const shownPiles = new Map(view.piles.map((x) => [x.id, x]));
        for (const [id, pile] of piles) {
          const s = shownPiles.get(id) || null;
          const count = s ? s.layers * 4 : 0;
          if (pile.mesh.count !== count || pile.mesh.visible !== (s !== null)) {
            pile.mesh.count = count;
            pile.mesh.visible = s !== null;
            dirty = true;
          }
          pile.shown = s;
          pile.label.hidden = s === null;
          if (s) {
            setText(pile.label, pile.name + " " + String(s.stock) + " · " + s.note);
            if (pile.label.getAttribute("title") !== s.title) pile.label.setAttribute("title", s.title);
          }
        }
        // Vote marks over each voter at the vote's tick.
        const keep = new Set(view.votes.map((v) => v.key));
        for (const [k, sprite] of voteSprites) {
          if (!keep.has(k)) {
            group.remove(sprite);
            voteSprites.delete(k);
            dirty = true;
          }
        }
        for (const v of view.votes) {
          let sprite = voteSprites.get(v.key);
          if (!sprite) {
            sprite = new THREE.Sprite(v.yes ? voteMaterials.yes : voteMaterials.no);
            sprite.scale.set(0.55, 0.55, 1);
            sprite.name = "vote:" + v.key;
            group.add(sprite);
            voteSprites.set(v.key, sprite);
            dirty = true;
          }
          sprite.userData = { a: v.a, yes: v.yes };
        }
        // Rule signs, beside the door of the proposal's location (one after another there), and
        // after them the location's "+k more pending" board when it has one.
        const shownSigns = new Set();
        const shownMore = new Set();
        const place = (map, key, name, base) => {
          let sign = map.get(key);
          if (!sign) {
            sign = makeSign(name);
            map.set(key, sign);
          }
          if (sign.group.position.x !== base[0] || sign.group.position.z !== base[1]) {
            sign.group.position.set(base[0], 0.05, base[1]);
            dirty = true;
          }
          return sign;
        };
        for (const board of view.boards) {
          const at = (k) => besideDoor(board.loc, -(3.6 + 1.6 * k), 1.0);
          if (!at(0)) continue;
          board.shown.forEach((s, k) => {
            shownSigns.add(s.id);
            const sign = place(signs, s.id, "sign:" + s.id, at(k));
            const cap = finite(s.cap) ? String(s.cap) : "?";
            const lines = [s.id, display(s.resource === null || s.resource === undefined ? "?" : s.resource) + " ≤ " + cap,
                           s.status === null ? "" : s.status, "yes " + s.yes + " · no " + s.no];
            if (drawSign(sign, lines)) dirty = true;
            sign.info = { loc: s.loc, status: s.status, yes: s.yes, no: s.no };
          });
          if (board.hidden.length) {
            shownMore.add(board.loc);
            const sign = place(moreSigns, board.loc, "signs-more:" + board.loc, at(board.shown.length));
            const lines = moreLines(board.hidden);
            if (drawSign(sign, lines)) dirty = true;
            sign.info = { loc: board.loc, more: board.hidden.length, ids: board.hidden.slice(), lines };
          }
        }
        for (const [map, keep] of [[signs, shownSigns], [moreSigns, shownMore]]) {
          for (const [key, sign] of map) {
            if (!keep.has(key)) {
              group.remove(sign.group);
              sign.board.material.dispose();
              sign.texture.dispose();
              map.delete(key);
              dirty = true;
            }
          }
        }
        tickKey = t;
      }
      for (const sprite of voteSprites.values()) {
        const at = VIZ.agentPositionAt(sprite.userData.a, t, p);
        const visible = at !== null;
        if (sprite.visible !== visible) {
          sprite.visible = visible;
          dirty = true;
        }
        const y = visible ? at[1] + HEAD_Y + 0.85 : 0;
        if (visible && (sprite.position.x !== at[0] || sprite.position.y !== y || sprite.position.z !== at[2])) {
          sprite.position.set(at[0], y, at[2]);
          dirty = true;
        }
      }
      for (const pile of piles.values()) {
        if (!pile.shown) continue;
        const top = PILE_LAYER * pile.shown.layers + 0.35;
        placeNode(pile.label, screen(pile.base[0], top, pile.base[1]));
      }
      current = { t, phase: p, view, arcs: arcCount, bubbles: items.map((item) => item.node) };
      if (dirty) VIZ.requestRender();
    };

    // A sentence for the scene's text alternative: the conversations, shocks and rule signs at
    // tick index i, from the digest.
    VIZ.describeSocial = function (i) {
      const view = tickView(ix, i);
      if (view.T === null) return "";
      const convs = (ix.conversations.get(view.T) || []).length;
      const parts = [convs + " conversation" + (convs === 1 ? "" : "s") + "."];
      const shocks = (ix.shocksAt.get(view.T) || []).map(([, s]) => display(s.type));
      if (shocks.length) parts.push("Shock: " + shocks.join(", ") + ".");
      if (view.signs.length) parts.push(view.signs.length + " rule sign" + (view.signs.length === 1 ? "" : "s") + ".");
      for (const board of view.boards) {
        if (!board.hidden.length) continue;
        const locations = layout.locations && typeof layout.locations === "object" ? layout.locations : {};
        const loc = Object.prototype.hasOwnProperty.call(locations, board.loc) ? locations[board.loc] : null;
        const where = loc && typeof loc.name === "string" ? loc.name : board.loc;
        parts.push("Pending rules on the “+" + board.hidden.length + " more pending” board at " + where + ": " + board.hidden.join(", ") + ".");
      }
      return parts.join(" ");
    };

    VIZ.frameHooks.push((t, phase) => VIZ.renderSocial(t, phase));

    // Test accessors read what is shown for the current tick and phase.
    function sync() {
      const state = VIZ.state;
      VIZ.renderSocial(state.tick, state.phase);
      return current;
    }
    test.visibleBubbles = () => {
      sync();
      return [...bubbleNodes.values()].filter((node) => !node.hidden).length;
    };
    test.bubbleTexts = () => sync().bubbles.map((node) => node.textContent);
    // Per shown bubble: its anchor and its box, in px relative to the bubble layer, and the layer's size.
    test.bubbleBoxes = () => {
      const shown = sync().bubbles.filter((node) => !node.hidden);
      const o = layers.bubbles.getBoundingClientRect();
      return { size: [layers.bubbles.clientWidth, layers.bubbles.clientHeight], boxes: shown.map((node) => {
        const r = node.getBoundingClientRect();
        return { anchor: bubbleAnchors.get(node) || null, box: [r.left - o.left, r.top - o.top, r.right - o.left, r.bottom - o.top] };
      }) };
    };
    test.arcCount = () => sync().arcs;
    test.bannerText = () => {
      sync();
      if (layers.banner.hidden) return null;
      return [...layers.banner.querySelectorAll(".line")].map((node) => node.textContent).join("\n");
    };
    const ringed = (kind) => {
      sync();
      return [...rings[kind]].filter(([, mesh]) => mesh.visible).map(([a]) => a).sort((x, y) => x - y);
    };
    test.markedAgents = () => ringed("target");
    test.aboutAgents = () => ringed("about");
    test.pileStock = (name) => {
      sync();
      const pile = piles.get(name);
      return pile && pile.shown ? pile.shown.stock : null;
    };
    test.pileHeight = (name) => {
      sync();
      const pile = piles.get(name);
      return pile && pile.shown ? pile.mesh.count / 4 : null;
    };
    test.pileTitle = (name) => {
      sync();
      const pile = piles.get(name);
      return pile && pile.shown ? pile.label.getAttribute("title") : null;
    };
    test.pileLabel = (name) => {
      sync();
      const pile = piles.get(name);
      return pile && pile.shown ? pile.label.textContent : null;
    };
    test.signCount = () => {
      sync();
      return signs.size;
    };
    test.signInfo = (id) => {
      sync();
      const sign = signs.get(id);
      return sign ? Object.assign({}, sign.info) : null;
    };
    test.moreLines = (ids) => moreLines(ids);
    // The "+k more pending" boards: {location id: {loc, more, ids, lines}}.
    test.moreSigns = () => {
      sync();
      return Object.fromEntries([...moreSigns].map(([loc, sign]) => [loc, Object.assign({}, sign.info)]));
    };
    test.floaterTexts = () => {
      sync();
      return [...layers.floaters.querySelectorAll(".floater")].map((node) => node.textContent);
    };
    test.voteMarks = () => {
      sync();
      return [...voteSprites.values()].filter((s) => s.visible).map((s) => [s.userData.a, s.userData.yes]);
    };
  });
})();
