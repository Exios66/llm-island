"use strict";
// Inspection: the agent panel (picked by a click on a sprite, or from the agent list), the follow
// camera and the relationship overlay.
//
// The panel shows, for the shown tick, only records logged at ticks <= that tick: the latest
// decision and its outcome, its thought and the latest reflection, the outgoing ties of the
// latest visible graph snapshot, and the agent's esm_affect mood points as a sparkline. Persona
// data is static; household, workplace and groups come from structure.json (written before tick
// 0), so they are labelled "at run start". Log text reaches the page through textContent only.
// t is an index into digest.ticks (as VIZ.state.tick is); records are matched on ticks[t].t.
(function () {
  const OMITTED = "(text omitted: run too large)";
  const THOUGHT_OMITTED = "omitted (run too large)";
  const NO_TEXT = "(no text logged)";
  const NOT_LOGGED = "not logged";
  const FOLLOW_RATE = 4; // per second: the follow closes 1 - e^(-4 dt) of the gap each frame
  // With prefers-reduced-motion: reduce the follow does not ease: the camera snaps to the agent.
  const REDUCED_MOTION = "(prefers-reduced-motion: reduce)";
  const OVERLAY_MIN = 20; // affinity x 100: a pair is drawn when either logged direction reaches it
  const LINE_Y = 1.0; // the overlay's ties run at this height above the agents' feet
  const STROKE_PX = 3; // CSS px: the coloured stroke of a tie
  const UNDER_PX = 6; // CSS px: the dark under-stroke beneath it
  const UNDER = [0.04, 0.06, 0.08, 0.55]; // the under-stroke's colour and opacity
  const SPARK_W = 280;
  const SPARK_H = 64;
  const SPARK_PAD = 6;
  const SVG_NS = "http://www.w3.org/2000/svg";
  const ALPHA_MIN = 128; // a sprite pixel takes a click when its alpha is at least this (alphaTest 0.5)
  const POSITIVE = [0x6b / 255, 0xff / 255, 0x8a / 255];
  const NEGATIVE = [0xff / 255, 0x3b / 255, 0x30 / 255];

  function finite(v) {
    return typeof v === "number" && Number.isFinite(v);
  }

  function isObject(x) {
    return x !== null && typeof x === "object" && !Array.isArray(x);
  }

  // A logged value as text: strings as they are, anything else as JSON.
  function display(v) {
    if (typeof v === "string") return v;
    return v === undefined || v === null ? NOT_LOGGED : JSON.stringify(v);
  }

  // A free-text field: omitted at no_text, a marker when the log has none, else the text.
  function shownText(text, detail) {
    if (typeof text !== "string") return NO_TEXT;
    if (text === "" && detail === "no_text") return OMITTED;
    return text;
  }

  // A persona text field: like shownText, but a missing field is "not logged".
  function personaText(text, detail) {
    return typeof text === "string" ? shownText(text, detail) : NOT_LOGGED;
  }

  function signed(x) {
    return (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(2);
  }

  VIZ.modules.push(function initPanel(THREE, digest) {
    const test = window.vizTest;
    const world = VIZ.world;
    const orbit = VIZ.orbit;
    const canvas = world.renderer.domElement;
    const ticks = Array.isArray(digest.ticks) ? digest.ticks : [];
    const agents = Array.isArray(digest.agents) ? digest.agents.map((g) => (isObject(g) ? g : {})) : [];
    const n = agents.length;
    const meta = isObject(digest.meta) ? digest.meta : {};
    const detail = meta.detail;
    const noStructure = Array.isArray(meta.missing) && meta.missing.includes("structure.json");
    const households = Array.isArray(digest.households) ? digest.households : [];
    const locations = isObject(digest.layout) && isObject(digest.layout.locations) ? digest.layout.locations : {};
    const isAgent = (a) => Number.isInteger(a) && a >= 0 && a < n;

    // --- the digest, indexed per agent ----------------------------------------------------------

    // Rows per agent, sorted by tick value (stable: same-tick rows keep their file order).
    function perAgent(rows, ok) {
      const out = Array.from({ length: n }, () => []);
      for (const row of Array.isArray(rows) ? rows : []) if (ok(row)) out[row.a].push(row);
      for (const list of out) list.sort((x, y) => x.t - y.t);
      return out;
    }
    const decisions = perAgent(digest.decisions, (d) => isObject(d) && finite(d.t) && isAgent(d.a));
    const reflections = perAgent(digest.reflections, (d) => isObject(d) && finite(d.t) && isAgent(d.a));
    const moods = perAgent(
      (Array.isArray(digest.mood) ? digest.mood : [])
        .filter((m) => Array.isArray(m) && finite(m[0]) && isAgent(m[1]) && finite(m[2]))
        .map((m) => ({ t: m[0], a: m[1], m: m[2] })),
      () => true
    );
    // Graph snapshots, sorted by from_t (the last logged tick of their day: when they become visible).
    const snapshots = (Array.isArray(digest.graph) ? digest.graph : [])
      .filter((g) => isObject(g) && finite(g.from_t) && Array.isArray(g.edges))
      .map((g) => ({
        day: g.day,
        t: g.from_t,
        edges: g.edges.filter((e) => Array.isArray(e) && isAgent(e[0]) && isAgent(e[1]) && finite(e[2]) && finite(e[3])),
      }))
      .sort((x, y) => x.t - y.t);
    const firstDay = snapshots.length ? snapshots[0].day : null;
    const tValues = ticks.map((row) => (row && finite(row.t) ? row.t : null));
    const tFirst = tValues.find((t) => t !== null);
    const tLast = [...tValues].reverse().find((t) => t !== null);

    function tickValue(i) {
      return tValues[i] === undefined ? null : tValues[i];
    }

    function snapshotAt(T) {
      return T === null ? undefined : VIZ.latestAt(snapshots, T);
    }

    function nameOf(a) {
      const g = agents[a];
      return typeof g.name === "string" && g.name !== "" ? g.name : typeof g.id === "string" ? g.id : "agent " + a;
    }

    function placeName(id) {
      const loc = locations[id];
      return isObject(loc) && typeof loc.name === "string" ? loc.name : id;
    }

    // --- DOM helpers -----------------------------------------------------------------------------

    const el = VIZ.el;
    function section(id, title) {
      const box = el("section", { attrs: { id, "aria-label": title } });
      box.appendChild(el("h3", {}, title));
      return box;
    }
    function line(parent, label, value, logtext) {
      const row = el("div", { cls: "panel-line" });
      if (label) row.appendChild(el("span", { cls: "panel-label" }, label + ": "));
      row.appendChild(el("span", { cls: logtext ? "logtext" : "" }, value));
      parent.appendChild(row);
      return row;
    }
    function note(parent, text) {
      parent.appendChild(el("div", { cls: "panel-note" }, text));
    }

    // The keyboard path: a list of the agents in the controls bar.
    const select = el("select", { attrs: { id: "agent-select", "aria-label": "Inspect an agent" } });
    select.appendChild(el("option", { attrs: { value: "" } }, "Inspect agent…"));
    agents.forEach((g, a) => {
      const label = nameOf(a) + (typeof g.id === "string" && g.id !== nameOf(a) ? " (" + g.id + ")" : "");
      select.appendChild(el("option", { cls: "logtext", attrs: { value: String(a), dir: "auto" } }, label));
    });
    select.addEventListener("change", () => {
      if (select.value === "") VIZ.closePanel();
      else VIZ.openPanel(Number(select.value));
    });
    if (!n) select.disabled = true;
    const controls = document.getElementById("controls");
    controls.insertBefore(select, document.getElementById("tick-label"));

    // --- the panel ---------------------------------------------------------------------------------

    const panel = document.getElementById("panel");
    panel.setAttribute("aria-label", "Agent details");
    let shown = null; // the agent shown, or null
    let shownTick = null; // the tick its body was built for
    let following = null; // the agent followed, or null
    let opener = null; // the element focused before the panel opened, for Escape
    let body = null;
    let followButton = null;

    function persona(a) {
      const g = agents[a];
      const box = section("panel-persona", "Persona");
      line(box, "Age", g.age === undefined || g.age === null ? NOT_LOGGED : display(g.age), true);
      line(box, "Occupation", personaText(g.occupation, detail), true);
      line(box, "Worldview", personaText(g.worldview, detail), true);
      line(box, "Reaction style", personaText(g.reaction_style, detail), true);
      line(box, "Model / logic", display(g.model) + " / " + display(g.logic), true);
      const start = el("div", { cls: "panel-sub" });
      start.appendChild(el("h4", {}, "Household, workplace and groups at run start"));
      if (noStructure) {
        note(start, "not logged (no structure.json)");
      } else {
        const h = Number.isInteger(g.household) && g.household >= 0 ? households[g.household] : null;
        line(start, "Household", h && isObject(h) ? display(h.id) : "none", true);
        line(start, "Workplace", g.workplace === null || g.workplace === undefined ? "none" : display(g.workplace), true);
        const groups = Array.isArray(g.groups) ? g.groups.map(display) : [];
        line(start, "Groups", groups.length ? groups.join(", ") : "none", true);
      }
      box.appendChild(start);
      return box;
    }

    function now(a, T) {
      const box = section("panel-now", "Now");
      const d = T === null ? undefined : VIZ.latestAt(decisions[a], T);
      if (!d) {
        note(box, "no decision logged yet");
        return { box, d: null };
      }
      line(box, "Decision at tick " + d.t, d.kind === null || d.kind === undefined ? "(no kind logged)" : display(d.kind), true);
      line(box, "Text", shownText(d.text, detail), true);
      if (typeof d.dest === "string") line(box, "Destination", placeName(d.dest), true);
      if (isAgent(d.target)) line(box, "Target", nameOf(d.target), true);
      if (typeof d.res === "string") line(box, "Resource", d.res, true);
      if (finite(d.amt)) line(box, "Amount", String(d.amt), false);
      if (typeof d.rule === "string") line(box, "Rule", d.rule, true);
      if (finite(d.cap)) line(box, "Cap", String(d.cap), false);
      if (typeof d.vote === "boolean") line(box, "Vote", d.vote ? "yes" : "no", false);
      let outcome = "no outcome logged";
      if (d.ok === true) outcome = "ok";
      else if (d.ok === false) outcome = "failed: " + (typeof d.reason === "string" ? d.reason : "(no reason logged)");
      line(box, "Outcome", outcome, true);
      if (d.pf === true) note(box, "(reply could not be parsed: fell back to rest)");
      return { box, d };
    }

    const THOUGHT_FIELDS = [["emotion", "Emotion"], ["valence", "Valence"], ["self", "Self"], ["situation", "Situation"], ["assessment", "Assessment"]];
    function thought(a, T, d) {
      const box = section("panel-thought", "Thought");
      if (detail === "no_thoughts" || detail === "no_text") {
        note(box, THOUGHT_OMITTED);
        return box;
      }
      let any = false;
      const th = d && isObject(d.thought) ? d.thought : {};
      for (const [key, label] of THOUGHT_FIELDS) {
        if (th[key] === undefined || th[key] === null) continue;
        line(box, label, key === "valence" ? display(th[key]) : shownText(th[key], detail), true);
        any = true;
      }
      const r = T === null ? undefined : VIZ.latestAt(reflections[a], T);
      if (r) {
        line(box, "Reflection at tick " + r.t, shownText(r.text, detail), true);
        any = true;
      }
      if (!any) note(box, "no thought logged");
      return box;
    }

    function relationships(a, T) {
      const box = section("panel-rel", "Relationships");
      const snap = snapshotAt(T);
      if (!snap) {
        note(box, snapshots.length ? "no snapshot until end of day " + display(firstDay) : "no relationship snapshot logged");
        return box;
      }
      note(box, "Snapshot of the end of day " + display(snap.day) + " (tick " + snap.t + "), outgoing ties:");
      const order = snap.edges.filter((e) => e[0] === a).sort((x, y) => y[2] - x[2] || x[1] - y[1]);
      if (!order.length) {
        note(box, "no outgoing ties in this snapshot");
        return box;
      }
      const lists = order.length <= 6 ? [["All", order]] : [["Closest", order.slice(0, 3)], ["Most distant", order.slice(-3).reverse()]];
      for (const [title, edges] of lists) {
        box.appendChild(el("h4", {}, title));
        const list = el("ul", { cls: "panel-ties" });
        for (const e of edges) {
          const item = el("li", { attrs: { "data-agent": String(e[1]) } });
          item.appendChild(el("span", { cls: "logtext" }, nameOf(e[1])));
          item.appendChild(el("span", { cls: "panel-num" }, " affinity " + (e[2] / 100).toFixed(2) + " · trust " + (e[3] / 100).toFixed(2)));
          list.appendChild(item);
        }
        box.appendChild(list);
      }
      return box;
    }

    function svg(tag, attrs) {
      const node = document.createElementNS(SVG_NS, tag);
      for (const name of Object.keys(attrs)) node.setAttribute(name, String(attrs[name]));
      return node;
    }

    function moodTrend(a, T) {
      const box = section("panel-mood", "Mood trend");
      const points = T === null ? [] : moods[a].filter((p) => p.t <= T);
      if (!points.length) {
        note(box, "no affect measure yet");
        return box;
      }
      const last = points[points.length - 1];
      const span = tLast > tFirst ? tLast - tFirst : 1;
      const x = (t) => SPARK_PAD + ((t - tFirst) / span) * (SPARK_W - 2 * SPARK_PAD);
      const y = (m) => SPARK_H / 2 - Math.max(-1, Math.min(1, m)) * (SPARK_H / 2 - SPARK_PAD);
      const chart = svg("svg", {
        viewBox: "0 0 " + SPARK_W + " " + SPARK_H,
        width: SPARK_W,
        height: SPARK_H,
        role: "img",
        "aria-label": "Mood from " + points.length + " esm_affect record" + (points.length === 1 ? "" : "s") + " up to tick " + T + ", latest " + signed(last.m),
        class: "spark",
      });
      chart.appendChild(svg("line", { x1: SPARK_PAD, x2: SPARK_W - SPARK_PAD, y1: SPARK_H / 2, y2: SPARK_H / 2, class: "spark-zero" }));
      if (points.length > 1) {
        chart.appendChild(svg("polyline", { points: points.map((p) => x(p.t).toFixed(1) + "," + y(p.m).toFixed(1)).join(" "), class: "spark-line" }));
      }
      for (const p of points) chart.appendChild(svg("circle", { cx: x(p.t).toFixed(1), cy: y(p.m).toFixed(1), r: 2.5, class: "spark-point" }));
      box.appendChild(chart);
      note(box, "latest " + signed(last.m) + " at tick " + last.t + " (positive minus negative affect, −1 to +1)");
      return box;
    }

    function renderBody() {
      const a = shown;
      const T = tickValue(VIZ.state.tick);
      const fresh = el("div", { cls: "panel-body" });
      fresh.appendChild(persona(a));
      const { box, d } = now(a, T);
      fresh.appendChild(box);
      fresh.appendChild(thought(a, T, d));
      fresh.appendChild(relationships(a, T));
      fresh.appendChild(moodTrend(a, T));
      if (body) body.replaceWith(fresh);
      else panel.appendChild(fresh);
      body = fresh;
      shownTick = VIZ.state.tick;
    }

    function setFollow(a) {
      following = a;
      if (followButton) followButton.setAttribute("aria-pressed", a === null ? "false" : "true");
      VIZ.requestRender();
    }

    // Open the panel on agent a (an index into digest.agents). Returns whether it is open on a.
    VIZ.openPanel = function (a) {
      if (!isAgent(a)) return false;
      if (shown === a) return true;
      const active = document.activeElement;
      if (shown === null) opener = active && active !== document.body && !panel.contains(active) ? active : null;
      // Switching agents rebuilds the panel: focus on one of its controls moves to the new one.
      const focusId = active && panel.contains(active) ? active.id || "panel-close" : null;
      setFollow(null);
      shown = a;
      body = null;
      const head = el("div", { cls: "panel-head" });
      const title = el("h2", { cls: "logtext", attrs: { id: "panel-name" } });
      title.appendChild(el("span", { cls: "logtext" }, nameOf(a)));
      if (typeof agents[a].id === "string" && agents[a].id !== nameOf(a)) {
        title.appendChild(el("span", { cls: "logtext panel-id" }, " (" + agents[a].id + ")"));
      }
      const close = el("button", { attrs: { id: "panel-close", type: "button", "aria-label": "Close agent details" } }, "Close");
      close.addEventListener("click", () => VIZ.closePanel());
      head.appendChild(title);
      head.appendChild(close);
      followButton = el("button", { attrs: { id: "follow", type: "button", "aria-pressed": "false" } }, "Follow");
      followButton.addEventListener("click", () => setFollow(following === shown ? null : shown));
      const actions = el("div", { cls: "panel-actions" });
      actions.appendChild(followButton);
      panel.replaceChildren(head, actions);
      renderBody();
      if (focusId) (document.getElementById(focusId) || close).focus();
      select.value = String(a);
      VIZ.requestRender();
      return true;
    };

    // Close the panel (and end the follow). Focus inside the panel goes back to where it came from.
    VIZ.closePanel = function () {
      if (shown === null) return;
      const hadFocus = panel.contains(document.activeElement);
      setFollow(null);
      shown = null;
      shownTick = null;
      body = null;
      followButton = null;
      panel.replaceChildren();
      select.value = "";
      if (hadFocus) {
        const back = opener && document.contains(opener) ? opener : canvas;
        back.focus();
      }
      opener = null;
      VIZ.requestRender();
    };

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && shown !== null && !e.ctrlKey && !e.metaKey && !e.altKey) {
        VIZ.closePanel();
        e.preventDefault();
      }
    });

    // --- picking ---------------------------------------------------------------------------------

    const agentGroup = world.scene.getObjectByName("agents");
    const island = world.scene.getObjectByName("island"); // buildings, trees, ground: they hide what is behind them
    const raycaster = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    const alphas = new Map(); // agent -> {data, w, h} of its sprite texture, read on first use

    // Whether the sprite's texture is opaque at uv: its transparent pixels (around the figure) do
    // not take a click, so a click reaches the agent drawn there.
    function opaqueAt(sprite, uv) {
      const a = sprite.userData.agent;
      if (!alphas.has(a)) {
        const image = sprite.material.map && sprite.material.map.image;
        let entry = null;
        if (image && typeof image.getContext === "function") {
          const ctx = image.getContext("2d");
          entry = { data: ctx.getImageData(0, 0, image.width, image.height).data, w: image.width, h: image.height };
        }
        alphas.set(a, entry);
      }
      const entry = alphas.get(a);
      if (!entry || !uv) return true;
      const px = Math.min(entry.w - 1, Math.max(0, Math.floor(uv.x * entry.w)));
      const py = Math.min(entry.h - 1, Math.max(0, Math.floor((1 - uv.y) * entry.h)));
      return entry.data[(py * entry.w + px) * 4 + 3] >= ALPHA_MIN;
    }

    function shownInScene(object) {
      for (let o = object; o; o = o.parent) if (!o.visible) return false;
      return true;
    }

    // The agent drawn at a viewport point, or null: the nearest opaque sprite pixel under the
    // point, unless a part of the island (a building, a tree, the ground) is nearer, hiding it.
    function pick(clientX, clientY) {
      if (!agentGroup) return null;
      const r = canvas.getBoundingClientRect();
      if (!r.width || !r.height) return null;
      ndc.set(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
      world.camera.updateMatrixWorld();
      raycaster.setFromCamera(ndc, world.camera);
      const visible = agentGroup.children.filter((s) => s.visible);
      const blocker = island ? raycaster.intersectObject(island, true).find((hit) => shownInScene(hit.object)) : undefined;
      const wall = blocker ? blocker.distance : Infinity;
      for (const hit of raycaster.intersectObjects(visible, false)) {
        if (hit.distance > wall) break; // hits come nearest first: the rest are hidden too
        if (isAgent(hit.object.userData.agent) && opaqueAt(hit.object, hit.uv)) return hit.object.userData.agent;
      }
      return null;
    }

    // A click (not the end of a drag) on an agent opens its panel; on anything else it closes it.
    canvas.addEventListener("click", (e) => {
      if (orbit.dragged) return;
      const a = pick(e.clientX, e.clientY);
      if (a === null) VIZ.closePanel();
      else VIZ.openPanel(a);
    });

    // Orbit input (a drag, the wheel, an orbit key) ends the follow.
    orbit.inputHooks.push(() => {
      if (following !== null) setFollow(null);
    });

    // --- the relationship overlay ------------------------------------------------------------------

    const toggle = document.getElementById("overlay-toggle");
    toggle.hidden = false;
    toggle.setAttribute("aria-pressed", "false");
    toggle.title = "Relationship lines from the latest graph snapshot (red: negative affinity, green: positive)";
    if (!snapshots.length) {
      // Nothing to draw at any tick: say so instead of offering a toggle that does nothing.
      toggle.disabled = true;
      toggle.title = "No relationship data in this run (no graph snapshot was logged)";
      toggle.setAttribute("aria-label", "Relationships: no relationship data in this run");
    }
    let overlayOn = false;
    toggle.addEventListener("click", () => {
      overlayOn = !overlayOn;
      toggle.setAttribute("aria-pressed", overlayOn ? "true" : "false");
      overlayKey = null;
      VIZ.requestRender();
    });

    // Per snapshot (cached): the unordered pairs to draw, each with the mean of its logged
    // directions (a direction the snapshot does not list is left out of the mean, never taken as
    // 0). A pair whose mean is exactly 0 would be drawn fully transparent (opacity is |mean|), so
    // it is not drawn, and not counted, at all.
    const pairCache = new Map();
    function pairsOf(snap) {
      if (pairCache.has(snap)) return pairCache.get(snap);
      const byPair = new Map();
      for (const e of snap.edges) {
        if (e[0] === e[1]) continue;
        const i = Math.min(e[0], e[1]);
        const j = Math.max(e[0], e[1]);
        const k = i * n + j;
        if (!byPair.has(k)) byPair.set(k, { i, j, affs: [] });
        byPair.get(k).affs.push(e[2]);
      }
      const out = [];
      for (const p of byPair.values()) {
        if (Math.max(...p.affs.map(Math.abs)) < OVERLAY_MIN) continue;
        const mean = p.affs.reduce((s, x) => s + x, 0) / p.affs.length;
        if (mean === 0) continue;
        out.push({ i: p.i, j: p.j, mean });
      }
      pairCache.set(snap, out);
      return out;
    }

    // Each tie is a ribbon of constant screen width facing the camera: a dark under-stroke
    // (UNDER_PX wide, UNDER_ALPHA) so it reads over grass and roofs, and on it the coloured stroke
    // (STROKE_PX wide): red for a negative mean, green for a positive one, opacity |mean| / 100.
    // Both are drawn over the scenery (no depth test, no tone mapping). They are rebuilt when the
    // tick, the phase, the camera or the canvas height changes.
    function ribbon(name, order) {
      const geometry = new THREE.BufferGeometry();
      const mesh = new THREE.Mesh(
        geometry,
        new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, depthTest: false, side: THREE.DoubleSide, toneMapped: false })
      );
      mesh.name = name;
      mesh.renderOrder = order;
      mesh.frustumCulled = false;
      mesh.visible = false;
      world.scene.add(mesh);
      return mesh;
    }
    const under = ribbon("relationships-under", 10);
    const stroke = ribbon("relationships", 11);
    let capacity = 0;
    function grow(count) {
      capacity = count;
      const index = [];
      for (let q = 0; q < count; q++) index.push(4 * q, 4 * q + 1, 4 * q + 2, 4 * q + 2, 4 * q + 1, 4 * q + 3);
      for (const mesh of [under, stroke]) {
        mesh.geometry.setIndex(index);
        mesh.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(count * 12), 3));
        mesh.geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(count * 16), 4));
      }
    }

    let overlayKey = null;
    let drawn = []; // what is drawn: {i, j, rgba, ends}
    const cam = new THREE.Vector3();
    const dir = new THREE.Vector3();
    const side = new THREE.Vector3();
    const toCam = new THREE.Vector3();

    // Fill quad q of a ribbon mesh from a to b, `px` CSS px wide, in one RGBA colour.
    function quad(mesh, q, a, b, px, rgba, pxWorld) {
      const pos = mesh.geometry.getAttribute("position");
      const col = mesh.geometry.getAttribute("color");
      dir.set(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
      [a, b].forEach((end, k) => {
        toCam.set(cam.x - end[0], cam.y - end[1], cam.z - end[2]);
        side.crossVectors(dir, toCam);
        if (side.lengthSq() < 1e-12) side.set(1, 0, 0);
        side.normalize().multiplyScalar((px / 2) * toCam.length() * pxWorld);
        pos.setXYZ(4 * q + 2 * k, end[0] + side.x, end[1] + side.y, end[2] + side.z);
        pos.setXYZ(4 * q + 2 * k + 1, end[0] - side.x, end[1] - side.y, end[2] - side.z);
        for (let v = 0; v < 2; v++) col.setXYZW(4 * q + 2 * k + v, rgba[0], rgba[1], rgba[2], rgba[3]);
      });
    }

    function drawOverlay(t, phase) {
      const camera = world.camera;
      camera.updateMatrixWorld();
      const height = Math.max(canvas.clientHeight, 1);
      const key = overlayOn ? [t, phase, height, ...camera.matrixWorld.elements].join(",") : "off";
      if (key === overlayKey) return;
      const wasOff = overlayKey === "off" || overlayKey === null;
      overlayKey = key;
      if (!overlayOn && wasOff && !drawn.length) return; // off, and nothing drawn: nothing to clear
      const snap = overlayOn ? snapshotAt(tickValue(t)) : undefined;
      const pairs = snap ? pairsOf(snap) : [];
      if (pairs.length > capacity) grow(pairs.length);
      cam.setFromMatrixPosition(camera.matrixWorld);
      // world units per CSS px at unit distance from the camera
      const pxWorld = (2 * Math.tan(((camera.fov / 2) * Math.PI) / 180)) / height;
      const out = [];
      for (const p of pairs) {
        const a = VIZ.agentPositionAt(p.i, t, phase);
        const b = VIZ.agentPositionAt(p.j, t, phase);
        if (!a || !b) continue;
        const ends = [[a[0], a[1] + LINE_Y, a[2]], [b[0], b[1] + LINE_Y, b[2]]];
        const rgba = [...(p.mean < 0 ? NEGATIVE : POSITIVE), Math.min(1, Math.abs(p.mean) / 100)];
        quad(under, out.length, ends[0], ends[1], UNDER_PX, UNDER, pxWorld);
        quad(stroke, out.length, ends[0], ends[1], STROKE_PX, rgba, pxWorld);
        out.push({ i: p.i, j: p.j, rgba, ends });
      }
      for (const mesh of [under, stroke]) {
        if (out.length) {
          mesh.geometry.getAttribute("position").needsUpdate = true;
          mesh.geometry.getAttribute("color").needsUpdate = true;
        }
        mesh.geometry.setDrawRange(0, 6 * out.length);
        mesh.visible = out.length > 0;
      }
      drawn = out;
      VIZ.requestRender();
    }

    // --- frame hooks -------------------------------------------------------------------------------

    // The follow runs first, before the scene's hook places the camera, so this frame's camera,
    // sprites and overlays all use the moved target.
    let lastNow = null;
    const reducedMotion = typeof window.matchMedia === "function" ? window.matchMedia(REDUCED_MOTION) : null;
    VIZ.frameHooks.unshift((t, phase, nowMs) => {
      const dt = lastNow === null || !finite(nowMs) ? 0 : Math.min(Math.max((nowMs - lastNow) / 1000, 0), 0.25);
      lastNow = finite(nowMs) ? nowMs : null;
      if (following === null) return;
      const p = VIZ.agentPositionAt(following, t, phase);
      if (!p) return; // hidden: hold the camera where it is
      const target = orbit.target;
      const gap = Math.hypot(p[0] - target.x, p[1] - target.y, p[2] - target.z);
      if (gap < 1e-4) return;
      const f = reducedMotion && reducedMotion.matches ? 1 : 1 - Math.exp(-FOLLOW_RATE * dt);
      target.set(target.x + (p[0] - target.x) * f, target.y + (p[1] - target.y) * f, target.z + (p[2] - target.z) * f);
      orbit.update();
      VIZ.requestRender();
    });

    function syncPanel() {
      if (shown !== null && shownTick !== VIZ.state.tick) {
        renderBody();
        VIZ.requestRender();
      }
    }
    VIZ.frameHooks.push((t, phase) => {
      syncPanel();
      drawOverlay(t, phase);
    });

    test.panelAgent = () => {
      syncPanel();
      return shown;
    };
    test.followAgent = () => following;
    test.overlayLines = () => {
      drawOverlay(VIZ.state.tick, VIZ.state.phase);
      return drawn.length;
    };
    // The drawn ties: {i, j, rgba (the coloured stroke), ends (world points)}.
    test.overlayPairs = () => {
      drawOverlay(VIZ.state.tick, VIZ.state.phase);
      return JSON.parse(JSON.stringify(drawn));
    };
    test.cameraTarget = () => [orbit.target.x, orbit.target.y, orbit.target.z];
    // The island's nearest shown hit along a ray: {distance, building: "building:<location id>" when
    // it is a building's (the merged meshes map each triangle to its building), else null}, or null.
    test.raycastIsland = (from, dir) => {
      if (!island) return null;
      const ray = new THREE.Raycaster(new THREE.Vector3(...from), new THREE.Vector3(...dir).normalize());
      const hit = ray.intersectObject(island, true).find((h) => shownInScene(h.object));
      if (!hit) return null;
      const id = VIZ.buildingAt(hit);
      return { distance: hit.distance, building: id === null ? null : "building:" + id };
    };
  });
})();
