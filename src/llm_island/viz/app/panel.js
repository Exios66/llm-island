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
  const OVERLAY_MIN = 20; // affinity x 100: a pair is drawn when either logged direction reaches it
  const LINE_Y = 1.0; // the overlay's lines run at this height above the agents' feet
  const SPARK_W = 280;
  const SPARK_H = 64;
  const SPARK_PAD = 6;
  const SVG_NS = "http://www.w3.org/2000/svg";
  const ALPHA_MIN = 128; // a sprite pixel takes a click when its alpha is at least this (alphaTest 0.5)
  // Bright enough to read over grass and buildings (WebGL lines are always 1 px wide).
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
      select.appendChild(el("option", { cls: "logtext", attrs: { value: String(a) } }, label));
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

    // The agent drawn at a viewport point, or null.
    function pick(clientX, clientY) {
      if (!agentGroup) return null;
      const r = canvas.getBoundingClientRect();
      if (!r.width || !r.height) return null;
      ndc.set(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
      world.camera.updateMatrixWorld();
      raycaster.setFromCamera(ndc, world.camera);
      const visible = agentGroup.children.filter((s) => s.visible);
      for (const hit of raycaster.intersectObjects(visible, false)) {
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
    let overlayOn = false;
    toggle.addEventListener("click", () => {
      overlayOn = !overlayOn;
      toggle.setAttribute("aria-pressed", overlayOn ? "true" : "false");
      overlayKey = null;
      VIZ.requestRender();
    });

    // Per snapshot (cached): the unordered pairs to draw, each with the mean of its logged directions.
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
        out.push({ i: p.i, j: p.j, mean: p.affs.reduce((s, x) => s + x, 0) / p.affs.length });
      }
      pairCache.set(snap, out);
      return out;
    }

    const lineGeometry = new THREE.BufferGeometry();
    let capacity = 0;
    const lines = new THREE.LineSegments(
      lineGeometry,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, depthTest: false })
    );
    lines.name = "relationships";
    lines.renderOrder = 10; // drawn over the scenery, so a building never hides a tie
    lines.frustumCulled = false;
    lines.visible = false;
    world.scene.add(lines);
    let overlayKey = null;
    let lineCount = 0;

    function drawOverlay(t, phase) {
      const key = overlayOn + "|" + t + "|" + phase;
      if (key === overlayKey) return;
      overlayKey = key;
      if (!overlayOn && lineCount === 0) return; // off, and nothing drawn: nothing to clear
      const snap = overlayOn ? snapshotAt(tickValue(t)) : undefined;
      const pairs = snap ? pairsOf(snap) : [];
      if (pairs.length > capacity) {
        capacity = pairs.length;
        lineGeometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(capacity * 6), 3));
        lineGeometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(capacity * 8), 4));
      }
      let k = 0;
      if (pairs.length) {
        const pos = lineGeometry.getAttribute("position");
        const col = lineGeometry.getAttribute("color");
        for (const p of pairs) {
          const a = VIZ.agentPositionAt(p.i, t, phase);
          const b = VIZ.agentPositionAt(p.j, t, phase);
          if (!a || !b) continue;
          pos.setXYZ(2 * k, a[0], a[1] + LINE_Y, a[2]);
          pos.setXYZ(2 * k + 1, b[0], b[1] + LINE_Y, b[2]);
          const rgb = p.mean < 0 ? NEGATIVE : POSITIVE;
          const alpha = Math.min(1, Math.abs(p.mean) / 100);
          col.setXYZW(2 * k, rgb[0], rgb[1], rgb[2], alpha);
          col.setXYZW(2 * k + 1, rgb[0], rgb[1], rgb[2], alpha);
          k++;
        }
        pos.needsUpdate = true;
        col.needsUpdate = true;
      }
      lineGeometry.setDrawRange(0, 2 * k);
      lines.visible = k > 0;
      lineCount = k;
      VIZ.requestRender();
    }

    // --- frame hooks -------------------------------------------------------------------------------

    // The follow runs first, before the scene's hook places the camera, so this frame's camera,
    // sprites and overlays all use the moved target.
    let lastNow = null;
    VIZ.frameHooks.unshift((t, phase, nowMs) => {
      const dt = lastNow === null || !finite(nowMs) ? 0 : Math.min(Math.max((nowMs - lastNow) / 1000, 0), 0.25);
      lastNow = finite(nowMs) ? nowMs : null;
      if (following === null) return;
      const p = VIZ.agentPositionAt(following, t, phase);
      if (!p) return; // hidden: hold the camera where it is
      const target = orbit.target;
      const gap = Math.hypot(p[0] - target.x, p[1] - target.y, p[2] - target.z);
      if (gap < 1e-4) return;
      const f = 1 - Math.exp(-FOLLOW_RATE * dt);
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
      return lineCount;
    };
    test.cameraTarget = () => [orbit.target.x, orbit.target.y, orbit.target.z];
  });
})();
