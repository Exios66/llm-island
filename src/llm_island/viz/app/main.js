"use strict";
(function () {
  const TICK_SECONDS = 1.5; // wall-clock seconds one tick takes at speed 1

  const test = (window.vizTest = { ready: false, revision: null });
  const state = (VIZ.state = { tick: 0, phase: 1, playing: false, speed: 1, count: 0 });
  if (VIZ.render === undefined) VIZ.render = null; // the scene module sets it: () => void

  function byId(id) {
    return document.getElementById(id);
  }

  function parseDigest() {
    return JSON.parse(byId("viz-digest").textContent);
  }

  function endText(meta) {
    const end = meta.end;
    if (!end) return "no run_end logged";
    let text = end.reason === null || end.reason === undefined ? "run_end without a reason" : String(end.reason);
    if (end.error) text += ": " + end.error;
    if (end.ticks_completed !== null && end.ticks_completed !== undefined && end.ticks_completed !== meta.n_ticks) {
      text += " — " + meta.n_ticks + " ticks logged (run_end ticks_completed " + end.ticks_completed + ")";
    }
    return text;
  }

  function fillHeader(digest) {
    const meta = digest.meta;
    const parts = [meta.experiment, meta.condition].filter((x) => x !== null && x !== undefined);
    if (meta.seed !== null && meta.seed !== undefined) parts.push("seed " + meta.seed);
    byId("run-title").textContent = parts.length ? parts.join(" / ") : "no run_start logged";
    byId("run-end").textContent = endText(meta);
    if (meta.detail !== "full") {
      byId("detail-note").textContent =
        "Detail reduced to “" + meta.detail + "”: this run is too large to show all its text.";
    }
  }

  function updateLabel(digest) {
    const ticks = digest.ticks;
    const label = byId("tick-label");
    if (!ticks.length) {
      label.textContent = "no ticks";
      return;
    }
    const row = ticks[state.tick];
    label.textContent = "tick " + (row ? row.t : state.tick) + " (" + (state.tick + 1) + " of " + ticks.length + ")" + (row && row.time ? " · " + row.time : "");
  }

  function changed(digest) {
    byId("scrub").value = String(state.tick);
    byId("play").textContent = state.playing ? "Pause" : "Play";
    updateLabel(digest);
  }

  function setTick(digest, tick) {
    const last = Math.max(digest.ticks.length - 1, 0);
    state.tick = Math.min(Math.max(Math.trunc(Number(tick)) || 0, 0), last);
    state.phase = 1;
    changed(digest);
  }
  VIZ.setTick = null;

  function wireControls(digest) {
    const n = digest.ticks.length;
    const play = byId("play");
    const speed = byId("speed");
    const scrub = byId("scrub");
    scrub.max = String(Math.max(n - 1, 0));
    if (!n) {
      play.disabled = true;
      speed.disabled = true;
      scrub.disabled = true;
      updateLabel(digest);
      return;
    }
    VIZ.setTick = (t) => setTick(digest, t);
    play.addEventListener("click", () => {
      if (!state.playing && state.tick >= n - 1) setTick(digest, 0);
      state.playing = !state.playing;
      if (state.playing && state.phase >= 1) state.phase = 0; // keep progress made before a pause
      changed(digest);
    });
    speed.addEventListener("change", () => {
      state.speed = Number(speed.value) || 1;
    });
    scrub.addEventListener("input", () => {
      state.playing = false;
      setTick(digest, scrub.value);
    });
    setTick(digest, 0);
  }

  function frameLoop(digest) {
    const n = digest.ticks.length;
    let last = null;
    function frame(now) {
      const dt = last === null ? 0 : Math.min((now - last) / 1000, 0.25);
      last = now;
      if (state.playing && n) {
        state.phase += (dt * state.speed) / TICK_SECONDS;
        while (state.phase >= 1 && state.playing) {
          if (state.tick >= n - 1) {
            state.phase = 1;
            state.playing = false;
            changed(digest);
          } else {
            state.tick += 1;
            state.phase -= 1;
            changed(digest);
          }
        }
      }
      try {
        for (const hook of VIZ.frameHooks) hook(state.tick, state.phase, now);
        if (typeof VIZ.render === "function") VIZ.render();
      } catch (err) {
        VIZ.fatal("The viewer stopped: " + (err && err.message ? err.message : err));
        return; // no further frames
      }
      test.ready = true;
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  async function boot() {
    const digest = parseDigest();
    VIZ.digest = digest;
    fillHeader(digest);
    wireControls(digest);
    const source = byId("three-src").textContent;
    const url = URL.createObjectURL(new Blob([source], { type: "text/javascript" }));
    let THREE;
    try {
      THREE = await import(url);
    } finally {
      URL.revokeObjectURL(url);
    }
    VIZ.start(THREE, digest);
    frameLoop(digest);
  }

  // A module that already reported why it stopped (e.g. no WebGL) keeps its message.
  boot().catch((err) => {
    if (byId("fatal").hidden) VIZ.fatal("Could not start the viewer: " + (err && err.message ? err.message : err));
  });
})();
