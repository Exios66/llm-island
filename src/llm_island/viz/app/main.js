"use strict";
(function () {
  const TICK_SECONDS = 3; // wall-clock seconds one tick takes at speed 1
  const SPEEDS = [0.5, 1, 2, 4, 8]; // the #speed options

  const test = (window.vizTest = { ready: false, revision: null });
  const state = (VIZ.state = { tick: 0, phase: 1, playing: false, speed: 1, count: 0, resumePhase: null });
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
      label.textContent = "no ticks logged";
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

  // The playback API (production; vizTest delegates to it). A tick is an index into digest.ticks.
  // The sky follows the shown tick through the scene's frame hook, which calls VIZ.setSky with
  // the tick's logged hour whenever the tick changes.
  function definePlayback(digest) {
    const n = digest.ticks.length;
    // Show tick t (clamped) with phase 1: everyone at their slots. Pauses playback; the scrubber's
    // input event comes here.
    VIZ.setTick = function (t) {
      state.playing = false;
      state.resumePhase = null;
      state.tick = Math.min(Math.max(Math.trunc(Number(t)) || 0, 0), Math.max(n - 1, 0));
      state.phase = 1;
      changed(digest);
    };
    // Start playing. After a pause, carry on from the phase where it stopped; from the last tick
    // otherwise, start over at the first; from phase 1 (a scrub, a fresh load) the current tick is
    // played from its start.
    VIZ.play = function () {
      if (!n || state.playing) return;
      if (state.resumePhase !== null) {
        state.phase = state.resumePhase;
        state.resumePhase = null;
      } else if (state.tick >= n - 1) {
        state.tick = 0;
        state.phase = 1;
      }
      state.playing = true;
      if (state.phase >= 1) state.phase = 0; // keep progress made before a pause
      changed(digest);
    };
    // A paused view is always phase 1 (everyone at their slots of the shown tick); the phase
    // reached is kept for the next play.
    VIZ.pause = function () {
      if (!state.playing) return;
      state.playing = false;
      state.resumePhase = state.phase < 1 ? state.phase : null;
      state.phase = 1;
      changed(digest);
    };
    // One of the offered speeds (1 = one tick per 3 s); anything else is refused. Returns whether it was set.
    VIZ.setSpeed = function (x) {
      const v = Number(x);
      if (!SPEEDS.includes(v)) return false;
      state.speed = v;
      byId("speed").value = String(v);
      return true;
    };
    test.tick = () => state.tick;
    test.nTicks = () => n;
    test.setTick = (t) => VIZ.setTick(t);
    test.play = () => VIZ.play();
    test.pause = () => VIZ.pause();
    test.setSpeed = (x) => VIZ.setSpeed(x);
  }

  function wireControls(digest) {
    const n = digest.ticks.length;
    const play = byId("play");
    const speed = byId("speed");
    const scrub = byId("scrub");
    scrub.max = String(Math.max(n - 1, 0));
    definePlayback(digest);
    if (!n) {
      play.disabled = true;
      speed.disabled = true;
      scrub.disabled = true;
      updateLabel(digest);
      return;
    }
    play.addEventListener("click", () => (state.playing ? VIZ.pause() : VIZ.play()));
    speed.addEventListener("change", () => VIZ.setSpeed(speed.value));
    scrub.addEventListener("input", () => VIZ.setTick(scrub.value));
    VIZ.setTick(0);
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
