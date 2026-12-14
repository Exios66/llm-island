"use strict";
const VIZ = (window.VIZ = window.VIZ || {});

// Init functions `(THREE, digest) => void`, run in registration order by VIZ.start.
VIZ.modules = VIZ.modules || [];
// Per-frame functions `(t, phase, now) => void`, run in registration order before each render.
VIZ.frameHooks = VIZ.frameHooks || [];

VIZ.FORBIDDEN_ATTRS = Object.freeze(["href", "src", "srcdoc", "style", "formaction"]);

// The raycast of every piece of scenery (sky, water, props, scatter, smoke, blob shadows): it hits
// nothing, so a pick can never land on scenery.
VIZ.noRaycast = function () {};

// Create an element. Text goes in through textContent only; attributes that can run code
// or load a URL are refused (and so is any `on*` attribute).
VIZ.el = function (tag, opts, text) {
  const node = document.createElement(tag);
  const o = opts || {};
  if (o.cls) node.className = o.cls;
  const attrs = o.attrs || {};
  for (const name of Object.keys(attrs)) {
    const lower = String(name).toLowerCase();
    if (lower.startsWith("on") || VIZ.FORBIDDEN_ATTRS.includes(lower)) {
      throw new Error("VIZ.el: attribute not allowed: " + name);
    }
    node.setAttribute(name, String(attrs[name]));
  }
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
};

// The last row whose key is <= t (rows sorted by key), or undefined.
VIZ.latestAt = function (rows, t, key) {
  const k = key || ((r) => r.t);
  let lo = 0;
  let hi = rows.length - 1;
  let found;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (k(rows[mid]) <= t) {
      found = rows[mid];
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return found;
};

VIZ.start = function (THREE, digest) {
  for (const init of VIZ.modules) init(THREE, digest);
};

VIZ.fatal = function (message) {
  const box = document.getElementById("fatal");
  if (box) {
    box.textContent = String(message);
    box.hidden = false;
  }
  if (window.vizTest) window.vizTest.ready = true;
};
