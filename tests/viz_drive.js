// Browser driver for the viz tests: node tests/viz_drive.js <html_path> <steps.json> [quality] [dpr]
//
// Opens the page over file:// at #quality=<quality> (default low) in headless Chromium (viewport
// 1280x800, deviceScaleFactor <dpr>, default 1: renders are fill-bound under SwiftShader, so 2 costs 4x; pass 2 for evidence
// screenshots or a DPR-dependent check) with its CSP enforced (no bypassCSP), runs the steps in order
// and prints one JSON object on stdout:
//   {results: [one per step], consoleErrors, pageErrors, dialogs, blockedRequests}
// Every request whose URL is not file:, blob: or data: is aborted and listed. Dialogs are
// dismissed and listed. Nothing here uses waitForFunction (it evals, which the CSP blocks):
// "wait_ready" polls page.evaluate("vizTest.ready") every 100 ms instead.
//
// Steps: {do: "init_script", js} (before page load; only at the start), {do: "wait_ready"},
// {do: "eval", js}, {do: "click", x, y}, {do: "drag", x, y, dx, dy}, {do: "key", key},
// {do: "wait", ms}, {do: "screenshot", path}, {do: "emulate", media} (page.emulateMedia, e.g.
// {reducedMotion: "reduce"}; no relaunch), {do: "select", selector, value} (sets a <select>'s
// value and dispatches input and change, as a user's choice does; returns the selected values).
// A click or drag may give `js` instead of x and y: it is evaluated in the page for the [x, y]
// to use (in CSS px), which the step returns.
// A drag presses the left button at (x, y), moves by (dx, dy) in 4 steps and releases it.
// A failed step (or a page that never gets ready) exits 1 with the partial report on stderr.
"use strict";
const fs = require("fs");
const { pathToFileURL } = require("url");
const { chromium } = require("playwright");

const READY_TIMEOUT_MS = 20000;
const POLL_MS = 100;
const LOCAL = /^(file|blob|data):/i;

async function waitReady(page) {
  const deadline = Date.now() + READY_TIMEOUT_MS;
  for (;;) {
    if ((await page.evaluate("vizTest.ready")) === true) return true;
    if (Date.now() > deadline) throw new Error("vizTest.ready was not true after " + READY_TIMEOUT_MS + " ms");
    await page.waitForTimeout(POLL_MS);
  }
}

async function run(htmlPath, steps, quality, dpr, out) {
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: dpr });
    await context.route(
      () => true,
      (route) => {
        const url = route.request().url();
        if (LOCAL.test(url)) return route.continue();
        out.blockedRequests.push(url);
        return route.abort();
      }
    );
    const page = await context.newPage();
    page.on("console", (msg) => {
      if (msg.type() === "error") out.consoleErrors.push({ text: msg.text(), location: msg.location() });
    });
    page.on("pageerror", (err) => out.pageErrors.push(String(err && err.stack ? err.stack : err)));
    page.on("dialog", (dialog) => {
      out.dialogs.push({ type: dialog.type(), message: dialog.message() });
      dialog.dismiss().catch(() => {});
    });

    let i = 0;
    for (; i < steps.length && steps[i].do === "init_script"; i++) {
      await page.addInitScript(steps[i].js);
      out.results.push(null);
    }
    await page.goto(pathToFileURL(htmlPath).href + "#quality=" + encodeURIComponent(quality));
    for (; i < steps.length; i++) {
      const step = steps[i];
      let result = null;
      switch (step.do) {
        case "wait_ready":
          result = await waitReady(page);
          break;
        case "eval":
          result = await page.evaluate(step.js);
          break;
        case "click": {
          const [x, y] = step.js ? await page.evaluate(step.js) : [step.x, step.y];
          await page.mouse.click(x, y);
          result = [x, y];
          break;
        }
        case "drag": {
          const [x, y] = step.js ? await page.evaluate(step.js) : [step.x, step.y];
          await page.mouse.move(x, y);
          await page.mouse.down();
          await page.mouse.move(x + step.dx, y + step.dy, { steps: 4 });
          await page.mouse.up();
          result = [x, y];
          break;
        }
        case "key":
          await page.keyboard.press(step.key);
          break;
        case "wait":
          await page.waitForTimeout(step.ms);
          break;
        case "select":
          result = await page.selectOption(step.selector, step.value);
          break;
        case "emulate":
          await page.emulateMedia(step.media);
          break;
        case "screenshot":
          await page.screenshot({ path: step.path });
          result = step.path;
          break;
        case "init_script":
          throw new Error("step " + i + ": init_script must come before every other step");
        default:
          throw new Error("step " + i + ": unknown step " + JSON.stringify(step.do));
      }
      out.results.push(result === undefined ? null : result);
    }
  } finally {
    await browser.close();
  }
}

async function main() {
  const [htmlPath, stepsPath, quality = "low", dprArg = "1"] = process.argv.slice(2);
  const dpr = Number(dprArg);
  if (!htmlPath || !stepsPath || !(dpr > 0)) {
    process.stderr.write("usage: node tests/viz_drive.js <html_path> <steps.json> [quality] [dpr]\n");
    process.exit(2);
  }
  const steps = JSON.parse(fs.readFileSync(stepsPath, "utf8"));
  const out = { results: [], consoleErrors: [], pageErrors: [], dialogs: [], blockedRequests: [] };
  try {
    await run(htmlPath, steps, quality, dpr, out);
  } catch (err) {
    process.stderr.write("viz_drive: " + (err && err.stack ? err.stack : err) + "\n" + JSON.stringify(out) + "\n");
    process.exit(1);
  }
  process.stdout.write(JSON.stringify(out) + "\n");
}

main();
