// Browser driver for the viz tests: node tests/viz_drive.js <html_path> <steps.json>
//
// Opens the page over file:// in headless Chromium (viewport 1280x800, deviceScaleFactor 2) with
// its CSP enforced (no bypassCSP), runs the steps in order and prints one JSON object on stdout:
//   {results: [one per step], consoleErrors, pageErrors, dialogs, blockedRequests}
// Every request whose URL is not file:, blob: or data: is aborted and listed. Dialogs are
// dismissed and listed. Nothing here uses waitForFunction (it evals, which the CSP blocks):
// "wait_ready" polls page.evaluate("vizTest.ready") every 100 ms instead.
//
// Steps: {do: "init_script", js} (before page load; only at the start), {do: "wait_ready"},
// {do: "eval", js}, {do: "click", x, y}, {do: "wait", ms}, {do: "screenshot", path}.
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

async function run(htmlPath, steps, out) {
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 2 });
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
    await page.goto(pathToFileURL(htmlPath).href);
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
        case "click":
          await page.mouse.click(step.x, step.y);
          break;
        case "wait":
          await page.waitForTimeout(step.ms);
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
  const [htmlPath, stepsPath] = process.argv.slice(2);
  if (!htmlPath || !stepsPath) {
    process.stderr.write("usage: node tests/viz_drive.js <html_path> <steps.json>\n");
    process.exit(2);
  }
  const steps = JSON.parse(fs.readFileSync(stepsPath, "utf8"));
  const out = { results: [], consoleErrors: [], pageErrors: [], dialogs: [], blockedRequests: [] };
  try {
    await run(htmlPath, steps, out);
  } catch (err) {
    process.stderr.write("viz_drive: " + (err && err.stack ? err.stack : err) + "\n" + JSON.stringify(out) + "\n");
    process.exit(1);
  }
  process.stdout.write(JSON.stringify(out) + "\n");
}

main();
