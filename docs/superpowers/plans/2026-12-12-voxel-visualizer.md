# 3D Voxel Replay Visualizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `llm-island viz RUN_DIR [--out PATH]` writes one self-contained, offline HTML file that replays a run on a three.js voxel island: agents walking, talking, bonding, falling out and reacting to shocks, with controls to inspect them.

**Architecture:**
- Python reads the run directory once, tolerating missing files and a truncated last line, into a compact JSON **digest** (`viz/digest.py`).
- It adds a deterministic island **layout** computed from `structure.json` and the town map (`viz/layout.py`).
- It inlines the digest, the vendored three.js and the viewer's JS/CSS into one HTML template (`viz/build.py`).
- The viewer is plain browser JS in a few files under `viz/app/`, concatenated in a fixed order. It loads three.js from a blob URL and renders only what the digest holds.

**Tech Stack:** Python ≥ 3.11 with the existing deps (click, PyYAML; stdlib `json`, `hashlib`, `zlib`, `random`, `html`); three.js r170, vendored; plain ES2020 browser JS; pytest. Browser tests use Node 22 + Playwright 1.63 (`require('playwright')` via `NODE_PATH`; Chromium at `PLAYWRIGHT_BROWSERS_PATH`), test-only.

**Spec:** `docs/superpowers/specs/2026-12-12-voxel-visualizer-design.md`. Run directory formats: `README.md` § Outputs, `sim/runner.py`, `sim/game_master.py`, `sim/logging.py`.

**Spec inputs.** The spec lists seven digest inputs (`events.jsonl`, `tone.jsonl`, `resources.jsonl`, `measures.jsonl`, `graph/`, `structure.json`, `personas.json`). The plan also reads two more optional run files: `assignment.json` (the panel's model/logic) and `config.resolved.yaml` (a resource's initial stock). The spec's list is not exhaustive; both extra files obey the partial-run rule (missing is fine). (F25)

## Pre-flight amendments

This plan was checked against current staging (chaos workstream landed) before execution: `.superpowers/sdd/2026-12-12-voxel-visualizer/preflight.md` (46 rows, 27 findings). The rulings are applied in the task that owns the code; this list is only for tracing.

| Ruling | Applied in |
|---|---|
| F01 group venues become kind `group_venue` | Task 3 |
| F02 browser driver polls with `evaluate`, never `waitForFunction`/`bypassCSP` | Global Constraints, Task 6 |
| F03 hostile fixture puts hostile text on each conversation's last utterance | Task 5 |
| F04 typed `thought`, non-finite mood dropped | Task 2 |
| F05 `angle` definition, door frame `angle + 180`, oriented-box overlap test | Tasks 3, 7 |
| F06 `VIZ.modules`/`VIZ.frameHooks` in `util.js`, `main.js` owns the frame loop | Tasks 5, 6 |
| F07 playback drives `VIZ.setSky(ticks[t].hour)` | Task 7 |
| F08 `VIZ.agentWorld/agentScreen/setTick` are production API; `vizTest` delegates | Task 7 |
| F09 shock-reported stock points; `initial` before the first point | Tasks 2, 8 |
| F10 second ring for `about` agents | Task 8 |
| F11 rule sign location, lifetime, vote counts; no `rules[].votes` | Tasks 2, 8 |
| F12 decision fields, verbatim reason codes, `(text omitted…)` everywhere, "at run start", clipped error and names | Tasks 1, 2, 7, 9 |
| F13 shock `details` clipped recursively, free-text keys only, never blanked | Task 1 |
| F14 large-run test monkeypatches the budget | Task 5 |
| F15 callable template fill, regex-translated glob test, `VENDOR_DIR` | Tasks 4, 5 |
| F16 batching, `FILE_SECONDS`, `VIZ_REQUIRE_BROWSER` (fast-tier part overridden by V2) | Tasks 1–9, Global Constraints |
| F17 session run dirs read-only | Task 5 |
| F18 `pointer-events: none` overlays, sprite width ≤ 0.95, crowd click test | Tasks 5, 7, 8, 9 |
| F19 `DERIVED_FILES` | Task 5 |
| F20 layout built once | Tasks 3, 5 |
| F21 home ring phase offset, polyline paths avoid other buildings | Task 3 |
| F22 per-task evidence, small PRs | every task |
| F23 file-order reading, `graph/` missing means no day files | Task 1 |
| F24 ticks logged vs `ticks_completed`, decisions without an outcome | Tasks 1, 2, 5, 7, 9 |
| F25 extra inputs noted | above |
| F26 `VIZ.el` attribute deny-list | Task 5 |
| F27 DOM reconciled by key | Task 8 |
| V2 browser tests: deep tier always, fast tier only when viz paths changed | Task 6 (`scripts/ci`) |
| V3 old Task 4 split into Tasks 4 and 5; tasks renumbered 1..9 | whole plan |
| Stale literals ("89 conversations", "food 1.0") | Tasks 1, 2, 8 |

## Global Constraints

**Output and CLI**
- `llm-island viz RUN_DIR [--out PATH]` writes **one** self-contained HTML file. The default `--out` is `RUN_DIR/viz.html`. It prints the written path. A directory without `events.jsonl` gives `error: <message>` on stderr and exit code 2, like the other commands.
- Rerunning a simulation into a run directory deletes a stale `viz.html` there, as it already does for `metrics/` and `audit/` (through `sim.logging.DERIVED_FILES`; `rmtree(ignore_errors=True)` silently ignores a file).

**Never invent (anti-goal)**
- The page shows only what the run's files contain. Every bubble, arc, banner, mark, pile change, vote and sign maps to one logged record.
- Missing data stays visibly missing, never a plausible default. Examples: an utterance without a tone record gets a grey "unrated" arc, not "neutral"; an agent with no `esm_affect` record yet gets no mood tint; a resource with neither a logged stock point (`states`, `shock_stock`) nor a configured `initial` shows no pile (a configured initial stock is data, not a default: the tooltip says "initial stock from config"); a decision without an `action` record shows "no outcome logged".
- The view is time-faithful. At tick `t` the viewer shows only records logged at ticks `≤ t`. The graph snapshot `graph/day_DD.json` becomes visible at the last logged tick of day `DD` (it is written at the end of that day). Persona data is static and always shown; the household, workplace and group fields come from `structure.json`, which is written before tick 0, so the panel labels them "at run start" (job loss, exclusion and leader change change them later).
- Text is never rewritten. It may only be clipped, and a clip always ends in `…`. Omission is not a clip: at detail `no_text` the digest holds `""`, and **every** text surface (bubble, panel "Now", thought, reflection, persona text) shows `(text omitted: run too large)` instead of a blank. Reason codes (`invalid_amount`, `target_not_present`) are shown verbatim, underscores included.
- `ended_by` of a conversation is an agent id or the literal `"max_turns"`; it is kept as logged.

**Offline and vendoring**
- No network access at view time. three.js is **`three@0.170.0`, file `build/three.module.min.js`**: 691 648 bytes, sha256 `08fd7545d13d2c7fb65ab691530a802dafefd638596501854f267d0fb13c39e7`, from the npm tarball `three-0.170.0.tgz` (sha256 `4a608a355dcaba72e0e5383cdc814303f5b6060b43c238cdf6932dceb699238d`). Its MIT `LICENSE` has sha256 `4c40a1ef62450b857c3b2aaf294936304cd552d965fbcd9d32d4c5bcf4ba4454`. (All three were re-verified during pre-flight; the file is pure ASCII and contains no `</script`, `<script`, `<!--`.)
- Why r170: it is the last release with a single-file, import-free ES module build. r171+ (up to 0.187.0) split it into `three.core.js` + `three.module.js` and dropped the `.min` builds.
- The files live in `src/llm_island/viz/vendor/`: the `.js`, `three.LICENSE` and `VENDOR.txt` (name, version, tarball URL, both sha256s). The build checks the sha256 every time.
- No other third-party JS. Orbit and follow camera controls are written by hand (three's `OrbitControls` imports from `'three'`, so it cannot be inlined as is).
- The page loads three by putting its source in `<script type="text/plain" id="three-src">` and doing `import(URL.createObjectURL(new Blob([src], {type: "text/javascript"})))`. This was verified headless under `file://`, with the CSP below, in pre-flight.
- The page carries a CSP `<meta>`: `default-src 'none'; script-src 'sha256-<b64 of the app script>' blob:; style-src 'unsafe-inline'; img-src data: blob:`. Inline event handlers are therefore blocked. A blocked handler logs a console error, which the browser tests fail on. The CSP has no `unsafe-eval`.

**Determinism**
- The same run directory always gives a byte-identical HTML, wherever the directory sits on disk.
- The HTML holds no timestamps and no absolute paths of its own. Files are listed in sorted order (file names, `graph/day_*.json`); **records are read in file order** and never sorted (sorting would reorder same-tick events). JSON is written with `sort_keys=True`. Scenery randomness uses `random.Random(zlib.crc32(...))`, never `hash()`.

**Dependencies**
- The Python side uses the stdlib and existing dependencies only. `pyproject.toml` `dependencies` and the extras are unchanged.
- The viewer files ship as package data: extend `[tool.hatch.build.targets.wheel] include` with `src/llm_island/**/*.js`, `src/llm_island/**/*.css`, `src/llm_island/**/*.html`, `src/llm_island/viz/vendor/*`.
- Playwright is test-only and never a Python dependency. Browser tests skip with a reason when `node` or `require('playwright')` is unavailable, unless `VIZ_REQUIRE_BROWSER=1` is set, in which case the skip is a failure (`test_browser_available_when_required`). `scripts/ci deep` always sets it.

**Size and large runs**
- The reference run is 12 agents × 4 days × 8 ticks (mock, `tests/fixtures/viz_town.yaml`). It must build at detail `"full"` into an HTML of ≤ **1 200 000 bytes**. (Pre-flight estimate: three 0.69 MB + about 0.13 MB digest; the app JS and CSS together must stay under about 350 KB.)
- Any run: the digest JSON targets ≤ **2 500 000 bytes**, through the ladder `DETAIL_LEVELS = ("full", "short_text", "no_thoughts", "no_text")`. The first level that fits is used. The HTML target is ≤ **3 500 000 bytes**.
- Over budget at `no_text`, the file is still written, with a `warning:` line on stderr giving the size.
- The ladder never drops agents, ticks, positions, conversation participants and tone, shocks, rules, votes, resources, mood or the graph. Only free text is reduced. Persona text is free text (worldview, reaction style, occupation are clipped at `MAX_TEXT[detail]`); a persona `name` is clipped at 80 code points at every level.
- The page shows a visible notice whenever `detail != "full"`.

**Hostile text**
- Log text reaches the DOM only through `textContent`, non-URL `setAttribute`, or canvas `fillText`.
- The tokens `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, `eval(` and `new Function` must not appear anywhere in `viz/app/*.js` (static test). `VIZ.el` refuses attribute names starting with `on` and the names `href`, `src`, `srcdoc`, `style`, `formaction`; no `setAttribute` call in `viz/app/*.js` names them (static test).
- The digest is embedded in `<script type="application/json" id="viz-digest">` as JSON with `ensure_ascii=True`, `allow_nan=False`, and `<`, `>`, `&` written as `<`, `>`, `&`.
- Elements that show log text get the CSS class `logtext` (`unicode-bidi: isolate; overflow-wrap: anywhere; white-space: pre-wrap`).
- Overlay layers that sit over the canvas (`#bubbles`, `#banner`, floaters, mark layers) have `pointer-events: none`, so clicks reach the canvas.
- The `<title>` is `html.escape`d.
- Template placeholders are filled by a **callable** replacement (a string replacement would interpret the digest's `<` as a bad escape).

**Partial runs**
- Everything except `events.jsonl` is optional: `structure.json`, `personas.json`, `assignment.json`, `config.resolved.yaml`, `tone.jsonl`, `resources.jsonl`, `measures.jsonl`, `graph/`. `graph/` counts as missing when it holds no `day_*.json` (a real error run has an empty `graph/` directory).
- A truncated or undecodable line is skipped and counted.
- A run that ended in `budget_exhausted` or `error`, or that has no `run_end` or no ticks, still builds. Its header shows the end reason (or "no run_end logged"), and when `run_end.ticks_completed` differs from the number of logged `tick` events it says `N ticks logged (run_end ticks_completed M)`: the last logged tick can be partial (decisions without actions).

**Browser tests**
- Headless Chromium, viewport 1280×800, `deviceScaleFactor: 2`, the page opened via `file://`.
- The CSP is enforced in tests (never `bypassCSP`). `waitForFunction` uses `eval` and is blocked by the CSP, so the driver polls `page.evaluate("vizTest.ready")` every 100 ms instead; `eval` steps use `page.evaluate`, `init_script` uses `addInitScript` (both verified under this CSP).
- Every request whose URL is not `file:`, `blob:` or `data:` is aborted and counted. The count must be 0.
- Fail on any console message of type `error`, any `pageerror` and any `dialog`. Warnings are allowed: SwiftShader logs "GPU stall due to ReadPixels".
- Screenshots go to `$VIZ_EVIDENCE_DIR` (default: the test's `tmp_path`) for PR evidence.
- Cost control: every scenario is one `drive(...)` call (one Chromium launch) that carries all of its assertions; tests do not launch a browser per assertion.
- Tiering (V2): `tests/test_viz_browser.py` runs in the **deep** tier always. It runs in the **fast** tier only when the changed paths touch `src/llm_island/viz/`, `tests/test_viz_*` or `tests/viz_*` (or `scripts/ci fast --browser`). The non-browser viz test files stay in the fast tier with measured `FILE_SECONDS` entries. Implemented in Task 6.

**Process**
- Each task is one small stacked PR. `pytest -q` passes at the end of every task, and `scripts/ci fast` stays under its 60 s budget (current staging is already 45-48 s on this host: add each new test file's measured seconds to `FILE_SECONDS` in `scripts/ci`).
- Every PR follows `.github/pull_request_template.md` and `docs/pull-requests.md`: a **behaviour** image (separate from the test-log image) and a test-log image whose alt text names `pytest -q` or `scripts/ci fast` and a numeric result. Each task ends with an Evidence step naming its behaviour image.

## Review Focus

1. **A run that errored before its first tick** (persona generation failed: `events.jsonl` holds only `run_start` and `run_end` with `reason: "error"`, and there is no `structure.json`). The page loads and shows the error text. The controls are disabled and there are no console errors. Test: Task 7, `test_zero_tick_run_page`.
2. **Scrubbing backwards after playing.** Going back to tick 0 shows exactly the fresh-load tick-0 state: the same positions, and no bubbles, banners, marks or floaters left over from later ticks. Test: Task 8, `test_scrub_back_clears_transients`.
3. **Hostile text that is not markup.** An RTL override (`U+202E`) in a name or utterance must not flip the surrounding UI text. A 3000-character unbroken utterance (`HOSTILE_TEXT[7]`) wraps inside a bubble no wider than 320 CSS px. Tests: Task 8, `test_long_and_bidi_text_contained`; Task 9, `test_panel_hostile_name_isolated`.
4. **No WebGL** (old GPU, locked-down browser). The page shows a readable `#fatal` message naming WebGL instead of a blank canvas, and throws no uncaught exception. Test: Task 6, `test_no_webgl_fallback`.
5. **Many agents at one place** (a 40-member group meeting). Each agent gets a distinct slot at least 1.0 unit from every other, so none is hidden and each can be clicked. Tests: Task 7, `test_slots_distinct_for_crowds`; Task 9, `test_crowd_agents_are_clickable`.

---

## File map

| File | Responsibility |
|---|---|
| `src/llm_island/viz/__init__.py` | Re-exports `build_html`, `write_html` (Task 5) |
| `src/llm_island/viz/digest.py` | Tolerant reading of a run directory (`RunFiles`), and `build_digest` |
| `src/llm_island/viz/layout.py` | `build_layout`: deterministic island geometry and resource anchors |
| `src/llm_island/viz/vendored.py` | `THREE_VERSION`, `THREE_SHA256`, `VENDOR_DIR`, `read_three()` |
| `src/llm_island/viz/build.py` | Size ladder, safe embedding, template fill, `write_html` |
| `src/llm_island/viz/template.html` | Page shell with `{{TITLE}} {{CSP}} {{CSS}} {{DIGEST}} {{THREE}} {{APP}}` |
| `src/llm_island/viz/app/viz.css` | Styles (including `.logtext`, `pointer-events: none` layers) |
| `src/llm_island/viz/app/util.js` | `VIZ` namespace, `VIZ.modules`, `VIZ.frameHooks`, DOM helper `el()`, time lookups |
| `src/llm_island/viz/app/scene.js` | Island, buildings, trees, water, paths, sky, orbit camera |
| `src/llm_island/viz/app/agents.js` | Sprites, slots, walking, mood tint, `VIZ.agentWorld/agentScreen` |
| `src/llm_island/viz/app/social.js` | Bubbles, tone arcs, shock banner and marks, piles and floaters, rule signs and votes |
| `src/llm_island/viz/app/panel.js` | Agent panel, mood sparkline, follow camera, relationship overlay |
| `src/llm_island/viz/app/main.js` | Boot, playback controller, the single frame loop, `window.vizTest` |
| `src/llm_island/viz/vendor/…` | `three.module.min.js`, `three.LICENSE`, `VENDOR.txt` |
| `src/llm_island/cli.py` | The `viz` command |
| `src/llm_island/sim/logging.py` | `DERIVED_FILES`: delete a stale `viz.html` on rerun |
| `scripts/ci`, `.github/workflows/ci.yml`, `tests/test_ci_script.py` | `FILE_SECONDS` entries; browser-test tiering (Task 6) |
| `tests/fixtures/viz_town.yaml`, `tests/fixtures/viz_hostile.yaml` | Mock runs for the tests |
| `tests/conftest.py` | `run_fixture(name, out_dir)` helper; read-only session fixtures `viz_town_run`, `viz_hostile_run` |
| `tests/viz_support.py`, `tests/viz_drive.js` | Browser driver (Node) and its pytest wrapper |
| `tests/test_viz_digest.py`, `test_viz_layout.py`, `test_viz_vendor.py`, `test_viz_build.py`, `test_viz_browser.py` | Tests |

## Log facts the plan relies on (verified on `configs/smoke_mock.yaml`, a 12×4×8 mock run, 20 chaos scenarios and the pre-chaos tree; mock output is byte-identical before and after the chaos work)

- `events.jsonl` `type`s and the fields used:
  - `run_start`: `experiment, condition, seed, factor_values`.
  - `tick`: `tick, day, time` ("Day 1, 07:00"), `locations` {agent→location_id} (every agent, every tick, in logs seen).
  - `decision`: `agent_id, tick, day, intent{kind,text,destination,target,resource,amount,rule_id,vote,cap,secret}, trace`. `amount` and `cap` are a finite number or `null`; `vote` is bool or `null`.
    - `trace` always has `intent`.
    - ESA adds `appraisal{emotion,valence,arousal,text}` (the whole value may be `null`; inside a dict `text` has been seen `null` and `arousal` an int; `emotion`/`valence` are whatever JSON the model sent, only NaN is mapped to `null`), `self_perception`, `situation_perception`.
    - Rational adds `assessment`, `options`.
    - A decision whose reply failed to parse is `kind: "rest"` with `intent.text == "parse_failure"` (written by the sim) and has a matching `parse_failure` event with `purpose: "intent"`.
  - `action`: `agent_id, tick, location_id, kind, intent, ok, reason` (+ `resource, amount, secret` on an ok take/contribute; `rule_id` on propose_rule/vote). One per decision in a complete run; in a budget-exhausted run the last logged tick can have decisions without actions. `reason` is `ok` or a code: `unknown_destination, unknown_target, invalid_target, target_not_present, invalid_amount` (take/contribute with `amount` null, propose_rule with `cap` null), `unknown_resource, not_eligible, over_cap, insufficient, at_capacity, unknown_rule, missing_vote, not_pending, not_employed, not_at_workplace`.
  - `narration`: not used.
  - `conversation`: `id, tick, day, location_id, participant_ids, ended_by, utterances[{speaker_id,text,turn}]`. `ended_by` is an agent id or `"max_turns"`.
  - `shock`: `shock_type, tick, day, targets, controls, details{…free-form, nested…}`:
    - scarcity `{resource, quantity?, regen_per_day?, requested_quantity?}` (`quantity` is the stock after the shock);
    - exclusion `{agent, scope:{kind,id}}`, `targets` = remaining members + the excluded agent;
    - rumour `{id, claim, about}`, `targets` = the agents told;
    - job_loss `{reason, workplaces:{agent:workplace}, not_employed?:[ids]}`;
    - betrayal `{agent, resource, requested, taken, ok, reason}` (`targets == []` when `ok` is false: nothing happened);
    - leader_change `{agent, scope, left:[{id,leader}]}`; mugging `{item, place}`; custom `{text, effects:[…]}`.
  - `rule`: `event` (proposed|adopted|rejected), `tick, day, location_id, rule_id, resource, max_take_per_agent_per_day, proposer_id, status, votes{agent:bool}`. The `proposed` event is at the proposer's place; the closing event is at another place. Votes can be cast anywhere (`action.location_id`). In the reference run 7 of 17 rules never get a closing event. The closing event's `votes` is `dict(rule.votes)` (`sim/game_master.py:91`). `rule.votes` is seeded `{proposer: True}` at proposal (`world/resources.py:126`) and each ok vote assigns `rule.votes[agent] = bool(yes)` (`world/resources.py:139`): one entry per agent, a later vote **replaces** an earlier one, the proposer's seed included. So the map equals the seed `{proposer: true}` overwritten by the latest ok `vote` action per agent with tick ≤ the closing tick (checked on the reference run: 10/10). The mock never makes a proposer re-vote (`game_master.py:295` offers a vote only to agents not yet in `rule.votes`), but a parsed LLM intent can (`game_master.py:469-479` and `resources.py:130-140` do not forbid it). The sim's own tally (`resources.py:152`) counts only current members' votes; the logged map holds every vote, and the viewer shows counts of the logged map.
  - `reflection`: `agent_id, day, tick, text`.
  - `parse_failure`: `purpose, tick, day, …` (other keys by purpose: `agent_id, fallback`, `conversation_id, partial, unrated_turns`, `instrument, missing_items`, `probe_id`, `location_id`). `unrated_turns` are the turns `tone.jsonl` has no row for.
  - `run_end`: `reason` (completed|budget_exhausted|error), `ticks_completed`, optional `error` (raw exception text, unbounded). In a budget-exhausted run one more `tick` event is logged than `ticks_completed` (3 vs 2 for the 60-call smoke run). An error run before the first tick has an empty `graph/` directory and empty `tone/measures/resources` files, but no `structure.json`, `personas.json`, `assignment.json` or `config.resolved.yaml`.
- `ledger` and `state` records live in **`resources.jsonl`**, not `events.jsonl`:
  - `ledger`: `tick, day, agent_id, op` (take|contribute), `resource, amount, secret, forced` (`forced` + `secret` = the betrayal shock's take; a failed betrayal writes no row).
  - `state`: written at each day's last tick; `resource, quantity, capacity (may be null), regen_per_day, cap, scope, scope_id`.
- `tone.jsonl`: `conversation_id, turn, speaker_id, listeners, label` (warm|supportive|neutral|dismissive|hostile = `sim.tone.LABELS`), `valence` (int, -2..2), plus `day, tick, location_id, speaker, blame, gossip_about, exclusion, support_offer, mentions, rumour_ids` (unused). One row per rated utterance, no duplicates; a turn can be unrated.
- `measures.jsonl`: `type: "measure"` records with `instrument`, `agent_id`, `tick` and `scores`. Group instruments (cohesion …) carry `agent_id` too, so filter on `instrument == "esm_affect"`. `esm_affect` scores are the nine emotions on a 1–7 scale. There are also `type: "attitude"` records (no `instrument`). Logs are strict JSON (`allow_nan=False`): no NaN can appear in a real run.
- `graph/day_DD.json`: `{nodes: [...], edges: [{source,target,affinity∈[-1,1],trust∈[0,1],familiarity,last_tick}]}`; only existing directed edges are listed.
- `structure.json` (written before tick 0):
  - `households[{id,member_ids,home_id}]`
  - `workplaces[{id,name,member_ids,leader_id,location_id,workdays}]`
  - `groups[{id,name,kind,member_ids,leader_id,venue_id,meeting_days,meeting_tick,norms}]`
- `personas.json`: `[{id,name,age,occupation,worldview,reaction_style,traits,formative_memories,extra}]`.
- `assignment.json`: `{agent: {model, logic, slice}}`.
- `world.map.default_island_map()`: 7 locations, kinds `civic` ×5 (`town_square, community_centre, clinic, place_of_worship, park`) and `commercial` ×2 (`cafe, market`). No location has kind `group_venue`; group venues (`park`, `community_centre`) are `civic` in the map.
- `metrics/summary.json` exists only after `analyze`. The viewer does not read it, nor `llm_calls*.jsonl` (token counts and latency that are not finite numbers are `null` there; unaffected).
- `analysis.load.shock_cohort` returns `[]` for a betrayal with `details.ok is False`.

---

### Task 1: Digest — run timeline

**Files:**
- Create: `src/llm_island/viz/__init__.py` (empty for now), `src/llm_island/viz/digest.py`, `tests/fixtures/viz_town.yaml`
- Modify: `tests/conftest.py`, `scripts/ci` (`FILE_SECONDS`)
- Test: `tests/test_viz_digest.py`

**Interfaces:**
- Produces, in `viz/digest.py`:
  - `DIGEST_VERSION = 1`
  - `DETAIL_LEVELS = ("full", "short_text", "no_thoughts", "no_text")`
  - `MAX_TEXT = {"full": 400, "short_text": 120, "no_thoughts": 120, "no_text": 0}`
  - `NAME_MAX = 80`, `ERROR_MAX = 400`, `DETAILS_MIN = 120`
  - `class NotARunError(ValueError)`
  - `@dataclass class RunFiles`:
    - `run_dir: Path`
    - `events, tone, resources, measures: list[dict]` (file order)
    - `structure: dict | None`, `personas: list[dict]`, `assignment: dict`, `config: dict | None`
    - `graphs: dict[int, dict]` (day → snapshot)
    - `missing: list[str]` (sorted names of absent optional files; `graph/` is listed when it holds no `day_*.json`)
    - `skipped_lines: int`
  - `read_jsonl_tolerant(path: Path) -> tuple[list[dict], int]`: (records, skipped lines). Blank lines are ignored; undecodable lines and non-dict values are skipped.
  - `load_run(run_dir: Path) -> RunFiles`: raises `NotARunError` without `events.jsonl`.
  - `clip(text: object, limit: int) -> str`: `None` → `""`; non-str → `str()`; longer than `limit` → first `limit` code points + `"…"`; `limit == 0` → `""` (omission, not a clip).
  - `clip_details(shock_type: str, details: object, detail: str) -> object`: returns `details` with strings clipped **recursively** (dicts, lists), but only under the free-text keys `text`, `claim`, `item`, `place`, and `reason` when `shock_type == "job_loss"`, with limit `max(MAX_TEXT[detail], DETAILS_MIN)` (never blanked). Every other string, number, bool, key and id passes unchanged.
  - `build_digest(run: RunFiles, detail: str = "full", *, layout: dict | None = None) -> dict`. This task fills the keys `v, meta, agents, households, ticks, conversations, shocks`. (`layout`, used from Task 3, lets a caller reuse a layout: F20.)
- Digest schema, part 1. An agent index (`a`) is a position in `agents`, which is sorted by id.

| Key | Shape |
|---|---|
| `v` | `1` |
| `meta` | `{experiment, condition, seed, factor_values, end: {reason, ticks_completed, error} \| None, n_ticks, detail, missing, skipped_lines, parse_failures}`. `end.error` is `clip`ped at `ERROR_MAX`. `n_ticks` is the number of logged `tick` events (it can exceed `end.ticks_completed` by one). `parse_failures` counts `parse_failure` events |
| `agents` | `[{id, name, age, occupation, worldview, reaction_style, household: int (index into households, -1 if none), workplace: str\|None (workplace name), groups: [str] (group names), model: str\|None, logic: str\|None}]`. `name` is clipped at `NAME_MAX`; `occupation`, `worldview`, `reaction_style` at `MAX_TEXT[detail]`. Membership fields come from `structure.json` (start of run) |
| `households` | `[{id, home}]`, in `structure.json` order; the index is the colour index |
| `ticks` | `[{t, day, time, hour: float, loc: [location_id or None per agent]}]`, one per logged `tick` event in file order; `hour` is parsed from `time` ("Day 2, 13:00" → 13.0) |
| `conversations` | `[{id, t, loc, p: [a], ended_by, u: [{s: a, text, tone: label\|None, val: int\|None}]}]` |
| `shocks` | `[{t, day, type, targets: [a], controls: [a], about: [a], details}]`. `about` is `analysis.load.shock_cohort(event)` mapped to indices (guarded: a malformed event gives `[]`). `details` is `clip_details(...)` |

- Agents are the sorted union of `personas.json` ids and every `tick.locations` key. `name` is the persona name, else the id.
- Unknown agent ids inside events (not in that union) are dropped from index lists, never invented.
- Unknown event types are ignored.
- Consumes: `analysis.load.shock_cohort`, `sim.tone.LABELS`.

- [ ] **Step 1: Add the fixture and failing tests**

`tests/fixtures/viz_town.yaml` is the reference town (this exact text was validated with `llm-island validate` and run on current staging in pre-flight):

```yaml
name: viz_town
seeds: [1]
days: 4
models:
  mock: {backend: mock}
instrument_model: mock
population:
  size: 12
  mix:
    - {fraction: 0.5, model: mock, logic: minimal}
    - {fraction: 0.5, model: mock, logic: esa}
structure:
  households: {size_range: [1, 4]}
  workplaces:
    - {name: "Harbour", size: 5}
    - {name: "Clinic", size: 4}
  groups:
    - {name: "Garden Club", kind: club, size: 6, venue: park, meeting_days: [1, 3], meeting_tick: 3}
    - {name: "Neighbourhood Assoc", kind: civic, size: 5, venue: community_centre, meeting_days: [2], meeting_tick: 6}
resources:
  - {name: food, scope: town, quantity: 100, regen_per_day: 10, capacity: 150}
  - {name: club_fund, scope: group, scope_id: g00, quantity: 50}
shocks:
  - {type: resource_scarcity, day: 2, tick: 0, params: {resource: food, quantity: 30}}
  - {type: exclusion, day: 3, tick: 2, params: {agent: a00, scope: {kind: group, id: g00}}}
  - {type: rumour, day: 3, tick: 4, targets: {agents: [a01, a02]}, params: {about: a03, id: r1, claim: "a03 took the food"}}
measurement:
  individual: {swls: daily, esm_affect: twice_daily}
  group: {cohesion: daily}
conversation: {}
budget: {}
```

Measured on current staging: 32 ticks, 384 decisions, 3 shocks, about 2 s. Conversation, utterance, rule and ledger counts are read from the logs in every test and never hard-coded (they depend on the mock's draws).

`tests/conftest.py` gains a helper `run_fixture(name: str, out_dir: Path) -> Path` (loads `tests/fixtures/<name>.yaml` with `llm_island.config.load_config`, takes `expand_conditions(cfg)[0]`, calls `run_single(cond.config, cond.name, cfg.seeds[0], out_dir, factor_values=cond.factor_values)`, returns the run directory) and a session fixture `viz_town_run(tmp_path_factory) -> Path` built with it. Session fixtures are **read-only**: any test that writes into a run (viz.html, patched events) copies it with `shutil.copytree` first.

```python
def test_counts_match_logs(viz_town_run):          # never invent
    run = load_run(viz_town_run); d = build_digest(run)
    ev = run.events
    assert d["v"] == 1 and d["meta"]["detail"] == "full"
    assert len(d["agents"]) == 12 and [a["id"] for a in d["agents"]] == sorted(a["id"] for a in d["agents"])
    assert len(d["ticks"]) == sum(e["type"] == "tick" for e in ev) == 32
    assert len(d["conversations"]) == sum(e["type"] == "conversation" for e in ev)
    assert sum(len(c["u"]) for c in d["conversations"]) == sum(len(e["utterances"]) for e in ev if e["type"] == "conversation")
    assert [s["type"] for s in d["shocks"]] == ["resource_scarcity", "exclusion", "rumour"]
    assert d["meta"]["end"]["reason"] == "completed" and d["meta"]["missing"] == []

def test_positions_equal_tick_events(viz_town_run): # every ticks[t].loc[a] == tick event locations[agent id]; hour of tick 0 == 7.0
def test_tone_joined_by_conversation_and_turn(viz_town_run):  # each u.tone == tone.jsonl label for (conversation_id, turn)
def test_missing_tone_is_none_not_neutral(viz_town_run, tmp_path):  # copy run, delete tone.jsonl → all u.tone is None; "tone.jsonl" in meta.missing
def test_unrated_turn_is_none(viz_town_run, tmp_path):  # copy run, delete ONE tone row → exactly that utterance has tone None / val None
def test_shock_about_is_cohort(viz_town_run):       # exclusion.about == [index of "a00"]; rumour.about == [index of "a03"]
def test_failed_betrayal_has_no_about_or_targets(tmp_path):  # hand-written shock {shock_type: betrayal, targets: [], details: {agent:"a00", ok: false, reason:"insufficient", taken: 0.0}} → about == [] and targets == []
def test_partial_files_tolerated(viz_town_run, tmp_path):
    # copy run; delete structure.json, personas.json, assignment.json, config.resolved.yaml, measures.jsonl,
    # resources.jsonl, tone.jsonl, graph/; append '{"type": "tick", "tick": 9' (no newline) to events.jsonl
    # → builds; meta.skipped_lines == 1; meta.missing == sorted list of the 8 names; agents come from tick keys; names == ids
def test_empty_graph_dir_counts_as_missing(viz_town_run, tmp_path):  # copy run; delete graph/day_*.json but keep the directory → "graph/" in meta.missing
def test_error_before_first_tick(tmp_path):         # events.jsonl = run_start + run_end{reason:"error", error:"RuntimeError: x"}
    # → ticks == [], agents == [], meta.end.error == "RuntimeError: x", meta.n_ticks == 0
def test_error_text_clipped(tmp_path):              # run_end error "E"*5000 → meta.end.error == "E"*400 + "…"
def test_budget_exhausted_run(tmp_path, smoke_dict):  # smoke_dict + budget.max_llm_calls: 60 → meta.end.reason == "budget_exhausted";
    # meta.n_ticks == number of logged tick events and meta.n_ticks in (ticks_completed, ticks_completed + 1)   (measured 3 vs 2 on current staging)
def test_not_a_run(tmp_path):                       # load_run(empty dir) raises NotARunError
def test_clip():                                    # clip("abcdef", 3) == "abc…"; clip("abc", 3) == "abc"; clip(None, 5) == ""; clip("x", 0) == ""
def test_clip_details_recursive_free_text_only():
    # job_loss {reason:"R"*500, workplaces:{"a01":"w00"}, not_employed:["a09"]} at "full": reason clipped to 400+"…", ids untouched;
    # betrayal {reason:"insufficient", ok:false} reason untouched; custom {text:"T"*500, effects:[{op:"set_param", resource:"food", text:"U"*500}]} text clipped recursively;
    # at "no_text" the limit is 120 (never 0): {claim:"C"*500} → "C"*120 + "…"
def test_persona_strings_clipped(viz_town_run, tmp_path):  # copy run; name "N"*3000, worldview "W"*3000 → name == "N"*80 + "…"; worldview == "W"*400 + "…"; at "no_text" worldview == ""
```

- [ ] **Step 2: Run** `pytest tests/test_viz_digest.py -q`. Expected: ImportError (no `llm_island.viz`).
- [ ] **Step 3: Implement** `viz/digest.py` as specified. Read `config.resolved.yaml` with `yaml.safe_load`. Read the graph files with `sorted(Path.glob("day_*.json"))`; the day number is parsed from the name. Records stay in file order.
- [ ] **Step 4: Run** `pytest tests/test_viz_digest.py -q`, then `pytest -q`. Expected: all pass. Measure the file (`taskset -c 0,1 python -m pytest tests/test_viz_digest.py -q --durations=0`), add `"tests/test_viz_digest.py": <seconds>` to `FILE_SECONDS` in `scripts/ci`, run `scripts/ci fast` (must stay under 60 s).
- [ ] **Step 5: Commit**: `git add src/llm_island/viz tests/test_viz_digest.py tests/fixtures/viz_town.yaml tests/conftest.py scripts/ci && git commit -m "Add viz run digest: timeline, conversations, shocks"`
- [ ] **Step 6: Evidence** (PR behaviour image, separate from the test-log image): run a short `python -` snippet that prints the digest's agent, tick, conversation and shock counts for `viz_town`, save the output and render it with `scripts/render_log.py` (alt text e.g. "Digest summary of the reference run: 12 agents, 32 ticks, 3 shocks").

---

### Task 2: Digest — inner state, economy, detail levels

**Files:**
- Modify: `src/llm_island/viz/digest.py`, `scripts/ci` (`FILE_SECONDS`, only if the file's time changes noticeably)
- Test: `tests/test_viz_digest.py`

**Interfaces:**
- Consumes Task 1: `RunFiles`, `build_digest`, `clip`, `clip_details`, `MAX_TEXT`. Also `analysis.load.NEGATIVE_AFFECT`, `POSITIVE_AFFECT`.
- Produces these new digest keys:

| Key | Shape |
|---|---|
| `decisions` | `[{t, a, kind, text, dest, target: a\|None, res: str\|None, amt: float\|None, cap: float\|None, rule: str\|None, vote: bool\|None, pf: bool, ok: bool\|None, reason: str\|None, thought: {emotion?, valence?, self?, situation?, assessment?}}]`. `ok`/`reason` come from the `action` event with the same agent and tick, else `None` (the panel says "no outcome logged"). `pf` is true when a `parse_failure` event with `purpose == "intent"` exists for that agent and tick. `res/amt/cap/rule/vote` are the logged `intent` fields (`resource, amount, cap, rule_id, vote`), so a failed take (`invalid_amount`, amount `None`) can be shown. `thought` holds only the keys present **and valid** in `trace`: `emotion` (a str, else omitted), `valence` (a finite number, else omitted) from `appraisal` (a `null` appraisal gives none), `self_perception`→`self`, `situation_perception`→`situation`, `assessment` (strings, clipped; empty/null omitted) |
| `reflections` | `[{t, a, text}]` |
| `mood` | `[[t, a, m]]`. `m = round((mean(POSITIVE_AFFECT scores) − mean(NEGATIVE_AFFECT scores)) / 6, 3)` ∈ [-1, 1], from `esm_affect` measure records whose two means both have ≥ 1 non-null finite score. A record whose `m` is not finite is **dropped**, never emitted as `None` |
| `graph` | `[{day, from_t, edges: [[i, j, round(affinity*100), round(trust*100), familiarity]]}]`. `from_t` is the largest logged tick of that `day`; a snapshot for a day with no logged ticks is dropped |
| `resources` | `[{name, scope, scope_id, initial: float\|None, init_capacity: float\|None, states: [[t, quantity, capacity, cap]], shock_stock: [[t, quantity, derived]], ledger: [[t, a, op, amount, secret]]}]`, sorted by name. `initial` and `init_capacity` come from `config.resolved.yaml` `resources[].quantity` / `.capacity`, else `None`. `shock_stock` is `[[t, quantity, derived: bool]]`: the stock a shock reports or implies at the shock's tick. Logged (`derived` false): `resource_scarcity` `details.quantity` (written when `quantity` was set, already clamped to capacity: `sim/shocks.py:232-237`) and `custom` `details.effects[]` with `op == "set_param"`, a `resource` and a `quantity` (when the same effect also has a `capacity`, the point is `min(quantity, capacity)`: `set_param` clamps after setting, `world/resources.py:184-185`). Derived (`derived` true): a `set_param` effect with a `capacity` and **no** `quantity`; the sim clamps the stock to the new capacity (`world/resources.py:184-185`, called from `sim/shocks.py:366`) but logs no quantity anywhere (the shock `details` carry `effects` verbatim; `resources.jsonl` writes `state` rows only at each day's last tick, and the clamp is not a ledger op). The point is `min(latest logged stock point at <= t, new capacity)`, emitted only when that latest point exists and exceeds the new capacity; with no earlier point nothing is invented. The clamp is deterministic sim behaviour applied to a logged value, which is why it does not break "never invent"; the pile's tooltip says "clamped to capacity N by a shock (derived)" |
| `rules` | `[{t, event, loc, id, resource, cap, proposer: a\|None}]` — no vote list; votes live in `votes` |
| `votes` | `[{t, a, rule, yes, loc}]`, from `action` events with `kind == "vote"` and `ok` true; `yes` is `action.intent.vote`. Counts at tick ≤ t (Task 8) replay the sim's map: start from `{proposer: true}`, then assign each vote in file order (`votes[agent] = yes`), so a later vote by the same agent, the proposer included, replaces the earlier entry and nobody is counted twice; yes/no are the counts of the map's values |

- Detail levels apply to free text (utterance `text`, decision `text`, `thought` strings, reflection `text`, persona text, shock `details` via `clip_details`). Each is `clip(text, MAX_TEXT[detail])`.
  - `no_thoughts` and `no_text` also drop `thought` (`{}`) and `reflections` (`[]`).
  - `no_text` leaves texts `""`.
- Non-finite floats anywhere in the digest become `None` (a final recursive pass); real logs cannot contain them (strict JSON), so this is a defence for hand-edited files.

- [ ] **Step 1: Write the failing tests**

```python
def test_decisions_and_outcomes(viz_town_run):     # len == decision events (384); every ok/reason equals the matching action event
def test_decision_fields_for_failures(viz_town_run, tmp_path):  # copy run; set one decision intent {kind:"take", amount:null, resource:"food"} and its action ok:false reason "invalid_amount"
    # → that decision has amt None, res "food", ok False, reason "invalid_amount"
def test_decision_without_action_has_ok_none(tmp_path, smoke_dict):  # smoke + budget.max_llm_calls: 60 → the last logged tick has a decision with ok None and reason None
def test_parse_failure_flag(viz_town_run, tmp_path):  # copy run; add parse_failure {purpose:"intent", agent_id:"a02", tick:3, day:1, fallback:"rest"} → that decision pf True, others False
def test_esa_thought_fields(viz_town_run):         # an esa agent's decision has thought keys ⊆ {emotion, valence, self, situation}; a minimal agent's thought == {}
def test_thought_is_typed(tmp_path):               # hand-written decisions: appraisal null; appraisal {emotion: 7, valence: "high", text: null} → thought == {}; appraisal {emotion:"calm", valence: 0.25, text:null} → {emotion:"calm", valence:0.25}
def test_mood_from_esm_affect_only(viz_town_run):  # mood ticks ⊆ ticks of esm_affect records; first mood tick == 3; all -1 <= m <= 1
def test_graph_visible_only_after_day_end(viz_town_run):
    d = build_digest(load_run(viz_town_run))
    assert [g["day"] for g in d["graph"]] == [1, 2, 3, 4]
    assert [g["from_t"] for g in d["graph"]] == [7, 15, 23, 31]
def test_resources_from_logs(viz_town_run):
    run = load_run(viz_town_run)
    food = next(r for r in build_digest(run)["resources"] if r["name"] == "food")
    logged = [r for r in run.resources if r["type"] == "state" and r["resource"] == "food"]
    assert food["initial"] == 100 and [s[0] for s in food["states"]] == [7, 15, 23, 31]
    assert [s[1] for s in food["states"]] == [r["quantity"] for r in logged]          # read from resources.jsonl, no literals
    assert food["shock_stock"] == [[8, 30.0, False]]                                         # the day-2 scarcity shock's logged quantity
def test_shock_stock_clamp_derived(viz_town_run, tmp_path):  # copy run; custom shock effect {op:set_param, resource:food, capacity:10} → shock_stock gains [t, 10.0, True] when the latest logged food stock > 10; none when <= 10 or no earlier point; {quantity:5, capacity:3} → [t, 3.0, False]; scarcity point has derived False
def test_vote_replay_proposer_revote(viz_town_run, tmp_path):  # copy run; add an ok vote action by a pending rule's proposer (opposite vote) → replay with assignment semantics has one entry for the proposer with the later value; closing votes map (hand-set to the sim's rule) equals the replay
def test_rules_and_votes(viz_town_run):            # rules count == rule events; every vote ⇔ an ok vote action; "votes" not a key of any rule
def test_vote_replay_matches_closing_event(viz_town_run):  # for every adopted/rejected rule event: {proposer: True} updated by the latest ok vote action per agent with tick <= closing tick == the event's logged votes map
def test_no_config_means_no_initial(viz_town_run, tmp_path):  # delete config.resolved.yaml → every initial is None
def test_detail_levels_shrink(viz_town_run):
    run = load_run(viz_town_run)
    sizes = [len(json.dumps(build_digest(run, lvl))) for lvl in DETAIL_LEVELS]
    assert sizes == sorted(sizes, reverse=True) and sizes[0] > sizes[-1]
    d = build_digest(run, "no_text")
    assert all(u["text"] == "" for c in d["conversations"] for u in c["u"]) and d["reflections"] == []
    assert len(d["conversations"]) == len(build_digest(run)["conversations"])   # structure kept
    assert all(isinstance(s["details"], dict) and s["details"] for s in d["shocks"])   # shocks never blanked
def test_nan_becomes_none(tmp_path):               # a measures line with "happiness": NaN (json.loads accepts it) → no NaN in json.dumps(digest, allow_nan=False); that mood record is absent
```

- [ ] **Step 2: Run** `pytest tests/test_viz_digest.py -q`. Expected: the new tests fail with KeyError.
- [ ] **Step 3: Implement** the new sections in `build_digest`.
- [ ] **Step 4: Run** `pytest tests/test_viz_digest.py -q && pytest -q`. Expected: pass.
- [ ] **Step 5: Commit**: `git commit -am "Digest: decisions, mood, graph, resources, rules, detail levels"`
- [ ] **Step 6: Evidence**: render a `python -` printout of one failed decision (reason code, amount, thought) and the food `states`/`shock_stock` rows of the reference run with `scripts/render_log.py`.

---

### Task 3: Deterministic island layout

**Files:**
- Create: `src/llm_island/viz/layout.py`
- Modify: `src/llm_island/viz/digest.py` (adds `digest["layout"]`), `scripts/ci` (`FILE_SECONDS`)
- Test: `tests/test_viz_layout.py`

**Interfaces:**
- Consumes: `world.map.default_island_map()`, and `structure.json` as a dict.
- Produces `build_layout(structure: dict | None, resources: list[dict], extra_location_ids: Iterable[str]) -> dict`. Here `resources` is digest `resources`, and `extra_location_ids` is every location id seen in the digest. The result:

```
{"square": {"x": 0, "z": 0, "size": 8},
 "radius": int,                       # island radius; water beyond
 "locations": {id: {"name", "kind", "x", "z", "angle", "w", "d", "door": [x, z]}},
 "paths": [[[x, z], ...]],            # polylines (>= 2 points): square edge → each door, sorted
 "trees": [[x, z]],                   # sorted
 "anchors": {resource_name: location_id}}
```

- `build_digest(run, detail, *, layout=None)` builds the layout **once** (after `resources` and the location ids are known) and reuses a passed-in `layout` (the detail ladder in Task 5 builds it once and passes it for all four levels).
- Rules:
  - The town map is `default_island_map()`, plus `home_<hid>` (kind `home`, name `Home <hid>`) per household, plus each workplace's `location_id` (kind `workplace`, the workplace's `name`).
  - **Group venues (F01):** the map has no `group_venue` kind (the sim never creates one). Every location that is some group's `venue_id` in `structure["groups"]` gets kind `group_venue` (park and community_centre in the reference town), so all five spec kinds can occur.
  - Inner ring: every non-home location sorted by `(KIND_ORDER.index(kind), id)`, with `KIND_ORDER = ("civic", "commercial", "workplace", "group_venue")`, at equal angles from 0°. Its radius is `max(16, ceil(n_inner * 10 / (2π)))`.
  - Home ring: homes in household-id order at equal angles starting at half an inner-ring step (`180 / n_inner` degrees), radius `max(30, inner_r + 12, ceil(n_homes * 7 / (2π)))`. A household's members stand clustered at its door (the JS slots do this).
  - Island radius is the home ring + 10.
  - `extra_location_ids` not in the map go to the home ring after the homes, as kind `home`, named by their id.
  - `angle` (F05): the building's polar angle around the square in **degrees, in [0, 360)**, rounded to 2 decimals (the construction angle, never an `atan2` result). The door faces the origin, so a building's outward normal (from its centre through the door, away from the building) points at world angle `angle + 180`; the viewer rotates a door-frame offset by `angle + 180` degrees (Task 7).
  - Footprints `(w, d)`: home (4, 4), workplace (7, 5), civic (6, 6), commercial (5, 5), group_venue (6, 6). `w` runs along the façade (tangent), `d` along the radial. Each building faces the square; `door` is the footprint edge midpoint nearest the origin.
  - Paths (F21): an inner-ring building's path is the straight segment from the square edge to its door. A home's path is a polyline that bends through the centre of the nearest gap between inner-ring buildings, so it does not cross another building; the layout tests are the arbiter, the waypoint radius may be adjusted until they pass.
  - Trees: `random.Random(zlib.crc32(json.dumps(structure, sort_keys=True).encode()))`, target `3 × n_locations` trees, at most `50 ×` that many attempts. A tree must be inside `radius - 3`, outside the square, ≥ 4 from any building's oriented footprint box, and ≥ 2 from any path polyline. Coordinates are rounded to int.
  - Anchors: `town` → `market` if present else `town_square`; `household` → that home; `workplace` → its `location_id`; `group` → its `venue_id`; anything unresolvable → `town_square`.
  - Every number is an int, or a float rounded to 2 decimals.

- [ ] **Step 1: Write the failing tests**

```python
def test_deterministic_and_order_independent(viz_town_run):  # same input twice → equal; structure with shuffled dict key order → equal json.dumps(sort_keys=True)
def test_every_logged_location_placed(viz_town_run):          # every loc in digest ticks/conversations/rules is a key of layout["locations"]
def test_rings(viz_town_run):                                 # every home's distance from 0 > every non-home's distance; homes' stored angles strictly increase with household id; all angles in [0, 360)
def test_group_venues_rekinded(viz_town_run):                 # park and community_centre have kind "group_venue"; kinds present == {"home","workplace","civic","commercial","group_venue"}
def test_no_overlaps_many_households():                       # synthetic structure with 60 households, 6 workplaces → no two oriented footprint boxes (w x d rotated to face the square, separating-axis test) intersect
def test_trees_clear_of_buildings_and_paths(viz_town_run)     # len(trees) > 0; every tree ≥ 4 from every oriented box and ≥ 2 from every path polyline
def test_paths_do_not_cross_other_buildings(viz_town_run):    # no path polyline intersects the oriented box of any building except the one it ends at
def test_door_faces_square(viz_town_run):                     # for every location, the door is the box edge midpoint nearest the origin, and (door - centre) points toward the origin (dot product with (-cos angle, -sin angle) > 0)
def test_anchors(viz_town_run):                               # food → "market"; club_fund → venue of g00 (read from structure.json, "park" in the reference town)
def test_no_structure(tmp_path):                              # build_layout(None, [], ["town_square"]) → the 7 default locations, no homes
def test_digest_has_layout(viz_town_run)                      # build_digest(...)["layout"]["anchors"]["food"] == "market"; passing layout= reuses the same object
```

- [ ] **Step 2: Run** `pytest tests/test_viz_layout.py -q`. Expected: ImportError.
- [ ] **Step 3: Implement** `build_layout` and call it once in `build_digest`.
- [ ] **Step 4: Run** `pytest tests/test_viz_layout.py tests/test_viz_digest.py -q && pytest -q`. Expected: pass. Add the measured `tests/test_viz_layout.py` seconds to `FILE_SECONDS`; run `scripts/ci fast`.
- [ ] **Step 5: Commit**: `git add src/llm_island/viz tests/test_viz_layout.py scripts/ci && git commit -m "Add deterministic voxel island layout"`
- [ ] **Step 6: Evidence**: write a small throwaway script (not committed) that draws `build_layout` of the reference run as an SVG (boxes, paths, trees), open it with Playwright or any browser and screenshot it ("Top-down island layout of the reference town: five building kinds around the square").

---

### Task 4: Vendored three.js and package data

**Files:**
- Create: `src/llm_island/viz/vendor/three.module.min.js`, `three.LICENSE`, `VENDOR.txt`, `src/llm_island/viz/vendored.py`, `tests/test_viz_vendor.py`
- Modify: `pyproject.toml` (the `include` list only), `scripts/ci` (`FILE_SECONDS`)
- Test: `tests/test_viz_vendor.py`

**Interfaces:**
- Produces, in `viz/vendored.py`:
  - `THREE_VERSION = "0.170.0"`
  - `THREE_SHA256 = "08fd7545d13d2c7fb65ab691530a802dafefd638596501854f267d0fb13c39e7"`
  - `VENDOR_DIR: Path` (the `vendor/` directory next to the module; tests monkeypatch it)
  - `read_three() -> str`: reads `VENDOR_DIR / "three.module.min.js"`, raises `RuntimeError("vendored three.js sha256 mismatch …")` unless its sha256 is `THREE_SHA256`.
- `pyproject.toml` `include` gains the four patterns from Global Constraints (Dependencies).

- [ ] **Step 1: Vendor three.js.** Fetch it in a scratch directory outside the repo: `npm pack three@0.170.0 && tar xzf three-0.170.0.tgz`. Copy `package/build/three.module.min.js` → `vendor/three.module.min.js` and `package/LICENSE` → `vendor/three.LICENSE`. Write `VENDOR.txt` with name, version, `https://registry.npmjs.org/three/-/three-0.170.0.tgz`, the tarball sha256 and the file sha256. Check with `sha256sum` against the Global Constraints values (pre-flight reproduced all three).
- [ ] **Step 2: Write the failing tests** (`tests/test_viz_vendor.py`)

```python
def test_vendored_three_pinned():          # sha256(vendor file) == THREE_SHA256; len == 691648; read_three() returns it; "The MIT License" in three.LICENSE; "0.170.0" in VENDOR.txt; both other sha256s in VENDOR.txt
def test_vendored_three_is_safe_to_inline():  # none of "</script", "<script", "<!--" (case-insensitive) in read_three()
def test_tampered_three_rejected(monkeypatch, tmp_path):  # copy the vendor dir, change one byte, monkeypatch vendored.VENDOR_DIR → read_three() raises RuntimeError matching "sha256 mismatch"
def test_package_data_patterns():
    # glob_to_regex(pattern) is a small helper in the test: "**/" = zero or more directories, "*" = no "/", re.fullmatch on the posix path.
    # sanity: it matches "src/llm_island/cli.py" against "src/llm_island/**/*.py" and does not match "src/llm_island/cli.js".
    # then: every file under src/llm_island/viz (excluding __pycache__) matches at least one pattern of [tool.hatch.build.targets.wheel] include (read with tomllib).
    # NOT PurePath.match (treats ** as one segment) and NOT PurePath.full_match (3.13+; the project supports 3.11).
```

- [ ] **Step 3: Run** `pytest tests/test_viz_vendor.py -q`. Expected: fail (no module), then implement `vendored.py` and the `pyproject.toml` patterns.
- [ ] **Step 4: Run** `pytest tests/test_viz_vendor.py -q && pytest -q`. Expected: pass. Add `tests/test_viz_vendor.py` to `FILE_SECONDS`.
- [ ] **Step 5: Commit**: `git add src/llm_island/viz/vendor src/llm_island/viz/vendored.py tests/test_viz_vendor.py pyproject.toml scripts/ci && git commit -m "Vendor three.js r170 with its licence and a pinned hash"`
- [ ] **Step 6: Evidence**: render the terminal output of `sha256sum src/llm_island/viz/vendor/three.module.min.js` plus `cat src/llm_island/viz/vendor/VENDOR.txt` with `scripts/render_log.py` ("Vendored three.js hash matches the pinned sha256").

---

### Task 5: HTML builder and `viz` command

**Files:**
- Create:
  - `src/llm_island/viz/build.py`, `src/llm_island/viz/template.html`
  - `src/llm_island/viz/app/viz.css`, `src/llm_island/viz/app/util.js`, `src/llm_island/viz/app/main.js`
  - `tests/fixtures/viz_hostile.yaml`, `tests/test_viz_build.py`
- Modify:
  - `src/llm_island/viz/__init__.py`, `src/llm_island/cli.py`, `src/llm_island/sim/logging.py`
  - `README.md` (CLI table, Outputs table, a "Viewer" paragraph, and the sentence "Rerunning into the same run directory overwrites the logs and deletes the old `metrics/`, `audit/` and `viz.html`"), `tests/conftest.py`, `scripts/ci` (`FILE_SECONDS`)

**Interfaces:**
- Consumes Tasks 1–4: `load_run`, `build_digest`, `DETAIL_LEVELS`, `NotARunError`, `vendored.read_three`, `vendored.THREE_VERSION`, `vendored.THREE_SHA256`.
- Produces, in `viz/build.py`:
  - `APP_FILES: tuple[str, ...] = ("util.js", "main.js")`. Later tasks insert `scene.js`, `agents.js`, `social.js` and `panel.js` before `main.js`. `main.js` is always last.
  - `DIGEST_BUDGET_BYTES = 2_500_000`, `HTML_BUDGET_BYTES = 3_500_000`, `REFERENCE_HTML_BYTES = 1_200_000` (read as module globals at call time, so tests can monkeypatch them)
  - `embed_json(obj) -> str`: `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`, then replace `<` with `<`, `>` with `>` and `&` with `&` (the literal six-character JSON escapes, so `</script>` can never appear in the digest).
  - `fit_digest(run: RunFiles) -> tuple[dict, str]`: builds the layout once, then returns the digest at the first level in `DETAIL_LEVELS` whose `embed_json` is ≤ `DIGEST_BUDGET_BYTES`, else `no_text`.
  - `build_html(run_dir: Path) -> str`
  - `write_html(run_dir: Path, out: Path | None = None) -> Path`: creates the parent directory, writes UTF-8 and returns the path. It emits `warning: viz.html is N bytes (budget HTML_BUDGET_BYTES)` on stderr via `click.echo(err=True)` when over budget.
- Template fill:
  - Single pass with `re.sub(r"\{\{(TITLE|CSP|CSS|DIGEST|THREE|APP)\}\}", <callable>, template)` — **a callable**, never a replacement string (the digest contains `<`; a string replacement would treat it as an escape) — so log text that contains `{{APP}}` is never expanded.
  - `TITLE = html.escape(f"LLM Island — {experiment}/{condition}/seed {seed}")`.
  - `CSP` uses `base64(sha256(APP))`.
  - `build_html` raises `RuntimeError` if `THREE` or `APP` contains `</script` or `<!--` (case-insensitive).
- Page DOM ids, which later tasks fill: `#run-title`, `#run-end`, `#detail-note`, `#stage` (canvas container), `#fatal`, `#controls` (`#play`, `#speed`, `#scrub`, `#tick-label`), `#banner`, `#panel`, `#overlay-toggle`, `#bubbles` (overlay layer). `#bubbles` and `#banner` have `pointer-events: none` in `viz.css`.
- JS namespace:
  - `util.js` starts `const VIZ = (window.VIZ = window.VIZ || {});` and defines `VIZ.modules = []` (init functions `(THREE, digest) => void`, registered by later files, run in registration order by `VIZ.start`) and `VIZ.frameHooks = []` (functions `(t, phase, now) => void`, run each frame in registration order). It exists before any other app file loads.
  - It provides `VIZ.el(tag, {cls, attrs}, text) -> Element`, which sets text only via `textContent`, and throws for an attribute name that starts with `on` or is one of `href, src, srcdoc, style, formaction`.
  - It provides `VIZ.latestAt(rows, t, key = r => r.t) -> row | undefined`: the last row with key ≤ t, with rows sorted.
- `main.js` boots and owns the **single frame loop** (`requestAnimationFrame`: advance playback, run `VIZ.frameHooks` in order, then render):
  - It parses `#viz-digest` and fills the header (`#run-title`; `#run-end` = `reason` plus `error`, or "no run_end logged", plus `N ticks logged (run_end ticks_completed M)` when the two differ; `#detail-note` when `detail != "full"`). Elements that show log text have class `logtext`.
  - It imports three via the blob URL, then calls `VIZ.start(THREE, digest)`, which runs `VIZ.modules`.
  - On any failure it calls `VIZ.fatal(message)`, which shows `#fatal` via `textContent`.
  - It sets `window.vizTest = {ready: false, revision: null, …}`. `ready` becomes true after the first rendered frame, or after the header is filled when there is no WebGL work, and also after `VIZ.fatal` (so tests never hang on a broken page).
- CLI: `@main.command() viz(run_dir, out)`. `NotARunError` → `_fail(str(e))`. On success it echoes the path.
- `sim/logging.py`: `DERIVED_FILES = ("viz.html",)` next to `DERIVED_DIRS`; `RunLogger.__init__` unlinks each (`missing_ok=True`).
- `tests/conftest.py` gains the read-only session fixture `viz_hostile_run`: it runs `viz_hostile` with `run_fixture`, then rewrites `events.jsonl`:
  - **utterance text (F03):** build the slot list = the last utterance of every conversation, in conversation order, then all other utterances in order. Slot `k` gets `HOSTILE_TEXT[ORDER[k % 9]]` with `ORDER = (0, 7, 1, 2, 3, 4, 5, 6, 8)`, from `llm_island.chaos.scenario.HOSTILE_TEXT`. The fixture asserts at least 2 conversations, so `HOSTILE_TEXT[0]` and `[7]` (the 3000-character one) are each the last utterance of some conversation: the paused view (phase 1) shows only the last utterance of each conversation, so a planted text that is not last is never rendered.
  - every decision `intent.text` is replaced round-robin by `HOSTILE_TEXT` entries (index `k % 9`); the decision `text` of agent index 0 at tick 0 is set to `"]]></script><!--"`.
  - The lines are re-dumped with `sort_keys=True`.

- [ ] **Step 1: Add the hostile fixture and failing tests**

`tests/fixtures/viz_hostile.yaml` (mock backend, 4 agents, 1 day; validated and run in pre-flight: 7 conversations, 29 utterances, one custom shock):

```yaml
name: viz_hostile
seeds: [1]
days: 1
models:
  mock: {backend: mock}
instrument_model: mock
population:
  size: 4
  mix:
    - {fraction: 1.0, model: mock, logic: esa}
  personas:
    - {id: a00, name: "<img src=x onerror=alert(1)>"}
    - {id: a01, name: "Zoe ‮evil‬ é 🧑‍💻"}
    - {id: a02, name: "</script><script>alert(2)</script>"}
    - {id: a03, name: "{{APP}}"}
structure:
  households: {size_range: [1, 2]}
  workplaces:
    - {name: "<b>Shop</b>", size: 3}
resources:
  - {name: food, scope: town, quantity: 100, regen_per_day: 10, capacity: 150}
shocks:
  - {type: custom, day: 1, tick: 2, params: {text: "<script>alert(3)</script> the bank failed"}}
measurement:
  individual: {swls: daily}
conversation: {}
budget: {}
```

```python
def test_deterministic_bytes(viz_town_run, tmp_path):     # build twice → equal; shutil.copytree to another path → equal bytes
def test_reference_size(viz_town_run):
    html = build_html(viz_town_run).encode()
    assert len(html) <= REFERENCE_HTML_BYTES and '"detail":"full"' in html.decode()
def test_ladder_picks_first_level_that_fits(viz_town_run, monkeypatch):
    # monkeypatch build.DIGEST_BUDGET_BYTES to just under embed_json(full) → detail "short_text" (or the first level that fits);
    # to 1 → "no_text" and write_html warns "warning:" on stderr (capsys) but still writes; conversation/agent/tick counts equal the full digest's
def test_large_run_degrades_within_budget(viz_town_run, tmp_path, monkeypatch):
    # copy the run; set every utterance, intent and trace text to "x" * 5000; monkeypatch DIGEST_BUDGET_BYTES = 250_000 and HTML_BUDGET_BYTES = 1_000_000
    # (at the real 2.5 MB budget the 400-char full clip always fits this run: the budget is patched, not the data)
    # → build_html succeeds; embedded meta.detail != "full"; len(html) <= patched HTML budget; conversation count unchanged
def test_template_fill_is_literal(viz_hostile_run):       # placeholder text in log data is never expanded and no re.error: agents named "{{APP}}" round-trip; digest "<" escapes survive
def test_hostile_text_is_inert_in_html(viz_hostile_run):
    html = build_html(viz_hostile_run)
    digest_part = html.split('id="viz-digest">', 1)[1].split("</script>", 1)[0]
    assert "<" not in digest_part and ">" not in digest_part and "&" not in digest_part
    assert html.count("<script") == 3 and "<img" not in html   # digest, three-src, app; nothing injected
    names = {a["name"] for a in json.loads(digest_part)["agents"]}
    assert "{{APP}}" in names and "<img src=x onerror=alert(1)>" in names   # literal round-trip: no placeholder expansion
def test_title_escaped(viz_hostile_run, tmp_path)   # copytree first; experiment name with "<x>" (patch run_start) → "&lt;x&gt;" in <title>
def test_no_unsafe_dom_sinks():                    # for every viz/app/*.js: none of innerHTML, outerHTML, insertAdjacentHTML, document.write, "eval(", "new Function"
def test_no_unsafe_attribute_names():              # no setAttribute(...) in viz/app/*.js names href, src, srcdoc, style, formaction or on*; util.js defines the VIZ.el deny-list
def test_csp_hash_matches_app(viz_town_run)        # CSP meta sha256 == base64(sha256(app script text)); the CSP has no 'unsafe-eval'
def test_app_files_load_order():                   # util.js first and main.js last in APP_FILES; util.js defines VIZ.modules and VIZ.frameHooks
def test_cli_viz(viz_town_run, tmp_path):          # copytree the run first; CliRunner: ["viz", copy, "--out", tmp/"v.html"] exit 0, file exists, path echoed; default out == copy/"viz.html"
def test_cli_viz_not_a_run(tmp_path):              # exit 2, "error:" in stderr
def test_rerun_deletes_viz(tmp_path, smoke_dict)   # run, write viz.html, rerun same dir → viz.html gone; metrics/ and audit/ behaviour unchanged
def test_hostile_run_has_visible_planted_text(viz_hostile_run):  # fixture self-check: HOSTILE_TEXT[0] and HOSTILE_TEXT[7] are each the last utterance of some conversation
```

- [ ] **Step 2: Run** `pytest tests/test_viz_build.py -q`. Expected: ImportError / failures.
- [ ] **Step 3: Implement** the builder, template, `util.js`, `main.js` (boot and frame loop), `viz.css`, the CLI, the logger change, the README rows and sentence.
- [ ] **Step 4: Run** `pytest tests/test_viz_build.py tests/test_viz_vendor.py -q && pytest -q`. Expected: pass. Then `llm-island viz <a mock run>` prints the path. Add `tests/test_viz_build.py` to `FILE_SECONDS`; run `scripts/ci fast`.
- [ ] **Step 5: Commit**: `git add -A src/llm_island/viz src/llm_island/cli.py src/llm_island/sim/logging.py README.md tests scripts/ci && git commit -m "Add viz command: self-contained HTML builder"`
- [ ] **Step 6: Evidence**: render the terminal output of `llm-island viz <reference run>` followed by `ls -l viz.html` and `grep -c '<script' viz.html` with `scripts/render_log.py` ("llm-island viz writes one HTML file for the reference run").

---

### Task 6: Island scene, browser test harness and tiering

**Files:**
- Create: `src/llm_island/viz/app/scene.js`, `tests/viz_support.py`, `tests/viz_drive.js`, `tests/test_viz_browser.py`
- Modify: `src/llm_island/viz/build.py` (`APP_FILES` gains `scene.js`), `src/llm_island/viz/app/main.js`, `viz.css`, `scripts/ci`, `tests/test_ci_script.py`, `.github/workflows/ci.yml`, `README.md` (the Testing section)

**Interfaces:**
- Consumes: `digest.layout` (Task 3), `VIZ.modules`, `VIZ.frameHooks`, `VIZ.start`, `VIZ.fatal` (Task 5).
- Produces, in `scene.js`:
  - `VIZ.buildScene(THREE, layout) -> {scene, camera, renderer, root}`. It builds voxel terrain (a disk of radius `layout.radius`), water beyond it, path voxels along each polyline in `layout.paths`, trees, the square, and one blocky building per location `kind`. There are five kinds (`home, workplace, civic, commercial, group_venue`); each must look distinct (distinct silhouette and palette, builder's choice).
  - `VIZ.setSky(hour: number)`: sky colour, sun direction and light intensity as a function of the hour. Night is 21:00–05:00, dawn/dusk blend over one hour. Before any tick it uses hour 12. (Playback drives it: Task 7.)
  - `VIZ.orbit`, the camera controller: drag to rotate, wheel to zoom (clamped 15–200 units), right-drag to pan. It exposes `target: THREE.Vector3` and `update()`.
  - If `renderer` creation throws or `getContext("webgl2"|"webgl")` returns null, `VIZ.fatal("WebGL is not available in this browser; the replay needs WebGL.")`.
  - It registers itself with `VIZ.modules.push(...)` (the registry already exists: Task 5) and adds a frame hook that renders.
- `window.vizTest` gains `revision` (three's `REVISION`, `"170"`), `triangles()` (`renderer.info.render.triangles` of the last frame), `skyLuminance()` (relative luminance of the current sky colour), `buildingKinds()` (the kinds built) and `kindSignature(kind)` (triangle count plus main colour of that kind's building).
- `tests/viz_drive.js`: `node tests/viz_drive.js <html_path> <steps.json>` prints one JSON object on stdout:
  - `{results: [...], consoleErrors: [...], pageErrors: [...], dialogs: [...], blockedRequests: [...]}`
  - It applies the launch, route and listener rules from Global Constraints (CSP enforced; no `bypassCSP`; no `waitForFunction`).
  - Steps:
    - `{"do": "wait_ready"}` polls `page.evaluate("vizTest.ready")` every 100 ms, 20 s timeout
    - `{"do": "eval", "js": "<expression>"}` → result (`page.evaluate(string)`)
    - `{"do": "click", "x", "y"}`
    - `{"do": "wait", "ms"}`
    - `{"do": "screenshot", "path"}`
    - `{"do": "init_script", "js"}` runs (`addInitScript`) before page load, and must come first
- `tests/viz_support.py`:
  - `browser_available() -> bool`: `node` on PATH and `node -e "require('playwright')"` exits 0.
  - `needs_browser`: `pytest.mark.skipif(not browser_available() and os.environ.get("VIZ_REQUIRE_BROWSER") != "1", reason="node + playwright not available")`.
  - `drive(html: Path, steps: list[dict]) -> dict`: runs the script with a 120 s timeout and asserts exit 0.
  - `evidence_dir(tmp_path) -> Path`: `$VIZ_EVIDENCE_DIR` or `tmp_path`.
  - `assert_clean(out)`: no console errors, page errors, dialogs or blocked requests.
- `scripts/ci` tiering (V2), reusing its changed-path logic:
  - `VIZ_BROWSER_FILE = "tests/test_viz_browser.py"`, `VIZ_PATHS = ("src/llm_island/viz/", "tests/test_viz_", "tests/viz_")`.
  - `_changed_files(base: str | None) -> list[str] | None`: factored out of `cmd_changed` (same git calls: `git diff --name-only <base> -- CHANGED_PATHS` plus untracked files; `base=None` means `HEAD`); `None` when git fails. `cmd_changed` is rewritten on top of it with unchanged output and exit codes.
  - `include_browser(base: str | None, force: bool) -> bool`: `True` when `force`; `True` when `_changed_files` is `None` (when in doubt, run); else `True` iff any changed path starts with a `VIZ_PATHS` prefix.
  - `fast_files(files: list[str], include: bool) -> list[str]`: `files` without `VIZ_BROWSER_FILE` unless `include`.
  - `scripts/ci fast [--base REF] [--browser]`: partitions `fast_files(_test_files(), include_browser(args.base, args.browser))`; the single-process path (`jobs == 1`) adds `--ignore=tests/test_viz_browser.py` when excluded. It prints `browser tests: included (<why>)` or `browser tests: skipped (no viz path changed; use --browser to force)`. `_test_files()` itself is unchanged (`test_ci_script` asserts `set(FILE_SECONDS) <= set(_test_files())`).
  - `scripts/ci deep` runs, after the chaos run and whatever its exit code, `python -m pytest -q tests/test_viz_browser.py` with `VIZ_REQUIRE_BROWSER=1` set in that subprocess's environment (`env={**os.environ, "VIZ_REQUIRE_BROWSER": "1"}`), so a missing Node, Playwright or Chromium **fails** the deep tier instead of skipping it, and returns non-zero if either step failed. This local behaviour is the primary guarantee; GitHub Actions is not relied on. The `deep` job in `.github/workflows/ci.yml` also gets a step before `scripts/ci deep`: `npm install --no-save playwright@1.63` then `npx playwright install --with-deps chromium` (with `NODE_PATH` set to the npm root so `require('playwright')` resolves), best effort: with that step missing or failing, deep fails rather than passes without browser coverage.
  - `.github/workflows/ci.yml`: the "Did code change?" step writes `base=$base` to `$GITHUB_OUTPUT`, and the fast step runs `scripts/ci fast --base "${{ steps.changed.outputs.base }}"`.
  - README Testing section and the `scripts/ci` docstring gain the tiering rule.

- [ ] **Step 1: Write the failing tests**

`tests/test_viz_browser.py` (all `@needs_browser`; the HTML is built with `write_html(viz_town_run, tmp_path / "town.html")`; **one `drive` call per scenario**, carrying all its steps):

```python
def test_browser_available_when_required():           # if VIZ_REQUIRE_BROWSER == "1": assert browser_available(); else skip with a reason
def test_page_loads_clean(viz_town_run, tmp_path):
    out = drive(html, [{"do": "wait_ready"},
                       {"do": "eval", "js": "vizTest.revision"},
                       {"do": "eval", "js": "vizTest.triangles()"},
                       {"do": "eval", "js": "document.getElementById('run-end').textContent"},
                       {"do": "eval", "js": "VIZ.setSky(23); vizTest.skyLuminance()"},
                       {"do": "eval", "js": "VIZ.setSky(12); vizTest.skyLuminance()"},
                       {"do": "screenshot", "path": str(evidence_dir(tmp_path) / "viz-overview.png")}])
    assert_clean(out)
    assert out["results"][1] == "170" and out["results"][2] > 1000 and "completed" in out["results"][3]
    assert out["results"][4] < out["results"][5]               # night is darker than noon (the sky follows setSky)
def test_no_webgl_fallback(viz_town_run, tmp_path):   # init_script stubs HTMLCanvasElement.prototype.getContext to return null for webgl/webgl2
    # → #fatal visible and contains "WebGL"; pageErrors == []; dialogs == []   (consoleErrors are NOT asserted: three logs one before throwing)
def test_budget_run_header(tmp_path, smoke_dict):     # smoke + budget.max_llm_calls: 60 → build; #run-end contains "budget_exhausted" and "ticks logged"; assert_clean
def test_five_building_kinds_distinct(viz_town_run, tmp_path):  # eval vizTest.buildingKinds() == the five kinds present in the layout; vizTest.kindSignature(kind) pairwise distinct
```

`tests/test_ci_script.py` additions:

```python
def test_changed_files_matches_cmd_changed(repo)                         # _changed_files lists code paths and untracked code files; None for an unknown ref; cmd_changed output unchanged
def test_include_browser(monkeypatch)                                    # force=True → True; changed ["src/llm_island/viz/x.js"], ["tests/test_viz_build.py"], ["tests/viz_support.py"] → True; ["src/llm_island/cli.py"], ["README.md"] → False; _changed_files None → True
def test_fast_files_drops_browser_file_unless_included()                 # "tests/test_viz_browser.py" removed when include False, kept when True; every other file kept
def test_fast_skips_browser_tests_for_unrelated_changes(monkeypatch, capsys, two_cores)   # partitions passed to run_processes lack the browser file; stdout has "browser tests: skipped"
def test_fast_runs_browser_tests_when_viz_changed(monkeypatch, capsys, two_cores)        # file present; "browser tests: included"
def test_fast_single_process_ignores_browser_file(monkeypatch, one_core)                 # jobs == 1 → "--ignore=tests/test_viz_browser.py" in the pytest args
def test_deep_runs_browser_tests_after_chaos(monkeypatch, tmp_path)      # subprocess.run call list ends with pytest -q tests/test_viz_browser.py; a failing chaos run still runs it; non-zero if either fails
def test_deep_requires_browser(monkeypatch, tmp_path)                    # the browser subprocess's env has VIZ_REQUIRE_BROWSER == "1" even when the caller's env lacks it or sets "0"; with browser_available() False the pytest run fails (exit non-zero), it does not skip
```

- [ ] **Step 2: Run** `VIZ_REQUIRE_BROWSER=1 pytest tests/test_viz_browser.py tests/test_ci_script.py -q`. Expected: fail (no scene: `triangles()` undefined; no `include_browser`). Locally a SKIP of the browser file means Node or Playwright was not found; this environment has both, so with `VIZ_REQUIRE_BROWSER=1` a skip is a failure: stop and report it.
- [ ] **Step 3: Implement** `scene.js`, the driver, the support module and the `scripts/ci`, workflow and README changes. Register `scene` in `VIZ.modules`. The frame loop is `main.js`'s (Task 5); `scene.js` adds a frame hook that renders.
- [ ] **Step 4: Run** `VIZ_REQUIRE_BROWSER=1 pytest tests/test_viz_browser.py tests/test_viz_build.py tests/test_ci_script.py -q && pytest -q` (the plain `pytest -q` runs the browser file too). Check that `test_reference_size` still holds. Run `scripts/ci fast --base <merge base>` (browser file included, because viz paths changed) and record its wall time; add the measured `tests/test_viz_browser.py` seconds to `FILE_SECONDS`. Run `scripts/ci fast --base origin/staging` on a tree where only `docs/` differs to confirm the browser file is skipped and the tier stays under 60 s.
- [ ] **Step 5: Commit**: `git add -A src/llm_island/viz tests scripts/ci .github/workflows/ci.yml README.md && git commit -m "Viz: voxel island, sky, orbit camera; browser harness; tiered browser tests"`
- [ ] **Step 6: Evidence**: behaviour image = `viz-overview.png` (overview of the reference town at tick 0), plus the `scripts/ci fast` output showing "browser tests: skipped/included" rendered with `scripts/render_log.py`.

---

### Task 7: Agents and playback controls

**Files:**
- Create: `src/llm_island/viz/app/agents.js`
- Modify: `build.py` (`APP_FILES`), `main.js`, `viz.css`
- Test: `tests/test_viz_browser.py`

**Interfaces:**
- Consumes: `digest.agents`, `households`, `ticks`, `mood`, `layout` (`locations[].door`, `angle`, `paths`), `VIZ.latestAt`, `VIZ.setSky`, `VIZ.modules`, `VIZ.frameHooks`, and the scene from Task 6.
- Produces, in `agents.js`:
  - `VIZ.slotOffset(k: int, n: int) -> [dx, dz]`. Position `k` (0-based, `0 <= k < n`) of `n` agents at one place, as an offset from the door in the door's frame: `dz` along the outward normal (from the footprint centre through the door, away from the building; world direction `angle + 180` degrees, where `angle` is the building's polar angle in degrees from Task 3), `dx` along the façade (the normal turned 90°); the caller rotates it into world space by `angle + 180` degrees and adds the door. The slots lie on rings `i = 0, 1, 2, ...` around a centre in front of the door. Ring `i` has radius `r_i = 1.2 + 1.1 * i` and holds `m_i = floor(pi / asin(0.55 / r_i))` slots (6, 13, 19, 25, ...); slots are filled in order, ring 0 first. Slot `j` of ring `i` is at angle `a = 2 * pi * j / m_i + (pi / m_i) * (i % 2)` (odd rings are offset by half a slot), so `dx = r_i * cos(a)` and `dz = c(n) + r_i * sin(a)`. The centre distance `c(n) = r_outer(n) + 0.6`, where `r_outer(n)` is the radius of the outermost ring in use for `n` agents (1.2 for `n <= 6`, 4.5 for `n = 40`); this is what `n` is for. Every slot then has `dz >= 0.6`: in front of the façade, so none lies inside the building's own footprint, which is entirely at `dz <= 0`. Any two slots are at least 1.1 apart (the same for every `n`, checked for `n` up to 80), which meets the 1.0 minimum of `test_slots_distinct_for_crowds`. The order is agent index among those present.
  - `VIZ.agentPositionAt(a, t, phase) -> [x, y, z]`.
    - For `phase` ∈ [0, 1] within tick `t`: during `phase < 0.4` the agent walks from its tick `t-1` slot via the square to its tick `t` slot, eased; from 0.4 on it stands at its tick `t` slot.
    - At `t = 0`, or when the location is unchanged, it stands still.
    - An agent with `loc == None` at `t` is hidden.
  - **Production accessors (F08)**, defined on `VIZ` (not on the test hook): `VIZ.agentWorld(a) -> [x, y, z] | null` and `VIZ.agentScreen(a) -> [x, y] | null` (CSS px relative to the viewport; both `null` while the agent is hidden), and `VIZ.setTick(t)` (clamps, sets `phase = 1`, updates `#scrub` and `#tick-label`, calls `VIZ.setSky(ticks[t].hour)`). `window.vizTest` only delegates to them. Later tasks consume the `VIZ.*` names.
  - Sprites:
    - one `THREE.Sprite` per agent, world width ≤ 0.95 units (so no two sprites overlap at the 1.1 slot spacing), a canvas texture with a blocky figure in the household colour (`household == -1` → grey) and the name drawn with `fillText`, clipped to 24 code points with `…`;
    - mood tint: `latestAt(mood for a, t)` (per-agent sorted lists built once at init); `m > 0` lerps toward warm yellow and `m < 0` toward blue, by `|m|`; no record → no tint.
- Playback, in `main.js`:
  - `#play` toggles; `#speed` ∈ {0.5, 1, 2, 4, 8} (1× = 3 s per tick); `#scrub` is `<input type=range min=0 max=n_ticks-1>`.
  - `#tick-label` shows `ticks[t].time`.
  - On every tick change the playback calls `VIZ.setSky(ticks[t].hour)` (no interpolation inside a tick: nothing is logged between ticks); before any tick the sky stays at hour 12.
  - Playing past the last tick pauses there.
  - A scrub sets `t` and `phase = 1`. A paused view is always `phase = 1`.
  - With `n_ticks == 0`, all controls are `disabled` and `#tick-label` reads "no ticks logged".
- `window.vizTest` gains (delegating to `VIZ`):
  - `tick()`, `nTicks()`, `agentCount()` (sprites created), `spriteWidth()`
  - `agentWorld(a)`, `agentScreen(a)`
  - `setTick(t)` (same code path as the scrubber's `input` event)
  - `play()`, `pause()`, `setSpeed(x)`

- [ ] **Step 1: Write the failing tests** (each scenario is one `drive` call)

```python
def test_agent_count(viz_town_run, tmp_path):     # vizTest.agentCount() == 12 == len(digest agents)
def test_play_pause_scrub(viz_town_run, tmp_path):
    t_move = first tick t>0 where some agent's digest loc differs from t-1          # computed in Python from build_digest
    steps = [wait_ready, eval "vizTest.tick()",                                       # 0
             eval "vizTest.setSpeed(8); vizTest.play()", wait 1500, eval "vizTest.tick()",   # advanced (> 0)
             eval "vizTest.pause(); vizTest.tick()", wait 1000, eval "vizTest.tick()",       # equal while paused
             eval "vizTest.setTick(0); JSON.stringify([...Array(12).keys()].map(a=>vizTest.agentWorld(a)))",
             eval f"document.getElementById('scrub').value={t_move}; document.getElementById('scrub').dispatchEvent(new Event('input')); vizTest.tick()",
             eval "JSON.stringify(...positions...)", eval "document.getElementById('tick-label').textContent",
             screenshot "viz-agents.png"]
    # asserts: advanced > 0; paused values equal; scrub tick == t_move; positions differ; label == digest ticks[t_move].time; assert_clean
def test_sky_follows_tick_clock(viz_town_run, tmp_path):  # setTick(0) (07:00), setTick(first night tick: hour >= 21 or < 5, found in Python from the digest), setTick(first 13:00 tick):
    # vizTest.skyLuminance() at the night tick < at tick 0 and < at the 13:00 tick
def test_slots_distinct_for_crowds(viz_town_run, tmp_path):   # Review Focus 5: for n=40, all pairwise distances of VIZ.slotOffset(k,40) >= 1.0 (and >= 1.1); no slot lies inside its building footprint (every VIZ.slotOffset(k,40)[1] >= 0.6, i.e. in front of the façade); for n in 1..80 the same distance property
def test_slots_point_toward_square(viz_town_run, tmp_path):   # for a location with angle θ and n=6: the world position of slot (0,6) is closer to the origin than the door (the door frame is rotated by θ+180)
def test_sprite_width_fits_slot_spacing(viz_town_run, tmp_path):  # vizTest.spriteWidth() <= 0.95
def test_zero_tick_run_page(tmp_path):                         # Review Focus 1: run dir with run_start + run_end{error}; page clean,
    # #run-end contains the error text, #play/#scrub disabled, #tick-label == "no ticks logged", agentCount() == 0
def test_hidden_when_location_missing(viz_town_run, tmp_path): # copy the run; drop "a01" from tick 5's `locations` in events.jsonl
    # → digest ticks[5].loc[1] is None; in the page setTick(5): agentWorld(1) is null; setTick(6): not null
def test_budget_run_last_tick_partial(tmp_path, smoke_dict):   # smoke + budget.max_llm_calls: 60 → page builds clean; nTicks() == meta.n_ticks (3); the last tick can be selected; #run-end shows "ticks logged"
```

- [ ] **Step 2: Run** `VIZ_REQUIRE_BROWSER=1 pytest tests/test_viz_browser.py -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement** `agents.js` and the playback controller.
- [ ] **Step 4: Run** `VIZ_REQUIRE_BROWSER=1 pytest tests/test_viz_browser.py tests/test_viz_build.py -q && pytest -q`; update `FILE_SECONDS` for the browser file; `scripts/ci fast --browser` stays under 60 s. Expected: pass.
- [ ] **Step 5: Commit**: `git commit -am "Viz: agent sprites, walking, mood tint, play/pause/speed/scrub"` (add `agents.js` first)
- [ ] **Step 6: Evidence**: behaviour image = `viz-agents.png` (agents standing at their slots with household colours; a second frame mid-walk if easy).

---

### Task 8: Social replay — bubbles, tone arcs, shocks, piles, rules

**Files:**
- Create: `src/llm_island/viz/app/social.js`
- Modify: `build.py` (`APP_FILES`), `main.js`, `viz.css`
- Test: `tests/test_viz_browser.py`

**Interfaces:**
- Consumes: digest `conversations`, `shocks`, `resources` (`states`, `shock_stock`, `initial`, `ledger`), `rules`, `votes`, `layout.anchors`, `meta.detail`; `VIZ.agentPositionAt`, `VIZ.agentScreen` (Task 7); `VIZ.el`, `VIZ.frameHooks` (Task 5).
- Produces `VIZ.renderSocial(t, phase)`, registered as a frame hook after the agents. It recomputes all transient **state** for `(t, phase)` from the digest every call, with no incremental model state (this is what keeps scrubbing correct); DOM nodes are reconciled by key (conversation id, shock id, agent index, rule id) and `textContent` is rewritten only when the text changes, so there is no per-frame DOM rebuild or flicker (F27):
  - **Bubbles.** For each conversation at `t`, its utterances are spread evenly over `phase ∈ [0.4, 1]`; the one due is shown, and at `phase = 1` the last one.
    - Each is a `div.bubble.logtext` in `#bubbles` (`pointer-events: none`): `max-width: 320px`, text via `textContent`, positioned over the speaker each frame from `VIZ.agentScreen`.
    - At `detail == "no_text"` (digest text `""`) the bubble reads "(text omitted: run too large)".
  - **Arcs.** For the shown utterance, one arc from the speaker to each other participant: a raised quadratic curve.
    - Colour by `tone`: warm, supportive, neutral, dismissive, hostile on a green → grey-blue → red ramp. `None` → grey `#9a9a9a` and dashed.
    - No conversation at `t` → no arcs.
  - **Shocks.** `#banner` shows type, `ticks[t].time` and every `details` entry as `key: value`, only at `t == shock.t`; a non-string value is rendered with `JSON.stringify` (nested dicts/lists such as `workplaces`, `left`, `effects`, `not_employed`), all via `textContent`. A betrayal with `ok: false` therefore shows `ok: false` and its `reason`.
    - **Target marks** (a red voxel ring under each `targets` sprite, spec: "marks its targets") show for ticks `shock.t … last tick of shock.day`.
    - **About marks (F10):** agents in `about` (excluded agent, rumour subject, betrayer; empty for a failed betrayal) get a second, differently coloured (orange) ring over the same ticks; an agent both targeted and about shows both. The scrubber shows one tick marker per shock (navigation aid).
  - **Piles.** At `layout.anchors[name]`, a voxel stack for the stock shown at `t` = the latest logged stock point with tick ≤ `t`, taken from `states` and `shock_stock` together (on a tick tie the `states` row wins); else `initial` at any `t`; else no pile. Scale `S` = the maximum over every non-null finite value of: `init_capacity`, each `states` capacity, each `states` and `shock_stock` quantity, `initial` (ignoring nulls). Layers = `round(8 * stock / S)` (8 = max layers); `S` empty or `0` (a resource whose every value is 0) gives 0 layers and never NaN or a division by zero. An uncapped resource with only a configured `initial` therefore has `S = initial` and shows 8 layers. The pile's tooltip (`title`, via `setAttribute`) says "stock as of tick N", "initial stock from config", or, for a derived point, "clamped to capacity N by a shock (derived)". Ledger rows at `t` show floaters above the agent: `+n` for `contribute`, `−n` for `take` (the stock moves that way), with a lock glyph if `secret`.
  - **Rules (F11).** A sign for rule `id` stands at `rules[proposed].loc` from the proposed tick until the tick of the matching `adopted`/`rejected` rule record inclusive, or until the last tick if the rule has no closing record. It shows `id`, `resource ≤ cap`, its status (pending/adopted/rejected, from the records at ≤ t) and the yes/no counts at ≤ t: replay of the sim's `rule.votes` map (start `{proposer: true}`, assign each `votes` entry with tick ≤ t in file order, a later vote replaces the agent's earlier one, the proposer's seed included), then count the values. A ✓/✗ voxel appears over each voter at that vote's tick.
- `window.vizTest` gains:
  - `visibleBubbles() -> int`, `bubbleTexts() -> string[]`
  - `arcCount() -> int`
  - `bannerText() -> string | null`
  - `markedAgents() -> int[]` (target rings), `aboutAgents() -> int[]` (about rings)
  - `pileStock(name) -> number | null` (the stock quantity currently shown), `pileHeight(name) -> number | null` (voxel layers)
  - `signCount() -> int`, `signInfo(ruleId) -> {loc, status, yes, no} | null`

- [ ] **Step 1: Write the failing tests** (tick choices are computed in Python from `build_digest(load_run(run))`; one `drive` call per scenario)

```python
def test_bubbles_match_conversations(viz_town_run, tmp_path):
    # at a tick with k conversations: visibleBubbles() == k, arcCount() == sum(len(c.p)-1);
    # bubbleTexts() == [last utterance text of each, in digest order]; at a tick with none: 0 and 0
def test_shock_banner_and_marks(viz_town_run, tmp_path):
    # setTick(exclusion.t): "exclusion" in bannerText(); sorted(markedAgents()) == exclusion.targets; aboutAgents() == exclusion.about ([index of a00])
    # setTick(exclusion.t + 1): bannerText() is None; marks still shown; setTick(first tick of next day): markedAgents() == [] and aboutAgents() == []
    # setTick(rumour.t): bannerText() contains "claim: a03 took the food"; aboutAgents() == [index of a03]; markedAgents() == rumour.targets
def test_failed_betrayal_banner_has_no_marks(tmp_path):   # hand-edit a copy of the run: add a betrayal shock {targets: [], details: {agent:"a00", ok:false, reason:"insufficient", taken:0.0, requested:1.0, resource:"food"}}
    # → at its tick bannerText() contains "ok: false" and "insufficient"; markedAgents() == [] and aboutAgents() == []
def test_piles_follow_logged_stock(viz_town_run, tmp_path):
    # expected stocks computed in Python from the digest (never literals): pileStock("food") at t=0 == initial; at 7 == states[0] quantity;
    # at 8 == shock_stock quantity (the scarcity shock) and at 14 equal to 8; at 15 == states[1] quantity; pileHeight("food") at t=0 > at t=8 (100 → 30)
    # a resource with neither states, shock_stock nor initial (copy the run, delete config.resolved.yaml and its state rows) → pileStock(name) is null and pileHeight(name) is null
    # uncapped, initial only (copy the run: config.resolved.yaml resource without `capacity`, state rows deleted, initial 40) → pileStock == 40, pileHeight == 8 (S = initial); with initial 0 → pileHeight == 0 (not NaN)
    # capacity-only clamp (copy the run; custom shock effect {op: set_param, resource: food, capacity: 10} at tick T, latest logged food stock > 10) → pileStock at T == 10, tooltip contains "derived"; at T-1 unchanged; capacity 500 (above the stock) or no earlier point → pile unchanged / none
    # set_param with quantity 5 and capacity 3 → pileStock == 3 (min), not derived
def test_rule_signs(viz_town_run, tmp_path):
    # before the first rule event signCount() == 0; at the first proposed tick signCount() >= 1 and signInfo(id).loc == the proposed record's loc;
    # a rule with no closing record is still shown at the last tick; a closed rule's sign is gone the tick after its closing tick; proposer re-vote (copy the run; add an ok `vote` action by the proposer of a pending rule with the opposite vote, and set the closing event's `votes` to the sim's map): signInfo yes/no equals the replayed map's counts and the proposer is counted once (never yes+no for one agent);
    # signInfo(id) yes/no at several ticks == counts replayed in Python from the digest (proposer yes + latest vote per agent, tick <= t)
def test_scrub_back_clears_transients(viz_town_run, tmp_path):   # Review Focus 2
    # setTick(0) → record (bubbles, arcs, banner, marks, about marks, piles, signs, positions); play at speed 8 for 2 s; pause; setTick(0) → identical record
def test_overlay_layers_do_not_eat_clicks(viz_town_run, tmp_path):  # getComputedStyle('#bubbles').pointerEvents == "none" and '#banner' likewise; elementFromPoint at a bubble's centre is the canvas
def test_no_text_detail_shows_omitted(viz_town_run, tmp_path, monkeypatch):  # monkeypatch DIGEST_BUDGET_BYTES = 1 → detail no_text; every bubbleText == "(text omitted: run too large)"; the banner still shows non-text details (resource name, ids); #detail-note visible
def test_hostile_text_inert_in_page(viz_hostile_run, tmp_path):
    # assert_clean(out) (a CSP-blocked handler would show as a console error);
    # eval "document.querySelectorAll('#bubbles img, #bubbles script, #banner img, #banner script').length" == 0;
    # at the custom shock tick: bannerText() contains "<script>alert(3)</script> the bank failed" verbatim;
    # at the tick of the conversation whose LAST utterance is HOSTILE_TEXT[0] (found in Python from the rewritten events; guaranteed by the fixture): that exact string in bubbleTexts()
def test_long_and_bidi_text_contained(viz_hostile_run, tmp_path):   # Review Focus 3
    # at the tick of the conversation whose last utterance is HOSTILE_TEXT[7] ("A"*3000, clipped to 400 + "…"): every .bubble getBoundingClientRect().width <= 320;
    # getComputedStyle(bubble).unicodeBidi == "isolate"; #tick-label text unchanged by the RTL utterance
```

- [ ] **Step 2: Run** `VIZ_REQUIRE_BROWSER=1 pytest tests/test_viz_browser.py -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement** `social.js`. Register `VIZ.renderSocial` as a frame hook after the agents.
- [ ] **Step 4: Run** `VIZ_REQUIRE_BROWSER=1 pytest tests/test_viz_browser.py tests/test_viz_build.py -q && pytest -q`. Expected: pass, including `test_reference_size`. Update the browser file's `FILE_SECONDS`.
- [ ] **Step 5: Commit**: `git commit -am "Viz: speech bubbles, tone arcs, shock banners, resource piles, rule signs"` (add `social.js` first)
- [ ] **Step 6: Evidence**: behaviour image = `viz-social.png` (a frame at the exclusion shock tick showing the banner, ring marks, bubbles and arcs).

---

### Task 9: Inspection — agent panel, follow camera, relationship overlay

**Files:**
- Create: `src/llm_island/viz/app/panel.js`
- Modify: `build.py` (`APP_FILES`), `main.js`, `viz.css`
- Test: `tests/test_viz_browser.py`

**Interfaces:**
- Consumes: digest `agents`, `decisions`, `reflections`, `mood`, `graph`, `households`, `structure`-derived fields (`workplace`, `groups`); `VIZ.latestAt`, `VIZ.el`, `VIZ.orbit`, `VIZ.agentWorld`, `VIZ.agentScreen`, `VIZ.setTick` and the sprites from Task 7.
- Produces:
  - **Picking.** A click on the canvas raycasts the sprites; a hit opens `#panel` for that agent, and a miss closes it. `VIZ.openPanel(a)` / `VIZ.closePanel()`.
  - **The panel** re-renders on every tick change. All text is `textContent` in `.logtext` elements:
    - `#panel-name` (name, and the id if it differs);
    - persona: age, occupation, worldview, reaction style, model/logic, and "at run start": household id, workplace, groups (they come from `structure.json`, written before tick 0). Persona text that is `""` at detail `no_text` shows `(text omitted: run too large)`;
    - **Now**: the latest decision at ≤ t: kind, `text`, destination/target name, resource and amount when logged, and the outcome from `ok`/`reason`: `ok` → "ok"; `ok == false` → `failed: <reason code verbatim>` (e.g. `failed: target_not_present`, `failed: invalid_amount`); `ok == null` → "no outcome logged"; `pf` → "(reply could not be parsed: fell back to rest)". A destination not in the layout is shown as logged. At `no_text` the text shows `(text omitted: run too large)`;
    - **Thought**: the `thought` fields present, and the latest reflection at ≤ t. If none: "no thought logged". At `no_thoughts`/`no_text`: "omitted (run too large)";
    - **Relationships**, from the snapshot with the largest `from_t ≤ t`: the top 3 and bottom 3 outgoing affinity (name, affinity, trust; an edge appears once if fewer than 6 exist). If none: "no snapshot until end of day 1";
    - **Mood trend**: an SVG sparkline (`createElementNS` + `setAttribute` only) of `mood` points for this agent at ≤ t. If none: "no affect measure yet".
  - `#follow` button (created by `panel.js`): while on, `VIZ.orbit.target` lerps to the agent each frame. Orbit input or closing the panel ends the follow.
  - `#overlay-toggle`: when on, a line between `i` and `j` for each unordered pair in the visible snapshot with `max(|aff_ij|, |aff_ji|) ≥ 20` (affinity ×100; a missing direction is not counted as 0 in the colour mean: only logged values), coloured by the mean affinity of the logged directions (red < 0 < green), opacity `∝ |mean|`, between current sprite positions. Before any visible snapshot, nothing is drawn.
- `window.vizTest` gains `panelAgent() -> int | null`, `overlayLines() -> int`, `cameraTarget() -> [x, y, z]`.

- [ ] **Step 1: Write the failing tests** (one `drive` call per scenario)

```python
def test_click_agent_shows_details(viz_town_run, tmp_path):
    # setTick(10); [x, y] = vizTest.agentScreen(3); click(x, y) → panelAgent() == 3;
    # #panel-name text startswith digest agents[3].name; panel text contains agents[3].occupation, "at run start" and the latest decision's kind at t<=10;
    # screenshot evidence "viz-panel.png"; assert_clean
def test_crowd_agents_are_clickable(viz_town_run, tmp_path):   # Review Focus 5
    # pick (Python, from the digest) a tick with >= 4 agents at one location; for 3 of them setTick(t), click agentScreen(a) → panelAgent() == a each time (three distinct values)
def test_panel_is_time_faithful(viz_town_run, tmp_path):
    # openPanel(a); setTick(0): text contains "no affect measure yet" and "no snapshot until end of day 1";
    # setTick(7): sparkline has 1+ points; relationships listed
def test_panel_outcomes_verbatim(viz_town_run, tmp_path):
    # copy the run; edit one decision/action pair to ok:false reason "target_not_present" and another to reason "invalid_amount" (intent amount null, kind take);
    # openPanel(agent); setTick(that tick) → panel text contains "failed: target_not_present" / "failed: invalid_amount" (underscores kept);
    # a decision with no action record (drop the action line) → "no outcome logged"
def test_panel_no_text_detail(viz_town_run, tmp_path, monkeypatch):   # monkeypatch DIGEST_BUDGET_BYTES = 1 → panel "Now" and thought show "(text omitted: run too large)" / "omitted (run too large)"
def test_follow_moves_camera(viz_town_run, tmp_path)    # openPanel(a), click #follow, setTick(t_move for a), wait 1500 → cameraTarget() within 2 units of agentWorld(a)
def test_overlay_toggle(viz_town_run, tmp_path)         # setTick(0): overlayLines()==0 after toggle on; setTick(31): == count computed in Python from digest graph day 4; toggle off → 0
def test_panel_hostile_name_isolated(viz_hostile_run, tmp_path):   # Review Focus 3
    # open the panel for the agent named "<img src=x onerror=alert(1)>": #panel-name textContent startswith that exact string;
    # querySelectorAll('#panel img').length == 0; unicodeBidi of #panel-name == "isolate"; assert_clean
```

- [ ] **Step 2: Run** `VIZ_REQUIRE_BROWSER=1 pytest tests/test_viz_browser.py -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement** `panel.js`, picking, follow and the overlay.
- [ ] **Step 4: Run** `VIZ_REQUIRE_BROWSER=1 pytest tests/test_viz_browser.py tests/test_viz_build.py -q && pytest -q`. Expected: pass, including `test_reference_size`. Then `VIZ_EVIDENCE_DIR=<dir> VIZ_REQUIRE_BROWSER=1 pytest tests/test_viz_browser.py -q` leaves `viz-overview.png`, `viz-agents.png`, `viz-social.png` and `viz-panel.png`. Update the browser file's `FILE_SECONDS`.
- [ ] **Step 5: Commit**: `git commit -am "Viz: agent panel, follow camera, relationship overlay"` (add `panel.js` first)
- [ ] **Step 6: Evidence**: behaviour image = `viz-panel.png` (panel open on an agent with mood sparkline and relationships).

---

## Self-review notes

- **Spec coverage:**
  - Command and one HTML → T5. Voxel island, five building kinds (group venues re-kinded in T3), trees, water, paths, day/night sky → T3, T6; the sky follows the clock → T7.
  - Billboard sprites with household colour and mood tint → T7. Walking → T7.
  - Bubbles, tone arcs, shock banner and marks, piles, rule proposals and votes → T8.
  - Play/pause/speed/scrubber → T7. Agent panel, overlay, orbit, follow → T6 and T9.
  - Determinism → T3 and T5. Non-goals (live streaming, editing, photoreal) → nothing built.
  - Anti-goals: never invent → T1, T2 and T8 count tests plus the time-faithful tests; offline → T4 vendoring plus the T6 blocked-request check; partial runs → T1, T5, T7.
  - Constraints: stdlib only → T4 package-data test; vendored with licence → T4; layout from `structure.json` and the map → T3; digest inputs → T1 and T2 (plus the two extra optional files, noted under the header); Python unit tests for digest and layout → T1–T3; Playwright smoke with screenshots → T6–T9.
- **Interfaces used across tasks (each Consumes names an earlier Produces):**
  - T1 → T2: `RunFiles`, `build_digest`, `clip`, `clip_details`, `MAX_TEXT`. T1/T2 → T3: `resources[].scope/scope_id`, `ticks[].loc`, `build_digest(layout=...)`.
  - T4: `vendored.read_three`, `THREE_SHA256`, `VENDOR_DIR` → T5 `build.py`. T5: `VIZ.modules`, `VIZ.frameHooks`, `VIZ.start`, `VIZ.fatal`, `VIZ.el`, `VIZ.latestAt`, `window.vizTest`, `APP_FILES`, `DIGEST_BUDGET_BYTES`.
  - T6: `VIZ.buildScene`, `VIZ.setSky`, `VIZ.orbit`; consumes `layout.paths` polylines (T3). T7: `VIZ.slotOffset`, `VIZ.agentPositionAt`, `VIZ.agentWorld/agentScreen/setTick` (production), `vizTest.*` delegates; consumes `layout.locations[].angle` (T3), `VIZ.setSky` (T6).
  - T8 consumes `VIZ.agentScreen`/`agentPositionAt` (T7), `resources.shock_stock`, `rules`, `votes`, `shocks.about` (T1/T2). T9 consumes `decisions` fields `res/amt/pf/ok` (T2), `VIZ.agentWorld/agentScreen/setTick` (T7), `VIZ.orbit` (T6).
  - `APP_FILES` order: `util, scene, agents, social, panel, main`.
- **Scripts:** `scripts/ci` changes live only in T6 (tiering) and the `FILE_SECONDS` entries in T1–T5 and T7–T9 for each new or changed test file.
