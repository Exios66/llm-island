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

## Global Constraints

**Output and CLI**
- `llm-island viz RUN_DIR [--out PATH]` writes **one** self-contained HTML file. The default `--out` is `RUN_DIR/viz.html`. It prints the written path. A directory without `events.jsonl` gives `error: <message>` on stderr and exit code 2, like the other commands.
- Rerunning a simulation into a run directory deletes a stale `viz.html` there, as it already does for `metrics/` and `audit/`.

**Never invent (anti-goal)**
- The page shows only what the run's files contain. Every bubble, arc, banner, mark, pile change, vote and sign maps to one logged record.
- Missing data stays visibly missing, never a plausible default. Examples: an utterance without a tone record gets a grey "unrated" arc, not "neutral"; an agent with no `esm_affect` record yet gets no mood tint; a resource with no logged stock shows no pile.
- The view is time-faithful. At tick `t` the viewer shows only records logged at ticks `≤ t`. The graph snapshot `graph/day_DD.json` becomes visible at the last logged tick of day `DD` (it is written at the end of that day). Persona data is static and always shown.
- Text is never rewritten. It may only be clipped, and a clip always ends in `…`.

**Offline and vendoring**
- No network access at view time. three.js is **`three@0.170.0`, file `build/three.module.min.js`**: 691 648 bytes, sha256 `08fd7545d13d2c7fb65ab691530a802dafefd638596501854f267d0fb13c39e7`, from the npm tarball `three-0.170.0.tgz` (sha256 `4a608a355dcaba72e0e5383cdc814303f5b6060b43c238cdf6932dceb699238d`). Its MIT `LICENSE` has sha256 `4c40a1ef62450b857c3b2aaf294936304cd552d965fbcd9d32d4c5bcf4ba4454`.
- Why r170: it is the last release with a single-file, import-free ES module build. r171+ (up to 0.187.0) split it into `three.core.js` + `three.module.js` and dropped the `.min` builds.
- The files live in `src/llm_island/viz/vendor/`: the `.js`, `three.LICENSE` and `VENDOR.txt` (name, version, tarball URL, both sha256s). The build checks the sha256 every time.
- No other third-party JS. Orbit and follow camera controls are written by hand (three's `OrbitControls` imports from `'three'`, so it cannot be inlined as is).
- The page loads three by putting its source in `<script type="text/plain" id="three-src">` and doing `import(URL.createObjectURL(new Blob([src], {type: "text/javascript"})))`. This was verified headless under `file://`.
- The page carries a CSP `<meta>`: `default-src 'none'; script-src 'sha256-<b64 of the app script>' blob:; style-src 'unsafe-inline'; img-src data: blob:`. Inline event handlers are therefore blocked. A blocked handler logs a console error, which the browser tests fail on.

**Determinism**
- The same run directory always gives a byte-identical HTML, wherever the directory sits on disk.
- The HTML holds no timestamps and no absolute paths. Files and records are read in sorted order. JSON is written with `sort_keys=True`. Scenery randomness uses `random.Random(zlib.crc32(...))`, never `hash()`.

**Dependencies**
- The Python side uses the stdlib and existing dependencies only. `pyproject.toml` `dependencies` and the extras are unchanged.
- The viewer files ship as package data: extend `[tool.hatch.build.targets.wheel] include` with `src/llm_island/**/*.js`, `*.css`, `*.html`, `src/llm_island/viz/vendor/*`.
- Playwright is test-only and never a Python dependency. Browser tests skip with a reason when `node` or `require('playwright')` is unavailable.

**Size and large runs**
- The reference run is 12 agents × 4 days × 8 ticks (mock, `tests/fixtures/viz_town.yaml`). It must build at detail `"full"` into an HTML of ≤ **1 200 000 bytes**.
- Any run: the digest JSON targets ≤ **2 500 000 bytes**, through the ladder `DETAIL_LEVELS = ("full", "short_text", "no_thoughts", "no_text")`. The first level that fits is used. The HTML target is ≤ **3 500 000 bytes**.
- Over budget at `no_text`, the file is still written, with a `warning:` line on stderr giving the size.
- The ladder never drops agents, ticks, positions, conversation participants and tone, shocks, rules, votes, resources, mood or the graph. Only free text is reduced.
- The page shows a visible notice whenever `detail != "full"`.

**Hostile text**
- Log text reaches the DOM only through `textContent`, non-URL `setAttribute`, or canvas `fillText`.
- The tokens `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, `eval(` and `new Function` must not appear anywhere in `viz/app/*.js` (static test).
- The digest is embedded in `<script type="application/json" id="viz-digest">` as JSON with `ensure_ascii=True`, `allow_nan=False`, and `<`, `>`, `&` written as `<`, `>`, `&`.
- Elements that show log text get the CSS class `logtext` (`unicode-bidi: isolate; overflow-wrap: anywhere; white-space: pre-wrap`).
- The `<title>` is `html.escape`d.

**Partial runs**
- Everything except `events.jsonl` is optional: `structure.json`, `personas.json`, `assignment.json`, `config.resolved.yaml`, `tone.jsonl`, `resources.jsonl`, `measures.jsonl`, `graph/`.
- A truncated or undecodable line is skipped and counted.
- A run that ended in `budget_exhausted` or `error`, or that has no `run_end` or no ticks, still builds. Its header shows the end reason (or "no run_end logged").

**Browser tests**
- Headless Chromium, viewport 1280×800, `deviceScaleFactor: 2`, the page opened via `file://`.
- Every request whose URL is not `file:`, `blob:` or `data:` is aborted and counted. The count must be 0.
- Fail on any console message of type `error`, any `pageerror` and any `dialog`. Warnings are allowed: SwiftShader logs "GPU stall due to ReadPixels".
- Screenshots go to `$VIZ_EVIDENCE_DIR` (default: the test's `tmp_path`) for PR evidence.

**Process**
- Each task is one small stacked PR. `pytest -q` passes at the end of every task.

## Review Focus

1. **A run that errored before its first tick** (persona generation failed: `events.jsonl` holds only `run_start` and `run_end` with `reason: "error"`, and there is no `structure.json`). The page loads and shows the error text. The controls are disabled and there are no console errors. Test: Task 6, `test_zero_tick_run_page`.
2. **Scrubbing backwards after playing.** Going back to tick 0 shows exactly the fresh-load tick-0 state: the same positions, and no bubbles, banners, marks or floaters left over from later ticks. Test: Task 7, `test_scrub_back_clears_transients`.
3. **Hostile text that is not markup.** An RTL override (`U+202E`) in a name or utterance must not flip the surrounding UI text. A 3000-character unbroken utterance (`HOSTILE_TEXT[7]`) wraps inside a bubble no wider than 320 CSS px. Tests: Task 7, `test_long_and_bidi_text_contained`; Task 8, `test_panel_hostile_name_isolated`.
4. **No WebGL** (old GPU, locked-down browser). The page shows a readable `#fatal` message naming WebGL instead of a blank canvas, and throws no uncaught exception. Test: Task 5, `test_no_webgl_fallback`.
5. **Many agents at one place** (a 40-member group meeting). Each agent gets a distinct slot at least 1.0 unit from every other, so none is hidden and each can be clicked. Test: Task 6, `test_slots_distinct_for_crowds`.

---

## File map

| File | Responsibility |
|---|---|
| `src/llm_island/viz/__init__.py` | Re-exports `build_html`, `write_html` |
| `src/llm_island/viz/digest.py` | Tolerant reading of a run directory (`RunFiles`), and `build_digest` |
| `src/llm_island/viz/layout.py` | `build_layout`: deterministic island geometry and resource anchors |
| `src/llm_island/viz/build.py` | Vendored-three check, size ladder, safe embedding, template fill, `write_html` |
| `src/llm_island/viz/template.html` | Page shell with `{{TITLE}} {{CSP}} {{CSS}} {{DIGEST}} {{THREE}} {{APP}}` |
| `src/llm_island/viz/app/viz.css` | Styles (including `.logtext`) |
| `src/llm_island/viz/app/util.js` | `VIZ` namespace, DOM helper `el()`, time lookups |
| `src/llm_island/viz/app/scene.js` | Island, buildings, trees, water, paths, sky, orbit camera |
| `src/llm_island/viz/app/agents.js` | Sprites, slots, walking, mood tint |
| `src/llm_island/viz/app/social.js` | Bubbles, tone arcs, shock banner and marks, piles and floaters, rule signs and votes |
| `src/llm_island/viz/app/panel.js` | Agent panel, mood sparkline, follow camera, relationship overlay |
| `src/llm_island/viz/app/main.js` | Boot, playback controller, `window.vizTest` |
| `src/llm_island/viz/vendor/…` | `three.module.min.js`, `three.LICENSE`, `VENDOR.txt` |
| `src/llm_island/cli.py` | The `viz` command |
| `src/llm_island/sim/logging.py` | Delete a stale `viz.html` on rerun |
| `tests/fixtures/viz_town.yaml`, `tests/fixtures/viz_hostile.yaml` | Mock runs for the tests |
| `tests/conftest.py` | Session fixtures `viz_town_run`, `viz_hostile_run` |
| `tests/viz_support.py`, `tests/viz_drive.js` | Browser driver (Node) and its pytest wrapper |
| `tests/test_viz_digest.py`, `test_viz_layout.py`, `test_viz_build.py`, `test_viz_browser.py` | Tests |

## Log facts the plan relies on (verified on `configs/smoke_mock.yaml` and a 12×4×8 mock run)

- `events.jsonl` `type`s and the fields used:
  - `run_start`: `experiment, condition, seed, factor_values`.
  - `tick`: `tick, day, time` ("Day 1, 07:00"), `locations` {agent→location_id}.
  - `decision`: `agent_id, tick, day, intent{kind,text,destination,target,resource,amount,rule_id,vote,cap,secret}, trace`.
    - `trace` always has `intent`.
    - ESA adds `appraisal{emotion,valence,arousal,text}` (may be `null`), `self_perception`, `situation_perception`.
    - Rational adds `assessment`, `options`.
  - `action`: `agent_id, tick, location_id, kind, intent, ok, reason` (+ `resource, amount, secret, rule_id`).
  - `narration`: not used.
  - `conversation`: `id, tick, day, location_id, participant_ids, ended_by, utterances[{speaker_id,text,turn}]`.
  - `shock`: `shock_type, tick, day, targets, controls, details{…free-form…}`.
  - `rule`: `event` (proposed|adopted|rejected), `tick, location_id, rule_id, resource, max_take_per_agent_per_day, proposer_id, status, votes{agent:bool}`.
  - `reflection`: `agent_id, day, tick, text`.
  - `parse_failure`: `purpose, tick, day, …`.
  - `run_end`: `reason` (completed|budget_exhausted|error), `ticks_completed`, optional `error`.
- `ledger` and `state` records live in **`resources.jsonl`**, not `events.jsonl`:
  - `ledger`: `tick, day, agent_id, op` (take|contribute), `resource, amount, secret, forced`.
  - `state`: written at each day's last tick; `resource, quantity, capacity, regen_per_day, cap, scope, scope_id`.
- `tone.jsonl`: `conversation_id, turn, speaker_id, listeners, label` (warm|supportive|neutral|dismissive|hostile = `sim.tone.LABELS`), `valence` (int).
- `measures.jsonl`: `type: "measure"` records with `instrument`, `agent_id`, `tick` and `scores`. `esm_affect` scores are the nine emotions on a 1–7 scale. There are also `type: "attitude"` records.
- `graph/day_DD.json`: `{nodes: [...], edges: [{source,target,affinity∈[-1,1],trust∈[0,1],familiarity,last_tick}]}`.
- `structure.json`:
  - `households[{id,member_ids,home_id}]`
  - `workplaces[{id,name,member_ids,leader_id,location_id,workdays}]`
  - `groups[{id,name,kind,member_ids,leader_id,venue_id,meeting_days,meeting_tick,norms}]`
- `personas.json`: `[{id,name,age,occupation,worldview,reaction_style,traits,formative_memories,extra}]`.
- `assignment.json`: `{agent: {model, logic, slice}}`.
- `metrics/summary.json` exists only after `analyze`. The viewer does not read it, nor `llm_calls*.jsonl`.

---

### Task 1: Digest — run timeline

**Files:**
- Create: `src/llm_island/viz/__init__.py` (empty for now), `src/llm_island/viz/digest.py`, `tests/fixtures/viz_town.yaml`
- Modify: `tests/conftest.py`
- Test: `tests/test_viz_digest.py`

**Interfaces:**
- Produces, in `viz/digest.py`:
  - `DIGEST_VERSION = 1`
  - `DETAIL_LEVELS = ("full", "short_text", "no_thoughts", "no_text")`
  - `MAX_TEXT = {"full": 400, "short_text": 120, "no_thoughts": 120, "no_text": 0}`
  - `class NotARunError(ValueError)`
  - `@dataclass class RunFiles`:
    - `run_dir: Path`
    - `events, tone, resources, measures: list[dict]`
    - `structure: dict | None`, `personas: list[dict]`, `assignment: dict`, `config: dict | None`
    - `graphs: dict[int, dict]` (day → snapshot)
    - `missing: list[str]` (sorted names of absent optional files)
    - `skipped_lines: int`
  - `read_jsonl_tolerant(path: Path) -> tuple[list[dict], int]`: (records, skipped lines). Blank lines are ignored; undecodable lines and non-dict values are skipped.
  - `load_run(run_dir: Path) -> RunFiles`: raises `NotARunError` without `events.jsonl`.
  - `clip(text: object, limit: int) -> str`: `None` → `""`; non-str → `str()`; longer than `limit` → first `limit` code points + `"…"`; `limit == 0` → `""`.
  - `build_digest(run: RunFiles, detail: str = "full") -> dict`. This task fills the keys `v, meta, agents, households, ticks, conversations, shocks`.
- Digest schema, part 1. An agent index (`a`) is a position in `agents`, which is sorted by id.

| Key | Shape |
|---|---|
| `v` | `1` |
| `meta` | `{experiment, condition, seed, factor_values, end: {reason, ticks_completed, error} \| None, n_ticks, detail, missing, skipped_lines, parse_failures}` |
| `agents` | `[{id, name, age, occupation, worldview, reaction_style, household: int (index into households, -1 if none), workplace: str\|None, groups: [str], model: str\|None, logic: str\|None}]` |
| `households` | `[{id, home}]`, in `structure.json` order; the index is the colour index |
| `ticks` | `[{t, day, time, hour: float, loc: [location_id or None per agent]}]`, one per logged `tick` event in tick order; `hour` is parsed from `time` ("Day 2, 13:00" → 13.0) |
| `conversations` | `[{id, t, loc, p: [a], ended_by, u: [{s: a, text, tone: label\|None, val: int\|None}]}]` |
| `shocks` | `[{t, day, type, targets: [a], controls: [a], about: [a], details}]`. `about` is `analysis.load.shock_cohort(event)` mapped to indices. `details` keeps the logged dict with every string `clip`ped |

- Agents are the sorted union of `personas.json` ids and every `tick.locations` key. `name` is the persona name, else the id.
- Unknown agent ids inside events (not in that union) are dropped from index lists, never invented.
- Unknown event types are ignored.
- Consumes: `analysis.load.shock_cohort`, `sim.tone.LABELS`.

- [ ] **Step 1: Add the fixture and failing tests**

`tests/fixtures/viz_town.yaml` is the reference town:
- `name: viz_town`, `seeds: [1]`, `days: 4`, `population.size: 12`, mix 50/50 `minimal`/`esa` on `backend: mock`
- `households: {size_range: [1, 4]}`
- workplaces `Harbour` (size 5) and `Clinic` (size 4)
- groups `Garden Club` (club, 6, park, days [1,3], tick 3) and `Neighbourhood Assoc` (civic, 5, community_centre, days [2], tick 6)
- resources `food` (town, 100, regen 10, capacity 150) and `club_fund` (group g00, 50)
- shocks: `resource_scarcity` day 2 tick 0 (food → 30); `exclusion` day 3 tick 2 (a00 from group g00); `rumour` day 3 tick 4 (targets a01, a02; claim "a03 took the food", about a03)
- measurement `swls: daily, esm_affect: twice_daily, cohesion: daily`

This config was run during planning: 32 ticks, 89 conversations, 3 shocks, about 2 s.

`tests/conftest.py` gains a session fixture `viz_town_run(tmp_path_factory) -> Path`, which runs that config through `run_single` and returns the run directory.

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
def test_shock_about_is_cohort(viz_town_run):       # exclusion.about == [index of "a00"]; rumour.about == [index of "a03"]
def test_partial_files_tolerated(viz_town_run, tmp_path):
    # copy run; delete structure.json, personas.json, assignment.json, config.resolved.yaml, measures.jsonl,
    # resources.jsonl, tone.jsonl, graph/; append '{"type": "tick", "tick": 9' (no newline) to events.jsonl
    # → builds; meta.skipped_lines == 1; meta.missing == sorted list of the 8 names; agents come from tick keys; names == ids
def test_error_before_first_tick(tmp_path):         # events.jsonl = run_start + run_end{reason:"error", error:"RuntimeError: x"}
    # → ticks == [], agents == [], meta.end.error == "RuntimeError: x", meta.n_ticks == 0
def test_budget_exhausted_run(tmp_path, smoke_dict):  # smoke config + budget.max_llm_calls: 60 → meta.end.reason == "budget_exhausted"; n_ticks == logged ticks
def test_not_a_run(tmp_path):                       # load_run(empty dir) raises NotARunError
def test_clip():                                    # clip("abcdef", 3) == "abc…"; clip("abc", 3) == "abc"; clip(None, 5) == ""; clip("x", 0) == ""
```

- [ ] **Step 2: Run** `pytest tests/test_viz_digest.py -q`. Expected: ImportError (no `llm_island.viz`).
- [ ] **Step 3: Implement** `viz/digest.py` as specified. Read `config.resolved.yaml` with `yaml.safe_load`. Read the graph files with `sorted(Path.glob("day_*.json"))`; the day number is parsed from the name.
- [ ] **Step 4: Run** `pytest tests/test_viz_digest.py -q`, then `pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit**: `git add src/llm_island/viz tests/test_viz_digest.py tests/fixtures/viz_town.yaml tests/conftest.py && git commit -m "Add viz run digest: timeline, conversations, shocks"`

---

### Task 2: Digest — inner state, economy, detail levels

**Files:**
- Modify: `src/llm_island/viz/digest.py`
- Test: `tests/test_viz_digest.py`

**Interfaces:**
- Consumes Task 1: `RunFiles`, `build_digest`, `clip`, `MAX_TEXT`. Also `analysis.load.NEGATIVE_AFFECT`, `POSITIVE_AFFECT`.
- Produces these new digest keys:

| Key | Shape |
|---|---|
| `decisions` | `[{t, a, kind, text, dest, target: a\|None, ok: bool\|None, reason: str\|None, thought: {emotion?, valence?, self?, situation?, assessment?}}]`. `ok`/`reason` come from the `action` event with the same agent and tick, else `None`. `thought` holds only the keys present in `trace` (`appraisal.emotion`/`.valence`, `self_perception`, `situation_perception`, `assessment`) |
| `reflections` | `[{t, a, text}]` |
| `mood` | `[[t, a, m]]`. `m = round((mean(POSITIVE_AFFECT scores) − mean(NEGATIVE_AFFECT scores)) / 6, 3)` ∈ [-1, 1], from `esm_affect` measure records whose two means both have ≥ 1 non-null score |
| `graph` | `[{day, from_t, edges: [[i, j, round(affinity*100), round(trust*100), familiarity]]}]`. `from_t` is the largest logged tick of that `day`; a snapshot for a day with no logged ticks is dropped |
| `resources` | `[{name, scope, scope_id, initial: float\|None, states: [[t, quantity, capacity, cap]], ledger: [[t, a, op, amount, secret]]}]`, sorted by name. `initial` comes from `config.resolved.yaml` `resources[].quantity`, else `None` |
| `rules` | `[{t, event, loc, id, resource, cap, proposer: a\|None, votes: [[a, bool]]}]` |
| `votes` | `[{t, a, rule, yes, loc}]`, from `action` events with `kind == "vote"` and `ok` true |

- Detail levels apply to free text (utterance `text`, decision `text`, `thought` strings, reflection `text`, shock `details` strings). Each is `clip(text, MAX_TEXT[detail])`.
  - `no_thoughts` and `no_text` also drop `thought` (`{}`) and `reflections` (`[]`).
  - `no_text` leaves texts `""`.
- Non-finite floats anywhere in the digest become `None`.

- [ ] **Step 1: Write the failing tests**

```python
def test_decisions_and_outcomes(viz_town_run):     # len == decision events (384); every ok/reason equals the matching action event
def test_esa_thought_fields(viz_town_run):         # an esa agent's decision has thought keys ⊆ {emotion, valence, self, situation}; a minimal agent's thought == {}
def test_mood_from_esm_affect_only(viz_town_run):  # mood ticks ⊆ ticks of esm_affect records; first mood tick == 3; all -1 <= m <= 1
def test_graph_visible_only_after_day_end(viz_town_run):
    d = build_digest(load_run(viz_town_run))
    assert [g["day"] for g in d["graph"]] == [1, 2, 3, 4]
    assert [g["from_t"] for g in d["graph"]] == [7, 15, 23, 31]
def test_resources_from_logs(viz_town_run):
    food = next(r for r in build_digest(load_run(viz_town_run))["resources"] if r["name"] == "food")
    assert food["initial"] == 100 and [s[0] for s in food["states"]] == [7, 15, 23, 31]
    assert food["states"][0][1] == 95.0       # value logged in the planning run; recompute if the mock changes
def test_rules_and_votes(viz_town_run):            # rules count == rule events; every vote ⇔ an ok vote action
def test_no_config_means_no_initial(viz_town_run, tmp_path):  # delete config.resolved.yaml → every initial is None
def test_detail_levels_shrink(viz_town_run):
    run = load_run(viz_town_run)
    sizes = [len(json.dumps(build_digest(run, lvl))) for lvl in DETAIL_LEVELS]
    assert sizes == sorted(sizes, reverse=True) and sizes[0] > sizes[-1]
    d = build_digest(run, "no_text")
    assert all(u["text"] == "" for c in d["conversations"] for u in c["u"]) and d["reflections"] == []
    assert len(d["conversations"]) == len(build_digest(run)["conversations"])   # structure kept
def test_nan_becomes_none(tmp_path):               # a measures line with "happiness": NaN (json.loads accepts it) → no NaN in json.dumps(digest, allow_nan=False)
```

- [ ] **Step 2: Run** `pytest tests/test_viz_digest.py -q`. Expected: the new tests fail with KeyError.
- [ ] **Step 3: Implement** the new sections in `build_digest`.
- [ ] **Step 4: Run** `pytest tests/test_viz_digest.py -q && pytest -q`. Expected: pass.
- [ ] **Step 5: Commit**: `git commit -am "Digest: decisions, mood, graph, resources, rules, detail levels"`

---

### Task 3: Deterministic island layout

**Files:**
- Create: `src/llm_island/viz/layout.py`
- Modify: `src/llm_island/viz/digest.py` (adds `digest["layout"]`)
- Test: `tests/test_viz_layout.py`

**Interfaces:**
- Consumes: `world.map.default_island_map()`, and `structure.json` as a dict.
- Produces `build_layout(structure: dict | None, resources: list[dict], extra_location_ids: Iterable[str]) -> dict`. Here `resources` is digest `resources`, and `extra_location_ids` is every location id seen in the digest. The result:

```
{"square": {"x": 0, "z": 0, "size": 8},
 "radius": int,                       # island radius; water beyond
 "locations": {id: {"name", "kind", "x", "z", "angle", "w", "d", "door": [x, z]}},
 "paths": [[x1, z1, x2, z2]],         # square edge → each door, sorted
 "trees": [[x, z]],                   # sorted
 "anchors": {resource_name: location_id}}
```

- Rules:
  - The town map is `default_island_map()`, plus `home_<hid>` (kind `home`, name `Home <hid>`) per household, plus each workplace's `location_id` (kind `workplace`, the workplace's `name`).
  - Inner ring: every non-home location sorted by `(KIND_ORDER.index(kind), id)`, with `KIND_ORDER = ("civic", "commercial", "workplace", "group_venue")`, at equal angles from 0°. Its radius is `max(16, ceil(n_inner * 10 / (2π)))`.
  - Home ring: homes in household-id order, radius `max(30, inner_r + 12, ceil(n_homes * 7 / (2π)))`. A household's members stand clustered at its door (the JS slots do this).
  - Island radius is the home ring + 10.
  - `extra_location_ids` not in the map go to the home ring after the homes, as kind `home`, named by their id.
  - Footprints `(w, d)`: home (4, 4), workplace (7, 5), civic (6, 6), commercial (5, 5), group_venue (6, 6). Each building faces the square; `door` is the footprint edge midpoint nearest the origin.
  - Trees: `random.Random(zlib.crc32(json.dumps(structure, sort_keys=True).encode()))`, target `3 × n_locations` trees, at most `50 ×` that many attempts. A tree must be inside `radius - 3`, outside the square, ≥ 4 from any building centre's footprint box, and ≥ 2 from any path. Coordinates are rounded to int.
  - Anchors: `town` → `market` if present else `town_square`; `household` → that home; `workplace` → its `location_id`; `group` → its `venue_id`; anything unresolvable → `town_square`.
  - Every number is an int, or a float rounded to 2 decimals.

- [ ] **Step 1: Write the failing tests**

```python
def test_deterministic_and_order_independent(viz_town_run):  # same input twice → equal; structure with shuffled dict key order → equal json.dumps(sort_keys=True)
def test_every_logged_location_placed(viz_town_run):          # every loc in digest ticks/conversations/rules is a key of layout["locations"]
def test_rings(viz_town_run):                                 # every home's distance from 0 > every non-home's distance; homes' angles increase with household id
def test_no_overlaps_many_households():                       # synthetic structure with 60 households, 6 workplaces → no two footprint boxes intersect
def test_trees_clear_of_buildings_and_paths(viz_town_run)
def test_anchors(viz_town_run):                               # food → "market"; club_fund → venue of g00 ("park")
def test_no_structure(tmp_path):                              # build_layout(None, [], ["town_square"]) → the 7 default locations, no homes
def test_digest_has_layout(viz_town_run)                      # build_digest(...)["layout"]["anchors"]["food"] == "market"
```

- [ ] **Step 2: Run** `pytest tests/test_viz_layout.py -q`. Expected: ImportError.
- [ ] **Step 3: Implement** `build_layout` and call it at the end of `build_digest`.
- [ ] **Step 4: Run** `pytest tests/test_viz_layout.py tests/test_viz_digest.py -q && pytest -q`. Expected: pass.
- [ ] **Step 5: Commit**: `git add src/llm_island/viz tests/test_viz_layout.py && git commit -m "Add deterministic voxel island layout"`

---

### Task 4: HTML builder, vendored three.js, `viz` command

**Files:**
- Create:
  - `src/llm_island/viz/build.py`, `src/llm_island/viz/template.html`
  - `src/llm_island/viz/app/viz.css`, `src/llm_island/viz/app/util.js`, `src/llm_island/viz/app/main.js`
  - `src/llm_island/viz/vendor/three.module.min.js`, `three.LICENSE`, `VENDOR.txt`
  - `tests/fixtures/viz_hostile.yaml`
- Modify:
  - `src/llm_island/viz/__init__.py`, `src/llm_island/cli.py`, `src/llm_island/sim/logging.py`
  - `pyproject.toml` (the `include` list only), `README.md` (CLI table, Outputs table, a "Viewer" paragraph), `tests/conftest.py`
- Test: `tests/test_viz_build.py`

**Interfaces:**
- Consumes Tasks 1–3: `load_run`, `build_digest`, `DETAIL_LEVELS`, `NotARunError`.
- Produces, in `viz/build.py`:
  - `THREE_VERSION = "0.170.0"`
  - `THREE_SHA256 = "08fd7545d13d2c7fb65ab691530a802dafefd638596501854f267d0fb13c39e7"`
  - `APP_FILES: tuple[str, ...] = ("util.js", "main.js")`. Later tasks insert `scene.js`, `agents.js`, `social.js` and `panel.js` before `main.js`. `main.js` is always last.
  - `DIGEST_BUDGET_BYTES = 2_500_000`, `HTML_BUDGET_BYTES = 3_500_000`, `REFERENCE_HTML_BYTES = 1_200_000`
  - `read_three() -> str`: raises `RuntimeError("vendored three.js sha256 mismatch …")`.
  - `embed_json(obj) -> str`: `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`, then replace `<` with `\u003c`, `>` with `\u003e` and `&` with `\u0026` (the literal six-character JSON escapes, so `</script>` can never appear in the digest).
  - `fit_digest(run: RunFiles) -> tuple[dict, str]`: the first level in `DETAIL_LEVELS` whose `embed_json` is ≤ `DIGEST_BUDGET_BYTES`, else `no_text`.
  - `build_html(run_dir: Path) -> str`
  - `write_html(run_dir: Path, out: Path | None = None) -> Path`: writes UTF-8 and returns the path. It emits `warning: viz.html is N bytes (budget HTML_BUDGET_BYTES)` on stderr via `click.echo(err=True)` when over budget.
- Template fill:
  - Single pass with `re.sub(r"\{\{(TITLE|CSP|CSS|DIGEST|THREE|APP)\}\}", …)`, so log text that contains `{{APP}}` is never expanded.
  - `TITLE = html.escape(f"LLM Island — {experiment}/{condition}/seed {seed}")`.
  - `CSP` uses `base64(sha256(APP))`.
  - `build_html` raises `RuntimeError` if `THREE` or `APP` contains `</script` or `<!--` (case-insensitive).
- Page DOM ids, which later tasks fill: `#run-title`, `#run-end`, `#detail-note`, `#stage` (canvas container), `#fatal`, `#controls` (`#play`, `#speed`, `#scrub`, `#tick-label`), `#banner`, `#panel`, `#overlay-toggle`, `#bubbles` (overlay layer).
- JS namespace:
  - `util.js` starts `const VIZ = (window.VIZ = window.VIZ || {});`.
  - It provides `VIZ.el(tag, {cls, attrs}, text) -> Element`, which sets text only via `textContent`.
  - It provides `VIZ.latestAt(rows, t, key = r => r.t) -> row | undefined`: the last row with key ≤ t, with rows sorted.
- `main.js` boots:
  - It parses `#viz-digest` and fills the header (`#run-title`; `#run-end` = `reason` plus `error`, or "no run_end logged"; `#detail-note` when `detail != "full"`).
  - It imports three via the blob URL, then calls `VIZ.start(THREE, digest)`. Later tasks register their init functions in `VIZ.modules`.
  - On any failure it calls `VIZ.fatal(message)`, which shows `#fatal` via `textContent`.
  - It sets `window.vizTest = {ready: false, revision: null, …}`. `ready` becomes true after the first rendered frame, or after the header is filled when there is no WebGL work, and also after `VIZ.fatal` (so tests never hang on a broken page).
- CLI: `@main.command() viz(run_dir, out)`. `NotARunError` → `_fail(str(e))`. On success it echoes the path.
- `RunLogger.__init__` also does `(self.run_dir / "viz.html").unlink(missing_ok=True)`.

- [ ] **Step 1: Vendor three.js.** Fetch it in a scratch directory outside the repo: `npm pack three@0.170.0 && tar xzf three-0.170.0.tgz`. Copy `package/build/three.module.min.js` → `vendor/three.module.min.js` and `package/LICENSE` → `vendor/three.LICENSE`. Write `VENDOR.txt` with name, version, `https://registry.npmjs.org/three/-/three-0.170.0.tgz`, the tarball sha256 and the file sha256. Check with `sha256sum` against the Global Constraints values.

- [ ] **Step 2: Add the hostile fixture and failing tests**

`tests/fixtures/viz_hostile.yaml` (mock backend, 4 agents, 1 day):
- planted personas named:
  - `"<img src=x onerror=alert(1)>"`
  - `"Zoe ‮evil‬ é 🧑‍💻"`
  - `"</script><script>alert(2)</script>"`
  - `"{{APP}}"`
- workplace `"<b>Shop</b>"`
- a `custom` shock day 1 tick 2 with text `"<script>alert(3)</script> the bank failed"`

This was verified to run during planning, with chaos-style names.

The session fixture `viz_hostile_run` runs it, then rewrites `events.jsonl`:
- every utterance `text` and decision `intent.text` is replaced round-robin by `llm_island.chaos.scenario.HOSTILE_TEXT` entries;
- the decision `text` of agent index 0 at tick 0 is set to `"]]></script><!--"`.

The lines are re-dumped with `sort_keys=True`.

```python
def test_vendored_three_pinned():          # sha256(vendor file) == THREE_SHA256; read_three() returns it; "The MIT License" in three.LICENSE; "0.170.0" in VENDOR.txt
def test_tampered_three_rejected(monkeypatch, tmp_path)   # point the vendor path at a modified copy → RuntimeError
def test_deterministic_bytes(viz_town_run, tmp_path):     # build twice → equal; shutil.copytree to another path → equal bytes
def test_reference_size(viz_town_run):
    html = build_html(viz_town_run).encode()
    assert len(html) <= REFERENCE_HTML_BYTES and '"detail":"full"' in html.decode()
def test_large_run_degrades_within_budget(viz_town_run, tmp_path):
    # copy the run; set every utterance, intent and trace text to "x" * 5000 → build_html succeeds;
    # len(html) <= HTML_BUDGET_BYTES; embedded meta.detail != "full"; conversation count unchanged
def test_hostile_text_is_inert_in_html(viz_hostile_run):
    html = build_html(viz_hostile_run)
    digest_part = html.split('id="viz-digest">', 1)[1].split("</script>", 1)[0]
    assert "<" not in digest_part and ">" not in digest_part and "&" not in digest_part
    assert html.count("<script") == 3 and "<img" not in html   # digest, three-src, app; nothing injected
    names = {a["name"] for a in json.loads(digest_part)["agents"]}
    assert "{{APP}}" in names and "<img src=x onerror=alert(1)>" in names   # literal round-trip: no placeholder expansion
def test_title_escaped(viz_hostile_run)            # experiment name with "<x>" (patch run_start) → "&lt;x&gt;" in <title>
def test_no_unsafe_dom_sinks():                    # for every viz/app/*.js: none of innerHTML, outerHTML, insertAdjacentHTML, document.write, "eval(", "new Function"
def test_csp_hash_matches_app(viz_town_run)        # CSP meta sha256 == base64(sha256(app script text))
def test_package_data_patterns():                  # every file under src/llm_island/viz matches a pyproject include glob (PurePath.match)
def test_cli_viz(viz_town_run, tmp_path):          # CliRunner: ["viz", run, "--out", tmp/"v.html"] exit 0, file exists, path echoed; default out == run/"viz.html"
def test_cli_viz_not_a_run(tmp_path):              # exit 2, "error:" in stderr
def test_rerun_deletes_viz(tmp_path, smoke_dict)   # run, write viz.html, rerun same dir → viz.html gone
```

- [ ] **Step 3: Run** `pytest tests/test_viz_build.py -q`. Expected: ImportError / failures.
- [ ] **Step 4: Implement** the builder, template, `util.js`, `main.js` (boot only), `viz.css`, the CLI, the logger change, the `pyproject` include patterns and the README rows.
- [ ] **Step 5: Run** `pytest tests/test_viz_build.py -q && pytest -q`. Expected: pass. Then `llm-island viz <a mock run>` prints the path.
- [ ] **Step 6: Commit**: `git add -A src/llm_island/viz src/llm_island/cli.py src/llm_island/sim/logging.py pyproject.toml README.md tests && git commit -m "Add viz command: self-contained HTML with vendored three.js r170"`

---

### Task 5: Island scene and the browser test harness

**Files:**
- Create: `src/llm_island/viz/app/scene.js`, `tests/viz_support.py`, `tests/viz_drive.js`, `tests/test_viz_browser.py`
- Modify: `src/llm_island/viz/build.py` (`APP_FILES` gains `scene.js`), `src/llm_island/viz/app/main.js`, `viz.css`

**Interfaces:**
- Consumes: `digest.layout` (Task 3), `digest.ticks[t].hour`, `VIZ.modules` / `VIZ.start` (Task 4).
- Produces, in `scene.js`:
  - `VIZ.buildScene(THREE, layout) -> {scene, camera, renderer, root}`. It builds voxel terrain (a disk of radius `layout.radius`), water beyond it, path voxels, trees, the square, and one blocky building per location `kind`. Shapes and palette are the builder's choice; each of the five kinds must look distinct.
  - `VIZ.setSky(hour: number)`: sky colour, sun direction and light intensity as a function of the hour. Night is 21:00–05:00, dawn/dusk blend over one hour. Before any tick it uses hour 12.
  - `VIZ.orbit`, the camera controller: drag to rotate, wheel to zoom (clamped 15–200 units), right-drag to pan. It exposes `target: THREE.Vector3` and `update()`.
  - If `renderer` creation throws or `getContext("webgl2"|"webgl")` returns null, `VIZ.fatal("WebGL is not available in this browser; the replay needs WebGL.")`.
- `window.vizTest` gains `revision` (three's `REVISION`, `"170"`), `triangles()` (`renderer.info.render.triangles` of the last frame) and `skyLuminance()` (relative luminance of the current sky colour).
- `tests/viz_drive.js`: `node tests/viz_drive.js <html_path> <steps.json>` prints one JSON object on stdout:
  - `{results: [...], consoleErrors: [...], pageErrors: [...], dialogs: [...], blockedRequests: [...]}`
  - It applies the launch, route and listener rules from Global Constraints.
  - Steps:
    - `{"do": "wait_ready"}` waits for `vizTest.ready`, with a 20 s timeout
    - `{"do": "eval", "js": "<expression>"}` → result
    - `{"do": "click", "x", "y"}`
    - `{"do": "wait", "ms"}`
    - `{"do": "screenshot", "path"}`
    - `{"do": "init_script", "js"}` runs before page load, and must come first
- `tests/viz_support.py`:
  - `browser_available() -> bool`: `node` on PATH and `node -e "require('playwright')"` exits 0.
  - `needs_browser = pytest.mark.skipif(not browser_available(), reason="node + playwright not available")`.
  - `drive(html: Path, steps: list[dict]) -> dict`: runs the script with a 120 s timeout and asserts exit 0.
  - `evidence_dir(tmp_path) -> Path`: `$VIZ_EVIDENCE_DIR` or `tmp_path`.
  - `assert_clean(out)`: no console errors, page errors, dialogs or blocked requests.

- [ ] **Step 1: Write the failing tests** (all `@needs_browser`; the HTML is built with `write_html(viz_town_run, tmp_path / "town.html")`)

```python
def test_page_loads_clean(viz_town_run, tmp_path):
    out = drive(html, [{"do": "wait_ready"},
                       {"do": "eval", "js": "vizTest.revision"},
                       {"do": "eval", "js": "vizTest.triangles()"},
                       {"do": "eval", "js": "document.getElementById('run-end').textContent"},
                       {"do": "screenshot", "path": str(evidence_dir(tmp_path) / "viz-overview.png")}])
    assert_clean(out)
    assert out["results"][1] == "170" and out["results"][2] > 1000 and "completed" in out["results"][3]
def test_no_webgl_fallback(viz_town_run, tmp_path):   # init_script stubs HTMLCanvasElement.prototype.getContext to return null for webgl/webgl2
    # → #fatal visible and contains "WebGL"; pageErrors == []; dialogs == []
def test_sky_follows_clock(viz_town_run, tmp_path)    # eval "VIZ.setSky(23); vizTest.skyLuminance()" < eval "VIZ.setSky(12); vizTest.skyLuminance()"
```

- [ ] **Step 2: Run** `pytest tests/test_viz_browser.py -q`. Expected: fail (no scene: `triangles()` undefined), or SKIP if no browser. A SKIP means Node or Playwright was not found; this environment has both, so treat a SKIP as a setup failure: stop and report it.
- [ ] **Step 3: Implement** `scene.js`, the driver and the support module. Register `scene` in `VIZ.modules`. Render on `requestAnimationFrame`.
- [ ] **Step 4: Run** `pytest tests/test_viz_browser.py tests/test_viz_build.py -q && pytest -q`. Expected: pass. Check that `test_reference_size` still holds.
- [ ] **Step 5: Commit**: `git add -A src/llm_island/viz tests && git commit -m "Viz: voxel island, sky, orbit camera; headless browser harness"`

---

### Task 6: Agents and playback controls

**Files:**
- Create: `src/llm_island/viz/app/agents.js`
- Modify: `build.py` (`APP_FILES`), `main.js`, `viz.css`
- Test: `tests/test_viz_browser.py`

**Interfaces:**
- Consumes: `digest.agents`, `households`, `ticks`, `mood`, `layout` (`locations[].door`, `paths`), `VIZ.latestAt`, and the scene from Task 5.
- Produces, in `agents.js`:
  - `VIZ.slotOffset(k: int, n: int) -> [dx, dz]`. Position `k` (0-based, `0 <= k < n`) of `n` agents at one place, as an offset from the door in the door's frame: `dz` along the outward normal (from the footprint centre through the door, away from the building), `dx` along the façade (the normal turned 90°); the caller rotates it into world space with the location's `angle` and adds the door. The slots lie on rings `i = 0, 1, 2, ...` around a centre in front of the door. Ring `i` has radius `r_i = 1.2 + 1.1 * i` and holds `m_i = floor(pi / asin(0.55 / r_i))` slots (6, 13, 19, 25, ...); slots are filled in order, ring 0 first. Slot `j` of ring `i` is at angle `a = 2 * pi * j / m_i + (pi / m_i) * (i % 2)` (odd rings are offset by half a slot), so `dx = r_i * cos(a)` and `dz = c(n) + r_i * sin(a)`. The centre distance `c(n) = r_outer(n) + 0.6`, where `r_outer(n)` is the radius of the outermost ring in use for `n` agents (1.2 for `n <= 6`, 4.5 for `n = 40`); this is what `n` is for. Every slot then has `dz >= 0.6`: in front of the façade, so none lies inside the building's own footprint, which is entirely at `dz <= 0`. Any two slots are at least 1.1 apart (the same for every `n`, checked for `n` up to 80), which meets the 1.0 minimum of `test_slots_distinct_for_crowds`. The order is agent index among those present.
  - `VIZ.agentPositionAt(a, t, phase) -> [x, y, z]`.
    - For `phase` ∈ [0, 1] within tick `t`: during `phase < 0.4` the agent walks from its tick `t-1` slot via the square to its tick `t` slot, eased; from 0.4 on it stands at its tick `t` slot.
    - At `t = 0`, or when the location is unchanged, it stands still.
    - An agent with `loc == None` at `t` is hidden.
  - Sprites:
    - one `THREE.Sprite` per agent, a canvas texture with a blocky figure in the household colour (`household == -1` → grey) and the name drawn with `fillText`;
    - mood tint: `latestAt(mood for a, t)`; `m > 0` lerps toward warm yellow and `m < 0` toward blue, by `|m|`; no record → no tint.
- Playback, in `main.js`:
  - `#play` toggles; `#speed` ∈ {0.5, 1, 2, 4, 8} (1× = 3 s per tick); `#scrub` is `<input type=range min=0 max=n_ticks-1>`.
  - `#tick-label` shows `ticks[t].time`.
  - Playing past the last tick pauses there.
  - A scrub sets `t` and `phase = 1`. A paused view is always `phase = 1`.
  - With `n_ticks == 0`, all controls are `disabled` and `#tick-label` reads "no ticks logged".
- `window.vizTest` gains:
  - `tick()`, `nTicks()`, `agentCount()` (sprites created)
  - `agentWorld(a)`, `agentScreen(a)` (CSS px); both `null` while the agent is hidden
  - `setTick(t)` (same code path as the scrubber's `input` event)
  - `play()`, `pause()`, `setSpeed(x)`

- [ ] **Step 1: Write the failing tests**

```python
def test_agent_count(viz_town_run, tmp_path):     # vizTest.agentCount() == 12 == len(digest agents)
def test_play_pause_scrub(viz_town_run, tmp_path):
    t_move = first tick t>0 where some agent's digest loc differs from t-1          # computed in Python from build_digest
    steps = [wait_ready, eval "vizTest.tick()",                                       # 0
             eval "vizTest.setSpeed(8); vizTest.play()", wait 1500, eval "vizTest.tick()",   # advanced (> 0)
             eval "vizTest.pause(); vizTest.tick()", wait 1000, eval "vizTest.tick()",       # equal while paused
             eval "vizTest.setTick(0); JSON.stringify([...Array(12).keys()].map(a=>vizTest.agentWorld(a)))",
             eval f"document.getElementById('scrub').value={t_move}; document.getElementById('scrub').dispatchEvent(new Event('input')); vizTest.tick()",
             eval "JSON.stringify(...positions...)", eval "document.getElementById('tick-label').textContent"]
    # asserts: advanced > 0; paused values equal; scrub tick == t_move; positions differ; label == digest ticks[t_move].time
def test_slots_distinct_for_crowds(viz_town_run, tmp_path):   # Review Focus 5: for n=40, all pairwise distances of VIZ.slotOffset(k,40) >= 1.0; no slot lies inside its building footprint (every VIZ.slotOffset(k,40)[1] >= 0.6, i.e. in front of the façade)
def test_zero_tick_run_page(tmp_path):                         # Review Focus 1: run dir with run_start + run_end{error}; page clean,
    # #run-end contains the error text, #play/#scrub disabled, #tick-label == "no ticks logged", agentCount() == 0
def test_hidden_when_location_missing(viz_town_run, tmp_path): # copy the run; drop "a01" from tick 5's `locations` in events.jsonl
    # → digest ticks[5].loc[1] is None; in the page setTick(5): agentWorld(1) is null; setTick(6): not null
```

- [ ] **Step 2: Run** `pytest tests/test_viz_browser.py -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement** `agents.js` and the playback controller.
- [ ] **Step 4: Run** `pytest tests/test_viz_browser.py tests/test_viz_build.py -q && pytest -q`. Expected: pass.
- [ ] **Step 5: Commit**: `git commit -am "Viz: agent sprites, walking, mood tint, play/pause/speed/scrub"` (add `agents.js` first)

---

### Task 7: Social replay — bubbles, tone arcs, shocks, piles, rules

**Files:**
- Create: `src/llm_island/viz/app/social.js`
- Modify: `build.py` (`APP_FILES`), `main.js`, `viz.css`
- Test: `tests/test_viz_browser.py`

**Interfaces:**
- Consumes: digest `conversations`, `shocks`, `resources`, `rules`, `votes`, `layout.anchors`, `meta.detail`; `VIZ.agentPositionAt`, `agentScreen`; `VIZ.el`.
- Produces `VIZ.renderSocial(t, phase)`. It rebuilds all transient state for `(t, phase)` from the digest every call, with no incremental state (this is what keeps scrubbing correct):
  - **Bubbles.** For each conversation at `t`, its utterances are spread evenly over `phase ∈ [0.4, 1]`; the one due is shown, and at `phase = 1` the last one.
    - Each is a `div.bubble.logtext` in `#bubbles`: `max-width: 320px`, text via `textContent`, positioned over the speaker each frame.
    - At `detail == "no_text"` the bubble reads "(text omitted: run too large)".
  - **Arcs.** For the shown utterance, one arc from the speaker to each other participant: a raised quadratic curve.
    - Colour by `tone`: warm, supportive, neutral, dismissive, hostile on a green → grey-blue → red ramp. `None` → grey `#9a9a9a` and dashed.
    - No conversation at `t` → no arcs.
  - **Shocks.** `#banner` shows type, `ticks[t].time` and `details` key: value pairs via `textContent`, only at `t == shock.t`.
    - Target marks (a red voxel ring under each target sprite) show for ticks `shock.t … last tick of shock.day`. The scrubber shows one tick marker per shock (navigation aid).
  - **Piles.** At `layout.anchors[name]`, a voxel stack whose height is `latestAt(states)` quantity (else `initial` at any `t`; else no pile), scaled by `max(capacity, max logged quantity)`.
    - Ledger rows at `t` show floaters `+n` / `−n` (with a lock glyph if `secret`) above the agent.
  - **Rules.** A sign at `loc` from the `proposed` tick to its `adopted`/`rejected` tick inclusive. It shows `id`, `resource ≤ cap` and the logged yes/no counts at ≤ t, and a ✓/✗ voxel over each voter at that vote's tick.
- `window.vizTest` gains:
  - `visibleBubbles() -> int`, `bubbleTexts() -> string[]`
  - `arcCount() -> int`
  - `bannerText() -> string | null`
  - `markedAgents() -> int[]`
  - `pileHeight(name) -> number | null`
  - `signCount() -> int`

- [ ] **Step 1: Write the failing tests** (tick choices are computed in Python from `build_digest(load_run(run))`)

```python
def test_bubbles_match_conversations(viz_town_run, tmp_path):
    # at a tick with k conversations: visibleBubbles() == k, arcCount() == sum(len(c.p)-1);
    # bubbleTexts() == [last utterance text of each, in digest order]; at a tick with none: 0 and 0
def test_shock_banner_and_marks(viz_town_run, tmp_path):
    # setTick(exclusion.t): "exclusion" in bannerText(); sorted(markedAgents()) == exclusion.targets
    # setTick(exclusion.t + 1): bannerText() is None; marks still shown; setTick(first tick of next day): markedAgents() == []
def test_piles_follow_logged_stock(viz_town_run, tmp_path):
    # pileHeight("food") at t=0 (initial 100) > at t=31 (state 1.0); equal at 8 and 14 (no state logged between 7 and 15)
def test_rule_signs(viz_town_run, tmp_path)       # at a proposed tick signCount() >= 1; before the first rule event 0
def test_scrub_back_clears_transients(viz_town_run, tmp_path):   # Review Focus 2
    # setTick(0) → record (bubbles, arcs, banner, marks, positions); play at speed 8 for 2 s; pause; setTick(0) → identical record
def test_hostile_text_inert_in_page(viz_hostile_run, tmp_path):
    # assert_clean(out) (a CSP-blocked handler would show as a console error); 
    # eval "document.querySelectorAll('#bubbles img, #bubbles script, #banner img, #banner script').length" == 0;
    # at the custom shock tick: bannerText() contains "<script>alert(3)</script> the bank failed" verbatim;
    # at a tick whose conversation got HOSTILE_TEXT[0]: that exact string in bubbleTexts()
def test_long_and_bidi_text_contained(viz_hostile_run, tmp_path):   # Review Focus 3
    # at the tick with the "A"*3000 utterance (clipped to 400 + "…"): every .bubble getBoundingClientRect().width <= 320;
    # getComputedStyle(bubble).unicodeBidi == "isolate"; #tick-label text unchanged by the RTL utterance
```

- [ ] **Step 2: Run** `pytest tests/test_viz_browser.py -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement** `social.js`. Call `VIZ.renderSocial(t, phase)` from the frame loop after the agents.
- [ ] **Step 4: Run** `pytest tests/test_viz_browser.py tests/test_viz_build.py -q && pytest -q`. Expected: pass, including `test_reference_size`.
- [ ] **Step 5: Commit**: `git commit -am "Viz: speech bubbles, tone arcs, shock banners, resource piles, rule signs"` (add `social.js` first)

---

### Task 8: Inspection — agent panel, follow camera, relationship overlay

**Files:**
- Create: `src/llm_island/viz/app/panel.js`
- Modify: `build.py` (`APP_FILES`), `main.js`, `viz.css`
- Test: `tests/test_viz_browser.py`

**Interfaces:**
- Consumes: digest `agents`, `decisions`, `reflections`, `mood`, `graph`, `households`, `structure`-derived fields (`workplace`, `groups`); `VIZ.latestAt`, `VIZ.el`, `VIZ.orbit`, and the sprites from Task 6.
- Produces:
  - **Picking.** A click on the canvas raycasts the sprites; a hit opens `#panel` for that agent, and a miss closes it. `VIZ.openPanel(a)` / `VIZ.closePanel()`.
  - **The panel** re-renders on every tick change. All text is `textContent` in `.logtext` elements:
    - `#panel-name` (name, and the id if it differs);
    - persona: age, occupation, worldview, reaction style, household id, workplace, groups, model/logic;
    - **Now**: the latest decision at ≤ t: kind, `text`, destination/target name, and `ok`/`reason` ("failed: target not present");
    - **Thought**: the `thought` fields present, and the latest reflection at ≤ t. If none: "no thought logged". At reduced detail: "omitted (run too large)";
    - **Relationships**, from the snapshot with the largest `from_t ≤ t`: the top 3 and bottom 3 outgoing affinity (name, affinity, trust). If none: "no snapshot until end of day 1";
    - **Mood trend**: an SVG sparkline (`createElementNS` + `setAttribute` only) of `mood` points for this agent at ≤ t. If none: "no affect measure yet".
  - `#follow` button: while on, `VIZ.orbit.target` lerps to the agent each frame. Orbit input or closing the panel ends the follow.
  - `#overlay-toggle`: when on, a line between `i` and `j` for each unordered pair in the visible snapshot with `max(|aff_ij|, |aff_ji|) ≥ 20` (affinity ×100), coloured by the mean affinity (red < 0 < green), opacity `∝ |mean|`, between current sprite positions. Before any visible snapshot, nothing is drawn.
- `window.vizTest` gains `panelAgent() -> int | null`, `overlayLines() -> int`, `cameraTarget() -> [x, y, z]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_click_agent_shows_details(viz_town_run, tmp_path):
    # setTick(10); [x, y] = vizTest.agentScreen(3); click(x, y) → panelAgent() == 3;
    # #panel-name text startswith digest agents[3].name; panel text contains agents[3].occupation and the latest decision's kind at t<=10;
    # screenshot evidence "viz-panel.png"; assert_clean
def test_panel_is_time_faithful(viz_town_run, tmp_path):
    # openPanel(a); setTick(0): text contains "no affect measure yet" and "no snapshot until end of day 1";
    # setTick(7): sparkline has 1+ points; relationships listed
def test_follow_moves_camera(viz_town_run, tmp_path)    # openPanel(a), click #follow, setTick(t_move for a), wait 1500 → cameraTarget() within 2 units of agentWorld(a)
def test_overlay_toggle(viz_town_run, tmp_path)         # setTick(0): overlayLines()==0 after toggle on; setTick(31): == count computed in Python from digest graph day 4; toggle off → 0
def test_panel_hostile_name_isolated(viz_hostile_run, tmp_path):   # Review Focus 3
    # open the panel for the agent named "<img src=x onerror=alert(1)>": #panel-name textContent startswith that exact string;
    # querySelectorAll('#panel img').length == 0; unicodeBidi of #panel-name == "isolate"; assert_clean
```

- [ ] **Step 2: Run** `pytest tests/test_viz_browser.py -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement** `panel.js`, picking, follow and the overlay.
- [ ] **Step 4: Run** `pytest tests/test_viz_browser.py tests/test_viz_build.py -q && pytest -q`. Expected: pass, including `test_reference_size`. Then `VIZ_EVIDENCE_DIR=<dir> pytest tests/test_viz_browser.py -q` leaves `viz-overview.png` and `viz-panel.png` for the PR.
- [ ] **Step 5: Commit**: `git commit -am "Viz: agent panel, follow camera, relationship overlay"` (add `panel.js` first)

---

## Self-review notes

- **Spec coverage:**
  - Command and one HTML → T4. Voxel island, five building kinds, trees, water, paths, day/night sky → T5.
  - Billboard sprites with household colour and mood tint → T6. Walking → T6.
  - Bubbles, tone arcs, shock banner and marks, piles, rule proposals and votes → T7.
  - Play/pause/speed/scrubber → T6. Agent panel, overlay, orbit, follow → T5 and T8.
  - Determinism → T3 and T4. Non-goals (live streaming, editing, photoreal) → nothing built.
  - Anti-goals: never invent → T1, T2 and T7 count tests plus the time-faithful tests; offline → T4 vendoring plus the T5 blocked-request check; partial runs → T1, T6.
  - Constraints: stdlib only → T4 package-data test; vendored with licence → T4; layout from `structure.json` and the map → T3; digest inputs → T1 and T2; Python unit tests for digest and layout → T1–T3; Playwright smoke with screenshots → T5–T8.
- **Interfaces used across tasks:**
  - Digest keys from T1/T2 (`t`, `a`, `loc`, `u`, `from_t`, `anchors`).
  - `VIZ.latestAt` and `VIZ.el` (T4).
  - `VIZ.agentPositionAt` and `agentScreen` (T6), used by T7 and T8.
  - `vizTest.setTick` (T6), used by T7 and T8.
  - `APP_FILES` order: `util, scene, agents, social, panel, main`.
