# LLM Island — 3D Voxel Replay Visualizer (design)

Status: approved by the user (2026-12-12).

## Intent
Give researchers a way to see a run, not just read its logs. Agents should be visible as they move, talk, bond, fall out and react to shocks on a voxel island. The visualizer is for inspecting and presenting group dynamics (cohesion, exclusion, blame, scarcity) in ways charts can't show.

## Goals
- `llm-island viz <run_dir> [--out viz.html]` writes **one self-contained HTML file**. It runs offline in any browser and can be attached to a paper or PR.
- The world is a low-poly voxel island built with three.js:
  - a blocky building for each location kind (home, workplace, civic, commercial, group venue)
  - trees, water and paths
  - a day/night sky that follows the run clock
- Agents are billboard sprites, coloured by household and tinted by mood from their latest affect measure.
- Replay:
  - agents walk between locations on each tick
  - speech bubbles replay utterances
  - arcs between conversation partners are coloured by tone (support → hostile)
  - a shock triggers a banner and marks its targets
  - resource piles grow and shrink with stock
  - rule proposals and votes appear at their location
- Controls:
  - play/pause, speed and a tick scrubber
  - click an agent to see its persona, current intent/thought, relationships and mood trend
  - toggle the relationship-graph overlay
  - camera: orbit plus follow an agent
- Deterministic: the same run directory always produces the same HTML.

## Non-goals
- Live streaming during a run.
- Editing or steering a simulation from the viewer.
- Photoreal graphics.

## Anti-goals
- The viewer must never show what the logs don't contain. No invented events, and no animation that implies interactions that didn't happen.
- No network access at view time: three.js is vendored inline.
- Never break on a partial run (budget-exhausted, errored, or missing optional files).

## Constraints
- Python side: stdlib plus existing dependencies only. The HTML/JS template ships as package data.
- three.js is vendored once, with its licence, under `src/llm_island/viz/vendor/` and inlined at build time.
- The island layout is a deterministic function of `structure.json` and the town map:
  - homes are clustered by household
  - workplaces and civic buildings sit around the square
- The data embedded in the HTML is a compact JSON digest built from `events.jsonl`, `tone.jsonl`, `resources.jsonl`, `measures.jsonl`, `graph/`, `structure.json` and `personas.json`.
- Tests:
  - Python unit tests for the digest and the layout
  - a Playwright headless smoke test on a mock run that checks the canvas renders, has no console errors, and that scrubbing changes agent positions
  - screenshots from that test serve as PR evidence

## Left to the builder
Exact palette, building voxel shapes, animation easing, panel layout and file splitting within `viz/`.
