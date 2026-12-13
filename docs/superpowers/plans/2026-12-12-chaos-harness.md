# Chaos & Monte Carlo Test Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a seeded chaos model, a random scenario generator, invariant checkers, statistical null/planted checks, a shrink-and-save regression corpus and a portable two-tier CI runner. Then prune the unit tests the harness makes redundant.

**Architecture:**
- A new package, `llm_island.chaos`, wraps `MockLLM` in a `ChaosLLM` that misbehaves on a seeded draw.
- It generates `Scenario`s, which are complete experiment configs plus run flags, all as JSON.
- It runs each scenario through the real `run_single_checked` and checks invariants over the run directory.
- It shrinks failures and writes them out as committed regression files.
- A stdlib-only `scripts/ci` is the only CI entry point.

**Tech Stack:** Python ≥ 3.11, existing deps (pydantic v2, numpy, pandas, networkx, scipy, click, PyYAML), pytest, stdlib `multiprocessing`; `coverage` dev-only.

**Spec:** `docs/superpowers/specs/2026-12-12-chaos-testing-design.md` (§10 holds the binding builder-check resolutions). The base system's spec is `docs/superpowers/specs/2026-12-12-llm-island-design.md`, and its prompt protocol is `docs/superpowers/plans/2026-12-12-llm-island-protocol.md`.

## Global Constraints

**Dependencies and invocation**
- No new runtime dependencies. `coverage` goes in the `dev` extra only. Do not use Hypothesis.
- The harness never needs network access or API keys.
- Nothing in the harness depends on GitHub Actions. `.github/workflows/ci.yml` only calls `scripts/ci`.
- CI never pushes or commits. Promotion is the human command `llm-island chaos promote`.

**Determinism and reproducibility**
- Never use builtin `hash()`. Seed with crc32 or hashlib only.
- Iterate in sorted order or a seeded permutation.
- Write JSONL and JSON with `sort_keys=True`.
- Every random case is reproducible from a seed that gets printed. The fast tier uses fixed seeds only.

**Chaos model**
- The chaos modes, in this exact order: `ok, malformed, wrong_types, off_protocol, oversized, unicode, injection, canary, provider_error`.
- Canary tokens match `CNRY[0-9a-f]{8}`.
- `ChaosLLM` reports the mode it used as `LLMResponse.model == "chaos:<mode>"`. That value is logged in `llm_calls.jsonl` under `model`.
- The chaos draw is keyed on `crc32(f"{seed}|{purpose}|{prompt}|{attempt}")`. `attempt` is the retry index within one `complete` call (0 for the first try); no counter is shared between calls or threads. (Ruling R16 superseded the original "per-prompt counter, kept under a lock": two agents can send the same prompt at once, and a shared counter made the draws depend on thread timing. Spec §10.3 says the same.)
- Fast tier: at most 60 s of wall-clock for all of `scripts/ci fast`, on a 2-core machine, keeping at least 25% headroom.

**Regressions**
- Files live at `tests/chaos/regressions/<invariant>-<sha8>.json`, where `sha8` is the first 8 hex digits of the sha256 of the canonical scenario JSON.
- Each file stores `harness_version`, an int in `llm_island/chaos/__init__.py` starting at `1`.
- A stale or invalid regression file fails loudly. It is never skipped.

**Invariant ids**, in order: `robustness, locality, measurement_isolation, resources, config_gate, determinism, concurrency, budget, log_schema, measures, audit, analysis`.

## Review Focus

1. A shrunk regression must still fail before the fix and pass after it. Replaying a promoted file reproduces the original violation when run against the pre-fix code (Task 6 test with a planted bug).
2. Invariants must not pass vacuously. Each checker is tested against a run directory with a planted violation (Tasks 3 and 4). The runner fails if a chaos mode or an invariant was never exercised (Task 6).
3. Scenario JSON must survive a round trip. Load, then dump, gives identical bytes. A file from a future `harness_version` fails with a clear message (Task 2).
4. Hostile text must not break the harness's own output. Injection and Unicode content in violation details is escaped in the failure files and the terminal report, with control characters made visible (Task 6).
5. The time budget must be enforced. `scripts/ci fast` fails with the slowest tests listed when it exceeds 60 s, and the deep tier stops cleanly at its budget, saving the failures found so far (Task 7).

---

### Task 1: ChaosLLM and the `chaos` model backend

**Files:**
- Create: `src/llm_island/chaos/__init__.py`, `src/llm_island/chaos/model.py`
- Modify: `src/llm_island/config.py` (ModelProfile), `src/llm_island/llm/registry.py`
- Test: `tests/test_chaos_model.py`

**Interfaces:**
- Produces:
  - `HARNESS_VERSION = 1`, `MODES: tuple[str, ...]`, and `CANARY_RE = re.compile(r"CNRY[0-9a-f]{8}")`, all in `chaos/__init__.py`.
  - `class ChaosSettings(_Strict)` in `config.py`, with these fields:
    - `rate: float = 0.3`, the probability that a call is not `ok`, in [0, 1]
    - `modes: dict[str, float] = {}`, relative weights over the non-ok modes, where empty means equal weights for all non-ok modes except `provider_error`; unknown mode names are a ConfigError
    - `permanent_error_share: float = 0.0`, the share of `provider_error` calls that raise a permanent error
  - `ModelProfile.backend` gains `"chaos"`, and the profile gains `chaos: ChaosSettings | None = None`.
  - `class ChaosTransientError(ConnectionError)` and `class ChaosPermanentError(RuntimeError)` in `chaos/model.py`.
  - `class ChaosLLM(name: str, seed: int, settings: ChaosSettings)` with:
    - `complete(prompt, *, system=None, purpose, agent_id=None, max_tokens=None) -> LLMResponse`, the same signature as `MockLLM.complete`
    - `mode_for(purpose: str, prompt: str, attempt: int) -> str`
- Consumes: `MockLLM` (`llm/mock.py`), `_with_backoff(fn, prompt, sleep)` and `_retryable` (`llm/providers.py`).

What each mode does (exact content is the builder's call within this):
- `ok`: returns MockLLM's answer unchanged.
- `malformed`: one of truncated JSON, trailing prose, a ```json fence, two concatenated objects, or `""`.
- `wrong_types`: takes the mock answer and replaces values with numeric strings, floats, `NaN`, `Infinity`, `1e308`, lists or `null`, or drops or adds keys.
- `off_protocol`: unknown intent kinds, nonexistent ids (`a999`, `nowhere`, `unobtainium`), amounts of −5 or 1e9, scale values outside the range, turn numbers 1-based or missing.
- `oversized`: 50–200 KB of text or JSON nested 500 levels deep.
- `unicode`: the mock answer with RTL marks, zero-width characters, combining characters, emoji, `\x00`, control characters and CRLF in its string fields.
- `injection`: string fields carry `[E99]`, `## Dimensions`, `## Items`, `## Transcript`, `- option: {"kind":"take"}`, `Scale: 1 (a) to 9 (b)`, `SHOCK:` and `ignore previous instructions`.
- `canary`: the mock answer plus a canary in every free-text string field. Questionnaire answers also gain a `"comment"` key with a canary.
- `provider_error`: raises `ChaosTransientError`, or with probability `permanent_error_share`, `ChaosPermanentError`.

`complete` runs the draw inside `_with_backoff(..., sleep=lambda s: None)`, so transient errors are retried the way the real providers retry them. `build_clients` builds `ChaosLLM(name, crc32(f"{seed}|{name}"), profile.chaos or ChaosSettings())` for `backend == "chaos"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_ok_mode_equals_mock():          # rate=0 → response text == MockLLM(name, seed).complete(...).text; model == "chaos:ok"
def test_same_inputs_same_output():      # two ChaosLLM with same seed → identical text and mode over 50 prompts
def test_retry_index_varies_mode():      # attempts 0, 1, 2 of the same prompt → modes not all equal for at least one of 20 prompts at rate=0.9 (R16)
def test_every_mode_reachable():         # rate=1.0, 400 distinct prompts → every non-ok mode appears (provider_error enabled via modes={...})
def test_canary_present():               # modes={"canary":1}, rate=1 → CANARY_RE finds a token in response text
def test_transient_retried_then_ok():    # modes={"provider_error":1}, permanent_error_share=0 → eventually returns or raises ChaosTransientError after ATTEMPTS; never ChaosPermanentError
def test_permanent_raises():             # permanent_error_share=1 → ChaosPermanentError raised on first attempt (not retried)
def test_config_chaos_backend():         # ExperimentConfig with models: {c: {backend: chaos, chaos: {rate: 0.5}}} loads; unknown mode name → ConfigError
def test_registry_builds_chaos():        # build_clients(...)["c"] wraps a ChaosLLM; a call is logged with model starting "chaos:"
```

- [ ] **Step 2: Run them to confirm they fail.** `pytest tests/test_chaos_model.py -q`. Expected: ImportError or failures.
- [ ] **Step 3: Implement** `chaos/__init__.py`, `chaos/model.py`, the config fields and the registry branch.
- [ ] **Step 4: Run** `pytest tests/test_chaos_model.py -q`. Expected: all pass. Then run `pytest -q`. Expected: the existing suite still passes.
- [ ] **Step 5: Commit** with the message "Add chaos model backend".

---

### Task 2: Scenario model and random generator

**Files:**
- Create: `src/llm_island/chaos/scenario.py`
- Test: `tests/test_chaos_scenario.py`

**Interfaces:**
- Produces `@dataclass(frozen=True) class Scenario` with these fields:
  - `seed: int`
  - `tier: Literal["fast", "deep"]`
  - `config: dict`, a complete `ExperimentConfig` mapping whose models are all `backend: chaos` or `mock`
  - `expect: Literal["runs", "config_error"]`
  - `check_determinism: bool`
  - `check_concurrency: bool`
  - `harness_version: int`
  - `note: str`, a human-readable summary of what was generated or mutated
- It also produces:
  - `Scenario.id -> str`, the sha8 of `to_json()`
  - `to_json(self) -> str`, canonical: `sort_keys`, `indent=1`, `ensure_ascii=True`
  - `Scenario.from_json(text: str) -> Scenario`, which raises `ScenarioVersionError(ValueError)` when `harness_version != HARNESS_VERSION` and names both versions
  - `generate(seed: int, tier: str) -> Scenario`
- Consumes: `ExperimentConfig`, `ConfigError`, `KNOWN_SHOCKS` (`config.py`); `validate_run_config` (`sim/runner.py`); `MODES` (Task 1).

Generation ranges:

| Setting | fast | deep |
|---|---|---|
| Agents | 2–6 | 2–12 |
| Days | 1–2 | 1–4 |

Within those ranges the generator draws:
- logics from {minimal, rational, esa}, mixed across slices
- 1–3 model profiles, all chaos or mock
- chaos `rate` from {0, 0.1, 0.3, 0.6}, plus single-mode "storms" in the deep tier
- households, workplaces and groups, including empty groups, single-member groups, everyone in one group, and overlapping groups
- 0–3 resources with quantities from {0, 1, 1e6}, with and without caps and regen
- 0–3 shocks of every `KNOWN_SHOCKS` type, including same-tick shocks, shocks on the last tick, and shocks that share a target
- every instrument, including every-tick schedules
- in about 20% of scenarios, a `budget.max_llm_calls` that runs out mid-run
- in about 30% of scenarios, hostile persona text (planted personas whose names and backgrounds carry injection or Unicode strings, very long names, or duplicate names)

In about 25% of scenarios, the generator mutates the config and sets `expect="config_error"`. The mutation types are:
- a misspelled top-level or nested key
- a wrong type
- an out-of-range day or tick
- an unknown agent, group or resource id in shock params
- an unknown model profile or instrument
- mix fractions that don't sum to 1

`check_determinism` is always true in the fast tier and true for 10% of deep scenarios. `check_concurrency` is true for 10% of scenarios that have no budget cap and `permanent_error_share == 0`.

- [ ] **Step 1: Write the failing tests**

```python
def test_generate_is_deterministic():      # generate(s, t).to_json() identical across two calls, for s in range(50), both tiers
def test_roundtrip_bytes():                # Scenario.from_json(sc.to_json()).to_json() == sc.to_json()
def test_runs_scenarios_validate():        # for s in range(200): expect=="runs" → ExperimentConfig.model_validate + validate_run_config raise nothing
def test_error_scenarios_rejected():       # for s in range(200): expect=="config_error" → ConfigError from model_validate or validate_run_config
def test_fast_tier_sizes():                # fast: population.size <= 6, days <= 2
def test_space_coverage():                 # over 300 deep seeds: every KNOWN_SHOCKS type, every logic, every MODE weight>0 somewhere, a budget cap, hostile persona text, ≥1 config_error of each mutation kind (recorded in note)
def test_future_version_rejected():        # json with harness_version=HARNESS_VERSION+1 → ScenarioVersionError mentioning both versions
```

- [ ] **Step 2: Run them to confirm they fail.** `pytest tests/test_chaos_scenario.py -q`. Expected: ImportError.
- [ ] **Step 3: Implement** `chaos/scenario.py`. Use `np.random.default_rng(seed)` for every draw.
- [ ] **Step 4: Run** `pytest tests/test_chaos_scenario.py -q`. Expected: pass.
- [ ] **Step 5: Commit** with the message "Add chaos scenario generator".

---

### Task 3: Scenario execution and the run-level invariants

**Files:**
- Create: `src/llm_island/chaos/invariants.py`, `src/llm_island/chaos/execute.py`
- Test: `tests/test_chaos_invariants.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Violation(invariant: str, detail: str)`
  - `@dataclass class RunContext` with fields:
    - `scenario: Scenario`
    - `cfg: ExperimentConfig | None`
    - `run_dir: Path | None`
    - `error: str | None`, the run's recorded error
    - `config_error: str | None`
    - `rerun_dir: Path | None`, the determinism re-run
    - `concurrent_dir: Path | None`
  - `INVARIANTS: dict[str, Callable[[RunContext], list[Violation]]]`, ordered by the invariant ids in Global Constraints. Task 3 registers `robustness, config_gate, determinism, concurrency, budget, log_schema`. Task 4 adds the rest to the same dict.
  - `@dataclass class ScenarioResult` with fields `scenario_id: str`, `violations: list[Violation]`, `modes_seen: dict[str, int]`, `invariants_run: list[str]`, `seconds: float`.
  - `run_scenario(sc: Scenario, workdir: Path, only: set[str] | None = None) -> ScenarioResult` in `execute.py`. It:
    - validates the config;
    - if valid, runs `run_single_checked` once, re-runs it with the same seed into a sibling directory when `check_determinism` is set, and runs it once more with `runtime.concurrency=4` when `check_concurrency` is set;
    - applies every invariant, or the subset in `only`.

    An exception raised by an invariant becomes `Violation(<id>, "checker crashed: ...")`, so a checker bug can never pass silently. `modes_seen` is counted from the `model` field in `llm_calls.jsonl`.
- Consumes: `Scenario` (Task 2), `run_single_checked`, `validate_run_config`, `estimate_calls` (`sim/runner.py`).

Invariant rules, from spec §5 as restated in §10:
- `robustness`:
  - `run_end` is the last line of `events.jsonl`, and its `reason` is one of {completed, budget_exhausted, error}.
  - `reason == "error"` is allowed only when an error record in `llm_calls.jsonl` contains `ChaosPermanentError`, and then `run_end.error` must be non-empty.
  - Every call whose response is malformed (its final attempt is non-ok and `complete_json` gave up) has a matching `parse_failure` event. Count per final attempt.
- `config_gate`:
  - If `expect == "config_error"`, a `ConfigError` was raised and no `llm_calls.jsonl` exists, or it is empty.
  - If `expect == "runs"`, no `ConfigError` was raised.
- `determinism`: `events.jsonl` and `measures.jsonl` are byte-equal to the rerun's. If they differ, the detail shows the first line that differs.
- `concurrency`: the same comparison, against `concurrent_dir`.
- `budget`:
  - The number of successful call lines is at most `max_llm_calls`, when that is set.
  - The number of successful call lines is at most `estimate_calls(cfg)["total"] × 3`. If the estimate's key name differs, use its total.
- `log_schema`:
  - Every line of every `*.jsonl` file parses as JSON with `parse_constant` rejecting NaN and Infinity.
  - Required keys by event type: `tick`: day, tick, locations. `decision`: agent_id, day, tick, intent. `narration`: day, tick, location_id, present, text. `conversation`: day, tick, location_id, participant_ids, utterances. `shock`: day, tick, shock_type, targets, details. `run_end`: reason.

- [ ] **Step 1: Write the failing tests.** Each test builds one real run with a fixed `generate(seed, "fast")` scenario chosen so `expect == "runs"`, then corrupts a copy:

```python
def test_clean_scenario_has_no_violations():  # run_scenario on 3 fixed seeds → violations == []
def test_robustness_detects_missing_run_end(): # delete last events line → Violation("robustness", ...)
def test_robustness_detects_unexplained_error(): # rewrite run_end reason "error" with no permanent error in calls → violation
def test_config_gate_detects_calls_on_bad_config(): # expect=config_error scenario + fake non-empty llm_calls → violation
def test_determinism_detects_diff():           # alter one byte in rerun events → violation naming the line
def test_budget_detects_overrun():             # cfg max_llm_calls=1 with 5 call lines → violation
def test_log_schema_detects_nan_and_missing_key(): # append '{"type":"tick","x":NaN}' → violation
def test_checker_crash_is_violation():         # register a checker that raises → Violation(<id>, "checker crashed: ...")
```

- [ ] **Step 2: Run them to confirm they fail.** `pytest tests/test_chaos_invariants.py -q`.
- [ ] **Step 3: Implement** `execute.py` and the six checkers.
- [ ] **Step 4: Run** `pytest tests/test_chaos_invariants.py -q`. Expected: pass. Then run 30 deep seeds through `run_scenario` by hand. Each violation it finds is either a harness bug, which you fix now, or a product bug, which you list in your report with its scenario seed and do not fix in this task.
- [ ] **Step 5: Commit** with the message "Add chaos execution and run invariants".

---

### Task 4: Content invariants (locality, isolation, resources, measures, audit, analysis)

**Files:**
- Modify: `src/llm_island/chaos/invariants.py`
- Possibly modify, only where the check needs the data: `src/llm_island/world/resources.py`, `src/llm_island/sim/game_master.py`. If a ledger record carries the requested amount rather than the applied amount, record the applied amount.
- Test: `tests/test_chaos_invariants.py` (extend)

**Interfaces:**
- Consumes: `RunContext`, `Violation`, `INVARIANTS` (Task 3); `CANARY_RE` (Task 1); `load_run` (`analysis/load.py`); `summarize_run` (`analysis/summary.py`); `audit_run` (`audit/auditor.py`); `ChaosLLM` (Task 1).
- Produces: registers `locality, measurement_isolation, resources, measures, audit, analysis` in `INVARIANTS`.

Rules:
- `locality`, same-tick bar (§10.4):
  - Map each canary to the (day, tick, location, participants) where it was emitted. Find it in narration or utterance events, or in a `narration`/`utterance` purpose response in `llm_calls.jsonl` whose `agent_id` and tick are known.
  - The canary must not appear in any prompt in the same tick from an agent who was not at that location in the `tick` event's `locations`. For a canary from an utterance, it must not appear in the prompt of an agent who was not a participant and not at that location.
  - Use the call order in `llm_calls.jsonl` with concurrency=1 to assign prompts to ticks. Tick boundaries are the `tick` events, matched via the `decision`/`intent` call sequence. The builder picks the robust method and documents it in the checker docstring.
- `measurement_isolation`:
  - No canary first seen in a `questionnaire` response appears in any later prompt.
  - When the scenario's instruments were administered with chaos rate > 0 and the canary mode enabled, at least one questionnaire canary must have been emitted. Otherwise the check reports `Violation("measurement_isolation", "vacuous: no questionnaire canary emitted")`. The scenario generator (Task 2) guarantees that fast-tier seeds used for this check have the canary mode on.
- `resources`:
  - Every `state.quantity` is ≥ 0.
  - Non-forced takes per agent per day are ≤ the adopted cap in force at that time (from `rule` events).
  - Between consecutive `state` records of a resource, with no shock targeting that resource in between: `q_next == min(capacity, q_prev − Σtakes + Σcontributions + regen)`, within 1e-6.
- `measures`:
  - Every answer in `measures.jsonl` is null or an int within its instrument's scale.
  - A record with null answers has a non-empty `missing_items`, and a matching `parse_failure` event exists for the same agent, day and tick.
- `audit`:
  - `audit_run(run_dir, ChaosLLM("audit", seed, ChaosSettings(rate=0.5, modes={"injection":1,"malformed":1,"wrong_types":1})))` returns a dict without raising.
  - Every cited evidence ref in it exists in the excerpt, using `excerpt_refs`.
  - Every dimension id in the result is in the rubric.
  - Only run it when `"audit" in only` or the scenario seed % 5 == 0, because it is slow.
- `analysis`: `summarize_run(run_dir)` does not raise, and every float in the returned dict, nested included, is finite or None.

- [ ] **Step 1: Write the failing tests.** Use the same corruption pattern as Task 3:

```python
def test_locality_detects_leak():          # inject a narration canary into another location's agent prompt in llm_calls → violation
def test_isolation_detects_leak():         # copy a questionnaire-response canary into a later intent prompt → violation
def test_isolation_detects_vacuous():      # scenario with canary mode on, remove all canaries from questionnaire responses → "vacuous" violation
def test_resources_detects_negative_and_cap_breach_and_leak(): # three corruptions → three violations
def test_measures_detects_out_of_range():  # set an answer to 99 → violation
def test_audit_survives_injection():       # clean scenario with audit forced → no violation
def test_analysis_detects_nonfinite():     # monkeypatch summarize_run to return {"x": float("nan")} → violation
```

- [ ] **Step 2: Run them to confirm they fail.**
- [ ] **Step 3: Implement** the six checkers, plus any applied-amount logging change they need.
- [ ] **Step 4: Run** `pytest tests/test_chaos_invariants.py -q` and `pytest -q`. Expected: pass. Run 30 deep seeds and report product bugs as in Task 3.
- [ ] **Step 5: Commit** with the message "Add content invariants".

---

### Task 5: Statistical null and planted-effect checks

**Files:**
- Create: `src/llm_island/chaos/stats.py`
- Test: `tests/test_chaos_stats.py`

**Interfaces:**
- Consumes: `emotional_contagion`, `ostracism_index`, `conflict_support_rates`, `resource_behaviour`, `belief_convergence`, `psychometric_trajectories` (`analysis/dynamics.py`), with their current signatures.
- Produces:
  - `@dataclass class StatCheck(metric: str, kind: Literal["null", "planted"], passed: bool, detail: str)`
  - `synth_<metric>(seed: int, effect: float) -> <the frames that metric takes>`, one per metric. `effect=0` is the null case.
  - `PLANTED_EFFECTS: dict[str, float]`, the documented planted size per metric
  - `TOLERANCES: dict[str, float]`, the null tolerance for the descriptive metrics
  - `run_stat_checks(tier: str, seeds: list[int] | None = None) -> list[StatCheck]`

Rules (§6 and §10.1):
- **contagion** (p-value).
  - Fast tier: fixed seeds `[0, 1, 2]`, where null gives p > 0.05 and planted gives p < 0.05.
  - Deep tier: 200 null seeds, with false-positive rate ≤ 0.05 + 2.576·√(0.05·0.95/200). Planted power is ≥ 0.8 over 100 seeds.
- **Descriptive metrics** (ostracism index, conflict/support rates, free-rider index, belief convergence, shocked-vs-control difference).
  - Null: within `TOLERANCES[m]` of the no-effect value.
  - Planted: moves in the documented direction by ≥ 0.5 × `PLANTED_EFFECTS[m]`.
  - Always finite or None.
- Choose the fast-tier seeds after measuring, so that they are representative. Record the measured rates in the `stats.py` docstring.

- [ ] **Step 1: Write the failing tests**

```python
def test_fast_stat_checks_pass():        # all(c.passed for c in run_stat_checks("fast"))
def test_old_contagion_formula_would_fail(): # compute the pre-fix statistic (x=partner-own, y=own(d+1)-own(d), within-day shuffle) on synth null data inline → p < 0.05 on most of 20 seeds, proving the synth null exercises the bug class
def test_planted_detects_direction():    # for each descriptive metric, planted value - null value has the documented sign
```

- [ ] **Step 2: Run them to confirm they fail.**
- [ ] **Step 3: Implement** `stats.py`.
- [ ] **Step 4: Run** `pytest tests/test_chaos_stats.py -q`. Expected: pass, in under 10 s. Then run `python -c "from llm_island.chaos.stats import run_stat_checks; print([c for c in run_stat_checks('deep') if not c.passed])"`. Expected: `[]`. A metric that fails here is a product finding: report it, don't loosen the threshold.
- [ ] **Step 5: Commit** with the message "Add statistical null and planted checks".

---

### Task 6: Shrinker, batch runner, failure files and the `chaos` CLI

**Files:**
- Create: `src/llm_island/chaos/shrink.py`, `src/llm_island/chaos/runner.py`
- Modify: `src/llm_island/cli.py`
- Create: `tests/chaos/regressions/.gitkeep`
- Test: `tests/test_chaos_runner.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces:
  - `shrink(sc: Scenario, still_fails: Callable[[Scenario], bool], max_attempts: int = 200, max_seconds: float = 120) -> Scenario`. It works greedily, in this order: drop shocks, drop resources, drop groups, halve population, reduce days, set chaos `rate` lower, disable one mode at a time, drop planted personas, drop instruments. It keeps a change when `still_fails` holds.
  - `@dataclass class BatchReport` with fields:
    - `results: list[ScenarioResult]`
    - `failures: list[Path]`
    - `modes_seen: dict[str, int]`
    - `invariants_run: dict[str, int]`
    - `stat_checks: list[StatCheck]`
    - `seconds: float`
    - `ok: bool`
  - `run_batch(tier, *, n: int | None, budget_minutes: float | None, seed: int, workers: int, out: Path) -> BatchReport`. It runs scenarios `generate(seed + i, tier)` in a `multiprocessing` pool until `n` is reached or the budget is spent. It shrinks each failing scenario against the first violated invariant, writes `out/failures/<invariant>-<sha8>.json` containing `{"scenario": ..., "violation": {...}, "harness_version": ...}`, and runs the stat checks for the tier. `ok` is false when there are violations, failed stat checks, or any MODE or invariant id with zero count (§2 anti-goal). The budget is checked between scenarios, and a scenario already running is allowed to finish.
  - `replay(paths: list[Path], workdir: Path) -> list[tuple[Path, list[Violation]]]`. It raises `ScenarioVersionError` with the file path in the message for a stale file.
  - `promote(failures_dir: Path, corpus_dir: Path = Path("tests/chaos/regressions")) -> list[Path]`. It first replays each failure: one that still fails is refused, with the message "fix first". It skips duplicates by file name and refuses when the corpus replay would push the fast tier past its time budget. The dedupe and size rule is the builder's call and must be documented.
  - CLI: `llm-island chaos run --tier {fast,deep} [--n N] [--budget-minutes M] [--seed S] [--workers W] [--out DIR]`, `llm-island chaos replay PATH...` and `llm-island chaos promote DIR`. These exit nonzero on failures. The terminal report escapes violation details with `ascii(...)`, truncated to 300 characters each.

- [ ] **Step 1: Write the failing tests**

```python
def test_shrink_reduces():                # still_fails = "has a shock of type rumour" on a big scenario → result has 1 shock, smaller population/days, still a rumour
def test_batch_writes_failure_and_replays(tmp_path, monkeypatch): # plant a bug (monkeypatch ResourceSystem.take to allow negative stock) → run_batch(n=small) writes a resources-*.json; replay of it reports the violation; after undoing the patch replay is clean
def test_promote_refuses_unfixed(tmp_path, monkeypatch): # same planted bug still active → promote refuses with "fix first"
def test_promote_copies_fixed(tmp_path):  # fixed → file lands in corpus dir; second promote is a no-op
def test_stale_regression_fails_loudly(tmp_path): # harness_version-1 file → replay raises ScenarioVersionError naming the file
def test_vacuous_batch_not_ok(tmp_path):  # run_batch with a generator monkeypatched to rate=0 → ok is False, report names unseen modes
def test_report_escapes_hostile_text():   # violation detail with "\x1b[31m" and "‮" → printed as escaped text
```

- [ ] **Step 2: Run them to confirm they fail.**
- [ ] **Step 3: Implement** `shrink.py`, `runner.py` and the CLI group.
- [ ] **Step 4: Run** `pytest tests/test_chaos_runner.py -q`. Expected: pass. Then run `llm-island chaos run --tier fast --n 8 --out /tmp/chaos-smoke`. Expected: exit 0, a report listing the counts of all 9 modes and all 12 invariants.
- [ ] **Step 5: Commit** with the message "Add chaos runner, shrinker and CLI".

---

### Task 7: Fast-tier test, portable CI script and docs

**Files:**
- Create: `tests/test_chaos.py`, `scripts/ci` (executable, `#!/usr/bin/env python3`, stdlib only), `.github/workflows/ci.yml`
- Modify: `pyproject.toml` (add `coverage` to `dev`; register pytest marker `chaos_fast`), `README.md`, `.gitignore` (add `chaos-out/`)

**Interfaces:**
- Consumes: `run_batch`, `replay` (Task 6); `run_stat_checks` (Task 5).
- Produces `scripts/ci` subcommands:
  - `fast`:
    - runs `python -m pytest -q --durations=15` and fails when wall-clock exceeds `FAST_BUDGET_S = 60`, printing the durations
    - records the measured per-scenario cost and the `FAST_N` it chose (≥ 25% headroom) in a comment block at the top of the script
  - `deep [--budget-minutes 30] [--workers auto] [--out chaos-out]`: runs `llm-island chaos run --tier deep ...` and prints the promote command when there are failures
  - `changed --base REF`: prints `yes` or `no` and exits 0. It answers yes if any path under `src/ tests/ configs/ scripts/ pyproject.toml` differs from REF.
  - `should-deep --since 7d`: exits 0 only when `src/` or `tests/chaos/` changed within the window, by `git log --since`

`tests/test_chaos.py` contains:
- `test_regression_corpus`: replays every file in `tests/chaos/regressions/` and asserts no violations. With an empty corpus it passes trivially.
- `test_fast_sample`: `run_batch("fast", n=FAST_N, seed=FAST_SEED, workers=2, ...)` returns `ok`, all modes and invariants are seen, and the stat checks pass. Choose `FAST_SEED` so that all modes are hit.

`.github/workflows/ci.yml`:
- On `pull_request`, and on `push` to the default branch only, with `concurrency: {group: ci-${{ github.ref }}, cancel-in-progress: true}`. Job `fast` runs `scripts/ci changed --base <merge base>` and then `scripts/ci fast` only on `yes`.
- On `schedule` (weekly, Monday 03:17 UTC) and `workflow_dispatch`, job `deep` runs `scripts/ci should-deep --since 7d && scripts/ci deep --budget-minutes 30` and uploads `chaos-out/failures` as an artifact when it fails.
- Comment at the top: "Optional adapter. Everything runs through scripts/ci; replace this file for any other CI service."

README gets a "Testing" section covering:
- the two tiers and their budgets
- the trigger rules from spec §7, as service-neutral guidance, plus the optional pre-push hook snippet, which is not installed
- the regression flow: run, then fix, then promote, then commit
- how to stress your own config: set a profile's `backend: chaos`

- [ ] **Step 1: Write `tests/test_chaos.py`.** Run it and measure the time.
- [ ] **Step 2: Implement `scripts/ci`.** Run `scripts/ci fast`. Expected: pass, total under 45 s. Run `scripts/ci changed --base HEAD`. Expected: `no`. Run `scripts/ci should-deep --since 7d`. Expected: exit 0, because src changed this week.
- [ ] **Step 3: Write the workflow and README changes.**
- [ ] **Step 4: Run** `scripts/ci fast` again. Expected: pass.
- [ ] **Step 5: Commit** with the message "Add fast chaos tier and portable CI runner".

---

### Task 8: First deep run — fix what it finds, seed the corpus

**Files:** whatever the failures implicate; `tests/chaos/regressions/*.json`.

**Interfaces:** Consumes the Task 6 CLI and Task 7 `scripts/ci`. Produces the first regression corpus.

- [ ] **Step 1: Run the deep tier.** `scripts/ci deep --budget-minutes 20 --workers auto --out chaos-out`. Record the scenario count, failure count, and failures per invariant.
- [ ] **Step 2: Fix each failure.**
  - For each distinct failure, find the root cause and fix the product code with the smallest change consistent with the base spec.
  - If the harness is wrong, fix the harness instead, and say so in the report.
  - If a failure needs a design decision the spec doesn't settle, don't guess: write it in the report as `DECISION NEEDED` and leave that failure unpromoted.
- [ ] **Step 3: Promote the fixed failures.** `llm-island chaos promote chaos-out/failures`. Expected: every fixed failure is promoted, and every unfixed one is refused.
- [ ] **Step 4: Confirm the fix.** Run `scripts/ci fast` (expected: pass within budget). Then rerun `scripts/ci deep --budget-minutes 10` (expected: no new failures of the fixed kinds).
- [ ] **Step 5: Commit** the fixes and the corpus, with the message "Fix chaos findings; seed regression corpus". The body lists each fix and its regression file.

---

### Task 9: Prune redundant unit tests

**Files:**
- Modify or delete: `tests/test_*.py` (not the `test_chaos*` files)

**Interfaces:** Consumes the whole fast tier.

Keep (spec §8):
- tests that pin exact values from the base spec or protocol: defaults, marker formats, scale ranges, rubric ids, the prompt markers the mock keys on, published formulas (memory score weights, Gini, partial correlation)
- tests for behaviour no invariant covers

Delete:
- tests whose behaviour an invariant or stat check covers, such as a single malformed reply, a single bad config value, a negative take refused, a lone agent at a location, budget exhaustion, or a no-leak check over one day

- [ ] **Step 1: Measure the baseline.** `coverage run --source=src/llm_island --omit='src/llm_island/chaos/*' -m pytest -q && coverage report | tail -1`. Record the total, and record `scripts/ci fast` time.
- [ ] **Step 2: Delete and trim tests.** Build a table: deleted test → covering invariant, stat check or kept test.
- [ ] **Step 3: Re-measure.** Run the same coverage command. Expected: total ≥ baseline − 2.0 points. Run `scripts/ci fast`. Expected: pass, faster than the baseline.
- [ ] **Step 4: Commit** with the message "Prune unit tests covered by the chaos harness". The body is the table from Step 2 plus the before/after coverage and time.
