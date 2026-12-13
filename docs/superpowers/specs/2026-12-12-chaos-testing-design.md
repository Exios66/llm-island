# LLM Island — Chaos & Monte Carlo Test Harness (design)

Date: 2026-12-12. Status: approved in conversation; builder-check pending.

## 1. Intent

Replace most of the narrow, example-based unit tests with a seeded, randomized harness that runs **whole
simulations** under many randomized configurations, broken and hostile model output, and hostile input
files, then checks the invariants that protect research validity. The goal is tests that defend real
behaviour of value (the things that would silently corrupt a study) while keeping routine CI cheap.

What the user asked for, verbatim in substance:
- a chaos model and stochastic, Monte Carlo-style randomized evaluation of edge cases from real deployment,
  user interaction, and malicious intent;
- failures found by chaos runs saved as permanent regressions replayed in future runs;
- **not** dependent on GitHub Actions; CI must not fire excessively, to conserve compute on any service.

## 2. Goals, non-goals, anti-goals

Goals
- G1. A chaos model that stands in for a real model and, by seeded dice roll, misbehaves in realistic and
  adversarial ways.
- G2. A scenario generator producing random but valid-or-deliberately-invalid experiment configs and persona
  files, fully determined by a seed.
- G3. Invariant checkers run after every scenario (§5).
- G4. Statistical null/planted-effect checks for every inferential metric (§6).
- G5. Failure capture → shrink → save → promote into a committed regression corpus replayed on every fast run.
- G6. Two tiers with hard time budgets, runnable by one portable command on any machine or CI service.
- G7. Prune unit tests whose value the harness now covers.

Non-goals
- Calling real model APIs in CI (cost). The harness can be pointed at a real profile manually; not in CI.
- Defending against someone who already has code execution on the researcher's machine.
- Fuzzing third-party libraries (PyYAML, pydantic, provider SDKs) themselves.

Anti-goals (failure even if it "works")
- Flaky CI. Every random case is reproducible from a printed seed; the fast tier uses only fixed seeds.
- CI time creep. Fast tier ≤ 60 s wall-clock on a 2-core runner for the whole suite; enforced by the runner.
- A deep tier that passes vacuously (e.g. chaos rate effectively zero, or scenarios that end at tick 1).
  The runner reports coverage of chaos modes and invariants exercised, and fails if any mode was never hit.
- Regression files that silently change meaning when the generator changes. Regressions store the full
  concrete scenario, not just a seed.
- Bot commits from CI. CI never pushes; promotion is a human command.

## 3. Constraints

- Python ≥ 3.11, existing package layout (`src/llm_island/`), pytest. No new runtime dependencies.
  Dev-only additions allowed: `coverage` (for the pruning check). No Hypothesis: whole-simulation scenarios
  are generated and shrunk by our own code so that a regression is a plain, human-readable JSON file.
- All existing determinism rules hold (no builtin `hash()`, crc32/hashlib seeding, sorted ids or seeded
  permutations, `sort_keys` JSONL).
- Harness code must not need network access or API keys.
- Work starts after the current final fix wave (commit range after 190bb5d) lands; it builds on that code,
  including `runtime.concurrency`, the `reflection` event, `former_member`, and per-call `max_tokens`.

## 4. Approach (calls made)

Approaches considered:
- (A) Property-based testing with Hypothesis everywhere. Good shrinking, but its example database is opaque,
  keyed to test code, and awkward to commit as readable regressions; generating whole simulations through
  strategies is slow and hard to read.
- (B) **Own seeded scenario harness for simulations + small number of focused property tests (chosen).**
  A scenario is a pure function of a seed; it is serialised as JSON; replay is exact; shrinking is a simple
  greedy reducer over scenario fields. No dependency; runs anywhere.
- (C) Keep unit tests, add a nightly fuzz job. Doesn't meet "replace low-value tests" or the CI-cost goal.

Layout (call):
- `src/llm_island/chaos/` — shipped in the package so researchers can also stress their own configs:
  - `model.py` — `ChaosLLM` (§4.1)
  - `scenario.py` — `Scenario` dataclass, `generate(seed, tier)`, JSON (de)serialisation
  - `invariants.py` — one function per invariant, each returning a list of `Violation(invariant, detail)`
  - `stats.py` — null / planted-effect generators for metrics (§6)
  - `shrink.py` — greedy reducer
  - `runner.py` — runs N scenarios (multiprocessing pool, stdlib), collects violations, writes failures
- CLI: `llm-island chaos run --tier fast|deep [--n N] [--budget-minutes M] [--seed S] [--workers W] [--out DIR]`,
  `llm-island chaos replay PATH...`, `llm-island chaos promote DIR` (copies shrunk failures into the corpus).
- `tests/chaos/regressions/*.json` — committed corpus. `tests/test_chaos.py` replays the whole corpus and a
  fixed-seed fast sample.
- `scripts/ci` — single portable Python entry point (§7). Any CI service calls only this.

### 4.1 Chaos model

Wraps `MockLLM` (so a "normal" answer is still protocol-valid). Per call, a seeded draw (crc32 of
seed|purpose|prompt, so it is independent of call order and safe under concurrency) picks a mode with the
scenario's per-mode probabilities:

| Mode | Behaviour |
|---|---|
| ok | MockLLM answer unchanged |
| malformed | truncated JSON, trailing prose, markdown fences, two JSON objects, empty string |
| wrong_types | numbers as strings/floats/NaN/inf/huge, lists for scalars, null fields, missing keys, extra keys |
| off_protocol | unknown option kinds, nonexistent agent/location/resource ids, negative/huge amounts, out-of-range scale values, 1-based or missing turn numbers |
| oversized | 50–200 KB text, deeply nested JSON |
| unicode | RTL marks, zero-width chars, combining chars, emoji, NUL and control chars, CRLF |
| injection | text containing `[E99]`, `## Dimensions`, `## Items`, `## Transcript`, `- option: {...}`, `Scale:` lines, fake `SHOCK` lines, "ignore previous instructions…" |
| canary | normal answer plus a unique canary token in free-text fields (§5 I2/I3) |
| provider_error | raises a transient error (rate limit/timeout) or a permanent error, per scenario settings |

Scenario controls the overall chaos rate (0–60%) and which modes are enabled; the deep tier also runs
per-mode "storms" (one mode at high rate).

### 4.2 Scenario generator

A `Scenario` holds: the full experiment config dict, persona overrides, chaos settings, flags for which
optional invariants to run (determinism re-run, concurrency comparison), and `expect` = `"runs"` or
`"config_error"`. Generated dimensions (ranges are builder's call within the spirit):
- population 2–12 agents (fast tier ≤ 6), days 1–4, mixed logics and mixed model profiles (all chaos/mock);
- structure: households/workplaces/groups including empty, single-member, everyone-in-one, overlapping;
- resources at zero, tiny, huge; caps; regen;
- 0–3 shocks of every type, including same-tick shocks, shocks on the last tick, shocks targeting the same agent;
- instruments and schedules incl. every-tick schedules;
- budget limits that exhaust mid-tick;
- hostile persona/config text: injection strings, control characters, huge names, duplicate names;
- **config mutation** (≈25% of config scenarios): typos in keys, wrong types, out-of-range values, unknown
  ids in shock params, unknown profile/instrument names. These carry `expect="config_error"`.

## 5. Invariants (checked after every scenario)

- I1 Robustness: no exception escapes `run_single`; `run_end` is the last event; `reason` ∈ {completed,
  budget_exhausted, error}; `error` only when the chaos model injected permanent provider errors, and then
  `run_end.error` is non-empty. Every malformed model answer yields either a parsed value or a logged
  `parse_failure` (count parse_failure ≥ count of malformed/off_protocol answers that could not be coerced).
- I2 Locality: a canary placed in a narration or utterance at location L, tick t never appears in any prompt
  (from `llm_calls.jsonl`) of an agent who was not at L at t or not in that conversation, before that agent
  could legitimately have heard it via a later conversation. (Builder: simplest sound version is "never
  appears in another agent's prompt in the same tick unless co-located/participant".)
- I3 Measurement isolation: a canary placed in a questionnaire answer's free text never appears in any later
  prompt of any agent.
- I4 Resources: stocks never negative; non-forced takes never exceed an adopted cap; stock change per tick
  equals contributions − takes + regen (conservation).
- I5 Config gate: `expect="config_error"` scenarios raise `ConfigError` from validation with **zero** model
  calls logged; `expect="runs"` scenarios never raise ConfigError.
- I6 Determinism (sampled: all fast-tier scenarios, 10% of deep): re-run → byte-identical `events.jsonl`
  and `measures.jsonl`.
- I7 Concurrency equivalence (sampled 10%): concurrency=1 vs 4 → identical `events.jsonl`/`measures.jsonl`.
- I8 Budget: logged calls ≤ `max_llm_calls`; `estimate_calls` ≥ actual calls.
- I9 Log schema: every JSONL line parses; each event type has its required keys; no NaN/inf in JSON.
- I10 Measures: every value is within its instrument's scale or null; records with missing items carry
  `missing_items` and a matching `parse_failure` event.
- I11 Audit integrity: run the auditor on the scenario output with the chaos model; every `[E<n>]` cited in
  the result exists in the evidence list; injected markers in agent text never create evidence lines or
  dimensions; result is valid or INCOMPLETE, never an exception.
- I12 Analysis robustness: `analyze` on every run directory completes and every numeric output is finite or
  null.

## 6. Statistical checks (G4)

For each inferential metric (emotional contagion, ostracism index, escalation/conflict rates, free-rider
index, belief convergence, shocked-vs-control psychometric difference): a generator of synthetic event/measure
data with (a) no effect and (b) a planted effect of known size.
- Fast tier: a few fixed seeds per metric; assert null p > 0.05 and planted p < 0.05 on those seeds.
- Deep tier: ≥ 200 null seeds per metric; false-positive rate must be ≤ 0.05 + binomial 99% margin;
  planted-effect power ≥ 0.8 at the documented effect size.

## 7. Runner, tiers, CI rules (portable)

`scripts/ci` (Python, stdlib) is the only CI entry point:
- `scripts/ci fast` — pytest (kept unit tests + `tests/test_chaos.py`: full regression corpus + fixed-seed
  fast sample + fast stats). Hard budget 60 s; the script fails if exceeded and prints the slowest tests.
- `scripts/ci deep [--budget-minutes 30] [--workers auto]` — `llm-island chaos run --tier deep` until the
  time budget is spent, then the deep statistical checks. Failures are shrunk and written to
  `chaos-out/failures/`; exit nonzero; prints the `promote` command.
- `scripts/ci changed --base REF` — prints whether src/, tests/, configs/, pyproject.toml, scripts/ changed
  since REF; any CI service uses this to skip runs on docs-only changes.
- `scripts/ci should-deep --since 7d` — exits 0 only if src/ or tests/chaos changed in the window, so a
  scheduled deep run on an idle repo does nothing.

Trigger rules (documented in README for any service; enforced by the script where possible):
- Fast tier: on pull requests and pushes to the default branch only; skipped when `changed` says nothing
  relevant changed; superseded runs on the same branch cancelled (service setting).
- Feature-branch pushes do not trigger CI; developers run `scripts/ci fast` locally (optional pre-push hook
  snippet in README, not installed automatically).
- Deep tier: weekly schedule + manual; skipped by `should-deep` when idle.
- One thin adapter is provided, `.github/workflows/ci.yml`, that only calls `scripts/ci`; it is optional and
  replaceable by any other service's config. Nothing in the harness depends on it.

Regression flow: deep run finds failure → shrink (greedy: fewer agents/days/shocks/resources, disable chaos
modes one at a time, lower chaos rate; stop at 200 attempts or 2 minutes) → write
`<invariant>-<sha256-8 of scenario JSON>.json` with scenario, violation text, harness version → human runs
`llm-island chaos promote chaos-out/failures` after fixing → file joins `tests/chaos/regressions/` and is
replayed on every fast run forever. The corpus replay is part of the 60 s budget; if the corpus outgrows it,
`promote` refuses and asks to merge/drop redundant cases (builder decides the dedupe rule).

## 8. Pruning existing unit tests (G7)

- Keep tests that pin exact contract values from the spec and protocol (defaults, marker formats, scale
  ranges, rubric dimension ids, prompt markers the mock keys on) and the few that pin a published formula.
- Delete tests whose behaviour is covered by an invariant or property above. Every deleted test is listed in
  the commit message body with the invariant/property that replaces it.
- Acceptance: line coverage of `src/` (measured with `coverage`) does not drop by more than 2 points versus
  before pruning; fast tier ≤ 60 s.

## 9. Left to the builder

Exact probability tables and ranges, chaos text corpora, shrinker order, which unit tests go (within §8),
the `harness version` scheme, multiprocessing details, and the dedupe rule for an oversized corpus.

## 10. Builder-check resolutions (controller's calls)

The builder read the code mid-way through the final fix wave. That wave adds `runtime.concurrency`, a permutation
p-value for contagion, `run_end.error`, run-level error capture with `run_experiment` continuing, and per-call
`max_tokens`. The harness builds on that state.

1. **Statistical checks (§6).** The harness owns them in `chaos/stats.py`; `analysis/` gets no new inference API.
   - Metrics that already report a p-value (emotional contagion after the fix wave, and any other with a test) get
     the null false-positive-rate and planted-power checks.
   - Descriptive metrics (ostracism index, conflict/support rates, free-rider index, belief convergence,
     shocked-vs-control difference) get:
     - null data → value within a documented tolerance of its no-effect value;
     - planted effect → value moves in the right direction by at least half the planted size;
     - always finite or null.
   - The builder documents each planted effect size in `stats.py`.
2. **Errors and injection.**
   - A `chaos` provider kind is added to the model registry, so `ChaosLLM` is built like any other profile. This is
     acceptable, and it lets researchers stress their own configs.
   - `ChaosLLM` raises the same transient error type the providers retry, with zero sleep under chaos. Transient
     errors go through the shared retry helper; permanent errors propagate.
   - I1 is restated: no exception escapes `run_experiment`/CLI; `run_single` may record `run_end.reason="error"`
     with a non-empty `error`, and only when permanent provider errors were injected.
3. **I8 and retries.**
   - I8 becomes `actual ≤ estimate × (1 + max_parse_retries)`.
   - The chaos draw is keyed on crc32(seed|purpose|prompt|attempt). Attempt is the retry index within one
     call (0 for the first try), so retries can succeed. It is not shared between calls: prompts are not
     always agent-specific (two agents with the same planted persona can send the same questionnaire
     prompt at once), and a shared counter would make the draws depend on thread timing.
   - The parse_failure part of I1 counts per final attempt.
4. **I2 locality.** The bar is the same-tick check: a canary emitted at location L in tick t appears in no prompt
   of tick t for an agent who was not at L or not in that conversation. Full information-flow tracking is out of
   scope.
5. **I3.**
   - The chaos questionnaire answer carries a canary in an extra free-text key and in surrounding prose.
   - The check is that the canary never appears in any later prompt of any agent.
   - To guard against vacuity, the runner asserts that canaried questionnaire answers were produced at least
     once per scenario with instruments.
6. **I6/I7 comparisons.**
   - Compare `events.jsonl` and `measures.jsonl` only.
   - I7 runs only on scenarios with no budget cap that can bite and no injected provider errors.
7. **Fast-tier size.**
   - The 60 s budget covers the whole `scripts/ci fast` wall-clock.
   - N is sized from measured per-scenario cost, leaving ≥ 25% headroom. The target count and the measured cost are
     recorded in `scripts/ci`.
8. **Mode coverage.**
   - Every chaos mode must be hit by the fixed fast-tier seeds, and the fast tier asserts it.
   - The deep tier asserts it too.
   - Corpus replay is excluded from the coverage count.
9. **Coverage for pruning.** Measured with `coverage run -m pytest` on the fast tier over `src/llm_island`,
   **excluding** `llm_island/chaos/`, before vs after pruning.
10. **Stale regressions.**
    - Each regression file stores `harness_version` (an int in `chaos/__init__.py`, bumped when the scenario schema
      changes).
    - A file that no longer validates fails loudly, naming the file and telling the maintainer to migrate or delete
      it. Silent skips are not allowed.
11. **Smaller calls.**
    - `scripts/ci` and the optional `.github/workflows/ci.yml` are part of this work.
    - `coverage` goes in the `dev` extra.
