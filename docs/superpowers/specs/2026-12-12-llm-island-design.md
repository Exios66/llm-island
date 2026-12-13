# LLM Island — Design

Date: 2026-12-12
Status: approved (approach + scope); builder-check questions resolved in §8

## 1. Intent and why

Build a controlled, text-only sandbox in which many LLM-driven agents live
together in a small town over simulated days, so that researchers can study
**group-level psychological dynamics**: both supportive/constructive phenomena
(cohesion, social support, cooperation, recovery after adversity) and
breakdowns (escalating conflict, scapegoating, ostracism, polarization,
groupthink, negative emotional contagion).

It is modelled on *Concordia Island: A Sandbox World for Evaluating Psychology
with Generative Agents* (Cross, Chan, Paglieri, … Leibo; Google DeepMind,
arXiv:2612.16981). That paper measures **individual** psychological responses
to shocks (job loss, mugging) with validated psychometric instruments. This
project keeps its core and makes the **group** the unit of analysis.

Agent self-reports are treated, as in the paper, as *situated role-play*
("synthetic psychology"), not as evidence of feeling.

## 2. Goals, non-goals, anti-goals

**Goals**
- Standalone, pip-installable Python package (`llm_island`), Python ≥ 3.11.
- Reproduce the paper's core loop: Game Master, discrete ticks, location map
  with co-location-filtered observations, persona generation, associative
  memory, three decision logics (Minimal, Rational Choice, Enacted Self Agent).
- Any model: per-agent model assignment, so one town can mix models and
  decision logics.
- Group structure: households, workplaces, and voluntary groups (clubs,
  congregations, committees); a dynamic relationship graph; shared resources.
- Experiments are declarative YAML config files: population, shocks,
  manipulated factors, seeds.
- Rich measurement at individual, dyadic and group level, all logged as JSONL.
- Runs fully offline with a deterministic mock model, so the whole pipeline is
  testable without API keys.

**Non-goals (v1)**
- No graphical map / web UI. Analysis via CLI summaries and pandas-friendly
  files.
- No distributed runtime; a single process with concurrent LLM calls is enough
  for ~20–50 agents. (Paper used 20-agent shards for its 100-agent runs.)
- No household economy / marketplace module beyond the shared-resource system.
- No claim of calibrated human-equivalence; we provide the tools to measure it.

**Anti-goals** (would make this a failure even if it runs)
- Measurements leaking into behavior: questionnaire answers must never be
  written to agent memory (paper: `save_to_memory=False`).
- Information leakage across locations: an agent must only observe what
  happens where it is (or what is told to it / broadcast publicly).
- Unreproducible runs: same config + same seed + mock model must yield an
  identical log. With real models, every prompt/response is logged so runs can
  be audited even if not reproduced.
- Hard-coded phenomena: the simulation must not script "conflict happens now";
  shocks change the *situation*, and dynamics must emerge from agent behaviour.

## 3. Constraints

- Text-only world; everything grounded in prompts.
- LLM calls dominate cost: the measurement schedule must be configurable
  (e.g. questionnaires daily vs. only pre/post shock).
- Structured outputs from LLMs (scale answers, tone ratings) must be parsed
  robustly, with retries and a recorded parse-failure rather than a crash.

## 4. Approaches considered

1. **Build on DeepMind Concordia (`gdm-concordia`) / fork `examples/concordia_island`.**
   Highest fidelity to the paper, but couples us to a large, fast-moving API;
   group mechanics (groups, resources, relationship graph, group shocks) would
   be custom components fighting the framework.
2. **Standalone package modelled on Concordia's architecture.** *(Chosen by the
   user.)* Full control over the group layer and measurement, small dependency
   footprint, easy to test offline. Cost: we re-implement GM, memory, and
   decision logics ourselves (they are prompt pipelines, so this is tractable).
3. **Agent-based model without LLMs** (rule-based agents). Cheap and fast but
   does not answer the question — the point is to study LLM agents.

## 5. Design (decided with the user)

### 5.1 World
- **Map**: named locations, each with a type (`home`, `workplace`, `civic`,
  `commercial`, `group_venue`) and capacity. Default map: a fictional island
  town (housing tiers, 3–4 workplaces, town square, café, market, clinic,
  community centre, place of worship, park).
- **Time**: 120-minute ticks, 8 per day (07:00–23:00) by default; configurable.
- **Game Master (GM)**: single authority over world state. Each tick it:
  1. moves agents (agents choose a destination; defaults follow schedule —
     home at night, workplace on workdays, group meetings at scheduled times),
  2. builds per-agent observations filtered by co-location,
  3. triggers shocks/events due this tick,
  4. collects each agent's action, resolves it (LLM-assisted "what happens"
     narration, plus deterministic effects on resources/membership),
  5. runs conversations among co-located agents (ConversationDirector),
  6. runs scheduled measurements,
  7. logs everything.

### 5.2 Social structure (group as unit of analysis)
- **Households**: 1–5 agents sharing a home location.
- **Workplaces**: employer + employees, with roles (one manager/leader).
- **Groups**: voluntary associations with members, an optional leader, a
  meeting schedule and venue, and group norms text.
- **Relationship graph**: directed, weighted, time-indexed. Each edge stores
  `affinity` (−1..1), `trust` (0..1), `familiarity` (count of interactions),
  last-interaction tick. Initialised from structure (household > workplace >
  group > stranger) plus persona compatibility. Updated after each
  conversation from LLM-rated **tone** of each utterance (warm / supportive /
  neutral / dismissive / hostile, plus a −2..+2 valence and flags such as
  `blame`, `gossip_about:<agent>`, `exclusion`, `support_offer`).
  Graph snapshots are saved every day (and on demand).
- **Shared resources**: named pools (e.g. community garden harvest, water
  allocation, community-fund budget) with a quantity, a regeneration rate, an
  owning scope (household / workplace / group / town), and request/contribute
  actions. Agents may `take`, `contribute`, `propose_rule`, or `complain`.
  Depletion is observable to the scope. This gives agents something to
  cooperate or argue over.

### 5.3 Agents
- **Persona pipeline** (paper §3.3): (1) quasi-random trait sampling over 10
  axes (Big Five + locus of control, social trust, religiosity, technology
  stance, community orientation) using a Sobol sequence; (2) worldview
  synthesis via LLM; (3) formative memory seeding via LLM; (4) demographic
  grounding (name, age, household, workplace, groups). Personas can also be
  supplied directly in config (to plant specific people, e.g. a future
  scapegoat or leader) and cached to disk for reuse across conditions.
- **Memory**: associative memory bank — timestamped entries, retrieval by
  recency + importance + relevance (embedding similarity when an embedding
  model is configured, otherwise keyword/TF-IDF overlap). Measurement answers
  are never stored.
- **Decision logics** (per-agent, configurable):
  - `minimal`: persona + last N observations + clock → action.
  - `rational`: situation assessment → option enumeration → utility selection.
  - `esa` (Enacted Self Agent): working memory → emotion experience → emotion
    expression → self-perception → situation perception → appropriate action;
    writes a daily journal reflection into memory.
- **Model backends** (per-agent): `anthropic`, `openai_compatible` (OpenAI,
  vLLM, Ollama, Together, etc. via base_url), `mock` (deterministic, seeded,
  offline). Configured as named model profiles in the experiment file; agents
  reference a profile. A separate profile is used for GM, tone rating, and the
  auditor (so these "instrument" models are held constant across conditions).

### 5.4 Shocks and events (declarative)
Each shock: `type`, `day`/`tick`, `targets` (selector: fraction of population,
group, workplace, named agents, or random with seed), and parameters.
Built-ins:
- `job_loss` (paper): termination notice + workplace access revoked.
- `mugging` (paper): phone stolen; acute event observation.
- `resource_scarcity`: a shared resource's quantity/regeneration is cut.
- `rumour`: a claim (about an agent or event) is seeded into chosen agents'
  memories; it spreads only via conversation. Spread is tracked.
- `exclusion`: a target agent is removed from a group / not invited / ignored
  instruction given to selected members (the *situation*, e.g. "the committee
  voted to remove X", not scripted behaviour).
- `leader_change`: a new leader (planted persona, e.g. low agreeableness) is
  installed in a group or workplace.
- `betrayal`: a trusted member is revealed (to selected observers) to have
  broken a commitment, e.g. took from the shared resource secretly.
- `custom`: free-text event delivered to targets plus optional state effects.
Control agents are whoever is not targeted; condition assignment is logged.

### 5.5 Experiment configuration (YAML)
```yaml
name: scarcity_mixed_models
seeds: [1, 2, 3]
days: 10
ticks_per_day: 8
models:
  claude: {backend: anthropic, model: claude-sonnet-5-5}
  gemma:  {backend: openai_compatible, base_url: http://localhost:8000/v1, model: gemma-3-27b}
  instruments: {backend: anthropic, model: claude-haiku-5-5}
instrument_model: instruments
population:
  size: 20
  persona_cache: personas/island20.json
  mix:                      # mixed-model, mixed-logic town
    - {fraction: 0.5, model: claude, logic: esa}
    - {fraction: 0.5, model: gemma,  logic: esa}
structure:
  households: {size_range: [1, 4]}
  workplaces: [...]
  groups: [...]
resources:
  - {name: garden_harvest, scope: town, quantity: 100, regen_per_day: 20}
shocks:
  - {type: resource_scarcity, day: 4, params: {resource: garden_harvest, regen_per_day: 2}}
measurement:
  individual: {swls: daily, ghq12: daily, esm_affect: twice_daily, bfi2s: pre_post}  # or a list of days, e.g. [1, 10]
  group: {cohesion: daily, belonging: daily, intragroup_trust: daily, perceived_support: daily}
factors:                     # factorial sweep → one run per cell × seed
  logic: [minimal, rational, esa]
```
A `factors` block expands into a grid of conditions; each cell × seed is a
separate run directory.

### 5.6 Measurement (three layers + audit)
1. **Individual psychometrics (paper-aligned)**: SWLS (5 items, 1–7),
   GHQ-12, ESM affect (DEQ-style lexicon, 1–7), BFI-2 (or BFI-2-S for cost),
   MEMS. Administered as out-of-world probes; answers parsed to numbers and
   never written to memory. Item texts stored as data files.
2. **Group/relational questionnaires**: perceived group cohesion (Group
   Environment Questionnaire–style items), sense of belonging / ostracism
   (need-threat items after Williams), intragroup trust, perceived social
   support (MSPSS-style), plus per-target sociometric ratings ("How much do you
   like / trust / feel close to X?") for agents the respondent knows.
   *Note:* we use paraphrased or openly licensed items, recorded with source
   citations in the item files; researchers can swap in licensed originals.
3. **Behavioural / network metrics** computed from logs (no extra LLM calls
   except tone rating):
   - Network: density, mean weighted degree, clustering, modularity and
     community count (polarization proxy), between- vs within-group affinity
     ratio, isolate count, reciprocity.
   - Ostracism / scapegoating: per-agent in-degree of negative-valence or
     `blame` interactions; concentration (Gini) of blame across agents;
     drop in an agent's incoming interactions after a shock.
   - Emotional contagion: lagged correlation between an agent's ESM affect at
     day d+1 and its interaction partners' affect at day d, versus
     non-partners (permutation baseline).
   - Opinion/rumour dynamics: rumour reach over time; belief convergence
     (variance of agents' answers to a configured attitude probe).
   - Conflict and support: rates of hostile vs supportive utterances per
     group per day; escalation (hostility autocorrelation within dyads).
   - Resource behaviour: contribution vs extraction per agent, free-riding
     index, resource depletion curve.
4. **LLM auditor** (post-hoc): reads run logs and scores rubric dimensions
   0–100 with mandatory verbatim citations (else `INCOMPLETE`): the paper's
   12 dimensions plus group dimensions — Cohesion, Mutual Support, Conflict
   Escalation, Scapegoating/Ostracism, Polarization, Conformity/Groupthink,
   Recovery/Resilience. Runs on the instrument model.

### 5.7 Outputs and CLI
Run directory: `runs/<experiment>/<condition>/seed_<n>/` containing
`config.resolved.yaml`, `personas.json`, `events.jsonl` (actions,
observations, conversations, shocks), `llm_calls.jsonl` (every prompt and
response, with model, tokens, latency), `measures.jsonl` (all questionnaire
responses), `tone.jsonl`, `graph/day_XX.json`, `resources.jsonl`, and
`metrics/*.csv` after analysis.

CLI (`llm-island`):
- `llm-island run <config.yaml> [--seed N] [--condition NAME] [--dry-run]`
- `llm-island personas <config.yaml>` (generate & cache personas)
- `llm-island analyze <run_dir|experiment_dir>` → metrics CSVs + text summary
- `llm-island audit <run_dir>` → auditor report (markdown + JSON scores)
- `llm-island validate <config.yaml>` → schema check

Example configs shipped: `baseline.yaml`, `paper_job_loss.yaml`,
`paper_mugging.yaml`, `scarcity.yaml`, `rumour.yaml`, `exclusion.yaml`,
`leader_change.yaml`, `betrayal.yaml`, `mixed_models.yaml`, and a tiny
`smoke_mock.yaml` (6 agents, 2 days, mock model) used in tests.

## 6. Left to the builder
- Internal module layout, class names, prompt wording (prompts live in
  editable template files).
- Concurrency approach for LLM calls (asyncio/thread pool), retry/backoff.
- Exact mock-model behaviour, as long as it is deterministic per seed and
  exercises every code path (actions, conversations, tone, questionnaire
  parsing).
- Library choices beyond: pydantic (config), PyYAML, numpy/pandas, networkx,
  scipy (Sobol via `scipy.stats.qmc`), click (CLI), pytest. Provider SDKs
  (`anthropic`, `openai`) are optional extras.
- Default map details and default group/workplace generation.

## 7. Calls made by Claude (not explicitly decided by the user)
- Measurement layers (5.6), LLM auditor, and JSONL/CLI outputs were proposed
  by Claude and not explicitly re-confirmed; included because without them the
  sandbox cannot evaluate anything.
- Single-process runtime; target scale 20–50 agents per town in v1.
- Paraphrased/openly licensed questionnaire items rather than verbatim
  copyrighted instruments.

## 8. Builder-check resolutions (Claude's calls)

1. **Actions.** Each decision logic ends in a structured *intent* (JSON):
   `{kind, target?, destination?, resource?, amount?, text}` where `kind` ∈
   `move, talk, take, contribute, propose_rule, vote, complain, work, rest,
   other`, plus a free-text description. Intents with state effects (`move`,
   `take`, `contribute`, `propose_rule`, `vote`) are applied **deterministically**
   by the GM; the GM LLM only narrates the outcome for co-located observers
   (one narration call per location per tick, not per agent). `propose_rule`
   creates a pending rule on a resource (`max_take_per_agent_per_day: N`);
   members of the resource's scope vote at their next co-location; a simple
   majority of voters adopts it and the GM then **enforces** the cap (an
   over-cap `take` is refused and observed as refused). Secret takes are
   possible (`take` with `secret: true`) and are observable only by
   co-located agents — this is the substrate for `betrayal`.
2. **Conversations.** Per tick, per location with ≥ 2 agents, the
   ConversationDirector forms up to `max_conversations_per_location` (default 1)
   conversations of 2–`max_participants` (default 4) agents, preferring agents
   whose intent was `talk` (with their chosen target). Up to
   `max_turns` utterances (default 6); each speaker may end it. One LLM call
   per utterance; tone rating is a **single batched call per conversation**.
   A run-level `budget.max_llm_calls` (optional) stops the run cleanly with a
   logged reason. `--dry-run` estimates calls from the config.
3. **Group questionnaires.** Each agent rates **each group it belongs to**
   (household, workplace, each voluntary group) — usually 2–4 — on cohesion,
   belonging, intragroup trust; perceived social support is asked once per
   agent. Sociometric ratings cover the respondent's fellow group members
   plus their top-`k` (default 5) most familiar others, capped at
   `sociometric_max_targets` (default 10). All batched into one LLM call per
   agent per instrument administration.
4. **Paper fidelity.** *Aligned, not replicated*: same architecture, decision
   logics, constructs and shock types; our own prompts and paraphrased items.
   Acceptance check: on `paper_job_loss.yaml` with a real model, shocked
   agents' mean SWLS after the shock is lower than controls' (qualitative
   direction). With the mock model, the pipeline must run end-to-end and the
   mock is designed so shocks lower its scores, letting tests assert direction.
5. **Seeds and factors.** `persona_seed` (default 0) fixes personas, and they
   are **held constant across all factor cells** (cached), so conditions
   differ only in the manipulated factor. Each entry in `seeds` controls the
   simulation's randomness (movement, conversation formation, shock
   targeting, mock model). `factors` maps **dotted config paths** to value
   lists; `[*]` broadcasts over lists, e.g. `population.mix[*].logic:
   [minimal, rational, esa]`. Shorthand `logic`/`model` expand to those paths.
   Cells = Cartesian product; each cell × seed = one run.
6. **Rumours and attitudes.** The batched tone call also returns
   `mentions` (agent ids talked about) and `rumour_ids` (which seeded rumours,
   given as short claims in the prompt, the utterance repeats or
   references). `measurement.attitude_probes` is a list of
   `{id, question, scale: [lo, hi], schedule}` items; belief convergence =
   variance of answers over time, overall and within/between groups.
