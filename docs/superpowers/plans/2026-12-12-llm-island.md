# LLM Island Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A standalone Python package (`llm_island`) that simulates a town of LLM agents over days and measures group-level psychological dynamics under controlled shocks.

**Architecture:** A Game Master owns world state (clock, map, social structure, resources, relationship graph) and advances discrete ticks; agents (persona + associative memory + decision logic + per-agent LLM client) emit structured intents; conversations among co-located agents are tone-rated and update the relationship graph; scheduled out-of-world questionnaires are logged to JSONL; analysis and an LLM auditor run post hoc.

**Tech Stack:** Python ≥ 3.11, pydantic v2, PyYAML, numpy, pandas, networkx, scipy (`scipy.stats.qmc.Sobol`), click, pytest. Optional extras: `anthropic`, `openai`.

**Spec:** `docs/superpowers/specs/2026-12-12-llm-island-design.md`

## Global Constraints

- Package name `llm_island`, src layout (`src/llm_island/`), console script `llm-island`.
- Python ≥ 3.11; provider SDKs are optional extras `[anthropic]`, `[openai]`; core imports must not require them.
- Questionnaire answers are never written to agent memory.
- Agents observe only events at their current location, conversations they are in, messages addressed to them, and explicit public broadcasts.
- Same config + same seed + mock model ⇒ byte-identical `events.jsonl` and `measures.jsonl` (no wall-clock timestamps in those files; latency goes only to `llm_calls.jsonl`).
- Defaults: 120-minute ticks, 8 ticks/day starting 07:00; conversations `max_conversations_per_location=1`, `max_participants=4`, `max_turns=6`; sociometric `k=5`, `sociometric_max_targets=10`; `persona_seed=0`.
- Unparseable LLM output: retry up to 2 times, then log `{"type": "parse_failure", ...}` and fall back (intent → `rest`; questionnaire item → `null`); never crash a run.
- Shocks change the situation (observations, state); they never script agent behaviour.

## Review Focus

1. Malformed or non-JSON LLM output → retried, then logged parse failure with fallback; run continues (Task 2, Task 11 tests).
2. Bad config: unknown model profile, `mix` fractions not summing to 1 (±0.01), shock day > `days`, unknown factor path → `ConfigError` naming the field (Task 1 tests).
3. Intent referencing a nonexistent location/agent/resource, or `take` exceeding stock or an adopted cap → refused, observed as refused, no exception (Task 4, Task 11 tests).
4. `budget.max_llm_calls` reached mid-tick → run stops cleanly, files flushed, `run_end` event with `reason: "budget_exhausted"` (Task 11 test).
5. Degenerate social situations: lone agent at a location, empty group, all agents in one place, resource at zero → no crash, no conversation for lone agents (Task 8, Task 11 tests).

---

## File Structure

```
pyproject.toml
README.md
configs/                         example experiments (Task 14)
src/llm_island/
  __init__.py
  config.py                      pydantic schema, load_config, expand_conditions (T1)
  llm/base.py                    LLMClient protocol, LLMResponse, CallLog, complete_json (T2)
  llm/mock.py                    deterministic MockLLM (T2)
  llm/providers.py               AnthropicClient, OpenAICompatibleClient (T2)
  llm/registry.py                build_clients (T2)
  prompts/__init__.py            render(name, **vars) over prompts/*.txt (T2)
  prompts/*.txt                  prompt templates (added by the tasks that use them)
  world/clock.py, world/map.py, world/structure.py (T3)
  world/resources.py (T4)
  world/relationships.py (T5)
  agents/persona.py, agents/memory.py (T6)
  agents/intent.py, agents/logics.py, agents/agent.py (T7)
  sim/conversation.py, sim/tone.py (T8)
  measures/instruments.py, measures/data/*.yaml (T9)
  sim/shocks.py (T10)
  sim/logging.py, sim/game_master.py, sim/runner.py (T11)
  analysis/load.py, analysis/network.py, analysis/dynamics.py, analysis/summary.py (T12)
  audit/auditor.py, audit/rubric.yaml (T13)
  cli.py (T14)
tests/                           one test module per task, plus tests/conftest.py (smoke config fixture)
```

---

### Task 1: Package scaffold and experiment config

**Files:**
- Create: `pyproject.toml`, `src/llm_island/__init__.py`, `src/llm_island/config.py`, `tests/conftest.py`, `tests/test_config.py`, `tests/fixtures/smoke.yaml`

**Interfaces:**
- Produces:
  - `class ConfigError(ValueError)`
  - pydantic models: `ModelProfile(backend: Literal["anthropic","openai_compatible","mock"], model: str = "mock", base_url: str|None, api_key_env: str|None, temperature: float = 0.8, max_tokens: int = 600)`; `PopulationSlice(fraction: float, model: str, logic: Literal["minimal","rational","esa"])`; `PopulationConfig(size: int, persona_seed: int = 0, persona_cache: str|None, mix: list[PopulationSlice], personas: list[dict] = [])` (explicit personas fill the first slots); `StructureConfig(households: dict, workplaces: list[dict], groups: list[dict])`; `ResourceConfig(name, scope: Literal["household","workplace","group","town"], scope_id: str|None, quantity: float, regen_per_day: float, capacity: float|None)`; `ShockConfig(type: str, day: int, tick: int = 0, targets: dict = {}, params: dict = {})`; `AttitudeProbe(id, question, scale: tuple[int,int], schedule: str)`; `MeasurementConfig(individual: dict[str, str|list[int]], group: dict[str, str|list[int]], attitude_probes: list[AttitudeProbe], sociometric_k: int = 5, sociometric_max_targets: int = 10)`; `ConversationConfig(max_conversations_per_location=1, max_participants=4, max_turns=6)`; `Budget(max_llm_calls: int|None)`; `ExperimentConfig(name, seeds: list[int], days: int, ticks_per_day: int = 8, start_hour: int = 7, tick_minutes: int = 120, models: dict[str, ModelProfile], instrument_model: str, population, structure, resources, shocks, measurement, conversation, budget, rumours: list[dict] = [], factors: dict[str, list] = {})`
  - `load_config(path: str|Path) -> ExperimentConfig`
  - `Condition(name: str, config: ExperimentConfig, factor_values: dict[str, Any])` (dataclass)
  - `expand_conditions(cfg: ExperimentConfig) -> list[Condition]`
  - Schedule strings: `"daily"`, `"twice_daily"`, `"pre_post"` (day before first shock + last day), or an explicit list of days.

- [ ] **Step 1: Write failing tests** in `tests/test_config.py`:
  - `test_load_smoke_config` — loads `tests/fixtures/smoke.yaml` (6 agents, 2 days, one `mock` profile, mix `[{fraction: 0.5, logic: minimal}, {fraction: 0.5, logic: esa}]`); asserts `cfg.population.size == 6`, `cfg.ticks_per_day == 8`.
  - `test_fractions_must_sum_to_one` — mix 0.5 + 0.3 → `ConfigError` with `"fractions"` in message.
  - `test_unknown_model_profile` — slice `model: nope` → `ConfigError` mentioning `"nope"`.
  - `test_shock_day_out_of_range` — shock `day: 99`, `days: 2` → `ConfigError`.
  - `test_expand_factors_broadcast` — `factors: {"population.mix[*].logic": [minimal, esa]}` → 2 conditions; in the second every slice has `logic == "esa"`; names are `"logic=minimal"`, `"logic=esa"`.
  - `test_expand_factor_shorthand_and_product` — `factors: {logic: [minimal, rational], "days": [2, 3]}` → 4 conditions.
  - `test_unknown_factor_path` — `factors: {"population.nonexistent": [1]}` → `ConfigError`.
  - `test_no_factors_single_condition` — name `"default"`.
- [ ] **Step 2:** `pip install -e .[dev]` then `pytest tests/test_config.py -v` → FAIL (import error).
- [ ] **Step 3:** Implement `config.py`. Validation in `model_validator(mode="after")`. Factor expansion: deep-copy the dict form, set values by dotted path (`[*]` broadcasts over a list, `[i]` indexes), revalidate; shorthand `logic`→`population.mix[*].logic`, `model`→`population.mix[*].model`. `pyproject.toml` with hatchling, `[project.scripts] llm-island = "llm_island.cli:main"`, extras `dev = [pytest]`, `anthropic`, `openai`; include `*.txt`, `*.yaml` package data.
- [ ] **Step 4:** `pytest tests/test_config.py -v` → PASS.
- [ ] **Step 5:** Commit `"Add package scaffold and experiment config schema"`.

### Task 2: LLM layer (protocol, call log, JSON parsing, mock, providers)

**Files:**
- Create: `src/llm_island/llm/{__init__,base,mock,providers,registry}.py`, `src/llm_island/prompts/__init__.py`, `tests/test_llm.py`

**Interfaces:**
- Consumes: `ModelProfile`, `ExperimentConfig` (T1).
- Produces:
  - `@dataclass LLMResponse(text: str, model: str, input_tokens: int, output_tokens: int, latency_s: float)`
  - `class LLMClient(Protocol): name: str; def complete(self, prompt: str, *, system: str|None = None, purpose: str, agent_id: str|None = None, max_tokens: int|None = None) -> LLMResponse`
  - `class BudgetExhausted(RuntimeError)`
  - `class CallLog`: `__init__(path: Path|None, max_calls: int|None)`, `.count: int`, `wrap(client) -> LLMClient` (returned client logs `{purpose, agent_id, model, prompt, system, response, tokens, latency}` per call to `llm_calls.jsonl` and raises `BudgetExhausted` *before* the call when `count == max_calls`).
  - `complete_json(client, prompt, *, purpose, agent_id=None, required: Sequence[str] = (), retries: int = 2, system=None) -> dict|None` — extracts the first JSON object (strips ```json fences), checks required keys, re-prompts with a correction note on failure, returns `None` after retries.
  - `class MockLLM(name: str, seed: int)` — deterministic: output = f(seed, purpose, prompt). Recognised purposes and their JSON outputs: `"intent"` → `{kind, destination|target|resource|amount, text}` choosing among options listed in the prompt (lines starting `- option:`), `"utterance"` → `{"text", "end": bool}`, `"tone"` → `{"ratings": [...]}` one per numbered utterance, `"questionnaire"` → `{"answers": {item_id: int}}` within the scale stated in the prompt, `"persona_worldview"`, `"persona_memories"`, `"narration"`, `"reflection"`, `"appraisal"`, `"audit"`, plus any other purpose → `{"text": ...}`. **Negativity rule:** count occurrences of the words in `NEGATIVE_CUES = ("terminated", "fired", "laid off", "stolen", "mugged", "scarce", "shortage", "betray", "excluded", "removed from", "hostile", "blame")` in the prompt; questionnaire answers for positively keyed items shift down by `min(cues, 3)` (clamped), negatively keyed items shift up. Tone ratings on utterances containing a cue get valence −1.
  - `AnthropicClient(profile)`, `OpenAICompatibleClient(profile)` — lazy-import SDKs; key from `profile.api_key_env` (defaults `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`); retry with exponential backoff on rate limit / 5xx (3 attempts).
  - `build_clients(cfg: ExperimentConfig, seed: int, call_log: CallLog) -> dict[str, LLMClient]` — one wrapped client per profile name; mock seeded with `hash((seed, name))` via a stable hash (`zlib.crc32`).
  - `prompts.render(name: str, **vars) -> str` — `string.Template.substitute` over `prompts/<name>.txt`.

- [ ] **Step 1: Write failing tests** in `tests/test_llm.py`:
  - `test_complete_json_parses_fenced` — fake client returning ```` ```json {"a":1}``` ```` → `{"a": 1}`.
  - `test_complete_json_retries_then_none` — fake client always returning `"nope"` → `None`, called 3 times.
  - `test_complete_json_missing_required_retries` — first `{"x":1}`, then `{"kind":"rest"}` with `required=["kind"]` → returns second.
  - `test_mock_deterministic` — two `MockLLM("m", 1)` give identical text for the same prompt/purpose; seed 2 differs for at least one of 5 prompts.
  - `test_mock_questionnaire_in_scale_and_negativity` — prompt listing items `swls_1..5` with "scale 1-7" and "positively keyed"; all answers in 1..7; the same prompt plus "You were terminated." yields a strictly lower sum.
  - `test_mock_intent_picks_listed_option`.
  - `test_call_log_budget` — `max_calls=2`; third `complete` raises `BudgetExhausted`; log file has 2 lines.
  - `test_providers_import_without_sdk` — `import llm_island.llm.providers` succeeds with no SDK installed (constructing raises `ImportError` with an install hint).
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `"Add LLM client layer with deterministic mock"`.

### Task 3: Clock, map, social structure

**Files:**
- Create: `src/llm_island/world/{__init__,clock,map,structure}.py`, `tests/test_world.py`

**Interfaces:**
- Produces:
  - `Clock(ticks_per_day: int, start_hour: int, tick_minutes: int)`: `day(tick) -> int` (1-based), `tick_of_day(tick) -> int` (0-based), `time_str(tick) -> str` (`"Day 2, 09:00"`), `tick_for(day, tick_of_day) -> int`.
  - `Location(id: str, name: str, kind: Literal["home","workplace","civic","commercial","group_venue"], capacity: int|None, description: str)`; `TownMap(locations: dict[str, Location])` with `get(id)`, `ids_of_kind(kind)`, `add(loc)`.
  - `default_island_map() -> TownMap` — civic: `town_square`, `community_centre`, `clinic`, `place_of_worship`, `park`; commercial: `cafe`, `market`; workplaces and homes are added by `build_structure`.
  - `Household(id, member_ids, home_id)`; `Workplace(id, name, member_ids, leader_id, location_id, workdays: list[int])` (days of week 0–6, default Mon–Fri with day 1 = Monday); `Group(id, name, kind, member_ids, leader_id, venue_id, meeting_days: list[int], meeting_tick: int, norms: str)`.
  - `SocialStructure(households, workplaces, groups)`: `groups_of(agent_id) -> list[tuple[str, str]]` (returns `(scope_kind, scope_id)` for household, workplace and each group), `members(scope_kind, scope_id) -> list[str]`, `remove_member(scope_kind, scope_id, agent_id)`, `set_leader(scope_kind, scope_id, agent_id)`.
  - `build_structure(cfg: StructureConfig, agent_ids: list[str], town: TownMap, rng: np.random.Generator) -> SocialStructure` — households sized within `households.size_range` (default `[1,4]`), each with a home location added to `town`; each `workplaces` entry `{name, size|fraction, leader?}` gets members (agents unassigned after workplaces are unemployed); each `groups` entry `{name, kind, size|fraction|members, venue, meeting_days, meeting_tick, norms, leader?}`. If `workplaces`/`groups` are empty, generate defaults: 3 workplaces covering ~80% of agents, 2 groups (≈40% each, overlapping allowed).

- [ ] **Step 1: Write failing tests** — `test_clock_mapping` (tick 9 with 8/day → day 2, `"Day 2, 09:00"`), `test_build_structure_assigns_everyone_a_household`, `test_households_respect_size_range`, `test_structure_deterministic_with_seed`, `test_groups_of_lists_all_memberships`, `test_explicit_group_members_honoured` (`members: [a0, a1]`), `test_remove_member`.
- [ ] **Step 2–4:** Run → FAIL; implement; run → PASS.
- [ ] **Step 5:** Commit `"Add clock, town map and social structure"`.

### Task 4: Shared resources and rules

**Files:**
- Create: `src/llm_island/world/resources.py`, `tests/test_resources.py`

**Interfaces:**
- Consumes: `ResourceConfig` (T1), `SocialStructure.members` (T3).
- Produces:
  - `@dataclass Outcome(ok: bool, reason: str, amount: float = 0.0)`
  - `Rule(id, resource, max_take_per_agent_per_day: float, proposer_id, votes: dict[str, bool], status: Literal["pending","adopted","rejected"])`
  - `ResourceSystem(configs, structure)`: `state(name) -> dict`, `eligible(agent_id, name) -> bool` (agent is in the resource's scope; town scope = everyone), `take(agent_id, name, amount, day, secret=False) -> Outcome` (refused reasons: `"not_eligible"`, `"unknown_resource"`, `"insufficient"` — partial take is *not* allowed, `"over_cap"`), `contribute(agent_id, name, amount) -> Outcome`, `propose_rule(agent_id, name, cap) -> Rule`, `vote(agent_id, rule_id, yes) -> Outcome`, `resolve_rules(present_ids: set[str]) -> list[Rule]` (a pending rule resolves once ≥ half of the scope's members have voted: adopted iff yes > no), `regenerate()` (daily: `quantity = min(capacity, quantity + regen_per_day)`), `set_param(name, **kw)` (used by shocks), `ledger: list[dict]` (every take/contribute with `secret` flag).

- [ ] **Step 1: Write failing tests** — `test_take_and_insufficient`, `test_not_eligible_outside_scope`, `test_unknown_resource_refused`, `test_rule_adoption_and_cap_enforced` (3 members, 2 yes → adopted; take above cap refused `"over_cap"`, cap resets next day), `test_rule_rejected_on_majority_no`, `test_regenerate_respects_capacity`, `test_zero_quantity_take_refused`, `test_secret_take_recorded_in_ledger`.
- [ ] **Step 2–4:** Run → FAIL; implement; run → PASS.
- [ ] **Step 5:** Commit `"Add shared resource system with voting and enforced caps"`.

### Task 5: Relationship graph

**Files:**
- Create: `src/llm_island/world/relationships.py`, `tests/test_relationships.py`

**Interfaces:**
- Consumes: `SocialStructure` (T3), persona traits dict (T6 shape: `dict[str, float]`, keys include `agreeableness`, `extraversion`, `social_trust`, values in [−1, 1]).
- Produces:
  - `RelationshipGraph(agent_ids)` wrapping `networkx.DiGraph`; edge attrs `affinity ∈ [−1,1]`, `trust ∈ [0,1]`, `familiarity: int`, `last_tick: int`.
  - `init_from_structure(structure, traits: dict[str, dict[str,float]], rng)` — base affinity/trust: household 0.5/0.7, same workplace 0.2/0.5, same group 0.2/0.5 (max over shared scopes), strangers no edge; plus `0.1 * mean(agreeableness_i, agreeableness_j)` and small noise `N(0, 0.05)`.
  - `get(i, j) -> dict` (defaults `affinity 0, trust 0.3, familiarity 0` if absent).
  - `update_from_tone(speaker, listeners: list[str], valence: float, flags: dict, tick: int)` — for each listener: `affinity(listener→speaker) += 0.08 * valence`, `trust(listener→speaker) += 0.04 * valence` (support_offer +0.05 trust), familiarity += 1; clamped. If `flags["blame"]` or `flags["gossip_about"]` names target `t` with valence < 0: `affinity(listener→t) -= 0.04`.
  - `snapshot() -> dict` (node-link JSON, deterministic ordering), `from_snapshot(d) -> RelationshipGraph`, `familiar_to(i, k) -> list[str]` (top-k by familiarity then affinity, ties by id).

- [ ] **Step 1: Write failing tests** — `test_init_household_stronger_than_workplace`, `test_hostile_utterance_lowers_listener_affinity`, `test_blame_lowers_affinity_to_target`, `test_values_clamped` (100 hostile updates → affinity == −1), `test_snapshot_roundtrip`, `test_familiar_to_order`.
- [ ] **Step 2–4:** Run → FAIL; implement; run → PASS.
- [ ] **Step 5:** Commit `"Add dynamic relationship graph"`.

### Task 6: Personas and associative memory

**Files:**
- Create: `src/llm_island/agents/{__init__,persona,memory}.py`, `src/llm_island/prompts/{persona_worldview,persona_memories}.txt`, `src/llm_island/agents/data/names.yaml`, `tests/test_persona_memory.py`

**Interfaces:**
- Consumes: `complete_json`, `LLMClient` (T2), `PopulationConfig` (T1).
- Produces:
  - `TRAIT_AXES = ("openness","conscientiousness","extraversion","agreeableness","neuroticism","locus_of_control","social_trust","religiosity","technology_stance","community_orientation")`
  - `sample_traits(n: int, seed: int) -> np.ndarray` — shape `(n, 10)`, scrambled Sobol (`qmc.Sobol(d=10, scramble=True, seed=seed)`, `random(n)`), mapped to [−1, 1].
  - `@dataclass Persona(id, name, age, traits: dict[str,float], worldview: str, reaction_style: str, formative_memories: list[str], occupation: str = "", extra: dict = {})`, `to_dict`/`from_dict`.
  - `generate_personas(pop: PopulationConfig, client: LLMClient, rng) -> list[Persona]` — ids `a00, a01, …`; explicit `pop.personas` entries fill the first slots (missing fields generated); names/ages from `names.yaml` via rng; worldview (`purpose="persona_worldview"`) and 3–5 formative memories (`purpose="persona_memories"`) via LLM.
  - `load_or_generate_personas(pop, client, rng, cache_path: Path|None, generator_model="") -> list[Persona]` — reuses the cache only if its `cache_key(pop, generator_model)` matches: `size`, `persona_seed`, a sha256 of the planted `population.personas` (canonical JSON) and the generating profile's sampling settings, so editing a planted persona or the generator regenerates the population.
  - `MemoryEntry(tick: int, text: str, importance: float, kind: str)`; `AssociativeMemory`: `add(tick, text, importance=0.5, kind="observation")`, `retrieve(query: str, k: int, now_tick: int) -> list[MemoryEntry]` — score = `0.4*recency + 0.3*importance + 0.3*relevance`, recency = `0.97 ** (now_tick - tick)`, relevance = token-set Jaccard (lowercase, alphanumerics, stopwords removed); ties by tick descending. `recent(n)`; `all()`.

- [ ] **Step 1: Write failing tests** — `test_sample_traits_shape_range_and_seeded`, `test_generate_personas_with_mock` (6 personas, unique ids, worldview non-empty), `test_explicit_persona_fills_first_slot` (`{name: "Mara Voss", traits: {agreeableness: -0.9}}` → `a00` has that name and trait), `test_persona_cache_reused` (second call doesn't call the LLM: counting fake client), `test_memory_retrieve_prefers_relevant_and_recent`.
- [ ] **Step 2–4:** Run → FAIL; implement; run → PASS.
- [ ] **Step 5:** Commit `"Add persona pipeline and associative memory"`.

### Task 7: Intents, decision logics, agent

**Files:**
- Create: `src/llm_island/agents/{intent,logics,agent}.py`, `src/llm_island/prompts/{intent_minimal,rational_assess,rational_options,intent_rational,esa_appraisal,esa_self,esa_situation,intent_esa,reflection}.txt`, `tests/test_logics.py`

**Interfaces:**
- Consumes: `Persona`, `AssociativeMemory` (T6), `complete_json` (T2).
- Produces:
  - `INTENT_KINDS = ("move","talk","take","contribute","propose_rule","vote","complain","work","rest","other")`; pydantic `Intent(kind, text: str = "", destination: str|None, target: str|None, resource: str|None, amount: float|None, rule_id: str|None, vote: bool|None, cap: float|None, secret: bool = False)`; `Intent.rest(reason) -> Intent`.
  - `@dataclass DecisionContext(time_str: str, location_id: str, location_desc: str, present: list[tuple[str,str]] (id, name), observations: list[str], options: list[str] (rendered as "- option: ..." lines: valid destinations, people present, resources eligible with quantities, pending rules), groups_desc: str)`
  - `class DecisionLogic(ABC)`: `name: str`; `decide(agent: Agent, ctx: DecisionContext) -> Intent`; `end_of_day(agent, day: int, tick: int) -> None` (default no-op).
  - `MinimalLogic(window=3)` — one call `purpose="intent"`; uses persona + last `window` observations only.
  - `RationalLogic` — calls: `purpose="appraisal"` (situation assessment) → `purpose="options"` → `purpose="intent"` (utility selection).
  - `ESALogic` — calls: `appraisal` (emotion experience → `{"emotion": str, "valence": float, "arousal": float}`, stored on `agent.affect`), `self_perception`, `situation_perception`, `intent` (appropriateness); `end_of_day` writes a `reflection` (`purpose="reflection"`) into memory with importance 0.8, kind `"reflection"`.
  - `make_logic(name: str) -> DecisionLogic`.
  - `Agent(persona, memory, logic, client, model_name: str)`, attrs `id`, `location_id`, `affect: dict|None`, `employed: bool = True`, `possessions: set[str] = {"phone"}`; `observe(tick, text, importance=0.5)` (adds to memory and to `self.pending_observations`); `decide(ctx) -> Intent` (invalid JSON → `Intent.rest("parse_failure")` and sets `self.last_parse_failure = True`); `describe() -> str` (persona summary used in prompts).

- [ ] **Step 1: Write failing tests** — `test_each_logic_returns_valid_intent_with_mock` (parametrised over three logics), `test_minimal_uses_only_window` (fake client captures prompt: the 4th-most-recent observation text absent), `test_rational_makes_three_calls`, `test_esa_sets_affect_and_writes_reflection`, `test_parse_failure_falls_back_to_rest` (client always returns garbage).
- [ ] **Step 2–4:** Run → FAIL; implement; run → PASS.
- [ ] **Step 5:** Commit `"Add decision logics (minimal, rational, ESA) and agent"`.

### Task 8: Conversations and tone rating

**Files:**
- Create: `src/llm_island/sim/{__init__,conversation,tone}.py`, `src/llm_island/prompts/{utterance,tone}.txt`, `tests/test_conversation.py`

**Interfaces:**
- Consumes: `Agent`, `Intent` (T7), `RelationshipGraph` (T5), `ConversationConfig` (T1), `complete_json` (T2).
- Produces:
  - `@dataclass Utterance(speaker_id: str, text: str, turn: int)`; `@dataclass Conversation(id: str, tick: int, location_id: str, participant_ids: list[str], utterances: list[Utterance], ended_by: str|None)`
  - `form_conversations(location_agents: dict[str, list[Agent]], intents: dict[str, Intent], graph, cfg: ConversationConfig, rng) -> list[list[Agent]]` — per location with ≥ 2 agents: start from a `talk` intent whose target is present (initiator + target), else the highest-affinity present pair; add up to `max_participants` agents who chose `talk` at that location; at most `max_conversations_per_location`. Lone agents never converse.
  - `run_conversation(participants: list[Agent], tick, location, cfg, rng, context_line: str) -> Conversation` — round-robin speakers starting with initiator; each utterance `purpose="utterance"` returns `{"text", "end"}`; stop on `end` or `max_turns`. After it ends, every participant `observe`s a summary line (`"You talked with X and Y: <first 200 chars>"`) with importance 0.6.
  - `@dataclass ToneRating(turn: int, speaker_id: str, label: Literal["warm","supportive","neutral","dismissive","hostile"], valence: int (-2..2), blame: str|None, gossip_about: str|None, exclusion: bool, support_offer: bool, mentions: list[str], rumour_ids: list[str])`
  - `rate_conversation(client, conv: Conversation, names: dict[str,str], rumours: list[dict]) -> tuple[list[ToneRating], bool]` — one `purpose="tone"` call for the whole conversation; returns `(ratings, ok)`; unparseable → all-neutral ratings (valence 0) and `ok=False` (caller logs a `parse_failure`).

- [ ] **Step 1: Write failing tests** — `test_lone_agent_no_conversation`, `test_talk_target_forms_pair`, `test_max_participants_respected`, `test_conversation_stops_at_max_turns`, `test_participants_observe_summary`, `test_tone_one_call_per_conversation_and_parsed` (counting fake client), `test_tone_parse_failure_neutral`.
- [ ] **Step 2–4:** Run → FAIL; implement; run → PASS.
- [ ] **Step 5:** Commit `"Add conversation director and batched tone rating"`.

### Task 9: Instruments and administration

**Files:**
- Create: `src/llm_island/measures/{__init__,instruments}.py`, `src/llm_island/measures/data/{swls,ghq12,esm_affect,bfi2s,mems,cohesion,belonging,intragroup_trust,perceived_support,sociometric}.yaml`, `src/llm_island/prompts/questionnaire.txt`, `tests/test_instruments.py`

**Interfaces:**
- Consumes: `Agent` (T7), `SocialStructure` (T3), `RelationshipGraph.familiar_to` (T5), `complete_json` (T2), `MeasurementConfig` (T1).
- Produces:
  - Item file schema: `{id, name, construct, source, scale: [lo, hi], anchors: {lo: str, hi: str}, level: individual|group|dyadic, items: [{id, text, keyed: "+"|"-", subscale?}]}`. Group instruments use `$group` in item text; sociometric uses `$target`. `source` cites the original instrument; items are paraphrased. ESM affect covers 9 dimensions (anger, disgust, fear, anxiety, sadness, desire, relaxation, happiness, loneliness), ≥ 2 items each. BFI-2-S (30 items) is the default Big Five form.
  - `Instrument.load(name) -> Instrument`; `Instrument.score(answers: dict[str, int|None]) -> dict[str, float|None]` — reverse-keys `-` items (`lo + hi - x`), returns `total` mean and per-subscale means; any `None` excluded; all `None` → `None`.
  - `administer(agent, instrument, *, tick, client, group: tuple[str,str,str]|None = None, targets: list[tuple[str,str]]|None = None) -> dict` — one `purpose="questionnaire"` call; prompt includes persona, top-5 retrieved memories, and **explicitly frames the question as an out-of-world survey**; returns the record `{type: "measure", instrument, agent_id, tick, day, group_scope?, group_id?, target_id?, answers, scores}`. Never calls `agent.memory.add`.
  - `due_instruments(cfg: MeasurementConfig, day: int, tick_of_day: int, ticks_per_day: int, first_shock_day: int|None, last_day: int) -> list[str]` — `daily` → last tick of day; `twice_daily` → ticks `ticks_per_day//2 - 1` and last; `pre_post` → last tick of `first_shock_day - 1` and of `last_day`; list → last tick of listed days.
  - `administer_attitude_probe(agent, probe, tick, client) -> dict`.

- [ ] **Step 1: Write failing tests** — `test_all_item_files_load_and_valid` (scale lo < hi; ids unique), `test_reverse_scoring` (SWLS-like `+` items; a `-` item 1→7 on a 1–7 scale), `test_administer_does_not_touch_memory` (memory length unchanged), `test_group_item_mentions_group_name`, `test_sociometric_targets_capped` (max_targets=10), `test_due_instruments_schedules` (daily/twice_daily/pre_post/list), `test_mock_scores_drop_with_negative_memory`.
- [ ] **Step 2–4:** Run → FAIL; implement; run → PASS.
- [ ] **Step 5:** Commit `"Add psychometric and group instruments"`.

### Task 10: Shocks

**Files:**
- Create: `src/llm_island/sim/shocks.py`, `src/llm_island/sim/world_state.py`, `tests/test_shocks.py`; Modify: `src/llm_island/config.py` (`KNOWN_SHOCKS` check)

**Interfaces:**
- Consumes: `World` (defined in T11 as a plain dataclass in `sim/game_master.py` — to avoid a cycle, define `@dataclass World(clock, town, structure, resources, graph, agents: dict[str, Agent], rumours: list[dict], rng)` in `src/llm_island/sim/world_state.py` in this task), `ShockConfig` (T1).
- Produces:
  - `select_targets(world, targets: dict, rng) -> list[str]` — keys: `fraction` (of population or of `scope`), `scope: {kind, id}`, `agents: [ids]`, `exclude: [ids]`; sorted output; deterministic per rng.
  - `apply_shock(world, shock: ShockConfig, tick: int, rng) -> dict` — returns the logged event `{type: "shock", shock_type, tick, targets, controls, details}`. Handlers (registry `SHOCKS: dict[str, Callable]`):
    - `job_loss`: targets with `employed`; set `employed=False`, remove from their workplace, observe (importance 0.9) a termination notice (`params.reason`, default automation).
    - `mugging`: remove `"phone"` from possessions; observe (0.9) the theft.
    - `resource_scarcity`: `resources.set_param(params.resource, quantity=…, regen_per_day=…)`; all eligible agents observe (0.7) the shortage when next at a location in scope (immediate notice to all eligible).
    - `rumour`: appends `{id, claim, about}` to `world.rumours`; seeds memory (0.7) in targets only.
    - `exclusion`: `params.agent` removed from `params.scope`; targets (remaining members, default all) and the excluded agent observe the decision text.
    - `leader_change`: `structure.set_leader`; members observe; `params.agent` may reference a planted persona.
    - `betrayal`: `params.agent` performs a secret take of up to `params.amount` from `params.resource` via `ResourceSystem.take(..., secret=True, force=True)`: `force` skips the eligibility check and any adopted cap (never below zero), and the ledger entry records `secret: true, forced: true`; the shock's `details` record `requested`, `taken` and `ok`; targets (observers) learn of it (0.85) only if something was taken.
    - `custom`: `params.text` observed by targets; optional `params.effects` list of `{op: set_param|remove_member|set_leader, ...}`.
  - Unknown shock type → `ConfigError` at config validation (add the check to T1's validator via `KNOWN_SHOCKS` constant in `config.py`).

- [ ] **Step 1: Write failing tests** — one per built-in type asserting the state change and that only targets got the observation (e.g. `test_rumour_seeds_only_targets`), `test_select_targets_fraction_deterministic`, `test_controls_are_complement`.
- [ ] **Step 2–4:** Run → FAIL; implement; run → PASS.
- [ ] **Step 5:** Commit `"Add shock library"`.

### Task 11: Game Master, run logging, experiment runner

**Files:**
- Create: `src/llm_island/sim/{logging,game_master,runner}.py`, `src/llm_island/prompts/narration.txt`, `tests/test_runner.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `RunLogger(run_dir: Path)`: `event(dict)` → `events.jsonl`; `measure(dict)` → `measures.jsonl`; `tone(dict)` → `tone.jsonl`; `resource(dict)` → `resources.jsonl`; `graph_snapshot(day, dict)` → `graph/day_{day:02d}.json`; `close()`. JSON written with `sort_keys=True`.
  - `GameMaster(world, cfg: ExperimentConfig, clients: dict[str, LLMClient], logger, rng)`; `step(tick)` performs, in order: (1) daily regenerate at tick-of-day 0; (2) shocks due this tick; (3) default movement (night/first tick → home; workday ticks 1–4 → workplace if employed; group meeting tick on meeting days → venue) then build `DecisionContext` per agent and collect intents (agents in id order); (4) apply intents deterministically (`move` overrides default for the next tick; `take`/`contribute`/`propose_rule`/`vote` via `ResourceSystem`; invalid references → refused, observed as refused, logged `{"type":"action","ok":false,"reason":...}`); (5) one narration call per occupied location (`purpose="narration"`, instrument client) observed by co-located agents only; (6) conversations → tone → `graph.update_from_tone` → resolve pending rules among present voters; (7) due measurements; (8) at last tick of day: `logic.end_of_day`, graph snapshot.
  - `run_single(cfg: ExperimentConfig, condition_name: str, seed: int, out_dir: Path) -> Path` — builds call log, clients, personas (generated by the instrument profile through a separate, unbudgeted `llm_calls_personas.jsonl` call log, so a warm or cold cache leaves the simulation's budget unchanged; cache shared across conditions: `<out_dir>/<experiment>/personas.json` unless `population.persona_cache` set), structure, graph, resources, agents (slice assignment: personas ordered by id, slices allocated by `min(left, round(fraction*size))` (fractions in [0, 1], so no slice goes negative) with the remainder to the last slice, then shuffled with `persona_seed` rng so slices are trait-balanced); writes `config.resolved.yaml`, `personas.json`, `assignment.json` (`agent_id → {model, logic, slice}`); loops ticks; catches `BudgetExhausted` → logs `{"type":"run_end","reason":"budget_exhausted"}`; otherwise `reason: "completed"`; always closes logger. Returns run dir `<out_dir>/<experiment>/<condition>/seed_<n>`.
  - `run_experiment(cfg, out_dir, *, seeds: list[int]|None = None, conditions: list[str]|None = None) -> list[Path]`.
  - `estimate_calls(cfg) -> dict` (rough upper bound per category for `--dry-run`).

- [ ] **Step 1: Write failing tests** — `test_smoke_run_end_to_end` (smoke config: files exist, `run_end` reason `completed`, ≥ 1 conversation, measures present), `test_deterministic_with_mock` (two runs → identical `events.jsonl` and `measures.jsonl` bytes), `test_no_cross_location_leak` (place two agents in different locations for a tick; the narration text of location A never appears in B-agent memory), `test_measures_not_in_memory` (no memory entry contains `"survey"`/questionnaire marker), `test_budget_exhausted_stops_cleanly` (`max_llm_calls: 30`), `test_invalid_intent_refused` (inject an agent whose logic returns `move` to `"atlantis"`), `test_job_loss_lowers_shocked_swls_vs_controls_mock` (smoke + job_loss day 2, fraction 0.5: mean SWLS of targets on day 2 < controls), `test_all_agents_one_location_no_crash`.
- [ ] **Step 2–4:** Run → FAIL; implement; run → PASS.
- [ ] **Step 5:** Commit `"Add game master and experiment runner"`.

### Task 12: Analysis metrics

**Files:**
- Create: `src/llm_island/analysis/{__init__,load,network,dynamics,summary}.py`, `tests/test_analysis.py`

**Interfaces:**
- Consumes: run directory layout (T11).
- Produces:
  - `load_run(run_dir) -> RunData` with pandas frames `events`, `measures` (one row per instrument score: `agent_id, day, tick, instrument, scope, group_id, target_id, score_name, value`), `tone`, `resources`, `assignment`, and `graphs: dict[int, nx.DiGraph]`, `shock_targets: set[str]`.
  - `network_metrics(g: nx.DiGraph, structure_groups: dict[str, list[str]]) -> dict` — `density`, `mean_weighted_degree` (positive-affinity weights), `clustering` (undirected, positive edges), `modularity` + `n_communities` (greedy modularity on positive-affinity undirected graph), `within_between_affinity_ratio` (per structure groups), `isolates` (no positive edges), `reciprocity`.
  - `blame_concentration(tone_df) -> dict` — per-agent negative/blame in-counts and their Gini; `gini(values) -> float`.
  - `ostracism_index(events_df, day_split: int) -> DataFrame` — per agent incoming conversation count before vs after, ratio.
  - `emotional_contagion(measures_df, tone_df, n_perm=200, seed=0) -> dict` — lagged correlation of agent affect (ESM total or negative affect) at day d+1 with mean partner affect at day d vs permutation null; returns `{r, null_mean, p}`.
  - `rumour_reach(tone_df, events_df) -> DataFrame` (per rumour per day cumulative distinct agents who mentioned or heard it).
  - `belief_convergence(measures_df) -> DataFrame` (per probe per day: variance overall, mean within-group variance, between-group variance).
  - `conflict_support_rates(tone_df) -> DataFrame` (per day per scope: hostile, supportive rate; dyadic hostility lag-1 autocorrelation).
  - `resource_behaviour(resources_df) -> DataFrame` (per agent: taken, contributed, free-rider index = taken/(taken+contributed), secret takes).
  - `psychometric_trajectories(measures_df, shock_targets) -> DataFrame` (per day × instrument × condition group shocked/control: mean, sd, n).
  - `summarize_run(run_dir) -> dict` writing `metrics/*.csv` + `metrics/summary.json`; `summarize_experiment(exp_dir) -> pd.DataFrame` aggregating across conditions/seeds into `summary.csv`.

- [ ] **Step 1: Write failing tests** with small hand-built frames/graphs: `test_gini_known_values` (`[1,1,1,1]`→0, `[0,0,0,4]`→0.75), `test_modularity_two_cliques` (two positive cliques joined by a negative edge → `n_communities == 2`), `test_within_between_ratio`, `test_contagion_detects_planted_coupling` (synthetic data where partner affect drives next-day affect → p < 0.05), `test_free_rider_index`, `test_summarize_run_on_smoke_output` (uses T11 smoke run fixture; writes `metrics/summary.json`).
- [ ] **Step 2–4:** Run → FAIL; implement; run → PASS.
- [ ] **Step 5:** Commit `"Add group-dynamics analysis metrics"`.

### Task 13: LLM auditor

**Files:**
- Create: `src/llm_island/audit/{__init__,auditor}.py`, `src/llm_island/audit/rubric.yaml`, `src/llm_island/prompts/audit.txt`, `tests/test_audit.py`

**Interfaces:**
- Consumes: `load_run` (T12), `complete_json` (T2).
- Produces:
  - `rubric.yaml`: 12 paper dimensions (Appropriateness, Social Emergence, Thickness, Ordinariness, Deviance Calibration, Narrative Coherence, Temporal Coherence, Agent Distinctiveness, Conversation Quality, Memory Quality, LLM Groundedness, Game Master Quality) + 7 group dimensions (Cohesion, Mutual Support, Conflict Escalation, Scapegoating/Ostracism, Polarization, Conformity/Groupthink, Recovery/Resilience), each `{id, name, description, anchors: {0, 50, 100}}`; bands `Inhabited ≥75, Legible 55–74, Performed 35–54, Degenerate <35` for the paper composite (equal weights).
  - `build_excerpt(run: RunData, agent_ids: list[str]|None, max_chars: int = 60000) -> str` — chronological conversations, actions, shocks, reflections; each line prefixed with a stable reference `[E<line>]`.
  - `audit_run(run_dir, client, *, sample_agents: int = 10, seed: int = 0) -> dict` — one call per dimension group (paper set, group set); each score requires `citations: [ref, ...]` whose refs exist in the excerpt, else the dimension is `"INCOMPLETE"`; writes `audit/report.json` and `audit/report.md`.

- [ ] **Step 1: Write failing tests** — `test_rubric_has_19_dimensions`, `test_uncited_score_marked_incomplete` (fake client returns a score with no/invalid citations), `test_band_assignment`, `test_audit_on_smoke_run_with_mock` (writes both files).
- [ ] **Step 2–4:** Run → FAIL; implement; run → PASS.
- [ ] **Step 5:** Commit `"Add rubric-based LLM auditor"`.

### Task 14: CLI, example experiments, README

**Files:**
- Create: `src/llm_island/cli.py`, `configs/{smoke_mock,baseline,paper_job_loss,paper_mugging,scarcity,rumour,exclusion,leader_change,betrayal,mixed_models}.yaml`, `tests/test_cli.py`; Modify: `README.md`

**Interfaces:**
- Consumes: `load_config`, `expand_conditions` (T1), `run_experiment`, `estimate_calls` (T11), `summarize_run`/`summarize_experiment` (T12), `audit_run` (T13), `load_or_generate_personas` (T6).
- Produces: click group `main` with `run CONFIG [--out runs] [--seed N]... [--condition NAME]... [--dry-run]`, `personas CONFIG [--out runs]`, `analyze PATH`, `audit RUN_DIR [--model PROFILE]`, `validate CONFIG`. Exit code 2 with the `ConfigError` message on invalid config.
- Example configs: real-model configs use `anthropic` profiles (`claude-sonnet-5-5` agents, `claude-haiku-5-5` instruments) and show an `openai_compatible` profile for local Gemma/Qwen; 20 agents, 10–12 days, shock on day 5–6 at fraction 0.5; `mixed_models.yaml` mixes two profiles 50/50 with `factors: {logic: [minimal, rational, esa]}`. `smoke_mock.yaml` = 6 agents, 2 days, mock only.
- README: what it is and its relation to arXiv:2612.16981; quickstart (`pip install -e .[anthropic]`, `llm-island run configs/smoke_mock.yaml`, `analyze`, `audit`); config reference; shock reference; measures reference; output file reference; caveats (synthetic psychology, paraphrased instruments, cost estimate via `--dry-run`).

- [ ] **Step 1: Write failing tests** — `test_validate_all_example_configs` (each loads), `test_cli_run_smoke_then_analyze_then_audit` (CliRunner, tmp dir, exit 0, `summary.json` and `audit/report.md` exist), `test_cli_validate_bad_config_exit_2`, `test_dry_run_prints_estimate_no_files`.
- [ ] **Step 2–4:** Run → FAIL; implement; run → PASS.
- [ ] **Step 5:** Run the full suite `pytest -q` → all pass. Commit `"Add CLI, example experiments and README"`.
