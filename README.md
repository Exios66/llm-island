# LLM Island

A Python sandbox in which LLM agents live in a simulated island town, so researchers can study
**group** psychological dynamics: the supportive side (cohesion, mutual support, recovery) and
the breakdowns (conflict escalation, scapegoating, ostracism, polarization, negative contagion).

It is modelled on *Concordia Island: A Sandbox World for Evaluating Psychology with Generative
Agents* (Cross, Chan, Paglieri, Eoff, Somandepalli, Bales, Franklin, Cunningham, Vezhnevets, Leibo;
Google DeepMind; [arXiv:2612.16981](https://arxiv.org/abs/2612.16981)), but is a standalone package, not a
fork or a client of Concordia. It keeps the paper's core: a game master that owns world state,
2-hour ticks, observations filtered by co-location, the persona pipeline (Sobol trait sampling,
LLM worldview and formative memories), Minimal / Rational / ESA decision logics, and the SWLS,
GHQ-12, ESM affect, BFI-2 and MEMS instruments.

## Why group-level

The paper evaluates individual agents. Many questions about generative agents are about what
happens *between* them: does a shock to some members spread to the rest, who gets blamed when a
shared resource runs short, does a rumour travel along friendships, what happens to someone a club
decides to exclude. So here the group is the unit of analysis. On top of the paper's core the
package adds:

- households, workplaces and voluntary groups (with leaders, meeting schedules and norms);
- a dynamic directed relationship graph (affinity, trust, familiarity) updated from LLM-rated
  conversation tone, snapshotted daily;
- shared resources with regrowth and member-voted per-person caps;
- group shocks (scarcity, rumour, exclusion, leader change, betrayal) next to the paper's job loss
  and mugging, with shocked vs control cohorts logged;
- group questionnaires (cohesion, belonging, intragroup trust, perceived support, sociometric ratings);
- network and dynamics metrics computed from the logs, and a rubric-based LLM auditor.

## Install

Python 3.11 or newer.

```bash
pip install -e '.[dev]'              # core + pytest; enough for the mock backend
pip install -e '.[anthropic]'        # adds the Anthropic SDK
pip install -e '.[openai]'           # adds the OpenAI SDK (any OpenAI-compatible server)
```

The provider SDKs are optional; the core never imports them. A config that uses a backend whose SDK
is missing exits with code 2 and a message naming the extra to install; `run` checks this before it
starts any run, so earlier results in the output directory are left as they were.

## Quickstart

Offline, no keys, on the deterministic mock model (6 agents, 2 days):

```bash
llm-island validate configs/smoke_mock.yaml
llm-island run     configs/smoke_mock.yaml --out runs     # prints the run directory
llm-island analyze runs/smoke_mock/default/seed_1          # metrics/*.csv + headline numbers
llm-island audit   runs/smoke_mock/default/seed_1          # audit/report.md
llm-island analyze runs/smoke_mock                         # experiment level: summary.csv
```

With a real model (example: the job-loss manipulation, 20 agents, 12 days, three logics x three seeds):

```bash
pip install -e '.[anthropic]'
export ANTHROPIC_API_KEY=...
llm-island run configs/smoke_real.yaml --out runs          # first: 4 agents, 1 day, at most 400 simulation calls
llm-island run configs/paper_job_loss.yaml --dry-run       # estimate LLM calls first
llm-island run configs/paper_job_loss.yaml --seed 1 --condition logic=minimal   # one cheap run
llm-island run configs/paper_job_loss.yaml                 # everything
```

Local models: declare a profile with `backend: openai_compatible` and a `base_url` (vLLM, Ollama,
llama.cpp server, ...); see `configs/mixed_models.yaml`.

API keys: a profile with `api_key_env: VAR` uses the key in `VAR`. If `VAR` is unset or empty, a
command that builds that profile's client stops with exit code 2 and a message naming `VAR`. `run`
builds the profiles of `population.mix` and `instrument_model`; `personas` builds
`instrument_model` (of each selected condition); `audit` builds the profile it scores with. A profile that no command builds,
such as one kept for `audit --model`, is not checked. A command never falls back to another key,
which could bill another account. Without `api_key_env`, an `openai_compatible`
profile reads `OPENAI_API_KEY`, or sends `EMPTY` for servers that ignore the key. An `anthropic`
profile reads `ANTHROPIC_API_KEY`, else the Anthropic SDK looks up credentials its own way.
Two misconfigurations are not caught before a run starts. One is an `anthropic` profile without
`api_key_env` for which the SDK finds no credentials. The SDK has other credential sources besides
`ANTHROPIC_API_KEY` (for example `ANTHROPIC_AUTH_TOKEN` or its own configuration), so only the
SDK can tell, and it does so when a request is made. The other is a key that is set but wrong,
for either backend. Both make each run fail at its first LLM call, with `run_end` reason `error`,
and `run` exits with code 1.

## CLI

| Command | What it does |
|---|---|
| `llm-island run CONFIG [--out runs] [--seed N]... [--condition NAME]... [--dry-run] [--skip-completed]` | Runs every condition x seed (or the selected ones; `--condition` takes a condition's directory name or, for one with [shortened values](#experiment-config-reference), the name built from its full values). `--seed` replaces the config's seeds; a seed given twice is refused (exit 2), not merged, since both runs would write one directory. `--dry-run` prints the estimated LLM calls per condition, and for the selected conditions and seeds together (key `experiment`), as JSON and writes nothing; on stderr it adds `note: llm_calls.jsonl will take roughly <size> per run[ for <condition>], ...; <size> in total for <n> run(s) (2.1 KB per estimated call; mock runs of 4 to 240 agents wrote 0.56 to 1.8 times that, more in larger towns, and real models' longer replies make it bigger)`, the estimated simulation calls times 2.1 KB, which can be off by about a factor of 2 either way (see [Cost](#cost)); for a condition whose `budget.max_llm_calls` is below its estimate, the size counts that many calls per run instead. Before it, for each selected condition with runs whose `budget.max_llm_calls` is above 0 and below the simulation calls estimated per run (the budget is per run and counts simulation calls only), it adds `note: budget.max_llm_calls <N> stops each run[ of <condition>] after at most <N> simulation calls, fewer than the <E> estimated per run; at most <T> in total for <n> run(s), plus any persona calls`, `<T>` being `<N>` times the condition's runs. The JSON stays the estimate without the budget. A budget of 0 or less gets its [config warning](#config-warnings) instead of this note, and a size of `0 KB` per run. Before any run starts (with `--dry-run` too), each [config warning](#config-warnings) of the selected conditions is printed once as `warning: <message>` on stderr; warnings never stop a run or change the exit code. Prints each run directory on stdout as soon as that run ends (flushed, so a long experiment shows each run as it finishes), and on stderr `run <i>/<n>: <condition> seed <seed>` as each run starts, where `<n>` counts only the runs that will execute (not those `--skip-completed` skips). A run that stopped at its LLM call budget (`run_end` reason `budget_exhausted`; `budget.max_llm_calls` is per run) adds `note: <run dir> stopped at its LLM call budget (max_llm_calls <N>) after <k> tick(s) of <total>` on stderr; it is not a failure, and the exit code is unchanged. After each run that executed, a run whose model replies did not all parse (its `parse_failure` events) adds `note: <run dir>: <N> model replies could not be parsed and fell back to defaults (<purpose> <k> of <n> by '<profile>'[/'<profile>'...], ...)` on stderr, purposes in the order intent, questionnaire, narration, utterance, tone; `of <n>` is the replies asked for as its logs count them, left out where they cannot. Each failed reply is counted under what happened to it, each clause after the first starting `<M> more`: `could not be parsed` (no JSON object, after the retries); `gave nothing usable and fell back to defaults` (a questionnaire reply with no usable answer, and every failed tone reply, whose log does not tell an unparsed reply from one that rated no turn); and `parsed only in part, the rest falling back to defaults` (a questionnaire reply with some answers usable and some missing or off the scale, or a tone reply that rated only some turns); and, when `measures.jsonl` is missing or cut short so that neither can be told, `fell back to defaults in whole or in part` for a questionnaire reply that parsed, with no `of <n>` and no questionnaire warning. It is a `warning:` ending `; check the model profile and its max_tokens` when at least half of the run's decisions could not be parsed, or no questionnaire reply gave a usable answer (a reasoning model that spends `max_tokens` before it replies sends `content: null` every time). When the run's `run_end` counts model calls the provider cut off (`cut_off`, below: its stop reason said the reply reached `max_tokens`, reached the model's context window, or that the model refused it), the line adds `; <k> model calls stopped at max_tokens (retries included: <purpose> <n> by '<profile>'[/'<profile>'...], ...), <w> stopped at the model's context window (...), <r> were refusals (...)`, any of the three left out when it has none. These count model calls, each retry being one, not replies: they are not a part of the replies that could not be parsed, and a call cut off may still have given a reply that parsed. Calls that stopped at max_tokens or at the context window make the line a `warning:`. After the hint above (when the replies that failed call for it) it then adds `; raise max_tokens of model profile '<profile>'[/'<profile>'...] (structured_max_tokens for questionnaire and tone replies); models that think count their thinking toward it` for the profiles whose calls stopped at max_tokens, and `; the prompt plus max_tokens of model profile '<profile>'[/'<profile>'...] (structured_max_tokens for questionnaire and tone replies) exceed its model's context window (raising max_tokens will not help)` for those whose calls stopped at the context window; with several profiles each says `model profiles`, and the second `their models' context windows`. Cut-off calls are reported even when every reply parsed, as `note: <run dir>: <k> model calls stopped at max_tokens (retries included: ...), ...` (the first clause says `model calls` and `retries included`, whichever kind it is: `<r> model calls were refusals (retries included: ...)` alone); it is a `warning:`, with those hints for the kinds it has, when the cut-off calls are more than a quarter of the run's calls. A warning for refusals alone that also lists replies that failed ends with the hint above. A failed run gets it too if it logged its `run_end` (not when its logs could not even be opened), and so does an interrupted one, after the `interrupted` line, unless its `events.jsonl` and `measures.jsonl` together exceed 32 MiB, which would hold up the exit for more than about half a second: then ``note: <run dir>: its logs are too large to count its unusable model replies while it stops; `llm-island analyze` counts them (parse_failures)``, followed by the cut-off calls alone, if any (read from the end of `events.jsonl`). A second Ctrl-C while it reports skips the rest of the report; the exit code is unchanged. A persona generation that fell back adds `warning: personas for <cache>: <a> of <n> got the fallback worldview, <b> of <n> have fewer than 3 formative memories (model profile '<p>'); not cached, so the next run generates them again`. Neither stops a run or changes the exit code. Before any run starts, it builds the client of every model profile the selected runs use, which are those of `population.mix` and `instrument_model`. Other profiles are never built by a run. If this finds a missing provider SDK, an `api_key_env` variable that is unset or empty, or any other error from a client's constructor, `run` prints `error: <message naming the profile or the SDK>` on stderr and exits with code 2, and no run directory is created or changed. A run that fails later (for example a provider error that outlasts the retries) is logged with `run_end` reason `error`; the other runs still go ahead, the failed ones are listed on stderr and the command exits with code 1. Ctrl-C (SIGINT) or SIGTERM stops the run going on: it logs `run_end` with reason `interrupted`, the ticks it completed and `error: "interrupted (SIGINT)"` (or `"interrupted (SIGTERM)"`), no further run starts, and `run` prints `interrupted (SIGINT) during run <run dir>; no further run was started` on stderr and exits with code 130 (143 for SIGTERM); the directories of the runs that ended before it are already on stdout, as each was printed when it ended. `run` handles SIGTERM this way only while its runs go and restores the previous handler afterwards; code that calls the runner itself gets SIGTERM's usual behaviour, and the `interrupted` run_end on KeyboardInterrupt. `--skip-completed` resumes an experiment after a crash or Ctrl-C without paying again for the runs that finished: a selected run is skipped, and left byte for byte untouched, when its `events.jsonl` ends with a `run_end` whose reason is `completed` and its `config.resolved.yaml`, loaded with the config loader (so a field added since it was written takes today's default), equals the config the run would use now, with `seeds`, the whole `runtime` block, the model profiles the run does not use (those other than `population.mix`'s and `instrument_model`) and every profile's `api_key_env` left out of the comparison (the same comparison as `config_sha` in `summary.csv`, below). `runtime` settings (`concurrency`, `retry`) may therefore differ: they change only the wall time and the line order of `llm_calls.jsonl`, never what a completed run wrote, and neither does a profile kept for `audit --model` or a key moved to another variable. Each skipped run prints `skipped (completed): <run dir>` in place of its run directory, and at the end stderr says `skipped N completed run(s)`. A skipped run keeps its `config.resolved.yaml`, and `audit` uses the profiles and `api_key_env` saved there: a profile added since is unknown to `audit --model`, and a moved key is still read from the old variable. So a skipped run whose saved profiles differ from the config's first gets `note: <run dir> completed with this config apart from model profiles no run uses or api_key_env (<changes>); left alone, so audit still reads its saved config.resolved.yaml` on stderr (with `--dry-run` too), `<changes>` being `profile '<p>' added`, `edited` or `removed` and `api_key_env of '<p>' changed`, comma-separated; to audit such a run with the new profile or key, run it again without `--skip-completed`. A run that completed with another config runs again as without the flag, after a `note: <run dir> completed with a different config; running it again` on stderr; one whose `config.resolved.yaml` is missing, unreadable or no longer valid runs again after a `note: <run dir> completed but its config.resolved.yaml is missing, unreadable or no longer valid; running it again`; and interrupted, `error`, `budget_exhausted`, cut-short and missing runs run again. The client check above covers only the runs that will execute: when every run is skipped no client is built, so no SDK or API key is needed. With `--dry-run`, the estimate counts only the runs that would execute, and the skipped ones are listed on stderr. Exit codes are as without the flag. The persona cache is used as without the flag. The skip plan is computed once, when the command starts, so do not run two `run` commands on the same `--out` at once, resumes included. |
| `llm-island personas CONFIG [--out runs] [--condition NAME]...` | Generates and caches the personas only, for every condition of CONFIG (or the selected ones, named as for `run`) with its factor values applied: once per population and cache file, as the runs share them (at `population.persona_cache`, else `<out>/<name>/personas.json`; files compared by resolved path), printing `<n> personas cached at <cache>` for each. A population in which a persona fell back (the fallback worldview, or fewer than 3 generated formative memories) is not cached: it prints `run`'s persona `warning:` on stderr instead, and the command exits with code 1 after every population. When conditions share one cache file with different populations (a factor over `population.size` without its own `persona_cache`, say), each is generated in turn and only the last stays, which stderr notes as `note: conditions '<a>', '<b>' share the persona cache <cache> with different populations: only the last one generated, that of condition '<b>', stays, and run regenerates the others as their runs need them` (naming every condition whose population stays, `that of conditions '<b>', '<c>'`, when several share it; a population that fell back is never the one that stays: `only the last one cached, ...` names the one that does, and `none of them was cached, and run generates them as their runs need them` says when none does); give each its own `persona_cache` to keep them all. Each selected condition is first checked as `run` checks it, so a config `run` would refuse prints `error:` and exits with code 2 before anything is generated. If an `instrument_model` client cannot be built (a missing SDK, an `api_key_env` variable that is unset or empty, or any other error from its constructor), it prints `error:` and exits with code 2, before writing anything. A file-system error (an `--out` that is a file, a cache directory that cannot be written) prints `error: <type>: <message>` and exits with code 2; any other error while generating, such as a provider error that outlasts the retries (named as under `runtime.retry`), prints `error: <type>: <message>` and exits with code 1. Neither shows a traceback; Ctrl-C is left to click (`Aborted!`). |
| `llm-island analyze PATH [--force]` | A run directory (has `events.jsonl`): always recomputes it, writes `metrics/` and prints the headline numbers. If the run did not complete (its last event is a `run_end` with another reason, or not a `run_end` at all), a `warning:` on stderr says so; the exit code is 0. Any other directory: summarises every run below it into `summary.csv` (columns below), then prints its path and row count. A run's cached `metrics/summary.json` is used as it stands (its `metrics/` files are not rewritten) while its key matches, that is: it was written by this version of the analysis (`analyzer_version`); its fingerprint of the input files (the size and modification time, in nanoseconds, of `events.jsonl`, `measures.jsonl`, `tone.jsonl`, `resources.jsonl`, `assignment.json`, `structure.json`, `personas.json`, `config.resolved.yaml` and every `graph/day_*.json`) equals the files' now, with none added or removed; and all nine `metrics/*.csv` are present. Any other run is recomputed, as is a summary.json without a fingerprint (written before it existed: once). A recompute removes the old summary.json first, writes each table whole (temp file, then rename) and writes the new summary.json last, so a recompute cut short leaves no summary to reuse. `--force` recomputes every run. The rows, warnings and exit code are the same either way; a cached run prints the cut-short `warning:` lines its logs gave when it was summarised. On stderr it then prints a `warning:` line per run that could not be summarised, one line counting the runs that did not complete, by `run_end_reason` (`warning: 2 of 12 runs did not complete: 1 interrupted (logic=esa/seed_3), 1 missing (logic=esa/seed_4)`, at most three runs named per reason), one line per condition whose runs come from more than one config (`warning: condition X has runs from 2 different configs (config_sha a, b); rerun or move the stale runs`), and one line per condition with no run directory for some seed named in its runs' saved configs (`warning: condition X: no run for seed(s) [3] named in its runs' saved configs (seeds [1, 2, 3])`), which is what an experiment stopped between runs leaves (a run that started and was cut short is in the count of runs that did not complete instead). The planned seeds are the union of the `seeds` in the `config.resolved.yaml` of the condition's runs; a file that is missing, unreadable or no longer valid is left out. A condition with no run directory at all cannot be noticed, since factors are not in the resolved configs. A run started with `--seed` records the config's full `seeds` list, not the seeds it ran, so rerunning one seed of a complete experiment warns about nothing, while an experiment directory holding only a `--seed` subset warns about the other seeds: deliberately, since its runs then cover only part of the config. The check reads the saved configs, not the config file as it is now, so it also warns on an experiment that is complete for its current config when seeds were cut from the config after some of its runs completed and the rest was resumed with `run --skip-completed`: the comparison ignores `seeds`, so the completed runs are skipped and keep a `config.resolved.yaml` naming the old seeds. To clear the warning, run those stale runs again without `--skip-completed`, so they save the current seeds, or delete their run directories and run the experiment again; until then it names seeds you dropped on purpose. These warnings change neither `summary.csv` nor the exit code. It exits with code 1 if any run could not be summarised (summary.csv is still written, with that run's `error`), else 0. A JSONL log whose last line does not parse (a write cut short when the run was killed) is read without that line, with a `warning:` naming the file; a line that does not parse anywhere else makes that run's summary fail with an error naming the file and line (for a run directory: `error:` and exit code 1). |
| `llm-island audit RUN_DIR [--model PROFILE] [--sample-agents N] [--allow-incomplete]` | LLM auditor over a finished run, using `PROFILE` from the run's `config.resolved.yaml` (default: its `instrument_model`); `PROFILE` must be in that file, and the `api_key_env` saved there is the one read. `run --skip-completed` never rewrites that file (see `run`). Prints composite score and band (`n/a` for either when there is none, as `report.md` shows it), writes `audit/`. If no dimension could be scored, it then adds `warning: no dimension could be scored (all <n> INCOMPLETE: <reasons>); check model profile '<profile>'` on stderr and exits with code 1; if some could not, `note: <k> of <n> dimensions INCOMPLETE (<reasons>)` (exit code 0). A dimension set whose reply never parsed is INCOMPLETE with reason `parse_failure`, `stopped_at_max_tokens` when its last try stopped at `max_tokens`, or `stopped_at_context_window` when it stopped at the model's context window (both by the provider's stop reason). The warning or note then ends, in place of `check model profile`, with `; raise structured_max_tokens of model profile '<profile>' (4096 for the audit when unset); models that think count their thinking toward it` for the first, and `; the prompt plus structured_max_tokens of model profile '<profile>' exceed its model's context window (raising structured_max_tokens will not help)` for the second (both, in that order, when both occur). Its calls are logged in `audit/llm_calls.jsonl` as a run's are, `stop_reason` included. Before scoring it deletes the previous audit's `audit/llm_calls.jsonl`, `report.md` and `report.json` together, so an audit that fails never leaves an old report beside its own calls log. A run that stopped cleanly on its budget (`run_end` reason `budget_exhausted`) is audited, with a warning on stderr that it covers fewer days than planned. A run that completed no tick (`ticks_completed` 0 in its `run_end`, as for `budget.max_llm_calls: 0`, or, with no `run_end` and `--allow-incomplete`, no `tick` event after the first in `events.jsonl`) is refused with `error: <run dir> completed no tick; nothing to audit` and exit code 2, before any LLM call. Any other run that did not finish is refused with `error:` and exit code 2 before any LLM call, since its logs are partial: the last line of `events.jsonl` is a `run_end` with reason `error` (or another reason that is not `completed`), or it is not a `run_end` at all (the run was killed or is still going, or that line is cut short). `--allow-incomplete` audits such a run anyway, with a warning on stderr. If the client of `PROFILE` cannot be built, it prints `error:` naming the profile or the SDK and exits with code 2, leaving `audit/` as it was. A missing RUN_DIR, a missing `config.resolved.yaml`, or one that is not valid YAML or cannot be read (`error: cannot read <path>: <reason>`; it is read as UTF-8, and one that is not UTF-8 gives `<reason>` `not UTF-8 (<codec error>)`, one with a value YAML cannot build, such as the date `2024-13-45` or `!!bool foo`, `a value YAML cannot build: <error>`, and one nested too deep `the nesting is too deep to read`, as for a config), a run log line that is not valid JSON, and a file-system error on `RUN_DIR/audit` itself (a file of that name, a read-only directory: `error: <type>: <message>`) are exit code 2 too, all before any LLM call. Any error while scoring, such as a provider error that outlasts the retries (a wrong API key, a long rate limit, a network outage) or a reply that cannot be handled, prints `error: <type>: <message>` (a provider error named as under `runtime.retry`) on stderr, without a traceback, and exits with code 1. A run whose saved config no longer passes today's checks (it may predate them, for example a repeated seed or a `name` with `:`) is still audited: a note on stderr says why, and only its `models` and `instrument_model` are used; today's model profile checks apply only to the profile it scores with. |
| `llm-island viz RUN_DIR [--out PATH]` | Writes one self-contained, offline HTML file (default `RUN_DIR/viz.html`) that replays the run on a three.js voxel island, and prints its path. A directory without `events.jsonl` gives `error:` and exit code 2. |
| `llm-island chaos run --tier fast\|deep (--n N \| --budget-minutes M) [--seed N] [--workers N] [--scenario-timeout S] [--out chaos-out]` | Runs generated chaos scenarios `seed`, `seed + 1`, ... through the real runner and checks every invariant; failures are shrunk and written to `OUT/failures/`. With more than one worker, a scenario that takes longer than `--scenario-timeout` seconds (default 300) is stopped and reported as a harness error of its seed; when a worker process dies, the scenarios it took with it run again one at a time, and only one whose worker dies again is a harness error. The batch goes on either way. With `--workers 1` scenarios run in-process with no time limit, and `--scenario-timeout` is refused. `--budget-minutes` may be at most 10080 (one week) and `--scenario-timeout` at most 86400 (one day): a longer budget would keep a batch running practically forever, and the per-scenario watchdog overflows on longer limits. Prints a report and exits with code 1 unless the batch is ok. See [Testing](#testing). |
| `llm-island chaos replay PATH...` | Replays failure or regression files (a directory means its `*.json`); exits with code 1 if any still fails. |
| `llm-island chaos promote FAILURES_DIR [--corpus DIR]` | Copies fixed failure files into the regression corpus (default `tests/chaos/regressions/`); refuses, with exit code 1, while any still fails or when the corpus replay would outgrow its share of the fast tier's budget. |
| `llm-island validate CONFIG` | Checks the config (schema, instruments, venues, factors, explicit members and leaders, resource scopes, rumours, a `persona_cache` that is a directory, and every shock dry-applied to the town's structure) without any LLM call, and prints the conditions, then a `directory part -> full value` line for each shortened factor value. `run` and `personas` make the same checks first. Each [config warning](#config-warnings) is a `warning: <message>` line on stderr; stdout is as without it, and a config that only warns is valid (exit 0). |

An invalid config prints `error: <message naming the field>` on stderr and exits with code 2.

## Example experiments (`configs/`)

| File | Manipulation |
|---|---|
| `smoke_mock.yaml` | 6 agents, 2 days, mock model, one scarcity shock. Used by the tests. |
| `smoke_real.yaml` | 4 agents, 1 day, real models, no shock, at most 400 simulation calls (plus 8 persona calls the first time): checks a provider, its key and the profiles before a full experiment. |
| `baseline.yaml` | No shock; the reference for drift. |
| `paper_job_loss.yaml` | Day 6: half the employed town laid off. Logic crossed [minimal, rational, esa]. |
| `paper_mugging.yaml` | Day 6: half the town mugged. Logic crossed [minimal, rational, esa]. |
| `scarcity.yaml` | Day 5: the town garden's stock and regrowth are cut. |
| `rumour.yaml` | Day 4: a false claim about planted agent `a00` seeded into three agents. |
| `exclusion.yaml` | Day 5: the Garden Club excludes planted member `a00`. |
| `leader_change.yaml` | Day 5: a planted low-agreeableness persona becomes the Garden Club's leader. |
| `betrayal.yaml` | Day 5: trusted planted member `a00` secretly takes up to 40 from the club fund (members may have spent it; `details.taken` and `ok` record what happened); two members find out. |
| `mixed_models.yaml` | Half hosted model, half local model, scarcity shock, logic crossed. |

The other real-model configs use 20 agents, 10 or 12 days, agents on `claude-sonnet-5-5`, instruments on
`claude-haiku-5-5`, seeds `[1, 2, 3]`. Each file starts with a comment on what is manipulated and which
metrics to look at.

## Experiment config reference

All sections of the YAML file, which is read as UTF-8 whatever the system's locale (a file that is not
UTF-8 is `error: cannot read config <path>: not UTF-8 (<reason>)`, and one with a value YAML cannot
build, such as the date `2024-13-45` or `!!bool foo`, is `error: cannot read config <path>: a value
YAML cannot build: <reason>` (on one line), and one with lists nested hundreds deep is `error: cannot
read config <path>: the nesting is too deep to read`, all exit code 2, for `validate`, `run` and
`personas` alike). Unknown keys (typos such as `shockz:` or `max_turn:`) in any section or
model profile, and in shock `params`/`targets`, raise a `ConfigError`, as do unknown model profiles,
`mix` fractions outside `[0, 1]` or not summing to 1 (+/-0.01), a shock day outside `1..days`, an
explicit schedule day after `days`, `ticks_per_day` or `tick_minutes` below 1, `start_hour` outside
`0..23`, `max_participants` below 2, an unknown shock type or instrument, an unknown factor path, an
empty factor value list, two factors that set the same path (`logic` and `population.mix[*].logic`) or a
`[*]` factor over an empty list, a factor over `name`, `seeds` or `factors` (see [Factors](#factors)),
factors that give two conditions one name (see Condition names), a seed
given twice or outside `0..2**64-1` (also `persona_seed`), a resource name or attitude-probe `id` given
twice, a rumour id given to two different rumours (claim or `about`; see `rumours` below), or a `name`
that is not a portable directory name; the message names the field. (The free-form
entries of `population.personas` are not checked for unknown keys; planted `id`s must be unique.) Before
any LLM call, every shock is also dry-applied (in firing order) to the run's structure, built from
`persona_seed`: unknown agent, group or resource ids, unknown `params` or `targets` keys, malformed
custom effects or non-numeric amounts fail with `shocks[<i>]: ...`.

```yaml
name: scarcity_demo              # output directory name (<out>/<name>); see Directory names below
seeds: [1, 2, 3]                 # one run per seed per condition; each once, in 0..2**64-1
days: 10
ticks_per_day: 8                 # default 8
start_hour: 7                    # default 7
tick_minutes: 120                # default 120 (ticks start 07:00 .. 21:00; the day ends 23:00);
                                 # keep ticks_per_day x tick_minutes <= 1440 (see Config warnings)

models:                          # named profiles
  agents:      {backend: anthropic, model: claude-sonnet-5-5, max_tokens: 600}
  local:       {backend: openai_compatible, base_url: "http://localhost:8000/v1", model: gemma-3-27b,
                temperature: 0.8}
  instruments: {backend: anthropic, model: claude-haiku-5-5}
  # backend: anthropic | openai_compatible | mock | chaos (see Testing);  api_key_env optional
  # (api_key_env: VAR names the key's variable; unset or empty VAR is an error, see Quickstart; a
  # value that is no variable name, such as a pasted key, is a config error that does not show it)
  # A string anywhere in a config (any field, a factor value, a mapping key) that looks like an API
  # key (sk-ant-, sk-, AIza, hf_, ghp_ and other well-known prefixes, 20 or more characters) is a
  # config error that names its path without showing it, and audit refuses a saved config holding one
  # model: required for anthropic and openai_compatible (a config error if left out, also by a
  # factor); mock and chaos ignore it
  # base_url: the server's URL for openai_compatible (usually ending in /v1); for anthropic, optional:
  # a gateway's or proxy's root URL without /v1, since the SDK adds /v1/messages itself (a URL ending
  # in /v1 warns, see Config warnings); unset, the SDK's ANTHROPIC_BASE_URL or else api.anthropic.com.
  # It must start with http:// or https://; openai_compatible without one warns
  # temperature (default 0.8, 0 to 2): sent by openai_compatible only; anthropic sends no sampling settings,
  # which current Anthropic SDKs and Claude models refuse, and warns if you set one (Config warnings)
  # chaos: settings for backend chaos only (on another backend it warns)
  # structured_max_tokens (optional): output limit for tone ratings, questionnaires and the audit;
  # default max(max_tokens, 1500) in a run and 4096 for the audit. Set it if your server's limit is lower.
  # Models that think (current Claude models always do) spend part of max_tokens on thinking: give
  # such profiles a larger max_tokens and structured_max_tokens, e.g. 4000 or more (run reports the
  # calls that stop at max_tokens, as a note or a warning).
instrument_model: instruments    # profile for personas, tone rating, narration, questionnaires

population:
  size: 20
  persona_seed: 0                # drives personas, structure, initial graph, slice assignment; 0..2**64-1
  persona_cache: personas/demo.json   # optional; default <out>/<name>/personas.json; must name a file: an existing directory or a path ending in / is a ConfigError (run and personas also refuse a default path that is a directory)
  # A relative persona_cache is relative to the working directory you run from, not to the config file's
  # directory: the same config run from another directory (`cd configs`, a CI job) finds no cache there and
  # generates the personas again, paying for them and, with a real model, getting a different population.
  mix:                           # fractions must sum to 1
    - {fraction: 0.5, model: agents, logic: esa}      # logic: minimal | rational | esa
    - {fraction: 0.5, model: local,  logic: minimal}
  personas:                      # optional planted personas, by order: first entry -> a00, then a01, ...
    - id: a00                    # (an entry may also set `id`); all keys optional
      name: Priya Nair
      age: 34
      occupation: nurse
      traits: {agreeableness: 0.3, neuroticism: 0.5}   # override sampled axes; values must be finite and lie in -1..1 like sampled ones (else a ConfigError) and are used as given
      worldview: "..."
      reaction_style: "..."
      formative_memories: ["...", "..."]

structure:
  households: {size_range: [1, 4]}
  workplaces:                    # exclusive membership; ids w00, w01, ...
    - {name: "Harbour Logistics", size: 6}      # `size` or `fraction`; optional leader, workdays
  groups:                        # voluntary, may overlap; ids g00, g01, ...
    - {name: "Garden Club", kind: club, size: 8, venue: park, meeting_days: [2, 5], meeting_tick: 3,
       members: [a00, a01, a02], leader: a01, norms: "..."}   # `members` overrides `size`/`fraction`
  # A configured `leader` who was not drawn as a member is added to the members; unknown ids in
  # `members` or `leader` are a ConfigError. A workplace's configured leader is never drawn into
  # another workplace; naming one agent as the leader of two workplaces is a ConfigError.
  # Omit workplaces/groups to get the built-in defaults; an explicit empty list (`groups: []`, in the
  # config, a factor level or a `structure` factor value) means the built-in defaults too, not none
  # (a config warning says so). A run's config.resolved.yaml writes `[]` for an omitted list, so
  # validating or running that file gives the same warning; the run is the same as the original's.
  # venue: town_square, community_centre, clinic, place_of_worship, park, cafe, market. meeting_days
  # and workdays (default [0, 1, 2, 3, 4]) are weekdays 0..6, 0 = Monday ... 6 = Sunday (day 1 is a
  # Monday); other entries never match a day. The schedule sends agents home at the first and last
  # tick of each day (0 and ticks_per_day - 1), over work and meetings (only a move an agent chose
  # at the tick before takes it elsewhere), so work happens at ticks 1..4 that are neither, and
  # meeting_tick takes effect only in 1..ticks_per_day - 2 (1..6 in the default 8-tick day; none
  # with ticks_per_day below 3); members are told of the meetings either way. A meeting takes the
  # work slot it overlaps. Left out (or `meeting_tick: null`), meeting_tick is ticks_per_day - 2,
  # the last tick before home (6 in the default day; 0 with ticks_per_day below 3), worked out per
  # condition, so a factor over ticks_per_day moves it; config.resolved.yaml writes it as null.
  # Runs saved before this default (when it was 0) wrote `meeting_tick: 0` whether the group left
  # the tick out or gave 0, so the saved file cannot tell them apart: `run --skip-completed` runs
  # such a run again when the config now leaves that group's meeting_tick out (null is not 0), and
  # still skips it when the config gives 0; likewise its `config_sha` differs from a new run's of a
  # config that leaves it out. The built-in groups meet at ticks 3 and 6, so they need
  # ticks_per_day >= 8.

resources:
  - {name: garden, scope: town, quantity: 120, regen_per_day: 20, capacity: 150}
  - {name: club_fund, scope: group, scope_id: g00, quantity: 100}   # scope: household|workplace|group|town
  # names are unique, whatever the scope (a run keys resources by name);
  # quantity and regen_per_day are finite and >= 0; capacity (optional) is finite, > 0 and >= quantity;
  # a shock that sets the stock above capacity (or capacity below the stock) leaves the stock at capacity;
  # a clamped resource_scarcity shock logs the applied `quantity` and the `requested_quantity`

shocks:
  - {type: resource_scarcity, day: 5, tick: 0, targets: {fraction: 0.5}, params: {resource: garden, quantity: 30}}

measurement:
  individual: {swls: daily, ghq12: daily, esm_affect: twice_daily, bfi2s: pre_post, mems: pre_post}
  group: {cohesion: daily, belonging: daily, intragroup_trust: daily, perceived_support: pre_post, sociometric: pre_post}
  attitude_probes:
    - {id: fairness, question: "How fair is the current arrangement?", scale: [1, 7], schedule: daily}
    # ids are unique (a run keys probes by id)
  sociometric_k: 5               # most familiar others rated, besides fellow group members
  sociometric_max_targets: 10

conversation: {max_conversations_per_location: 1, max_participants: 4, max_turns: 6}
budget: {max_llm_calls: 20000}   # optional; per run (each run counts its own simulation calls, not persona calls); the run stops cleanly with reason budget_exhausted (audit scores it, with a warning, unless it completed no tick)
runtime:                         # optional
  concurrency: 1                 # > 1 runs independent LLM calls of a step on that many threads (not with a budget)
  retry: {attempts: 8, base_s: 2.0, cap_s: 60.0, retry_after_max_s: 300.0}   # provider retries and Retry-After
rumours: []                      # optional [{id, claim, about}]: nobody is told these; the tone rater may recognise
                                 # them in what agents say (a config warning says so). Use a rumour shock to spread one
  # A run keys rumours by id: one id given again with the same claim and `about` (none counts as one) seeds
  # that rumour again (reach counts every seed), but given to a different claim or `about`, among `rumours`,
  # among rumour shocks or across the two, it is a ConfigError (`shocks[<i>].params.id: rumour id '<id>' is
  # given to a different rumour (claim or about) at rumours[<j>]; ...`). A rumour shock without (or with an
  # empty) `id` gets rum<n>, n counting the rumours registered before it (`rumours` first, then the rumour
  # shocks in firing order): rum00, rum01, ...; one whose rum<n> names another rumour is refused too, naming
  # that shock.

factors:                         # full-factorial sweep: one condition per combination
  logic: [minimal, rational, esa]          # shorthand for population.mix[*].logic
  # model: [agents, local]                 # shorthand for population.mix[*].model
  # any dotted path works, e.g. days: [8, 12]  or  conversation.max_turns: [4, 6]
                                           # but not name, seeds or factors (see Factors below)
```

Notes:

- **Schedules** (instruments and probes): `daily` (last tick of each day), `twice_daily` (mid-day
  tick and last tick: ticks `ticks_per_day // 2 - 1` and `ticks_per_day - 1`, so 3 and 7 in the default
  8-tick day; with `ticks_per_day` below 4 that is tick 0 and the last, or once a day at tick 0 with 1
  tick, and `validate` and `run` warn), `pre_post` (last tick of the day before the first shock, if any, and of the
  last day), or an explicit list of days (last tick of each listed day). `pre_post` needs a shock on
  day 2 or later in every condition: with the first shock on day 1, or no shock, it is measured only
  once, on the last day, and `validate` and `run` warn (see Config warnings).
- <a id="config-warnings"></a>**Config warnings** name what runs but likely not as meant; `validate` and
  `run` print each as `warning: <message>` on stderr and go on (exit code unchanged). The message names
  the field and, when the config has `factors`, ends with the conditions it holds for, each name quoted
  since names hold commas, e.g. `(conditions 'day=1,logic=esa', 'day=2,logic=esa')`; one shared by
  several conditions is printed once. The messages, with `<...>` marking what depends on the config:
  - A day longer than 24 hours (`ticks_per_day x tick_minutes` above 1440; keep it at most 1440):
    `ticks_per_day x tick_minutes is <tpd> x <minutes> = <product> minutes, more than 24 hours (1440):
    each day runs past midnight under one day number, and the next day starts at <start_hour>:00
    again; each day shows the times <times>`. When a tick shows an earlier time than the tick before it,
    `; each day shows` is preceded by `; within a day, some ticks show an earlier time than the tick
    before them`; when two ticks show the same time, by `, and some times repeat` after that clause, or
    by `; within a day, some times repeat` alone (`2 x 1440` from 00:00 shows `00:00, 00:00`). Neither is
    added when every tick shows a later time than the one before it, even past midnight (`2 x 1500`
    from 00:00 shows `00:00, 01:00`). For `ticks_per_day: 12`,
    `tick_minutes: 180` the times are `07:00, 10:00, 13:00, 16:00, 19:00, 22:00, 01:00, 04:00, 07:00,
    10:00, 13:00, 16:00`, with both clauses; for `2 x 1000` they are `07:00, 23:40`, with neither (the
    day's two ticks are in order, but the next day starts 2000 minutes after this one did). A day of more
    than 12 ticks lists its first 6 and last 6 times around `...`.
  - A day of at most 24 hours whose last tick starts at or after midnight: `start_hour <h> with
    ticks_per_day x tick_minutes <tpd> x <minutes>: the day runs past midnight, and its ticks after
    midnight keep the day's number, so each day shows the times <times>`. With `tick_minutes: 150` and
    the default 8 ticks from 07:00 the times are `07:00, 09:30, 12:00, 14:30, 17:00, 19:30, 22:00, 00:30`,
    and prompts and narration show `Day 1, 00:30` right after `Day 1, 22:00`. Keep
    `start_hour x 60 + (ticks_per_day - 1) x tick_minutes` below 1440 to avoid it.
  - Planted personas (`population.personas`) that share a `name`, compared after trimming and
    ignoring case: `population.personas: "<name>" is given to <k> personas; the tone rater cannot tell
    them apart, so blame, gossip and mentions naming them are dropped`, once per name, in the order
    first given, `<name>` as first given. The tone rater names people by name, and a name two agents
    share maps to no one, so `blame`, `gossip_about` and `mentions` in `tone.jsonl` leave them out.
  - An instrument in both `measurement.individual` and `measurement.group`: the run keys instruments by
    name and measures it once, on the group schedule. `measurement.individual.<name>: <name> is also in
    measurement.group, and the run measures it once, on the group schedule (<schedule>); this schedule
    (<schedule>) is ignored`.
  - A `pre_post` schedule the run uses, of an instrument or of an attitude probe
    (`measurement.attitude_probes[<id>].schedule`), when the first shock (the earliest shock day, as the
    run uses it) is on day 1 or there is none: `<path>: pre_post, but the first shock is on day 1, so
    there is no pre measurement: it is measured once, at the end of the last day (day <days>)`, or
    `but there is no shock` in place of `but the first shock is on day 1`. `configs/baseline.yaml`, which
    has no shock, warns for its four `pre_post` instruments, the first being exactly `warning:
    measurement.individual.bfi2s: pre_post, but there is no shock, so there is no pre measurement: it is
    measured once, at the end of the last day (day 10)`.
  - A `twice_daily` schedule the run uses, of an instrument or of an attitude probe, with `ticks_per_day`
    below 4, where the run's mid-day tick (`ticks_per_day // 2 - 1`) is tick 0 or none:
    `<path>: twice_daily with ticks_per_day <n> measures at ticks 0 and <last>: the first is tick 0, not
    mid-day` (`at ticks 0 and 1` for 2 ticks, `at ticks 0 and 2` for 3), or `<path>: twice_daily with
    ticks_per_day 1 measures once a day, at tick 0 (the last tick), not also at mid-day`. In config order, as the `pre_post` ones.

  - Structure that never takes effect, judged with the run's rules (`GameMaster._scheduled`): the
    schedule sends agents home at the first and last tick of each day, sends a group's members to its
    venue at `meeting_tick` on its `meeting_days`, and a workplace's members to work at ticks 1..4 on
    its `workdays` (a move an agent chose at the tick before still wins over the schedule, so one may
    happen to be at the venue). Each names a configured entry as `structure.groups[<name>]`
    (`structure.workplaces[<name>]`) and a built-in default, used when the list is empty, as
    `structure.groups (built-in default "<name>")`:
    - `structure.workplaces` or `structure.groups` given as an empty list: `structure.groups: an empty
      list means the built-in defaults, not none: the run has the groups "Community Garden Club" and
      "Neighbourhood Association"` (for workplaces: `"Harbour Logistics", "Island Clinic" and "Island
      Market Co-op"`). An omitted list, which asks for the defaults, does not warn; a run's
      `config.resolved.yaml`, which writes omitted lists as `[]`, does.
    - `<group>.meeting_days: entries <list> are outside 0..6 (0 is Monday, 6 is Sunday) and never match
      a day, so the meeting never happens on them, though its members are told it meets on <day
      names>` (the prompt names day `d % 7`).
    - `<group>.meeting_tick: <t> is the first tick of the day, when the schedule sends agents home, so
      the meeting never happens, though its members are told it meets on <days> at <time>; a meeting
      needs a tick in 1..<ticks_per_day - 2>` (`a meeting needs tick 1` for 3 ticks a day), with
      `last` (or `only`) for the other home tick, or `<t> is outside the day's ticks
      0..<ticks_per_day - 1>` for one the day never reaches. A left-out `meeting_tick` is
      `ticks_per_day - 2`, which always holds a meeting with 3 ticks a day or more, so it does not
      warn there. With 2 ticks or fewer no tick can: the end reads `with ticks_per_day <n> no tick can
      hold a meeting (the schedule sends agents home at the first and last tick of each day): a
      meeting needs ticks_per_day of at least 3`, and a left-out tick starts `left out, it is 0, the
      first tick of the day` (`only` with 1 tick). For a built-in group it reads `a meeting needs a
      tick in 1..<n>; give structure.groups to set it`, or, with 2 ticks or fewer, only the
      `ticks_per_day` clause. A group without `meeting_days` never meets and is not told of meetings,
      so it does not warn. `ticks_per_day: 4` without `structure.groups` warns for both built-in
      groups (ticks 3 and 6).
    - `<workplace>.workdays: entries <list> are outside 0..6 (0 is Monday, 6 is Sunday) and never match
      a day, so the schedule never sends members to work on them`.
    - `<workplace>: with ticks_per_day <n> each tick is the first or the last of the day, when the
      schedule sends agents home, so it never sends members to work (work is at ticks 1..4 of a
      workday)`, for `ticks_per_day` 1 or 2.

    A message several entries share (two groups with one name) is given once, and each condition is
    named once.
  - A shock whose targets select nobody in every run: `shocks[<i>].targets: <why>, so the <type> shock
    on day <day> targets nobody: <what>`. `<why>` is `agents is []`, `exclude lists every agent` (`...
    every agent in agents`), or `fraction <f> of <n> agents rounds to 0` (`round(f x n)`, halves to
    even, as the run draws: `0.5` of 1 agent is 0). `<n>` counts `agents` (or every agent) less
    `exclude`; it reads `at most <n>` when the run decides the pool (the employed for `job_loss`, of
    `agents` too, a resource's or scope's members, or a `scope` selector), and only a fraction that
    rounds to 0 for that upper bound warns, so `job_loss` with `fraction: 0.1` of 6 agents, 3 of them
    employed, does not. A `scope` whose members are all excluded, a named agent laid off earlier, or a
    failed betrayal depend on the structure or the run and are not warned about. `<what>` says what still
    happens: `nobody is laid off`, `nobody is mugged`, `nobody hears the rumour`, `the resource still
    changes, but nobody is told` (resource_scarcity; `nothing changes, and nobody is told` when it sets
    neither `quantity` nor `regen_per_day`), `the agent is still excluded, but no other
    member is told`, `the leader still changes, but nobody is told`, `the resource is still taken, but
    nobody finds out` (betrayal), `nobody is told` (custom, `, though its effects still apply` when it
    has effects).
  - Top-level `rumours` that are not empty: `rumours: nobody is told these; the tone rater may recognise
    them in what agents say. Use a rumour shock to spread one`. The run only lists them in the tone
    rater's prompt, which tags an utterance that repeats one; no agent hears of them, so one can only
    come up if an agent happens to say it, and its reach (`rumour_reach.csv`) counts only the speakers and
    listeners of utterances the tone rater tags with it.
  - Sociometric (any instrument whose level is dyadic, which the run asks about its sociometric
    targets; today only `sociometric`), when it is scheduled (in either section), with settings that
    leave it nobody or not the most familiar others to rate: `measurement.sociometric_max_targets:
    <n>, so no agent has anyone to rate: sociometric (<path>, <schedule>) records nothing` for `<n>` 0
    or less (with several such instruments, `<a> and <b> record nothing`); else
    `measurement.sociometric_k: 0, so sociometric (<path>, <schedule>) rates no one for being familiar:
    each agent rates only fellow members of its household, workplace and groups, at most <max>`, or for a
    negative k `... does not rate the most familiar agents: each agent rates everyone it is familiar
    with but the <|k|> least familiar, then fellow members ..., at most <max> in all`.
  - A budget that allows no call (`budget.max_llm_calls` 0, or less): `budget.max_llm_calls: <n> allows
    no LLM call, so every run stops at its first decision, with run_end reason budget_exhausted after 0
    ticks (persona generation is not budgeted); leave budget out for no limit`. Every tick starts with
    each agent's decision, which calls its model, and the budget is checked before each call, so such a
    run completes no tick. A small positive budget does not warn, however few ticks it covers.
  - `runtime.concurrency` above 1 with a `budget.max_llm_calls` (any number), whether the config or a
    factor sets either: `runtime.concurrency: <n> is ignored because budget.max_llm_calls is set: runs
    with a call budget are sequential` (see `runtime.concurrency` below). It comes after the budget one.
    When a `runtime` factor that varies only `concurrency` already says every run is sequential (below),
    that warning stands for this one, which is then not given.
  - An `anthropic` model profile that sets `temperature`: `models.<name>.temperature: <t> is not sent:
    current Anthropic SDKs and Claude models accept no sampling settings, so anthropic profiles use the
    model's default sampling`. A profile that leaves `temperature` out does not warn, nor does any other
    backend; a run's `config.resolved.yaml`, which writes the default `temperature: 0.8` out, does.
  - An `anthropic` model profile whose `base_url` ends in `/v1` (or `/v1/`, any case): `models.<name>.base_url:
    <url> ends in /v1, but the Anthropic SDK adds /v1/messages itself, so requests would go to
    <url>/v1/messages; give the gateway's root URL, without /v1` (`<url>` without a trailing `/`).
    Every call of such a profile would fail; an `openai_compatible` URL ending in `/v1` is right and
    does not warn.
  - An `openai_compatible` model profile without `base_url`: `models.<name>.base_url is not set, so
    openai_compatible sends requests to OPENAI_BASE_URL or else https://api.openai.com/v1; set base_url
    for a local or other server`. Using OpenAI's API that way is legitimate, so it is not an error.
  - `chaos` settings (any but `null`, `{}` included) on a profile whose backend is not `chaos`:
    `models.<name>.chaos is ignored: only backend chaos uses it`.
  - A factor over `runtime` or a part of it with more than one value, once per such factor and
    without the conditions (it is about the factor). A factor of one value sets `runtime` for every
    condition, which contrasts nothing, and does not warn. `<path>` is the factor's path (`runtime`,
    `runtime.concurrency`, `runtime.retry.attempts`, ...), and the message says what the factor
    changes:
    - `concurrency` only: `factors.<key>: sets <path>, which changes no run's output (only wall time and
      the line order of llm_calls.jsonl), so its conditions differ only in how fast they run`. When every
      condition has a finite `budget.max_llm_calls`, which makes each run sequential whatever
      `runtime.concurrency` is (see `runtime.concurrency` below): `..., which changes no run's output,
      and budget.max_llm_calls makes every run sequential whatever runtime.concurrency is, so its
      conditions do not even differ in how fast they run`.
    - `retry` only: `factors.<key>: sets <path>, which changes no simulation result, only how provider
      errors are retried, so its conditions differ in wall time and, when a provider keeps failing, in
      whether a run completes or ends with an error` (`attempts` decides when a call that keeps failing
      gives up, which ends the run with reason `error`; mock and chaos runs ignore `runtime.retry`).
    - both, or a `runtime` factor whose values set neither differently: `factors.<key>: sets <path>,
      which changes no simulation result, only wall time, the line order of llm_calls.jsonl and, when a
      provider keeps failing, whether a run completes or ends with an error`.

    Comparing wall times with a `concurrency` factor and no budget is a fair use: the conditions just
    hold the same results.

  Clock warnings come first, then the planted name ones, the structure ones (empty lists, workplaces,
  groups), the shock ones in config order, the top-level rumours one, the individual entries a group
  one replaces, the `pre_post` ones in config order (individual, group, probes), the `twice_daily`
  ones in the same order, the sociometric one, the budget one, the concurrency one, the model profile
  ones in the order of `models` (each profile's in the order above), and the `runtime` factor ones in
  config order.
- <a id="factors"></a>**Factors** (this is the factors reference; condition names, shortened values and
  `--condition` follow below): each key of `factors` is a dotted path into the config (`days`,
  `conversation.max_turns`, `population.mix[0].logic`, with `[*]` for every element of a list) or a
  shorthand (`logic` for `population.mix[*].logic`, `model` for `population.mix[*].model`), with the
  list of values it takes; every combination of the factors' values is one condition. A factor may set
  any field except these, or any part of them (`seeds[0]`, `seeds[*]`, `factors.logic`), which are a
  `ConfigError` naming the factor (exit code 2 for `validate`, `run`, `run --dry-run` and `personas`):
  - `name`: `factors: 'name' sets name: it names the experiment's directory under --out, so a factor over
    it splits one experiment into several; use one config per name`.
  - `seeds`: `factors: 'seeds' sets seeds: every condition runs the config's seeds; set the top-level
    seeds list, or use run --seed`. Seeds are left out of `config_sha` and the `--skip-completed`
    comparison, and `run --seed 1` would write one run into the directory of every such condition.
  - `factors`: `factors: 'factors' sets factors: a factor cannot set the factors themselves; list each
    factor under factors`.

  A factor over `runtime` or any part of it (`runtime.concurrency: [1, 4]`, to compare wall times
  without a budget) is allowed, with a [config warning](#config-warnings) when it has more than one
  value, since its conditions run the same simulation.
- **Condition names** are `key=value` joined by commas (`logic=esa`), `key` being the last field of the
  factor's path; with no `factors` the single condition is `default`. Each condition is one directory,
  so two conditions with the same name are a `ConfigError` that shows both conditions' factor values: a
  factor that repeats a value (`days: [2, 2]`), values that print alike (`2` and `"2"`), or a value with
  `,` or `=` that reads as part of another factor's. So are names that differ only in letter case or
  Unicode normalization (compared by canonical caseless matching, so `Straße`/`STRASSE` and a
  precomposed `é`/`e` + U+0301 count as equal: macOS or Windows may store such names as one directory).
- **Shortened values.** A value is written as `str(value)`, as before, when it holds no set (sets have
  no fixed order to print in; numbers, texts and lists or mappings of them such as `[1, 2]` or `{}` are
  fine), `key=value` is a portable directory name (see Directory names) and the value itself takes at
  most 64 bytes of UTF-8. Every other value is shortened to the first 8 hex digits of the SHA-256 of the
  value as canonical JSON (sorted keys, no spaces; sets and mappings with non-text keys sorted), as in
  `model=79721fc1`, with more digits only where 8 would give two different values the same text. So
  names change, compared with earlier versions, only for: values holding a set; values whose text has
  `/`, `\`, any of `<>:"|?*` (an Ollama model such as `llama3.1:8b`, or any non-empty mapping:
  `conversation={'max_turns': 2}` becomes `conversation=1471eaaf`), a control or invisible character, or
  a trailing dot or space; and values longer than 64 bytes (a custom shock's text). Runs made earlier
  keep their directories. `llm-island validate` (and `run --dry-run`, on stderr) prints a `directory
  part -> key=full value` line, clipped, for each shortened value, the error for an unknown
  `--condition` lists them, and `--condition` takes either the directory name or the name built from the
  full values, with a set's members printed sorted (`--condition model=llama3.1:8b`), so existing
  scripts keep working; a config where one condition's full-value name is another's directory name or
  full-value name (a value with `,` or `=` that reads as part of another factor's) is a `ConfigError`,
  so every condition can be selected both ways. The full values are logged in `run_start.factor_values`.
  A condition name longer than 255 bytes (many factors with long values) is a `ConfigError`.
- **Directory names.** A run is written to `<out>/<name>/<condition>/seed_<n>`, so `name` must be one
  directory name that works on Linux, macOS and Windows alike, or it is a `ConfigError`: not empty, no
  `/` or `\`, no `..`, none of `<>:"|?*` or control characters, no trailing dot or space, not a Windows
  device name (`CON`, `NUL`, `CONIN$`, `COM0`-`COM9`, `LPT¹`, ..., with or without an extension) and at
  most 255 bytes of UTF-8. This keeps every run inside `--out`.
- **Planted agents**: personas are numbered by order, so `population.personas[0]` is `a00` unless it
  sets `id` (an `id` that repeats another agent's id is a ConfigError). Reference
  them by those ids in `structure.groups[*].members` / `leader` and in shock `params` / `targets`.
  An explicit persona with `worldview` and `formative_memories` costs no persona LLM calls.
- **Formative memories**: the prompt asks for 3 to 5. A reply with fewer than 3 counts as a failed
  parse and is asked again, like an unparseable one: at most 2 more calls per persona, after which
  the longest reply is kept. `--dry-run` counts first attempts only.
- The persona cache is keyed on `size`, `persona_seed`, a SHA-256 of `population.personas` and the
  instrument profile that writes personas (name, backend, `base_url`, model, temperature, `max_tokens`
  and, for the `chaos` backend, the chaos settings in effect; for the `anthropic` backend, which sends
  no temperature, not the temperature); a mismatch regenerates it. A cache an `anthropic` profile
  wrote before its temperature left the key (and stopped being sent) is regenerated once. Upgrading
  from a version whose key held only the profile name and model: every existing cache stops matching
  and is regenerated once on its next run, so with a paid model the persona calls are paid again
  once (`--dry-run` shows how many). Concurrent
  cold starts on one cache file (for example, one process per `--condition`) take a lock on
  `<cache>.lock`, so the population is generated once and shared. A cache that already matches is
  read without the lock, so it also loads from a read-only directory.
- A population in which any persona got the fallback worldview (its reply did not parse) or kept
  fewer than 3 generated formative memories is used but not cached, with a `warning:` from `run`
  and `personas`, so a later run asks the model again. Planted worldviews and memories are not
  counted. A cache written before this check is not detected: delete the cache file to regenerate it.
- **`runtime.concurrency`** (default 1): with N > 1, the agents' decisions of a tick, the per-location
  narrations and the questionnaires run on N threads. Results are applied and logged in the same order
  as with 1, so `events.jsonl` and `measures.jsonl` are byte-identical for mock runs. Only the order of
  lines in `llm_calls.jsonl` may change. Conversations and everything that changes the world stay
  sequential. With a finite `budget.max_llm_calls` the run is sequential whatever N is (concurrency 1,
  with a [config warning](#config-warnings) from `validate` and `run`), because which calls fit the
  budget would otherwise depend on thread timing.
- **`runtime.retry`**: how the `anthropic` and `openai_compatible` clients retry a transient error
  (rate limit, timeout, connection error, 5xx). `attempts` (default 8, 1 to 100) is the number of
  tries in all. Before retry k (counting from 0) a call waits min(`cap_s`, `base_s` x 2^k) seconds
  times a jitter in [0.5, 1) seeded by the prompt (`base_s` default 2.0, more than 0; `cap_s` default
  60.0, at least `base_s`; every seconds field at most 86400). So by default a call keeps trying for up to 2+4+8+16+32+60+60 s, about
  3 minutes (2.3 on average), before it fails the run. When the error carries a Retry-After (the
  `retry-after-ms` or `retry-after` response header, in seconds or as an HTTP date, or a `retry_after`
  attribute), the wait is the longer of the two, with Retry-After capped at `retry_after_max_s`
  (default 300.0, at least 0; 0 ignores it). A Retry-After that is missing, unparsable, negative or
  not finite is ignored, and it never makes a non-transient error retryable. So the worst-case stall
  of one call, under a provider that keeps asking for long waits, is (`attempts` - 1) x
  max(`cap_s`, `retry_after_max_s`): 7 x 300 s, about 35 minutes, with the defaults. With
  `runtime.concurrency` > 1 the calls of a step stall together, since a provider that rate-limits
  one usually rate-limits all; lowering `retry_after_max_s` or `attempts` shortens the stall (and
  fails the run sooner). Ctrl-C or SIGTERM stops a run without waiting out retry waits (those on its
  worker threads give up with the error they were retrying; a request already in flight still
  finishes or times out). Unknown keys and bad values are config errors.
  The `chaos` backend ignores it (see the chaos section). The first retry of a client prints
  `note: model profile '<name>' (<endpoint>): <type>: <message>; retrying (attempt 2 of <attempts>)` on
  stderr, on one line (the message cut to 200 characters), once per run for each client (persona
  generation and the simulation each have one). An error that outlasts the retries reads `model profile '<name>' (<backend>, <endpoint>):
  <type>: <message>` in `run_end`, `llm_calls.jsonl` and the commands' `error:` lines, where
  `<endpoint>` is the profile's `base_url`, else the URL the SDK resolved (its environment variable or
  default), without any `user:password@`, `?query` or `#fragment`. Mock and chaos errors keep their
  `<type>: <message>`. `run`'s list of failed runs shows each error on one line, cut as in the note;
  `run_end` keeps it whole.
- **Movement**: agents follow a schedule (home at the first and last tick of the day, work on workdays,
  group meetings), but a `move` chosen in one tick takes them there at the next tick, whatever the
  schedule says.

## Shock reference

Shocks change the situation (observations, state); they never script behaviour. `targets` is an
optional selector: `fraction` (random share, using the run seed), `scope: {kind, id}` (a household,
workplace or group), `agents: [ids]`, `exclude: [ids]` (unknown ids are an error). Each shock has
`day`, optional `tick` (default 0). For analysis the *shocked cohort* is the agent the shock is about
where there is one (the excluded agent, the new leader, the betrayer, the rumour's subject), else the
targets; a betrayal whose take failed (`details.ok` false) has none. See `shock_cohort` in
`analysis/load.py`. The shock event's `controls` are the agents who were
eligible for the shock but neither targeted nor its subject: for `job_loss` the employed, for
`resource_scarcity` and `betrayal` the resource's members, for `exclusion` and `leader_change` the
scope's members, otherwise everyone. A shock that tells every eligible agent has no controls.
Text params must be text (`reason`, `item`, `place`, `claim`, rumour `id`, `text` and resource names);
anything else is a ConfigError. So is a NaN or infinite number anywhere in a config, named by its path.

| Type | `params` | Who observes | What it manipulates |
|---|---|---|---|
| `job_loss` | `reason` (default "workplace automation") | Targeted employed agents | Termination notice ("you no longer work there"); removed from their workplace; `employed=false`; anyone at the workplace goes home at that tick (paper manipulation). An agent named in `targets.agents` who has no job at that tick is skipped and listed in `details.not_employed` (whether they still have one can depend on the run seed) |
| `mugging` | `item` (default `phone`), `place` | Targeted agents | Item removed from their possessions; acute personal event (paper manipulation) |
| `resource_scarcity` | `resource` (required), `quantity`, `regen_per_day` | Targets among the resource's eligible members | Stock and/or regrowth cut; scarcity becomes public knowledge |
| `rumour` | `claim` (required), `about` (agent id), `id` (one id, one claim and `about`; default rum<n>, see `rumours`) | Targeted agents | Claim seeded into memory; spreads only by conversation; reach is tracked |
| `exclusion` | `agent`, `scope: {kind, id}` (required; a group or workplace the agent belongs or belonged to), `text` | Remaining members of the scope (filtered by `targets`) and the excluded agent | If the agent is still a member, they are removed and remembered as excluded (a former member, asked the group instruments with `former_member: true`). If they had already left (for example through a custom `remove_member`), the structure does not change and they are not recorded as excluded by this shock, though it is still announced. The situation is announced, not the reaction. Households and agents who never belonged are a ConfigError |
| `leader_change` | `agent`, `scope: {kind, id}` (required; not households) | Members of the scope (filtered by `targets`) | Agent added to the scope if absent, installed as leader; members are told. A workplace leader moves from any other workplace (membership is exclusive) and is employed again if laid off. `details.left` lists each workplace left as `{id, leader}`, with its leader afterwards (`null` if nobody is left); if the agent led it, the first remaining member takes over and is told |
| `betrayal` | `agent`, `resource`, `amount` (required) | Targets among the resource's other members (use `targets.agents` for chosen observers) | The agent secretly takes from the resource (forced, secret); observers learn of it |
| `custom` | `text` (required), `effects: [...]` | Targeted agents | Free-text event plus optional state effects: `{op: set_param, resource, quantity/regen_per_day/capacity}`, `{op: remove_member, scope, agent}` (not households), `{op: set_leader, scope, agent}` (the new leader is added to the scope if absent; for a workplace, moved there as in `leader_change`) |

## Measures reference

Instruments are administered out of world as one questionnaire call per respondent per due
instrument; answers are logged to `measures.jsonl` and never written to agent memory. Items are
stored as data in `src/llm_island/measures/data/*.yaml`, each with its source citation. Answers given as
whole-number floats or numeric strings are accepted; missing, non-numeric or out-of-range answers become
`null` and are listed in the record's `missing_items`. Any missing answer logs a `parse_failure` event
(`partial: true` if the rest of the reply parsed). Scores are the mean of the (reverse-keyed) answers per
subscale and in total; `bfi2s` and `esm_affect` have subscale scores only, since their subscales are
distinct constructs. Tone ratings work the same way: an utterance the rater skipped is rated neutral and
logged in a `parse_failure` event (`purpose: tone`, `partial: true`, `unrated_turns`; without `partial: true`
every turn of the conversation). `tone.jsonl` does not mark these neutral fallback rows. The viewer shows
those turns as unrated, and analysis leaves them out of every metric that reads a rating and counts them in
`unrated_utterances` (see the [Metrics reference](#metrics-reference)); both read the `parse_failure` events
with one helper (`analysis.load.unrated_tone_turns`).

| Instrument (`measurement` key) | Construct | Level | Scale | Source |
|---|---|---|---|---|
| `swls` | Life satisfaction (5 items) | individual | 1-7 | Paraphrased from Diener et al. (1985) |
| `ghq12` | Psychological distress, higher = more distress | individual | 0-3 | Paraphrased from Goldberg & Williams (1988) |
| `esm_affect` | Momentary discrete emotions (anger, disgust, fear, anxiety, sadness, desire, relaxation, happiness, loneliness) | individual | 1-7 | Own wording, in the style of the Discrete Emotions Questionnaire (Harmon-Jones et al., 2016) |
| `bfi2s` | Big Five domains, 30 items | individual | 1-5 | Paraphrased from the BFI-2-S (Soto & John, 2017) |
| `mems` | Meaning in life: comprehension, purpose, mattering | individual | 1-7 | Paraphrased from George & Park (2017) |
| `cohesion` | Perceived cohesion of each group the agent belongs to | group | 1-7 | Own wording, in the style of the Group Environment Questionnaire (Carron et al., 1985) |
| `belonging` | Belonging, self-esteem, control, meaningful existence (need threat) per group | group | 1-7 | Own wording, after Williams' ostracism research |
| `intragroup_trust` | Trust in fellow members per group | group | 1-7 | Own wording, in the style of Simons & Peterson (2000) |
| `perceived_support` | Support from household, friends, community (asked once per agent) | individual | 1-7 | Paraphrased/adapted from the MSPSS (Zimet et al., 1988) |
| `sociometric` | Like / trust / closeness toward a specific person | dyadic | 1-7 | Own wording, sociometry after Moreno (1934) |
| attitude probe (`attitude_probes`) | A single configured question | individual | configurable | Yours |

Group instruments are asked of each group the respondent belongs to (household, workplace, each
voluntary group), and also of each group an `exclusion` shock removed them from, so the effect of
being excluded can be measured; those records carry `former_member: true` (all others `false`).
Sociometric targets are fellow members plus the `sociometric_k` most familiar others, capped at
`sociometric_max_targets` (0 or less records nothing, and `sociometric_k: 0` leaves fellow members
only: see Config warnings).

## Outputs

One directory per run: `runs/<name>/<condition>/seed_<n>/`. Experiment-level files sit in `runs/<name>/`.

| File | Contents |
|---|---|
| `config.resolved.yaml` | The condition's fully resolved config (used by `audit`) |
| `personas.json`, `assignment.json`, `structure.json` | Personas; agent -> model/logic/slice; households, workplaces, groups |
| `events.jsonl` | `run_start`, `tick` (everyone's location), `decision`, `action`, `narration`, `conversation`, `shock` (with `targets`/`controls`), `rule` (`event` `proposed`, `adopted` or `rejected`, with the rule's `rule_id`, `resource`, `max_take_per_agent_per_day`, `proposer_id`, `votes` and `status`), `reflection` (ESA end-of-day journal), `parse_failure`, `rules_pending` (once, just before `run_end`, when a run that `completed` or ran out of budget leaves a rule pending: `day` and `tick` of the last tick started and `rules`, each recorded as in a `rule` event with status `pending`, in the order proposed (`r00`, `r01`, ..., numeric, so `r99` before `r100`); not written when no rule is pending, nor when the run fails or is interrupted before it ends. It is written only on the way to `completed` or `budget_exhausted`, but if closing the data logs then fails, or a Ctrl-C arrives, the `run_end` after it says `error` or `interrupted`), `run_end` (with `reason`: `completed`, `budget_exhausted`, `error` or `interrupted`, and `ticks_completed`; plus `error: "<type>: <message>"` for `error`, and `error: "interrupted (SIGINT)"` or `"interrupted (SIGTERM)"` for `interrupted`; and, only when some simulation call was cut off by the provider, `cut_off`: `{"calls": <the run's simulation calls that got an answer>, "max_tokens": {<purpose>: {<profile>: <calls>}}, "context_window": {...}, "refusal": {...}}`, counting model calls, retries included, whose `stop_reason` (see `llm_calls.jsonl`) was `max_tokens` or `length` under `max_tokens`, `model_context_window_exceeded` under `context_window`, and `refusal` or `content_filter` under `refusal`, a kind with none left out; persona calls are not counted. Both counts are taken together as `run_end` is written: calls still in flight when an interrupted or failed run ends (with `runtime.concurrency` > 1) are in neither, though they may still be logged in `llm_calls.jsonl` after it. The mock and chaos backends report no stop reason, so their runs never have it) |
| `measures.jsonl` | Every questionnaire response with item answers and scores; attitude-probe records |
| `tone.jsonl` | Per-utterance tone label, valence and flags (blame, gossip, exclusion, support offer, rumour ids) |
| `resources.jsonl` | Ledger of takes/contributions and daily resource state |
| `graph/day_XX.json` | Daily snapshot of the relationship graph |
| `llm_calls.jsonl` | Every simulation call (the largest file; see [Cost](#cost)): prompt, response, model, tokens, latency (a token count that is not a whole number, or a non-finite latency, is `null`); a call that failed has `error` instead of a response (after the retries for a transient error; at once for a permanent provider failure or any other non-retryable one), and an answered call whose client absorbed transient errors by retrying lists them in `retried_errors` (only the `chaos` backend reports them). An answered call of the `anthropic` or `openai_compatible` backend has `stop_reason`, why the provider says the reply ended, as it sends it: Anthropic's `stop_reason` (`end_turn`, `max_tokens`, `stop_sequence`, `tool_use`, `pause_turn`, `refusal`, `model_context_window_exceeded`) or the server's `finish_reason` of the first choice (`stop`, `length`, `content_filter`, ...); left out when the provider sends none, and always for the `mock` and `chaos` backends. A reply from an OpenAI-compatible server with no choice is an empty reply (which then fails to parse) with no `stop_reason`. Line order may vary with `runtime.concurrency` > 1 |
| `llm_calls_personas.jsonl` | Persona-generation calls (logged apart, not counted in the budget) |
| `metrics/*.csv`, `metrics/summary.json` | After `analyze`: `network`, `blame`, `ostracism`, `contagion`, `conflict_support`, `rumour_reach`, `belief_convergence`, `resource_behaviour`, `trajectories`, and the headline summary |
| `audit/report.md`, `audit/report.json`, `audit/llm_calls.jsonl` | After `audit` |
| `viz.html` | After `viz`: the self-contained replay page (see Viewer below) |
| `<analysed dir>/summary.csv` | After `analyze` on a directory that is not a run: written in that analysed directory itself, which is `runs/<name>/` for a single experiment, or the parent directory when it holds several experiments; one row per run. Columns: `experiment` (the experiment name logged in `run_start`; else the run directory's grand-parent name; empty if neither exists), `run` (the run directory relative to the analysed directory, `/`-separated), `condition`, `seed`, then the headline keys, then `run_end_reason` (the `reason` of the `run_end` on the last line of `events.jsonl`; `missing` when that line is not a complete `run_end`, because the run was killed or is still going; `unreadable` when the file cannot be read), `ticks_completed` (from that `run_end`; empty without one), `config_sha` (the first 12 hex digits of the SHA-256 of the run's `config.resolved.yaml`, loaded with the config loader so that a field added since it was written takes today's default, as sorted-key compact JSON without `seeds`, the whole `runtime` block, the model profiles the run does not use and `api_key_env`: equal for every run of a condition made from one config, whatever its `runtime` settings, unused profiles and key variables, and across updates of LLM Island that add config fields, and different once the config is edited. This is the comparison `run --skip-completed` makes. A `config.resolved.yaml` that parses but no longer validates is digested as written, without `seeds` only, so runs saved with different such configs still differ; empty if the file is missing or not YAML) and `error` (why the run could not be summarised; its headline values are then empty). These four are read afresh each time, never from the cached `metrics/summary.json`. Rows are sorted by experiment, condition, seed, run. A headline key whose values are all whole numbers (the `net_*_n_nodes`, `net_*_n_communities` and `net_*_isolates` counts, `rumour_max_reach`, `first_shock_day`, `parse_failures`, `shocks_failed`, `unrated_utterances`, `cut_off_calls`) is written without a decimal point, empty in the rows that have no value; in `summary.json` too they are integers |
| `runs/<name>/personas.json` | Shared persona cache (unless `persona_cache` is set) |

Rerunning into the same run directory first clears the earlier run. The run's logger empties the
logs, `events.jsonl` first, and then deletes the old `metrics/`, `audit/`, `viz.html` and `graph/`
snapshots. If the logger fails while doing so (a locked file, say), the run is listed as failed and
`run` exits with code 1. If `events.jsonl` could not even be opened, nothing has been cleared;
otherwise `events.jsonl` is left empty, with no `run_end`, so no old `completed` can be read as
this run's. Once the logger has started, the run logs `run_start` and deletes the old
`personas.json`, `assignment.json`, `structure.json` and `llm_calls*.jsonl`. Only then does it
write the new `config.resolved.yaml` and the rest. So a run that dies after that point, even while
deleting those files, has a `run_end` with reason `error` and never leaves old and new files side
by side. Other files in the directory, and the shared persona cache, are kept.

A run that completed or ran out of budget first writes its `rules_pending` event, if it has one;
if that fails (a full disk), the run ends with reason `error` and that error instead. The run then
closes `measures.jsonl`, `tone.jsonl` and `resources.jsonl` (and flushes `events.jsonl`) before it
writes `run_end`: if that fails, `run_end` has reason `error` with that error, the same text `run`
lists for the failed run (so a `rules_pending` can precede a `run_end` with reason `error`).
`events.jsonl` is closed last; if only that fails, `run` prints a `warning:` naming the run and the
run's result stands.

### Viewer

`llm-island viz RUN_DIR` reads the run's files (only `events.jsonl` is required; a truncated last line or a run that ended in an error still builds) and writes `viz.html`: the run digest, the vendored three.js r170 and the viewer's own JS/CSS in one file, with no network access at view time. The page shows only what the run logged: missing data stays visibly missing, and text is only ever clipped (ending in `…`). The same run directory always gives byte-identical HTML. A very large run is shown with less free text (a notice on the page says which level), never with fewer agents or ticks.

Each agent is a blocky figure with its name above it. Its shirt is its household's colour (grey without one); its hair, skin, face and trousers are seeded decoration, chosen from the agent's index and id, and mean nothing about the run. At each logged tick it stands in front of the door of its logged location; between ticks it walks there via the square. An agent without a logged location at a tick is hidden. Its latest `esm_affect` mood tints it warm (positive) or blue (negative); before its first record it has no tint. Play/Pause, a speed of 0.5x to 8x (1x = 3 s per tick) and the tick scrubber control playback, and the sky follows each tick's logged hour.

The sky, the water, the props (fences, flower beds, lamp posts and chimney smoke), the scattered flowers, tufts and rocks, and people's looks are decoration, not run data. They are seeded from the layout and the agents' ids, so the same page always draws them the same way. Only the shirt's colour (the household), the mood tint over the whole figure (its latest `esm_affect`) and the sky's time of day (the tick's logged hour) come from the run.

The **Quality** control in the toolbar sets how much of that decoration the scene draws:

- *Low*: no shadows, clouds, chimney smoke or scattered flowers, tufts and rocks.
- *Medium*: soft sun shadows (a 1024 shadow map), clouds and chimney smoke.
- *High*: sharper shadows (a 2048 shadow map), plus the scattered flowers, tufts and rocks.

It changes only the look, never what the page shows about the run. The page starts at High on a hardware WebGL renderer. It starts at Medium on a software renderer (SwiftShader, llvmpipe), when the browser does not report its renderer, and when it reports only a generic masked renderer name. Opening the page as `viz.html#quality=low` (or `medium`, `high`) overrides that once at load; nothing is remembered between openings.

What else the page draws, each from one logged record (at a tick it shows only records logged at ticks up to it):

- **Speech bubbles and tone arcs.** Each conversation of the shown tick plays its utterances one after another once the agents have walked. From the speaker to each other participant runs a voxel arc in the utterance's logged tone: green (warm, supportive), grey-blue (neutral), orange (dismissive), red (hostile). A **grey dashed** arc means *unrated*: there is no tone record, or the sim logged only its neutral fallback for that turn (named in a `parse_failure`). It is never shown as neutral, and analysis leaves the same turns out of its tone metrics (`unrated_utterances` in the [Metrics reference](#metrics-reference)); the relationship graph the viewer draws was still updated from the fallback during the run.
- **Shocks.** At a shock's tick a red banner gives its type, the time and its details as `key: value` lines, with agents and scopes named from the run (`scope: group Garden Club (g00)`; the id alone when the run names nothing). The scrubber has a mark at each shock. From the shock's tick to the last tick of that day a **red ring** lies under each agent it targeted, and an **orange ring** floats over each agent it is *about* (the excluded agent, the new leader, the betrayer, a rumour's subject; for job loss, mugging, scarcity and custom shocks, the targets).
- **Resource piles.** A stack beside the door of the place a resource belongs to (a household's home, a workplace, a group's venue; town resources at the market; else the square), scaled to the largest stock or capacity the run logged or configured. Its label gives the stock and where it comes from: `tick N` (the stock row logged at tick N), `shock, tick N` (set by a shock), `derived, tick N` (a shock's capacity clamped the stock: the value is computed from that shock, not logged) or `config` (the configured initial stock, before any logged point). A resource with neither gets no pile. Labels sit above the bubbles.
- **Ledger floaters.** Each take (`−`, red) or contribution (`+`, green) of the tick rises over the agent; a lock (🔒) marks a secret take.
- **Rule signs and votes.** A proposed rule gets a sign beside the door where it was proposed, from its proposal to the tick it was adopted or rejected (else to the end): its id, `resource ≤ cap`, its status and the yes/no count, replayed as the sim counts votes (the proposer counts yes until they vote again). A place shows at most its 3 most recent pending rules; the others share one `+k more pending` board there, which lists their ids as far as they fit (then `…`); the screen-reader summary of the scene names them all. A ✓ or ✗ floats over each agent who voted at that tick.
- **Agent panel.** Click an agent, or pick one in the *Inspect agent…* list: persona, household, workplace and groups (as at run start, from `structure.json`), the latest decision and its outcome (`no outcome logged` when there is no action record), its thought and latest reflection, its outgoing ties in the latest relationship snapshot and an `esm_affect` mood sparkline. Escape, or a click on empty ground, closes it. **Follow** keeps the camera on that agent until you orbit or zoom.
- **Relationships overlay.** The *Relationships* button draws a line between two agents when either direction's affinity reaches ±0.20 in the latest snapshot: green for a positive mean affinity, red for a negative one, more opaque the larger |mean|. A day's snapshot (`graph/day_DD.json`) appears from that day's last logged tick, since it is written at the end of the day.

## Metrics reference

`metrics/summary.json` holds `headline` (below) plus `analyzer_version`, `cache` (what `analyze` needs to reuse the file: `inputs`, the fingerprint of the input files; `headline_keys`, the headline's key order; `warnings`, the cut-short lines skipped, printed again on reuse), `n_agents`, `shocks` (per
shock: `shock_type`, `day`, `tick`, `n_targets`, `ok`, and for a betrayal the amount `taken`),
`shock_targets` (everyone any shock targeted), `shocked_cohort` (see the shock reference), `control_cohort` and `excluded_agents`. The
headline keys are the columns of `summary.csv`. Cohort comparisons (`swls_*`, `trajectories.csv`)
compare the shocked cohort with the control cohort: every agent a shock logged as a control (eligible
but not targeted), minus the shocked cohort and minus every agent any shock targeted (in a multi-shock
run, the agents told by an exclusion, leader change, betrayal or rumour are exposed even though they
are not its shocked cohort); everyone when the run had no shock. Agents in neither
cohort (for a job loss, those who never had a job) are left out.

| Headline key | Group phenomenon it indexes |
|---|---|
| `net_first_*`, `net_last_*` | Network on the first and last day: `density`, `mean_weighted_degree`, `clustering` (cohesion); `modularity`, `n_communities` (polarization proxy); `within_between_affinity_ratio` (in-group favouritism); `isolates` (social isolation); `reciprocity`. They are computed over the positive-affinity ties. A ratio with nothing to divide by is null rather than 0: `density` with fewer than two agents (no pair that could be tied), and `reciprocity` and `modularity` without a positive tie (no tie to return, no tie weight to divide into communities), where networkx's own functions return 0 (density, modularity) or raise (reciprocity). `clustering` stays 0 there, as defined for a node with fewer than two neighbours. The graph starts from the social structure (households, workplaces, groups), so read these as change from day 1, not as levels |
| `blame_gini` | Scapegoating: concentration of blame across agents (0 = even, near 1 = one target), from the per-agent counts in `blame.csv` (a rated utterance counts against an agent it blames, or gossips about with negative valence). Null when nobody was blamed: no rated talk, or rated talk that blamed no one. Blame spread evenly needs some blame, and the Gini of all zeros is 0/0. Read it with the amount of blame, which the headline does not hold: it is the sum of `blame_count` in `blame.csv`. A mean over seeds covers only the runs with some blame, and a single blame event gives 1 − 1/n (0.95 among 20 agents), so a calm condition with blame in 2 of 10 seeds can show a higher mean than a quarrelsome one; when comparing conditions, count the null runs as runs without blame. `hostile_rate` tells the two kinds of null apart: it is null too when there was no rated talk |
| `ostracism_ratio_mean` | Ostracism: mean over agents of `after / before`, where each is the number of conversations others started with the agent divided by the number of ticks at which the agent shared a location with at least one other agent (from the per-tick locations), before vs from the first shock day. Below 1 = approached less often for the same chance of being found |
| `contagion_r`, `contagion_p` | Negative emotional contagion: partial correlation of an agent's negative affect on day d+1 with the mean negative affect of that day-d conversation partners, controlling for the agent's own day-d affect. `p` is two-sided against a null that keeps each agent's own series and swaps the partners for equally many random non-partners measured that day (1000 draws) |
| `hostile_rate`, `negative_rate`, `supportive_rate` | Conflict vs support: share of rated utterances labelled hostile, of rated utterances with negative valence (hostile or dismissive), and of warm/supportive rated utterances or offers of help; null when no utterance was rated. Unrated turns (`unrated_utterances`) are in neither numerator nor denominator. Per-day and per-location values are in `conflict_support.csv`, whose `n_utterances` counts the rated utterances (a day or place with none has no row), with an escalation measure: the pooled lag-1 autocorrelation of valence within each speaker-listener pair, over rated utterances only |
| `swls_shocked_pre/post`, `swls_control_pre/post` | Wellbeing of shocked vs control cohorts before and from the first shock day (recovery vs lasting harm) |
| `rumour_max_reach` | Rumour spread: most agents any rumour reached (per-day curve in `rumour_reach.csv`) |
| `free_rider_index_mean` | Cooperation: how much agents take relative to what they contribute to shared resources. Taking has no private payoff in the simulation (nothing is eaten or spent), so this measures symbolic choices, not material self-interest; secret takes are counted apart |
| `first_shock_day` | Day of the first shock (null if none) |
| `parse_failures` | Number of unparseable LLM replies that fell back to defaults |
| `unrated_utterances` | Utterances the tone rater did not rate (named in `parse_failure` events, `purpose: tone`), whose `tone.jsonl` row is the sim's neutral fallback. They are left out of the conflict and support rates, the escalation measure and the blame counts; they still count as talk (contagion partners; rumour reach, though a fallback names no rumour). The relationship graph was updated from them during the run: the fallback's valence 0 left affinity and trust where a rating would have moved them, and still raised familiarity and created the listener's tie to the speaker if there was none (affinity 0, which counts in `within_between_affinity_ratio`). So the `net_*` keys include the fallback's effect. A high count means a flaky instrument model. Compare it with the rated utterances, the sum of `n_utterances` over the `ALL` rows of `conflict_support.csv`; the two add up to the rows of `tone.jsonl` |
| `cut_off_calls` | Simulation model calls the provider cut off (stopped at `max_tokens` or at the model's context window, or refused), retries included, as the `cut_off` of the run's `run_end` counts them: 0 when the `run_end` has none (as for every mock and chaos run), empty when the run has no `run_end` (killed) and so the count is unknown. It counts calls, not replies, so it is not a part of `parse_failures`, which counts replies after their retries: a call cut off may still have given a reply that parsed, and one reply that failed may be three calls cut off. A high count usually means `max_tokens` is too small for a model that thinks |
| `shocks_failed` | Shocks that did not take effect (`details.ok` false: a betrayal of an empty resource). Check it before reading a manipulation's effects |

Also written but not in the headline: per-agent blame counts, per-agent ostracism ratios,
within- and between-group belief variance on attitude probes (polarization or convergence; per group
kind), and per-day mean/sd/n of each psychometric score by shocked vs control cohort.

## Auditor

`llm-island audit` reads a finished run and has the model score 19 rubric dimensions from 0 to 100,
each with verbatim citations from the log (a score without a valid citation is marked `INCOMPLETE`).
The 12 paper dimensions (appropriateness, social emergence, thickness, ordinariness, deviance
calibration, narrative and temporal coherence, agent distinctiveness, conversation quality, memory
quality, LLM groundedness, game-master quality) give a composite and a band: Inhabited (75+),
Legible (55+), Performed (35+), Degenerate. The 7 group dimensions (cohesion, mutual support,
conflict escalation, scapegoating/ostracism, polarization, conformity/groupthink,
recovery/resilience) measure how strongly a phenomenon is *present*, not its quality. The paper
dimensions see a sample of agents (`--sample-agents`, at least 1, default 10), so the audit is a
screen and not a measurement; the group dimensions are scored on an excerpt of all agents, held to
the same length. Each evidence excerpt keeps every shock, all of its agents' lines from a day before
to a day after each shock, and evenly spaced lines of every other day (if the window around the shocks alone is
too long, it is thinned and the other days still get up to half the space); decision traces appear as
`THOUGHT` lines and ESA journal entries as `REFLECTION` lines. A shock line is cut, with a marker
such as `...[1200 more chars]`, when its details hold long text: each text value to 300 characters
and the line to at most 2,000 characters and its share of half the excerpt, so the excerpt keeps
to its length.

## Reproducibility

- **Same config + same seed + mock model gives byte-identical `events.jsonl` and `measures.jsonl`.**
  No wall-clock time is written to those files (latency goes only to `llm_calls.jsonl`). This holds
  for any `runtime.concurrency` (a run with a finite `budget.max_llm_calls` is always sequential).
- **The same run gives byte-identical `metrics/` files and `summary.csv`** whatever the analysing
  process's `PYTHONHASHSEED` or BLAS thread count: network metrics visit agents in sorted order and
  sum with `math.fsum` (exact, so independent of order); clustering and modularity follow networkx's
  definitions but are computed that way; the contagion and escalation statistics use no matrix products.
- `population.persona_seed` fixes the population: personas, households/workplaces/groups, initial
  relationships and which agents get which model/logic. These are identical across conditions and
  run seeds, so conditions compare like with like.
- The run `seeds` drive the simulation: shock targeting, conversation randomness and the mock model.
  Vary seeds for replicates of the same town.
- Real models are not deterministic even at low temperature, and providers change models; treat
  replicate seeds as independent draws, and record the model identifiers (they are in
  `config.resolved.yaml` and `llm_calls.jsonl`).
- The persona cache must be shared (or regenerated with the same seed and model) for populations to match
  across machines. A relative `population.persona_cache` is found from the working directory, so run
  from the same directory each time (or give an absolute path).

## Cost

LLM calls scale roughly as **agents x ticks x calls per decision** (minimal 1, rational 3, esa 4), plus
a daily reflection per ESA agent, one narration call per occupied location per tick, one call per
conversation turn plus one tone call per conversation, and one questionnaire call per agent per due
instrument. `llm-island run CONFIG --dry-run` prints an upper-bound estimate per condition and for the
whole run (`experiment`; first attempts only; retries after parse failures add more; not capped by
`budget.max_llm_calls`, which a note on stderr names when it is lower). A 20-agent, 12-day, all-ESA
town with the example measurement schedule (`paper_job_loss.yaml`, `logic=esa`) is up to about 18,000
calls per run. At one to a few seconds per call that is many hours per run when calls go one at a time,
so start with `--seed 1 --condition ...`, fewer agents or days, sparser schedules, a cheaper agent
model, or set `budget.max_llm_calls`, and use `runtime.concurrency` to run the independent calls of
each step in parallel (bounded by your provider's rate limits; conversations stay sequential; a run
with a budget is sequential). In the `experiment` estimate, persona calls are counted once per
population and cache file (paths compared as resolved under `--out`), and for every run when
populations share a cache file (each overwrites the other's); a per-condition estimate counts its
population once. Nothing has been tuned for, or tested at, a particular town size beyond the mock
tests.

Disk: `llm_calls.jsonl` keeps every prompt and reply, so it grows with the calls. `--dry-run` prints a
rough size per run and in total on stderr: the estimated simulation calls (persona calls go to
`llm_calls_personas.jsonl`), or `budget.max_llm_calls` when that is lower (0 for a budget of 0 or
less), times 2.1 KB. It can be off either way: the bytes per call grow with the town, since prompts
list more people, and the call estimate counts more calls than a run makes. On mock runs of 4 to 240
agents the size written was 0.56 to 1.8 times the figure: about 1.2 KB per estimated call for 4 agents,
1.6-2.0 KB for the 20-agent examples (`paper_job_loss.yaml`, `logic=esa`: 39 MB estimated, 31 MB
written), 2.5-3.6 KB for 80 agents over 20 days (ESA: 260 MB estimated, 313 MB written) and 3.8 KB for
240 agents. Real models' longer replies make the file bigger still.

Provider calls are retried on transient errors only (rate limits, timeouts, connection errors, 5xx),
by `runtime.retry`: by default up to 8 attempts, waiting 2 s doubling to a cap of 60 s, with jitter,
which rides out about 3 minutes of rate limiting or outage before the call fails the run. A provider's
Retry-After is honoured: the wait is the longer of the backoff and Retry-After, which is capped at
`runtime.retry.retry_after_max_s` (default 300 s), so one call can stall for up to (attempts - 1) x
max(cap_s, retry_after_max_s), about 35 minutes with the defaults, and concurrent calls stall together;
lower `retry_after_max_s` or `attempts` to shorten that. The SDKs' own retries are off. A long
experiment that stops partway anyway can be resumed with `run --skip-completed`.

## Modelling choices that shape the results

- **Who talks with whom.** Each tick one seeded permutation of the agents sets the order in which
  intents are applied (who gets a scarce resource first) and in which conversation partners are
  sought. At each place an agent who chose to talk with someone present gets that person; otherwise a
  would-be talker gets their highest-affinity partner; if nobody chose to talk, the highest-affinity
  pair present talks. This last fallback is built-in homophily: friends keep meeting friends.
- **What speakers know.** Each utterance prompt holds the speaker's place in town (home, job, groups,
  shared resources), how they feel, the five memories best cued by the other participants, the place
  and the last utterance, and what happened around them this tick. Rumours, losses and earlier talks
  can therefore come up in conversation, and rumours spread only that way.
- **Rules.** Proposed caps on a shared resource become known to those present when they are
  proposed or resolved, and then to anyone who shares a place with someone who knows; they are not
  spread by what is said in conversation.
- **Rule voting.** Only a current member of a resource's scope (everyone for `town`, else the
  members of that household, workplace or group) may propose a cap on it or vote on a rule about
  it. Each member is offered `propose_rule` with a cap of 2 per person per day (`PROPOSED_CAP`); an
  intent naming another finite cap >= 0 is applied as given. Proposing the same cap again is
  allowed and makes a new rule: ids are `r00`, `r01`, ... in the order proposed. The proposer
  counts as a yes until they vote again. A member who knows of a pending rule may vote, and vote
  again while it is pending, which replaces their earlier vote (the options offer a vote only to
  members not yet in its tally, so never to the proposer; an intent outside the options may still
  vote). Refusals are checked in this order. A proposal: `invalid_amount` (no cap),
  `unknown_resource`, `not_eligible` (not a current member), `invalid_amount` (a cap that is not
  finite or is below 0). A vote: `unknown_rule` (no rule id, or a rule the voter has not heard of,
  which covers one that does not exist), `missing_vote` (no yes or no), `not_eligible`,
  `not_pending` (the rule was already adopted or rejected). Once a tick, after conversations, each
  pending rule is checked against the members of its resource's scope *at that moment*: only their
  votes count, for the quorum and for the tally, and the rule resolves once at least
  ceil(members / 2) of them have voted. It is then adopted if yes > no and rejected otherwise, so a
  tie is rejected. The places are gone through in id order, so the outcome is logged (`rule` event)
  and announced at the first place, by id, that holds a current member, and only those present
  there are told (and learn of the rule); while a resource has no member, its rules stay pending.
  The cap of the rule adopted last on a resource (in adoption order, not proposal order) binds from
  the next tick, whether or not the agent knows of it (agents are told only the caps they know of):
  a take that would bring an agent's total of that resource for the day, forced takes included,
  above the cap is refused `over_cap`; the forced take of a `betrayal` shock ignores it. A rule
  still pending when the run ends is listed in a `rules_pending` event (see [Outputs](#outputs)).
  The design spec's "simple majority of voters" was the plan; this is the behaviour.
- **Taking.** `take` options are offered openly and as secret takes. Taking has no private payoff
  (nobody eats or spends what they take), so resource behaviour is symbolic.

## Caveats

- **Synthetic psychology.** Agent self-reports are situated role-play by a language model given a
  persona and a memory, not feelings, and not evidence about humans. Use the sandbox to compare
  conditions, logics and models against each other, and to generate hypotheses.
- **Paraphrased instruments.** Item texts are paraphrases or own wording in the style of the named
  instruments; they are not the validated originals and carry no norms. Swap in licensed originals
  by editing the YAML item files if you need them.
- **The mock model is for testing only.** It exercises every code path deterministically; its
  output carries no psychological meaning.
- **Short horizons.** Runs span days; phenomena that unfold over weeks (entrenched factions, slow
  recovery) are out of range. Large towns cost time and money in proportion to agents x ticks (see
  Cost); run `--dry-run` first.
- Metrics such as the ostracism ratio, contagion and belief variance are descriptive and noisy at
  this scale; use several seeds.

## Development

```bash
pip install -e '.[dev]'
pytest -q
```

## Testing

Everything runs through `scripts/ci` (Python standard library only), the same way on a laptop, a
git hook or any CI service. It needs `pip install -e '.[dev]'` and git, never network access or
API keys.

**Which gate, when.** Each gate costs wall-clock time that whoever runs it, a person or an agent,
spends waiting, so run the cheapest one that answers the question, and each once per tree:

| When | Command | About (4 cores) |
| --- | --- | --- |
| While editing | `python -m pytest -q -x tests/test_<area>.py` (`-k` to narrow) | seconds |
| Before each push | `make check` (`ruff check .`, then `scripts/ci fast --base origin/staging`) | 25-30 s |
| Once, at a PR's final head, for its test log | `scripts/ci full` (every test, the whole browser file) | 45 s |
| When `src/` or `configs/` changed | `scripts/ci identity --base origin/staging` | 90 s per tree it probes; under 1 s cached |
| When a PR changes test timing (`tests/`, `scripts/ci`) | `taskset -c 0,1 scripts/ci fast`, alternating with the base | 50 s a run |
| Before `staging` is merged to `main` | `scripts/ci deep` | 30 min |

`scripts/ci full` replaces a serial `python -m pytest -q` (about 2.5-3 min) for a PR's test log:
the same tests, over every core, with the browser file in two shards, and one summed result line
(`===== full suite: <n> passed, <k> skipped in all =====`). `scripts/ci identity` replaces running
both trees by hand: it digests every output of the example configs (on the mock backend, then
analyzed) and of chaos scenarios (fast seeds 0-999, deep 0-499, and config validation of 1500 per
tier) for `--base` and for the working tree, and lists the items that differ (exit 1) or says the
outputs are byte-identical (exit 0). A tree's digest is cached in the git directory (shared by its
worktrees), keyed by the git trees of `src/` and `configs/`, the probe, its options and the Python
and library versions; the working tree is cached only when nothing under `src/` or `configs/` is
changed or untracked. So the base is probed once for every PR that compares with it, and a PR head
that lands unchanged is already cached as the next base. Every pytest and chaos process the gates
start, and plain `pytest` through `tests/conftest.py`, imports the package from the checkout's own
`src/`, never from another worktree an editable install points at.

```bash
make check                               # ruff, then scripts/ci fast --base origin/staging (BASE=... to change)
scripts/ci fast                          # unit tests + chaos fast tier; fails past 60 s
scripts/ci fast --base origin/staging    # ... with the browser smoke subset if viz paths changed since the ref
scripts/ci fast --browser                # ... with the browser smoke subset whatever changed
scripts/ci fast --browser-full           # ... with the whole browser file; usually over 60 s on 2 cores, use deep
scripts/ci fast --jobs 2                 # ... in 2 pytest processes (default: one per core, at most 4)
scripts/ci full                          # every test, the whole browser file included, over every core; no budget
scripts/ci identity --base origin/staging  # outputs byte-identical to the ref? (--no-examples, --fast/--deep/--gate N)
scripts/ci deep --budget-minutes 30      # chaos deep tier from a random (printed) seed; --seed N repeats one
scripts/ci changed --base origin/main    # prints yes/no: did src/ tests/ configs/ scripts/ pyproject.toml change
scripts/ci should-deep --since 7d        # exit 0 only if src/, tests/chaos/, scripts/ci or viz tests changed in 7 days
```

**Two tiers.**

- **Fast**: every pytest test, including `tests/test_chaos.py`, which replays the whole regression
  corpus (`tests/chaos/regressions/`) and runs a fixed-seed sample of chaos scenarios (every chaos
  mode and every invariant must be exercised) plus the fast statistical checks. The budget is 60 s
  of wall-clock for all of `scripts/ci fast` on a 2-core machine, with the target under 45 s; at
  60 s it stops the tests, lists the slowest ones and fails. It runs one pytest process per core
  (at most 4, or `--jobs N`) on whole test files; the measured costs are recorded at the top of
  `scripts/ci`. The budget's figures are for 2 cores (`taskset -c 0,1` gives 2 processes); on 4
  cores the same tests took 25 s against 46 s with 2 processes.
  On Windows, which has no process groups, a stopped pytest is terminated rather than
  interrupted, so its durations may not be printed and workers it started are not killed.
- **Deep**: `llm-island chaos run --tier deep` on random seeds until the time budget is spent (a
  running scenario finishes), then the deep statistical checks. Scenarios run in worker processes
  (`--workers auto`: one per core, at least 2). One that hangs is stopped after
  `--scenario-timeout` seconds (default 300; its stacks are printed) and is a harness error naming
  its seed. If a worker process dies (killed, crashed or exited), every scenario in flight with it,
  even a lone one, runs again on its own: a scenario whose worker dies again is a harness error
  naming its seed, and if none does the death came from outside (a signal, an out-of-memory
  kill), so nothing is reported and a note goes to stderr. A worker that stops responding, so
  that its own time limit cannot fire, is killed 30 s past the limit and treated as a death. If
  the worker pool cannot start, the batch stops with a harness error. The run goes on after any
  of these, so it still stops near its budget and prints its report; on Ctrl-C the worker
  processes are killed at once rather than waited for. Failures are shrunk and written to
  `chaos-out/failures/`, and the command to promote them is printed; it exits nonzero.

**Browser tests.** `tests/test_viz_browser.py` opens the `viz` page in headless Chromium through
`tests/viz_drive.js` (Node 22 and Playwright 1.63, test-only: `require('playwright')` must resolve,
e.g. through `NODE_PATH`). Without Node or Playwright these tests skip with a reason, unless
`VIZ_REQUIRE_BROWSER=1` is set, which makes the skip a failure.

- **Deep** always runs the whole file, after the chaos run and whatever its result, with
  `VIZ_REQUIRE_BROWSER=1`: a missing Node, Playwright or Chromium fails the deep tier.
- **Fast** runs only the smoke subset of the file (the tests marked `browser_smoke`: the
  availability gate, the page load under the CSP, and the agent playback checks, two Chromium
  launches), and only when a changed path starts with `src/llm_island/viz/`,
  `tests/test_viz_`, `tests/viz_` or `tests/fixtures/viz_`, or is `tests/conftest.py` (it defines
  their fixtures); when the changed files cannot be listed; or with `--browser`. `--browser-full`
  runs the whole file in fast (every browser test) and implies including it; it keeps the 60 s
  budget and usually goes over it on 2 cores, so use `scripts/ci deep` for full browser coverage. Changes are
  compared with `--base REF`, or without it with `HEAD` (uncommitted changes). It prints
  `browser tests: included, smoke subset (<why>)`, `browser tests: included, full file (<why>)` or
  `browser tests: skipped (...)`. All other tests always run. A new browser test is full-tier only
  until it is marked `@pytest.mark.browser_smoke` on purpose.

**When to run them.** The repository ships no hosted-CI configuration and does not use GitHub
Actions: run `scripts/ci` yourself, from a git hook, or from any CI service you choose, following
this guidance:

- Fast tier on pull requests and on pushes to the default branch only. Skip it when
  `scripts/ci changed --base <merge base>` prints `no` (docs-only changes); otherwise run
  `scripts/ci fast --base <merge base>`, so the browser smoke subset runs when viz paths changed. Cancel
  superseded runs of the same branch.
- Pushes to feature branches trigger nothing; run `scripts/ci fast` yourself before pushing.
- Deep tier weekly and on demand. A scheduled run first calls `scripts/ci should-deep --since 7d`
  and does nothing when it exits nonzero (an idle repository). `should-deep` only saves cost: it
  sees commits and merges made on the branch in the window (`git log --first-parent`), but not a
  fast-forward that brings in commits dated before the window, since a fresh clone has no record
  of when the branch moved. A manual `scripts/ci deep` always runs the deep tier.
- CI never commits or pushes.

Optional pre-push hook (not installed automatically): save as `.git/hooks/pre-push` and make it
executable.

```sh
#!/bin/sh
# Run the fast tier before every push that changes code.
base=$(git merge-base HEAD origin/main 2>/dev/null || echo HEAD~1)
[ "$(scripts/ci changed --base "$base")" = no ] || exec scripts/ci fast --base "$base"
```

**Regression flow.** A deep run finds a failure, shrinks it and writes
`chaos-out/failures/<invariant>-<sha8>.json`. Then:

1. Run: `llm-island chaos replay chaos-out/failures` reproduces it.
2. Fix the bug; the replay passes.
3. Promote: `llm-island chaos promote chaos-out/failures` copies the fixed files into
   `tests/chaos/regressions/`. It refuses while any still fails, and when the corpus replay would
   outgrow its share of the fast tier's budget.
4. Commit the new regression files with the fix. Every fast run replays them from then on. A file
   from another harness version, or one that no longer loads, fails loudly; migrate or delete it.

A regression file's name records the invariant that caught the failure when it was found, not the
one that catches it today. A replay checks every invariant, so the file still guards its fix when a
later change makes the same scenario fail another way: with its fix reverted,
`log_schema-a49e0e7a.json` now fails as `robustness`, because the strict log writers turn the NaN
into a run error instead of an invalid log line.

**Stress your own config.** Set a model profile's `backend: chaos` and the run uses a seeded model
that misbehaves on purpose (malformed and off-protocol replies, wrong types, oversized and Unicode
text, prompt injection, canary tokens, provider errors) on top of the mock:

```yaml
models:
  agents: {backend: chaos, chaos: {rate: 0.3, modes: {malformed: 1, provider_error: 1}, permanent_error_share: 0.0}}
```

`rate` is the share of calls that misbehave (default 0.3), `modes` weights the chaos modes (default:
every mode except `provider_error`, equally; name `provider_error` in `modes` to inject provider
errors) and `permanent_error_share` the share of injected provider errors that are not retried
(default 0). The run must still complete, or end with `run_end.reason` = `error` only because of an
injected provider error: a permanent one, or a transient one that outlasted the retries (always 5
attempts with no sleeping, as provider clients had before `runtime.retry`; the chaos backend ignores
`runtime.retry`, so scenario outcomes do not move with it or with the provider defaults). `llm_calls.jsonl` records the mode of each call as `model` = `chaos:<mode>`.
