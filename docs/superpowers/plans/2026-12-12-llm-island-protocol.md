# LLM Island — Prompt/Response Protocol (binding for all tasks)

Every LLM call goes through `complete`/`complete_json` with a `purpose`. Prompts
are rendered from `src/llm_island/prompts/*.txt`. The deterministic `MockLLM`
(Task 2) relies ONLY on the textual markers below, so every prompt template
that a later task writes MUST use them exactly. Real models see the same text.

## Markers in prompts

| Purpose | Marker the prompt MUST contain | Mock reads |
|---|---|---|
| `intent` | one line per allowed action: `- option: <JSON intent skeleton>` e.g. `- option: {"kind": "move", "destination": "cafe"}` | picks one option line (seeded), returns its JSON plus `"text"` |
| `questionnaire` | a line `## Items`; after it one line per item `- [<item_id>] <item text>`; somewhere a line `Scale: <lo> (<lo anchor>) to <hi> (<hi anchor>)` | answers every item id with an int in [lo, hi] |
| `tone` | a line `## Transcript`; after it one line per utterance `[<turn>] <speaker name>: <text>` | one rating per turn |
| `audit` | evidence lines prefixed `[E<n>]`; a line `## Dimensions` followed by `- <dimension_id>: ...` lines | scores each dimension, citing up to 2 existing `[E<n>]` refs |
| others | none | generic JSON (below) |

## Mock negativity rule
`NEGATIVE_CUES = ("terminated", "fired", "laid off", "stolen", "mugged", "scarce", "shortage", "betray", "excluded", "removed from", "hostile", "blame")`.
`cues` = number of cue occurrences (case-insensitive) in the prompt text BEFORE
the `## Items` / `## Transcript` marker (so item wording never triggers it).
For questionnaires, an item is a *distress item* if its text contains any of
`NEGATIVE_ITEM_WORDS = ("worr", "sad", "unhappy", "depress", "strain", "anx", "angry", "anger", "lonel", "afraid", "fear", "nervous", "lost", "excluded", "rejected", "ignored", "hostile", "tense", "disgust", "unhelp", "worthless", "bad")`.
Baseline answer = seeded value near the scale midpoint+1 for non-distress
items and midpoint−1 for distress items; then non-distress items shift DOWN by
`min(cues, 3)`, distress items shift UP by `min(cues, 3)`; clamp to [lo, hi].
For tone, an utterance containing a cue gets `valence: -1`, label `dismissive`
(or `hostile` with valence -2 if it contains "hostile" or "blame").

## Response JSON by purpose
- `intent` → `{"kind", ...fields from the option..., "text"}`
- `utterance` → `{"text": str, "end": bool}`
- `tone` → `{"ratings": [{"turn": int, "label": "warm|supportive|neutral|dismissive|hostile", "valence": -2..2, "blame": name|null, "gossip_about": name|null, "exclusion": bool, "support_offer": bool, "mentions": [name], "rumour_ids": [id]}]}` (names, not ids; the caller maps names→ids)
- `questionnaire` → `{"answers": {"<item_id>": int}}`
- `persona_worldview` → `{"worldview": str, "reaction_style": str, "occupation": str}`
- `persona_memories` → `{"memories": [str, ...]}` (3–5)
- `appraisal` → `{"text": str, "emotion": str, "valence": float(-1..1), "arousal": float(0..1)}`
- `options` → `{"options": [str, ...]}`
- `self_perception`, `situation_perception`, `narration`, `reflection` → `{"text": str}`
- `audit` → `{"scores": {"<dimension_id>": {"score": 0..100, "rationale": str, "citations": ["E<n>", ...]}}}`
- any other purpose → `{"text": str}`

## Determinism
Never use Python's builtin `hash()` for seeding (it is randomized per process);
use `zlib.crc32` of a UTF-8 string. Iterate agents in sorted id order. Write
JSONL with `sort_keys=True`.
