"""Deterministic mock LLM relying only on the textual markers of the prompt protocol."""

from __future__ import annotations

import functools
import json
import random
import re
import zlib

from llm_island.llm.base import LLMResponse

NEGATIVE_CUES = (
    "terminated", "fired", "laid off", "stolen", "mugged", "scarce", "shortage",
    "betray", "excluded", "removed from", "hostile", "blame",
)  # fmt: skip
NEGATIVE_ITEM_WORDS = (
    "worr", "sad", "unhappy", "depress", "strain", "anx", "angry", "anger", "lonel",
    "afraid", "fear", "nervous", "lost", "excluded", "rejected", "ignored", "hostile",
    "tense", "disgust", "unhelp", "worthless", "bad",
)  # fmt: skip

_MARKERS = ("## Items", "## Transcript")
_SCALE_RE = re.compile(r"Scale:\s*(-?\d+)\s*\(.*?\)\s*to\s*(-?\d+)")
_ITEM_RE = re.compile(r"^- \[([^\]]+)\]\s*(.*)$")
_TURN_RE = re.compile(r"^\[(\d+)\]\s*([^:]+):\s*(.*)$")
_OPTION_RE = re.compile(r"^- option:\s*(\{.*\})\s*$")
_EREF_RE = re.compile(r"\[E(\d+)\]")
_DIM_RE = re.compile(r"^- ([A-Za-z0-9_\-]+):")

_PHRASES = [
    "The day goes on quietly.", "Everyone seems to be getting by.",
    "A few people chat near the square.", "Nothing much changes, but spirits hold.",
    "There is a sense of routine in town.", "Folks keep an eye on one another.",
]  # fmt: skip


def count_cues(text: str) -> int:
    low = text.lower()
    return sum(low.count(c) for c in NEGATIVE_CUES)


def _preamble(prompt: str) -> str:
    cut = len(prompt)
    for m in _MARKERS:
        i = prompt.find(m)
        if i != -1:
            cut = min(cut, i)
    return prompt[:cut]


def _after(prompt: str, marker: str) -> list[str]:
    i = prompt.find(marker)
    return [] if i == -1 else prompt[i + len(marker):].splitlines()


# Pure functions of their arguments, memoised: a run asks the same items and offers the same
# options thousands of times (Task H5). Bounded, so a long chaos batch cannot grow them freely.
@functools.lru_cache(maxsize=4096, typed=True)
def _wobble(seed: int, item_id: str) -> int:
    """A questionnaire item's noise: a function of (seed, item id) only. The cache is typed: the
    seed is formatted into the key text, so 1, 1.0 and True (equal, same hash) give other noise."""
    return random.Random(zlib.crc32(f"{seed}|questionnaire|{item_id}".encode())).choice([-1, 0, 0, 1])


@functools.lru_cache(maxsize=4096)
def _negative_item(text: str) -> bool:
    """Whether a (lower-cased) item text is worded negatively."""
    return any(w in text for w in NEGATIVE_ITEM_WORDS)


@functools.lru_cache(maxsize=4096)
def _option(raw: str) -> dict:
    """An offered option, parsed. Shared between calls: callers take a shallow copy before
    changing it, which is enough because options are flat (scalars only); a nested field would
    be shared, and changing it would change every later reply."""
    return json.loads(raw)


class MockLLM:
    """Deterministic test model. Thread-safe: it keeps no state between calls (each reply
    comes from a generator seeded by the seed, the purpose and the prompt)."""

    def __init__(self, name: str, seed: int):
        self.name = name
        self.seed = seed

    def _rng(self, purpose: str, text: str) -> random.Random:
        return random.Random(zlib.crc32(f"{self.seed}|{purpose}|{text}".encode()))

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        rng = self._rng(purpose, prompt)
        handler = getattr(self, f"_p_{purpose}", None)
        data = handler(prompt, rng) if handler else {"text": rng.choice(_PHRASES)}
        text = json.dumps(data, sort_keys=True)
        return LLMResponse(
            text=text,
            model="mock",
            input_tokens=len(prompt.split()),
            output_tokens=len(text.split()),
            latency_s=0.0,
        )

    def _p_intent(self, prompt, rng):
        options = []
        for line in prompt.splitlines():
            m = _OPTION_RE.match(line.strip())
            if m:
                try:
                    options.append(_option(m.group(1)))
                except ValueError:
                    pass
        choice = dict(rng.choice(options)) if options else {"kind": "rest"}
        choice["text"] = rng.choice(_PHRASES)
        return choice

    def _p_utterance(self, prompt, rng):
        return {"text": rng.choice(_PHRASES), "end": rng.random() < 0.3}

    def _p_tone(self, prompt, rng):
        ratings = []
        for line in _after(prompt, "## Transcript"):
            m = _TURN_RE.match(line.strip())
            if not m:
                continue
            turn, text = int(m.group(1)), m.group(3)
            low = text.lower()
            r = {
                "turn": turn, "label": "neutral", "valence": 0, "blame": None,
                "gossip_about": None, "exclusion": False, "support_offer": False,
                "mentions": [], "rumour_ids": [],
            }  # fmt: skip
            if "hostile" in low or "blame" in low:
                r.update(label="hostile", valence=-2)
            elif count_cues(text):
                r.update(label="dismissive", valence=-1)
            else:
                label = rng.choice(["warm", "supportive", "neutral"])
                r.update(label=label, valence=0 if label == "neutral" else 1,
                         support_offer=label == "supportive")  # fmt: skip
            ratings.append(r)
        return {"ratings": ratings}

    def _p_questionnaire(self, prompt, rng):
        shift = min(count_cues(_preamble(prompt)), 3)
        m = _SCALE_RE.search(prompt)
        lo, hi = (int(m.group(1)), int(m.group(2))) if m else (1, 5)
        mid = (lo + hi) // 2
        lines = _after(prompt, "## Items")
        answers = {}
        for line in lines:
            im = _ITEM_RE.match(line.strip())
            if not im:
                continue
            item_id, text = im.group(1), im.group(2).lower()
            # Noise depends on (seed, item id) only, so a changed preamble shifts
            # answers by the cue effect alone and item wording never matters.
            wobble = _wobble(self.seed, item_id)
            if _negative_item(text):
                v = mid - 1 + wobble + shift
            else:
                v = mid + 1 + wobble - shift
            answers[item_id] = max(lo, min(hi, v))
        return {"answers": answers}

    def _p_persona_worldview(self, prompt, rng):
        return {
            "worldview": rng.choice(["Pragmatic and community-minded.", "Wary but fair-minded."]),
            "reaction_style": rng.choice(["calm", "restless", "withdrawn", "outspoken"]),
            "occupation": rng.choice(["baker", "teacher", "mechanic", "nurse", "farmer"]),
        }

    def _p_persona_memories(self, prompt, rng):
        return {"memories": [f"I remember {rng.choice(_PHRASES).lower()}" for _ in range(rng.randint(3, 5))]}

    def _p_appraisal(self, prompt, rng):
        return {
            "text": rng.choice(_PHRASES),
            "emotion": rng.choice(["calm", "worried", "content", "curious"]),
            "valence": round(rng.uniform(-1, 1), 2),
            "arousal": round(rng.random(), 2),
        }

    def _p_options(self, prompt, rng):
        return {"options": [rng.choice(_PHRASES) for _ in range(3)]}

    def _p_audit(self, prompt, rng):
        cut = prompt.find("## Dimensions")
        evidence = prompt if cut == -1 else prompt[:cut]
        refs = sorted({f"E{n}" for n in _EREF_RE.findall(evidence)}, key=lambda r: int(r[1:]))
        scores = {}
        for line in _after(prompt, "## Dimensions"):
            m = _DIM_RE.match(line.strip())
            if not m:
                continue
            k = min(2, len(refs))
            scores[m.group(1)] = {
                "score": rng.randint(30, 70),
                "rationale": rng.choice(_PHRASES),
                "citations": rng.sample(refs, k),
            }
        return {"scores": scores}
