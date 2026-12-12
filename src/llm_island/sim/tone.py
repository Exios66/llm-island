"""Batched tone rating of a whole conversation (one LLM call)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Literal

from llm_island.llm.base import complete_json
from llm_island.prompts import render
from llm_island.sim.conversation import Conversation

LABELS = ("warm", "supportive", "neutral", "dismissive", "hostile")


@dataclass
class ToneRating:
    turn: int
    speaker_id: str
    label: Literal["warm", "supportive", "neutral", "dismissive", "hostile"] = "neutral"
    valence: int = 0
    blame: str | None = None
    gossip_about: str | None = None
    exclusion: bool = False
    support_offer: bool = False
    mentions: list[str] = field(default_factory=list)
    rumour_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _valence(v) -> int:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(f):
        return 0
    return max(-2, min(2, int(round(f))))


def _flag(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() == "true"
    return v is True


def _turn(v) -> int | None:
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if math.isfinite(f) and f == int(f) else None


def _match(ratings: list, turns: list[int]) -> dict[int, dict]:
    """Ratings keyed by utterance turn; empty when nothing can be matched.

    By their `turn` field: 0-based as asked, or 1-based when every rating is off by one.
    When no `turn` matches, by position if there is exactly one rating per utterance.
    """
    items = [r for r in ratings if isinstance(r, dict)]
    by_turn: dict[int, dict] = {}
    for item in items:
        t = _turn(item.get("turn"))
        if t is not None:
            by_turn.setdefault(t, item)
    expected = set(turns)
    got = set(by_turn)
    if got and got <= {t + 1 for t in expected} and not got <= expected:
        return {t - 1: by_turn[t] for t in got}
    matched = {t: item for t, item in by_turn.items() if t in expected}
    if matched:
        return matched
    if len(items) == len(turns):
        return dict(zip(turns, items))
    return {}


def rate_conversation(
    client,
    conv: Conversation,
    names: dict[str, str],
    rumours: list[dict],
    *,
    max_tokens: int | None = None,
) -> tuple[list[ToneRating], bool]:
    """One rating per utterance; `ok` is False when the reply could not be parsed or matched."""
    if not conv.utterances:
        return [], True
    neutral = [ToneRating(u.turn, u.speaker_id) for u in conv.utterances]
    by_name = {n.strip().lower(): i for i, n in names.items()}
    known_rumours = {str(r["id"]) for r in rumours}

    def to_id(v) -> str | None:
        return by_name.get(v.strip().lower()) if isinstance(v, str) else None

    rumour_lines = "\n".join(f"- rumour {r['id']}: {r['claim']}" for r in rumours) or "(none)"
    transcript = "\n".join(f"[{u.turn}] {names[u.speaker_id]}: {u.text}" for u in conv.utterances)
    prompt = render("tone", rumours=rumour_lines, transcript=transcript)
    data = complete_json(client, prompt, purpose="tone", required=("ratings",),
                         max_tokens=max_tokens)  # fmt: skip
    if data is None or not isinstance(data["ratings"], list):
        return neutral, False

    raw = _match(data["ratings"], [u.turn for u in conv.utterances])
    if not raw:
        return neutral, False

    out: list[ToneRating] = []
    for base in neutral:
        item = raw.get(base.turn)
        if item is None:
            out.append(base)
            continue
        label = item.get("label")
        mentions = item.get("mentions")
        rids = item.get("rumour_ids")
        out.append(
            ToneRating(
                turn=base.turn,
                speaker_id=base.speaker_id,
                label=label if label in LABELS else "neutral",
                valence=_valence(item.get("valence")),
                blame=to_id(item.get("blame")),
                gossip_about=to_id(item.get("gossip_about")),
                exclusion=_flag(item.get("exclusion")),
                support_offer=_flag(item.get("support_offer")),
                mentions=[i for i in map(to_id, mentions) if i] if isinstance(mentions, list) else [],
                rumour_ids=[str(r) for r in rids if str(r) in known_rumours]
                if isinstance(rids, list)
                else [],
            )
        )
    return out, True
