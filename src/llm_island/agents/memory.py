"""Associative memory with recency/importance/relevance retrieval."""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "had", "has", "have", "he",
    "her", "his", "i", "in", "is", "it", "its", "me", "my", "of", "on", "or", "our", "she", "so",
    "that", "the", "their", "them", "they", "this", "to", "was", "we", "were", "what", "when",
    "which", "who", "will", "with", "you", "your",
})  # fmt: skip
_TOKEN = re.compile(r"[a-z0-9]+")
RECENCY_DECAY = 0.97


def _tokens(text: str) -> frozenset[str]:
    return frozenset(t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS)


@dataclass
class MemoryEntry:
    tick: int
    text: str
    importance: float
    kind: str


class AssociativeMemory:
    def __init__(self) -> None:
        self._entries: list[MemoryEntry] = []
        self._tokens: list[frozenset[str]] = []

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, tick: int, text: str, importance: float = 0.5, kind: str = "observation") -> MemoryEntry:
        text = str(text)  # defensive: validation keeps non-text out, but a memory must never crash a run
        entry = MemoryEntry(tick, text, min(1.0, max(0.0, float(importance))), kind)
        self._entries.append(entry)
        self._tokens.append(_tokens(text))
        return entry

    def retrieve(self, query: str, k: int, now_tick: int) -> list[MemoryEntry]:
        q = _tokens(query)
        nq = len(q)
        scored = []
        for idx, (e, toks) in enumerate(zip(self._entries, self._tokens)):
            # Jaccard relevance |q & toks| / |q | toks|, the union's size counted rather than built
            shared = len(q & toks) if q else 0
            relevance = shared / (nq + len(toks) - shared) if shared else 0.0
            recency = RECENCY_DECAY ** (now_tick - e.tick)
            score = 0.4 * recency + 0.3 * e.importance + 0.3 * relevance
            scored.append((score, e.tick, idx, e))
        # (score, tick, idx) is unique by idx, so the k largest come in the order a full
        # descending sort on it gives
        return [s[3] for s in heapq.nlargest(max(k, 0), scored, key=lambda s: (s[0], s[1], s[2]))]

    def recent(self, n: int) -> list[MemoryEntry]:
        return self._entries[-n:] if n > 0 else []

    def all(self) -> list[MemoryEntry]:
        return list(self._entries)
