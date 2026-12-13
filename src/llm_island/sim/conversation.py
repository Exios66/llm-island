"""Forming and running conversations among co-located agents."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from llm_island.agents.agent import Agent
from llm_island.agents.intent import Intent
from llm_island.config import ConversationConfig
from llm_island.llm.base import complete_json
from llm_island.prompts import render
from llm_island.world.map import Location

MEMORY_IMPORTANCE = 0.6
MEMORY_TRANSCRIPT_CHARS = 600
RECALL_K = 5  # memories retrieved for each utterance


@dataclass
class Utterance:
    speaker_id: str
    text: str
    turn: int


@dataclass
class Conversation:
    id: str
    tick: int
    location_id: str
    participant_ids: list[str]
    utterances: list[Utterance] = field(default_factory=list)
    ended_by: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _affinity(graph, i: str, j: str) -> float:
    return float(graph.get(i, j).get("affinity", 0.0))


def _form_at_location(
    agents: list[Agent], intents: dict[str, Intent], graph, cfg: ConversationConfig,
    rank: dict[str, int],
) -> list[list[Agent]]:
    cands = sorted(agents, key=lambda a: (rank.get(a.id, len(rank)), a.id))
    groups: list[list[Agent]] = []

    def talks(a: Agent) -> bool:
        it = intents.get(a.id)
        return it is not None and it.kind == "talk"

    while len(groups) < cfg.max_conversations_per_location:
        if len(cands) < 2:
            break
        by_id = {a.id: a for a in cands}
        group: list[Agent] | None = None
        for a in cands:
            if talks(a):
                t = intents[a.id].target
                if t is not None and t != a.id and t in by_id:
                    group = [a, by_id[t]]
                    break
        if group is None:
            for a in cands:
                if talks(a):
                    others = [b for b in cands if b.id != a.id]
                    partner = min(others, key=lambda b: (-_affinity(graph, a.id, b.id),
                                                         rank.get(b.id, len(rank)), b.id))
                    group = [a, partner]
                    break
        if group is None:
            best = None
            for x in range(len(cands)):
                for y in range(x + 1, len(cands)):
                    a, b = cands[x], cands[y]
                    score = _affinity(graph, a.id, b.id) + _affinity(graph, b.id, a.id)
                    if best is None or score > best[0]:
                        best = (score, [a, b])
            group = best[1]
        for b in cands:
            if len(group) >= cfg.max_participants:
                break
            if b not in group and talks(b):
                group.append(b)
        groups.append(group)
        cands = [a for a in cands if a not in group]
    return groups


def form_conversations(
    location_agents: dict[str, list[Agent]],
    intents: dict[str, Intent],
    graph,
    cfg: ConversationConfig,
    rng=None,
    *,
    order: list[str] | None = None,
) -> list[list[Agent]]:
    """Conversation groups per location (locations in sorted order); lone agents never converse.

    Candidates are scanned in `order` (the tick's seeded permutation), so who initiates and
    who wins ties does not depend on id. Without `order`, a permutation of the sorted ids
    is drawn from `rng`; with neither, sorted ids are used.

    Pairing: an agent who wants to talk with someone present gets that person; else a would-be
    talker gets their highest-affinity partner; else the highest-affinity pair at the place
    talks (built-in homophily). Other would-be talkers then join, up to `max_participants`.
    """
    if order is None:
        ids = sorted(a.id for agents in location_agents.values() for a in agents)
        order = [ids[int(i)] for i in rng.permutation(len(ids))] if rng is not None else ids
    rank = {aid: i for i, aid in enumerate(order)}
    out: list[list[Agent]] = []
    for loc_id in sorted(location_agents):
        agents = location_agents[loc_id]
        if len(agents) >= 2:
            out.extend(_form_at_location(agents, intents, graph, cfg, rank))
    return out


def _feeling(agent: Agent) -> str:
    a = agent.affect
    if not a:
        return "No particular feeling."
    return f"{a['emotion']} (valence {a['valence']:+.2f}, arousal {a['arousal']:.2f})"


def _transcript_text(conv: Conversation, names: dict[str, str]) -> str:
    if not conv.utterances:
        return "(nobody has spoken yet)"
    return "\n".join(f"{names[u.speaker_id]}: {u.text}" for u in conv.utterances)


def _bullets(lines: list[str], empty: str) -> str:
    return "\n".join(f"- {t}" for t in lines) if lines else empty


def _recall(speaker: Agent, others: list[str], location: Location, conv: Conversation,
            tick: int) -> str:  # fmt: skip
    """Memories cued by who is here, where, and the last thing said."""
    last = conv.utterances[-1].text if conv.utterances else ""
    query = " ".join([*others, location.name, last])
    found = speaker.memory.retrieve(query, k=RECALL_K, now_tick=tick)
    return _bullets([e.text for e in found], "(nothing comes to mind)")


def run_conversation(
    participants: list[Agent],
    tick: int,
    location: Location,
    cfg: ConversationConfig,
    rng=None,
    context_line: str = "",
    *,
    index: int = 0,
    groups_desc: dict[str, str] | None = None,
) -> Conversation:
    """Turn-taking talk among `participants`, in their order.

    Each speaker sees their persona, their place in town (`groups_desc[id]`), their feeling,
    memories cued by the people, place and last utterance, and this tick's observations
    they have not yet acted on (peeked, not drained), besides the transcript so far.
    """
    names = {a.id: a.persona.name for a in participants}
    conv = Conversation(
        id=f"c{tick:05d}_{location.id}_{index}",
        tick=tick,
        location_id=location.id,
        participant_ids=[a.id for a in participants],
    )
    if participants:
        for turn in range(cfg.max_turns):
            speaker = participants[turn % len(participants)]
            others = [names[a.id] for a in participants if a.id != speaker.id]
            prompt = render(
                "utterance",
                persona=speaker.describe(),
                groups_desc=(groups_desc or {}).get(speaker.id) or "(nothing in particular)",
                feeling=_feeling(speaker),
                memories=_recall(speaker, others, location, conv, tick),
                recent=_bullets(list(speaker.pending_observations), "(nothing new)"),
                context=context_line or f"You are at {location.name}.",
                present=", ".join(others) or "nobody else",
                transcript=_transcript_text(conv, names),
                name=names[speaker.id],
            )
            data = complete_json(
                speaker.client, prompt, purpose="utterance", agent_id=speaker.id,
                required=("text",),
            )  # fmt: skip
            if data is None:
                conv.ended_by = "parse_failure"
                break
            conv.utterances.append(Utterance(speaker.id, str(data["text"]), turn))
            if data.get("end") is True:
                conv.ended_by = speaker.id
                break
        else:
            conv.ended_by = "max_turns"

    if conv.utterances:
        lines = " | ".join(f"{names[u.speaker_id]}: {u.text}" for u in conv.utterances)
        lines = lines[:MEMORY_TRANSCRIPT_CHARS]
        for a in participants:
            others = ", ".join(names[b.id] for b in participants if b.id != a.id)
            a.observe(
                tick, f"At {location.name}, you talked with {others}. {lines}", MEMORY_IMPORTANCE
            )
    return conv
