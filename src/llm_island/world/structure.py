"""Households, workplaces, groups and their construction."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from llm_island.config import ConfigError, GroupSpec, StructureConfig, WorkplaceSpec
from llm_island.world.map import Location, TownMap

DEFAULT_WORKDAYS = [0, 1, 2, 3, 4]
WORK_TICKS = range(1, 5)  # ticks of day spent at the workplace on workdays
DEFAULT_WORKPLACES = [
    WorkplaceSpec(name="Harbour Logistics", fraction=0.30),
    WorkplaceSpec(name="Island Clinic", fraction=0.25),
    WorkplaceSpec(name="Island Market Co-op", fraction=0.25),
]
DEFAULT_GROUPS = [
    GroupSpec(name="Community Garden Club", kind="club", fraction=0.4, venue="park",
              meeting_days=[5], meeting_tick=3),
    GroupSpec(name="Neighbourhood Association", kind="civic", fraction=0.4,
              venue="community_centre", meeting_days=[2], meeting_tick=6),
]


@dataclass
class Household:
    id: str
    member_ids: list[str]
    home_id: str


@dataclass
class Workplace:
    id: str
    name: str
    member_ids: list[str]
    leader_id: str | None
    location_id: str
    workdays: list[int] = field(default_factory=lambda: list(DEFAULT_WORKDAYS))


@dataclass
class Group:
    id: str
    name: str
    kind: str
    member_ids: list[str]
    leader_id: str | None
    venue_id: str
    meeting_days: list[int] = field(default_factory=list)
    meeting_tick: int = 0  # resolved for the run's ticks_per_day (`GroupSpec.meeting_tick_in`)
    norms: str = ""


class SocialStructure:
    def __init__(self, households: list[Household], workplaces: list[Workplace],
                 groups: list[Group]):
        self.households = households
        self.workplaces = workplaces
        self.groups = groups
        # agent id -> scopes they were excluded from, in order (see `exclude_member`)
        self.former: dict[str, list[tuple[str, str]]] = {}
        # (kind, id) -> everyone who has been a member at any time (see `was_member`)
        self._ever: dict[tuple[str, str], set[str]] = {}
        for kind, coll in (("household", households), ("workplace", workplaces), ("group", groups)):
            for x in coll:
                self._ever[(kind, x.id)] = set(x.member_ids)

    def _scope(self, scope_kind: str, scope_id: str):
        coll = {"household": self.households, "workplace": self.workplaces,
                "group": self.groups}.get(scope_kind)
        if coll is None:
            raise KeyError(f"unknown scope kind {scope_kind!r}")
        for item in coll:
            if item.id == scope_id:
                return item
        raise KeyError(f"unknown {scope_kind} {scope_id!r}")

    def groups_of(self, agent_id: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for kind, coll in (("household", self.households),
                           ("workplace", self.workplaces), ("group", self.groups)):
            out += [(kind, x.id) for x in coll if agent_id in x.member_ids]
        return out

    def members(self, scope_kind: str, scope_id: str) -> list[str]:
        return list(self._scope(scope_kind, scope_id).member_ids)

    def remove_member(self, scope_kind: str, scope_id: str, agent_id: str) -> None:
        s = self._scope(scope_kind, scope_id)
        if agent_id in s.member_ids:
            s.member_ids.remove(agent_id)
        if getattr(s, "leader_id", None) == agent_id:
            s.leader_id = s.member_ids[0] if s.member_ids else None

    def exclude_member(self, scope_kind: str, scope_id: str, agent_id: str) -> None:
        """Remove `agent_id` and remember the scope as one they were excluded from.

        Nothing is recorded when `agent_id` was not a member.
        """
        if agent_id not in self._scope(scope_kind, scope_id).member_ids:
            return
        self.remove_member(scope_kind, scope_id, agent_id)
        scopes = self.former.setdefault(agent_id, [])
        if (scope_kind, scope_id) not in scopes:
            scopes.append((scope_kind, scope_id))

    def was_member(self, scope_kind: str, scope_id: str, agent_id: str) -> bool:
        """Whether `agent_id` is or ever was a member of the scope (since the structure was built)."""
        self._scope(scope_kind, scope_id)
        return agent_id in self._ever.get((scope_kind, scope_id), set())

    def former_groups_of(self, agent_id: str) -> list[tuple[str, str]]:
        """Scopes `agent_id` was excluded from and has not rejoined."""
        current = set(self.groups_of(agent_id))
        return [s for s in self.former.get(agent_id, []) if s not in current]

    def add_member(self, scope_kind: str, scope_id: str, agent_id: str) -> None:
        s = self._scope(scope_kind, scope_id)
        if agent_id not in s.member_ids:
            s.member_ids.append(agent_id)
            s.member_ids.sort()
        self._ever.setdefault((scope_kind, scope_id), set()).add(agent_id)

    def set_leader(self, scope_kind: str, scope_id: str, agent_id: str) -> list[str]:
        """Install `agent_id` as leader, adding them to the members first if absent.

        Workplace membership is exclusive, so leading a workplace transfers the agent: they
        first leave any other workplace (whose leadership falls back as in `remove_member`).
        Returns the ids of the workplaces they left.
        """
        s = self._scope(scope_kind, scope_id)
        if not hasattr(s, "leader_id"):
            raise ValueError("households have no leader")
        left: list[str] = []
        if scope_kind == "workplace":
            for w in self.workplaces:
                if w.id != scope_id and agent_id in w.member_ids:
                    self.remove_member("workplace", w.id, agent_id)
                    left.append(w.id)
        self.add_member(scope_kind, scope_id, agent_id)
        s.leader_id = agent_id
        return left


def _household_sizes(n: int, lo: int, hi: int, rng: np.random.Generator) -> list[int]:
    sizes: list[int] = []
    left = n
    while left > 0:
        s = int(rng.integers(lo, hi + 1))
        if left <= hi and left < s:
            s = left
        elif 0 < left - s < lo:
            s = left if left <= hi else max(lo, left - lo)
        s = min(s, left)
        sizes.append(s)
        left -= s
    return sizes


def _count(spec: WorkplaceSpec | GroupSpec, n: int) -> int:
    if spec.size is not None:
        return spec.size
    if spec.fraction is not None:
        return round(spec.fraction * n)
    return 0


def _draw(pool: list[str], k: int, rng: np.random.Generator) -> list[str]:
    k = max(0, min(k, len(pool)))
    if k == 0:
        return []
    idx = rng.choice(len(pool), size=k, replace=False)
    return sorted(pool[int(i)] for i in idx)


def _leader(spec: WorkplaceSpec | GroupSpec, members: list[str], known: set[str],
            where: str) -> str | None:  # fmt: skip
    """The configured leader (added to `members` if not drawn), else the first member."""
    given = spec.leader
    if given is not None:
        if given not in known:
            raise ConfigError(f"{where}.leader: unknown agent id {given!r}")
        if given not in members:
            members.append(given)
            members.sort()
        return given
    return members[0] if members else None


def build_structure(cfg: StructureConfig, agent_ids: list[str], town: TownMap,
                    rng: np.random.Generator, *, ticks_per_day: int) -> SocialStructure:
    """The run's households, workplaces and groups; a group's meeting tick is resolved for a day
    of `ticks_per_day` ticks, the run's (`GroupSpec.meeting_tick_in`). It has no default: one
    assumed would put a left-out meeting_tick at the wrong tick of the run's day."""
    agents = sorted(agent_ids)
    known = set(agents)
    n = len(agents)

    # Households
    lo, hi = cfg.households.size_range
    order = [agents[int(i)] for i in rng.permutation(n)]
    households: list[Household] = []
    pos = 0
    for i, size in enumerate(_household_sizes(n, int(lo), int(hi), rng)):
        hid = f"h{i:02d}"
        home_id = f"home_{hid}"
        town.add(Location(id=home_id, name=f"Home {hid}", kind="home",
                          description=f"Household {hid}'s home."))
        households.append(Household(hid, sorted(order[pos:pos + size]), home_id))
        pos += size

    # Workplaces (exclusive membership)
    wspecs = cfg.workplaces or DEFAULT_WORKPLACES
    unassigned = list(agents)
    # Configured leaders are reserved for their own workplace: an earlier workplace's random draw
    # never takes them, so whether the config is valid does not depend on `persona_seed`.
    reserved = {spec.leader for spec in wspecs if spec.leader is not None}
    workplaces: list[Workplace] = []
    for i, spec in enumerate(wspecs):
        wid = f"w{i:02d}"
        loc_id = f"work_{wid}"
        town.add(Location(id=loc_id, name=spec.name, kind="workplace",
                          description=f"{spec.name}, a workplace."))
        where = f"structure.workplaces[{i}]"
        pool = [a for a in unassigned if a not in reserved or a == spec.leader]
        members = _draw(pool, _count(spec, n), rng)
        given = spec.leader
        if given is not None and given in known and given not in unassigned:
            raise ConfigError(f"{where}.leader: {given!r} already works at another workplace")
        leader = _leader(spec, members, known, where)
        unassigned = [a for a in unassigned if a not in members]
        workplaces.append(Workplace(
            wid, spec.name, members, leader, loc_id,
            list(DEFAULT_WORKDAYS if spec.workdays is None else spec.workdays)))

    # Groups (may overlap)
    gspecs = cfg.groups or DEFAULT_GROUPS
    groups: list[Group] = []
    for i, spec in enumerate(gspecs):
        where = f"structure.groups[{i}]"
        if spec.members is not None:
            unknown = sorted(set(spec.members) - known)
            if unknown:
                raise ConfigError(f"{where}.members: unknown agent id(s) {unknown}")
            members = sorted(set(spec.members))
        else:
            members = _draw(agents, _count(spec, n), rng)
        leader = _leader(spec, members, known, where)
        groups.append(Group(
            f"g{i:02d}", spec.name, spec.kind, members, leader, spec.venue,
            list(spec.meeting_days), spec.meeting_tick_in(ticks_per_day), spec.norms))

    return SocialStructure(households, workplaces, groups)
