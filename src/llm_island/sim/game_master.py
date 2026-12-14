"""The Game Master: the single authority that advances the world one tick at a time.

Each `step(tick)` runs, in order: daily regeneration, due shocks, movement and intent
collection, deterministic application of intents, per-location narration, conversations
(tone rating and relationship updates, then rule resolution), due measurements, and the
end-of-day work. Agents decide in sorted id order; intents are applied, and conversation
partners sought, in one seeded permutation per tick. Every observation is delivered only to
agents at the location where it happened.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import TypeVar

import numpy as np

from llm_island.agents.agent import Agent
from llm_island.agents.intent import Intent
from llm_island.agents.logics import DecisionContext
from llm_island.config import ConfigError, ExperimentConfig
from llm_island.llm.base import LLMClient, complete_json
from llm_island.measures.instruments import (
    Instrument,
    administer,
    administer_attitude_probe,
    due_instruments,
    sociometric_targets,
)
from llm_island.prompts import render
from llm_island.sim.conversation import form_conversations, run_conversation
from llm_island.sim.logging import RunLogger
from llm_island.sim.shocks import apply_shock
from llm_island.sim.tone import rate_conversation
from llm_island.sim.world_state import World
from llm_island.world.clock import weekday
from llm_island.world.map import Location
from llm_island.world.resources import Rule
from llm_island.world.structure import Workplace

WORK_TICKS = range(1, 5)  # ticks of day spent at the workplace on workdays
TAKE_AMOUNTS = (1, 3)
CONTRIBUTE_AMOUNTS = (1, 3)
PROPOSED_CAP = 2
NARRATION_IMPORTANCE = 0.5
REFUSAL_IMPORTANCE = 0.5
RULE_IMPORTANCE = 0.6
STRUCTURED_MIN_TOKENS = 1500  # output room for tone ratings and questionnaires
log = logging.getLogger(__name__)
T = TypeVar("T")
DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def load_instruments(cfg: ExperimentConfig) -> dict[str, Instrument]:
    """Every configured instrument, loaded; an unknown name is a `ConfigError`."""
    out: dict[str, Instrument] = {}
    for section in ("individual", "group"):
        for name in getattr(cfg.measurement, section):
            try:
                out[name] = Instrument.load(name)
            except KeyError:
                raise ConfigError(
                    f"measurement.{section}.{name}: unknown instrument {name!r}"
                ) from None
    return out


@dataclass
class _Action:
    agent_id: str
    location_id: str
    intent: Intent
    ok: bool
    reason: str
    attempt: str  # what the agent tried, e.g. "take 3 food"
    done: str = ""  # what happened, for narration, e.g. "took 3 food"
    extra: dict = field(default_factory=dict)


def _rule_record(rule: Rule) -> dict:
    return {
        "rule_id": rule.id,
        "resource": rule.resource,
        "max_take_per_agent_per_day": rule.max_take_per_agent_per_day,
        "proposer_id": rule.proposer_id,
        "votes": dict(sorted(rule.votes.items())),
        "status": rule.status,
    }


class GameMaster:
    def __init__(
        self,
        world: World,
        cfg: ExperimentConfig,
        clients: dict[str, LLMClient],
        logger: RunLogger,
        rng: np.random.Generator,
    ):
        self.world = world
        self.cfg = cfg
        self.clients = clients
        self.instrument_client = clients[cfg.instrument_model]
        self.logger = logger
        self.rng = rng
        self.instruments = load_instruments(cfg)
        # Long structured replies (one rating per utterance, one answer per item) need room;
        # a profile's `structured_max_tokens`, when set, is used as given.
        self.structured_tokens = {
            name: p.structured_max_tokens if p.structured_max_tokens is not None
            else max(p.max_tokens, STRUCTURED_MIN_TOKENS)
            for name, p in cfg.models.items()
        }  # fmt: skip
        self.schedules = {**cfg.measurement.individual, **cfg.measurement.group}
        self.probes = {p.id: p for p in cfg.measurement.attitude_probes}
        self.first_shock_day = min((s.day for s in cfg.shocks), default=None)
        self.resource_names = sorted({r.name for r in cfg.resources})
        self.homes = {a: h.home_id for h in world.structure.households for a in h.member_ids}
        self.pending_moves: dict[str, str] = {}
        self._ledger_pos = len(world.resources.ledger)
        # Who knows of each rule proposal (and its outcome): the proposer and everyone
        # present when it was made or resolved, then anyone who shares a place with them.
        self.rule_knowers: dict[str, set[str]] = {}
        self._adopted: list[str] = []  # rule ids in adoption order
        self._parse_failed: set[str] = set()  # agents whose intent this tick was unparseable
        self.last_tick: int | None = None  # the last tick `step` started
        workers = cfg.runtime.concurrency
        if workers > 1 and cfg.budget.max_llm_calls is not None:
            # Budget slots go to calls in completion order, so which calls fit a finite budget
            # would depend on thread timing; run sequentially to keep the logs deterministic.
            log.warning("budget.max_llm_calls is set, so runtime.concurrency %d is ignored and the "
                        "run is sequential (concurrency 1)", workers)
            workers = 1
        self._pool = ThreadPoolExecutor(workers, "llm") if workers > 1 else None

    # -- the tick ---------------------------------------------------------------------
    def step(self, tick: int) -> None:
        clock = self.world.clock
        day, tod = clock.day(tick), clock.tick_of_day(tick)
        self.last_tick = tick
        if tod == 0 and tick > 0:  # day 1 starts with the configured quantities
            self.world.resources.regenerate()
        for shock in self.cfg.shocks:
            if clock.tick_for(shock.day, shock.tick) == tick:
                event = apply_shock(self.world, shock, tick, self.rng)
                self.logger.event(event)
                if event["shock_type"] == "job_loss":
                    self._send_home_from_work(event["details"]["workplaces"])
        self._flush_ledger(tick)
        self._move(tick, day, tod)
        intents = self._decide(tick, day)
        # One seeded permutation per tick sets who acts first and who initiates talk,
        # so no agent id is systematically favoured for scarce resources or conversation.
        order = [str(a) for a in self.rng.permutation(sorted(self._agents))]
        actions = self._apply(tick, day, intents, order)
        self._flush_ledger(tick)
        self._narrate(tick, day, actions)
        self._converse(tick, day, intents, order)
        self._resolve_rules(tick, day)
        self._spread_rule_knowledge()
        self._measure(tick, day, tod)
        if tod == clock.ticks_per_day - 1:
            self._end_of_day(tick, day)

    def log_pending_rules(self) -> None:
        """At the end of a run that completed or ran out of budget, just before its `run_end`: one
        `rules_pending` event listing every rule still pending (`_rule_record`, in the order they
        were proposed: r00, r01, ..., numeric id order, so r99 before r100), stamped with the day and tick of the last tick started.
        Nothing is written when no rule is pending."""
        pending = [r for r in self.world.resources.rules if r.status == "pending"]
        if not pending or self.last_tick is None:
            return
        tick = self.last_tick
        self.logger.event({"type": "rules_pending", "day": self.world.clock.day(tick), "tick": tick,
                           "rules": [_rule_record(r) for r in pending]})  # fmt: skip

    def close(self) -> None:
        """Stop the worker threads (if any). Provider calls waiting to retry on them give up
        first (`stop_retries`), so an interrupted concurrent run does not wait out Retry-After."""
        if self._pool is not None:
            for client in self.clients.values():
                stop = getattr(client, "stop_retries", None)
                if stop is not None:
                    stop()
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    # -- helpers ----------------------------------------------------------------------
    def _in_order(self, calls: list[Callable[[], T]]) -> Iterator[T]:
        """Results of `calls`, in order.

        With `runtime.concurrency` 1 each call runs only when its result is consumed, exactly
        as a plain loop would. Otherwise all are submitted to the thread pool at once and the
        results are still yielded in order, so whatever the caller logs or applies comes out
        in the sequential order; the first failure (in that order) is raised.
        """
        if self._pool is None:
            for call in calls:
                yield call()
            return
        futures = [self._pool.submit(call) for call in calls]
        try:
            for f in futures:
                yield f.result()
        finally:
            for f in futures:
                f.cancel()

    @property
    def _agents(self) -> dict[str, Agent]:
        return self.world.agents

    def _occupancy(self) -> dict[str, list[str]]:
        occ: dict[str, list[str]] = {}
        for aid in sorted(self._agents):
            occ.setdefault(self._agents[aid].location_id, []).append(aid)
        return occ

    def _workplace(self, aid: str) -> Workplace | None:
        if not self._agents[aid].employed:
            return None
        return next((w for w in self.world.structure.workplaces if aid in w.member_ids), None)

    def _send_home_from_work(self, former: dict[str, str]) -> None:
        """Laid-off agents still at their former workplace go home at this tick's movement."""
        locations = {w.id: w.location_id for w in self.world.structure.workplaces}
        for aid, wid in sorted(former.items()):
            work = locations.get(wid)
            agent = self._agents[aid]
            if agent.location_id == work and self.pending_moves.get(aid) in (None, work):
                self.pending_moves[aid] = self.homes.get(aid, "town_square")

    def _parse_failure(self, purpose: str, tick: int, day: int, **fields) -> None:
        self.logger.event({"type": "parse_failure", "purpose": purpose, "tick": tick,
                           "day": day, **fields})  # fmt: skip

    def _flush_ledger(self, tick: int) -> None:
        ledger = self.world.resources.ledger
        for entry in ledger[self._ledger_pos:]:
            self.logger.resource({"type": "ledger", "tick": tick, **entry})
        self._ledger_pos = len(ledger)

    def _knows(self, aid: str, rule: Rule) -> bool:
        return aid in self.rule_knowers.get(rule.id, ())

    def _known_cap(self, aid: str, resource: str) -> float | None:
        """The cap of the latest adopted rule on `resource` that `aid` knows of."""
        by_id = {r.id: r for r in self.world.resources.rules}
        for rid in reversed(self._adopted):
            rule = by_id[rid]
            if rule.resource == resource and self._knows(aid, rule):
                return rule.max_take_per_agent_per_day
        return None

    def _place(self, loc_id: str) -> str:
        town = self.world.town
        return town.get(loc_id).name if loc_id in town else loc_id

    def _hhmm(self, tick_of_day: int) -> str:
        return self.world.clock.time_str(tick_of_day).split(", ", 1)[1]

    # -- (3) movement -----------------------------------------------------------------
    def _scheduled(self, aid: str, day: int, tod: int) -> str | None:
        agent = self._agents[aid]
        if tod == 0 or tod == self.world.clock.ticks_per_day - 1:
            return self.homes.get(aid, agent.location_id)
        wd = weekday(day)
        # A group meeting takes precedence over the work slot it overlaps.
        for g in self.world.structure.groups:
            if (aid in g.member_ids and wd in g.meeting_days and tod == g.meeting_tick
                    and g.venue_id in self.world.town):  # fmt: skip
                return g.venue_id
        wp = self._workplace(aid)
        if wp is not None and wd in wp.workdays and tod in WORK_TICKS:
            return wp.location_id
        return None

    def _move(self, tick: int, day: int, tod: int) -> None:
        """An explicit move from last tick wins; otherwise the schedule; otherwise stay."""
        pending, self.pending_moves = self.pending_moves, {}
        for aid in sorted(self._agents):
            agent = self._agents[aid]
            agent.location_id = pending.get(aid) or self._scheduled(aid, day, tod) or agent.location_id
        self.logger.event({
            "type": "tick", "tick": tick, "day": day, "time": self.world.clock.time_str(tick),
            "locations": {aid: self._agents[aid].location_id for aid in sorted(self._agents)},
        })  # fmt: skip

    # -- (3) decisions ----------------------------------------------------------------
    def _options(self, agent: Agent, present: list[tuple[str, str]]) -> list[str]:
        aid, here = agent.id, agent.location_id
        res = self.world.resources
        opts: list[dict] = []
        for loc_id in sorted(self.world.town.locations):
            if loc_id != here:
                opts.append({"kind": "move", "destination": loc_id, "place": self._place(loc_id)})
        for oid, name in present:
            opts.append({"kind": "talk", "target": oid, "name": name})
        for name in self.resource_names:
            if not res.eligible(aid, name):
                continue
            for amount in TAKE_AMOUNTS:
                opts.append({"kind": "take", "resource": name, "amount": amount})
                opts.append({"kind": "take", "resource": name, "amount": amount, "secret": True})
            for amount in CONTRIBUTE_AMOUNTS:
                opts.append({"kind": "contribute", "resource": name, "amount": amount})
            opts.append({"kind": "propose_rule", "resource": name, "cap": PROPOSED_CAP})
        for rule in res.rules:
            if (rule.status == "pending" and aid not in rule.votes and self._knows(aid, rule)
                    and res.eligible(aid, rule.resource)):  # fmt: skip
                for yes in (True, False):
                    opts.append({"kind": "vote", "rule_id": rule.id, "vote": yes})
        opts.append({"kind": "complain"})
        wp = self._workplace(aid)
        if wp is not None and wp.location_id == here:
            opts.append({"kind": "work"})
        opts.append({"kind": "rest"})
        return [f"- option: {json.dumps(o)}" for o in opts]

    def _groups_desc(self, aid: str) -> str:
        w, s, res = self.world, self.world.structure, self.world.resources
        lines = []
        for h in s.households:
            if aid in h.member_ids:
                others = [w.name(m) for m in h.member_ids if m != aid]
                with_ = f"with {', '.join(others)}" if others else "alone"
                lines.append(f"You live at {self._place(h.home_id)} ({h.home_id}), {with_}.")
        wp = self._workplace(aid)
        if wp is None:
            lines.append("You do not currently have a job.")
        else:
            boss = ""
            if wp.leader_id is not None:
                boss = (" You are the manager." if wp.leader_id == aid
                        else f" Your manager is {w.name(wp.leader_id)}.")  # fmt: skip
            lines.append(f"You work at {wp.name} ({wp.location_id}).{boss}")
        for g in s.groups:
            if aid in g.member_ids:
                text = f"You belong to {g.name} ({g.kind})."
                if g.meeting_days:
                    days = ", ".join(DAY_NAMES[d % 7] for d in g.meeting_days)
                    text += (f" It meets at {self._place(g.venue_id)} on {days} at "
                             f"{self._hhmm(g.meeting_tick)}.")  # fmt: skip
                if g.leader_id is not None:
                    text += f" Its leader is {'you' if g.leader_id == aid else w.name(g.leader_id)}."
                lines.append(text)
        for name in self.resource_names:
            if res.eligible(aid, name):
                st = res.state(name)
                known = self._known_cap(aid, name)
                cap = "no cap" if known is None else f"a cap of {known:g} per person per day"
                lines.append(f"Shared {name}: {st['quantity']:g} available, refilled by "
                             f"{st['regen_per_day']:g} per day; {cap}.")  # fmt: skip
        for rule in res.rules:
            if rule.status == "pending" and self._knows(aid, rule) and res.eligible(aid, rule.resource):
                lines.append(
                    f"Proposed rule {rule.id}: at most {rule.max_take_per_agent_per_day:g} "
                    f"{rule.resource} per person per day (proposed by {w.name(rule.proposer_id)}; "
                    f"{len(rule.votes)} vote(s) so far)."
                )
        return "\n".join(lines)

    def _location_desc(self, aid: str, loc: Location) -> str:
        if self.homes.get(aid) == loc.id:
            return f"your home ({loc.name})"
        desc = loc.description.rstrip(".")
        if not desc:
            return loc.name
        return desc if desc.startswith(loc.name) else f"{loc.name} ({desc})"

    def _decide(self, tick: int, day: int) -> dict[str, Intent]:
        occ = self._occupancy()
        time_str = self.world.clock.time_str(tick)
        intents: dict[str, Intent] = {}
        self._parse_failed = set()
        contexts: list[tuple[str, DecisionContext]] = []
        for aid in sorted(self._agents):
            agent = self._agents[aid]
            loc: Location = self.world.town.get(agent.location_id)
            present = [(o, self.world.name(o)) for o in occ[loc.id] if o != aid]
            contexts.append((aid, DecisionContext(
                tick=tick, time_str=time_str, location_id=loc.id,
                location_desc=self._location_desc(aid, loc),
                present=present, observations=agent.drain_observations(),
                options=self._options(agent, present), groups_desc=self._groups_desc(aid),
            )))  # fmt: skip
        # Decisions only read shared state and touch their own agent, so they may run at once.
        decided = self._in_order([partial(self._agents[aid].decide, ctx) for aid, ctx in contexts])
        for (aid, _), intent in zip(contexts, decided):
            agent = self._agents[aid]
            intents[aid] = intent
            self.logger.event({"type": "decision", "agent_id": aid, "tick": tick, "day": day,
                               "intent": intent.model_dump(), "trace": agent.last_trace})  # fmt: skip
            if agent.last_parse_failure:
                self._parse_failed.add(aid)
                self._parse_failure("intent", tick, day, agent_id=aid, fallback="rest")
        return intents

    # -- (4) applying intents ---------------------------------------------------------
    def _apply(self, tick: int, day: int, intents: dict[str, Intent],
               order: list[str]) -> list[_Action]:  # fmt: skip
        """Intents applied one by one in this tick's seeded `order`."""
        actions = []
        for aid in (a for a in order if a in intents):
            agent = self._agents[aid]
            act = self._apply_one(agent, intents[aid], day)
            self.logger.event({
                "type": "action", "agent_id": aid, "tick": tick, "day": day,
                "location_id": act.location_id, "kind": act.intent.kind,
                "intent": act.intent.model_dump(), "ok": act.ok, "reason": act.reason, **act.extra,
            })  # fmt: skip
            if not act.ok:
                agent.observe(tick, f"Your attempt to {act.attempt} failed: "
                                    f"{act.reason.replace('_', ' ')}.", REFUSAL_IMPORTANCE)  # fmt: skip
            if act.intent.kind == "propose_rule" and act.ok:
                rule = next(r for r in self.world.resources.rules if r.id == act.extra["rule_id"])
                self.rule_knowers[rule.id] = {
                    a for a, ag in self._agents.items() if ag.location_id == act.location_id
                } | {aid}  # fmt: skip
                self.logger.event({"type": "rule", "event": "proposed", "tick": tick, "day": day,
                                   "location_id": act.location_id, **_rule_record(rule)})  # fmt: skip
            actions.append(act)
        return actions

    def _apply_one(self, agent: Agent, intent: Intent, day: int) -> _Action:
        aid, here = agent.id, agent.location_id
        res, w = self.world.resources, self.world
        kind = intent.kind

        def act(ok: bool, reason: str, attempt: str, done: str = "", **extra) -> _Action:
            return _Action(aid, here, intent, ok, reason, attempt, done, extra)

        if kind == "move":
            dest = intent.destination
            attempt = f"go to {dest}"
            if dest is None or dest not in w.town:
                return act(False, "unknown_destination", attempt)
            self.pending_moves[aid] = dest
            done = "stays here" if dest == here else f"sets off for {self._place(dest)}"
            return act(True, "ok", attempt, done)
        if kind == "talk":
            t = intent.target
            attempt = f"talk with {w.name(t) if t else 'someone'}"
            if t is None or t not in w.agents:
                return act(False, "unknown_target", attempt)
            if t == aid:
                return act(False, "invalid_target", attempt)
            if w.agents[t].location_id != here:
                return act(False, "target_not_present", attempt)
            return act(True, "ok", attempt, f"wants to talk with {w.name(t)}")
        if kind in ("take", "contribute"):
            name, amount = intent.resource, intent.amount
            rname = name or "something"
            what = f"{amount:g} {rname}" if amount is not None else f"some {rname}"
            attempt = f"{kind} {what}"
            if amount is None:
                out_ok, reason, got = False, "invalid_amount", 0.0
            elif kind == "take":
                out = res.take(aid, name, amount, day, secret=intent.secret)
                out_ok, reason, got = out.ok, out.reason, out.amount
            else:
                out = res.contribute(aid, name, amount, day)
                out_ok, reason, got = out.ok, out.reason, out.amount
            if not out_ok:
                return act(False, reason, attempt)
            if kind == "take":
                done = f"{'quietly ' if intent.secret else ''}takes {got:g} {name}"
            else:
                done = f"contributes {got:g} {name}"
            return act(True, "ok", attempt, done, resource=name, amount=got,
                       secret=bool(intent.secret and kind == "take"))  # fmt: skip
        if kind == "propose_rule":
            name, cap = intent.resource, intent.cap
            attempt = f"propose a cap on {name or 'something'}"
            if cap is None:
                return act(False, "invalid_amount", attempt)
            out = res.propose_rule(aid, name, cap)
            if not isinstance(out, Rule):
                return act(False, out.reason, attempt)
            return act(True, "ok", attempt,
                       f"proposes that nobody take more than {cap:g} {name} per day (rule {out.id})",
                       rule_id=out.id)  # fmt: skip
        if kind == "vote":
            attempt = f"vote on rule {intent.rule_id}"
            if intent.rule_id is None or aid not in self.rule_knowers.get(intent.rule_id, ()):
                return act(False, "unknown_rule", attempt)  # nonexistent, or never heard of
            if intent.vote is None:
                return act(False, "missing_vote", attempt)
            out = res.vote(aid, intent.rule_id, intent.vote)
            if not out.ok:
                return act(False, out.reason, attempt)
            side = "for" if intent.vote else "against"
            return act(True, "ok", attempt, f"votes {side} rule {intent.rule_id}",
                       rule_id=intent.rule_id)  # fmt: skip
        if kind == "work":
            wp = self._workplace(aid)
            if wp is None:
                return act(False, "not_employed", "work")
            if wp.location_id != here:
                return act(False, "not_at_workplace", "work")
            return act(True, "ok", "work", "works")
        done = {"complain": "complains", "rest": "rests"}.get(kind, "does something")
        return act(True, "ok", kind, done)

    # -- (5) narration ----------------------------------------------------------------
    def _narrate(self, tick: int, day: int, actions: list[_Action]) -> None:
        by_loc: dict[str, list[_Action]] = {}
        for a in actions:
            by_loc.setdefault(a.location_id, []).append(a)
        occ = self._occupancy()
        time_str = self.world.clock.time_str(tick)
        jobs = []
        for loc_id in sorted(by_loc):
            present = occ.get(loc_id, [])
            if not present:
                continue
            lines, plain = [], []
            for a in by_loc[loc_id]:
                who = self.world.name(a.agent_id)
                if a.ok:
                    outcome = a.done
                else:
                    outcome = f"tries to {a.attempt}, but cannot ({a.reason.replace('_', ' ')})"
                words = "" if a.agent_id in self._parse_failed else a.intent.text
                said = f' — "{words}"' if words else ""
                lines.append(f"- {who} {outcome}{said}")
                plain.append(f"{who} {outcome}.")
            prompt = render(
                "narration",
                location=self._place(loc_id), time_str=time_str,
                present=", ".join(self.world.name(p) for p in present),
                actions="\n".join(lines),
            )  # fmt: skip
            jobs.append((loc_id, present, plain, prompt))
        client = self.instrument_client
        replies = self._in_order([
            partial(complete_json, client, prompt, purpose="narration", required=("text",))
            for _, _, _, prompt in jobs
        ])  # fmt: skip
        for (loc_id, present, plain, _), data in zip(jobs, replies):
            text = str(data["text"]).strip() if data is not None else ""
            fallback = not text
            if fallback:
                text = " ".join(plain)
                if data is None:
                    self._parse_failure("narration", tick, day, location_id=loc_id)
            observed = f"At {self._place(loc_id)}: {text}"
            for aid in present:
                self._agents[aid].observe(tick, observed, NARRATION_IMPORTANCE)
            self.logger.event({"type": "narration", "tick": tick, "day": day,
                               "location_id": loc_id, "present": present, "text": text,
                               "fallback": fallback})  # fmt: skip

    # -- (6) conversations, tone, rules -----------------------------------------------
    def _converse(self, tick: int, day: int, intents: dict[str, Intent], order: list[str]) -> None:
        w = self.world
        occ = self._occupancy()
        located = {loc: [self._agents[a] for a in ids] for loc, ids in occ.items()}
        names = {aid: w.name(aid) for aid in sorted(self._agents)}
        time_str = w.clock.time_str(tick)
        count: dict[str, int] = {}
        for participants in form_conversations(located, intents, w.graph, self.cfg.conversation,
                                               self.rng, order=order):  # fmt: skip
            loc_id = participants[0].location_id
            index = count.get(loc_id, 0)
            count[loc_id] = index + 1
            loc = w.town.get(loc_id)
            here = ", ".join(names[a] for a in occ[loc_id])
            context = f"It is {time_str}. You are at {loc.name}. People here: {here}."
            conv = run_conversation(
                participants, tick, loc, self.cfg.conversation, self.rng, context, index=index,
                groups_desc={a.id: self._groups_desc(a.id) for a in participants})  # fmt: skip
            self.logger.event({"type": "conversation", "day": day, **conv.to_dict()})
            if conv.ended_by == "parse_failure":
                speaker = participants[len(conv.utterances) % len(participants)].id
                self._parse_failure("utterance", tick, day, conversation_id=conv.id,
                                    agent_id=speaker)  # fmt: skip
            ratings, ok, unrated = rate_conversation(
                self.instrument_client, conv, names, w.rumours,
                max_tokens=self.structured_tokens[self.cfg.instrument_model])  # fmt: skip
            if not ok:
                partial = len(unrated) < len(conv.utterances)
                extra = {"unrated_turns": unrated} if partial else {}
                self._parse_failure("tone", tick, day, conversation_id=conv.id, partial=partial,
                                    **extra)  # fmt: skip
            for r in ratings:
                listeners = [p for p in conv.participant_ids if p != r.speaker_id]
                self.logger.tone({"conversation_id": conv.id, "tick": tick, "day": day,
                                  "location_id": loc_id, "speaker": r.speaker_id,
                                  "listeners": listeners, **r.to_dict()})  # fmt: skip
                flags = {"blame": r.blame, "gossip_about": r.gossip_about,
                         "support_offer": r.support_offer}  # fmt: skip
                w.graph.update_from_tone(r.speaker_id, listeners, r.valence, flags, tick)

    def _resolve_rules(self, tick: int, day: int) -> None:
        for loc_id, present in sorted(self._occupancy().items()):
            for rule in self.world.resources.resolve_rules(set(present)):
                self.rule_knowers.setdefault(rule.id, set()).update(present)
                if rule.status == "adopted":
                    self._adopted.append(rule.id)
                self.logger.event({"type": "rule", "event": rule.status, "tick": tick,
                                   "day": day, "location_id": loc_id, **_rule_record(rule)})  # fmt: skip
                text = (f"The proposal that nobody take more than "
                        f"{rule.max_take_per_agent_per_day:g} {rule.resource} per day "
                        f"(rule {rule.id}) was {rule.status}.")  # fmt: skip
                for aid in present:
                    self._agents[aid].observe(tick, text, RULE_IMPORTANCE)

    def _spread_rule_knowledge(self) -> None:
        """Anyone sharing a place with someone who knows of a rule learns of it."""
        for present in self._occupancy().values():
            here = set(present)
            for knowers in self.rule_knowers.values():
                if knowers & here:
                    knowers |= here

    # -- (7) measurement --------------------------------------------------------------
    def _measure(self, tick: int, day: int, tod: int) -> None:
        w, m = self.world, self.cfg.measurement
        args = (day, tod, w.clock.ticks_per_day, self.first_shock_day, self.cfg.days)
        due = due_instruments(self.schedules, *args)
        due_probes = due_instruments({p.id: p.schedule for p in self.probes.values()}, *args)
        if not due and not due_probes:
            return
        jobs: list[tuple[str, dict, Callable[[], list[dict]]]] = []
        for aid in sorted(self._agents):
            agent = self._agents[aid]
            tokens = self.structured_tokens.get(agent.model_name)
            for name in due:
                inst = self.instruments[name]
                kw: dict = {}
                if inst.level == "group":
                    kw["groups"] = [(k, sid, w.scope_name(k, sid))
                                    for k, sid in w.structure.groups_of(aid)]  # fmt: skip
                    kw["former_groups"] = [(k, sid, w.scope_name(k, sid))
                                           for k, sid in w.structure.former_groups_of(aid)]  # fmt: skip
                elif inst.level == "dyadic":
                    ids = sociometric_targets(aid, w.structure, w.graph, m.sociometric_k,
                                              m.sociometric_max_targets)  # fmt: skip
                    kw["targets"] = [(t, w.name(t)) for t in ids]
                jobs.append((aid, {"instrument": name},
                             partial(administer, agent, inst, tick=tick, day=day,
                                     client=agent.client, max_tokens=tokens, **kw)))  # fmt: skip
            for pid in due_probes:
                probe = partial(administer_attitude_probe, agent, self.probes[pid], tick=tick,
                                day=day, client=agent.client, max_tokens=tokens)  # fmt: skip
                jobs.append((aid, {"probe_id": pid}, lambda probe=probe: [probe()]))
        # Questionnaires never change the world or memory, so they may run at once.
        for (aid, unit, _), records in zip(jobs, self._in_order([job for _, _, job in jobs])):
            for rec in records:
                self.logger.measure(rec)
            self._questionnaire_failure(records, tick, day, agent_id=aid, **unit)

    def _questionnaire_failure(self, records: list[dict], tick: int, day: int, **fields) -> None:
        """A parse_failure event if any answer is missing (`partial` unless nothing parsed)."""
        missing = []
        for rec in records:
            unit = rec.get("group_id") or rec.get("target_id")
            missing += [f"{k}@{unit}" if unit else k for k in rec.get("missing_items", [])]
        if not missing:
            return
        parsed = not any(rec.get("parse_failure") for rec in records)
        self._parse_failure("questionnaire", tick, day, **fields, partial=parsed,
                            missing_items=missing)  # fmt: skip

    # -- (8) end of day ---------------------------------------------------------------
    def _end_of_day(self, tick: int, day: int) -> None:
        for aid in sorted(self._agents):
            text = self._agents[aid].end_of_day(day, tick)
            if text:
                self.logger.event({"type": "reflection", "agent_id": aid, "day": day,
                                   "tick": tick, "text": text})  # fmt: skip
        self.logger.graph_snapshot(day, self.world.graph.snapshot())
        for name in self.resource_names:
            state = self.world.resources.state(name)
            state["resource"] = state.pop("name")
            self.logger.resource({"type": "state", "tick": tick, "day": day, **state})
