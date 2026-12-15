import json
import os
import re
import threading
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from llm_island.agents.intent import Intent
from llm_island.agents.logics import DecisionLogic
from llm_island.analysis.summary import summarize_experiment, summarize_run
from llm_island.cli import main
from llm_island.config import ConfigError, ExperimentConfig
from llm_island.llm.base import CallLog, LLMResponse, valid_cut_off
from llm_island.llm.registry import build_clients
from llm_island.sim.game_master import GameMaster
from llm_island.sim.logging import RunLogger, run_end
from llm_island.sim.runner import (
    Terminated,
    build_world,
    estimate_calls,
    interrupt_error,
    run_experiment,
    run_single,
    run_single_checked,
)

RUN_FILES = (
    "config.resolved.yaml", "personas.json", "assignment.json", "events.jsonl",
    "measures.jsonl", "tone.jsonl", "resources.jsonl", "llm_calls.jsonl",
    "llm_calls_personas.jsonl",
)  # fmt: skip


def cfg_of(d: dict) -> ExperimentConfig:
    return ExperimentConfig.model_validate(d)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def events_of(run_dir, type_=None):
    evs = read_jsonl(run_dir / "events.jsonl")
    return evs if type_ is None else [e for e in evs if e["type"] == type_]


class ScriptedLogic(DecisionLogic):
    """Always returns the same intent (no LLM call)."""

    name = "scripted"

    def __init__(self, intent: Intent):
        self.intent = intent

    def decide(self, agent, ctx):
        agent.last_trace["intent"] = self.intent.model_dump()
        return self.intent


class Recording(DecisionLogic):
    """Scripted intents by tick (rest otherwise); keeps every DecisionContext it was given."""

    name = "recording"

    def __init__(self, script=None):
        self.script = script or {}
        self.contexts = {}

    def decide(self, agent, ctx):
        self.contexts[ctx.tick] = ctx
        intent = self.script.get(ctx.tick, Intent.rest())
        agent.last_trace["intent"] = intent.model_dump()
        return intent


class NarrationTagger:
    """Instrument client whose narration names the place and time it was asked about."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        if purpose == "narration":
            place = prompt.split("## Place\n", 1)[1].splitlines()[0]
            when = prompt.split("## Time\n", 1)[1].splitlines()[0]
            return LLMResponse(json.dumps({"text": f"NARR[{place}|{when}]"}), "stub", 1, 1, 0.0)
        return self.inner.complete(prompt, system=system, purpose=purpose, agent_id=agent_id)


class Garbage:
    name = "garbage"

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        return LLMResponse("I would rather not answer in JSON.", "stub", 1, 1, 0.0)


def make_gm(cfg, tmp_path, seed=1):
    clients = build_clients(cfg, seed, CallLog(None, None))
    world, _, _ = build_world(cfg, seed, clients, persona_client=clients[cfg.instrument_model])
    logger = RunLogger(tmp_path / "run")
    return GameMaster(world, cfg, clients, logger, world.rng), logger


# --- end to end ----------------------------------------------------------------------------


def test_smoke_run_end_to_end(smoke_dict, tmp_path):
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    assert run_dir == tmp_path / "smoke" / "default" / "seed_1"
    for f in RUN_FILES:
        assert (run_dir / f).is_file(), f
    assert (run_dir / "graph" / "day_01.json").is_file()
    assert (run_dir / "graph" / "day_02.json").is_file()
    assert (tmp_path / "smoke" / "personas.json").is_file()  # shared persona cache

    evs = events_of(run_dir)
    assert evs[0]["type"] == "run_start" and evs[0]["seed"] == 1
    assert evs[0]["condition"] == "default" and evs[0]["factor_values"] == {}
    assert evs[-1] == {"type": "run_end", "reason": "completed", "ticks_completed": 16}
    assert len(events_of(run_dir, "conversation")) >= 1
    assert len(events_of(run_dir, "decision")) == 6 * 16
    assert len(events_of(run_dir, "narration")) >= 16
    assert [e["shock_type"] for e in events_of(run_dir, "shock")] == ["resource_scarcity"]

    measures = read_jsonl(run_dir / "measures.jsonl")
    instruments = {m["instrument"] for m in measures if m["type"] == "measure"}
    assert instruments == {"swls", "esm_affect", "cohesion", "sociometric"}
    swls = [m for m in measures if m.get("instrument") == "swls"]
    assert sorted({(m["day"], m["tick"]) for m in swls}) == [(1, 7), (2, 15)]
    esm_ticks = sorted({m["tick"] for m in measures if m.get("instrument") == "esm_affect"})
    assert esm_ticks == [3, 7, 11, 15]
    attitudes = [m for m in measures if m["type"] == "attitude"]
    assert sorted({m["day"] for m in attitudes}) == [1, 2]  # pre (day before shock) and post
    assert all(m["value"] is not None for m in attitudes)

    tone = read_jsonl(run_dir / "tone.jsonl")
    assert tone and {"conversation_id", "speaker", "listeners", "valence"} <= set(tone[0])
    res = read_jsonl(run_dir / "resources.jsonl")
    states = [r for r in res if r["type"] == "state"]
    assert [(s["day"], s["resource"]) for s in states] == [(1, "food"), (2, "food")]

    assignment = json.loads((run_dir / "assignment.json").read_text())
    assert sorted(a["logic"] for a in assignment.values()) == ["esa"] * 3 + ["minimal"] * 3
    assert {a["slice"] for a in assignment.values()} == {0, 1}
    assert len(json.loads((run_dir / "personas.json").read_text())) == 6
    assert "name: smoke" in (run_dir / "config.resolved.yaml").read_text()


def test_deterministic_with_mock(smoke_dict, tmp_path):
    a = run_single(cfg_of(smoke_dict), "default", 1, tmp_path / "a")
    b = run_single(cfg_of(smoke_dict), "default", 1, tmp_path / "b")
    for f in ("events.jsonl", "measures.jsonl", "tone.jsonl", "resources.jsonl"):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
    assert (a / "graph" / "day_02.json").read_bytes() == (b / "graph" / "day_02.json").read_bytes()


def test_rerun_in_same_dir_reuses_persona_cache_and_matches(smoke_dict, tmp_path):
    a = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    first = (a / "events.jsonl").read_bytes()
    calls_first = len((a / "llm_calls.jsonl").read_text().splitlines())
    run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    assert (a / "events.jsonl").read_bytes() == first
    calls_second = len((a / "llm_calls.jsonl").read_text().splitlines())
    assert calls_second == calls_first  # persona calls are logged separately; log not appended
    assert (a / "llm_calls_personas.jsonl").read_text() == ""  # warm cache: no persona calls


def test_budgeted_runs_identical_with_cold_and_warm_persona_cache(smoke_dict, tmp_path):
    smoke_dict["budget"] = {"max_llm_calls": 60}
    a = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    cold = (a / "events.jsonl").read_bytes()
    assert len((a / "llm_calls_personas.jsonl").read_text().splitlines()) == 2 * 6
    assert len((a / "llm_calls.jsonl").read_text().splitlines()) == 60  # simulation calls only
    run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    assert (a / "events.jsonl").read_bytes() == cold
    assert events_of(a)[-1]["reason"] == "budget_exhausted"


def test_no_wall_clock_in_logged_files(smoke_dict, tmp_path):
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    for f in ("events.jsonl", "measures.jsonl", "tone.jsonl", "resources.jsonl"):
        text = (run_dir / f).read_text()
        assert "latency" not in text
        assert not re.search(r"20\d\d-\d\d-\d\d", text)


@pytest.mark.parametrize("meeting_tick, meets_at", [(None, 6), (3, 3), (0, None)])
def test_a_group_meets_at_its_tick_or_the_last_before_home(smoke_dict, tmp_path, meeting_tick, meets_at):
    # Left out, meeting_tick is ticks_per_day - 2 (tick 6 of 8). An explicit 0 is kept, and what
    # config_warnings says of it is what the run does: members are sent home at the first and last
    # tick, so the schedule never gathers them at the venue. Every agent rests, so only the
    # schedule moves anyone (a move an agent chose would win over it).
    from llm_island.config import config_warnings, resolved_config_yaml

    smoke_dict.update(days=1, measurement={}, shocks=[])
    smoke_dict["population"].update(size=4, mix=[{"fraction": 1.0, "model": "mock", "logic": "minimal"}])
    group = {"name": "Club", "size": 4, "venue": "park", "meeting_days": [0]}  # day 1 is a Monday
    if meeting_tick is not None:
        group["meeting_tick"] = meeting_tick
    smoke_dict["structure"]["groups"] = [group]
    cfg = cfg_of(smoke_dict)
    assert any(w.startswith("structure.groups[Club].meeting_tick: 0 ") for w in config_warnings(cfg)) == (
        meets_at is None)
    saved = yaml.safe_load(resolved_config_yaml(cfg))
    assert saved["structure"]["groups"][0]["meeting_tick"] == meeting_tick  # null when left out
    gm, logger = make_gm(cfg, tmp_path)
    [g] = gm.world.structure.groups
    assert g.meeting_tick == (6 if meeting_tick is None else meeting_tick)
    assert len(g.member_ids) == 4
    for agent in gm.world.agents.values():
        agent.logic = ScriptedLogic(Intent.rest())
    for tick in range(8):
        gm.step(tick)
    logger.close()
    at_park = [sorted(a for a, loc in e["locations"].items() if loc == "park")
               for e in events_of(tmp_path / "run", "tick")]  # fmt: skip
    assert len(at_park) == 8
    if meets_at is None:
        assert at_park == [[]] * 8
    else:
        assert at_park[meets_at - 1] == [] and at_park[meets_at] == g.member_ids


def test_a_factor_over_ticks_per_day_gives_each_condition_its_own_meeting_tick(smoke_dict, tmp_path):
    from llm_island.config import agent_ids, expand_conditions
    from llm_island.sim.runner import _dry_world

    smoke_dict["structure"]["groups"][0].pop("meeting_tick")
    smoke_dict["factors"] = {"ticks_per_day": [8, 5, 3]}
    for c, tick in zip(expand_conditions(cfg_of(smoke_dict)), (6, 3, 1)):
        gm, logger = make_gm(c.config, tmp_path / c.name)
        logger.close()
        assert gm.world.structure.groups[0].meeting_tick == tick
        assert _dry_world(c.config, agent_ids(c.config)).structure.groups[0].meeting_tick == tick  # validate's
        member = gm.world.structure.groups[0].member_ids[0]
        assert f"on Monday, Tuesday at {gm.world.clock.time_str(tick).split(', ')[1]}." in gm._groups_desc(member)


# --- robustness -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "intent, reason",
    [
        (Intent(kind="move", destination="atlantis"), "unknown_destination"),
        (Intent(kind="talk", target="zz"), "unknown_target"),
        (Intent(kind="take", resource="gold", amount=1), "unknown_resource"),
        (Intent(kind="take", resource="food", amount=10_000), "insufficient"),
        (Intent(kind="take", resource="food"), "invalid_amount"),
        (Intent(kind="vote", rule_id="r99", vote=True), "unknown_rule"),
        (Intent(kind="contribute", resource=None, amount=2), "unknown_resource"),
        (Intent(kind="propose_rule", resource="food"), "invalid_amount"),
    ],
)
def test_invalid_intent_refused(smoke_dict, tmp_path, intent, reason):
    cfg = cfg_of(smoke_dict)
    gm, logger = make_gm(cfg, tmp_path)
    agent = gm.world.agents["a00"]
    agent.logic = ScriptedLogic(intent)
    gm.step(0)
    gm.step(1)
    logger.close()
    actions = [e for e in events_of(tmp_path / "run", "action") if e["agent_id"] == "a00"]
    assert [(a["ok"], a["reason"]) for a in actions] == [(False, reason)] * 2
    failed = [e.text for e in agent.memory.all() if e.text.startswith("Your attempt to")]
    assert len(failed) == 2 and "failed" in failed[0]
    assert agent.location_id in gm.world.town


def test_take_over_adopted_cap_refused(smoke_dict, tmp_path):
    cfg = cfg_of(smoke_dict)
    gm, logger = make_gm(cfg, tmp_path)
    res = gm.world.resources
    rule = res.propose_rule("a01", "food", 2)
    for voter in ("a02", "a03"):
        res.vote(voter, rule.id, True)
    assert [r.status for r in res.resolve_rules({"a01"})] == ["adopted"]
    gm.world.agents["a00"].logic = ScriptedLogic(Intent(kind="take", resource="food", amount=3))
    gm.step(0)
    logger.close()
    act = next(e for e in events_of(tmp_path / "run", "action") if e["agent_id"] == "a00")
    assert (act["ok"], act["reason"]) == (False, "over_cap")


def _no_schedules(smoke_dict):
    smoke_dict["structure"]["households"] = {"size_range": [1, 1]}
    smoke_dict["structure"]["workplaces"] = [{"name": "Island Shop", "size": 0}]
    smoke_dict["structure"]["groups"] = [{"name": "Empty Club", "size": 0, "venue": "park"}]


def test_rule_proposal_known_only_by_co_location(smoke_dict, tmp_path):
    _no_schedules(smoke_dict)
    cfg = cfg_of(smoke_dict)
    gm, logger = make_gm(cfg, tmp_path)
    agents = gm.world.agents
    for a in agents.values():
        a.logic = Recording()
    home_a00 = agents["a00"].location_id
    agents["a00"].logic = Recording({0: Intent(kind="propose_rule", resource="food", cap=2)})
    watcher = Recording({1: Intent(kind="move", destination=home_a00)})
    agents["a01"].logic = watcher

    def sees(tick):
        ctx = watcher.contexts[tick]
        in_desc = "Proposed rule r00" in ctx.groups_desc
        votes = [o for o in ctx.options if '"vote"' in o and '"r00"' in o]
        assert in_desc == bool(votes)
        return in_desc

    gm.step(0)  # proposed at a00's home; a01 is alone at its own home
    gm.step(1)
    assert agents["a01"].location_id != home_a00 and not sees(1)
    gm.step(2)  # a01 arrives at a00's home; learns of the rule at the end of this tick
    assert agents["a01"].location_id == home_a00 and not sees(2)
    gm.step(3)
    assert sees(3)
    assert not any("Proposed rule" in ctx.groups_desc
                   for a in ("a02", "a03", "a04", "a05")
                   for ctx in agents[a].logic.contexts.values())  # fmt: skip
    logger.close()


def test_vote_on_unknown_proposal_refused(smoke_dict, tmp_path):
    _no_schedules(smoke_dict)
    gm, logger = make_gm(cfg_of(smoke_dict), tmp_path)
    agents = gm.world.agents
    for a in agents.values():
        a.logic = Recording()
    agents["a00"].logic = Recording({0: Intent(kind="propose_rule", resource="food", cap=2)})
    agents["a01"].logic = Recording({1: Intent(kind="vote", rule_id="r00", vote=True)})
    gm.step(0)
    gm.step(1)
    logger.close()
    act = next(e for e in events_of(tmp_path / "run", "action")
               if e["agent_id"] == "a01" and e["tick"] == 1)  # fmt: skip
    assert (act["ok"], act["reason"]) == (False, "unknown_rule")
    assert gm.world.resources.rules[0].votes == {"a00": True}


def test_rule_outcome_is_logged_and_told_at_the_first_place_holding_a_member(smoke_dict, tmp_path):
    """Resolution goes through the places in id order: the first one holding a current member
    logs the outcome, and only those present there are told."""
    _no_schedules(smoke_dict)
    gm, logger = make_gm(cfg_of(smoke_dict), tmp_path)
    agents = gm.world.agents
    for aid, agent in agents.items():
        agent.location_id = "cafe" if aid in ("a04", "a05") else "park"
    res = gm.world.resources
    rule = res.propose_rule("a00", "food", 2)  # proposed at the park
    for voter in ("a01", "a02"):
        res.vote(voter, rule.id, True)  # 3 of 6 town members: quorum
    gm._resolve_rules(5, 1)
    logger.close()
    (ev,) = events_of(tmp_path / "run", "rule")
    assert (ev["event"], ev["location_id"], ev["tick"]) == ("adopted", "cafe", 5)
    told = {aid for aid, a in agents.items() if any("(rule r00) was adopted" in o for o in a.pending_observations)}
    assert told == {"a04", "a05"}


def _pending_at_end(evs):
    """The rules a log leaves pending, as `rules_pending` records them: every proposed rule with no
    adopted or rejected event, with the proposer's yes and each accepted vote since (the last
    vote of an agent counts), in the order proposed."""
    rules = {}
    for e in evs:
        if e["type"] == "rule" and e["event"] == "proposed":
            rules[e["rule_id"]] = {k: e[k] for k in ("rule_id", "resource", "max_take_per_agent_per_day",
                                                      "proposer_id", "votes", "status")}  # fmt: skip
        elif e["type"] == "rule":
            del rules[e["rule_id"]]
        elif e["type"] == "action" and e["kind"] == "vote" and e["ok"] and e["rule_id"] in rules:
            rules[e["rule_id"]]["votes"][e["agent_id"]] = e["intent"]["vote"]
    return [{**r, "votes": dict(sorted(r["votes"].items()))} for r in rules.values()]  # proposal order


def _one_day(smoke_dict):
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    return smoke_dict


@pytest.mark.parametrize("budget", [None, 120], ids=["completed", "budget_exhausted"])
def test_rules_still_pending_are_logged_just_before_run_end(smoke_dict, tmp_path, budget):
    smoke_dict = _one_day(smoke_dict)
    smoke_dict["budget"] = {"max_llm_calls": budget}
    run_dir, error = run_single_checked(cfg_of(smoke_dict), "default", 1, tmp_path)
    evs = events_of(run_dir)
    end, pending = evs[-1], evs[-2]
    assert error is None and end["reason"] == ("completed" if budget is None else "budget_exhausted")
    last_tick = events_of(run_dir, "tick")[-1]  # the last tick the run started
    if budget is not None:
        assert last_tick["tick"] == end["ticks_completed"] < 7  # ran out part-way through it
    expected = _pending_at_end(evs)
    assert len(expected) >= 2 and all(r["status"] == "pending" for r in expected)
    assert pending == {"type": "rules_pending", "day": last_tick["day"], "tick": last_tick["tick"],
                       "rules": expected}  # fmt: skip
    ids = [r["rule_id"] for r in pending["rules"]]
    proposed = [e["rule_id"] for e in events_of(run_dir, "rule") if e["event"] == "proposed"]
    assert ids == [rid for rid in proposed if rid in ids]  # the order proposed, which is
    assert ids == sorted(ids, key=lambda rid: int(rid[1:]))  # numeric id order (r99 before r100)
    assert len(events_of(run_dir, "rules_pending")) == 1


def test_no_rules_pending_event_without_a_pending_rule(smoke_dict, tmp_path):
    smoke_dict = _one_day(smoke_dict)
    smoke_dict["resources"] = []  # nothing to propose a rule on
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    assert events_of(run_dir, "rule") == [] and events_of(run_dir, "rules_pending") == []
    assert events_of(run_dir)[-1]["reason"] == "completed"


@pytest.mark.parametrize("exc", [None, KeyboardInterrupt], ids=["error", "interrupted"])
def test_no_rules_pending_event_when_the_run_fails_or_is_interrupted(smoke_dict, tmp_path, monkeypatch, exc):
    smoke_dict = _one_day(smoke_dict)
    _failing_clients(monkeypatch, fail_seeds={1}, n=20, exc=exc)
    if exc is None:
        run_dir, _ = run_single_checked(cfg_of(smoke_dict), "default", 1, tmp_path)
    else:
        with pytest.raises(exc):
            run_single_checked(cfg_of(smoke_dict), "default", 1, tmp_path)
        run_dir = tmp_path / "smoke" / "default" / "seed_1"
    evs = events_of(run_dir)
    assert evs[-1]["reason"] == ("error" if exc is None else "interrupted")
    assert _pending_at_end(evs)  # a rule was pending when it stopped
    assert events_of(run_dir, "rules_pending") == []


@pytest.mark.parametrize("budget", [None, 120], ids=["completed", "budget_exhausted"])
def test_a_failure_writing_rules_pending_ends_the_run_in_error(smoke_dict, tmp_path, monkeypatch, budget):
    smoke_dict = _one_day(smoke_dict)
    smoke_dict["budget"] = {"max_llm_calls": budget}
    real = RunLogger.event

    def event(self, record):
        if record.get("type") == "rules_pending":
            raise OSError(28, "No space left on device")
        return real(self, record)

    monkeypatch.setattr(RunLogger, "event", event)
    run_dir, error = run_single_checked(cfg_of(smoke_dict), "default", 1, tmp_path)
    end = events_of(run_dir)[-1]
    assert error == "OSError: [Errno 28] No space left on device"
    assert end["type"] == "run_end" and end["reason"] == "error" and end["error"] == error
    assert end["ticks_completed"] == (8 if budget is None else len(events_of(run_dir, "tick")) - 1)
    assert run_end(run_dir) == end and events_of(run_dir, "rules_pending") == []


def test_parse_failure_marker_not_narrated(smoke_dict, tmp_path):
    gm, logger = make_gm(cfg_of(smoke_dict), tmp_path)
    gm.world.agents["a00"].client = Garbage()
    seen = []
    tagger = NarrationTagger(gm.instrument_client)
    inner = tagger.complete

    def spy(prompt, **kw):
        if kw.get("purpose") == "narration":
            seen.append(prompt)
        return inner(prompt, **kw)

    tagger.complete = spy
    gm.instrument_client = tagger
    gm.step(0)
    logger.close()
    assert seen and not any("parse_failure" in p for p in seen)


def test_unemployed_agents_not_employed(smoke_dict, tmp_path):
    gm, logger = make_gm(cfg_of(smoke_dict), tmp_path)
    logger.close()
    staff = {a for w in gm.world.structure.workplaces for a in w.member_ids}
    assert {a for a, ag in gm.world.agents.items() if ag.employed} == staff
    assert len(staff) == 3


def test_move_takes_effect_next_tick_and_beats_schedule(smoke_dict, tmp_path):
    smoke_dict["structure"]["workplaces"] = [{"name": "Island Shop", "size": 0}]
    smoke_dict["structure"]["groups"] = [{"name": "Empty Club", "size": 0, "venue": "park"}]
    cfg = cfg_of(smoke_dict)
    gm, logger = make_gm(cfg, tmp_path)
    agent = gm.world.agents["a00"]
    home = agent.location_id
    agent.logic = ScriptedLogic(Intent(kind="move", destination="cafe"))
    gm.step(0)
    assert agent.location_id == home  # moves apply at the next tick
    gm.step(1)
    assert agent.location_id == "cafe"
    agent.logic = ScriptedLogic(Intent.rest())
    gm.step(7)  # last tick of the day: the move decided at tick 1 still wins over going home
    assert agent.location_id == "cafe"
    gm.step(8)  # no pending move: the schedule (home at the start of the day) applies
    assert agent.location_id == home
    logger.close()


def test_explicit_move_beats_work_schedule(smoke_dict, tmp_path):
    gm, logger = make_gm(cfg_of(smoke_dict), tmp_path)
    worker = gm.world.structure.workplaces[0].member_ids[0]
    agent = gm.world.agents[worker]
    for a in gm.world.agents.values():
        a.logic = Recording()
    agent.logic = Recording({1: Intent(kind="move", destination="cafe")})
    gm.step(0)
    gm.step(1)  # Monday 09:00, a work tick: at work, decides to go to the cafe
    assert agent.location_id == gm.world.structure.workplaces[0].location_id
    gm.step(2)  # 11:00, still a work tick
    assert agent.location_id == "cafe"
    logger.close()
    tick2 = next(e for e in events_of(tmp_path / "run", "tick") if e["tick"] == 2)
    assert tick2["locations"][worker] == "cafe"


# --- shocks and measurement -----------------------------------------------------------------


def test_job_loss_lowers_shocked_swls_vs_controls_mock(smoke_dict, tmp_path):
    smoke_dict["shocks"].append({"type": "job_loss", "day": 2, "tick": 0, "targets": {"fraction": 0.5}})
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    shock = next(e for e in events_of(run_dir, "shock") if e["shock_type"] == "job_loss")
    targets = set(shock["targets"])
    assert targets and shock["controls"]
    swls = {m["agent_id"]: m["scores"]["total"] for m in read_jsonl(run_dir / "measures.jsonl")
            if m.get("instrument") == "swls" and m["day"] == 2}  # fmt: skip
    shocked = [v for a, v in swls.items() if a in targets]
    controls = [v for a, v in swls.items() if a not in targets]
    assert sum(shocked) / len(shocked) < sum(controls) / len(controls)


def test_unknown_group_venue_is_config_error(smoke_dict, tmp_path):
    smoke_dict["structure"]["groups"][0]["venue"] = "moon"
    with pytest.raises(ConfigError, match=r"structure\.groups\[0\]\.venue"):
        run_single(cfg_of(smoke_dict), "default", 1, tmp_path)


def test_instrument_administered_by_level_not_section(smoke_dict, tmp_path):
    smoke_dict["measurement"]["individual"] = {"cohesion": "daily", "perceived_support": "daily"}
    smoke_dict["measurement"]["group"] = {}
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    ms = [m for m in read_jsonl(run_dir / "measures.jsonl") if m["type"] == "measure"]
    coh = [m for m in ms if m["instrument"] == "cohesion"]
    assert coh and all("group_id" in m for m in coh)
    assert {m["agent_id"] for m in ms if m["instrument"] == "perceived_support"} == {
        f"a{i:02d}" for i in range(6)
    }


# --- experiment runner ---------------------------------------------------------------------


def test_run_experiment_conditions_and_shared_population(smoke_dict, tmp_path):
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    smoke_dict["factors"] = {"logic": ["minimal", "esa"]}
    cfg = cfg_of(smoke_dict)
    dirs = run_experiment(cfg, tmp_path)
    assert [d.relative_to(tmp_path).as_posix() for d in dirs] == [
        "smoke/logic=minimal/seed_1", "smoke/logic=esa/seed_1",
    ]  # fmt: skip
    p0, p1 = ((d / "personas.json").read_text() for d in dirs)
    assert p0 == p1
    a0, a1 = (json.loads((d / "assignment.json").read_text()) for d in dirs)
    assert {k: v["slice"] for k, v in a0.items()} == {k: v["slice"] for k, v in a1.items()}
    assert {v["logic"] for v in a1.values()} == {"esa"}
    assert events_of(dirs[1])[0]["factor_values"] == {"population.mix[*].logic": "esa"}

    only = run_experiment(cfg, tmp_path / "x", conditions=["logic=esa"], seeds=[7])
    assert [d.relative_to(tmp_path / "x").as_posix() for d in only] == ["smoke/logic=esa/seed_7"]
    with pytest.raises(ConfigError, match="conditions"):
        run_experiment(cfg, tmp_path / "y", conditions=["logic=nope"])


def test_run_experiment_reports_each_run_as_it_ends(smoke_dict, tmp_path):
    """`on_run_start(run, i, n)` before each run that executes (n counts only those) and
    `on_run_end(run, error)` as soon as each run ends, or at its place for a skipped one, on the
    calling thread: seed 1 has ended, and seed 2 not started, when seed 1 is reported."""
    smoke_dict.update(days=1, shocks=[], seeds=[1, 2])
    cfg = cfg_of(smoke_dict)
    seen = []

    def start(run, i, n):
        seen.append(("start", run.seed, i, n, run.run_dir.exists(), threading.current_thread().name))

    def end(run, error):
        seen.append(("end", run.seed, run.skip, error, (run.run_dir.parent / "seed_2").exists()))

    dirs = run_experiment(cfg, tmp_path, on_run_start=start, on_run_end=end)
    main = threading.main_thread().name
    assert seen == [("start", 1, 1, 2, False, main), ("end", 1, False, None, False),
                    ("start", 2, 2, 2, False, main), ("end", 2, False, None, True)]
    assert [d.name for d in dirs] == ["seed_1", "seed_2"]

    seen.clear()
    _set_reason(dirs[1], "interrupted")  # seed 2 runs again, seed 1 is skipped
    run_experiment(cfg, tmp_path, skip_completed=True, on_run_start=start, on_run_end=end)
    assert seen == [("end", 1, True, None, True), ("start", 2, 1, 1, True, main), ("end", 2, False, None, True)]


def test_run_experiment_reports_a_failed_run_with_its_error(smoke_dict, tmp_path, monkeypatch):
    from llm_island.sim import runner

    smoke_dict.update(days=1, shocks=[], seeds=[1, 2])
    real = runner.build_world

    def build_world(cfg, seed, *args, **kwargs):
        if seed == 1:
            raise RuntimeError("boom")
        return real(cfg, seed, *args, **kwargs)

    monkeypatch.setattr(runner, "build_world", build_world)
    ended = []
    runs = run_experiment(cfg_of(smoke_dict), tmp_path, on_run_end=lambda run, error: ended.append((run.seed, error)))
    assert ended == [(1, "RuntimeError: boom"), (2, None)]
    assert runs.failed == [(runs[0], "RuntimeError: boom")]


def _set_reason(run_dir, reason):
    events = run_dir / "events.jsonl"
    lines = events.read_text().splitlines()
    end = json.loads(lines[-1])
    end["reason"] = reason
    events.write_text("\n".join([*lines[:-1], json.dumps(end)]) + "\n")


def test_estimate_calls(smoke_dict):
    est = estimate_calls(cfg_of(smoke_dict))
    for key in ("decisions_minimal", "decisions_esa", "utterances", "tone", "narration",
                "measures", "total"):  # fmt: skip
        assert key in est
    ticks = 2 * 8
    assert est["decisions_minimal"] == 3 * ticks
    assert est["decisions_esa"] == 3 * ticks * 4
    assert est["narration"] == 6 * ticks
    calls = {k: v for k, v in est.items() if k not in ("total", "runs")}
    assert est["total"] == sum(calls.values())


def test_estimate_bounds_actual_smoke_run(smoke_dict, tmp_path):
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    actual = len((run_dir / "llm_calls.jsonl").read_text().splitlines())
    assert actual <= estimate_calls(cfg_of(smoke_dict))["total"]


# --- validation before any LLM call -------------------------------------------------------


class NoCalls:
    name = "nocalls"

    def complete(self, *a, **kw):  # pragma: no cover - must never be reached
        raise AssertionError("validation must not call an LLM")


@pytest.mark.parametrize("shock, field", [
    ({"type": "mugging", "day": 1, "targets": {"agents": ["a00", "a99"]}}, r"shocks\[1\].*a99"),
    ({"type": "exclusion", "day": 2, "params": {"agent": "a99",
      "scope": {"kind": "group", "id": "g00"}}}, r"shocks\[1\].*params\.agent"),
    ({"type": "exclusion", "day": 2, "params": {"agent": "a00",
      "scope": {"kind": "group", "id": "g07"}}}, r"shocks\[1\].*g07"),
    ({"type": "custom", "day": 1, "params": {"text": "x", "effects": ["oops"]}},
     r"shocks\[1\].*effects\[0\]"),
    ({"type": "custom", "day": 1, "params": {"text": "x", "effects": [
        {"op": "set_param", "resource": "water", "quantity": 1}]}}, r"shocks\[1\].*water"),
    ({"type": "rumour", "day": 1, "params": {"claim": "x", "about": "a42"}}, r"shocks\[1\].*a42"),
])
def test_validate_dry_runs_every_shock(smoke_dict, shock, field, tmp_path, monkeypatch):
    from llm_island.sim import runner

    smoke_dict["shocks"].append(shock)
    cfg = cfg_of(smoke_dict)
    monkeypatch.setattr(runner, "build_clients", lambda *a, **k: {"mock": NoCalls()})
    with pytest.raises(ConfigError, match=field):
        runner.validate_run_config(cfg)
    with pytest.raises(ConfigError, match=field):
        run_single(cfg, "default", 1, tmp_path)
    assert not (tmp_path / "smoke").exists()


@pytest.mark.parametrize("rumours, field", [
    ([{"claim": "no id"}], r"rumours\[0\]\.id"),
    ([{"id": "r1", "claim": "x", "about": "zz"}], r"rumours\[0\]\.about"),
    (["just text"], r"rumours"),
    ([{"id": "r1", "claim": "x", "abuot": "a00"}], r"rumours\[0\].*abuot"),
])
def test_validate_checks_config_rumours(smoke_dict, rumours, field):
    from llm_island.sim.runner import validate_run_config

    smoke_dict["rumours"] = rumours
    with pytest.raises(ConfigError, match=field):
        validate_run_config(cfg_of(smoke_dict))


def _rumour_shock(day: int, rid: str | None = None, claim: str = "the well is dry", about: str | None = None) -> dict:
    params = {"claim": claim} | ({"id": rid} if rid is not None else {}) | ({"about": about} if about else {})
    return {"type": "rumour", "day": day, "params": params}


DIFFERENT = ("rumour id {rid!r} is given to a different rumour (claim or about) at {at}; one id names one rumour, "
             "and may repeat only with the same claim and about (to seed it again)")
AUTO = "has no (or an empty) params.id and gets {rid!r} automatically"
OWN = " (rum<n>, n counting the rumours before it): give it an id of its own"


@pytest.mark.parametrize("rumours, shocks, message", [
    # Among the top-level rumours.
    ([{"id": "r1", "claim": "a"}, {"id": "r1", "claim": "b"}], [],
     "rumours[1].id: " + DIFFERENT.format(rid="r1", at="rumours[0]")),
    # Among rumour shocks, named in the order they fire (shocks[1] fires on day 1, before shocks[0]).
    ([], [_rumour_shock(2, "r1"), _rumour_shock(1, "r1", "b")],
     "shocks[0].params.id: " + DIFFERENT.format(rid="r1", at="shocks[1].params.id")),
    # Across the two: top-level rumours are registered first.
    ([{"id": "r1", "claim": "a"}], [_rumour_shock(1, "r1")],
     "shocks[0].params.id: " + DIFFERENT.format(rid="r1", at="rumours[0]")),
    # An id-less (or empty-id) rumour shock gets rum<n>, n the rumours before it (`sim.shocks._rumour`).
    ([{"id": "x", "claim": "a"}, {"id": "rum02", "claim": "b"}], [_rumour_shock(1)],
     "shocks[0]: " + DIFFERENT.format(rid="rum02", at="rumours[1]") + "; shocks[0] " + AUTO.format(rid="rum02")
     + OWN),
    ([{"id": "rum01", "claim": "a"}], [_rumour_shock(1, "")],
     "shocks[0]: " + DIFFERENT.format(rid="rum01", at="rumours[0]") + "; shocks[0] " + AUTO.format(rid="rum01")
     + OWN),
    ([], [_rumour_shock(2, "rum00", "b"), _rumour_shock(1)],
     "shocks[0].params.id: " + DIFFERENT.format(rid="rum00", at="shocks[1], which " + AUTO.format(rid="rum00"))),
    # `about` is part of the rumour: the same claim about someone else, or about no one, is another.
    ([{"id": "r1", "claim": "a", "about": "a00"}, {"id": "r1", "claim": "a", "about": "a01"}], [],
     "rumours[1].id: " + DIFFERENT.format(rid="r1", at="rumours[0]")),
    ([{"id": "r1", "claim": "the well is dry", "about": "a00"}], [_rumour_shock(1, "r1")],
     "shocks[0].params.id: " + DIFFERENT.format(rid="r1", at="rumours[0]")),
    ([], [_rumour_shock(2, "r1", about="a01"), _rumour_shock(1, "r1", about="a00")],
     "shocks[0].params.id: " + DIFFERENT.format(rid="r1", at="shocks[1].params.id")),
], ids=["two-rumours", "two-shocks", "rumour-and-shock", "no-id-gets-a-taken-id", "empty-id-gets-a-taken-id",
        "id-taken-by-an-automatic-id", "two-rumours-about-others", "rumour-and-shock-about-no-one",
        "two-shocks-about-others"])
def test_validate_refuses_a_rumour_id_given_to_two_rumours(smoke_dict, rumours, shocks, message):
    # A run keys rumours by id (reach, tone ratings), so two rumours with one id would merge.
    from llm_island.sim.runner import validate_run_config

    smoke_dict["rumours"] = rumours
    smoke_dict["shocks"] += shocks
    smoke_dict["shocks"][0]["day"] = 2  # the fixture's scarcity shock, which registers no rumour
    shift = len(smoke_dict["shocks"]) - len(shocks)
    message = re.sub(r"shocks\[(\d+)\]", lambda m: f"shocks[{int(m.group(1)) + shift}]", message)
    with pytest.raises(ConfigError) as e:
        validate_run_config(cfg_of(smoke_dict))
    assert str(e.value) == message


def test_validate_accepts_distinct_rumour_ids(smoke_dict):
    from llm_island.sim.runner import validate_run_config

    smoke_dict["rumours"] = [{"id": "r1", "claim": "a"}, {"id": "R1", "claim": "b"}]
    # Ids are case-sensitive; the id-less shocks get rum03 and rum04, which no other rumour has.
    smoke_dict["shocks"] += [_rumour_shock(1, "r2"), _rumour_shock(1), _rumour_shock(2), _rumour_shock(2, "rum01")]
    validate_run_config(cfg_of(smoke_dict))


@pytest.mark.parametrize("about", [None, "a02"])
def test_validate_accepts_a_rumour_id_repeated_with_its_rumour(smoke_dict, about):
    # The same id, claim and about again seeds the one rumour again (`rumour_reach` counts every
    # seed), whether given top-level, by a shock, across the two, or automatically.
    from llm_island.sim.runner import validate_run_config

    rumour = {"id": "r1", "claim": "the well is dry"} | ({"about": about} if about else {})
    smoke_dict["rumours"] = [rumour, dict(rumour)]
    # The id-less shock fires after four rumours, so gets rum04, as the shock after it names.
    smoke_dict["shocks"] += [_rumour_shock(1, "r1", about=about), _rumour_shock(2, "r1", about=about),
                             _rumour_shock(2, about=about), _rumour_shock(2, "rum04", about=about)]
    validate_run_config(cfg_of(smoke_dict))
    for change in ({"claim": "the well is full"}, {"about": "a03"}):
        smoke_dict["shocks"][-1]["params"] = _rumour_shock(2, "rum04", about=about)["params"] | change
        with pytest.raises(ConfigError, match=re.escape("rumour id 'rum04' is given to a different rumour (claim or "
                                                        "about) at shocks[")):
            validate_run_config(cfg_of(smoke_dict))


def test_validate_checks_resource_scope_and_explicit_members(smoke_dict):
    from llm_island.sim.runner import validate_run_config

    bad = {"name": "fund", "scope": "group", "scope_id": "g09", "quantity": 1}
    smoke_dict["resources"].append(bad)
    with pytest.raises(ConfigError, match=r"resources\[1\]\.scope_id"):
        validate_run_config(cfg_of(smoke_dict))
    smoke_dict["resources"].pop()
    smoke_dict["structure"]["groups"][0]["members"] = ["a00", "a77"]
    with pytest.raises(ConfigError, match=r"structure\.groups\[0\]\.members"):
        validate_run_config(cfg_of(smoke_dict))


@pytest.mark.parametrize("personas, match", [
    ([{"id": "a01"}], r"population\.personas\[0\]\.id: duplicate agent id 'a01'"),
    ([{}, {"id": "a00"}], r"population\.personas\[1\]\.id: duplicate agent id 'a00'"),
    ([{"id": 7}], r"population\.personas\[0\]\.id: must be a non-empty string"),
])
def test_validate_rejects_bad_planted_ids(smoke_dict, personas, match):
    from llm_island.sim.runner import validate_run_config

    smoke_dict["population"]["personas"] = personas
    with pytest.raises(ConfigError, match=match):
        validate_run_config(cfg_of(smoke_dict))


def test_validate_accepts_unique_planted_id(smoke_dict):
    from llm_island.sim.runner import agent_ids, validate_run_config

    smoke_dict["population"]["personas"] = [{"id": "zed"}]
    validate_run_config(cfg_of(smoke_dict))
    assert agent_ids(cfg_of(smoke_dict)) == ["a01", "a02", "a03", "a04", "a05", "zed"]


@pytest.mark.parametrize("cache, says", [
    (".", "is a directory"),
    ("{tmp}", "is a directory"),
    ("personas/", "ends in a path separator"),
    ("{tmp}/new/", "ends in a path separator"),
])
def test_validate_refuses_a_persona_cache_that_is_a_directory(smoke_dict, tmp_path, cache, says):
    """A directory as `persona_cache` would fail every run with IsADirectoryError once its
    directory was cleared; the check refuses it, and one ending in a separator, up front."""
    from llm_island.sim.runner import validate_run_config

    smoke_dict["population"]["persona_cache"] = cache.format(tmp=tmp_path)
    with pytest.raises(ConfigError, match=rf"population\.persona_cache: .*{says}"):
        validate_run_config(cfg_of(smoke_dict))


def test_validate_accepts_a_persona_cache_file_that_does_not_exist_yet(smoke_dict, tmp_path):
    from llm_island.sim.runner import validate_run_config

    smoke_dict["population"]["persona_cache"] = str(tmp_path / "personas" / "p.json")
    validate_run_config(cfg_of(smoke_dict))
    (tmp_path / "p.json").write_text("{}")
    smoke_dict["population"]["persona_cache"] = str(tmp_path / "p.json")
    validate_run_config(cfg_of(smoke_dict))


def test_plan_runs_refuses_an_effective_persona_cache_that_is_a_directory(smoke_dict, tmp_path):
    from llm_island.sim.runner import plan_runs

    (tmp_path / "smoke" / "personas.json").mkdir(parents=True)
    with pytest.raises(ConfigError, match=r"population\.persona_cache: the persona cache .* \(the default"):
        plan_runs(cfg_of(smoke_dict), tmp_path)
    with pytest.raises(ConfigError, match="the default"):
        run_experiment(cfg_of(smoke_dict), tmp_path)
    plan_runs(cfg_of(smoke_dict), tmp_path / "elsewhere")  # a file still to be written is fine


class DropsAnswers:
    """Mock-backed client whose questionnaire replies miss one item and garble another."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.max_tokens = []

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        resp = self.inner.complete(prompt, system=system, purpose=purpose, agent_id=agent_id)
        if purpose == "questionnaire":
            self.max_tokens.append(max_tokens)
            answers = json.loads(resp.text)["answers"]
            keys = sorted(answers)
            answers.pop(keys[0])
            if len(keys) > 1:
                answers[keys[1]] = "a lot"
            resp = LLMResponse(json.dumps({"answers": answers}), "stub", 1, 1, 0.0)
        return resp


def test_partial_questionnaire_logged_as_partial_parse_failure(smoke_dict, tmp_path):
    smoke_dict["models"]["mock"]["max_tokens"] = 300
    gm, logger = make_gm(cfg_of(smoke_dict), tmp_path)
    agent = gm.world.agents["a00"]
    agent.client = DropsAnswers(agent.client)
    for tick in range(8):
        gm.step(tick)
    logger.close()
    run = tmp_path / "run"
    fails = [e for e in events_of(run, "parse_failure") if e.get("agent_id") == "a00"]
    swls = next(e for e in fails if e.get("instrument") == "swls")
    assert swls["purpose"] == "questionnaire" and swls["partial"] is True
    assert swls["missing_items"] == ["swls_1", "swls_2"]
    rec = next(m for m in read_jsonl(run / "measures.jsonl")
               if m["agent_id"] == "a00" and m.get("instrument") == "swls")  # fmt: skip
    assert rec["missing_items"] == ["swls_1", "swls_2"] and "parse_failure" not in rec
    assert rec["scores"]["total"] is not None
    assert set(agent.client.max_tokens) == {1500}  # max(profile max_tokens, 1500)
    others = [m for m in read_jsonl(run / "measures.jsonl") if m["agent_id"] != "a00"]
    assert all(m["missing_items"] == [] for m in others)


class RatesFirstTurnOnly:
    """Mock-backed instrument client whose tone replies rate only the first utterance."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        resp = self.inner.complete(prompt, system=system, purpose=purpose, agent_id=agent_id)
        if purpose == "tone":
            ratings = json.loads(resp.text)["ratings"][:1]
            resp = LLMResponse(json.dumps({"ratings": ratings}), "stub", 1, 1, 0.0)
        return resp


def test_partial_tone_rating_logged_as_partial_parse_failure(smoke_dict, tmp_path):
    smoke_dict["structure"]["households"] = {"size_range": [6, 6]}  # everyone together at tick 0
    gm, logger = make_gm(cfg_of(smoke_dict), tmp_path)
    gm.instrument_client = RatesFirstTurnOnly(gm.instrument_client)
    for tick in range(8):
        gm.step(tick)
    logger.close()
    convs = {e["id"]: e for e in events_of(tmp_path / "run", "conversation")}
    fails = [e for e in events_of(tmp_path / "run", "parse_failure") if e["purpose"] == "tone"]
    multi = [c for c in convs.values() if len(c["utterances"]) > 1]
    assert multi and len(fails) == len(multi)
    for e in fails:
        n = len(convs[e["conversation_id"]]["utterances"])
        assert e["partial"] is True and e["unrated_turns"] == list(range(1, n))


# --- order, secrecy, conversation context ------------------------------------------------


def test_application_and_initiation_order_not_fixed_by_id(smoke_dict, tmp_path):
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    first_applied, initiators = set(), set()
    for seed in range(1, 7):
        run_dir = run_single(cfg_of(smoke_dict), "default", seed, tmp_path / str(seed))
        actions = events_of(run_dir, "action")
        for tick in {a["tick"] for a in actions}:
            first_applied.add(next(a["agent_id"] for a in actions if a["tick"] == tick))
        for c in events_of(run_dir, "conversation"):
            if c["utterances"]:
                initiators.add(c["utterances"][0]["speaker_id"])
    assert len(first_applied) > 1 and first_applied != {"a00"}
    assert len(initiators) > 1 and initiators != {"a00"}


def test_secret_take_offered_and_recorded(smoke_dict, tmp_path):
    gm, logger = make_gm(cfg_of(smoke_dict), tmp_path)
    agents = gm.world.agents
    for a in agents.values():
        a.logic = Recording()
    agents["a00"].logic = Recording({0: Intent(kind="take", resource="food", amount=3, secret=True)})
    gm.step(0)
    logger.close()
    opts = agents["a01"].logic.contexts[0].options
    assert '- option: {"kind": "take", "resource": "food", "amount": 1, "secret": true}' in opts
    assert '- option: {"kind": "take", "resource": "food", "amount": 3}' in opts
    act = next(e for e in events_of(tmp_path / "run", "action") if e["agent_id"] == "a00")
    assert act["ok"] and act["secret"] is True
    ledger = [r for r in read_jsonl(tmp_path / "run" / "resources.jsonl") if r["type"] == "ledger"]
    assert [(r["agent_id"], r["secret"]) for r in ledger] == [("a00", True)]


def test_mock_picks_secret_takes(smoke_dict, tmp_path):
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    takes = [e for e in events_of(run_dir, "action") if e["kind"] == "take" and e["ok"]]
    assert any(t["secret"] for t in takes)


class PromptRecorder:
    """Mock-backed client that keeps every utterance prompt."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.utterances = []

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        if purpose == "utterance":
            self.utterances.append((agent_id, prompt))
        return self.inner.complete(prompt, system=system, purpose=purpose, agent_id=agent_id)


def test_utterance_prompt_carries_memory_and_situation(smoke_dict, tmp_path):
    smoke_dict["structure"]["households"] = {"size_range": [6, 6]}  # everyone together at tick 0
    gm, logger = make_gm(cfg_of(smoke_dict), tmp_path)
    rumour = "Rumour has it that the harbour master sold the town's fishing rights."
    for a in gm.world.agents.values():
        a.memory.add(0, rumour, importance=0.9)
        a.client = PromptRecorder(a.client)
    gm.step(0)
    logger.close()
    prompts = [p for a in gm.world.agents.values() for p in a.client.utterances]
    assert prompts
    for aid, prompt in prompts:
        remember = prompt.split("## What you remember\n", 1)[1].split("\n## ", 1)[0]
        assert rumour in remember
        happened = prompt.split("## What just happened\n", 1)[1].split("\n## ", 1)[0]
        assert "At " in happened  # this tick's narration, not yet acted on
        assert "You live at" in prompt.split("## Your place in town\n", 1)[1]
    # peeking does not drain: the observations are still pending for the next decision
    assert all(a.pending_observations for a in gm.world.agents.values())


# --- concurrency, failures, stale outputs ------------------------------------------------


def test_concurrency_gives_identical_logs(smoke_dict, tmp_path):
    smoke_dict["population"]["mix"] = [
        {"fraction": 0.34, "model": "mock", "logic": "minimal"},
        {"fraction": 0.33, "model": "mock", "logic": "rational"},
        {"fraction": 0.33, "model": "mock", "logic": "esa"},
    ]
    a = run_single(cfg_of(smoke_dict), "default", 1, tmp_path / "seq")
    smoke_dict["runtime"] = {"concurrency": 4}
    b = run_single(cfg_of(smoke_dict), "default", 1, tmp_path / "par")
    assert events_of(b)[-1]["reason"] == "completed"
    for f in ("events.jsonl", "measures.jsonl", "tone.jsonl", "resources.jsonl"):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
    calls_a = sorted((a / "llm_calls.jsonl").read_text().splitlines())
    calls_b = sorted((b / "llm_calls.jsonl").read_text().splitlines())
    assert calls_a == calls_b  # same calls; only their order in the file may differ


def test_concurrency_must_be_positive(smoke_dict):
    smoke_dict["runtime"] = {"concurrency": 0}
    with pytest.raises(ConfigError, match="runtime.concurrency"):
        cfg_of(smoke_dict)


class FailsAt:
    """Wraps a client and raises (`exc()`, default a RuntimeError) once the n-th narration call
    is reached."""

    def __init__(self, inner, n, exc=None):
        self.inner, self.n, self.name = inner, n, inner.name
        self.exc = exc or (lambda: RuntimeError("provider exploded"))
        self.seen = 0
        self._lock = threading.Lock()  # runs with concurrency > 1 call from several threads

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        if purpose == "narration":
            with self._lock:
                self.seen += 1
                explode = self.seen >= self.n
            if explode:
                raise self.exc()
        return self.inner.complete(prompt, system=system, purpose=purpose, agent_id=agent_id,
                                   max_tokens=max_tokens)  # fmt: skip


def _failing_clients(monkeypatch, fail_seeds, n=3, exc=None):
    from llm_island.sim import runner

    real = runner.build_clients

    def build(cfg, seed, log):
        clients = real(cfg, seed, log)
        if seed in fail_seeds:
            clients = {k: FailsAt(c, n, exc) for k, c in clients.items()}
        return clients

    monkeypatch.setattr(runner, "build_clients", build)


@pytest.mark.parametrize("concurrency", [1, 3])
def test_run_error_logged_and_experiment_continues(smoke_dict, tmp_path, monkeypatch, concurrency):
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    smoke_dict["seeds"] = [1, 2]
    smoke_dict["runtime"] = {"concurrency": concurrency}
    _failing_clients(monkeypatch, fail_seeds={1})
    runs = run_experiment(cfg_of(smoke_dict), tmp_path)
    assert len(runs) == 2
    bad, good = runs
    end = events_of(bad)[-1]
    assert end["type"] == "run_end" and end["reason"] == "error"
    assert end["error"] == "RuntimeError: provider exploded"
    assert events_of(good)[-1]["reason"] == "completed"
    assert runs.failed == [(bad, "RuntimeError: provider exploded")]


@pytest.mark.parametrize("exc, error", [(KeyboardInterrupt, "interrupted (SIGINT)"),
                                        (Terminated, "interrupted (SIGTERM)")])
def test_an_interrupt_logs_an_interrupted_run_end_and_stops_the_experiment(smoke_dict, tmp_path,
                                                                           monkeypatch, exc, error):
    """Ctrl-C (or SIGTERM under `run`, raised as Terminated) ends the run with reason
    interrupted, its tick count and the signal, then stops the experiment: no later run starts."""
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    smoke_dict["seeds"] = [1, 2]
    _failing_clients(monkeypatch, fail_seeds={1}, n=20, exc=exc)
    with pytest.raises(exc) as info:
        run_experiment(cfg_of(smoke_dict), tmp_path)
    run_dir = tmp_path / "smoke" / "default" / "seed_1"
    assert info.value.run_dir == run_dir and info.value.run_started is True  # for the CLI's message
    end = events_of(run_dir)[-1]
    ticks = len(events_of(run_dir, "tick"))
    assert ticks >= 1 and end == {"type": "run_end", "reason": "interrupted", "ticks_completed": ticks - 1,
                                  "error": error}
    assert run_end(run_dir) == end
    assert not (tmp_path / "smoke" / "default" / "seed_2").exists()


@pytest.mark.parametrize("step_interrupts", [False, True], ids=["after-the-last-tick", "second-ctrl-c"])
def test_an_interrupt_while_closing_the_game_master_still_leaves_a_run_end(smoke_dict, tmp_path, monkeypatch,
                                                                         step_interrupts):
    """run_end is written and the logger closed before the game master's pool is shut down, so a
    (second) Ctrl-C while it waits for calls in flight loses no run_end; the interrupt that escapes
    still names the run."""
    from llm_island.sim.game_master import GameMaster

    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    smoke_dict["seeds"] = [1, 2]
    real_step = GameMaster.step

    def step(self, tick):
        if step_interrupts and tick == 2:
            raise KeyboardInterrupt
        return real_step(self, tick)

    def close(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(GameMaster, "step", step)
    monkeypatch.setattr(GameMaster, "close", close)
    with pytest.raises(KeyboardInterrupt) as info:
        run_experiment(cfg_of(smoke_dict), tmp_path)
    run_dir = tmp_path / "smoke" / "default" / "seed_1"
    assert info.value.run_dir == run_dir and info.value.run_started is True
    expected = ({"type": "run_end", "reason": "interrupted", "ticks_completed": 2, "error": "interrupted (SIGINT)"}
                if step_interrupts else {"type": "run_end", "reason": "completed", "ticks_completed": 8})
    assert events_of(run_dir)[-1] == expected
    assert not (tmp_path / "smoke" / "default" / "seed_2").exists()


def test_an_interrupt_while_writing_run_end_still_closes_the_logger(smoke_dict, tmp_path, monkeypatch):
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    real_event = RunLogger.event
    loggers = []

    def event(self, record):
        if record["type"] == "run_end":
            loggers.append(self)
            raise KeyboardInterrupt  # a second Ctrl-C, mid-write
        return real_event(self, record)

    monkeypatch.setattr(RunLogger, "event", event)
    with pytest.raises(KeyboardInterrupt) as info:
        run_experiment(cfg_of(smoke_dict), tmp_path)
    assert info.value.run_dir == tmp_path / "smoke" / "default" / "seed_1"
    assert len(loggers) == 1 and loggers[0].closed
    assert all(f.closed for f in loggers[0]._files.values())


class _FailsToClose:
    """A log stream whose close() closes it, then raises `exc` (as a flush failing on a full disk
    does); every other attribute is the stream's own."""

    def __init__(self, inner, exc):
        self.inner, self.exc = inner, exc

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def close(self):
        self.inner.close()
        raise self.exc


def test_logger_close_closes_every_stream_when_some_fail_and_raises_the_first_error(tmp_path):
    logger = RunLogger(tmp_path / "run")
    logger._files["measures"] = _FailsToClose(logger._files["measures"], OSError("disk full"))
    logger._files["tone"] = _FailsToClose(logger._files["tone"], ValueError("second"))
    with pytest.raises(OSError, match="disk full"):
        logger.close()
    assert logger.closed and all(f.closed for f in logger._files.values())
    logger.close()  # closed already: nothing more to do, nothing raised


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, Terminated])
def test_logger_close_raises_an_interrupt_before_an_earlier_error_with_that_error_as_a_note(tmp_path, interrupt):
    logger = RunLogger(tmp_path / "run")
    logger._files["measures"] = _FailsToClose(logger._files["measures"], OSError("disk full"))
    logger._files["tone"] = _FailsToClose(logger._files["tone"], interrupt())
    logger._files["resources"] = _FailsToClose(logger._files["resources"], ValueError("third"))
    with pytest.raises(interrupt) as info:
        logger.close()
    assert info.value.__notes__ == ["before it, closing a run log failed: OSError: disk full"]
    assert logger.closed and all(f.closed for f in logger._files.values())


def test_logger_close_data_streams_closes_all_but_events_which_it_flushes(tmp_path):
    logger = RunLogger(tmp_path / "run")
    logger.event({"type": "tick"})
    logger.measure({"type": "measure"})
    logger._files["tone"] = _FailsToClose(logger._files["tone"], OSError("disk full"))
    with pytest.raises(OSError, match="disk full"):
        logger.close_data_streams()
    files = logger._files
    assert all(files[k].closed for k in ("measures", "tone", "resources")) and not files["events"].closed
    assert not logger.closed and (tmp_path / "run" / "events.jsonl").read_text() == '{"type": "tick"}\n'
    logger.event({"type": "run_end"})
    logger.close()
    assert logger.closed and files["events"].closed
    assert events_of(tmp_path / "run")[-1] == {"type": "run_end"}


def _stream_fails_to_close(monkeypatch, stream, loggers, exc=None):
    """Every RunLogger started from now has `stream` raise `exc` (OSError("disk full")) from close()
    once closed; the loggers are collected in `loggers`."""
    real = RunLogger.__init__

    def init(self, run_dir):
        real(self, run_dir)
        self._files[stream] = _FailsToClose(self._files[stream], exc or OSError("disk full"))
        loggers.append(self)

    monkeypatch.setattr(RunLogger, "__init__", init)


def _all_closed(loggers):
    return all(lg.closed and all(f.closed for f in lg._files.values()) for lg in loggers)


@pytest.mark.parametrize("stream", ["measures", "events"])
@pytest.mark.parametrize("exc", [KeyboardInterrupt, Terminated])
def test_a_close_error_while_an_interrupt_unwinds_does_not_replace_it(smoke_dict, tmp_path, monkeypatch, capsys,
                                                                    exc, stream):
    """Interrupted, the run still logs its interrupted run_end and raises the interrupt (naming the
    run); the close error goes with it as a note instead of taking its place."""
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    smoke_dict["seeds"] = [1, 2]
    _failing_clients(monkeypatch, fail_seeds={1}, n=20, exc=exc)
    loggers = []
    _stream_fails_to_close(monkeypatch, stream, loggers)
    with pytest.raises(exc) as info:
        run_experiment(cfg_of(smoke_dict), tmp_path)
    run_dir = tmp_path / "smoke" / "default" / "seed_1"
    assert type(info.value) is exc and info.value.run_dir == run_dir and info.value.run_started is True
    assert info.value.__notes__ == ["closing the run's logs also failed: OSError: disk full"]
    end = events_of(run_dir)[-1]
    assert end["reason"] == "interrupted" and end["error"] == interrupt_error(info.value)
    assert len(loggers) == 1 and _all_closed(loggers)
    assert not (tmp_path / "smoke" / "default" / "seed_2").exists()


def test_a_close_error_while_writing_run_end_fails_does_not_replace_that_error(smoke_dict, tmp_path, monkeypatch):
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    real_event = RunLogger.event

    def event(self, record):
        if record["type"] == "run_end":
            raise OSError("no space left for run_end")
        return real_event(self, record)

    monkeypatch.setattr(RunLogger, "event", event)
    loggers = []
    _stream_fails_to_close(monkeypatch, "events", loggers)
    with pytest.raises(OSError, match="no space left for run_end") as info:
        run_experiment(cfg_of(smoke_dict), tmp_path)
    assert info.value.__notes__ == ["closing the run's logs also failed: OSError: disk full"]
    assert len(loggers) == 1 and _all_closed(loggers)


def test_an_interrupt_while_the_data_logs_close_is_logged_as_the_runs_interrupt(smoke_dict, tmp_path, monkeypatch):
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    smoke_dict["seeds"] = [1, 2]
    loggers = []
    _stream_fails_to_close(monkeypatch, "tone", loggers, exc=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt) as info:
        run_experiment(cfg_of(smoke_dict), tmp_path)
    run_dir = tmp_path / "smoke" / "default" / "seed_1"
    assert info.value.run_dir == run_dir and info.value.run_started is True
    assert events_of(run_dir)[-1] == {"type": "run_end", "reason": "interrupted", "ticks_completed": 8,
                                      "error": "interrupted (SIGINT)"}
    assert len(loggers) == 1 and _all_closed(loggers)
    assert not (tmp_path / "smoke" / "default" / "seed_2").exists()


def test_an_interrupt_while_the_data_logs_close_keeps_the_runs_earlier_error_as_a_note(smoke_dict, tmp_path,
                                                                                      monkeypatch):
    """run_end's error stays the exact interrupt text (the chaos outcome invariant reads it); the
    error the run had already failed with goes with the interrupt as a note."""
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    _failing_clients(monkeypatch, fail_seeds={1})
    loggers = []
    _stream_fails_to_close(monkeypatch, "tone", loggers, exc=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt) as info:
        run_experiment(cfg_of(smoke_dict), tmp_path)
    run_dir = tmp_path / "smoke" / "default" / "seed_1"
    assert info.value.run_dir == run_dir
    assert info.value.__notes__ == ["the run had already failed: RuntimeError: provider exploded"]
    end = events_of(run_dir)[-1]
    assert end["reason"] == "interrupted" and end["error"] == "interrupted (SIGINT)"
    assert len(loggers) == 1 and _all_closed(loggers)


def test_another_base_exception_while_the_data_logs_close_still_logs_run_end_then_is_raised(smoke_dict, tmp_path,
                                                                                          monkeypatch):
    """A SystemExit while the logs close ends the run as one in the run's body does (reason error,
    the error unknown to the run: none logged), run_end is written and every log closed, then the
    SystemExit goes on and no further run starts."""
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    smoke_dict["seeds"] = [1, 2]
    loggers = []
    _stream_fails_to_close(monkeypatch, "tone", loggers, exc=SystemExit(3))
    with pytest.raises(SystemExit) as info:
        run_experiment(cfg_of(smoke_dict), tmp_path)
    assert info.value.code == 3
    run_dir = tmp_path / "smoke" / "default" / "seed_1"
    assert events_of(run_dir)[-1] == {"type": "run_end", "reason": "error", "ticks_completed": 8}
    assert run_end(run_dir) == events_of(run_dir)[-1]
    assert len(loggers) == 1 and _all_closed(loggers)
    assert not (tmp_path / "smoke" / "default" / "seed_2").exists()


def test_an_error_writing_run_end_while_an_interrupt_unwinds_does_not_replace_it(smoke_dict, tmp_path, monkeypatch):
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    _failing_clients(monkeypatch, fail_seeds={1}, n=20, exc=KeyboardInterrupt)
    real_event = RunLogger.event

    def event(self, record):
        if record["type"] == "run_end":
            raise OSError("no space left for run_end")
        return real_event(self, record)

    monkeypatch.setattr(RunLogger, "event", event)
    loggers = []
    _stream_fails_to_close(monkeypatch, "events", loggers)
    with pytest.raises(KeyboardInterrupt) as info:
        run_experiment(cfg_of(smoke_dict), tmp_path)
    assert info.value.run_dir == tmp_path / "smoke" / "default" / "seed_1"
    assert info.value.__notes__ == ["writing the run's run_end failed: OSError: no space left for run_end",
                                    "closing the run's logs also failed: OSError: disk full"]
    assert len(loggers) == 1 and _all_closed(loggers)


@pytest.mark.parametrize("stream", ["measures", "tone", "resources"])
@pytest.mark.parametrize("fails", [False, True], ids=["completed", "failed"])
def test_a_data_log_that_fails_to_close_ends_the_run_in_error_as_its_run_end_says(smoke_dict, tmp_path, monkeypatch,
                                                                                fails, stream):
    """measures, tone and resources are closed before run_end is written: a failure there is the
    run's error (after its own, if it had one) in its run_end and in what the runner returns,
    which agree; the next run still starts."""
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    smoke_dict["seeds"] = [1, 2]
    if fails:
        _failing_clients(monkeypatch, fail_seeds={1, 2})
    loggers = []
    _stream_fails_to_close(monkeypatch, stream, loggers)
    runs = run_experiment(cfg_of(smoke_dict), tmp_path)
    assert len(runs) == 2 and len(loggers) == 2 and _all_closed(loggers)
    own = "RuntimeError: provider exploded; " if fails else ""
    error = f"{own}closing the run's logs failed: OSError: disk full"
    assert runs.failed == [(run_dir, error) for run_dir in runs]
    for run_dir in runs:
        end = events_of(run_dir)[-1]
        assert end["type"] == "run_end" and end["reason"] == "error" and end["error"] == error
        assert run_end(run_dir) == end


@pytest.mark.parametrize("fails", [False, True], ids=["completed", "failed"])
def test_events_failing_to_close_after_run_end_warns_and_leaves_the_result(smoke_dict, tmp_path, monkeypatch, capsys,
                                                                         fails):
    """events.jsonl is closed last, after run_end is written and flushed: a failure there only
    warns on stderr, naming the run; the run's result and its run_end stand."""
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    smoke_dict["seeds"] = [1, 2]
    if fails:
        _failing_clients(monkeypatch, fail_seeds={1, 2})
    loggers = []
    _stream_fails_to_close(monkeypatch, "events", loggers)
    runs = run_experiment(cfg_of(smoke_dict), tmp_path)
    assert len(runs) == 2 and _all_closed(loggers)
    error = "RuntimeError: provider exploded" if fails else None
    assert runs.failed == ([(run_dir, error) for run_dir in runs] if fails else [])
    warnings = [line for line in capsys.readouterr().err.splitlines() if line.startswith("warning:")]
    assert warnings == [f"warning: run {run_dir}: closing events.jsonl after its run_end failed: OSError: disk full"
                        for run_dir in runs]
    for run_dir in runs:
        assert events_of(run_dir)[-1].get("error") == error
        assert events_of(run_dir)[-1]["reason"] == ("error" if fails else "completed")


def test_cli_run_exits_nonzero_when_a_run_fails(tmp_path, monkeypatch):
    _failing_clients(monkeypatch, fail_seeds={1})
    config = tmp_path / "c.yaml"
    raw = yaml.safe_load((Path(__file__).parent / "fixtures" / "smoke.yaml").read_text())
    raw["days"], raw["shocks"] = 1, []
    config.write_text(yaml.safe_dump(raw))
    r = CliRunner().invoke(main, ["run", str(config), "--out", str(tmp_path / "out")])
    assert r.exit_code == 1
    assert "1 run(s) failed" in r.output and "RuntimeError: provider exploded" in r.output


def test_run_experiment_preflight_raises_before_any_run_directory(smoke_dict, tmp_path, monkeypatch):
    """A client that cannot be built fails the whole experiment up front: no run directory is
    made, instead of every run failing in turn (and wiping its directory) with the same error."""
    import sys

    monkeypatch.setitem(sys.modules, "anthropic", None)
    smoke_dict["models"]["late"] = {"backend": "anthropic", "model": "m"}
    smoke_dict["population"]["mix"][1]["model"] = "late"  # used, so built by every run
    smoke_dict["seeds"] = [1, 2]
    with pytest.raises(ImportError, match="anthropic SDK"):
        run_experiment(cfg_of(smoke_dict), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_preflight_wraps_any_constructor_error_naming_the_profile(smoke_dict, monkeypatch):
    from llm_island.llm import registry
    from llm_island.llm.registry import CLIENT_SETUP_ERRORS, ClientSetupError
    from llm_island.sim import runner

    def bad(cfg, name, seed, log):
        raise ValueError("bad proxy config")

    monkeypatch.setattr(registry, "build_client", bad)
    with pytest.raises(ClientSetupError, match=r"model profile 'mock'.*ValueError: bad proxy config") as e:
        runner.preflight_clients([cfg_of(smoke_dict)])
    assert isinstance(e.value, CLIENT_SETUP_ERRORS) and isinstance(e.value.__cause__, ValueError)


def test_preflight_builds_each_distinct_profile_once(smoke_dict, monkeypatch):
    from llm_island.config import expand_conditions
    from llm_island.llm import registry
    from llm_island.sim import runner

    built = []
    real = registry.build_client
    monkeypatch.setattr(registry, "build_client",
                        lambda cfg, name, seed, log: built.append(name) or real(cfg, name, seed, log))
    smoke_dict["factors"] = {"days": [2, 3], "models.mock.temperature": [0.1, 0.2]}
    conds = expand_conditions(cfg_of(smoke_dict))
    runner.preflight_clients([c.config for c in conds])
    assert sorted(built) == ["mock", "mock"]  # two distinct mock profiles, not four


def test_rerun_clears_stale_metrics_and_audit(smoke_dict, tmp_path):
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    summarize_run(run_dir)
    (run_dir / "audit").mkdir()
    (run_dir / "audit" / "report.json").write_text("{}")
    run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    assert not (run_dir / "metrics").exists() and not (run_dir / "audit").exists()

    first = summarize_experiment(tmp_path / "smoke")
    sj = run_dir / "metrics" / "summary.json"
    stale = json.loads(sj.read_text())
    stale["headline"]["blame_gini"] = 123.0
    sj.write_text(json.dumps(stale))
    assert summarize_experiment(tmp_path / "smoke")["blame_gini"].tolist() == [123.0]  # fresh
    assert summarize_experiment(tmp_path / "smoke", force=True)["blame_gini"].tolist() == \
        first["blame_gini"].tolist()
    sj.write_text(json.dumps(stale))
    ev = run_dir / "events.jsonl"
    os.utime(sj, (ev.stat().st_mtime - 100, ev.stat().st_mtime - 100))
    assert summarize_experiment(tmp_path / "smoke")["blame_gini"].tolist() == [123.0]  # its own mtime does not count
    os.utime(ev, (ev.stat().st_mtime - 1, ev.stat().st_mtime - 1))
    assert summarize_experiment(tmp_path / "smoke")["blame_gini"].tolist() == \
        first["blame_gini"].tolist()  # events.jsonl changed since (its mtime): recomputed


def _fail_at_startup(monkeypatch, where):
    """Make the next run die before its first tick: building clients, or building the world."""
    from llm_island.sim import runner

    def boom(*a, **k):
        raise ImportError("startup failed")

    monkeypatch.setattr(runner, where, boom)


def test_an_os_error_setting_up_a_run_directory_fails_only_that_run(smoke_dict, tmp_path):
    """A directory where config.resolved.yaml should go (or a locked file, a full disk) is that
    run's recorded error; the experiment goes on and `run` lists it and exits 1."""
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    smoke_dict["seeds"] = [1, 2]
    (tmp_path / "smoke" / "default" / "seed_1" / "config.resolved.yaml").mkdir(parents=True)
    runs = run_experiment(cfg_of(smoke_dict), tmp_path)
    bad, good = runs
    assert [d for d, _ in runs.failed] == [bad]
    assert runs.failed[0][1].startswith("IsADirectoryError")
    assert [e["type"] for e in events_of(bad)] == ["run_start", "run_end"]
    assert events_of(bad)[-1]["reason"] == "error"
    assert events_of(good)[-1]["reason"] == "completed"
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(smoke_dict))
    r = CliRunner().invoke(main, ["run", str(config), "--out", str(tmp_path)])
    assert r.exit_code == 1 and "1 run(s) failed" in r.output and "IsADirectoryError" in r.output


def test_clearing_that_fails_partway_leaves_no_completed_run_end(smoke_dict, tmp_path, monkeypatch):
    """The RunLogger starts before the old artifacts are cleared: if clearing then fails (a locked
    personas.json), the old logs and derived outputs are already gone and the run ends with
    reason error, so the earlier run's `completed` can no longer be summarised as this one."""
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    summarize_run(run_dir)
    assert (run_dir / "metrics").is_dir() and events_of(run_dir)[-1]["reason"] == "completed"
    real = Path.unlink

    def locked(self, *a, **k):
        if self.name == "personas.json" and self.parent == run_dir:
            raise PermissionError(f"{self.name} is locked")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", locked)
    _, error = run_single_checked(cfg_of(smoke_dict), "default", 1, tmp_path)
    assert error == "PermissionError: personas.json is locked"
    events = events_of(run_dir)
    assert [e["type"] for e in events] == ["run_start", "run_end"]
    assert events[-1]["reason"] == "error" and events[-1]["error"] == error
    assert not any(e.get("reason") == "completed" for e in events)
    assert not (run_dir / "metrics").exists()


def test_a_logger_that_fails_while_clearing_leaves_no_completed_run_end(smoke_dict, tmp_path, monkeypatch):
    """The RunLogger truncates events.jsonl before it deletes anything else: if its own clean-up
    then fails (a locked viz.html), the earlier run's `completed` run_end is already gone, and
    the run is listed as failed (exit 1)."""
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path / "out")
    (run_dir / "viz.html").write_text("<html></html>")
    assert events_of(run_dir)[-1]["reason"] == "completed"
    real = Path.unlink

    def locked(self, *a, **k):
        if self.name == "viz.html" and self.parent == run_dir:
            raise PermissionError("viz.html is locked")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", locked)
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(smoke_dict))
    r = CliRunner().invoke(main, ["run", str(config), "--out", str(tmp_path / "out")])
    assert r.exit_code == 1, r.output
    assert "1 run(s) failed" in r.output and "PermissionError: viz.html is locked" in r.output
    assert "completed" not in (run_dir / "events.jsonl").read_text()


def test_a_logger_that_fails_to_open_a_log_closes_the_ones_it_opened(tmp_path, monkeypatch):
    opened = []
    real = Path.open

    def flaky(self, *a, **k):
        if self.name == "tone.jsonl":
            raise OSError("disk full")
        f = real(self, *a, **k)
        opened.append(f)
        return f

    monkeypatch.setattr(Path, "open", flaky)
    with pytest.raises(OSError, match="disk full"):
        RunLogger(tmp_path / "run")
    assert [Path(f.name).name for f in opened] == ["events.jsonl", "measures.jsonl"]
    assert all(f.closed for f in opened)


def test_an_error_clearing_old_artifacts_is_the_runs_recorded_error(smoke_dict, tmp_path, monkeypatch):
    from llm_island.sim import runner

    def locked(run_dir, cache):
        raise PermissionError("personas.json is locked")

    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    monkeypatch.setattr(runner, "_clear_run_artifacts", locked)
    _, error = run_single_checked(cfg_of(smoke_dict), "default", 1, tmp_path)
    assert error == "PermissionError: personas.json is locked"


@pytest.mark.parametrize("where", ["build_clients", "build_world"])
def test_run_dying_at_startup_leaves_no_file_of_an_earlier_run(smoke_dict, tmp_path, monkeypatch, where):
    """Every per-run artifact of an earlier run is removed or replaced before the new run writes
    anything, so a run that dies early never leaves old files next to new ones."""
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    summarize_run(run_dir)
    (run_dir / "audit").mkdir()
    (run_dir / "audit" / "report.json").write_text("{}")
    (run_dir / "viz.html").write_text("<html></html>")
    (run_dir / "notes.txt").write_text("mine")  # not a run artifact: left alone
    sibling = run_single(cfg_of(smoke_dict), "default", 2, tmp_path)
    sibling_files = {p: p.read_bytes() for p in sibling.rglob("*") if p.is_file()}
    cache = tmp_path / "smoke" / "personas.json"  # the experiment's shared persona cache
    cached = cache.read_bytes()

    _fail_at_startup(monkeypatch, where)
    smoke_dict["population"]["persona_seed"] = 7  # a different config, so stale files would show
    smoke_dict["days"] = 2
    new_cfg = cfg_of(smoke_dict)
    _, error = run_single_checked(new_cfg, "default", 1, tmp_path)
    assert error == "ImportError: startup failed"

    left = sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*"))
    assert left == ["config.resolved.yaml", "events.jsonl", "graph", "llm_calls_personas.jsonl",
                    "measures.jsonl", "notes.txt", "resources.jsonl", "tone.jsonl"]
    assert yaml.safe_load((run_dir / "config.resolved.yaml").read_text()) == new_cfg.model_dump(mode="json")
    assert [e["type"] for e in events_of(run_dir)] == ["run_start", "run_end"]
    for name in ("measures.jsonl", "tone.jsonl", "resources.jsonl", "llm_calls_personas.jsonl"):
        assert (run_dir / name).read_text() == ""
    assert (run_dir / "notes.txt").read_text() == "mine"
    assert cache.read_bytes() == cached
    assert {p: p.read_bytes() for p in sibling.rglob("*") if p.is_file()} == sibling_files


def test_run_start_keeps_a_persona_cache_configured_inside_the_run_directory(smoke_dict, tmp_path,
                                                                               monkeypatch):  # fmt: skip
    """Clearing old artifacts never deletes the shared persona cache, even when
    `population.persona_cache` points at the run directory's own personas.json."""
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    run_dir = tmp_path / "smoke" / "default" / "seed_1"
    smoke_dict["population"]["persona_cache"] = str(run_dir / "personas.json")
    run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    cache = run_dir / "personas.json"
    cached = cache.read_bytes()
    _fail_at_startup(monkeypatch, "build_clients")
    run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    assert cache.read_bytes() == cached


def test_run_start_removes_a_symlinked_artifact_but_never_its_target(smoke_dict, tmp_path, monkeypatch):
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path / "out")
    outside = tmp_path / "elsewhere.json"
    outside.write_text("[]")
    (run_dir / "structure.json").unlink()
    (run_dir / "structure.json").symlink_to(outside)
    _fail_at_startup(monkeypatch, "build_clients")
    run_single(cfg_of(smoke_dict), "default", 1, tmp_path / "out")
    assert not (run_dir / "structure.json").is_symlink() and outside.read_text() == "[]"


def test_run_start_keeps_a_run_file_that_is_the_persona_cache_under_another_name(smoke_dict, tmp_path,
                                                                                monkeypatch):  # fmt: skip
    """The same file as the persona cache under another name is kept. On a case-insensitive
    filesystem `Personas.json` can be the run's personas.json; a hard link tests that branch."""
    import os

    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    cache = tmp_path / "cache" / "pop.json"
    smoke_dict["population"]["persona_cache"] = str(cache)
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path / "out")
    (run_dir / "personas.json").unlink()
    os.link(cache, run_dir / "personas.json")
    _fail_at_startup(monkeypatch, "build_clients")
    run_single(cfg_of(smoke_dict), "default", 1, tmp_path / "out")
    assert (run_dir / "personas.json").exists() and (run_dir / "personas.json").samefile(cache)
    assert not (run_dir / "structure.json").exists()  # the other artifacts are still cleared


def test_run_start_unlinks_a_symlink_to_a_directory_and_leaves_the_directory(smoke_dict, tmp_path,
                                                                             monkeypatch):  # fmt: skip
    smoke_dict["days"] = 1
    smoke_dict["shocks"] = []
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path / "out")
    target = tmp_path / "keep"
    target.mkdir()
    (target / "inside.txt").write_text("kept")
    (run_dir / "assignment.json").unlink()
    (run_dir / "assignment.json").symlink_to(target, target_is_directory=True)
    _fail_at_startup(monkeypatch, "build_clients")
    run_single(cfg_of(smoke_dict), "default", 1, tmp_path / "out")
    assert not (run_dir / "assignment.json").is_symlink() and not (run_dir / "assignment.json").exists()
    assert [p.name for p in target.iterdir()] == ["inside.txt"] and (target / "inside.txt").read_text() == "kept"


# --- review fixes: job loss, estimates, structured tokens, budget --------------------------


def test_laid_off_worker_at_workplace_is_sent_home(smoke_dict, tmp_path):
    smoke_dict["shocks"] = [{"type": "job_loss", "day": 1, "tick": 2, "targets": {"fraction": 1.0}}]
    gm, logger = make_gm(cfg_of(smoke_dict), tmp_path)
    wp = gm.world.structure.workplaces[0]
    workers = list(wp.member_ids)
    for a in gm.world.agents.values():
        a.logic = Recording()
    for tick in range(3):
        gm.step(tick)
    logger.close()
    ticks = {e["tick"]: e["locations"] for e in events_of(tmp_path / "run", "tick")}
    assert all(ticks[1][a] == wp.location_id for a in workers)  # at work when the notice comes
    assert all(ticks[2][a] == gm.homes[a] for a in workers)  # sent home at the shock's tick
    assert not any(a in wp.member_ids for a in workers)


def test_estimate_counts_personas_per_distinct_population(smoke_dict):
    smoke_dict["factors"] = {"population.size": [4, 8]}
    assert estimate_calls(cfg_of(smoke_dict))["personas"] == 2 * (4 + 8)
    smoke_dict["factors"] = {"logic": ["minimal", "esa"]}  # same population in both conditions
    assert estimate_calls(cfg_of(smoke_dict))["personas"] == 2 * 6


def test_estimate_counts_personas_once_per_cache_file_and_population(smoke_dict):
    smoke_dict["seeds"] = [1, 2, 3]
    smoke_dict["factors"] = {"logic": ["minimal", "esa"]}  # one population, one file, 6 runs
    assert estimate_calls(cfg_of(smoke_dict))["personas"] == 2 * 6
    smoke_dict["factors"] = {"population.persona_cache": ["p.json", "./p.json"]}  # the same file
    assert estimate_calls(cfg_of(smoke_dict))["personas"] == 2 * 6


def test_estimate_counts_personas_per_cache_file(smoke_dict, tmp_path):
    # Same population, different cache files: each file is filled by its own generation.
    smoke_dict["seeds"] = [1, 2, 3]
    smoke_dict["factors"] = {"population.persona_cache": [str(tmp_path / "a.json"),
                                                          str(tmp_path / "b.json")]}
    assert estimate_calls(cfg_of(smoke_dict))["personas"] == 2 * (2 * 6)


def test_estimate_sees_an_explicit_path_to_the_default_cache_file(smoke_dict, tmp_path, monkeypatch):
    # One condition names the default file (<out>/<name>/personas.json) explicitly, the other
    # uses it by default: the same file and population, so one generation in all.
    monkeypatch.chdir(tmp_path)
    smoke_dict["seeds"] = [1, 2, 3]
    smoke_dict["factors"] = {"population.persona_cache": ["out/./smoke/personas.json", None]}
    assert estimate_calls(cfg_of(smoke_dict), out_dir="out")["personas"] == 2 * 6
    assert estimate_calls(cfg_of(smoke_dict), out_dir=tmp_path / "out")["personas"] == 2 * 6
    assert estimate_calls(cfg_of(smoke_dict), out_dir="elsewhere")["personas"] == 2 * (2 * 6)


def test_estimate_selects_conditions_and_replaces_seeds_like_run_experiment(smoke_dict):
    smoke_dict["factors"] = {"population.size": [4, 8]}
    cfg = cfg_of(smoke_dict)
    one = estimate_calls(cfg, conditions=["size=4"], seeds=[1, 2])
    assert one["runs"] == 2 and one["personas"] == 2 * 4  # one population in the file: once
    assert estimate_calls(cfg, seeds=[1, 2])["personas"] == 2 * 2 * (4 + 8)
    with pytest.raises(ConfigError, match="conditions"):
        estimate_calls(cfg, conditions=["size=5"])


@pytest.mark.parametrize("cache", [None, "shared.json"])
def test_estimate_counts_personas_per_run_when_populations_share_a_cache_file(smoke_dict, cache):
    # Two populations take turns overwriting one file (the default exp_dir/personas.json, or an
    # explicit one), so any run can regenerate: the upper bound counts every run.
    smoke_dict["seeds"] = [1, 2, 3]
    if cache:
        smoke_dict["population"]["persona_cache"] = cache
    smoke_dict["factors"] = {"population.size": [4, 8]}
    assert estimate_calls(cfg_of(smoke_dict))["personas"] == 3 * 2 * (4 + 8)


def test_estimate_skips_persona_calls_planted_personas_do_not_need(smoke_dict):
    smoke_dict["population"]["personas"] = [
        {"worldview": "w", "formative_memories": ["m"]},  # no calls
        {"worldview": "w"},                                # memories only
    ]
    assert estimate_calls(cfg_of(smoke_dict))["personas"] == 0 + 1 + 2 * 4


class TokenRecorder:
    """Mock-backed client that records max_tokens per purpose."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.max_tokens: dict[str, set] = {}

    def complete(self, prompt, *, system=None, purpose, agent_id=None, max_tokens=None):
        self.max_tokens.setdefault(purpose, set()).add(max_tokens)
        return self.inner.complete(prompt, system=system, purpose=purpose, agent_id=agent_id)


@pytest.mark.parametrize("profile, expected", [
    ({"backend": "mock", "structured_max_tokens": 512}, 512),
    ({"backend": "mock", "max_tokens": 300}, 1500),
    ({"backend": "mock", "max_tokens": 2000}, 2000),
])
def test_structured_max_tokens_used_for_tone_and_questionnaires(smoke_dict, tmp_path, profile, expected):
    smoke_dict["models"]["mock"] = profile
    smoke_dict["structure"]["households"] = {"size_range": [6, 6]}  # conversations at tick 0
    gm, logger = make_gm(cfg_of(smoke_dict), tmp_path)
    gm.instrument_client = rec = TokenRecorder(gm.instrument_client)
    for a in gm.world.agents.values():
        a.client = TokenRecorder(a.client)
    for tick in range(8):
        gm.step(tick)
    logger.close()
    assert rec.max_tokens["tone"] == {expected}
    questionnaire = set().union(*(a.client.max_tokens.get("questionnaire", set())
                                  for a in gm.world.agents.values()))  # fmt: skip
    assert questionnaire == {expected}


def test_structured_max_tokens_must_be_positive(smoke_dict):
    smoke_dict["models"]["mock"]["structured_max_tokens"] = 1
    assert cfg_of(smoke_dict).models["mock"].structured_max_tokens == 1  # a known field
    for bad in (0, -5):
        smoke_dict["models"]["mock"]["structured_max_tokens"] = bad
        with pytest.raises(ConfigError, match=rf"structured_max_tokens: .*must be >= 1, got {bad}"):
            cfg_of(smoke_dict)


def test_finite_budget_runs_sequentially(smoke_dict, tmp_path, caplog):
    smoke_dict["population"]["mix"] = [
        {"fraction": 0.5, "model": "mock", "logic": "rational"},
        {"fraction": 0.5, "model": "mock", "logic": "esa"},
    ]
    smoke_dict["budget"] = {"max_llm_calls": 150}
    a = run_single(cfg_of(smoke_dict), "default", 1, tmp_path / "seq")
    assert events_of(a)[-1]["reason"] == "budget_exhausted"
    smoke_dict["runtime"] = {"concurrency": 3}
    with caplog.at_level("WARNING"):
        b = run_single(cfg_of(smoke_dict), "default", 1, tmp_path / "par")
    # A config warning says so once (`config._budget_warnings`), not a log line per run.
    assert not [r for r in caplog.records if "concurrency" in r.getMessage()]
    for f in ("events.jsonl", "measures.jsonl"):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f

    def calls(run_dir):  # latencies differ; compare the calls, in order, without them
        return [{k: v for k, v in json.loads(x).items() if k != "latency_s"}
                for x in (run_dir / "llm_calls.jsonl").read_text().splitlines()]

    assert calls(a) == calls(b)


def test_budgeted_game_master_has_no_pool(smoke_dict, tmp_path, caplog):
    smoke_dict["budget"] = {"max_llm_calls": 1000}
    smoke_dict["runtime"] = {"concurrency": 4}
    with caplog.at_level("DEBUG", logger="llm_island"):
        gm, logger = make_gm(cfg_of(smoke_dict), tmp_path)
    assert gm._pool is None
    logger.close()
    # Only at debug level: logging's last-resort handler would print a warning on stderr for every run.
    said = [r for r in caplog.records if "concurrency" in r.getMessage()]
    assert said and all(r.levelname == "DEBUG" for r in said)


def _job_loss_then_workplace_leader(smoke_dict, leader, job_loss_targets):
    smoke_dict["population"]["size"] = 10
    smoke_dict["days"] = 1
    smoke_dict["measurement"] = {}
    smoke_dict["structure"]["workplaces"] = [{"name": "A", "size": 3}, {"name": "B", "size": 3}]
    smoke_dict["shocks"] = [
        {"type": "job_loss", "day": 1, "tick": 0, "targets": job_loss_targets},
        {"type": "leader_change", "day": 1, "tick": 1,
         "params": {"agent": leader, "scope": {"kind": "workplace", "id": "w00"}}}]
    return cfg_of(smoke_dict)


def test_laid_off_agent_made_workplace_leader_works_there_again(smoke_dict, tmp_path):
    cfg = _job_loss_then_workplace_leader(smoke_dict, "a09", {"agents": ["a09"]})
    gm, logger = make_gm(cfg, tmp_path)
    assert [w.id for w in gm.world.structure.workplaces if "a09" in w.member_ids] == ["w01"]
    for tick in range(3):
        gm.step(tick)
    logger.close()
    assert gm.world.agents["a09"].employed
    assert gm._workplace("a09").id == "w00" and gm.world.structure.workplaces[0].leader_id == "a09"
    assert [w.id for w in gm.world.structure.workplaces if "a09" in w.member_ids] == ["w00"]


def test_leader_moved_from_a_workplace_it_led_is_logged_and_schema_valid(smoke_dict, tmp_path):
    from llm_island.chaos.invariants import RunContext, check_log_schema

    cfg = _job_loss_then_workplace_leader(smoke_dict, "a00", {"agents": ["a05"]})  # a00 leads w01
    run_dir = run_single(cfg, "default", 1, tmp_path)
    ev = next(e for e in events_of(run_dir, "shock") if e["shock_type"] == "leader_change")
    assert ev["details"]["left"] == [{"id": "w01", "leader": "a08"}]
    assert check_log_schema(RunContext(scenario=None, run_dir=run_dir)) == []


def test_run_logs_refuse_non_finite_numbers(tmp_path):
    # Every value reaching the run logs is sanitised (configs, model replies, stocks), so they are
    # written as strict JSON: a NaN that slipped through fails the write instead of the file.
    from llm_island.sim.logging import RunLogger, dumps

    with pytest.raises(ValueError, match="JSON compliant"):
        dumps({"x": float("nan")})
    logger = RunLogger(tmp_path / "run")
    with pytest.raises(ValueError, match="JSON compliant"):
        logger.event({"type": "x", "v": float("inf")})
    logger.close()


def test_run_end_reads_only_a_complete_last_record(tmp_path):

    events = tmp_path / "events.jsonl"
    assert run_end(tmp_path) is None  # no file
    big = json.dumps({"type": "tick", "pad": "x" * 200_000})  # longer than one read chunk
    end = {"type": "run_end", "reason": "completed", "ticks_completed": 2, "pad": "y" * 100_000}
    events.write_text(big + "\n" + json.dumps(end) + "\n\n")
    assert run_end(tmp_path) == end
    events.write_text(json.dumps(end) + "\n")  # a single line
    assert run_end(tmp_path) == end
    events.write_text(big + "\n" + json.dumps(end))  # no final newline, but whole
    assert run_end(tmp_path) == end
    events.write_text(big + "\n" + json.dumps(end)[:-20])  # cut short mid-write
    assert run_end(tmp_path) is None
    events.write_text(json.dumps(end) + "\n" + big + "\n")  # run_end not last
    assert run_end(tmp_path) is None
    events.write_text("")
    assert run_end(tmp_path) is None


@pytest.mark.parametrize("trail", ["\r\n\r\n", "\n \n", "\n\t \r\n"])
def test_run_end_ignores_trailing_whitespace(tmp_path, trail):
    end = {"type": "run_end", "reason": "completed", "ticks_completed": 2}
    tick = json.dumps({"type": "tick"})
    (tmp_path / "events.jsonl").write_text(tick + "\n" + json.dumps(end) + trail, newline="")
    assert run_end(tmp_path) == end
    (tmp_path / "events.jsonl").write_text(json.dumps(end) + trail, newline="")  # one line only
    assert run_end(tmp_path) == end


@pytest.mark.parametrize("call", ["run_experiment", "estimate_calls"])
@pytest.mark.parametrize("seeds, why", [([1, 1], r"seed\(s\) \[1\] given more than once"),
                                        ([-1], r"seed -1 is outside 0\.\.")])
def test_api_seeds_are_checked_like_the_configs(tmp_path, smoke_dict, call, seeds, why):
    # `seeds=` replaces the config's seeds without validating them: a repeat ran (and counted) twice.
    cfg = ExperimentConfig.model_validate(smoke_dict)
    with pytest.raises(ConfigError, match=rf"^seeds: {why}"):
        if call == "run_experiment":
            run_experiment(cfg, tmp_path / "runs", seeds=seeds)
        else:
            estimate_calls(cfg, out_dir=tmp_path / "runs", seeds=seeds)
    assert not (tmp_path / "runs").exists()


# --- an interrupted concurrent run does not wait out its retries ------------------------------


@pytest.mark.skipif(os.name != "posix", reason="SIGINT delivered with os.kill")
def test_ctrl_c_during_a_concurrent_runs_retry_waits_stops_promptly(smoke_dict, tmp_path, monkeypatch):
    """With runtime.concurrency > 1 the decisions' provider calls wait to retry on worker threads
    (here a 429 asking for 300 s). Ctrl-C reaches the main thread; GameMaster.close() makes those
    waits give up, so the run logs its interrupted run_end and returns at once instead of after
    the retries (up to (attempts-1) x retry_after_max_s)."""
    import signal
    import sys
    import time
    from types import SimpleNamespace

    from conftest import fake_anthropic

    from llm_island.sim.runner import run_single_checked

    class RateLimitError(Exception):
        def __init__(self):
            super().__init__("Error code: 429")
            self.status_code = 429
            self.response = SimpleNamespace(status_code=429, headers={"retry-after": "300"})

    waiting = threading.Event()
    calls = []

    def create(**kw):
        calls.append(1)
        if len(calls) >= 2:
            waiting.set()  # two decisions are under way on the pool
        raise RateLimitError()

    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic(create=create))
    smoke_dict["models"]["remote"] = {"backend": "anthropic", "model": "m"}
    for s in smoke_dict["population"]["mix"]:
        s["model"] = "remote"
    smoke_dict["runtime"] = {"concurrency": 2}
    cfg = cfg_of(smoke_dict)
    sent = {}

    def interrupt():
        if waiting.wait(30):
            time.sleep(0.2)  # the workers are in their 300 s waits
            sent["at"] = time.perf_counter()
            os.kill(os.getpid(), signal.SIGINT)

    timer = threading.Thread(target=interrupt, daemon=True)
    timer.start()
    with pytest.raises(KeyboardInterrupt):
        run_single_checked(cfg, "default", 1, tmp_path)
    elapsed = time.perf_counter() - sent["at"]
    timer.join(5)
    assert elapsed < 2, elapsed
    end = run_end(tmp_path / "smoke" / "default" / "seed_1")
    assert end["reason"] == "interrupted" and end["error"] == "interrupted (SIGINT)"
    assert [t for t in threading.enumerate() if t.name.startswith("llm")] == []  # the pool is gone


@pytest.mark.parametrize("explicit", [False, True])
def test_a_persona_cache_that_cannot_be_statted_is_not_refused(smoke_dict, tmp_path, monkeypatch, explicit):
    """A cache path whose directory cannot be searched (stat raises PermissionError; root cannot
    reproduce that, so os.stat is patched) is not a directory as far as the check knows: the
    check passes and the run reports whatever then happens, as before the check existed."""
    from llm_island.sim.runner import (
        check_persona_cache_path,
        persona_cache_path,
        plan_runs,
    )

    if explicit:
        smoke_dict["population"]["persona_cache"] = str(tmp_path / "locked" / "p.json")
    cfg = cfg_of(smoke_dict)
    cache = str(persona_cache_path(cfg, tmp_path))
    real = os.stat

    def stat(path, *args, **kwargs):
        if os.fspath(path) == cache:
            raise PermissionError(13, "Permission denied", cache)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)
    check_persona_cache_path(cfg, tmp_path)
    plan_runs(cfg, tmp_path)


# --- replies cut off at max_tokens or refused: counted in run_end ----------------------------------


def _stopping_mock(monkeypatch, reasons):
    """Mock replies keep their text but carry the stop reason `reasons(purpose, agent_id)`."""
    import dataclasses

    from llm_island.llm.mock import MockLLM

    real = MockLLM.complete

    def complete(self, prompt, *, purpose, agent_id=None, **kw):
        resp = real(self, prompt, purpose=purpose, agent_id=agent_id, **kw)
        return dataclasses.replace(resp, stop_reason=reasons(purpose, agent_id))

    monkeypatch.setattr(MockLLM, "complete", complete)


def test_run_end_counts_the_replies_cut_off_by_kind_purpose_and_profile(smoke_dict, tmp_path, monkeypatch):
    smoke_dict["days"], smoke_dict["shocks"] = 1, []
    reasons = {"narration": "max_tokens", "tone": "length", "utterance": "refusal", "intent": "end_turn"}
    _stopping_mock(monkeypatch, lambda purpose, agent_id: reasons.get(purpose))
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    calls = read_jsonl(run_dir / "llm_calls.jsonl")
    count = {p: sum(c["purpose"] == p for c in calls) for p in reasons}
    assert all(count.values())
    assert [c.get("stop_reason") for c in calls] == [reasons.get(c["purpose"]) for c in calls]
    profile = smoke_dict["instrument_model"]
    agents = {c["client"] for c in calls if c["purpose"] == "utterance"}
    assert len(agents) == 1
    end = run_end(run_dir)
    assert end["reason"] == "completed"
    assert end["cut_off"] == {
        "calls": len(calls),
        "max_tokens": {"narration": {profile: count["narration"]}, "tone": {profile: count["tone"]}},
        "refusal": {"utterance": {agents.pop(): count["utterance"]}}}
    assert valid_cut_off(end["cut_off"])  # as the chaos log_schema invariant checks it


def test_run_end_has_no_cut_off_when_no_reply_was_cut_off(smoke_dict, tmp_path, monkeypatch):
    smoke_dict["days"], smoke_dict["shocks"] = 1, []
    _stopping_mock(monkeypatch, lambda purpose, agent_id: "end_turn")
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    assert run_end(run_dir) == {"type": "run_end", "reason": "completed", "ticks_completed": 8}


def test_an_interrupted_run_end_still_counts_its_cut_off_calls(smoke_dict, tmp_path, monkeypatch):
    smoke_dict["days"], smoke_dict["shocks"] = 1, []
    _stopping_mock(monkeypatch, lambda purpose, agent_id: "max_tokens" if purpose == "intent" else None)

    def interrupted(self, tick, day):
        raise KeyboardInterrupt

    monkeypatch.setattr(GameMaster, "_end_of_day", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    run_dir = tmp_path / "smoke" / "default" / "seed_1"
    end = run_end(run_dir)
    calls = read_jsonl(run_dir / "llm_calls.jsonl")
    stopped = sum(c.get("stop_reason") == "max_tokens" for c in calls)
    assert end["reason"] == "interrupted" and stopped > 0
    assert end["cut_off"] == {"calls": len(calls), "max_tokens": {"intent": {smoke_dict["population"]["mix"][0]["model"]:
                                                                             stopped}}}


def test_a_budget_exhausted_run_end_counts_its_cut_off_calls(smoke_dict, tmp_path, monkeypatch):
    smoke_dict["days"], smoke_dict["shocks"] = 1, []
    smoke_dict["budget"] = {"max_llm_calls": 30}
    _stopping_mock(monkeypatch, lambda purpose, agent_id: "max_tokens" if purpose == "intent" else None)
    run_dir = run_single(cfg_of(smoke_dict), "default", 1, tmp_path)
    end = run_end(run_dir)
    calls = read_jsonl(run_dir / "llm_calls.jsonl")
    assert end["reason"] == "budget_exhausted" and len(calls) == 30
    profiles = {c["client"] for c in calls if c["purpose"] == "intent"}
    assert end["cut_off"] == {"calls": 30, "max_tokens": {"intent": {
        p: sum(c["client"] == p and c["purpose"] == "intent" for c in calls) for p in profiles}}}
