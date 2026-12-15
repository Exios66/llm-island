import copy
import dataclasses
import functools
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pytest

from llm_island.chaos import HARNESS_VERSION, MODES
from llm_island.chaos.scenario import (
    MUTATION_KINDS,
    MUTATION_REASONS,
    Scenario,
    ScenarioVersionError,
    _unique_rumour_ids,
    describe,
    generate,
    mutation_kind,
)
from llm_island.config import KNOWN_SHOCKS, ConfigError, ExperimentConfig
from llm_island.sim.runner import validate_run_config
from llm_island.sim.shocks import TEXT_PARAMS

TIERS = ("fast", "deep")


def _gate(sc):
    cfg = ExperimentConfig.model_validate(sc.config)
    validate_run_config(cfg)


@functools.cache
def _made(seed: int, tier: str) -> Scenario:
    """`generate(seed, tier)`, made once per process: the tests below scan overlapping seed
    ranges (seeds 0..399 of both tiers), and a scenario is the same however often it is made
    (`test_generate_is_deterministic` makes them afresh). Never handed to a test: see `_generated`."""
    return generate(seed, tier)


def _generated(seed: int, tier: str) -> Scenario:
    """`generate(seed, tier)`: a copy of the scenario made once, with a config of its own, so no
    test can change what another one sees (Scenario is frozen; its config dict is not)."""
    sc = _made(seed, tier)
    return dataclasses.replace(sc, config=copy.deepcopy(sc.config))


def test_generate_is_deterministic():
    for tier in TIERS:
        for s in range(50):
            assert generate(s, tier).to_json() == generate(s, tier).to_json()


def test_roundtrip_bytes():
    for tier in TIERS:
        for s in range(50):
            sc = _generated(s, tier)
            again = Scenario.from_json(sc.to_json())
            assert again == sc or _has_nan(sc.config)  # NaN != NaN, so compare the bytes
            assert again.to_json() == sc.to_json()
            assert again.id == sc.id and len(sc.id) == 8


def test_runs_scenarios_validate():
    seen = 0
    for tier in TIERS:
        for s in range(200):
            sc = _generated(s, tier)
            if sc.expect == "runs":
                _gate(sc)
                seen += 1
    assert seen > 200


def test_error_scenarios_rejected():
    seen = 0
    for tier in TIERS:
        for s in range(200):
            sc = _generated(s, tier)
            if sc.expect == "config_error":
                kind = mutation_kind(sc)
                with pytest.raises(ConfigError, match=MUTATION_REASONS[kind]):  # its own reason
                    _gate(sc)
                seen += 1
    assert seen > 40


def test_every_mutation_kind_has_its_reason():
    assert list(MUTATION_REASONS) == list(MUTATION_KINDS)
    assert mutation_kind(_generated(10, "fast")) == "non_finite_number"
    assert mutation_kind(_generated(0, "fast")) is None  # expect == "runs"
    sc = _generated(10, "fast")
    suffixed = Scenario.from_json(dataclasses.replace(sc, note=sc.note + "; shrunk from 0123abcd").to_json())
    assert mutation_kind(suffixed) == "non_finite_number"


def test_fast_tier_sizes():
    for s in range(200):
        sc = _generated(s, "fast")
        if sc.expect == "runs":  # mutations may remove or break these fields
            assert sc.config["population"]["size"] <= 6
            assert sc.config["days"] <= 2
        assert sc.check_determinism


def test_never_raises_concurrency_above_one():
    for tier in TIERS:
        for s in range(100):
            assert _generated(s, tier).config["runtime"]["concurrency"] == 1


def test_concurrency_flag_eligibility():
    for s in range(200):
        sc = _generated(s, "fast")
        budget = sc.config["budget"].get("max_llm_calls") is not None
        share = max((m.get("chaos", {}).get("permanent_error_share", 0.0)
                     for m in sc.config["models"].values()), default=0.0)
        assert sc.check_concurrency == (not budget and share == 0.0)
    deep = [_generated(s, "deep") for s in range(300)]
    flagged = [sc for sc in deep if sc.check_concurrency]
    assert flagged
    for sc in flagged:
        assert sc.config["budget"].get("max_llm_calls") is None


def test_fast_canary_coverage():
    for s in range(200):
        sc = _generated(s, "fast")
        if sc.expect != "runs":  # a mutation may plant NaN or infinity in a weight; nothing runs
            continue
        for m in sc.config["models"].values():
            if m["backend"] == "chaos":
                assert m["chaos"]["modes"].get("canary", 0) > 0
        m = sc.config["measurement"]
        assert m["individual"] or m["group"] or m["attitude_probes"]


def test_space_coverage():
    shocks, logics, modes, kinds = set(), set(), set(), set()
    budget = hostile = storm = False
    for s in range(300):
        sc = _generated(s, "deep")
        cfg = sc.config
        shocks |= {x["type"] for x in cfg["shocks"]}
        logics |= {x["logic"] for x in cfg["population"]["mix"]}
        for m in cfg["models"].values():
            if m["backend"] == "chaos":
                modes |= {k for k, w in m["chaos"]["modes"].items() if w > 0}
                storm |= len(m["chaos"]["modes"]) == 1 and m["chaos"]["rate"] >= 0.6
        budget |= cfg["budget"].get("max_llm_calls") is not None
        hostile |= bool(cfg["population"].get("personas"))
        for part in sc.note.split("; "):
            if part.startswith("mutation="):
                kinds.add(part.removeprefix("mutation="))
    assert shocks == set(KNOWN_SHOCKS)
    assert logics == {"minimal", "rational", "esa"}
    assert modes == set(MODES) - {"ok"}
    assert budget and hostile and storm
    assert kinds == set(MUTATION_KINDS)


def test_future_version_rejected():
    data = json.loads(_generated(1, "fast").to_json())
    data["harness_version"] = HARNESS_VERSION + 1
    with pytest.raises(ScenarioVersionError) as e:
        Scenario.from_json(json.dumps(data))
    assert str(HARNESS_VERSION + 1) in str(e.value) and str(HARNESS_VERSION) in str(e.value)


def test_generated_stock_changes_stay_within_capacity():
    checked = 0
    for tier in TIERS:
        for seed in range(400):
            sc = _generated(seed, tier)
            if sc.expect != "runs":
                continue
            caps = {r["name"]: r.get("capacity") for r in sc.config.get("resources", [])}
            for shock in sc.config.get("shocks", []):
                p = shock.get("params", {})
                asks = [(p.get("resource"), p.get("quantity"))] if shock["type"] == "resource_scarcity" else []
                asks += [(e["resource"], e["quantity"]) for e in p.get("effects", [])
                         if shock["type"] == "custom" and e.get("op") == "set_param" and "quantity" in e]
                for name, qty in asks:
                    if caps.get(name) is not None:
                        checked += 1
                        assert qty <= caps[name], (tier, seed, shock)
    assert checked > 20


@pytest.mark.parametrize("field, value", [
    ("check_determinism", "false"), ("check_concurrency", 1), ("seed", "3"), ("seed", True),
    ("harness_version", True), ("note", 5), ("config", []),
])
def test_from_json_rejects_wrong_field_types(field, value):
    data = json.loads(_generated(1, "fast").to_json())
    data[field] = value
    with pytest.raises(TypeError, match=field):
        Scenario.from_json(json.dumps(data))


def test_from_json_rejects_a_non_object():
    with pytest.raises(TypeError, match="JSON object"):
        Scenario.from_json("[1, 2]")


def test_job_loss_with_named_agents_is_generated():
    # Task 8 fixed the `_job_loss` KeyError for named agents without a job, so the generator no
    # longer avoids `targets.agents` on job losses, alone or shared from the shock before.
    named = shared = 0
    for tier in TIERS:
        for s in range(200):
            shocks = _generated(s, tier).config["shocks"]
            named += sum(x["type"] == "job_loss" and "agents" in x["targets"] for x in shocks)
            shared += (len(shocks) >= 2 and shocks[1]["type"] == "job_loss"
                       and "agents" in shocks[1]["targets"] and shocks[1]["targets"] == shocks[0]["targets"])
    assert named >= 5 and shared >= 1


def test_instrument_lists_come_from_the_instruments_module():
    # The generator draws the product's instruments, by measurement section, so they cannot drift.
    from llm_island.chaos import scenario
    from llm_island.measures import instruments

    assert scenario.INDIVIDUAL_INSTRUMENTS is instruments.INDIVIDUAL_INSTRUMENTS
    assert scenario.GROUP_INSTRUMENTS is instruments.GROUP_INSTRUMENTS
    # Every instrument the product ships (a data file each) is drawn by the generator, once.
    shipped = sorted(p.stem for p in Path(instruments.__file__).parent.joinpath("data").glob("*.yaml"))
    drawn = scenario.INDIVIDUAL_INSTRUMENTS + scenario.GROUP_INSTRUMENTS
    assert sorted(drawn) == shipped and len(set(drawn)) == len(drawn)
    assert {instruments.Instrument.load(n).level for n in scenario.INDIVIDUAL_INSTRUMENTS} == {"individual"}


def test_generated_note_describes_the_config():
    # The shrinker rewrites a note from the shrunk config with `describe`; the generator uses it
    # too, so the two cannot disagree.
    for tier in TIERS:
        for s in range(50):
            sc = _generated(s, tier)
            if sc.expect == "runs":
                assert sc.note == describe(sc.config)
            else:
                describe(sc.config)  # a mutated (invalid) config is still described, not an error


def _non_finite_leaves(node, path=""):
    """(path, value) of every NaN or infinite float in a config."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _non_finite_leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _non_finite_leaves(v, f"{path}[{i}]")
    elif isinstance(node, float) and not math.isfinite(node):
        yield path, node


def _has_nan(node) -> bool:
    if isinstance(node, dict):
        return any(_has_nan(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_nan(v) for v in node)
    return isinstance(node, float) and math.isnan(node)


def _mutated(kind: str) -> tuple:
    """The scenarios of seeds 0..399 of both tiers that carry mutation `kind` (fresh copies)."""
    return tuple(_generated(s, tier) for tier in TIERS for s in range(400)
                 if _made(s, tier).note.endswith(f"mutation={kind}"))  # fmt: skip


def test_non_finite_number_mutation_plants_nan_or_inf_in_varied_fields():
    found = _mutated("non_finite_number")
    assert len(found) >= 10
    paths, values = set(), set()
    for sc in found:
        [(path, bad)] = _non_finite_leaves(sc.config)
        paths.add(path)
        values.add(repr(bad))
        with pytest.raises(ConfigError, match="expected a finite number"):
            _gate(sc)
        assert Scenario.from_json(sc.to_json()).to_json() == sc.to_json()
    assert values == {"nan", "inf", "-inf"}
    assert len(paths) >= 8, paths


def test_non_text_param_mutation_plants_a_non_string_in_a_text_param():
    found = _mutated("non_text_param")
    assert len(found) >= 10
    planted_types, pairs = set(), set()
    for sc in found:
        planted = [(s["type"], k, type(s["params"][k]).__name__) for s in sc.config["shocks"]
                   for k in TEXT_PARAMS.get(s["type"], ())
                   if s["params"].get(k) is not None and not isinstance(s["params"][k], str)]  # fmt: skip
        assert len(planted) == 1, (sc.note, planted)
        pairs.add(planted[0][:2])
        planted_types.add(planted[0][2])
        with pytest.raises(ConfigError, match=rf"params\.{planted[0][1]}: expected text"):
            _gate(sc)
    assert planted_types >= {"int", "list", "dict", "bool"}, planted_types
    # Every (shock type, text param) the product checks is planted somewhere in seeds 0..399.
    assert pairs == {(t, k) for t, keys in TEXT_PARAMS.items() for k in keys}, pairs


# --- group meetings ------------------------------------------------------------------------

FROZEN = Path(__file__).parent / "fixtures" / "chaos_scenarios_pre_meetings.json"


def _tick_kind(spec: dict, tpd: int) -> str:
    """How a generated group's meeting_tick was drawn: left out, a tick in 1..tpd-2 (one at which
    the schedule can send members to the venue) or an edge tick, 0 or tpd-1 (home time)."""
    if "meeting_tick" not in spec:
        return "left_out"
    t = spec["meeting_tick"]
    assert t in (0, tpd - 1) or 1 <= t <= tpd - 2, (t, tpd)
    return "meets" if 1 <= t <= tpd - 2 else "edge"


def test_meeting_tick_mix():
    """Per group, about 25% leave meeting_tick out (the #63 default, tpd - 2), about 60% draw a
    tick in 1..tpd-2 and about 15% an edge tick (the warning path: members told, never met).
    With ticks_per_day <= 2 there is no tick in 1..tpd-2: only the other two are drawn."""
    kinds = {"short": Counter(), "long": Counter()}
    edges: dict[int, set] = {}  # ticks_per_day -> the edge ticks drawn with it
    for tier in TIERS:
        for s in range(400):
            cfg = _generated(s, tier).config
            if _made(s, tier).expect != "runs":  # a mutation may break ticks_per_day
                continue
            tpd = cfg["ticks_per_day"]
            for g in cfg["structure"]["groups"]:
                kind = _tick_kind(g, tpd)
                kinds["short" if tpd <= 2 else "long"][kind] += 1
                if kind == "edge":
                    edges.setdefault(tpd, set()).add(g["meeting_tick"])
    # Both edges: tick 0 (home in the morning) and tpd - 1 (home at the end of the day).
    assert edges == {tpd: {0, tpd - 1} for tpd in (2, 4, 8)}, edges
    long, short = kinds["long"], kinds["short"]
    total = sum(long.values())
    assert total > 300 and set(long) == {"left_out", "meets", "edge"}, long
    assert long["meets"] / total > 0.5, long  # dominates: more than the other two together
    assert 0.15 < long["left_out"] / total < 0.35 and 0.07 < long["edge"] / total < 0.25, long
    assert set(short) == {"left_out", "edge"} and min(short.values()) > 50, short


def _fingerprint(sc: Scenario) -> tuple[str, list]:
    """sha256 of a scenario's JSON without its groups' meeting_tick and meeting_days, and the
    meeting_days, as `tests/fixtures/chaos_scenarios_pre_meetings.json` records them."""
    data = json.loads(sc.to_json())
    days = []
    for g in data["config"]["structure"]["groups"]:
        days.append(g.pop("meeting_days"))
        g.pop("meeting_tick", None)
    blob = json.dumps(data, sort_keys=True, indent=1, ensure_ascii=True)
    return hashlib.sha256(blob.encode()).hexdigest(), days


def test_meetings_change_nothing_else_against_the_frozen_old_draw():
    """The meeting draws use a side stream, so every other field of every scenario is as the
    generator made it before them (the fixture was written by the generator of e5d48fc, fast
    and deep seeds 0..24 and fast seed 84). meeting_days only changes from empty to one day of
    the run's own weekdays (day 1 is Monday)."""
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert len(frozen) == 51
    added = kept_empty = 0
    for key, want in frozen.items():
        tier, seed = key.split(":")
        sc = _generated(int(seed), tier)
        sha, days = _fingerprint(sc)
        assert sha == want["sha256"], key
        assert len(days) == len(want["meeting_days"]), key
        run_weekdays = list(range(min(sc.config["days"], 7))) if sc.expect == "runs" else None
        for new, old in zip(days, want["meeting_days"], strict=True):
            if new == old:
                kept_empty += old == []
                continue
            assert old == [] and len(new) == 1, (key, old, new)
            assert run_weekdays is None or new[0] in run_weekdays, (key, new, run_weekdays)
            added += 1
    assert added >= 5 and kept_empty >= 5, (added, kept_empty)


def test_a_mutation_that_hits_a_meeting_tick_still_plants_it():
    # Fast seed 84's non_finite_number mutation puts NaN in group 2's meeting_tick; the meeting
    # draw comes after the mutation and must not overwrite it, or nothing would be rejected.
    sc = _generated(84, "fast")
    assert mutation_kind(sc) == "non_finite_number"
    assert [path for path, _ in _non_finite_leaves(sc.config)] == ["structure.groups[2].meeting_tick"]
    with pytest.raises(ConfigError, match=MUTATION_REASONS["non_finite_number"]):
        _gate(sc)


# Each group's (meeting_tick, or None when left out, and meeting_days), as the side stream
# `[crc32("meetings"), seed, 1 (fast) or 2 (deep)]` draws them: a change to that seed or to the
# order of the draws fails here, next to the code (the fingerprint test strips these fields).
MEETING_DRAWS = {
    ("fast", 0): [(None, [5, 6]), (2, [0, 2, 4]), (2, [0, 1, 6])],
    ("fast", 1): [(None, [3])],
    ("fast", 2): [(0, [0]), (None, [6])],
    ("fast", 3): [(None, []), (None, [1]), (None, [1, 2]), (None, [1, 4, 6])],
    ("deep", 0): [(None, []), (5, [2]), (None, [0]), (7, [3])],
    ("deep", 1): [(1, [1]), (None, [])],
    ("deep", 2): [(1, [0, 6]), (None, []), (None, [1, 5, 6])],
    ("deep", 3): [(3, [0, 2]), (1, [4])],
    # A non_finite_number mutation put -inf in group 0's meeting_tick: the group keeps it, and
    # still uses up its draws, so the groups after it get the draws they would without it.
    ("fast", 410): [(float("-inf"), [3, 5]), (None, [1, 3]), (0, [1, 4])],
}  # fmt: skip


def test_meeting_draws_are_pinned():
    for (tier, seed), want in MEETING_DRAWS.items():
        groups = _generated(seed, tier).config["structure"]["groups"]
        assert [(g.get("meeting_tick"), g["meeting_days"]) for g in groups] == want, (tier, seed)


def test_meeting_stream_is_not_a_stats_stream():
    # numpy pads short seed entropy with zeros, so a trailing 0 would collapse the generator's
    # side stream into `stats._rng("meetings", seed)`; the tier enters as 1 or 2 so it cannot.
    import numpy as np

    from llm_island.chaos import stats
    from llm_island.chaos.scenario import _meeting_rng

    for tier in TIERS:
        for seed in range(3):
            side = _meeting_rng(seed, tier).random(4)
            assert not np.array_equal(side, stats._rng("meetings", seed).random(4)), (tier, seed)


# --- rumour ids ------------------------------------------------------------------------------

FROZEN_RUMOURS = Path(__file__).parent / "fixtures" / "chaos_scenarios_pre_unique_rumours.json"


def _rumour_ids(config: dict) -> list:
    return [sh["params"].get("id") for sh in config["shocks"]
            if isinstance(sh, dict) and sh.get("type") == "rumour" and isinstance(sh.get("params"), dict)]


def test_a_rumour_id_names_one_rumour():
    """A run keys rumours by id, and validation refuses one id given to two different rumours
    (claim or about), so the generator renames a drawn id an earlier rumour shock gave to another
    rumour (to the lowest rum<k> none drew); the same rumour again is a re-seed, and keeps its id."""
    def rumour(rid, claim, about="a00"):
        return {"type": "rumour", "params": {"id": rid, "claim": claim, "about": about}}

    shocks = [rumour("rum1", "a"), {"type": "custom", "params": {}}, rumour("rum1", "a"), rumour("rum1", "b"),
              rumour("rum0", "c"), rumour("rum1", "d"), rumour("rum0", "c"), rumour("rum1", "b"),
              rumour("rum0", "c", "a01")]
    _unique_rumour_ids(shocks)
    assert [sh["params"]["id"] for sh in shocks if sh["type"] == "rumour"] == [
        "rum1", "rum1", "rum2", "rum0", "rum3", "rum0", "rum4", "rum5"]


def _rumour_fingerprint(sc: Scenario) -> tuple[str, list, list]:
    """sha256 of a scenario's JSON without its rumour shocks' params.id, those ids, as
    `tests/fixtures/chaos_scenarios_pre_unique_rumours.json` records them, and their rumours
    (claim, about)."""
    data = json.loads(sc.to_json())
    rumours = [sh["params"] for sh in data["config"]["shocks"] if sh["type"] == "rumour"]
    ids = [p.pop("id", None) for p in rumours]
    blob = json.dumps(data, sort_keys=True, indent=1, ensure_ascii=True)
    return hashlib.sha256(blob.encode()).hexdigest(), ids, [(p.get("claim"), p.get("about")) for p in rumours]


def test_unique_rumour_ids_change_nothing_else_against_the_frozen_old_draw():
    """Renaming rumour ids draws nothing, so every scenario is as the generator of 3310632 made it
    (the fixture: fast and deep seeds 0..4, some with several rumour ids that did not repeat, and
    the 10 of fast 0..1499 and deep 0..1499 whose ids did: 8 that run, and deep 612 and 1391,
    which a mutation breaks), except that an id an earlier rumour shock gave to another rumour
    (claim or about) becomes the lowest rum<k> no rumour shock drew: all 10 (fast 214 and 1338
    repeat an id with its claim, but about someone else). Every scenario the generator makes is checked
    so by `chaos_gate.py` and the chaos tiers, which a refused id would fail."""
    frozen = json.loads(FROZEN_RUMOURS.read_text(encoding="utf-8"))
    assert len(frozen) == 26
    renamed = 0
    for key, want in frozen.items():
        tier, seed = key.split(":")
        sha, ids, claims = _rumour_fingerprint(_generated(int(seed), tier))
        assert sha == want["sha256"], key
        old = want["rumour_ids"]
        expected: list = []
        for i, claim in zip(old, claims):
            given = [c for e, c in zip(expected, claims) if e == i]
            if given and given[0] != claim:
                i = next(f"rum{k}" for k in range(len(old) + 3) if f"rum{k}" not in old + expected)
                renamed += 1
            expected.append(i)
        assert ids == expected, (key, old, claims, ids)
        assert all(len({c for e, c in zip(ids, claims) if e == i}) == 1 for i in ids), key  # one id, one rumour
    assert renamed == 10
