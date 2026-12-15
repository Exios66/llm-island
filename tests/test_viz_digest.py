"""Digest of a run directory: timeline, conversations, shocks."""

import json
import math
import shutil

import pytest

from llm_island.config import ExperimentConfig
from llm_island.sim.runner import run_single
from llm_island.viz.digest import (
    DEEP_FACTOR_MARKER,
    DEEP_MARKER,
    DETAIL_LEVELS,
    FACTOR_DEPTH_MAX,
    FACTOR_ITEMS_MAX,
    NAME_MAX,
    NotARunError,
    RunFiles,
    build_digest,
    clip,
    clip_details,
    load_run,
    read_jsonl_tolerant,
)


def copy_run(src, dst):
    out = dst / "run"
    shutil.copytree(src, out)
    return out


@pytest.fixture(scope="module")
def town(viz_town_run):
    """The reference run, loaded, and its full digest, built once for this module. Read-only:
    tests only look (a test that edits a run or a digest builds its own)."""
    run = load_run(viz_town_run)
    return run, build_digest(run)


def write_events(path, events):
    path.mkdir(parents=True, exist_ok=True)
    (path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return path


def test_counts_match_logs(town):
    run, d = town
    ev = run.events
    assert d["v"] == 1 and d["meta"]["detail"] == "full"
    assert len(d["agents"]) == 12
    assert [a["id"] for a in d["agents"]] == sorted(a["id"] for a in d["agents"])
    assert len(d["ticks"]) == sum(e["type"] == "tick" for e in ev) == 32
    assert len(d["conversations"]) == sum(e["type"] == "conversation" for e in ev)
    assert sum(len(c["u"]) for c in d["conversations"]) == sum(
        len(e["utterances"]) for e in ev if e["type"] == "conversation"
    )
    assert [s["type"] for s in d["shocks"]] == ["resource_scarcity", "exclusion", "rumour"]
    assert d["meta"]["end"]["reason"] == "completed" and d["meta"]["missing"] == []


def test_positions_equal_tick_events(town):
    run, d = town
    ids = [a["id"] for a in d["agents"]]
    tick_events = [e for e in run.events if e["type"] == "tick"]
    for tk, e in zip(d["ticks"], tick_events, strict=True):
        assert tk["loc"] == [e["locations"].get(i) for i in ids]
    assert d["ticks"][0]["hour"] == 7.0 and d["ticks"][0]["t"] == tick_events[0]["tick"]


def test_tone_joined_by_conversation_and_turn(town):
    run, d = town
    tone = {(r["conversation_id"], r["turn"]): r for r in run.tone}
    convs = {e["id"]: e for e in run.events if e["type"] == "conversation"}
    seen = 0
    for c in d["conversations"]:
        for u, raw in zip(c["u"], convs[c["id"]]["utterances"], strict=True):
            row = tone.get((c["id"], raw["turn"]))
            assert u["tone"] == (row["label"] if row else None)
            assert u["val"] == (row["valence"] if row else None)
            seen += row is not None
    assert seen == len(tone) > 0


def test_missing_tone_is_none_not_neutral(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    (run_dir / "tone.jsonl").unlink()
    d = build_digest(load_run(run_dir))
    assert all(u["tone"] is None and u["val"] is None for c in d["conversations"] for u in c["u"])
    assert "tone.jsonl" in d["meta"]["missing"]


def test_unrated_turn_is_none(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    lines = (run_dir / "tone.jsonl").read_text().splitlines()
    gone = json.loads(lines[0])
    (run_dir / "tone.jsonl").write_text("\n".join(lines[1:]) + "\n")
    d = build_digest(load_run(run_dir))
    none = [(c["id"], i) for c in d["conversations"] for i, u in enumerate(c["u"]) if u["tone"] is None]
    conv = next(c for c in d["conversations"] if c["id"] == gone["conversation_id"])
    raw = next(
        e for e in load_run(run_dir).events if e["type"] == "conversation" and e["id"] == conv["id"]
    )
    idx = next(i for i, u in enumerate(raw["utterances"]) if u["turn"] == gone["turn"])
    assert none == [(conv["id"], idx)]
    assert conv["u"][idx]["val"] is None


def test_shock_about_is_cohort(town):
    _, d = town
    ids = [a["id"] for a in d["agents"]]
    by_type = {s["type"]: s for s in d["shocks"]}
    assert by_type["exclusion"]["about"] == [ids.index("a00")]
    assert by_type["rumour"]["about"] == [ids.index("a03")]
    assert by_type["rumour"]["targets"] == [ids.index("a01"), ids.index("a02")]


def test_failed_betrayal_has_no_about_or_targets(tmp_path):
    run_dir = write_events(
        tmp_path / "r",
        [
            {"type": "run_start", "experiment": "x", "condition": "c", "seed": 1, "factor_values": {}},
            {"type": "tick", "tick": 0, "day": 1, "time": "Day 1, 07:00", "locations": {"a00": "cafe"}},
            {
                "type": "shock",
                "shock_type": "betrayal",
                "tick": 0,
                "day": 1,
                "targets": [],
                "controls": [],
                "details": {"agent": "a00", "ok": False, "reason": "insufficient", "taken": 0.0},
            },
        ],
    )
    s = build_digest(load_run(run_dir))["shocks"][0]
    assert s["about"] == [] and s["targets"] == []
    assert s["details"]["reason"] == "insufficient"


def test_partial_files_tolerated(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    names = [
        "structure.json",
        "personas.json",
        "assignment.json",
        "config.resolved.yaml",
        "measures.jsonl",
        "resources.jsonl",
        "tone.jsonl",
    ]
    for n in names:
        (run_dir / n).unlink()
    shutil.rmtree(run_dir / "graph")
    with (run_dir / "events.jsonl").open("a") as f:
        f.write('{"type": "tick", "tick": 9')
    d = build_digest(load_run(run_dir))
    assert d["meta"]["skipped_lines"] == 1
    assert d["meta"]["missing"] == sorted([*names, "graph/"])
    assert len(d["agents"]) == 12
    assert all(a["name"] == a["id"] for a in d["agents"])
    assert all(a["household"] == -1 and a["workplace"] is None and a["groups"] == [] for a in d["agents"])
    assert d["households"] == []


def test_empty_graph_dir_counts_as_missing(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    for p in (run_dir / "graph").glob("day_*.json"):
        p.unlink()
    run = load_run(run_dir)
    assert run.graphs == {}
    assert "graph/" in build_digest(run)["meta"]["missing"]


def test_graphs_loaded_by_day(viz_town_run):
    run = load_run(viz_town_run)
    assert sorted(run.graphs) == [1, 2, 3, 4]


def test_error_before_first_tick(tmp_path):
    run_dir = write_events(
        tmp_path / "r",
        [
            {"type": "run_start", "experiment": "x", "condition": "c", "seed": 1, "factor_values": {}},
            {"type": "run_end", "reason": "error", "ticks_completed": 0, "error": "RuntimeError: x"},
        ],
    )
    d = build_digest(load_run(run_dir))
    assert d["ticks"] == [] and d["agents"] == []
    assert d["meta"]["end"]["error"] == "RuntimeError: x" and d["meta"]["n_ticks"] == 0


def test_error_text_clipped(tmp_path):
    run_dir = write_events(
        tmp_path / "r",
        [{"type": "run_end", "reason": "error", "ticks_completed": 0, "error": "E" * 5000}],
    )
    assert build_digest(load_run(run_dir))["meta"]["end"]["error"] == "E" * 400 + "…"


def test_no_run_end(tmp_path):
    run_dir = write_events(tmp_path / "r", [{"type": "run_start", "experiment": "x"}])
    assert build_digest(load_run(run_dir))["meta"]["end"] is None


def test_budget_exhausted_run(tmp_path, smoke_dict):
    smoke_dict["budget"] = {"max_llm_calls": 60}
    run_dir = run_single(ExperimentConfig.model_validate(smoke_dict), "default", 1, tmp_path)
    run = load_run(run_dir)
    d = build_digest(run)
    assert d["meta"]["end"]["reason"] == "budget_exhausted"
    n = sum(e["type"] == "tick" for e in run.events)
    done = d["meta"]["end"]["ticks_completed"]
    assert d["meta"]["n_ticks"] == n and n in (done, done + 1)


def test_parse_failures_counted(tmp_path):
    run_dir = write_events(
        tmp_path / "r",
        [{"type": "parse_failure", "purpose": "intent"}, {"type": "parse_failure", "purpose": "tone"}],
    )
    assert build_digest(load_run(run_dir))["meta"]["parse_failures"] == 2


def test_unknown_agents_and_events_dropped(tmp_path):
    run_dir = write_events(
        tmp_path / "r",
        [
            {"type": "tick", "tick": 0, "day": 1, "time": "Day 1, 07:00", "locations": {"a00": "cafe"}},
            {"type": "mystery"},
            {
                "type": "conversation",
                "id": "c1",
                "tick": 0,
                "location_id": "cafe",
                "participant_ids": ["a00", "zz"],
                "ended_by": "max_turns",
                "utterances": [{"speaker_id": "zz", "text": "ghost", "turn": 0}, {"speaker_id": "a00", "text": "hi", "turn": 1}],
            },
        ],
    )
    c = build_digest(load_run(run_dir))["conversations"][0]
    assert c["p"] == [0] and [u["text"] for u in c["u"]] == ["hi"] and c["ended_by"] == "max_turns"


def test_not_a_run(tmp_path):
    with pytest.raises(NotARunError):
        load_run(tmp_path)


def test_read_jsonl_tolerant(tmp_path):
    p = tmp_path / "f.jsonl"
    p.write_text('{"a": 1}\n\n[1]\nnot json\n{"b": 2}\n{"c"')
    recs, skipped = read_jsonl_tolerant(p)
    assert recs == [{"a": 1}, {"b": 2}] and skipped == 3


def test_clip():
    assert clip("abcdef", 3) == "abc…"
    assert clip("abc", 3) == "abc"
    assert clip(None, 5) == ""
    assert clip("x", 0) == ""
    assert clip(12345, 3) == "123…"


def test_clip_details_clips_free_text_at_level_and_ids_keys_at_name_cap():
    """Free text is clipped at its level's limit (never blanked); other strings (ids, reason
    codes) and dict keys (a job_loss `workplaces` dict is keyed by agent id) only at the name
    cap, so a hostile long id cannot pass through whole."""
    jl = clip_details(
        "job_loss",
        {"reason": "R" * 500, "workplaces": {"a01": "w00"}, "not_employed": ["a09"]},
        "full",
    )
    assert jl["reason"] == "R" * 400 + "…"
    assert jl["workplaces"] == {"a01": "w00"} and jl["not_employed"] == ["a09"]
    bt = clip_details("betrayal", {"reason": "insufficient" * 100, "ok": False}, "full")
    assert bt["reason"] == ("insufficient" * 100)[:80] + "…"
    assert clip_details("betrayal", {"reason": "insufficient"}, "no_text") == {"reason": "insufficient"}
    long_id = clip_details("exclusion", {"agent": "a" * 500, "scope": {"kind": "group", "id": "g" * 500}}, "full")
    assert long_id == {"agent": "a" * 80 + "…", "scope": {"kind": "group", "id": "g" * 80 + "…"}}
    keyed = clip_details("job_loss", {"workplaces": {"k" * 81: "w00", "a01": "w" * 200}}, "no_text")
    assert keyed["workplaces"] == {"k" * 80 + "…": "w00", "a01": "w" * 80 + "…"}
    cu = clip_details(
        "custom",
        {"text": "T" * 500, "effects": [{"op": "set_param", "resource": "food", "text": "U" * 500}]},
        "full",
    )
    assert cu["text"] == "T" * 400 + "…"
    assert cu["effects"][0]["text"] == "U" * 400 + "…"
    assert cu["effects"][0]["op"] == "set_param" and cu["effects"][0]["resource"] == "food"
    assert clip_details("rumour", {"claim": "C" * 500}, "no_text")["claim"] == "C" * 120 + "…"
    assert clip_details("custom", None, "full") is None


def test_persona_strings_clipped(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    personas = json.loads((run_dir / "personas.json").read_text())
    personas[0]["name"] = "N" * 3000
    personas[0]["worldview"] = "W" * 3000
    (run_dir / "personas.json").write_text(json.dumps(personas))
    run = load_run(run_dir)
    a = build_digest(run)["agents"][0]
    assert a["name"] == "N" * 80 + "…" and a["worldview"] == "W" * 400 + "…"
    b = build_digest(run, "no_text")
    assert b["agents"][0]["worldview"] == "" and b["agents"][0]["name"] == "N" * 80 + "…"
    assert b["meta"]["detail"] == "no_text"


def _strings(x: object, path: str = "") -> list[tuple[str, str]]:
    """Every string in a JSON value, dict keys included, with its path."""
    if isinstance(x, dict):
        return [p for k, v in x.items() for p in [(f"{path}/{{key}}", k), *_strings(v, f"{path}/{k[:20]}")]]
    if isinstance(x, list):
        return [p for v in x for p in _strings(v, path + "[]")]
    return [(path, x)] if isinstance(x, str) else []


def test_nested_factor_values_clipped(tmp_path):
    """Structured factor values (dicts and lists of config choices) are clipped like flat ones,
    at any depth and at every detail level: strings and keys at the name cap, long containers cut
    with a marker naming how many more, deep nesting replaced by a marker."""
    deep: object = "x"
    for _ in range(10):
        deep = [deep]
    values = {"model": {"choice": {"prompt": "P" * 10_000, "K" * 10_000: ["Q" * 10_000, 2]}},
              "list": list(range(100)), "map": {f"k{i}": i for i in range(100)}, "deep": deep}  # fmt: skip
    run_dir = write_events(tmp_path / "run", [{"type": "run_start", "experiment": "x", "condition": "c", "seed": 1,
                                               "factor_values": values}])  # fmt: skip
    for detail in ("full", "no_text"):
        fv = build_digest(load_run(run_dir), detail)["meta"]["factor_values"]
        choice = fv["model"]["choice"]
        assert choice["prompt"] == "P" * NAME_MAX + "…"
        assert choice["K" * NAME_MAX + "…"] == ["Q" * NAME_MAX + "…", 2]
        assert fv["list"] == [*range(FACTOR_ITEMS_MAX), f"… ({100 - FACTOR_ITEMS_MAX} more)"]
        assert len(fv["map"]) == FACTOR_ITEMS_MAX + 1 and fv["map"]["…"] == f"{100 - FACTOR_ITEMS_MAX} more"
        level = fv["deep"]
        for _ in range(FACTOR_DEPTH_MAX - 1):
            level = level[0]
        assert level == DEEP_FACTOR_MARKER
        assert max(len(s) for _, s in _strings(fv)) <= NAME_MAX + 1


def test_top_level_factors_all_kept_and_overflow_marker_never_overwrites(tmp_path):
    """The container cap is for nested containers: every top-level factor is kept. A nested
    dict's overflow marker takes a key that is not a real one."""
    values = {f"f{i}": i for i in range(40)}
    values["nest"] = {f"k{i}": i for i in range(40)}
    values["real"] = {"…": "mine", **{f"k{i}": i for i in range(40)}}
    run_dir = write_events(tmp_path / "run", [{"type": "run_start", "experiment": "x", "condition": "c", "seed": 1,
                                               "factor_values": values}])  # fmt: skip
    fv = build_digest(load_run(run_dir), "full")["meta"]["factor_values"]
    assert all(fv[f"f{i}"] == i for i in range(40)) and len(fv) == 42
    assert len(fv["nest"]) == FACTOR_ITEMS_MAX + 1 and fv["nest"]["…"] == f"{40 - FACTOR_ITEMS_MAX} more"
    assert fv["real"]["…"] == "mine"  # the real key survives
    assert fv["real"]["…2"] == f"{41 - FACTOR_ITEMS_MAX} more"


def test_raw_labels_and_ids_clipped(tmp_path):
    """Hostile long values of logged labels and ids are clipped at the name cap (80 code points
    and `…`): time, experiment, condition, factor values, ids, model, logic, shock type. A clipped location id
    still names the same building in the layout, so the agent there is still placed."""
    letters = {"time": "T", "exp": "E", "cond": "C", "agent": "A", "loc": "L", "conv": "V", "shock": "S", "model": "M",
               "logic": "G", "house": "U", "home": "H"}  # fmt: skip
    long = {k: c * 3000 for k, c in letters.items()}
    clipped = {k: v[:80] + "…" for k, v in long.items()}
    run_dir = write_events(tmp_path / "run", [
        {"type": "run_start", "experiment": long["exp"], "condition": long["cond"], "seed": 1,
         "factor_values": {"F" * 3000: "V" * 3000, "n": 3, "l": ["W" * 3000, 1.5]}},
        {"type": "tick", "tick": 0, "day": 1, "time": "07:00 " + long["time"], "locations": {long["agent"]: long["loc"], "a1": long["home"]}},
        {"type": "conversation", "tick": 0, "id": long["conv"], "location_id": long["loc"], "participant_ids": [long["agent"]],
         "ended_by": long["agent"], "utterances": []},
        {"type": "shock", "shock_type": long["shock"], "tick": 0, "day": 1, "targets": [], "controls": [], "details": {}},
    ])  # fmt: skip
    (run_dir / "assignment.json").write_text(json.dumps({long["agent"]: {"model": long["model"], "logic": long["logic"]}}))
    (run_dir / "structure.json").write_text(json.dumps({
        "households": [{"id": long["house"], "home_id": long["home"], "member_ids": ["a1"]}], "workplaces": [], "groups": []}))
    d = build_digest(load_run(run_dir))
    a = next(g for g in d["agents"] if g["id"] != "a1")
    assert a["id"] == a["name"] == clipped["agent"] and a["model"] == clipped["model"] and a["logic"] == clipped["logic"]
    assert d["meta"]["experiment"] == clipped["exp"] and d["meta"]["condition"] == clipped["cond"]
    assert d["meta"]["factor_values"] == {"F" * 80 + "…": "V" * 80 + "…", "n": 3, "l": ["W" * 80 + "…", 1.5]}
    assert d["ticks"][0]["time"] == ("07:00 " + long["time"])[:80] + "…" and d["ticks"][0]["hour"] == 7.0
    assert sorted(d["ticks"][0]["loc"]) == sorted([clipped["loc"], clipped["home"]])
    c = d["conversations"][0]
    assert (c["id"], c["loc"], c["ended_by"]) == (clipped["conv"], clipped["loc"], clipped["agent"])
    assert d["shocks"][0]["type"] == clipped["shock"]
    assert d["households"] == [{"id": clipped["house"], "home": clipped["home"]}]
    # the layout keys its locations by the same clipped ids: one building each, nothing doubled
    locations = d["layout"]["locations"]
    assert clipped["loc"] in locations and clipped["home"] in locations
    assert not any(len(k) > 81 for k in locations)
    assert sum(k.startswith("H" * 80) for k in locations) == 1
    # every string of the digest, keys included, is at most the name cap: one unclipped field fails
    long_strings = [(path, len(x)) for path, x in _strings(d) if len(x) > NAME_MAX + 1]
    assert long_strings == []


def test_scope_names_from_structure(town):
    """Group and workplace names by id (for the shock banner's scopes), as structure.json logs them."""
    run, d = town
    for key in ("groups", "workplaces"):
        assert d[key] == [{"id": x["id"], "name": x["name"]} for x in run.structure[key]]
    assert {"id": "g00", "name": "Garden Club"} in d["groups"]


def test_membership_from_structure(town):
    run, d = town
    st = run.structure
    assert [h["id"] for h in d["households"]] == [h["id"] for h in st["households"]]
    ids = [a["id"] for a in d["agents"]]
    for hi, h in enumerate(st["households"]):
        for m in h["member_ids"]:
            assert d["agents"][ids.index(m)]["household"] == hi
    for w in st["workplaces"]:
        for m in w["member_ids"]:
            assert d["agents"][ids.index(m)]["workplace"] == w["name"]
    for g in st["groups"]:
        for m in g["member_ids"]:
            assert g["name"] in d["agents"][ids.index(m)]["groups"]
    assert {a["logic"] for a in d["agents"]} == {"minimal", "esa"}
    assert all(a["model"] == "mock" for a in d["agents"])


def test_digest_is_json_strict_and_deterministic(viz_town_run):
    run = load_run(viz_town_run)
    a = json.dumps(build_digest(run), sort_keys=True, allow_nan=False)
    assert a == json.dumps(build_digest(load_run(viz_town_run)), sort_keys=True, allow_nan=False)


@pytest.mark.parametrize(
    "name", ["structure.json", "personas.json", "assignment.json"]
)
def test_corrupt_optional_json_counts_as_missing(viz_town_run, tmp_path, name):
    run_dir = copy_run(viz_town_run, tmp_path)
    (run_dir / name).write_bytes(b'{"broken": ')
    assert name in load_run(run_dir).missing
    (run_dir / name).write_bytes(b"\xff\xfe\x00bad")
    run = load_run(run_dir)
    assert name in run.missing
    build_digest(run)


@pytest.mark.parametrize("content", [b"\xff\xfe: bad", b"d: 2020-13-45\n", b"a: [unclosed", b"- just\n- a list\n",
                                     b"b: !!bool foo\n", b"t: !!timestamp foo\n"])
def test_corrupt_config_counts_as_missing(viz_town_run, tmp_path, content):
    run_dir = copy_run(viz_town_run, tmp_path)
    (run_dir / "config.resolved.yaml").write_bytes(content)
    run = load_run(run_dir)
    assert run.config is None and "config.resolved.yaml" in run.missing


def test_corrupt_graph_and_jsonl_tolerated(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    (run_dir / "graph" / "day_01.json").write_bytes(b"\xff")
    (run_dir / "tone.jsonl").write_bytes(b"\xff\xfe\n{}\n")
    run = load_run(run_dir)
    assert 1 not in run.graphs and run.skipped_lines >= 1
    build_digest(run)


def test_wrong_shaped_entries_skipped(tmp_path):
    run_dir = write_events(
        tmp_path / "r",
        [
            {"type": "tick", "tick": 0, "day": 1, "time": "Day 1, 07:00", "locations": {"a00": "cafe"}},
            {"type": "tick", "tick": 1, "day": 1, "time": "Day 1, 08:00", "locations": ["a00"]},
            {
                "type": "conversation",
                "id": "c1",
                "tick": 0,
                "location_id": "cafe",
                "participant_ids": ["a00"],
                "ended_by": "a00",
                "utterances": [
                    "junk",
                    {"speaker_id": ["a00"], "text": "x", "turn": 0},
                    {"speaker_id": "a00", "text": "ok", "turn": 1},
                ],
            },
        ],
    )
    (run_dir / "structure.json").write_text(
        json.dumps(
            {
                "households": [{"id": "h0", "member_ids": ["a00", ["x"]], "home_id": "home"}],
                "workplaces": ["junk", {"name": "W" * 200, "member_ids": ["a00"]}],
                "groups": [7, {"name": "G" * 200, "member_ids": "a00"}],
            }
        )
    )
    d = build_digest(load_run(run_dir))
    assert d["ticks"][1]["loc"] == [None]
    assert [u["text"] for u in d["conversations"][0]["u"]] == ["ok"]
    a = d["agents"][0]
    assert a["household"] == 0 and a["workplace"] == "W" * 80 + "…" and a["groups"] == []


def test_blank_persona_name_falls_back_to_id(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    personas = json.loads((run_dir / "personas.json").read_text())
    personas[0]["name"] = ""
    (run_dir / "personas.json").write_text(json.dumps(personas))
    a = build_digest(load_run(run_dir))["agents"][0]
    assert a["name"] == a["id"]


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "1" + "0" * 400], ids=["nan", "inf", "-inf", "1e400"])
def test_nonfinite_valence_is_none(viz_town_run, tmp_path, bad):
    run_dir = copy_run(viz_town_run, tmp_path)
    lines = (run_dir / "tone.jsonl").read_text().splitlines()
    row = json.loads(lines[0])
    row["valence"] = int(bad) if bad.isdigit() else float(bad)
    lines[0] = json.dumps(row)  # writes NaN, which json.loads accepts
    (run_dir / "tone.jsonl").write_text("\n".join(lines) + "\n")
    d = build_digest(load_run(run_dir))
    json.dumps(d, allow_nan=False)
    conv = next(c for c in d["conversations"] if c["id"] == row["conversation_id"])
    if bad.isdigit():  # a valid but huge int: the rating stays, its valence is unusable
        assert any(u["tone"] == row["label"] and u["val"] is None for u in conv["u"])
    else:  # NaN/Infinity tokens make the tone line corrupt: skipped, so the turn is unrated
        assert load_run(run_dir).skipped_lines == 1


@pytest.mark.parametrize(("detail", "limit"), [("full", 400), ("short_text", 120), ("no_thoughts", 120), ("no_text", 0)])
def test_utterance_text_clipped_per_detail(viz_town_run, tmp_path, detail, limit):
    run_dir = copy_run(viz_town_run, tmp_path)
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    conv = next(e for e in events if e["type"] == "conversation")
    conv["utterances"][0]["text"] = "U" * 1000
    (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    d = build_digest(load_run(run_dir), detail)
    text = d["conversations"][0]["u"][0]["text"]
    assert text == ("U" * limit + "…" if limit else "")
    assert len(d["conversations"][0]["u"]) == len(conv["utterances"])


def test_unhashable_ids_and_turns_tolerated(tmp_path):
    run_dir = write_events(
        tmp_path / "r",
        [
            {"type": "tick", "tick": 0, "day": 1, "time": "Day 1, 07:00", "locations": {"a00": "cafe"}},
            {
                "type": "conversation",
                "id": ["c1"],
                "tick": 0,
                "participant_ids": ["a00", ["a00"]],
                "utterances": [{"speaker_id": "a00", "text": "hi", "turn": [1]}],
            },
            {"type": "conversation", "id": "c2", "tick": 0, "utterances": 5},
        ],
    )
    (run_dir / "tone.jsonl").write_text(
        json.dumps({"conversation_id": ["c1"], "turn": [1], "label": "warm", "valence": 1}) + "\n"
    )
    d = build_digest(load_run(run_dir))
    assert d["conversations"][0]["u"] == [{"s": 0, "text": "hi", "tone": None, "val": None}]
    assert d["conversations"][0]["p"] == [0] and d["conversations"][1]["u"] == []


@pytest.mark.parametrize("key", ["households", "workplaces", "groups"])
def test_scalar_structure_sections_tolerated(tmp_path, key):
    run_dir = write_events(
        tmp_path / "r",
        [{"type": "tick", "tick": 0, "day": 1, "time": "Day 1, 07:00", "locations": {"a00": "cafe"}}],
    )
    (run_dir / "structure.json").write_text(json.dumps({"households": [], "workplaces": [], "groups": [], key: 5}))
    d = build_digest(load_run(run_dir))
    a = d["agents"][0]
    assert a["household"] == -1 and a["workplace"] is None and a["groups"] == [] and d["households"] == []


def test_missing_and_clipped_group_and_workplace_names(tmp_path):
    run_dir = write_events(
        tmp_path / "r",
        [{"type": "tick", "tick": 0, "day": 1, "time": "Day 1, 07:00", "locations": {"a00": "cafe", "a01": "cafe"}}],
    )
    (run_dir / "structure.json").write_text(
        json.dumps(
            {
                "workplaces": [{"member_ids": ["a00"]}],
                "groups": [{"member_ids": ["a00"]}, {"name": "G" * 200, "member_ids": ["a00", "a01"]}],
            }
        )
    )
    a0, a1 = build_digest(load_run(run_dir))["agents"]
    assert a0["workplace"] is None  # missing name stays None, not ""
    assert a0["groups"] == a1["groups"] == ["G" * 80 + "…"]


def test_deeply_nested_json_tolerated(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    deep = "[" * 100000 + "]" * 100000
    (run_dir / "structure.json").write_text(deep)
    (run_dir / "config.resolved.yaml").write_text(deep)
    with (run_dir / "tone.jsonl").open("a") as f:
        f.write(deep + "\n")
    run = load_run(run_dir)
    assert {"structure.json", "config.resolved.yaml"} <= set(run.missing)
    assert run.skipped_lines >= 1
    build_digest(run)


def test_deep_shock_details_bounded():
    deep: object = "x"
    for _ in range(5000):
        deep = {"inner": deep}
    out = clip_details("custom", {"effects": deep, "text": "T" * 500}, "full")
    assert out["text"] == "T" * 400 + "…"
    node, depth = out["effects"], 0
    while isinstance(node, dict):
        node, depth = node["inner"], depth + 1
    assert node == DEEP_MARKER and depth < 40
    chain: object = "x"
    for _ in range(5000):
        chain = [chain]
    node, depth = clip_details("custom", chain, "full"), 0
    while isinstance(node, list):
        node, depth = node[0], depth + 1
    assert node == DEEP_MARKER and depth < 40


def test_deep_shock_in_digest(tmp_path):
    deep: object = "x"
    for _ in range(990):
        deep = {"inner": deep}
    run_dir = write_events(
        tmp_path / "r",
        [{"type": "shock", "shock_type": "custom", "tick": 0, "day": 1, "targets": [], "details": deep}],
    )
    d = build_digest(load_run(run_dir))
    json.dumps(d, allow_nan=False)


def test_missing_text_stays_none_but_no_text_omits_present(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    personas = json.loads((run_dir / "personas.json").read_text())
    for k in ("occupation", "worldview", "reaction_style"):
        del personas[0][k]
    (run_dir / "personas.json").write_text(json.dumps(personas))
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    conv = next(e for e in events if e["type"] == "conversation")
    del conv["utterances"][0]["text"]
    (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    run = load_run(run_dir)
    for detail in ("full", "no_text"):
        d = build_digest(run, detail)
        a1, a2 = d["agents"][0], d["agents"][1]
        assert a1["occupation"] is a1["worldview"] is a1["reaction_style"] is None
        assert d["conversations"][0]["u"][0]["text"] is None
        # present text: kept at full, omitted ("") only at no_text
        assert (a2["worldview"] == "") == (detail == "no_text")
        assert (d["conversations"][0]["u"][1]["text"] == "") == (detail == "no_text")


def test_nan_tokens_are_corrupt_lines(tmp_path):
    run_dir = write_events(
        tmp_path / "r",
        [{"type": "tick", "tick": 0, "day": 1, "time": "Day 1, 07:00", "locations": {"a00": "cafe"}}],
    )
    with (run_dir / "events.jsonl").open("a") as f:
        f.write('{"type": "shock", "shock_type": "custom", "tick": 0, "details": {"x": NaN}}\n')
        f.write('{"type": "shock", "shock_type": "custom", "tick": 0, "details": {"x": -Infinity}}\n')
    (run_dir / "structure.json").write_text('{"households": [], "x": Infinity}')
    run = load_run(run_dir)
    assert run.skipped_lines == 2 and "structure.json" in run.missing
    d = build_digest(run)
    assert d["shocks"] == []
    json.dumps(d, allow_nan=False)


def _tone_run(tmp_path, failures, rows):
    events = [
        {"type": "tick", "tick": 0, "day": 1, "time": "Day 1, 07:00", "locations": {"a00": "cafe", "a01": "cafe"}},
        {
            "type": "conversation",
            "id": "c1",
            "tick": 0,
            "location_id": "cafe",
            "participant_ids": ["a00", "a01"],
            "ended_by": "max_turns",
            "utterances": [{"speaker_id": ["a00", "a01"][t % 2], "text": f"t{t}", "turn": t} for t in range(3)],
        },
        *failures,
    ]
    run_dir = write_events(tmp_path / "r", events)
    (run_dir / "tone.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return build_digest(load_run(run_dir))["conversations"][0]["u"]


def _row(turn, label="warm", valence=2):
    return {"conversation_id": "c1", "turn": turn, "speaker_id": "a00", "label": label, "valence": valence}


def test_partial_unrated_turns_are_none_not_neutral(tmp_path):
    failure = {"type": "parse_failure", "purpose": "tone", "tick": 0, "day": 1,
               "conversation_id": "c1", "partial": True, "unrated_turns": [1]}
    u = _tone_run(tmp_path, [failure], [_row(0), _row(1, "neutral", 0), _row(2, "hostile", -2)])
    assert [(x["tone"], x["val"]) for x in u] == [("warm", 2), (None, None), ("hostile", -2)]


def test_total_tone_failure_leaves_every_turn_unrated(tmp_path):
    failure = {"type": "parse_failure", "purpose": "tone", "tick": 0, "day": 1,
               "conversation_id": "c1", "partial": False}
    u = _tone_run(tmp_path, [failure], [_row(t, "neutral", 0) for t in range(3)])
    assert [(x["tone"], x["val"]) for x in u] == [(None, None)] * 3


def test_tone_failure_of_other_conversation_and_purpose_ignored(tmp_path):
    failures = [
        {"type": "parse_failure", "purpose": "tone", "conversation_id": "c9", "partial": False},
        {"type": "parse_failure", "purpose": "intent", "conversation_id": "c1", "partial": False},
        {"type": "parse_failure", "purpose": "tone", "conversation_id": ["c1"], "partial": True, "unrated_turns": [[0], "x"]},
    ]
    u = _tone_run(tmp_path, failures, [_row(t, "warm", 1) for t in range(3)])
    assert [x["tone"] for x in u] == ["warm"] * 3


def test_non_string_persona_ids_skipped(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    personas = json.loads((run_dir / "personas.json").read_text())
    (run_dir / "personas.json").write_text(
        json.dumps([*personas, {"id": 7, "name": "x"}, {"id": ["a"]}, {"id": ""}, {"id": None}])
    )
    d = build_digest(load_run(run_dir))
    assert len(d["agents"]) == 12 and all(isinstance(a["id"], str) and a["id"] for a in d["agents"])


# ---- Task 2: decisions, inner state, economy, detail levels -----------------------------


def read_events(run_dir):
    return [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]


def write_all_events(run_dir, events):
    (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def decision(agent="a00", tick=0, trace=None, **intent):
    base = {"kind": "rest", "text": "t", "destination": None, "target": None, "resource": None,
            "amount": None, "cap": None, "rule_id": None, "vote": None, "secret": False}
    base.update(intent)
    return {"type": "decision", "agent_id": agent, "tick": tick, "day": 1, "intent": base,
            "trace": {"intent": base} if trace is None else trace}


def test_deep_marker_says_what_happened():
    assert DEEP_MARKER.startswith("…") and "32" in DEEP_MARKER and "deeper" in DEEP_MARKER
    deep: object = "x"
    for _ in range(40):
        deep = {"k": deep}
    node = clip_details("custom", deep, "full")
    while isinstance(node, dict):
        node = node["k"]
    assert node == "… (nested deeper than 32 levels)"


def test_decisions_and_outcomes(town):
    run, d = town
    decisions = [e for e in run.events if e["type"] == "decision"]
    actions = {(e["agent_id"], e["tick"]): e for e in run.events if e["type"] == "action"}
    ids = [a["id"] for a in d["agents"]]
    assert len(d["decisions"]) == len(decisions) == 384
    for row, raw in zip(d["decisions"], decisions, strict=True):
        act = actions[(raw["agent_id"], raw["tick"])]
        assert row["a"] == ids.index(raw["agent_id"]) and row["t"] == raw["tick"]
        assert (row["ok"], row["reason"]) == (act["ok"], act["reason"])
        assert row["kind"] == raw["intent"]["kind"] and row["pf"] is False


def test_decision_fields_for_failures(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    events = read_events(run_dir)
    i = next(i for i, e in enumerate(events) if e["type"] == "decision")
    dec = events[i]
    dec["intent"].update(kind="take", amount=None, resource="food", text="grab")
    act = next(e for e in events[i:] if e["type"] == "action" and e["agent_id"] == dec["agent_id"]
               and e["tick"] == dec["tick"])
    act.update(kind="take", ok=False, reason="invalid_amount")
    write_all_events(run_dir, events)
    d = build_digest(load_run(run_dir))
    row = d["decisions"][0]
    assert (row["kind"], row["amt"], row["res"], row["ok"], row["reason"]) == (
        "take", None, "food", False, "invalid_amount")
    assert row["text"] == "grab"


def test_decision_without_action_has_ok_none(tmp_path, smoke_dict):
    smoke_dict["budget"] = {"max_llm_calls": 60}
    cfg = ExperimentConfig.model_validate(smoke_dict)
    run_dir = run_single(cfg, "default", 1, tmp_path)
    d = build_digest(load_run(run_dir))
    assert d["meta"]["end"]["reason"] == "budget_exhausted"
    last = max(r["t"] for r in d["decisions"])
    assert any(r["t"] == last and r["ok"] is None and r["reason"] is None for r in d["decisions"])
    assert any(r["ok"] is not None for r in d["decisions"])


def test_parse_failure_flag(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    events = read_events(run_dir)
    events.append({"type": "parse_failure", "purpose": "intent", "agent_id": "a02", "tick": 3, "day": 1,
                   "fallback": "rest"})
    events.append({"type": "parse_failure", "purpose": "appraisal", "agent_id": "a03", "tick": 3, "day": 1})
    write_all_events(run_dir, events)
    d = build_digest(load_run(run_dir))
    ids = [a["id"] for a in d["agents"]]
    flagged = [(ids[r["a"]], r["t"]) for r in d["decisions"] if r["pf"]]
    assert flagged == [("a02", 3)]


def test_esa_thought_fields(town):
    _, d = town
    thoughts = [r["thought"] for r in d["decisions"]]
    assert all(set(t) <= {"emotion", "valence", "self", "situation"} for t in thoughts)
    assert any(t.get("emotion") for t in thoughts) and any(t == {} for t in thoughts)
    assert any("valence" in t for t in thoughts)


def test_thought_is_typed(tmp_path):
    events = [
        {"type": "tick", "tick": 0, "day": 1, "locations": {"a00": "x"}},
        decision("a00", 0, trace={"appraisal": None, "intent": {}}),
        decision("a00", 1, trace={"appraisal": {"emotion": 7, "valence": "high", "text": None}}),
        decision("a00", 2, trace={"appraisal": {"emotion": "calm", "valence": 0.25, "text": None}}),
        decision("a00", 3, trace={"appraisal": {"emotion": "x", "valence": True}, "assessment": "",
                                  "self_perception": None, "situation_perception": "S" * 500}),
        decision("a00", 4, trace={"assessment": "weighed it up"}),
        decision("a00", 5, trace="not a dict"),
    ]
    d = build_digest(load_run(write_events(tmp_path / "r", events)))
    th = [r["thought"] for r in d["decisions"]]
    assert th[0] == {} and th[1] == {} and th[5] == {}
    assert th[2] == {"emotion": "calm", "valence": 0.25}
    assert th[3] == {"emotion": "x", "situation": "S" * 400 + "…"}
    assert th[4] == {"assessment": "weighed it up"}


def test_mood_from_esm_affect_only(town):
    run, d = town
    ticks = {r["tick"] for r in run.measures if r.get("instrument") == "esm_affect"}
    assert d["mood"] and {m[0] for m in d["mood"]} <= ticks and d["mood"][0][0] == 3
    assert all(-1 <= m[2] <= 1 for m in d["mood"])
    first = next(r for r in run.measures if r.get("instrument") == "esm_affect")
    s = first["scores"]
    pos = (s["relaxation"] + s["happiness"] + s["desire"]) / 3
    neg = sum(s[k] for k in ("anger", "disgust", "fear", "anxiety", "sadness", "loneliness")) / 6
    assert d["mood"][0][2] == round((pos - neg) / 6, 3)


def test_mood_needs_both_means(tmp_path):
    full = {"anger": 1, "happiness": 7}
    run_dir = write_events(tmp_path / "r", [{"type": "tick", "tick": 0, "day": 1, "locations": {"a00": "x"}}])
    lines = [
        {"type": "measure", "instrument": "esm_affect", "agent_id": "a00", "tick": 3, "scores": full},
        {"type": "measure", "instrument": "esm_affect", "agent_id": "a00", "tick": 4, "scores": {"anger": 1}},
        {"type": "measure", "instrument": "esm_affect", "agent_id": "a00", "tick": 5, "scores": {"anger": None, "happiness": 2}},
        {"type": "measure", "instrument": "cohesion", "agent_id": "a00", "tick": 6, "scores": full},
        {"type": "measure", "instrument": "esm_affect", "agent_id": "zz", "tick": 7, "scores": full},
    ]
    (run_dir / "measures.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    d = build_digest(load_run(run_dir))
    assert d["mood"] == [[3, 0, 1.0]]


def test_graph_visible_only_after_day_end(town):
    _, d = town
    assert [g["day"] for g in d["graph"]] == [1, 2, 3, 4]
    assert [g["from_t"] for g in d["graph"]] == [7, 15, 23, 31]


def test_graph_edges_from_snapshot(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    snap = json.loads((run_dir / "graph" / "day_01.json").read_text())
    snap["edges"] += [
        {"source": "a00", "target": "nobody", "affinity": 0.1, "trust": 0.1, "familiarity": 1},
        {"source": ["a00"], "target": "a01", "affinity": 0.1, "trust": 0.1, "familiarity": 1},
        {"source": "a00", "target": "a01", "affinity": 1e308, "trust": 0.5, "familiarity": 1},
        "junk",
    ]
    (run_dir / "graph" / "day_01.json").write_text(json.dumps(snap))
    (run_dir / "graph" / "day_09.json").write_text(json.dumps(snap))   # a day with no logged ticks
    d = build_digest(load_run(run_dir))
    assert [g["day"] for g in d["graph"]] == [1, 2, 3, 4]
    good = [e for e in snap["edges"][:-4]]
    ids = [a["id"] for a in d["agents"]]
    assert len(d["graph"][0]["edges"]) == len(good)
    e0, raw = d["graph"][0]["edges"][0], good[0]
    assert e0 == [ids.index(raw["source"]), ids.index(raw["target"]), round(raw["affinity"] * 100),
                  round(raw["trust"] * 100), raw["familiarity"]]


def test_resources_from_logs(town):
    run, d = town
    food = next(r for r in d["resources"] if r["name"] == "food")
    logged = [r for r in run.resources if r["type"] == "state" and r["resource"] == "food"]
    assert food["initial"] == 100 and [s[0] for s in food["states"]] == [7, 15, 23, 31]
    assert [s[1] for s in food["states"]] == [r["quantity"] for r in logged]
    assert food["shock_stock"] == [[8, 30.0, False]]
    assert food["scope"] == "town" and food["init_capacity"] == 150
    ledger = [r for r in run.resources if r["type"] == "ledger" and r["resource"] == "food"]
    assert len(food["ledger"]) == len(ledger) > 0
    assert [r["name"] for r in d["resources"]] == sorted(r["name"] for r in d["resources"])


def _with_custom_shock(viz_town_run, tmp_path, effects, tick=20):
    run_dir = copy_run(viz_town_run, tmp_path)
    events = read_events(run_dir)
    events.append({"type": "shock", "shock_type": "custom", "tick": tick, "day": 3, "targets": [],
                   "controls": [], "details": {"text": "x", "effects": effects}})
    write_all_events(run_dir, events)
    return build_digest(load_run(run_dir))


def food_of(d):
    return next(r for r in d["resources"] if r["name"] == "food")


def test_shock_stock_clamp_derived(viz_town_run, tmp_path):
    d = _with_custom_shock(viz_town_run, tmp_path, [{"op": "set_param", "resource": "food", "capacity": 10}])
    state15 = next(s for s in food_of(d)["states"] if s[0] == 15)[1]
    assert state15 > 10
    assert food_of(d)["shock_stock"] == [[8, 30.0, False], [20, 10.0, True]]
    # capacity above the latest stock: nothing implied
    d = _with_custom_shock(viz_town_run, tmp_path / "b", [{"op": "set_param", "resource": "food", "capacity": 1e6}])
    assert food_of(d)["shock_stock"] == [[8, 30.0, False]]
    # no earlier point at all: nothing invented
    d = _with_custom_shock(viz_town_run, tmp_path / "c", [{"op": "set_param", "resource": "food", "capacity": 1}], tick=0)
    assert food_of(d)["shock_stock"] == [[8, 30.0, False]]
    # quantity + capacity: a logged point clamped by the capacity
    d = _with_custom_shock(viz_town_run, tmp_path / "e", [{"op": "set_param", "resource": "food", "quantity": 5, "capacity": 3}])
    assert food_of(d)["shock_stock"][-1] == [20, 3.0, True]   # requested 5, the sim clamps to 3
    d = _with_custom_shock(viz_town_run, tmp_path / "f", [{"op": "other", "resource": "food", "quantity": 5},
                                                          {"op": "set_param", "resource": 7, "quantity": 5}, "junk"])
    assert food_of(d)["shock_stock"] == [[8, 30.0, False]]


def test_no_config_means_no_initial(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    (run_dir / "config.resolved.yaml").unlink()
    d = build_digest(load_run(run_dir))
    assert d["resources"] and all(r["initial"] is None and r["init_capacity"] is None for r in d["resources"])


def test_rules_and_votes(town):
    run, d = town
    assert len(d["rules"]) == sum(e["type"] == "rule" for e in run.events) > 0
    assert all("votes" not in r for r in d["rules"])
    ok_votes = [e for e in run.events if e["type"] == "action" and e["kind"] == "vote" and e["ok"]]
    assert len(d["votes"]) == len(ok_votes) > 0
    for v, e in zip(d["votes"], ok_votes, strict=True):
        assert v["rule"] == e["rule_id"] and v["yes"] == e["intent"]["vote"] and v["loc"] == e["location_id"]
    proposed = next(r for r in d["rules"] if r["event"] == "proposed")
    raw = next(e for e in run.events if e["type"] == "rule" and e["event"] == "proposed")
    assert proposed["proposer"] == [a["id"] for a in d["agents"]].index(raw["proposer_id"])
    assert proposed["cap"] == raw["max_take_per_agent_per_day"]


def replay(d, rule_id, proposer, upto):
    ids = [a["id"] for a in d["agents"]]
    votes = {proposer: True}
    for v in d["votes"]:
        if v["rule"] == rule_id and v["t"] <= upto:
            votes[ids[v["a"]]] = v["yes"]
    return votes


def test_vote_replay_matches_closing_event(town):
    run, d = town
    closing = [e for e in run.events if e["type"] == "rule" and e["event"] != "proposed"]
    assert closing
    for e in closing:
        assert replay(d, e["rule_id"], e["proposer_id"], e["tick"]) == e["votes"]


def test_vote_replay_proposer_revote(viz_town_run, tmp_path):
    run_dir = copy_run(viz_town_run, tmp_path)
    events = read_events(run_dir)
    prop = next(e for e in events if e["type"] == "rule" and e["event"] == "proposed")
    events.append({"type": "action", "agent_id": prop["proposer_id"], "tick": prop["tick"] + 1, "kind": "vote",
                   "ok": True, "reason": "ok", "rule_id": prop["rule_id"], "location_id": "town_square",
                   "intent": {"kind": "vote", "vote": False, "rule_id": prop["rule_id"]}})
    write_all_events(run_dir, events)
    d = build_digest(load_run(run_dir))
    ids = [a["id"] for a in d["agents"]]
    mine = [v for v in d["votes"] if ids[v["a"]] == prop["proposer_id"] and v["rule"] == prop["rule_id"]]
    assert mine[-1]["yes"] is False
    votes = replay(d, prop["rule_id"], prop["proposer_id"], 10**6)
    assert votes[prop["proposer_id"]] is False
    assert sum(1 for _ in votes) == len(votes)   # one entry per agent


def test_wrong_shaped_decision_rule_vote_records_skipped(tmp_path):
    events = [
        {"type": "tick", "tick": 0, "day": 1, "locations": {"a00": "x"}},
        decision("zz", 0), decision(["a00"], 0),
        {"type": "decision", "agent_id": "a00", "tick": 0, "intent": "oops"},
        {"type": "rule", "event": "proposed", "rule_id": ["x"], "tick": 0},
        {"type": "rule", "event": "proposed", "rule_id": "r1", "tick": 0, "proposer_id": ["a00"],
         "max_take_per_agent_per_day": "lots"},
        {"type": "action", "agent_id": "a00", "tick": 0, "kind": "vote", "ok": True, "intent": {"vote": "yes"},
         "rule_id": "r1"},
        {"type": "action", "agent_id": "a00", "tick": 0, "kind": "vote", "ok": False, "intent": {"vote": True},
         "rule_id": "r1"},
        {"type": "reflection", "agent_id": "zz", "tick": 0, "text": "x"},
    ]
    d = build_digest(load_run(write_events(tmp_path / "r", events)))
    assert len(d["decisions"]) == 1 and d["decisions"][0]["kind"] is None and d["decisions"][0]["text"] is None
    assert d["rules"] == [{"t": 0, "event": "proposed", "loc": None, "id": "r1", "resource": None,
                           "cap": None, "proposer": None}]
    assert d["votes"] == [] and d["reflections"] == []


def test_detail_levels_shrink(viz_town_run):
    run = load_run(viz_town_run)
    def size(level):   # the level's own name must not count: mock texts are shorter than 120
        d = build_digest(run, level)
        d["meta"]["detail"] = ""
        return len(json.dumps(d))

    sizes = [size(lvl) for lvl in DETAIL_LEVELS]
    assert sizes == sorted(sizes, reverse=True) and sizes[0] > sizes[2] > sizes[3]
    full = build_digest(run)
    assert full["reflections"] and any(r["thought"] for r in full["decisions"])
    d = build_digest(run, "no_text")
    assert all(u["text"] == "" for c in d["conversations"] for u in c["u"]) and d["reflections"] == []
    assert all(r["thought"] == {} and r["text"] == "" for r in d["decisions"] if r["text"] is not None)
    assert len(d["conversations"]) == len(full["conversations"])
    assert len(d["decisions"]) == len(full["decisions"])
    assert d["mood"] == full["mood"] and d["votes"] == full["votes"] and d["graph"] == full["graph"]
    assert all(isinstance(s["details"], dict) and s["details"] for s in d["shocks"])
    nt = build_digest(run, "no_thoughts")
    assert nt["reflections"] == [] and all(r["thought"] == {} for r in nt["decisions"])
    assert all(r["text"] != "" for r in nt["decisions"] if r["text"] is not None)


def test_nan_becomes_none(tmp_path):
    run_dir = write_events(
        tmp_path / "r",
        [{"type": "tick", "tick": 0, "day": 1, "locations": {"a00": "x"}}, decision("a00", 0)],
    )
    lines = [
        {"type": "measure", "instrument": "esm_affect", "agent_id": "a00", "tick": 3,
         "scores": {"happiness": float("nan"), "anger": 1}},
        {"type": "measure", "instrument": "esm_affect", "agent_id": "a00", "tick": 4,
         "scores": {"happiness": 5, "anger": 2}},
    ]
    (run_dir / "measures.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    d = build_digest(load_run(run_dir))
    assert d["mood"] == [[4, 0, round(3 / 6, 3)]]
    json.dumps(d, allow_nan=False)


def test_nonfinite_raw_values_everywhere_become_none(tmp_path):
    """In memory: file tokens are corrupt lines (see test_nan_tokens_are_corrupt_lines), but a value
    can still reach the digest non-finite (a RunFiles built by hand), and `_scrub` must catch it."""
    nan, inf = float("nan"), float("inf")
    events = [
        {"type": "run_start", "experiment": "e", "seed": nan, "factor_values": {"x": [inf, -inf]}},
        {"type": "tick", "tick": 0, "day": 1, "time": "Day 1, 07:00", "locations": {"a00": "x"}},
        {"type": "tick", "tick": nan, "day": inf, "locations": {"a00": "x"}},
        decision("a00", 0, amount=nan, cap=inf),
        {"type": "conversation", "id": nan, "tick": inf, "participant_ids": ["a00"],
         "utterances": [{"speaker_id": "a00", "turn": nan, "text": "hi"}]},
        {"type": "shock", "shock_type": "custom", "tick": 1, "day": 1, "targets": ["a00"],
         "details": {"n": nan, "deep": [inf, {"m": -inf}], "text": "t", "effects": [
             {"op": "set_param", "resource": "food", "quantity": nan, "capacity": inf}]}},
        {"type": "rule", "event": "proposed", "rule_id": "r", "tick": inf, "max_take_per_agent_per_day": nan},
    ]
    run = RunFiles(
        run_dir=tmp_path,
        events=events,
        personas=[{"id": "a00", "name": "A", "age": nan}],
        resources=[{"type": "state", "tick": 7, "resource": "food", "quantity": nan, "capacity": inf, "cap": -inf}],
    )
    d = build_digest(run)
    json.dumps(d, allow_nan=False)
    assert d["agents"][0]["age"] is None
    assert d["shocks"][0]["details"]["n"] is None and d["shocks"][0]["details"]["deep"] == [None, {"m": None}]
    assert d["decisions"][0]["amt"] is None and d["decisions"][0]["cap"] is None
    assert clip_details("custom", {"a": float("nan"), "b": [float("-inf")], "c": 1.5}, "full") == {
        "a": None, "b": [None], "c": 1.5}


BAD_TICKS = ["abc", [1], {"a": 1}, float("nan"), float("inf"), -1, True, 2.5, None]


FILE_BAD_TICKS = [b for b in BAD_TICKS if not (isinstance(b, float) and not math.isfinite(b))]   # tokens are corrupt lines


def test_wrong_typed_ticks_skip_records(tmp_path):
    events = [{"type": "tick", "tick": 0, "day": 1, "locations": {"a00": "x"}}]
    for i, bad in enumerate(FILE_BAD_TICKS):
        events += [
            decision("a00", bad),
            {"type": "reflection", "agent_id": "a00", "tick": bad, "text": f"r{i}"},
            {"type": "rule", "event": "proposed", "rule_id": f"r{i}", "tick": bad},
            {"type": "action", "agent_id": "a00", "tick": bad, "kind": "vote", "ok": True, "rule_id": "r",
             "intent": {"vote": True}},
        ]
    events += [decision("a00", 4), {"type": "reflection", "agent_id": "a00", "tick": 4, "text": "ok"}]
    run_dir = write_events(tmp_path / "r", events)
    lines = [{"type": "state", "tick": b, "resource": "food", "quantity": 1} for b in FILE_BAD_TICKS]
    lines += [{"type": "ledger", "tick": b, "resource": "food", "agent_id": "a00", "op": "take", "amount": 1}
              for b in FILE_BAD_TICKS]
    lines += [{"type": "state", "tick": 4, "resource": "food", "quantity": 7, "capacity": None, "cap": None},
              {"type": "ledger", "tick": 4, "resource": "food", "agent_id": "a00", "op": "take", "amount": 2,
               "secret": False}]
    (run_dir / "resources.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    scores = {"happiness": 5, "anger": 1}
    measures = [{"type": "measure", "instrument": "esm_affect", "agent_id": "a00", "tick": b, "scores": scores}
                for b in [*FILE_BAD_TICKS, 4]]
    (run_dir / "measures.jsonl").write_text("".join(json.dumps(x) + "\n" for x in measures))
    run = load_run(run_dir)
    assert len(run.resources) == len(lines) and len(run.measures) == len(measures)   # real lines, not skipped
    d = build_digest(run)
    assert [r["t"] for r in d["decisions"]] == [4]
    assert [r["t"] for r in d["reflections"]] == [4]
    assert d["rules"] == [] and d["votes"] == []
    assert d["mood"] == [[4, 0, round(4 / 6, 3)]]
    assert [(r["name"], r["states"], r["ledger"]) for r in d["resources"]] == [
        ("food", [[4, 7.0, None, None]], [[4, 0, "take", 2.0, False]])]
    json.dumps(d, allow_nan=False)


def test_action_join_uses_validated_tick(tmp_path):
    def act(tick, ok):
        return {"type": "action", "agent_id": "a00", "tick": tick, "kind": "rest", "ok": ok, "reason": "ok"}

    events = [
        {"type": "tick", "tick": 0, "day": 1, "locations": {"a00": "x"}},
        decision("a00", 1), act(True, True),      # True == 1
        decision("a00", 2), act(2.0, True),       # 2.0 == 2
        decision("a00", 3), act(3, True),
        {"type": "parse_failure", "purpose": "intent", "agent_id": "a00", "tick": 4.0},
        decision("a00", 4),
    ]
    d = build_digest(load_run(write_events(tmp_path / "r", events)))
    assert [(r["t"], r["ok"], r["pf"]) for r in d["decisions"]] == [
        (1, None, False), (2, None, False), (3, True, False), (4, None, False)]


def test_deep_details_cut_at_the_marked_depth(tmp_path):
    def nest(n):
        node: object = "leaf"
        for _ in range(n):
            node = {"k": node}
        return node

    def depth_to_leaf(out):
        n = 0
        while isinstance(out, dict):
            out, n = out["k"], n + 1
        return out, n

    def digest_for(n, tmp):
        ev = [{"type": "shock", "shock_type": "custom", "tick": 0, "day": 1, "targets": [], "details": nest(n)}]
        return build_digest(load_run(write_events(tmp, ev)))["shocks"][0]["details"]

    ok = digest_for(31, tmp_path / "a")
    assert depth_to_leaf(ok) == ("leaf", 31)
    cut = digest_for(33, tmp_path / "b")
    leaf, n = depth_to_leaf(cut)
    assert leaf == DEEP_MARKER and n == 32


@pytest.mark.parametrize(("aff", "trust"), [(1e300, 0.5), (-1.5, 0.5), (0.5, 1.01), (0.5, -0.1), (1.0001, 1.0)])
def test_graph_out_of_range_edges_skipped(viz_town_run, tmp_path, aff, trust):
    run_dir = copy_run(viz_town_run, tmp_path)
    path = run_dir / "graph" / "day_01.json"
    snap = json.loads(path.read_text())
    n = len(snap["edges"])
    snap["edges"].append({"source": "a00", "target": "a01", "affinity": aff, "trust": trust, "familiarity": 1})
    snap["edges"].append({"source": "a00", "target": "a01", "affinity": -1.0, "trust": 1.0, "familiarity": 1})
    path.write_text(json.dumps(snap))
    edges = build_digest(load_run(run_dir))["graph"][0]["edges"]
    assert len(edges) == n + 1 and edges[-1][2:4] == [-100, 100]


def test_wrong_typed_ticks_skip_tick_conversation_shock_records(tmp_path):
    events = [{"type": "run_start", "experiment": "e"}]
    for bad in BAD_TICKS:
        events += [
            {"type": "tick", "tick": bad, "day": 1, "time": "Day 1, 07:00", "locations": {"zz": "x"}},
            {"type": "conversation", "id": "c", "tick": bad, "participant_ids": ["a00"], "utterances": []},
            {"type": "shock", "shock_type": "custom", "tick": bad, "day": 1, "targets": [], "details": {}},
        ]
    events += [
        {"type": "tick", "tick": 0, "day": 1, "time": "Day 1, 07:00", "locations": {"a00": "x"}},
        {"type": "tick", "tick": 1, "day": 1, "time": "Day 1, 08:00", "locations": {"a00": "y"}},
        {"type": "conversation", "id": "ok", "tick": 1, "participant_ids": ["a00"], "utterances": []},
        {"type": "shock", "shock_type": "custom", "tick": 1, "day": 1, "targets": [], "details": {}},
        {"type": "run_end", "reason": "completed", "ticks_completed": "many"},
    ]
    d = build_digest(load_run(write_events(tmp_path / "r", events)))
    assert [t["t"] for t in d["ticks"]] == [0, 1] and d["meta"]["n_ticks"] == 2
    assert [a["id"] for a in d["agents"]] == ["a00"]   # a skipped tick record adds no agents
    assert [c["id"] for c in d["conversations"]] == ["ok"] and [c["t"] for c in d["conversations"]] == [1]
    assert [s["t"] for s in d["shocks"]] == [1]
    assert d["meta"]["end"]["ticks_completed"] is None
    json.dumps(d, allow_nan=False)
    every_t = [x["t"] for k in ("ticks", "conversations", "shocks", "decisions", "reflections", "rules", "votes")
               for x in d[k]]
    assert all(isinstance(t, int) and t >= 0 for t in every_t)


def test_nonfinite_ticks_in_memory_skip_records_across_keys(tmp_path):
    nan, inf = float("nan"), float("inf")
    events = [{"type": "tick", "tick": 0, "day": 1, "locations": {"a00": "x"}}]
    for bad in (nan, inf, float("-inf")):
        events += [
            {"type": "tick", "tick": bad, "day": 1, "locations": {"a00": "x"}},
            decision("a00", bad),
            {"type": "reflection", "agent_id": "a00", "tick": bad, "text": "r"},
            {"type": "rule", "event": "proposed", "rule_id": "r", "tick": bad},
            {"type": "conversation", "id": "c", "tick": bad, "participant_ids": [], "utterances": []},
            {"type": "shock", "shock_type": "custom", "tick": bad, "day": 1, "targets": [], "details": {}},
        ]
    run = RunFiles(run_dir=tmp_path, events=events, measures=[
        {"type": "measure", "instrument": "esm_affect", "agent_id": "a00", "tick": nan,
         "scores": {"happiness": 5, "anger": 1}}])
    d = build_digest(run)
    assert [len(d[k]) for k in ("decisions", "reflections", "rules", "conversations", "shocks", "mood")] == [0] * 6
    assert len(d["ticks"]) == 1
    json.dumps(d, allow_nan=False)


# ---- CodeAnt #32 ------------------------------------------------------------------------


def mem_run(tmp_path, shock_effects=(), states=(), config=None, extra_events=(), resources=()):
    """A tiny in-memory run: one agent, ticks 0..30, state rows, custom shock effects at tick 20."""
    events = [{"type": "tick", "tick": i, "day": 1 + i // 8, "locations": {"a00": "x"}} for i in range(31)]
    if shock_effects:
        events.append({"type": "shock", "shock_type": "custom", "tick": 20, "day": 3, "targets": [],
                       "details": {"text": "x", "effects": list(shock_effects)}})
    events += list(extra_events)
    rows = [{"type": "state", "tick": t, "resource": "food", "quantity": q, "capacity": c, "cap": None}
            for t, q, c in states]
    return RunFiles(run_dir=tmp_path, events=events, resources=rows + list(resources), config=config)


def stock(d, name="food"):
    return next(r for r in d["resources"] if r["id"] == name)["shock_stock"]


def test_resources_keyed_by_full_name_not_clipped_label(tmp_path):
    a, b = "R" * 80 + "-alpha", "R" * 80 + "-beta"
    rows = [
        {"type": "state", "tick": 7, "resource": a, "quantity": 1, "capacity": None, "cap": None, "scope": "town"},
        {"type": "state", "tick": 7, "resource": b, "quantity": 2, "capacity": None, "cap": None, "scope": "group",
         "scope_id": "g1"},
        {"type": "ledger", "tick": 3, "resource": b, "agent_id": "a00", "op": "take", "amount": 4},
    ]
    config = {"resources": [{"name": a, "quantity": 10}, {"name": b, "quantity": 20}]}
    d = build_digest(mem_run(tmp_path, resources=rows, config=config))
    by_id = {r["id"]: r for r in d["resources"]}
    assert set(by_id) == {a, b} and len(d["resources"]) == 2
    assert by_id[a]["states"] == [[7, 1.0, None, None]] and by_id[a]["ledger"] == [] and by_id[a]["initial"] == 10
    assert by_id[b]["states"] == [[7, 2.0, None, None]] and len(by_id[b]["ledger"]) == 1
    assert by_id[b]["scope"] == "group" and by_id[b]["initial"] == 20
    assert by_id[a]["name"] == by_id[b]["name"] == "R" * 80 + "…"   # the display label is clipped
    # control: short names are unchanged
    d = build_digest(mem_run(tmp_path, states=[(7, 1, None)]))
    assert d["resources"][0]["id"] == d["resources"][0]["name"] == "food"


def test_same_tick_effects_apply_in_order(tmp_path):
    # sim/shocks.py:363-366 applies effects in list order; world/resources.py:184-185 clamps after each
    eff = [{"op": "set_param", "resource": "food", "quantity": 80},
           {"op": "set_param", "resource": "food", "quantity": 20},
           {"op": "set_param", "resource": "food", "capacity": 50}]
    d = build_digest(mem_run(tmp_path, eff, states=[(7, 100, 150)]))
    assert stock(d) == [[20, 80.0, False], [20, 20.0, False]]       # 20 <= 50: no clamp
    # control: stock 80 then capacity 50 does clamp
    d = build_digest(mem_run(tmp_path, [eff[0], eff[2]], states=[(7, 100, 150)]))
    assert stock(d) == [[20, 80.0, False], [20, 50.0, True]]


def test_state_row_at_the_shock_tick_is_after_the_shock(tmp_path):
    # shocks run at the start of the tick (sim/game_master.py:146-148), states at its end (:660-663)
    eff = [{"op": "set_param", "resource": "food", "capacity": 10}]
    d = build_digest(mem_run(tmp_path, eff, states=[(7, 100, 150), (20, 5, 10)]))
    assert stock(d) == [[20, 10.0, True]]                            # the clamp uses the tick-7 stock
    d = build_digest(mem_run(tmp_path, eff, states=[(20, 100, 10)]))
    assert stock(d) == []                                            # only a later state: nothing to clamp


def test_custom_quantity_is_clamped_to_effective_capacity(tmp_path):
    # world/resources.py:184-185: after setting, quantity is clamped to the capacity in force
    def q(**kw):
        return [{"op": "set_param", "resource": "food", **kw}]

    run = lambda eff, **kw: stock(build_digest(mem_run(tmp_path, eff, **kw)))
    assert run(q(quantity=500), states=[(7, 100, 150)]) == [[20, 150.0, True]]    # existing capacity
    assert run(q(quantity=100), states=[(7, 100, 150)]) == [[20, 100.0, False]]   # control: fits
    assert run(q(quantity=100, capacity=40), states=[(7, 100, 150)]) == [[20, 40.0, True]]   # own capacity
    assert run(q(quantity=500), states=[(7, 100, None)]) == [[20, 500.0, False]]  # unbounded
    assert run(q(quantity=500), config={"resources": [{"name": "food", "capacity": 200}]}) == [[20, 200.0, True]]
    assert run(q(quantity=500)) == [[20, 500.0, False]]                           # no capacity known: as logged
    # an earlier capacity effect is the capacity in force for a later one
    eff = q(capacity=60) + q(quantity=90)
    assert run(eff, states=[(7, 100, 150)]) == [[20, 60.0, True], [20, 60.0, True]]


def test_huge_ints_become_none_but_large_finite_ones_stay(tmp_path):
    big, ok = 10**400, 10**300
    events = [{"type": "run_start", "seed": big, "factor_values": {"a": [big, ok]}},
              {"type": "tick", "tick": 0, "day": 1, "locations": {"a00": "x"}},
              {"type": "shock", "shock_type": "custom", "tick": 0, "day": 1, "targets": [],
               "details": {"n": big, "m": ok, "l": [big]}}]
    run = RunFiles(run_dir=tmp_path, events=events, personas=[{"id": "a00", "name": "A", "age": big}])
    d = build_digest(run)
    assert d["agents"][0]["age"] is None and d["meta"]["seed"] is None
    assert d["meta"]["factor_values"] == {"a": [None, ok]}
    assert d["shocks"][0]["details"] == {"n": None, "m": ok, "l": [None]}
    assert clip_details("custom", {"n": big, "m": ok}, "full") == {"n": None, "m": ok}
    assert float(json.loads(json.dumps(d))["agents"][0]["age"] or 0) == 0   # JSON.parse would give Infinity
