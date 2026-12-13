"""Digest of a run directory: timeline, conversations, shocks."""

import json
import shutil

import pytest

from llm_island.config import ExperimentConfig
from llm_island.sim.runner import run_single
from llm_island.viz.digest import (
    NotARunError,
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


def write_events(path, events):
    path.mkdir(parents=True, exist_ok=True)
    (path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return path


def test_counts_match_logs(viz_town_run):
    run = load_run(viz_town_run)
    d = build_digest(run)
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


def test_positions_equal_tick_events(viz_town_run):
    run = load_run(viz_town_run)
    d = build_digest(run)
    ids = [a["id"] for a in d["agents"]]
    tick_events = [e for e in run.events if e["type"] == "tick"]
    for tk, e in zip(d["ticks"], tick_events, strict=True):
        assert tk["loc"] == [e["locations"].get(i) for i in ids]
    assert d["ticks"][0]["hour"] == 7.0 and d["ticks"][0]["t"] == tick_events[0]["tick"]


def test_tone_joined_by_conversation_and_turn(viz_town_run):
    run = load_run(viz_town_run)
    d = build_digest(run)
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


def test_shock_about_is_cohort(viz_town_run):
    d = build_digest(load_run(viz_town_run))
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


def test_clip_details_recursive_free_text_only():
    jl = clip_details(
        "job_loss",
        {"reason": "R" * 500, "workplaces": {"a01": "w00"}, "not_employed": ["a09"]},
        "full",
    )
    assert jl["reason"] == "R" * 400 + "…"
    assert jl["workplaces"] == {"a01": "w00"} and jl["not_employed"] == ["a09"]
    bt = clip_details("betrayal", {"reason": "insufficient" * 100, "ok": False}, "full")
    assert bt["reason"] == "insufficient" * 100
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


def test_membership_from_structure(viz_town_run):
    run = load_run(viz_town_run)
    d = build_digest(run)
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


@pytest.mark.parametrize("content", [b"\xff\xfe: bad", b"d: 2020-13-45\n", b"a: [unclosed", b"- just\n- a list\n"])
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


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "1" + "0" * 400])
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
    assert node == "…" and depth < 40
    chain: object = "x"
    for _ in range(5000):
        chain = [chain]
    node, depth = clip_details("custom", chain, "full"), 0
    while isinstance(node, list):
        node, depth = node[0], depth + 1
    assert node == "…" and depth < 40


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
