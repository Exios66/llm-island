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
