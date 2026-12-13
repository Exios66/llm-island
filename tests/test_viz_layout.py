"""Deterministic island layout."""

import itertools
import json
import math
import random

from llm_island.viz.digest import build_digest, load_run
from llm_island.viz.layout import build_layout

RESOURCES = [
    {"id": "food", "name": "food", "scope": "town", "scope_id": None},
    {"id": "club_fund", "name": "club_fund", "scope": "group", "scope_id": "g00"},
]


def structure_of(run_dir):
    return json.loads((run_dir / "structure.json").read_text())


def reference_layout(run_dir):
    d = build_digest(load_run(run_dir))
    return d["layout"], d


def shuffled(x, rng):
    """Same JSON value with every dict's key order shuffled (lists keep their order)."""
    if isinstance(x, dict):
        keys = list(x)
        rng.shuffle(keys)
        return {k: shuffled(x[k], rng) for k in keys}
    if isinstance(x, list):
        return [shuffled(v, rng) for v in x]
    return x


def synthetic(n_households=60, n_workplaces=6):
    return {
        "households": [{"id": f"h{i:02d}", "home_id": f"home_h{i:02d}", "member_ids": []} for i in range(n_households)],
        "workplaces": [
            {"id": f"w{i:02d}", "name": f"Work {i}", "location_id": f"work_w{i:02d}", "member_ids": []}
            for i in range(n_workplaces)
        ],
        "groups": [{"id": "g00", "venue_id": "park"}],
    }


def corners(loc):
    a = math.radians(loc["angle"])
    u, t = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    return [
        (loc["x"] + sx * loc["w"] / 2 * t[0] + sz * loc["d"] / 2 * u[0],
         loc["z"] + sx * loc["w"] / 2 * t[1] + sz * loc["d"] / 2 * u[1])
        for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]


def axes(loc):
    a = math.radians(loc["angle"])
    return [(math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))]


def boxes_intersect(p, q):
    for ax in axes(p) + axes(q):
        pp = [c[0] * ax[0] + c[1] * ax[1] for c in corners(p)]
        qq = [c[0] * ax[0] + c[1] * ax[1] for c in corners(q)]
        if max(pp) <= min(qq) or max(qq) <= min(pp):
            return False
    return True


def to_local(loc, x, z):
    a = math.radians(loc["angle"])
    dx, dz = x - loc["x"], z - loc["z"]
    return dx * -math.sin(a) + dz * math.cos(a), dx * math.cos(a) + dz * math.sin(a)  # (tangent, radial)


def point_box_distance(loc, x, z):
    t, r = to_local(loc, x, z)
    return math.hypot(max(abs(t) - loc["w"] / 2, 0), max(abs(r) - loc["d"] / 2, 0))


def segment_hits_box(loc, a, b):
    """Liang-Barsky clip of segment a-b against the box in its local frame."""
    (t0, r0), (t1, r1) = to_local(loc, *a), to_local(loc, *b)
    lo, hi = 0.0, 1.0
    for p0, dp, half in ((t0, t1 - t0, loc["w"] / 2), (r0, r1 - r0, loc["d"] / 2)):
        if abs(dp) < 1e-12:
            if abs(p0) >= half:
                return False
            continue
        s1, s2 = (-half - p0) / dp, (half - p0) / dp
        lo, hi = max(lo, min(s1, s2)), min(hi, max(s1, s2))
        if lo >= hi:
            return False
    return True


def seg_distance(px, pz, a, b):
    vx, vz = b[0] - a[0], b[1] - a[1]
    n = vx * vx + vz * vz
    t = 0 if n == 0 else max(0, min(1, ((px - a[0]) * vx + (pz - a[1]) * vz) / n))
    return math.hypot(px - (a[0] + t * vx), pz - (a[1] + t * vz))


def test_deterministic_and_order_independent(viz_town_run):
    s = structure_of(viz_town_run)
    first = build_layout(s, RESOURCES, ["town_square"])
    again = build_layout(s, RESOURCES, ["town_square"])
    assert json.dumps(first, sort_keys=True) == json.dumps(again, sort_keys=True)
    other = build_layout(shuffled(s, random.Random(3)), RESOURCES, ["town_square"])
    assert json.dumps(first, sort_keys=True) == json.dumps(other, sort_keys=True)
    assert first["trees"] and first["paths"]
    # the control: a different structure gives a different island
    assert build_layout(synthetic(5, 1), RESOURCES, [])["trees"] != first["trees"]


def test_every_logged_location_placed(viz_town_run):
    layout, d = reference_layout(viz_town_run)
    seen = {x for t in d["ticks"] for x in t["loc"]}
    seen |= {c["loc"] for c in d["conversations"]} | {r["loc"] for r in d["rules"]}
    assert len(seen) >= 8 and all(isinstance(x, str) for x in seen)
    assert seen <= set(layout["locations"])
    unknown = build_layout(structure_of(viz_town_run), [], ["lighthouse", None, 5])
    assert unknown["locations"]["lighthouse"]["kind"] == "home"
    assert unknown["locations"]["lighthouse"]["name"] == "lighthouse"
    assert None not in unknown["locations"] and 5 not in unknown["locations"]


def test_rings(viz_town_run):
    layout, _ = reference_layout(viz_town_run)
    locs = layout["locations"]
    homes = {k: v for k, v in locs.items() if v["kind"] == "home"}
    others = {k: v for k, v in locs.items() if v["kind"] != "home"}
    assert len(homes) == 6 and len(others) == 9
    assert min(math.hypot(v["x"], v["z"]) for v in homes.values()) > max(
        math.hypot(v["x"], v["z"]) for v in others.values()
    )
    angles = [homes[f"home_h{i:02d}"]["angle"] for i in range(6)]
    assert angles == sorted(set(angles)) and len(angles) == 6
    assert all(0 <= v["angle"] < 360 for v in locs.values())
    assert layout["radius"] > max(math.hypot(v["x"], v["z"]) for v in homes.values())
    # inner ring starts at 0 degrees, homes sit half an inner step later
    assert min(v["angle"] for v in others.values()) == 0
    assert angles[0] == round(180 / 9, 2)


def test_group_venues_rekinded(viz_town_run):
    layout, _ = reference_layout(viz_town_run)
    locs = layout["locations"]
    assert locs["park"]["kind"] == "group_venue" and locs["community_centre"]["kind"] == "group_venue"
    assert locs["clinic"]["kind"] == "civic" and locs["market"]["kind"] == "commercial"
    assert locs["work_w00"]["kind"] == "workplace" and locs["work_w00"]["name"] == "Harbour"
    assert locs["home_h00"]["kind"] == "home" and locs["home_h00"]["name"] == "Home h00"
    assert {v["kind"] for v in locs.values()} == {"home", "workplace", "civic", "commercial", "group_venue"}


def test_no_overlaps_many_households():
    layout = build_layout(synthetic(), [], [])
    locs = list(layout["locations"].values())
    assert len(locs) == 60 + 6 + 7
    assert boxes_intersect(locs[0], locs[0])  # the helper does detect overlap
    clashes = [(p["name"], q["name"]) for i, p in enumerate(locs) for q in locs[i + 1:] if boxes_intersect(p, q)]
    assert clashes == []


def test_trees_clear_of_buildings_and_paths(viz_town_run):
    layout, _ = reference_layout(viz_town_run)
    assert len(layout["trees"]) == 3 * len(layout["locations"])
    assert layout["trees"] == sorted(layout["trees"])
    for x, z in layout["trees"]:
        assert isinstance(x, int) and isinstance(z, int)
        assert max(abs(x), abs(z)) > layout["square"]["size"] / 2
        assert math.hypot(x, z) <= layout["radius"] - 3
        for loc in layout["locations"].values():
            assert point_box_distance(loc, x, z) >= 4 - 1e-9, (x, z, loc["name"])
        for path in layout["paths"]:
            for a, b in itertools.pairwise(path):
                assert seg_distance(x, z, a, b) >= 2 - 1e-9, (x, z)


def check_paths(layout):
    locs = layout["locations"]
    assert len(layout["paths"]) == len(locs)
    assert layout["paths"] == sorted(layout["paths"], key=json.dumps)
    owners = {tuple(loc["door"]): k for k, loc in locs.items()}
    assert len(owners) == len(locs)
    for path in layout["paths"]:
        assert len(path) >= 2
        owner = owners[tuple(path[-1])]
        assert max(abs(path[0][0]), abs(path[0][1])) == layout["square"]["size"] / 2  # starts on the square edge
        for a, b in itertools.pairwise(path):
            for k, loc in locs.items():
                if k != owner:
                    assert not segment_hits_box(loc, a, b), (owner, k)
    return owners


def test_paths_do_not_cross_other_buildings(viz_town_run):
    layout, _ = reference_layout(viz_town_run)
    check_paths(layout)
    check_paths(build_layout(synthetic(), [], []))
    # the checker can fail: a path straight through a building is caught
    loc = next(iter(layout["locations"].values()))
    assert segment_hits_box(loc, [loc["x"] - 20, loc["z"]], [loc["x"] + 20, loc["z"]])


def test_door_faces_square(viz_town_run):
    layout, _ = reference_layout(viz_town_run)
    for k, loc in layout["locations"].items():
        a = math.radians(loc["angle"])
        t, u = (-math.sin(a), math.cos(a)), (math.cos(a), math.sin(a))
        mids = [
            (loc["x"] + sx * loc["w"] / 2 * t[0] + sz * loc["d"] / 2 * u[0],
             loc["z"] + sx * loc["w"] / 2 * t[1] + sz * loc["d"] / 2 * u[1])
            for sx, sz in ((-1, 0), (1, 0), (0, -1), (0, 1))
        ]
        nearest = min(mids, key=lambda m: math.hypot(*m))
        assert math.dist(nearest, loc["door"]) < 0.02, k
        dx, dz = loc["door"][0] - loc["x"], loc["door"][1] - loc["z"]
        assert dx * -math.cos(a) + dz * -math.sin(a) > 0, k


def test_anchors(viz_town_run):
    layout, _ = reference_layout(viz_town_run)
    assert layout["anchors"] == {"club_fund": "park", "food": "market"}
    s = {"households": [{"id": "h1", "home_id": "home_h1"}], "workplaces": [{"id": "w1", "location_id": "work_w1"}],
         "groups": [{"id": "g1", "venue_id": "clinic"}]}
    res = [
        {"id": "a", "name": "a", "scope": "household", "scope_id": "h1"},
        {"id": "b", "name": "b", "scope": "workplace", "scope_id": "w1"},
        {"id": "c", "name": "c", "scope": "group", "scope_id": "g1"},
        {"id": "d", "name": "d", "scope": "group", "scope_id": "nope"},
        {"id": "e", "name": "e", "scope": "household", "scope_id": ["h1"]},
        {"id": "f", "name": "f", "scope": None, "scope_id": None},
        {"id": ["unhashable"], "name": ["unhashable"], "scope": "town"},
    ]
    assert build_layout(s, res, [])["anchors"] == {
        "a": "home_h1", "b": "work_w1", "c": "clinic", "d": "town_square", "e": "town_square", "f": "town_square",
    }
    # two resources whose names share their first 80 characters keep two anchors, keyed by full id
    long_a, long_b = "x" * 80 + "A", "x" * 80 + "B"
    pair = [
        {"id": long_a, "name": "x" * 80, "scope": "household", "scope_id": "h1"},
        {"id": long_b, "name": "x" * 80, "scope": "group", "scope_id": "g1"},
    ]
    assert build_layout(s, pair, [])["anchors"] == {long_a: "home_h1", long_b: "clinic"}
    assert build_layout(s, [{"name": "only_label", "scope": "town"}], [])["anchors"] == {}
    no_market = build_layout(s, [{"id": "z", "name": "z", "scope": "town"}], [])
    assert no_market["anchors"] == {"z": "market"}


def test_no_structure(tmp_path):
    for s in (None, {}, [], "x"):
        layout = build_layout(s, [], ["town_square"])
        locs = layout["locations"]
        assert sorted(locs) == ["cafe", "clinic", "community_centre", "market", "park", "place_of_worship", "town_square"]
        assert not any(v["kind"] == "home" for v in locs.values())
        assert layout["anchors"] == {} and layout["paths"] and layout["trees"]
        json.dumps(layout, allow_nan=False)


def test_digest_has_layout(viz_town_run):
    run = load_run(viz_town_run)
    d = build_digest(run)
    assert d["layout"]["anchors"]["food"] == "market"
    mine = {"marker": 1}
    assert build_digest(run, "no_text", layout=mine)["layout"] is mine
    assert build_digest(run, "short_text")["layout"] == d["layout"]


def test_wrong_shaped_structure_skipped_valid_kept():
    s = {
        "households": [None, "x", 7, {"id": "h1"}, {"id": "h2", "home_id": ["l"]}, {"id": "hx", "home_id": 5},
                       {"id": "h3", "home_id": "home_h3"}],
        "workplaces": [1, {"location_id": None, "name": "n"}, {"location_id": {"a": 1}}, {"location_id": "work_ok"},
                       {"location_id": "work_noname", "name": 3}],
        "groups": ["g", None, {"venue_id": 5}, {"venue_id": ["a"]}, {"id": "g1"}, {"id": "g2", "venue_id": "park"}],
    }
    layout = build_layout(s, [], [])
    locs = layout["locations"]
    assert "home_h3" in locs and locs["home_h3"]["kind"] == "home"  # control survives
    assert locs["work_ok"]["kind"] == "workplace" and locs["work_noname"]["name"] == "work_noname"
    assert locs["park"]["kind"] == "group_venue"
    assert sorted(k for k, v in locs.items() if v["kind"] == "home") == ["home_h3"]
    assert len([k for k, v in locs.items() if v["kind"] == "workplace"]) == 2
    assert len(locs) == 7 + 2 + 1
    for bad in ("households", "workplaces", "groups"):
        scalar = build_layout({bad: "abc"}, [], [])
        assert len(scalar["locations"]) == 7
    assert build_layout({"households": 3, "workplaces": {"a": 1}}, [], [])["trees"]
    json.dumps(layout, allow_nan=False)


def test_numbers_finite_and_rounded():
    layout = build_layout(synthetic(13, 3), RESOURCES, ["extra_1"])
    json.dumps(layout, allow_nan=False)

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, float):
            assert math.isfinite(x) and x == round(x, 2)

    walk(layout)
    assert layout["locations"]["extra_1"]["kind"] == "home"
    # extras follow the households on the home ring
    assert layout["locations"]["extra_1"]["angle"] > layout["locations"]["home_h12"]["angle"]


def test_layout_finite_with_hostile_numbers(viz_town_run):
    s = structure_of(viz_town_run)
    s["households"][0]["extra"] = float("nan")
    s["groups"][0]["meeting_tick"] = 10**400
    s["workplaces"][0]["workdays"] = [float("inf")]
    layout = build_layout(s, RESOURCES, [])
    json.dumps(layout, allow_nan=False)
    assert build_layout(structure_of(viz_town_run), RESOURCES, [])["locations"].keys() == layout["locations"].keys()
    assert json.dumps(build_digest(load_run(viz_town_run))["layout"], allow_nan=False)


def test_long_names_and_ids_clip_like_the_digest():
    """Names and location ids clip as the digest's clip does: 80 code points, then `…` (one cap,
    one helper). A long scope id still resolves to its clipped home, and a clipped extra id that
    names a known location adds no second building."""
    from llm_island.viz.digest import clip

    home, hid = "h" * 200, "q" * 200
    s = {"households": [{"id": hid, "home_id": home}],
         "workplaces": [{"id": "w1", "location_id": "work_w1", "name": "W" * 200}], "groups": []}
    res = [{"id": "r", "name": "r", "scope": "household", "scope_id": clip(hid, 80)}]  # as the digest logs it
    layout = build_layout(s, res, [clip(home, 80), home])
    locs = layout["locations"]
    assert locs["work_w1"]["name"] == "W" * 80 + "…" == clip("W" * 200, 80)
    assert sorted(k for k in locs if k.startswith("h")) == ["h" * 80 + "…"]
    assert locs["h" * 80 + "…"]["name"] == clip("Home " + hid, 80)
    assert layout["anchors"] == {"r": "h" * 80 + "…"}
