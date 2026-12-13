"""Deterministic island layout: building, path and tree positions from `structure.json`.

Pure geometry. Nothing here reads the clock or the global random state; scenery uses a
`random.Random` seeded from the structure's canonical JSON, so the same input always gives
byte-identical output. Wrong-shaped structure entries are skipped, never invented.
"""
from __future__ import annotations

import json
import math
import random
import zlib
from collections.abc import Iterable

from llm_island.world.map import default_island_map

KIND_ORDER = ("civic", "commercial", "workplace", "group_venue")
FOOTPRINT = {  # (w along the facade, d along the radial)
    "home": (4, 4),
    "workplace": (7, 5),
    "civic": (6, 6),
    "commercial": (5, 5),
    "group_venue": (6, 6),
}
SQUARE_SIZE = 8
NAME_MAX = 80  # the one cap for names and ids, in code points before the `…`; digest.py imports it
TREE_CLEARANCE_BUILDING = 4.0
TREE_CLEARANCE_PATH = 2.0
GAP_DEPTH = 5  # how far past the inner ring a home path runs along the gap line


def _r(v: float) -> int | float:
    """An int, or a float rounded to 2 decimals (and never `-0.0`)."""
    v = round(float(v), 2) + 0.0
    return int(v) if v == int(v) else v


def clip(text: object, limit: int) -> str:
    """Clip to `limit` code points, ending in an ellipsis. `limit == 0` omits (returns "").

    The one clip of the viewer (digest.py imports it): names and ids at NAME_MAX, free text at
    its detail level's limit."""
    if text is None or limit <= 0:
        return ""
    s = text if isinstance(text, str) else str(text)
    return s if len(s) <= limit else s[:limit] + "…"


def _id(x: str) -> str:
    """A location id as the digest holds it: clipped like a name, so long ids still match."""
    return clip(x, NAME_MAX)


def _name(x: object, fallback: str) -> str:
    if not isinstance(x, str) or x == "":
        x = fallback
    return clip(x, NAME_MAX)


def _dicts(x: object) -> list[dict]:
    return [e for e in x if isinstance(e, dict)] if isinstance(x, list) else []


def _polar(radius: float, degrees: float) -> tuple[float, float]:
    a = math.radians(degrees)
    return radius * math.cos(a), radius * math.sin(a)


def _box(loc: dict) -> tuple[float, float, float, float, float]:
    """(x, z, angle in radians, w, d) of a placed location."""
    return loc["x"], loc["z"], math.radians(loc["angle"]), loc["w"], loc["d"]


def _box_distance(px: float, pz: float, box: tuple[float, float, float, float, float]) -> float:
    """Distance from a point to an oriented footprint box (0 inside)."""
    x, z, a, w, d = box
    dx, dz = px - x, pz - z
    radial = dx * math.cos(a) + dz * math.sin(a)
    tangent = -dx * math.sin(a) + dz * math.cos(a)
    return math.hypot(max(abs(tangent) - w / 2, 0.0), max(abs(radial) - d / 2, 0.0))


def _segment_distance(px: float, pz: float, a: list, b: list) -> float:
    ax, az, bx, bz = a[0], a[1], b[0], b[1]
    vx, vz = bx - ax, bz - az
    n = vx * vx + vz * vz
    t = 0.0 if n == 0 else max(0.0, min(1.0, ((px - ax) * vx + (pz - az) * vz) / n))
    return math.hypot(px - (ax + t * vx), pz - (az + t * vz))


def _square_edge(toward_x: float, toward_z: float) -> list:
    """Where the ray from the origin to a point leaves the square."""
    half = SQUARE_SIZE / 2
    m = max(abs(toward_x), abs(toward_z))
    s = half / m if m else 0.0
    return [_r(toward_x * s), _r(toward_z * s)]


def _place(entries: list[tuple[str, str, str]], ring_radius: float, step_offset: float, step: float) -> dict:
    out = {}
    for i, (lid, name, kind) in enumerate(entries):
        angle = _r((step_offset + step * i) % 360)
        x, z = _polar(ring_radius, angle)
        w, d = FOOTPRINT[kind]
        a = math.radians(angle)
        door_x, door_z = x - math.cos(a) * d / 2, z - math.sin(a) * d / 2
        out[_id(lid)] = {
            "name": name,
            "kind": kind,
            "x": _r(x),
            "z": _r(z),
            "angle": angle,
            "w": w,
            "d": d,
            "door": [_r(door_x), _r(door_z)],
        }
    return out


def build_layout(structure: dict | None, resources: list[dict], extra_location_ids: Iterable[str]) -> dict:
    structure = structure if isinstance(structure, dict) else {}
    households = [h for h in _dicts(structure.get("households")) if isinstance(h.get("home_id"), str)]
    workplaces = [w for w in _dicts(structure.get("workplaces")) if isinstance(w.get("location_id"), str)]
    groups = _dicts(structure.get("groups"))
    venues = {g["venue_id"] for g in groups if isinstance(g.get("venue_id"), str)}

    # id -> (name, kind). The map wins over a workplace that reuses a map id.
    base: dict[str, tuple[str, str]] = {
        lid: (_name(loc.name, lid), loc.kind) for lid, loc in default_island_map().locations.items()
    }
    for w in sorted(workplaces, key=lambda w: w["location_id"]):
        base.setdefault(w["location_id"], (_name(w.get("name"), w["location_id"]), "workplace"))

    homes: dict[str, str] = {}  # home id -> name
    for h in sorted(households, key=lambda h: (str(h.get("id")), h["home_id"])):
        hid = h["home_id"]
        if hid in base or hid in homes:
            continue
        label = h["id"] if isinstance(h.get("id"), str) else hid
        homes[hid] = _name(f"Home {label}", hid)

    for v in sorted(venues):
        if v in homes:
            name = homes.pop(v)
            base[v] = (name, "group_venue")
        elif v in base:
            base[v] = (base[v][0], "group_venue")
        else:
            base[v] = (_name(v, v), "group_venue")

    inner = sorted(
        ((lid, name, kind) for lid, (name, kind) in base.items()),
        key=lambda e: (KIND_ORDER.index(e[2]), e[0]),
    )
    known = {_id(x) for x in (*base, *homes)}
    extras = sorted({_id(x) for x in extra_location_ids if isinstance(x, str)} - known)
    ring = [(hid, name, "home") for hid, name in homes.items()] + [(x, _name(x, x), "home") for x in extras]

    n_inner = len(inner)
    inner_r = max(16, math.ceil(n_inner * 10 / (2 * math.pi)))
    home_r = max(30, inner_r + 12, math.ceil(len(ring) * 7 / (2 * math.pi)))
    radius = home_r + 10

    locations = _place(inner, inner_r, 0.0, 360 / n_inner)
    locations.update(_place(ring, home_r, 180 / n_inner, 360 / len(ring) if ring else 0.0))

    paths = []
    gap_step = 360 / n_inner
    for loc in locations.values():
        door = loc["door"]
        if loc["kind"] != "home":
            paths.append([_square_edge(*door), list(door)])
            continue
        gap = (round(loc["angle"] / gap_step - 0.5) + 0.5) * gap_step  # centre of the nearest gap
        near, far = _polar(inner_r, gap), _polar(inner_r + GAP_DEPTH, gap)
        paths.append([_square_edge(*near), [_r(near[0]), _r(near[1])], [_r(far[0]), _r(far[1])], list(door)])
    paths.sort(key=lambda p: json.dumps(p))

    trees = _trees(structure, locations, paths, radius)
    return {
        "square": {"x": 0, "z": 0, "size": SQUARE_SIZE},
        "radius": radius,
        "locations": locations,
        "paths": paths,
        "trees": trees,
        "anchors": _anchors(structure, resources, locations),
    }


def _trees(structure: dict, locations: dict, paths: list, radius: int) -> list:
    seed = zlib.crc32(json.dumps(structure, sort_keys=True, default=str).encode("utf-8"))
    rng = random.Random(seed)
    boxes = [_box(loc) for loc in locations.values()]
    segments = [(p[i], p[i + 1]) for p in paths for i in range(len(p) - 1)]
    target = 3 * len(locations)
    limit = radius - 3
    found: set[tuple[int, int]] = set()
    for _ in range(50 * target):
        if len(found) >= target:
            break
        rr, th = math.sqrt(rng.random()) * limit, rng.random() * 2 * math.pi
        x, z = round(rr * math.cos(th)), round(rr * math.sin(th))
        if (x, z) in found or x * x + z * z > limit * limit or max(abs(x), abs(z)) <= SQUARE_SIZE / 2:
            continue
        if any(_box_distance(x, z, b) < TREE_CLEARANCE_BUILDING for b in boxes):
            continue
        if any(_segment_distance(x, z, a, b) < TREE_CLEARANCE_PATH for a, b in segments):
            continue
        found.add((x, z))
    return [list(t) for t in sorted(found)]


def _anchors(structure: dict, resources: list[dict], locations: dict) -> dict:
    """Resource id -> the location its stock is drawn at (`town_square` when unresolvable)."""
    # Scope ids and location ids clipped as the digest clips them (resource scope ids, locations).
    homes = {_id(h["id"]): _id(h["home_id"]) for h in _dicts(structure.get("households"))
             if isinstance(h.get("id"), str) and isinstance(h.get("home_id"), str)}
    works = {_id(w["id"]): _id(w["location_id"]) for w in _dicts(structure.get("workplaces"))
             if isinstance(w.get("id"), str) and isinstance(w.get("location_id"), str)}
    venue = {_id(g["id"]): _id(g["venue_id"]) for g in _dicts(structure.get("groups"))
             if isinstance(g.get("id"), str) and isinstance(g.get("venue_id"), str)}
    table = {"household": homes, "workplace": works, "group": venue}
    out = {}
    for r in _dicts(resources):
        name = r.get("id")  # the full resource name; `name` is the clipped display label
        if not isinstance(name, str):
            continue
        scope, sid = r.get("scope"), r.get("scope_id")
        if scope == "town":
            target = "market" if "market" in locations else "town_square"
        elif isinstance(scope, str) and isinstance(sid, str):
            target = table.get(scope, {}).get(_id(sid))
        else:
            target = None
        out[name] = target if target in locations else "town_square"
    return out
