"""Town map: named locations."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

LocationKind = Literal["home", "workplace", "civic", "commercial", "group_venue"]


class Location(BaseModel):
    id: str
    name: str
    kind: LocationKind
    capacity: int | None = None
    description: str = ""


class TownMap:
    def __init__(self, locations: dict[str, Location] | None = None):
        self.locations: dict[str, Location] = dict(locations or {})

    def get(self, id: str) -> Location:
        return self.locations[id]

    def __contains__(self, id: str) -> bool:
        return id in self.locations

    def ids_of_kind(self, kind: str) -> list[str]:
        return [i for i, loc in self.locations.items() if loc.kind == kind]

    def add(self, loc: Location) -> None:
        self.locations[loc.id] = loc


def default_island_map() -> TownMap:
    town = TownMap()
    for id, name, kind, desc in [
        ("town_square", "Town Square", "civic", "The open heart of the town."),
        ("community_centre", "Community Centre", "civic", "A hall for meetings and events."),
        ("clinic", "Clinic", "civic", "The island's health clinic."),
        ("place_of_worship", "Place of Worship", "civic", "A quiet place for reflection."),
        ("park", "Park", "civic", "Green space with benches and gardens."),
        ("cafe", "Cafe", "commercial", "A small cafe where people linger."),
        ("market", "Market", "commercial", "The island's market."),
    ]:
        town.add(Location(id=id, name=name, kind=kind, description=desc))
    return town
