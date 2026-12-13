"""Prompt templates: `render(name, **vars)` over `prompts/<name>.txt`."""

from __future__ import annotations

from functools import cache
from importlib import resources
from string import Template


@cache
def _template(name: str) -> Template:
    """`prompts/<name>.txt`, read once per process (package data; a Template is not mutated)."""
    return Template(resources.files(__package__).joinpath(f"{name}.txt").read_text(encoding="utf-8"))


def render(name: str, /, **vars: object) -> str:
    return _template(name).substitute(**vars)
