"""Prompt templates: `render(name, **vars)` over `prompts/<name>.txt`."""

from __future__ import annotations

from importlib import resources
from string import Template


def render(name: str, /, **vars: object) -> str:
    text = resources.files(__package__).joinpath(f"{name}.txt").read_text(encoding="utf-8")
    return Template(text).substitute(**vars)
