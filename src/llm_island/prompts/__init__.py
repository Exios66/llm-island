"""Prompt templates: `render(name, **vars)` over `prompts/<name>.txt`."""

from __future__ import annotations

import threading
from importlib import resources
from string import Template

# `render` runs in worker threads, so the fill is guarded: concurrent first uses of a
# template read the package file once, not once per thread that missed.
_templates: dict[str, Template] = {}
_lock = threading.Lock()


def _read(name: str) -> Template:
    return Template(resources.files(__package__).joinpath(f"{name}.txt").read_text(encoding="utf-8"))


def _template(name: str) -> Template:
    """`prompts/<name>.txt`, read once per process (package data; a Template is not mutated)."""
    cached = _templates.get(name)
    if cached is not None:
        return cached
    with _lock:
        cached = _templates.get(name)
        if cached is None:
            cached = _templates[name] = _read(name)
        return cached


def render(name: str, /, **vars: object) -> str:
    return _template(name).substitute(**vars)
