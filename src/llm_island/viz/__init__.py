"""3D voxel replay viewer: digest, layout and the self-contained HTML builder."""

from __future__ import annotations

from pathlib import Path

__all__ = ["build_html", "write_html"]


# Imported lazily: `viz.build` imports `viz.digest`, which imports `viz.layout` from this package.
def build_html(run_dir: Path) -> str:
    from llm_island.viz.build import build_html as _build_html

    return _build_html(run_dir)


def write_html(run_dir: Path, out: Path | None = None) -> Path:
    from llm_island.viz.build import write_html as _write_html

    return _write_html(run_dir, out)
