"""The analysis invariant: run summaries complete and hold only finite numbers."""

from __future__ import annotations

import math
import numbers

from llm_island.analysis.summary import summarize_run
from llm_island.chaos.invariants.core import (
    RunContext,
    Violation,
    capped,
    invariant,
    not_exercised,
    snippet,
)

# --- analysis -----------------------------------------------------------------------------


def non_finite(node, path: str = "summary"):
    """Paths of the non-finite real numbers in a nested dict/list structure."""
    if isinstance(node, dict):
        for k in sorted(node, key=str):
            yield from non_finite(node[k], f"{path}.{k}")
    elif isinstance(node, (list, tuple)):
        for i, x in enumerate(node):
            yield from non_finite(x, f"{path}[{i}]")
    elif (isinstance(node, numbers.Real) and not isinstance(node, numbers.Integral)
          and not math.isfinite(node)):  # fmt: skip
        yield f"{path} = {node!r}"


@invariant("analysis")
def check_analysis(ctx: RunContext) -> list[Violation]:
    """`summarize_run` completes on the run directory and every number it returns is finite
    (or null)."""
    if ctx.run_dir is None:
        return not_exercised(ctx, "analysis")
    try:
        summary = summarize_run(ctx.run_dir)
    except Exception as e:  # noqa: BLE001 - the invariant is that it does not raise
        return [Violation("analysis", f"summarize_run raised {type(e).__name__}: {snippet(str(e))}")]
    return capped("analysis", [f"non-finite number {p}" for p in non_finite(summary)])
