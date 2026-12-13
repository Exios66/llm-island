"""The audit invariant: the auditor survives a hostile model and cites real evidence."""

from __future__ import annotations

import re

from llm_island.analysis.load import load_run
from llm_island.audit.auditor import audit_run, build_excerpt, excerpt_refs, load_rubric
from llm_island.chaos.invariants.core import (
    RunContext,
    Violation,
    capped,
    invariant,
    not_exercised,
    snippet,
)
from llm_island.chaos.model import ChaosLLM
from llm_island.config import ChaosSettings

# --- audit --------------------------------------------------------------------------------

# The auditor's model: half its replies are injected, malformed or wrongly typed.
AUDIT_CHAOS = ChaosSettings(rate=0.5, modes={"injection": 1, "malformed": 1, "wrong_types": 1})
AUDIT_SAMPLE = 5  # deep-tier scenarios with seed % AUDIT_SAMPLE == 0 are audited (it is slow)
_EVIDENCE_LINE = re.compile(r"\[E(\d+)\] ")
_GAP_LINE = re.compile(r"\[\.\.\. \d+ lines omitted \.\.\.\]")


def audit_selected(ctx: RunContext) -> bool:
    """Whether to audit: every fast scenario (Ruling R6), deep ones by seed, or on request."""
    return (ctx.scenario.tier == "fast" or ctx.scenario.seed % AUDIT_SAMPLE == 0
            or (ctx.only is not None and "audit" in ctx.only))  # fmt: skip


def _excerpt_lines(dset: str, excerpt: str) -> list[str]:
    """Problems with an excerpt's structure: every line is `[E<n>] ...` with n increasing,
    or a gap marker, so text inside the logs can never add an evidence line."""
    out, last = [], 0
    for no, line in enumerate(excerpt.split("\n") if excerpt else [], 1):
        m = _EVIDENCE_LINE.match(line)
        if m and int(m.group(1)) > last:
            last = int(m.group(1))
        elif not _GAP_LINE.fullmatch(line):
            out.append(f"{dset} excerpt line {no} is not a numbered evidence line or a gap "
                       f"marker: {snippet(line)!r}")  # fmt: skip
    return out


@invariant("audit")
def check_audit(ctx: RunContext) -> list[Violation]:
    """The auditor, given a hostile model, returns a report whose citations are real.

    `audit_run` with a `ChaosLLM` (rate 0.5: injection, malformed, wrong_types) returns a
    dict without raising; its dimensions are exactly the rubric's, each OK or INCOMPLETE;
    every citation of an OK dimension is an evidence ref of the excerpt that dimension set
    was shown (rebuilt with `build_excerpt`, checked with `excerpt_refs`); and each excerpt
    is made only of numbered evidence lines and gap markers. Skipped (not exercised) for
    deep scenarios outside the sample, see `audit_selected`.
    """
    if ctx.run_dir is None:
        return not_exercised(ctx, "audit")
    if not audit_selected(ctx):
        return not_exercised(ctx, "audit")
    try:
        report = audit_run(ctx.run_dir, ChaosLLM("audit", ctx.scenario.seed, AUDIT_CHAOS))
    except Exception as e:  # noqa: BLE001 - the invariant is that it does not raise
        return [Violation("audit", f"audit_run raised {type(e).__name__}: {snippet(str(e))}")]
    if not isinstance(report, dict) or not isinstance(report.get("dimensions"), dict):
        return [Violation("audit", f"audit_run returned no dimensions mapping: {snippet(repr(report))}")]
    sets = {d["id"]: d["set"] for d in load_rubric()["dimensions"]}
    dims = report["dimensions"]
    found = []
    unknown, absent = sorted(set(map(str, dims)) - set(sets)), sorted(set(sets) - set(dims))
    if unknown:
        found.append(f"dimensions not in the rubric: {snippet(repr(unknown))}")
    if absent:
        found.append(f"rubric dimensions missing from the report: {absent}")
    run = load_run(ctx.run_dir)
    excerpts = {"paper": build_excerpt(run, list(report.get("sampled_agents") or [])),
                "group": build_excerpt(run, None)}  # fmt: skip
    for dset, text in excerpts.items():
        found += _excerpt_lines(dset, text)
    refs = {dset: excerpt_refs(text) for dset, text in excerpts.items()}
    for did in sorted(set(dims) & set(sets)):
        r = dims[did] if isinstance(dims[did], dict) else {}
        status = r.get("status")
        if status == "INCOMPLETE":
            continue
        if status != "OK":
            found.append(f"dimension {did}: status {snippet(repr(status))} is neither OK nor INCOMPLETE")
            continue
        cites = r.get("citations")
        if not isinstance(cites, list) or not cites:
            found.append(f"dimension {did} is OK without citations ({snippet(repr(cites))})")
            continue
        bad = [c for c in cites if not isinstance(c, str) or c not in refs[sets[did]]]
        if bad:
            found.append(f"dimension {did}: cites {snippet(repr(bad))}, not evidence lines of the "
                         f"{sets[did]} excerpt")  # fmt: skip
    return capped("audit", found)
