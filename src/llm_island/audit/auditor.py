"""LLM auditor: rubric-scored, evidence-cited assessment of a run's logs."""

from __future__ import annotations

import copy
import html
import json
import re
from functools import cache
from importlib import resources
from pathlib import Path

import numpy as np
import yaml

from llm_island.analysis.load import RunData, load_run, read_jsonl
from llm_island.llm.base import LLMClient, complete_json, cut_off
from llm_island.prompts import render
from llm_island.sim.logging import run_end  # noqa: F401 - re-export

_REF_LINE_RE = re.compile(r"^\[E(\d+)\]", re.MULTILINE)
_REF_RE = re.compile(r"^\[?E(\d+)\]?$")
MIN_PAPER_FOR_COMPOSITE = 6
AUDIT_MAX_TOKENS = 4096  # room for a score, rationale and citations per dimension
# Shock lines are always kept in an excerpt, but a shock's details can hold config text of any
# length: each string value in them is cut to SHOCK_VALUE_CHARS, and each shock line to at most
# SHOCK_LINE_CHARS and to its share of half the excerpt, so the excerpt stays within max_chars.
SHOCK_VALUE_CHARS = 300
SHOCK_LINE_CHARS = 2000
_MIN_SHOCK_LINE = 80  # a shock line is never cut shorter than this, however many shocks there are


@cache
def _parsed_rubric() -> dict:
    """`rubric.yaml`, parsed once per process (package data). Never handed out: see load_rubric."""
    text = resources.files(__package__).joinpath("rubric.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)


def load_rubric() -> dict:
    """The audit rubric: a fresh copy on each call, so a caller may change it freely."""
    return copy.deepcopy(_parsed_rubric())


def band_for(score: float | None) -> str | None:
    if score is None:
        return None
    for b in sorted(load_rubric()["bands"], key=lambda b: -b["min"]):
        if score >= b["min"]:
            return b["name"]
    return None


def _names(run_dir: Path) -> dict[str, str]:
    try:
        return {p["id"]: p["name"] for p in json.loads((run_dir / "personas.json").read_text())}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _intent_desc(ev: dict) -> str:
    intent = ev.get("intent") or {}
    bits = [str(ev.get("kind") or intent.get("kind") or "act")]
    for key in ("target", "resource", "destination", "amount"):
        if ev.get(key) is not None:
            bits.append(f"{key}={ev[key]}")
        elif intent.get(key) is not None:
            bits.append(f"{key}={intent[key]}")
    return " ".join(bits)


def _cut(text: str, limit: int) -> str:
    """`text`, or its start and a visible marker saying how much was cut, within `limit` chars."""
    if len(text) <= limit:
        return text
    keep = limit
    while True:  # the marker's own length depends on how much it reports
        marker = f"...[{len(text) - keep} more chars]"
        if keep + len(marker) <= limit or keep == 0:
            return text[:keep] + marker
        keep = max(limit - len(marker), 0)


def _cut_values(node: object) -> object:
    """A shock's details with every string value cut to SHOCK_VALUE_CHARS."""
    if isinstance(node, str):
        return _cut(node, SHOCK_VALUE_CHARS)
    if isinstance(node, dict):
        return {k: _cut_values(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_cut_values(v) for v in node]
    return node


def _flat(text: object) -> str:
    # Keep lines single-line and make sure log text cannot forge structure markers.
    return " ".join(str(text).split()).replace("## Dimensions", "# Dimensions")


def _lines(run: RunData) -> list[tuple[set[str] | None, int | None, str]]:
    """(agents involved or None for always-kept, day, text) in chronological order."""
    names = _names(run.run_dir)

    def nm(a):
        return names.get(a, a)

    out: list[tuple[set[str] | None, int | None, str]] = []
    for ev in read_jsonl(run.run_dir / "events.jsonl"):
        t = ev.get("type")
        day = ev.get("day") if isinstance(ev.get("day"), int) else None
        when = f"Day {ev.get('day')} tick {ev.get('tick')}"
        if t == "shock":
            tg = ", ".join(nm(a) for a in ev.get("targets") or []) or "nobody"
            out.append((None, day, (f"{when} SHOCK {ev.get('shock_type')} targets=[{tg}] "
                                    f"details={_flat(json.dumps(_cut_values(ev.get('details')), sort_keys=True))}")))
        elif t == "action":
            a = ev["agent_id"]
            intent = ev.get("intent") or {}
            said = _flat(intent.get("text") or "")
            outcome = "ok" if ev.get("ok") else f"refused ({ev.get('reason')})"
            out.append(({a}, day, (f"{when} ACTION {nm(a)} at {ev.get('location_id')}: "
                                   f"{_intent_desc(ev)}; says \"{said}\"; outcome={outcome}")))
        elif t == "conversation":
            ps = set(ev.get("participant_ids") or [])
            for u in ev.get("utterances") or []:
                s = u.get("speaker_id")
                out.append((ps | {s}, day,
                            f"{when} @{ev.get('location_id')} {nm(s)}: {_flat(u.get('text'))}"))
        elif t == "narration":
            out.append((set(ev.get("present") or []), day,
                        f"{when} NARRATION @{ev.get('location_id')}: {_flat(ev.get('text'))}"))
        elif t == "decision":
            tr = ev.get("trace") or {}
            parts = []
            if tr.get("situation_perception"):
                parts.append(f"situation: {_flat(tr['situation_perception'])}")
            if tr.get("self_perception"):
                parts.append(f"self: {_flat(tr['self_perception'])}")
            ap = tr.get("appraisal")
            if isinstance(ap, dict) and ap.get("text"):
                parts.append(f"appraisal({ap.get('emotion')}): {_flat(ap['text'])}")
            if parts:
                a = ev["agent_id"]
                out.append(({a}, day, f"{when} THOUGHT {nm(a)}: " + " | ".join(parts)))
        elif t == "reflection":
            a = ev["agent_id"]
            out.append(({a}, day, f"{when} REFLECTION {nm(a)}: {_flat(ev.get('text'))}"))
    return out


def _spaced_order(lines: list[int]) -> list[int]:
    """`lines` reordered so that every prefix is spread evenly (midpoints of ever finer halves)."""
    out: list[int] = []
    seen: set[int] = set()
    n = len(lines)
    m = 1
    while len(out) < n:
        for j in range(m):
            k = int((j + 0.5) * n / m)
            if k not in seen:
                seen.add(k)
                out.append(lines[k])
        m *= 2
    return out


def _downsample(idx: list[int], days: list[int | None], cost: list[int], budget: int) -> list[int]:
    """Evenly spaced lines of each day, the budget shared equally between days.

    When no evenly spaced pick fits a day's share (one line costs more than the rest), the
    day's lines are tried in spaced order and each one that still fits is kept.
    """
    by_day: dict[int | None, list[int]] = {}
    for i in idx:
        by_day.setdefault(days[i], []).append(i)
    # Cheapest days first, so what they leave unused goes to the days that follow.
    order = sorted(by_day, key=lambda d: (sum(cost[i] for i in by_day[d]), str(d)))
    chosen: list[int] = []
    left = budget
    for k, d in enumerate(order):
        lines = by_day[d]
        share = left // (len(order) - k)
        total = sum(cost[i] for i in lines)
        if total <= share:
            pick = lines
        else:
            m = len(lines) * share // max(total, 1)
            pick = []
            while m > 0:
                pick = [lines[int((j + 0.5) * len(lines) / m)] for j in range(m)]
                if sum(cost[i] for i in pick) <= share:
                    break
                m -= 1
                pick = []
            if not pick:  # no even spacing fits: keep, in spaced order, each line that still fits
                spent = 0
                for i in _spaced_order(lines):
                    if spent + cost[i] <= share:
                        pick.append(i)
                        spent += cost[i]
                pick.sort()
        chosen += pick
        left -= sum(cost[i] for i in pick)
    return chosen


def _select(days: list[int | None], always: list[int], cost: list[int], budget: int) -> set[int]:
    """Shock lines; then the sampled agents' lines within a day of a shock; then the rest,
    downsampled evenly per day. If the shock window alone does not fit, the other days are
    still given up to half of what is left (so the excerpt keeps a before and an after) and
    the window is downsampled into the remainder."""
    chosen = set(always)
    left = max(budget - sum(cost[i] for i in always), 0)
    shock_days = {days[i] for i in always if days[i] is not None}
    near = {d + k for d in shock_days for k in (-1, 0, 1)}
    window = [i for i in range(len(days)) if i not in chosen and days[i] in near]
    rest = [i for i in range(len(days)) if i not in chosen and days[i] not in near]
    if sum(cost[i] for i in window) <= left:
        chosen.update(window)
        left -= sum(cost[i] for i in window)
        chosen.update(_downsample(rest, days, cost, left))
        return chosen
    picked = _downsample(rest, days, cost, left // 2)
    chosen.update(picked)
    chosen.update(_downsample(window, days, cost, left - sum(cost[i] for i in picked)))
    return chosen


def build_excerpt(run: RunData, agent_ids: list[str] | None = None, max_chars: int = 60000) -> str:
    """Numbered evidence lines `[E<n>]` for the auditor, within about `max_chars`.

    Lines involve the sampled `agent_ids` (all agents if None); shock lines are always
    kept, each cut (with a visible marker) to at most SHOCK_LINE_CHARS and to its share of half
    of `max_chars` (but not below _MIN_SHOCK_LINE). When everything does not fit, the sampled agents' lines from a day before to a
    day after each shock come next, and the remaining budget is filled by evenly spaced
    lines of every day (see `_select` for a window too large to keep whole). Numbers are
    those of the full excerpt; gaps are marked.
    """
    keep = set(agent_ids) if agent_ids is not None else None
    picked = [(who, day, _flat(text)) for who, day, text in _lines(run)
              if keep is None or who is None or who & keep]
    numbered = [f"[E{i}] {text}" for i, (_, _, text) in enumerate(picked, 1)]
    always = [i for i, (who, _, _) in enumerate(picked) if who is None]
    if always:
        cap = max(min(SHOCK_LINE_CHARS, max_chars // (2 * len(always))), _MIN_SHOCK_LINE)
        for i in always:
            numbered[i] = _cut(numbered[i], cap)
    cost = [len(x) + 1 for x in numbered]
    if sum(cost) <= max_chars:
        return "\n".join(numbered)
    days = [day for _, day, _ in picked]
    budget = max_chars
    for _ in range(8):  # shrink the budget until the gap markers fit too
        chosen = _select(days, always, cost, budget)
        out: list[str] = []
        gap = 0
        for i, line in enumerate(numbered):
            if i in chosen:
                if gap:
                    out.append(f"[... {gap} lines omitted ...]")
                    gap = 0
                out.append(line)
            else:
                gap += 1
        if gap:
            out.append(f"[... {gap} lines omitted ...]")
        text = "\n".join(out)
        if len(text) <= max_chars or len(chosen) <= len(always):
            return text
        budget -= len(text) - max_chars + 64
    return text


def excerpt_refs(excerpt: str) -> set[str]:
    return {f"E{n}" for n in _REF_LINE_RE.findall(excerpt)}


def _normalise_ref(ref: object) -> str | None:
    m = _REF_RE.match(str(ref).strip())
    return f"E{m.group(1)}" if m else None


def _check(entry: object, valid_refs: set[str]) -> dict:
    if not isinstance(entry, dict):
        return {"status": "INCOMPLETE", "reason": "missing_or_malformed_entry"}
    score = entry.get("score")
    # The range test also rejects NaN and inf, and never converts a huge int to float.
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 100:
        return {"status": "INCOMPLETE", "reason": "invalid_score"}
    cites = entry.get("citations")
    if not isinstance(cites, list) or not cites:
        return {"status": "INCOMPLETE", "reason": "no_citations"}
    norm = [_normalise_ref(c) for c in cites]
    if any(r is None or r not in valid_refs for r in norm):
        return {"status": "INCOMPLETE", "reason": "invalid_citation"}
    return {"status": "OK", "score": float(score), "rationale": str(entry.get("rationale", "")),
            "citations": list(dict.fromkeys(norm))}


# The INCOMPLETE reason of a dimension set whose reply never parsed, by how its last try was cut off.
_STOPPED = {"max_tokens": "stopped_at_max_tokens", "context_window": "stopped_at_context_window"}


class _LastStop:
    """`client`, keeping the stop reason of its last reply (`LLMResponse.stop_reason`)."""

    def __init__(self, client: LLMClient):
        self._client = client
        self.name = client.name
        self.stop_reason: str | None = None

    def complete(self, prompt, **kw):
        resp = self._client.complete(prompt, **kw)
        self.stop_reason = resp.stop_reason
        return resp


def _score_set(client: LLMClient, dims: list[dict], excerpt: str,
               max_tokens: int = AUDIT_MAX_TOKENS) -> dict[str, dict]:  # fmt: skip
    dim_text = "\n".join(
        f"- {d['id']}: {d['name']}. {d['description']} "
        f"Anchors: 0 = {d['anchors'][0]} 50 = {d['anchors'][50]} 100 = {d['anchors'][100]}"
        for d in dims)
    prompt = render("audit", excerpt=excerpt, dimensions=dim_text)
    last = _LastStop(client)
    resp = complete_json(last, prompt, purpose="audit", required=("scores",),
                         max_tokens=max_tokens)  # fmt: skip
    if resp is None:  # its last try stopped at max_tokens or the context window: that is why, likely enough
        why = _STOPPED.get(cut_off(last.stop_reason), "parse_failure")
        return {d["id"]: {"status": "INCOMPLETE", "reason": why} for d in dims}
    scores = resp["scores"] if isinstance(resp["scores"], dict) else {}
    valid = excerpt_refs(excerpt)
    return {d["id"]: _check(scores.get(d["id"]), valid) for d in dims}


def audit_run(run_dir: str | Path, client: LLMClient, *, sample_agents: int = 10,
              seed: int = 0, max_tokens: int = AUDIT_MAX_TOKENS, run: RunData | None = None) -> dict:
    """Score the run's logs; `max_tokens` is the output limit of each scoring call. `run` is the
    run's logs already read (`load_run(run_dir)`), if the caller read them first."""
    run_dir = Path(run_dir)
    if sample_agents < 1:
        raise ValueError("sample_agents must be >= 1")
    if run is None:
        run = load_run(run_dir)
    agents = list(run.agents)
    if len(agents) > sample_agents:
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(agents), size=sample_agents, replace=False))
        agents = [agents[i] for i in idx]
    # Paper dimensions are about the sampled agents; group dimensions about the whole town.
    excerpts = {"paper": build_excerpt(run, agents), "group": build_excerpt(run, None)}
    rubric = load_rubric()
    results: dict[str, dict] = {}
    for dset in ("paper", "group"):
        results.update(_score_set(client, [d for d in rubric["dimensions"] if d["set"] == dset],
                                  excerpts[dset], max_tokens))
    paper_ids = [d["id"] for d in rubric["dimensions"] if d["set"] == "paper"]
    ok = [results[i]["score"] for i in paper_ids if results[i]["status"] == "OK"]
    composite = float(np.mean(ok)) if len(ok) >= MIN_PAPER_FOR_COMPOSITE else None
    report = {
        "run_dir": str(run_dir),
        "sampled_agents": agents,
        "dimensions": results,
        "paper_composite": composite,
        "band": band_for(composite),
        "n_incomplete": sum(1 for r in results.values() if r["status"] != "OK"),
    }
    out = run_dir / "audit"
    out.mkdir(exist_ok=True)
    # Scores are range-checked (`_check`), so a non-finite number here is a bug: fail, not write it.
    (out / "report.json").write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    (out / "report.md").write_text(_markdown(report, rubric, excerpts))
    return report


_MD_LINK_CHARS = re.compile(r"([\\\[\]()!])")


def _md(text: object) -> str:
    """Log text and model output as inert Markdown text, shown and not rendered.

    HTML is escaped, and so are the characters of Markdown links and images (`[`, `]`, `(`,
    `)`, `!`, and the backslash itself, so text cannot undo an escape), so a quoted
    `![x](https://...)` neither fetches an image nor becomes a link.
    """
    return _MD_LINK_CHARS.sub(r"\\\1", html.escape(str(text), quote=False))


def _md_code(text: object) -> str:
    """Text as one inert Markdown code span: backticks (which would close the span) become `'`,
    line breaks become spaces, and HTML is escaped as everywhere else in the report."""
    flat = re.sub(r"[\r\n]+", " ", str(text)).replace("`", "'")
    return f"`{html.escape(flat, quote=False)}`"


def _markdown(report: dict, rubric: dict, excerpts: dict[str, str]) -> str:
    """`excerpts` maps a dimension set to the excerpt its citations refer to.

    Excerpt lines, rationales and reasons are untrusted (agent and model text), and so are agent
    ids (any planted string) and the run path. They go through `_md` (the run path through
    `_md_code`): a Markdown viewer must not render a tag, link or image that an agent, the
    auditor or a config wrote.
    """
    by_ref = {dset: {m.group(1): m.group(0) for m in
                     re.finditer(r"^\[(E\d+)\] .*$", ex, flags=re.MULTILINE)}
              for dset, ex in excerpts.items()}
    comp = report["paper_composite"]
    lines = ["# Audit report", "", f"Run: {_md_code(report['run_dir'])}",
             f"Sampled agents: {', '.join(_md(a) for a in report['sampled_agents'])}",
             (f"Paper composite: {'n/a' if comp is None else f'{comp:.1f}'} "
              f"(band: {report['band'] or 'n/a'})"),
             f"Incomplete dimensions: {report['n_incomplete']}", "",
             "| Dimension | Set | Score | Status |", "|---|---|---|---|"]
    for d in rubric["dimensions"]:
        r = report["dimensions"][d["id"]]
        score = f"{r['score']:.0f}" if r["status"] == "OK" else "-"
        status = "OK" if r["status"] == "OK" else f"INCOMPLETE ({_md(r['reason'])})"
        lines.append(f"| {d['name']} | {d['set']} | {score} | {status} |")
    lines += ["", "## Evidence", ""]
    for d in rubric["dimensions"]:
        r = report["dimensions"][d["id"]]
        lines.append(f"### {d['name']}")
        if r["status"] != "OK":
            lines += [f"INCOMPLETE: {_md(r['reason'])}", ""]
            continue
        lines.append(_md(_flat(r["rationale"])))
        lines += [f"> {_md(by_ref[d['set']].get(c, c))}" for c in r["citations"]]
        lines.append("")
    return "\n".join(lines)
