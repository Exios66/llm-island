#!/usr/bin/env python3
"""Print a digest of everything a tree's simulation writes, for `scripts/ci identity` to compare.

    PYTHONPATH=<tree>/src python scripts/identity_probe.py --repo <tree> --work <empty dir>
        [--no-examples] [--fast N] [--deep N] [--gate N] [--workers N]

Run by `scripts/ci identity` once per tree, from an empty working directory, with that tree's
package on PYTHONPATH: the same probe (this file, from the tree being checked) digests both
trees, so it uses only long-standing package entry points. One line per item, in a fixed order:

- `examples <sha256>  <path>`: every file of every run of every example config (`configs/*.yaml`,
  every model profile switched to the mock backend) and the experiment's summary.csv, after
  `summarize_experiment`. llm_calls*.jsonl is digested without each record's `latency`, and
  metrics/summary.json without `cache.inputs` (the sizes and mtimes of its input files): the
  only fields that differ between two runs of one tree.
- `chaos <tier> <seed> <json>`: one generated chaos scenario (seeds 0..N-1 of each tier): its
  config validation, invariant violations, modes, checks, and for each run its run_end and the
  digests of its RUN_LOGS (events, measures, tone, resources, llm_calls and llm_calls_personas,
  the last two without latency).
- `gate <tier> <seed> <outcome>`: config validation alone, for the first N seeds of each tier.

Items run in a process pool (the examples first, as they are the longest), and print in order.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# The logs of a chaos run that are digested (llm_calls* without latency).
RUN_LOGS = ("events", "measures", "tone", "resources", "llm_calls", "llm_calls_personas")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _without_latency(path: Path) -> bytes:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            out.append(line)
            continue
        if isinstance(rec, dict):
            rec.pop("latency", None)
        out.append(json.dumps(rec, sort_keys=True))
    return "\n".join(out).encode()


def _digest(path: Path) -> str:
    if not path.exists():
        return "-"
    if path.name.startswith("llm_calls") and path.suffix == ".jsonl":
        return _sha(_without_latency(path))
    if path.name == "summary.json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data.get("cache"), dict):
            data["cache"].pop("inputs", None)
        return _sha(json.dumps(data, sort_keys=True).encode())
    return _sha(path.read_bytes())


def example(cfg_path: str, work: str) -> list[str]:
    import yaml

    from llm_island.analysis.summary import summarize_experiment
    from llm_island.config import ExperimentConfig
    from llm_island.sim.runner import run_experiment

    raw = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    for profile in raw.get("models", {}).values():
        profile["backend"] = "mock"
        profile.pop("base_url", None)
        profile.pop("api_key_env", None)
    cfg = ExperimentConfig.model_validate(raw)
    root = Path(work) / "examples"
    out = root / Path(cfg_path).stem
    shutil.rmtree(out, ignore_errors=True)
    runs = run_experiment(cfg, out)
    if runs.failed:  # named relative to the work directory, which differs between the two probes
        failed = [(Path(d).relative_to(root).as_posix(), str(err).replace(str(root), "<work>"))
                  for d, err in runs.failed]  # fmt: skip
        return [f"examples FAILED  {Path(cfg_path).name}: {failed}"]
    summarize_experiment(out / cfg.name, force=True)
    files = sorted(p for p in out.rglob("*") if p.is_file())
    lines = [f"examples {_digest(p)}  {p.relative_to(root).as_posix()}" for p in files]
    shutil.rmtree(out, ignore_errors=True)
    return lines


def _validation(config: dict) -> str:
    from llm_island.config import ConfigError, ExperimentConfig, expand_conditions
    from llm_island.sim.runner import validate_run_config

    try:
        cfg = ExperimentConfig.model_validate(copy.deepcopy(config))
        conditions = expand_conditions(cfg)
        for c in conditions:
            validate_run_config(c.config)
        return "OK " + ",".join(c.name for c in conditions)
    except ConfigError as e:
        return "ERR " + str(e)


def chaos(tier: str, seed: int, work: str) -> list[str]:
    from llm_island.chaos.execute import run_scenario
    from llm_island.chaos.scenario import generate
    from llm_island.sim.logging import run_end

    sc = generate(seed, tier)
    validation = _validation(sc.config)
    wd = Path(work) / "chaos" / f"{tier}_{seed}"
    shutil.rmtree(wd, ignore_errors=True)
    res = run_scenario(sc, wd)
    runs = sorted((wd / "run").glob("*/*/seed_*")) if (wd / "run").exists() else []
    ends = []
    for r in runs:
        end = run_end(r) or {}
        ends.append({"dir": r.relative_to(wd).as_posix(), "reason": end.get("reason"),
                     "ticks": end.get("ticks_completed"), "error": end.get("error"),
                     **{name: _digest(r / f"{name}.jsonl") for name in RUN_LOGS}})  # fmt: skip
    shutil.rmtree(wd, ignore_errors=True)
    record = {"expect": sc.expect, "validation": validation, "modes": res.modes_seen,
              "violations": sorted([v.invariant, v.detail] for v in res.violations),
              "invariants_run": res.invariants_run, "checks": res.checks, "runs": ends}  # fmt: skip
    return [f"chaos {tier} {seed} {json.dumps(record, sort_keys=True, default=str)}"]


def gate(tier: str, first: int, n: int) -> list[str]:
    from llm_island.chaos.scenario import generate

    return [f"gate {tier} {s} {(sc := generate(s, tier)).expect} {_validation(sc.config)}"
            for s in range(first, first + n)]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", required=True, type=Path, help="the tree whose configs/ the examples come from")
    p.add_argument("--work", required=True, type=Path, help="an empty directory for the runs")
    p.add_argument("--no-examples", dest="examples", action="store_false")
    p.add_argument("--fast", type=int, default=1000, help="chaos fast-tier seeds 0..N-1 (default 1000)")
    p.add_argument("--deep", type=int, default=500, help="chaos deep-tier seeds 0..N-1 (default 500)")
    p.add_argument("--gate", type=int, default=1500, help="config validation of seeds 0..N-1 per tier (default 1500)")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = p.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    work = str(args.work.resolve())
    jobs: list[tuple] = []  # (function, args), longest first
    if args.examples:
        jobs += [(example, (str(c), work)) for c in sorted((args.repo / "configs").glob("*.yaml"))]
    jobs += [(chaos, (t, s, work)) for t, n in (("deep", args.deep), ("fast", args.fast)) for s in range(n)]
    chunk = 100  # gate items are cheap: a few hundred milliseconds per chunk
    jobs += [(gate, (t, s, min(chunk, args.gate - s))) for t in ("fast", "deep") for s in range(0, args.gate, chunk)]
    with ProcessPoolExecutor(max(1, args.workers)) as ex:
        futures = [ex.submit(fn, *a) for fn, a in jobs]
        results = [f.result() for f in futures]
    order = {"examples": 0, "chaos": 1, "gate": 2}
    lines = [line for lines in results for line in lines]
    # Printed by section, in a fixed order: examples by path, chaos and gate by tier and seed.
    def key(line: str):
        kind, rest = line.split(" ", 1)
        if kind == "examples":
            return (order[kind], rest.split("  ", 1)[-1], 0)
        tier, seed, _ = rest.split(" ", 2)
        return (order[kind], tier, int(seed))

    sys.stdout.write("".join(f"{line}\n" for line in sorted(lines, key=key)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
