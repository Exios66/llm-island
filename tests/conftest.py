import copy
import functools
from pathlib import Path

import pytest
import yaml

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def smoke_path() -> Path:
    return FIXTURES / "smoke.yaml"


@functools.cache
def _parsed(path: Path) -> dict:
    """A YAML file, parsed once per process. Never handed out: callers get a deep copy."""
    return yaml.safe_load(path.read_text())


@pytest.fixture
def smoke_dict(smoke_path) -> dict:
    """Fresh, mutable raw dict of the smoke config (a deep copy of it parsed once per process:
    most tests mutate it, and 170 of them use it)."""
    return copy.deepcopy(_parsed(smoke_path))


def run_fixture(name: str, out_dir: Path) -> Path:
    """Run `tests/fixtures/<name>.yaml` (first condition, first seed) and return its run dir."""
    from llm_island.config import expand_conditions, load_config
    from llm_island.sim.runner import run_single

    cfg = load_config(FIXTURES / f"{name}.yaml")
    cond = expand_conditions(cfg)[0]
    return run_single(cond.config, cond.name, cfg.seeds[0], out_dir, factor_values=cond.factor_values)


@pytest.fixture(scope="session")
def viz_town_run(tmp_path_factory) -> Path:
    """Reference town run. Read-only: copy it before writing into it."""
    return run_fixture("viz_town", tmp_path_factory.mktemp("viz_town"))


@pytest.fixture(scope="session")
def viz_hostile_run(tmp_path_factory) -> Path:
    """Run with hostile text planted in utterances and intents. Read-only: copy it before writing."""
    import json

    from llm_island.chaos.scenario import HOSTILE_TEXT

    run = run_fixture("viz_hostile", tmp_path_factory.mktemp("viz_hostile"))
    path = run / "events.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    convs = [e for e in events if e.get("type") == "conversation" and e.get("utterances")]
    assert len(convs) >= 2
    # The paused view shows only the last utterance of each conversation, so those get the
    # first slots (HOSTILE_TEXT[0] and [7] must be visible); the rest follow in order.
    last = [c["utterances"][-1] for c in convs]
    last_ids = {id(u) for u in last}
    slots = last + [u for c in convs for u in c["utterances"] if id(u) not in last_ids]
    order = (0, 7, 1, 2, 3, 4, 5, 6, 8)
    for k, u in enumerate(slots):
        u["text"] = HOSTILE_TEXT[order[k % 9]]
    k = 0
    for e in events:
        if e.get("type") == "decision" and isinstance(e.get("intent"), dict):
            e["intent"]["text"] = HOSTILE_TEXT[k % 9]
            k += 1
    first = next(e for e in events if e.get("type") == "decision" and e.get("agent_id") == "a00" and e.get("tick") == 0)
    first["intent"]["text"] = "]]></script><!--"
    path.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in events), encoding="utf-8")
    return run


def write_run(run_dir: Path, *, condition: str = "default", seed: int = 1, end: dict | None = None,
              config: dict | None = None, measures: str | None = None, tail: str = "",
              experiment: str | None = None) -> Path:
    """A hand-made run directory: run_start (with `experiment` if given), one tick, then `end` (a
    run_end record; none if None) in events.jsonl, followed by the raw text `tail`; `config` as
    config.resolved.yaml; `measures` as the raw text of measures.jsonl."""
    import json

    run_dir.mkdir(parents=True)
    start = {"type": "run_start", "condition": condition, "seed": seed}
    if experiment is not None:
        start["experiment"] = experiment
    events = [start,
              {"type": "tick", "tick": 0, "day": 1, "locations": {}}] + ([end] if end else [])
    (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events) + tail)
    if config is not None:
        (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=True))
    if measures is not None:
        (run_dir / "measures.jsonl").write_text(measures)
    return run_dir
