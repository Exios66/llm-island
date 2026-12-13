from pathlib import Path

import pytest
import yaml

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def smoke_path() -> Path:
    return FIXTURES / "smoke.yaml"


@pytest.fixture
def smoke_dict(smoke_path) -> dict:
    """Fresh, mutable raw dict of the smoke config."""
    return yaml.safe_load(smoke_path.read_text())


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
