import os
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


def pytest_collection_modifyitems(config, items):
    """`scripts/ci fast` splits the suite over processes: with LLM_ISLAND_TEST_SHARD="i/n" this
    process keeps every n-th collected test, starting at the i-th (0-based)."""
    shard = os.environ.get("LLM_ISLAND_TEST_SHARD")
    if not shard:
        return
    try:
        i, n = (int(x) for x in shard.split("/"))
    except ValueError:
        i, n = -1, 0
    if not 0 <= i < n:
        raise pytest.UsageError(f"LLM_ISLAND_TEST_SHARD={shard!r}: expected i/n with 0 <= i < n")
    config.hook.pytest_deselected(items=[t for k, t in enumerate(items) if k % n != i])
    items[:] = items[i::n]
