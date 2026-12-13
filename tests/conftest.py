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
