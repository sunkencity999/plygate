from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
CONFIGS = REPO / "configs"


@pytest.fixture
def write_config(tmp_path):
    """Write a dict as YAML and return its path."""
    def _write(data, name="case.yaml"):
        p = tmp_path / name
        p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        return p
    return _write


@pytest.fixture
def drape_base():
    return yaml.safe_load((CONFIGS / "sane-laminate.yaml").read_text(encoding="utf-8"))
