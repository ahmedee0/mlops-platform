import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from common import gate


@pytest.fixture(autouse=True)
def temp_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "ARTIFACTS_DIR", tmp_path)


def promote(mae, **kw):
    return gate.promote_if_better("m", "model", {"mae": mae}, "mae", lower_is_better=True, **kw)


def test_first_model_is_promoted():
    assert promote(100)


def test_only_better_models_are_promoted():
    promote(100)
    assert not promote(120)
    assert not promote(100)
    assert promote(90)


def test_force_skips_the_gate():
    promote(100)
    assert promote(500, force=True)


def test_exit_codes():
    assert gate.exit_code(True) == 0
    assert gate.exit_code(False) == 2
