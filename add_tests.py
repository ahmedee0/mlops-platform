"""Add pytest tests and a Jenkins Test stage.
Run once from the project root: python add_tests.py
"""
from pathlib import Path

GATE = '''import sys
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
'''

API = '''import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


api = load_file("api_main", "platform/api/main.py")
train = load_file("price_train", "models/price_predictor/train.py")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ARTIFACTS_DIR", tmp_path)
    return TestClient(api.app)


def test_api_and_training_use_the_same_fields():
    assert set(api.CarIn.model_fields) == set(train.CAT + train.NUM)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_missing_model_gives_503(client):
    assert client.post("/admin/reload/price_predictor").status_code == 503


def test_incomplete_car_is_rejected(client):
    assert client.post("/predict/price", json={"brand": "peugeot"}).status_code == 422
'''

STAGE = '''stage('Test') {
      steps { sh '.venv/bin/pip install -q -r requirements-test.txt && .venv/bin/python -m pytest -q tests' }
    }
    '''

jenkins = Path("Jenkinsfile").read_text(encoding="utf-8")
marker = "stage('Train + gate')"
if "stage('Test')" in jenkins:
    raise SystemExit("Already applied. Nothing was changed.")
if marker not in jenkins:
    raise SystemExit("Could not find the Train stage. Nothing was changed.")

files = {
    "Jenkinsfile": jenkins.replace(marker, STAGE + marker, 1),
    "tests/test_gate.py": GATE,
    "tests/test_api.py": API,
    "requirements-test.txt": "-r models/requirements.txt\n-r platform/api/requirements.txt\npytest\nhttpx\n",
}
for path, text in files.items():
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    print("updated", path)