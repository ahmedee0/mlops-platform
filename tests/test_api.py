import importlib.util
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
