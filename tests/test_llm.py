import importlib.util
import sys
from pathlib import Path

from fastapi.testclient import TestClient

path = Path(__file__).resolve().parents[1] / "platform/api/main.py"
spec = importlib.util.spec_from_file_location("api_llm", path)
api = importlib.util.module_from_spec(spec)
sys.modules["api_llm"] = api
spec.loader.exec_module(api)

KNOWN = {"brand": ["peugeot", "kia"], "model": ["208", "rio"],
         "fuel": ["diesel", "essence"], "gearbox": ["manual", "automatic"]}
CAR = {"brand": "peugot", "model": "208", "year": 2018, "mileage_km": 90000,
       "fuel": "Diesel", "gearbox": "manuelle", "fiscal_power": 6}


class FakeModel:
    def predict(self, df):
        return [50000]


def setup(monkeypatch, extracted=None):
    monkeypatch.setattr(api, "known_values", lambda: KNOWN)
    monkeypatch.setattr(api, "load", lambda name: FakeModel())
    monkeypatch.setattr(api, "extract", lambda text: extracted)
    return TestClient(api.app)


def test_typos_are_corrected(monkeypatch):
    r = setup(monkeypatch).post("/predict/price", json=CAR).json()
    assert r["corrected"]["brand"]["to"] == "peugeot"
    assert r["corrected"]["gearbox"]["to"] == "manual"


def test_unknown_brand_is_rejected(monkeypatch):
    r = setup(monkeypatch).post("/predict/price", json={**CAR, "brand": "zzzz"})
    assert r.status_code == 422


def test_text_endpoint(monkeypatch):
    r = setup(monkeypatch, CAR).post("/predict/price/text", json={"text": "x"})
    assert r.json()["predicted_price_tnd"] == 50000


def test_text_with_missing_information(monkeypatch):
    client = setup(monkeypatch, {**CAR, "year": None})
    r = client.post("/predict/price/text", json={"text": "x"})
    assert r.status_code == 422 and "year" in r.json()["detail"]
