import importlib.util
import sys
from pathlib import Path

import pandas as pd

path = Path(__file__).resolve().parents[1] / "platform/api/main.py"
spec = importlib.util.spec_from_file_location("api_similar", path)
api = importlib.util.module_from_spec(spec)
sys.modules["api_similar"] = api
spec.loader.exec_module(api)

CAR = {"brand": "peugeot", "model": "208", "year": 2018, "mileage_km": 90000,
       "fuel": "essence", "gearbox": "manual", "fiscal_power": 4}


def test_similar_cars(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ARTIFACTS_DIR", tmp_path)
    (tmp_path / "price_predictor").mkdir()
    rows = [{**CAR, "price": p} for p in (27000, 29000, 31000)]
    pd.DataFrame(rows).to_csv(tmp_path / "price_predictor" / "listings.csv", index=False)

    found = api.similar_cars(CAR)
    assert found["similar_listings"] == 3 and "warning" not in found

    odd = api.similar_cars({**CAR, "fuel": "diesel", "fiscal_power": 6})
    assert odd["similar_listings"] == 0 and "warning" in odd
