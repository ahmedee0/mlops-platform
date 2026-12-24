"""Add "how many similar cars back this price?" to every price prediction.
Run once from the project root: python add_reliability.py
"""
import re
from pathlib import Path

FUNCTION = '''

def similar_cars(car: dict) -> dict:
    """Training listings close to this car: a measure of how much to trust the price."""
    path = ARTIFACTS_DIR / "price_predictor" / "listings.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype={"model": str})
    same = df[(df["brand"] == car["brand"]) & (df["model"] == car["model"])
              & (df["fuel"] == car["fuel"]) & (df["gearbox"] == car["gearbox"])
              & ((df["year"] - car["year"]).abs() <= 2)
              & ((df["fiscal_power"] - car["fiscal_power"]).abs() <= 1)]
    info = {"similar_listings": len(same)}
    if len(same) < 3:
        info["warning"] = "very few similar cars in the training data, estimate is unreliable"
    else:
        low, high = same["price"].quantile([0.25, 0.75])
        info["similar_price_range_tnd"] = [round(float(low), -2), round(float(high), -2)]
    return info
'''

TEST = '''import importlib.util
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
'''

train = Path("models/price_predictor/train.py").read_text(encoding="utf-8")
main = Path("platform/api/main.py").read_text(encoding="utf-8")
if "similar_cars" in main:
    raise SystemExit("Already applied. Nothing was changed.")

train, a = re.subn(
    r"    return exit_code\((promote_if_better\([\s\S]*?force=args\.force\))\)\n",
    lambda m: f'''    promoted = {m[1]}
    if promoted:  # the listings always match the deployed model
        df[CAT + NUM + ["price"]].to_csv(ARTIFACTS_DIR / "price_predictor" / "listings.csv", index=False)
    return exit_code(promoted)
''', train)
train, b = re.subn(r"from common\.gate import ", "from common.gate import ARTIFACTS_DIR, ", train)
main, c = re.subn(r"\n    return result\n", "\n    result.update(similar_cars(data))\n    return result\n", main)
if (a, b, c) != (1, 1, 1):
    raise SystemExit(f"Files differ from what I expected {(a, b, c)}. Nothing was changed.")

for path, text in {"models/price_predictor/train.py": train,
                   "platform/api/main.py": main.rstrip() + "\n" + FUNCTION,
                   "tests/test_similar.py": TEST}.items():
    Path(path).write_text(text, encoding="utf-8")
    print("updated", path)