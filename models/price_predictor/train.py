"""Used-car price predictor (prices in TND).

Usage:
    python train.py                      # synthetic demo data
    python train.py --data cars.csv      # your real dataset
Expected CSV columns: brand, year, mileage_km, fuel, gearbox, fiscal_power, price
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.gate import ARTIFACTS_DIR, exit_code, log_to_mlflow, promote_if_better  # noqa: E402

from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # noqa: E402
from sklearn.compose import TransformedTargetRegressor  # noqa: E402

CAT = ["brand", "model", "fuel", "gearbox", "body_type"]
NUM = ["year", "mileage_km", "fiscal_power", "engine_size"]
BRAND_BASE = {"peugeot": 38000, "renault": 34000, "volkswagen": 52000, "kia": 45000,
              "toyota": 55000, "bmw": 90000, "mercedes": 95000, "citroen": 35000}


def synthetic(n=4000, seed=42):
    rng = np.random.default_rng(seed)
    brand = rng.choice(list(BRAND_BASE), n)
    year = rng.integers(2005, 2026, n)
    mileage = np.clip((2026 - year) * rng.normal(17000, 5000, n), 1000, None)
    fuel = rng.choice(["essence", "diesel", "hybrid"], n, p=[.55, .4, .05])
    gearbox = rng.choice(["manual", "automatic"], n, p=[.7, .3])
    hp = rng.choice([75, 90, 110, 130, 150, 180], n)
    price = (np.array([BRAND_BASE[b] for b in brand]) * (0.93 ** (2026 - year))
             * (1 - mileage / 600000) * (1 + (hp - 100) / 400)
             * np.where(gearbox == "automatic", 1.1, 1.0)
             * np.where(fuel == "hybrid", 1.15, 1.0) * rng.normal(1, 0.06, n))
    return pd.DataFrame(dict(brand=brand, model="unknown", year=year, mileage_km=mileage.round(),
                             fuel=fuel, gearbox=gearbox, fiscal_power=hp, price=price.round(-2), engine_size=1.4, body_type="unknown"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--force", action="store_true", help="skip the promotion gate")
    args = ap.parse_args()

    df = pd.read_csv(args.data) if args.data else synthetic()
    X, y = df[CAT + NUM], df["price"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)

    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)],
                            remainder="passthrough")
    params = dict(max_iter=300, learning_rate=0.08, loss="absolute_error")
    model = Pipeline([("pre", pre), ("gbr", HistGradientBoostingRegressor(**params))])
    model = TransformedTargetRegressor(regressor=model, func=np.log, inverse_func=np.exp)
    model.fit(Xtr, ytr)

    pred = model.predict(Xte)
    metrics = {"mae": float(mean_absolute_error(yte, pred)), "r2": float(r2_score(yte, pred)),
               "n_train": int(len(Xtr))}
    print(metrics)
    log_to_mlflow("price_predictor", params, metrics)
    promoted = promote_if_better("price_predictor", model, metrics, "mae",
                                       lower_is_better=True, force=args.force)
    if promoted:  # the listings always match the deployed model
        df[CAT + NUM + ["price"]].to_csv(ARTIFACTS_DIR / "price_predictor" / "listings.csv", index=False)
    return exit_code(promoted)


if __name__ == "__main__":
    sys.exit(main())
