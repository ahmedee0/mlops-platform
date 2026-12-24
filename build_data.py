"""Build data/cars.csv (with engine size and body type) from the two raw files."""
import re

import numpy as np
import pandas as pd

COLS = ["brand", "model", "year", "mileage_km", "fuel", "gearbox", "fiscal_power",
        "engine_size", "body_type", "price"]
FUELS = {"essence": "essence", "ess": "essence", "diesel": "diesel", "electrique": "electrique",
         "hybride essence": "hybride essence", "hybride diesel": "hybride diesel"}
BODIES = {"berline", "compacte", "autres", "4x4", "utilitaire", "pick up", "monospace", "cabriolet"}


def engine(value):
    """Litres from 1.6, "1.6L", "<1.0L" or "1197 cm3"."""
    found = re.search(r"\d+(\.\d+)?", str(value))
    if not found:
        return np.nan
    litres = float(found[0])
    litres = litres / 1000 if litres > 100 else litres
    return round(litres, 1) if 0.6 <= litres <= 7 else np.nan


def body(value):
    name = str(value).strip().lower().replace("4 x 4", "4x4").replace("4×4", "4x4")
    return name if name in BODIES else "unknown"


def model_name(value):
    name = re.sub(r"\s+[35]p$", "", str(value).strip().lower())
    return re.sub(r"^i (\d\d)$", r"i\1", name)


def load():
    a = pd.read_csv("data/tayara_cars_cleaned.csv")
    a = a[a["etat_du_vehicule"] == "avec kilometrage"].rename(columns={
        "marque": "brand", "modele": "model", "annee": "year", "kilometrage": "mileage_km",
        "carburant": "fuel", "boite": "gearbox", "puissance_fiscale": "fiscal_power",
        "cylindree": "engine_size", "type_de_carrosserie": "body_type", "prix": "price"})
    b = pd.read_csv("data/9annas_tn_used_cars.csv")
    b = b[b["condition"] == "Avec kilométrage"].rename(columns={
        "fuel_type": "fuel", "transmission": "gearbox", "cv_fiscal": "fiscal_power",
        "cylindree": "engine_size", "price_tnd": "price"})
    df = pd.concat([a[COLS], b[COLS]], ignore_index=True)
    df = df.dropna(subset=[c for c in COLS if c not in ("engine_size", "body_type")]).copy()
    df["brand"] = df["brand"].str.strip().str.lower()
    df["model"] = df["model"].map(model_name)
    df["fuel"] = df["fuel"].str.strip().str.lower().map(FUELS)
    gear = df["gearbox"].str.lower()
    df["gearbox"] = np.where(gear.str.contains("auto"), "automatic",
                             np.where(gear.str.contains("manu"), "manual", None))
    df["engine_size"] = df["engine_size"].map(engine)
    df["body_type"] = df["body_type"].map(body)
    df = df[df["year"].between(1980, 2026) & df["price"].between(3000, 500000)
            & df["mileage_km"].between(500, 600000) & df["fiscal_power"].between(3, 40)]
    df = df.dropna(subset=["fuel", "gearbox"])
    df = df[~((df["price"] == df["mileage_km"]) |
              ((df["price"] > 100000) & ((df["price"] / df["mileage_km"] - 1).abs() < 0.02)))]
    df = df.drop_duplicates(["brand", "model", "year", "mileage_km", "fuel", "gearbox",
                             "fiscal_power", "price"])
    return far_from_similar(df, 3)


def far_from_similar(df, limit, at_least=3):
    """Drop prices more than `limit` times above or below similar cars."""
    group = df.groupby(["brand", "model", df["year"] // 3])["price"]
    ratio = df["price"] / group.transform("median")
    return df[(group.transform("size") < at_least) | ratio.between(1 / limit, limit)]


if __name__ == "__main__":
    data = load()
    data.to_csv("data/cars.csv", index=False)
    print(f"{len(data)} rows written to data/cars.csv")
