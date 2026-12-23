"""Convert the CarFair-TN tayara.tn dataset to the project's columns."""
import pandas as pd

df = pd.read_csv("data/tayara_cars_cleaned.csv")

# Keep used cars only (drops new, RS, uncleared-customs and incomplete cars)
df = df[df["etat_du_vehicule"] == "avec kilometrage"]

df = df.rename(columns={
    "marque": "brand", "modele": "model", "annee": "year", "kilometrage": "mileage_km",
    "carburant": "fuel", "boite": "gearbox",
    "puissance_fiscale": "fiscal_power", "prix": "price",
})
df["gearbox"] = df["gearbox"].map({"manuelle": "manual", "automatique": "automatic"})

cols = ["brand", "model", "year", "mileage_km", "fuel", "gearbox", "fiscal_power", "price"]
df = df[cols].dropna()
df.to_csv("data/cars.csv", index=False)
print(f"{len(df)} rows written to data/cars.csv")
print(df["fuel"].value_counts())
