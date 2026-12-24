"""Model gateway: one API in front of every model in ARTIFACTS_DIR."""
import json
import os
import urllib.request
from difflib import get_close_matches
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", "/artifacts"))
app = FastAPI(title="MLOps model gateway")
_models: dict = {}


def load(name: str, force: bool = False):
    path = ARTIFACTS_DIR / name / "model.joblib"
    if not path.exists():
        raise HTTPException(503, f"model '{name}' not trained/deployed yet")
    mtime = path.stat().st_mtime
    cached = _models.get(name)
    if force or not cached or cached[0] != mtime:  # auto-reload on new promotion
        _models[name] = (mtime, joblib.load(path))
    return _models[name][1]


class CarIn(BaseModel):
    brand: str = Field(examples=["peugeot"])
    model: str = Field(examples=["208"])
    year: int = Field(ge=1990, le=2027)
    mileage_km: float = Field(ge=0)
    fuel: str = Field(examples=["diesel"])
    gearbox: str = Field(examples=["manual"])
    fiscal_power: int = Field(gt=0)
    engine_size: float | None = Field(None, gt=0, examples=[1.2])
    body_type: str = "unknown"


class BuildIn(BaseModel):
    files_changed: int = Field(ge=0)
    lines_added: float = Field(ge=0)
    lines_deleted: float = Field(ge=0)
    author_fail_rate: float = Field(ge=0, le=1)
    hour: int = Field(ge=0, le=23)
    touched_tests: int = Field(ge=0, le=1)
    prev_build_failed: int = Field(ge=0, le=1)


@app.get("/health")
def health():
    status = {}
    for d in ARTIFACTS_DIR.glob("*/model.joblib"):
        m = json.loads((d.parent / "metrics.json").read_text())
        status[d.parent.name] = m
    return {"status": "ok", "models": status}


@app.post("/predict/price")
def predict_price(car: CarIn):
    return price_of(car)


@app.post("/predict/build-failure")
def predict_build(b: BuildIn):
    p = float(load("build_failure").predict_proba(pd.DataFrame([b.model_dump()]))[0, 1])
    level = "high" if p >= 0.6 else "medium" if p >= 0.3 else "low"
    return {"failure_probability": round(p, 3), "risk": level}


@app.post("/admin/reload/{name}")
def reload(name: str):
    load(name, force=True)
    return {"reloaded": name}


class BuildResult(BaseModel):
    model: str
    build_number: int
    result: str
    duration_ms: int


@app.post("/builds")
def save_build(b: BuildResult):
    import psycopg

    with psycopg.connect(os.environ["DATABASE_URL"]) as db:
        db.execute("CREATE TABLE IF NOT EXISTS builds (time timestamptz DEFAULT now(), "
                   "model text, build_number int, result text, duration_ms int)")
        db.execute("INSERT INTO builds (model, build_number, result, duration_ms) "
                   "VALUES (%s, %s, %s, %s)",
                   (b.model, b.build_number, b.result, b.duration_ms))
    return {"saved": True}


OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://ollama:11434")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5:3b")
ALIASES = {"vw": "volkswagen", "mercedes": "mercedes-benz", "citroën": "citroen",
           "manuelle": "manual", "automatique": "automatic", "auto": "automatic",
           "gasoil": "diesel", "mazout": "diesel"}


def known_values() -> dict:
    """Categories the deployed model was trained on."""
    model = load("price_predictor")
    pipe = getattr(model, "regressor_", model)
    _, encoder, columns = pipe.named_steps["pre"].transformers_[0]
    return {c: [str(v) for v in values] for c, values in zip(columns, encoder.categories_)}


def price_of(car: CarIn) -> dict:
    data, corrected, known = car.model_dump(), {}, known_values()
    for field, values in known.items():
        given = data[field].strip().lower()
        value = given if given in values else ALIASES.get(given, given)
        if value not in values:
            # "207" is not a typo of "208": never fuzzy-match model names with digits
            if not (field == "model" and any(ch.isdigit() for ch in value)):
                close = get_close_matches(value, values, n=1, cutoff=0.75)
                value = close[0] if close else value
        if value not in values and field not in ("model", "body_type"):
            raise HTTPException(422, f"unknown {field} '{data[field]}'")
        if value != given:
            corrected[field] = {"from": data[field], "to": value}
        data[field] = value
    price = load("price_predictor").predict(pd.DataFrame([data]).astype({"engine_size": float}))[0]
    result = {"predicted_price_tnd": round(float(price), -2), "corrected": corrected}
    if "model" in known and data["model"] not in known["model"]:
        result["warning"] = f"car model '{data['model']}' is unknown, estimate is less precise"
    result.update(similar_cars(data))
    bounds = result.get("similar_price_range_tnd")
    if bounds and not bounds[0] * 0.85 <= result["predicted_price_tnd"] <= bounds[1] * 1.15:
        result["warning"] = "estimate is far from similar listings, treat it with caution"
    return result


class TextIn(BaseModel):
    text: str = Field(max_length=500, examples=["peugot 208 diesel 2018, boite manuelle, 90 mille km, 6 chevaux"])


def extract(text: str) -> dict:
    kinds = {"brand": "string", "model": "string", "year": "integer", "mileage_km": "number",
             "fuel": "string", "gearbox": "string", "fiscal_power": "integer",
             "engine_size": "number", "body_type": "string"}
    schema = {"type": "object", "required": list(kinds),
              "properties": {k: {"type": [t, "null"]} for k, t in kinds.items()}}
    prompt = ("Extract the used car described by the user (French, English or Tunisian Arabic). "
              "Fix spelling mistakes. Use null for anything not stated; never guess. "
              "fuel: essence, diesel, hybride essence, hybride diesel or electrique. "
              "gearbox: manual or automatic. '90 mille km' means mileage_km 90000. "
              "'chevaux' or 'CV' is fiscal_power.")
    body = {"model": LLM_MODEL, "stream": False, "format": schema, "options": {"temperature": 0},
            "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": text}]}
    request = urllib.request.Request(f"{OLLAMA_URL}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(json.load(response)["message"]["content"])
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(503, f"LLM unavailable: {exc}")


@app.post("/predict/price/text")
def predict_price_text(body: TextIn):
    fields = {k: v for k, v in extract(body.text).items() if v not in (None, "")}
    missing = [k for k in CarIn.model_fields if k not in fields and CarIn.model_fields[k].is_required()]
    if missing:
        raise HTTPException(422, f"please also give: {', '.join(missing)}")
    try:
        car = CarIn(**fields)
    except ValueError as exc:
        raise HTTPException(422, f"invalid value understood from the text: {exc}")
    return {"understood": car.model_dump(), **price_of(car)}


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
