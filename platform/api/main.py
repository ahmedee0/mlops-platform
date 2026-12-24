"""Model gateway: one API in front of every model in ARTIFACTS_DIR."""
import json
import os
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
    df = pd.DataFrame([car.model_dump()])
    return {"predicted_price_tnd": round(float(load("price_predictor").predict(df)[0]), -2)}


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
