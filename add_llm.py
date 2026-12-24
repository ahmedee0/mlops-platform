"""Add typo correction and a free-text price endpoint (local LLM via Ollama).
Run once from the project root: python add_llm.py
"""
import re
from pathlib import Path

CODE = r'''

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
        if value not in values and field != "model":
            raise HTTPException(422, f"unknown {field} '{data[field]}'")
        if value != given:
            corrected[field] = {"from": data[field], "to": value}
        data[field] = value
    price = load("price_predictor").predict(pd.DataFrame([data]))[0]
    result = {"predicted_price_tnd": round(float(price), -2), "corrected": corrected}
    if "model" in known and data["model"] not in known["model"]:
        result["warning"] = f"car model '{data['model']}' is unknown, estimate is less precise"
    return result


class TextIn(BaseModel):
    text: str = Field(max_length=500, examples=["peugot 208 diesel 2018, boite manuelle, 90 mille km, 6 chevaux"])


def extract(text: str) -> dict:
    kinds = {"brand": "string", "model": "string", "year": "integer", "mileage_km": "number",
             "fuel": "string", "gearbox": "string", "fiscal_power": "integer"}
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
    missing = [k for k in CarIn.model_fields if k not in fields]
    if missing:
        raise HTTPException(422, f"please also give: {', '.join(missing)}")
    try:
        car = CarIn(**fields)
    except ValueError as exc:
        raise HTTPException(422, f"invalid value understood from the text: {exc}")
    return {"understood": car.model_dump(), **price_of(car)}
'''

TEST = '''import importlib.util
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
'''

main = Path("platform/api/main.py").read_text(encoding="utf-8")
compose = Path("docker-compose.yml").read_text(encoding="utf-8")
if "/predict/price/text" in main:
    raise SystemExit("Already applied. Nothing was changed.")
main, a = re.subn(r"def predict_price\(car: CarIn\):\n(?:[ \t]+.*\n)+",
                  "def predict_price(car: CarIn):\n    return price_of(car)\n", main)
main, b = re.subn(r"^import os\n", "import os\nimport urllib.request\nfrom difflib import get_close_matches\n",
                  main, flags=re.M)
compose, c = re.subn(r"^  grafana:", "  ollama:\n    image: ollama/ollama\n    volumes: [ollama_data:/root/.ollama]\n\n  grafana:",
                     compose, flags=re.M)
compose, d = re.subn(r"^volumes:[ \t]*\n", "volumes:\n  ollama_data:\n", compose, flags=re.M)
if (a, b, c, d) != (1, 1, 1, 1):
    raise SystemExit(f"Files differ from what I expected {(a, b, c, d)}. Nothing was changed.")

for path, text in {"platform/api/main.py": main.rstrip() + "\n" + CODE,
                   "docker-compose.yml": compose, "tests/test_llm.py": TEST}.items():
    Path(path).write_text(text, encoding="utf-8")
    print("updated", path)