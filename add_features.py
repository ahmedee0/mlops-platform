"""Teach training and the API about engine_size and body_type. Run once: python add_features.py"""
import re
from pathlib import Path

train = Path("models/price_predictor/train.py").read_text(encoding="utf-8")
main = Path("platform/api/main.py").read_text(encoding="utf-8")
if "engine_size" in main:
    raise SystemExit("Already applied. Nothing was changed.")


def sub(text, pattern, repl):
    text, n = re.subn(pattern, repl, text, count=1, flags=re.M)
    if n != 1:
        raise SystemExit(f"Could not find: {pattern}. Nothing was changed.")
    return text


train = sub(train, r"^(CAT\s*=\s*\[.*?)\]", r'\1, "body_type"]')
train = sub(train, r"^(NUM\s*=\s*\[.*?)\]", r'\1, "engine_size"]')
train = train.replace("price=price.round(-2)))",
                      'price=price.round(-2), engine_size=1.4, body_type="unknown"))')
if "absolute_error" not in train:
    train = train.replace("learning_rate=0.08)", 'learning_rate=0.08, loss="absolute_error")')

main = sub(main, r"^(    fiscal_power: int.*)$",
           r'\1\n    engine_size: float | None = Field(None, gt=0, examples=[1.2])\n    body_type: str = "unknown"')
main = sub(main, r'field != "model"', 'field not in ("model", "body_type")')
main = sub(main, r"pd\.DataFrame\(\[data\]\)", 'pd.DataFrame([data]).astype({"engine_size": float})')
main = sub(main, r"if k not in fields\]", "if k not in fields and CarIn.model_fields[k].is_required()]")
main = sub(main, r'"fiscal_power": "integer"\}',
           '"fiscal_power": "integer",\n             "engine_size": "number", "body_type": "string"}')

Path("models/price_predictor/train.py").write_text(train, encoding="utf-8")
Path("platform/api/main.py").write_text(main, encoding="utf-8")
print("updated train.py and main.py")
